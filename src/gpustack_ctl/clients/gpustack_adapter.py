"""Compatibility adapter over the upstream GPUStack client surfaces."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from inspect import signature
from types import TracebackType
from typing import Any
from urllib.parse import urlsplit

import httpx

from ..core.errors import (
    APIError,
    DependencyError,
    UserActionRequiredError,
    ValidationError,
)
from ..core.urls import derive_public_server_base
from ..core.value_utils import header_value, int_or_none, jsonable, strict_json_loads
from .gpustack_client import GPUStackClient
from .pagination import CollectionPages
from .transport_policy import MANAGEMENT_TRANSPORT_POLICY

# Keep 400/422/500 unmapped so they preserve the documented Exit 4 "api_error"
# code (required by execution.md and test_s3_model_providers.py) rather than
# colliding with Exit 2 local "validation_error".
HTTP_ERROR_CODE_MAP = {
    401: "remote_access_denied",
    403: "remote_access_denied",
    404: "remote_not_found",
    409: "remote_conflict",
    408: "remote_unavailable",
    429: "remote_unavailable",
    502: "remote_unavailable",
    503: "remote_unavailable",
    504: "remote_unavailable",
}


_READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_HTTP_COLLECTIONS = frozenset(
    {
        "api_keys",
        "benchmarks",
        "cache_providers",
        "cache_service_instances",
        "cache_services",
        "clusters",
        "draft_models",
        "gpu_devices",
        "inference_backends",
        "model_files",
        "model_instances",
        "model_providers",
        "model_route_targets",
        "model_routes",
        "model_sets",
        "models",
        "pd_modes",
        "users",
        "workers",
    }
)


def adapt_client(client: Any) -> GPUStackAdapter:
    """Wrap a raw client unless it is already adapted."""

    if isinstance(client, GPUStackAdapter):
        return client
    return GPUStackAdapter(client)


@dataclass
class _WriteAttempt:
    enabled: bool = True
    submitted: bool = False

    def __enter__(self) -> _WriteAttempt:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self.enabled and error is not None:
            # An inner attempt keeps its own fact, including SDK fallback.
            error.__dict__.setdefault("_gpustack_write_submitted", self.submitted)


@dataclass(slots=True)
class _JSONRequestBody:
    payload: dict[str, Any]

    def model_dump(self, mode: str = "json") -> dict[str, Any]:
        return jsonable(self.payload)

    def model_dump_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"))


class GPUStackAdapter:
    """Thin adapter that normalizes collection and HTTP access."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._openapi_cache: dict[str, Any] | None = None

    def list_items(
        self,
        collection_name: str,
        *,
        resource_name: str,
        params: dict[str, Any] | None = None,
        paginate: bool = False,
    ) -> list[Any]:
        request_params = dict(params or {})
        try:
            collection = self._get_collection(collection_name, require_list=True)
        except DependencyError as exc:
            return self._list_items_via_http_fallback(
                collection_name,
                resource_name=resource_name,
                params=request_params,
                paginate=paginate,
                original_error=exc,
            )
        list_spec = self._inspect_list_method(collection)
        return self._collect_pages(
            lambda page_params: self._call_list(
                collection,
                page_params,
                collection_name=collection_name,
                resource_name=resource_name,
                list_spec=list_spec,
            ),
            resource_name=resource_name,
            params=request_params,
            paginate=paginate,
        )

    def list_items_json(
        self,
        collection_name: str,
        *,
        resource_name: str,
        params: dict[str, Any] | None = None,
        paginate: bool = False,
        on_page: Callable[[list[dict[str, Any]]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """List a collection through raw HTTP when available.

        Raw JSON listing preserves server fields directly across the client
        boundary.  Collection-method listing remains the fallback for injected
        test clients that do not expose raw HTTP transport.
        """

        request_params = dict(params or {})
        try:
            return self._list_items_json_via_http(
                collection_name,
                resource_name=resource_name,
                params=request_params,
                paginate=paginate,
                on_page=on_page,
            )
        except DependencyError as exc:
            items = self.list_items(
                collection_name,
                resource_name=resource_name,
                params=request_params,
                paginate=paginate,
            )
            payloads = [jsonable(item) for item in items]
            if not all(isinstance(item, dict) for item in payloads):
                raise APIError(
                    f"GPUStack returned an unexpected {resource_name} payload.",
                    details={"resource": resource_name},
                ) from exc
            if on_page is not None:
                on_page(payloads)
            return payloads

    def _list_items_json_via_http(
        self,
        collection_name: str,
        *,
        resource_name: str,
        params: dict[str, Any],
        paginate: bool,
        on_page: Callable[[list[dict[str, Any]]], None] | None = None,
    ) -> list[dict[str, Any]]:
        primary_path = f"/v2/{collection_name.replace('_', '-')}"
        fallback_path = MANAGEMENT_TRANSPORT_POLICY.list_path(collection_name)
        try:
            return self._collect_pages(
                lambda page_params: self.get_json(
                    primary_path, params=page_params or None
                ),
                resource_name=resource_name,
                params=params,
                paginate=paginate,
                require_dicts=True,
                annotate_page_on_error=True,
                on_page=on_page,
            )
        except APIError as exc:
            if (
                fallback_path is not None
                and fallback_path != primary_path
                and exc.details.get("page") == 1
                and (
                    exc.code == "remote_not_found"
                    or exc.details.get("status_code") in {404, 405}
                )
            ):
                return self._collect_pages(
                    lambda page_params: self.get_json(
                        fallback_path, params=page_params or None
                    ),
                    resource_name=resource_name,
                    params=params,
                    paginate=paginate,
                    require_dicts=True,
                    annotate_page_on_error=True,
                    on_page=on_page,
                )
            raise

    def _is_native_http_client(self) -> bool:
        return isinstance(self._client, GPUStackClient)

    def _has_http_transport(self, method: str) -> bool:
        try:
            httpx_client = self._get_httpx_client()
        except DependencyError:
            return False
        return callable(getattr(httpx_client, method.lower(), None)) or callable(
            getattr(httpx_client, "request", None)
        )

    def _list_items_via_http_fallback(
        self,
        collection_name: str,
        *,
        resource_name: str,
        params: dict[str, Any],
        paginate: bool,
        original_error: DependencyError,
    ) -> list[Any]:
        if self._is_native_http_client():
            if collection_name not in _HTTP_COLLECTIONS:
                raise original_error
            if not self._has_http_transport("GET"):
                raise original_error
            native_path = f"/v2/{collection_name.replace('_', '-')}"
            return self._collect_pages(
                lambda page_params: self.get_json(
                    native_path, params=page_params or None
                ),
                resource_name=resource_name,
                params=params,
                paginate=paginate,
            )
        path = MANAGEMENT_TRANSPORT_POLICY.list_path(collection_name)
        if path is not None:
            return self._collect_pages(
                lambda page_params: self._get_http_fallback_json(
                    path,
                    collection_name=collection_name,
                    resource_name=resource_name,
                    params=page_params,
                    original_error=original_error,
                ),
                resource_name=resource_name,
                params=params,
                paginate=paginate,
            )
        if collection_name not in _HTTP_COLLECTIONS:
            raise original_error
        if not self._has_http_transport("GET"):
            raise original_error
        native_path = f"/v2/{collection_name.replace('_', '-')}"
        return self._collect_pages(
            lambda page_params: self.get_json(native_path, params=page_params or None),
            resource_name=resource_name,
            params=params,
            paginate=paginate,
        )

    def _collect_pages(
        self,
        fetch_page: Callable[[dict[str, Any]], Any],
        *,
        resource_name: str,
        params: dict[str, Any],
        paginate: bool,
        require_dicts: bool = False,
        annotate_page_on_error: bool = False,
        on_page: Callable[[list[Any]], None] | None = None,
    ) -> list[Any]:
        merged: list[Any] = []
        pages = CollectionPages(resource_name) if paginate else None
        page = 1
        while True:
            page_params = (
                {
                    **params,
                    "page": page,
                    "perPage": params.get("perPage", 200),
                }
                if paginate
                else dict(params)
            )
            try:
                payload = fetch_page(page_params)
                page_items = self.extract_items(payload, resource_name)
                if require_dicts and not all(
                    isinstance(item, dict) for item in page_items
                ):
                    raise APIError(
                        f"GPUStack returned an unexpected {resource_name} payload.",
                        details={"resource": resource_name},
                    )
            except APIError as exc:
                if annotate_page_on_error:
                    exc.details["page"] = page
                raise
            more = pages.more(payload, page_items, page) if pages is not None else False
            merged.extend(page_items)
            if on_page is not None:
                on_page(page_items)
            if not more:
                return merged
            page += 1

    def _get_http_fallback_json(
        self,
        path: str,
        *,
        collection_name: str,
        resource_name: str,
        params: dict[str, Any],
        original_error: DependencyError,
    ) -> Any:
        try:
            return self.get_json(path, params=params)
        except APIError as exc:
            if exc.code == "remote_not_found":
                raise DependencyError(
                    f"GPUStack client and HTTP API do not expose {collection_name}.list().",
                    details={
                        "missing_attribute": collection_name,
                        "missing_method": f"{collection_name}.list",
                        "fallback_path": path,
                        "resource": resource_name,
                        "params": params,
                        "original_error": original_error.details,
                    },
                ) from exc
            raise

    def get_item(
        self, collection_name: str, item_id: int, *, resource_name: str
    ) -> Any:
        collection = getattr(self._client, collection_name, None)
        method = getattr(collection, "get", None)
        if collection is not None and callable(method):
            try:
                return method(item_id, use_cache=False)
            except Exception as exc:
                mapped = self._map_collection_exception(
                    exc,
                    collection_name=collection_name,
                    resource_name=resource_name,
                    operation="get",
                    item_id=item_id,
                )
                if mapped is not None:
                    raise mapped from exc
                raise
        if collection_name in _HTTP_COLLECTIONS and self._has_http_transport("GET"):
            return self.get_json(f"/v2/{collection_name.replace('_', '-')}/{item_id}")
        self._get_collection(collection_name, require_list=False)
        raise DependencyError(
            f"GPUStack client does not expose {collection_name}.get().",
            details={"missing_method": f"{collection_name}.get"},
        )

    def get_item_json(
        self, collection_name: str, item_id: int, *, resource_name: str
    ) -> dict[str, Any]:
        """Read an item as raw JSON, falling back when HTTP is unavailable.

        The installed GPUStack SDK can lag behind the server schema.  A raw
        response keeps newer fields (for example ``scaling_schedule``) visible
        to callers instead of silently dropping them during Pydantic parsing.
        """

        try:
            path = f"/v2/{collection_name.replace('_', '-')}/{item_id}"
            payload = self.get_json(path)
        except DependencyError:
            item = self.get_item(collection_name, item_id, resource_name=resource_name)
            dumped = jsonable(item)
            if not isinstance(dumped, dict):
                raise DependencyError(
                    f"GPUStack returned an unexpected {resource_name} payload.",
                    details={"resource": resource_name, "item_id": item_id},
                ) from None
            return dumped
        return payload

    def get_openapi_json(self, *, refresh: bool = False) -> dict[str, Any]:
        """Return the server's OpenAPI document, cached per adapter instance."""

        if refresh or self._openapi_cache is None:
            self._openapi_cache = None
            client_base_url = getattr(self._client, "base_url", None)
            path = "/openapi.json"
            if isinstance(client_base_url, str) and client_base_url.strip():
                server_base = derive_public_server_base(client_base_url)
                path = f"{server_base}/openapi.json"
            self._openapi_cache = self.get_json(path)
        return self._openapi_cache

    def create_item(
        self, collection_name: str, payload: dict[str, Any], *, resource_name: str
    ) -> Any:
        collection = getattr(self._client, collection_name, None)
        method = getattr(collection, "create", None)
        if collection is not None and callable(method):
            with _WriteAttempt() as attempt:
                body = _JSONRequestBody(jsonable(payload))
                attempt.submitted = True
                try:
                    return method(body)
                except Exception as exc:
                    mapped = self._map_collection_exception(
                        exc,
                        collection_name=collection_name,
                        resource_name=resource_name,
                        operation="create",
                    )
                    if mapped is not None:
                        raise mapped from exc
                    raise
        if collection_name in _HTTP_COLLECTIONS and self._has_http_transport("POST"):
            return self.post_json(f"/v2/{collection_name.replace('_', '-')}", payload)
        with _WriteAttempt():
            self._get_collection(collection_name, require_list=False)
            raise DependencyError(
                f"GPUStack client does not expose {collection_name}.create().",
                details={"missing_method": f"{collection_name}.create"},
            )

    def update_item(
        self,
        collection_name: str,
        item_id: int,
        payload: Any,
        *,
        resource_name: str,
    ) -> Any:
        collection = getattr(self._client, collection_name, None)
        method = getattr(collection, "update", None)
        if collection is not None and callable(method):
            with _WriteAttempt() as attempt:
                body = _JSONRequestBody(jsonable(payload))
                attempt.submitted = True
                try:
                    return method(item_id, body)
                except Exception as exc:
                    mapped = self._map_collection_exception(
                        exc,
                        collection_name=collection_name,
                        resource_name=resource_name,
                        operation="update",
                        item_id=item_id,
                    )
                    if mapped is not None:
                        raise mapped from exc
                    raise
        if collection_name in _HTTP_COLLECTIONS and self._has_http_transport("PUT"):
            path = f"/v2/{collection_name.replace('_', '-')}/{item_id}"
            response = self.request("PUT", path, json_payload=payload)
            return self._decode_json_object_or_list(
                response, path=path, resource_name=resource_name
            )
        with _WriteAttempt():
            self._get_collection(collection_name, require_list=False)
            raise DependencyError(
                f"GPUStack client does not expose {collection_name}.update().",
                details={"missing_method": f"{collection_name}.update"},
            )

    @staticmethod
    def _decode_json_object_or_list(
        response: Any, *, path: str, resource_name: str
    ) -> dict[str, Any] | list[Any]:
        try:
            decoded = response.json()
        except (APIError, DependencyError):
            raise
        except Exception as exc:
            raise APIError(
                "GPUStack returned invalid JSON.",
                details={
                    "path": path,
                    "resource": resource_name,
                },
            ) from exc
        if not isinstance(decoded, (dict, list)):
            raise APIError(
                "GPUStack returned a non-object JSON payload.",
                details={
                    "path": path,
                    "resource": resource_name,
                },
            )
        return decoded

    def update_item_json(
        self,
        collection_name: str,
        item_id: int,
        payload: Any,
        *,
        resource_name: str,
    ) -> Any:
        """Update an item through raw HTTP, with SDK fallback.

        Raw HTTP is preferred so the returned representation is not truncated
        by an older generated client model. Transport capability failures are
        the only fallback case; mapped remote API failures remain errors.
        """

        path = f"/v2/{collection_name.replace('_', '-')}/{item_id}"
        try:
            response = self.request(
                "PUT",
                path,
                json_payload=payload,
            )
        except DependencyError as exc:
            if getattr(exc, "_gpustack_write_submitted", None) is not False or not (
                "missing_attribute" in exc.details or "missing_method" in exc.details
            ):
                raise
            updated = self.update_item(
                collection_name,
                item_id,
                payload,
                resource_name=resource_name,
            )
            dumped = jsonable(updated)
            if not isinstance(dumped, dict):
                raise DependencyError(
                    f"GPUStack returned an unexpected {resource_name} payload.",
                    details={"resource": resource_name, "item_id": item_id},
                ) from None
            return dumped
        return self._decode_json_object_or_list(
            response, path=path, resource_name=resource_name
        )

    def delete_item(
        self,
        collection_name: str,
        item_id: int,
        *,
        resource_name: str,
        return_status: bool = False,
    ) -> int | None:
        collection = getattr(self._client, collection_name, None)
        method = getattr(collection, "delete", None)
        if collection is not None and callable(method):
            with _WriteAttempt() as attempt:
                attempt.submitted = True
                try:
                    result = method(item_id)
                except Exception as exc:
                    mapped = self._map_collection_exception(
                        exc,
                        collection_name=collection_name,
                        resource_name=resource_name,
                        operation="delete",
                        item_id=item_id,
                    )
                    if mapped is not None:
                        raise mapped from exc
                    raise
            if return_status:
                raw_status = (
                    result
                    if type(result) is int
                    else result.get("status_code")
                    if isinstance(result, dict)
                    else getattr(result, "status_code", None)
                )
                return int_or_none(raw_status, coerce=True)
            return None
        if (
            collection_name in _HTTP_COLLECTIONS
            or MANAGEMENT_TRANSPORT_POLICY.collection_supports_legacy_write(
                collection_name
            )
        ) and self._has_http_transport("DELETE"):
            response = self.request(
                "DELETE", f"/v2/{collection_name.replace('_', '-')}/{item_id}"
            )
            if return_status:
                return int_or_none(getattr(response, "status_code", None), coerce=True)
            return None
        with _WriteAttempt():
            self._get_collection(collection_name, require_list=False)
            raise DependencyError(
                f"GPUStack client does not expose {collection_name}.delete().",
                details={"missing_method": f"{collection_name}.delete"},
            )

    def evaluate_model_json(
        self, payload: dict[str, Any], *, timeout_seconds: float
    ) -> dict[str, Any]:
        """Read one bounded evaluation response through the existing transport."""
        client = self._get_httpx_client()
        if not callable(getattr(client, "stream", None)):
            raise DependencyError(
                "Model evaluation requires a streaming HTTP transport.",
                details={"evaluation_requests": 0, "request_outcome": "not_sent"},
            )
        target = self._request_target("post", "/v2/model-evaluations", client)
        try:
            with client.stream(
                "POST",
                target,
                content=json.dumps(payload, allow_nan=False),
                headers={
                    "Content-Type": "application/json",
                    "Accept-Encoding": "identity",
                },
                timeout=timeout_seconds,
                follow_redirects=False,
            ) as response:
                if not 200 <= response.status_code < 300:
                    raise APIError(
                        "GPUStack rejected the evaluation request.",
                        code=HTTP_ERROR_CODE_MAP.get(response.status_code, "api_error"),
                        details={
                            "status_code": response.status_code,
                            "request_outcome": "failed",
                            "remote_execution_unknown": response.status_code >= 500
                            or response.status_code == 408,
                        },
                    )
                if response.headers.get("content-encoding", "identity").lower() not in {
                    "",
                    "identity",
                }:
                    raise APIError(
                        "Evaluation returned an unexpected content encoding.",
                        code="evaluation_response_invalid",
                        details={"request_outcome": "succeeded"},
                    )
                content = bytearray()
                for chunk in response.iter_bytes(chunk_size=65536):
                    if len(content) + len(chunk) > 2_000_000:
                        raise APIError(
                            "Evaluation response exceeds the size limit.",
                            code="evaluation_response_too_large",
                            details={"request_outcome": "succeeded"},
                        )
                    content.extend(chunk)
            result = strict_json_loads(content)
        except (ValueError, UnicodeError, RecursionError):
            raise APIError(
                "GPUStack returned invalid evaluation JSON.",
                code="evaluation_response_invalid",
                details={"request_outcome": "succeeded"},
            ) from None
        except httpx.TimeoutException:
            raise APIError(
                "Evaluation timed out; Server computation may continue.",
                code="evaluation_timeout",
                details={"request_outcome": "unknown"},
            ) from None
        except httpx.TransportError:
            raise APIError(
                "Evaluation transport failed; the Server may still be evaluating.",
                code="remote_unavailable",
                details={"request_outcome": "unknown"},
            ) from None
        if not isinstance(result, dict):
            raise APIError(
                "GPUStack returned a non-object evaluation response.",
                code="evaluation_response_invalid",
                details={"request_outcome": "succeeded"},
            )
        return result

    def get_json(
        self, path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        response = self.request("GET", path, params=params)
        try:
            payload = response.json()
        except Exception as exc:
            raise APIError(
                "GPUStack returned invalid JSON.",
                details={"path": path},
            ) from exc
        if not isinstance(payload, dict):
            raise APIError(
                "GPUStack returned a non-object JSON payload.",
                details={"path": path},
            )
        return payload

    def post_json(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        response = self.request("POST", path, json_payload=payload, headers=headers)
        try:
            decoded = response.json()
        except Exception as exc:
            raise APIError(
                "GPUStack returned invalid JSON.", details={"path": path}
            ) from exc
        if not isinstance(decoded, (dict, list)):
            raise APIError(
                "GPUStack returned a non-object JSON payload.",
                details={"path": path},
            )
        return decoded

    @contextmanager
    def stream_logs(self, instance_id: int, *, params: dict[str, Any]):
        """Use management credentials and leave quiet log streams interruptible."""
        path = f"/v2/model-instances/{instance_id}/logs"
        client = self._get_httpx_client()
        if not callable(getattr(client, "stream", None)):
            raise DependencyError(
                "GPUStack HTTP client does not support streaming logs."
            )
        target = self._request_target("get", path, client)
        try:
            # GPUStack may wait for the first log before sending HTTP headers.
            with client.stream(
                "GET",
                target,
                params={**params, "follow": "true"},
                timeout=httpx.Timeout(None, connect=10, write=10, pool=10),
                follow_redirects=False,
            ) as response:
                if not 200 <= response.status_code < 300:
                    raise APIError(
                        "GPUStack log stream returned a non-success response.",
                        code=HTTP_ERROR_CODE_MAP.get(response.status_code, "api_error"),
                        details={
                            "status_code": response.status_code,
                            "retry_after": response.headers.get("Retry-After"),
                            "path": path,
                        },
                    )
                yield response
        except httpx.TransportError as exc:
            raise APIError(
                "GPUStack log stream connection failed.",
                code="remote_unavailable",
                details={"path": path, "exception_type": type(exc).__name__},
            ) from None

    @staticmethod
    def _header_value(headers: Any, name: str) -> str | None:
        return header_value(headers, name)

    @staticmethod
    def _supports_request_kwarg(client: Any, method_name: str, kwarg_name: str) -> bool:
        target_fn = getattr(client, method_name, None)
        if not callable(target_fn):
            target_fn = getattr(client, "request", None)
        if not callable(target_fn):
            return False
        try:
            parameters = signature(target_fn).parameters
        except (TypeError, ValueError):
            return False
        return kwarg_name in parameters or any(
            param.kind == param.VAR_KEYWORD for param in parameters.values()
        )

    def _validate_bounded_response_headers(
        self,
        headers: Any,
        *,
        path: str,
        max_bytes: int,
        too_large_code: str,
        too_large_message: str,
        encoding_error_code: str,
    ) -> dict[str, str]:
        content_encoding = (
            (self._header_value(headers, "Content-Encoding") or "identity")
            .strip()
            .lower()
        )
        if content_encoding not in {"", "identity"}:
            raise APIError(
                "Compressed responses are unsupported for bounded streaming.",
                code=encoding_error_code,
                details={
                    "path": path,
                    "content_encoding": content_encoding,
                    "reason": encoding_error_code,
                },
            )
        declared_length = self._header_value(headers, "Content-Length")
        if declared_length is not None:
            stripped_length = declared_length.strip()
            if (
                stripped_length.isascii()
                and stripped_length.isdigit()
                and int(stripped_length) > max_bytes
            ):
                raise APIError(
                    too_large_message,
                    code=too_large_code,
                    details={
                        "path": path,
                        "max_bytes": max_bytes,
                        "content_length": int(stripped_length),
                        "reason": too_large_code,
                    },
                )
        if hasattr(headers, "items"):
            return {str(key).lower(): str(val) for key, val in headers.items()}
        return {}

    def stream_bounded_bytes(
        self,
        path: str,
        *,
        method: str = "GET",
        params: dict[str, Any] | None = None,
        json_payload: Any = None,
        max_bytes: int,
        timeout: float | httpx.Timeout | None = None,
        too_large_code: str = "log_response_too_large",
        too_large_message: str | None = None,
        encoding_error_code: str = "log_download_encoding_unsupported",
    ) -> tuple[bytes, dict[str, str]]:
        """Read a bounded HTTP response with identity encoding and no redirects."""
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValidationError(
                "Response byte limit must be a positive integer.",
                details={"max_bytes": max_bytes},
            )
        normalized_method = (
            (method or "GET").strip().upper() if isinstance(method, str) else ""
        )
        if normalized_method not in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"}:
            raise ValidationError(
                "Unsupported HTTP method for bounded streaming.",
                details={"method": method},
            )
        method_lower = normalized_method.lower()
        serialized_body: str | None = None
        if json_payload is not None:
            serialized_body = json.dumps(jsonable(json_payload), allow_nan=False)
        resolved_too_large_message = (
            too_large_message or "Response exceeds the bounded streaming size limit."
        )
        client = self._get_httpx_client()
        if callable(getattr(client, "stream", None)):
            target = self._request_target(method_lower, path, client)
            request_headers: dict[str, str] = {"Accept-Encoding": "identity"}
            if serialized_body is not None:
                request_headers["Content-Type"] = "application/json"
            stream_kwargs: dict[str, Any] = {
                "headers": request_headers,
                "follow_redirects": False,
            }
            if params is not None:
                stream_kwargs["params"] = params
            if serialized_body is not None:
                stream_kwargs["content"] = serialized_body
            if timeout is not None:
                stream_kwargs["timeout"] = timeout
            try:
                with client.stream(
                    normalized_method, target, **stream_kwargs
                ) as response:
                    status_code = (
                        int_or_none(getattr(response, "status_code", None), coerce=True)
                        or 0
                    )
                    if not 200 <= status_code < 300:
                        raise APIError(
                            "GPUStack returned a non-success response.",
                            code=HTTP_ERROR_CODE_MAP.get(status_code, "api_error"),
                            details={
                                "path": path,
                                "status_code": status_code,
                                "response_body_omitted": True,
                            },
                        )
                    headers = getattr(response, "headers", None)
                    lowercased_headers = self._validate_bounded_response_headers(
                        headers,
                        path=path,
                        max_bytes=max_bytes,
                        too_large_code=too_large_code,
                        too_large_message=resolved_too_large_message,
                        encoding_error_code=encoding_error_code,
                    )
                    chunks = bytearray()
                    for chunk in response.iter_bytes():
                        if not chunk:
                            continue
                        if len(chunks) + len(chunk) > max_bytes:
                            raise APIError(
                                resolved_too_large_message,
                                code=too_large_code,
                                details={
                                    "path": path,
                                    "max_bytes": max_bytes,
                                    "bytes_read": len(chunks),
                                    "reason": too_large_code,
                                },
                            )
                        chunks.extend(chunk)
                    return bytes(chunks), lowercased_headers
            except Exception as exc:
                if isinstance(exc, (APIError, DependencyError, ValidationError)):
                    raise
                mapped = self._map_transport_exception(
                    exc,
                    operation=f"http_{method_lower}",
                    details={"path": path},
                )
                if mapped is not None:
                    raise mapped from exc
                if isinstance(exc, httpx.HTTPError):
                    raise APIError(
                        "GPUStack service was temporarily unavailable during a streaming request.",
                        code="remote_unavailable",
                        details={
                            "path": path,
                            "operation": f"http_{method_lower}",
                            "exception_type": type(exc).__name__,
                            "reason": type(exc).__name__,
                        },
                    ) from exc
                raise

        request_headers = (
            {"Accept-Encoding": "identity"}
            if self._supports_request_kwarg(client, method_lower, "headers")
            else None
        )
        request_timeout = (
            timeout
            if isinstance(timeout, (int, float))
            and self._supports_request_kwarg(client, method_lower, "timeout")
            else None
        )
        response = self.request(
            normalized_method,
            path,
            params=params,
            json_payload=json_payload,
            headers=request_headers,
            timeout=request_timeout,
        )
        headers = getattr(response, "headers", None)
        lowercased_headers = self._validate_bounded_response_headers(
            headers,
            path=path,
            max_bytes=max_bytes,
            too_large_code=too_large_code,
            too_large_message=resolved_too_large_message,
            encoding_error_code=encoding_error_code,
        )
        raw_content = getattr(response, "content", None)
        if isinstance(raw_content, (bytes, bytearray)):
            raw_bytes = bytes(raw_content)
        else:
            raw_text = getattr(response, "text", None)
            text = raw_text if isinstance(raw_text, str) else str(raw_text or "")
            raw_bytes = text.encode("utf-8", errors="replace")
        if len(raw_bytes) > max_bytes:
            raise APIError(
                resolved_too_large_message,
                code=too_large_code,
                details={
                    "path": path,
                    "max_bytes": max_bytes,
                    "bytes_read": len(raw_bytes),
                    "reason": too_large_code,
                },
            )
        return raw_bytes, lowercased_headers

    def download_instance_logs(
        self,
        instance_id: int,
        *,
        write_chunk: Callable[[bytes], None],
        params: dict[str, Any] | None = None,
        max_bytes: int = 104_857_600,
    ) -> dict[str, Any]:
        """Stream a full log or archive from the instance log download endpoint."""
        if type(instance_id) is not int or instance_id <= 0:
            raise ValidationError(
                "Model instance id must be a positive integer.",
                details={"instance_id": instance_id},
            )
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValidationError(
                "Log download byte limit must be a positive integer.",
                details={"max_bytes": max_bytes},
            )
        client = self._get_httpx_client()
        if not callable(getattr(client, "stream", None)):
            raise DependencyError(
                "GPUStack HTTP client does not support streaming log downloads.",
                details={"missing_method": "http_client.stream"},
            )
        path = f"/v2/model-instances/{instance_id}/logs/download"
        target = self._request_target("get", path, client)
        request_params = dict(params) if params else None
        bytes_written = 0
        prefix = bytearray()
        try:
            with client.stream(
                "GET",
                target,
                params=request_params,
                headers={"Accept-Encoding": "identity"},
                timeout=httpx.Timeout(
                    None, connect=10.0, read=120.0, write=10.0, pool=10.0
                ),
                follow_redirects=False,
            ) as response:
                if not 200 <= response.status_code < 300:
                    raise APIError(
                        "GPUStack log download returned a non-success response.",
                        code=HTTP_ERROR_CODE_MAP.get(response.status_code, "api_error"),
                        details={
                            "path": path,
                            "status_code": response.status_code,
                            "response_body_omitted": True,
                        },
                    )
                content_encoding = (
                    (
                        self._header_value(response.headers, "Content-Encoding")
                        or "identity"
                    )
                    .strip()
                    .lower()
                )
                if content_encoding not in {"", "identity"}:
                    raise APIError(
                        "Compressed log downloads are unsupported.",
                        code="log_download_encoding_unsupported",
                        details={
                            "path": path,
                            "content_encoding": content_encoding,
                            "reason": "log_download_encoding_unsupported",
                        },
                    )
                declared_length = self._header_value(response.headers, "Content-Length")
                if declared_length is not None:
                    stripped_length = declared_length.strip()
                    if (
                        stripped_length.isascii()
                        and stripped_length.isdigit()
                        and int(stripped_length) > max_bytes
                    ):
                        raise APIError(
                            "Model instance log download exceeds the size limit.",
                            code="log_download_too_large",
                            details={
                                "path": path,
                                "max_bytes": max_bytes,
                                "content_length": int(stripped_length),
                                "reason": "log_download_too_large",
                            },
                        )
                raw_content_type = (
                    self._header_value(response.headers, "Content-Type") or ""
                )
                for chunk in response.iter_bytes():
                    if not chunk:
                        continue
                    if len(prefix) < 4:
                        prefix.extend(chunk[: 4 - len(prefix)])
                    if bytes_written + len(chunk) > max_bytes:
                        raise APIError(
                            "Model instance log download exceeds the size limit.",
                            code="log_download_too_large",
                            details={
                                "path": path,
                                "max_bytes": max_bytes,
                                "bytes_written": bytes_written,
                                "reason": "log_download_too_large",
                            },
                        )
                    write_chunk(chunk)
                    bytes_written += len(chunk)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise APIError(
                "GPUStack log download connection failed.",
                code="remote_unavailable",
                details={
                    "path": path,
                    "exception_type": type(exc).__name__,
                    "reason": "log_download_transport_failed",
                },
            ) from None

        media_type = raw_content_type.split(";", 1)[0].strip().lower() or None
        if media_type == "application/zip":
            archive_format = "zip"
        elif media_type is not None and (
            media_type.startswith("text/") or media_type == "application/x-log"
        ):
            archive_format = "log"
        elif bytes(prefix[:4]) in {b"PK\x03\x04", b"PK\x05\x06"}:
            archive_format = "zip"
        else:
            archive_format = "log"
        return {
            "bytes_written": bytes_written,
            "content_type": media_type,
            "archive_format": archive_format,
        }

    def _header_organization_id(self, headers: Any) -> str | None:
        value = header_value(headers, "X-Organization-Id")
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    def requested_organization_id(self) -> str | None:
        """Return the requested header, not the server's effective tenant."""
        try:
            headers = getattr(self._get_httpx_client(), "headers", {})
        except DependencyError:
            # SDK-only integrations may expose their request headers directly.
            headers = getattr(self._client, "headers", {})
        return self._header_organization_id(headers)

    def connection_identity(self) -> dict[str, str | None]:
        """Report the configured server and requested organization, never a key."""
        client = self._get_httpx_client()
        base_url = getattr(client, "base_url", None)
        if not base_url:
            raise DependencyError("The client's actual server identity is unavailable.")
        headers = getattr(client, "headers", {})
        return {
            "server_url": derive_public_server_base(str(base_url)),
            "requested_organization_id": self._header_organization_id(headers),
        }

    def delete_runtime_instance_once(
        self, instance_id: int, *, timeout_seconds: float
    ) -> None:
        """One bounded native-async DELETE, without fallback, redirect or retry.

        The rollout journal must already contain a durable intent. Failure during
        transport or cleanup is uncertain; callers observe instead of resending.
        """
        import asyncio
        import math

        with _WriteAttempt() as attempt:
            if (
                type(instance_id) is not int
                or instance_id <= 0
                or not math.isfinite(timeout_seconds)
                or timeout_seconds <= 0
            ):
                raise DependencyError(
                    "A valid instance and remaining deletion budget are required."
                )
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                raise DependencyError(
                    "Use the synchronous CLI outside an active event loop."
                )
            source = self._get_httpx_client()
            url = f"{self.connection_identity()['server_url']}/v2/model-instances/{instance_id}"
            headers = dict(source.headers)

            async def remove() -> None:
                loop = asyncio.get_running_loop()
                deadline = loop.time() + timeout_seconds
                reserve = min(0.25, timeout_seconds * 0.1)
                client = self.new_inference_http_client()
                outcome_known = False
                rejection: APIError | None = None
                try:
                    async with asyncio.timeout(max(0.001, timeout_seconds - reserve)):
                        attempt.submitted = True
                        async with client.stream(
                            "DELETE",
                            url,
                            headers=headers,
                            follow_redirects=False,
                        ) as response:
                            if not 200 <= response.status_code < 300:
                                rejection = APIError(
                                    "GPUStack rejected instance deletion.",
                                    code=HTTP_ERROR_CODE_MAP.get(
                                        response.status_code, "api_error"
                                    ),
                                    details={
                                        "status_code": response.status_code,
                                        "instance_id": instance_id,
                                    },
                                )
                                outcome_known = True
                                raise rejection
                            outcome_known = True
                            # The response body is irrelevant to deletion acceptance.
                except (TimeoutError, httpx.TransportError):
                    if not outcome_known:
                        raise
                    if rejection is not None:
                        raise rejection from None
                finally:
                    try:
                        async with asyncio.timeout(max(0.001, deadline - loop.time())):
                            await client.aclose()
                    except (TimeoutError, httpx.TransportError):
                        if not outcome_known:
                            raise

            try:
                asyncio.run(remove())
            except (TimeoutError, httpx.TransportError):
                raise APIError(
                    "Instance deletion outcome is unknown.",
                    code="remote_unavailable",
                    details={
                        "instance_id": instance_id,
                        "reason": "delete_transport_or_cleanup_timeout",
                    },
                ) from None

    def validate_restricted_inference_key(self, api_key: str) -> dict[str, Any]:
        """Reject the known management credential; difference is not scope proof."""
        management = getattr(self._get_httpx_client(), "headers", {}).get(
            "Authorization", ""
        )
        if not api_key.strip() or management == f"Bearer {api_key.strip()}":
            raise UserActionRequiredError(
                "A distinct restricted inference key is required.",
                details={
                    "reason": "restricted_inference_key_required",
                    "request_count": 0,
                    "remote_consumption_unknown": False,
                },
            )
        return {
            "management_key_reused": False if management else None,
            "scope_status": "unknown",
            "scope_source": "external_credential_not_introspected",
        }

    def read_runtime_logs_bytes(
        self, instance_id: int, *, tail: int = 2000, max_bytes: int = 2_000_000
    ) -> bytes:
        """Read bounded current-container log bytes before UTF-8 replacement."""
        if (
            type(tail) is not int
            or not 1 <= tail <= 10_000
            or type(max_bytes) is not int
            or not 1 <= max_bytes <= 2_000_000
        ):
            raise ValidationError("Runtime log window or byte bound is invalid.")
        client = self._get_httpx_client()
        path = f"/v2/model-instances/{instance_id}/logs"
        url = f"{self.connection_identity()['server_url']}{path}"
        chunks = bytearray()
        try:
            with client.stream(
                "GET",
                url,
                params={"tail": tail, "follow": "false", "previous": "false"},
                headers={"Accept-Encoding": "identity"},
                timeout=5.0,
                follow_redirects=False,
            ) as response:
                if response.status_code != 200:
                    raise APIError(
                        "Runtime log evidence is unavailable.",
                        details={
                            "status_code": response.status_code,
                            "reason": "runtime_log_request_failed",
                        },
                    )
                if response.headers.get("Content-Encoding", "identity").lower() not in {
                    "",
                    "identity",
                }:
                    raise APIError(
                        "Compressed runtime log evidence is unsupported.",
                        details={"reason": "runtime_log_encoding_unsupported"},
                    )
                for chunk in response.iter_bytes():
                    if len(chunks) + len(chunk) > max_bytes:
                        raise APIError(
                            "Runtime log evidence exceeds the byte limit.",
                            details={
                                "reason": "runtime_log_byte_limit",
                                "max_bytes": max_bytes,
                            },
                        )
                    chunks.extend(chunk)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise APIError(
                "Runtime log evidence is unavailable.",
                code="remote_unavailable",
                details={
                    "path": path,
                    "reason": "runtime_log_transport_failed",
                    "exception_type": type(exc).__name__,
                },
            ) from None
        return bytes(chunks)

    def read_runtime_logs(
        self, instance_id: int, *, tail: int = 2000, max_bytes: int = 2_000_000
    ) -> str:
        """Read a bounded current-container window, never an unbounded full log.

        The caller owns the total deadline and binds the result to fresh instance
        generations. The HTTP read timeout is not a whole-command deadline.
        """
        return self.read_runtime_logs_bytes(
            instance_id, tail=tail, max_bytes=max_bytes
        ).decode("utf-8", errors="replace")

    def new_inference_http_client(self) -> httpx.AsyncClient:
        """Create a run-owned client without copying HTTPX private transport state.

        The SDK's immutable builder preserves TLS, proxy, headers, cookies and
        base-path settings while resetting cached clients. Custom integrations
        supply an explicit factory; synchronous transports are never threaded.
        """
        factory = getattr(self._client, "inference_client_factory", None)
        if callable(factory):
            client = factory()
        else:
            owner = getattr(self._client, "http_client", None)
            clone = getattr(owner, "with_headers", None)
            if not callable(clone):
                raise DependencyError(
                    "Provide an async inference client factory or a supported GPUStack HTTP client."
                )
            fresh = clone({})
            getter = getattr(fresh, "get_async_httpx_client", None)
            if not callable(getter):
                raise DependencyError(
                    "GPUStack HTTP client does not expose native async inference."
                )
            client = getter()
        if not isinstance(client, httpx.AsyncClient) or client.is_closed:
            raise DependencyError(
                "Inference client factory must return a fresh httpx.AsyncClient."
            )
        return client

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_payload: Any = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        with _WriteAttempt(enabled=method.upper() not in _READ_METHODS) as attempt:
            httpx_client = self._get_httpx_client()
            method_name = method.lower()
            # Only prior OpenAPI evidence selects a legacy path; responses never do.
            target = self._request_target(method_name, path, httpx_client)
            kwargs: dict[str, Any] = {}
            if isinstance(httpx_client, httpx.Client):
                kwargs["follow_redirects"] = False
            if params:
                kwargs["params"] = params
            if timeout is not None:
                kwargs["timeout"] = timeout
            if json_payload is not None:
                request_headers = dict(headers or {})
                if not any(name.lower() == "content-type" for name in request_headers):
                    request_headers["Content-Type"] = "application/json"
                kwargs["headers"] = request_headers
                kwargs["content"] = json.dumps(jsonable(json_payload))
            elif headers:
                kwargs["headers"] = headers

            request_method = getattr(httpx_client, method_name, None)
            generic_request = getattr(httpx_client, "request", None)
            if not callable(request_method) and not callable(generic_request):
                raise DependencyError(
                    "GPUStack http client does not expose a usable request method.",
                    details={"missing_method": "http_client.request"},
                )
            attempt.submitted = True
            try:
                if callable(request_method):
                    response = request_method(target, **kwargs)
                else:
                    response = generic_request(method.upper(), target, **kwargs)
            except Exception as exc:
                mapped = self._map_transport_exception(
                    exc,
                    operation=f"http_{method_name}",
                    details={"path": path},
                )
                if mapped is not None:
                    raise mapped from exc
                raise

            status_code = (
                int_or_none(getattr(response, "status_code", None), coerce=True) or 0
            )
            if 200 <= status_code < 300:
                return response
            raise APIError(
                "GPUStack returned a non-success response.",
                code=HTTP_ERROR_CODE_MAP.get(status_code, "api_error"),
                details={
                    "path": path,
                    "status_code": status_code,
                    "response_body_omitted": True,
                },
            )

    def _request_target(self, method: str, path: str, transport: Any) -> str:
        """Resolve against the public root, not the SDK's already-versioned base."""
        base = getattr(transport, "base_url", None)
        if urlsplit(path).scheme:
            if base and _normalized_origin(path) != _normalized_origin(
                derive_public_server_base(str(base))
            ):
                raise DependencyError(
                    "Management requests must use the configured server."
                )
            return path
        # Catalog and ordinary log readers use SDK-relative paths. Keep their
        # existing versioned namespace without duplicating explicit /v2 paths.
        if (
            base
            and urlsplit(str(base)).path.rstrip("/").endswith("/v2")
            and not path.startswith(("/v2/", "/v1/"))
            and path != "/openapi.json"
        ):
            path = "/v2/" + path.lstrip("/")
        selected = MANAGEMENT_TRANSPORT_POLICY.select_path(
            method=method, path=path, document=self._openapi_cache
        )
        if not base:
            # An explicitly supplied transport can own URL resolution itself.
            return selected
        return derive_public_server_base(str(base)) + "/" + selected.lstrip("/")

    def extract_items(self, payload: Any, resource_name: str) -> list[Any]:
        if isinstance(payload, dict):
            items = payload.get("items")
            if isinstance(items, list):
                return items
        items_attr = getattr(payload, "items", None)
        if isinstance(items_attr, list):
            return items_attr
        if isinstance(payload, list):
            return payload
        raise APIError(
            f"GPUStack returned an unexpected {resource_name} payload.",
            details={"resource": resource_name},
        )

    def _get_collection(self, collection_name: str, *, require_list: bool) -> Any:
        collection = getattr(self._client, collection_name, None)
        if collection is None:
            raise DependencyError(
                f"GPUStack client does not expose {collection_name}.",
                details={"missing_attribute": collection_name},
            )
        list_method = getattr(collection, "list", None)
        if require_list and not callable(list_method):
            raise DependencyError(
                f"GPUStack client does not expose {collection_name}.list().",
                details={"missing_method": f"{collection_name}.list"},
            )
        return collection

    def _get_httpx_client(self) -> Any:
        http_client = getattr(self._client, "http_client", None)
        if http_client is None:
            raise DependencyError(
                "GPUStack client does not expose http_client.",
                details={"missing_attribute": "http_client"},
            )
        getter = getattr(http_client, "get_httpx_client", None)
        if not callable(getter):
            raise DependencyError(
                "GPUStack client http_client does not expose get_httpx_client().",
                details={"missing_method": "http_client.get_httpx_client"},
            )
        return getter()

    @staticmethod
    def _inspect_list_method(collection: Any) -> tuple[bool, bool]:
        parameters = signature(collection.list).parameters
        accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in parameters.values())
        return (
            "params" in parameters or accepts_kwargs,
            "use_cache" in parameters or accepts_kwargs,
        )

    def _call_list(
        self,
        collection: Any,
        params: dict[str, Any],
        *,
        collection_name: str,
        resource_name: str,
        list_spec: tuple[bool, bool] | None = None,
    ) -> Any:
        accepts_params, accepts_use_cache = (
            self._inspect_list_method(collection) if list_spec is None else list_spec
        )
        kwargs: dict[str, Any] = {}
        if accepts_params:
            kwargs["params"] = params or None
        elif params:
            raise DependencyError(
                f"GPUStack client does not expose filtered {collection_name}.list(params=...).",
                details={"collection": collection_name, "params": params},
            )
        if accepts_use_cache:
            kwargs["use_cache"] = False
        try:
            return collection.list(**kwargs)
        except Exception as exc:
            mapped = self._map_collection_exception(
                exc,
                collection_name=collection_name,
                resource_name=resource_name,
                operation="list",
            )
            if mapped is not None:
                raise mapped from exc
            raise

    def _map_collection_exception(
        self,
        exc: Exception,
        *,
        collection_name: str,
        resource_name: str,
        operation: str,
        item_id: int | None = None,
    ) -> APIError | None:
        details: dict[str, Any] = {
            "collection": collection_name,
            "resource": resource_name,
            "operation": operation,
        }
        if item_id is not None:
            details["item_id"] = item_id
        return self._map_transport_exception(exc, operation=operation, details=details)

    def _map_transport_exception(
        self,
        exc: Exception,
        *,
        operation: str,
        details: dict[str, Any],
    ) -> APIError | None:
        if isinstance(exc, (APIError, DependencyError, AssertionError)):
            return None

        status_code = int_or_none(
            getattr(exc, "status_code", None) or getattr(exc, "status", None),
            coerce=True,
        )
        mapped_details = dict(details)
        mapped_details["exception_type"] = type(exc).__name__
        if status_code is not None:
            mapped_details["status_code"] = status_code
            mapped_details["response_body_omitted"] = True
            return APIError(
                "GPUStack collection request failed.",
                code=HTTP_ERROR_CODE_MAP.get(status_code, "api_error"),
                details=mapped_details,
            )
        if _is_response_validation_error(exc):
            mapped_details["reason"] = "sdk_validation_failed"
            return APIError(
                "GPUStack response data failed client schema validation.",
                code="unsupported_response",
                details=mapped_details,
            )
        if _is_transport_exception(exc):
            mapped_details["reason"] = type(exc).__name__
            return APIError(
                "GPUStack service was temporarily unavailable during a collection request.",
                code="remote_unavailable",
                details=mapped_details,
            )
        return None


_TRANSPORT_EXCEPTION_NAMES = {
    "ConnectError",
    "ConnectTimeout",
    "ConnectionError",
    "NetworkError",
    "PoolTimeout",
    "ProtocolError",
    "ReadError",
    "ReadTimeout",
    "RemoteProtocolError",
    "TimeoutException",
    "TimeoutError",
    "TransportError",
    "WriteError",
    "WriteTimeout",
}
_TRANSPORT_MESSAGE_NEEDLES = (
    "connection refused",
    "connection reset",
    "connection aborted",
    "failed to establish a new connection",
    "network is unreachable",
    "temporarily unavailable",
    "timed out",
)


def _is_transport_exception(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionError, ConnectionResetError, TimeoutError)):
        return True
    name = type(exc).__name__
    if name in _TRANSPORT_EXCEPTION_NAMES:
        return True
    message = str(exc).lower()
    return any(needle in message for needle in _TRANSPORT_MESSAGE_NEEDLES)


def _normalized_origin(
    url: str,
) -> tuple[str, str | None, str | None, str | None, int | None]:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    hostname = parts.hostname.lower() if parts.hostname is not None else None
    try:
        port = parts.port
    except ValueError:
        raise DependencyError(
            "Management requests must use the configured server."
        ) from None
    if port is None:
        if scheme == "http":
            port = 80
        elif scheme == "https":
            port = 443
    return (scheme, parts.username, parts.password, hostname, port)


def _is_response_validation_error(exc: Exception) -> bool:
    """Match pydantic validation errors without importing pydantic here."""

    return type(exc).__name__ == "ValidationError" and type(exc).__module__.startswith(
        "pydantic"
    )
