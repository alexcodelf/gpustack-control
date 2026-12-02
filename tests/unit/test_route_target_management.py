from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from gpustack_ctl.core.errors import APIError, ValidationError
from gpustack_ctl.resources.route_target_management import (
    delete_target,
    set_fallback,
    update_target,
    validate_target,
)


class _HTTP:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.weight = 1

    def get(self, path: str, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("GET", path, kwargs))
        if path == "/v2/model-route-targets":
            payload = {
                "items": [
                    {
                        "id": 9,
                        "route_id": 7,
                        "model_id": 11,
                        "provider_id": None,
                        "overridden_model_name": None,
                        "weight": self.weight,
                        "fallback_status_codes": None,
                    }
                ],
                "pagination": {"totalPage": 1, "total": 1},
            }
            return SimpleNamespace(
                status_code=200,
                text=json.dumps(payload),
                json=lambda: payload,
            )
        return SimpleNamespace(status_code=404, text="not found", json=lambda: {})

    def put(self, path: str, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("PUT", path, kwargs))
        payload = json.loads(kwargs["content"])
        observed = {"id": 9, "route_id": 7, **payload}
        self.weight = payload["weight"]
        return SimpleNamespace(
            status_code=200,
            text=json.dumps(observed),
            json=lambda: observed,
        )


class _Client:
    def __init__(self, http: _HTTP) -> None:
        self.http_client = SimpleNamespace(get_httpx_client=lambda: http)


class _FallbackHTTP:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.fallback: list[str] | None = None
        self.deleted = False

    def get(self, path: str, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("GET", path))
        if path == "/v2/model-route-targets":
            payload = {
                "items": []
                if self.deleted
                else [
                    {
                        "id": 9,
                        "route_id": 7,
                        "model_id": 11,
                        "provider_id": None,
                        "overridden_model_name": None,
                        "weight": 1,
                        "fallback_status_codes": self.fallback,
                    }
                ],
                "pagination": {"totalPage": 1, "total": 0 if self.deleted else 1},
            }
        elif path == "/v2/model-routes/7":
            payload = {"id": 7, "name": "route-7"}
        else:
            return SimpleNamespace(status_code=404, text="not found", json=lambda: {})
        return SimpleNamespace(
            status_code=200,
            text=json.dumps(payload),
            json=lambda: payload,
        )

    def post(self, path: str, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("POST", path))
        return SimpleNamespace(
            status_code=404,
            text="not found",
            json=lambda: {"detail": "Not Found"},
        )

    def put(self, path: str, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("PUT", path))
        payload = json.loads(kwargs["content"])
        self.deleted = not payload["targets"]
        self.fallback = (
            payload["targets"][0]["fallback_status_codes"]
            if payload["targets"]
            else None
        )
        return SimpleNamespace(
            status_code=200,
            text=json.dumps({"id": 7, "name": "route-7"}),
            json=lambda: {"id": 7, "name": "route-7"},
        )

    def delete(self, path: str, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("DELETE", path))
        return SimpleNamespace(
            status_code=404,
            text="not found",
            json=lambda: {"detail": "Not Found"},
        )


def test_update_target_preserves_identity_fields_required_by_server() -> None:
    http = _HTTP()

    result = update_target(_Client(http), 9, {"weight": 50}, yes=True)

    assert result["resource"]["weight"] == 50
    assert result["verification"]["configuration"] == "matched"
    assert http.calls[-1][0] == "GET"
    put = next(call for call in http.calls if call[0] == "PUT")
    payload = json.loads(put[2]["content"])
    assert payload["model_id"] == 11
    assert payload["provider_id"] is None
    assert payload["weight"] == 50


def test_set_fallback_404_does_not_authorize_parent_route_write() -> None:
    http = _FallbackHTTP()
    with pytest.raises(APIError) as caught:
        set_fallback(_Client(http), 9, ["5xx"], yes=True)
    assert caught.value.code == "remote_not_found"
    assert [call for call in http.calls if call[0] != "GET"] == [
        ("POST", "/v2/model-route-targets/9/set-fallback")
    ]
    assert http.fallback is None


def test_delete_target_404_does_not_authorize_parent_route_write() -> None:
    http = _FallbackHTTP()
    with pytest.raises(APIError) as caught:
        delete_target(_Client(http), 9, yes=True)
    assert caught.value.code == "remote_not_found"
    assert http.calls == [("DELETE", "/v2/model-route-targets/9")]
    assert not http.deleted


@pytest.mark.parametrize(
    "name", ["base:lora", "base:1", "base:lora-v1", "base:lora:v1"]
)
def test_validate_target_accepts_upstream_local_lora_names(name: str) -> None:
    normalized = validate_target({"model_id": 11, "overridden_model_name": name})
    assert normalized["overridden_model_name"] == name


@pytest.mark.parametrize(
    "name", ["base:lora-", "base:lora.", "base:lora_", "base:lora:", "base:", "1a:b"]
)
def test_validate_target_rejects_non_alnum_trailing_local_lora_names(name: str) -> None:
    with pytest.raises(ValidationError):
        validate_target({"model_id": 11, "overridden_model_name": name})


def test_update_target_compares_fallback_status_codes_order_insensitively() -> None:
    class _UnorderedFallbackHTTP(_HTTP):
        def __init__(self) -> None:
            super().__init__()
            self.fallback = ["5xx", "4xx"]

        def get(self, path: str, **kwargs: object) -> SimpleNamespace:
            self.calls.append(("GET", path, kwargs))
            payload = {
                "items": [
                    {
                        "id": 9,
                        "route_id": 7,
                        "model_id": 11,
                        "provider_id": None,
                        "overridden_model_name": None,
                        "weight": self.weight,
                        "fallback_status_codes": list(self.fallback),
                    }
                ],
                "pagination": {"totalPage": 1, "total": 1},
            }
            return SimpleNamespace(
                status_code=200, text=json.dumps(payload), json=lambda: payload
            )

    http = _UnorderedFallbackHTTP()
    with pytest.raises(ValidationError) as caught:
        update_target(
            _Client(http), 9, {"fallback_status_codes": ["4xx", "5xx"]}, yes=True
        )
    assert caught.value.details["field"] == "fallback_status_codes"
    assert caught.value.details["reason"] == "fallback_status_codes_use_set_fallback"
    assert caught.value.details["request_outcome"] == "not_sent"
    assert "route-targets set-fallback" in str(caught.value)
    assert http.calls == []

    result = update_target(_Client(http), 9, {"weight": 25}, yes=True)
    assert result["phase"] == "complete"
    assert result["verification"]["configuration"] == "matched"
    assert sum(call[0] == "PUT" for call in http.calls) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"fallback_status_codes": ["5xx"]},
        {"fallback_status_codes": None},
        {"weight": 25, "fallback_status_codes": ["4xx"]},
    ],
)
def test_update_target_rejects_fallback_status_codes_before_network(
    payload: dict[str, object],
) -> None:
    http = _HTTP()
    with pytest.raises(ValidationError) as caught:
        update_target(_Client(http), 9, payload, yes=True)
    assert caught.value.details["field"] == "fallback_status_codes"
    assert caught.value.details["request_outcome"] == "not_sent"
    assert "route-targets set-fallback" in str(caught.value)
    assert http.calls == []


def test_set_fallback_accepts_reordered_status_codes_from_server() -> None:
    class _ReorderingFallbackHTTP:
        def __init__(self) -> None:
            self.fallback: list[str] | None = None
            self.posts = 0

        def get(self, path: str, **kwargs: object) -> SimpleNamespace:
            payload = {
                "items": [
                    {
                        "id": 9,
                        "route_id": 7,
                        "model_id": 11,
                        "provider_id": None,
                        "overridden_model_name": None,
                        "weight": 1,
                        "fallback_status_codes": self.fallback,
                    }
                ],
                "pagination": {"totalPage": 1, "total": 1},
            }
            return SimpleNamespace(
                status_code=200, text=json.dumps(payload), json=lambda: payload
            )

        def post(self, path: str, **kwargs: object) -> SimpleNamespace:
            self.posts += 1
            # Simulate GPUStack 2.3.0 list(set(v)) returning reverse order.
            self.fallback = ["5xx", "4xx"]
            return SimpleNamespace(status_code=200, text="{}", json=lambda: {"id": 9})

    http = _ReorderingFallbackHTTP()
    result = set_fallback(_Client(http), 9, ["4xx", "5xx"], yes=True)
    assert result["phase"] == "complete"
    assert result["observation"]["status"] == "verified"
    assert http.posts == 1
