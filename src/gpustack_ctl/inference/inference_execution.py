"""One owner for inference tasks, total deadlines, bounded reads, and cleanup.

The synchronous CLI may perform bounded management observations before entering
this module. Inference itself uses native async transports, never reader threads.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from time import monotonic, perf_counter
from typing import Any, TypeVar

import httpx

from ..clients.gpustack_adapter import HTTP_ERROR_CODE_MAP, adapt_client
from ..core.errors import (
    APIError,
    CLIError,
    DependencyError,
    UserActionRequiredError,
    ValidationError,
)
from ..core.read_deadline import ReadDeadlineExpired, bounded_read
from .inference_protocol import StreamResponseParser, parse_response

T = TypeVar("T")
MAX_RESPONSE_BYTES = 2_000_000
MAX_LINE_BYTES = 262_144


def response_limits(max_response_bytes: int | None) -> tuple[int, int]:
    if max_response_bytes is None:
        return MAX_RESPONSE_BYTES, MAX_LINE_BYTES
    if type(max_response_bytes) is not int or max_response_bytes <= 0:
        raise ValidationError(
            "Max response bytes must be a positive integer.",
            details={"max_response_bytes": max_response_bytes},
        )
    return max_response_bytes, max_response_bytes


def run_sync(operation: Callable[[], Awaitable[T]]) -> T:
    """Enter the async runtime once, without orphaning a coroutine in a live loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(operation())
    raise DependencyError(
        "Use the async inference interface inside a running event loop."
    )


def observe_with_deadline(deadline: float, operation: Callable[[], T]) -> T:
    """Charge synchronous management preflight/recheck to the same run budget."""
    try:
        return bounded_read(deadline - monotonic(), operation)
    except ReadDeadlineExpired:
        raise APIError(
            "Inference observation exceeded the total run deadline.",
            code="remote_unavailable",
            details={"reason": "total_deadline_exceeded", "request_count": 0},
        ) from None


class InferenceRun:
    """Own a fresh configured client and all samples for one inference run.

    A transport factory must return a NEW AsyncClient and cooperate with task
    cancellation. Call execute repeatedly for warmup/measurement within the same
    context. Per-request failures do not set the caller's run cancellation event.
    """

    def __init__(
        self,
        client: Any,
        *,
        endpoint: str,
        api_key: str,
        deadline: float,
        stop_event: Any = None,
        max_bytes: int = MAX_RESPONSE_BYTES,
        max_line_bytes: int = MAX_LINE_BYTES,
        allow_reasoning_only: bool = False,
        protocol: str = "chat_completions",
    ):
        self.adapter = adapt_client(client)
        self.endpoint = endpoint
        self.api_key = api_key.strip()
        self.deadline = deadline
        remaining = max(0.0, deadline - monotonic())
        self.work_deadline = deadline - min(0.25, remaining * 0.05)
        self.stop_event = stop_event
        self.stop_reason: str | None = None
        self.max_bytes = max_bytes
        self.max_line_bytes = max_line_bytes
        self.allow_reasoning_only = allow_reasoning_only
        self.protocol = protocol
        self.http: httpx.AsyncClient | None = None
        self.cleanup_complete = False
        self.samples: list[dict[str, Any]] = []

    async def __aenter__(self) -> InferenceRun:
        self.http = self.adapter.new_inference_http_client()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        cleanup_error = None
        if self.http is not None:
            try:
                async with asyncio.timeout(max(0.001, self.deadline - monotonic())):
                    await self.http.aclose()
                self.cleanup_complete = True
            except (Exception, asyncio.CancelledError) as error:
                self.stop_reason = "cleanup_failed"
                cleanup_error = APIError(
                    "Inference client cleanup failed.",
                    code="inference_cleanup_failed",
                    details={"exception_type": type(error).__name__},
                )
        for sample in self.samples:
            sample["execution"]["client_cleanup"] = (
                "completed" if self.cleanup_complete else "failed"
            )
            self._record_execution(sample)
        if cleanup_error is not None:
            details = {
                "request_count": sum(sample["sent"] for sample in self.samples),
                "remote_consumption_unknown": any(
                    sample["execution"]["remote_consumption_unknown"]
                    for sample in self.samples
                ),
            }
            if len(self.samples) == 1:
                details["execution"] = self.samples[0]["execution"]
            if isinstance(exc, CLIError):
                exc.details.update(details)
            elif exc is None:
                cleanup_error.details.update(details)
                raise cleanup_error from None

    @staticmethod
    def _record_execution(sample: dict[str, Any]) -> None:
        execution = sample["execution"]
        execution["request_sent"] = sample["sent"]
        execution["remote_consumption_unknown"] = (
            sample["sent"]
            and not execution["response_complete"]
            and not execution["request_rejected"]
        )
        if sample["error"] is not None:
            sample["error"].details.update(
                request_count=int(sample["sent"]),
                remote_consumption_unknown=execution["remote_consumption_unknown"],
                execution=execution,
            )

    def _stopped(self) -> bool:
        if self.stop_reason is None:
            if self.stop_event is not None and self.stop_event.is_set():
                self.stop_reason = "user_interrupted"
            elif monotonic() >= self.work_deadline:
                self.stop_reason = "deadline_exceeded"
        return self.stop_reason is not None

    async def execute(
        self,
        payloads: list[dict[str, Any]],
        *,
        concurrency: int,
        timeout_seconds: float,
    ) -> list[dict[str, Any]]:
        """Return every planned sample, distinguishing unsent and in-flight work."""
        if self.http is None:
            raise RuntimeError("InferenceRun must be entered before execute().")
        samples = [
            {
                "sent": False,
                "success": False,
                "latency_seconds": None,
                "result": None,
                "error": None,
                "execution": {
                    "request_sent": False,
                    "http_status": None,
                    "request_rejected": False,
                    "response_complete": False,
                    "response_cleanup": "not_required",
                    "client_cleanup": "pending",
                    "remote_consumption_unknown": False,
                },
            }
            for _ in payloads
        ]
        self.samples.extend(samples)
        work = iter(enumerate(payloads))

        async def worker() -> None:
            for index, payload in work:
                if self._stopped():
                    return
                sample = samples[index]
                started = perf_counter()
                try:
                    result = await self._request(
                        payload, timeout_seconds, started, sample
                    )
                    if sample["error"] is None:
                        sample["result"] = result
                        sample["success"] = True
                except asyncio.CancelledError:
                    if sample["error"] is None:
                        sample["error"] = self._cancel_error()
                    raise
                except KeyboardInterrupt:
                    self.stop_reason = "user_interrupted"
                    if sample["error"] is None:
                        sample["error"] = self._cancel_error()
                    return
                except CLIError as error:
                    if sample["error"] is None:
                        sample["error"] = error
                    if error.code == "remote_access_denied":
                        self.stop_reason = "authentication_failed"
                    elif error.code == "inference_cleanup_failed":
                        self.stop_reason = "cleanup_failed"
                    elif isinstance(error, UserActionRequiredError):
                        self.stop_reason = "user_interrupted"
                except Exception as error:
                    if sample["error"] is None:
                        sample["error"] = APIError(
                            "Inference request failed.",
                            details={"exception_type": type(error).__name__},
                        )
                finally:
                    sample["latency_seconds"] = perf_counter() - started
                    self._record_execution(sample)
                    if sample["execution"]["response_cleanup"] == "failed":
                        self.stop_reason = "cleanup_failed"
                # Yield even when a test transport returns without network I/O.
                await asyncio.sleep(0)

        tasks = [
            asyncio.create_task(worker(), name="gpustack-inference")
            for _ in range(min(concurrency, len(payloads)))
        ]
        try:
            pending = set(tasks)
            while pending and not self._stopped():
                _, pending = await asyncio.wait(
                    pending,
                    timeout=min(0.02, max(0.0, self.work_deadline - monotonic())),
                    return_when=asyncio.FIRST_COMPLETED,
                )
        except asyncio.CancelledError:
            # CLI SIGINT cancels the top-level task. Return accounted partial
            # results only after every child has unwound and closed its response.
            self.stop_reason = "user_interrupted"
        finally:
            unfinished = [task for task in tasks if not task.done()]
            for task in unfinished:
                task.cancel()
            if unfinished:
                teardown_timeout = max(
                    0.05, min(0.5, max(0.0, self.deadline - monotonic()) + 0.1)
                )
                _, still_pending = await asyncio.wait(
                    unfinished, timeout=teardown_timeout
                )
                if still_pending:
                    self.stop_reason = "cleanup_failed"
                    for task in still_pending:
                        task.cancel()
            for task in tasks:
                if task.done() and not task.cancelled():
                    task.exception()
        for sample in samples:
            if not sample["success"] and sample["error"] is None:
                if sample["sent"]:
                    if sample["execution"]["response_cleanup"] == "pending":
                        sample["execution"]["response_cleanup"] = "failed"
                    sample["error"] = APIError(
                        "Inference task did not stop before teardown timeout.",
                        code="inference_cleanup_failed",
                        details={"reason": "task_teardown_timeout"},
                    )
                else:
                    sample["error"] = self._cancel_error()
            self._record_execution(sample)
        return samples

    def _cancel_error(self) -> CLIError:
        if self.stop_reason == "deadline_exceeded":
            return APIError(
                "Inference run deadline exceeded.",
                code="remote_unavailable",
                details={"reason": "total_deadline_exceeded"},
            )
        return UserActionRequiredError(
            "Inference run was interrupted.", details={"reason": "stream_interrupted"}
        )

    async def _request(
        self,
        payload: dict[str, Any],
        timeout: float,
        started: float,
        sample: dict[str, Any],
    ) -> dict[str, Any]:
        http = self.http
        if http is None:
            raise APIError(
                "Inference client is not initialized.",
                details={"reason": "inference_client_uninitialized"},
            )
        remaining = min(timeout, self.work_deadline - monotonic())
        if remaining <= 0:
            raise APIError("Inference deadline exceeded.", code="remote_unavailable")
        response = None
        failure = None
        execution = sample["execution"]
        try:
            async with asyncio.timeout(remaining):
                request = http.build_request(
                    "POST",
                    self.endpoint,
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Accept-Encoding": "identity",
                    },
                    timeout=remaining,
                )
                sample["sent"] = True
                response = await http.send(
                    request, stream=True, auth=None, follow_redirects=False
                )
                execution["http_status"] = response.status_code
                execution["response_cleanup"] = "pending"
                execution["request_rejected"] = (
                    300 <= response.status_code < 500 and response.status_code != 408
                )
                if not 200 <= response.status_code < 300:
                    raise APIError(
                        "Inference returned a non-success response.",
                        code=HTTP_ERROR_CODE_MAP.get(response.status_code, "api_error"),
                        details={"status_code": response.status_code},
                    )
                if self._stopped():
                    raise self._cancel_error()
                return await self._read(
                    response,
                    stream=bool(payload.get("stream")),
                    started=started,
                    execution=execution,
                )
        except TimeoutError:
            failure = APIError(
                "Inference request deadline exceeded.",
                code="remote_unavailable",
                details={"reason": "request_deadline_exceeded"},
            )
            raise failure from None
        except httpx.HTTPError:
            # Exception strings and response bodies can echo credentials.
            failure = APIError("Inference transport failed.", code="remote_unavailable")
            raise failure from None
        except BaseException as error:
            failure = error
            raise
        finally:
            if response is not None:
                try:
                    async with asyncio.timeout(
                        max(0.001, min(0.25, self.deadline - monotonic()))
                    ):
                        await response.aclose()
                    if execution["response_cleanup"] == "pending":
                        execution["response_cleanup"] = "completed"
                except (Exception, asyncio.CancelledError) as error:
                    execution["response_cleanup"] = "failed"
                    if failure is None:
                        raise APIError(
                            "Inference response cleanup failed.",
                            code="inference_cleanup_failed",
                            details={"exception_type": type(error).__name__},
                        ) from None

    async def _read(
        self,
        response: httpx.Response,
        *,
        stream: bool,
        started: float,
        execution: dict[str, Any],
    ) -> dict[str, Any]:
        # Request identity encoding so the limit applies before HTTPX decoding
        # can inflate a compressed chunk. Reject servers ignoring this contract.
        if response.headers.get("content-encoding", "identity").lower() not in {
            "",
            "identity",
        }:
            raise APIError(
                "Bounded inference requires identity content encoding.",
                code="inference_content_encoding_unsupported",
            )
        parser = StreamResponseParser(
            status=response.status_code,
            started=started,
            max_bytes=self.max_bytes,
            max_line_bytes=self.max_line_bytes,
            allow_reasoning_only=self.allow_reasoning_only,
        )
        body = bytearray()
        total = 0
        # MockTransport may return an already buffered response; production
        # streaming responses are always read incrementally as raw bytes.
        if response.is_stream_consumed:
            chunks = _buffered_bytes(response.content)
        else:
            # Keep EOF separate from HTTPX's automatic response cleanup.
            chunks = response.stream
        async for chunk in chunks:
            if self._stopped():
                raise self._cancel_error()
            total += len(chunk)
            if total > self.max_bytes:
                raise APIError(
                    "Inference response exceeded the client response limit.",
                    code="inference_response_too_large",
                    details={
                        "max_bytes": self.max_bytes,
                        "max_line_bytes": self.max_line_bytes,
                        "limit_kind": "response_bytes",
                    },
                )
            if stream:
                parser.feed(chunk)
                if parser.done:
                    break
            else:
                body.extend(chunk)
        if stream:
            try:
                result = parser.finish()
            except APIError as error:
                if error.details.get("validation_reason") not in {
                    None,
                    "incomplete_stream",
                    "invalid_json",
                    "invalid_stream_event",
                }:
                    execution["response_complete"] = True
                raise
            execution["response_complete"] = True
            return result
        try:
            result = parse_response(
                httpx.Response(response.status_code, content=bytes(body)),
                stream=False,
                protocol=self.protocol,
            )
        except APIError as error:
            if error.details.get("validation_reason") is not None:
                execution["response_complete"] = True
            raise
        execution["response_complete"] = True
        return result


async def _buffered_bytes(content: bytes):
    yield content
