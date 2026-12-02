from __future__ import annotations

import sys
import unittest
from io import StringIO
from unittest.mock import patch

import httpx

sys.path.insert(0, "src")

from gpustack_ctl.clients.gpustack_adapter import adapt_client
from gpustack_ctl.core.errors import APIError, UserActionRequiredError, ValidationError
from gpustack_ctl.resources.write_workflow import run_creation, run_delete, run_write


class WriteWorkflowTests(unittest.TestCase):
    def test_non_tty_never_calls_write_without_yes(self) -> None:
        called = False

        def write() -> dict[str, int]:
            nonlocal called
            called = True
            return {"id": 1}

        with patch("sys.stdin", StringIO()):
            with self.assertRaises(UserActionRequiredError):
                run_write(
                    yes=False,
                    url="http://example",
                    operation="x",
                    resource="routes",
                    item_id=1,
                    changes={},
                    write=write,
                )
        self.assertFalse(called)

    def test_write_exception_reports_unknown_without_retry(self) -> None:
        calls = 0

        def write() -> None:
            nonlocal calls
            calls += 1
            raise TimeoutError

        with self.assertRaises(APIError) as caught:
            run_write(
                yes=True,
                url="http://example",
                operation="x",
                resource="routes",
                item_id=1,
                changes={},
                write=write,
            )
        self.assertEqual(calls, 1)
        self.assertEqual(caught.exception.code, "write_outcome_unknown")
        self.assertEqual(caught.exception.details["request_outcome"], "unknown")

    def test_observe_failure_is_partial_not_unknown_write(self) -> None:
        with self.assertRaises(APIError) as caught:
            run_write(
                yes=True,
                url="http://example",
                operation="x",
                resource="routes",
                item_id=1,
                changes={},
                write=lambda: {"id": 1},
                observe=lambda: (_ for _ in ()).throw(TimeoutError()),
            )
        self.assertEqual(caught.exception.code, "write_observation_failed")

    @staticmethod
    def _adapter_returning(status: int):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status, request=request, text="remote")

        transport = httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://example"
        )
        raw = type("Client", (), {})()
        raw.http_client = type(
            "HTTP", (), {"get_httpx_client": lambda self: transport}
        )()
        return adapt_client(raw)

    def test_http_5xx_is_unknown_but_4xx_is_failed(self) -> None:
        for status, code in ((503, "write_outcome_unknown"), (409, "remote_conflict")):
            with self.subTest(status=status):
                adapter = self._adapter_returning(status)
                with self.assertRaises(APIError) as caught:
                    run_write(
                        yes=True,
                        url="http://example",
                        operation="x",
                        resource="routes",
                        item_id=1,
                        changes={},
                        write=lambda adapter=adapter: adapter.request(
                            "POST", "/v2/model-routes"
                        ),
                    )
                self.assertEqual(caught.exception.code, code)

    def test_mock_transport_5xx_is_mapped_without_retry(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, request=request, text="temporary")

        raw = type("Client", (), {})()
        transport = httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://example"
        )
        raw.http_client = type(
            "HTTP", (), {"get_httpx_client": lambda self: transport}
        )()
        with self.assertRaises(APIError) as caught:
            adapt_client(raw).request("POST", "/v2/clusters/1/set-default")
        self.assertEqual(caught.exception.details.get("status_code"), 503)

    def test_mock_transport_timeout_is_unknown(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        transport = httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://example"
        )
        raw = type("Client", (), {})()
        raw.http_client = type(
            "HTTP", (), {"get_httpx_client": lambda self: transport}
        )()
        with self.assertRaises(APIError) as caught:
            adapt_client(raw).request("POST", "/v2/models/1")
        self.assertEqual(caught.exception.code, "remote_unavailable")

    def test_write_after_submission_stays_unknown(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        transport = httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://example"
        )
        raw = type("Client", (), {})()
        raw.http_client = type(
            "HTTP", (), {"get_httpx_client": lambda self: transport}
        )()
        adapter = adapt_client(raw)

        with self.assertRaises(APIError) as caught:
            run_write(
                yes=True,
                url="http://example",
                operation="x",
                resource="routes",
                item_id=1,
                changes={},
                write=lambda: adapter.request("POST", "/v2/model-routes"),
            )
        self.assertEqual(caught.exception.code, "write_outcome_unknown")
        self.assertEqual(caught.exception.details["request_outcome"], "unknown")

    def test_rejection_outranks_missing_transport_evidence(self) -> None:

        def write() -> None:
            raise APIError(
                "rejected", code="remote_conflict", details={"status_code": 409}
            )

        with self.assertRaises(APIError) as caught:
            run_write(
                yes=True,
                url="http://example",
                operation="x",
                resource="routes",
                item_id=1,
                changes={},
                write=write,
            )
        self.assertEqual(caught.exception.code, "remote_conflict")
        self.assertEqual(caught.exception.details["request_outcome"], "failed")

    def test_read_inside_write_is_not_a_submission(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, request=request, json={"items": []})

        transport = httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://example"
        )
        raw = type("Client", (), {})()
        raw.http_client = type(
            "HTTP", (), {"get_httpx_client": lambda self: transport}
        )()
        adapter = adapt_client(raw)

        def write() -> None:
            adapter.request("GET", "/v2/model-routes")
            raise TimeoutError

        with self.assertRaises(APIError) as caught:
            run_write(
                yes=True,
                url="http://example",
                operation="x",
                resource="routes",
                item_id=1,
                changes={},
                write=write,
            )
        self.assertEqual(caught.exception.code, "write_outcome_unknown")

    def test_observation_failure_preserves_successful_write(self) -> None:
        with self.assertRaises(APIError) as caught:
            run_write(
                yes=True,
                url="http://example",
                operation="x",
                resource="models",
                item_id=7,
                changes={},
                write=lambda: {"id": 7},
                observe=lambda: (_ for _ in ()).throw(
                    APIError("503", details={"status_code": 503})
                ),
            )
        self.assertEqual(caught.exception.code, "write_observation_failed")
        self.assertEqual(caught.exception.details["request_outcome"], "succeeded")

    def test_run_delete_before_write_validation_error_stays_not_sent(self) -> None:
        write_called = False

        def write() -> None:
            nonlocal write_called
            write_called = True

        def before_write() -> None:
            raise ValidationError(
                "scope drift",
                details={
                    "reason": "organization_mismatch",
                    "request_outcome": "not_sent",
                },
            )

        with self.assertRaises(ValidationError) as caught:
            run_delete(
                resource="route-targets",
                item_id=9,
                before_write=before_write,
                write=write,
                observe=lambda: {"deleted": True},
            )
        self.assertFalse(write_called)
        self.assertNotEqual(caught.exception.code, "write_outcome_unknown")
        self.assertEqual(caught.exception.details["reason"], "organization_mismatch")
        self.assertEqual(caught.exception.details["request_outcome"], "not_sent")
        self.assertEqual(caught.exception.data["request_outcome"], "not_sent")

    def test_run_delete_before_write_api_error_marks_not_sent(self) -> None:
        write_called = False

        def write() -> None:
            nonlocal write_called
            write_called = True

        with self.assertRaises(APIError) as caught:
            run_delete(
                resource="route-targets",
                item_id=9,
                before_write=lambda: (_ for _ in ()).throw(
                    APIError("precheck unavailable", details={"status_code": 503})
                ),
                write=write,
                observe=lambda: {"deleted": True},
            )
        self.assertFalse(write_called)
        self.assertEqual(caught.exception.details["phase"], "preflight")
        self.assertEqual(caught.exception.details["request_outcome"], "not_sent")
        self.assertEqual(caught.exception.data["request_outcome"], "not_sent")

    def test_run_creation_preflight_unexpected_failure_preserves_not_sent(
        self,
    ) -> None:
        for failure in (RuntimeError("boom"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__):
                write_called = False

                def write() -> None:
                    nonlocal write_called
                    write_called = True

                def preflight(exc=failure) -> None:
                    raise exc

                with self.assertRaises(APIError) as caught:
                    run_creation(
                        operation="routes create",
                        intent={"name": "chat"},
                        context={"server_url": "https://gpu.example"},
                        preflight=preflight,
                        write=write,
                        identify=lambda raw: raw,
                        observe=lambda item_id: {"id": item_id},
                        verify=lambda _obs, _created: True,
                    )
                self.assertFalse(write_called)
                self.assertEqual(caught.exception.code, "write_not_sent")
                self.assertEqual(caught.exception.details["phase"], "preflight")
                self.assertEqual(
                    caught.exception.details["request_outcome"], "not_sent"
                )
                self.assertEqual(caught.exception.data["phase"], "preflight")
                self.assertEqual(caught.exception.data["request_outcome"], "not_sent")
