from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter
from gpustack_ctl.core.errors import APIError, CLIError, DependencyError
from gpustack_ctl.resources.write_workflow import run_write, write_error, write_outcome


@pytest.mark.parametrize(
    ("outcome", "code"),
    [
        ("not_sent", "write_not_sent"),
        ("failed", "remote_conflict"),
        ("unknown", "write_outcome_unknown"),
        ("succeeded", "write_observation_failed"),
    ],
)
def test_write_error_code_matches_recorded_outcome(outcome, code):
    cause = APIError(
        "recorded write outcome",
        code="remote_conflict",
        details={"request_outcome": outcome},
    )
    error = write_error(cause)
    assert error.details["request_outcome"] == outcome
    assert error.code == code


@pytest.mark.parametrize(
    ("status", "outcome"),
    [
        (400, "failed"),
        (409, "failed"),
        (429, "failed"),
        (408, "unknown"),
        (503, "unknown"),
    ],
)
def test_http_rejection_is_distinct_from_an_uncertain_response(status, outcome):
    error = APIError("remote", details={"status_code": status})
    assert write_outcome(error) == outcome


@pytest.mark.parametrize(
    "error", [TimeoutError(), KeyboardInterrupt(), DependencyError("missing")]
)
def test_opaque_callback_failure_does_not_prove_not_sent(error):
    assert write_outcome(error) == "unknown"
    assert write_error(error).code == "write_outcome_unknown"


@pytest.mark.parametrize("operation", ["create", "update", "delete", "request"])
def test_adapter_preparation_failure_proves_not_sent(operation):
    adapter = GPUStackAdapter(SimpleNamespace())
    with pytest.raises(DependencyError) as caught:
        if operation == "request":
            adapter.request("POST", "/v2/models")
        elif operation == "create":
            adapter.create_item("models", {}, resource_name="model")
        elif operation == "update":
            adapter.update_item("models", 1, {}, resource_name="model")
        else:
            adapter.delete_item("models", 1, resource_name="model")
    assert write_outcome(caught.value) == "not_sent"
    assert write_error(caught.value).code == "write_not_sent"


@pytest.mark.parametrize("operation", ["create", "update", "delete"])
@pytest.mark.parametrize(
    "error",
    [
        TimeoutError(),
        KeyboardInterrupt(),
        APIError("reject", details={"status_code": 409}),
    ],
)
def test_sdk_failures_retain_delivery_uncertainty_and_definitive_rejection(
    operation, error
):
    method = Mock(side_effect=error)
    adapter = GPUStackAdapter(
        SimpleNamespace(models=SimpleNamespace(**{operation: method}))
    )
    with pytest.raises(BaseException) as caught:
        if operation == "create":
            adapter.create_item("models", {}, resource_name="model")
        elif operation == "update":
            adapter.update_item_json("models", 1, {}, resource_name="model")
        else:
            adapter.delete_item("models", 1, resource_name="model")
    assert write_outcome(caught.value) == (
        "failed" if isinstance(error, APIError) else "unknown"
    )
    assert method.call_count == 1


def test_serialization_failure_happens_before_submission():
    method = Mock()
    adapter = GPUStackAdapter(SimpleNamespace(models=SimpleNamespace(create=method)))
    cyclic = {}
    cyclic["self"] = cyclic
    with pytest.raises(RecursionError) as caught:
        adapter.create_item("models", cyclic, resource_name="model")
    assert write_outcome(caught.value) == "not_sent"
    method.assert_not_called()


def test_one_attempt_cannot_supply_submission_evidence_for_another():
    with pytest.raises(DependencyError) as first:
        GPUStackAdapter(SimpleNamespace()).create_item(
            "models", {}, resource_name="model"
        )
    create = Mock(side_effect=TimeoutError)
    adapter = GPUStackAdapter(SimpleNamespace(models=SimpleNamespace(create=create)))
    with pytest.raises(CLIError) as second:
        adapter.create_item("models", {}, resource_name="model")
    assert write_outcome(first.value) == "not_sent"
    assert write_outcome(second.value) == "unknown"


def test_outer_attempt_preserves_inner_submission_fact():
    requests = []

    def handler(request):
        requests.append(request)
        raise httpx.ReadTimeout("response lost", request=request)

    with httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://gpu.example"
    ) as transport:
        adapter = GPUStackAdapter(
            SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport),
            )
        )
        with pytest.raises(CLIError) as caught:
            adapter.delete_item("models", 1, resource_name="model")
    assert len(requests) == 1
    assert requests[0].method == "DELETE"
    assert write_outcome(caught.value) == "unknown"


def test_read_failure_does_not_prove_a_write_was_not_sent():
    with pytest.raises(DependencyError) as caught:
        GPUStackAdapter(SimpleNamespace()).request("GET", "/v2/models")
    assert write_outcome(caught.value) == "unknown"


def test_successful_write_is_not_overturned_by_readback_rejection():
    rejection = APIError("readback forbidden", details={"status_code": 403})
    with pytest.raises(APIError) as caught:
        run_write(
            yes=True,
            url="https://gpu.example",
            operation="models update",
            resource="models",
            item_id=1,
            changes={},
            write=lambda: {"id": 1},
            observe=Mock(side_effect=rejection),
        )
    error = caught.value
    assert error.details["request_outcome"] == "succeeded"
    assert error.details["status_code"] == 403
    assert error.details["phase"] == "observe"
    assert error.code == "write_observation_failed"


def test_update_serialization_failure_preserves_not_sent_without_fallback():
    requests = []
    update = Mock()

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"id": 1})

    payload = {}
    payload["self"] = payload
    with httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://gpu.example"
    ) as transport:
        adapter = GPUStackAdapter(
            SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport),
                models=SimpleNamespace(update=update),
            )
        )
        with pytest.raises(APIError) as caught:
            run_write(
                yes=True,
                url="https://gpu.example",
                operation="models update",
                resource="models",
                item_id=1,
                changes={},
                write=lambda: adapter.update_item_json(
                    "models", 1, payload, resource_name="model"
                ),
            )
    assert requests == []
    update.assert_not_called()
    assert caught.value.code == "write_not_sent"
    assert caught.value.details["request_outcome"] == "not_sent"


@pytest.mark.parametrize("body", [b"not json", b"42"])
def test_update_invalid_response_is_not_a_preparation_failure(body):
    requests = []
    update = Mock()

    def handler(request):
        requests.append(request)
        return httpx.Response(200, content=body)

    with httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://gpu.example"
    ) as transport:
        adapter = GPUStackAdapter(
            SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport),
                models=SimpleNamespace(update=update),
            )
        )
        with pytest.raises(APIError) as caught:
            adapter.update_item_json("models", 1, {}, resource_name="model")
    assert len(requests) == 1
    assert requests[0].method == "PUT"
    update.assert_not_called()
    assert caught.value.code == "api_error"
    assert write_outcome(caught.value) == "unknown"


@pytest.mark.parametrize("failure_point", ["transport", "decode"])
def test_submitted_put_never_falls_back_to_sdk(failure_point):
    update = Mock()

    def handler(request):
        if failure_point == "transport":
            raise DependencyError(
                "transport failure", details={"missing_method": "late"}
            )
        response = httpx.Response(200, json={"id": 1})
        response.json = Mock(side_effect=DependencyError("decode failure"))
        return response

    with httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://gpu.example"
    ) as transport:
        adapter = GPUStackAdapter(
            SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport),
                models=SimpleNamespace(update=update),
            )
        )
        with pytest.raises(CLIError) as caught:
            adapter.update_item_json("models", 1, {}, resource_name="model")
    assert write_outcome(caught.value) == "unknown"
    update.assert_not_called()
