"""Download diagnoses require failure evidence in a model-source context."""

import httpx
import pytest

from gpustack_ctl.runtime.runtime_evidence import analyze_runtime_evidence
from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.recovery_workflow_support import invoke

HCCL_TIMEOUT_NOTICE = (
    "INFO [platform.py:863] The timeout interval of the HCCL operator is 1836s. "
    "Timeout in seconds for execute_model RPC calls in multiprocessing must be "
    "greater than 1836s, Set VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000"
)


def _logs_service(text):
    class LogsService(RuntimeService):
        def handler(self, request):
            if request.url.path.endswith("/log-options"):
                self.calls.append(request)
                return httpx.Response(
                    200,
                    json={
                        "main_worker_id": 1,
                        "workers": [
                            {
                                "worker_id": 1,
                                "restarts": [
                                    {"previous": False, "containers": ["default"]}
                                ],
                            }
                        ],
                    },
                )
            if request.url.path.endswith("/logs"):
                self.calls.append(request)
                return httpx.Response(200, text=text)
            return super().handler(request)

    return LogsService()


@pytest.mark.parametrize("pretty", [False, True])
def test_hccl_timeout_configuration_is_not_a_download_failure(pretty):
    service = _logs_service(HCCL_TIMEOUT_NOTICE)
    code, result, stderr = invoke(
        service.client, ["models", "logs", "--id", "10"], pretty=pretty
    )
    assert code == 0, (result, stderr)
    if pretty:
        assert "download_network_failed" not in result
        assert "Check worker network" not in result
    else:
        analysis = result["data"]["analysis"]
        assert analysis["status"] == "insufficient_evidence"
        assert analysis["probable_causes"] == []
    assert all(request.method == "GET" for request in service.calls)


@pytest.mark.parametrize(
    "text",
    [
        HCCL_TIMEOUT_NOTICE,
        "INFO Model download timeout is configured to 300 seconds",
        "WARNING execute_model RPC calls timed out",
        "ERROR HCCL operator timed out after 1836s",
        "ERROR Runtime health check failed: connection refused",
    ],
)
def test_unrelated_or_configured_timeouts_do_not_imply_a_model_download_failure(text):
    result = analyze_runtime_evidence(
        log_text=text, selected_instance={"state": "running"}
    )
    assert "download_network_failed" not in {
        cause["code"] for cause in result["probable_causes"]
    }


@pytest.mark.parametrize(
    ("text", "instance"),
    [
        (
            "Model download failed: temporary failure in name resolution",
            {"state": "error"},
        ),
        ("INFO Model download failed: connection reset by peer", {"state": "running"}),
        ("huggingface_hub: httpx.ConnectTimeout", {"state": "error"}),
        ("modelscope download failed: SSL error", {"state": "error"}),
        ("httpx.ReadTimeout: timed out", {"state": "downloading"}),
        (
            "httpx.ConnectTimeout",
            {"state": "error", "state_message": "Failed to download model"},
        ),
    ],
)
def test_actual_model_source_network_failures_remain_visible(text, instance):
    result = analyze_runtime_evidence(log_text=text, selected_instance=instance)
    cause = next(
        item
        for item in result["probable_causes"]
        if item["code"] == "download_network_failed"
    )
    assert cause["confidence"] == "medium"
    assert any(item["text"] == text for item in cause["evidence"])


def test_irrelevant_failures_do_not_consume_the_download_evidence_limit():
    failure = "Model download failed: connection refused"
    result = analyze_runtime_evidence(
        log_text="\n".join(["WARNING execute_model RPC timed out"] * 5 + [failure]),
        selected_instance={"state": "error"},
    )
    cause = next(
        item
        for item in result["probable_causes"]
        if item["code"] == "download_network_failed"
    )
    assert cause["evidence"] == [{"source": "logs", "text": failure}]


@pytest.mark.slow
def test_hccl_notice_crosses_subprocess_and_http_without_download_diagnosis(tmp_path):
    with http_cli(tmp_path, _logs_service(HCCL_TIMEOUT_NOTICE)) as (service, cli, _):
        result = cli("models", "logs", "--id", "10")
    assert result["data"]["analysis"]["status"] == "insufficient_evidence"
    assert result["data"]["analysis"]["probable_causes"] == []
    assert all(request.method == "GET" for request in service.wire_calls)
