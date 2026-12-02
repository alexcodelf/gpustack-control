"""Log samples say when the requested tail may have cut earlier lines."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from tests.unit.recovery_workflow_support import invoke


def _client(log_text: str):
    records = []

    def handler(request):
        path = request.url.path
        if path.endswith("/models/42"):
            return httpx.Response(200, json={"id": 42, "name": "demo", "replicas": 1})
        if path.endswith("/model-instances"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 7,
                            "model_id": 42,
                            "worker_id": 1,
                            "worker_name": "worker-a",
                            "state": "running",
                            "restart_count": 0,
                            "port": 40000,
                            "created_at": "2026-11-01T00:00:00Z",
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if path.endswith("/log-options"):
            return httpx.Response(
                200,
                json={
                    "main_worker_id": 1,
                    "workers": [
                        {
                            "worker_id": 1,
                            "name": "worker-a",
                            "error": None,
                            "restarts": [
                                {
                                    "containers": ["demo-run-0"],
                                    "previous": False,
                                    "started_at": "2026-11-01T00:00:00Z",
                                }
                            ],
                        }
                    ],
                },
            )
        if path.endswith("/logs"):
            records.append(dict(request.url.params))
            return httpx.Response(200, text=log_text)
        return httpx.Response(404, json={})

    http = httpx.Client(
        base_url="https://example.test/v2/",
        transport=httpx.MockTransport(handler),
    )
    client = SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
    return client, records


SAMPLE = "\n".join(f"line {i}" for i in range(300))


def _run(*args, log_text=SAMPLE):
    client, records = _client(log_text)
    code, result, stderr = invoke(client, ["models", "logs", "--id", "42", *args])
    return code, result, stderr, records


def _codes(result):
    return [w["code"] for w in result["warnings"]]


def test_tail_of_all_is_forwarded_as_minus_one():
    code, result, stderr, records = _run("--tail", "-1")
    assert code == 0, (result, stderr)
    assert records and records[0]["tail"] == "-1"
    assert "log_sample_may_be_truncated" not in _codes(result)


def test_sample_at_the_requested_limit_reports_possible_truncation():
    code, result, stderr, _ = _run("--tail", "200")
    assert code == 0, (result, stderr)
    assert "log_sample_may_be_truncated" in _codes(result)
    assert result["data"]["logs"]["line_count"] >= 200


def test_exact_tail_limit_does_not_claim_earlier_lines_were_omitted():
    code, result, stderr, _ = _run("--tail", "300")
    assert code == 0, (result, stderr)
    assert result["data"]["logs"]["line_count"] == 300
    warning = next(
        w for w in result["warnings"] if w["code"] == "log_sample_may_be_truncated"
    )
    assert "may" in warning["message"]
    assert "earlier lines were not read" not in warning["message"]


def test_larger_tail_than_the_sample_reports_no_truncation():
    code, result, stderr, records = _run("--tail", "400")
    assert code == 0, (result, stderr)
    assert records[0]["tail"] == "400"
    assert "log_sample_may_be_truncated" not in _codes(result)


@pytest.mark.parametrize("tail", ["0", "-2"])
def test_zero_and_other_negatives_are_rejected_before_reading(tail):
    code, result, stderr, records = _run("--tail", tail)
    assert code != 0
    assert "positive integer or -1" in (result.get("summary") or stderr)
    assert records == []
