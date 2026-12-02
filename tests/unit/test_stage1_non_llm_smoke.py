"""Unit tests for non-LLM smoke protocols, category-aware access snippets, and org ID normalization."""

from __future__ import annotations

import copy
import json
import shlex
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.clients.gpustack_adapter import adapt_client
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import (
    APIError,
    DependencyError,
    UserActionRequiredError,
    ValidationError,
)
from gpustack_ctl.deploy.deployment_change import (
    apply_model_change_plan,
    build_restore_plan,
)
from gpustack_ctl.inference.inference_protocol import (
    parse_response,
    response_validation_details,
)
from gpustack_ctl.inference.inference_smoke import (
    run_inference_smoke,
    select_smoke_protocol,
)
from gpustack_ctl.models.configuration_snapshot import create_snapshot
from gpustack_ctl.models.restoration_verification import verify_restoration
from gpustack_ctl.output import emit
from gpustack_ctl.resources.access_management import (
    AccessShowOptions,
    create_route_access,
    require_api_key_write_scope,
    revoke_api_key,
    show_route_access,
    validate_created_key,
)
from gpustack_ctl.runtime.instance_rollout import (
    execute_rollout,
    prepare_rollout,
    verify_rollout_runtime,
)
from tests.unit.rollout_support import Service, deletions, execute
from tests.unit.test_access_management import FakeClient


def _smoke_client(handler):
    transport = httpx.MockTransport(handler)
    sync_client = httpx.Client(base_url="http://gpu.example", transport=transport)
    return SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: sync_client),
        inference_client_factory=lambda: httpx.AsyncClient(
            base_url="http://gpu.example",
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ),
    )


def _route_list_response(request: httpx.Request, route: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "items": [route],
            "pagination": {"page": 1, "perPage": 200, "totalPage": 1, "total": 1},
        },
        request=request,
    )


@pytest.mark.parametrize(
    "category, expected_protocol, expected_path, expected_finish_reason, response_json, expected_excerpt, expected_summary",
    [
        (
            "embedding",
            "embeddings",
            "/v1/embeddings",
            "embedding",
            {
                "data": [
                    {"embedding": [0.1, 0.2, 0.3]},
                    {"embedding": [0.4, 0.5, 0.6]},
                ],
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
            "embedding_dim=3",
            {
                "protocol": "embeddings",
                "vector_count": 2,
                "embedding_dimensions": 3,
            },
        ),
        (
            " Embedding ",
            "embeddings",
            "/v1/embeddings",
            "embedding",
            {
                "error": None,
                "data": [{"embedding": "AAAA"}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
            "embedding_base64_len=4",
            {
                "protocol": "embeddings",
                "vector_count": 1,
                "embedding_dimensions": None,
            },
        ),
        (
            "reranker",
            "rerank",
            "/v1/rerank",
            "rerank",
            {
                "results": [
                    {"index": 1, "relevance_score": 0.92},
                    {"index": 0, "relevance_score": 0.15},
                ],
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            },
            "top_index=1 relevance_score=0.92",
            {
                "protocol": "rerank",
                "result_count": 2,
                "top_relevance_score": 0.92,
            },
        ),
        (
            "decision",
            "decision",
            "/v1/systemone",
            "decision",
            {
                "answers": {
                    "model_selection": {
                        "choice": "candidate-fast",
                        "confidence": 0.88,
                        "probabilities": {
                            "candidate-fast": 0.88,
                            "candidate-deep": 0.12,
                        },
                    }
                },
                "usage": {"total_tokens": 12},
            },
            "choice=candidate-fast confidence=0.88",
            {
                "protocol": "decision",
                "choice": "candidate-fast",
                "confidence": 0.88,
            },
        ),
    ],
)
def test_smoke_non_llm_categories_send_expected_protocol_and_summary(
    category,
    expected_protocol,
    expected_path,
    expected_finish_reason,
    response_json,
    expected_excerpt,
    expected_summary,
):
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _route_list_response(
                request,
                {
                    "id": 11,
                    "name": "non-llm",
                    "effective_name": "team/non-llm",
                    "categories": [category],
                    "ready_targets": 1,
                    "targets": 1,
                },
            )
        posts.append(request)
        assert request.url.path == expected_path
        payload = json.loads(request.content)
        if expected_protocol == "embeddings":
            assert payload == {"model": "team/non-llm", "input": "hello"}
        elif expected_protocol == "rerank":
            assert payload == {
                "model": "team/non-llm",
                "query": "hello",
                "documents": ["hello"],
            }
        else:
            assert payload == {
                "model": "team/non-llm",
                "state": "hello",
                "questions": {
                    "model_selection": {
                        "type": "choice",
                        "instructions": (
                            "Select the candidate model best suited for the request."
                        ),
                        "criteria": {
                            "candidate-fast": (
                                "Fast general assistant with low latency and shorter reasoning."
                            ),
                            "candidate-deep": (
                                "Thorough analytical assistant with stronger reasoning and higher latency."
                            ),
                        },
                    }
                },
            }
            assert isinstance(payload["state"], str)
            assert "candidates" not in payload["questions"]["model_selection"]
        return httpx.Response(200, json=response_json, request=request)

    result, warnings = run_inference_smoke(
        _smoke_client(handler),
        management_base_url="http://gpu.example",
        route_name="non-llm",
        api_key="scoped-secret",
        prompt="hello",
        max_tokens=64,
    )

    assert len(posts) == 1
    assert warnings == []
    assert result["smoke_success"] is True
    assert result["request_count"] == 1
    assert result["protocol"] == expected_protocol
    assert result["endpoint"] == f"http://gpu.example{expected_path}"
    assert result["finish_reason"] == expected_finish_reason
    assert result["response_excerpt"] == expected_excerpt
    assert result["protocol_summary"] == expected_summary
    assert result["request_limits"]["max_tokens"] is None
    assert result["route"]["categories"] == [category.strip()]
    assert "scoped-secret" not in json.dumps(result)


def test_smoke_decision_redacts_api_key_in_protocol_summary_and_excerpt():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _route_list_response(
                request,
                {
                    "id": 12,
                    "name": "decide",
                    "effective_name": "decide",
                    "categories": ["decision"],
                    "ready_targets": 1,
                    "targets": 1,
                },
            )
        return httpx.Response(
            200,
            json={
                "answers": {
                    "model_selection": {
                        "choice": "prefix-secret-token-suffix",
                        "confidence": 0.9,
                        "probabilities": {"prefix-secret-token-suffix": 0.9},
                    }
                }
            },
            request=request,
        )

    result, _ = run_inference_smoke(
        _smoke_client(handler),
        management_base_url="http://gpu.example",
        route_name="decide",
        api_key="secret-token",
    )

    assert result["protocol_summary"]["choice"] == "prefix-[REDACTED]-suffix"
    assert "secret-token" not in result["response_excerpt"]
    assert "secret-token" not in json.dumps(result)


@pytest.mark.parametrize(
    "categories", [[], None, ["llm"], ["LLM"], ["unknown"], ["UNKNOWN"]]
)
def test_smoke_llm_and_unknown_categories_use_chat_completions(categories):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _route_list_response(
                request,
                {
                    "id": 14,
                    "name": "chat-route",
                    "effective_name": "chat-route",
                    "categories": categories,
                    "ready_targets": 1,
                    "targets": 1,
                },
            )
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]},
            request=request,
        )

    result, _ = run_inference_smoke(
        _smoke_client(handler),
        management_base_url="http://gpu.example",
        route_name="chat-route",
        api_key="scoped-secret",
        max_tokens=16,
    )

    assert result["protocol"] == "chat_completions"
    assert result["request_limits"]["max_tokens"] == 16
    assert "protocol_summary" not in result


def test_select_smoke_protocol_reads_raw_categories_fallback():
    route = {"id": 1, "raw": {"categories": [" ", "  RERANKER "]}}
    assert select_smoke_protocol(route, {"route_id": 1}) == "rerank"
    assert (
        select_smoke_protocol({"categories": "embedding"}, {"route_id": 1})
        == "chat_completions"
    )


def test_smoke_cli_supports_non_llm_json_and_pretty(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _route_list_response(
                request,
                {
                    "id": 15,
                    "name": "embed-cli",
                    "effective_name": "embed-cli",
                    "categories": ["embedding"],
                    "ready_targets": 1,
                    "targets": 1,
                },
            )
        return httpx.Response(
            200,
            json={"data": [{"embedding": [0.5, 0.25]}], "usage": {"total_tokens": 3}},
            request=request,
        )

    monkeypatch.setenv("GPUSTACK_INFERENCE_API_KEY", "scoped-cli-secret")
    for output_flag in (["--output", "json"], ["--pretty"]):
        client = _smoke_client(handler)
        stdout, stderr = StringIO(), StringIO()
        with (
            patch(
                "gpustack_ctl.core.context.load_settings",
                return_value=Settings("http://gpu.example", "mgmt-key"),
            ),
            patch("gpustack_ctl.core.context.build_client", return_value=client),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(["models", "smoke", "embed-cli", *output_flag])
        assert code == 0, stderr.getvalue()
        if output_flag == ["--output", "json"]:
            payload = json.loads(stdout.getvalue())
            assert payload["data"]["protocol"] == "embeddings"
            assert payload["data"]["protocol_summary"]["embedding_dimensions"] == 2
        else:
            assert "finish_reason: embedding" in stdout.getvalue()
            assert "embedding_dim=2" in stdout.getvalue()


@pytest.mark.parametrize(
    "category, expected_protocol",
    [("embedding", "embeddings"), ("reranker", "rerank"), ("decision", "decision")],
)
def test_smoke_rejects_stream_on_non_chat_categories_before_inference(
    category, expected_protocol
):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.method == "GET":
            return _route_list_response(
                request,
                {
                    "id": 21,
                    "name": "non-chat",
                    "effective_name": "non-chat",
                    "categories": [category],
                    "ready_targets": 1,
                    "targets": 1,
                },
            )
        raise AssertionError(
            "No inference request should be sent for unsupported --stream"
        )

    with pytest.raises(ValidationError) as caught:
        run_inference_smoke(
            _smoke_client(handler),
            management_base_url="http://gpu.example",
            route_name="non-chat",
            api_key="scoped-secret",
            stream=True,
        )

    assert caught.value.message == (
        f"--stream is only supported for chat_completions smoke routes, not {expected_protocol}; inference smoke was not sent."
    )
    assert caught.value.details == {
        "reason": "stream_unsupported_for_category",
        "protocol": expected_protocol,
        "categories": [category],
        "request_count": 0,
        "remote_consumption_unknown": False,
        "route": {
            "route_id": 21,
            "route_name": "non-chat",
            "requested_route": "non-chat",
            "effective_model_name": "non-chat",
            "identity_verified": True,
            "ready_targets": 1,
            "target_count": 1,
            "categories": [category],
        },
    }
    assert all(req.method == "GET" for req in calls)


@pytest.mark.parametrize("category", ["image", "speech_to_text", "text_to_speech"])
def test_smoke_rejects_unsupported_categories_with_zero_requests(category):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.method == "GET":
            return _route_list_response(
                request,
                {
                    "id": 22,
                    "name": "media-route",
                    "effective_name": "media-route",
                    "categories": [category],
                    "ready_targets": 1,
                    "targets": 1,
                },
            )
        raise AssertionError(
            "No inference request should be sent for unsupported category"
        )

    with pytest.raises(ValidationError) as caught:
        run_inference_smoke(
            _smoke_client(handler),
            management_base_url="http://gpu.example",
            route_name="media-route",
            api_key="scoped-secret",
        )

    assert caught.value.message == (
        f"Route category {category} is not supported by inference smoke; inference smoke was not sent."
    )
    assert caught.value.details == {
        "reason": "unsupported_route_category",
        "categories": [category],
        "supported_categories": ["llm", "embedding", "reranker", "decision"],
        "request_count": 0,
        "remote_consumption_unknown": False,
        "route": {
            "route_id": 22,
            "route_name": "media-route",
            "requested_route": "media-route",
            "effective_model_name": "media-route",
            "identity_verified": True,
            "ready_targets": 1,
            "target_count": 1,
            "categories": [category],
        },
    }
    assert all(req.method == "GET" for req in calls)


@pytest.mark.parametrize(
    "category, body_json, expected_reason",
    [
        (
            "embedding",
            {"error": {"message": "fail"}, "data": [{"embedding": [0.1]}]},
            "invalid_embedding_response",
        ),
        ("embedding", {"data": []}, "invalid_embedding_response"),
        ("embedding", {"data": ["not-a-dict"]}, "invalid_embedding_response"),
        ("embedding", {"data": [{"embedding": []}]}, "invalid_embedding_response"),
        ("embedding", {"data": [{"embedding": [True]}]}, "invalid_embedding_response"),
        ("embedding", {"data": [{"embedding": "   "}]}, "invalid_embedding_response"),
        (
            "reranker",
            {
                "error": {"message": "fail"},
                "results": [{"index": 0, "relevance_score": 0.5}],
            },
            "invalid_rerank_response",
        ),
        ("reranker", {"results": []}, "invalid_rerank_response"),
        (
            "reranker",
            {"results": [{"index": True, "relevance_score": 0.5}]},
            "invalid_rerank_response",
        ),
        (
            "reranker",
            {"results": [{"index": 0.0, "relevance_score": 0.5}]},
            "invalid_rerank_response",
        ),
        (
            "reranker",
            {"results": [{"index": 0, "relevance_score": False}]},
            "invalid_rerank_response",
        ),
        (
            "reranker",
            {"results": [{"index": 0, "relevance_score": "0.5"}]},
            "invalid_rerank_response",
        ),
        (
            "decision",
            {
                "error": {"message": "fail"},
                "answers": {
                    "model_selection": {
                        "choice": "a",
                        "confidence": 0.5,
                        "probabilities": {"a": 0.5},
                    }
                },
            },
            "invalid_decision_response",
        ),
        ("decision", {"answers": {}}, "invalid_decision_response"),
        (
            "decision",
            {
                "answers": {
                    "model_selection": {
                        "choice": "  ",
                        "confidence": 0.5,
                        "probabilities": {"a": 0.5},
                    }
                }
            },
            "invalid_decision_response",
        ),
        (
            "decision",
            {
                "answers": {
                    "model_selection": {
                        "choice": "a",
                        "confidence": True,
                        "probabilities": {"a": 0.5},
                    }
                }
            },
            "invalid_decision_response",
        ),
        (
            "decision",
            {
                "answers": {
                    "model_selection": {
                        "choice": "a",
                        "confidence": 0.5,
                        "probabilities": {},
                    }
                }
            },
            "invalid_decision_response",
        ),
    ],
)
def test_smoke_rejects_malformed_non_llm_responses(
    category, body_json, expected_reason
):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _route_list_response(
                request,
                {
                    "id": 30,
                    "name": "bad-resp",
                    "effective_name": "bad-resp",
                    "categories": [category],
                    "ready_targets": 1,
                    "targets": 1,
                },
            )
        return httpx.Response(200, json=body_json, request=request)

    with pytest.raises(APIError) as caught:
        run_inference_smoke(
            _smoke_client(handler),
            management_base_url="http://gpu.example",
            route_name="bad-resp",
            api_key="scoped-secret",
        )

    details = caught.value.details
    assert details["request_count"] == 1
    assert details["remote_consumption_unknown"] is False
    assert details["execution"]["response_complete"] is True
    assert details["remote_error"]["validation_reason"] == expected_reason
    assert details["remote_error"]["status_code"] == 200


@pytest.mark.parametrize(
    "protocol, payload, expected_reason",
    [
        (
            "embeddings",
            {"data": [{"embedding": [float("nan")]}]},
            "invalid_embedding_response",
        ),
        (
            "rerank",
            {"results": [{"index": 0, "relevance_score": float("inf")}]},
            "invalid_rerank_response",
        ),
        (
            "decision",
            {
                "answers": {
                    "model_selection": {
                        "choice": "a",
                        "confidence": float("nan"),
                        "probabilities": {"a": 0.5},
                    }
                }
            },
            "invalid_decision_response",
        ),
    ],
)
def test_parse_response_rejects_non_finite_numbers(protocol, payload, expected_reason):
    response = SimpleNamespace(status_code=200, json=lambda: payload)
    with pytest.raises(APIError) as caught:
        parse_response(response, stream=False, protocol=protocol)
    assert caught.value.details["validation_reason"] == expected_reason
    assert response_validation_details(caught.value.details) == {
        "validation_reason": expected_reason
    }


@pytest.mark.parametrize(
    "category, expected_path, expected_protocol, response_json",
    [
        (
            "embedding",
            "/v1/embeddings",
            "embeddings",
            {"data": [{"embedding": [0.1, 0.2]}], "usage": {"total_tokens": 2}},
        ),
        (
            "reranker",
            "/v1/rerank",
            "rerank",
            {"results": [{"index": 0, "relevance_score": 0.85}]},
        ),
        (
            "decision",
            "/v1/systemone",
            "decision",
            {
                "answers": {
                    "model_selection": {
                        "choice": "candidate-fast",
                        "confidence": 0.91,
                        "probabilities": {
                            "candidate-fast": 0.91,
                            "candidate-deep": 0.09,
                        },
                    }
                }
            },
        ),
    ],
)
def test_rollout_and_runtime_smoke_support_non_llm_categories(
    tmp_path, category, expected_path, expected_protocol, response_json
):
    service = Service()
    service.model["categories"] = [category]
    base_handler = service.handler
    inference_paths: list[str] = []

    def category_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == expected_path:
            service.calls.append(request)
            inference_paths.append(request.url.path)
            assert request.headers["authorization"] == "Bearer scoped-test"
            if expected_protocol == "decision":
                sent = json.loads(request.content)
                assert isinstance(sent["state"], str) and sent["state"].strip()
                ms = sent["questions"]["model_selection"]
                assert ms["type"] == "choice"
                assert isinstance(ms["criteria"], dict) and len(ms["criteria"]) == 2
                assert "candidates" not in ms
            return httpx.Response(200, json=response_json, request=request)
        response = base_handler(request)
        if request.url.path in {"/v2/model-routes", "/v2/model-routes/7"}:
            payload = json.loads(response.content)
            if "items" in payload:
                for item in payload["items"]:
                    item["categories"] = [category]
            else:
                payload["categories"] = [category]
            return httpx.Response(response.status_code, json=payload, request=request)
        return response

    service.handler = category_handler
    service.http = httpx.Client(
        base_url=str(service.http.base_url),
        headers={"Authorization": "Bearer management-test"},
        transport=httpx.MockTransport(category_handler),
    )
    service.client = SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: service.http),
        inference_client_factory=lambda: httpx.AsyncClient(
            base_url=str(service.http.base_url),
            transport=httpx.MockTransport(category_handler),
        ),
    )

    plan, applied, path = service.prepare(tmp_path)
    service.journal = path
    rollout_report = execute_rollout(
        service.client,
        path=str(path),
        inference_api_key="scoped-test",
        confirmed=True,
        allow_downtime=True,
    )
    assert rollout_report["rollout"]["phase"] == "complete"
    assert rollout_report["smoke"]["protocol"] == expected_protocol
    assert rollout_report["smoke"]["endpoint"].endswith(expected_path)
    assert rollout_report["inference_requests"] == 1
    assert deletions(service) == ["/v2/model-instances/20"]

    runtime_evidence = verify_rollout_runtime(
        service.client, path=str(path), plan=plan, applied_result=applied
    )
    assert runtime_evidence["status"] == "matched"

    smoke_report, _ = run_inference_smoke(
        service.client,
        management_base_url=str(service.http.base_url),
        route_name="team/demo",
        expected_route_id=7,
        api_key="scoped-test",
    )
    assert smoke_report["smoke_success"] is True
    assert smoke_report["protocol"] == expected_protocol
    assert inference_paths == [expected_path, expected_path]


@pytest.mark.parametrize(
    "categories, expected_protocol, expected_path, expected_content_type",
    [
        ([], "chat_completions", "/v1/chat/completions", "application/json"),
        (["llm"], "chat_completions", "/v1/chat/completions", "application/json"),
        (["unknown"], "chat_completions", "/v1/chat/completions", "application/json"),
        (["embedding"], "embeddings", "/v1/embeddings", "application/json"),
        (["reranker"], "rerank", "/v1/rerank", "application/json"),
        (["decision"], "decision", "/v1/systemone", "application/json"),
        (["image"], "image", "/v1/images/generations", "application/json"),
        (["text_to_speech"], "text_to_speech", "/v1/audio/speech", "application/json"),
        (
            ["speech_to_text"],
            "speech_to_text",
            "/v1/audio/transcriptions",
            "multipart/form-data",
        ),
    ],
)
def test_access_show_and_create_emit_category_aware_snippets_and_pretty_curl(
    categories, expected_protocol, expected_path, expected_content_type
):
    route_item = {
        "id": 401,
        "name": "qwen-main",
        "effective_name": "team-a/qwen-main",
        "targets": 1,
        "ready_targets": 1,
        "access_policy": "org",
        "owner_principal_id": 9,
        "categories": categories,
    }
    client = FakeClient(routes_payload={"items": [route_item]})

    shown, show_warnings = show_route_access(
        client,
        management_base_url="https://gpustack.example.com",
        options=AccessShowOptions(route_name="qwen-main", api_key_value="gsk_inline"),
    )
    assert show_warnings == []
    assert shown["route"]["categories"] == categories
    assert shown["snippets"]["openai"] == {
        "base_url": "https://gpustack.example.com/v1",
        "api_key": "gsk_inline",
        "model": "team-a/qwen-main",
    }
    assert shown["snippets"]["openclaw"] == {
        "api_base_url": "https://gpustack.example.com/v1",
        "api_key": "gsk_inline",
        "model_id": "team-a/qwen-main",
    }
    example = shown["snippets"]["endpoint_example"]
    assert example["protocol"] == expected_protocol
    assert example["method"] == "POST"
    assert example["url"] == f"https://gpustack.example.com{expected_path}"
    assert example["content_type"] == expected_content_type

    created, create_warnings = create_route_access(
        client,
        management_base_url="https://gpustack.example.com",
        route_name="qwen-main",
    )
    assert create_warnings == []
    assert created["snippets"]["endpoint_example"]["url"] == example["url"]

    stream = StringIO()
    emit(
        {
            "ok": True,
            "summary": "Generated access info.",
            "data": created,
            "warnings": [],
            "meta": {"command": "gpustackctl access create"},
        },
        pretty=True,
        stream=stream,
    )
    pretty_text = stream.getvalue()
    curl_line = next(
        line.strip()
        for line in pretty_text.splitlines()
        if line.strip().startswith("curl ")
    )
    tokens = shlex.split(curl_line)
    assert tokens[0] == "curl"
    assert f"https://gpustack.example.com{expected_path}" in tokens
    if expected_content_type == "multipart/form-data":
        assert "-F" in tokens
        assert "-d" not in tokens
        assert "model=team-a/qwen-main" in tokens
        assert any(tok.startswith("file=@") for tok in tokens)
    else:
        assert "-d" in tokens
        body = json.loads(tokens[tokens.index("-d") + 1])
        assert body["model"] == "team-a/qwen-main"
        if expected_protocol == "decision":
            assert body == example["body"]
            assert isinstance(body["state"], str) and body["state"].strip()
            ms = body["questions"]["model_selection"]
            assert ms["type"] == "choice"
            assert isinstance(ms["instructions"], str) and ms["instructions"].strip()
            assert isinstance(ms["criteria"], dict) and len(ms["criteria"]) == 2
            assert all(
                isinstance(key, str)
                and key.strip()
                and isinstance(desc, str)
                and desc.strip()
                for key, desc in ms["criteria"].items()
            )
            assert "candidates" not in ms


def test_access_management_normalizes_zero_padded_organization_id():
    matching_client = FakeClient(
        headers={"X-Organization-Id": "0012"},
        api_key_payload={
            "id": 501,
            "name": "gpustack-route-qwen-main",
            "description": "Scoped inference API key",
            "value": "gsk_org_12",
            "masked_value": "gsk_****",
            "scope": ["inference"],
            "allowed_model_names": ["team-a/qwen-main"],
            "owner_principal_id": 12,
            "created_at": "2026-05-18T10:00:00Z",
            "updated_at": "2026-05-18T10:00:00Z",
            "expires_at": None,
        },
    )
    created, warnings = create_route_access(
        matching_client,
        management_base_url="https://gpustack.example.com",
        route_name="qwen-main",
    )
    assert warnings == []
    assert created["api_key"]["value"] == "gsk_org_12"

    revoked, _ = revoke_api_key(matching_client, api_key_id=501)
    assert revoked["revoked"] is True
    assert matching_client.http.deleted_api_key_ids == [501]

    # Non-matching zero-padded org ID still fails closed and cleans up on create.
    mismatch_client = FakeClient(
        headers={"X-Organization-Id": "0013"},
        api_key_payload=copy.deepcopy(matching_client.api_key_payload),
    )
    with pytest.raises(DependencyError) as create_err:
        create_route_access(
            mismatch_client,
            management_base_url="https://gpustack.example.com",
            route_name="qwen-main",
        )
    assert create_err.value.details["reason"] == "api_key_organization_mismatch"
    assert mismatch_client.http.deleted_api_key_ids == [501]

    mismatch_revoke_client = FakeClient(
        headers={"X-Organization-Id": "0013"},
        api_key_payload=copy.deepcopy(matching_client.api_key_payload),
    )
    with pytest.raises(ValidationError) as revoke_err:
        revoke_api_key(mismatch_revoke_client, api_key_id=501)
    assert revoke_err.value.details["reason"] == "organization_mismatch"
    assert revoke_err.value.details["request_outcome"] == "not_sent"
    assert mismatch_revoke_client.http.deleted_api_key_ids == []

    # Direct helper checks for zero-padded match and strict type guard.
    assert (
        validate_created_key(
            {
                "id": 1,
                "scope": ["inference"],
                "allowed_model_names": ["m"],
                "owner_principal_id": 12,
                "value": "secret",
            },
            {"scope": ["inference"], "allowed_model_names": ["m"]},
            expected_owner_principal_id="0012",
        )
        == "secret"
    )
    matching_scope_client = FakeClient(
        headers={"X-Organization-Id": "0012"},
        api_key_payload=copy.deepcopy(matching_client.api_key_payload),
    )
    require_api_key_write_scope(adapt_client(matching_scope_client), 501)


def _configure_non_llm_service(
    category: str, expected_path: str, response_json: dict
) -> Service:
    service = Service()
    service.model["categories"] = [category]
    base_handler = service.handler

    def category_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == expected_path:
            service.calls.append(request)
            assert request.headers["authorization"] == "Bearer scoped-test"
            return httpx.Response(200, json=response_json, request=request)
        response = base_handler(request)
        if request.url.path in {"/v2/model-routes", "/v2/model-routes/7"}:
            payload = json.loads(response.content)
            if "items" in payload:
                for item in payload["items"]:
                    item["categories"] = [category]
            else:
                payload["categories"] = [category]
            return httpx.Response(response.status_code, json=payload, request=request)
        return response

    service.handler = category_handler
    service.http = httpx.Client(
        base_url=str(service.http.base_url),
        headers={"Authorization": "Bearer management-test"},
        transport=httpx.MockTransport(category_handler),
    )
    service.client = SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: service.http),
        inference_client_factory=lambda: httpx.AsyncClient(
            base_url=str(service.http.base_url),
            transport=httpx.MockTransport(category_handler),
        ),
    )
    return service


@pytest.mark.parametrize(
    "category, expected_protocol, expected_path, response_json",
    [
        (
            "embedding",
            "embeddings",
            "/v1/embeddings",
            {"data": [{"embedding": [0.1, 0.2]}], "usage": {"total_tokens": 2}},
        ),
        (
            "reranker",
            "rerank",
            "/v1/rerank",
            {"results": [{"index": 0, "relevance_score": 0.85}]},
        ),
        (
            "decision",
            "decision",
            "/v1/systemone",
            {
                "answers": {
                    "model_selection": {
                        "choice": "candidate-fast",
                        "confidence": 0.91,
                        "probabilities": {
                            "candidate-fast": 0.91,
                            "candidate-deep": 0.09,
                        },
                    }
                }
            },
        ),
    ],
)
def test_verify_restoration_accepts_matching_non_llm_smoke_endpoints(
    tmp_path, category, expected_protocol, expected_path, response_json
):
    service = _configure_non_llm_service(category, expected_path, response_json)
    snapshot_path = tmp_path / "snapshot.json"
    create_snapshot(
        service.client,
        route_name="demo",
        model_id=10,
        server_url="https://gpu.example",
        organization_id=None,
        path=str(snapshot_path),
    )
    service.model["env"] = {"OMP_NUM_THREADS": "4"}
    plan, _ = build_restore_plan(
        service.client,
        snapshot_path=str(snapshot_path),
        server_url="https://gpu.example",
        organization_id=None,
    )
    applied, _ = apply_model_change_plan(service.client, plan=plan, confirmed=True)
    rollout_file = tmp_path / "rollout.json"
    prepare_rollout(
        service.client,
        plan=plan,
        applied_result=applied,
        path=str(rollout_file),
        purpose="recovery",
        snapshot_path=str(snapshot_path),
    )
    service.journal = rollout_file
    execute(service, rollout_file)
    service.calls.clear()

    result, warnings = verify_restoration(
        service.client,
        plan=plan,
        applied_result=applied,
        management_base_url="https://gpu.example",
        inference_api_key="scoped-test",
        rollout_file=str(rollout_file),
        allow_model_change=True,
    )

    assert warnings == []
    assert result["restore_success"] is True
    assert result["smoke"]["protocol"] == expected_protocol
    assert result["smoke"]["endpoint"] == f"https://gpu.example{expected_path}"
    assert [r.url.path for r in service.calls if r.method == "POST"] == [expected_path]


@pytest.mark.parametrize(
    "smoke_protocol, smoke_endpoint",
    [
        ("embeddings", "https://gpu.example/v1/chat/completions"),
        ("rerank", "https://gpu.example/v1/embeddings"),
        ("decision", "https://gpu.example/v1/rerank"),
        ("chat_completions", "https://gpu.example/v1/embeddings"),
        ("unsupported_protocol", "https://gpu.example/v1/embeddings"),
        (None, "https://gpu.example/v1/embeddings"),
    ],
)
def test_verify_restoration_rejects_protocol_endpoint_mismatch(
    tmp_path, smoke_protocol, smoke_endpoint
):
    service = Service()
    plan, applied, rollout_file = service.prepare(tmp_path)
    execute(service, rollout_file)
    readiness = {
        "model": {"id": 10},
        "route": {"route_id": 7},
        "wait": {"completed": True},
        "identity": plan["target_identity"],
    }
    smoke_payload = {
        "smoke_success": True,
        "request_count": 1,
        "route": {"route_id": 7, "identity_verified": True},
        "model": "team/demo",
        "endpoint": smoke_endpoint,
    }
    if smoke_protocol is not None:
        smoke_payload["protocol"] = smoke_protocol

    with (
        patch(
            "gpustack_ctl.deploy.deployment_readiness.wait_for_existing_model_readiness",
            return_value=(readiness, []),
        ),
        patch(
            "gpustack_ctl.inference.inference_smoke.run_inference_smoke",
            return_value=(smoke_payload, []),
        ),
        pytest.raises(UserActionRequiredError) as caught,
    ):
        verify_restoration(
            service.client,
            plan=plan,
            applied_result=applied,
            management_base_url="https://gpu.example",
            inference_api_key="scoped-test",
            rollout_file=str(rollout_file),
            allow_model_change=True,
        )

    assert caught.value.details["reason"] == "restore_smoke_unverified"
    assert caught.value.details["status"] == "unknown"
