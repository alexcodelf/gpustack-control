"""Unit tests for Issue #48 read-only model discovery subcommands."""

from __future__ import annotations

import argparse
import ast
import json
import shlex
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import jsonschema
import pytest
from gpustack.schemas.model_routes import ModelRoutePublic
from gpustack.schemas.model_sets import DraftModel, ModelSetPublic, ModelSpec
from gpustack.server.pd_mode_catalog import get_pd_modes
from gpustack.server.pd_mode_resolver import resolve_pd_mode

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.core.cli_schema import (
    GLOBAL_OPTION_DESTS,
    classify_side_effect,
    extract_parser_schema,
)
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import APIError, ArgumentError
from gpustack_ctl.models.model_discovery import (
    discover_catalog,
    discover_draft_models,
    discover_my_models,
    discover_pd_modes,
)
from gpustack_ctl.output import emit

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
SRC_PKG = ROOT / "src" / "gpustack_ctl"

DISCOVERY_COMMANDS = (
    "models catalog",
    "models pd-modes",
    "models draft-models",
    "models my-models",
)


def _mock_client(
    handler,
    *,
    base_url: str = "https://gpustack.example/v2",
) -> tuple[SimpleNamespace, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    http = httpx.Client(
        base_url=base_url,
        transport=httpx.MockTransport(wrapped),
    )
    client = SimpleNamespace(
        base_url=base_url,
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
    )
    return client, requests


def _uncalled_client() -> tuple[SimpleNamespace, list[httpx.Request]]:
    def fail(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected HTTP call: {request.method} {request.url}")

    return _mock_client(fail)


def _run_main(argv: list[str], client: SimpleNamespace) -> tuple[int, str, str]:
    stdout = StringIO()
    stderr = StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("https://gpustack.example", "mgmt-secret"),
        ),
        patch(
            "gpustack_ctl.core.context.build_client",
            return_value=client,
        ),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _find_subparser(root, path: tuple[str, ...]):
    current = root
    for segment in path:
        subparsers = next(
            a for a in current._actions if isinstance(a, argparse._SubParsersAction)
        )
        current = subparsers.choices[segment]
    return current


def test_runtime_source_tree_has_zero_gpustack_or_pydantic_imports() -> None:
    forbidden = {"gpustack", "pydantic"}
    offenders: list[tuple[str, str]] = []
    for path in sorted(SRC_PKG.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden:
                        offenders.append((str(path), alias.name))
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.split(".")[0] in forbidden
            ):
                offenders.append((str(path), node.module))
    assert offenders == []


def test_discovery_parsers_register_read_only_schemas_and_valid_help() -> None:
    root = build_parser()
    for command in DISCOVERY_COMMANDS:
        path = tuple(command.split())
        leaf = _find_subparser(root, path)
        side_effect = classify_side_effect(command, leaf)
        assert side_effect == {
            "effect": "read",
            "confirmation": "none",
            "requires_settings": True,
        }
        assert "--read-timeout" in leaf._option_string_actions
        assert "--yes" not in leaf._option_string_actions
        assert "--confirm" not in leaf._option_string_actions

        schema = extract_parser_schema(leaf, exclude_dests=GLOBAL_OPTION_DESTS)
        jsonschema.Draft202012Validator.check_schema(schema["arguments_schema"])
        assert "read_timeout" in schema["arguments_schema"]["properties"]

        assert leaf.description and "Examples:" in leaf.description
        for line in leaf.description.split("Examples:\n", 1)[1].splitlines():
            stripped = line.strip()
            if stripped.startswith("gpustackctl "):
                parsed = root.parse_args(shlex.split(stripped)[1:])
                assert parsed.command_path == path


def test_catalog_list_paginates_filters_and_redacts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/v2/model-sets"
        assert request.url.params.get("search") == "qwen"
        assert request.url.params.get_list("categories") == ["llm", "embedding"]
        page = int(request.url.params["page"])
        if page == 1:
            model_set = ModelSetPublic(
                id=10,
                name="Qwen3-8B",
                categories=["llm"],
                size=8.0,
                size_unit="B",
                home="https://huggingface.co/Qwen/Qwen3-8B",
            ).model_dump(mode="json")
            model_set["api_key"] = "leak-1"
            model_set["icon"] = "https://user:pass@cdn.example/icon.png"
            return httpx.Response(
                200,
                json={
                    "items": [model_set],
                    "pagination": {
                        "page": 1,
                        "perPage": 1,
                        "total": 2,
                        "totalPage": 2,
                    },
                },
            )
        model_set_2 = ModelSetPublic(
            id=11,
            name="Qwen3-Embedding",
            categories=["embedding"],
            size=0.6,
            size_unit="B",
            home="https://example.com/icon?token=secret",
        ).model_dump(mode="json")
        return httpx.Response(
            200,
            json={
                "items": [model_set_2],
                "pagination": {
                    "page": 2,
                    "perPage": 1,
                    "total": 2,
                    "totalPage": 2,
                },
            },
        )

    client, requests = _mock_client(handler)
    result = discover_catalog(
        client, search=" qwen ", categories=["llm", "embedding", "llm"]
    )
    assert len(requests) == 2
    assert result["count"] == 2
    first, second = result["items"]
    assert first["name"] == "Qwen3-8B"
    assert "api_key" not in first
    assert first["home"] == "https://huggingface.co/Qwen/Qwen3-8B"
    assert first["icon"] == "[REDACTED_URL]"
    assert second["home"] == "[REDACTED_URL]"


def test_catalog_specs_fetches_single_unsliced_page_and_redacts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/v2/model-sets/42/specs"
        assert dict(request.url.params) == {"cluster_id": "7"}
        spec1 = ModelSpec(
            name="vllm-fp8",
            mode="standard",
            quantization="FP8",
            backend="vLLM",
            source="huggingface",
            huggingface_repo_id="Qwen/Qwen3-8B-FP8",
            env={"HF_TOKEN": "hf_secret_123", "VLLM_USE_V1": "1"},
        ).model_dump(mode="json")
        spec2 = ModelSpec(
            name="sglang-bf16",
            mode="throughput",
            quantization="BF16",
            backend="SGLang",
            source="model_scope",
            model_scope_model_id="Qwen/Qwen3-8B",
            backend_parameters=["--api-key=secret-cli-key", "--tp=2"],
        ).model_dump(mode="json")
        # Upstream v2.3.1 bug: returns all items on page 1 while setting totalPage=2 and perPage=1.
        return httpx.Response(
            200,
            json={
                "items": [spec1, spec2],
                "pagination": {
                    "page": 1,
                    "perPage": 1,
                    "total": 2,
                    "totalPage": 2,
                },
            },
        )

    client, requests = _mock_client(handler)
    result = discover_catalog(client, model_set_id=42, cluster_id=7)
    assert len(requests) == 1
    assert result["model_set_id"] == 42
    assert result["cluster_id"] == 7
    assert result["count"] == 2
    assert result["items"][0]["env"] == {"VLLM_USE_V1": "1"}
    assert "backend_parameters" not in result["items"][1]
    serialized = json.dumps(result)
    assert "hf_secret_123" not in serialized
    assert "secret-cli-key" not in serialized


@pytest.mark.parametrize(
    "argv",
    [
        ["models", "catalog", "--cluster-id", "1"],
        ["models", "catalog", "--id", "1", "--search", "qwen"],
        ["models", "catalog", "--id", "1", "--search", ""],
        ["models", "catalog", "--id", "1", "--categories", "llm"],
        ["models", "catalog", "--categories", "not-a-category"],
    ],
)
def test_catalog_rejects_invalid_options_before_http(argv: list[str]) -> None:
    client, requests = _uncalled_client()
    code, stdout, _ = _run_main(argv, client)
    assert code == 2
    assert requests == []
    payload = json.loads(stdout)
    assert payload["ok"] is False
    assert payload["errors"][0]["code"] in {"argument_error", "validation_error"}


def test_pd_modes_list_paginates_and_enforces_collection_pages() -> None:
    modes = [mode.model_dump(mode="json") for mode in get_pd_modes()]
    page1_items = modes[:2]
    page2_items = modes[2:4]
    page1_items[0]["description"] = "Bearer topsecret-token"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/pd-modes"
        assert request.url.params.get("search") == "vllm"
        page = int(request.url.params["page"])
        return httpx.Response(
            200,
            json={
                "items": page1_items if page == 1 else page2_items,
                "pagination": {
                    "page": page,
                    "perPage": 2,
                    "total": 4,
                    "totalPage": 2,
                },
            },
        )

    client, requests = _mock_client(handler)
    result = discover_pd_modes(client, search=" vllm ")
    assert len(requests) == 2
    assert result["count"] == 4
    assert result["items"][0]["description"] == "[REDACTED_CREDENTIAL]"

    # Incomplete pagination fails loudly via CollectionPages.
    def broken_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": page1_items})

    broken_client, _ = _mock_client(broken_handler)
    with pytest.raises(APIError) as caught:
        discover_pd_modes(broken_client)
    assert caught.value.code == "inventory_incomplete"


def test_pd_modes_resolve_normalizes_backend_and_matches_upstream_shape() -> None:
    upstream_resolution = resolve_pd_mode("vLLM", {"nvidia"}).model_dump(mode="json")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/pd-modes/resolve"
        assert dict(request.url.params) == {
            "cluster_id": "3",
            "backend": "vLLM",
            "vendor": "nvidia",
        }
        return httpx.Response(200, json=upstream_resolution)

    client, requests = _mock_client(handler)
    result = discover_pd_modes(
        client, resolve=True, cluster_id=3, backend="vllm", vendor="nvidia"
    )
    assert len(requests) == 1
    assert result["resolution"]["mode"] == "vllm-nixl"
    assert result["resolution"]["vendor"] == "nvidia"

    # Empty optional parameters are omitted in resolve mode.
    def bare_handler(request: httpx.Request) -> httpx.Response:
        assert dict(request.url.params) == {}
        return httpx.Response(
            200, json=resolve_pd_mode(None, set()).model_dump(mode="json")
        )

    bare_client, bare_requests = _mock_client(bare_handler)
    bare_result = discover_pd_modes(bare_client, resolve=True, backend="  ", vendor="")
    assert len(bare_requests) == 1
    assert bare_result["resolution"]["unresolved_code"] == "vendors_unknown"


@pytest.mark.parametrize(
    "argv",
    [
        ["models", "pd-modes", "--cluster-id", "1"],
        ["models", "pd-modes", "--backend", "vllm"],
        ["models", "pd-modes", "--vendor", "nvidia"],
        ["models", "pd-modes", "--resolve", "--search", "nixl"],
    ],
)
def test_pd_modes_rejects_invalid_combinations_before_http(argv: list[str]) -> None:
    client, requests = _uncalled_client()
    code, stdout, _ = _run_main(argv, client)
    assert code == 2
    assert requests == []
    assert json.loads(stdout)["ok"] is False


def test_draft_models_paginates_filters_and_redacts() -> None:
    draft_1 = DraftModel(
        name="Qwen3-Draft-EAGLE3",
        algorithm="eagle3",
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen3-Draft",
    ).model_dump(mode="json")
    draft_1["api_key"] = "secret-draft-key"
    draft_2 = DraftModel(
        name="Qwen3-Draft-2",
        algorithm="eagle3",
        source="local_path",
        local_path="/models/draft",
    ).model_dump(mode="json")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/draft-models"
        assert request.url.params.get("search") == "qwen3"
        assert request.url.params.get("algorithm") == "eagle3"
        page = int(request.url.params["page"])
        return httpx.Response(
            200,
            json={
                "items": [draft_1] if page == 1 else [draft_2],
                "pagination": {
                    "page": page,
                    "perPage": 1,
                    "total": 2,
                    "totalPage": 2,
                },
            },
        )

    client, requests = _mock_client(handler)
    result = discover_draft_models(client, search=" qwen3 ", algorithm=" eagle3 ")
    assert len(requests) == 2
    assert result["count"] == 2
    assert "api_key" not in result["items"][0]


def test_my_models_list_and_get_preserve_effective_name_and_redact() -> None:
    route_item = ModelRoutePublic(
        id=51,
        name="team-a/qwen-main",
        effective_name=None,
        description="https://huggingface.co/Qwen/Qwen3-8B",
        categories=["llm"],
        targets=2,
        ready_targets=1,
        access_policy="allowed_principals",
        owner_principal_id=7,
        lb_mode="weighted",
        created_at="2026-11-23T00:00:00Z",
        updated_at="2026-11-23T00:00:00Z",
    ).model_dump(mode="json")
    route_item["api_key"] = "must-strip"

    def list_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/my-models"
        assert request.url.params.get("state") == "ready"
        assert request.url.params.get("search") == "qwen"
        assert request.url.params.get_list("categories") == ["llm"]
        return httpx.Response(
            200,
            json={
                "items": [route_item],
                "pagination": {
                    "page": 1,
                    "perPage": 200,
                    "total": 1,
                    "totalPage": 1,
                },
            },
        )

    client, _ = _mock_client(list_handler)
    list_result = discover_my_models(
        client, state="ready", search="qwen", categories=["llm"]
    )
    assert list_result["count"] == 1
    assert list_result["items"][0]["name"] == "team-a/qwen-main"
    assert list_result["items"][0]["effective_name"] is None
    assert "api_key" not in list_result["items"][0]
    assert (
        list_result["items"][0]["description"] == "https://huggingface.co/Qwen/Qwen3-8B"
    )

    def get_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/my-models/51"
        assert dict(request.url.params) == {}
        return httpx.Response(200, json=route_item)

    get_client, _ = _mock_client(get_handler)
    detail_result = discover_my_models(get_client, route_id=51)
    assert detail_result["resource"]["name"] == "team-a/qwen-main"
    assert "api_key" not in detail_result["resource"]

    uncalled, no_requests = _uncalled_client()
    for bad_argv in (
        ["models", "my-models", "--id", "51", "--state", "ready"],
        ["models", "my-models", "--id", "51", "--search", "qwen"],
        ["models", "my-models", "--id", "51", "--categories", "llm"],
        ["models", "my-models", "--categories", "invalid-cat"],
    ):
        code, _, _ = _run_main(bad_argv, uncalled)
        assert code == 2
        assert no_requests == []


def test_cli_main_and_pretty_renderers_cover_all_four_commands() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/model-sets":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 1,
                            "name": "Qwen3-8B",
                            "categories": ["llm"],
                            "size": 8.0,
                            "size_unit": "B",
                            "release_date": "2026-01-01",
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        if path == "/v2/model-sets/1/specs":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "name": "std",
                            "mode": "standard",
                            "quantization": "BF16",
                            "backend": "vLLM",
                            "source": "huggingface",
                            "huggingface_repo_id": "Qwen/Qwen3-8B",
                        }
                    ],
                    "pagination": {"page": 1, "perPage": 1, "total": 1, "totalPage": 1},
                },
            )
        if path == "/v2/pd-modes":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "name": "vllm-nixl",
                            "display_name": "vLLM + NIXL",
                            "backends": ["vLLM"],
                            "transport": "NIXL",
                            "preferred": True,
                            "backend_versions": ">=0.27.1",
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        if path == "/v2/pd-modes/resolve":
            return httpx.Response(
                200, json=resolve_pd_mode("vLLM", {"nvidia"}).model_dump(mode="json")
            )
        if path == "/v2/draft-models":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "name": "Qwen3-Draft",
                            "algorithm": "eagle3",
                            "source": "huggingface",
                            "huggingface_repo_id": "Qwen/Qwen3-Draft",
                            "description": "Draft model",
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        if path == "/v2/my-models":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 9,
                            "name": "org-a/qwen-5",
                            "ready_targets": 1,
                            "targets": 1,
                            "access_policy": "authed",
                            "categories": ["llm"],
                            "lb_mode": "weighted",
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        if path == "/v2/my-models/9":
            return httpx.Response(
                200,
                json={
                    "id": 9,
                    "name": "org-a/qwen-5",
                    "ready_targets": 1,
                    "targets": 1,
                    "access_policy": "authed",
                },
            )
        raise AssertionError(path)

    client, _ = _mock_client(handler)
    cases = [
        (["models", "catalog", "--pretty"], ("ID", "Qwen3-8B")),
        (
            ["models", "catalog", "--id", "1", "--pretty"],
            ("Catalog model set:", "Qwen/Qwen3-8B"),
        ),
        (["models", "pd-modes", "--pretty"], ("NAME", "vllm-nixl")),
        (
            ["models", "pd-modes", "--resolve", "--backend", "vllm", "--pretty"],
            ("PD mode resolution:", "vllm-nixl"),
        ),
        (["models", "draft-models", "--pretty"], ("NAME", "Qwen3-Draft")),
        (["models", "my-models", "--pretty"], ("ID", "org-a/qwen-5")),
        (["models", "my-models", "--id", "9", "--pretty"], ("Route:", "org-a/qwen-5")),
    ]
    for argv, expected_tokens in cases:
        code, stdout, stderr = _run_main(argv, client)
        assert code == 0, (argv, stdout, stderr)
        assert stderr == ""
        for token in expected_tokens:
            assert token in stdout, (argv, token, stdout)

    # Verify JSON output envelope and empty pretty states cleanly.
    code, json_out, _ = _run_main(
        ["models", "draft-models", "--output", "json"], client
    )
    assert code == 0
    payload = json.loads(json_out)
    assert payload["ok"] is True
    assert payload["meta"]["command"] == "gpustackctl models draft-models"
    assert payload["data"]["items"][0]["name"] == "Qwen3-Draft"

    empty_cases = [
        ("models catalog", {"items": [], "count": 0}, "No catalog model sets"),
        (
            "models catalog",
            {"model_set_id": 1, "items": [], "count": 0},
            "No matching model specs",
        ),
        ("models pd-modes", {"items": [], "count": 0}, "No PD modes"),
        ("models draft-models", {"items": [], "count": 0}, "No draft models"),
        ("models my-models", {"items": [], "count": 0}, "No accessible model routes"),
    ]
    for cmd, data, needle in empty_cases:
        stream = StringIO()
        emit(
            {"ok": True, "data": data, "meta": {"command": f"gpustackctl {cmd}"}},
            pretty=True,
            stream=stream,
        )
        assert needle in stream.getvalue()


def test_direct_validation_error_types() -> None:
    client, _ = _uncalled_client()
    with pytest.raises(ArgumentError):
        discover_catalog(client, cluster_id=1)
    with pytest.raises(ArgumentError):
        discover_pd_modes(client, resolve=False, backend="vllm")
    with pytest.raises(ArgumentError):
        discover_my_models(client, route_id=1, state="ready")


def test_discovery_rejects_malformed_server_payloads_and_enforces_read_timeout() -> (
    None
):
    bad_specs_client, _ = _mock_client(
        lambda _req: httpx.Response(200, json={"items": ["bad-spec"]})
    )
    with pytest.raises(APIError):
        discover_catalog(bad_specs_client, model_set_id=1)

    def slow_handler(_request: httpx.Request) -> httpx.Response:
        import time

        time.sleep(0.25)
        return httpx.Response(
            200,
            json={
                "items": [],
                "pagination": {"page": 1, "perPage": 200, "total": 0, "totalPage": 0},
            },
        )

    slow_client, _ = _mock_client(slow_handler)
    code, stdout, _ = _run_main(
        ["models", "draft-models", "--read-timeout", "0.02"], slow_client
    )
    assert code != 0
    err = json.loads(stdout)
    assert err["ok"] is False
    assert err["errors"][0]["code"] == "read_timeout"


def test_models_list_sort_by_matches_gpustack_231_schema_and_validates() -> None:
    from gpustack.schemas.models import ModelListParams

    from gpustack_ctl.models.model_observation import MODEL_SORTABLE_FIELDS

    assert tuple(ModelListParams.sortable_fields) == MODEL_SORTABLE_FIELDS

    seen_params: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/models"
        seen_params.append(dict(request.url.params.multi_items()))
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": 1,
                        "name": "qwen-sorted",
                        "replicas": 1,
                        "ready_replicas": 1,
                        "source": "huggingface",
                        "huggingface_repo_id": "Qwen/Qwen3-8B",
                    }
                ],
                "pagination": {"page": 1, "perPage": 200, "total": 1, "totalPage": 1},
            },
        )

    client, _ = _mock_client(handler)
    code, stdout, _ = _run_main(
        ["models", "list", "--sort-by", "name,-created_at"], client
    )
    assert code == 0, stdout
    payload = json.loads(stdout)
    assert payload["data"]["count"] == 1
    assert seen_params[0]["sort_by"] == "name,-created_at"

    uncalled, no_reqs = _uncalled_client()
    for bad_sort in ("", "nonexistent_field", "name,", "-"):
        code_bad, out_bad, _ = _run_main(
            ["models", "list", "--sort-by", bad_sort], uncalled
        )
        assert code_bad == 2
        assert (
            json.loads(out_bad)["errors"][0]["details"]["reason"] == "invalid_sort_by"
        )
    assert no_reqs == []


def test_pd_modes_resolve_falls_back_gracefully_on_404() -> None:
    modes = [mode.model_dump(mode="json") for mode in get_pd_modes()]

    # Case 1: /v2/pd-modes/resolve returns 404, /v2/pd-modes returns catalog.
    def catalog_only_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/pd-modes/resolve":
            return httpx.Response(404, json={"detail": "Not Found"})
        if request.url.path == "/v2/pd-modes":
            return httpx.Response(
                200,
                json={
                    "items": modes,
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": len(modes),
                        "totalPage": 1,
                    },
                },
            )
        raise AssertionError(request.url)

    client_cat, reqs_cat = _mock_client(catalog_only_handler)
    res_cat = discover_pd_modes(
        client_cat, resolve=True, backend="vllm", vendor="nvidia"
    )
    assert [r.url.path for r in reqs_cat] == ["/v2/pd-modes/resolve", "/v2/pd-modes"]
    assert res_cat["fallback"] is True
    assert res_cat["resolution"]["fallback"] is True
    assert res_cat["resolution"]["mode"] == "vllm-nixl"
    assert res_cat["count"] == len(modes)

    # Case 2: Both /v2/pd-modes/resolve and /v2/pd-modes return 404 (v2.3.0 server).
    def v230_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "Not Found"})

    client_230, reqs_230 = _mock_client(v230_handler)
    res_230 = discover_pd_modes(
        client_230, resolve=True, backend="vllm", vendor="nvidia"
    )
    assert [r.url.path for r in reqs_230] == ["/v2/pd-modes/resolve", "/v2/pd-modes"]
    assert res_230["fallback"] is True
    assert res_230["resolution"]["mode"] is None
    assert res_230["resolution"]["unresolved_code"] == "endpoint_unavailable"
    assert res_230["count"] == 0

    # Non-404 errors are still raised.
    client_500, _ = _mock_client(
        lambda _req: httpx.Response(500, json={"detail": "err"})
    )
    with pytest.raises(APIError):
        discover_pd_modes(client_500, resolve=True, backend="vllm")


def test_instances_list_model_selector_pagination_filters_and_redaction() -> None:
    root = build_parser()
    leaf = _find_subparser(root, ("instances", "list"))
    assert classify_side_effect("instances list", leaf) == {
        "effect": "read",
        "confirmation": "none",
        "requires_settings": True,
    }
    assert "--read-timeout" in leaf._option_string_actions
    assert "--yes" not in leaf._option_string_actions
    assert "--model" in leaf._option_string_actions
    assert "--model-id" in leaf._option_string_actions
    assert leaf.description and "Examples:" in leaf.description
    schema = extract_parser_schema(leaf, exclude_dests=GLOBAL_OPTION_DESTS)
    jsonschema.Draft202012Validator.check_schema(schema["arguments_schema"])

    inst_1 = {
        "id": 101,
        "name": "qwen-inst-1",
        "model_id": 5,
        "model_name": "qwen-5",
        "worker_id": 11,
        "worker_name": "worker-a",
        "state": "running",
        "injected_backend_parameters": ["--api-key=secret-inst-key"],
        "state_message": "Connected via Bearer secret-bearer-1",
    }
    inst_2 = {
        "id": 102,
        "name": "qwen-inst-2",
        "model_id": 5,
        "model_name": "qwen-5",
        "worker_id": 12,
        "worker_name": "worker-b",
        "state": "error",
        "distributed_servers": {
            "mode": "delegated",
            "legacy_stop": {"token": "550e8400-e29b-41d4-a716-446655440000"},
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/models":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 5, "name": "qwen-5"}],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        if path == "/v2/models/5":
            return httpx.Response(200, json={"id": 5, "name": "qwen-5"})
        if path == "/v2/model-instances":
            page = int(request.url.params["page"])
            assert request.url.params.get("model_id") == "5"
            if (
                request.url.params.get("state") == "error"
                and request.url.params.get("worker_id") == "12"
            ):
                return httpx.Response(
                    200,
                    json={
                        "items": [inst_2],
                        "pagination": {
                            "page": 1,
                            "perPage": 1,
                            "total": 1,
                            "totalPage": 1,
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "items": [inst_1] if page == 1 else [inst_2],
                    "pagination": {
                        "page": page,
                        "perPage": 1,
                        "total": 2,
                        "totalPage": 2,
                    },
                },
            )
        raise AssertionError(request.url)

    client, requests = _mock_client(handler)
    code, stdout, _ = _run_main(
        [
            "instances",
            "list",
            "--model",
            "qwen-5",
            "--state",
            "error",
            "--worker-id",
            "12",
        ],
        client,
    )
    assert code == 0, stdout
    payload = json.loads(stdout)
    assert payload["data"]["filters"]["model_id"] == 5
    assert payload["data"]["count"] == 1
    assert payload["data"]["items"][0]["id"] == 102
    assert "550e8400-e29b-41d4-a716-446655440000" not in stdout
    inst_reqs = [r for r in requests if r.url.path == "/v2/model-instances"]
    assert inst_reqs
    assert inst_reqs[0].url.params.get("state") == "error"
    assert inst_reqs[0].url.params.get("worker_id") == "12"

    code_all, stdout_all, _ = _run_main(
        ["instances", "list", "--model-id", "5"], client
    )
    assert code_all == 0, stdout_all
    all_data = json.loads(stdout_all)["data"]
    assert all_data["count"] == 2
    assert "secret-inst-key" not in stdout_all
    assert "secret-bearer-1" not in stdout_all
    assert "injected_backend_parameters" not in all_data["items"][0]

    uncalled, no_reqs = _uncalled_client()
    code_bad, out_bad, _ = _run_main(
        ["instances", "list", "--model", "qwen-5", "--state", "bogus"], uncalled
    )
    assert code_bad == 2
    assert (
        json.loads(out_bad)["errors"][0]["details"]["reason"]
        == "invalid_instance_state"
    )
    assert no_reqs == []
