from __future__ import annotations

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.core.errors import APIError, ValidationError
from gpustack_ctl.models.model_resolution import (
    parse_resolve_sources,
    resolve_model_candidates,
    split_candidate_id,
)
from gpustack_ctl.models.sources.base import ModelMetadata


class ModelResolutionTests(unittest.TestCase):
    def test_absolute_worker_path_resolves_without_local_or_remote_lookup(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[])
        path = "/worker-only/models/model:variant"
        data, warnings = resolve_model_candidates(client, query=path)
        self.assertEqual(client.requests, [])
        self.assertEqual(data["sources"], ["local_path"])
        self.assertEqual(data["recommended_candidate_id"], f"local_path:{path}")
        self.assertEqual(data["candidates"][0]["model"], path)
        self.assertEqual(split_candidate_id(f"local_path:{path}"), ("local_path", path))
        self.assertEqual(warnings[0]["code"], "worker_path_requires_server_assessment")

    def test_explicit_local_path_source_accepts_absolute_worker_path(self) -> None:
        data, _ = resolve_model_candidates(
            ResolveFakeClient(catalog_model_sets=[]),
            query="/worker-only/model",
            sources=parse_resolve_sources("local_path"),
            explicit_sources=True,
        )
        self.assertEqual(data["candidates"][0]["source"], "local_path")

    def test_worker_path_respects_explicit_source_restriction(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[])
        with self.assertRaises(ValidationError):
            resolve_model_candidates(
                client,
                query="/worker-only/model",
                sources=("huggingface",),
                explicit_sources=True,
            )
        self.assertEqual(client.requests, [])

    def test_local_path_source_rejects_relative_path_before_lookup(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[])
        with self.assertRaises(ValidationError):
            resolve_model_candidates(
                client,
                query="relative/model",
                sources=("local_path",),
                explicit_sources=True,
            )
        self.assertEqual(client.requests, [])

    def test_catalog_exact_match_recommends_single_high_confidence_candidate(
        self,
    ) -> None:
        client = ResolveFakeClient(
            catalog_model_sets=[
                {"id": 2, "name": "Qwen3-8B"},
                {"id": 3, "name": "Qwen3-14B"},
            ]
        )

        data, warnings = resolve_model_candidates(
            client, query="Qwen3-8B", sources=parse_resolve_sources(None)
        )

        self.assertEqual(warnings, [])
        self.assertEqual(data["recommended_candidate_id"], "catalog:2")
        self.assertEqual(len(data["candidates"]), 1)
        candidate = data["candidates"][0]
        self.assertEqual(candidate["candidate_id"], "catalog:2")
        self.assertEqual(candidate["source"], "catalog")
        self.assertEqual(candidate["confidence"], "high")
        self.assertEqual(candidate["reason"], "catalog_name_exact_match")
        self.assertEqual(client.requests, [("GET", "/model-sets")])

    def test_default_single_token_query_searches_remote_without_auto_recommendation(
        self,
    ) -> None:
        client = ResolveFakeClient(catalog_model_sets=[{"id": 2, "name": "Qwen3-8B"}])

        data, warnings = resolve_model_candidates(
            client,
            query="qwen3",
            sources=parse_resolve_sources(None),
            remote_fetchers={
                "huggingface": _failing_fetcher("huggingface should not be called"),
                "modelscope": _failing_fetcher("modelscope should not be called"),
            },
            remote_searchers={
                "huggingface": lambda **_: [_metadata("huggingface", "Qwen/Qwen3-8B")],
                "modelscope": lambda **_: [],
            },
        )

        self.assertEqual(warnings, [])
        self.assertEqual(data["recommended_candidate_id"], None)
        self.assertEqual(
            [item["source"] for item in data["candidates"]],
            ["catalog", "huggingface"],
        )
        self.assertEqual(data["candidates"][0]["confidence"], "medium")
        self.assertEqual(data["candidates"][1]["reason"], "remote_search_token_match")

    def test_slash_shaped_query_triggers_low_confidence_remote_probes(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[])

        data, warnings = resolve_model_candidates(
            client,
            query="Qwen/Qwen3-8B",
            sources=parse_resolve_sources(None),
            remote_fetchers={
                "huggingface": lambda **_: _metadata("huggingface", "Qwen/Qwen3-8B"),
                "modelscope": lambda **_: _metadata("modelscope", "Qwen/Qwen3-8B"),
            },
        )

        self.assertEqual(warnings, [])
        self.assertEqual(data["recommended_candidate_id"], None)
        self.assertEqual(
            [item["candidate_id"] for item in data["candidates"]],
            ["huggingface:Qwen/Qwen3-8B", "modelscope:Qwen/Qwen3-8B"],
        )
        self.assertEqual(
            {item["confidence"] for item in data["candidates"]},
            {"low"},
        )
        metadata = data["candidates"][0]["metadata"]
        self.assertEqual(metadata["source_url"], "https://huggingface.co/Qwen/Qwen3-8B")
        self.assertEqual(metadata["parameter_count"], 8_000_000_000)
        self.assertEqual(metadata["weight_bytes"], 16_000_000_000)
        self.assertEqual(metadata["dtypes"], ["BF16"])
        self.assertNotIn("raw", metadata)

    def test_catalog_basename_match_is_recommended_over_remote_exact_probe(
        self,
    ) -> None:
        client = ResolveFakeClient(catalog_model_sets=[{"id": 2, "name": "Qwen3-8B"}])

        data, warnings = resolve_model_candidates(
            client,
            query="Qwen/Qwen3-8B",
            sources=parse_resolve_sources(None),
            remote_fetchers={
                "huggingface": lambda **_: _metadata("huggingface", "Qwen/Qwen3-8B"),
                "modelscope": lambda **_: _metadata("modelscope", "Qwen/Qwen3-8B"),
            },
        )

        self.assertEqual(warnings, [])
        self.assertEqual(data["recommended_candidate_id"], "catalog:2")
        self.assertEqual(
            [item["candidate_id"] for item in data["candidates"]],
            [
                "catalog:2",
                "huggingface:Qwen/Qwen3-8B",
                "modelscope:Qwen/Qwen3-8B",
            ],
        )
        self.assertEqual(data["candidates"][0]["confidence"], "high")

    def test_explicit_remote_source_probes_single_segment_query(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[{"id": 2, "name": "qwen3"}])
        calls: list[str] = []

        def fetcher(**kwargs: object) -> ModelMetadata:
            calls.append(str(kwargs["model"]))
            return _metadata("huggingface", str(kwargs["model"]))

        data, warnings = resolve_model_candidates(
            client,
            query="bert-base-uncased",
            sources=parse_resolve_sources("huggingface"),
            explicit_sources=True,
            remote_fetchers={"huggingface": fetcher},
            remote_searchers={"huggingface": lambda **_: []},
        )

        self.assertEqual(warnings, [])
        self.assertEqual(calls, ["bert-base-uncased"])
        self.assertEqual(client.requests, [])
        self.assertEqual(data["recommended_candidate_id"], None)
        self.assertEqual(
            data["candidates"][0]["candidate_id"], "huggingface:bert-base-uncased"
        )

    def test_exact_remote_candidate_skips_fuzzy_search_failure(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[])

        data, warnings = resolve_model_candidates(
            client,
            query="Qwen/Qwen3-8B",
            sources=parse_resolve_sources("huggingface"),
            explicit_sources=True,
            remote_fetchers={
                "huggingface": lambda **_: _metadata("huggingface", "Qwen/Qwen3-8B")
            },
            remote_searchers={
                "huggingface": _failing_searcher("fuzzy search should not be called")
            },
        )

        self.assertEqual(warnings, [])
        self.assertEqual(data["recommended_candidate_id"], None)
        self.assertEqual(
            data["candidates"][0]["candidate_id"], "huggingface:Qwen/Qwen3-8B"
        )
        self.assertEqual(data["candidates"][0]["reason"], "remote_exact_id_probe")

    def test_explicit_remote_source_phrase_query_skips_exact_probe(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[])

        data, warnings = resolve_model_candidates(
            client,
            query="qwen3 8b",
            sources=parse_resolve_sources("huggingface"),
            explicit_sources=True,
            remote_fetchers={
                "huggingface": _failing_fetcher("exact probe should not be called")
            },
            remote_searchers={
                "huggingface": lambda **_: [_metadata("huggingface", "Qwen/Qwen3-8B")]
            },
        )

        self.assertEqual(warnings, [])
        self.assertEqual(data["recommended_candidate_id"], None)
        self.assertEqual(
            data["candidates"][0]["candidate_id"], "huggingface:Qwen/Qwen3-8B"
        )
        self.assertEqual(data["candidates"][0]["reason"], "remote_search_token_match")

    def test_default_remote_api_failure_is_warning_and_empty_success(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[])

        data, warnings = resolve_model_candidates(
            client,
            query="Qwen/Qwen3-8B",
            sources=parse_resolve_sources(None),
            remote_fetchers={
                "huggingface": _api_error_fetcher("Hugging Face is down."),
                "modelscope": _not_found_fetcher(),
            },
        )

        self.assertEqual(data["candidates"], [])
        self.assertEqual(data["recommended_candidate_id"], None)
        self.assertEqual(
            [item["code"] for item in warnings],
            ["remote_probe_failed", "no_candidates"],
        )

    def test_explicit_remote_only_api_failure_raises(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[])

        with self.assertRaises(APIError):
            resolve_model_candidates(
                client,
                query="qwen3",
                sources=parse_resolve_sources("huggingface"),
                explicit_sources=True,
                remote_fetchers={
                    "huggingface": _api_error_fetcher("Hugging Face is down.")
                },
            )

    def test_remote_not_found_is_normal_empty_result(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[])

        data, warnings = resolve_model_candidates(
            client,
            query="qwen3",
            sources=parse_resolve_sources("huggingface"),
            explicit_sources=True,
            remote_fetchers={"huggingface": _not_found_fetcher()},
            remote_searchers={"huggingface": lambda **_: []},
        )

        self.assertEqual(data["candidates"], [])
        self.assertEqual([item["code"] for item in warnings], ["no_candidates"])

    def test_remote_fuzzy_ambiguous_low_confidence_is_not_recommended(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[])

        data, warnings = resolve_model_candidates(
            client,
            query="qwen audio",
            sources=parse_resolve_sources("huggingface"),
            explicit_sources=True,
            remote_fetchers={"huggingface": _not_found_fetcher()},
            remote_searchers={
                "huggingface": lambda **_: [
                    _metadata("huggingface", "Qwen/Qwen3-8B"),
                    _metadata("huggingface", "Qwen/Qwen3-Audio-8B"),
                ]
            },
        )

        self.assertEqual(warnings, [])
        self.assertEqual(data["recommended_candidate_id"], None)
        self.assertEqual(
            [item["confidence"] for item in data["candidates"]],
            ["medium", "low"],
        )

    def test_remote_fuzzy_basename_match_is_not_recommended(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[])

        data, warnings = resolve_model_candidates(
            client,
            query="Qwen3-8B",
            sources=parse_resolve_sources("huggingface"),
            explicit_sources=True,
            remote_fetchers={"huggingface": _not_found_fetcher()},
            remote_searchers={
                "huggingface": lambda **_: [_metadata("huggingface", "Qwen/Qwen3-8B")]
            },
        )

        self.assertEqual(warnings, [])
        self.assertEqual(data["recommended_candidate_id"], None)
        self.assertEqual(data["candidates"][0]["confidence"], "medium")
        self.assertEqual(data["candidates"][0]["reason"], "remote_search_token_match")

    def test_modelscope_owner_scoped_fuzzy_search(self) -> None:
        client = ResolveFakeClient(catalog_model_sets=[])

        data, warnings = resolve_model_candidates(
            client,
            query="Qwen/qwen3",
            sources=parse_resolve_sources("modelscope"),
            explicit_sources=True,
            remote_fetchers={"modelscope": _not_found_fetcher()},
            remote_searchers={
                "modelscope": lambda **_: [_metadata("modelscope", "Qwen/Qwen3-8B")]
            },
        )

        self.assertEqual(warnings, [])
        self.assertEqual(data["recommended_candidate_id"], None)
        self.assertEqual(
            data["candidates"][0]["candidate_id"], "modelscope:Qwen/Qwen3-8B"
        )
        self.assertEqual(data["candidates"][0]["confidence"], "medium")

    def test_split_candidate_id_splits_only_first_colon(self) -> None:
        self.assertEqual(
            split_candidate_id("huggingface:org/model:variant"),
            ("huggingface", "org/model:variant"),
        )

    def test_parse_resolve_sources_rejects_unknown_source(self) -> None:
        with self.assertRaises(ValidationError):
            parse_resolve_sources("catalog,unknown")


class ResolveFakeClient:
    def __init__(self, *, catalog_model_sets: list[dict]) -> None:
        self.catalog_model_sets = deepcopy(catalog_model_sets)
        self.requests: list[tuple[str, str]] = []
        self.http_client = ResolveFakeHTTPClient(self)


class ResolveFakeHTTPClient:
    def __init__(self, owner: ResolveFakeClient) -> None:
        self.owner = owner

    def get_httpx_client(self) -> ResolveFakeHTTPClient:
        return self

    def get(self, path: str, params: dict | None = None) -> FakeHTTPResponse:
        return self.request("GET", path, params=params or {})

    def request(self, method: str, path: str, **kwargs: object) -> FakeHTTPResponse:
        normalized_path = urlsplit(path).path if "://" in path else path
        self.owner.requests.append((method, normalized_path))
        if method != "GET":
            raise AssertionError(f"models resolve must not perform {method} requests")
        if normalized_path != "/model-sets":
            raise AssertionError(path)
        params = kwargs.get("params") or {}
        search = str(params.get("search") or "").lower()
        items = deepcopy(self.owner.catalog_model_sets)
        if search:
            items = [
                item
                for item in items
                if search in str(item.get("name", "")).lower()
                or search == str(item.get("id"))
            ]
        return FakeHTTPResponse({"items": items})


class FakeHTTPResponse:
    def __init__(self, payload: dict, *, status_code: int = 200) -> None:
        self.status_code = status_code
        self._payload = deepcopy(payload)
        self.text = json.dumps(payload)
        self.content = self.text.encode("utf-8")

    def json(self) -> dict:
        return deepcopy(self._payload)


def _metadata(source: str, model: str) -> ModelMetadata:
    return ModelMetadata(
        source=source,
        model_id=model,
        canonical_model_id=model,
        revision=None,
        private=False,
        gated=False,
        license="apache-2.0",
        pipeline_tag="text-generation",
        source_url=(
            "https://huggingface.co/Qwen/Qwen3-8B"
            if source == "huggingface"
            else "https://modelscope.cn/models/Qwen/Qwen3-8B"
        ),
        parameter_count=8_000_000_000,
        weight_bytes=16_000_000_000,
        dtypes=["BF16"],
        tasks=["text-generation"],
        architectures=["Qwen3ForCausalLM"],
        model_types=["qwen3"],
        libraries=["transformers"],
        backend_candidates=["vllm"],
        tensor_types=["BF16"],
        quantizations=[],
        context_window=32768,
        file_count=8,
        download_count=1000,
        like_count=100,
        tags=["text-generation"],
        warnings=[],
        raw={},
    )


def _failing_fetcher(message: str):
    def fetcher(**_: object) -> ModelMetadata:
        raise AssertionError(message)

    return fetcher


def _failing_searcher(message: str):
    def searcher(**_: object) -> list[ModelMetadata]:
        raise AssertionError(message)

    return searcher


def _api_error_fetcher(message: str):
    def fetcher(**_: object) -> ModelMetadata:
        raise APIError(message, details={"reason": "unreachable"})

    return fetcher


def _not_found_fetcher():
    def fetcher(**_: object) -> ModelMetadata:
        raise APIError("Not found.", details={"status_code": 404})

    return fetcher
