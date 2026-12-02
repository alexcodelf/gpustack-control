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

from gpustack_ctl.core.errors import ValidationError
from gpustack_ctl.models.model_file_observation import (
    absolute_model_file_path,
    model_file_record,
)
from gpustack_ctl.models.model_inspection import inspect_model_profile
from gpustack_ctl.models.sources.base import ModelMetadata
from gpustack_ctl.resources.catalog_reference import normalize_catalog_spec


class ModelInspectionTests(unittest.TestCase):
    def test_model_file_observation_projects_resolved_path_and_readiness(self) -> None:
        item = {
            "id": 12,
            "resolved_paths": ["/models/Qwen3", "/models/other"],
            "state": "ready",
            "worker_id": 3,
        }

        self.assertEqual(absolute_model_file_path(item), "/models/Qwen3")
        self.assertEqual(
            model_file_record(item),
            {
                "id": 12,
                "path": "/models/Qwen3",
                "resolved_paths": ["/models/Qwen3", "/models/other"],
                "state": "ready",
                "ready": True,
                "worker_id": 3,
            },
        )

    def test_catalog_spec_normalization_uses_one_public_shape(self) -> None:
        spec = {
            "source": "model_scope",
            "model_scope_model_id": "Qwen/Qwen3-8B",
            "mode": "throughput",
            "quantization": "BF16",
            "backend": "sglang",
            "backend_version": "0.5.9",
            "backend_parameters": ["--tp=2", "", 3],
            "env": {"OMP_NUM_THREADS": "1"},
            "speculative_config": {
                "enabled": True,
                "algorithm": "mtp",
                "num_draft_tokens": 1,
            },
            "gpu_filters": {"vendor": "nvidia"},
            "run_command": "must-not-pass-through",
        }

        self.assertEqual(
            normalize_catalog_spec(spec),
            {
                "source": "modelscope",
                "model": "Qwen/Qwen3-8B",
                "mode": "throughput",
                "quantization": "BF16",
                "backend": "SGLang",
                "backend_version": "0.5.9",
                "backend_parameters": ["--tp=2"],
                "env": {"OMP_NUM_THREADS": "1"},
                "speculative_config": {
                    "enabled": True,
                    "algorithm": "mtp",
                    "num_draft_tokens": 1,
                },
                "gpu_filters": {"vendor": "nvidia"},
            },
        )

    def test_remote_candidate_is_hydrated_once_and_raw_is_not_public(self) -> None:
        calls: list[tuple[str, str]] = []

        def fetcher(*, source: str, model: str, revision: str | None = None):
            calls.append((source, model))
            return _metadata(source=source, model=model, revision=revision)

        profile, warnings = inspect_model_profile(
            object(),
            candidate_id="huggingface:Qwen/Qwen3-8B",
            metadata_fetcher=fetcher,
        )

        self.assertEqual(calls, [("huggingface", "Qwen/Qwen3-8B")])
        self.assertEqual(profile["candidate_id"], "huggingface:Qwen/Qwen3-8B")
        self.assertEqual(profile["reference_kind"], "model")
        self.assertEqual(profile["parameter_count"], 8_000_000_000)
        self.assertNotIn("raw", profile)
        self.assertEqual(warnings, profile["warnings"])

    def test_exact_inspection_can_include_the_complete_redacted_source_response(
        self,
    ) -> None:
        metadata = _metadata(source="huggingface", model="Qwen/Qwen3-8B")
        metadata.raw = {
            "id": "Qwen/Qwen3-8B",
            "future_field": {"enabled": True},
            "token_count": 262_144,
            "api_key": "not-for-output",
            "headers": {"Authorization": "Bearer not-for-output"},
            "env": {"TOKEN": "not-for-output"},
        }

        profile, _ = inspect_model_profile(
            object(),
            candidate_id="huggingface:Qwen/Qwen3-8B",
            include_source_response=True,
            metadata_fetcher=lambda **_: metadata,
        )

        self.assertEqual(profile["source_response"]["future_field"], {"enabled": True})
        self.assertEqual(profile["source_response"]["token_count"], 262_144)
        self.assertNotIn("api_key", profile["source_response"])
        self.assertNotIn("headers", profile["source_response"])
        self.assertNotIn("env", profile["source_response"])

    def test_source_response_rejects_local_path_inspection(self) -> None:
        with self.assertRaises(ValidationError) as ctx:
            inspect_model_profile(
                object(),
                local_path="/models/qwen",
                include_source_response=True,
                metadata_fetcher=lambda **_: _metadata(
                    source="local_path", model="/models/qwen"
                ),
            )

        self.assertEqual(ctx.exception.details["source"], "local_path")

    def test_source_response_rejects_catalog_inspection_before_lookup(self) -> None:
        with self.assertRaises(ValidationError) as ctx:
            inspect_model_profile(
                object(),
                candidate_id="catalog:8",
                include_source_response=True,
            )

        self.assertEqual(ctx.exception.details["source"], "catalog")

    def test_catalog_inspection_returns_model_set_and_available_specs(self) -> None:
        client = CatalogInspectionFakeClient(
            model_sets=[{"id": 8, "name": "Qwen3-8B"}],
            specs={
                8: [
                    {
                        "source": "huggingface",
                        "huggingface_repo_id": "Qwen/Qwen3-8B",
                        "mode": "standard",
                        "backend": "vllm",
                        "quantization": "BF16",
                    },
                    {
                        "source": "model_scope",
                        "model_scope_model_id": "Qwen/Qwen3-8B",
                        "mode": "throughput",
                        "backend": "SGLang",
                    },
                ]
            },
        )

        profile, warnings = inspect_model_profile(client, candidate_id="catalog:8")

        self.assertEqual(profile["reference_kind"], "catalog_model_set")
        self.assertEqual(profile["catalog_model_set"], {"id": 8, "name": "Qwen3-8B"})
        self.assertEqual(len(profile["available_specs"]), 2)
        self.assertEqual(profile["available_specs"][0]["model"], "Qwen/Qwen3-8B")
        self.assertEqual(profile["available_specs"][0]["backend"], "vLLM")
        self.assertEqual(profile["available_specs"][1]["source"], "modelscope")
        self.assertIn(
            "catalog_model_set_not_executable",
            {item["code"] for item in warnings},
        )
        self.assertNotIn("raw", profile)

    def test_catalog_inspection_matches_id_independent_of_model_set_name(self) -> None:
        client = CatalogInspectionFakeClient(
            model_sets=[{"id": 2, "name": "Qwen3-8B"}],
            specs={2: []},
        )

        profile, _ = inspect_model_profile(client, candidate_id="catalog:2")

        self.assertEqual(profile["catalog_model_set"], {"id": 2, "name": "Qwen3-8B"})
        model_set_requests = [
            params for path, params in client.requests if path == "/model-sets"
        ]
        self.assertEqual(model_set_requests, [{"page": 1, "perPage": 200}])

    def test_catalog_inspection_rejects_missing_or_unnamed_model_set(self) -> None:
        for model_sets in ([], [{"id": 2, "name": None}]):
            with self.subTest(model_sets=model_sets):
                client = CatalogInspectionFakeClient(
                    model_sets=model_sets,
                    specs={},
                )

                with self.assertRaises(ValidationError):
                    inspect_model_profile(client, candidate_id="catalog:2")

    def test_local_path_is_explicit_and_mutually_exclusive(self) -> None:
        with self.assertRaises(ValidationError):
            inspect_model_profile(
                object(),
                candidate_id="huggingface:Qwen/Qwen3-8B",
                local_path="/models/Qwen3-8B",
            )

        with self.assertRaises(ValidationError):
            inspect_model_profile(object())

    def test_local_path_probe_separates_server_and_worker_visibility(self) -> None:
        client = LocalPathProbeClient(
            [{"path": "/models/Qwen3", "state": "ready", "worker_id": 11}]
        )
        profile, warnings = inspect_model_profile(
            client,
            local_path="/models/Qwen3",
            probe_remote=True,
            metadata_fetcher=lambda **_: _metadata(
                source="local_path", model="/models/Qwen3"
            ),
        )

        self.assertEqual(profile["path_evidence"]["server"]["status"], "supported")
        self.assertEqual(profile["path_evidence"]["workers"]["status"], "supported")
        self.assertEqual(
            profile["path_evidence"]["workers"]["evidence"][0]["items"][0]["worker_id"],
            11,
        )
        self.assertEqual(warnings, profile["warnings"])

    def test_local_path_probe_keeps_worker_visibility_unknown_when_not_listed(
        self,
    ) -> None:
        profile, _ = inspect_model_profile(
            LocalPathProbeClient([]),
            local_path="/models/Qwen3",
            probe_remote=True,
            metadata_fetcher=lambda **_: _metadata(
                source="local_path", model="/models/Qwen3"
            ),
        )

        self.assertEqual(profile["path_evidence"]["server"]["status"], "supported")
        self.assertEqual(profile["path_evidence"]["workers"]["status"], "unknown")
        self.assertEqual(
            profile["path_evidence"]["workers"]["evidence"]["code"],
            "path_not_listed",
        )

    def test_local_path_probe_matches_resolved_paths(self) -> None:
        profile, _ = inspect_model_profile(
            LocalPathProbeClient(
                [{"resolved_paths": ["/models/Qwen3"], "state": "ready"}]
            ),
            local_path="/models/Qwen3",
            probe_remote=True,
            metadata_fetcher=lambda **_: _metadata(
                source="local_path", model="/models/Qwen3"
            ),
        )

        self.assertEqual(profile["path_evidence"]["workers"]["status"], "supported")


class CatalogInspectionFakeClient:
    def __init__(self, *, model_sets: list[dict], specs: dict[int, list[dict]]) -> None:
        self.model_sets = deepcopy(model_sets)
        self.specs = deepcopy(specs)
        self.requests: list[tuple[str, dict]] = []
        self.http_client = CatalogInspectionHTTPClient(self)


class LocalPathProbeClient:
    def __init__(self, items: list[dict]) -> None:
        self.items = items
        self.http_client = LocalPathProbeHTTPClient(self)


class LocalPathProbeHTTPClient:
    def __init__(self, owner: LocalPathProbeClient) -> None:
        self.owner = owner

    def get_httpx_client(self):
        return self

    def get(self, path: str, params: dict | None = None):
        if path != "/v2/model-files":
            raise AssertionError(path)
        return FakeResponse({"items": self.owner.items, "pagination": {"totalPage": 1}})


class CatalogInspectionHTTPClient:
    def __init__(self, owner: CatalogInspectionFakeClient) -> None:
        self._client = CatalogInspectionHTTPXClient(owner)

    def get_httpx_client(self) -> CatalogInspectionHTTPXClient:
        return self._client


class CatalogInspectionHTTPXClient:
    def __init__(self, owner: CatalogInspectionFakeClient) -> None:
        self.owner = owner

    def get(self, path: str, params: dict | None = None) -> FakeResponse:
        normalized_path = urlsplit(path).path if "://" in path else path
        request_params = dict(params or {})
        self.owner.requests.append((normalized_path, request_params))
        if normalized_path == "/model-sets":
            search = str(request_params.get("search") or "")
            items = [
                item
                for item in self.owner.model_sets
                if not search or search.lower() in item["name"].lower()
            ]
            return FakeResponse(
                {
                    "items": items,
                    "pagination": {"page": 1, "perPage": 200, "totalPage": 1},
                }
            )
        if normalized_path.startswith("/model-sets/") and normalized_path.endswith(
            "/specs"
        ):
            model_set_id = int(normalized_path.split("/")[2])
            return FakeResponse(
                {
                    "items": self.owner.specs.get(model_set_id, []),
                    "pagination": {"page": 1, "perPage": 200, "totalPage": 1},
                }
            )
        raise AssertionError(path)


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.status_code = 200
        self._payload = deepcopy(payload)
        self.text = json.dumps(payload)
        self.content = self.text.encode("utf-8")

    def json(self) -> dict:
        return deepcopy(self._payload)


def _metadata(*, source: str, model: str, revision: str | None = None) -> ModelMetadata:
    return ModelMetadata(
        source=source,
        model_id=model,
        canonical_model_id=model,
        revision=revision or "abc123",
        private=False,
        gated=False,
        license="apache-2.0",
        pipeline_tag="text-generation",
        source_url=f"https://huggingface.co/{model}",
        parameter_count=8_000_000_000,
        weight_bytes=16_000_000_000,
        dtypes=["BF16"],
        tasks=["text-generation"],
        architectures=["Qwen3ForCausalLM"],
        model_types=["qwen3"],
        libraries=["transformers"],
        backend_candidates=["vllm"],
        tensor_types=["BF16"],
        context_window=32768,
        raw={"secret_upstream_shape": True},
    )
