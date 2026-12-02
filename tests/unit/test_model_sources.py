from __future__ import annotations

import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.core.errors import APIError, ValidationError
from gpustack_ctl.models.sources import (
    fetch_huggingface_metadata,
    fetch_local_path_metadata,
    fetch_model_metadata,
    fetch_modelscope_metadata,
    search_huggingface_models,
    search_modelscope_models,
)
from gpustack_ctl.models.sources.base import (
    fetch_json,
    fetch_json_payload,
    put_json,
)

HF_PAYLOAD = {
    "id": "Qwen/Qwen3-8B",
    "private": False,
    "gated": False,
    "pipeline_tag": "text-generation",
    "library_name": "transformers",
    "tags": [
        "transformers",
        "qwen3",
        "license:apache-2.0",
        "text-generation-inference",
    ],
    "downloads": 123,
    "likes": 8,
    "sha": "abc123",
    "config": {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "max_position_embeddings": 32768,
    },
    "cardData": {
        "license": "apache-2.0",
    },
    "siblings": [
        {"rfilename": "config.json", "size": 1024},
        {"rfilename": "model.safetensors", "size": 16_000_000_000},
    ],
    "safetensors": {
        "parameters": {"BF16": 8_000_000_000},
        "total": 8_000_000_000,
    },
}

MODELSCOPE_PAYLOAD = {
    "Code": 200,
    "Data": {
        "Architectures": ["Qwen3ForCausalLM"],
        "BackendSupport": {
            "model_id": "Qwen/Qwen3-8B",
            "backend_info": {
                "deploy_task": ["text", "emb"],
                "vllm": {"text": "0.9.2"},
                "sglang": {"text": "0.5.2"},
                "ollama": None,
            },
        },
        "Downloads": 456,
        "Frameworks": ["pytorch"],
        "Libraries": ["transformer", "safetensors"],
        "License": "apache-2.0",
        "ModelInfos": {
            "safetensor": {
                "files": [
                    {"name": "model.safetensors.index.json", "size": 2048},
                    {
                        "name": "model-00001-of-00005.safetensors",
                        "size": 3_200_000_000,
                    },
                ],
                "model_size": 8_190_735_360,
                "tensor_type": ["BF16"],
            }
        },
        "ModelType": ["qwen3"],
        "ReadMeContent": "Number of Parameters: 99B; Context Length: 131072",
        "Revision": "master",
        "Stars": 320,
        "StorageSize": 99_000_000_000,
        "Tasks": [{"Name": "text-generation"}],
    },
}


class ModelSourceTests(unittest.TestCase):
    def test_huggingface_rejects_boolean_counts_and_sizes(self) -> None:
        payload = deepcopy(HF_PAYLOAD)
        payload["downloads"] = True
        payload["likes"] = False
        payload["siblings"][1]["size"] = True
        payload["config"]["max_position_embeddings"] = True
        with patch(
            "gpustack_ctl.models.sources.huggingface.fetch_json",
            return_value=payload,
        ):
            metadata = fetch_huggingface_metadata(model="Qwen/Qwen3-8B")
        self.assertIsNone(metadata.download_count)
        self.assertIsNone(metadata.like_count)
        self.assertIsNone(metadata.weight_bytes)
        self.assertIsNone(metadata.context_window)

    def test_modelscope_rejects_boolean_counts_and_sizes(self) -> None:
        payload = deepcopy(MODELSCOPE_PAYLOAD)
        payload["Data"]["Downloads"] = True
        payload["Data"]["ModelInfos"]["safetensor"]["files"][1]["size"] = False
        payload["Data"]["max_position_embeddings"] = False
        with patch(
            "gpustack_ctl.models.sources.modelscope.fetch_json",
            return_value=payload,
        ):
            metadata = fetch_modelscope_metadata(model="Qwen/Qwen3-8B")
        self.assertIsNone(metadata.download_count)
        self.assertIsNone(metadata.weight_bytes)
        self.assertIsNone(metadata.context_window)

    def test_fetch_huggingface_metadata_normalizes_payload(self) -> None:
        with patch(
            "gpustack_ctl.models.sources.huggingface.fetch_json",
            return_value=HF_PAYLOAD,
        ) as fetch_json:
            metadata = fetch_huggingface_metadata(model="Qwen/Qwen3-8B")
        self.assertEqual(metadata.source, "huggingface")
        self.assertEqual(metadata.canonical_model_id, "Qwen/Qwen3-8B")
        self.assertEqual(metadata.pipeline_tag, "text-generation")
        self.assertEqual(metadata.architectures, ["Qwen3ForCausalLM"])
        self.assertEqual(metadata.model_types, ["qwen3"])
        self.assertEqual(metadata.license, "apache-2.0")
        self.assertEqual(metadata.context_window, 32768)
        self.assertEqual(metadata.source_url, "https://huggingface.co/Qwen/Qwen3-8B")
        self.assertEqual(metadata.parameter_count, 8_000_000_000)
        self.assertEqual(metadata.weight_bytes, 16_000_000_000)
        self.assertEqual(metadata.dtypes, ["BF16"])
        self.assertIn("text-generation-inference", metadata.backend_candidates)
        fetch_url = fetch_json.call_args.args[0]
        query = parse_qs(urlparse(fetch_url).query)
        self.assertEqual(query, {"blobs": ["true"]})

        profile = metadata.to_profile_dict()
        self.assertNotIn("raw", profile)
        self.assertEqual(profile["parameter_count"], 8_000_000_000)
        self.assertNotIn("parameter_count", profile["missing_evidence"])

    def test_huggingface_preserves_gated_private_and_missing_license_evidence(
        self,
    ) -> None:
        payload = deepcopy(HF_PAYLOAD)
        payload["private"] = True
        payload["gated"] = True
        payload["cardData"].pop("license")
        payload["tags"] = [
            tag for tag in payload["tags"] if not tag.startswith("license:")
        ]

        with patch(
            "gpustack_ctl.models.sources.huggingface.fetch_json",
            return_value=payload,
        ):
            metadata = fetch_huggingface_metadata(model="Qwen/Qwen3-8B")

        self.assertTrue(metadata.private)
        self.assertTrue(metadata.gated)
        self.assertIsNone(metadata.license)
        profile = metadata.to_profile_dict()
        self.assertIn("license", profile["missing_evidence"])
        self.assertNotIn("private", profile["missing_evidence"])
        self.assertNotIn("gated", profile["missing_evidence"])
        self.assertIn(
            "model_profile_evidence_incomplete",
            {warning["code"] for warning in profile["warnings"]},
        )

    def test_huggingface_hydrates_missing_config_from_resolved_sha(self) -> None:
        model_info = deepcopy(HF_PAYLOAD)
        model_info["config"].pop("max_position_embeddings")
        hydrated_config = {
            "architectures": ["Qwen3HydratedForCausalLM"],
            "model_type": "qwen3_hydrated",
            "max_position_embeddings": 40_960,
        }

        with patch(
            "gpustack_ctl.models.sources.huggingface.fetch_json",
            side_effect=[model_info, hydrated_config],
        ) as fetch_json:
            metadata = fetch_huggingface_metadata(
                model="Qwen/Qwen3-8B",
                revision="main",
            )

        self.assertEqual(metadata.revision, "abc123")
        self.assertEqual(metadata.architectures, ["Qwen3HydratedForCausalLM"])
        self.assertEqual(metadata.model_types, ["qwen3_hydrated"])
        self.assertEqual(metadata.context_window, 40_960)
        self.assertEqual(fetch_json.call_count, 2)

        model_info_url = urlparse(fetch_json.call_args_list[0].args[0])
        self.assertEqual(model_info_url.path, "/api/models/Qwen/Qwen3-8B/revision/main")
        self.assertEqual(
            parse_qs(model_info_url.query),
            {"blobs": ["true"]},
        )
        self.assertEqual(
            fetch_json.call_args_list[1].args[0],
            "https://huggingface.co/Qwen/Qwen3-8B/resolve/abc123/config.json",
        )
        source_response = metadata.to_source_response_dict()
        self.assertEqual(source_response["model_info"]["id"], "Qwen/Qwen3-8B")
        self.assertEqual(source_response["config"]["max_position_embeddings"], 40_960)

    def test_huggingface_config_failure_returns_partial_profile_warning(self) -> None:
        model_info = deepcopy(HF_PAYLOAD)
        model_info["config"].pop("max_position_embeddings")

        with patch(
            "gpustack_ctl.models.sources.huggingface.fetch_json",
            side_effect=[
                model_info,
                APIError(
                    "Remote source returned HTTP 404.",
                    code="remote_not_found",
                    details={"status_code": 404},
                ),
            ],
        ):
            metadata = fetch_huggingface_metadata(model="Qwen/Qwen3-8B")

        self.assertIsNone(metadata.context_window)
        self.assertEqual(metadata.parameter_count, 8_000_000_000)
        self.assertEqual(metadata.weight_bytes, 16_000_000_000)
        warning = next(
            item
            for item in metadata.warnings
            if item["code"] == "huggingface_config_unavailable"
        )
        self.assertEqual(warning["details"]["revision"], "abc123")
        self.assertEqual(warning["details"]["error_code"], "remote_not_found")

    def test_huggingface_missing_sha_does_not_fetch_floating_config(self) -> None:
        model_info = deepcopy(HF_PAYLOAD)
        model_info.pop("sha")
        model_info["config"].pop("max_position_embeddings")

        with patch(
            "gpustack_ctl.models.sources.huggingface.fetch_json",
            return_value=model_info,
        ) as fetch_json:
            metadata = fetch_huggingface_metadata(model="Qwen/Qwen3-8B")

        self.assertIsNone(metadata.revision)
        self.assertIsNone(metadata.context_window)
        self.assertEqual(fetch_json.call_count, 1)
        warning = next(
            item
            for item in metadata.warnings
            if item["code"] == "huggingface_config_unavailable"
        )
        self.assertEqual(warning["details"]["reason"], "resolved_revision_missing")

    def test_huggingface_exhausted_timeout_skips_config_request(self) -> None:
        model_info = deepcopy(HF_PAYLOAD)
        model_info["config"].pop("max_position_embeddings")

        with (
            patch(
                "gpustack_ctl.models.sources.huggingface.monotonic",
                side_effect=[100.0, 111.0],
            ),
            patch(
                "gpustack_ctl.models.sources.huggingface.fetch_json",
                return_value=model_info,
            ) as fetch_json,
        ):
            metadata = fetch_huggingface_metadata(
                model="Qwen/Qwen3-8B",
                timeout=10.0,
            )

        self.assertEqual(fetch_json.call_count, 1)
        warning = next(
            item
            for item in metadata.warnings
            if item["code"] == "huggingface_config_unavailable"
        )
        self.assertEqual(warning["details"]["reason"], "timeout_budget_exhausted")

    def test_huggingface_primary_request_failure_remains_fatal(self) -> None:
        with (
            patch(
                "gpustack_ctl.models.sources.huggingface.fetch_json",
                side_effect=APIError(
                    "Failed to reach remote model source.",
                    details={"reason": "timeout"},
                ),
            ),
            self.assertRaises(APIError),
        ):
            fetch_huggingface_metadata(model="Qwen/Qwen3-8B")

    def test_fetch_modelscope_metadata_normalizes_payload(self) -> None:
        with patch(
            "gpustack_ctl.models.sources.modelscope.fetch_json",
            return_value=MODELSCOPE_PAYLOAD,
        ):
            metadata = fetch_modelscope_metadata(model="Qwen/Qwen3-8B")
        self.assertEqual(metadata.source, "modelscope")
        self.assertEqual(metadata.canonical_model_id, "Qwen/Qwen3-8B")
        self.assertEqual(metadata.revision, "master")
        self.assertEqual(metadata.tasks, ["text-generation"])
        self.assertEqual(metadata.backend_candidates, ["vllm", "sglang"])
        self.assertEqual(metadata.tensor_types, ["BF16"])
        self.assertEqual(metadata.dtypes, ["BF16"])
        self.assertEqual(metadata.weight_bytes, 3_200_000_000)
        self.assertEqual(metadata.parameter_count, 8_190_735_360)
        self.assertEqual(metadata.like_count, 320)
        self.assertIsNone(metadata.context_window)
        self.assertEqual(metadata.file_count, 2)

        profile = metadata.to_profile_dict()
        self.assertEqual(
            profile["source_url"], "https://modelscope.cn/models/Qwen/Qwen3-8B"
        )
        self.assertNotIn("parameter_count", profile["missing_evidence"])
        self.assertNotIn("revision", profile["missing_evidence"])
        self.assertNotIn("like_count", profile["missing_evidence"])
        self.assertIn("context_window", profile["missing_evidence"])
        self.assertIn(
            "model_profile_evidence_incomplete",
            {item["code"] for item in profile["warnings"]},
        )

    def test_modelscope_preserves_reported_revision_when_request_differs(self) -> None:
        with patch(
            "gpustack_ctl.models.sources.modelscope.fetch_json",
            return_value=MODELSCOPE_PAYLOAD,
        ) as fetch_json:
            metadata = fetch_modelscope_metadata(
                model="Qwen/Qwen3-8B",
                revision="v1.0.0",
            )

        self.assertEqual(metadata.revision, "master")
        self.assertIn(
            "source_revision_unverified", {item["code"] for item in metadata.warnings}
        )
        query = parse_qs(urlparse(fetch_json.call_args.args[0]).query)
        self.assertEqual(query, {"Revision": ["v1.0.0"]})

    def test_modelscope_rejects_boolean_live_evidence_fields(self) -> None:
        payload = deepcopy(MODELSCOPE_PAYLOAD)
        payload["Data"]["ModelInfos"]["safetensor"]["model_size"] = True
        payload["Data"]["Stars"] = False
        payload["Data"]["Revision"] = True

        with patch(
            "gpustack_ctl.models.sources.modelscope.fetch_json",
            return_value=payload,
        ):
            metadata = fetch_modelscope_metadata(model="Qwen/Qwen3-8B")

        self.assertIsNone(metadata.parameter_count)
        self.assertIsNone(metadata.like_count)
        self.assertIsNone(metadata.revision)

    def test_modelscope_missing_license_remains_unknown(self) -> None:
        payload = deepcopy(MODELSCOPE_PAYLOAD)
        payload["Data"].pop("License")

        with patch(
            "gpustack_ctl.models.sources.modelscope.fetch_json",
            return_value=payload,
        ):
            metadata = fetch_modelscope_metadata(model="Qwen/Qwen3-8B")

        self.assertIsNone(metadata.license)
        self.assertIn("license", metadata.to_profile_dict()["missing_evidence"])

    def test_huggingface_profile_does_not_infer_incomplete_weight_manifest(
        self,
    ) -> None:
        payload = deepcopy(HF_PAYLOAD)
        payload["siblings"][1].pop("size")

        with patch(
            "gpustack_ctl.models.sources.huggingface.fetch_json",
            return_value=payload,
        ):
            metadata = fetch_huggingface_metadata(model="Qwen/Qwen3-8B")

        self.assertIsNone(metadata.weight_bytes)
        self.assertIn("weight_bytes", metadata.to_profile_dict()["missing_evidence"])

    def test_modelscope_profile_does_not_infer_incomplete_weight_manifest(self) -> None:
        payload = deepcopy(MODELSCOPE_PAYLOAD)
        payload["Data"]["ModelInfos"]["safetensor"]["files"][1].pop("size")

        with patch(
            "gpustack_ctl.models.sources.modelscope.fetch_json",
            return_value=payload,
        ):
            metadata = fetch_modelscope_metadata(model="Qwen/Qwen3-8B")

        self.assertIsNone(metadata.weight_bytes)
        self.assertIn("weight_bytes", metadata.to_profile_dict()["missing_evidence"])

    def test_search_huggingface_models_normalizes_list_payload(self) -> None:
        with patch(
            "gpustack_ctl.models.sources.huggingface.fetch_json_payload",
            return_value=[
                {
                    "id": "Qwen/Qwen3-8B",
                    "private": False,
                    "pipeline_tag": "text-generation",
                    "library_name": "transformers",
                    "tags": ["qwen3", "text-generation-inference"],
                    "downloads": 123,
                    "likes": 8,
                }
            ],
        ):
            results = search_huggingface_models(query="qwen3", limit=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].canonical_model_id, "Qwen/Qwen3-8B")
        self.assertEqual(results[0].pipeline_tag, "text-generation")
        self.assertIn("text-generation-inference", results[0].backend_candidates)

    def test_search_modelscope_models_requires_owner_context(self) -> None:
        with patch("gpustack_ctl.models.sources.modelscope.put_json") as put_json:
            results = search_modelscope_models(query="qwen3", limit=1)

        self.assertEqual(results, [])
        put_json.assert_not_called()

    def test_search_modelscope_models_normalizes_owner_list_payload(self) -> None:
        with patch(
            "gpustack_ctl.models.sources.modelscope.put_json",
            return_value={
                "Code": 200,
                "Data": {
                    "Models": [
                        {
                            "Path": "Qwen",
                            "Name": "Qwen3-8B",
                            "Architectures": ["Qwen3ForCausalLM"],
                            "BackendSupport": {
                                "model_id": "Qwen/Qwen3-8B",
                                "backend_info": {"vllm": {"text": "0.9.2"}},
                            },
                            "Downloads": 456,
                            "Libraries": ["safetensors"],
                            "ModelType": ["qwen3"],
                            "Revision": "master",
                            "Tasks": [{"Name": "text-generation"}],
                        }
                    ]
                },
            },
        ) as put_json:
            results = search_modelscope_models(query="Qwen/qwen3", limit=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].canonical_model_id, "Qwen/Qwen3-8B")
        self.assertEqual(results[0].revision, "master")
        self.assertEqual(results[0].tasks, ["text-generation"])
        put_json.assert_called_once()

    def test_search_modelscope_models_tolerates_non_list_tasks(self) -> None:
        with patch(
            "gpustack_ctl.models.sources.modelscope.put_json",
            return_value={
                "Code": 200,
                "Data": {
                    "Models": [
                        {
                            "Path": "Qwen",
                            "Name": "Qwen3-8B",
                            "BackendSupport": {
                                "model_id": "Qwen/Qwen3-8B",
                                "backend_info": {"deploy_task": "text-generation"},
                            },
                            "Tasks": None,
                        }
                    ]
                },
            },
        ):
            results = search_modelscope_models(query="Qwen/qwen3", limit=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].tasks, ["text-generation"])

    def test_fetch_local_path_metadata_normalizes_directory_with_config(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "Qwen3-8B"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen3ForCausalLM"],
                        "model_type": "qwen3",
                        "max_position_embeddings": 32768,
                        "torch_dtype": "bfloat16",
                    }
                ),
                encoding="utf-8",
            )
            (model_dir / "model.safetensors").write_text("weights", encoding="utf-8")

            metadata = fetch_local_path_metadata(model=str(model_dir))

        self.assertEqual(metadata.source, "local_path")
        self.assertEqual(metadata.model_id, str(model_dir))
        self.assertEqual(metadata.canonical_model_id, "local/Qwen3-8B")
        self.assertEqual(metadata.pipeline_tag, "text-generation")
        self.assertEqual(metadata.architectures, ["Qwen3ForCausalLM"])
        self.assertEqual(metadata.model_types, ["qwen3"])
        self.assertEqual(metadata.context_window, 32768)
        self.assertEqual(metadata.tensor_types, ["BF16"])
        self.assertEqual(metadata.dtypes, ["BF16"])
        self.assertEqual(metadata.weight_bytes, len("weights"))
        self.assertIn("transformers", metadata.libraries)
        self.assertIn("safetensors", metadata.libraries)
        self.assertFalse(metadata.warnings)

    def test_fetch_local_path_metadata_allows_unobserved_absolute_path_with_warnings(
        self,
    ) -> None:
        metadata = fetch_local_path_metadata(
            model="/__gpustack_skills_missing__/Qwen3-8B.gguf"
        )

        self.assertEqual(metadata.source, "local_path")
        self.assertEqual(metadata.canonical_model_id, "local/Qwen3-8B")
        self.assertEqual(metadata.quantizations, ["gguf"])
        self.assertEqual(metadata.backend_candidates, ["custom"])
        self.assertEqual(metadata.pipeline_tag, "text-generation")
        self.assertEqual(
            {item["code"] for item in metadata.warnings},
            {
                "local_path_not_observable_from_control_machine",
                "local_path_metadata_sparse",
            },
        )

    def test_fetch_local_path_metadata_preserves_dots_in_unobserved_directory_name(
        self,
    ) -> None:
        metadata = fetch_local_path_metadata(
            model="/__gpustack_skills_missing__/Qwen2.5-0.5B-Instruct"
        )

        self.assertEqual(
            metadata.canonical_model_id,
            "local/Qwen2.5-0.5B-Instruct",
        )

    def test_fetch_local_path_metadata_truncates_large_directory_scan(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "LargeModel"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen3ForCausalLM"],
                        "model_type": "qwen3",
                    }
                ),
                encoding="utf-8",
            )
            for index in range(205):
                (model_dir / f"model-{index:05d}.safetensors").write_text(
                    "weights", encoding="utf-8"
                )

            metadata = fetch_local_path_metadata(model=str(model_dir))

        warning = next(
            item
            for item in metadata.warnings
            if item["code"] == "local_path_scan_truncated"
        )
        self.assertEqual(metadata.file_count, 200)
        self.assertTrue(metadata.raw["scan"]["truncated"])
        self.assertEqual(warning["details"]["max_file_names"], 200)
        self.assertEqual(warning["details"]["observed_file_names"], 200)
        self.assertIn("safetensors", metadata.libraries)

    def test_dispatch_selects_source_fetcher(self) -> None:
        with patch("gpustack_ctl.models.sources.fetch_huggingface_metadata") as fetcher:
            fetcher.return_value = object()
            result = fetch_model_metadata(source="huggingface", model="Qwen/Qwen3-8B")
        self.assertIs(result, fetcher.return_value)

    def test_dispatch_selects_local_path_fetcher(self) -> None:
        with patch("gpustack_ctl.models.sources.fetch_local_path_metadata") as fetcher:
            fetcher.return_value = object()
            result = fetch_model_metadata(
                source="local_path", model="/models/Qwen3-8B.gguf"
            )
        self.assertIs(result, fetcher.return_value)

    def test_empty_model_id_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            fetch_huggingface_metadata(model="   ")

    def test_local_path_rejects_relative_path(self) -> None:
        with self.assertRaises(ValidationError):
            fetch_local_path_metadata(model="models/Qwen3-8B.gguf")

    def test_unsupported_source_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            fetch_model_metadata(source="unknown", model="Qwen/Qwen3-8B")

    def test_modelscope_non_success_code_raises_api_error(self) -> None:
        with (
            patch(
                "gpustack_ctl.models.sources.modelscope.fetch_json",
                return_value={"Code": 500, "Message": "bad"},
            ),
            self.assertRaises(APIError),
        ):
            fetch_modelscope_metadata(model="Qwen/Qwen3-8B")

    def test_source_transport_rejects_disallowed_schemes_before_network(self) -> None:
        for bad_url in (
            "file:///etc/passwd",
            "ftp://example.com/model.json",
            "/relative/path",
        ):
            with self.subTest(url=bad_url):
                with (
                    patch(
                        "httpx.Client.send",
                        side_effect=AssertionError("network must not run"),
                    ),
                    self.assertRaises(ValidationError) as ctx,
                ):
                    fetch_json_payload(bad_url)
                self.assertEqual(
                    ctx.exception.details["reason"], "unsupported_url_scheme"
                )

    def test_put_json_never_follows_redirects_and_redacts_error_details(self) -> None:
        import httpx

        sent_urls: list[str] = []

        def fake_send(self_client, request, **_kwargs):
            sent_urls.append(str(request.url))
            return httpx.Response(
                307,
                headers={"Location": "https://other.example/api/v1/models"},
                json={"secret": "do-not-leak"},
            )

        with (
            patch("httpx.Client.send", autospec=True, side_effect=fake_send),
            self.assertRaises(APIError) as ctx,
        ):
            put_json(
                "https://user:put-secret@www.modelscope.cn/api/v1/models?token=sec",
                payload={"Search": "qwen"},
            )

        self.assertEqual(len(sent_urls), 1)
        self.assertEqual(ctx.exception.details["status_code"], 307)
        self.assertEqual(ctx.exception.details["url"], "https://www.modelscope.cn")
        self.assertTrue(ctx.exception.details["response_body_omitted"])
        self.assertNotIn("response", ctx.exception.details)
        serialized = json.dumps(ctx.exception.details)
        self.assertNotIn("put-secret", serialized)
        self.assertNotIn("do-not-leak", serialized)

    def test_fetch_json_validates_get_redirects_and_redacts_urls_and_errors(
        self,
    ) -> None:
        import httpx

        seen: list[tuple[str, dict[str, str]]] = []

        def redirect_then_ok(self_client, request, **_kwargs):
            seen.append((str(request.url), dict(request.headers)))
            if len(seen) == 1:
                return httpx.Response(
                    302,
                    headers={"Location": "https://cdn.huggingface.co/config.json"},
                )
            return httpx.Response(200, json={"architectures": ["Qwen3"]})

        with patch("httpx.Client.send", autospec=True, side_effect=redirect_then_ok):
            data = fetch_json(
                "https://huggingface.co/Qwen/Qwen3-8B/resolve/abc/config.json",
                headers={"Authorization": "Bearer hf-secret"},
            )
        self.assertEqual(data, {"architectures": ["Qwen3"]})
        self.assertEqual(len(seen), 2)
        self.assertNotIn("authorization", {k.lower() for k in seen[1][1]})

        def redirect_to_file(self_client, request, **_kwargs):
            return httpx.Response(302, headers={"Location": "file:///etc/passwd"})

        with (
            patch("httpx.Client.send", autospec=True, side_effect=redirect_to_file),
            self.assertRaises(ValidationError) as bad_redir,
        ):
            fetch_json("https://huggingface.co/Qwen/Qwen3-8B/resolve/abc/config.json")
        self.assertEqual(
            bad_redir.exception.details["reason"], "unsupported_url_scheme"
        )

        def transport_fail(self_client, request, **_kwargs):
            raise httpx.ConnectError(
                "connect failed for https://u:net-secret@huggingface.co/api?k=1",
                request=request,
            )

        with (
            patch("httpx.Client.send", autospec=True, side_effect=transport_fail),
            self.assertRaises(APIError) as net_err,
        ):
            fetch_json("https://u:net-secret@huggingface.co/api?k=1")
        self.assertEqual(net_err.exception.details["url"], "https://huggingface.co")
        self.assertNotIn("net-secret", json.dumps(net_err.exception.details))

        with (
            patch(
                "httpx.Client.send",
                autospec=True,
                return_value=httpx.Response(200, json=[1, 2]),
            ),
            self.assertRaises(APIError) as non_obj_err,
        ):
            fetch_json("https://u:obj-secret@huggingface.co/api")
        self.assertEqual(non_obj_err.exception.details["url"], "https://huggingface.co")
        self.assertNotIn("obj-secret", json.dumps(non_obj_err.exception.details))

    def test_fetch_json_configures_explicit_tls_and_proxy_policy(self) -> None:
        import ssl

        import httpx

        captured: list[dict[str, object]] = []
        real_client = httpx.Client

        def recording_client(*args, **kwargs):
            captured.append(dict(kwargs))
            return real_client(
                *args,
                **{
                    **kwargs,
                    "transport": httpx.MockTransport(
                        lambda req: httpx.Response(200, json={"ok": True})
                    ),
                },
            )

        with patch(
            "gpustack_ctl.models.sources.base.httpx.Client",
            side_effect=recording_client,
        ):
            self.assertEqual(
                fetch_json("https://huggingface.co/api/models/a"), {"ok": True}
            )
            self.assertEqual(
                fetch_json("http://127.0.0.1:8080/api/models/a"), {"ok": True}
            )

        self.assertEqual(len(captured), 2)
        self.assertFalse(captured[0]["follow_redirects"])
        self.assertTrue(captured[0]["trust_env"])
        self.assertIsInstance(captured[0]["verify"], ssl.SSLContext)
        self.assertFalse(captured[1]["follow_redirects"])
        self.assertFalse(captured[1]["trust_env"])
