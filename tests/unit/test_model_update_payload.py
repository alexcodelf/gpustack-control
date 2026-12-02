from __future__ import annotations

import sys
import unittest
from enum import Enum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.core.errors import DependencyError, ValidationError
from gpustack_ctl.core.redaction import redact_sensitive_fields
from gpustack_ctl.models.model_observation import (
    normalize_model,
    normalize_model_for_update,
)
from gpustack_ctl.models.model_update_payload import (
    ModelUpdateRequest,
    build_model_update_payload,
    prepare_model_update,
    validate_model_update_request,
    validate_model_update_server_capabilities,
)


class ModelUpdatePayloadTests(unittest.TestCase):
    def test_redact_sensitive_fields_keeps_non_secret_token_counts(self) -> None:
        value = {
            "env": {"HF_TOKEN": "secret"},
            "speculative_config": {"num_draft_tokens": 3, "tokenizer": "qwen"},
            "token_count": 262_144,
            "metadata": {"api_key": "secret", "owner": "tests"},
            "connection": {"accessToken": "secret"},
            "headers": {"Authorization": "Bearer secret"},
            "credentials": {"username": "runner", "value": "secret"},
            "cookie": "session=secret",
            "sessionData": {"id": "secret"},
            "bearer-value": "secret",
        }

        self.assertEqual(
            redact_sensitive_fields(value, drop_fields={"env"}),
            {
                "speculative_config": {"num_draft_tokens": 3, "tokenizer": "qwen"},
                "token_count": 262_144,
                "metadata": {"owner": "tests"},
            },
        )

    def test_public_model_normalization_drops_environment_and_nested_credentials(
        self,
    ) -> None:
        normalized = normalize_model(
            {
                "id": 1,
                "name": "qwen-main",
                "env": {"HF_TOKEN": "secret"},
                "meta": {"api_key": "secret", "owner": "tests"},
            }
        )

        self.assertNotIn("env", normalized)
        self.assertEqual(normalized["meta"], {"owner": "tests"})

    def test_patch_supports_declared_future_fields_after_openapi_validation(
        self,
    ) -> None:
        request = ModelUpdateRequest(
            patch={"future_setting": {"enabled": True}},
        )
        document = _openapi_document(
            {"future_setting": {"type": "object", "nullable": True}}
        )

        from gpustack_ctl.models.model_update_payload import validate_model_update_patch

        normalized = validate_model_update_patch(
            request.patch_dict(), openapi_document=document, require_openapi=True
        )
        self.assertEqual(normalized["future_setting"], {"enabled": True})
        self.assertEqual(request.patch_dict()["future_setting"], {"enabled": True})

    def test_patch_rejects_server_managed_fields_and_explicit_conflicts(self) -> None:
        with self.assertRaises(ValidationError):
            ModelUpdateRequest(patch={"ready_replicas": 2})

        with self.assertRaises(ValidationError) as ctx:
            ModelUpdateRequest({"description": "new"}, patch={"description": "other"})
        self.assertEqual(ctx.exception.details["fields"], ["description"])

    def test_replicas_with_enabled_schedule_is_rejected_before_write(self) -> None:
        schedule = {
            "enabled": True,
            "paused": False,
            "baseline_replicas": 1,
            "rules": [
                {
                    "start_cron": "0 9 * * *",
                    "duration_seconds": 3600,
                    "replicas": 2,
                }
            ],
        }
        for enabled in (True, False):
            for paused in (False, True):
                candidate = {**schedule, "enabled": enabled, "paused": paused}
                for values, patch in (
                    ({"replicas": 3, "scaling_schedule": candidate}, {}),
                    ({}, {"replicas": 3, "scaling_schedule": candidate}),
                    ({"replicas": 3}, {"scaling_schedule": candidate}),
                    ({"scaling_schedule": candidate}, {"replicas": 3}),
                ):
                    with self.subTest(
                        enabled=enabled, paused=paused, values=values, patch=patch
                    ):
                        if enabled:
                            with self.assertRaises(ValidationError) as caught:
                                ModelUpdateRequest(values, patch=patch)
                            self.assertEqual(
                                caught.exception.details["reason"],
                                "replicas_managed_by_scaling_schedule",
                            )
                            self.assertIn("disable", str(caught.exception))
                            self.assertNotIn(
                                "pause the schedule", str(caught.exception)
                            )
                        else:
                            request = ModelUpdateRequest(values, patch=patch)
                            self.assertEqual(request.all_values()["replicas"], 3)

    def test_stored_enabled_schedule_rejects_replica_changes(self) -> None:
        for paused in (False, True):
            model = {
                "name": "qwen-main",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-0.6B",
                "replicas": 1,
                "scaling_schedule": {"enabled": True, "paused": paused},
            }
            for values, patch in (({"replicas": 2}, {}), ({}, {"replicas": 2})):
                with self.subTest(paused=paused, values=values, patch=patch):
                    with self.assertRaises(ValidationError) as caught:
                        prepare_model_update(
                            model, ModelUpdateRequest(values, patch=patch)
                        )
                    self.assertEqual(
                        caught.exception.details["reason"],
                        "replicas_managed_by_scaling_schedule",
                    )

            for overrides in (
                {"replicas": 1},
                {"replicas": 2, "scaling_schedule": {"enabled": False}},
                {"replicas": 2, "scaling_schedule": None},
                {"description": "updated"},
            ):
                with self.subTest(paused=paused, overrides=overrides):
                    prepared = prepare_model_update(
                        model, ModelUpdateRequest(overrides)
                    )
                    for field, value in overrides.items():
                        self.assertEqual(prepared.payload[field], value)

    def test_replicas_in_patch_conflicts_with_schedule_value(self) -> None:
        schedule = {
            "enabled": True,
            "baseline_replicas": 1,
            "rules": [
                {
                    "start_cron": "0 9 * * *",
                    "duration_seconds": 3600,
                    "replicas": 2,
                }
            ],
        }
        with self.assertRaises(ValidationError) as caught:
            ModelUpdateRequest({"scaling_schedule": schedule}, patch={"replicas": 2})
        self.assertEqual(
            caught.exception.details["reason"],
            "replicas_managed_by_scaling_schedule",
        )

    def test_patch_rejects_openapi_read_only_field(self) -> None:
        from gpustack_ctl.models.model_update_payload import validate_model_update_patch

        with self.assertRaises(ValidationError) as ctx:
            validate_model_update_patch(
                {"future_setting": True},
                openapi_document=_openapi_document(
                    {"future_setting": {"type": "boolean", "readOnly": True}}
                ),
                require_openapi=True,
            )

        self.assertEqual(ctx.exception.details["fields"], ["future_setting"])

    def test_version_gated_field_rejects_openapi_read_only_property(self) -> None:
        with self.assertRaises(DependencyError) as ctx:
            validate_model_update_server_capabilities(
                {"scaling_schedule"},
                openapi_document=_openapi_document(
                    {"scaling_schedule": {"type": "object", "readOnly": True}}
                ),
            )

        self.assertEqual(
            ctx.exception.details["reason"], "model_update_fields_read_only"
        )

    def test_unknown_patch_requires_openapi_only_at_management_validation_seam(
        self,
    ) -> None:
        request = ModelUpdateRequest(patch={"future_setting": True})
        from gpustack_ctl.models.model_update_payload import validate_model_update_patch

        with self.assertRaises(DependencyError) as ctx:
            validate_model_update_patch(request.patch_dict(), require_openapi=True)
        self.assertEqual(ctx.exception.details["reason"], "schema_unavailable")

    def test_openapi_patch_resolves_ref_and_allof_properties(self) -> None:
        document = {
            "components": {
                "schemas": {
                    "ModelBase": {
                        "type": "object",
                        "properties": {"future_count": {"type": "integer"}},
                    },
                    "ModelUpdate": {
                        "allOf": [{"$ref": "#/components/schemas/ModelBase"}],
                    },
                }
            },
            "paths": {
                "/v2/models/{id}": {
                    "put": {
                        "requestBody": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/ModelUpdate"
                                    }
                                }
                            }
                        }
                    }
                }
            },
        }
        from gpustack_ctl.models.model_update_payload import validate_model_update_patch

        self.assertEqual(
            validate_model_update_patch(
                {"future_count": 2},
                openapi_document=document,
                require_openapi=True,
            )["future_count"],
            2,
        )

    def test_openapi_patch_accepts_nullable_union(self) -> None:
        from gpustack_ctl.models.model_update_payload import validate_model_update_patch

        document = _openapi_document({"future_setting": {"type": ["string", "null"]}})
        self.assertIsNone(
            validate_model_update_patch(
                {"future_setting": None},
                openapi_document=document,
                require_openapi=True,
            )["future_setting"]
        )

    def test_payload_includes_unknown_patch_after_schema_validation(self) -> None:
        payload = build_model_update_payload(
            {
                "id": 1,
                "name": "qwen-main",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
            },
            overrides=ModelUpdateRequest(patch={"future_setting": True}),
        )

        self.assertTrue(payload["future_setting"])

    def test_payload_rebases_prefixed_lora_names_when_model_is_renamed(self) -> None:
        payload = build_model_update_payload(
            {
                "id": 1,
                "name": "old-model",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "lora_list": [
                    {"lora_name": "old-model:adapter", "lora_repo_name": "org/a"}
                ],
            },
            overrides={"name": "new-model"},
        )

        self.assertEqual(payload["lora_list"][0]["lora_name"], "adapter")

    def test_build_model_update_payload_sends_only_context_and_overrides(
        self,
    ) -> None:
        payload = build_model_update_payload(
            {
                "id": 1,
                "name": "qwen-main",
                "description": "test model",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "replicas": 1,
                "backend": "vLLM",
                "distributed_inference_across_workers": False,
                "meta": {"owner": "tests"},
                "categories": ["llm"],
            },
            overrides={"replicas": 3},
        )

        self.assertEqual(payload["name"], "qwen-main")
        self.assertEqual(payload["source"], "huggingface")
        self.assertEqual(payload["huggingface_repo_id"], "Qwen/Qwen3-8B")
        self.assertEqual(payload["replicas"], 3)
        self.assertEqual(payload["distributed_inference_across_workers"], False)
        self.assertNotIn("backend", payload)
        self.assertNotIn("description", payload)
        self.assertNotIn("meta", payload)
        self.assertNotIn("categories", payload)
        self.assertNotIn("id", payload)

    def test_build_model_update_payload_validates_source_specific_identity(
        self,
    ) -> None:
        with self.assertRaises(ValidationError) as ctx:
            build_model_update_payload(
                {
                    "id": 1,
                    "name": "qwen-main",
                    "source": "huggingface",
                },
                overrides={"replicas": 0},
            )

        self.assertEqual(ctx.exception.details["field"], "huggingface_repo_id")

    def test_build_model_update_payload_drops_irrelevant_source_identity_fields(
        self,
    ) -> None:
        payload = build_model_update_payload(
            {
                "id": 1,
                "name": "qwen-main",
                "source": "model_scope",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "model_scope_model_id": "Qwen/Qwen3-8B-Instruct",
                "model_scope_file_path": "Qwen3-8B-Instruct",
            },
            overrides={"replicas": 1},
        )

        self.assertEqual(payload["model_scope_model_id"], "Qwen/Qwen3-8B-Instruct")
        self.assertNotIn("model_scope_file_path", payload)
        self.assertNotIn("huggingface_repo_id", payload)

    def test_build_model_update_payload_clears_old_source_identity_on_switch(
        self,
    ) -> None:
        to_modelscope = build_model_update_payload(
            {
                "id": 1,
                "name": "qwen-main",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "huggingface_filename": "model.safetensors",
            },
            overrides={
                "source": "modelscope",
                "model_scope_model_id": "Qwen/Qwen3-8B-Instruct",
            },
        )

        self.assertIsNone(to_modelscope["huggingface_repo_id"])
        self.assertIsNone(to_modelscope["huggingface_filename"])
        self.assertEqual(
            to_modelscope["model_scope_model_id"], "Qwen/Qwen3-8B-Instruct"
        )

        to_huggingface = build_model_update_payload(
            {
                "id": 1,
                "name": "qwen-main",
                "source": "model_scope",
                "model_scope_model_id": "Qwen/Qwen3-8B-Instruct",
                "model_scope_file_path": "Qwen3-8B-Instruct",
            },
            overrides={
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-0.5B",
            },
        )

        self.assertIsNone(to_huggingface["model_scope_model_id"])
        self.assertIsNone(to_huggingface["model_scope_file_path"])
        self.assertEqual(to_huggingface["huggingface_repo_id"], "Qwen/Qwen3-0.5B")

    def test_build_model_update_payload_accepts_enum_source_values(self) -> None:
        class _Source(Enum):
            HUGGING_FACE = "huggingface"

        payload = build_model_update_payload(
            {
                "id": 1,
                "name": "qwen-main",
                "source": _Source.HUGGING_FACE,
                "huggingface_repo_id": "Qwen/Qwen3-8B",
            },
            overrides={"replicas": 0},
        )

        self.assertEqual(payload["source"], "huggingface")
        self.assertEqual(payload["huggingface_repo_id"], "Qwen/Qwen3-8B")
        self.assertEqual(payload["replicas"], 0)

    def test_build_model_update_payload_does_not_send_unmodified_optional_identity(
        self,
    ) -> None:
        payload = build_model_update_payload(
            {
                "id": 1,
                "name": "qwen-main",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "huggingface_filename": None,
            },
            overrides={"replicas": 0},
        )

        self.assertNotIn("huggingface_filename", payload)

    def test_build_model_update_payload_sends_explicit_optional_identity_null(
        self,
    ) -> None:
        payload = build_model_update_payload(
            {
                "id": 1,
                "name": "qwen-main",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
            },
            overrides={"replicas": 0, "huggingface_filename": None},
        )

        self.assertIn("huggingface_filename", payload)
        self.assertIsNone(payload["huggingface_filename"])

    def test_build_model_update_payload_preserves_explicit_null_and_excludes_server_fields(
        self,
    ) -> None:
        payload = build_model_update_payload(
            {
                "id": 1,
                "name": "qwen-main",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "description": "old description",
                "env": {"OLD": "value"},
                "ready_replicas": 1,
                "owner_principal_id": 42,
                "created_at": "2026-05-17T09:00:00Z",
            },
            overrides={"description": None, "env": None},
        )

        self.assertIsNone(payload["description"])
        self.assertIsNone(payload["env"])
        self.assertNotIn("id", payload)
        self.assertNotIn("ready_replicas", payload)
        self.assertNotIn("owner_principal_id", payload)
        self.assertNotIn("created_at", payload)

    def test_build_model_update_payload_does_not_send_unmodified_nullable_fields(
        self,
    ) -> None:
        payload = build_model_update_payload(
            {
                "id": 1,
                "name": "qwen-main",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "description": None,
                "meta": None,
                "env": None,
            },
            overrides={"replicas": 1},
        )

        self.assertNotIn("description", payload)
        self.assertNotIn("meta", payload)
        self.assertNotIn("env", payload)

    def test_build_model_update_payload_preserves_custom_runner_discriminator(
        self,
    ) -> None:
        payload = build_model_update_payload(
            {
                "name": "custom-model",
                "source": "local_path",
                "local_path": "/models/custom",
                "backend": "Custom",
                "run_command": "python -m server",
                "image_name": "registry/custom:latest",
                "distributed_inference_across_workers": False,
            },
            overrides={"replicas": 2},
        )

        self.assertEqual(payload["backend"], "Custom")
        self.assertNotIn("run_command", payload)
        self.assertNotIn("image_name", payload)

    def test_build_model_update_payload_rebases_lora_only_for_rename(self) -> None:
        payload = build_model_update_payload(
            {
                "name": "old-model",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "lora_list": [
                    {"lora_name": "old-model:adapter", "lora_repo_name": "org/a"}
                ],
            },
            overrides={"replicas": 2},
        )

        self.assertNotIn("lora_list", payload)

        renamed = build_model_update_payload(
            {
                "name": "old-model",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "lora_list": [
                    {"lora_name": "old-model:adapter", "lora_repo_name": "org/a"}
                ],
            },
            overrides={"name": "new-model"},
        )

        self.assertEqual(renamed["lora_list"][0]["lora_name"], "adapter")

    def test_normalize_model_keeps_legacy_defaults_for_bounded_outputs(self) -> None:
        model = {"id": 1, "name": "qwen-main", "categories": None, "meta": None}

        normalized = normalize_model(model)
        self.assertEqual(normalized["categories"], [])
        self.assertEqual(normalized["meta"], {})

        update_snapshot = normalize_model_for_update(model)
        self.assertIsNone(update_snapshot["categories"])
        self.assertIsNone(update_snapshot["meta"])

    def test_model_update_request_rejects_non_object_input(self) -> None:
        with self.assertRaises(ValidationError):
            ModelUpdateRequest([("replicas", 1)])  # type: ignore[arg-type]

        with self.assertRaises(ValidationError):
            validate_model_update_request([("replicas", 1)])  # type: ignore[arg-type]

    def test_scaling_schedule_rejects_null_rule_replicas(self) -> None:
        with self.assertRaises(ValidationError) as ctx:
            validate_model_update_request(
                {
                    "scaling_schedule": {
                        "enabled": False,
                        "rules": [{"replicas": None}],
                    }
                }
            )

        self.assertEqual(
            ctx.exception.details["field"],
            "scaling_schedule.rules[0].replicas",
        )

    def test_scaling_schedule_leaves_cron_semantics_to_gpustack(self) -> None:
        request = ModelUpdateRequest(
            {
                "scaling_schedule": {
                    "enabled": True,
                    "baseline_replicas": 1,
                    "rules": [
                        {
                            "start_cron": "@daily",
                            "duration_seconds": 3600,
                            "replicas": 2,
                        }
                    ],
                }
            }
        )

        self.assertEqual(
            request.as_dict()["scaling_schedule"]["rules"][0]["start_cron"],
            "@daily",
        )

    def test_gpu_selector_does_not_add_an_upstream_range_constraint(self) -> None:
        request = ModelUpdateRequest(
            {"gpu_selector": {"gpu_ids": [], "gpus_per_replica": 0}}
        )

        self.assertEqual(
            request.as_dict()["gpu_selector"]["gpus_per_replica"],
            0,
        )

    def test_gpu_selector_removes_null_members_and_collapses_empty_object(
        self,
    ) -> None:
        partial = ModelUpdateRequest(
            {"gpu_selector": {"gpu_ids": None, "gpus_per_replica": 1}}
        )
        empty = ModelUpdateRequest(
            {"gpu_selector": {"gpu_ids": None, "gpus_per_replica": None}}
        )

        self.assertEqual(partial.as_dict()["gpu_selector"], {"gpus_per_replica": 1})
        self.assertIsNone(empty.as_dict()["gpu_selector"])


if __name__ == "__main__":
    unittest.main()


def _openapi_document(properties: dict[str, dict]) -> dict:
    return {
        "paths": {
            "/v2/models/{id}": {
                "put": {
                    "requestBody": {
                        "content": {
                            "application/json": {"schema": {"properties": properties}}
                        }
                    }
                }
            }
        }
    }
