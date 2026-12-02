"""Model, schema and runtime-log samples shared by recovery tests."""

from __future__ import annotations

from gpustack_ctl.models.model_update_payload import (
    MODEL_UPDATE_SCHEMA,
    MODEL_UPDATE_VERSION_GATED_FIELDS,
)


def startup_logs(context: int = 131072) -> str:
    return (
        "(APIServer pid=1) INFO 09-19 14:00:00 [api_utils.py:272] non-default args: "
        + repr(
            {
                "enable_auto_tool_choice": True,
                "tool_call_parser": "qwen3_coder",
                "reasoning_parser": "qwen3",
                "max_model_len": context,
            }
        )
        + "\n(EngineCore pid=2) INFO 09-19 14:00:01 [core.py:122] Initializing a V1 LLM engine (v0.28.0) with config: "
        + f"model='local', max_seq_len={context}, kv_cache_dtype=fp8, tensor_parallel_size=1, pipeline_parallel_size=1, speculative_config=None\n"
    )


RUNTIME_PARAMETERS = [
    "--max-model-len=262144",
    "--reasoning-parser=qwen3",
    "--enable-auto-tool-choice",
    "--tool-call-parser=qwen3_coder",
    "--kv-cache-dtype=fp8",
]

RUNTIME_METADATA = {
    "gpustack_control_deployment_name": "qwen-test",
    "gpustack_control_route_name": "qwen-test",
    "gpustack_control_plan_hash": "a" * 64,
    "gpustack_control_plan_id": "plan-" + "a" * 12,
    "gpustack_control_selection": "recommended",
    "max_model_len": 262144,
}


def schema_document(*, supported=False):
    fields = (
        set(MODEL_UPDATE_SCHEMA)
        if supported
        else set(MODEL_UPDATE_SCHEMA) - MODEL_UPDATE_VERSION_GATED_FIELDS
    )
    return {
        "openapi": "3.1.0",
        "components": {
            "schemas": {
                name: {
                    "type": "object",
                    "properties": {field: {} for field in sorted(fields)},
                }
                for name in ("ModelCreate", "ModelUpdate", "ModelPublic")
            }
        },
    }


def legacy_model():
    return {
        k: v
        for k, v in complete_model().items()
        if k not in MODEL_UPDATE_VERSION_GATED_FIELDS
    }


def complete_model():
    model = {
        field: None for field, spec in MODEL_UPDATE_SCHEMA.items() if spec.nullable
    }
    model.update(
        _model(),
        revision_history_limit=10,
        categories=[],
        placement_strategy="spread",
        access_policy="public",
        env={},
        meta={},
        run_command=None,
        backend_parameters=[],
        native_anthropic_api=False,
    )
    return model


def _model() -> dict:
    return {
        "id": 10,
        "name": "demo",
        "source": "local_path",
        "local_path": "/models/demo",
        "replicas": 1,
        "backend": "vllm",
        "cluster_id": 2,
    }
