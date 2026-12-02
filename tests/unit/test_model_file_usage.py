"""Tests for relating cached model files to deployments."""

from gpustack_ctl.models.model_file_usage import (
    summarise_disk_use,
    summarise_file_usage,
)

GIB = 1024**3

FILES = [
    {
        "id": 18,
        "path": "/var/lib/gpustack/cache/model_scope/Eco-Tech/DeepSeek-w8a8",
        "size": 291 * GIB,
        "ready": True,
    },
    {
        "id": 20,
        "path": "/var/lib/gpustack/cache/model_scope/Eco-Tech/DeepSeek-mtp",
        "size": 279 * GIB,
        "ready": True,
    },
    {
        "id": 10,
        "path": "/var/lib/gpustack/cache/huggingface/shawnw3i/Huihui-Qwen",
        "size": 18 * GIB,
        "ready": True,
    },
]

MODELS = [
    {
        "id": 92,
        "name": "dsv4-flash-w8a8",
        "source": "model_scope",
        "model_scope_model_id": "Eco-Tech/DeepSeek-w8a8",
        "replicas": 1,
        "ready_replicas": 1,
    },
    {
        "id": 93,
        "name": "dsv4-flash-mtp",
        "source": "model_scope",
        "model_scope_model_id": "Eco-Tech/DeepSeek-mtp",
        "replicas": 0,
        "ready_replicas": 0,
    },
]


def test_active_model_is_attributed_to_its_file():
    annotated = summarise_file_usage(FILES, MODELS)
    active = next(entry for entry in annotated if entry["id"] == 18)
    assert active["repository"] == "Eco-Tech/DeepSeek-w8a8"
    assert [model["name"] for model in active["referenced_by"]] == ["dsv4-flash-w8a8"]
    assert active["active_reference_count"] == 1


def test_stopped_model_is_referenced_but_not_active():
    annotated = summarise_file_usage(FILES, MODELS)
    stopped = next(entry for entry in annotated if entry["id"] == 20)
    assert stopped["referenced_model_count"] == 1
    assert stopped["active_reference_count"] == 0


def test_unreferenced_file_has_no_models():
    annotated = summarise_file_usage(FILES, MODELS)
    orphan = next(entry for entry in annotated if entry["id"] == 10)
    assert orphan["referenced_by"] == []
    assert orphan["referenced_model_count"] == 0
    assert orphan["source"] == "huggingface"
    assert orphan["repository"] == "shawnw3i/Huihui-Qwen"


def test_disk_summary_separates_unreferenced_and_inactive():
    usage = summarise_disk_use(summarise_file_usage(FILES, MODELS))
    assert usage["total_bytes"] == (291 + 279 + 18) * GIB
    assert usage["unreferenced_bytes"] == 18 * GIB
    assert usage["inactive_reference_bytes"] == 279 * GIB


def test_summary_states_that_deletion_is_not_implied():
    usage = summarise_disk_use(summarise_file_usage(FILES, MODELS))
    assert "not authorisation to delete" in usage["note"]


def test_declared_repository_field_wins_over_the_path():
    # The Server reports the repository as its own field; a path that disagrees
    # must not override it.
    annotated = summarise_file_usage(
        [
            {
                "id": 1,
                "source": "model_scope",
                "model_scope_model_id": "org/declared",
                "path": "/var/lib/gpustack/cache/model_scope/org/from-path",
                "size": GIB,
                "ready": True,
            }
        ],
        [
            {
                "id": 5,
                "name": "m",
                "source": "model_scope",
                "model_scope_model_id": "org/declared",
                "replicas": 1,
            }
        ],
    )
    assert annotated[0]["repository"] == "org/declared"
    assert annotated[0]["referenced_model_count"] == 1


def test_path_is_used_only_when_the_field_is_missing():
    annotated = summarise_file_usage(
        [
            {
                "id": 2,
                "source": "huggingface",
                "path": "/var/lib/gpustack/cache/huggingface/org/from-path",
                "size": GIB,
                "ready": True,
            }
        ],
        [
            {
                "id": 6,
                "name": "m",
                "source": "huggingface",
                "huggingface_repo_id": "org/from-path",
                "replicas": 1,
            }
        ],
    )
    assert annotated[0]["repository"] == "org/from-path"
    assert annotated[0]["referenced_model_count"] == 1


def test_unrecognised_path_is_kept_without_attribution():
    annotated = summarise_file_usage(
        [{"id": 1, "path": "/tmp/weights", "size": GIB, "ready": True}], MODELS
    )
    assert annotated[0]["source"] is None
    assert annotated[0]["referenced_model_count"] is None
    assert annotated[0]["reference_status"] == "unknown"


def test_model_without_repository_identity_is_ignored():
    annotated = summarise_file_usage(
        FILES,
        [{"id": 1, "name": "m", "source": "local_path", "replicas": 1}],
    )
    assert all(entry["referenced_model_count"] is None for entry in annotated)
    assert all(entry["reference_status"] == "unknown" for entry in annotated)


def test_non_integer_size_is_excluded_from_totals():
    usage = summarise_disk_use(
        [{"size": None, "referenced_model_count": 0, "active_reference_count": 0}]
    )
    assert usage["total_bytes"] == 0


def test_server_search_field_survives_the_public_projection():
    # models files --search relies on these fields, which the projection must keep.
    from gpustack_ctl.models.model_file_observation import model_file_record

    record = model_file_record(
        {
            "id": 1,
            "source": "model_scope",
            "model_scope_model_id": "org/model",
            "path": "/var/lib/gpustack/cache/model_scope/org/model",
            "size": GIB,
            "state": "ready",
        }
    )
    assert record["model_scope_model_id"] == "org/model"


def test_summarise_file_usage_scrubs_raw_file_fields_and_preserves_plain_urls():
    import json

    annotated = summarise_file_usage(
        [
            {
                "id": 1,
                "source": "huggingface",
                "huggingface_repo_id": "org/API_KEY=raw_file_sec",
                "path": "/cache/API_KEY=raw_path_sec",
                "local_path": "/models/API_KEY=raw_lp_sec",
                "state_message": "err Bearer raw_sm_sec",
                "resolved_path": "https://gpu.example/v1/health",
                "size": 100,
            }
        ],
        [],
    )
    blob = json.dumps(annotated)
    for sec in ("raw_file_sec", "raw_path_sec", "raw_lp_sec", "raw_sm_sec"):
        assert sec not in blob, sec
    assert annotated[0]["resolved_path"] == "https://gpu.example/v1/health"
