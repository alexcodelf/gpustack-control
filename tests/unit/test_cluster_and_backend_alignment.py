"""Regression tests for GPUStack 2.3.0 capability, backend, inventory, and model-file alignment."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from gpustack.schemas.inference_backend import (
    InferenceBackendPublic,
    VersionConfig,
    VersionConfigDict,
)
from gpustack.schemas.model_files import ModelFilePublic

from gpustack_ctl.core.errors import (
    APIError,
    PlanExpiredError,
    UserActionRequiredError,
    ValidationError,
)
from gpustack_ctl.models.model_file_observation import (
    model_file_path,
    model_file_record,
)
from gpustack_ctl.models.model_file_usage import (
    _local_reference,
    summarise_disk_use,
    summarise_file_usage,
)
from gpustack_ctl.resources.backend_dependency import (
    observe_backend_dependency,
    recheck_backend_dependency,
    validate_backend_dependency,
)
from gpustack_ctl.resources.capability_management import (
    KNOWN_MODEL_SOURCES,
    _backend_versions,
    discover_capabilities,
)
from gpustack_ctl.resources.inventory_management import get_inventory
from tests.unit.test_capabilities import CapabilityClient

pytestmark = pytest.mark.slow


def _http_client(
    handler: Any, *, headers: dict[str, str] | None = None
) -> SimpleNamespace:
    http = httpx.Client(
        base_url="https://gpu.example",
        headers=headers or {},
        transport=httpx.MockTransport(handler),
    )
    return SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))


# ---------------------------------------------------------------------------
# 1. capability_management.py
# ---------------------------------------------------------------------------


def test_capability_discovery_extracts_dict_and_legacy_backend_versions_and_types():
    built_in = InferenceBackendPublic(
        id=1,
        backend_name="vLLM",
        is_built_in=True,
        backend_source="built_in",
        enabled=True,
        default_version="0.8.5",
        version_configs=VersionConfigDict(
            root={"0.9.0-custom": VersionConfig(image_name="img:1")}
        ),
        built_in_version_configs={
            "0.8.5": VersionConfig(built_in_frameworks=["cuda"]),
            "0.8.4": VersionConfig(built_in_frameworks=["cuda"]),
        },
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    community = {
        "id": 2,
        "backend_name": "LMDeploy",
        "is_built_in": False,
        "backend_source": "community",
        "enabled": True,
        "default_version": "0.7.0",
        "version_configs": {},
        "built_in_version_configs": {
            "0.7.0": {"built_in_frameworks": ["cuda"]},
            "0.6.5": {"built_in_frameworks": ["cuda"]},
        },
    }
    custom_unlabeled = {
        "id": 3,
        "backend_name": "custom-engine",
        "is_built_in": False,
        "backend_source": None,
        "enabled": True,
        "version_configs": {"v1": {"image_name": "registry/engine:v1"}},
    }
    legacy_list = {
        "id": 4,
        "backend_name": "legacy-mock",
        "backend_type": "legacy",
        "version_configs": [{"version": "1.0"}, "2.0"],
    }

    client = CapabilityClient(
        backends=[built_in, community, custom_unlabeled, legacy_list], openapi={}
    )
    result = discover_capabilities(client)
    by_name = {item["name"]: item for item in result["backends"]["items"]}

    assert by_name["vLLM"]["versions"] == ["0.9.0-custom", "0.8.5", "0.8.4"]
    assert by_name["vLLM"]["source"] == "built_in"
    assert by_name["vLLM"]["type"] == "built_in"

    assert by_name["LMDeploy"]["versions"] == ["0.7.0", "0.6.5"]
    assert by_name["LMDeploy"]["source"] == "community"
    assert by_name["LMDeploy"]["type"] == "community"

    assert by_name["custom-engine"]["versions"] == ["v1"]
    assert by_name["custom-engine"]["source"] == "custom"
    assert by_name["custom-engine"]["type"] == "custom"

    assert by_name["legacy-mock"]["versions"] == ["1.0", "2.0"]
    assert by_name["legacy-mock"]["type"] == "legacy"

    assert _backend_versions(
        VersionConfigDict(root={"v2": VersionConfig(image_name="img:2")})
    ) == ["v2"]


def test_capability_discovery_accepts_model_scope_source():
    assert "model_scope" in KNOWN_MODEL_SOURCES
    result = discover_capabilities(
        CapabilityClient(openapi={}),
        model="Qwen/Qwen3-8B",
        source="model_scope",
    )
    assert result["scope"]["source"] == "modelscope"
    assert result["model"]["status"] == "supported"
    assert result["model"]["reference"] == {
        "source": "modelscope",
        "model": "Qwen/Qwen3-8B",
    }


# ---------------------------------------------------------------------------
# 2. backend_dependency.py
# ---------------------------------------------------------------------------


def _backends_client(
    rows: list[dict[str, Any]], *, org_id: str | None = None
) -> SimpleNamespace:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/inference-backends"
        return httpx.Response(
            200,
            json={
                "items": rows,
                "pagination": {"page": 1, "totalPage": 1, "total": len(rows)},
            },
        )

    headers = {"X-Organization-Id": org_id} if org_id is not None else {}
    return _http_client(handler, headers=headers)


def test_backend_dependency_disambiguates_admin_all_platform_and_org_rows():
    platform_row = {
        "id": 1,
        "backend_name": "vLLM",
        "owner_principal_id": None,
        "is_built_in": True,
        "enabled": True,
        "default_version": "0.8.5",
        "version_configs": {},
        "built_in_version_configs": {"0.8.5": {"built_in_frameworks": ["cuda"]}},
    }
    org_42_row = {
        "id": 2,
        "backend_name": "vLLM",
        "owner_principal_id": 42,
        "is_built_in": True,
        "enabled": True,
        "default_version": "0.8.5",
        "version_configs": {"0.9.0-org": {"image_name": "org42/vllm:0.9.0"}},
        "built_in_version_configs": {"0.8.5": {"built_in_frameworks": ["cuda"]}},
    }
    rows = [platform_row, org_42_row]
    spec = {"backend": "vLLM", "backend_version": "0.8.5"}

    # Admin All mode (no X-Organization-Id): selects unique Platform row.
    all_mode = observe_backend_dependency(_backends_client(rows), spec)
    assert all_mode["records"][0]["identity"]["id"] == 1
    assert all_mode["records"][0]["identity"]["owner_principal_id"] is None

    # Explicit org header matching org override: selects org row.
    org_mode = observe_backend_dependency(
        _backends_client(rows, org_id="42"),
        {"backend": "vLLM", "backend_version": "0.9.0-org"},
    )
    assert org_mode["records"][0]["identity"]["id"] == 2
    assert org_mode["records"][0]["identity"]["owner_principal_id"] == 42

    # Explicit org header without override: falls back to unique Platform row.
    other_org = observe_backend_dependency(_backends_client(rows, org_id="99"), spec)
    assert other_org["records"][0]["identity"]["id"] == 1


def test_backend_dependency_uses_cluster_owner_merges_platform_and_org_and_rejects_foreign_sole_row():
    platform_row = {
        "id": 1,
        "backend_name": "vLLM",
        "owner_principal_id": None,
        "is_built_in": True,
        "enabled": True,
        "default_version": "0.8.5",
        "default_env": {"PLAT_ENV": "1"},
        "version_configs": {"0.8.5-plat": {"image_name": "plat/vllm:0.8.5"}},
        "built_in_version_configs": {"0.8.5": {"built_in_frameworks": ["cuda"]}},
    }
    org_42_row = {
        "id": 2,
        "backend_name": "vLLM",
        "owner_principal_id": 42,
        "is_built_in": False,
        "enabled": False,
        "default_version": None,
        "default_env": None,
        "version_configs": {"0.9.0-org": {"image_name": "org42/vllm:0.9.0"}},
        "built_in_version_configs": {},
    }
    rows = [platform_row, org_42_row]

    # Admin All mode (no X-Organization-Id) deploying to Org-42 cluster merges Platform + Org-42.
    org_ver = observe_backend_dependency(
        _backends_client(rows),
        {"backend": "vLLM", "backend_version": "0.9.0-org"},
        cluster_owner_principal_id=42,
    )
    record = org_ver["records"][0]
    assert record["identity"]["id"] == 2
    assert record["identity"]["owner_principal_id"] == 42
    assert record["identity"]["platform_identity"]["id"] == 1
    assert record["resolved_version"] == "0.9.0-org"

    # Inherited Platform version and Platform default_env/default_version/is_built_in stay visible.
    plat_ver = observe_backend_dependency(
        _backends_client(rows),
        {"backend": "vLLM", "backend_version": "0.8.5-plat"},
        cluster_owner_principal_id=42,
    )
    assert plat_ver["records"][0]["resolved_version"] == "0.8.5-plat"
    assert plat_ver["records"][0]["identity"]["platform_identity"]["id"] == 1

    # Drift in inherited Platform default_env expires the Org-42 plan.
    changed_platform = deepcopy(rows)
    changed_platform[0]["default_env"]["PLAT_ENV"] = "2"
    with pytest.raises(PlanExpiredError) as exc_info:
        recheck_backend_dependency(
            _backends_client(changed_platform),
            {"backend": "vLLM", "backend_version": "0.9.0-org"},
            org_ver,
            cluster_owner_principal_id=42,
        )
    assert "model.default_env" in exc_info.value.details["changed_fields"]

    # Drift in Org-42 override expires the Org-42 plan.
    changed_org = deepcopy(rows)
    changed_org[1]["version_configs"]["0.9.0-org"]["image_name"] = "org42/vllm:0.9.1"
    with pytest.raises(PlanExpiredError) as exc_info:
        recheck_backend_dependency(
            _backends_client(changed_org),
            {"backend": "vLLM", "backend_version": "0.9.0-org"},
            org_ver,
            cluster_owner_principal_id=42,
        )
    assert "model.version_config" in exc_info.value.details["changed_fields"]

    # Reject sole foreign-org row when target org is known (via cluster owner or header).
    foreign_only = [
        {
            "id": 9,
            "backend_name": "Org99Custom",
            "owner_principal_id": 99,
            "is_built_in": False,
            "enabled": True,
            "version_configs": {"1.0": {"image_name": "org99/custom:1.0"}},
        }
    ]
    for kwargs in (
        {"cluster_owner_principal_id": 42},
        {"cluster_owner_principal_id": 1},
    ):
        with pytest.raises(UserActionRequiredError) as exc_info:
            observe_backend_dependency(
                _backends_client(foreign_only),
                {"backend": "Org99Custom"},
                **kwargs,
            )
        assert exc_info.value.details["reason"] == "backend_dependency_unverified"
    with pytest.raises(UserActionRequiredError) as exc_info:
        observe_backend_dependency(
            _backends_client(foreign_only, org_id="42"),
            {"backend": "Org99Custom"},
        )
    assert exc_info.value.details["reason"] == "backend_dependency_unverified"

    # Matching org sole row succeeds when target org matches.
    own_sole = observe_backend_dependency(
        _backends_client(foreign_only),
        {"backend": "Org99Custom"},
        cluster_owner_principal_id=99,
    )
    assert own_sole["records"][0]["identity"]["owner_principal_id"] == 99

    # Planner wires cluster.owner_principal_id into plan + recheck in Admin All mode.
    from gpustack_ctl.deploy.planner.deploy import (
        build_deployment_plan,
        recheck_deployment,
    )
    from tests.unit.server_assessment_support import evaluation_response

    plan_spec = {
        "name": "org42-qwen",
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-8B",
        "backend": "vLLM",
        "backend_version": "0.9.0-org",
        "replicas": 1,
    }
    state = {"rows": deepcopy(rows)}

    def planner_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 5,
                            "name": "org42-cluster",
                            "owner_principal_id": 42,
                            "created_at": "2026-01-01T00:00:00Z",
                        }
                    ],
                    "pagination": {"page": 1, "totalPage": 1, "total": 1},
                },
            )
        if path == "/v2/model-evaluations":
            return httpx.Response(
                200, json=evaluation_response(default_spec=plan_spec, cluster_id=5)
            )
        if path == "/v2/inference-backends":
            return httpx.Response(
                200,
                json={
                    "items": state["rows"],
                    "pagination": {
                        "page": 1,
                        "totalPage": 1,
                        "total": len(state["rows"]),
                    },
                },
            )
        return httpx.Response(404)

    planner_client = _http_client(planner_handler)
    plan, _ = build_deployment_plan(
        planner_client,
        spec=plan_spec,
        cluster_id=5,
        requested={"source": "huggingface", "model": "Qwen/Qwen3-8B"},
        server_url="https://gpu.example",
    )
    plan_dict = plan.to_dict()
    assert plan_dict["backend_dependency"]["records"][0]["identity"]["id"] == 2
    assert (
        plan_dict["backend_dependency"]["records"][0]["identity"]["owner_principal_id"]
        == 42
    )
    recheck_deployment(planner_client, plan_dict)

    state["rows"][1]["version_configs"]["0.9.0-org"]["image_name"] = "org42/vllm:0.9.2"
    with pytest.raises(PlanExpiredError) as exc_info:
        recheck_deployment(planner_client, plan_dict)
    assert exc_info.value.details["reason"] == "backend_dependency_changed"


@pytest.mark.parametrize(
    ("rows", "org_id"),
    [
        # Two platform rows
        (
            [
                {"id": 1, "backend_name": "vLLM", "owner_principal_id": None},
                {"id": 2, "backend_name": "vLLM", "owner_principal_id": None},
            ],
            None,
        ),
        # Two org rows for same org
        (
            [
                {"id": 1, "backend_name": "vLLM", "owner_principal_id": 42},
                {"id": 2, "backend_name": "vLLM", "owner_principal_id": 42},
            ],
            "42",
        ),
        # Two different org rows, no platform row, no org header
        (
            [
                {"id": 1, "backend_name": "vLLM", "owner_principal_id": 42},
                {"id": 2, "backend_name": "vLLM", "owner_principal_id": 99},
            ],
            None,
        ),
        # Missing owner_principal_id (unknown scope)
        (
            [
                {"id": 1, "backend_name": "vLLM", "owner_principal_id": None},
                {"id": 2, "backend_name": "vLLM"},
            ],
            None,
        ),
    ],
)
def test_backend_dependency_rejects_genuinely_ambiguous_multi_rows(
    rows: list[dict[str, Any]], org_id: str | None
):
    with pytest.raises(UserActionRequiredError) as exc_info:
        observe_backend_dependency(
            _backends_client(rows, org_id=org_id), {"backend": "vLLM"}
        )
    assert exc_info.value.details["reason"] == "backend_dependency_unverified"


@pytest.mark.parametrize("backend_name", ["Custom", "custom", "CUSTOM"])
def test_backend_dependency_binds_unseeded_custom_backend_and_detects_later_seeding(
    backend_name: str,
):
    rows: list[dict[str, Any]] = [
        {
            "id": 1,
            "backend_name": "vLLM",
            "owner_principal_id": None,
            "is_built_in": True,
        }
    ]
    client = _backends_client(rows)
    spec = {
        "backend": backend_name,
        "image_name": "registry/custom:v1",
        "run_command": "serve",
    }

    planned = observe_backend_dependency(client, spec)
    validate_backend_dependency(planned)
    record = planned["records"][0]
    assert record["status"] == "bound"
    assert record["identity"]["backend_name"] == "Custom"
    assert record["identity"]["scope_status"] == "unseeded"
    assert record["resolved_version"] is None
    assert record["image_identity"] == "digest_unknown"

    # Unchanged unseeded Custom passes recheck.
    assert recheck_backend_dependency(client, spec, planned) == planned

    # If a Custom row appears later, recheck invalidates the plan.
    rows.append(
        {
            "id": 99,
            "backend_name": "Custom",
            "owner_principal_id": None,
            "is_built_in": False,
        }
    )
    with pytest.raises(PlanExpiredError) as exc_info:
        recheck_backend_dependency(client, spec, planned)
    assert exc_info.value.details["reason"] == "backend_dependency_changed"


def test_backend_dependency_resolves_community_built_in_version_configs():
    row = {
        "id": 12,
        "backend_name": "LMDeploy",
        "owner_principal_id": None,
        "is_built_in": False,
        "backend_source": "community",
        "enabled": True,
        "default_version": None,
        "version_configs": {},
        "built_in_version_configs": {
            "0.6.5": {
                "image_name": "openmmlab/lmdeploy:0.6.5",
                "built_in_frameworks": ["cuda"],
            },
            "0.7.0": {
                "image_name": "openmmlab/lmdeploy:0.7.0",
                "built_in_frameworks": ["cuda", "ascend"],
            },
        },
    }
    client = _backends_client([row])

    implicit = observe_backend_dependency(client, {"backend": "LMDeploy"})
    assert implicit["records"][0]["resolved_version"] == "0.7.0"

    explicit = observe_backend_dependency(
        client, {"backend": "LMDeploy", "backend_version": "0.6.5"}
    )
    assert explicit["records"][0]["resolved_version"] == "0.6.5"

    # Changing the selected community catalog version config must expire the plan.
    changed_row = deepcopy(row)
    changed_row["built_in_version_configs"]["0.7.0"]["image_name"] = (
        "openmmlab/lmdeploy:0.7.0-patched"
    )
    with pytest.raises(PlanExpiredError) as exc_info:
        recheck_backend_dependency(
            _backends_client([changed_row]), {"backend": "LMDeploy"}, implicit
        )
    assert "model.built_in_version_config" in exc_info.value.details["changed_fields"]


def test_backend_dependency_ignores_built_in_frameworks_reordering_but_detects_membership():
    row = {
        "id": 1,
        "backend_name": "vLLM",
        "owner_principal_id": None,
        "is_built_in": True,
        "enabled": True,
        "default_version": "0.8.5",
        "version_configs": {},
        "built_in_version_configs": {
            "0.8.5": {"built_in_frameworks": ["cuda", "rocm", "ascend"]}
        },
    }
    spec = {"backend": "vLLM", "backend_version": "0.8.5"}
    planned = observe_backend_dependency(_backends_client([row]), spec)

    reordered = deepcopy(row)
    reordered["built_in_version_configs"]["0.8.5"]["built_in_frameworks"] = [
        "ascend",
        "cuda",
        "rocm",
    ]
    assert (
        recheck_backend_dependency(_backends_client([reordered]), spec, planned)
        == planned
    )

    dropped = deepcopy(row)
    dropped["built_in_version_configs"]["0.8.5"]["built_in_frameworks"] = [
        "cuda",
        "ascend",
    ]
    with pytest.raises(PlanExpiredError) as exc_info:
        recheck_backend_dependency(_backends_client([dropped]), spec, planned)
    assert "model.built_in_version_config" in exc_info.value.details["changed_fields"]


# ---------------------------------------------------------------------------
# 3. inventory_management.py
# ---------------------------------------------------------------------------


def test_get_inventory_prefers_direct_gpu_device_get_and_redacts_secrets():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        assert request.url.path == "/v2/gpu-devices/worker-1:cuda:0"
        return httpx.Response(
            200,
            json={
                "id": "worker-1:cuda:0",
                "name": "NVIDIA A100",
                "token": "secret-should-be-redacted",
            },
        )

    item = get_inventory(
        _http_client(handler), "gpu_devices", "GPU devices", "worker-1:cuda:0"
    )
    assert calls == ["/v2/gpu-devices/worker-1:cuda:0"]
    assert item == {"id": "worker-1:cuda:0", "name": "NVIDIA A100"}


def test_get_inventory_propagates_404_without_scanning_list():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(404, json={"message": "GPU device not found"})

    with pytest.raises(APIError) as exc_info:
        get_inventory(_http_client(handler), "gpu_devices", "GPU devices", "missing:0")
    assert exc_info.value.code == "remote_not_found"
    assert calls == ["/v2/gpu-devices/missing:0"]


def test_get_inventory_falls_back_on_405_and_sdk_only_client():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v2/gpu-devices/worker-1:cuda:0":
            return httpx.Response(405)
        assert request.url.path == "/v2/gpu-devices"
        return httpx.Response(
            200,
            json={
                "items": [{"id": "worker-1:cuda:0", "name": "A100"}],
                "pagination": {"page": 1, "totalPage": 1, "total": 1},
            },
        )

    item = get_inventory(
        _http_client(handler), "gpu_devices", "GPU devices", "worker-1:cuda:0"
    )
    assert item == {"id": "worker-1:cuda:0", "name": "A100"}
    assert calls == ["/v2/gpu-devices/worker-1:cuda:0", "/v2/gpu-devices"]

    # SDK-only client without http_client (DependencyError fallback)
    sdk_only = SimpleNamespace(
        gpu_devices=SimpleNamespace(
            list=lambda params=None, use_cache=False: {
                "items": [{"id": "worker-2:cuda:0", "name": "H100"}],
                "pagination": {"page": 1, "totalPage": 1, "total": 1},
            }
        )
    )
    assert get_inventory(sdk_only, "gpu_devices", "GPU devices", "worker-2:cuda:0") == {
        "id": "worker-2:cuda:0",
        "name": "H100",
    }


def test_get_inventory_verifies_returned_identity_and_encodes_special_ids():
    seen_raw_paths: list[bytes] = []

    def bad_id_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "other:0", "name": "Wrong"})

    with pytest.raises(APIError) as exc_info:
        get_inventory(
            _http_client(bad_id_handler), "gpu_devices", "GPU devices", "worker:0"
        )
    assert exc_info.value.code == "inventory_identity_unverified"

    def special_handler(request: httpx.Request) -> httpx.Response:
        seen_raw_paths.append(request.url.raw_path)
        return httpx.Response(404)

    for special_id, expected_raw in [
        ("..", b"/v2/gpu-devices/%2E%2E"),
        ("a/b", b"/v2/gpu-devices/a%2Fb"),
    ]:
        with pytest.raises(APIError):
            get_inventory(
                _http_client(special_handler), "gpu_devices", "GPU devices", special_id
            )
        assert seen_raw_paths[-1] == expected_raw

    with pytest.raises(ValidationError):
        get_inventory(_http_client(special_handler), "gpu_devices", "GPU devices", " ")


# ---------------------------------------------------------------------------
# 4. model_file_observation.py & model_file_usage.py
# ---------------------------------------------------------------------------


def test_model_file_observation_prefers_resolved_paths_over_local_dir_and_preserves_fields():
    record = ModelFilePublic(
        id=5,
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen3-8B",
        local_dir="/data/downloads",
        resolved_paths=["/data/downloads/Qwen/Qwen3-8B"],
        worker_id=7,
        owner_principal_id=42,
        state="error",
        state_message="mirror failed at https://user:secret@mirror.invalid/repo",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    projected = model_file_record(record.model_dump(mode="json"))

    assert projected["path"] == "/data/downloads/Qwen/Qwen3-8B"
    assert projected["local_dir"] == "/data/downloads"
    assert projected["owner_principal_id"] == 42
    assert "secret" not in projected["state_message"]
    assert "mirror failed" in projected["state_message"]

    # Downloading file without resolved_paths still falls back to local_dir.
    downloading = {
        "id": 6,
        "source": "huggingface",
        "local_dir": "/data/downloads",
        "resolved_paths": [],
        "state": "downloading",
    }
    assert model_file_path(downloading) == "/data/downloads"


def test_model_file_usage_aligns_with_230_schemas_and_preserves_unknown():
    # Real GPUStack 2.3.0 ModelFilePublic declares worker_id (no cluster_id/worker_name),
    # and ModelPublic declares cluster_id/local_path/worker_selector (no worker_id/instances).
    from gpustack.schemas.models import ModelPublic

    assert "worker_id" in ModelFilePublic.model_fields
    assert "cluster_id" not in ModelFilePublic.model_fields
    assert "worker_name" not in ModelFilePublic.model_fields
    assert "worker_id" not in ModelPublic.model_fields
    assert "instances" not in ModelPublic.model_fields

    record = ModelFilePublic(
        id=1,
        source="local_path",
        local_path="/models/demo",
        resolved_paths=["/models/demo"],
        worker_id=7,
        size=1024,
        state="ready",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    file = model_file_record(record.model_dump(mode="json"))

    # Matching local_path without worker_name evidence stays unknown; bytes stay out of unreferenced.
    matching_local = {
        "id": 10,
        "name": "demo-local",
        "source": "local_path",
        "local_path": "/models/demo",
        "cluster_id": 1,
        "replicas": 1,
        "ready_replicas": 1,
        "worker_selector": {"worker-name": "worker-7"},
    }
    assert _local_reference(matching_local, file) is None
    annotated_unknown = summarise_file_usage([file], [matching_local])
    assert annotated_unknown[0]["reference_status"] == "unknown"
    assert annotated_unknown[0]["referenced_model_count"] is None
    disk_unknown = summarise_disk_use(annotated_unknown)
    assert disk_unknown["unknown_reference_bytes"] == 1024
    assert disk_unknown["unreferenced_bytes"] == 0

    # Disjoint local_path proves absence even without worker lookup.
    disjoint_local = {
        "id": 11,
        "name": "other-local",
        "source": "local_path",
        "local_path": "/models/other",
        "cluster_id": 1,
        "replicas": 1,
        "ready_replicas": 1,
    }
    assert _local_reference(disjoint_local, file) is False
    annotated_disjoint = summarise_file_usage([file], [disjoint_local])
    assert annotated_disjoint[0]["reference_status"] == "observed"
    assert annotated_disjoint[0]["referenced_model_count"] == 0
    disk_disjoint = summarise_disk_use(annotated_disjoint)
    assert disk_disjoint["unreferenced_bytes"] == 1024
    assert disk_disjoint["unknown_reference_bytes"] == 0

    # Ambiguous parent-traversal local_path stays unknown.
    ambiguous_local = {
        "id": 12,
        "name": "ambiguous-local",
        "source": "local_path",
        "local_path": "/models/../other",
        "cluster_id": 1,
        "replicas": 1,
    }
    assert _local_reference(ambiguous_local, file) is None

    # Legacy file record carrying explicit worker_name still resolves exact worker-name selector.
    legacy_file = {**file, "worker_name": "worker-7"}
    assert _local_reference(matching_local, legacy_file) is True
    assert (
        _local_reference(
            {**matching_local, "worker_selector": {"worker-name": "worker-8"}},
            legacy_file,
        )
        is False
    )
