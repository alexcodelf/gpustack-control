from __future__ import annotations

import json
from copy import deepcopy

import httpx
import pytest

from tests.unit.cli_runtime_support import save
from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_a2_deployment_regressions import (
    SPEC,
    BackendDeploymentService,
    dependency_plan,
)


class NamedBackends(BackendDeploymentService):
    def __init__(self, names):
        super().__init__()
        self.rows = [
            {**deepcopy(self.backend_row), "id": index + 7, "backend_name": name}
            for index, name in enumerate(names)
        ]

    def handler(self, request):
        if request.method == "GET" and request.url.path == "/v2/inference-backends":
            self.calls.append(request)
            return httpx.Response(
                200,
                json={
                    "items": self.rows,
                    "pagination": {"totalPage": 1, "total": len(self.rows)},
                },
            )

        return super().handler(request)


@pytest.mark.parametrize(
    "name,expected_id", [("Engine-custom", 7), ("engine-custom", 8)]
)
def test_custom_backend_names_bind_by_exact_spelling_before_one_model_post(
    tmp_path, name, expected_id
):
    service = NamedBackends(["Engine-custom", "engine-custom"])
    spec = {**SPEC, "backend": name}
    path = dependency_plan(service, tmp_path, spec=spec)
    document = json.loads(path.read_text())
    plan = document.get("data", document)
    assert plan["backend_dependency"]["records"][0]["identity"]["id"] == expected_id
    code, output, _ = invoke(
        service.client, ["deploy", "apply", "--plan-file", str(path), "--confirm"]
    )
    assert code == 0, output
    writes = [
        request
        for request in service.calls
        if request.method == "POST" and request.url.path == "/v2/models"
    ]
    assert len(writes) == 1
    assert json.loads(writes[0].content)["backend"] == name


@pytest.mark.parametrize(
    "names,requested",
    [
        (["engine-custom"], "ENGINE-custom"),
        (["engine-custom", "engine-custom"], "engine-custom"),
    ],
)
def test_missing_or_scope_ambiguous_backend_names_remain_unverified(
    tmp_path, names, requested
):
    service = NamedBackends(names)
    spec = {**SPEC, "backend": requested}
    service.default_spec = spec
    code, output, _ = invoke(
        service.client,
        [
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            "1",
        ],
    )
    assert code == 6, output
    assert output["errors"][0]["details"]["reason"] == "backend_dependency_unverified"
    assert not any(
        request.method == "POST" and request.url.path == "/v2/models"
        for request in service.calls
    )


@pytest.mark.parametrize(
    "visible,requested",
    [("vLLM", "vllm"), ("vLLM", "vLLM"), ("vllm", "vLLM")],
)
def test_builtin_backend_aliases_still_bind_to_the_visible_name(
    tmp_path, visible, requested
):
    service = NamedBackends([visible])
    path = dependency_plan(service, tmp_path, spec={**SPEC, "backend": requested})
    document = json.loads(path.read_text())
    plan = document.get("data", document)
    assert (
        plan["backend_dependency"]["records"][0]["identity"]["backend_name"] == visible
    )
