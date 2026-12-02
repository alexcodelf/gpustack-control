from __future__ import annotations

import json
import os
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from tests.unit.cli_runtime_support import http_cli
from tests.unit.deployment_cli_support import AssessedDeploymentService
from tests.unit.test_interactive_deploy_cli import run_interactive


def resolution(*, confidence="high", exact=False):
    reference = "Example/model-0.5B"
    candidate = {
        "candidate_id": f"huggingface:{reference}",
        "source": "huggingface",
        "display_name": reference,
        "confidence": confidence,
        "reason": "remote_search_exact_match" if exact else "remote_search_token_match",
    }
    if exact:
        candidate["model"] = reference
    return {
        "query": reference if exact else "example model",
        "sources": ["huggingface"],
        "recommended_candidate_id": candidate["candidate_id"],
        "candidates": [candidate],
    }


class ClusterChoicesService(AssessedDeploymentService):
    def __init__(self, clusters):
        super().__init__()
        self.clusters = clusters

    def handler(self, request):
        if request.method == "GET" and request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": self.clusters,
                    "pagination": {
                        "page": 1,
                        "perPage": 100,
                        "totalPage": 1,
                        "total": len(self.clusters),
                    },
                },
            )
        return super().handler(request)


@pytest.mark.parametrize("confidence", ["high", "low"])
def test_exact_reference_needs_only_final_confirmation(tmp_path, confidence):
    resolved = resolution(confidence=confidence, exact=True)
    spec = {
        "source": "huggingface",
        "huggingface_repo_id": resolved["query"],
        "backend": "vLLM",
    }
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        service,
        _,
        environment,
    ):
        with patch(
            "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
            return_value=(resolved, []),
        ):
            code, result, transcript = run_interactive(
                environment,
                [
                    "deploy",
                    "--model",
                    resolved["query"],
                    "--sources",
                    "huggingface",
                    "--wait-timeout",
                    "1",
                    "--wait-interval",
                    "0.01",
                ],
                "1\n",
            )
    assert code == 0, result
    assert "Select deployment cluster" not in transcript
    assert "Select model candidate" not in transcript
    assert "Choose an action" in transcript
    assert (
        result["data"]["launch"]["candidate_id"]
        == resolved["candidates"][0]["candidate_id"]
    )
    assert len(service.models) == 1
    assert len(service.evaluations) == 2
    assert not service.keys
    assert not any(
        request.url.path.startswith("/v1/") for request in service.wire_calls
    )


def test_fuzzy_single_candidate_still_requires_a_selection(tmp_path):
    resolved = resolution(confidence="medium")
    with http_cli(tmp_path, AssessedDeploymentService()) as (
        service,
        _,
        environment,
    ):
        with patch(
            "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
            return_value=(resolved, []),
        ):
            code, result, transcript = run_interactive(
                environment,
                ["deploy", "--model", resolved["query"]],
                "q\n",
            )
    assert code == 6, result
    assert "Select model candidate" in transcript
    assert not service.evaluations
    assert not service.models


def test_multiple_candidates_are_not_replaced_by_the_recommended_one(tmp_path):
    resolved = resolution(exact=True)
    other = deepcopy(resolved["candidates"][0])
    other.update(candidate_id="modelscope:Example/model-0.5B", source="modelscope")
    resolved["candidates"].append(other)
    with http_cli(tmp_path, AssessedDeploymentService()) as (
        service,
        _,
        environment,
    ):
        with patch(
            "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
            return_value=(resolved, []),
        ):
            code, result, transcript = run_interactive(
                environment, ["deploy", "--model", resolved["query"]], "2\n3\n"
            )
    assert code == 6, result
    assert "Select model candidate" in transcript
    assert result["errors"][0]["details"]["candidate_id"] == other["candidate_id"]
    assert len(service.evaluations) == 1
    assert not service.models


def test_multiple_clusters_require_selection_even_with_a_server_default(tmp_path):
    service = ClusterChoicesService(
        [
            {"id": 1, "name": "chosen", "is_default": False},
            {"id": 2, "name": "default", "is_default": True},
        ]
    )
    with http_cli(tmp_path, service) as (_, _, environment):
        code, result, transcript = run_interactive(
            environment, ["deploy", "--model", "/models/demo"], "1\n3\n"
        )
    assert code == 6, result
    assert "Select deployment cluster" in transcript
    assert "Select model candidate" not in transcript
    assert service.evaluations[0]["cluster_id"] == 1
    assert not service.models


def test_no_visible_cluster_does_not_assess_or_create(tmp_path):
    with http_cli(tmp_path, ClusterChoicesService([])) as (
        service,
        _,
        environment,
    ):
        code, result, _ = run_interactive(
            environment, ["deploy", "--model", "/models/demo"], "1\n"
        )
    assert code == 6, result
    assert result["errors"][0]["details"]["reason"] == "cluster_selection_required"
    assert not service.evaluations
    assert not service.models


@pytest.mark.parametrize("answer", ["\n", "3\n", ""])
def test_unambiguous_target_never_confirms_itself(tmp_path, answer):
    resolved = resolution(exact=True)
    with http_cli(tmp_path, AssessedDeploymentService()) as (
        service,
        _,
        environment,
    ):
        with patch(
            "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
            return_value=(resolved, []),
        ):
            code, result, transcript = run_interactive(
                environment, ["deploy", "--model", resolved["query"]], answer
            )
    assert code == 6, result
    assert "Exact reviewed specification" in transcript
    assert len(service.evaluations) == 1
    assert not service.models


def _run_headless(environment: dict[str, str], arguments: list[str]):
    stdout, stderr = StringIO(), StringIO()
    with (
        patch.dict(os.environ, environment, clear=True),
        patch("sys.stdin", StringIO("")),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ):
        code = main([*arguments, "--output", "json"])
    return code, json.loads(stdout.getvalue()), stderr.getvalue()


def test_headless_deploy_accepts_low_confidence_exact_hub_probe_with_yes(tmp_path):
    reference = "Qwen/Qwen3-8B"
    resolved = {
        "query": reference,
        "sources": ["huggingface"],
        "recommended_candidate_id": f"huggingface:{reference}",
        "candidates": [
            {
                "candidate_id": f"huggingface:{reference}",
                "source": "huggingface",
                "display_name": reference,
                "model": reference,
                "confidence": "low",
                "reason": "remote_exact_id_probe",
            }
        ],
    }
    spec = {
        "source": "huggingface",
        "huggingface_repo_id": reference,
        "backend": "vLLM",
    }
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        service,
        _,
        environment,
    ):
        with patch(
            "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
            return_value=(resolved, []),
        ):
            code, result, _ = _run_headless(
                environment,
                [
                    "deploy",
                    "--model",
                    reference,
                    "--sources",
                    "huggingface",
                    "--cluster-id",
                    "1",
                    "--no-input",
                    "--yes",
                    "--wait-timeout",
                    "1",
                    "--wait-interval",
                    "0.01",
                ],
            )
    assert code == 0, result
    assert result["ok"] is True
    assert len(service.models) == 1


def test_headless_deploy_rejects_single_fuzzy_candidate_even_with_yes(tmp_path):
    resolved = resolution(confidence="medium", exact=False)
    with http_cli(tmp_path, AssessedDeploymentService()) as (
        service,
        _,
        environment,
    ):
        with patch(
            "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
            return_value=(resolved, []),
        ):
            code, result, _ = _run_headless(
                environment,
                [
                    "deploy",
                    "--model",
                    "qwen",
                    "--cluster-id",
                    "1",
                    "--no-input",
                    "--yes",
                ],
            )
    assert code == 6, result
    assert result["errors"][0]["details"]["reason"] == "candidate_selection_required"
    assert not service.evaluations
    assert not service.models


def test_headless_deploy_rejects_multiple_candidates_with_recommended_id(tmp_path):
    resolved = resolution(confidence="high", exact=True)
    other = deepcopy(resolved["candidates"][0])
    other.update(
        candidate_id="modelscope:Example/model-0.5B",
        source="modelscope",
        confidence="medium",
    )
    resolved["candidates"].append(other)
    with http_cli(tmp_path, AssessedDeploymentService()) as (
        service,
        _,
        environment,
    ):
        with patch(
            "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
            return_value=(resolved, []),
        ):
            code, result, _ = _run_headless(
                environment,
                [
                    "deploy",
                    "--model",
                    resolved["query"],
                    "--cluster-id",
                    "1",
                    "--no-input",
                    "--yes",
                ],
            )
    assert code == 6, result
    assert result["errors"][0]["details"]["reason"] == "candidate_selection_required"
    assert not service.evaluations
    assert not service.models


class CatalogResolveService(AssessedDeploymentService):
    def __init__(self, model_sets, *, default_spec=None):
        super().__init__(default_spec=default_spec)
        self.model_sets = model_sets

    def handler(self, request):
        if request.method == "GET" and request.url.path == "/v2/model-sets":
            search = (request.url.params.get("search") or "").casefold()
            matched = [
                item
                for item in self.model_sets
                if not search
                or search in str(item["name"]).casefold()
                or search == str(item["id"])
            ]
            return httpx.Response(
                200,
                json={
                    "items": matched,
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": len(matched),
                    },
                },
            )
        if request.method == "GET" and request.url.path == "/v2/model-sets/7/specs":
            spec = self.default_spec or {
                "source": "local_path",
                "local_path": "/models/demo-8b",
                "backend": "vLLM",
            }
            return httpx.Response(
                200,
                json={
                    "items": [spec],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
            )
        return super().handler(request)


def test_headless_deploy_rejects_catalog_basename_suffix_collision_with_real_resolver(
    tmp_path,
):
    from gpustack_ctl.core.errors import APIError

    service = CatalogResolveService([{"id": 7, "name": "Demo-8B"}])

    def not_found(**_kwargs):
        raise APIError(
            "Not found", code="remote_not_found", details={"status_code": 404}
        )

    with http_cli(tmp_path, service) as (_, _, environment):
        with (
            patch(
                "gpustack_ctl.deploy.launch_deployment.fetch_model_metadata",
                side_effect=not_found,
            ),
            patch(
                "gpustack_ctl.models.model_resolution.search_huggingface_models",
                return_value=[],
            ),
            patch(
                "gpustack_ctl.models.model_resolution.search_modelscope_models",
                return_value=[],
            ),
        ):
            code, result, _ = _run_headless(
                environment,
                [
                    "deploy",
                    "--model",
                    "DifferentOrg/Demo-8B",
                    "--cluster-id",
                    "1",
                    "--no-input",
                    "--yes",
                ],
            )
    assert code == 6, result
    assert result["errors"][0]["details"]["reason"] == "candidate_selection_required"
    assert not service.evaluations
    assert not service.models


@pytest.mark.parametrize("query", ["Demo-8B", "demo-8b", "7"])
def test_headless_deploy_accepts_exact_catalog_name_and_id_with_real_resolver(
    tmp_path, query
):
    spec = {
        "source": "local_path",
        "local_path": "/models/demo-8b",
        "backend": "vLLM",
    }
    service = CatalogResolveService([{"id": 7, "name": "Demo-8B"}], default_spec=spec)
    with http_cli(tmp_path, service) as (_, _, environment):
        code, result, _ = _run_headless(
            environment,
            [
                "deploy",
                "--model",
                query,
                "--sources",
                "catalog",
                "--cluster-id",
                "1",
                "--no-input",
                "--yes",
                "--wait-timeout",
                "1",
                "--wait-interval",
                "0.01",
            ],
        )
    assert code == 0, result
    assert result["data"]["launch"]["candidate_id"] == "catalog:7"
    assert len(service.models) == 1


@pytest.mark.parametrize(
    ("source", "spec_source", "spec_field"),
    [
        ("huggingface", "huggingface", "huggingface_repo_id"),
        ("modelscope", "model_scope", "model_scope_model_id"),
    ],
)
def test_headless_deploy_accepts_case_variant_hub_reference(
    tmp_path, source, spec_source, spec_field
):
    canonical = "Qwen/Qwen3-8B"
    query = "qwen/qwen3-8b"
    resolved = {
        "query": query,
        "sources": [source],
        "recommended_candidate_id": f"{source}:{canonical}",
        "candidates": [
            {
                "candidate_id": f"{source}:{canonical}",
                "source": source,
                "display_name": canonical,
                "model": canonical,
                "confidence": "low",
                "reason": "remote_exact_id_probe",
            }
        ],
    }
    spec = {"source": spec_source, spec_field: canonical, "backend": "vLLM"}
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        service,
        _,
        environment,
    ):
        with patch(
            "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
            return_value=(resolved, []),
        ):
            code, result, _ = _run_headless(
                environment,
                [
                    "deploy",
                    "--model",
                    query,
                    "--sources",
                    source,
                    "--cluster-id",
                    "1",
                    "--no-input",
                    "--yes",
                    "--wait-timeout",
                    "1",
                    "--wait-interval",
                    "0.01",
                ],
            )
    assert code == 0, result
    assert result["data"]["launch"]["candidate_id"] == f"{source}:{canonical}"
    assert len(service.models) == 1


def test_headless_deploy_without_yes_includes_scoped_continuation_commands_before_config(
    tmp_path,
):
    env = {"XDG_CONFIG_HOME": str(tmp_path), "HOME": str(tmp_path)}
    code, result, stderr = _run_headless(
        env,
        [
            "--profile",
            "staging",
            "--organization-id",
            "42",
            "--no-input",
            "deploy",
            "--model",
            "Qwen/Qwen3-8B",
            "--sources",
            "huggingface, ",
            "--cluster-id",
            "1",
        ],
    )
    assert code == 6, result
    error = result["errors"][0]
    assert error["code"] == "user_action_required"
    assert error["details"]["reason"] == "confirmation_required_before_dispatch"
    assert error["details"]["remote_write"] is False
    assert "GPUSTACK_URL" not in json.dumps(result) + stderr
    commands = error["details"]["continuation_commands"]
    assert commands
    assert all("--no-input" in cmd for cmd in commands)
    assert all("--profile staging" in cmd for cmd in commands)
    assert all("--organization-id 42" in cmd for cmd in commands)
    assert any(
        "models resolve Qwen/Qwen3-8B --sources huggingface" in cmd for cmd in commands
    )
    assert any("deploy plan" in cmd and "--cluster-id 1" in cmd for cmd in commands)
    assert any("deploy apply" in cmd and "--confirm" in cmd for cmd in commands)


@pytest.mark.parametrize(
    ("extra_args", "expected_code"),
    [
        (["--model", "Qwen/Qwen3-8B", "--sources", "bogus"], "validation_error"),
        (["--model", "Qwen/Qwen3-8B", "--wait-timeout", "-5"], "validation_error"),
        (["--model", "Qwen/Qwen3-8B", "--wait-interval", "0"], "validation_error"),
        (["--model", "X", "--spec-file", "Y"], "argument_error"),
    ],
)
def test_headless_deploy_validates_local_flags_before_confirmation_gate(
    tmp_path, extra_args, expected_code
):
    env = {"XDG_CONFIG_HOME": str(tmp_path), "HOME": str(tmp_path)}
    code, result, _ = _run_headless(
        env,
        ["--no-input", "deploy", *extra_args],
    )
    assert code == 2, result
    assert result["errors"][0]["code"] == expected_code


def test_deploy_validate_arguments_rejects_model_and_spec_file_together():
    from argparse import Namespace

    from gpustack_ctl.commands.deploy import validate_arguments
    from gpustack_ctl.core.errors import ValidationError

    args = Namespace(
        subcommand=None,
        deploy_model="X",
        deploy_spec_file="Y",
        deploy_sources=None,
        deploy_wait_timeout=None,
        deploy_wait_interval=None,
    )
    with pytest.raises(ValidationError, match="not both"):
        validate_arguments(args)
