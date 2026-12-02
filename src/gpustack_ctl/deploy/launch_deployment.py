"""Interactive deployment over shared model preparation and execution."""

from __future__ import annotations

import json
import shlex
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, TextIO

from ..core.context import scoped_follow_up_errors
from ..core.control_input import build_dry_run_preview
from ..core.errors import UserActionRequiredError, ValidationError
from ..core.file_input import MAX_RECORD_BYTES
from ..core.read_deadline import validate_read_deadline_runtime
from ..core.structured_input import load_structured_file_or_stdin
from ..models.model_resolution import resolve_model_candidates
from ..models.observation_output import WaitProgress
from ..models.sources import ModelMetadata, fetch_model_metadata
from ..resources.cluster_management import list_clusters
from .deploy_executor import apply_deployment_plan
from .deployment_preparation import DeploymentIntent, prepare_deployment
from .deployment_readiness import validate_wait_options
from .launch_output import (
    write_launch_action_menu,
    write_launch_candidates,
    write_launch_plan_review,
    write_launch_progress,
)


@dataclass(frozen=True, slots=True)
class LaunchRequest:
    """User-selected launch inputs carried through the interactive workflow."""

    query: str | None
    sources: tuple[str, ...]
    explicit_sources: bool
    cluster: str | int | None
    backend: str | None
    replicas: int
    replicas_overridden: bool
    distributed_across_workers: str
    scheduling_preference: str
    wait_timeout_seconds: float
    wait_interval_seconds: float
    show_wait_progress: bool = False
    progress_mode: str | None = None
    catalog_spec_index: int | None = None
    no_input: bool = False
    spec_file: str | None = None
    dry_run: bool = False
    confirmed: bool = False


def run_launch_deployment(
    client: Any,
    request: LaunchRequest,
    *,
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
    command_prefix: tuple[str, ...] = ("gpustackctl",),
    progress_identity: dict[str, Any] | None = None,
    environment_url: str | None = None,
    environment_organization_id: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run a confirm-before-write launch interactively or headlessly with an explicit target."""

    input_stream = stdin or sys.stdin
    prompt_stream = stderr or sys.stderr
    _require_tty(input_stream, request=request, command_prefix=command_prefix)
    headless = bool(
        request.no_input or not input_stream.isatty() or request.spec_file == "-"
    )
    if headless and not request.dry_run and not request.confirmed:
        raise UserActionRequiredError(
            "This deployment requires explicit --yes (or --confirm) in non-interactive mode; use --dry-run to preview or deploy plan -> deploy apply --confirm.",
            details={
                "reason": "confirmation_required_before_dispatch",
                "operation": "deploy",
                "remote_write": False,
                "continuation_commands": _continuation_commands(
                    request, command_prefix
                ),
            },
        )

    validate_wait_options(
        wait_timeout_seconds=request.wait_timeout_seconds,
        wait_interval_seconds=request.wait_interval_seconds,
    )
    validate_read_deadline_runtime()
    if request.query is not None and request.spec_file is not None:
        raise ValidationError(
            "Choose a model reference or a native specification, not both."
        )
    if request.dry_run:
        banner = "Dry-run preview mode: no GPUStack resources will change."
    elif request.confirmed:
        banner = "Confirmed with --yes: GPUStack will deploy once the plan is ready."
    else:
        banner = "No GPUStack resources will change until you choose an action and confirm the plan."
    write_launch_progress(banner, stream=prompt_stream)
    write_launch_progress(
        "Effective target: " + json.dumps(progress_identity or {}, ensure_ascii=True),
        stream=prompt_stream,
    )
    if request.query is None and request.spec_file is None:
        while True:
            value = _prompt(
                input_stream,
                prompt_stream,
                "Model reference or search query, @PATH for a private specification (q to cancel): ",
            )
            if _is_cancel(value):
                raise _cancelled_before_apply()
            if value.startswith("@") and value[1:].strip():
                request = replace(request, spec_file=value[1:].strip())
                break
            if value and not value.startswith("@"):
                request = replace(request, query=value)
                break
            _write_prompt_error(
                prompt_stream, "Enter a model or @PATH, or q to cancel."
            )
    model_spec = (
        load_structured_file_or_stdin(
            request.spec_file,
            allow_stdin=True,
            require_private=False,
            require_private_if_secrets=True,
            max_bytes=MAX_RECORD_BYTES,
            error_message="Unable to read the deployment specification file.",
            invalid_reason="deploy_spec_invalid",
            type_error_message="The deployment specification must be a JSON or YAML mapping object.",
        )
        if request.spec_file is not None
        else None
    )
    if model_spec is not None and request.explicit_sources:
        raise ValidationError(
            "--sources cannot be combined with a native specification."
        )
    if request.cluster is None:
        spec_cluster_id = (
            model_spec.get("cluster_id") if isinstance(model_spec, dict) else None
        )
        if type(spec_cluster_id) is int and spec_cluster_id > 0:
            request = replace(request, cluster=spec_cluster_id)
        else:
            request = replace(
                request,
                cluster=_select_cluster(
                    client,
                    stdin=input_stream,
                    stderr=prompt_stream,
                    headless=headless,
                    request=request,
                    command_prefix=command_prefix,
                ),
            )

    candidate_id = None
    resolution_warnings: list[dict[str, Any]] = []
    if model_spec is None:
        write_launch_progress("Resolving model candidates...", stream=prompt_stream)
        resolution, resolution_warnings = resolve_model_candidates(
            client,
            query=request.query,
            sources=request.sources,
            explicit_sources=request.explicit_sources,
            remote_fetchers={
                "huggingface": _source_fetcher(fetch_model_metadata, "huggingface"),
                "modelscope": _source_fetcher(fetch_model_metadata, "modelscope"),
            },
        )
        candidates = resolution.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise UserActionRequiredError(
                "No model candidate is available for deployment.",
                details={
                    "query": request.query,
                    "resolution": resolution,
                    "warnings": resolution_warnings,
                    "continuation_commands": _continuation_commands(
                        request, command_prefix
                    ),
                },
            )
        if any(not isinstance(candidate, dict) for candidate in candidates):
            raise ValidationError(
                "Model resolution returned an invalid candidate shape.",
                details={
                    "reason": "invalid_candidate_shape",
                    "candidate_count": len(candidates),
                },
            )
        write_launch_candidates(resolution, stream=prompt_stream)
        candidate_id = _select_candidate(
            resolution,
            stdin=input_stream,
            stderr=prompt_stream,
            headless=headless,
            request=request,
            command_prefix=command_prefix,
        )
    plan_warnings: list[dict[str, Any]] = []
    plan_payload: dict[str, Any]
    while True:
        write_launch_progress(
            "Requesting Server assessment for the selected model...",
            stream=prompt_stream,
        )
        intent = DeploymentIntent(
            candidate_id=candidate_id,
            model_spec=model_spec,
            cluster=request.cluster,
            backend=request.backend,
            replicas=request.replicas if request.replicas_overridden else None,
            distributed_across_workers=request.distributed_across_workers,
            scheduling_preference=request.scheduling_preference,
            catalog_spec_index=request.catalog_spec_index,
        )
        try:
            plan, current_warnings = prepare_deployment(
                client,
                intent,
                environment_url=environment_url,
                environment_organization_id=environment_organization_id,
            )
        except UserActionRequiredError as error:
            if error.details.get("reason") != "catalog_spec_selection_required":
                raise
            if headless:
                raise UserActionRequiredError(
                    "Multiple Catalog specifications matched; pass --catalog-spec-index for non-interactive deployment.",
                    details=error.details,
                ) from None
            request = replace(
                request,
                catalog_spec_index=_select_catalog_spec(
                    error.details, stdin=input_stream, stderr=prompt_stream
                ),
            )
            continue
        plan_warnings = list(current_warnings)
        plan_payload = plan.to_dict()
        if request.dry_run:
            return (
                build_dry_run_preview(
                    operation="deploy",
                    method="POST",
                    path="/v2/models",
                    payload=plan_payload.get("reviewed_spec"),
                    details={
                        "plan": plan_payload,
                        "launch": {
                            "query": request.query,
                            "spec_file": request.spec_file,
                            "candidate_id": candidate_id,
                            "dry_run_plan_id": plan_payload.get("plan_id"),
                        },
                    },
                ),
                _dedupe_warnings([*resolution_warnings, *plan_warnings]),
            )
        write_launch_plan_review(
            plan_payload,
            stream=prompt_stream,
        )
        available = plan_payload.get("status") == "ready" and not plan_payload.get(
            "blockers"
        )
        if headless:
            if not available:
                raise UserActionRequiredError(
                    "Deployment plan is blocked; resolve blockers before deploying.",
                    details={
                        "reason": "plan_blocked",
                        "plan": plan_payload,
                        "blockers": plan_payload.get("blockers"),
                        "continuation_commands": _continuation_commands(
                            request, command_prefix, candidate_id=candidate_id
                        ),
                    },
                )
            break
        if request.confirmed and available:
            break
        action = _select_launch_action(
            plan_payload,
            stdin=input_stream,
            stderr=prompt_stream,
        )
        if action == "refresh":
            write_launch_progress(
                "Refreshing GPUStack resources and rebuilding the plan...",
                stream=prompt_stream,
            )
            continue
        if action == "cancel":
            raise UserActionRequiredError(
                "Deployment was cancelled; no deployment was created.",
                details={
                    "reason": "cancelled",
                    "candidate_id": candidate_id,
                    "plan_id": plan_payload.get("plan_id"),
                    "plan_hash": plan_payload.get("plan_hash"),
                    "continuation_commands": _continuation_commands(
                        request, command_prefix, candidate_id=candidate_id
                    ),
                },
            )
        break

    write_launch_progress(
        "Applying the confirmed plan and waiting for route readiness...",
        stream=prompt_stream,
    )
    with (
        WaitProgress(
            request.progress_mode,
            pretty=request.show_wait_progress,
            stream=prompt_stream,
            identity=progress_identity,
        ) as progress,
        scoped_follow_up_errors(command_prefix),
    ):
        result, apply_warnings = apply_deployment_plan(
            client,
            raw_plan_payload=plan_payload,
            wait=True,
            wait_timeout_seconds=request.wait_timeout_seconds,
            wait_interval_seconds=request.wait_interval_seconds,
            progress_callback=progress,
            confirmed=True,
            expected_url=environment_url,
            expected_organization_id=environment_organization_id,
        )
    route = result.get("route") if isinstance(result.get("route"), dict) else {}
    access_command = _access_create_command(route.get("name"), command_prefix)
    result["launch"] = {
        "query": request.query,
        "spec_file": request.spec_file,
        "candidate_id": candidate_id,
        "confirmed_plan_id": plan_payload.get("plan_id"),
        "confirmed_plan_hash": plan_payload.get("plan_hash"),
    }
    result["next_steps"] = {"access_create": access_command}
    write_launch_progress(
        f"Route is ready. Create scoped access separately with: {access_command}",
        stream=prompt_stream,
    )
    return result, _dedupe_warnings(
        [*resolution_warnings, *plan_warnings, *apply_warnings]
    )


def _require_tty(
    stdin: TextIO, *, request: LaunchRequest, command_prefix: tuple[str, ...]
) -> None:
    if stdin.isatty() and not request.no_input:
        return
    if request.query is not None or request.spec_file is not None:
        return
    raise UserActionRequiredError(
        "deploy requires an interactive terminal without --no-input; pass --spec-file or --model, or use deploy plan/apply for automation.",
        details={
            "reason": "input_disabled" if request.no_input else "non_tty",
            "continuation_commands": _continuation_commands(request, command_prefix),
        },
    )


def _select_cluster(
    client: Any,
    *,
    stdin: TextIO,
    stderr: TextIO,
    headless: bool = False,
    request: LaunchRequest | None = None,
    command_prefix: tuple[str, ...] = ("gpustackctl",),
) -> int:
    clusters = list_clusters(client)["items"]
    if not clusters:
        raise UserActionRequiredError(
            "No visible deployment cluster is available.",
            details={"reason": "cluster_selection_required"},
        )
    for index, cluster in enumerate(clusters, start=1):
        if type(cluster.get("id")) is not int or cluster["id"] <= 0:
            raise ValidationError("Cluster inventory contains an invalid identity.")
        write_launch_progress(
            f"{index}. {cluster.get('name', '(unnamed)')} (cluster ID {cluster['id']})",
            stream=stderr,
        )
    if len(clusters) == 1:
        write_launch_progress(
            f"Using the only visible cluster: {clusters[0].get('name', '(unnamed)')} "
            f"(cluster ID {clusters[0]['id']}). Review it before confirming deployment.",
            stream=stderr,
        )
        return clusters[0]["id"]
    if headless:
        raise UserActionRequiredError(
            "Multiple deployment clusters are available; pass --cluster-id for non-interactive deployment.",
            details={
                "reason": "cluster_selection_required",
                "clusters": [
                    {"id": cluster["id"], "name": cluster.get("name")}
                    for cluster in clusters
                ],
                "continuation_commands": (
                    _continuation_commands(request, command_prefix)
                    if request is not None
                    else []
                ),
            },
        )
    while True:
        value = _prompt(
            stdin,
            stderr,
            f"Select deployment cluster 1-{len(clusters)} (q to cancel): ",
        )
        if _is_cancel(value):
            raise _cancelled_before_apply()
        if value.isdigit() and 1 <= int(value) <= len(clusters):
            return clusters[int(value) - 1]["id"]
        _write_prompt_error(stderr, "Choose a listed cluster number, or q to cancel.")


def _format_catalog_spec(spec: Any) -> str:
    if not isinstance(spec, dict) or not spec:
        return "unspecified"
    parts: list[str] = []
    name = spec.get("name")
    if isinstance(name, str) and name:
        parts.append(name)
    backend = spec.get("backend")
    backend_version = spec.get("backend_version")
    if backend:
        parts.append(
            f"{backend} {backend_version}" if backend_version else str(backend)
        )
    if spec.get("size") not in (None, ""):
        parts.append(f"size={spec['size']}")
    if spec.get("quantization"):
        parts.append(str(spec["quantization"]))
    if spec.get("mode"):
        parts.append(f"mode={spec['mode']}")
    source = spec.get("source")
    source_ref = (
        spec.get("huggingface_repo_id")
        or spec.get("model_scope_model_id")
        or spec.get("local_path")
    )
    file_ref = spec.get("huggingface_filename") or spec.get("model_scope_file_path")
    if source and source_ref:
        ref = f"{source_ref}/{file_ref}" if file_ref else str(source_ref)
        parts.append(f"{source}={ref}")
    elif source_ref:
        parts.append(str(source_ref))
    elif source:
        parts.append(f"source={source}")
    if spec.get("replicas") not in (None, ""):
        parts.append(f"replicas={spec['replicas']}")
    if not parts:
        parts = [f"{key}={value}" for key, value in spec.items() if value is not None]
    return " | ".join(parts) if parts else "unspecified"


def _select_catalog_spec(
    details: dict[str, Any], *, stdin: TextIO, stderr: TextIO
) -> int:
    choices = details.get("choices", [])
    if not choices:
        raise UserActionRequiredError(
            "No Catalog specification is available for selection.", details=details
        )
    indexes = set()
    for choice in choices:
        index = choice["index"]
        indexes.add(index)
        write_launch_progress(
            f"Catalog specification {index}: {_format_catalog_spec(choice.get('spec'))}",
            stream=stderr,
        )
    while True:
        value = _prompt(
            stdin, stderr, "Select a listed Catalog specification index (q to cancel): "
        )
        if _is_cancel(value):
            raise _cancelled_before_apply()
        if value.isdigit() and int(value) in indexes:
            return int(value)
        _write_prompt_error(
            stderr, "Choose a listed specification index, or q to cancel."
        )


def _casefold(value: str) -> str:
    return " ".join(value.casefold().split())


def _is_exact_candidate_match(candidate: dict[str, Any], query: Any) -> bool:
    if not isinstance(query, str) or not query.strip():
        return False
    source = candidate.get("source")
    if source == "catalog":
        normalized_query = _casefold(query)
        metadata = candidate.get("metadata")
        match_meta = metadata.get("match") if isinstance(metadata, dict) else None
        if not isinstance(match_meta, dict):
            match_meta = {}
        model_set_id = candidate.get("model_set_id")
        if model_set_id is None:
            model_set_id = match_meta.get("model_set_id")
        if (
            model_set_id is not None
            and not isinstance(model_set_id, bool)
            and normalized_query == str(model_set_id)
        ):
            return True
        model_set_name = candidate.get("model_set_name")
        if model_set_name is None:
            model_set_name = match_meta.get("model_set_name")
        return isinstance(model_set_name, str) and normalized_query == _casefold(
            model_set_name
        )
    model = candidate.get("model")
    if source in {"huggingface", "modelscope"}:
        return isinstance(model, str) and _casefold(query) == _casefold(model)
    return isinstance(model, str) and model == query


def _select_candidate(
    resolution: dict[str, Any],
    *,
    stdin: TextIO,
    stderr: TextIO,
    headless: bool = False,
    request: LaunchRequest | None = None,
    command_prefix: tuple[str, ...] = ("gpustackctl",),
) -> str:
    candidates = resolution["candidates"]
    if len(candidates) == 1:
        candidate = candidates[0]
        query = resolution.get("query")
        exact_match = _is_exact_candidate_match(candidate, query)
        if exact_match or (not headless and candidate.get("confidence") == "high"):
            candidate_id = candidate.get("candidate_id")
            if not isinstance(candidate_id, str) or not candidate_id:
                raise ValidationError(
                    "The only matching candidate is missing candidate_id."
                )
            write_launch_progress(
                f"Using the only explicit model match: {candidate_id}. "
                "Review it before confirming deployment.",
                stream=stderr,
            )
            return candidate_id
    default_id = resolution.get("recommended_candidate_id")
    if headless:
        raise UserActionRequiredError(
            "Model reference did not resolve to a single exact match; narrow --sources, pass an exact model reference, or use deploy plan --candidate-id.",
            details={
                "reason": "candidate_selection_required",
                "candidates": candidates,
                "continuation_commands": (
                    _continuation_commands(request, command_prefix)
                    if request is not None
                    else []
                ),
            },
        )
    if default_id is None and len(candidates) == 1:
        default_id = candidates[0].get("candidate_id")
    default_index = next(
        (
            index
            for index, item in enumerate(candidates, start=1)
            if item.get("candidate_id") == default_id
        ),
        None,
    )
    if default_index is not None and resolution.get("recommended_candidate_id"):
        default_text = f" [{default_index} recommended]"
    elif default_index is not None:
        default_text = f" [{default_index} only candidate]"
    else:
        default_text = ""
    while True:
        value = _prompt(
            stdin,
            stderr,
            f"Select model candidate 1-{len(candidates)}{default_text} (q to cancel): ",
        )
        if _is_cancel(value):
            raise _cancelled_before_apply()
        if not value and default_index is not None:
            value = str(default_index)
        if value.isdigit() and 1 <= int(value) <= len(candidates):
            candidate_id = candidates[int(value) - 1].get("candidate_id")
            if not isinstance(candidate_id, str) or not candidate_id:
                raise ValidationError(
                    "Selected resolution candidate is missing candidate_id.",
                    details={"selection": int(value)},
                )
            return candidate_id
        _write_prompt_error(
            stderr,
            f"Choose a number from 1 to {len(candidates)}, or q to cancel.",
        )


def _select_launch_action(
    plan: dict[str, Any], *, stdin: TextIO, stderr: TextIO
) -> str:
    available = plan.get("status") == "ready" and not plan.get("blockers")
    write_launch_action_menu(plan, stream=stderr, apply_available=available)
    while True:
        value = _prompt(stdin, stderr, "Choose an action [3 cancel]: ").lower()
        if not value or _is_cancel(value) or value == "3":
            return "cancel"
        if value in {"1", "apply"} and available:
            return "apply"
        if value in {"2", "refresh"}:
            return "refresh"
        _write_prompt_error(
            stderr, "Choose 1, 2, or 3. Blocked plans cannot be applied."
        )


def _prompt(stdin: TextIO, stderr: TextIO, message: str) -> str:
    stderr.write(message)
    stderr.flush()
    try:
        value = stdin.readline()
    except KeyboardInterrupt as exc:
        raise _cancelled_before_apply() from exc
    if value == "":
        raise UserActionRequiredError(
            "Interactive input ended before deployment was confirmed.",
            details={"reason": "end_of_input"},
        )
    return value.strip()


def _is_cancel(value: str) -> bool:
    return value.lower() in {"q", "quit", "cancel"}


def _cancelled_before_apply() -> UserActionRequiredError:
    return UserActionRequiredError(
        "Deployment was cancelled; no deployment was created.",
        details={"reason": "cancelled"},
    )


def _write_prompt_error(stderr: TextIO, message: str) -> None:
    stderr.write(f"{message}\n")
    stderr.flush()


def deploy_continuation_commands(
    request: LaunchRequest,
    command_prefix: tuple[str, ...],
    *,
    candidate_id: str | None = None,
) -> list[str]:
    plan = [
        *command_prefix,
        "deploy",
        "plan",
        "--spec-file" if request.spec_file is not None else "--candidate-id",
        request.spec_file or candidate_id or "<candidate_id>",
        "--cluster-id",
        str(request.cluster) if request.cluster is not None else "<cluster_id>",
        "--save-to",
        "plan.json",
    ]
    if request.backend is not None:
        plan.extend(("--backend", request.backend))
    if request.replicas_overridden:
        plan.extend(("--replicas", str(request.replicas)))
    if request.catalog_spec_index is not None:
        plan.extend(("--catalog-spec-index", str(request.catalog_spec_index)))
    for flag, value in (
        ("--distributed-across-workers", request.distributed_across_workers),
        ("--placement-strategy", request.scheduling_preference),
    ):
        if value != "auto":
            plan.extend((flag, value))
    apply = [
        *command_prefix,
        "deploy",
        "apply",
        "--plan-file",
        "plan.json",
        "--confirm",
        "--wait",
        "--wait-timeout",
        str(request.wait_timeout_seconds),
        "--wait-interval",
        str(request.wait_interval_seconds),
    ]
    if request.progress_mode is not None:
        apply.extend(("--progress", request.progress_mode))
    commands = [shlex.join(plan), shlex.join(apply)]
    if candidate_id is None and request.spec_file is None:
        resolve = [
            *command_prefix,
            "models",
            "resolve",
            request.query or "<model_reference>",
        ]
        if request.explicit_sources:
            resolve.extend(("--sources", ",".join(request.sources)))
        commands.insert(0, shlex.join(resolve))
        commands.append(_access_create_command(None, command_prefix))
    return commands


_continuation_commands = deploy_continuation_commands


def _access_create_command(route_name: Any, command_prefix: tuple[str, ...]) -> str:
    return shlex.join(
        [
            *command_prefix,
            "access",
            "create",
            "--yes",
            "--route",
            route_name
            if isinstance(route_name, str) and route_name
            else "<ready_route_name>",
        ]
    )


def _dedupe_warnings(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        key = repr(sorted(item.items()))
        if key in seen:
            continue
        seen.add(key)
        result.append(dict(item))
    return result


def _source_fetcher(
    fetcher: Callable[..., ModelMetadata], source: str
) -> Callable[..., ModelMetadata]:
    def fetch(*, model: str) -> ModelMetadata:
        return fetcher(source=source, model=model)

    return fetch
