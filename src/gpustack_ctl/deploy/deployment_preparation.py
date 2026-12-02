"""Resolve the user's selected source, then ask Server to assess that exact input."""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import UserActionRequiredError, ValidationError
from ..core.value_utils import int_or_none, jsonable
from ..models.model_evaluation import public_evaluation_result
from ..models.model_resolution import split_candidate_id
from ..resources.backends import canonicalize_backend_name, display_backend_name
from ..resources.catalog_reference import find_catalog_model_set, list_catalog_specs
from .planner.base import DeploymentPlan
from .planner.deploy import SOURCE_REFERENCE_FIELDS, build_deployment_plan


@dataclass(frozen=True, slots=True)
class DeploymentIntent:
    candidate_id: str | None = None
    source: str | None = None
    model: str | None = None
    model_set_id: int | str | None = None
    model_set_name: str | None = None
    cluster: str | int | None = None
    backend: str | None = None
    replicas: int | None = None
    distributed_across_workers: str = "auto"
    scheduling_preference: str = "auto"
    model_spec: dict[str, Any] | None = None
    catalog_spec_index: int | None = None
    name: str | None = None
    ttl_seconds: int = 900


def prepare_deployment(
    client: Any,
    intent: DeploymentIntent,
    *,
    environment_url: str | None = None,
    environment_organization_id: str | None = None,
) -> tuple[DeploymentPlan, list[dict[str, Any]]]:
    cluster_id = int_or_none(intent.cluster, coerce=True)
    if isinstance(intent.cluster, bool) or cluster_id is None or cluster_id <= 0:
        raise ValidationError(
            "Select one numeric cluster ID with --cluster-id; inspect clusters list for available targets.",
            details={"reason": "cluster_selection_required"},
        )
    if not environment_url:
        raise ValidationError("Deployment planning requires the selected Server URL.")
    if intent.replicas is not None and (
        type(intent.replicas) is not int or intent.replicas < 1
    ):
        raise ValidationError(
            "Deployment replicas must be at least one.",
            details={"replicas": intent.replicas},
        )
    supplied_names = (
        intent.name,
        intent.model_spec.get("name") if intent.model_spec is not None else None,
    )
    if any(
        name is not None and (not isinstance(name, str) or not name.strip())
        for name in supplied_names
    ):
        raise ValidationError(
            "An explicit deployment name must be a non-empty string.",
            details={"field": "name"},
        )
    spec, requested = resolve_deployment_intent(client, intent, cluster_id)
    if intent.name is not None:
        if intent.model_spec is not None and spec.get("name") not in (
            None,
            intent.name,
        ):
            raise ValidationError("--name conflicts with the selected specification.")
        spec["name"] = intent.name
    if not spec.get("name"):
        source = spec.get("source")
        reference = spec.get(SOURCE_REFERENCE_FIELDS.get(source, ""))
        if not isinstance(reference, str) or not reference.strip():
            raise ValidationError(
                "The selected source requires an exact model reference."
            )
        raw = (
            "local-" + reference.rstrip("/").rsplit("/", 1)[-1]
            if source == "local_path"
            else reference
        )
        slug = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
        spec["name"] = (slug if slug and slug[0].isalpha() else "m-" + slug)[
            :48
        ].rstrip("-")
    spec.setdefault("replicas", 1)
    return build_deployment_plan(
        client,
        spec=spec,
        cluster_id=cluster_id,
        requested=requested,
        server_url=environment_url,
        organization_id=environment_organization_id,
        ttl_seconds=intent.ttl_seconds,
    )


def resolve_deployment_intent(
    client: Any, intent: DeploymentIntent, cluster_id: int
) -> tuple[dict, dict]:
    if intent.model_spec is not None:
        if (
            any(
                value is not None
                for value in (
                    intent.source,
                    intent.candidate_id,
                    intent.model,
                    intent.model_set_id,
                    intent.model_set_name,
                    intent.catalog_spec_index,
                    intent.backend,
                    intent.replicas,
                )
            )
            or intent.distributed_across_workers != "auto"
            or intent.scheduling_preference != "auto"
        ):
            raise ValidationError(
                "--spec-file cannot be combined with model-reference or configuration overrides."
            )
        spec = deepcopy(intent.model_spec)
        if "cluster_id" in spec:
            spec_cluster_id = spec.pop("cluster_id")
            if isinstance(spec_cluster_id, bool):
                raise ValidationError(
                    "cluster_id in the specification file must be a positive integer.",
                    details={
                        "reason": "cluster_id_invalid",
                        "cluster_id": cluster_id,
                        "spec_cluster_id": spec_cluster_id,
                    },
                )
            if spec_cluster_id is not None and spec_cluster_id != cluster_id:
                raise ValidationError(
                    "--cluster-id conflicts with cluster_id in the specification file.",
                    details={
                        "reason": "cluster_id_conflict",
                        "cluster_id": cluster_id,
                        "spec_cluster_id": spec_cluster_id,
                    },
                )
        source = spec.get("source")
        if not isinstance(source, str):
            raise ValidationError("The specification requires a native source.")
        requested = {
            "source": "modelscope" if source == "model_scope" else source,
            "model": spec.get(SOURCE_REFERENCE_FIELDS.get(source, "")),
            "input": "spec_file",
        }
        return spec, requested

    if intent.candidate_id:
        if any(
            value is not None
            for value in (
                intent.source,
                intent.model,
                intent.model_set_id,
                intent.model_set_name,
            )
        ):
            raise ValidationError(
                "candidate_id cannot be combined with explicit model-reference fields."
            )
        source, model = split_candidate_id(intent.candidate_id)
    else:
        source, model = intent.source, intent.model
    if source == "catalog":
        if intent.model is not None:
            raise ValidationError(
                "Catalog plans require a model-set selection, not --model."
            )
        identifier = int_or_none(
            model if intent.candidate_id else intent.model_set_id, coerce=True
        )
        if identifier is None or identifier <= 0:
            raise ValidationError("Catalog plans require a positive model-set ID.")
        adapter = adapt_client(client)
        model_set = find_catalog_model_set(adapter, identifier)
        if model_set is None:
            raise ValidationError(
                "The selected Catalog model set is not visible.",
                details={
                    "reason": "catalog_model_set_not_found",
                    "model_set_id": identifier,
                },
            )
        if (
            intent.model_set_name is not None
            and intent.model_set_name != model_set["name"]
        ):
            raise ValidationError(
                "Catalog name does not match the selected model-set ID.",
                details={
                    "reason": "catalog_model_set_mismatch",
                    "model_set_id": identifier,
                },
            )
        specs = [
            jsonable(item)
            for item in list_catalog_specs(adapter, identifier, cluster_id=cluster_id)
        ]
        if any(not isinstance(item, dict) for item in specs):
            raise ValidationError(
                "Catalog returned a non-object specification; no choice can be approved."
            )
        if intent.backend is not None:
            specs = [
                item
                for item in specs
                if isinstance(item, dict)
                and canonicalize_backend_name(item.get("backend"))
                == canonicalize_backend_name(intent.backend)
            ]
        if not specs:
            raise UserActionRequiredError(
                "No Catalog specification matches the selected model set, cluster, and backend.",
                details={
                    "reason": "catalog_spec_unavailable",
                    "model_set_id": identifier,
                    "backend": intent.backend,
                },
            )
        index = intent.catalog_spec_index
        if index is None and len(specs) == 1:
            index = 0
        if type(index) is not int or index < 0 or index >= len(specs):
            choices = []
            for choice_index, item in enumerate(specs[:20]):
                public = public_evaluation_result({"default_spec": item}).get(
                    "default_spec", {}
                )
                choices.append(
                    {"index": choice_index, "spec": public, "redacted": public != item}
                )
            raise UserActionRequiredError(
                "Choose one Catalog specification with --catalog-spec-index; no backend or performance ranking is inferred.",
                details={
                    "reason": "catalog_spec_selection_required",
                    "model_set_id": identifier,
                    "cluster_id": cluster_id,
                    "backend_filter": intent.backend,
                    "spec_count": len(specs),
                    "choices": choices,
                    "choices_truncated": len(specs) > len(choices),
                },
            )
        spec = deepcopy(specs[index])
        # The Catalog serializes these Server-owned defaults. They are not user
        # inputs and do not enter the evaluation or ModelCreate request.
        spec.pop("owner_principal_id", None)
        spec.pop("ready_replicas", None)
        requested = {
            "source": "catalog",
            "model_set_id": identifier,
            "model_set_name": model_set["name"],
            "catalog_spec_index": index,
        }
    else:
        native_source = "model_scope" if source == "modelscope" else source
        if (
            native_source not in SOURCE_REFERENCE_FIELDS
            or not isinstance(model, str)
            or not model.strip()
        ):
            raise ValidationError(
                "Deployment requires an exact supported source and model reference."
            )
        if any(
            value is not None
            for value in (
                intent.model_set_id,
                intent.model_set_name,
                intent.catalog_spec_index,
            )
        ):
            raise ValidationError("Catalog selectors require a Catalog model set.")
        spec = {"source": native_source, SOURCE_REFERENCE_FIELDS[native_source]: model}
        requested = {"source": source, "model": model}
        if intent.backend is not None:
            spec["backend"] = (
                display_backend_name(canonicalize_backend_name(intent.backend))
                or intent.backend
            )
    if intent.replicas is not None:
        spec["replicas"] = intent.replicas
    if intent.distributed_across_workers != "auto":
        if intent.distributed_across_workers not in {"true", "false"}:
            raise ValidationError("Invalid distributed inference choice.")
        spec["distributed_inference_across_workers"] = (
            intent.distributed_across_workers == "true"
        )
    if intent.scheduling_preference != "auto":
        if intent.scheduling_preference not in {"binpack", "spread"}:
            raise ValidationError("Invalid placement strategy.")
        spec["placement_strategy"] = intent.scheduling_preference
    return spec, requested
