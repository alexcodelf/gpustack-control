from __future__ import annotations

import json
import shlex
from typing import Any, TextIO

from ..core.errors import UserActionRequiredError, ValidationError
from ..core.value_utils import get_field
from ..output.rendering import write_line
from ..resources.access_management import AccessShowOptions, show_route_access
from .model_logs import collect_model_log_evidence
from .model_observation import (
    ModelSelector,
    list_deployed_models,
    list_model_route_targets,
    normalize_model_list_item,
    observe_model,
    required_int,
)


def observe_interactively(
    client: Any,
    *,
    stdin: TextIO,
    stderr: TextIO,
    management_base_url: str,
    environment: dict[str, Any],
    command_prefix: tuple[str, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    write_line(
        stderr, "Effective target: " + json.dumps(environment, ensure_ascii=True)
    )
    inventory, warnings = list_deployed_models(client)
    deployments = inventory["models"]
    if not deployments:
        raise UserActionRequiredError(
            "No visible deployment is available; use deploy to create one.",
            details={"reason": "no_visible_deployments", "remote_write": False},
        )
    for deployment in deployments:
        required_int(deployment, "id", "model")
    selected = deployments[
        _choose(
            [
                f"{model['name']} (model ID {model['id']}, "
                f"cluster {model['cluster_id']}, {model['state']})"
                for model in deployments
            ],
            "Select deployment",
            stdin=stdin,
            stderr=stderr,
        )
    ]
    model_id = selected["id"]
    task = ("status", "logs", "access")[
        _choose(
            [
                "Show status",
                "Read recent logs (up to 200 lines)",
                "Show access snippets",
            ],
            "Select observation",
            stdin=stdin,
            stderr=stderr,
        )
    ]
    observation, observed_warnings = observe_model(
        client, selector=ModelSelector(model_id=model_id)
    )
    warnings.extend(observed_warnings)
    current = normalize_model_list_item(observation.model)
    changed = [
        field
        for field in (
            "id",
            "name",
            "cluster_id",
            "organization_id",
            "owner_principal_id",
            "created_at",
        )
        if selected.get(field) is not None and selected[field] != current.get(field)
    ]
    if changed:
        raise ValidationError(
            "The selected deployment changed; select it again.",
            details={
                "reason": "model_identity_changed",
                "model_id": model_id,
                "changed_fields": changed,
            },
        )
    observation.instances = [
        instance
        for instance in observation.instances
        if required_int(instance, "model_id", "model instance") == model_id
    ]
    observation.route_targets = [
        target
        for target in observation.route_targets
        if required_int(target, "model_id", "route target") == model_id
    ]
    selection = {"model_id": model_id}
    if task == "status":
        result = observation.to_status()
        command = ("models", "status", "--id", str(model_id))
    elif task == "logs":
        instance_id = None
        if len(observation.instances) > 1:
            instance = observation.instances[
                _choose(
                    [
                        f"{get_field(instance, 'name')} "
                        f"(instance ID {required_int(instance, 'id', 'model instance')}, "
                        f"worker {get_field(instance, 'worker_id')}, "
                        f"{get_field(instance, 'state')})"
                        for instance in observation.instances
                    ],
                    "Select log instance",
                    stdin=stdin,
                    stderr=stderr,
                )
            ]
            instance_id = required_int(instance, "id", "model instance")
        result, log_warnings = collect_model_log_evidence(
            client, observation, instance_id=instance_id, tail=200
        )
        warnings.extend(log_warnings)
        selection["instance_id"] = result["selected_instance"]["id"]
        command = (
            "models",
            "logs",
            "--id",
            str(model_id),
            "--instance-id",
            str(selection["instance_id"]),
            "--tail",
            "200",
        )
    else:
        if not observation.route_targets_observed:
            raise ValidationError(
                "Routes for the selected deployment could not be observed.",
                details={
                    "reason": "deployment_routes_unobserved",
                    "model_id": model_id,
                },
            )
        routes = observation.to_status()["routes"]
        if not routes:
            raise UserActionRequiredError(
                "The selected deployment has no observed route.",
                details={"reason": "deployment_route_missing", "model_id": model_id},
            )
        for route in routes:
            required_int(route, "route_id", "route")
            if not route["route_name"]:
                raise ValidationError("An observed route is missing its name.")
        route = routes[
            _choose(
                [
                    f"{route['route_name']} (route ID {route['route_id']})"
                    for route in routes
                ],
                "Select access route",
                stdin=stdin,
                stderr=stderr,
            )
            if len(routes) > 1
            else 0
        ]
        targets, target_warnings = list_model_route_targets(
            client, model_id=model_id, required=True
        )
        warnings.extend(target_warnings)
        if not any(
            required_int(target, "model_id", "route target") == model_id
            and required_int(target, "route_id", "route target") == route["route_id"]
            for target in targets
        ):
            raise ValidationError(
                "The selected route is no longer linked to the deployment.",
                details={"reason": "deployment_route_changed", "model_id": model_id},
            )
        result, access_warnings = show_route_access(
            client,
            management_base_url=management_base_url,
            options=AccessShowOptions(route_name=route["route_name"]),
        )
        if result["route"]["id"] != route["route_id"] or not any(
            model["id"] == model_id for model in result["route"]["bound_models"]
        ):
            raise ValidationError(
                "The selected route identity or deployment link changed; select it again.",
                details={"reason": "deployment_route_changed", "model_id": model_id},
            )
        warnings.extend(access_warnings)
        selection["route_id"] = route["route_id"]
        command = ("access", "show", "--route", route["route_name"])
    write_line(stderr, "Direct command: " + shlex.join((*command_prefix, *command)))
    result["task"] = task
    result["selection"] = selection
    return result, warnings


def _choose(labels: list[str], title: str, *, stdin: TextIO, stderr: TextIO) -> int:
    write_line(stderr, title + ":")
    for index, label in enumerate(labels, start=1):
        write_line(stderr, f"{index}. {label}")
    while True:
        stderr.write("Choose a number (q to cancel): ")
        stderr.flush()
        try:
            answer = stdin.readline()
        except KeyboardInterrupt as exc:
            raise _cancelled("cancelled") from exc
        if not answer:
            raise _cancelled("end_of_input")
        value = answer.strip()
        if value.lower() in {"q", "quit", "cancel"}:
            raise _cancelled("cancelled")
        if value.isascii() and value.isdecimal() and len(value) <= 10:
            index = int(value)
            if 1 <= index <= len(labels):
                return index - 1
        write_line(stderr, f"Choose a number from 1 to {len(labels)}, or q to cancel.")


def _cancelled(reason: str) -> UserActionRequiredError:
    return UserActionRequiredError(
        "Observation cancelled; no resources were changed or inference sent.",
        details={"reason": reason, "remote_write": False},
    )
