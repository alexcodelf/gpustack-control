"""CLI adapter for the model update request contract."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace, _ArgumentGroup
from typing import Any

from ..core.control_input import parse_json_argument
from ..core.errors import ValidationError
from ..core.file_input import MAX_RECORD_BYTES
from ..core.structured_input import load_structured_file_or_stdin
from .model_update_payload import MODEL_UPDATE_SCHEMA, UNSET, ModelUpdateRequest


def register_model_update_options(parser: ArgumentParser) -> None:
    """Register model update flags without exposing the domain registry to commands."""

    metadata = parser.add_argument_group("Metadata and access")
    source = parser.add_argument_group("Model source")
    placement = parser.add_argument_group("Replicas and placement")
    runtime = parser.add_argument_group(
        "Runtime settings",
        "Success verifies saved settings; instance replacement and runtime verification are separate operations.",
    )
    patch = parser.add_argument_group(
        "Patch input",
        "Use a sparse JSON object for multiple fields; omission preserves a field and explicit null clears a nullable field.",
    )
    runtime_parameters = runtime.add_mutually_exclusive_group()
    runtime_parameters.add_argument(
        "--backend-parameters-json",
        help="Replace backend parameters with a JSON string array or null.",
    )
    runtime_parameters.add_argument(
        "--backend-parameter",
        action="append",
        dest="backend_parameters",
        help=(
            "Replace backend parameters with one value. Repeat this option for "
            "multiple values; use --backend-parameter=--flag for values that "
            "start with '--'."
        ),
    )
    for field, spec in MODEL_UPDATE_SCHEMA.items():
        if field == "backend_parameters" or spec.cli_flag is None:
            continue
        if field in {
            "name",
            "description",
            "categories",
            "meta",
            "generic_proxy",
            "native_anthropic_api",
            "access_policy",
        }:
            options = metadata
        elif field in {
            "source",
            "huggingface_repo_id",
            "huggingface_filename",
            "model_scope_model_id",
            "model_scope_file_path",
            "local_path",
        }:
            options = source
        elif field in {
            "replicas",
            "cluster_id",
            "placement_strategy",
            "distributed_inference_across_workers",
            "worker_selector",
            "gpu_selector",
            "gpu_type_selector",
            "distributable",
            "scaling_schedule",
        }:
            options = placement
        else:
            options = runtime
        if spec.cli_json_kind is not None:
            options.add_argument(
                spec.cli_flag,
                dest=spec.cli_dest or f"{field}_json",
                default=UNSET,
                help=(f"Replace {field} with a JSON {spec.cli_json_kind} or null."),
            )
        else:
            _add_update_scalar_option(options, field, spec)
    patch_source = patch.add_mutually_exclusive_group()
    patch_source.add_argument(
        "--patch-json",
        default=UNSET,
        help="Apply a sparse JSON object patch for fields supported by GPUStack.",
    )
    patch_source.add_argument(
        "--patch-file",
        "-f",
        default=UNSET,
        help="Apply a sparse JSON or YAML object patch read from PATH, or '-' for stdin.",
    )


def build_model_update_request(args: Namespace) -> ModelUpdateRequest:
    """Convert parsed update arguments into the validated request object."""

    values: dict[str, Any] = {}
    for field, spec in MODEL_UPDATE_SCHEMA.items():
        if field == "backend_parameters" or spec.cli_json_kind is not None:
            continue
        argument = spec.cli_dest or field
        value = getattr(args, argument, UNSET)
        if value is not UNSET:
            values[field] = _coerce_update_scalar(field, value, spec)

    backend_parameters = _parse_backend_parameters(args)
    if backend_parameters is not UNSET:
        values["backend_parameters"] = backend_parameters

    for field, spec in MODEL_UPDATE_SCHEMA.items():
        if spec.cli_json_kind is None or field == "backend_parameters":
            continue
        argument = spec.cli_dest or f"{field}_json"
        raw = getattr(args, argument, UNSET)
        if raw is UNSET:
            continue
        parsed = _parse_json_value(raw, option=spec.cli_flag or argument)
        kind = spec.cli_json_kind
        if parsed is not None and (
            (kind == "object" and not isinstance(parsed, dict))
            or (kind == "list" and not isinstance(parsed, list))
        ):
            raise ValidationError(
                f"{spec.cli_flag} must contain a JSON {kind} or null.",
                details={"option": spec.cli_flag or argument},
            )
        values[field] = parsed

    return ModelUpdateRequest(values, patch=_parse_update_patch(args))


def _parse_backend_parameters(args: Namespace) -> list[str] | None | object:
    raw_json = getattr(args, "backend_parameters_json", None)
    repeated = getattr(args, "backend_parameters", None)
    if raw_json is not None and raw_json is not UNSET:
        value = _parse_json_value(raw_json, option="--backend-parameters-json")
        if value is None:
            return None
        if not isinstance(value, list) or any(
            not isinstance(item, str) for item in value
        ):
            raise ValidationError(
                "--backend-parameters-json must contain a JSON string array.",
                details={"option": "--backend-parameters-json"},
            )
        return value
    if repeated is not None and repeated is not UNSET:
        return list(repeated)
    return UNSET


def _parse_json_value(value: str | bytes, *, option: str) -> Any:
    return parse_json_argument(value, option=option)


def _parse_nullable_string(value: str) -> str | None:
    return None if value == "null" else value


def _parse_nullable_bool(value: str) -> bool | None:
    if value == "null":
        return None
    if value == "true":
        return True
    if value == "false":
        return False
    raise ValueError("expected true, false, or null")


def _parse_nullable_int(value: str) -> int | None:
    return None if value == "null" else int(value)


def _add_update_scalar_option(
    parser: ArgumentParser | _ArgumentGroup, field: str, spec: Any
) -> None:
    if spec.cli_flag is None:
        return
    kwargs: dict[str, Any] = {
        "dest": spec.cli_dest or field,
        "default": UNSET,
    }
    if spec.kind == "bool":
        kwargs["metavar"] = "true|false|null" if spec.nullable else "true|false"
    elif spec.kind == "int":
        kwargs["metavar"] = "INTEGER|null" if spec.nullable else "INTEGER"
    elif spec.kind == "string":
        kwargs["metavar"] = "VALUE|null" if spec.nullable else "VALUE"
    flags = [spec.cli_flag]
    if field == "distributed_inference_across_workers":
        flags.append("--distributed-inference-across-workers")
        kwargs["help"] = (
            "Distribute inference across Workers: true, false, or null to clear. New deployments also accept auto."
        )
    elif field == "placement_strategy":
        kwargs["help"] = (
            "Placement strategy: binpack or spread. Omission preserves the existing value."
        )
    parser.add_argument(*flags, **kwargs)


def _parse_update_patch(args: Namespace) -> dict[str, Any]:
    raw_json = getattr(args, "patch_json", UNSET)
    raw_file = getattr(args, "patch_file", UNSET)
    if raw_json is UNSET and raw_file is UNSET:
        return {}
    if raw_json is not UNSET:
        option = "--patch-json"
        if (
            len(raw_json.encode("utf-8") if isinstance(raw_json, str) else raw_json)
            > MAX_RECORD_BYTES
        ):
            raise ValidationError(
                "Model update patch exceeds the input size limit.",
                details={"option": option},
            )
        parsed = _parse_json_value(raw_json, option=option)
        if not isinstance(parsed, dict):
            raise ValidationError(
                f"{option} must contain a JSON object.",
                details={"option": option},
            )
        return parsed
    option = "--patch-file"
    try:
        return load_structured_file_or_stdin(
            raw_file,
            allow_stdin=True,
            require_private=False,
            max_bytes=MAX_RECORD_BYTES,
            error_message="Unable to read model update patch file.",
            invalid_reason="patch_input_invalid",
            type_error_message=f"{option} must contain a JSON or YAML mapping object.",
        )
    except ValidationError as exc:
        exc.details.setdefault("option", option)
        raise


def _coerce_update_scalar(field: str, value: Any, spec: Any) -> Any:
    option = spec.cli_flag or f"--{field.replace('_', '-')}"
    if spec.kind == "string":
        return _parse_nullable_string(value) if isinstance(value, str) else value
    if spec.kind == "bool":
        try:
            return _parse_nullable_bool(value)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"{option} must be true, false, or null.",
                details={"option": option},
            ) from exc
    if spec.kind == "int":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        try:
            return _parse_nullable_int(value)
        except (TypeError, ValueError) as exc:
            expected = "an integer or null" if spec.nullable else "an integer"
            raise ValidationError(
                f"{option} must contain {expected}.",
                details={"option": option},
            ) from exc
    return value
