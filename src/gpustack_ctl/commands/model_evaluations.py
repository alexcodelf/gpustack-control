"""Explicit, bounded mapping of the GPUStack model evaluation endpoint."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..core.control_input import register_output_path_flag
from ._helpers import load_user_json_object

if TYPE_CHECKING:
    from ..core.context import CLIContext


def register(children: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    """Expose Server deployment assessment alongside deployment planning."""
    evaluate = children.add_parser(
        "evaluate",
        help="Assess deployment feasibility on Server without creating a deployment.",
        parents=list(parents),
    )
    evaluate.add_argument(
        "--body-file",
        "-f",
        required=True,
        help="JSON or YAML file with a positive cluster_id and 1-20 model_specs entries, or '-' for stdin.",
    )
    evaluate.add_argument("--timeout", type=float, default=60.0)
    register_output_path_flag(
        evaluate,
        primary="--result-file",
        aliases=("--output-file",),
        dest="result_file",
        help="Save a private result without overwriting; failures retain evidence.",
    )
    evaluate.set_defaults(handler=handle_evaluate, requires_settings=True)


def handle_evaluate(args: Namespace, context: CLIContext) -> dict:
    from ..models.model_evaluation import evaluate_model
    from ..output import render_success
    from ..runtime.operation_records import private_result_file, write_operation_result

    request = load_user_json_object(
        args.body_file,
        allow_stdin=True,
        require_private=False,
        max_bytes=1_000_000,
        error_message="Unable to read the evaluation request file.",
        invalid_reason="evaluation_spec_invalid",
        type_error_message="Evaluation request must be a JSON or YAML mapping object.",
    )
    with private_result_file(args.result_file) as stream:
        data = evaluate_model(
            context.client_builder(context.settings),
            request=request,
            server_url=context.settings.gpustack_url,
            timeout_seconds=args.timeout,
            allow_multiple_specs=True,
        )
        summary = (
            f"Server assessment across {data['spec_count']} model specs: {data['status']} "
            f"({data['compatible_count']} compatible, {data['incompatible_count']} incompatible, "
            f"{data['error_count']} failed); no deployment was created."
            if "spec_count" in data
            else f"Server assessment: {data['status']}; no deployment was created."
        )
        result = render_success(
            summary=summary,
            data=data,
        )
        write_operation_result(stream, result)
        return result
