"""Characterize template selection through the public output entry points."""

from __future__ import annotations

import json
from io import StringIO

import pytest

from gpustack_ctl.output import emit, print_pretty

SUCCESS_OUTPUTS = [
    (
        "models rollout plan|models rollout apply|models rollout status",
        "Instance rollout\nReviewed replacement:\n- purpose: update\n"
        "Service interruption is possible; single replicas and all recovery rollouts require --allow-downtime.\n"
        "On uncertainty, inspect or resume the SAME rollout file. New instances are never deletion targets.\n"
        "A completed replacement still requires models runtime verify or models restore-verify.\n",
    ),
    ("models snapshot create|models snapshot show", "Snapshot\n"),
    ("configure|config get|config use", "Configuration\n"),
    ("config clear-key", "Local profile key cleared.\n"),
    ("config delete", "Local profile deleted.\n"),
    (
        "config list",
        "NAME  DEFAULT  URL  API_KEY  ORGANIZATION_ID\nNo configured profiles.\n",
    ),
    (
        "api-keys create",
        "API key created.\nStore this secret securely; it cannot be retrieved later.\n",
    ),
    ("deploy apply", "Plan applied.\n"),
    ("deploy plan", "Model change plan generated.\n"),
    (
        "models restore-plan",
        "Restoration plan generated; no remote write.\n",
    ),
    ("models restore-verify", "Restoration verification passed.\n"),
    ("models runtime observe", "Runtime configuration observed.\n"),
    ("models runtime verify", "Runtime verification passed.\n"),
    (
        "access show|access create",
        "Access info generated.\n\nAccess:\n- api_key: not included\n",
    ),
    (
        "models list",
        "Deployed models listed.\nNo deployed models matched the requested filters.\n"
        "ID  NAME  CLUSTER_ID  STATE  READY  BACKEND\n",
    ),
    (
        "routes policy get|routes policy set",
        "Route policy\nroute_id: unknown\naccess_policy: unknown\nprincipals: unknown\n",
    ),
    ("routes get", "Route retrieved.\n"),
    ("routes create", "Route created.\n"),
    (
        "routes list",
        "ID  NAME  EFFECTIVE_NAME  TARGETS  READY\nNo routes matched the requested filters.\n",
    ),
    (
        "workers list|clusters list|gpu-devices list|api-keys list|backends list|route-targets list",
        "Items listed.\nNo items matched the requested filters.\n",
    ),
    (
        "workers get|clusters get|gpu-devices get|route-targets get|api-keys get|backends get",
        "Resource retrieved.\n",
    ),
    ("models status", "Model status fetched.\n\nModel:\n- replicas: None/None ready\n"),
    ("models wait", "Model readiness observed.\nModel:\n- ready_replicas: None/None\n"),
    ("models inspect", "Model reference inspected.\n\n"),
    (
        "models files",
        "GPUStack model files listed.\nNo model files matched the requested filters.\n",
    ),
    (
        "models logs",
        "Model logs fetched.\n\nSelection:\n- instance: None (id=null)\nLogs:\n(empty)\n",
    ),
    ("deploy", "Deployment is ready.\n"),
    ("unknown command", "Command completed.\n"),
]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (command, expected)
        for commands, expected in SUCCESS_OUTPUTS
        for command in commands.split("|")
    ],
)
@pytest.mark.parametrize("ok", [True, False])
def test_command_templates_and_failure_fallback(command, expected, ok):
    stream = StringIO()
    emit(
        {
            "ok": ok,
            "meta": {"command": f"gpustackctl {command}"},
            "errors": [{"code": "unknown_write", "message": "Write outcome unknown."}],
        },
        pretty=True,
        stream=stream,
    )
    assert stream.getvalue() == (expected if ok else "error: Write outcome unknown.\n")


@pytest.mark.parametrize("ok", [True, False])
@pytest.mark.parametrize(
    ("command", "data", "expected"),
    [
        (
            "deploy evaluate",
            {"result_version": "trials-v2", "counts": {"completed": 0}},
            "Model evaluation\n"
            "Server assessment — not a deployment approval or resource reservation.\n",
        ),
        *[
            (
                command,
                {
                    "result_version": version,
                    "counts": {"completed": 0},
                    "remote_consumption_unknown": True,
                },
                "Repeated benchmark trials\nTrial evidence:\n- remote_consumption_unknown: true\n",
            )
            for command in (
                "models benchmark",
                "models rollout status",
                "models snapshot show",
                "unknown command",
            )
            for version in ("trials-v1", "trials-v2")
        ],
        (
            "models benchmark",
            {"counts": {"completed": 0}, "remote_consumption_unknown": True},
            "Benchmark report\nRun result:\n- completed: 0\n- remote_consumption_unknown: true\n",
        ),
    ],
)
def test_result_templates_precede_success_and_error_fallbacks(
    command, data, expected, ok
):
    stream = StringIO()
    emit(
        {
            "ok": ok,
            "data": data,
            "meta": {"command": f"gpustackctl {command}"},
            "errors": [{"code": "unknown", "message": "Unconfirmed."}],
            "warnings": [{"code": "partial", "message": "Partial evidence."}],
        },
        pretty=True,
        stream=stream,
    )
    assert stream.getvalue() == (
        expected
        + "Errors:\n- [unknown] Unconfirmed.\nWarnings:\n- [partial] Partial evidence.\n"
    )


@pytest.mark.parametrize("counts", [None, {}, []])
@pytest.mark.parametrize("ok", [True, False])
def test_benchmark_without_counts_uses_generic_template(counts, ok):
    stream = StringIO()
    emit(
        {
            "ok": ok,
            "data": {"counts": counts},
            "meta": {"command": "gpustackctl models benchmark"},
        },
        pretty=True,
        stream=stream,
    )
    assert stream.getvalue() == (
        "Command completed.\n" if ok else "error: Unknown error\n"
    )


@pytest.mark.parametrize("ok", [True, False, None, 0])
@pytest.mark.parametrize("pretty", [True, False])
@pytest.mark.parametrize("explicit_stream", [True, False])
def test_emit_preserves_json_and_stream_selection(ok, pretty, explicit_stream, capsys):
    payload = {"ok": ok, "summary": "中文", "data": {"value": "\x1b[31m"}}
    stream = StringIO() if explicit_stream else None
    emit(payload, pretty=pretty, stream=stream)
    captured = capsys.readouterr()
    if pretty:
        expected = "中文\n" if ok else "error: Unknown error\n"
    else:
        expected = (
            json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
        )
        assert json.loads(expected) == payload
    if explicit_stream:
        assert stream.getvalue() == expected
        assert captured.out == captured.err == ""
    elif pretty and ok is False:
        assert captured.err == expected
        assert captured.out == ""
    else:
        assert captured.out == expected
        assert captured.err == ""


def test_print_pretty_direct_call_keeps_stdout_on_failure(capsys):
    print_pretty({"ok": False})
    captured = capsys.readouterr()
    assert captured.out == "error: Unknown error\n"
    assert captured.err == ""


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            "/usr/local/bin/gpustackctl models wait",
            "Model readiness observed.\nModel:\n- ready_replicas: None/None\n",
        ),
        (
            "  gpustackctl   models\twait  ",
            "Model readiness observed.\nModel:\n- ready_replicas: None/None\n",
        ),
        ("models wait", "Command completed.\n"),
        ("gpustackctl", "Command completed.\n"),
        (None, "Command completed.\n"),
    ],
)
def test_command_prefix_and_whitespace_rules(command, expected):
    stream = StringIO()
    emit({"ok": True, "meta": {"command": command}}, pretty=True, stream=stream)
    assert stream.getvalue() == expected


@pytest.mark.parametrize("summary", [None, "Reviewed."])
def test_restore_plan_keeps_file_nested_plan_and_warnings(summary):
    stream = StringIO()
    emit(
        {
            "ok": True,
            "summary": summary,
            "meta": {"command": "gpustackctl models restore-plan"},
            "data": {"plan_file": "restore.json", "plan": {"plan_id": "plan-1"}},
            "warnings": [{"code": "limited", "message": "Observation only."}],
        },
        pretty=True,
        stream=stream,
    )
    assert stream.getvalue() == (
        (summary or "Restoration plan generated; no remote write.")
        + "\nPlan file:\n- path: restore.json\n"
        + "Reviewed change:\n- plan_id: plan-1\nWarnings:\n- [limited] Observation only.\n"
    )


def test_route_policy_preserves_principals_and_warnings():
    stream = StringIO()
    emit(
        {
            "ok": True,
            "meta": {"command": "gpustackctl routes policy set"},
            "data": {
                "resource": {
                    "id": 7,
                    "access_policy": "authed",
                    "principals": ["team-a"],
                }
            },
            "warnings": [{"message": "Review access."}],
        },
        pretty=True,
        stream=stream,
    )
    assert stream.getvalue() == (
        'Route policy\nroute_id: 7\naccess_policy: authed\nprincipals: ["team-a"]\n'
        "Warnings:\n- Review access.\n"
    )


def test_resource_template_keeps_field_order_and_strips_terminal_sequences():
    stream = StringIO()
    emit(
        {
            "ok": True,
            "meta": {"command": "gpustackctl workers get"},
            "data": {"resource": {"name": "worker\x1b[31m", "id": 7, "empty": None}},
        },
        pretty=True,
        stream=stream,
    )
    assert (
        stream.getvalue() == "Resource retrieved.\nResource:\n- name: worker\n- id: 7\n"
    )


@pytest.mark.parametrize("data", [None, [], 1])
def test_evaluation_selection_precedes_accessing_invalid_data(data):
    stream = StringIO()
    emit(
        {"ok": False, "meta": {"command": "gpustackctl deploy evaluate"}, "data": data},
        pretty=True,
        stream=stream,
    )
    assert stream.getvalue() == (
        "Model evaluation\nServer assessment — not a deployment approval or resource reservation.\n"
    )


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({"meta": None}, AttributeError),
        ({"meta": []}, AttributeError),
        ({"data": None}, AttributeError),
        ({"data": []}, AttributeError),
        ({"data": {"result_version": []}}, TypeError),
    ],
)
def test_invalid_envelope_still_fails_before_writing(payload, error):
    stream = StringIO()
    with pytest.raises(error):
        emit(payload, pretty=True, stream=stream)
    assert stream.getvalue() == ""
