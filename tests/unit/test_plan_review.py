"""Review output shares the same Server evidence in human-facing entrypoints."""

from copy import deepcopy
from io import StringIO

import pytest

from gpustack_ctl.deploy.launch_output import write_launch_plan_review
from gpustack_ctl.output import print_pretty


def plan_document():
    return {
        "plan_kind": "deployment",
        "plan_version": 1,
        "status": "blocked",
        "plan_id": "example",
        "reviewed_spec": {"backend": "vLLM", "replicas": 1},
        "evaluation": {
            "request": {"cluster_id": 1, "model_specs": [{"backend": "vLLM"}]},
            "result": {
                "compatible": False,
                "scheduling_messages": ["Server needs capacity"],
            },
        },
        "blockers": [
            {
                "code": "server_evaluation_incompatible",
                "message": "Server needs capacity",
            }
        ],
        "default_changes": [],
    }


@pytest.mark.parametrize("status", ["blocked", "ready"])
def test_launch_and_pretty_share_plan_facts_but_use_their_own_confirmation(status):
    plan = plan_document()
    if status == "ready":
        plan["status"] = status
        plan["evaluation"]["result"].update(compatible=True, scheduling_messages=[])
        plan["blockers"] = []
    before = deepcopy(plan)
    launch, pretty = StringIO(), StringIO()
    write_launch_plan_review(plan, stream=launch)
    print_pretty(
        {"ok": True, "meta": {"command": "gpustackctl deploy plan"}, "data": plan},
        stream=pretty,
    )
    launch_lines = launch.getvalue().splitlines()
    pretty_lines = pretty.getvalue().splitlines()
    assert launch_lines[:-1] == pretty_lines[:-1]
    assert launch_lines[-1] == (
        "Choose action 1 to confirm an available plan. "
        "Apply rechecks this specification. Unknown creation is not replayed."
    )
    assert pretty_lines[-1] == (
        "Apply requires --confirm. "
        "Apply rechecks this specification. Unknown creation is not replayed."
    )
    assert plan == before
    assert ("Server needs capacity" in launch.getvalue()) == (status == "blocked")
    assert ("Execution blockers" in launch.getvalue()) == (status == "blocked")
    assert "Plan risk" not in launch.getvalue()


def test_existing_model_change_pretty_retains_its_actual_difference():
    stream = StringIO()
    print_pretty(
        {
            "ok": True,
            "meta": {"command": "gpustackctl deploy plan"},
            "data": {
                "plan_kind": "model_change",
                "status": "ready",
                "changes": {"replicas": 2},
            },
        },
        stream=stream,
    )
    assert "Reviewed change" in stream.getvalue()
    assert '"replicas": 2' in stream.getvalue()
    assert "Server-assessed deployment" not in stream.getvalue()
