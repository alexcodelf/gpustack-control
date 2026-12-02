"""Local gates do not inherit server credentials or live-test switches."""

from __future__ import annotations

import json
import sys

import pytest

from tests.unit import test_tuning_release_gate as support

pytestmark = pytest.mark.slow

gate = support.gate
native_case = support.native_case


def test_local_checks_are_isolated_while_live_keeps_explicit_settings(gate, tmp_path):
    executable = tmp_path / ".venv/bin/pytest"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "leaked = sorted(k for k in os.environ if k.startswith(('GPUSTACK_', 'RUN_GPUSTACK_')))\n"
        "Path('local-env-keys.json').write_text(json.dumps(leaked))\n"
        "with open(os.environ['CALLS'], 'a') as f: f.write('pytest:' + ' '.join(sys.argv[1:]) + '\\n')\n"
        "raise SystemExit(7 if leaked else 0)\n"
    )
    live = tmp_path / "scripts/run_live_smoke.sh"
    live.write_text(
        live.read_text().replace(
            "#!/bin/sh\n",
            '#!/bin/sh\n[ "$GPUSTACK_LIVE_ROUTE" = "selected-route" ] || exit 8\n',
            1,
        )
    )
    run, _ = gate
    code, report, calls = run("--live", GPUSTACK_LIVE_ROUTE="selected-route")
    assert code == 0, report
    assert json.loads((tmp_path / "local-env-keys.json").read_text()) == []
    assert report["results"]["unit_and_contract_tests"] == "passed"
    assert report["results"]["live_mvp_gate"] == "passed"
    assert any(line.startswith("live:") for line in calls)
