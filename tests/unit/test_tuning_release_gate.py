"""Execute the release script against stub executables, never a live server."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def native_case(tmp_path_factory):
    """Create authentic plan/receipt evidence once through public local CLI calls."""
    from gpustack_ctl.deploy.planner.contracts import extract_plan_document
    from tests.unit.test_deployment_acceptance_cli import exercise

    directory = tmp_path_factory.mktemp("release-native-case")
    _, report = exercise(directory)
    assert report["passed"], report
    return {
        "report": report,
        "plan": extract_plan_document(
            json.loads((directory / "source-plan.json").read_text())
        ),
        "receipt": json.loads(
            (directory / "acceptance.json.apply-result.json").read_text()
        ),
    }


@pytest.fixture
def gate(tmp_path, native_case):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(
        ROOT / "scripts/run_tuning_release_gate.sh",
        scripts / "run_tuning_release_gate.sh",
    )
    support = tmp_path / "tests/live"
    support.mkdir(parents=True)
    (support.parent / "__init__.py").touch()
    (support / "__init__.py").touch()
    shutil.copyfile(
        ROOT / "tests/live/deployment_acceptance.py",
        support / "deployment_acceptance.py",
    )
    (scripts / "run_live_smoke.sh").write_text("""#!/bin/sh
printf "live:%s\\n" "$*" >> "$CALLS"
if [ "${NO_ACCEPTANCE_EVIDENCE:-0}" = 1 ]; then exit 0; fi
.venv/bin/python - <<'PY'
import json, os
from pathlib import Path

build = json.loads(os.environ['GPUSTACK_ACCEPTANCE_BUILD'])
case = json.loads(Path('native-case.json').read_text())
report, plan, receipt = case['report'], case['plan'], case['receipt']
report.update(run_id=os.environ['GPUSTACK_ACCEPTANCE_RUN_ID'], build_before=build, build_after=dict(build))
fault=os.environ.get('EVIDENCE_FAULT')
if fault=='stage': report['stages']['smoke']['status']='not_run'
if fault=='build': report['build_after']['source_digest']='b'*64
if fault=='target': report['target_after']['target_id']=99
if fault=='run': report['run_id']='old-case'
if fault=='cleanup': report['residual_resources']=[{'id':1}]
if fault=='configuration_missing': report['stages']['apply'].pop('verification')
if fault=='configuration_unknown': report['stages']['apply']['verification']['configuration']='unknown'
if fault=='configuration_mismatched': report['stages']['apply']['verification']['configuration']='mismatched'
if fault=='configuration_contradiction': report['stages']['apply']['verification']['mismatched_fields']=['backend']
if fault=='configuration_no_fields': report['stages']['apply']['verification']['checked_fields']=[]
if fault=='configuration_no_observation': report['stages']['apply']['verification']['observed_at']=None
if fault=='configuration_wrong_source': report['stages']['apply']['verification']['source']='plan'
if fault=='boolean_evidence_version': report['evidence_version']=True
if fault=='boolean_request_count': report['smoke']['request_count']=True
if fault=='boolean_content_length': report['smoke']['response_content_length']=True
if fault=='noninteger_http_status': report['smoke']['http_status']=200.0
if fault=='receipt_failed': receipt['ok']=False
if fault=='receipt_plan_changed': receipt['data']['plan_hash']='b'*64
if fault=='receipt_target_changed': receipt['data']['model']['id']=999
if fault=='receipt_configuration_changed': receipt['data']['verification']['configuration']='unknown'
if fault=='recheck_spec_changed': receipt['data']['server_evaluation']['request']['model_specs'][0]['replicas']=9
if fault=='recheck_boolean_cluster': receipt['data']['server_evaluation']['request']['cluster_id']=True
if fault=='recheck_unknown': receipt['data']['server_evaluation']['remote_execution_unknown']=True
if fault=='recheck_count_unknown': receipt['data']['evaluation_requests']=None
if fault=='plan_content_changed': plan['reviewed_spec']['replicas']=9
if fault=='checked_fields_incomplete':
    receipt['data']['verification']['checked_fields']=['id']
    report['stages']['apply']['verification']['checked_fields']=['id']
base = os.environ['GPUSTACK_ACCEPTANCE_EVIDENCE_FILE']
for suffix, value in (('.plan.json', plan), ('.apply-result.json', receipt)):
    if fault=='missing_receipt' and suffix=='.apply-result.json': continue
    with open(base+suffix, 'x') as stream: json.dump(value, stream)
    if fault=='public_receipt' and suffix=='.apply-result.json': os.chmod(base+suffix, 0o644)
Path(os.environ['GPUSTACK_ACCEPTANCE_EVIDENCE_FILE']).write_text(json.dumps(report))
PY
""")
    (tmp_path / "src").mkdir()
    package = tmp_path / "gpustack_ctl"
    shutil.copytree(ROOT / "src/gpustack_ctl", package)
    (tmp_path / "native-case.json").write_text(json.dumps(native_case))
    binary = tmp_path / ".venv/bin"
    binary.mkdir(parents=True)
    executables = {
        "python": f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n',
        "pytest": '#!/bin/sh\nprintf "pytest:%s\\n" "$*" >> "$CALLS"\nexit "${TEST_EXIT:-0}"\n',
        "ruff": '#!/bin/sh\nprintf "ruff:%s\\n" "$*" >> "$CALLS"\ncase "$1" in format) exit "${FORMAT_EXIT:-0}";; esac\nexit 0\n',
        "git": '#!/bin/sh\nprintf "git:%s\\n" "$*" >> "$CALLS"\nexit 0\n',
    }
    for name, text in executables.items():
        path = binary / name
        path.write_text(text)
        path.chmod(0o700)
    calls = tmp_path / "calls.txt"
    evidence = tmp_path / "evidence.json"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GPUSTACK_", "RUN_GPUSTACK_"))
    }
    env.update(
        PATH=str(binary) + os.pathsep + env.get("PATH", ""),
        CALLS=str(calls),
        GPUSTACK_RELEASE_EVIDENCE_FILE=str(evidence),
        GPUSTACK_URL=native_case["plan"]["environment"]["url"],
        GPUSTACK_API_KEY="fake-test-only",
        RUN_GPUSTACK_LIVE="1",
        GPUSTACK_LIVE_RUN_DEPLOY_APPLY="1",
    )

    def run(*args, **overrides):
        result = subprocess.run(
            ["sh", "scripts/run_tuning_release_gate.sh", *args],
            cwd=tmp_path,
            env={**env, **overrides},
            capture_output=True,
            text=True,
            timeout=20,
        )
        report = json.loads(evidence.read_text()) if evidence.exists() else None
        trace = calls.read_text().splitlines() if calls.exists() else []
        if report is None and result.returncode != 2:
            pytest.fail(f"Release driver did not produce evidence: {result.stderr}")
        return result.returncode, report, trace

    return run, evidence


def test_credentials_alone_never_authorize_live_writes(gate):
    run, evidence = gate
    code, report, calls = run()
    assert code == 2 and report["results"]["live_mvp_gate"] == "unverified"
    assert not any(call.startswith("live:") for call in calls)
    assert any("pytest:tests/unit" in call for call in calls)
    assert evidence.stat().st_mode & 0o077 == 0


def test_explicit_live_flag_requires_successful_local_gates(gate):
    run, _ = gate
    code, report, calls = run("--live", TEST_EXIT="1")
    assert code == 1 and report["results"]["unit_and_contract_tests"] == "failed"
    assert report["results"]["live_mvp_gate"] == "unverified"
    assert not any(call.startswith("live:") for call in calls)


def test_explicit_live_flag_runs_one_live_helper_after_local_gates(gate):
    run, _ = gate
    code, report, calls = run("--live")
    assert code == 0 and report["results"]["live_mvp_gate"] == "passed"
    assert [call for call in calls if call.startswith("live:")] == [
        "live:--strict --local-path-apply"
    ]
    assert report["release_authorization"] is False


def test_live_exit_zero_without_same_deployment_evidence_cannot_pass(gate):
    run, _ = gate
    code, report, _ = run("--live", NO_ACCEPTANCE_EVIDENCE="1")
    assert code == 1
    assert report["results"]["live_mvp_gate"] == "failed"


@pytest.mark.parametrize("fault", ["stage", "build", "target", "run", "cleanup"])
def test_incomplete_or_unrelated_live_evidence_cannot_pass(gate, fault):
    run, _ = gate
    code, report, _ = run("--live", EVIDENCE_FAULT=fault)
    assert code == 1
    assert report["results"]["live_mvp_gate"] == "failed"
    assert report["acceptance_problems"]


@pytest.mark.parametrize(
    "fault",
    [
        "configuration_missing",
        "configuration_unknown",
        "configuration_mismatched",
        "configuration_contradiction",
        "configuration_no_fields",
        "configuration_no_observation",
        "configuration_wrong_source",
    ],
)
def test_release_requires_observed_configuration_not_just_passed_stages(gate, fault):
    run, _ = gate
    code, report, _ = run("--live", EVIDENCE_FAULT=fault)
    assert code == 1
    assert report["results"]["live_mvp_gate"] == "failed"
    assert "configuration_not_verified" in report["acceptance_problems"]


@pytest.mark.parametrize(
    "fault",
    [
        "missing_receipt",
        "public_receipt",
        "receipt_failed",
        "receipt_plan_changed",
        "receipt_target_changed",
        "receipt_configuration_changed",
        "recheck_spec_changed",
        "plan_content_changed",
        "checked_fields_incomplete",
        "recheck_boolean_cluster",
        "recheck_unknown",
        "recheck_count_unknown",
    ],
)
def test_release_rechecks_native_plan_and_receipt(gate, fault):
    run, _ = gate
    code, report, _ = run("--live", EVIDENCE_FAULT=fault)
    assert code == 1
    assert report["results"]["live_mvp_gate"] == "failed"
    assert report["acceptance_problems"]


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("boolean_evidence_version", "evidence_contract_invalid"),
        ("boolean_request_count", "generation_not_verified"),
        ("boolean_content_length", "generation_not_verified"),
        ("noninteger_http_status", "generation_not_verified"),
    ],
)
def test_release_rejects_noninteger_evidence_facts(gate, fault, reason):
    run, _ = gate
    code, report, _ = run("--live", EVIDENCE_FAULT=fault)
    assert code == 1
    assert report["results"]["live_mvp_gate"] == "failed"
    assert reason in report["acceptance_problems"]


def test_format_failure_blocks_live_execution(gate):
    run, _ = gate
    code, report, calls = run("--live", FORMAT_EXIT="1")
    assert code == 1 and report["results"]["ruff_format"] == "failed"
    assert not any(call.startswith("live:") for call in calls)
    assert any("diff HEAD --check" in call for call in calls)


def test_unknown_flag_fails_before_any_checks(gate):
    run, _ = gate
    code, report, calls = run("--live-typo")
    assert code == 2 and report is None and not calls


def test_existing_native_plan_blocks_gate_before_any_checks(gate):
    run, evidence = gate
    plan = Path(str(evidence) + ".stages.json.plan.json")
    plan.write_text('{"original":true}')
    before = plan.read_bytes()
    code, report, calls = run("--live")
    assert code == 2 and report is None and not calls
    assert plan.read_bytes() == before


def test_evidence_file_cannot_be_overwritten(gate):
    run, evidence = gate
    evidence.write_text('{"original":true}')
    before = evidence.read_bytes()
    code, _, calls = run("--live")
    assert code == 2 and evidence.read_bytes() == before
    assert not calls
