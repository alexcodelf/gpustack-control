#!/usr/bin/env sh
set -eu
umask 077

live_requested=false
case "$#:$*" in
  0:) ;;
  1:--live) live_requested=true ;;
  1:--help|1:-h)
    printf '%s\n' 'Usage: sh scripts/run_tuning_release_gate.sh [--live]' 'Default: local checks only; live evidence stays unverified (exit 2).' '--live explicitly enables destructive local_path acceptance after local checks pass.'
    exit 0
    ;;
  *) printf '%s\n' 'Usage: sh scripts/run_tuning_release_gate.sh [--live]' >&2; exit 2 ;;
esac

# Task 12 release evidence runner. It never commits, pushes, grants release
# authorization, or deletes resources outside the existing live-smoke helper.

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo_root"
evidence_file=${GPUSTACK_RELEASE_EVIDENCE_FILE:-".scratch/gpustack-cli-skill-tuning/evidence/live-release-gate-$(date -u +%Y%m%dT%H%M%SZ).json"}
if [ -e "$evidence_file" ] || [ -L "$evidence_file" ]; then
  printf '%s\n' 'Evidence file exists; choose a new GPUSTACK_RELEASE_EVIDENCE_FILE.' >&2
  exit 2
fi
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT
export PYTHONDONTWRITEBYTECODE=1
# Stage facts and the apply receipt must survive the temporary log cleanup.
mkdir -p "$(dirname -- "$evidence_file")"
export GPUSTACK_ACCEPTANCE_EVIDENCE_FILE="${evidence_file}.stages.json"
if [ -e "$GPUSTACK_ACCEPTANCE_EVIDENCE_FILE" ] || [ -L "$GPUSTACK_ACCEPTANCE_EVIDENCE_FILE" ] || [ -e "${GPUSTACK_ACCEPTANCE_EVIDENCE_FILE}.apply-result.json" ] || [ -L "${GPUSTACK_ACCEPTANCE_EVIDENCE_FILE}.apply-result.json" ] || [ -e "${GPUSTACK_ACCEPTANCE_EVIDENCE_FILE}.plan.json" ] || [ -L "${GPUSTACK_ACCEPTANCE_EVIDENCE_FILE}.plan.json" ]; then
  printf '%s\n' 'Stage evidence exists; choose a new GPUSTACK_RELEASE_EVIDENCE_FILE.' >&2
  exit 2
fi
GPUSTACK_ACCEPTANCE_RUN_ID=$(.venv/bin/python -c 'from uuid import uuid4; print(uuid4().hex)')
GPUSTACK_ACCEPTANCE_BUILD=$(.venv/bin/python -c 'import json; from tests.live.deployment_acceptance import current_build; print(json.dumps(current_build()))')
export GPUSTACK_ACCEPTANCE_RUN_ID GPUSTACK_ACCEPTANCE_BUILD

local_tests=failed
ruff_status=failed
ruff_format_status=failed
compile_status=failed
shell_status=failed
diff_status=failed
skills_status=skipped
live_status=unverified

# Local tests must not inherit the server credentials or live-run configuration.
if .venv/bin/python - >"$tmp_dir/pytest.txt" 2>&1 <<'PY'
import os
import subprocess

local_env = {key: value for key, value in os.environ.items()
             if not key.startswith(("GPUSTACK_", "RUN_GPUSTACK_"))}
raise SystemExit(subprocess.call([".venv/bin/pytest", "tests/unit", "-q", "-m", ""], env=local_env))
PY
then
  local_tests=passed
fi
if .venv/bin/ruff check src tests scripts >"$tmp_dir/ruff.txt" 2>&1; then
  ruff_status=passed
fi
if .venv/bin/ruff format --check src tests scripts >"$tmp_dir/ruff-format.txt" 2>&1; then
  ruff_format_status=passed
fi
if .venv/bin/python -m compileall -q src >"$tmp_dir/compile.txt" 2>&1; then
  compile_status=passed
fi
if sh -n scripts/run_live_smoke.sh scripts/run_tuning_release_gate.sh >"$tmp_dir/shell.txt" 2>&1; then
  shell_status=passed
fi
if git -c core.fsmonitor=false diff HEAD --check >"$tmp_dir/diff.txt" 2>&1; then
  diff_status=passed
fi
: >"$tmp_dir/skills.txt"
if [ -f scripts/verify_skills.py ] && [ -d skills/gpustack-model-ops ]; then
  if .venv/bin/python scripts/verify_skills.py >"$tmp_dir/skills.txt" 2>&1; then
    skills_status=passed
  else
    skills_status=failed
  fi
fi

local_status=failed
if [ "$local_tests" = passed ] && [ "$ruff_status" = passed ] && [ "$ruff_format_status" = passed ] && [ "$compile_status" = passed ] && [ "$shell_status" = passed ] && [ "$diff_status" = passed ] && [ "$skills_status" != failed ]; then
  local_status=passed
fi

if [ "$live_requested" = true ] && [ "$local_status" = passed ] && [ -n "${GPUSTACK_URL:-}" ] && [ -n "${GPUSTACK_API_KEY:-}" ]; then
  if sh scripts/run_live_smoke.sh --strict --local-path-apply >"$tmp_dir/live.txt" 2>&1; then
    live_status=passed
  else
    live_status=failed
  fi
else
  cat >"$tmp_dir/live.txt" <<'EOF'
Live GPUStack gate not executed: explicit --live, successful local checks, GPUSTACK_URL and GPUSTACK_API_KEY are required.
EOF
fi

mkdir -p "$(dirname -- "$evidence_file")"
EVIDENCE_FILE="$evidence_file" LOCAL_TESTS="$local_tests" RUFF_STATUS="$ruff_status" RUFF_FORMAT_STATUS="$ruff_format_status" COMPILE_STATUS="$compile_status" SHELL_STATUS="$shell_status" DIFF_STATUS="$diff_status" SKILLS_STATUS="$skills_status" LIVE_STATUS="$live_status" LIVE_REQUESTED="$live_requested" \
PYTEST_LOG="$tmp_dir/pytest.txt" RUFF_LOG="$tmp_dir/ruff.txt" RUFF_FORMAT_LOG="$tmp_dir/ruff-format.txt" COMPILE_LOG="$tmp_dir/compile.txt" SHELL_LOG="$tmp_dir/shell.txt" DIFF_LOG="$tmp_dir/diff.txt" SKILLS_LOG="$tmp_dir/skills.txt" LIVE_LOG="$tmp_dir/live.txt" \
.venv/bin/python - <<'PY'
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from gpustack_ctl.core.errors import CLIError
from gpustack_ctl.runtime.operation_records import load_verification_record
from tests.live.deployment_acceptance import evidence_problems, load_acceptance_records

def read(name: str) -> str:
    text = Path(os.environ[name]).read_text(encoding="utf-8", errors="replace")[-12000:]
    for key, value in os.environ.items():
        if value and any(word in key.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            text = text.replace(value, "[REDACTED]")
    return text

url = urlsplit(os.environ.get("GPUSTACK_URL", ""))
path = url.path.rstrip("/")
if path.endswith(("/v1", "/v2")):
    path = path[:-3]
server_url = urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], path, "", ""))

environment = {"server_url": server_url, "organization_id": os.environ.get("GPUSTACK_ORGANIZATION_ID")}
expected_build = json.loads(os.environ["GPUSTACK_ACCEPTANCE_BUILD"])
acceptance = None
acceptance_problems = []
if os.environ["LIVE_STATUS"] != "unverified":
    try:
        path = Path(os.environ["GPUSTACK_ACCEPTANCE_EVIDENCE_FILE"])
        acceptance = load_verification_record(str(path), require_private=True)
        plan, receipt = load_acceptance_records(path)
        acceptance_problems = evidence_problems(acceptance, build=expected_build, run_id=os.environ["GPUSTACK_ACCEPTANCE_RUN_ID"], environment=environment, plan=plan, receipt=receipt)
    except (CLIError, OSError, ValueError, RecursionError):
        acceptance_problems = ["same_deployment_evidence_missing_or_invalid"]
    if acceptance_problems:
        os.environ["LIVE_STATUS"] = "failed"

payload = {
    "evidence_version": 2,
    "recorded_at": datetime.now(UTC).isoformat(),
    "scope": "task-18-mvp-local-path-same-deployment-generation-cleanup",
    "build": expected_build,
    "deployment_acceptance": acceptance,
    "acceptance_problems": acceptance_problems,
    "environment": {
        "server_url": server_url,
        "organization_id": os.environ.get("GPUSTACK_ORGANIZATION_ID"),
    },
    "results": {
        "unit_and_contract_tests": os.environ["LOCAL_TESTS"],
        "ruff": os.environ["RUFF_STATUS"],
        "ruff_format": os.environ["RUFF_FORMAT_STATUS"],
        "compileall": os.environ["COMPILE_STATUS"],
        "shell_syntax": os.environ["SHELL_STATUS"],
        "diff_check": os.environ["DIFF_STATUS"],
        "live_mvp_gate": os.environ["LIVE_STATUS"],
        "post_mvp_tuning_gate": "unverified",
    },
    "logs": {
        "pytest": read("PYTEST_LOG"),
        "ruff": read("RUFF_LOG"),
        "ruff_format": read("RUFF_FORMAT_LOG"),
        "compileall": read("COMPILE_LOG"),
        "shell_syntax": read("SHELL_LOG"),
        "diff": read("DIFF_LOG"),
        "live": read("LIVE_LOG"),
    },
    "live_requested": os.environ["LIVE_REQUESTED"] == "true",
    "release_authorization": False,
    "residual_resources": acceptance.get("residual_resources", "unknown") if isinstance(acceptance, dict) else "unverified",
}
if os.environ["SKILLS_STATUS"] != "skipped":
    payload["results"]["skills_verification"] = os.environ["SKILLS_STATUS"]
    payload["logs"]["skills_verification"] = read("SKILLS_LOG")
descriptor = os.open(os.environ["EVIDENCE_FILE"], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
    json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    stream.write("\n")
print(os.environ["EVIDENCE_FILE"])
checks = [value for key, value in payload["results"].items() if key not in {"live_mvp_gate", "post_mvp_tuning_gate"}]
raise SystemExit(1 if any(value != "passed" for value in checks) or os.environ["LIVE_STATUS"] == "failed" else 2 if os.environ["LIVE_STATUS"] == "unverified" else 0)
PY
