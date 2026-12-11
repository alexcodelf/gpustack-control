#!/usr/bin/env sh
set -eu
umask 077; live_requested=false
case "$#:$*" in 0:) ;; 1:--live) live_requested=true ;; 1:--help|1:-h) printf '%s\n' 'Usage: sh scripts/run_tuning_release_gate.sh [--live]' 'Default runs local checks only (exit 2); --live runs local_path acceptance.'; exit 0 ;; *) printf '%s\n' 'Usage: sh scripts/run_tuning_release_gate.sh [--live]' >&2; exit 2 ;; esac
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
VENV_BIN=${GPUSTACK_GATE_VENV_BIN:-.venv/bin}
evidence_file=${GPUSTACK_RELEASE_EVIDENCE_FILE:-".scratch/gpustack-cli-skill-tuning/evidence/live-release-gate-$(date -u +%Y%m%dT%H%M%SZ).json"}; export GPUSTACK_ACCEPTANCE_EVIDENCE_FILE="${evidence_file}.stages.json"
for p in "$evidence_file" "$GPUSTACK_ACCEPTANCE_EVIDENCE_FILE" "${GPUSTACK_ACCEPTANCE_EVIDENCE_FILE}.apply-result.json" "${GPUSTACK_ACCEPTANCE_EVIDENCE_FILE}.plan.json"; do if [ -e "$p" ] || [ -L "$p" ]; then printf '%s\n' 'Evidence or stage file exists; choose a new GPUSTACK_RELEASE_EVIDENCE_FILE.' >&2; exit 2; fi; done
tmp_dir=$(mktemp -d); trap 'rm -rf "$tmp_dir"' EXIT; export PYTHONDONTWRITEBYTECODE=1; mkdir -p "$(dirname -- "$evidence_file")"
export GPUSTACK_ACCEPTANCE_RUN_ID=$("$VENV_BIN/python" -c 'from uuid import uuid4; print(uuid4().hex)') GPUSTACK_ACCEPTANCE_BUILD=$("$VENV_BIN/python" -c 'import json; from tests.live.test_live_smoke import current_build; print(json.dumps(current_build()))')
run_chk() { out="$tmp_dir/$1.txt"; shift; if "$@" >"$out" 2>&1; then printf passed; else printf failed; fi; }
local_tests=$(run_chk pytest "$VENV_BIN/python" -c 'import os,subprocess,sys; raise SystemExit(subprocess.call([sys.argv[1],"tests/unit","-q","-m",""],env={k:v for k,v in os.environ.items() if not k.startswith(("GPUSTACK_","RUN_GPUSTACK_"))}))' "$VENV_BIN/pytest")
ruff_status=$(run_chk ruff "$VENV_BIN/ruff" check src tests scripts skills)
ruff_format_status=$(run_chk ruff-format "$VENV_BIN/ruff" format --check src tests scripts skills)
compile_status=$(run_chk compile "$VENV_BIN/python" -m compileall -q src skills)
shell_status=$(run_chk shell sh -c 'for f in scripts/run_live_smoke.sh scripts/run_tuning_release_gate.sh; do sh -n "$f" || exit 1; done')
diff_status=$(run_chk diff git -c core.fsmonitor=false diff HEAD --check)
skills_status=skipped
: >"$tmp_dir/skills.txt"
if [ -f scripts/verify_skills.py ] && [ -d skills/gpustack-model-ops ]; then skills_status=$(run_chk skills "$VENV_BIN/python" scripts/verify_skills.py); fi
live_status=unverified; [ "$live_requested" = true ] && [ "$local_tests:$ruff_status:$ruff_format_status:$compile_status:$shell_status:$diff_status" = "passed:passed:passed:passed:passed:passed" ] && [ "$skills_status" != failed ] && [ -n "${GPUSTACK_URL:-}" ] && [ -n "${GPUSTACK_API_KEY:-}" ] && live_status=$(run_chk live sh scripts/run_live_smoke.sh --strict --local-path-apply) || printf '%s\n' 'Live gate skipped: --live, passing local checks, GPUSTACK_URL, and GPUSTACK_API_KEY are required.' >"$tmp_dir/live.txt"
EVIDENCE_FILE="$evidence_file" LOCAL_TESTS="$local_tests" RUFF_STATUS="$ruff_status" RUFF_FORMAT_STATUS="$ruff_format_status" COMPILE_STATUS="$compile_status" SHELL_STATUS="$shell_status" DIFF_STATUS="$diff_status" SKILLS_STATUS="$skills_status" LIVE_STATUS="$live_status" LIVE_REQUESTED="$live_requested" TMP_DIR="$tmp_dir" "$VENV_BIN/python" - <<'PY'
import functools, json, os; from datetime import UTC, datetime; from pathlib import Path; from urllib.parse import urlsplit, urlunsplit
from gpustack_ctl.core.errors import CLIError; from gpustack_ctl.core.redaction import scrub_log_text; from gpustack_ctl.runtime.operation_records import load_verification_record; from tests.live.test_live_smoke import evidence_problems, load_acceptance_records
E = os.environ; u = urlsplit(E.get("GPUSTACK_URL", "")); p = u.path.rstrip("/"); acc, probs = None, []
explicit_secret_keys = {"GPUSTACK_API_KEY", "GPUSTACK_INFERENCE_API_KEY", "GPUSTACK_LIVE_INFERENCE_API_KEY"}
secs = sorted({v for k, v in E.items() if v and (k in explicit_secret_keys or (len(v) >= 8 and any(w in k.upper() for w in ("KEY", "TOKEN", "SECRET", "PASSWORD"))))}, key=len, reverse=True)
def read(n):
    raw = Path(E["TMP_DIR"], f"{n}.txt").read_text(encoding="utf-8", errors="replace")[-12000:]
    return scrub_log_text(functools.reduce(lambda s, v: s.replace(v, "[REDACTED]"), secs, raw))
env, build = {"server_url": urlunsplit((u.scheme, u.netloc.rsplit("@", 1)[-1], p[:-3] if p.endswith(("/v1", "/v2")) else p, "", "")), "organization_id": E.get("GPUSTACK_ORGANIZATION_ID")}, json.loads(E["GPUSTACK_ACCEPTANCE_BUILD"])
if E["LIVE_STATUS"] != "unverified":
    try: ep = Path(E["GPUSTACK_ACCEPTANCE_EVIDENCE_FILE"]); acc = load_verification_record(str(ep), require_private=True); plan, rcpt = load_acceptance_records(ep); probs = evidence_problems(acc, build=build, run_id=E["GPUSTACK_ACCEPTANCE_RUN_ID"], environment=env, plan=plan, receipt=rcpt)
    except (CLIError, OSError, ValueError, RecursionError): probs = ["same_deployment_evidence_missing_or_invalid"]
    if probs: E["LIVE_STATUS"] = "failed"
results = {"unit_and_contract_tests": E["LOCAL_TESTS"], "ruff": E["RUFF_STATUS"], "ruff_format": E["RUFF_FORMAT_STATUS"], "compileall": E["COMPILE_STATUS"], "shell_syntax": E["SHELL_STATUS"], "diff_check": E["DIFF_STATUS"], "live_mvp_gate": E["LIVE_STATUS"], "post_mvp_tuning_gate": "unverified", **({"skills_verification": E["SKILLS_STATUS"]} if E["SKILLS_STATUS"] != "skipped" else {})}
logs = {k: read(f) for k, f in (("pytest", "pytest"), ("ruff", "ruff"), ("ruff_format", "ruff-format"), ("compileall", "compile"), ("shell_syntax", "shell"), ("diff", "diff"), ("live", "live"), *((("skills_verification", "skills"),) if E["SKILLS_STATUS"] != "skipped" else ()))}
payload = {"evidence_version": 2, "recorded_at": datetime.now(UTC).isoformat(), "scope": "task-18-mvp-local-path-same-deployment-generation-cleanup", "build": build, "deployment_acceptance": acc, "acceptance_problems": probs, "environment": env, "results": results, "logs": logs, "live_requested": E["LIVE_REQUESTED"] == "true", "release_authorization": False, "residual_resources": acc.get("residual_resources", "unknown") if isinstance(acc, dict) else "unverified"}
with os.fdopen(os.open(E["EVIDENCE_FILE"], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as s: json.dump(payload, s, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False); s.write("\n")
print(E["EVIDENCE_FILE"]); raise SystemExit(1 if any(v != "passed" for k, v in results.items() if k not in {"live_mvp_gate", "post_mvp_tuning_gate"}) or E["LIVE_STATUS"] == "failed" else 2 if E["LIVE_STATUS"] == "unverified" else 0)
PY
