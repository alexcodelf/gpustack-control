#!/usr/bin/env sh
set -eu

usage() {
  cat <<'EOF'
Usage:
  sh scripts/run_live_smoke.sh [--strict] [--readonly|--assess|--apply|--capability-check|--catalog-capability|--readiness-check|--scoped-key|--isolated-writes|--hf-apply|--modelscope-apply|--local-path-apply|--server-recheck-apply] [-- <python -m unittest args...>]

Examples:
  sh scripts/run_live_smoke.sh
  sh scripts/run_live_smoke.sh --strict
  sh scripts/run_live_smoke.sh --apply
  sh scripts/run_live_smoke.sh --assess -- tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_plan_huggingface -v
  sh scripts/run_live_smoke.sh --capability-check
  sh scripts/run_live_smoke.sh --catalog-capability
  sh scripts/run_live_smoke.sh --readiness-check
  sh scripts/run_live_smoke.sh --scoped-key
  sh scripts/run_live_smoke.sh --hf-apply
  sh scripts/run_live_smoke.sh --modelscope-apply
  sh scripts/run_live_smoke.sh --local-path-apply
  sh scripts/run_live_smoke.sh --server-recheck-apply
  GPUSTACK_LIVE_LOCAL_PATH_MODEL=/models/Qwen3-8B sh scripts/run_live_smoke.sh --local-path-apply
  GPUSTACK_LIVE_LOCAL_PATH_MODEL=auto sh scripts/run_live_smoke.sh --assess -- tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_plan_local_path -v

Environment:
  Required:
    GPUSTACK_URL
    GPUSTACK_API_KEY

  Optional:
    .env
    RUN_GPUSTACK_LIVE
    GPUSTACK_ORGANIZATION_ID
    GPUSTACK_LIVE_PYTHON
    GPUSTACK_LIVE_CLI_BIN
    GPUSTACK_LIVE_ROUTE
    GPUSTACK_LIVE_CLUSTER
    GPUSTACK_LIVE_HF_MODEL
    GPUSTACK_LIVE_MODELSCOPE_MODEL
    GPUSTACK_LIVE_BACKEND
    GPUSTACK_LIVE_HF_BACKEND
    GPUSTACK_LIVE_MODELSCOPE_BACKEND
    GPUSTACK_LIVE_LOCAL_PATH_BACKEND
    GPUSTACK_LIVE_LOCAL_PATH_MODEL
    GPUSTACK_LIVE_RUN_DEPLOY_APPLY
    GPUSTACK_LIVE_RUN_SCOPED_KEY (direct Python runner only; wrapper uses --scoped-key)
    GPUSTACK_LIVE_STRICT
    GPUSTACK_LIVE_WAIT_TIMEOUT
    GPUSTACK_LIVE_WAIT_INTERVAL

Notes:
  - Automatically loads the repo-root .env file when present.
  - Defaults RUN_GPUSTACK_LIVE=1 for this helper unless you override it.
  - --strict fails when required environment or the selected CLI's read-only preflight fails.
  - Default/--readonly selects observation tests only; no assessment, deployment, key writes or inference.
  - --assess explicitly permits Server assessment, including custom plan tests; it does not permit deployment or standalone key writes.
  - --readonly conflicts with any mutation preset, regardless of argument order.
  - --capability-check runs non-deployment environment gates, including cluster-scoped Catalog filtering and explicit Server assessments; it never creates API keys.
  - Wrapper flags replace inherited write-test opt-ins. Direct Python scoped-key tests require GPUSTACK_LIVE_RUN_SCOPED_KEY=1.
  - --catalog-capability runs a read-only cluster-scoped Catalog filtering gate; it does not create models, routes, or keys.
  - --readiness-check is read-only and verifies an existing route/model reports ready before destructive apply gates.
  - --scoped-key creates and deletes a temporary API key to verify scope=["inference"] support.
  - --isolated-writes creates/updates/deletes a new empty route and short-lived restricted key; no existing target, deployment or inference is used. Set GPUSTACK_LIVE_CONTROL_EVIDENCE_FILE to a new private report path.
  - --local-path-apply auto-discovers a ready /v2/model-files path when GPUSTACK_LIVE_LOCAL_PATH_MODEL is unset.
  - Set GPUSTACK_LIVE_LOCAL_PATH_MODEL=auto for custom local_path plan/apply unittest targets.
EOF
}

fail() {
  printf '%s\n' "$1" >&2
  exit 1
}

load_dotenv() {
  dotenv_path="${1:-.env}"
  if [ ! -f "$dotenv_path" ]; then
    return 0
  fi
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
      ""|\#*)
        continue
        ;;
      export\ *)
        line="${line#export }"
        ;;
    esac
    name="${line%%=*}"
    case "$name" in
      ""|*[!A-Za-z0-9_]*)
        continue
        ;;
    esac
    eval "existing=\${$name+x}"
    if [ -n "$existing" ]; then
      continue
    fi
    set -a
    eval "$line"
    set +a
  done < "$dotenv_path"
}

require_env() {
  name="$1"
  eval "value=\${$name-}"
  if [ -z "$value" ]; then
    fail "Missing required environment variable: $name"
  fi
}

show_value() {
  name="$1"
  fallback="$2"
  eval "value=\${$name-}"
  if [ -n "$value" ]; then
    printf '%s' "$value"
    return
  fi
  printf '%s' "$fallback"
}

show_secret_state() {
  name="$1"
  eval "value=\${$name-}"
  if [ -n "$value" ]; then
    printf '<set>'
    return
  fi
  printf '<unset>'
}

command_available() {
  candidate="$1"
  if [ -x "$candidate" ]; then
    return 0
  fi
  command -v "$candidate" >/dev/null 2>&1
}

default_live_python() {
  if [ -x ".venv/bin/python" ]; then
    printf '%s' ".venv/bin/python"
    return
  fi
  printf '%s' "python3"
}

select_mode() {
  if [ "$mode" != "readonly" ] && [ "$mode" != "$1" ]; then
    fail "Choose one live smoke operation mode."
  fi
  mode="$1"
}

select_preset() {
  if [ -n "$preset" ]; then
    fail "Choose only one live smoke preset."
  fi
  preset="$1"
}

load_dotenv ".env"
mode="readonly"
readonly_requested=0
preset=""
strict="${GPUSTACK_LIVE_STRICT:-0}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --strict)
      strict="1"
      shift
      ;;
    --assess)
      select_mode assessment
      shift
      ;;
    --apply)
      select_mode apply
      shift
      ;;
    --capability-check)
      select_mode assessment
      select_preset capability_check
      shift
      ;;
    --catalog-capability)
      select_mode assessment
      select_preset catalog_capability
      shift
      ;;
    --readiness-check)
      select_preset readiness_check
      shift
      ;;
    --isolated-writes)
      select_mode isolated_write
      select_preset isolated_writes
      shift
      ;;
    --scoped-key)
      select_mode key_write
      select_preset scoped_key
      shift
      ;;
    --hf-apply)
      select_mode apply
      select_preset hf_apply
      shift
      ;;
    --modelscope-apply)
      select_mode apply
      select_preset modelscope_apply
      shift
      ;;
    --local-path-apply)
      select_mode apply
      select_preset local_path_apply
      shift
      ;;
    --server-recheck-apply)
      select_mode apply
      select_preset server_recheck_apply
      shift
      ;;
    --readonly)
      readonly_requested=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [ "$readonly_requested" = "1" ]; then
  case "$mode:$preset" in
    apply:*|assessment:*|*:scoped_key|*:isolated_writes|*:capability_check|*:catalog_capability)
      fail "--readonly cannot be combined with assessment, deployment or scoped-key presets."
      ;;
  esac
fi

RUN_GPUSTACK_LIVE="${RUN_GPUSTACK_LIVE:-1}"
export RUN_GPUSTACK_LIVE
if [ "$RUN_GPUSTACK_LIVE" != "1" ]; then
  fail "RUN_GPUSTACK_LIVE must be set to 1 when invoking live smoke."
fi
require_env "GPUSTACK_URL"
require_env "GPUSTACK_API_KEY"
GPUSTACK_LIVE_STRICT="$strict"
export GPUSTACK_LIVE_STRICT

test_python="${GPUSTACK_LIVE_PYTHON:-$(default_live_python)}"
if ! command_available "$test_python"; then
  fail "Python interpreter is not executable: $test_python"
fi

if [ "$mode" = "apply" ]; then
  export GPUSTACK_LIVE_RUN_DEPLOY_APPLY=1
else
  unset GPUSTACK_LIVE_RUN_DEPLOY_APPLY 2>/dev/null || true
fi
if [ "$preset" = "scoped_key" ]; then
  export GPUSTACK_LIVE_RUN_SCOPED_KEY=1
else
  unset GPUSTACK_LIVE_RUN_SCOPED_KEY 2>/dev/null || true
fi
if [ "$preset" = "isolated_writes" ]; then
  export GPUSTACK_LIVE_RUN_ROUTE_KEY=1
else
  unset GPUSTACK_LIVE_RUN_ROUTE_KEY 2>/dev/null || true
fi
case "$mode:$preset" in
  readonly:|readonly:readiness_check)
    export GPUSTACK_LIVE_READONLY=1
    ;;
  *)
    unset GPUSTACK_LIVE_READONLY 2>/dev/null || true
    ;;
esac

if [ -n "$preset" ] && [ "$#" -gt 0 ]; then
  fail "Preset live smoke options cannot be combined with explicit unittest args. Use --apply -- <args> for custom tests."
fi

case "$preset" in
  capability_check)
    if [ -z "${GPUSTACK_LIVE_LOCAL_PATH_MODEL:-}" ]; then
      GPUSTACK_LIVE_LOCAL_PATH_MODEL=auto
      export GPUSTACK_LIVE_LOCAL_PATH_MODEL
    fi
    set -- \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_access_show \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_models_status \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_catalog_cluster_scoped_specs_capability \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_plan_huggingface \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_plan_modelscope \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_plan_local_path \
      -v
    ;;
  catalog_capability)
    set -- tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_catalog_cluster_scoped_specs_capability -v
    ;;
  readiness_check)
    set -- tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_readiness_environment_has_ready_route -v
    ;;
  hf_apply)
    set -- tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_apply_huggingface_and_cleanup -v
    ;;
  isolated_writes)
    set -- tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_isolated_route_key_lifecycle -v
    ;;
  scoped_key)
    set -- tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_access_create_scoped_key_and_cleanup -v
    ;;
  modelscope_apply)
    set -- tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_apply_modelscope_and_cleanup -v
    ;;
  local_path_apply)
    if [ -z "${GPUSTACK_LIVE_LOCAL_PATH_MODEL:-}" ]; then
      GPUSTACK_LIVE_LOCAL_PATH_MODEL=auto
      export GPUSTACK_LIVE_LOCAL_PATH_MODEL
    fi
    set -- tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_apply_local_path_and_cleanup -v
    ;;
  server_recheck_apply)
    set -- tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_apply_rechecks_original_plan_and_cleanup -v
    ;;
  "")
    ;;
  *)
    fail "Unknown live smoke preset: $preset"
    ;;
esac

if [ "$#" -eq 0 ]; then
  if [ "$mode" = "apply" ]; then
    set -- \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_apply_huggingface_and_cleanup \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_apply_modelscope_and_cleanup \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_apply_local_path_and_cleanup \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_apply_rechecks_original_plan_and_cleanup \
      -v
  elif [ "$mode" = "assessment" ]; then
    set -- \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_plan_huggingface \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_plan_modelscope \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_plan_local_path \
      -v
  else
    set -- \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_access_show \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_models_status \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_models_logs \
      tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_readiness_environment_has_ready_route \
      -v
  fi
fi

printf 'Live smoke configuration:\n'
printf '  mode: %s\n' "$mode"
printf '  runner_python: %s\n' "$test_python"
printf '  gpustack_url: %s\n' "<GPUSTACK_URL>"
printf '  gpustack_api_key: %s\n' "$(show_secret_state GPUSTACK_API_KEY)"
printf '  organization_id: %s\n' "$(show_value GPUSTACK_ORGANIZATION_ID '<default-from-key>')"
printf '  cli_bin: %s\n' "$(show_value GPUSTACK_LIVE_CLI_BIN '<auto-detect>')"
printf '  route: %s\n' "$(show_value GPUSTACK_LIVE_ROUTE '<auto-discover-live-route>')"
printf '  cluster: %s\n' "$(show_value GPUSTACK_LIVE_CLUSTER '<no-cluster-filter>')"
printf '  hf_model: %s\n' "$(show_value GPUSTACK_LIVE_HF_MODEL 'Qwen/Qwen2.5-0.5B-Instruct')"
printf '  modelscope_model: %s\n' "$(show_value GPUSTACK_LIVE_MODELSCOPE_MODEL 'Qwen/Qwen2.5-0.5B-Instruct')"
printf '  backend: %s\n' "$(show_value GPUSTACK_LIVE_BACKEND '<planner-default>')"
printf '  hf_backend: %s\n' "$(show_value GPUSTACK_LIVE_HF_BACKEND '<inherit-backend>')"
printf '  modelscope_backend: %s\n' "$(show_value GPUSTACK_LIVE_MODELSCOPE_BACKEND '<inherit-backend>')"
printf '  local_path_backend: %s\n' "$(show_value GPUSTACK_LIVE_LOCAL_PATH_BACKEND '<inherit-backend>')"
printf '  local_path_model: %s\n' "$(show_value GPUSTACK_LIVE_LOCAL_PATH_MODEL '<skip-local-path-tests>')"
printf '  deploy_apply: %s\n' "$(show_value GPUSTACK_LIVE_RUN_DEPLOY_APPLY '0')"
printf '  scoped_key_write: %s\n' "$(show_value GPUSTACK_LIVE_RUN_SCOPED_KEY '0')"
printf '  isolated_route_key_write: %s\n' "$(show_value GPUSTACK_LIVE_RUN_ROUTE_KEY '0')"
printf '  strict: %s\n' "$(show_value GPUSTACK_LIVE_STRICT '0')"
printf '  wait_timeout: %s\n' "$(show_value GPUSTACK_LIVE_WAIT_TIMEOUT '600')"
printf '  wait_interval: %s\n' "$(show_value GPUSTACK_LIVE_WAIT_INTERVAL '2')"

# The unittest setup performs preflight through the selected gpustackctl entrypoint.

if [ "$mode" != "apply" ]; then
  printf 'Note: deploy apply live tests will be skipped. Use --apply to enable them.\n'
fi
if [ -z "${GPUSTACK_LIVE_ROUTE:-}" ]; then
  printf 'Note: auto-discovery prefers ready routes and falls back to idle routes that still have targets.\n'
  printf '      Set GPUSTACK_LIVE_ROUTE explicitly when all routes are empty or when you want to pin a specific route.\n'
fi
if [ -z "${GPUSTACK_LIVE_LOCAL_PATH_MODEL:-}" ]; then
  printf 'Note: local_path live tests will be skipped until GPUSTACK_LIVE_LOCAL_PATH_MODEL is set.\n'
  printf '      Use GPUSTACK_LIVE_LOCAL_PATH_MODEL=auto to discover a ready /v2/model-files path.\n'
elif [ "${GPUSTACK_LIVE_LOCAL_PATH_MODEL:-}" = "auto" ]; then
  printf 'Note: local_path live tests will auto-discover a ready /v2/model-files path.\n'
fi

printf 'Running: %s -m unittest' "$test_python"
for arg in "$@"; do
  printf ' %s' "$arg"
done
printf '\n'

exec "$test_python" -m unittest "$@"
