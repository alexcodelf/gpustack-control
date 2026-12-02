"""Presentation-only help completion; command handlers own behavior and validation."""

from __future__ import annotations

import argparse
import textwrap


class HelpFormatter(
    argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter
):
    """Keep examples legible and derive defaults from the actual parser."""

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        target_width = min(max(self._width, 72), 100)
        wrap_width = max(target_width - len(indent), 20)
        lines: list[str] = []
        for raw_line in text.splitlines():
            if not raw_line.strip():
                lines.append("")
            elif raw_line[0] in (" ", "\t"):
                lines.append(indent + raw_line)
            else:
                lines.append(
                    textwrap.fill(
                        raw_line,
                        width=wrap_width,
                        initial_indent=indent,
                        subsequent_indent=indent,
                        break_long_words=False,
                        break_on_hyphens=False,
                    )
                )
        rendered = "\n".join(lines)
        return f"{rendered}\n" if text.endswith("\n") else rendered

    def _get_help_string(self, action: argparse.Action) -> str:
        if isinstance(action.default, bool):
            if action.default is False:
                return argparse.HelpFormatter._get_help_string(self, action)
            return super()._get_help_string(action)
        if not isinstance(action.default, (str, int, float)):
            return argparse.HelpFormatter._get_help_string(self, action)
        return super()._get_help_string(action)


_EXAMPLES = {
    "configure": (
        "Save a local profile without connecting:\n"
        "  gpustackctl configure --profile dev --url https://gpustack.example.com --api-key-file management.key --no-input\n"
        "Save and verify connectivity and tenant scope (read-only):\n"
        "  gpustackctl configure --profile dev --url https://gpustack.example.com --api-key-file management.key --no-input --check --check-tenant"
    ),
    "status": ("gpustackctl status\ngpustackctl status --cluster-id 1 --pretty"),
    "config get": "gpustackctl --profile dev config get --pretty",
    "config check": "gpustackctl config check --pretty\ngpustackctl --profile dev config check --check-tenant --probes --read-timeout 10 --output json",
    "config whoami": "gpustackctl config whoami --pretty\ngpustackctl --profile dev --organization-id 42 config whoami --output json",
    "config list": "gpustackctl config list --pretty",
    "config use": "gpustackctl config use production --no-input\ngpustackctl config get --pretty",
    "config clear-key": "gpustackctl config clear-key production --yes --no-input",
    "config delete": "gpustackctl config delete staging --yes --no-input",
    "capabilities": (
        "List commands without a connection:\n"
        "  gpustackctl capabilities --local\n"
        "Inspect argument JSON Schemas and side-effect metadata locally:\n"
        "  gpustackctl capabilities --local --schema --command 'deploy plan'\n"
        "Query model update fields from Server OpenAPI:\n"
        "  gpustackctl capabilities --resource models --operation update\n"
        "  gpustackctl capabilities --resource models --operation update --field scaling_schedule\n"
        "Discover inventory and schema evidence:\n"
        "  gpustackctl capabilities --cluster-id 1 --output json"
    ),
    "completion": (
        "Load once per shell session:\n"
        "  gpustackctl completion bash > gpustackctl.bash\n"
        "  gpustackctl completion zsh > _gpustackctl\n"
        "Explicit flag form:\n"
        "  gpustackctl completion --shell zsh > _gpustackctl\n"
        "Ask the helper directly for the words it would offer:\n"
        "  gpustackctl completion --shell words -- models lo"
    ),
    "deploy plan": (
        "New deployment from an exact source:\n"
        "  gpustackctl deploy plan --source local_path --model /models/demo --cluster-id 1 --backend vllm --save-to plan.json\n"
        "New deployment with advanced settings in a private specification:\n"
        "  gpustackctl deploy plan --spec-file spec.json --cluster-id 1 --save-to plan.json\n"
        "Apply either new-deployment plan after reviewing it:\n"
        "  gpustackctl deploy apply --plan-file plan.json --confirm --wait --result-file receipt.json\n"
        "Existing-model change:\n"
        "  gpustackctl deploy plan --model-id 10 --change-file changes.json --save-to change-plan.json\n"
        "Tuning change with target identity from a saved baseline:\n"
        "  gpustackctl deploy plan --baseline-snapshot baseline.json -f changes.json\n"
        "Apply that change after reviewing it:\n"
        "  gpustackctl deploy apply --plan-file change-plan.json --confirm --result-file change-receipt.json"
    ),
    "deploy apply": "Default private receipt:\n  gpustackctl deploy apply -f plan.json --confirm\nExplicit receipt and readiness wait:\n  gpustackctl deploy apply -f plan.json --confirm --wait --result-file receipt.json --no-input",
    "deploy": (
        "Enter a model, then review and confirm; ambiguous targets ask for a choice:\n"
        "  gpustackctl deploy\n"
        "Start with a model reference:\n"
        "  gpustackctl deploy --model Qwen/Qwen3-8B --sources huggingface\n"
        "Review an advanced native specification:\n"
        "  gpustackctl deploy --spec-file spec.json --cluster-id 1 --result-file deployment.json"
    ),
    "deploy evaluate": "gpustackctl deploy evaluate -f evaluation.json --timeout 60 --result-file assessment.json",
    "models": (
        "Choose an existing deployment and an observation interactively:\n"
        "  gpustackctl models\n"
        "Use an explicit command for scripts or a known target:\n"
        "  gpustackctl models list\n"
        "  gpustackctl models status demo\n"
        "  gpustackctl models logs demo"
    ),
    "models list": (
        "gpustackctl models list --cluster-id 1 --pretty\n"
        "gpustackctl models list --watch --output jsonl"
    ),
    "models status": "gpustackctl models status demo --pretty",
    "models wait": "gpustackctl models wait demo",
    "models logs": (
        "gpustackctl models logs demo\n"
        "gpustackctl models logs demo --offset 0 --limit 200\n"
        "gpustackctl models logs demo -f -o jsonl\n"
        "gpustackctl models logs demo --source main\n"
        "gpustackctl models logs demo --download-to demo.log"
    ),
    "instances list": (
        "gpustackctl instances list --model demo\n"
        "gpustackctl instances list --model-id 10\n"
        "gpustackctl instances list --worker-id 2 --state error\n"
        "gpustackctl instances list --watch --output jsonl"
    ),
    "instances get": (
        "gpustackctl instances get 42\n"
        "gpustackctl instances get --id 42 --check-configuration"
    ),
    "instances log-options": (
        "gpustackctl instances log-options 7\ngpustackctl instances log-options --id 7"
    ),
    "models resolve": "gpustackctl models resolve Qwen/Qwen3-8B --sources huggingface",
    "models inspect": "gpustackctl models inspect --local-path /models/demo --probe-remote",
    "models catalog": (
        "gpustackctl models catalog --search qwen --categories llm\n"
        "gpustackctl models catalog --id 1 --cluster-id 1"
    ),
    "models pd-modes": (
        "gpustackctl models pd-modes --search vllm\n"
        "gpustackctl models pd-modes --resolve --cluster-id 1 --backend vllm"
    ),
    "models draft-models": "gpustackctl models draft-models --search qwen --algorithm eagle3",
    "models my-models": (
        "gpustackctl models my-models --state ready --categories llm\n"
        "gpustackctl models my-models --id 1"
    ),
    "models files": "gpustackctl models files --ready-only --limit 200",
    "models file-get": "gpustackctl models file-get 55",
    "models file-reset": (
        "gpustackctl models files\ngpustackctl models file-reset 55 --yes"
    ),
    "models smoke": (
        "gpustackctl models smoke demo --api-key-file inference.key\n"
        "gpustackctl models smoke demo --stream --api-key-file inference.key"
    ),
    "models benchmark": (
        "Route-only measurement:\n"
        "  gpustackctl models benchmark demo -f prompts.txt --api-key-file inference.key\n"
        "Runtime-attributed baseline trials; the snapshot supplies the route:\n"
        "  gpustackctl models benchmark -f prompts.txt --api-key-file inference.key --snapshot-file baseline.json --trials 2 --result-file baseline-trials.json\n"
        "Candidate trials from a linked apply receipt:\n"
        "  gpustackctl models benchmark -f prompts.txt --runtime-receipt-file receipt.json --rollout-file rollout.json --trials 2 --api-key-file inference.key"
    ),
    "models scale": "gpustackctl models scale demo --replicas 2 --yes\ngpustackctl models status demo",
    "models stop": "gpustackctl models stop demo --yes\ngpustackctl models status demo",
    "models restart": "gpustackctl models restart demo --yes\ngpustackctl models restart --id 10 --yes --wait-timeout 900 --result-file restart.json",
    "models update": (
        "Check a field before constructing a patch:\n"
        "  gpustackctl capabilities --resource models --operation update --field description\n"
        "One explicit field:\n"
        "  gpustackctl models update demo --description 'Reviewed description' --yes\n"
        "Update and wait for replica and route readiness:\n"
        "  gpustackctl models update demo --replicas 2 --wait --yes\n"
        "Clear a nullable description; omitted fields stay unchanged:\n"
        "  gpustackctl models update demo --patch-json '{\"description\":null}' --yes\n"
        "Multiple fields from a private patch file:\n"
        "  gpustackctl models update demo -f changes.json --yes\n"
        "Preview explicit changes without writing (--yes is not required):\n"
        "  gpustackctl models update demo --description 'Reviewed description' --dry-run\n"
        "Review before writing:\n"
        "  gpustackctl deploy plan --model-id 10 --change-file changes.json --save-to change-plan.json"
    ),
    "models delete": "gpustackctl models status demo\ngpustackctl models delete demo --yes",
    "models snapshot create": "Default private snapshot:\n  gpustackctl models snapshot create demo\nExplicit destination:\n  gpustackctl models snapshot create demo --save-to baseline.json",
    "models snapshot show": "gpustackctl models snapshot show baseline.json\ngpustackctl models snapshot show -f baseline.json",
    "models restore-plan": "gpustackctl models restore-plan -f baseline.json --save-to restore-plan.json\ngpustackctl deploy apply --plan-file restore-plan.json --confirm --result-file restore-receipt.json",
    "models restore-verify": "Linked apply receipt:\n  gpustackctl models restore-verify -f restore-receipt.json --rollout-file rollout.json --api-key-file inference.key\nLegacy or relocated plan and receipt:\n  gpustackctl models restore-verify --plan-file restore-plan.json --apply-result-file restore-receipt.json --rollout-file rollout.json --api-key-file inference.key --result-file restore-verification.json",
    "models rollout plan": "Linked apply receipt:\n  gpustackctl models rollout plan -f receipt.json --save-to rollout.json\nExplicit plan and receipt:\n  gpustackctl models rollout plan --plan-file change-plan.json --apply-result-file receipt.json --save-to rollout.json",
    "models rollout status": "gpustackctl models rollout status -f rollout.json",
    "models rollout apply": "gpustackctl models rollout apply -f rollout.json --confirm --allow-downtime --api-key-file inference.key",
    "models runtime observe": "gpustackctl models runtime observe -f baseline.json --timeout 30",
    "models runtime verify": "Linked apply receipt:\n  gpustackctl models runtime verify -f receipt.json --rollout-file rollout.json --api-key-file inference.key\nExplicit plan and receipt:\n  gpustackctl models runtime verify --plan-file change-plan.json --apply-result-file receipt.json --rollout-file rollout.json --api-key-file inference.key --result-file runtime-verification.json",
    "access show": (
        "gpustackctl access show demo\ngpustackctl access show demo --pretty"
    ),
    "access create": "gpustackctl access create demo --expires-in 3600 --yes --pretty",
    "routes list": "gpustackctl routes list --pretty",
    "routes get": (
        "gpustackctl routes get 201 --pretty\n"
        "gpustackctl routes get demo --pretty\n"
        "gpustackctl routes get --name team-a/demo --pretty"
    ),
    "routes create": (
        "gpustackctl routes create --name demo --categories llm --yes\n"
        'gpustackctl routes create --name demo --categories llm --plugins-json \'{"least-load":{"enabled":true}}\' --yes'
    ),
    "routes update": (
        "gpustackctl routes update 201 --description 'Reviewed description' --dry-run\n"
        "gpustackctl routes update demo --description 'Reviewed description' --yes\n"
        'gpustackctl routes update demo --plugins-json \'{"lb":{"enabled":true}}\' --dry-run'
    ),
    "routes delete": (
        "gpustackctl routes delete 201 --yes\n"
        "gpustackctl routes delete --name demo --yes"
    ),
    "routes policy get": (
        "gpustackctl routes policy get 201 --pretty\n"
        "gpustackctl routes policy get --name demo --pretty"
    ),
    "routes policy set": (
        "gpustackctl routes policy get demo\n"
        "gpustackctl routes policy set 201 --policy authed --yes\n"
        "gpustackctl routes policy set --name demo --policy authed --yes"
    ),
    "route-targets list": "gpustackctl route-targets list --route-id 201",
    "route-targets get": "gpustackctl route-targets get 301",
    "route-targets update": (
        "gpustackctl route-targets update 301 --weight 100 --dry-run\n"
        "gpustackctl route-targets update 301 --weight 100 --max-running-requests 8 --yes\n"
        "gpustackctl route-targets update 301 --provider-id 12 --overridden-model-name gpt-4o --dry-run"
    ),
    "route-targets delete": "gpustackctl route-targets delete 301 --route-id 201 --yes",
    "route-targets set-fallback": "gpustackctl route-targets set-fallback 301 --status-code 5xx --yes",
    "model-providers list": (
        "gpustackctl model-providers list --pretty\n"
        "gpustackctl model-providers list --search openai"
    ),
    "model-providers get": (
        "gpustackctl model-providers get 12 --pretty\n"
        "gpustackctl model-providers get --name openai-main --pretty"
    ),
    "api-keys list": "gpustackctl api-keys list --pretty",
    "api-keys get": (
        "gpustackctl api-keys get 401\ngpustackctl api-keys get --name demo-key"
    ),
    "api-keys create": "gpustackctl api-keys create --name demo-key --scope inference --allowed-model-name demo --expires-in 3600 --yes",
    "api-keys update": (
        "gpustackctl api-keys update 401 --description 'Reviewed description' --dry-run\n"
        "gpustackctl api-keys update demo-key --description 'Reviewed description' --yes\n"
        "gpustackctl api-keys update 401 --clear description --yes"
    ),
    "api-keys delete": (
        "gpustackctl api-keys delete 401 --yes\n"
        "gpustackctl api-keys delete --name demo-key --yes"
    ),
    "clusters list": (
        "gpustackctl clusters list --pretty\n"
        "gpustackctl clusters list --gpu-instance-enabled true"
    ),
    "clusters get": (
        "gpustackctl clusters get 1\ngpustackctl clusters get --name prod-cluster"
    ),
    "clusters access": (
        "gpustackctl clusters access 1\ngpustackctl clusters access --name prod-cluster"
    ),
    "clusters topology": (
        "gpustackctl clusters topology 1\ngpustackctl clusters topology --name default"
    ),
    "workers list": (
        "gpustackctl workers list --pretty\n"
        "gpustackctl workers list --label zone=az1\n"
        "gpustackctl workers list --watch --output jsonl"
    ),
    "workers get": (
        "gpustackctl workers get 11\ngpustackctl workers get --name worker-1"
    ),
    "workers update": (
        "gpustackctl workers update 11 --maintenance enabled --dry-run\n"
        "gpustackctl workers update worker-1 --maintenance enabled --yes"
    ),
    "gpu-devices list": "gpustackctl gpu-devices list --cluster-id 1",
    "gpu-devices get": "gpustackctl gpu-devices get worker:0",
    "backends list": (
        "gpustackctl backends list --pretty\n"
        "gpustackctl backends list --backend-source community --community true"
    ),
    "backends catalog": (
        "gpustackctl backends catalog --pretty\n"
        "gpustackctl backends catalog --cluster-id 1"
    ),
    "backends get": (
        "gpustackctl backends get 7\ngpustackctl backends get --name custom-vllm"
    ),
}

_NOTES = {
    "capabilities": (
        "--local reads registered CLI commands without loading connection settings. "
        "Add --schema (optionally with --command COMMAND) for Draft 2020-12 argument schemas "
        "and side-effect metadata. "
        "--resource models --operation update reads only Server OpenAPI; --field "
        "selects an exact top-level field and retains its nested schema. "
        "Inventory selectors cannot be combined with either mode. "
        "A field declaration does not prove write permission or runtime activation."
    ),
    "models": (
        "With no subcommand, a TTY selects one deployment by ID, then status, recent logs "
        "or access snippets. Multiple log instances or access routes require a selection. "
        "No resource write, key creation or inference is performed. "
        "Non-TTY and --no-input callers fall back to models list (pass an explicit subcommand in scripts).\n\n"
        "Workflows:\n  Observation: list, status, wait, logs (use instances list --model for per-model instances)\n"
        "  Discovery:   resolve, inspect, catalog, pd-modes, draft-models, my-models, files, file-get\n"
        "  Inference:   smoke, benchmark\n"
        "  Lifecycle:   scale, stop, restart, update, delete, file-reset\n"
        "  Recovery:    snapshot, restore-plan, restore-verify\n"
        "  Rollout:     rollout (plan/apply/status), runtime (observe/verify)\n\n"
        "Advanced commands retain their own evidence and confirmation requirements."
    ),
    "instances": (
        "Inspect GPUStack model instances, log options, and optional launch configuration freshness (read-only GET queries)."
    ),
    "instances list": (
        "Reads /v2/model-instances with optional filters or --watch event streaming and credential redaction; no mutation or inference is performed."
    ),
    "instances get": (
        "Reads /v2/model-instances/{id} with credential redaction. "
        "Add --check-configuration to verify launch configuration freshness (HTTP 409 maps to configuration_stale)."
    ),
    "instances log-options": (
        "Reads per-worker serve log sources, restarts, and container names from /v2/model-instances/{id}/log-options "
        "with credential redaction; no mutation or inference is performed."
    ),
    "config get": "Reads local configuration and environment overrides; makes no remote call and never reveals stored keys.",
    "config check": (
        "Checks local config.toml permissions and syntax, TLS and proxy settings, "
        "Server /openapi.json reachability, and /v2/clusters management authentication. "
        "Optional --check-tenant probes /v2/users/me, /v2/users/me/organizations, and API key ownership "
        "when an organization ID is requested. Optional --probes checks unauthenticated /healthz, /readyz, "
        "and /version server endpoints. Sends read-only GET requests only, never reveals stored "
        "keys, and sends zero /v1 inference requests."
    ),
    "config whoami": (
        "Queries /v2/users/me, /v2/users/me/organizations, and /v2/api-keys when an organization ID is requested "
        "using read-only GET requests only. Never reveals secrets and sends zero /v1 inference requests."
    ),
    "config list": "Lists local profiles without connecting or exposing credentials. Use config use PROFILE to select a local default.",
    "config use": "Changes only the local default profile and preserves all stored credentials and settings. Makes no remote call and needs no key re-entry. Environment overrides and later --profile selections still take precedence.",
    "config clear-key": "Removes only the selected profile's saved key. Preserves its URL, organization and default selection. No Server request or revocation; environment credentials, backups and other profiles remain unchanged.",
    "config delete": "Deletes only the named local profile from the local config file. If it was the default profile, another remaining profile becomes default or default is cleared. No Server request or revocation; environment credentials and backups remain unchanged.",
    "clusters access": (
        "Checks cluster visibility on /v2/clusters/{id} before reading principal access grants from "
        "/v2/clusters/{cluster_id}/access with credential redaction; no mutation is performed."
    ),
    "clusters topology": (
        "Reads /v2/clusters/{id}/topology with worker label and URL-credential redaction; "
        "no deployment or cluster mutation is performed."
    ),
    "workers update": (
        "Updates Worker maintenance state and message; targets accept positional ID_OR_NAME, --id ID, or --name NAME. "
        "Add --dry-run without --yes to validate input, read GET /v2/workers/{id}, check Worker identity and organization scope, "
        "and preview redacted before/after changes without writing. "
        '--maintenance disabled keeps the existing message unless you also pass --maintenance-message "" to clear it.'
    ),
    "api-keys update": (
        "Updates explicit key metadata and restrictions; targets accept positional ID_OR_NAME or --id ID. "
        "Key names are immutable (--name is rejected) and omitted fields are preserved. "
        "Repeatable --clear {description,allowed_model_names} clears optional fields with null; "
        "setting and clearing the same field fails validation before connecting. "
        "Add --dry-run without --yes to run preflight and scope checks and preview redacted before/after diffs without writing. "
        "No replacement secret is created or revealed."
    ),
    "api-keys delete": "Deletes one API key (positional ID_OR_NAME, --id ID, or --name NAME) after owner-scope and deletion readback checks. This may interrupt its consumers. This command returns data.resource.",
    "access": "Inspect route connection details and create scoped inference keys. To manage Server API keys directly, see 'gpustackctl api-keys'.",
    "api-keys": "Manage GPUStack Server API keys. get/delete accept positional ID_OR_NAME, --id ID, or --name NAME; update accepts positional ID_OR_NAME or --id ID. To inspect route endpoints and generate ready-to-use client snippets or scoped inference keys, see 'gpustackctl access'.",
    "backends": "Inspect registered inference backends and the resolved backend catalog (list, catalog, get). get accepts positional ID_OR_NAME, --id ID, or --name NAME.",
    "models update": (
        "Writes explicit fields immediately with --yes. Add --dry-run without --yes (cannot combine with --wait) to run capability, scope, and patch preflight checks and preview redacted before/after diffs without sending PUT. "
        "For replica changes, use models scale or models stop. For staged or recovery-sensitive work, use deploy plan --model-id with a change file, review it, then deploy apply --confirm. "
        "Omission preserves a field; explicit null clears a nullable field; collection options replace the complete supplied collection. "
        "Success verifies saved configuration, not runtime activation. Add --wait to poll replica and route readiness after saving; settings requiring restart still need models restart and runtime verification."
    ),
    "configure": (
        "Saves a local private profile without making remote calls by default. Complete explicit inputs never prompt. "
        "Use --no-input to reject missing required inputs even on a TTY. Environment variables still override stored profile values during later commands. "
        "Add --check (or --check-tenant) with optional --read-timeout SECONDS to run the read-only config check after saving; "
        "failed remote checks retain the saved profile in error data."
    ),
    "status": (
        "Reads /v2 clusters, workers, gpu_devices, models, and model_routes within this command's scope; "
        "no deployment mutation or inference is performed. "
        "Optional --cluster-id ID filters clusters, workers, GPUs, and models, while routes stay tenant-scoped across visible clusters. "
        "HTTP 403 or 404 on an individual section degrades partially with degraded_sections and status_section_unavailable warnings; "
        "401, transport errors, or all-section failures fail."
    ),
    "deploy": (
        "Choose a workflow:\n"
        "  New model on a terminal: run deploy; enter a model or @PATH for a native specification.\n"
        "    Review the exact plan, confirm creation and wait.\n"
        "    A single visible cluster and one clear model match need no extra selection.\n"
        "    Multiple clusters, candidates or Catalog specifications require a choice;\n"
        "    fuzzy candidates still need selection, even when only one was found.\n"
        "  Advanced settings: deploy --spec-file FILE; backend versions, engine parameters\n"
        "    and Worker/GPU selectors belong in that private native specification.\n"
        "  Automation: deploy plan, review, then deploy apply --confirm.\n"
        "  Existing-model change: deploy plan --model-id ID --change-file FILE,\n"
        "    review, then deploy apply --confirm.\n"
        "  Feasibility only: deploy evaluate --body-file FILE; no deployment is created.\n"
        "    Its assessment report cannot be passed to deploy apply.\n\n"
        "Bare interactive deployment requires a TTY and refuses --no-input before connecting; "
        "headless deploy accepts --spec-file or an exact --model with --cluster-id and requires --yes/--confirm (or --dry-run).\n"
        "It creates no inference key and sends no inference.\n"
        "Put staged subcommand options after plan, apply or evaluate."
    ),
    "deploy plan": (
        "Choose one workflow:\n"
        "  New deployment: --source with a model reference, --candidate-id, or --spec-file.\n"
        "    Add --cluster-id. Put advanced settings in a private --spec-file.\n"
        "  Existing-model change: --model-id with --change-file or --change-json.\n"
        "    Put changes in that object; new-deployment settings do not apply.\n\n"
        "  With --baseline-snapshot, omitted model and route IDs come from the validated snapshot.\n"
        "  -f FILE supplies a native specification, or changes when an existing model/baseline is selected.\n\n"
        "New deployments request an active Server assessment; no deployment is created.\n"
        "This is not an offline dry run or capacity reservation.\n"
        "Existing-model plans use operation-specific checks.\n"
        "Review the saved plan before deploy apply."
    ),
    "deploy apply": "Applies only the exact reviewed plan with --confirm. Saves a private receipt even without --result-file; meta.result_file reports its path. File-based input adds source_plan_file for linked follow-up. An accepted write, configuration match and readiness are separate facts; generation requires separately authorized models smoke. Preserve the receipt after any failure and never replay an unknown write.",
    "deploy evaluate": "Requests one active Server assessment of deployment feasibility, not model quality or a passive inventory read; no deployment is created. A negative assessment is a valid result, not a transport failure. The report is not an apply-ready plan. The timeout bounds client waiting, not Server cancellation.",
    "models restore-plan": "Generates a restoration plan from the snapshot; no remote write or inference is performed. This does not restore the model. Review the plan, then use deploy apply --confirm and the required runtime verification.",
    "models restore-verify": "Verifies a restoration plan; use models runtime verify for a general model-change plan. Performs fresh observations and one restricted inference request; never applies a plan. Requires separate inference authorization. Only verified evidence establishes restoration.",
    "models runtime verify": "Performs observations and one restricted inference request; does not mutate deployment configuration. Requires separate inference authorization, not merely read permission. Use -f with a linked apply receipt, or provide --plan-file with --apply-result-file.",
    "models logs": (
        "Reads observed information within this command's scope; no deployment mutation or inference is performed. "
        "Remote reads can fail or omit unavailable evidence. "
        "Pass --offset N (with optional --limit 1..10000, default 1000) for line-range slicing (cannot combine with --tail, --follow, or --download-to), "
        "--source SOURCE_ID for distributed or multi-component log sources (cannot combine with --container or --previous), "
        "or --download-to PATH to save the full log stream or .zip archive to a new private 0600 file "
        "(cannot combine with --follow, --grep, --grep-context, --previous, or --container; --worker-id with --download-to requires --source)."
    ),
    "models catalog": "Read-only GET query; no deployment is created or modified. --cluster-id requires --id, and --id cannot combine with --search or --categories.",
    "models pd-modes": "Read-only GET query; no deployment is created or modified. --cluster-id, --backend, and --vendor require --resolve, and --resolve cannot combine with --search.",
    "models draft-models": "Read-only GET query; no deployment is created or modified.",
    "models my-models": "Read-only GET query; no deployment is created or modified. Returned item names reflect server-projected effective names. --id cannot combine with --state, --search, --categories, --sort-by, or --watch.",
    "models files": "Lists Server model-file inventory, optionally restricted to ready files. It does not select a deployment; use models status or models logs for a deployment's state or download diagnosis.",
    "models file-get": "Read-only GET query for one /v2/model-files/{id} record with credential redaction.",
    "models file-reset": (
        "Checks the model-file record before sending POST /v2/model-files/{id}/reset; "
        "already-ready files fail preflight with model_file_already_ready and send no write. "
        "Success verifies readback state downloading or ready."
    ),
    "models smoke": (
        "Sends one bounded inference request after route and credential checks. "
        "Supports llm (chat_completions on /v1/chat/completions), embedding (embeddings on /v1/embeddings), "
        "reranker (rerank on /v1/rerank), and decision (decision on /v1/systemone) routes, "
        "plus empty or unknown routes as chat_completions. "
        "Rejects image, speech_to_text, and text_to_speech routes before sending inference (unsupported_route_category), "
        "and restricts --stream to chat_completions routes (stream_unsupported_for_category). "
        "Requires explicit inference authorization; success proves generation on the observed route only. "
        "Use models benchmark for repeated measurements."
    ),
    "models benchmark": "Runs a bounded client-side /v1/chat/completions load test against a ready route. Sends bounded inference samples, including requested warmups. Requires explicit inference authorization and a restricted key. -f reads prompts as a regular UTF-8 file of at most 8000000 bytes. A snapshot or runtime evidence can supply an omitted route; runtime-attributed measurement requires explicit --trials 2..10. --runtime-receipt-file replaces the runtime plan/receipt pair. A result file is reserved before measurement; a save failure retains the report in error data. Do not repeat inference to recover a report. Results apply to this workload; no automatic tuning, adoption or cross-command quota is implied.",
    "models stop": "Writes desired replicas=0; success does not prove that instances stopped or memory was released. Observe the model afterwards.",
    "models scale": "Writes the desired replica count; success does not prove instance convergence or released capacity. Observe the model afterwards.",
    "models delete": "Deletes the selected deployment after identity checks. Success reports observed absence, not complete cascade cleanup or released capacity. Preserve unknown outcomes; do not retry deletion blindly.",
    "routes": "Inspect and manage Model Routes. get/delete/policy get/policy set accept positional ID_OR_NAME, --id ID, or --name NAME; routes update accepts positional ID_OR_NAME or --id ID (--name sets the new route name).",
    "clusters": (
        "Read-only cluster inspection (list, get, access, topology). "
        "get, access, and topology accept positional ID_OR_NAME, --id ID, or --name NAME."
    ),
    "workers": (
        "Inspect Workers and toggle maintenance mode (list, get, update). "
        "get and update accept positional ID_OR_NAME, --id ID, or --name NAME."
    ),
    "backends list": "Lists inference backends from GET /v2/inference-backends. Use 'backends catalog' for GET /v2/inference-backends/list.",
    "backends catalog": "Reads the resolved inference backend catalog from GET /v2/inference-backends/list with optional --cluster-id filtering.",
    "routes policy get": "Reads the route access policy and principals, not credentials or client snippets. Targets accept positional ID_OR_NAME, --id ID, or --name NAME. Use access show for connection instructions.",
    "routes policy set": "Changes the route access policy and optional principal list; targets accept positional ID_OR_NAME, --id ID, or --name NAME. This can expand access. Read with routes policy get first and confirm only the authorized policy. Does not create or revoke API keys.",
    "routes create": (
        "Creates a Model Route with optional metadata and capability plugins. "
        "--plugins-json accepts least-load, session-affinity, and decision-service; plugins.lb requires existing targets, so add targets first and configure lb through routes update. "
        "Reserved plugin keys in --meta-json and fallback plugin entries are rejected."
    ),
    "routes update": (
        "Changes explicit route settings; targets accept positional ID_OR_NAME or --id ID (--name sets the new route name). "
        "--plugins-json configures or clears (null) lb, least-load, session-affinity, and decision-service; reserved plugin keys in --meta-json and fallback plugin entries are rejected. "
        "--targets-json replaces the complete target set; omitted targets can be removed. Use route-targets update to change one target's supported fields. "
        "Add --dry-run without --yes to run local validation, scope checks, and redacted before/after diff previews without writing. "
        "Success verifies saved configuration, not runtime readiness."
    ),
    "route-targets": (
        "Inspect and manage existing Model Route targets (list, get, update, delete, set-fallback). "
        "To replace or add targets on a route, inspect existing targets and use routes update --targets-json."
    ),
    "route-targets update": (
        "Updates one route target by explicit positive ID (ID or --id ID). "
        "Switches between --model-id and --provider-id (rejecting gpustack-lb-typesafe decision providers), updates or clears --overridden-model-name and --max-running-requests, and adjusts --weight. "
        "Add --dry-run without --yes to run preflight, scope, and no-op checks and preview before/after diffs without sending PUT."
    ),
    "model-providers": (
        "Inspect external model providers and gpustack-lb-typesafe decision providers (list, get). "
        "get accepts positional ID_OR_NAME, --id ID, or --name NAME. Raw API tokens are never displayed."
    ),
    "model-providers list": "Read-only GET query over visible model providers; no mutation or inference is performed. Returns api_tokens as SHA-256 hashes and redacted URLs without exposing raw tokens.",
    "model-providers get": "Read-only GET query for one model provider (positional ID_OR_NAME, --id ID, or --name NAME); no mutation or inference is performed. Returns api_tokens as SHA-256 hashes and redacted URLs.",
    "access create": "Creates a restricted inference key and delivers its secret once. Store it securely; later queries cannot retrieve it. It does not send inference or change route permissions. Revocation is a separate authorized action.",
    "access show": (
        "Reads route access information and renders client snippets without creating a key or sending inference. "
        "Includes category-aware snippets.endpoint_example (chat_completions, embeddings, rerank, decision, image, text_to_speech, and speech_to_text) "
        "and matching curl commands in --pretty output. "
        "A supplied secret is included only when explicitly requested."
    ),
    "models rollout": "Use plan to save the reviewed instance set, apply to execute it, and status for read-only observation. Reuse the same journal after interruption; never replay an unknown deletion.",
    "models rollout plan": "Reads the affected instances and routes and saves a private journal; no remote write or inference is performed. Review the fixed old instance set before apply.",
    "models rollout status": "Reads the existing journal and current Server state; no inference or deletion is performed. It accepts no execution or credential flags and never resumes a write.",
    "models rollout apply": "Execution requires --confirm and any required --allow-downtime. --observation-only never sends a new deletion or inference. Keep the same journal after interruption and do not replay an unknown write. Status observation is a separate models rollout status command.",
    "models snapshot create": "Reads deployment configuration and saves a new private local file; no remote write or inference is performed. Snapshot completeness determines whether restoration can be planned.",
    "models snapshot show": "Reads and validates a saved local snapshot without connecting to GPUStack; no remote write, inference or new snapshot file is produced.",
}

_OPTION_HELP = {
    "id": "Exact resource ID; not a display name.",
    "model_id": "Exact positive GPUStack model ID.",
    "route_id": "Exact positive route ID.",
    "worker_id": "Exact positive Worker ID.",
    "instance_id": "Exact model instance ID; fixes log selection.",
    "cluster_id": "Exact positive cluster ID.",
    "cluster": "Explicit cluster selection.",
    "route": "Exact route name; use an owner-qualified name when required.",
    "name": "Exact resource name.",
    "query": "Model reference or search query; no implicit deployment.",
    "description": "Resource description to store.",
    "search": "Server search filter.",
    "limit": "Maximum number of results to return.",
    "model": "Exact source model reference or Worker-visible model path.",
    "model_set_id": "Exact Server Catalog model-set ID.",
    "model_set_name": "Exact Server Catalog model-set name.",
    "candidate_id": "Exact candidate identifier returned by models resolve.",
    "sources": "Comma-separated sources: catalog,huggingface,modelscope,local_path. An absolute Worker path selects local_path when omitted.",
    "replicas": "Desired replica count; zero stops serving.",
    "backend": "Explicit backend name, for example vllm or sglang.",
    "snapshot": "Private snapshot file path.",
    "snapshot_file": "Private snapshot file path.",
    "plan_file": "Saved private plan file; deploy apply also accepts '-' for piped plan JSON.",
    "plan_json": "Explicit plan JSON; prefer a saved private plan file.",
    "plan_ttl": "Plan validity in seconds; expiry requires a new plan.",
    "wait": "Wait for model and route readiness after the operation completes.",
    "wait_timeout": "Maximum readiness observation time in seconds; not Server cancellation.",
    "wait_interval": "Seconds between readiness observations.",
    "timeout": "Client operation timeout in seconds.",
    "smoke_timeout": "Maximum time for the restricted inference check, in seconds.",
    "smoke_max_tokens": "Maximum generated tokens in the restricted inference check.",
    "save_to": "Private output file path; an existing file is never overwritten.",
    "result_file": "Private result/receipt file path; preserve it after failure.",
    "apply_result_file": "Private native deploy apply receipt file.",
    "rollout_file": "Private rollout journal file; reuse for observation, not blind replay.",
    "api_key_file": "Private regular UTF-8 key file (0600/0400, one link), read-only mounted secret file (0444/0440/0400 in a non-writable root/caller directory), or Kubernetes Secret ..data mount; maximum 8192 bytes. Arbitrary symlinks and FIFOs are rejected.",
    "api_key_stdin": "Read one restricted key from piped stdin, never a TTY; maximum 8192 bytes. Do not use a management key.",
    "prompt": "Text to send in the authorized inference request.",
    "max_tokens": "Maximum generated tokens per inference request.",
    "prompts_file": "Text file containing the fixed benchmark prompts.",
    "iterations": "Measured iterations per prompt.",
    "concurrency": "Maximum concurrent inference requests.",
    "warmup": "Warmup requests; these also consume inference resources.",
    "max_duration": "Maximum benchmark duration in seconds.",
    "trials": "Number of repeated attributable trials.",
    "trial_seconds": "Maximum duration of one trial in seconds.",
    "stream": "Request streaming inference; the final command response remains JSON.",
    "tail": "Recent log lines to request; -1 requests the whole log.",
    "offset": "Zero-based starting line index from the start of the log stream.",
    "previous": "Read the previous container's logs; incompatible with --follow.",
    "container": "Exact container name for log selection.",
    "check_configuration": "Ask the Server to verify that launch configuration is not stale before launch.",
    "backend_source": "Filter inference backends by source: built_in, community, or custom.",
    "community": "Filter community catalog backends (true) or visible enabled backends (false).",
    "include_deprecated": "Include deprecated built-in backend versions.",
    "yes": "Confirm this explicit write (alias --confirm; skips TTY [y/N] prompt); never bypasses authorization or safety checks.",
    "confirm": "Confirm the exact reviewed plan (alias --yes); does not grant broader authorization.",
    "allow_downtime": "Acknowledge authorized service interruption; not an override of other checks.",
    "scope": "API-key scope; repeat to specify multiple scopes.",
    "allowed_model_name": "Allowed inference model name; repeat for multiple models.",
    "expires_in": "Key lifetime in seconds; 0 requests no expiry.",
    "categories": "Model category, for example llm; repeat for multiple categories.",
    "policy": "Route access rule: public, authed or allowed_principals.",
    "principals_json": "JSON array of principal_type and positive principal_id objects; replaces the explicit list.",
    "weight": "Explicit route-target weight.",
    "provider_id": "Exact external provider ID.",
    "status_code": "Fallback status class, 4xx or 5xx; repeat for both.",
    "maintenance": "Enable or disable Worker maintenance; may affect scheduling.",
    "maintenance_message": "Optional reason recorded while Worker maintenance is enabled.",
    "access_policy": "Model access policy, for example authed or public.",
    "api_key_value": "Explicit inference API key to embed in snippets; prefer --api-key-file or --api-key-stdin.",
    "backend_version": "Explicit inference backend version string, or null to clear.",
    "cache_policy": "Explicit benchmark cache assumption; only uncontrolled is declared.",
    "cpu_offloading": "Allow CPU offloading (true, false, or null to clear).",
    "distributable": "Allow distributing this model across multiple Workers (true, false, or null to clear).",
    "generic_proxy": "Enable or disable generic proxy routing for this resource.",
    "native_anthropic_api": "Enable or disable the native Anthropic API endpoint.",
    "huggingface_filename": "Specific Hugging Face file path to serve, or null to clear.",
    "huggingface_repo_id": "Hugging Face repository ID (owner/repo), or null to clear.",
    "image_name": "Override container image for the backend, or null to clear.",
    "key_name": "Name for the newly created inference API key.",
    "local_path": "Worker-visible local model path, or null to clear.",
    "meta_json": "JSON object of route metadata; replaces the stored metadata map.",
    "model_scope_file_path": "Specific ModelScope file path to serve, or null to clear.",
    "model_scope_model_id": "ModelScope model ID (owner/model), or null to clear.",
    "overridden_model_name": "Optional model name override sent to an external provider target.",
    "clear_overridden_model_name": "Clear overridden_model_name on the route target.",
    "max_running_requests": "Non-negative per-target concurrent request limit; 0 removes the cap.",
    "clear_max_running_requests": "Clear max_running_requests on the route target.",
    "plugins_json": "JSON object of route plugin settings (lb, least-load, session-affinity, decision-service).",
    "resolve": "Resolve an eligible PD recipe for the requested cluster, backend, or vendor.",
    "algorithm": "Exact speculative decoding algorithm filter, for example eagle3 or mtp.",
    "vendor": "Explicit accelerator vendor filter, for example nvidia or ascend.",
    "state": "Filter routes or deployments by readiness: ready, not_ready, or stopped.",
    "progress": "Wait progress on stderr (default: auto for pretty, quiet for JSON).",
    "restart_on_error": "Restart failed model instances automatically (true, false, or null to clear).",
    "revision_history_limit": "Maximum number of historical deployment revisions to retain.",
    "run_command": "Custom command override for the inference container, or null to clear.",
    "source": "Model weight source: huggingface, model_scope, or local_path.",
    "target_profile": "Named local gpustackctl profile in the local config file.",
    "update_name": "New model name to store for this deployment.",
    "wide": "Disable table cell truncation in pretty output.",
    "compact": "Emit single-line JSON without indentation.",
    "schema": "Include per-command argument JSON Schemas and side-effect metadata; requires --local.",
    "target_command": "Exact registered command path to describe under --local.",
    "sort_by": "Comma-separated sort fields with optional leading '-' for descending order.",
    "grep": "Filter log lines using a regular expression pattern.",
    "grep_context": "Number of context lines around each --grep match.",
    "worker_selector_json": "JSON object mapping Worker label selectors to values.",
    "watch": "Stream live collection events until --max-events, --watch-timeout, or stream EOF.",
    "watch_timeout": "Maximum seconds to watch before exiting cleanly (0 < seconds <= 3600; default: 60).",
    "max_events": "Maximum resource events to emit before exiting (1..10000; default: 1000).",
    "probes": "Also probe unauthenticated /healthz, /readyz, and /version server endpoints.",
    "spec_file": "JSON file with the model specification, or '-' for stdin.",
    "gpu_instance_enabled": "Filter clusters by GPU instance enabled status (true or false).",
    "route_name": "Filter route targets by exact parent route name.",
}

_COMMAND_OPTION_HELP = {
    ("routes create", "generic_proxy"): (
        "Enable generic proxy routing for the created route."
    ),
    ("models inspect", "local_path"): "Worker-visible local model path to inspect.",
    ("models update", "wait"): (
        "Wait for model and route readiness after saving; settings requiring restart still need models restart."
    ),
    ("models file-get", "id"): "Exact positive model-file ID to inspect.",
    ("instances get", "id"): "Exact positive model instance ID to inspect.",
    ("backends catalog", "cluster_id"): (
        "Optional positive cluster ID to scope resolved backend compatibility."
    ),
}

_DEFAULT_GLOBAL_OPTION_DESTS = frozenset(
    {
        "output",
        "pretty",
        "wide",
        "compact",
        "no_input",
        "debug",
        "jq",
        "profile",
        "organization_id",
    }
)

_ROOT_COMMAND_ORDER = (
    "configure",
    "config",
    "completion",
    "status",
    "deploy",
    "models",
    "instances",
    "capabilities",
    "access",
    "routes",
    "route-targets",
    "model-providers",
    "api-keys",
    "clusters",
    "workers",
    "gpu-devices",
    "backends",
)


def _move_global_options_group(
    parser: argparse.ArgumentParser, global_dests: frozenset[str]
) -> None:
    """Place inherited global options in a dedicated group after command-specific options."""
    if not global_dests:
        return
    moved = [
        action
        for action in parser._optionals._group_actions
        if action.dest in global_dests and action.option_strings
    ]
    if not moved:
        return
    moved_ids = {id(action) for action in moved}
    parser._optionals._group_actions[:] = [
        action
        for action in parser._optionals._group_actions
        if id(action) not in moved_ids
    ]
    group = parser.add_argument_group("Global options")
    group._group_actions.extend(moved)


def complete_help(
    parser: argparse.ArgumentParser,
    *,
    command: str = "",
    summary: str | None = None,
    _global_dests: frozenset[str] | None = None,
) -> None:
    """Reuse parent help, actual defaults and explicit examples without affecting dispatch."""
    parser.formatter_class = HelpFormatter
    if summary == argparse.SUPPRESS:
        summary = None
    if not parser.description:
        parser.description = summary or (command.replace("-", " ") + ".")
    if _global_dests is None:
        if not command:
            discovered = frozenset(
                action.dest
                for action in parser._optionals._group_actions
                if action.dest not in {"help", "version"} and action.option_strings
            )
            _global_dests = discovered | _DEFAULT_GLOBAL_OPTION_DESTS
        else:
            _global_dests = _DEFAULT_GLOBAL_OPTION_DESTS
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            if action.metavar is None:
                action.metavar = "<command>" if not command else "<subcommand>"
            labels = {
                item.dest: item.help
                for item in action._choices_actions
                if item.help != argparse.SUPPRESS
            }
            if command in {"", "deploy", "models"}:
                if not command:
                    preferred = list(_ROOT_COMMAND_ORDER)
                elif command == "deploy":
                    preferred = ["plan", "apply", "evaluate"]
                else:
                    preferred = [
                        "list",
                        "status",
                        "wait",
                        "logs",
                        "resolve",
                        "inspect",
                        "catalog",
                        "pd-modes",
                        "draft-models",
                        "my-models",
                        "files",
                        "file-get",
                        "file-reset",
                        "smoke",
                        "benchmark",
                        "scale",
                        "stop",
                        "restart",
                        "update",
                        "delete",
                        "snapshot",
                        "restore-plan",
                        "restore-verify",
                        "rollout",
                        "runtime",
                    ]
                order = {name: index for index, name in enumerate(preferred)}
                action.choices = dict(
                    sorted(
                        action.choices.items(),
                        key=lambda item: order.get(item[0], len(order)),
                    )
                )
                action._choices_actions.sort(
                    key=lambda item: order.get(item.dest, len(order))
                )
            for name, child in action.choices.items():
                complete_help(
                    child,
                    command=f"{command} {name}".strip(),
                    summary=labels.get(name),
                    _global_dests=_global_dests,
                )
        elif action.help is None:
            action.help = _COMMAND_OPTION_HELP.get(
                (command, action.dest),
                _OPTION_HELP.get(
                    action.dest, action.dest.replace("_", " ").capitalize() + "."
                ),
            )
    _move_global_options_group(parser, _global_dests)
    notes = _NOTES.get(command)
    if notes is None and command in _EXAMPLES:
        action = command.rsplit(" ", 1)[-1]
        if (
            action
            in {
                "get",
                "list",
                "status",
                "wait",
                "logs",
                "resolve",
                "inspect",
                "files",
                "observe",
            }
            or command == "capabilities"
        ):
            notes = "Reads observed information within this command's scope; no deployment mutation or inference is performed. Remote reads can fail or omit unavailable evidence."
            if command.startswith("api-keys"):
                notes += " Only key metadata is returned; one-time secrets cannot be retrieved."
            if command.startswith("backends"):
                notes += " Registry images, version metadata, and clean parameters are shown; opaque commands, environment values, and credential-bearing parameters are omitted."
    if command in _EXAMPLES and "\n\nExamples:" in parser.description:
        parser.description = parser.description.split("\n\nExamples:", 1)[0]
    if notes:
        parser.description += "\n\n" + notes
    if parser.get_default("confirmation") == "yes":
        if command == "config clear-key":
            parser.description += "\n\nLocal credential removal requires explicit --yes; it sends no Server request."
        elif command == "config delete":
            parser.description += "\n\nLocal profile deletion requires explicit --yes; it sends no Server request."
        else:
            parser.description += "\n\nRemote write: requires --yes (or --confirm) in --no-input or non-TTY mode, or interactive [y/N] confirmation on a TTY. Confirmation does not grant authorization or bypass target checks."
    if command in _EXAMPLES:
        examples = _EXAMPLES[command].replace("gpustackctl", parser.prog.split()[0])
        parser.description += "\n\nExamples:\n  " + examples.replace("\n", "\n  ")
        parser.epilog = "Replace example targets and file paths before use. Writes and inference need explicit authorization.\nOutput: pretty on a TTY, JSON when redirected; explicit --output overrides either default. Pretty errors use stderr. Automation: --no-input --output json. For structured syntax errors on a TTY, specify --output json. Long options require their full spelling."
    elif not command:
        parser.description += (
            "\n\nConfigure a connection before using remote commands (81 commands).\n"
            "Command groups:\n"
            "  Setup & profiles:  configure, config, completion\n"
            "  Models & deploy:   status, deploy, models, instances, capabilities\n"
            "  Access & routing:  access, routes, route-targets, model-providers, api-keys\n"
            "  Infrastructure:    clusters, workers, gpu-devices, backends\n\n"
            "Common tasks (replace example targets):\n"
            f"  Fleet overview:        {parser.prog} status\n"
            f"  Deploy interactively:  {parser.prog} deploy\n"
            f"  Observe interactively: {parser.prog} models\n"
            f"  List deployments:      {parser.prog} models list\n"
            f"  Check status:          {parser.prog} models status demo\n"
            f"  Read logs:             {parser.prog} models logs demo\n"
            f"  Scale replicas:        {parser.prog} models scale demo --replicas 2 --yes\n"
            f"  Show client config:    {parser.prog} access show demo\n"
            f'  Enable completion:     eval "$({parser.prog} completion --shell bash)"\n\n'
            "Agent/CI: deploy plan -> review -> deploy apply --confirm."
        )
        parser.epilog = (
            f"Run '{parser.prog} <command> --help' for subcommand options, examples, and limits.\n"
            "Automation: --no-input --output json. Writes and inference require explicit authorization.\n"
            "Exit codes: 0 ok, 1 unknown, 2 usage/validation, 3 config, 4 remote/timeout, 5 plan invalid, 6 action required, 130 interrupted.\n"
            "Issues: https://github.com/alexcodelf/gpustack-control/issues"
        )
