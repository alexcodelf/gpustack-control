"""Declarative and specialized human-readable CLI renderers."""

import json
import re
import shlex

from ..core import redaction as C
from ..core import value_utils as V
from . import rendering as R
from .terminal import terminal_text

_D, _L, _S, _B = R.as_dict, R.as_list, R.stringify_scalar, R.format_bytes
_W, _H, _KV = R.write_line, R.write_heading, R.write_key_values
_IS, _MISS = R.print_issue_section, object()
_DRY = "[DRY RUN] No changes written to Server."
_DROP = {"api_tokens", "token", "secret", "password", "credentials"}
_CATK = ("huggingface_repo_id", "model_scope_model_id", "local_path")

_CFG = """
edrop :: resource_claim resource_claim_by_cluster_id role_resource_claims role_resource_claims_by_cluster_id role_resource_demands_by_cluster_id
lbl :: worker_name=WORKER temperature=TEMP(°C) core.utilization_rate=GPU% memory.utilization_rate=VRAM%
pref workers list :: id name state ip cluster_id
pref clusters list :: id name provider state gpus models workers
pref gpu-devices list :: id name worker_name vendor temperature core.utilization_rate memory.utilization_rate
pref api-keys list :: id name scope owner_principal_id user_name
pref backends list :: id backend_name backend_source default_version enabled
pref route-targets list :: id name state route_id weight max_running_requests
m cap1 :: Registered commands (confirmation and scope checks still apply):
m cap2 :: Server, permissions and runtime: unknown (not queried).\\nUse gpustackctl COMMAND --help for options and examples.
m cap3 :: Write permission and runtime: unknown (not probed).\\nJSON objects and arrays replace the whole field; omitted fields are preserved.
m attn :: ... and {0} more; run 'gpustackctl status --output json' for full details.
m scope :: - scope: whole fetched sample ({0} lines), not only the filtered lines
m eval :: Server assessment — not a deployment approval or resource reservation.
m tr_h :: TRIAL SUCCEEDED TTFT_P50 LATENCY_P50 LATENCY_P99 OUTPUT_TOK_S SUCCESS_RATE
m log_e :: (no line in this sample matched the filter; the sample is not the full log)
m inst_sp :: ID NAME MODEL=@model_name|model_id WORKER=@worker_name|worker_id STATE PORTS=@ne:ports|port RESTARTS=restart_count ?ROLE
m bmk_k :: run_status benchmark_success metrics route route_name ttft_ms tpot_ms e2e_latency_ms tokens_per_second
m cap_h :: ARGUMENT TYPE REQUIRED DEFAULT DESCRIPTION
m ilo_h :: WORKER_ID WORKER PREVIOUS CONTAINERS SOURCE_ID KIND AVAILABLE
m st_h :: ID NAME STATE PROVIDER WORKERS GPUS MODELS
k ev_ak :: compatible=@cp reason=@rn cluster_id=@ci cluster_name=@cn spec_count compatible_count incompatible_count error_count phase request_outcome evaluation_requests remote_execution_unknown deployment_mutation inference_requests result_redacted context=@cx freshness=@fr
k tr_ev :: route_name=@rn cache_policy=@cp trial_id trial_success measurement_valid outcomes=@out metric_scope=@ms attribution attribution_reason inference_requests remote_consumption_unknown elapsed_seconds=@el reason result_file
k tr_en :: backend configured_backend_version backend_version backend_version_source backend_build_identity server_version background_load
k bm_rk :: route_name=@rn effective_model=@em status=run_status benchmark_success termination_reason
k bm_sp :: ttft_seconds:seconds:3 generation_ttft_seconds:seconds:3 tpot_seconds:seconds:3 itl_seconds:seconds:3 latency_seconds:seconds:3 request_output_tokens_per_second:tokens/second:2 input_tokens_per_second:tokens/second:2 prompt_tokens_per_request:tokens:2 output_tokens_per_request:tokens:2 ttft_ms:ms:2 tpot_ms:ms:2 e2e_latency_ms:ms:2 tokens_per_second:tokens/second:2
k cfg_p :: healthy=@h selected url organization_id api_key_configured sources=@s read_only=@ro inference_request_count=@i
k cfg_t :: principal=@pr is_admin=@adm requested_organization_id organizations=@orgs
k ver_e :: configuration=@configuration.status runtime=@runtime_configuration.status scope instances_verified=@cnt:runtime_configuration.instances instance_replacement unverified_runtime_fields
k rt_id :: model_id model_name route_id route_name effective_name=@diff:effective_name/route_name cluster_id
k pl_imp :: change_effect=@ce instance_replacement_required verification_scope affected_routes=@aff route_targets=@rt
k pl_fu :: instance_replacement candidate_verification route_attribution runtime_verification=@rv unsupported_runtime_fields=@uns recovery
k rt_d :: operation target_id=@tid method=@m path=@p fallback_status_codes=@fsc request_outcome
k rt_w :: target_id=@tid route_id=@rid fallback_status_codes=@fsc sibling_targets_cleared=@sib phase request_outcome observation=@observation.status
k vrep :: configuration runtime replica_convergence capacity_released resource scope
== model-providers list :: Model providers listed. ;; tbl! items | ID NAME TYPE=config.type MODELS=@msum:models TOKENS=@tc:_ TIMEOUT=timeout OWNER=owner_principal_id | No model providers matched the requested filters.
== model-providers get :: Model provider retrieved. ;; @in:resource kv Provider | resource | id name type=config.type description timeout proxy_url=@pub:proxy_url proxy_timeout api_token_count=@tc:_ owner_principal_id created_at updated_at ;; @in:resource kv Config | @cfg:resource.config | * ;; @in:resource bl Token hashes: | @hashes:resource.api_tokens | * ;; @in:resource tbl resource.models | NAME CATEGORY=@nv:category |
== configure :: Configuration ;; kv Configuration | . | config_file config_exists profile default_profile ;; kvc Saved profile | values | url api_key_set organization_id inference_api_key_file ;; kvc Stored profile | profile_values | url api_key_set organization_id inference_api_key_file ;; kvc Configuration sources | sources | url api_key_set organization_id inference_api_key_file ;; bl Checks: | check | *
== config get|config use :: Configuration ;; kv Configuration | . | config_file config_exists profile default_profile ;; kvc Effective values | values | url api_key_set organization_id inference_api_key_file ;; kvc Stored profile | profile_values | url api_key_set organization_id inference_api_key_file ;; kvc Configuration sources | sources | url api_key_set organization_id inference_api_key_file ;; bl Checks: | check | *
== config list :: ;; tbl? profiles | NAME DEFAULT=@flag:default:*:- URL API_KEY=@flag:api_key_set:set:missing ORGANIZATION_ID=organization_id ?INFERENCE_KEY_FILE=inference_api_key_file | No configured profiles.
== config whoami :: GPUStack identity. ;; kv Identity | . | username=@principal.username user_id=@principal.id is_admin=@principal.is_admin profile server_url requested_organization_id organization_count ;; @nz:organizations tbl organizations | ID NAME ROLE PERSONAL=is_personal | | Organizations: ;; @em:organizations say No visible organizations. ;; @nl:organizations say Visible organizations unavailable.
== config clear-key :: Local profile key cleared. ;; kv Local credentials | . | config_file profile changed api_key_set remote_write remote_revocation
== config delete :: Local profile deleted. ;; kv Local profile | . | config_file profile deleted default_profile remaining_profiles=@jn:remaining_profiles remote_write remote_revocation
== deploy :: *Deployment is ready.|Dry-run preview for deployment; no changes were written. ;; ?kv Planned request | planned_request | method path plan_status=@plan.status cluster=@plan.cluster.name|plan.cluster.id ;; kv Route | route | name effective_name ready_targets ;; kv Next step | next_steps | access_create
== deploy apply :: *Plan applied.|Dry-run preview for deployment plan; no changes were written. ;; ?kv Operation | . | operation=@nv:operation|'deploy~apply plan_id phase=@nv:phase|'dry_run request_outcome=@nv:request_outcome|'not_sent ;; ?kvc Planned request | planned_request|plan_kind | method path plan_kind=@^plan_kind body=@san:_ ;; kv Saved receipt | meta | result_file ;; kv Operation | . | plan_id plan_hash phase request_outcome ;; kv Identity | identity | server_url organization_id requested_organization_id model_id model_name route_id route_name cluster_id ;; kv Model | model | id name replicas ready_replicas backend ;; kv Route | route | id route_id name effective_name ready ready_targets ;; kv Verification | verification | configuration runtime source observed_at checked_fields missing_fields mismatched_fields ;; kv Readiness | wait | requested completed model_ready route_ready attempts ;; bl  | next_actions | *next
== models smoke :: !Inference smoke finished. ;; say ;; kv Request | . | model endpoint http_status finish_reason elapsed_seconds=@sec:elapsed_seconds ;; kv Usage | usage | prompt_tokens completion_tokens total_tokens ;; bl0 Response: | @lines:response_excerpt | *
== instances list :: Model instances listed. ;; tbl items | ID NAME MODEL=@nv:model_name|model_id WORKER=@nv:worker_name|worker_id STATE PORTS=@ne:ports|port RESTARTS=restart_count ?ROLE | No model instances matched the requested filters.
== instances get :: Model instance retrieved. ;; kvc Configuration check | . | check_configuration configuration_fresh ;; kv Instance | instance|resource | id name state state_message model_id model_name worker_id worker_name cluster_id backend backend_version role group_id spec_digest port ports pid restart_count download_progress gpu_type gpu_indexes gpu_addresses resolved_path created_at updated_at ;; kvm Cache config | instance.cache_config|resource.cache_config | cache_service_id cache_service_name provider_name provider_version chunk_size injected endpoint_live reason endpoint env args files ;; kvm Distributed servers | instance.distributed_servers|resource.distributed_servers | mode orchestration_mode download_model_files stop_requested legacy_stop ;; tbl? instance.distributed_servers.subordinate_workers|resource.distributed_servers.subordinate_workers | WORKER_ID WORKER_NAME STATE PORTS STATE_MESSAGE |
== api-keys create :: *API key created.|API key create dry-run preview. ;; ?kv Preview | . | operation method=@planned_request.method|method path=@planned_request.path|path name=@planned_request.payload.name scope=@planned_request.payload.scope allowed_model_names=@planned_request.payload.allowed_model_names expires_in=@planned_request.payload.expires_in request_outcome ;; kv API key | resource | id name scope allowed_model_names expires_at ;; say Store this secret securely; it cannot be retrieved later. ;; kv One-time secret | resource | value
== api-keys delete :: *API key deleted. ;; ?kv Preview | . | operation id=@resource.id|id|details.id name=@resource.name|name|details.name method=@planned_request.method|method path=@planned_request.path|path request_outcome ;; kv API key deletion | . | id=@resource.id|id name=@resource.name|name deleted=@resource.deleted|deleted phase=@resource.phase|phase request_outcome=@resource.request_outcome|request_outcome ;; kv Verification | resource.verification|verification | resource scope runtime capacity_released
== routes policy get|routes policy set :: *Route policy|Route policy dry-run preview. ;; ?kv Preview | . | operation route_id=@id|details.id method=@planned_request.method|method path=@planned_request.path|path access_policy=@planned_request.payload.access_policy principals=@planned_request.payload.principals request_outcome ;; fmt route_id: {resource.id|'unknown} ;; fmt access_policy: {resource.access_policy|'unknown} ;; fmt principals: {resource.principals|'unknown}
== routes get :: Route retrieved. ;; kv Route | resource | id name effective_name description categories models targets ready_targets lb_mode plugins access_policy generic_proxy owner_principal_id created_at updated_at
== routes create :: *Route created.|Route create dry-run preview. ;; ?kv Preview | . | operation method=@planned_request.method|method path=@planned_request.path|path name=@planned_request.payload.name request_outcome ;; kv Operation | . | phase request_outcome observation=@observation.status result_file=@_rf ;; kv Route | resource | id name effective_name description categories lb_mode plugins access_policy generic_proxy owner_principal_id created_at
== routes delete :: *Route deleted. ;; ?kv Preview | . | operation id=@resource.id|id|details.id name=@resource.name|name|details.name method=@planned_request.method|method path=@planned_request.path|path request_outcome ;; kv Route deletion | . | id=@resource.id|id name=@resource.name|name deleted=@resource.deleted|deleted phase=@resource.phase|phase request_outcome=@resource.request_outcome|request_outcome ;; kv Verification | resource.verification|verification | resource scope runtime capacity_released
== routes list :: ;; tbl? items | ID NAME EFFECTIVE_NAME TARGETS READY=ready_targets ?LB_MODE ?CATEGORIES | No routes matched the requested filters.
== routes update|route-targets update|workers update|api-keys update :: *Resource updated. ;; ?kv Preview | . | operation id phase request_outcome has_changes ;; ?bl Changes: | diff | {field}: {before} -> {after} | No field values would change. ;; kvc Operation | . | operation phase request_outcome observation=@observation.status ;; kvc Resource | resource | id name state maintenance.enabled=@maintenance.enabled maintenance.message=@maintenance.message
== workers get|clusters get|gpu-devices get|route-targets get|api-keys get|backends get :: -Resource retrieved. ;; kv Resource | resource | *
== clusters access :: Cluster access grants listed. ;; kv Cluster | . | cluster_id count ;; tbl items | PRINCIPAL_ID TYPE=principal_type NAME=principal_name DISPLAY_NAME=principal_display_name GRANTED_BY CREATED_AT | No access grants found for this cluster.
== route-targets delete :: *Route target deleted. ;; ?kv Preview | . | operation id=@resource.id|id|details.id name=@resource.name|name|details.name method=@planned_request.method|method path=@planned_request.path|path request_outcome ;; kv Route target deletion | . | id=@resource.id|id name=@resource.name|name route_id=@resource.route_id|route_id deleted=@resource.deleted|deleted phase=@resource.phase|phase request_outcome=@resource.request_outcome|request_outcome ;; kv Verification | resource.verification|verification | resource scope runtime capacity_released
== clusters topology :: Retrieved cluster topology. ;; kv Overview | . | total_workers unclassified_workers ;; tbl layers | ID NAME DISPLAY_NAME BUILTIN ACTIVE DISABLED LABEL_KEYS=@jn:label_keys | ;; tbl workers | ID NAME STATE GPUS FREE_GPUS LABELS=@jn:labels | ;; @nz:tree bl0 Tree: | @tree:tree | *
== models rollout plan|models rollout apply|models rollout status :: *Instance rollout|Dry-run preview for models rollout apply; no instances were deleted. ;; ?kv Preview | . | operation=@nv:operation|'models~rollout~apply phase=@'dry_run request_outcome=@nv:request_outcome|'not_sent rollout_file rollout_phase=@neq:phase:dry_run planned_deletions=@lst:planned_deletions ;; ?kvc Planned request | planned_request | method path body=@san:_ ;; kv Reviewed replacement | rollout.spec | model_id=@identity.model_id phase=@^rollout.phase purpose=@nv:purpose|'update replicas maximum_unavailable=max_unavailable old_instance_ids=@ids:old_instances affected_route_ids=@rids:affected_targets deletion_states=@^rollout.deletions replacement_ids=@^ids:rollout.replacements rollout_file=@^rollout_file ;; say Service interruption is possible; single replicas and all recovery rollouts require --allow-downtime. ;; say On uncertainty, inspect or resume the SAME rollout file. New instances are never deletion targets. ;; say A completed replacement still requires models runtime verify or models restore-verify.
== models snapshot create|models snapshot show :: -Snapshot ;; kv Restoration evidence | restoration | snapshot_file=@snapshot_file snapshot_id=@snapshot.snapshot_id status not_applicable_fields preserved_fields ;; bl  | restoration.blockers | {field}: {reason} — {action}
== models restore-verify :: Restoration verification passed. ;; kv Verification | . | restore_success verification_phase plan_id plan_hash snapshot_id remote_write inference_request_count remote_consumption_unknown result_file=@_rf ;; kv Target | identity | rt_id ;; kv Evidence | runtime_configuration | ver_e ;; kv Readiness | readiness.wait | completed attempts ;; kv Inference smoke | smoke | smoke_success model endpoint http_status finish_reason elapsed_seconds=@sec:elapsed_seconds
== models runtime verify :: Runtime verification passed. ;; kv Verification | . | runtime_success verification_phase plan_id plan_hash snapshot_id remote_write inference_request_count remote_consumption_unknown result_file=@_rf ;; kv Target | identity | rt_id ;; kv Evidence | runtime_configuration | ver_e ;; kv Readiness | readiness.wait | completed attempts ;; kv Inference smoke | smoke | smoke_success model endpoint http_status finish_reason elapsed_seconds=@sec:elapsed_seconds
== models runtime observe :: Runtime configuration observed. ;; kv Target | identity | rt_id ;; kv Runtime observation | runtime_configuration | status scope instance_count=@cnt:runtime_configuration.instances instance_replacement unverified_runtime_fields remote_write inference_request_count result_file=@_rf ;; @nz:runtime_configuration.instances bl Observed instances: | @obs:runtime_configuration.instances | *
== models list :: Deployed models listed. ;; tbl! models | ID NAME CLUSTER_ID STATE READY=@pair:ready_replicas/replicas BACKEND ?CATEGORIES | No deployed models matched the requested filters.
== models status :: +Model status fetched. ;; kv Model | model | name id lifecycle_state=@^lifecycle_state replicas=@pair:ready_replicas/replicas~ready instance_count=@^instance_summary.count created_at updated_at ;; bl Instance states: | instance_summary.state_counts | * ;; bl Routes: | routes | {route_name} (targets={target_count}, ready={ready_target_count|active_target_count}) ;; bl Recent issues: | recent_issues | instance {instance_id} ({instance_name}): {state_message|message|state}
== models wait :: Model readiness observed. ;; kv Model | model | id name ready_replicas=@pair:ready_replicas/replicas ;; kv Route | route | name ready_targets=ready_target_count ;; kv Wait | wait | completed attempts timeout_seconds
== models inspect :: +!Model reference inspected. ;; kv Model profile | . | reference_kind candidate_id source model=canonical_model_id source_url revision license private gated parameter_count weight_bytes dtypes=@jn:dtypes context_window ;; kv Source inspection | inspection | basis observed_at deployment_evaluated runtime_verified ;; say Optional information, not a deployment requirement or Server compatibility proof. ;; say Declared context is not runtime capacity; listed weight bytes are not GPU memory requirements. ;; kv Catalog model set | catalog_model_set | id name available_specs=@len:available_specs ;; bl Missing evidence: | missing_evidence | *
== models files :: GPUStack model files listed. ;; tbl items | ID SIZE=@sz:size IN~USE=@fu:_ PATH SOURCE | No model files matched the requested filters. ;; kv+ Disk (returned records) | disk_use | total=@sz:total_bytes unreferenced=@sz:unreferenced_bytes stopped~only=@sz:inactive_reference_bytes unknown~references=@sz:unknown_reference_bytes ;; @nz:disk_use.note fmt - {disk_use.note}
== models file-reset :: *Model file reset.|Model file reset dry-run preview. ;; kv Model file | resource | id=@resource.id|id state ready download_progress path worker_id source observation=@observation.status
== models file-get :: Model file retrieved. ;; kv Model file | resource | id state ready download_progress size=@sz:size source huggingface_repo_id huggingface_filename model_scope_model_id model_scope_file_path local_path local_dir path resolved_paths is_lora base_model cleanup_on_delete worker_id worker_name cluster_id owner_principal_id state_message created_at updated_at
== models logs :: +Model logs fetched. ;; kv Selection | selection | instance=@inst:selected_instance reason reason_detail worker_id=@selected_instance.worker_id worker_name=@selected_instance.worker_name ;; kv Request | log_request | tail offset limit previous worker_id source container=@container_name|container ;; kv Log window | log_window | offset line_count total_lines total_bytes has_more ;; @in:download kv Download | download | saved_to bytes_written content_type archive_format ;; @no:download kv Filter | log_filter | pattern context matched=matched_line_count shown=selected_line_count sample=total_line_count ;; @no:download log_tail
== models resolve :: Resolved model candidates. ;; @nz:sources fmt Searched: {@jn:sources} ;; @ep:candidates say No candidate matched; widen the query or add --sources. ;; @nz:candidates say ;; @nz:candidates bl-  | @mres:candidates | *
== models update :: *Model updated.|Model update dry-run preview. ;; mupd ;; kvc Verification | verification | configuration runtime capacity_released
== models scale :: *Model scale updated. ;; kv Scale | . | id=@model_after.id|model_before.id|model.id|id name=@model_after.name|model_before.name|model.name|name replicas=@rng:model_before.replicas,replicas_before/model_after.replicas,replicas,replicas_after phase request_outcome restart_required ;; kvr Verification | verification | vrep
== models stop :: *Model stop requested. ;; kv Stop | . | id=@model_after.id|model_before.id|model.id|id name=@model_after.name|model_before.name|model.name|name state=@model_after.state|model.state|state replicas=@rng:model_before.replicas,replicas_before/model_after.replicas,replicas,replicas_after phase request_outcome restart_required ;; kvr Verification | verification | vrep ;; kvr Wait | wait | completed attempts timeout_seconds
== models delete :: *Model deletion processed.|Model delete dry-run preview. ;; kv Model deletion | . | id=@id|model.id name=@model.name|name deleted cleanup_pending deleted_at phase request_outcome instances_before=@instances_before.count route_cleanup=@route_cleanup.status removed_route_targets=@route_cleanup.removed_target_count ;; kvo Verification | verification | configuration runtime replica_convergence capacity_released resource scope
== models restart :: *Model restarted.|Model restart dry-run preview. ;; kv Restart | restart | mode request_outcome=@restart.request_outcome|request_outcome restarted=@response.restarted spec_digest=@response.spec_digest generation_verified previous_replicas stopped=@stopped.instance_count readiness=@readiness.ready
== models draft-models :: Draft models listed. ;; tbl items | NAME ALGORITHM SOURCE MODEL=@cat:_ DESCRIPTION | No draft models matched the requested filters.
== models my-models :: - ;; @in:resource hdr Accessible model route fetched. ;; @in:resource kv Route | resource | id name description categories targets ready_targets access_policy lb_mode generic_proxy owner_principal_id created_at updated_at ;; @no:resource hdr Accessible model routes listed. ;; @no:resource tbl! items | ID NAME READY=ready_targets TARGETS POLICY=access_policy CATEGORIES ?LB_MODE | No accessible model routes matched the requested filters.
== models catalog :: - ;; @in:model_set_id hdr Catalog model set specs listed. ;; @in:model_set_id kv Catalog model set | . | model_set_id cluster_id count ;; @in:model_set_id tbl! items | NAME MODE QUANTIZATION BACKEND SOURCE MODEL=@cat:_ | No matching model specs found. ;; @no:model_set_id hdr Catalog model sets listed. ;; @no:model_set_id tbl! items | ID NAME CATEGORIES SIZE=@csz:_ RELEASE_DATE | No catalog model sets matched the requested filters.
== models pd-modes :: - ;; @in:resolution hdr PD mode resolution completed. ;; @in:resolution kv PD mode resolution | resolution | mode vendor cluster_vendors=@jn:cluster_vendors candidate_vendors=@jn:candidate_vendors unresolved_code unresolved_reason ;; @in:resolution tbl resolution.options | NAME ELIGIBLE RECOMMENDED INELIGIBLE_CODE REASON=ineligible_reason | ;; @no:resolution hdr PD modes listed. ;; @no:resolution tbl! items | NAME DISPLAY_NAME BACKENDS=@jn:backends TRANSPORT PREFERRED VERSIONS=@bver:backend_versions | No PD modes matched the requested filters.
== config check :: Configuration check completed. ;; chk
== models restore-plan :: Restoration plan generated; no remote write. ;; rplan
== models benchmark :: - ;; bmk
== access show|access create :: +*Access info generated.|Access create dry-run preview. ;; ?kv Route | route | name id effective_name categories access_policy ready_targets bound_models=@bfm:bound_models/id:name:0 bound_providers=@bfm:bound_providers/provider_id:provider_name:1 ;; ?kv Preview | . | operation method=@planned_request.method|method path=@planned_request.path|path access_url name=@planned_request.payload.name scope=@planned_request.payload.scope allowed_model_names=@planned_request.payload.allowed_model_names expires_in=@planned_request.payload.expires_in save_key_to request_outcome ;; kv Route | route | name id effective_name categories access_policy ready_targets bound_models=@bfm:bound_models/id:name:0 bound_providers=@bfm:bound_providers/provider_id:provider_name:1 ;; kv Access | access | url=access_url model scope=@jn:scope api_key=@ak:_ ;; @nz:api_key kv API key | api_key | id name scope=@jn:scope allowed_model_names=@jn:allowed_model_names expires_at=@nvr:expires_at value saved_to ;; @nz:api_key say Store this secret securely; it cannot be retrieved later. ;; kv Snippets | snippets | openai.base_url=@openai.base_url openai.model=@openai.model openclaw.api_base_url=@openclaw.api_base_url openclaw.model_id=@openclaw.model_id endpoint_example.url=@endpoint_example.url ;; acc_curl
== capabilities :: !GPUStack capabilities. ;; say ;; kv Versions | versions | cli server ;; cap ;; @nz:backends.items bl Backends: | @bks:backends.items | * ;; @nz:collections bl Collections: | @cols:collections | *
== instances log-options :: Model instance log options retrieved. ;; ilo
== route-targets set-fallback :: *Updated route target fallback. ;; rtfb
== workers list|clusters list|gpu-devices list|api-keys list|backends list|backends catalog|route-targets list :: Items listed. ;; gl
"""
_K, _PREF, _LBL, _M, _SPECS, _EDROP = {}, {}, {}, {}, [], set()
for _ln in _CFG.strip().splitlines():
    _a, _, _b = _ln.partition("::")
    _b = _b.strip()
    if _ln.startswith("== "):
        _SPECS.append((_a[3:].strip().split("|"), [x.strip() for x in _b.split(";;")]))
    elif _a.startswith("k "):
        _K[_a[2:].strip()] = _b
    elif _a.startswith("m "):
        _M[_a[2:].strip()] = _b.replace("\\n", "\n")
    elif _a.startswith("pref "):
        _PREF[_a[5:].strip()] = _b
    elif _a.startswith("lbl "):
        _LBL.update(p.split("=", 1) for p in _b.split())
    elif _a.startswith("edrop "):
        _EDROP.update(_b.split())
_BMK_K = frozenset(_M["bmk_k"].split())


def _n(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _jn(v) -> str:
    if isinstance(v, dict):
        return ", ".join(f"{k}={_S(x)}" for k, x in v.items())
    return ", ".join(_S(x) for x in _L(v))


def _rows(xs) -> list[dict]:
    return [x for x in _L(xs) if isinstance(x, dict)]


def _tv(v, *, key: str | None = None) -> str:
    if key == "maintenance" and isinstance(v, dict):
        v = "enabled" if v.get("enabled") else "disabled"
    if isinstance(v, list):
        v = ",".join(str(i) for i in v)
    t = str(v).replace("\n", " ").replace("\r", " ")
    return "-" if v in (None, "") else terminal_text(t)


def _walk(obj, path: str, ext=None, default=None):
    if path.startswith("^"):
        obj, path = ext, path[1:]
    elif isinstance(ext, dict) and ext is not obj and path.split(".", 1)[0] in ext:
        obj = ext
    for part in path.split("."):
        if not isinstance(obj, dict) or part not in obj:
            return default
        obj = obj[part]
    return obj


def _safe_prov(v):
    if isinstance(v, list):
        return [_safe_prov(i) for i in v]
    if not isinstance(v, dict):
        return (
            C.scrub_log_text(v, preserve_url_locations=True)
            if isinstance(v, str)
            else v
        )
    san = C.scrub_inline_secrets(C.redact_sensitive_fields(v, drop_fields=_DROP))
    if isinstance(san, dict) and isinstance(ts := v.get("api_tokens"), list):
        hs = [e.get("hash") for e in _rows(ts)]
        san["api_tokens"] = [{"hash": h} for h in hs if isinstance(h, str) and h]
    return san


_VOPS = {
    "inst": lambda v: f"{_D(v).get('name')} (id={_S(_D(v).get('id'))})",
    "ids": lambda v: [i.get("id") for i in _rows(v)],
    "rids": lambda v: sorted({t.get("route_id") for t in _rows(v)}),
    "jn": lambda v: _jn(v) if isinstance(v, (list, dict)) else v,
    "sz": lambda v: (_B(v, include_bytes=False) or "-") if type(v) is int else v,
    "sec": lambda v: f"{v:.2f}s" if _n(v) else ("-" if v is not None else None),
    "len": lambda v: len(_L(v)),
    "cnt": lambda v: len(_rows(v)) or None,
    "cfg": lambda v: {k: x for k, x in _D(_safe_prov(_D(v))).items() if k != "type"},
    "lines": lambda v: [f"  {x}" for x in v.splitlines()] if type(v) is str else [],
    "pub": lambda v: (
        C.scrub_log_text(v, preserve_url_locations=True) if isinstance(v, str) else v
    ),
    "bver": lambda v: (
        ", ".join(f"{k}={','.join(map(str, _L(x)))}" for k, x in _D(v).items()) or "-"
    ),
    "hashes": lambda v: [
        h for e in _rows(v) if isinstance(h := e.get("hash"), str) and h
    ],
}
_COPS = {
    "nvr": lambda d, p, w: "never" if p in d and d[p] is None else d.get(p),
    "cat": lambda d, p, w: next((d[k] for k in _CATK if d.get(k) is not None), None),
    "flag": lambda d, p, w: p.split(":")[1 if w(p.split(":")[0]) else 2],
    "lst": lambda d, p, w: "[]" if (v := w(p)) == [] or (v is None and p in d) else v,
    "diff": lambda d, p, w: None if (v := w((t := p.split("/"))[0])) == w(t[1]) else v,
}


def _ev(obj, expr: str, ext=None):
    for alt in expr.split("|"):
        if alt.startswith("'"):
            return alt[1:].replace("~", " ")
        c, alt = (ext, alt[1:]) if alt.startswith("^") else (obj, alt)
        op, sep, p = alt.partition(":")
        if not sep:
            if (v := _walk(c, alt, ext)) is not None:
                return v
            continue
        if op in {"nv", "ne"}:
            v = _walk(c, p, ext)
            if v if op == "nv" else v not in (None, "", []):
                return v
            continue
        if op in _VOPS:
            return _VOPS[op](_walk(c, p, ext))
        d = _D(c)
        if op in _COPS:
            return _COPS[op](d, p, lambda x, _c=c: _walk(_c, x, ext))
        if op == "neq":
            k, _, b = p.partition(":")
            return None if (v := _walk(c, k, ext)) in (None, b) else v
        if op == "obs":
            out = []
            for it in _rows(_walk(c, p, ext)):
                g = _D(it.get("generation"))
                iid, nm = _S(g.get("id")), g.get("name")
                ps = [f"id={iid}"] if nm else []
                for a, b in (("worker_id", "worker_id"), ("restarts", "restart_count")):
                    if g.get(b) is not None:
                        ps.append(f"{a}={_S(g[b])}")
                mps = f" ({', '.join(ps)})" if ps else ""
                st = _S(it.get("status") or "unknown")
                out.append(f"{nm or f'instance {iid}'}{mps}: status={st}")
            return out
        if op == "mres":
            rec, out = _D(ext).get("recommended_candidate_id"), []
            for i in _rows(_walk(c, p, ext)):
                rc = " (recommended)" if _S(i.get("candidate_id")) == rec else ""
                sr, cf = _S(i.get("source")), _S(i.get("confidence"))
                nm, cid = _S(i.get("display_name")), _S(i.get("candidate_id"))
                out.append(f"{nm} [{cid}] source={sr} confidence={cf}{rc}")
            return out
        if op == "tree":
            out, stk = [], [(_D(_walk(c, p, ext)), 0)]
            while stk:
                nd, dp = stk.pop()
                if nd and dp <= 16:
                    hd = f"{'  ' * dp}- {_S(nd.get('layer'))}: {_S(nd.get('name'))}"
                    ws, gs = _S(nd.get("workers")), _S(nd.get("gpus"))
                    fg = _S(nd.get("free_gpus"))
                    out.append(f"{hd} (workers={ws}, gpus={gs}, free_gpus={fg})")
                    stk.extend((x, dp + 1) for x in reversed(_rows(nd.get("children"))))
            return out
        if op == "bfm":
            kp, _, args = p.partition("/")
            ik, nk, ov = args.split(":")
            ps = []
            for it in _rows(_walk(c, kp, ext)):
                nm, iid, om = it.get(nk), it.get(ik), it.get("overridden_model_name")
                if nm or iid is not None:
                    lb = f"id={iid}"
                    b = f"{nm} ({lb})" if nm and iid is not None else str(nm or lb)
                    ps.append(b + (f"->{om}" if ov == "1" and om else ""))
            return ", ".join(ps) or None
        if op == "fu":
            rc, act = d.get("referenced_model_count"), d.get("active_reference_count")
            if d.get("reference_status") == "unknown" or rc is None:
                return "unknown"
            nms = ",".join(str(x.get("name")) for x in _L(d.get("referenced_by")))
            st = ("active" if act else "stopped") + (f":{nms}" if nms else "")
            return st if (rc or act) else "unreferenced"
        if op == "msum":
            ms = _rows(_walk(c, p, ext))
            nms = [str(m["name"]) for m in ms if m.get("name")]
            if not ms or not nms:
                return f"{len(ms)}" if ms else "-"
            sfx = f" (+{len(nms) - 3})" if len(nms) > 3 else ""
            return f"{', '.join(nms[:3])}{sfx}"
        if op == "pair":
            a, _, bs = p.partition("/")
            b, _, sf = bs.partition("~")
            return f"{_walk(c, a, ext)}/{_walk(c, b, ext)}{f' {sf}' if sf else ''}"
        if op == "rng":
            lk, _, rk = p.partition("/")
            ls = [v for x in lk.split(",") if (v := _walk(c, x, ext)) is not None]
            rs = [v for x in rk.split(",") if (v := _walk(c, x, ext)) is not None]
            br, ar = ls[0] if ls else None, rs[0] if rs else None
            return f"{br} -> {ar}" if br is not None and ar is not None else ar
        if op == "san":
            raw = d.get("payload") if "payload" in d else d.get("body")
            if raw is None:
                return None
            s1 = C.redact_sensitive_fields(raw)
            s2 = C.redact_url_credentials(s1, preserve_locations=True)
            return C.scrub_inline_secrets(s2, preserve_url_locations=True) or None
        if op == "bks":
            return [
                f"{_S(b.get('name'))} {_S(b.get('version'))}"
                f" ({_tv(b.get('source'))}, {'enabled' if b.get('enabled') else 'disabled'})"
                for b in _rows(_walk(c, p, ext))
            ]
        if op == "cols":
            cs = []
            for nm, e in _D(_walk(c, p, ext)).items():
                ed = _D(e)
                cn = f" ({ed['count']})" if isinstance(ed.get("count"), int) else ""
                cs.append(f"{nm}: {_S(ed.get('status'))}{cn}")
            return cs
        if op == "tc":
            t, ts = d.get("api_token_count"), _rows(d.get("api_tokens"))
            return t if type(t) is int else sum(1 for e in ts if e.get("hash"))
        if op == "ak":
            kv = d.get("api_key") or _walk(c, "^api_key.value", ext)
            return _S(kv) if kv else "not included"
        sz, unit = d.get("size"), d.get("size_unit") or ""
        sv = f"{sz:g}" if _n(sz) else str(sz)
        return "-" if sz is None or isinstance(sz, bool) else f"{sv}{unit}"
    return None


def _pick(obj, keys: str, ext=None) -> list[tuple[str, object]]:
    out = []
    for tok in _K.get(keys, keys).split():
        lb, sep, key = tok.partition("=")
        sk = key if sep else lb
        v = _ev(obj, sk[1:], ext) if sk.startswith("@") else _D(obj).get(sk)
        lbl = lb if sep or not sk.startswith("@") else sk[1:]
        out.append((lbl.replace("~", " "), v))
    return out


def _kv(s, t: str, obj, k: str, ext=None, m=False, rest=False) -> None:
    if k == "*":
        return _KV(s, t, list(_D(obj).items()), multiline=m)
    if not rest:
        return _KV(s, t, _pick(obj, k, ext), multiline=m)
    if obj:
        ks = _K.get(k, k).split()
        rows = [(x, obj.get(x)) for x in ks]
        rows.extend((x, v) for x, v in obj.items() if x not in set(ks))
        _KV(s, t, rows, multiline=m)


def _tbl(s, hdrs: str, rows: list, p: str = "ID", h: str = "") -> None:
    if h:
        _H(s, h)
    R.write_table(s, tuple(hdrs.split()), rows, protect_columns=tuple(p.split()))


def _mtbl(s, spec: str, rows: list[dict], h: str = "") -> None:
    if h:
        _H(s, h)
    cols = []
    for tok in spec.split():
        opt = tok.startswith("?")
        a, _, b = (tok[1:] if opt else tok).partition("=")
        src = b or a.lower()
        vs = [_ev(r, src[1:]) if src.startswith("@") else r.get(src) for r in rows]
        if not opt or any(v not in (None, "", [], ()) for v in vs):
            cols.append((a.replace("~", " "), src))
    body = []
    for r in rows:
        row = []
        for _, k in cols:
            v = _ev(r, k[1:]) if k.startswith("@") else _walk(r, k, default=_MISS)
            row.append(_tv(None if v is _MISS else v, key=k))
        body.append(row)
    R.write_table(s, tuple(lb for lb, _ in cols), body)


def _bl(s, hdr: str, src, pat: str = "*", empty: str = "", pfx: str = "- ") -> None:
    if isinstance(src, dict):
        items = [f"{k}: {_S(v)}" for k, v in src.items()]
    else:
        if not (raw := _L(src)):
            return _W(s, empty) if empty else None
        if pat == "*":
            items = [_S(x) for x in raw]
        elif pat == "*next":
            acts = [(_D(a).get("action"), _D(a).get("command")) for a in raw]
            items = [f"Next ({ac}): {cm}" for ac, cm in acts if cm]
        else:
            items = [
                re.sub(r"\{([^}]+)\}", lambda m, x=it: _S(_ev(_D(x), m.group(1))), pat)
                for it in raw
            ]
    if items:
        if hdr:
            _H(s, hdr)
        for it in items:
            _W(s, f"{pfx}{it}")


def render_instance_table(stream, rows: list[dict]) -> None:
    """Render a compact table of model instance records."""
    _mtbl(stream, _M["inst_sp"], rows)


def print_change_summary_fields(stream, fields: list[dict]) -> None:
    """Render structured field diffs for change plans and model updates."""
    for ent in fields:
        nm, bv, av = _S(ent.get("field")), ent.get("before"), ent.get("after")
        if not ent.get("changed"):
            _W(stream, f"- {nm}: unchanged (value already matched)")
            continue
        if ent.get("values_projected"):
            rk, ak = _L(ent.get("removed_keys")), _L(ent.get("added_keys"))
            ck = _L(ent.get("changed_keys"))
            ps_k = ((rk, "removed"), (ak, "added"), (ck, "updated"))
            sfx_k = "".join(f", {len(x)} {w}" for x, w in ps_k if x)
            _W(stream, f"- {nm}: changed (full values hidden{sfx_k})")
            for x in rk:
                _W(stream, f"    removed: {_tv(x)}")
            for x in ak:
                _W(stream, f"    added: {_tv(x)} (value hidden)")
            for x in ck:
                _W(stream, f"    updated: {_tv(x)} (value hidden)")
            continue
        rem, add = _L(ent.get("removed")), _L(ent.get("added"))
        ok_av = isinstance(bv, dict) and isinstance(av, (dict, type(None)))
        is_d = isinstance(av, dict) if bv is None else ok_av
        bm, am = (_D(bv), _D(av)) if is_d else ({}, {})
        upd = [k for k in am if k in bm and bm[k] != am[k]] if is_d else []
        if not (is_d or rem or add):
            _W(stream, f"- {nm}: {_tv(bv)} -> {_tv(av)}")
            continue
        ps = ((rem, "removed"), (add, "added"), (upd, "updated"))
        sfx = "".join(f", {len(x)} {w}" for x, w in ps if x)
        n = len(am) if is_d else len(_L(av))
        _W(stream, f"- {nm}: replaced ({n} entries){sfx}")
        for x in rem:
            _W(stream, f"    removed: {_tv(x)}")
        for x in add:
            val = f"{_tv(x)}={_tv(am.get(x))}" if is_d else _tv(x)
            _W(stream, f"    added: {val}")
        for x in upd:
            _W(stream, f"    {_tv(x)}: {_tv(bm[x])} -> {_tv(am[x])}")


def print_log_analysis_section(stream, analysis: dict) -> None:
    """Render probable causes and evidence extracted from fetched log samples."""
    if not analysis:
        return
    _H(stream, "Analysis:")
    _W(stream, f"- status: {_S(analysis.get('status'))}")
    sc = _D(analysis.get("scope"))
    if sc.get("basis") == "unfiltered_sample":
        _W(stream, _M["scope"].format(_S(sc.get("total_line_count"))))
    if causes := _rows(analysis.get("probable_causes")):
        _H(stream, "Probable causes:")
        for c in causes:
            _W(stream, f"- {_S(c.get('code'))} (confidence={_S(c.get('confidence'))})")
            for ev in _rows(c.get("evidence")):
                if txt := ev.get("text"):
                    src = ev.get("source") or "evidence"
                    _W(stream, f"  evidence[{src}]: {_S(txt)}")
    _bl(
        stream,
        "Suggested actions:",
        [a for a in _L(analysis.get("suggested_actions")) if a],
    )


def print_failure_log_tail(stream, diagnostics: dict) -> None:
    """Render a bounded tail of failed instance logs or log-unavailable notices."""
    ld = _D(diagnostics.get("logs"))
    if isinstance(raw := ld.get("text"), str) and raw:
        lines = raw.splitlines()
        enc = "\n".join(lines[-50:]).encode("utf-8")
        tr = " [truncated]:" if len(lines) > 50 or len(enc) > 16384 else ":"
        iid = _D(diagnostics.get("selected_instance")).get("id")
        _W(stream, f"Recent logs (instance {iid}){tr}")
        _W(stream, terminal_text(enc[-16384:].decode("utf-8", errors="ignore")))
        return
    if "unavailable" in (diagnostics.get("status"), ld.get("status")):
        src = diagnostics if diagnostics.get("status") == "unavailable" else ld
        rsn = _D(src.get("reason"))
        msg = rsn.get("message") or rsn.get("code") or "not observed"
        _W(stream, f"Logs unavailable: {msg}")
        for cand in _L(_D(rsn.get("details")).get("instances")):
            _W(stream, f"- instance {_D(cand).get('id')}; select with --instance-id")


def print_config_check_sections(stream, data: dict) -> None:
    """Render profile summary and diagnostic check rows for config check."""
    prof = _D(data.get("profile"))
    srcs = _D(prof.get("sources"))
    s_str = ", ".join(f"{k}={_S(v)}" for k, v in srcs.items()) if srcs else None
    ex = {"h": data.get("healthy"), "ro": data.get("read_only"), "s": s_str}
    ex["i"] = data.get("inference_request_count")
    _kv(stream, "Profile", prof, "cfg_p", ex)
    if not (checks := _rows(data.get("checks"))):
        return
    trows = []
    for it in checks:
        det, sv = str(it.get("detail") or "-"), it.get("server_version")
        lm, vc = it.get("latency_ms"), it.get("visible_clusters")
        exl = [f"version={sv}"] if sv is not None and str(sv) not in det else []
        if _n(lm) and "ms" not in det:
            exl.append(f"latency={lm:.1f}ms")
        if type(vc) is int and "cluster" not in det.lower():
            exl.append(f"visible_clusters={vc}")
        if exl:
            det = f"{det} ({', '.join(exl)})" if det != "-" else ", ".join(exl)
        trows.append([_tv(it.get("name")), _tv(it.get("status")), _tv(det)])
    _tbl(stream, "CHECK STATUS DETAIL", trows, "CHECK STATUS", "Checks:")
    for c in checks:
        if c.get("status") == "skipped":
            continue
        if c.get("name") == "server_probes":
            _kv(stream, "Server probes", c, "status healthz readyz version git_commit")
        elif c.get("name") == "tenant_scope":
            pr, orgs = _D(c.get("principal")), c.get("organizations")
            u, pid = pr.get("username"), pr.get("id")
            fb = f"id={pid}" if pid is not None else "unknown"
            pstr = f"{u} (id={pid})" if u and pid is not None else str(u or fb)
            ostr = "unknown"
            if isinstance(orgs, list):
                ops = []
                for o in _rows(orgs):
                    oi, nm = o.get("id"), o.get("name")
                    if oi is not None or nm:
                        oi_s = oi if oi is not None else nm
                        lb = f"{oi}:{nm}" if oi is not None and nm else str(oi_s)
                        ops.append(f"{lb} ({o['role']})" if o.get("role") else lb)
                ostr = ", ".join(ops) or "none"
            adm = pr.get("is_admin") if type(pr.get("is_admin")) is bool else None
            ex = {"pr": pstr, "adm": adm, "orgs": ostr}
            _kv(stream, "Tenant scope", c, "cfg_t", ex)


def _clm(cl: dict) -> str | None:
    ps = [f"{k}={st}" for k in ("ram", "vram") if (st := _B(cl.get(k)))]
    vpr = _D(cl.get("vram_per_replica"))
    if vp := ", ".join(f"{k}:{st}" for k, v in vpr.items() if (st := _B(v))):
        ps.append(f"vram_per_replica=({vp})")
    return ", ".join(ps) or None


def print_pretty_evaluation(payload: dict, *, stream) -> None:
    """Render a Server deployment evaluation report."""
    s, d = stream, _D(payload.get("data"))
    ev = _D(d.get("evaluation"))
    req = _D(d.get("request")) or _D(ev.get("request"))
    res = _D(d.get("result")) or _D(ev.get("result"))
    ctx = _D(d.get("context")) or _D(ev.get("context"))
    fresh = _D(d.get("freshness")) or _D(ev.get("freshness"))
    _W(s, payload.get("summary") or "Model evaluation")
    _W(s, _M["eval"])
    sv = d.get("status")
    vk = "status" if not payload.get("ok") or sv == "unknown" else "verdict"
    ci = d["cluster_id"] if d.get("cluster_id") is not None else req.get("cluster_id")
    cp = res.get("compatible") if "compatible" in res else d.get("compatible")
    rn = d.get("reason") or res.get("reason") or res.get("error_message")
    cn = d.get("cluster_name") or req.get("cluster_name") or ctx.get("cluster_name")
    aex = {"sv": sv, "cp": cp, "rn": rn, "ci": ci, "cn": cn, "cx": ctx, "fr": fresh}
    _kv(s, "Assessment", d, f"{vk}=@sv {_K['ev_ak']}", aex, True)
    _KV(s, "Submitted request", list(req.items()), multiline=True)
    rc_s = _clm(_D(res.get("resource_claim")))
    by_r = _D(res.get("resource_claim_by_cluster_id"))
    dem = [("resource_claim", rc_s)] if rc_s else []
    dem += [(f"cluster_{cid}", cs) for cid, e in by_r.items() if (cs := _clm(_D(e)))]
    _KV(s, "Resource demand", dem)
    by_c = _D(res.get("role_resource_demands_by_cluster_id"))
    if tr := [{**r, "cid": c} for c, its in by_c.items() for r in _rows(its)]:
        sp = "CLUSTER=cid ROLE REPLICAS PLACEABLE RAM=@sz:ram VRAM=@sz:vram"
        _mtbl(s, sp, tr, "Role resource demands:")
    elif rcl := _rows(res.get("role_resource_claims")):
        _mtbl(
            s, "ROLE REPLICAS RAM=@sz:ram VRAM=@sz:vram", rcl, "Role resource claims:"
        )
    res_rows = [(k, v) for k, v in res.items() if k not in _EDROP]
    _KV(s, "Server result (defaults are proposals)", res_rows, multiline=True)
    if len(rl := _rows(d.get("results"))) > 1:
        sr = []
        for idx, ent in enumerate(rl, 1):
            cl = _D(ent.get("resource_claim"))
            ks = ("compatibility_messages", "scheduling_messages")
            ms = [str(m) for k in ks for m in _L(ent.get(k)) if m]
            if em := ent.get("error_message"):
                ms.insert(0, str(em))
            ec = "compatible" if ent.get("compatible") is True else "incompatible"
            vd = "error" if ent.get("error") is True else ec
            rm, vr = _ev(cl, "sz:ram") or "-", _ev(cl, "sz:vram") or "-"
            sr.append([f"#{idx}", vd, rm, vr, "; ".join(ms) or "-"])
        sp = "SPEC VERDICT RAM VRAM MESSAGE"
        _tbl(s, sp, sr, "SPEC VERDICT", "Per-spec results:")
    if raw_b := _L(d.get("blockers")):
        if all(isinstance(x, dict) for x in raw_b):
            _IS(s, "Blockers", raw_b)
        else:
            bls = []
            for x in raw_b:
                if isinstance(x, dict):
                    px = f"[{x['code']}] " if x.get("code") else ""
                    bls.append(px + str(x.get("message", "Blocked.")))
                elif x not in (None, ""):
                    bls.append(_S(x))
            _bl(s, "Blockers:", bls)
    hints = []
    for f in ("next", "next_actions", "suggested_commands"):
        raw = d.get(f)
        for it in [raw] if isinstance(raw, str) else _L(raw):
            if isinstance(it, str) and it.strip():
                hints.append(it.strip())
            elif isinstance(it, dict):
                c, ds = it.get("command"), it.get("description")
                if isinstance(c, str) and c.strip():
                    hints.append(f"{c.strip()} ({ds})" if ds else c.strip())
                elif isinstance(ds, str) and ds.strip():
                    hints.append(ds.strip())
    _bl(s, "Next:", hints)
    _IS(s, "Errors", payload.get("errors"))
    _IS(s, "Warnings", payload.get("warnings"))


def _fmt_diff_val(v, unit: str, *, signed: bool = False) -> str:
    if not _n(v):
        return "-"
    fv, sg = float(v), ("+" if signed else "")
    if unit == "seconds":
        return f"{fv:{sg}.3f}s"
    if unit == "tokens/second":
        return f"{fv:{sg}.2f} tok/s"
    if unit == "ratio":
        return f"{fv * 100.0:{sg}.1f}pp" if signed else f"{fv:.1%}"
    return f"{fv:{sg}.3f}"


def _print_baseline_diff(s, bdiff: dict) -> None:
    if not bdiff:
        return
    mm = _L(bdiff.get("workload_mismatches"))
    unk = _L(bdiff.get("workload_unknown_fields"))
    emm = _L(bdiff.get("execution_mismatches"))
    wm = bdiff.get("workload_matched")
    ec = bdiff.get("execution_complete")
    kv_rows = [
        ("mode", bdiff.get("mode")),
        ("baseline_id", bdiff.get("baseline_id")),
        ("baseline_file", bdiff.get("baseline_file")),
        ("workload_matched", "unknown" if wm is None else wm),
        ("workload_mismatches", (", ".join(_S(x) for x in mm) or None)),
        ("workload_unknown_fields", (", ".join(_S(x) for x in unk) or None)),
        ("execution_complete", ec),
        ("execution_mismatches", (", ".join(_S(x) for x in emm) or None)),
    ]
    _KV(s, "Baseline comparison", kv_rows)
    is_tr = bdiff.get("mode") == "trials"
    trows = []
    for mk, raw_m in _D(bdiff.get("metrics")).items():
        md = _D(raw_m)
        bv, cv = md.get("baseline"), md.get("candidate")
        if not (_n(bv) or _n(cv)):
            continue
        u = str(md.get("unit") or "")
        dv, pv = md.get("delta"), md.get("pct_change")
        pct_s = f"{float(pv):+.1f}%" if _n(pv) else "-"
        row = [
            mk,
            _fmt_diff_val(bv, u),
            _fmt_diff_val(cv, u),
            _fmt_diff_val(dv, u, signed=True),
            pct_s,
        ]
        if is_tr:
            ov = md.get("range_overlap")
            row.append("yes" if ov is True else ("no" if ov is False else "-"))
        trows.append(row)
    if trows:
        hdrs = "METRIC BASELINE CANDIDATE DELTA PCT_CHANGE" + (
            " OVERLAP" if is_tr else ""
        )
        _tbl(s, hdrs, trows, "METRIC")


def print_pretty_trials(payload: dict, *, stream) -> None:
    """Render repeated benchmark trial summaries and per-trial metrics."""
    s, d = stream, _D(payload.get("data"))
    ident, outc = _D(d.get("identity")), _D(d.get("outcomes"))
    ok_ks = ("planned", "succeeded", "failed")
    ops = [f"{k}={_S(outc[k])}" for k in ok_ks if outc.get(k) is not None]
    if _n(sr := outc.get("success_rate")):
        ops.append(f"success_rate={sr:.1%}")
    el, ms_d = d.get("elapsed_seconds"), _D(d.get("metric_scope"))
    msp = [f"{k}={_S(v)}" for k, v in ms_d.items() if v not in (None, "")]
    rn = d.get("route_name") or ident.get("effective_name") or ident.get("route_name")
    el_s = f"{el:.2f}s" if _n(el) else el
    ext = {
        "rn": rn,
        "cp": _D(d.get("workload")).get("cache_policy"),
        "out": ", ".join(ops) or None,
        "ms": ", ".join(msp) or None,
        "el": el_s,
    }
    _W(s, payload.get("summary") or "Repeated benchmark trials")
    _kv(s, "Trial evidence", d, "tr_ev", ext)
    _kv(s, "Environment", _D(d.get("environment")), "tr_en", m=True, rest=True)
    if trials := _rows(d.get("trials")):
        sh_st = any(
            t.get("status") or _D(t.get("benchmark")).get("run_status") for t in trials
        )
        m_rows, ttfts, lats, tpss = [], [], [], []
        tpots, itls, in_tpss = [], [], []
        for idx, t in enumerate(trials):
            ov, b = t.get("ordinal"), (_D(t.get("benchmark")) or t)
            lbl = f"#{ov + 1}" if type(ov) is int else f"#{idx + 1}"
            cnt, met = _D(b.get("counts")), _D(b.get("metrics"))
            ttft, lat = _D(met.get("ttft_seconds")), _D(met.get("latency_seconds"))
            rfb = met.get("tokens_per_second")
            c1, c2 = (
                met.get("overall_output_tokens_per_second"),
                _D(met.get("request_output_tokens_per_second")).get("p50"),
            )
            c3 = rfb.get("p50") if isinstance(rfb, dict) else rfb
            tps = c1 if _n(c1) else None
            row_tps = (
                tps if tps is not None else next((v for v in (c2, c3) if _n(v)), None)
            )
            for val, dst in (
                (ttft.get("p50"), ttfts),
                (lat.get("p50"), lats),
                (tps, tpss),
                (_D(met.get("tpot_seconds")).get("p50"), tpots),
                (_D(met.get("itl_seconds")).get("p50"), itls),
                (met.get("overall_input_tokens_per_second"), in_tpss),
            ):
                if _n(val):
                    dst.append(float(val))
            pn = cnt.get("planned")
            sc = f"{cnt.get('succeeded')}/{pn}" if pn is not None else "-"
            durs = []
            for sd, mr, fd in (
                (ttft, "ttft_ms", "p50"),
                (lat, "e2e_latency_ms", "p50"),
                (lat, "e2e_latency_ms", "p99"),
            ):
                if _n(v := sd.get(fd)):
                    durs.append(f"{v:.3f}s")
                elif isinstance(md := met.get(mr), dict) and _n(v := md.get(fd)):
                    durs.append(f"{v:.2f}ms")
                else:
                    durs.append("-")
            sr_s = f"{sr_v:.1%}" if _n(sr_v := met.get("success_rate")) else "-"
            row = [lbl, sc, *durs, f"{row_tps:.2f}" if _n(row_tps) else "-", sr_s]
            if sh_st:
                row.insert(1, str(t.get("status") or b.get("run_status") or "-"))
            m_rows.append(row)
        hdrs = _M["tr_h"].replace(" ", " STATUS ", 1) if sh_st else _M["tr_h"]
        _tbl(s, hdrs, m_rows, "TRIAL STATUS" if sh_st else "TRIAL", "Trial metrics:")
        for vals, k, fmt in (
            (ttfts, "mean_ttft_p50", "{:.3f}s"),
            (tpots, "mean_tpot_p50", "{:.3f}s"),
            (itls, "mean_itl_p50", "{:.3f}s"),
            (lats, "mean_latency_p50", "{:.3f}s"),
            (in_tpss, "mean_input_tokens_per_second", "{:.2f} tokens/second"),
            (tpss, "mean_output_tokens_per_second", "{:.2f} tokens/second"),
        ):
            if vals:
                _W(s, f"- {k}: {fmt.format(sum(vals) / len(vals))}")
    if comp := _D(d.get("comparison")):
        rr = comp.get("reasons")
        rs_s = _jn(rr) if isinstance(rr, list) else rr
        rows = [("status", comp.get("status")), ("reasons", rs_s)]
        rows.extend(
            (k, v)
            for k, v in comp.items()
            if k not in {"status", "reasons", "baseline_diff"}
        )
        _KV(s, "Comparison", rows)
        _print_baseline_diff(s, _D(comp.get("baseline_diff")))
    _IS(s, "Errors", payload.get("errors"))
    _IS(s, "Warnings", payload.get("warnings"))


def print_pretty_benchmark(payload: dict, *, stream) -> None:
    """Render single-run benchmark counts and latency/throughput percentiles."""
    s, d = stream, _D(payload.get("data"))
    rd = _D(d.get("route"))
    rn = d.get("route_name") or rd.get("route_name") or rd.get("requested_route")
    eff = rd.get("effective_model_name")
    _W(s, payload.get("summary") or "Benchmark report")
    rk = _pick(d, "bm_rk", {"rn": rn, "em": eff if eff != rn else None})
    rk.append(("cache_policy", _D(d.get("load")).get("cache_policy")))
    rk += list(_D(d.get("counts")).items())
    rk += _pick(d, "result_file remote_consumption_unknown")
    _KV(s, "Run result", rk)
    sps = _K["bm_sp"]
    rt_ks = (
        "overall_output_tokens_per_second",
        "overall_input_tokens_per_second",
        "success_rate",
        "truncation_rate",
    )
    mks = {x.split(":")[0] for x in sps.split()} | set(rt_ks)
    if metrics := _D(d.get("metrics")) or {k: d[k] for k in mks if k in d}:
        mrows, sc = [], []
        for mk, du, dps in (item.split(":") for item in sps.split()):
            if isinstance(obj := metrics.get(mk), dict) and obj:
                u = str(obj.get("unit") or du)
                pr = 3 if u == "seconds" else int(dps)
                ps = [
                    f"{v:.{pr}f}" if _n(v := obj.get(x)) else "-"
                    for x in ("p50", "p90", "p99")
                ]
                mrows.append([mk, *ps, u])
            elif _n(obj):
                sc.append((mk, f"{float(obj):.2f} {du}"))
        for k, fmt in zip(
            rt_ks,
            ("{:.2f} tokens/second", "{:.2f} tokens/second", "{:.1%}", "{:.1%}"),
            strict=True,
        ):
            if _n(r := metrics.get(k)):
                sc.append((k, fmt.format(r)))
        if mrows or sc:
            _H(s, "Metrics:")
            if mrows:
                _tbl(s, "METRIC P50 P90 P99 UNIT", mrows, "METRIC")
            for k, v in sc:
                _W(s, f"- {k}: {v}")
    _print_baseline_diff(s, _D(_D(d.get("comparison")).get("baseline_diff")))
    _IS(s, "Errors", payload.get("errors"))
    _IS(s, "Warnings", payload.get("warnings"))


def _h_status(p: dict, *, stream) -> None:
    s, d = stream, _D(p.get("data"))
    if not d:
        _W(s, p.get("summary") or "GPUStack fleet status.")
        return _IS(s, "Warnings", p.get("warnings"))
    ident, flt, dim = _D(d.get("identity")), _D(d.get("filters")), "\x1b[2m"
    cl, wk, gp_d, md, rt = (
        _D(d.get(k)) for k in ("clusters", "workers", "gpus", "models", "routes")
    )
    h = d.get("healthy")
    hlbl = "healthy" if h is True else ("unhealthy" if h is False else "unknown")
    oi, ci = ident.get("organization_id"), flt.get("cluster_id")
    ctx = [
        x
        for x in (ident.get("server_url"), f"org={oi}" if oi is not None else None)
        if x
    ]
    if ci is not None:
        ctx.append(f"cluster_id={ci}")
    bm = {
        True: ("✓", "Fleet healthy", "healthy"),
        False: ("✗", "Fleet unhealthy", "unhealthy"),
    }
    ic, hl, ck = bm.get(
        h if type(h) is bool else None, ("?", "Fleet status unknown", "unknown")
    )
    ctxs = R.ansi_wrap(s, f" ({', '.join(ctx)})", dim) if ctx else ""
    s.write(f"{R.style_status_token(s, f'{ic} {hl}', key=ck)}{ctxs}\n")

    def rtxt(obj: dict, is_rt: bool = False, ex: str = "") -> str:
        if obj.get("observed") is False:
            return "unavailable"
        ps = [f"{obj[k]} {k}" for k in ex.split() if obj.get(k)]
        if is_rt and obj.get("scope") == "tenant":
            ps.append("tenant scope")
        base = f"{obj.get('ready', 0)}/{obj.get('count', 0)} ready"
        return f"{base} ({', '.join(ps)})" if ps else base

    if gp_d.get("observed") is False:
        gtxt = "unavailable"
    else:
        vs = ", ".join(f"{k}={n}" for k, n in sorted(_D(gp_d.get("vendors")).items()))
        gp = [f"{gp_d.get('count', 0)} total" + (f" ({vs})" if vs else "")]
        u, t = gp_d.get("memory_used_bytes"), gp_d.get("memory_total_bytes")
        al, gb = gp_d.get("memory_allocated_bytes"), 1024**3
        if isinstance(t, int) and t >= 0:
            pct = f" ({u / t * 100.0:.1f}%)" if t > 0 else ""
            ts, ok_u = f"{t / gb:.1f}", isinstance(u, int) and u >= 0
            vp = f"{u / gb:.1f}/{ts} GiB{pct}" if ok_u else f"{ts} GiB total"
            ap = (
                f", {al / gb:.1f} GiB allocated"
                if isinstance(al, int) and al >= 0
                else ""
            )
            gp.append(f"VRAM {vp}{ap}")
        if _n(avg := gp_d.get("avg_utilization_rate")):
            gp.append(f"avg util {avg:.1f}%")
        gtxt = " · ".join(gp)
    _W(s)
    _H(s, "Overview:")
    ov = (
        ("health", hlbl),
        ("clusters", rtxt(cl)),
        ("workers", rtxt(wk, False, "maintenance unhealthy")),
        ("gpus", gtxt),
        ("models", rtxt(md, False, "stopped not_ready")),
        ("routes", rtxt(rt, True, "stopped not_ready")),
    )
    for k, val in ov:
        if val not in (None, ""):
            st_k = k == "health" or val == "unavailable"
            ren = R.style_status_token(s, val) if st_k else terminal_text(val)
            s.write(f"  {R.ansi_wrap(s, f'{k}:', dim)} {ren}\n")
    if c_items := _rows(cl.get("items")):
        _W(s)
        rows = []
        for c in c_items:
            rw, wn = c.get("ready_workers"), c.get("workers")
            w_s = f"{rw}/{wn}" if type(rw) is int and type(wn) is int else wn
            rows.append({**c, "workers": w_s})
        _mtbl(s, _M["st_h"], rows, "Clusters:")
    if attn := _rows(d.get("attention")):
        _W(s)
        _H(s, "Attention needed:")
        for it in attn[:10]:
            kd, iid = _S(it.get("kind") or "resource"), it.get("id")
            ps = [_S(it.get("state") or "unknown")]
            if kd == "model" and it.get("replicas") is not None:
                ps.append(f"{it.get('ready_replicas')}/{it.get('replicas')} replicas")
            elif kd == "route" and it.get("targets") is not None:
                ps.append(f"{it.get('ready_targets')}/{it.get('targets')} targets")
            if isinstance(msg := it.get("state_message"), str) and msg.strip():
                sh = " ".join(msg.split())
                ps.append(sh[:117] + "..." if len(sh) > 120 else sh)
            id_s = f" (id={iid})" if iid is not None else ""
            _W(
                s,
                f"- [{kd}] {_S(it.get('name') or iid or 'unknown')}{id_s}: {'; '.join(ps)}",
            )
        if len(attn) > 10:
            _W(s, _M["attn"].format(len(attn) - 10))
    if any(_D(w) for w in _L(p.get("warnings"))):
        _W(s)
    _IS(s, "Warnings", p.get("warnings"))


def _h_plan(p: dict, *, stream, inc: bool = True) -> None:
    s, d = stream, _D(p.get("data"))
    if d.get("plan_kind") == "deployment":
        R.write_server_plan_review(s, d)
    else:
        if inc:
            _W(s, p.get("summary") or "Model change plan generated.")
        cb, ca = d.get("configuration_before"), d.get("configuration_after")
        has_p, csum, sline = isinstance(cb, dict) or isinstance(ca, dict), None, None
        if has_p:
            bc, ac = _D(cb), _D(ca)
            chg = list(_D(d.get("changes")).keys())
            chg = chg or [k for k in ac if bc.get(k) != ac.get(k)]
            csum = V.summarize_update_changes(bc, ac, changed_fields=chg)
            if chg or d.get("status") == "no_changes":
                sline = V.describe_update_changes(csum)
        rev = _pick(d, "plan_id plan_hash plan_kind status expires_at")
        if sline is not None:
            rev.append(("change_summary", sline))
        elif not has_p and d.get("changes"):
            rev.append(("changes", d.get("changes")))
        _KV(s, "Reviewed change", rev)
        if tgt := _D(d.get("target_identity")):
            _KV(s, "Target identity", _pick(tgt, "rt_id"))
        if sfields := (_rows(csum.get("fields")) if csum is not None else []):
            _H(s, "Changes:")
            print_change_summary_fields(s, sfields)
        eff, imp = _D(d.get("change_effect")), _D(d.get("change_impact"))
        if eff or imp:
            rts, tgts = _rows(imp.get("routes")), _L(imp.get("targets"))
            rs = []
            for r in rts:
                rn = r.get("effective_name") or r.get("name")
                rs.append(f"{rn} (id={_S(r.get('id'))})")
            ix = {"ce": eff.get("category"), "aff": ", ".join(rs) or None}
            ix["rt"] = len(tgts) if tgts else None
            _kv(s, "Change impact", eff, "pl_imp", ix)
        if fu := _D(d.get("follow_up")):
            rv = _D(fu.get("runtime_verification"))
            uns = ", ".join(_S(x) for x in _L(rv.get("unsupported_fields"))) or None
            _kv(s, "Follow-up", fu, "pl_fu", {"rv": rv.get("status"), "uns": uns})
    _kv(s, "Saved plan", _D(p.get("meta")), "plan_file")
    _IS(s, "Warnings", p.get("warnings"))


def _op_cap(s, raw_d: dict) -> None:
    caps = _D(_D(raw_d.get("environment")).get("capabilities"))
    if _D(raw_d.get("scope")).get("local"):
        _W(s, _M["cap1"])
        for ent in _L(_D(caps.get("cli")).get("commands")):
            rsn = _D(ent.get("execution_restriction")).get("reason")
            rs = f" [blocked: {rsn}]" if rsn else ""
            _W(s, f"- {ent['command']}: {ent['description']}{rs}")
            if "options" not in ent and "side_effect" not in ent:
                continue
            if se := _D(ent.get("side_effect")):
                ks = ("effect", "confirmation", "requires_settings")
                ef, cf, rq_s = (_S(se.get(k)) for k in ks)
                msg = f"effect={ef}, confirmation={cf}, requires_settings={rq_s}"
                _W(s, f"  side_effect: {msg}")
            opts, sc_d = _rows(ent.get("options")), _D(ent.get("arguments_schema"))
            if not opts and (ps := _D(sc_d.get("properties"))):
                rq, fm = set(_L(sc_d.get("required"))), _D(ent.get("flags"))
                for nm, pr in ps.items():
                    if isinstance(pr, dict):
                        rf = [str(x) for x in _L(fm.get(nm))]
                        df_f = [f"--{nm.replace('_', '-')}"]
                        fl = [f for f in rf if f != "<positional>"] or df_f
                        ex = {
                            "name": nm,
                            "flags": fl,
                            "positional": "<positional>" in rf,
                            "choices": pr.get("enum"),
                            "required": nm in rq,
                            "help": pr.get("description"),
                        }
                        opts.append(pr | ex)
            trows = []
            for o in opts:
                fls, nm = (
                    [str(f) for f in _L(o.get("flags"))],
                    str(o.get("name") or "-"),
                )
                jn = ", ".join(fls)
                al = f"{nm} | {jn}" if fls and o.get("positional") else (jn or nm)
                chs = ",".join(str(c) for c in _L(o.get("choices")))
                tp_s = f"{o.get('type') or 'string'}{f' ({chs})' if chs else ''}"
                df = _S(o.get("default")) if "default" in o else "-"
                rq_f = "yes" if o.get("required") else "no"
                trows.append([al, tp_s, rq_f, df, str(o.get("help") or "-")])
            if trows:
                _tbl(s, _M["cap_h"], trows, "ID", "  Arguments:")
            else:
                _W(s, "  Arguments: (none)")
        _W(s, _M["cap2"])
    if _D(raw_d.get("scope")).get("resource") == "models":
        flds = _D(_D(caps.get("server")).get("model_update_fields"))
        det = _D(flds.get("details"))
        ex = {
            "p": det.get("path"),
            "m": det.get("method"),
            "o": raw_d.get("observed_at"),
        }
        ks = "status reason path=@p method=@m observed_at=@o"
        _kv(s, "Model update request", flds, ks, ex)
        for ent in _L(det.get("fields")):
            _W(s, f"- {ent['name']}: patch={ent['patch']}, cli_flag={ent['cli_flag']}")
            _W(s, json.dumps(ent["schema"], ensure_ascii=True, indent=2))
        _W(s, _M["cap3"])


def _op_spec(op: str, s, p: dict, d: dict, raw_d: dict) -> bool:
    if op == "chk":
        print_config_check_sections(s, d)
        return False
    if op == "rplan":
        _kv(s, "Plan file", d, "path=plan_file")
        pl = {
            "data": _D(d.get("plan")) or d,
            "meta": p.get("meta"),
            "warnings": p.get("warnings"),
        }
        _h_plan(pl, stream=s, inc=False)
        return True
    if op == "cap":
        _op_cap(s, raw_d)
        return False
    if op == "gl":
        if not (rows := _rows(raw_d.get("items"))):
            return bool(_W(s, "No items matched the requested filters."))
        cmd_s = str(_D(p.get("meta")).get("command") or "")
        pref = _PREF.get(" ".join(cmd_s.split()[1:]), "id name status state").split()
        keys = [
            k
            for k in pref
            if any(_walk(r, k, default=_MISS) is not _MISS for r in rows)
        ]
        keys = keys or list(rows[0])[:4]
        _mtbl(s, " ".join(f"{_LBL.get(k, k.upper())}={k}" for k in keys), rows)
        return False
    if op == "ilo":
        ws = _rows(raw_d.get("workers"))
        ex = {"wc": len(ws) if ws or "workers" in raw_d else None}
        _kv(s, "Log options", raw_d, "instance_id main_worker_id worker_count=@wc", ex)
        if not ws:
            return bool(_W(s, "No worker log options available."))
        tr, we = [], []
        for w in ws:
            wi, wn = w.get("worker_id"), w.get("name") or "-"
            if isinstance(er := w.get("error"), str) and er.strip():
                we.append(f"worker {wi} ({wn}): {er.strip()}")
            for r in _rows(w.get("restarts")):
                pv = r.get("previous")
                ct = ", ".join(str(c) for c in _L(r.get("containers"))) or "-"
                for sc in _rows(r.get("sources")) or [None]:
                    if sc is None:
                        rw = [wi, wn, pv, ct, "-", "-", "-"]
                    else:
                        c_nm = sc.get("container_name") or ct
                        rw = [wi, wn, sc.get("previous", pv), c_nm]
                        rw += [sc.get(k) for k in ("id", "kind", "available")]
                    tr.append([_tv(v) for v in rw])
        if tr:
            _tbl(s, _M["ilo_h"], tr, "WORKER_ID SOURCE_ID")
        _bl(s, "Worker errors:", we)
        return False
    if op == "rtfb":
        res, pl = _D(raw_d.get("resource")), _D(raw_d.get("planned_request"))
        pp, fk = _D(pl.get("payload")), "fallback_status_codes"
        tid = _ev(raw_d, "id|target_id|^resource.id", raw_d)
        rc, cl = res.get(fk, raw_d.get(fk, pp.get(fk))), "none (cleared)"
        if isinstance(rc, list):
            ctxt = ", ".join(str(c) for c in rc) or cl
        else:
            ctxt = cl if any(fk in x for x in (res, raw_d, pp)) and rc is None else rc
        sib = None
        exp = _L(raw_d.get("cleared_sibling_targets")) or _L(
            raw_d.get("sibling_targets_cleared")
        )
        if exp:
            xs = [_S(x.get("id") if isinstance(x, dict) else x) for x in exp]
            sib = ", ".join(xs) or None
        elif (bef := _rows(raw_d.get("observed_before"))) and (
            aft := _rows(raw_d.get("observed_targets") or raw_d.get("expected_targets"))
        ):
            am, ps = {x["id"]: x for x in aft if x.get("id") is not None}, []
            for b in bef:
                bid, old = b.get("id"), b.get(fk)
                af = am.get(bid)
                if bid not in (None, tid) and old and af is not None and not af.get(fk):
                    os_ = ",".join(map(str, old)) if isinstance(old, list) else _S(old)
                    ps.append(f"{bid} (was {os_})")
            sib = ", ".join(ps) or None
        if sib is None:
            aff = [t for t in _L(raw_d.get("affected_target_ids")) if t != tid]
            sib = ", ".join(_S(t) for t in aff) or None
        rid = (
            res.get("route_id") if raw_d.get("route_id") is None else raw_d["route_id"]
        )
        mv = pl.get("method") or raw_d.get("method")
        pv = pl.get("path") or raw_d.get("path")
        fx = {"tid": tid, "rid": rid, "fsc": ctxt, "sib": sib, "m": mv, "p": pv}
        dry = raw_d.get("dry_run") is True
        tt, tk = ("Preview", "rt_d") if dry else ("Route target fallback", "rt_w")
        _kv(s, tt, raw_d, tk, fx)
        return False
    if op == "bmk":
        rv = raw_d.get("result_version") in {"trials-v1", "trials-v2"}
        if rv or isinstance(raw_d.get("trials"), list) or "trial_success" in raw_d:
            print_pretty_trials(p, stream=s)
        elif raw_d.get("counts") or any(k in raw_d for k in _BMK_K):
            print_pretty_benchmark(p, stream=s)
        else:
            _W(s, p.get("summary") or "Command completed.")
            _IS(s, "Warnings", p.get("warnings"))
        return True
    if op == "acc_curl":
        acc, sn = _D(raw_d.get("access")), _D(raw_d.get("snippets"))
        oai, ex = _D(sn.get("openai")), _D(sn.get("endpoint_example"))
        base = oai.get("base_url") or acc.get("access_url")
        mod, ex_u = oai.get("model") or acc.get("model"), ex.get("url")
        has_ex = isinstance(ex_u, str) and ex_u
        ok_b = isinstance(base, str) and base
        if ok_b and (has_ex or (isinstance(mod, str) and mod)):
            kval = acc.get("api_key") or _D(raw_d.get("api_key")).get("value")
            has_k = isinstance(kval, str) and kval
            ak = shlex.quote(str(kval)) if has_k else "'<YOUR_API_KEY>'"
            _H(s, "Client examples:")
            _W(s, f"  export OPENAI_BASE_URL={shlex.quote(base)}")
            _W(s, f"  export OPENAI_API_KEY={ak}")
            ep = ex_u if has_ex else base.rstrip("/") + "/chat/completions"
            curl = f'  curl -sS {shlex.quote(ep)} -H "Authorization: Bearer $OPENAI_API_KEY"'
            df_b = {"model": mod, "messages": [{"role": "user", "content": "Hello"}]}
            body = ex.get("body") if has_ex else df_b
            if has_ex and isinstance(ff := ex.get("form_fields"), dict):
                fs = " ".join("-F " + shlex.quote(f"{k}={v}") for k, v in ff.items())
                curl += f" {fs}"
            elif isinstance(body, dict):
                bj = shlex.quote(json.dumps(body, ensure_ascii=True))
                curl += f' -H "Content-Type: application/json" -d {bj}'
            _W(s, curl.rstrip())
        return False
    if op == "mupd":
        if flds := _rows(_D(d.get("change_summary")).get("fields")):
            _W(s)
            _H(s, "Changes:")
            print_change_summary_fields(s, flds)
        return False
    print_log_analysis_section(s, _D(d.get("analysis")))
    _IS(s, "Warnings", p.get("warnings"))
    _H(s, "Logs:")
    if isinstance(txt := _D(d.get("logs")).get("text"), str) and txt:
        s.write(terminal_text(txt) + ("" if txt.endswith("\n") else "\n"))
    else:
        lf = _D(d.get("log_filter"))
        _W(s, _M["log_e"] if lf and lf.get("matched_line_count") == 0 else "(empty)")
    return True


_CONDS = {
    "in": lambda d, k: k in d,
    "no": lambda d, k: k not in d,
    "tru": lambda d, k: d.get(k) is True,
    "em": lambda d, k: _walk(d, k) == [],
    "nl": lambda d, k: _walk(d, k) is None,
    "ep": lambda d, k: not _rows(_walk(d, k)),
    "nz": lambda d, k: bool(_walk(d, k)),
}


def _run_spec(spec: list[str], p: dict, s) -> None:
    raw_d = _D(p.get("data"))
    rf = raw_d.get("result_file") or _D(p.get("meta")).get("result_file")
    d = {**raw_d, "_rf": rf} if rf is not None and "_rf" not in raw_d else raw_d
    dry, hdr, flags = d.get("dry_run") is True, spec[0], ""
    while hdr and hdr[0] in "+*!-":
        flags, hdr = flags + hdr[0], hdr[1:]
    if hdr:
        ds, _, dry_s = hdr.partition("|")
        _W(s, p.get("summary") or (dry_s if "*" in flags and dry and dry_s else ds))
        if "*" in flags and dry:
            _W(s, _DRY)
    if "+" in flags:
        _W(s)
    if "!" in flags and not raw_d:
        return _IS(s, "Warnings", p.get("warnings"))
    hdry = any(b.startswith("?") for b in spec[1:])
    for rb in spec[1:]:
        b = rb[1:] if dry and rb.startswith("?") else rb
        if (not dry and rb.startswith("?")) or (
            dry and hdry and not rb.startswith("?")
        ):
            continue
        if b.startswith("@"):
            cd, _, b = b.partition(" ")
            cop, _, ck = cd[1:].partition(":")
            if not _CONDS[cop](d, ck):
                continue
        op, _, rest = b.partition(" ")
        ag = rest.split(" | ") if rest else []
        if op in {"kv", "kvm", "kvo", "kvc", "kv+", "kvr"}:
            t, sp, ks = ag[0], ag[1], ag[2]
            if op in {"kvc", "kv+"} and not any(_walk(d, a) for a in sp.split("|")):
                continue
            if op == "kv+":
                _W(s)
            if sp == ".":
                src = d
            elif sp == "meta":
                src = _D(p.get("meta"))
            else:
                src = next((v for a in sp.split("|") if (v := _D(_walk(d, a)))), {})
            _kv(s, t, src, ks, d, op == "kvm", op in {"kvo", "kvr"})
        elif op in {"tbl", "tbl!", "tbl?"}:
            rows, th = _rows(_walk(d, ag[0])), ag[3] if len(ag) > 3 else ""
            if op == "tbl!" and not rows:
                _W(s, ag[2])
            if rows or op != "tbl":
                _mtbl(s, ag[1], rows, th)
            if op in {"tbl?", "tbl"} and not rows and len(ag) > 2 and ag[2]:
                _W(s, ag[2])
        elif op in {"bl", "bl-", "bl0"}:
            src = _ev(d, ag[1][1:], d) if ag[1].startswith("@") else _walk(d, ag[1])
            pfx = "" if op == "bl0" else ("- " if op == "bl-" or ag[0] else "  ")
            _bl(s, ag[0], src, ag[2], ag[3] if len(ag) > 3 else "", pfx)
        elif op == "fmt":
            txt = re.sub(
                r"\{([^}]+)\}", lambda m: _S(_ev(d, m.group(1).lstrip("@"))), rest
            )
            _W(s, txt)
        elif op in {"hdr", "say"}:
            _W(s, (p.get("summary") or rest) if op == "hdr" else rest)
        elif _op_spec(op, s, p, d, raw_d):
            return
    if "-" not in flags:
        _IS(s, "Warnings", p.get("warnings"))


def _reg(cs: list[str], sp: list[str]) -> dict:
    return {c: (lambda p, *, stream, _sp=sp: _run_spec(_sp, p, stream)) for c in cs}


PRETTY_RENDERERS = {
    "status": _h_status,
    "deploy evaluate": print_pretty_evaluation,
    "deploy plan": _h_plan,
}
for _cs, _sp in _SPECS:
    PRETTY_RENDERERS.update(_reg(_cs, _sp))
