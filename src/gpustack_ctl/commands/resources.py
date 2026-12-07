"""Resource discovery and management commands across GPUStack endpoints."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import Any

from ..core import errors as _e
from . import _helpers as _h

_ST = "initializing pending starting running scheduled error downloading analyzing unreachable"
instances_MODEL_INSTANCE_STATES = tuple(_ST.split())

_TREES = {
    "access": "+ access ;; Create and inspect route access information. ;; ;; req=N ;; sub=access_action:1\n++ create ;; Create a scoped inference API key for a route. ;; access_handle_create || @route|@dry|@yes || --key-name || --description || --expires-in ;; t=int || --save-key-to ;; ;; Save the created inference API key secret atomically to a new private 0600 file and omit the secret from command output.\n++ show ;; Show access snippets for an existing route. ;; access_handle_show || @route|@mx || --api-key-value || --api-key-file ;; ;; Private file containing the key to include in snippets. || --api-key-stdin --api-key-value-stdin ;; dest=api_key_value_stdin act=bool ;; Read the raw API key from stdin instead of exposing it in argv. || @mx0|@rt",
    "api_keys": "+ api-keys ;; Manage API keys. ;; ;; req=N ;; sub=api_keys_action:1\n++ list ;; List key metadata without secret values. ;; api_keys_handle_list || --user-id ;; ;; Filter keys by owner user ID, or '*' for platform-admin cross-user listing. || --search ;; ;; Filter keys by name substring. || --sort-by || @rt\n++ get ;; Read one key's metadata; secrets are not retrievable. ;; api_keys_handle_get || @rsel|@rt\n++ create ;; Create an explicitly scoped key and reveal its secret once. ;; api_keys_handle_create || --name ;; req=1 || --description || --scope ;; act=app req=1 || --allowed-model-name ;; act=app || --expires-in ;; t=int || @dry|@yes\n++ update ;; Update key description or restrictions; names are immutable. ;; api_keys_handle_update || @rsel || --description || --scope ;; act=app || --allowed-model-name ;; act=app || --clear ;; act=app ch=description,allowed_model_names ;; Clear an optional field (description or allowed_model_names); repeatable. || @dry|@yes\n++ delete ;; Delete a key and revoke its consumers' access. ;; api_keys_handle_delete || @rsel|@dry|@yes",
    "backends": "+ backends ;; Inspect GPUStack inference backends. ;; ;; req=N ;; sub=backends_action:1\n++ list ;; List visible inference backends. ;; backends_handle_list || --search ;; ;; Server-side search filter over inference backends. || --backend-source ;; ch=built_in,community,custom ;; Filter by backend source: built_in, community, or custom. || --community ;; ch=true,false ;; Show only community catalog entries (true) or visible enabled backends (false). || --include-deprecated ;; act=bool || @rt\n++ catalog ;; List merged resolved inference backends and compatible versions. ;; backends_handle_catalog ;; desc=Query GET /v2/inference-backends/list to inspect merged Platform/Org backends, clean parameter hints, and worker-detected versions. || --cluster-id ;; t=pid ;; Optional positive cluster ID to scope worker-detected backend versions. || @rt\n++ get ;; Read one inference backend, including its version configurations. ;; backends_handle_get || @rsel|@rt",
    "clusters": "+ clusters ;; Inspect GPUStack Server clusters. ;; ;; req=N ;; sub=clusters_action:1\n++ list ;; List visible Server clusters. ;; clusters_handle_list || --name ;; ;; Server-side exact cluster name filter. || --search ;; ;; Server-side search filter over clusters. || --mine ;; act=bool ;; Restrict to clusters manageable by the current principal. || --gpu-instance-enabled ;; ch=true,false ;; Filter clusters by GPU instance support (true or false). || --sort-by || @rt\n++ get ;; Read one Server cluster's configuration. ;; clusters_handle_get || @rsel|@rt\n++ access ;; Read principal access grants for one visible Server cluster. ;; clusters_handle_access ;; desc=Read principal access grants from GET /v2/clusters/{cluster_id}/access after checking cluster visibility. Read-only GET query. || @rsel|@rt\n++ topology ;; Read one Server cluster's topology layers, worker locations, and tree. ;; clusters_handle_topology || @rsel|@rt",
    "instances": "+ instances ;; Inspect model instances and launch configuration freshness. ;; ;; req=N ;; sub=instances_action:1\n++ list ;; List visible model instances with optional filters. ;; instances_handle_list ;; desc=List model instances from /v2/model-instances with optional model, worker, cluster, state, or name search filters. Read-only GET query. || @mx || --model-id ;; t=pid ;; Filter model instances by positive model ID. || --model ;; dest=model_ref ;; Filter model instances by exact model name or positive numeric ID. || @mx0 || --worker-id ;; t=pid ;; Filter model instances by positive worker ID. || --cluster-id ;; t=pid ;; Filter model instances by positive cluster ID. || --state ;; ;; Filter model instances by state (initializing, pending, starting, running, scheduled, error, downloading, analyzing, unreachable). || --search ;; ;; Server-side search filter over model instance names. || @watch|@rt\n++ get ;; Inspect one model instance by exact ID. ;; instances_handle_get ;; desc=Read one model instance from /v2/model-instances/{id} with credential redaction, and optionally verify configuration freshness via ?check_configuration=true. Read-only GET query. || @rid || --check-configuration ;; act=bool || @rt\n++ log-options ;; Inspect available log workers, restarts, and sources for one model instance. ;; instances_handle_log_options ;; desc=Read per-worker serve log options from GET /v2/model-instances/{id}/log-options with credential redaction. Read-only GET query. || @rid|@rt",
    "inventory": "+ workers ;; Inspect and manage Workers. ;; ;; req=N ;; sub=subcommand:1 ;; dflt=collection=workers,resource_label=workers\n++ list ;; List visible workers. ;; inventory_handle_inventory_list || --cluster-id ;; t=pid || --search ;; ;; Server-side search filter over workers. || --name ;; ;; Server-side exact worker name filter. || --uuid ;; ;; Server-side exact worker UUID filter. || --me ;; act=bool ;; Restrict to the worker owned by the authenticated worker credential (paginated list only; always rejected locally with --watch). || --label ;; dest=labels act=app ;; Filter workers by exact KEY=VALUE label pair (repeat for multiple filters). || --sort-by || @watch|@rt\n++ get ;; Read one Worker by numeric ID or exact name. ;; inventory_handle_inventory_get || @rsel|@rt\n++ update ;; Update Worker maintenance scheduling state. ;; inventory_handle_worker_update || @rsel || --maintenance ;; ch=enabled,disabled || --maintenance-message ;; ;; Maintenance reason message; pass an empty string to clear it. || @dry|@yes\n+ gpu-devices ;; Inspect GPU devices. ;; ;; req=N ;; sub=subcommand:1 ;; dflt=collection=gpu_devices,resource_label=GPU~devices\n++ list ;; List visible GPU devices. ;; inventory_handle_inventory_list || --cluster-id ;; t=pid || --search ;; ;; Server-side search filter over GPU devices. || --sort-by || @watch|@rt\n++ get ;; Read one resource from GPU devices by its exact ID. ;; inventory_handle_inventory_get || @rid str|@rt",
    "model_providers": "+ model-providers ;; Inspect GPUStack external model providers. ;; ;; req=N ;; sub=model_providers_action:1\n++ list ;; List visible model providers without revealing raw API tokens. ;; model_providers_handle_list || --search ;; ;; Server-side search filter over model provider names. || --name ;; ;; Exact model provider name filter. || --sort-by ;; ;; Sort order expression (for example, 'name' or '-created_at'). || @rt\n++ get ;; Read one model provider with SHA-256 token hashes and redacted URLs. ;; model_providers_handle_get || @rsel|@rt",
    "route_targets": "+ route-targets ;; Manage route targets. ;; ;; req=N ;; sub=route_targets_action:1\n++ list ;; List route-to-model or provider bindings. ;; route_targets_handle_list || --route-id ;; t=pid || --route-name ;; ;; Filter targets by owning route name. || --model-id ;; t=pid ;; Filter targets by model ID. || --provider-id ;; t=pid ;; Filter targets by model provider ID. || --name ;; ;; Server-side exact route target name filter. || --search ;; ;; Server-side search filter over route target names. || --sort-by || @rt\n++ get ;; Read one route target binding. ;; route_targets_handle_get || @rid|@rt\n++ update ;; Update a target's model, provider, overridden model name, weight, or concurrency limit. ;; route_targets_handle_update || @rid || --route-id ;; t=pid || @mx || --model-id ;; t=pid || --provider-id ;; t=pid || @mx0|@mx || --overridden-model-name || --clear-overridden-model-name ;; act=bool ;; Clear overridden_model_name on the target. || @mx0 || --weight ;; t=int || @mx || --max-running-requests ;; t=int || --clear-max-running-requests ;; act=bool ;; Clear max_running_requests on the target. || @mx0|@dry|@yes\n++ delete ;; Remove a target binding; this can interrupt route traffic. ;; route_targets_handle_delete || @rid || --route-id ;; t=pid || @dry|@yes\n++ set-fallback ;; Set or clear a target's error-status fallback assignment. ;; route_targets_handle_fallback || @rid|@mx! || --status-code ;; act=app ch=4xx,5xx || --clear ;; act=bool ;; Remove this target's fallback assignment. || @mx0|@dry|@yes",
    "routes": "+ routes ;; Inspect and manage Model Routes. ;; ;; req=N ;; sub=routes_action:1\n++ list ;; List Model Routes. ;; routes_handle_list || --name ;; ;; Exact model route name filter. || --search || --categories ;; act=app ;; Filter by route category; repeatable. || --sort-by || @rt\n++ get ;; Show one Model Route. ;; routes_handle_get || @rsel route_id 1|@rt\n++ create ;; Create a Model Route. ;; routes_handle_create || --name ;; req=1 || --description || --categories ;; act=app || --meta-json || --generic-proxy ;; act=bool def=NONE || --plugins-json ;; ;; JSON object of route plugin configs (least-load, session-affinity, decision-service). || @out --result-file ;; --output-file ;; result_file ;; Save private creation evidence to a new file. || @dry|@yes\n++ update ;; Update a Model Route. ;; routes_handle_update || @rsel route_id 0 || --new-name --name ;; dest=name mv=NEW_NAME ;; New route name (not the target selector; pass target via positional ID_OR_NAME or --id). || --description || --categories ;; act=app || --meta-json || --generic-proxy ;; ch=true,false || --plugins-json ;; ;; JSON object of route plugin configs (lb, least-load, session-affinity, decision-service); set a plugin value to null to remove it. || --targets-json ;; ;; Replace all targets; [] explicitly removes every binding. || @dry|@yes\n++ delete ;; Delete a Model Route. ;; routes_handle_delete || @rsel route_id 1|@dry|@yes\n++ policy ;; Read or change route access policy and principal grants. ;; ;; req=N ;; sub=policy_action:1\n+++ get ;; Read route access policy and principal grants, not client snippets. ;; routes_handle_policy_get || @rsel route_id 1|@rt\n+++ set ;; Set an explicit route access policy and optional grants. ;; routes_handle_policy_set || @rsel route_id 1 || --policy ;; req=1 || --principals-json || @dry|@yes",
}


def _make_reg(k: str) -> Any:
    def _reg(sp: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
        _h.reg_tree(sp, _TREES[k], globals(), parents=parents)

    return _reg


for _k in _TREES:
    globals()[f"{_k}_register"] = _make_reg(_k)


def _jdict(raw: str | None, opt: str) -> dict[str, Any] | None:
    return _h.parse_json_arg(raw, opt, dict, f"{opt} must be a JSON object.")


def _sq(a: Namespace) -> str | None:
    return (getattr(a, "search", None) or "").strip() or None


def _pbool(raw: str | None) -> bool | None:
    return None if raw is None else raw == "true"


def _xtra(nm: str, a: Namespace) -> dict[str, Any]:
    if nm == "model_providers_handle_list":
        return {"search": _sq(a)}
    if nm == "clusters_handle_list":
        g = _pbool(getattr(a, "gpu_instance_enabled", None))
        return {"mine": bool(getattr(a, "mine", False)), "gpu_instance_enabled": g}
    if nm != "backends_handle_list":
        return {}
    inc = True if getattr(a, "include_deprecated", False) else None
    cm = _pbool(getattr(a, "community", None))
    return {"search": _sq(a), "community": cm, "include_deprecated": inc}


_TB1 = "L|api_keys_handle_list|inventory|list_keys|user_id search sort_by|Listed API keys. ;; L|backends_handle_list|inventory|list_backends|backend_source|Listed inference backends. ;; L|backends_handle_catalog|inventory|list_backend_catalog|cluster_id|Listed {n} resolved inference backend(s). ;; L|clusters_handle_list|inventory|list_clusters|name search sort_by|Listed clusters. ;; L|model_providers_handle_list|inventory|list_providers|name sort_by|Listed {n} model provider(s). ;; L|route_targets_handle_list|route_target_management|list_targets|route_id route_name model_id provider_id name search sort_by|Listed route targets. ;; L|routes_handle_list|route_management|list_routes|search name categories sort_by|Listed {n} route(s)."
_TB2 = "G|api_keys_handle_get|inventory|get_key|api_keys|API key|api-keys|API key|id|name|1|1 ;; G|backends_handle_get|inventory|get_backend|inference_backends|inference backend|backends|inference backend|id|backend_name|0|1 ;; G|clusters_handle_get|inventory|get_cluster|clusters|cluster|clusters|cluster|id|name|0|1 ;; G|clusters_handle_access|inventory|get_cluster_access|clusters|cluster|clusters|cluster|id|name|0|0|Listed {n} access grant(s) for cluster {id}. ;; G|clusters_handle_topology|inventory|get_cluster_topology|clusters|cluster|clusters|cluster|id|name|0|0|Retrieved topology for cluster {id}. ;; G|model_providers_handle_get|inventory|get_provider|model_providers|model provider|model-providers|model provider|id|name|0|1 ;; G|route_targets_handle_get|route_target_management|get_target||||route target|id|name|0|1 ;; G|routes_handle_get|route_management|get_route|model_routes|model route|routes|route|route_id|name|0|1 ;; G|instances_handle_log_options|inventory|get_instance_log_options||||log options for model instance|id|name|0|0 ;; G|instances_handle_get|inventory|get_instance||||model instance|id|name|0|0"
_TB3 = "D|api_keys_handle_delete|inventory|delete_key|api_keys|API key|api-keys|API key|API key deletion requires --yes.|id ;; D|routes_handle_delete|route_management|delete_route|model_routes|model route|routes|route|Route deletion requires --yes.|route_id ;; D|route_targets_handle_delete|route_target_management|delete_target||||route target|Route target deletion requires --yes.|id"


def _build_res_handler(row: str) -> tuple[str, Any]:
    ps = row.split("|")
    k, nm, mod, fn = ps[0], ps[1], ps[2], ps[3]
    if k == "L":

        def _hl(a: Namespace, ctx: Any) -> dict[str, Any]:
            kw = (_h.pick(a, ps[4]) if ps[4] else {}) | _xtra(nm, a)
            res = getattr(_h.imp(f"resources.{mod}"), fn)(_h.client_of(ctx), **kw)
            return _h.ok(ps[5].format(n=res.get("count")), res)

        return nm, _hl
    col, lbl, slug, noun, arg8, arg9 = ps[4], ps[5], ps[6], ps[7], ps[8], ps[9]
    use_u = (k == "G" and ps[10] == "1") or slug == "api-keys"
    lp = {"user_id": "*"} if use_u else None

    def _hgd(a: Namespace, ctx: Any) -> dict[str, Any]:
        dry, yes = _h.dy(a, arg8) if k == "D" else (False, False)
        m_obj = _h.imp(f"resources.{mod}")
        f, c = getattr(m_obj, fn), _h.client_of(ctx)
        id_dest = arg8 if k == "G" else arg9
        kw = {"id_dest": id_dest, "list_params": lp}
        if k == "G":
            kw["name_field"] = arg9
        rid = _h.res_id(c, a, col, lbl, slug, **kw) if col else getattr(a, id_dest)
        ex = getattr(a, "route_id", None) if not col and k == "D" else None
        if ex is not None and int(m_obj.get_target(c, rid).get("route_id", -1)) != ex:
            _h.fail("V", "route target does not belong to the specified route")
        kw = {"yes": yes, "dry_run": dry, "url": _h.url_of(ctx)} if k == "D" else {}
        chk = bool(getattr(a, "check_configuration", False))
        if nm == "instances_handle_get":
            kw["check_configuration"] = chk
        res = f(c, route_id=rid, **kw) if mod == "route_management" else f(c, rid, **kw)
        if k == "D":
            m = _h.dry_msg(f"deleting {noun} {rid}")
            return _h.ok(m, res) if dry else _h.ok_res(f"Deleted {noun} {rid}.", res)
        tpl = ps[12] if len(ps) > 12 else f"Retrieved {noun} {{id}}."
        m = tpl.format(n=res.get("count") if isinstance(res, dict) else 0, id=rid)
        if nm == "instances_handle_get" and chk:
            m = f"Retrieved model instance {rid} (configuration fresh)."
        return _h.ok_res(m, res) if ps[11] == "1" else _h.ok(m, res)

    return nm, _hgd


for _row in " ;; ".join((_TB1, _TB2, _TB3)).split(" ;; "):
    _hn, _hfn = _build_res_handler(_row)
    globals()[_hn] = _hfn


def access__api_key_value(a: Namespace) -> str | None:
    rc = _h.imp("core.file_input").read_credential
    p = getattr(a, "api_key_file", None)
    return rc(value=a.api_key_value, path=p, use_stdin=a.api_key_value_stdin)


def access_handle_create(a: Namespace, ctx: Any) -> dict[str, Any]:
    if a.expires_in is not None and a.expires_in < 0:
        d = {"expires_in": a.expires_in}
        _h.fail("A", "API key expiry must be zero or greater.", details=d)
    dry, _ = _h.dy(a, "Inference key creation requires --yes.")
    kw = {
        "management_base_url": _h.url_of(ctx),
        "route_name": a.route,
        "dry_run": dry,
    }
    kw |= _h.pick(a, "key_name description expires_in save_key_to")
    fn = _h.imp("resources.access_management").create_route_access
    res, w = fn(_h.client_of(ctx), **kw)
    rn = _h.scr(res["route"]["name"])
    if dry:
        return _h.ok(_h.dry_msg(f"creating access key for route {rn}"), res, w)
    if kf := res.get("key_file"):
        return _h.ok(
            f"Generated access key for route {rn} and saved secret to {kf}.", res, w
        )
    return _h.ok(f"Generated access info for route {rn}.", res, w)


def access_handle_show(a: Namespace, ctx: Any) -> dict[str, Any]:
    am, kv = _h.imp("resources.access_management"), access__api_key_value(a)
    opts = am.AccessShowOptions(route_name=a.route, api_key_value=kv)
    fn, url = am.show_route_access, _h.url_of(ctx)
    res, w = fn(_h.client_of(ctx), management_base_url=url, options=opts)
    m = f"Generated access info for route {_h.scr(res['route']['name'])}."
    return _h.ok(m, res, w)


def api_keys_handle_create(a: Namespace, ctx: Any) -> dict[str, Any]:
    inv, (dry, yes), pub = _h.imp("resources.inventory"), _h.dy(a), _h.scr(a.name)
    pl = _h.pick(a, "name scope expires_in allowed_model_name:allowed_model_names")
    if a.description is not None:
        pl["description"] = a.description
    if dry:
        res = inv.create_key(None, pl, yes=False, dry_run=True)
        return _h.ok(_h.dry_msg(f"creating API key {pub}"), res)
    _h.dy(a, "API key creation requires --yes.")
    res = inv.create_key(_h.client_of(ctx), pl, yes)
    return _h.ok_res(f"Created API key {pub}.", res)


def api_keys_handle_update(a: Namespace, ctx: Any) -> dict[str, Any]:
    inv, (dry, yes) = _h.imp("resources.inventory"), _h.dy(a)
    cls = list(dict.fromkeys(getattr(a, "clear", None) or []))
    a0 = ("description", a.description)
    pairs = (a0, ("allowed_model_names", a.allowed_model_name))
    if conf := [f for f, v in pairs if f in cls and v is not None]:
        det = {"fields": conf, "request_outcome": "not_sent"}
        m = "Cannot set and --clear the same API key field in one update."
        _h.fail("V", m, "conflicting_clear_fields", details=det)
    pl = {k: v for k, v in (*pairs, ("scope", a.scope)) if v is not None}
    pl |= dict.fromkeys(cls, None)
    if not pl:
        _h.fail("V", "api key update requires at least one field")
    _h.dy(a, "API key update requires --yes.")
    inv.validate_key_update_payload(pl)
    c, lp = _h.client_of(ctx), {"user_id": "*"}
    kid = _h.res_id(c, a, "api_keys", "API key", "api-keys", list_params=lp)
    res = inv.update_key(c, kid, pl, yes, dry_run=dry)
    m = _h.dry_msg(f"API key {kid}")
    return _h.ok(m, res) if dry else _h.ok_res(f"Updated API key {kid}.", res)


def instances_handle_list(a: Namespace, ctx: Any) -> dict[str, Any] | None:
    wt, inv, c = _h.watch(a, ctx), _h.imp("resources.inventory"), _h.client_of(ctx)
    st = inv.validate_instance_state(getattr(a, "state", None))
    raw_m, mid = getattr(a, "model_ref", None), getattr(a, "model_id", None)
    if raw_m is not None:
        if not (s := raw_m.strip()):
            _h.fail("A", "--model cannot be empty.")
        if s.isascii() and s.isdigit() and int(s) > 0:
            mid = int(s)
        else:
            mo = _h.imp("models.model_observation").find_model_by_name(c, s)
            mid = int(_h.imp("core.value_utils").get_field(mo, "id"))
    kw = {"model_id": mid, **_h.pick(a, "worker_id cluster_id search"), "state": st}
    if wt:
        return _h.watch(a, ctx, c, inv.watch_instances, kw)
    res = inv.list_instances(c, **kw)
    return _h.ok(f"Listed {res['count']} model instance(s).", res)


def _wrid(c: Any, a: Namespace) -> int:
    return _h.res_id(c, a, "workers", "worker", "workers")


def _rrid(c: Any, a: Namespace) -> int:
    return _h.res_id(c, a, "model_routes", "model route", "routes", id_dest="route_id")


def inventory_handle_inventory_list(a: Namespace, ctx: Any) -> dict[str, Any] | None:
    wt, inv, c = _h.watch(a, ctx), _h.imp("resources.inventory"), _h.client_of(ctx)
    wk = a.collection == "workers"
    fs = "cluster_id name search uuid labels sort_by" if wk else "cluster_id sort_by"
    kw = _h.pick(a, fs)
    kw |= {"me": bool(getattr(a, "me", False))} if wk else {"search": _sq(a)}
    if wt:
        fn = inv.watch_workers if wk else inv.watch_gpu_devices
        return _h.watch(a, ctx, c, fn, kw)
    col, lbl = a.collection, a.resource_label
    res = inv.list_workers(c, **kw) if wk else inv.list_inventory(c, col, lbl, **kw)
    return _h.ok(f"Listed {lbl}.", res)


def inventory_handle_inventory_get(a: Namespace, ctx: Any) -> dict[str, Any]:
    c, inv = _h.client_of(ctx), _h.imp("resources.inventory")
    if a.collection == "workers":
        wid = _wrid(c, a)
        return _h.ok_res(f"Retrieved worker {wid}.", inv.get_worker(c, wid))
    gd = a.collection == "gpu_devices"
    lbl = "GPU device" if gd else a.resource_label.rstrip("s")
    res = inv.get_inventory(c, a.collection, a.resource_label, a.id)
    return _h.ok_res(f"Retrieved {lbl} {a.id}.", res)


def inventory_handle_worker_update(a: Any, ctx: Any) -> dict[str, Any]:
    inv = _h.imp("resources.inventory")
    mnt = None if a.maintenance is None else a.maintenance == "enabled"
    vkw: dict[str, Any] = {"maintenance": mnt}
    if (mm := getattr(a, "maintenance_message", None)) is not None:
        vkw["maintenance_message"] = mm
    inv.validate_worker_update_inputs(**vkw)
    dry, yes = _h.dy(a, "Worker update requires --yes.")
    wid = _wrid(c := _h.client_of(ctx), a)
    res = inv.update_worker(c, wid, **vkw, url=_h.url_of(ctx), yes=yes, dry_run=dry)
    return _h.ok(_h.dry_msg(f"worker {wid}") if dry else f"Updated worker {wid}.", res)


def route_targets_handle_update(a: Namespace, ctx: Any) -> dict[str, Any]:
    dry, yes = _h.dy(a)
    if a.model_id is not None and a.provider_id is not None:
        _h.fail("A", "Choose either --model-id or --provider-id, not both.")
    clrs = ("overridden_model_name", "max_running_requests")
    for f in clrs:
        if getattr(a, f) is not None and getattr(a, f"clear_{f}"):
            fn = f.replace("_", "-")
            _h.fail("A", f"Choose either --{fn} or --clear-{fn}, not both.")
    fs = "model_id provider_id overridden_model_name weight max_running_requests"
    pl = _h.pick(a, fs, nn=True) | {f: None for f in clrs if getattr(a, f"clear_{f}")}
    fn = _h.imp("resources.route_target_management").update_target
    kw = {"route_id": a.route_id, "url": _h.url_of(ctx), "dry_run": dry}
    res, ver = fn(_h.client_of(ctx), a.id, pl, yes, **kw), "No changes required for"
    if res.get("phase") != "no_changes":
        ver = "Updated and verified"
    m = _h.dry_msg(f"route target {a.id}") if dry else f"{ver} route target {a.id}."
    return _h.ok(m, res)


def route_targets_handle_fallback(a: Namespace, ctx: Any) -> dict[str, Any]:
    dry, yes = _h.dy(a, "Setting fallback requires --yes.")
    fn = _h.imp("resources.route_target_management").set_fallback
    c, url = _h.client_of(ctx), _h.url_of(ctx)
    res = fn(c, a.id, a.status_code, yes, url=url, dry_run=dry)
    dm = _h.dry_msg(f"route target {a.id} fallback")
    return _h.ok(dm if dry else "Updated route target fallback.", res)


def _rkw(a: Namespace, keys: str) -> dict[str, Any]:
    kw = _h.pick(a, keys)
    kw["meta"] = _jdict(a.meta_json, "--meta-json")
    kw["plugins"] = _jdict(getattr(a, "plugins_json", None), "--plugins-json")
    return kw


def routes_handle_create(a: Namespace, ctx: Any) -> dict[str, Any]:
    rm, (dry, yes), pub = _h.imp("resources.route_management"), _h.dy(a), _h.scr(a.name)
    kw = _rkw(a, "name description categories generic_proxy")
    if dry:
        res = rm.create_route(None, **kw, yes=False, dry_run=True)
        return _h.ok(_h.dry_msg(f"creating route {pub}"), res)
    _h.dy(a, "Route creation requires --yes.")
    ident = _h.imp("core.context").environment_identity(ctx.settings)

    def _run() -> dict[str, Any]:
        res = rm.create_route(_h.client_of(ctx), **kw, yes=yes, context=ident)
        return _h.ok(f"Created and verified route {pub}.", res)

    return _h.with_res(a.result_file, _run)


def routes_handle_update(a: Namespace, ctx: Any) -> dict[str, Any]:
    rm, (dry, yes) = _h.imp("resources.route_management"), _h.dy(a)
    kw = _rkw(a, "name description categories")
    tmsg = "--targets-json must be an array; use [] to remove all targets."
    kw["targets"] = _h.parse_json_arg(a.targets_json, "--targets-json", list, tmsg)
    kw["generic_proxy"] = _pbool(a.generic_proxy)
    rm.validate_route_update_inputs(**kw)
    _h.dy(a, "Route update requires --yes.")
    rid = _rrid(c := _h.client_of(ctx), a)
    ukw = {"route_id": rid, "url": _h.url_of(ctx), "yes": yes, "dry_run": dry}
    res = rm.update_route(c, **kw, **ukw)
    return _h.ok(_h.dry_msg(f"route {rid}") if dry else f"Updated route {rid}.", res)


def _policy_view(payload: Any, route_id: int) -> dict[str, Any]:
    red = _h.imp("core.redaction")
    if not isinstance(payload, dict):
        _h.fail("V", "Route policy response must be an object.")
    out: dict[str, Any] = {"id": route_id}
    for k in ("access_policy", "principals"):
        if k in payload:
            r1 = red.redact_sensitive_fields(payload[k])
            r2 = red.redact_url_credentials(r1, preserve_locations=True)
            out[k] = red.scrub_inline_secrets(r2, preserve_url_locations=True)
    return out


def routes_handle_policy_get(a: Namespace, ctx: Any) -> dict[str, Any]:
    rid = _rrid(c := _h.client_of(ctx), a)
    ad = _h.imp("clients.gpustack_adapter").adapt_client(c)
    data = ad.get_json(f"/v2/model-routes/{rid}/access")
    return _h.ok_res(f"Read access policy for route {rid}.", _policy_view(data, rid))


def _match_principals(obs: dict[str, Any], policy: str, exp_p: Any) -> bool:
    if obs.get("access_policy") != policy:
        return False
    if exp_p is None:
        return True
    act = obs.get("principals")
    if not isinstance(act, list) or len(act) != len(exp_p):
        return False
    sigs = []
    for x in act:
        if not isinstance(x, dict):
            return False
        t, i = x.get("principal_type"), x.get("principal_id")
        if not isinstance(t, str) or type(i) is not int:
            return False
        sigs.append((t, i))
    exp = [(e["principal_type"], e["principal_id"]) for e in exp_p]
    return sorted(sigs) == sorted(exp)


def _bad_principal(p: Any) -> bool:
    if not isinstance(p, dict) or set(p) != {"principal_type", "principal_id"}:
        return True
    pt, pid = p["principal_type"], p["principal_id"]
    return pt not in {"user", "org", "group"} or type(pid) is not int or pid <= 0


def routes_handle_policy_set(a: Namespace, ctx: Any) -> dict[str, Any]:
    wf = _h.imp("resources.write_workflow")
    if a.policy not in {"public", "authed", "allowed_principals"}:
        _h.fail("V", "policy must be public, authed, or allowed_principals")
    princ = None
    if a.principals_json is not None:
        pfn = _h.imp("core.control_input").parse_json_argument
        princ = pfn(a.principals_json, option="--principals-json")
        if not isinstance(princ, list) or any(_bad_principal(p) for p in princ):
            m = "principals-json must contain principal_type (user, org, or group) and positive principal_id"
            _h.fail("V", m)
    dry, yes = _h.dy(a, "Route access update requires --yes.")
    body: dict[str, Any] = {"access_policy": a.policy}
    exp_p = None
    if princ is not None:
        ps = {(p["principal_type"], p["principal_id"]): p for p in princ}
        body["principals"], exp_p = princ, list(ps.values())
    rid = _rrid(c := _h.client_of(ctx), a)
    ad = _h.imp("clients.gpustack_adapter").adapt_client(c)
    path = f"/v2/model-routes/{rid}/access"
    if ad.requested_organization_id() is not None:
        item = ad.get_item_json("model_routes", rid, resource_name="model route")
        wf.require_route_write_scope(ad, item, route_id=rid)
    if dry:
        m = _h.dry_msg(f"route {rid} access policy")
        return _h.dry_ok(m, "routes policy set", "POST", path, body, {"id": rid})
    kw = {"yes": yes, "url": _h.url_of(ctx), "operation": "routes policy set"}
    kw |= {"resource": "routes", "item_id": rid, "changes": body}
    kw["write"] = lambda: ad.post_json(path, body)
    kw["observe"] = lambda: _policy_view(ad.get_json(path), rid)
    kw["verify"] = lambda obs: _match_principals(obs, a.policy, exp_p)
    try:
        res = wf.run_write(**kw)
    except _e.CLIError as err:
        cmd = f"gpustackctl routes policy get --id {rid} --output json"
        err.details["recovery_command"] = err.data["recovery_command"] = cmd
        raise
    return _h.ok(f"Updated and verified access policy for route {rid}.", res)
