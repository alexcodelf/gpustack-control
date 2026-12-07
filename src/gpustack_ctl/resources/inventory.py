"""Table-driven inventory CRUD, backend aliases, catalog specs, and key/worker updates."""

import hashlib
from typing import Any
from urllib.parse import quote

from ..clients.gpustack_adapter import adapt_client as _adapt
from ..core import control_input as CI
from ..core import errors as E
from ..core import redaction as RD
from ..core import value_utils as VU
from . import access_management as AM
from . import write_workflow as WW

_gf, _sn, _in = WW.gf, WW.sn, WW.in_
_api, _req, _pos = WW.api, WW.req, WW.pos
_slk, _red = RD.is_sensitive_label_key, RD.redact_sensitive_fields
_sc_i, _wr = RD.scrub_inline_secrets, WW.redact_instance_record
_public_cluster, run_write = WW.scrub_basic, WW.run_write
_G1 = "name provider state workers ready_workers gpus models created_at updated_at;;name state ip status.cpu.utilization_rate status.memory.utilization_rate gpus created_at updated_at;;name index cluster_id worker_name vendor temperature core.utilization_rate memory.utilization_rate created_at updated_at;;id name created_at updated_at;;name expires_at created_at updated_at;;initializing pending starting running scheduled error downloading analyzing unreachable"
_G2 = "enabled algorithm draft_model num_draft_tokens ngram_min_match_length ngram_max_match_length;;default_run_command default_entrypoint default_env run_command entrypoint env;;default_backend_param common_parameters;;api_tokens hunyuanauthkey;;value key token"
_T1, _T2 = (tuple(tuple(x.split()) for x in g.split(";;")) for g in (_G1, _G2))
CLUSTER_SORTABLE_FIELDS, WORKER_SORTABLE_FIELDS = _T1[0], _T1[1]
GPU_DEVICE_SORTABLE_FIELDS, MODEL_PROVIDER_SORTABLE_FIELDS = _T1[2], _T1[3]
API_KEY_SORTABLE_FIELDS, MODEL_INSTANCE_STATES = _T1[4], _T1[5]
_STATE_SET, CATALOG_SPECULATIVE_CONFIG_FIELDS = frozenset(_T1[5]), frozenset(_T2[0])
_SC_INTS, _OPAQUE_BACKEND = _T2[0][3:], frozenset(_T2[1])
_PARAM_FIELDS, _PROV_DROP, _KEY_DROP = (frozenset(_T2[i]) for i in (2, 3, 4))
_BS_DISP = "custom:Custom lmdeploy:LMDeploy mindie:MindIE ollama:Ollama sglang:SGLang tgi:TGI vllm:vLLM vox-box:VoxBox"
_BS_ALI = "ascend-mindie:mindie ascend_mindie:mindie custom:custom lmdeploy:lmdeploy lmdeploy-turbomind:lmdeploy lmdeploy_turbomind:lmdeploy mindie:mindie ollama:ollama sglang:sglang text-generation-inference:tgi tgi:tgi vllm:vllm vox-box:vox-box vox_box:vox-box voxbox:vox-box"
_SRC_FS = "huggingface:huggingface_repo_id modelscope:model_scope_model_id local_path:local_path"
_SRC_AS = "huggingface:huggingface hugging_face:huggingface modelscope:modelscope model_scope:modelscope local_path:local_path"
_BACKEND_DISP = dict(p.split(":") for p in _BS_DISP.split())
_BACKEND_ALIAS = dict(p.split(":") for p in _BS_ALI.split())
_SRC_F, _SRC_A = (dict(p.split(":") for p in s.split()) for s in (_SRC_FS, _SRC_AS))
CATALOG_PAGE_SIZE, CATALOG_MAX_PAGES = 200, 50
CATALOG_OPTIONAL_MODEL_CREATE_FIELDS = ("backend_version", "env", "speculative_config")
CATALOG_SPECULATIVE_ALGORITHMS = frozenset(("eagle3", "mtp", "ngram"))
_UNSET = object()
_E_S = "mm=--maintenance-message must contain non-whitespace text, or be an empty string to clear it.;;w1=The worker's organization scope could not be verified; no write was sent.;;w2=Worker ownership differs from the requested organization scope; no write was sent.;;mw=--me cannot be combined with --watch because GPUStack 2.3.1 ignores me=true on /v2/workers?watch=true.;;cat_pg=GPUStack Catalog pagination exceeded the safety limit.;;bk_pl=GPUStack returned an unexpected backend payload.;;pv_pl=GPUStack returned an unexpected model provider payload.;;pv_n=Model provider --name filter must not be empty.;;uid_b=API key user_id filter must be a positive integer or '*'.;;lbl_f=Each --label filter must be a KEY=VALUE string.;;lbl_k=Each --label filter must use KEY=VALUE syntax with a non-empty key.;;cl_js=GPUStack returned invalid JSON.;;cl_ap=GPUStack returned an unexpected cluster access payload.;;cl_id=GPUStack did not return the requested cluster identity.;;w_id=GPUStack did not return the requested Worker identity.;;w_pos=worker id must be positive;;c_pos=cluster id must be positive;;c_idp=cluster_id must be a positive integer.;;m_req=Specify --maintenance or --maintenance-message.;;m_bool=--maintenance must be enabled or disabled.;;m_str=--maintenance-message (maintenance_message) must be a string.;;w_yes=Worker update requires --yes.;;w_chg=worker changed while awaiting confirmation; retry the command;;bk_cat=GPUStack returned an unexpected inference backend catalog payload.;;st_in=The deployment configuration changed before launch.;;in_no=GPUStack returned a non-object model instance payload.;;in_id=GPUStack did not return the requested model instance identity.;;in_lo=GPUStack returned an unexpected model instance log-options payload.;;ak_pos=api key id must be positive;;ak_nf=GPUStack API key was not found;;ak_n=api key name is required;;ak_s=api key scope is required;;ak_cy=API key creation requires --yes.;;ak_emp=api key update requires at least one field;;ak_uns=GPUStack API key updates do not support these fields; names are immutable.;;ak_dsc=API key description must be a string or null.;;ak_rst=API key restrictions must be non-empty string lists.;;ak_scp=Unsupported API key permission scope.;;ak_uy=API key update requires --yes.;;ak_dy=API key deletion requires --yes.;;srch=Search filter must be a string."
_E = WW.emap(_E_S)
_ar, _vr = WW.errs(_E)
_WS_ARGS = ("worker_id", "observed_worker_owner_principal_id", _E["w1"], _E["w2"])
_BS_OPTS = ("built_in", "community", "custom")


def _iid(val, lbl="Model instance ID", f="id"):
    m = f"{lbl} must be a positive integer."
    return _pos(val, m, reason="invalid_positive_id", field=f, value=val)


def runtime_verification_scope(backend: str | None) -> str | None:
    """Return the runtime verification scope identifier for supported backends."""
    can = canonicalize_backend_name(backend)
    if can == "vllm":
        return "explicit_vllm_backend_parameters_and_speculation"
    if can:
        return "configuration_and_instance_generation"
    return None


def canonicalize_backend_name(value: str | None) -> str | None:
    """Map backend names from metadata and GPUStack into a stable canonical form."""
    if not isinstance(value, str):
        return None
    low = " ".join(value.strip().lower().split())
    if not low:
        return None
    return _BACKEND_ALIAS.get(low, _BACKEND_ALIAS.get(low.replace(" ", "-"), low))


def display_backend_name(value: str | None) -> str | None:
    """Return a stable display label for a canonical or raw backend name."""
    can = canonicalize_backend_name(value)
    if can is None:
        return None
    raw = value.strip() if isinstance(value, str) else value
    return _BACKEND_DISP.get(can, raw)


def find_catalog_model_set(adapter: Any, model_set_id: int) -> dict | None:
    """Return the exact Catalog model-set identity from bounded list pages."""
    for page in range(1, CATALOG_MAX_PAGES + 1):
        pl = adapter.get_json("/model-sets", params={"page": page, "perPage": 200})
        items = adapter.extract_items(pl, "model sets")
        for item in items:
            if _in(item, "id") == model_set_id:
                return {"id": model_set_id, "name": _sn(item, "name")}
        tp = _in(_gf(pl, "pagination"), "totalPage")
        if page >= tp if tp is not None and tp >= 0 else len(items) < 200:
            return None
    d = {"path": "/model-sets", "page_size": 200, "max_pages": 50}
    _ar("cat_pg", d={**d, "model_set_id": model_set_id})


def list_catalog_specs(adapter: Any, model_set_id: int, **opts: Any) -> list[Any]:
    """Return all Catalog specs from the single unsliced upstream page."""
    cid = opts.get("cluster_id")
    try:
        prm = {"cluster_id": cid} if cid is not None else None
        pl = adapter.get_json(f"/model-sets/{model_set_id}/specs", params=prm)
        return adapter.extract_items(pl, "model set specs")
    except E.APIError as exc:
        if exc.code == "remote_not_found":
            return []
        raise


def project_catalog_model_create_fields(spec: Any) -> dict[str, Any]:
    """Return the explicit Catalog fields that may reach ModelCreate."""
    out: dict[str, Any] = {}
    if (bp := _gf(spec, "backend_parameters")) is not None:
        if not isinstance(bp, list) or any(not isinstance(i, str) for i in bp):
            raise ValueError("backend_parameters")
        out["backend_parameters"] = list(bp)
    if (bv := _gf(spec, "backend_version")) is not None:
        if not isinstance(bv, str) or not bv.strip():
            raise ValueError("backend_version")
        out["backend_version"] = bv
    if (env := _gf(spec, "env")) is not None:
        if not isinstance(env, dict):
            raise ValueError("env")
        for kv in env.items():
            if not all(isinstance(x, str) for x in kv):
                raise ValueError("env")
        out["env"] = dict(env)
    if (sc := _gf(spec, "speculative_config")) is not None:
        if not isinstance(sc, dict) or (set(sc) - CATALOG_SPECULATIVE_CONFIG_FIELDS):
            raise ValueError("speculative_config")
        alg, dm = sc.get("algorithm"), sc.get("draft_model")
        bad = "enabled" in sc and not isinstance(sc.get("enabled"), bool)
        bad = bad or (alg is not None and alg not in CATALOG_SPECULATIVE_ALGORITHMS)
        bad = bad or (dm is not None and not isinstance(dm, str))
        for f in _SC_INTS:
            bad = bad or (sc.get(f) is not None and type(sc[f]) is not int)
        if bad:
            raise ValueError("speculative_config")
        out["speculative_config"] = dict(sc)
    return out


def normalize_catalog_spec(spec: Any) -> dict[str, Any] | None:
    """Project one executable catalog spec into the stable public shape."""
    src = _SRC_A.get((_sn(spec, "source") or "").lower())
    src = src or next((s for s, k in _SRC_F.items() if _sn(spec, k)), None)
    model = _sn(spec, _SRC_F[src]) if src else None
    if src is None or model is None:
        return None
    bp = VU.string_list_or_empty(_gf(spec, "backend_parameters"))
    cf: dict[str, Any] = {"backend_parameters": bp}
    for f in CATALOG_OPTIONAL_MODEL_CREATE_FIELDS:
        if (val := _gf(spec, f)) is not None:
            cf[f] = VU.jsonable(val)
    try:
        create_fields = project_catalog_model_create_fields(cf)
    except ValueError:
        return None
    gf = VU.jsonable(_gf(spec, "gpu_filters"))
    bk = display_backend_name(_sn(spec, "backend"))
    m, q = _sn(spec, "mode") or "standard", _sn(spec, "quantization")
    out = {"source": src, "model": model, "mode": m, "quantization": q, "backend": bk}
    return {**out, **create_fields, "gpu_filters": gf if isinstance(gf, dict) else {}}


def _redact_topology_response(payload):
    red = _public_cluster(payload)
    if not isinstance(red, dict):
        return red
    rw, pw = payload.get("workers"), red.get("workers")
    if isinstance(rw, list) and isinstance(pw, list):
        for idx, pw_i in enumerate(pw):
            if not isinstance(pw_i, dict):
                continue
            rw_i = rw[idx] if idx < len(rw) else None
            if isinstance(lbl := pw_i.get("labels"), dict):
                pw_i["labels"] = {str(k): v for k, v in lbl.items() if not _slk(str(k))}
            elif isinstance(rw_i, dict) and isinstance(rw_i.get("labels"), dict):
                pw_i["labels"] = {}
            if isinstance(loc := pw_i.get("location"), dict):
                for e in loc.values():
                    if isinstance(e, dict) and _slk(str(e.get("key") or "")):
                        _lfs = ("value", "discovered_value")
                        e |= {lf: "[REDACTED]" for lf in _lfs if e.get(lf) is not None}
    if isinstance(sg := red.get("suggestions"), list):
        red["suggestions"] = [
            i for i in sg if isinstance(i, dict) and not _slk(str(i.get("key") or ""))
        ]
    return red


def _redact_labels(raw, *, scrub_keys=False):
    if not isinstance(raw, dict):
        return {}
    out, sl = {}, RD.scrub_log_text
    for k, v in raw.items():
        ks = str(k)
        sc = scrub_keys and isinstance(k, str)
        ok = sl(ks, preserve_url_locations=True) if sc else ks
        out[ok] = "[REDACTED]" if _slk(ks) else _sc_i(v)
    return out


def _public_worker(item, *, _sk=False):
    red = _red(item)
    if isinstance(red, dict):
        src = red if _sk else item
        if isinstance(lbl := src.get("labels"), dict):
            red["labels"] = _redact_labels(lbl, scrub_keys=_sk)
    res = _sc_i(red)
    return res if _sk else (res if isinstance(res, dict) else {})


def _redact_inv(item):
    return _public_worker(item, _sk=True)


def _is_clean_param_list(value):
    if value is None:
        return True
    if not isinstance(value, list) or any(not isinstance(i, str) for i in value):
        return False
    bad = RD.has_credential_arguments(value) or _red(value) != value
    if bad or RD.redact_url_credentials(value, preserve_locations=True) != value:
        return False
    for e in value:
        hd = e.split("=", 1)[0]
        key = hd.lstrip("-") if e.startswith("-") else (hd.strip() if "=" in e else "")
        if key and _red({key: "probe"}) == {}:
            return False
    return True


def _public_backend(raw):
    cp, pf = _is_clean_param_list, _PARAM_FIELDS

    def _strip(v):
        if isinstance(v, dict):
            return {k: _strip(x) for k, x in v.items() if k not in pf or cp(x)}
        return [_strip(x) for x in v] if isinstance(v, list) else v

    _vr(isinstance(raw, dict), "bk_pl")
    item = _red(_strip(raw), drop_fields=_OPAQUE_BACKEND)
    red = RD.redact_url_credentials(item) if isinstance(item, dict) else None
    _vr(isinstance(item, dict) and isinstance(red, dict), "bk_pl")
    return sc if isinstance(sc := _sc_i(red), dict) else red


def _public_provider(raw):
    _vr(isinstance(raw, dict), "pv_pl")
    rt, hashes = raw.get("api_tokens"), []
    if isinstance(rt, list):
        for e in rt:
            is_d = isinstance(e, dict)
            src = e.get("input") if is_d else (e if isinstance(e, str) else None)
            if is_d and isinstance(h := e.get("hash"), str) and h:
                hashes.append({"hash": h})
            elif isinstance(src, str) and src:
                hashes.append({"hash": hashlib.sha256(src.encode("utf-8")).hexdigest()})
    red = _sc_i(_red(raw, drop_fields=_PROV_DROP))
    _vr(isinstance(red, dict), "pv_pl")
    red["api_tokens"] = hashes
    red["api_token_count"] = len(rt) if isinstance(rt, list) else len(hashes)
    return red


def _scrub_api_key(item):
    return _sc_i(_red(item, drop_fields=_KEY_DROP))


def validate_instance_state(state: Any) -> str | None:
    """Validate an optional model instance state filter against gpustack==2.3.1 states."""
    if state is None:
        return None
    det = {"reason": "invalid_instance_state", "state": state}
    det["allowed_states"] = list(MODEL_INSTANCE_STATES)
    _req(isinstance(state, str), "Invalid model instance state.", d=det)
    if not (st := state.strip()):
        return None
    _req(st in _STATE_SET, f"Invalid model instance state: {st!r}.", d=det)
    return st


def _list_col(client, col, rname, scrub, params=None):
    kw = {"resource_name": rname, "params": params or None, "paginate": True}
    items = [scrub(i) for i in _adapt(client).list_items_json(col, **kw)]
    return {"items": items, "count": len(items)}


_FNS = {"cl": _public_cluster, "bk": _public_backend, "pv": _public_provider}
_FNS |= {"wk": _public_worker, "inv": _redact_inv, "wr": _wr, "ak": _scrub_api_key}
_G_TBL = "clusters;clusters;cluster;cl;;backends;inference_backends;inference backend;bk;;providers;model_providers;model provider;pv"
_W_TBL = "workers;/v2/workers;wk;id name state ip;worker;;gpu_devices;/v2/gpu-devices;inv;id name worker_name:worker;gpu-device;;instances;/v2/model-instances;wr;id name state model_name:model;model-instance"
_L_TBL = "clusters;clusters;cl;strs=name search|tbools=mine|bools=gpu_instance_enabled;;workers;workers;wk;ids=cluster_id|strs=name search uuid|tbools=me|lc=workers;;backends;inference_backends;bk;flags=raw_s|bools=community include_deprecated;;providers;model_providers;pv;nstrs=name|flags=strip_s;;keys;api_keys;ak;strs=search|flags=uid"
_SORTS = {"clusters": CLUSTER_SORTABLE_FIELDS, "workers": WORKER_SORTABLE_FIELDS}
_SORTS |= {"backends": None, "providers": MODEL_PROVIDER_SORTABLE_FIELDS}
_SORTS["keys"] = API_KEY_SORTABLE_FIELDS
_GET_SPECS = {(r := w.split(";"))[0]: tuple(r[1:]) for w in _G_TBL.split(";;")}
_W_FLDS: dict[str, Any] = {}
_LIST_CFG = {(r := w.split(";"))[0]: (*r[1:], _SORTS[r[0]]) for w in _L_TBL.split(";;")}
for _w_row in _W_TBL.split(";;"):
    _r = _w_row.split(";")
    _W_FLDS[_r[0]] = (_r[1], _FNS[_r[2]], tuple(_r[3].split()), _r[4])


def _get_res(key, client, item_id):
    col, rname, fk = _GET_SPECS[key]
    _pos(item_id, f"{rname} id must be positive")
    return _FNS[fk](_adapt(client).get_item_json(col, item_id, resource_name=rname))


def _watch_spec(key, client, params, events, opts):
    from ..clients.watch_stream import watch_collection

    path, scrub, flds, pfx = _W_FLDS[key]
    rname = "model instance" if key == "instances" else key.rstrip("s")

    def _fmt(kind, item):
        parts = [f"{pfx} {kind}"]
        for spec in flds:
            k, _, lb = spec.partition(":")
            if item.get(k) is not None and (k == "id" or item[k]):
                parts.append(f"{lb or k}={item[k]}")
        return " ".join(parts)

    kw = {"params": params or None, "resource_name": rname, "events": events}
    kw |= {"scrub_item": scrub, "scrub_changed": scrub, "pretty_formatter": _fmt}
    kw["watch_timeout"] = opts.get("watch_timeout", 60.0)
    kw["max_events"] = opts.get("max_events")
    return watch_collection(client, path, **kw)


def _flt(kw, spec="", choices=(), sort=None):
    opts = dict(x.split("=", 1) for x in spec.split("|") if x)
    p, fl = {}, set(opts.get("flags", "").split())
    for k in opts.get("ids", "").split():
        if (cid := kw.get(k)) is not None:
            _pos(cid, _E["c_pos"], True, field=k) if "raw_c" not in fl else None
            p[k] = cid
    if "raw_s" in fl and kw.get("search"):
        p["search"] = kw["search"]
    elif "strip_s" in fl and isinstance(s := kw.get("search"), str) and s.strip():
        p["search"] = s.strip()
    nstr_l = opts.get("nstrs", "").split()
    for k in (*opts.get("strs", "").split(), *nstr_l):
        if (val := kw.get(k)) is not None:
            ne = k in nstr_l
            m = _E["pv_n"] if ne else f"{k} filter must be a string."
            ok_s = isinstance(val, str) and (not ne or bool(val.strip()))
            _req(ok_s, m, True, field=k)
            if norm := VU.string_or_none(val):
                p[k] = norm
    for k, ch in choices:
        if (val := kw.get(k)) is not None:
            m = f"{k} must be one of: {', '.join(ch)}."
            _req(isinstance(val, str) and val in ch, m, True, field=k, value=val)
            p[k] = val
    for k in opts.get("tbools", "").split():
        v = kw.get(k, False)
        _req(isinstance(v, bool), f"{k} filter must be a boolean.", True, field=k)
        if v:
            p[k] = "true"
    for k in opts.get("bools", "").split():
        if (v := kw.get(k)) is not None:
            _req(type(v) is bool, f"{k} must be a boolean.", True, field=k)
            p[k] = "true" if v else "false"
    if "uid" in fl and (u := kw.get("user_id")) is not None:
        norm = u.strip() if isinstance(u, str) else ""
        ok_u = norm == "*" or (norm.isascii() and norm.isdigit() and int(norm) > 0)
        _vr(ok_u, "uid_b", user_id=u)
        p["user_id"] = "*" if norm == "*" else str(int(norm))
    if kw.get("labels"):
        lc, det = opts.get("lc"), {"field": "label", "reason": "invalid_label_filter"}
        msg_l = f"Label filtering is only supported for workers, not {lc}."
        _req(lc == "workers", msg_l, field="label", collection=lc)
        for e in kw["labels"]:
            _vr(isinstance(e, str), "lbl_f", d=det)
            k, sep, _ = e.partition("=")
            _vr(sep == "=" and bool(k), "lbl_k", d=det)
        p["label"] = list(kw["labels"])
    if sort:
        sb_k = {"allowed_fields": sort[0], "resource_label": sort[1]}
        if (sb := CI.validate_sort_by(kw.get("sort_by"), **sb_k)) is not None:
            p["sort_by"] = sb
    return p


def _run_list(key, client, kw, choices=()):
    col, fk, spec, sf = _LIST_CFG[key]
    rn = "API keys" if key == "keys" else col.replace("_", " ")
    prm = _flt(kw, spec, choices, (sf, rn) if sf is not None else None)
    return _list_col(client, col, rn.lower(), _FNS[fk], prm)


def list_clusters(client: Any, **opts: Any) -> dict[str, Any]:
    """List visible clusters with optional filters and sorting."""
    return _run_list("clusters", client, opts)


def get_cluster(client: Any, cluster_id: int) -> dict[str, Any]:
    """Retrieve one cluster by positive ID."""
    return _get_res("clusters", client, cluster_id)


def get_cluster_access(client: Any, cluster_id: int) -> dict[str, Any]:
    """Verify cluster visibility and return redacted principal access grants."""
    obs = _gf(get_cluster(client, cluster_id), "id")
    if obs is not None and obs != cluster_id:
        d = {"cluster_id": cluster_id, "observed_id": obs}
        _ar("cl_id", "cluster_identity_unverified", d)
    path = f"/v2/clusters/{cluster_id}/access"
    try:
        dec = _adapt(client).request("GET", path).json()
    except Exception as exc:
        raise _api(_E["cl_js"], path=path, resource="cluster access") from exc
    if not isinstance(dec, list) or not all(isinstance(i, dict) for i in dec):
        _ar("cl_ap", path=path, resource="cluster access")
    items = [_public_cluster(VU.jsonable(i)) for i in dec]
    return {"cluster_id": cluster_id, "items": items, "count": len(items)}


def get_cluster_topology(client: Any, cluster_id: int) -> dict[str, Any]:
    """Read and redact the live topology tree and worker labels for one cluster."""
    _pos(cluster_id, _E["c_pos"])
    raw = _adapt(client).get_json(f"/v2/clusters/{cluster_id}/topology")
    return _redact_topology_response(raw)


def list_workers(client: Any, **opts: Any) -> dict[str, Any]:
    """List workers with server-side filters, sorting, and label redaction."""
    return _run_list("workers", client, opts)


def watch_workers(client: Any, *, events: Any, **opts: Any) -> dict[str, Any]:
    """Stream worker collection watch events via EventStream."""
    _, _, spec, sf = _LIST_CFG["workers"]
    p = _flt(opts, spec, sort=(sf, "workers"))
    _vr(not opts.get("me"), "mw", True, field="me", reason="watch_me_unsupported")
    return _watch_spec("workers", client, p, events, opts)


def _verify_worker(adp, w, worker_id, *, scope=False):
    if not WW.same_id(w, worker_id):
        d = {"observed_id": w.get("id"), "request_outcome": "not_sent"} if scope else {}
        _ar("w_id", "worker_identity_unverified", d, id=worker_id)
    if scope:
        WW.verify_org_scope(adp, w.get("owner_principal_id"), worker_id, *_WS_ARGS)


def get_worker(client: Any, worker_id: int) -> dict[str, Any]:
    """Retrieve one worker by positive ID and verify identity."""
    _vr(worker_id > 0, "w_pos")
    w = _adapt(client).get_item_json("workers", worker_id, resource_name="worker")
    _verify_worker(None, w, worker_id)
    return _public_worker(w)


def validate_worker_update_inputs(*, maintenance=None, maintenance_message=_UNSET):
    """Validate local worker maintenance update fields before remote calls."""
    _vr(maintenance is not None or maintenance_message is not _UNSET, "m_req", True)
    if maintenance is not None:
        _vr(isinstance(maintenance, bool), "m_bool", True, field="maintenance")
    if maintenance_message is _UNSET:
        return _UNSET
    if maintenance_message is None or maintenance_message == "":
        return None
    fk = "maintenance_message"
    _vr(isinstance(maintenance_message, str), "m_str", True, field=fk)
    _vr(bool(maintenance_message.strip()), "mm", True, field=fk)
    return maintenance_message


def update_worker(client: Any, worker_id: int, **opts: Any) -> dict[str, Any]:
    """Update worker maintenance state and message after scope and drift checks."""
    g, vwu = opts.get, validate_worker_update_inputs
    maint_in, mmsg_in = g("maintenance"), g("maintenance_message", _UNSET)
    yes, url, dry_run = g("yes", False), g("url", ""), g("dry_run", False)
    _pos(worker_id, _E["w_pos"])
    nmsg = vwu(maintenance=maint_in, maintenance_message=mmsg_in)
    WW.chk_yes(dry_run, yes, _E["w_yes"])
    adp = _adapt(client)

    def _gw():
        return adp.get_item_json("workers", worker_id, resource_name="worker")

    cur = _gw()
    _verify_worker(adp, cur, worker_id, scope=True)
    ex = cur.get("maintenance") if isinstance(cur.get("maintenance"), dict) else {}
    m_en = maint_in if maint_in is not None else bool(ex.get("enabled", False))
    lbls = dict(cur["labels"]) if isinstance(cur.get("labels"), dict) else {}
    md = {"enabled": m_en, "message": nmsg if nmsg is not _UNSET else ex.get("message")}
    pl = {"name": cur.get("name"), "labels": lbls, "maintenance": md}
    if dry_run:
        after = {**cur, **pl}
        if "labels" not in cur:
            after.pop("labels", None)
        du = ("workers update", worker_id, cur, after)
        return WW.dry_upd(*du, ["maintenance"], _public_worker)

    def _unchanged():
        lat = _gw()
        _verify_worker(adp, lat, worker_id, scope=True)
        fs = ("name", "labels", "maintenance", "owner_principal_id")
        _vr(not any(lat.get(f) != cur.get(f) for f in fs), "w_chg")

    def _w():
        raw_w = adp.update_item_json("workers", worker_id, pl, resource_name="worker")
        return _public_worker(raw_w)

    chg = {**_sc_i(_red(pl)), "labels": _redact_labels(lbls)}
    rwk = {"obs": _gw, "ver": lambda o: all(o.get(k) == v for k, v in pl.items())}
    rwk |= {"bw": _unchanged, "yes": yes, "url": url}
    res = WW.rw("workers update", "workers", worker_id, chg, _w, **rwk)
    if isinstance(res, dict):
        if isinstance(res.get("resource"), dict):
            res["resource"] = _public_worker(res["resource"])
        res = _sc_i(_red(res))
    return res


def _ip(col, **kw):
    al = GPU_DEVICE_SORTABLE_FIELDS if col == "gpu_devices" else None
    lbl = "GPU devices" if col == "gpu_devices" else col
    return _flt(kw, f"ids=cluster_id|lc={col}|flags=raw_c raw_s", sort=(al, lbl))


def list_inventory(client: Any, collection: str, label: str, **opts: Any) -> dict:
    """List inventory resources with optional cluster, search, label, and sort filters."""
    return _list_col(client, collection, label, _redact_inv, _ip(collection, **opts))


def watch_gpu_devices(client: Any, *, events: Any, **opts: Any) -> dict[str, Any]:
    """Stream GPU device collection watch events via EventStream."""
    return _watch_spec("gpu_devices", client, _ip("gpu_devices", **opts), events, opts)


def get_inventory(client: Any, collection: str, label: str, item_id: str) -> dict:
    """Retrieve one inventory record by string ID, falling back to list on 405."""
    _req(isinstance(item_id, str) and bool(item_id.strip()), f"{label} id is required")
    enc = "%2E" * len(item_id) if item_id in {".", ".."} else quote(item_id, safe=":")
    try:
        item = _adapt(client).get_json(f"/v2/{collection.replace('_', '-')}/{enc}")
    except E.DependencyError:
        pass
    except E.APIError as exc:
        if exc.details.get("status_code") != 405:
            raise
    else:
        if (obs_id := _gf(item, "id")) is None or str(obs_id) != item_id:
            m = f"GPUStack did not return the requested {label} identity."
            raise _api(m, "inventory_identity_unverified", id=item_id)
        return _redact_inv(item)
    for item in list_inventory(client, collection, label)["items"]:
        if str(_gf(item, "id")) == item_id:
            return item
    raise _req(False, f"GPUStack {label} was not found", id=item_id)


def list_backends(client: Any, **opts: Any) -> dict[str, Any]:
    """List visible inference backends with optional source and flags."""
    return _run_list("backends", client, opts, (("backend_source", _BS_OPTS),))


def list_backend_catalog(client: Any, *, cluster_id: int | None = None) -> dict:
    """Read the merged inference-backend catalog from GET /v2/inference-backends/list."""
    if cluster_id is not None:
        _pos(cluster_id, _E["c_idp"], True, field="cluster_id")
    path = "/v2/inference-backends/list"
    prm = {"cluster_id": cluster_id} if cluster_id is not None else None
    raw = _adapt(client).get_json(path, params=prm)
    if not isinstance(raw, dict) or not isinstance(raw.get("items"), list):
        _ar("bk_cat", "invalid_response", path=path)
    items = [_public_backend(i) for i in raw["items"]]
    res: dict[str, Any] = {"items": items, "count": len(items)}
    return res if cluster_id is None else {**res, "cluster_id": cluster_id}


def get_backend(client: Any, backend_id: int) -> dict[str, Any]:
    """Retrieve one inference backend by positive ID."""
    return _get_res("backends", client, backend_id)


def list_providers(client: Any, **opts: Any) -> dict[str, Any]:
    """List visible model providers with redacted credentials."""
    return _run_list("providers", client, opts)


def get_provider(client: Any, provider_id: int) -> dict[str, Any]:
    """Retrieve one model provider by positive ID with redacted credentials."""
    return _get_res("providers", client, provider_id)


def _inst_params(**kw):
    for f in ("model_id", "worker_id", "cluster_id"):
        if (val := kw.get(f)) is not None:
            _iid(val, f"{f[:-3].title()} ID", f)
    nstate, srch = validate_instance_state(kw.get("state")), kw.get("search")
    d_s = {"reason": "invalid_search", "search": srch}
    _vr(srch is None or isinstance(srch, str), "srch", d=d_s)
    flts = {f: kw.get(f) for f in ("model_id", "worker_id", "cluster_id")}
    flts["state"], flts["search"] = nstate, VU.string_or_none(srch)
    return {k: v for k, v in flts.items() if v is not None}, flts


def list_instances(client: Any, **opts: Any) -> dict[str, Any]:
    """List model instances with optional server-side filters and redaction."""
    params, flts = _inst_params(**opts)
    res = _list_col(client, "model_instances", "model instances", _wr, params)
    return {**res, "filters": flts}


def watch_instances(client: Any, *, events: Any, **opts: Any) -> dict[str, Any]:
    """Stream model instance collection watch events via EventStream."""
    return _watch_spec("instances", client, _inst_params(**opts)[0], events, opts)


def get_instance(
    client: Any, instance_id: int, *, check_configuration: bool = False
) -> dict:
    """Retrieve one model instance and optionally verify configuration freshness."""
    _iid(instance_id)
    adp, iid = _adapt(client), instance_id
    path = f"/model-instances/{iid}"
    if check_configuration:
        try:
            resp = adp.request("GET", path, params={"check_configuration": "true"})
        except E.APIError as exc:
            if exc.details.get("status_code") == 409:
                d = {"reason": "configuration_stale", "instance_id": iid}
                d["status_code"] = 409
                raise _api(_E["st_in"], "configuration_stale", d) from exc
            raise
        try:
            raw = resp.json()
        except Exception as exc:
            raise _api(_E["cl_js"], path=path) from exc
        if not isinstance(raw, dict):
            _ar("in_no", path=path)
    else:
        raw = adp.get_item_json("model_instances", iid, resource_name="model instance")
    if (obs_id := _in(raw, "id")) != iid:
        di = {"instance_id": iid, "observed_id": obs_id}
        _ar("in_id", "instance_identity_unverified", di)
    res = {"instance": _wr(raw), "check_configuration": bool(check_configuration)}
    res["configuration_fresh"] = True if check_configuration else None
    return res


def get_instance_log_options(client: Any, instance_id: int) -> dict[str, Any]:
    """Read and redact per-worker serve log options for one model instance."""
    _iid(instance_id)
    path = f"/v2/model-instances/{instance_id}/log-options"
    raw = _adapt(client).get_json(path)
    mid, rw = raw.get("main_worker_id"), raw.get("workers", [])
    bad_m = mid is not None and type(mid) is not int
    if bad_m or not isinstance(rw, list) or not all(isinstance(i, dict) for i in rw):
        _ar("in_lo", path=path, resource="model instance log-options")
    ws = [_sc_i(_red(VU.jsonable(w))) for w in rw]
    return {"instance_id": instance_id, "main_worker_id": mid, "workers": ws}


def list_keys(client: Any, **opts: Any) -> dict[str, Any]:
    """List visible API keys with optional user, search, and sort filters."""
    return _run_list("keys", client, opts)


def get_key(client: Any, key_id: int) -> dict[str, Any]:
    """Retrieve one API key by positive ID across visible users."""
    _vr(key_id > 0, "ak_pos")
    res = _list_col(client, "api_keys", "api keys", _scrub_api_key, {"user_id": "*"})
    for item in res["items"]:
        if _in(item, "id") == key_id:
            return item
    raise _req(False, _E["ak_nf"], id=key_id)


def create_key(client: Any, payload: dict, yes: bool = False, **opts: Any) -> dict:
    """Create an API key and return redacted metadata plus one-time raw secret."""
    dry_run = opts.get("dry_run", False)
    _vr(bool(payload.get("name")), "ak_n")
    _vr(bool(payload.get("scope")), "ak_s")
    if dry_run:
        return WW.dry_p("api-keys create", "POST", "/v2/api-keys", payload)
    WW.chk_yes(dry_run, yes, _E["ak_cy"])
    adp = _adapt(client)
    resp, eorg = AM.create_api_key_once(adp, payload), adp.requested_organization_id()
    raw = AM.validate_created_key(resp, payload, expected_owner_principal_id=eorg)
    return {**_scrub_api_key(resp), "value": raw}


def validate_key_update_payload(payload: dict[str, Any]) -> None:
    """Validate API key update fields locally before remote requests."""
    _vr(bool(payload), "ak_emp")
    if uns := set(payload) - {"description", "scope", "allowed_model_names"}:
        d_u = {"reason": "api_key_update_unsupported_fields", "fields": sorted(uns)}
        _vr(False, "ak_uns", d=d_u)
    desc = payload.get("description")
    _vr("description" not in payload or desc is None or isinstance(desc, str), "ak_dsc")
    for f in ("scope", "allowed_model_names"):
        if f in payload and not (f == "allowed_model_names" and payload[f] is None):
            v = payload[f]
            ok_v = isinstance(v, list) and bool(v)
            _vr(ok_v and all(isinstance(x, str) and x.strip() for x in v), "ak_rst")
    scp = payload.get("scope")
    bad_s = "scope" in payload and bool(set(scp) - {"*", "management", "inference"})
    _vr(not bad_s, "ak_scp")


def update_key(client: Any, key_id: int, payload: dict, yes: bool, **opts: Any) -> dict:
    """Update API key description, scope, or model restrictions."""
    dry_run = opts.get("dry_run", False)
    _vr(key_id > 0, "ak_pos")
    validate_key_update_payload(payload)
    WW.chk_yes(dry_run, yes, _E["ak_uy"])
    adp = _adapt(client)

    def _km(obs, field, val):
        act = obs.get(field)
        if field == "description" and val is None and act in (None, ""):
            return True
        if field == "allowed_model_names" and val is None and act in (None, []):
            return True
        is_ls = isinstance(act, list) and isinstance(val, list)
        if field in {"scope", "allowed_model_names"} and is_ls:
            return sorted(act) == sorted(val)
        return type(act) is type(val) and act == val

    def _gk():
        return get_key(adp, key_id)

    if dry_run:
        if adp.requested_organization_id() is not None:
            AM.require_api_key_write_scope(adp, key_id)
        pb = _scrub_api_key(_gk())
        after, eq = {**pb, **payload}, lambda f, _b, a: _km(pb, f, a)
        du = ("api-keys update", key_id, pb, after)
        return WW.dry_upd(*du, sorted(payload), _scrub_api_key, eq)
    req_org = adp.requested_organization_id()

    def _matches(obs):
        ok_o = req_org is None or WW.org_matches(req_org, obs.get("owner_principal_id"))
        same = all(_km(obs, f, v) for f, v in payload.items())
        return ok_o and obs.get("id") == key_id and same

    def _w():
        pa = ("api_keys", key_id, payload)
        return adp.update_item_json(*pa, resource_name="api key")

    rwk = {"obs": _gk, "ver": _matches, "yes": yes}
    rwk["bw"] = lambda: AM.require_api_key_write_scope(adp, key_id)
    chg = {"fields": sorted(payload)}
    res = WW.rw("api-keys update", "api-keys", key_id, chg, _w, **rwk)
    return _scrub_api_key(res["resource"])


def delete_key(client: Any, key_id: int, yes: bool = False, **opts: Any) -> dict:
    """Delete one API key by positive ID after scope checks."""
    dry_run = opts.get("dry_run", False)
    _vr(key_id > 0, "ak_pos")
    if dry_run:
        adp = _adapt(client)
        if adp.requested_organization_id() is not None:
            AM.require_api_key_write_scope(adp, key_id)
        p = f"/v2/api-keys/{key_id}"
        return WW.dry_p("api-keys delete", "DELETE", p, None, key_id)
    WW.chk_yes(dry_run, yes, _E["ak_dy"])
    return AM.delete_api_key_once(_adapt(client), key_id, url=opts.get("url", ""))
