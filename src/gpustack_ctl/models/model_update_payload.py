"""Model update request contract, CLI parsing, and schema validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any

from ..core import control_input as _ci
from ..core import errors as _er
from ..core import file_input as _fi
from ..core import structured_input as _si
from ..core import value_utils as _vu
from ..deploy.creation_verification import expected_model_configuration as _emc
from ..deploy.creation_verification import model_field_matches as _mfm
from . import configuration_identity as _cfg

MODEL_UPDATE_SCHEMA, NEUTRAL_FIELDS = _cfg.MODEL_UPDATE_SCHEMA, _cfg.NEUTRAL_FIELDS
MODEL_UPDATE_PROTECTED_FIELDS = _cfg.MODEL_UPDATE_PROTECTED_FIELDS
MODEL_UPDATE_VERSION_GATED_FIELDS = _cfg.MODEL_UPDATE_VERSION_GATED_FIELDS
SOURCE_IDENTITY_FIELDS, _w, _t = _cfg.SOURCE_IDENTITY_FIELDS, _cfg._w, _cfg._t
normalize_source, reviewed_property = _cfg.normalize_source, _cfg.reviewed_property
validate_model_update_request = _cfg.validate_model_update_request

_MU, _SOURCE_FIELDS = MODEL_UPDATE_SCHEMA, set(SOURCE_IDENTITY_FIELDS)
_GS = "name description categories meta generic_proxy native_anthropic_api access_policy;;source huggingface_repo_id huggingface_filename model_scope_model_id model_scope_file_path local_path;;replicas cluster_id placement_strategy distributed_inference_across_workers worker_selector gpu_selector gpu_type_selector distributable scaling_schedule;;items additionalProperties unevaluatedProperties unevaluatedItems contains not if then else propertyNames;;properties patternProperties $defs dependentSchemas;;allOf anyOf oneOf prefixItems;;default example examples"
_G7 = tuple(_w(x) for x in _GS.split(";;"))
_META_G, _SRC_G, _PLC_G, _NEST_KEYS, _N_MAP, _N_LST, _N_ANN = _G7
_SCH_R = "replicas_managed_by_scaling_schedule"
_SCH_FS = ["replicas", "scaling_schedule"]
_NK0 = ("extended_kv_cache", {"mode", "cache_service_id"})
_NEST_CHK = (_NK0, ("scaling_schedule", {"paused"}))
_BAD_KW, _D = ("$id", "$schema", "$dynamicRef", "$recursiveRef"), _er.DependencyError
_MV = {"bool": ("true|false|null", "true|false"), "int": ("INTEGER|null", "INTEGER")}
_MV["string"] = ("VALUE|null", "VALUE")
_VMSGS_S = "sch_val=Model update value does not satisfy the Server request schema.;;req_obj=Model update request must be an object.;;patch_obj=Model update patch must be an object.;;patch_confl=Model update patch conflicts with explicit fields.;;any_set=Provide at least one model setting to update.;;unsup_f=GPUStack does not support the requested model update fields.;;ro_f=GPUStack declares the requested model update fields read-only.;;unrev_f=Server field definitions do not match the reviewed compatibility policy.;;p_json=Model update patch must be a JSON object.;;p_keys=Model update patch keys must be non-empty strings.;;p_prot=Model update patch contains server-managed fields.;;oa_req=GPUStack OpenAPI schema is required to validate unknown model update fields.;;p_unsup=Model update patch contains fields unsupported by GPUStack.;;set_unsup=GPUStack does not declare the requested model setting.;;set_ro=GPUStack declares the requested model setting read-only.;;nest_unsup=GPUStack does not declare the requested nested model fields.;;not_pers=GPUStack accepted the model update but did not persist all requested fields.;;src_unsup=GPUStack model source is unsupported for update payload construction.;;miss_name=GPUStack model is missing required field name.;;miss_src=GPUStack model is missing required field source.;;bad_src_id=Source identity fields do not match the selected source.;;pj_max=Model update patch exceeds the input size limit.;;pj_obj=--patch-json must contain a JSON object.;;bp_arr=--backend-parameters-json must contain a JSON string array.;;sch_unavail=GPUStack model update request schema cannot be resolved safely.;;oa_unavail=GPUStack OpenAPI schema is unavailable; model update fields cannot be validated.;;m_sch=The Server computes replicas from an enabled scaling schedule; disable the schedule before setting replicas explicitly.;;m_rt=Success verifies saved settings; instance replacement and runtime verification are separate operations.;;m_pt=Use a sparse JSON object for multiple fields; omission preserves a field and explicit null clears a nullable field.;;m_bp=Replace backend parameters with one value. Repeat this option for multiple values; use --backend-parameter=--flag for values that start with '--'.;;m_bpj=Replace backend parameters with a JSON string array or null.;;m_dist=Distribute inference across Workers: true, false, or null to clear. New deployments also accept auto.;;m_plc=Placement strategy: binpack or spread. Omission preserves the existing value.;;h_pj=Apply a sparse JSON object patch for fields supported by GPUStack.;;h_pf=Apply a sparse JSON or YAML object patch read from PATH, or '-' for stdin.;;p_f_err=Unable to read model update patch file.;;p_f_type=--patch-file must contain a JSON or YAML mapping object."
_VMSGS = dict(p.split("=", 1) for p in _VMSGS_S.split(";;"))
_err, _vr = _cfg._errs(_VMSGS)
_MB = _fi.MAX_RECORD_BYTES
_PKW = {"allow_stdin": True, "require_private": False, "max_bytes": _MB}
_PKW |= {"invalid_reason": "patch_input_invalid", "error_message": _VMSGS["p_f_err"]}
_PKW["type_error_message"] = _VMSGS["p_f_type"]


class _Unset:
    def __repr__(self):
        return "UNSET"


UNSET = _Unset()


def _unavail():
    return _err("sch_unavail", "schema_unavailable", _D)


def _au(cond):
    if cond:
        raise _unavail()


def _write_validator_cls():
    from jsonschema import Draft202012Validator, validators
    from jsonschema.exceptions import ValidationError as SchemaValError

    def _ro(_v, read_only, _val, _s):
        if read_only is True:
            yield SchemaValError("The property is read-only.")

    return validators.extend(Draft202012Validator, {"readOnly": _ro})


def _ref_target(doc, ref, trail):
    pfxs = ("#/components/schemas/", "#/components/requestBodies/")
    bad = not isinstance(ref, str) or not ref.startswith(pfxs)
    _au(bad or ref in trail or len(trail) >= 16)
    try:
        return _cfg._ptr(doc, ref)
    except (KeyError, TypeError):
        raise _unavail() from None


def _norm_schema(s, doc, trail=(), depth=0, *, budget=None):
    budget = [4096] if budget is None else budget
    budget[0] -= 1
    _au(budget[0] < 0 or depth > 32 or not isinstance(s, (Mapping, bool)))
    if isinstance(s, bool):
        return s
    _au(any(k in s for k in _BAD_KW))
    res = dict(s)
    for ann in _N_ANN:
        res.pop(ann, None)
    if res.pop("nullable", False) is True and isinstance(res.get("type"), str):
        res["type"] = [res["type"], "null"]
    for bnd, exc in (("minimum", "exclusiveMinimum"), ("maximum", "exclusiveMaximum")):
        if type(res.get(exc)) is bool and res.pop(exc):
            _au(bnd not in res)
            res[exc] = res.pop(bnd)

    def _ns(x, tr=trail):
        return _norm_schema(x, doc, tr, depth + 1, budget=budget)

    for k in _N_MAP:
        if k in res:
            _au(not isinstance(res[k], Mapping))
            res[k] = {n: _ns(v) for n, v in res[k].items()}
    for k in _NEST_KEYS:
        if k in res:
            res[k] = _ns(res[k])
    for k in _N_LST:
        if k in res:
            _au(not isinstance(res[k], list))
            res[k] = [_ns(v) for v in res[k]]
    if "$ref" in res:
        ref = res.pop("$ref")
        tgt = _ns(_ref_target(doc, ref, trail), (*trail, ref))
        return {"allOf": [tgt, res]} if res else tgt
    return res


def _schema_props(s, doc, depth=0, *, trail=(), budget):
    budget[0] -= 1
    bad = depth > 32 or budget[0] < 0 or not isinstance(s, Mapping)
    bad_k = any(k in s for k in ("anyOf", "oneOf", "not", *_BAD_KW))
    _au(bad or bad_k or s.get("readOnly") is True)
    raw_p, raw_a = s.get("properties", {}), s.get("allOf", [])
    _au(not isinstance(raw_p, Mapping) or not isinstance(raw_a, list))
    props, ok_t = dict(raw_p), (Mapping, bool)
    for n, v in props.items():
        _au(not isinstance(n, str) or not isinstance(v, ok_t))
    decl, parts = "properties" in s, [(p, trail) for p in raw_a]
    if "$ref" in s:
        ref = s["$ref"]
        parts.append((_ref_target(doc, ref, trail), (*trail, ref)))
    for part, pt in parts:
        if part == {}:
            continue
        inh, inh_d = _schema_props(part, doc, depth + 1, trail=pt, budget=budget)
        decl |= inh_d
        for n, v in inh.items():
            props[n] = {"allOf": [props[n], v]} if n in props else v
    return props, decl


def model_update_properties(document):
    """Extract writable ModelUpdate request properties from an OpenAPI document."""
    from jsonschema import SchemaError

    _au(not isinstance(paths := document.get("paths"), Mapping))
    for p in ("/v2/models/{id}", "/models/{id}"):
        if isinstance(m := paths.get(p), Mapping) and isinstance(m.get("put"), Mapping):
            path = p
            break
    else:
        raise _unavail()
    try:
        body, trail = paths[path]["put"]["requestBody"], ()
        while isinstance(body, Mapping) and "$ref" in body:
            ref = body["$ref"]
            body, trail = _ref_target(document, ref, trail), (*trail, ref)
        sch = body["content"]["application/json"]["schema"]
        props, decl = _schema_props(sch, document, budget=[4096])
    except (KeyError, TypeError, SchemaError, RecursionError):
        raise _unavail() from None
    _au(not decl)
    return path, props


def field_schema(schema, document):
    """Resolve and validate one OpenAPI property schema for local checking."""
    from jsonschema import SchemaError

    wv = _write_validator_cls()
    try:
        res = _norm_schema(schema, document)
        wv.check_schema(res)
    except (RecursionError, SchemaError):
        raise _unavail() from None
    return res


def is_read_only(schema):
    """Return True if a normalized property schema or allOf branch is read-only."""
    if not isinstance(schema, Mapping):
        return False
    ok_r = schema.get("readOnly") is True
    return ok_r or any(is_read_only(p) for p in schema.get("allOf", []))


def validate_patch_value(field, value, schema):
    """Validate one patch field value against a resolved OpenAPI property schema."""
    try:
        err = next(_write_validator_cls()(schema).iter_errors(value), None)
    except RecursionError:
        raise _unavail() from None
    if err is not None:
        kw = {"fields": [field], "constraint": err.validator}
        raise _err("sch_val", "schema_value_invalid", **kw)


@dataclass(frozen=True, slots=True)
class ModelUpdateRequest:
    """Explicit fields and sparse patch for one model update."""

    values: Mapping[str, Any] = dataclass_field(default_factory=dict)
    patch: Mapping[str, Any] = dataclass_field(default_factory=dict)

    def __post_init__(self):
        _vr(not isinstance(self.values, Mapping), "req_obj", field="overrides")
        _vr(not isinstance(self.patch, Mapping), "patch_obj", field="patch")
        nv = validate_model_update_request(self.values) if self.values else {}
        np = validate_model_update_patch(self.patch)
        _vr(bool(ov := sorted(set(nv).intersection(np))), "patch_confl", fields=ov)
        merged = {**nv, **np}
        sched = merged.get("scaling_schedule")
        bad_s = isinstance(sched, dict) and sched.get("enabled") is True
        _vr(bad_s and "replicas" in merged, "m_sch", _SCH_R, fields=_SCH_FS)
        _vr(not nv and not np, "any_set")
        object.__setattr__(self, "values", nv)
        object.__setattr__(self, "patch", np)

    def as_dict(self):
        return dict(self.values)

    def patch_dict(self):
        return dict(self.patch)

    def all_values(self):
        return {**self.values, **self.patch}


@dataclass(frozen=True, slots=True)
class PreparedModelUpdate:
    payload: dict[str, Any]
    expected_fields: dict[str, Any]


def validate_model_update_server_capabilities(fields, *, openapi_document):
    """Require version-gated fields to be writable in the server schema."""
    gated = MODEL_UPDATE_VERSION_GATED_FIELDS | NEUTRAL_FIELDS.keys()
    if not (req := sorted(set(fields).intersection(gated))):
        return
    _, props = model_update_properties(openapi_document)
    unsup = [f for f in req if f not in props]
    _vr(bool(unsup), "unsup_f", "model_update_fields_unsupported", _D, fields=unsup)
    ro = [f for f in req if is_read_only(field_schema(props[f], openapi_document))]
    _vr(bool(ro), "ro_f", "model_update_fields_read_only", _D, fields=ro)
    nf = [f for f in req if f in NEUTRAL_FIELDS]
    unrev = [f for f in nf if not reviewed_property(f, props[f])]
    _vr(bool(unrev), "unrev_f", "unreviewed_field_schema", _D, fields=unrev)


def validate_model_update_patch(patch, *, openapi_document=None, require_openapi=False):
    """Validate a sparse patch and protect server-managed fields."""
    _vr(not isinstance(patch, Mapping), "p_json", field="patch")
    values = dict(patch)
    bad_k = any(not isinstance(k, str) or not k.strip() for k in values)
    _vr(bad_k, "p_keys", field="patch")
    prot = sorted(set(values).intersection(MODEL_UPDATE_PROTECTED_FIELDS))
    _vr(bool(prot), "p_prot", fields=prot)
    norm = {}
    if local := {k: v for k, v in values.items() if k in _MU}:
        norm.update(validate_model_update_request(local))
    if unk := {k: v for k, v in values.items() if k not in _MU}:
        if openapi_document is None:
            _vr(require_openapi, "oa_req", "schema_unavailable", _D, fields=sorted(unk))
            return norm | unk
        _, props = model_update_properties(openapi_document)
        undec = sorted(f for f in unk if f not in props)
        _vr(bool(undec), "p_unsup", fields=undec)
        for f, v in unk.items():
            ps = field_schema(props[f], openapi_document)
            _vr(is_read_only(ps), "p_prot", fields=[f])
            validate_patch_value(f, v, ps)
            norm[f] = v
    return norm


def validate_model_update_capabilities(adapter, request):
    """Validate server-dependent fields before resolving a model selector."""
    norm, pd = request.all_values(), request.patch_dict()
    unk = {f for f in pd if f not in _MU}
    req_k = request.as_dict().keys() & NEUTRAL_FIELDS.keys()
    vg = set(norm).intersection(MODEL_UPDATE_VERSION_GATED_FIELDS | req_k)
    nested = {}
    for f, ks in _NEST_CHK:
        if isinstance(v := norm.get(f), dict) and ks & v.keys():
            nested[f] = ks
    if not (all_f := unk | vg | nested.keys()):
        return
    try:
        doc = adapter.get_openapi_json()
    except (_D, _er.APIError) as exc:
        if isinstance(exc, _er.APIError) and exc.code != "remote_not_found":
            raise
        det = {"fields": sorted(all_f)}
        if isinstance(exc, _D) and exc.details:
            det["cause"] = exc.details
        raise _err("oa_unavail", "schema_unavailable", _D, **det) from exc
    if unk:
        p = {f: v for f, v in pd.items() if f in unk}
        validate_model_update_patch(p, openapi_document=doc, require_openapi=True)
    if nested:
        _, props = model_update_properties(doc)
        um = "model_update_fields_unsupported"
        rm = "model_update_fields_read_only"
        for f in sorted(nested):
            _vr(f not in props, "set_unsup", um, _D, fields=[f])
            s = field_schema(props[f], doc)
            _vr(is_read_only(s), "set_ro", rm, _D, fields=[f])
            validate_patch_value(f, norm[f], s)
            k, ms = nested[f] & norm[f].keys(), s.get("anyOf", [s])
            p = (m.get("properties") or {} for m in ms if isinstance(m, dict))
            _vr(not any(k <= x.keys() for x in p), "nest_unsup", um, _D, fields=[f])
    validate_model_update_server_capabilities(vg, openapi_document=doc)


def prepare_model_update(model, request):
    """Build one sparse model update payload after capability validation."""
    payload = build_model_update_payload(model, overrides=request)
    vals, sched = request.all_values(), _vu.get_field(model, "scaling_schedule")
    no_sch = "scaling_schedule" not in vals and _vu.get_field(sched, "enabled") is True
    chg_r = "replicas" in vals and vals["replicas"] != _vu.get_field(model, "replicas")
    _vr(no_sch and chg_r, "m_sch", _SCH_R, fields=_SCH_FS)
    exp = _emc(payload)
    return PreparedModelUpdate(payload, {f: exp[f] for f in vals})


def submit_model_update(adapter, *, model_id, prepared):
    """Submit one prepared update once; the caller classifies the outcome."""
    adapter.update_item_json(
        "models", model_id, prepared.payload, resource_name="model"
    )


def read_verified_model_update(adapter, *, model_id, prepared):
    """Read the accepted update back and verify every requested field."""
    after = adapter.get_item_json("models", model_id, resource_name="model")
    verify_model_update_persistence(after, prepared, model_id=model_id)
    return after


def verify_model_update_persistence(model_after, prepared, *, model_id=None):
    """Verify every explicit update field persisted on readback."""
    exp, ma = prepared.expected_fields, model_after
    if bad := [f for f, e in exp.items() if f not in ma or not _mfm(f, e, ma[f])]:
        ex = {} if model_id is None else {"model_id": model_id}
        kw = {"fields": sorted(bad), **ex}
        raise _err("not_pers", "fields_not_persisted", _D, **kw)


def _source_id_fields(source):
    fs = [(f, s) for f, s in _MU.items() if s.source == source and s.identity_role]
    _vr(not fs, "src_unsup", source=source)
    req = tuple(f for f, s in fs if s.identity_role == "required")
    return req, tuple(f for f, s in fs if s.identity_role == "optional")


def build_model_update_payload(model, *, overrides=None):
    """Construct a sparse ModelUpdate payload."""
    gf, s_n, js = _vu.get_field, _vu.string_or_none, _vu.jsonable
    if isinstance(overrides, ModelUpdateRequest):
        norm = overrides.all_values()
    else:
        norm = validate_model_update_request(dict(overrides)) if overrides else {}
    src = normalize_source(norm.get("source", gf(model, "source")))
    name = s_n(norm.get("name", gf(model, "name")), coerce=True, allow_enum=True)
    _vr(not name, "miss_name", field="name")
    _vr(src is None, "miss_src", field="source")
    old_src = normalize_source(gf(model, "source"))
    old_name = s_n(gf(model, "name"), coerce=True, allow_enum=True)
    src_chg = "source" in norm and src != old_src
    payload = {"name": name, "source": src}
    df = "distributed_inference_across_workers"
    if df not in norm and (obs := gf(model, df, UNSET)) is not UNSET:
        payload[df] = js(obs)
    be = s_n(gf(model, "backend"), coerce=True, allow_enum=True)
    no_be = "backend" not in norm and be == "Custom"
    if no_be and (gf(model, "run_command") or gf(model, "image_name")):
        payload["backend"] = "Custom"
    chg_n = old_name and name != old_name and "lora_list" not in norm
    if chg_n and (obs_l := gf(model, "lora_list", UNSET)) not in (UNSET, None):
        if isinstance(obs_l, list):
            pfx, rebased = f"{old_name}:", []
            for it in obs_l:
                ent = dict(it) if isinstance(it, Mapping) else it
                ln = ent.get("lora_name") if isinstance(ent, dict) else None
                if isinstance(ln, str) and ln.startswith(pfx):
                    ent["lora_name"] = ln[len(pfx) :]
                rebased.append(ent)
            obs_l = rebased
        payload["lora_list"] = js(obs_l)
    s_req, s_opt = _source_id_fields(src)
    allowed_id = set(s_req) | set(s_opt)
    bad_s = _SOURCE_FIELDS & norm.keys() - allowed_id
    bad_f = [f for f in bad_s if norm[f] is not None]
    _vr(bool(bad_id := sorted(bad_f)), "bad_src_id", source=src, fields=bad_id)
    if src_chg and old_src is not None:
        o_req, o_opt = _source_id_fields(old_src)
        payload.update({f: None for f in (*o_req, *o_opt)})
    for f in s_req:
        v = norm.get(f, UNSET)
        if v is UNSET and not src_chg:
            v = gf(model, f, UNSET)
        bad_v = v is UNSET or v is None or not str(v).strip()
        m_req = f"GPUStack model is missing required field {f}."
        _vr(bad_v, m_req, field=f, source=src)
        payload[f] = js(v)
    for f, v in norm.items():
        if f not in SOURCE_IDENTITY_FIELDS or f in allowed_id or v is None:
            payload[f] = js(v)
    return payload


def register_model_update_options(parser):
    """Register model update flags from the model update schema."""
    ag = parser.add_argument_group
    meta, src = ag("Metadata and access"), ag("Model source")
    plc, rt = ag("Replicas and placement"), ag("Runtime settings", _VMSGS["m_rt"])
    patch = ag("Patch input", _VMSGS["m_pt"])
    rp = rt.add_mutually_exclusive_group()
    rp.add_argument("--backend-parameters-json", help=_VMSGS["m_bpj"])
    bkw = {"action": "append", "dest": "backend_parameters", "help": _VMSGS["m_bp"]}
    rp.add_argument("--backend-parameter", **bkw)
    for f, spec in _MU.items():
        if f == "backend_parameters" or spec.cli_flag is None:
            continue
        g0 = plc if f in _PLC_G else rt
        grp = meta if f in _META_G else (src if f in _SRC_G else g0)
        jk = spec.cli_json_kind
        kw = {"dest": spec.cli_dest or (f"{f}_json" if jk else f), "default": UNSET}
        if jk is not None:
            kw["help"] = f"Replace {f} with a JSON {jk} or null."
            grp.add_argument(spec.cli_flag, **kw)
            continue
        if spec.kind in _MV:
            kw["metavar"] = _MV[spec.kind][0 if spec.nullable else 1]
        flags = [spec.cli_flag]
        if f == "distributed_inference_across_workers":
            flags.append("--distributed-inference-across-workers")
            kw["help"] = _VMSGS["m_dist"]
        elif f == "placement_strategy":
            kw["help"] = _VMSGS["m_plc"]
        grp.add_argument(*flags, **kw)
    ps = patch.add_mutually_exclusive_group()
    ps.add_argument("--patch-json", default=UNSET, help=_VMSGS["h_pj"])
    ps.add_argument("--patch-file", "-f", default=UNSET, help=_VMSGS["h_pf"])


def _parse_update_patch(args):
    rj, rf = getattr(args, "patch_json", UNSET), getattr(args, "patch_file", UNSET)
    if rj is UNSET and rf is UNSET:
        return {}
    if rj is not UNSET:
        sz = len(rj.encode("utf-8") if isinstance(rj, str) else rj)
        _vr(sz > _MB, "pj_max", option="--patch-json")
        parsed = _ci.parse_json_argument(rj, option="--patch-json")
        _vr(not isinstance(parsed, dict), "pj_obj", option="--patch-json")
        return parsed
    try:
        return _si.load_structured_file_or_stdin(rf, **_PKW)
    except _er.ValidationError as exc:
        exc.details.setdefault("option", "--patch-file")
        raise


_BV = {"null": None, "true": True, "false": False}
_JK = {"object": dict, "list": list}


def build_model_update_request(args):
    """Convert parsed CLI update arguments into a validated ModelUpdateRequest."""
    vals = {}
    for f, spec in _MU.items():
        if f == "backend_parameters":
            continue
        jk = spec.cli_json_kind
        arg = spec.cli_dest or (f if jk is None else f"{f}_json")
        if (v := getattr(args, arg, UNSET)) is UNSET:
            continue
        if jk is None:
            opt = spec.cli_flag or f"--{f.replace('_', '-')}"
            if spec.kind == "string":
                vals[f] = None if v == "null" else v
            elif spec.kind == "bool":
                _vr(v not in _BV, f"{opt} must be true, false, or null.", option=opt)
                vals[f] = _BV[v]
            elif spec.kind == "int":
                try:
                    ok_i = _cfg._is_int(v)
                    vals[f] = v if ok_i else (None if v == "null" else int(v))
                except (TypeError, ValueError) as exc:
                    exp = "an integer or null" if spec.nullable else "an integer"
                    raise _err(f"{opt} must contain {exp}.", option=opt) from exc
            else:
                vals[f] = v
            continue
        opt = spec.cli_flag or arg
        p, et = _ci.parse_json_argument(v, option=opt), _JK.get(jk)
        m = f"{spec.cli_flag} must contain a JSON {jk} or null."
        _vr(p is not None and et is not None and not isinstance(p, et), m, option=opt)
        vals[f] = p
    rj = getattr(args, "backend_parameters_json", None)
    rep = getattr(args, "backend_parameters", None)
    if rj is not None and rj is not UNSET:
        bp = _ci.parse_json_argument(rj, option="--backend-parameters-json")
        bad_bp = not isinstance(bp, list) or any(not isinstance(x, str) for x in bp)
        _vr(bp is not None and bad_bp, "bp_arr", option="--backend-parameters-json")
        vals["backend_parameters"] = bp
    elif rep is not None and rep is not UNSET:
        vals["backend_parameters"] = list(rep)
    return ModelUpdateRequest(vals, patch=_parse_update_patch(args))
