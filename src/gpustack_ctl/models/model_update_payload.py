"""Model update request contract, CLI parsing, and schema validation."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import InitVar, dataclass
from dataclasses import field as dataclass_field
from typing import Any

from ..core import control_input as _ci
from ..core import errors as _er
from ..core import file_input as _fi
from ..core import redaction as _rd
from ..core import structured_input as _si
from ..core import value_utils as _vu
from ..core.redaction import TOKEN_PREFIXES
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
_VMSGS_S = "sch_val=Model update value does not satisfy the Server request schema.;;req_obj=Model update request must be an object.;;patch_obj=Model update patch must be an object.;;patch_confl=Model update patch conflicts with explicit fields.;;any_set=Provide at least one model setting to update.;;unsup_f=GPUStack does not support the requested model update fields.;;ro_f=GPUStack declares the requested model update fields read-only.;;unrev_f=Server field definitions do not match the reviewed compatibility policy.;;p_json=Model update patch must be a JSON object.;;p_keys=Model update patch keys must be non-empty strings.;;p_prot=Model update patch contains server-managed fields.;;oa_req=GPUStack OpenAPI schema is required to validate unknown model update fields.;;p_unsup=Model update patch contains fields unsupported by GPUStack.;;set_unsup=GPUStack does not declare the requested model setting.;;set_ro=GPUStack declares the requested model setting read-only.;;nest_unsup=GPUStack does not declare the requested nested model fields.;;not_pers=GPUStack accepted the model update but did not persist all requested fields.;;src_unsup=GPUStack model source is unsupported for update payload construction.;;miss_name=GPUStack model is missing required field name.;;miss_src=GPUStack model is missing required field source.;;bad_src_id=Source identity fields do not match the selected source.;;pj_max=Model update patch exceeds the input size limit.;;pj_obj=--patch-json must contain a JSON object.;;bp_arr=--backend-parameters-json must contain a JSON string array.;;sch_unavail=GPUStack model update request schema cannot be resolved safely.;;oa_unavail=GPUStack OpenAPI schema is unavailable; model update fields cannot be validated.;;m_sch=The Server computes replicas from an enabled scaling schedule; disable the schedule before setting replicas explicitly.;;m_rt=Success verifies saved settings; instance replacement and runtime verification are separate operations.;;m_pt=Use a sparse JSON object for multiple fields; omission preserves a field and explicit null clears a nullable field.;;m_bp=Replace backend parameters with one value. Repeat this option for multiple values; use --backend-parameter=--flag for values that start with '--'.;;m_bpj=Replace backend parameters with a JSON string array or null.;;m_sbp=Add or replace one backend parameter while preserving others; repeat for multiple entries and use --set-backend-parameter=--flag for values starting with '--'.;;m_rbp=Remove one backend parameter by flag name ('--flag') or exact entry ('--flag=VALUE'); repeat for multiple removals and use --remove-backend-parameter=--flag.;;m_senv=Set one environment variable as KEY=VALUE while preserving others; repeat for multiple keys.;;m_uenv=Remove one environment variable by KEY while preserving others; repeat for multiple keys.;;bp_inc_confl=--set-backend-parameter and --remove-backend-parameter cannot combine with --backend-parameters-json, --backend-parameter, or backend_parameters.;;bp_dup=Duplicate backend parameter option in --set-backend-parameter or --remove-backend-parameter.;;bp_sr_confl=--set-backend-parameter and --remove-backend-parameter cannot target the same parameter.;;bp_item=Backend parameter must be '--flag' or '--flag=VALUE' on a single line (do not combine flag and value with spaces in one token).;;bp_rem=Backend parameter removal must specify a single-line '--flag' or '--flag=VALUE' (do not combine flag and value with spaces in one token).;;bp_sec=Backend parameters contain sensitive credentials or unsafe plugin options.;;bp_lim=Backend parameters exceed size limits (at most 128 items and 8192 characters).;;bp_inv=Backend parameters contain invalid syntax, control characters, or duplicate options.;;bp_cc=Backend parameter compilation-config contains invalid JSON.;;img_bv_both=Cannot set both image_name and backend_version; clear one field with null or switch backend.;;img_bv_cur_bv=Cannot set image_name while backend_version is set on the model; also clear backend_version with null or switch backend.;;img_bv_cur_img=Cannot set backend_version while image_name is set on the model; also clear image_name with null or switch backend.;;env_inc_confl=--set-env and --unset-env cannot combine with --env-json or env.;;env_kv=--set-env entries must use KEY=VALUE with a non-empty single-line key.;;env_dup=Duplicate key in --set-env or --unset-env.;;env_confl=--set-env and --unset-env cannot target the same key.;;env_key=--unset-env must specify a non-empty single-line key without '='.;;env_sec=Environment variable update contains sensitive field names or inline secrets.;;env_lim=Environment variables exceed size limits (at most 128 entries and 8192 characters).;;m_dist=Distribute inference across Workers: true, false, or null to clear. New deployments also accept auto.;;m_plc=Placement strategy: binpack or spread. Omission preserves the existing value.;;h_pj=Apply a sparse JSON object patch for fields supported by GPUStack.;;h_pf=Apply a sparse JSON or YAML object patch read from PATH, or '-' for stdin.;;p_f_err=Unable to read model update patch file.;;p_f_type=--patch-file must contain a JSON or YAML mapping object."
_VMSGS = dict(p.split("=", 1) for p in _VMSGS_S.split(";;"))
_err, _vr = _cfg._errs(_VMSGS)
_MB = _fi.MAX_RECORD_BYTES
_PKW = {"allow_stdin": True, "require_private": False, "max_bytes": _MB}
_PKW |= {"invalid_reason": "patch_input_invalid", "error_message": _VMSGS["p_f_err"]}
_PKW["type_error_message"] = _VMSGS["p_f_type"]


_LEGACY_BP_OPT = re.compile(
    r"--([A-Za-z][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*)(?:=(.*)|[ \t]+(\S.*))?",
    re.A,
)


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


def _bp_canon(name: str) -> str:
    return name[3:] if name.startswith("no-") and len(name) > 3 else name


def _parse_bp_option(
    raw: Any, *, allow_value: bool = True, field: str, canonicalize: bool = True
) -> tuple[str, str | None]:
    msg_k = "bp_item" if field == "set_backend_parameters" else "bp_rem"
    _vr(
        not isinstance(raw, str) or _cfg._ctl(raw) or not raw.strip(),
        msg_k,
        field=field,
    )
    m = _cfg._OPTION.fullmatch(raw)
    _vr(m is None, msg_k, field=field)
    name, arg = m.groups()
    _vr(not allow_value and arg is not None, "bp_rem", field=field, parameter=raw)
    return (_bp_canon(name) if canonicalize else name), arg


def legacy_space_backend_parameters(values: Any) -> frozenset[str]:
    """Return existing '--flag value' legacy tokens present in a parameter list."""
    if not isinstance(values, list):
        return frozenset()
    return frozenset(
        s
        for s in values
        if isinstance(s, str)
        and _cfg._OPTION.fullmatch(s) is None
        and _cfg._LEGACY_OPT_SPACE.fullmatch(s) is not None
    )


def _validate_bp_security_and_limits(
    values: list[str],
    backend: Any,
    *,
    allow_legacy_space: bool = False,
    allowed_legacy_parameters: frozenset[str] = frozenset(),
) -> None:
    issue = _cfg.backend_parameters_issue(values, backend)
    if issue in {"redacted_secret", "unsafe_value"}:
        raise _err("bp_sec", issue, field="backend_parameters")
    if issue is not None:
        too_big = isinstance(values, list) and (
            len(values) > 128
            or (
                all(isinstance(s, str) for s in values) and sum(map(len, values)) > 8192
            )
        )
        if too_big:
            raise _err("bp_lim", issue, field="backend_parameters")
        bad_el = not isinstance(values, list) or any(_cfg._ctl(s) for s in values)
        ok_b = backend is None or isinstance(backend, str)
        if not bad_el and ok_b and _cfg.backend_parameter_items(values) is not None:
            raise _err("bp_cc", issue, field="backend_parameters")
        raise _err("bp_inv", issue, field="backend_parameters")
    if not allow_legacy_space and any(
        isinstance(s, str)
        and s not in allowed_legacy_parameters
        and _cfg._OPTION.fullmatch(s) is None
        and _cfg._LEGACY_OPT_SPACE.fullmatch(s) is not None
        for s in values
    ):
        raise _err("bp_inv", "invalid_backend_parameters", field="backend_parameters")


def _norm_legacy_bp_tok(tok: str) -> str:
    if _cfg._OPTION.fullmatch(tok) is not None:
        return tok
    if (m := _LEGACY_BP_OPT.fullmatch(tok)) is not None:
        name, eq_arg, sp_arg = m.groups()
        arg = eq_arg if eq_arg is not None else sp_arg
        if arg is not None:
            return f"--{name}={arg}"
    return tok


def _validate_env_security_and_limits(
    env_map: Mapping[str, str], *, check_secrets: bool
) -> None:
    if _cfg.environment_issue(dict(env_map)) is not None:
        raise _err("env_kv", "invalid_environment", field="env")
    total = sum(len(k) + len(v) for k, v in env_map.items())
    if len(env_map) > 128 or total > 8192:
        raise _err("env_lim", "invalid_environment", field="env")
    if not check_secrets:
        return
    for k, v in env_map.items():
        line = f"{k}={v}"
        low = v.strip().lower()
        tok = "/" not in low and len(low) >= 12 and low.startswith(TOKEN_PREFIXES)
        red = _rd.redact_sensitive_fields({k: v}) != {k: v}
        inl = _rd.scrub_log_text(line, preserve_url_locations=True) != line
        url = _rd.redact_url_credentials(v, preserve_locations=True) != v
        if red or inl or url or tok:
            raise _err("env_sec", "redacted_secret", field="env")


def _span_matches_removal(
    toks: list[str], raw_name: str | None, rem_name: str, rem_arg: str | None
) -> bool:
    if raw_name != rem_name:
        return False
    if rem_arg is None:
        return True
    if len(toks) == 2:
        return toks[1] == rem_arg
    norm = _norm_legacy_bp_tok(toks[0])
    m = _cfg._OPTION.fullmatch(norm)
    return m is not None and m.group(2) == rem_arg


def parse_set_env_entries(raw_entries: Any) -> dict[str, str]:
    """Parse repeatable KEY=VALUE entries for --set-env into a mapping."""
    if raw_entries in (None, UNSET):
        return {}
    _vr(not isinstance(raw_entries, (list, tuple)), "env_kv", option="--set-env")
    senv: dict[str, str] = {}
    for raw in raw_entries:
        _vr(not isinstance(raw, str) or "=" not in raw, "env_kv", option="--set-env")
        k, _, v = raw.partition("=")
        bad_e = not k.strip() or _cfg._ctl(k) or _cfg._ctl(v)
        _vr(bad_e, "env_kv", option="--set-env")
        _vr(k in senv, "env_dup", option="--set-env", key=k)
        senv[k] = v
    return senv


@dataclass(frozen=True, slots=True)
class ModelUpdateRequest:
    """Explicit fields, sparse patch, and incremental edits for one model update."""

    values: Mapping[str, Any] = dataclass_field(default_factory=dict)
    patch: Mapping[str, Any] = dataclass_field(default_factory=dict)
    set_backend_parameters: tuple[str, ...] = ()
    remove_backend_parameters: tuple[str, ...] = ()
    set_env: Mapping[str, str] = dataclass_field(default_factory=dict)
    unset_env: tuple[str, ...] = ()
    _bp_validated: InitVar[bool] = dataclass_field(default=False, kw_only=True)
    allow_legacy_space: InitVar[bool] = dataclass_field(default=False, kw_only=True)
    allowed_legacy_parameters: InitVar[frozenset[str]] = dataclass_field(
        default=frozenset(), kw_only=True
    )

    def __post_init__(
        self,
        _bp_validated: bool,
        allow_legacy_space: bool,
        allowed_legacy_parameters: frozenset[str],
    ):
        _vr(not isinstance(self.values, Mapping), "req_obj", field="overrides")
        _vr(not isinstance(self.patch, Mapping), "patch_obj", field="patch")
        bad_sbp = not isinstance(self.set_backend_parameters, (list, tuple))
        _vr(bad_sbp, "bp_item", field="set_backend_parameters")
        bad_rbp = not isinstance(self.remove_backend_parameters, (list, tuple))
        _vr(bad_rbp, "bp_rem", field="remove_backend_parameters")
        _vr(not isinstance(self.set_env, Mapping), "env_kv", field="set_env")
        bad_uenv = not isinstance(self.unset_env, (list, tuple))
        _vr(bad_uenv, "env_key", field="unset_env")
        sbp = tuple(self.set_backend_parameters)
        rbp = tuple(self.remove_backend_parameters)
        senv = dict(self.set_env)
        uenv = tuple(self.unset_env)
        seen_sbp: set[str] = set()
        for item in sbp:
            ck, _ = _parse_bp_option(
                item, allow_value=True, field="set_backend_parameters"
            )
            _vr(
                ck in seen_sbp, "bp_dup", field="set_backend_parameters", parameter=item
            )
            seen_sbp.add(ck)
        if sbp:
            _validate_bp_security_and_limits(list(sbp), None)
        seen_rbp: dict[str, set[str | None]] = {}
        for item in rbp:
            ck, rarg = _parse_bp_option(
                item, allow_value=True, field="remove_backend_parameters"
            )
            prev = seen_rbp.setdefault(ck, set())
            dup = bool(prev) if rarg is None else (None in prev or rarg in prev)
            _vr(
                dup,
                "bp_dup",
                field="remove_backend_parameters",
                parameter=item,
            )
            prev.add(rarg)
        _vr(
            bool(seen_sbp & seen_rbp.keys()),
            "bp_sr_confl",
            fields=sorted(seen_sbp & seen_rbp.keys()),
        )
        for k, v in senv.items():
            bad_e = not isinstance(k, str) or not isinstance(v, str)
            bad_e = bad_e or not k.strip() or "=" in k or _cfg._ctl(k) or _cfg._ctl(v)
            _vr(bad_e, "env_kv", field="set_env")
        if senv:
            _validate_env_security_and_limits(senv, check_secrets=True)
        seen_uenv: set[str] = set()
        for k in uenv:
            bad_u = not isinstance(k, str) or not k.strip() or "=" in k or _cfg._ctl(k)
            _vr(bad_u, "env_key", field="unset_env")
            _vr(k in seen_uenv, "env_dup", field="unset_env", key=k)
            seen_uenv.add(k)
        _vr(
            bool(senv.keys() & seen_uenv),
            "env_confl",
            fields=sorted(senv.keys() & seen_uenv),
        )
        nv = validate_model_update_request(self.values) if self.values else {}
        np = validate_model_update_patch(self.patch)
        _vr(bool(ov := sorted(set(nv).intersection(np))), "patch_confl", fields=ov)
        merged = {**nv, **np}
        if (bp_val := merged.get("backend_parameters")) is not None and not (
            sbp or rbp or _bp_validated
        ):
            _validate_bp_security_and_limits(
                bp_val,
                None,
                allow_legacy_space=allow_legacy_space,
                allowed_legacy_parameters=frozenset(allowed_legacy_parameters),
            )
        _vr(
            "backend_parameters" in merged and bool(sbp or rbp),
            "bp_inc_confl",
            field="backend_parameters",
        )
        _vr("env" in merged and bool(senv or uenv), "env_inc_confl", field="env")
        sched = merged.get("scaling_schedule")
        bad_s = isinstance(sched, dict) and sched.get("enabled") is True
        _vr(bad_s and "replicas" in merged, "m_sch", _SCH_R, fields=_SCH_FS)
        has_inc = bool(sbp or rbp or senv or uenv)
        _vr(not nv and not np and not has_inc, "any_set")
        object.__setattr__(self, "values", nv)
        object.__setattr__(self, "patch", np)
        object.__setattr__(self, "set_backend_parameters", sbp)
        object.__setattr__(self, "remove_backend_parameters", rbp)
        object.__setattr__(self, "set_env", senv)
        object.__setattr__(self, "unset_env", uenv)

    def has_incremental_edits(self) -> bool:
        return bool(
            self.set_backend_parameters
            or self.remove_backend_parameters
            or self.set_env
            or self.unset_env
        )

    def as_dict(self):
        return dict(self.values)

    def patch_dict(self):
        return dict(self.patch)

    def all_values(self):
        return {**self.values, **self.patch}


def resolve_incremental_model_update(
    model: Mapping[str, Any], request: ModelUpdateRequest
) -> tuple[ModelUpdateRequest, list[dict[str, Any]]]:
    """Resolve incremental backend_parameters and env edits against the current model."""
    if not request.has_incremental_edits():
        return request, []
    vals = dict(request.values)
    warns: list[dict[str, Any]] = []
    gf = _vu.get_field
    did_inc_bp = bool(
        request.set_backend_parameters or request.remove_backend_parameters
    )
    if did_inc_bp:
        cur_raw = gf(model, "backend_parameters", None)
        bad_cur = cur_raw is not None and (
            not isinstance(cur_raw, list)
            or any(not isinstance(x, str) for x in cur_raw)
        )
        _vr(bad_cur, "bp_inv", "invalid_backend_parameters", field="backend_parameters")
        spans: list[tuple[list[str], str | None, str | None]] = []
        cur_list = list(cur_raw) if isinstance(cur_raw, list) else []
        i = 0
        while i < len(cur_list):
            tok = cur_list[i]
            if (m := _LEGACY_BP_OPT.fullmatch(tok)) is not None:
                name, eq_arg, sp_arg = m.groups()
                arg = eq_arg if eq_arg is not None else sp_arg
                cn = _bp_canon(name)
                if (
                    arg is None
                    and i + 1 < len(cur_list)
                    and not cur_list[i + 1].startswith("--")
                ):
                    spans.append(([tok, cur_list[i + 1]], name, cn))
                    i += 2
                else:
                    spans.append(([tok], name, cn))
                    i += 1
            else:
                spans.append(([tok], None, None))
                i += 1
        removed_any = False
        for rem_raw in request.remove_backend_parameters:
            rname, rarg = _parse_bp_option(
                rem_raw,
                allow_value=True,
                field="remove_backend_parameters",
                canonicalize=False,
            )
            kept = [
                (toks, rn, c)
                for toks, rn, c in spans
                if not _span_matches_removal(toks, rn, rname, rarg)
            ]
            if len(kept) == len(spans):
                safe_p = (
                    "[REDACTED]" if _rd.has_credential_arguments([rem_raw]) else rem_raw
                )
                warns.append(
                    {
                        "code": "backend_parameter_not_found",
                        "message": f"Backend parameter {safe_p} was not set on this model.",
                        "details": {"parameter": safe_p},
                    }
                )
            else:
                spans = kept
                removed_any = True
        for set_raw in request.set_backend_parameters:
            sk, _ = _parse_bp_option(
                set_raw, allow_value=True, field="set_backend_parameters"
            )
            sname, _ = _parse_bp_option(
                set_raw,
                allow_value=True,
                field="set_backend_parameters",
                canonicalize=False,
            )
            idx = next((j for j, (_, _, c) in enumerate(spans) if c == sk), None)
            if idx is None:
                spans.append(([set_raw], sname, sk))
            else:
                spans = [
                    ([set_raw], sname, sk) if j == idx else (toks, rn, c)
                    for j, (toks, rn, c) in enumerate(spans)
                    if j == idx or c != sk
                ]
        merged_bp = [t for toks, _, _ in spans for t in toks]
        if cur_raw is None and not request.set_backend_parameters and not removed_any:
            vals["backend_parameters"] = None
        else:
            vals["backend_parameters"] = merged_bp
            backend = gf(model, "backend", None)
            allowed_legacy = legacy_space_backend_parameters(cur_list)
            _validate_bp_security_and_limits(
                merged_bp, backend, allowed_legacy_parameters=allowed_legacy
            )
    if request.set_env or request.unset_env:
        cur_env_raw = gf(model, "env", None)
        _vr(
            cur_env_raw is not None and _cfg.environment_issue(cur_env_raw) is not None,
            "env_kv",
            field="env",
        )
        merged_env = dict(cur_env_raw) if isinstance(cur_env_raw, Mapping) else {}
        removed_env = False
        for uk in request.unset_env:
            if uk not in merged_env:
                warns.append(
                    {
                        "code": "env_key_not_found",
                        "message": f"Environment variable {uk} was not set on this model.",
                        "details": {"key": uk},
                    }
                )
            else:
                del merged_env[uk]
                removed_env = True
        merged_env.update(request.set_env)
        if cur_env_raw is None and not request.set_env and not removed_env:
            vals["env"] = None
        else:
            vals["env"] = merged_env
            _validate_env_security_and_limits(merged_env, check_secrets=False)
    return ModelUpdateRequest(
        vals, patch=request.patch, _bp_validated=did_inc_bp
    ), warns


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
    has_img = "image_name" in norm and norm["image_name"] is not None
    has_bv = "backend_version" in norm and norm["backend_version"] is not None
    be_new = (
        s_n(norm.get("backend"), coerce=True, allow_enum=True)
        if "backend" in norm
        else None
    )
    be_norm = be.strip().lower() if isinstance(be, str) else None
    be_new_norm = be_new.strip().lower() if isinstance(be_new, str) else None
    be_sw = be_new_norm is not None and be_new_norm != be_norm
    cur_bv = bool(gf(model, "backend_version"))
    cur_img = bool(gf(model, "image_name"))
    clr_bv = "backend_version" in norm and norm["backend_version"] is None
    clr_img = "image_name" in norm and norm["image_name"] is None
    c1 = has_img and has_bv
    c2 = has_img and cur_bv and not cur_img and not be_sw and not clr_bv
    c3 = has_bv and cur_img and not be_sw and not clr_img
    if c1 or c2 or c3:
        mk = "img_bv_both" if c1 else ("img_bv_cur_bv" if c2 else "img_bv_cur_img")
        raise _err(
            mk,
            "image_backend_version_conflict",
            fields=["backend_version", "image_name"],
        )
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
    rt.add_argument(
        "--set-backend-parameter",
        action="append",
        dest="set_backend_parameters",
        help=_VMSGS["m_sbp"],
    )
    rt.add_argument(
        "--remove-backend-parameter",
        action="append",
        dest="remove_backend_parameters",
        help=_VMSGS["m_rbp"],
    )
    rt.add_argument(
        "--set-env",
        action="append",
        dest="set_env",
        help=_VMSGS["m_senv"],
    )
    rt.add_argument(
        "--unset-env",
        action="append",
        dest="unset_env",
        help=_VMSGS["m_uenv"],
    )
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
    sbp_raw = getattr(args, "set_backend_parameters", None)
    rbp_raw = getattr(args, "remove_backend_parameters", None)
    senv_raw = getattr(args, "set_env", None)
    uenv_raw = getattr(args, "unset_env", None)
    sbp = () if sbp_raw in (None, UNSET) else tuple(sbp_raw)
    rbp = () if rbp_raw in (None, UNSET) else tuple(rbp_raw)
    senv = parse_set_env_entries(senv_raw)
    uenv = () if uenv_raw in (None, UNSET) else tuple(uenv_raw)
    seen_u: set[str] = set()
    for k in uenv:
        bad_u = not isinstance(k, str) or not k.strip() or "=" in k or _cfg._ctl(k)
        _vr(bad_u, "env_key", option="--unset-env")
        _vr(k in seen_u, "env_dup", option="--unset-env", key=k)
        seen_u.add(k)
    return ModelUpdateRequest(
        vals,
        patch=_parse_update_patch(args),
        set_backend_parameters=sbp,
        remove_backend_parameters=rbp,
        set_env=senv,
        unset_env=uenv,
    )
