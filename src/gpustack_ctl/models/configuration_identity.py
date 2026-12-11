"""Canonical, redacted model configuration identity and policy checks."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from json import JSONDecodeError

from ..core import errors as _er
from ..core import redaction as _rd
from ..core import value_utils as _vu
from ..core.redaction import TOKEN_PREFIXES

_MISSING, _UNSET, _V = object(), object(), _er.ValidationError


def _w(s):
    return frozenset(s.split())


def _t(s):
    return tuple(s.split())


def _z(ks, *vs):
    return dict(zip(ks, vs, strict=True))


def _ns(v):
    return isinstance(v, str) and bool(v.strip())


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _pint(v):
    return _is_int(v) and v > 0


def _strs(v, *, su=False):
    ok = isinstance(v, list) and all(isinstance(x, str) for x in v)
    return (ok and v == sorted(set(v))) if su else ok


def _kv_str(v):
    return isinstance(v, dict) and all(
        isinstance(z, str) for kv in v.items() for z in kv
    )


def _ptr(doc, ref):
    for p in ref[2:].split("/"):
        doc = doc[p.replace("~1", "/").replace("~0", "~")]
    return doc


def _errs(msgs, rsn=(), dflt=_V, *, none_if_empty=False, neg=False):
    rm = dict(rsn)

    def err(k, r=None, cls=dflt, *, code=None, **d):
        rv = rm.get(k) if r is None else r
        det = {"reason": rv, **d} if rv else d
        kw = {"details": (det or None) if none_if_empty else det}
        if code is not None:
            kw["code"] = code
        return cls(msgs.get(k, k), **kw)

    def req(cond, k, r=None, cls=dflt, **d):
        if (not cond) if neg else cond:
            raise err(k, r, cls, **d)

    return err, req


def scrub_public(value, *, preserve_locations=True, drop_fields=None):
    """Redact sensitive fields, URL credentials, and inline secrets."""
    kw = {} if drop_fields is None else {"drop_fields": drop_fields}
    s = _rd.redact_sensitive_fields(value, **kw)
    u = _rd.redact_url_credentials(s, preserve_locations=preserve_locations)
    return _rd.scrub_inline_secrets(u, preserve_url_locations=preserve_locations)


def _sdict(value, pres=True):
    s = scrub_public(_vu.jsonable(value), preserve_locations=pres)
    return s if isinstance(s, dict) else {}


_CM_S = "unsup= contains unsupported fields.;;sarr= must be a string array.;;inull= must be an integer or null.;;inull_eq==must be an integer or null.;;bool= must be boolean.;;req= is required.;;pct==must be an integer from 0 to 100.;;snull==must be a string or null.;;slice= partition profile cannot use slicing percentages.;;sl_m==is required for a sliced request.;;sl_c==must be positive for a sliced request.;;sp=Speculative config contains unsupported fields or value types.;;num==must be numeric or null.;;kvm= must be local or shared or null.;;pi==must be a positive integer.;;pin==must be a positive integer or null.;;kvs=A shared extended KV cache requires cache_service_id.;;nni==must be a non-negative integer or null.;;oarr= must be an object array.;;sch_e==is required when scaling schedule is enabled.;;sch_rs=At least one rule is required when scaling schedule is enabled.;;sch_r==is required for every enabled scaling rule.;;str_eq==must be a string.;;r_req==is required for every scaling rule.;;nn_i==must be a non-negative integer.;;rname=rule name must be a string or null.;;lsrc= must be a supported source string.;;uns= is unsupported.;;sn= must be a string or null.;;s= must be a string.;;ne= must be a non-empty string.;;i= must be an integer.;;ge0= must be zero or greater.;;bn= must be a boolean or null.;;arr= must be a JSON array or null.;;obj= must be a JSON object or null.;;ss= must map strings to strings.;;neut=This workflow supports only the reviewed neutral value.;;nesn= must be a non-empty string or null.;;nn= cannot be null.;;mobj=Model update request must be an object."
_CM = dict(p.split("=", 1) for p in _CM_S.split(";;"))


def _chk(ok, fld, k, **d):
    if ok:
        return
    m = _CM.get(k, k)
    if m[0] == " ":
        m = f"{fld}{m}"
    elif m[0] == "=":
        m = f"{fld.rsplit('.', 1)[-1]} {m[1:]}"
    raise _V(m, details={"field": fld, **d})


def _ctl(v):
    return not isinstance(v, str) or any(c in v for c in "\n\r\x00")


CONFIGURATION_REVISION_VERSION = 1
_G1 = "env run_command meta description;;id owner_principal_id ready_replicas created_at updated_at has_stale_lora_instances state state_message role_status stale degradations restarting_since deleted_at;;gpu_type_selector scaling_schedule revision_history_limit;;name source replicas backend;;enabled mode cache_service_id ram_ratio ram_size chunk_size;;enabled paused baseline_replicas rules;;gpustack_control_deployment_name gpustack_control_route_name;;enabled algorithm draft_model num_draft_tokens ngram_min_match_length ngram_max_match_length;;eagle3 mtp ngram;;version server_url schema_fields not_applicable_fields fingerprint"
_GS = tuple(_w(s) for s in _G1.split(";;"))
EXTERNAL_CONFIGURATION_FIELDS = _ECF = _GS[0]
MODEL_UPDATE_PROTECTED_FIELDS, MODEL_UPDATE_VERSION_GATED_FIELDS = _GS[1:3]
_CORE_FIELDS, _KV_F, _SCH_F, _META_NAMES, _SPEC_FIELDS, _SPEC_ALGOS, _REQ_EV_K = _GS[3:]
_PRF = PRESERVED_CONFIGURATION_FIELDS = frozenset({"description"})
NEUTRAL_FIELDS = {"roles": None, "disaggregation": None, "gather": None}
_SCHEMA_NAMES = ("ModelCreate", "ModelUpdate", "ModelPublic")
_LORA_K = _t("lora_repo_name huggingface_filename model_scope_file_path local_path")
_OPT_RE = r"--([A-Za-z][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*)(?:=(.*))?"
_OPTION = re.compile(_OPT_RE, re.A)
_LEGACY_OPT_SPACE = re.compile(
    r"^--([A-Za-z][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*)[ \t]+(\S.*)$",
    re.A,
)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}", re.A)
_HASH = re.compile(r"[0-9a-f]{64}", re.A)
_PLAN_ID = re.compile(r"plan-[0-9a-f]{12}", re.A)
_P_SEL = re.compile(r"recommended|fallback", re.A)
_SPEC_INTS = _t("num_draft_tokens ngram_min_match_length ngram_max_match_length")
_PLUGIN_OPT = re.compile(r"--[A-Za-z0-9_-]*plugin(?:[.=]|\s|$)", re.I)
_R = "#/components/schemas/"
_REV_MEMBERS = {
    "roles": {"type": "array", "items": {"$ref": f"{_R}RoleSpec"}},
    **{k: {"$ref": f"{_R}{k.title()}Spec"} for k in ("disaggregation", "gather")},
}
_YR_S, _GE0 = 366 * 24 * 3600, _w("replicas cluster_id revision_history_limit")
_PK = "accelerator_partitioned_profile"
_MK, _CK = "accelerator_sliced_memory_percentage", "accelerator_sliced_cores_percentage"


@dataclass(frozen=True, slots=True)
class ModelUpdateField:
    """Field definition for model update validation and CLI flags."""

    kind: str
    nullable: bool = True
    choices: tuple[str, ...] = ()
    element_kind: str | None = None
    cli_flag: str | None = None
    cli_dest: str | None = None
    cli_json_kind: str | None = None
    source: str | None = None
    identity_role: str | None = None


_CH_S = "src:huggingface modelscope model_scope local_path;;ps:spread binpack;;pol:public authed allowed_users allowed_principals"
_CH_MAP = {k: _t(v) for k, v in (x.split(":") for x in _CH_S.split(";;"))}
_SCHEMA_SPEC = "name|string|0|||--new-name|update_name|||;;description|string|1|||--description||||;;source|string|0|src||--source||||;;replicas|int|0|||--replicas|replicas|||;;categories|list|0||string|--categories-json|categories_json|list||;;meta|object|1|||--meta-json|meta_json|object||;;cpu_offloading|bool|1|||--cpu-offloading|cpu_offloading|||;;backend|string|1|||--backend||||;;backend_version|string|1|||--backend-version||||;;backend_parameters|list|1||string|--backend-parameters-json|backend_parameters_json|list||;;cluster_id|int|1|||--cluster-id||||;;placement_strategy|string|0|ps||--placement-strategy||||;;distributed_inference_across_workers|bool|1|||--distributed-across-workers|distributed_inference_across_workers|||;;worker_selector|object|1|||--worker-selector-json|worker_selector_json|object||;;gpu_selector|object|1|||--gpu-selector-json|gpu_selector_json|object||;;gpu_type_selector|object|1|||--gpu-type-selector-json|gpu_type_selector_json|object||;;env|object|1|||--env-json|env_json|object||;;image_name|string|1|||--image-name||||;;run_command|string|1|||--run-command||||;;restart_on_error|bool|1|||--restart-on-error|restart_on_error|||;;distributable|bool|1|||--distributable|distributable|||;;extended_kv_cache|object|1|||--extended-kv-cache-json|extended_kv_cache_json|object||;;speculative_config|object|1|||--speculative-config-json|speculative_config_json|object||;;revision_history_limit|int|0|||--revision-history-limit|revision_history_limit|||;;scaling_schedule|object|1|||--scaling-schedule-json|scaling_schedule_json|object||;;generic_proxy|bool|1|||--generic-proxy|generic_proxy|||;;native_anthropic_api|bool|0|||--native-anthropic-api|native_anthropic_api|||;;lora_list|list|1||object|--lora-list-json|lora_list_json|list||;;access_policy|string|0|pol||--access-policy||||;;huggingface_repo_id|string|1|||--huggingface-repo-id|||huggingface|required;;huggingface_filename|string|1|||--huggingface-filename|||huggingface|optional;;model_scope_model_id|string|1|||--model-scope-model-id|||model_scope|required;;model_scope_file_path|string|1|||--model-scope-file-path|||model_scope|optional;;local_path|string|1|||--local-path|||local_path|required"


MODEL_UPDATE_SCHEMA = _MU = {
    nm: ModelUpdateField(k, nu == "1", _CH_MAP.get(ck, ()), *(x or None for x in r))
    for nm, k, nu, ck, *r in (ln.split("|") for ln in _SCHEMA_SPEC.split(";;"))
}
MODEL_UPDATE_FIELDS = tuple(k for k, v in _MU.items() if v.identity_role is None)
SOURCE_IDENTITY_FIELDS = tuple(k for k, v in _MU.items() if v.identity_role is not None)
_SOURCE_FIELDS = set(SOURCE_IDENTITY_FIELDS)
_SNAP_F = (frozenset(_MU) - _ECF - {"access_policy"}) | {"meta", "env", "run_command"}
SNAPSHOT_CONFIGURATION_FIELDS = _SNAP_F | NEUTRAL_FIELDS.keys()


def neutral_value(field, value):
    """Return True when a reviewed compatibility field holds its neutral value."""
    return field in NEUTRAL_FIELDS and value is NEUTRAL_FIELDS[field]


def reviewed_property(field, prop):
    """Verify the reviewed default and anyOf shape for an optional field."""
    if not isinstance(prop, dict):
        return False
    dflt = prop.get("default", _UNSET)
    miss_d = dflt is _UNSET and field not in NEUTRAL_FIELDS
    if miss_d or (dflt is not _UNSET and not neutral_value(field, dflt)):
        return False
    sem = {k: v for k, v in prop.items() if k not in {"title", "description"}}
    ao = sem.get("anyOf")
    ek = {"anyOf", "default"} if dflt is not _UNSET else {"anyOf"}
    ok = set(sem) == ek and isinstance(ao, list) and len(ao) == 2
    return ok and _REV_MEMBERS.get(field) in ao and {"type": "null"} in ao


def normalize_source(value):
    """Normalize source identifiers to GPUStack's API spelling."""
    src = _vu.string_or_none(value, coerce=True, allow_enum=True)
    return "model_scope" if src == "modelscope" else src


_SRCS, _UR = _w("huggingface model_scope local_path"), "unreviewed_field_value"
_AK_S = f"scaling_schedule:{' '.join(_SCH_F)};;gpu_type_selector:type {_MK} {_CK} {_PK};;extended_kv_cache:{' '.join(_KV_F)};;gpu_selector:gpu_ids gpus_per_replica;;speculative_config:{' '.join(_SPEC_FIELDS)}"
_OBJ_AK = {k: _w(v) for k, v in (x.split(":") for x in _AK_S.split(";;"))}


def _val_field(f, val, spec):
    def _ci(v, p, k2, lo=None, hi=None, m="inull_eq"):
        if (it := v.get(k2)) is not None:
            ok = _is_int(it) and (lo is None or it >= lo) and (hi is None or it <= hi)
            _chk(ok, f"{p}.{k2}", m)

    def _cb(d, p, k2):
        _chk(k2 not in d or type(d[k2]) is bool, f"{p}.{k2}", "bool")

    def _cs(d, p, k2, m):
        _chk((v := d.get(k2)) is None or isinstance(v, str), f"{p}.{k2}", m)

    k = spec.kind
    if k == "string":
        _chk(isinstance(val, str), f, "s")
        _chk(not ((not spec.nullable or f == "backend") and not val.strip()), f, "ne")
        if ch := spec.choices:
            _chk(val in ch, f, f" must be one of: {', '.join(ch)}.", choices=list(ch))
    elif k == "int":
        _chk(_is_int(val), f, "i")
        _chk(f not in _GE0 or val >= 0, f, "ge0")
    elif k == "bool":
        _chk(type(val) is bool, f, "bn")
    elif k == "list":
        _chk(isinstance(val, list), f, "arr")
        for i, it in enumerate(val):
            p = f"{f}[{i}]"
            if spec.element_kind == "string":
                _chk(_ns(it), f, f"{p}{_CM['ne']}", index=i)
            elif spec.element_kind == "object":
                _chk(isinstance(it, dict), f, f"{p} must be an object.", index=i)
                _chk(_ns(it.get("lora_name")), f, f"{p}.lora_name{_CM['ne']}", index=i)
                src = it.get("source", "huggingface")
                _chk(_ns(src), f"{p}.source", "lsrc")
                _chk(normalize_source(src) in _SRCS, f"{p}.source", "uns")
                for lk in _LORA_K:
                    _cs(it, p, lk, "sn")
    elif k == "object":
        _chk(isinstance(val, dict), f, "obj")
        if f in _OBJ_AK:
            _chk(not (set(val) - _OBJ_AK[f]), f, "unsup")
        if f == "scaling_schedule":
            rules, en = val.get("rules", []), bool(val.get("enabled"))
            _cb(val, f, "paused")
            _cb(val, f, "enabled")
            _ci(val, f, "baseline_replicas", 0, m="nni")
            ok_rs = isinstance(rules, list) and all(isinstance(r, dict) for r in rules)
            _chk(ok_rs, f"{f}.rules", "oarr")
            br = val.get("baseline_replicas")
            _chk(not en or br is not None, f"{f}.baseline_replicas", "sch_e")
            _chk(not en or bool(rules), f"{f}.rules", "sch_rs")
            for i, r in enumerate(rules):
                rp, dur = f"{f}.rules[{i}]", r.get("duration_seconds")
                _cs(r, rp, "start_cron", "str_eq")
                _chk(not en or bool(r.get("start_cron")), f"{rp}.start_cron", "sch_r")
                _chk("replicas" in r, f"{rp}.replicas", "r_req")
                rep = r["replicas"]
                _chk(_is_int(rep) and rep >= 0, f"{rp}.replicas", "nn_i")
                _ci(r, rp, "duration_seconds", 1, _YR_S, "pi")
                _chk(not en or bool(dur), f"{rp}.duration_seconds", "sch_r")
                _cs(r, rp, "name", "rname")
        elif f == "gpu_type_selector":
            _chk(_ns(val.get("type")), f"{f}.type", "req")
            for k2 in (_MK, _CK):
                _ci(val, f, k2, 0, 100, "pct")
            prof, mem, cores = val.get(_PK), val.get(_MK), val.get(_CK)
            _cs(val, f, _PK, "snull")
            ms, cs = (mem or 0) > 0, (cores or 0) > 0
            if prof:
                _chk(not (ms or cs), f, "slice")
            elif ms or cs:
                _chk(ms, f"{f}.{_MK}", "sl_m")
                _chk(cores is None or cs, f"{f}.{_CK}", "sl_c")
        elif f == "extended_kv_cache":
            m, sid = val.get("mode"), val.get("cache_service_id")
            _cb(val, f, "enabled")
            rr = val.get("ram_ratio")
            ok_rr = rr is None or isinstance(rr, float) or _is_int(rr)
            _chk(ok_rr, f"{f}.ram_ratio", "num")
            for k2 in ("ram_size", "chunk_size"):
                _ci(val, f, k2)
            ok_m = m is None or (isinstance(m, str) and m in {"local", "shared"})
            _chk(ok_m, f"{f}.mode", "kvm")
            _ci(val, f, "cache_service_id", 1, m="pin")
            csid = f"{f}.cache_service_id"
            _chk(not (m == "shared" and sid is None), csid, "kvs")
            bs = val.get("enabled") is True and m != "shared" and sid is not None
            _chk(not bs, csid, f"=is only valid when {f}.mode is shared.")
        elif f in {"env", "worker_selector"}:
            _chk(_kv_str(val), f, "ss")
        elif f == "gpu_selector":
            ids = val.get("gpu_ids")
            ok_id = isinstance(ids, list) and all(_ns(x) for x in ids)
            _chk(ids is None or ok_id, f"{f}.gpu_ids", "sarr")
            _ci(val, f, "gpus_per_replica", m="inull")
        elif f == "speculative_config":
            dm, alg = val.get("draft_model"), val.get("algorithm")
            bad = "enabled" in val and type(val["enabled"]) is not bool
            ok_a = alg is None or (isinstance(alg, str) and alg in _SPEC_ALGOS)
            bad |= not ok_a or (dm is not None and not isinstance(dm, str))
            ok_i = all(val.get(i) is None or _is_int(val.get(i)) for i in _SPEC_INTS)
            _chk(not bad and ok_i, f, "sp")


def validate_model_update_request(request):
    """Validate and normalize a model update field mapping."""
    if hasattr(request, "as_dict") and callable(request.as_dict):
        return request.as_dict()
    _chk(isinstance(request, Mapping), "overrides", "mobj")
    if not (values := dict(request)):
        d = {"options": list(MODEL_UPDATE_FIELDS)}
        raise _V("Provide at least one model setting to update.", details=d)
    if unk := [f for f in values if f not in _MU and f not in NEUTRAL_FIELDS]:
        d = {"fields": sorted(unk, key=str)}
        raise _V("Model update contains unsupported fields.", details=d)
    norm = {}
    for field, val in values.items():
        if field in NEUTRAL_FIELDS:
            _chk(neutral_value(field, val), field, "neut", reason=_UR)
        elif field in _SOURCE_FIELDS:
            _chk(val is None or _ns(val), field, "nesn")
        elif val is None:
            _chk(_MU[field].nullable, field, "nn")
        else:
            _val_field(field, val, _MU[field])
            if field == "source":
                val = normalize_source(val)
            elif field == "gpu_selector":
                val = {k: v for k, v in val.items() if v is not None} or None
            elif field == "lora_list":
                ns = normalize_source
                val = [
                    {**i, "source": ns(i["source"])} if "source" in i else dict(i)
                    for i in val
                ]
        norm[field] = val
    return norm


def backend_parameters_replayable(value, backend):
    """Return True when backend_parameters satisfy bounded snapshot serialization."""
    return backend_parameters_issue(value, backend) is None


def backend_parameters_issue(value, backend):
    """Explain serialization coverage without claiming backend compatibility."""
    if value is None:
        return None
    bad_l = not isinstance(value, list) or len(value) > 128
    bad_b = backend is not None and not isinstance(backend, str)
    if bad_l or bad_b or any(_ctl(s) for s in value) or sum(map(len, value)) > 8192:
        return "invalid_backend_parameters"
    if _rd.has_credential_arguments(value):
        return "redacted_secret"
    if any(_PLUGIN_OPT.search(it) for it in value):
        return "unsafe_value"
    if (args := backend_parameter_items(value)) is None:
        return "invalid_backend_parameters"
    for name, arg in args:
        root, _, path = name.partition(".")
        if root != "compilation-config":
            continue
        if arg is None:
            if not path:
                continue
            parsed = True
        else:
            try:
                parsed = _vu.strict_json_loads(arg)
            except JSONDecodeError:
                if not path or arg.lstrip().startswith(("{", "[", '"')):
                    return "invalid_backend_parameters"
                parsed = arg
            except (ValueError, TypeError, RecursionError):
                return "invalid_backend_parameters"
        for f in reversed(path.split(".")) if path else ():
            parsed = {f: parsed}
        ok_p = _rd.redact_sensitive_fields(parsed) == parsed
        ok_u = _rd.redact_url_credentials(parsed, preserve_locations=True) == parsed
        if not ok_p or not ok_u:
            return "redacted_secret"
        b = parsed.get("backend") if isinstance(parsed, dict) else None
        bad_bk = isinstance(b, str) and any(c in b for c in "./\\:")
        if (isinstance(parsed, dict) and parsed.get("inductor_passes")) or bad_bk:
            return "unsafe_value"
    return None


def backend_parameter_items(value):
    """Parse argv-style backend parameters without deciding engine option semantics."""
    args, seen, i = [], set(), 0
    while i < len(value):
        item = value[i]
        m = _OPTION.fullmatch(item) if isinstance(item, str) else None
        if m is None and not _ctl(item):
            m = _LEGACY_OPT_SPACE.fullmatch(item)
        if m is None:
            return None
        name, arg = m.groups()
        lname = name[3:] if name.startswith("no-") and len(name) > 3 else name
        if lname in seen:
            return None
        seen.add(lname)
        i += 1
        if arg is None and i < len(value) and not value[i].startswith("--"):
            arg = value[i]
            i += 1
        args.append((name, arg))
    return args


def environment_issue(value):
    """Validate process environment keys and single-line string values."""
    if value is None:
        return None
    if not isinstance(value, dict):
        return "invalid_environment"
    for k, v in value.items():
        if _ctl(k) or not k or "=" in k or _ctl(v):
            return "invalid_environment"
    return None


_RED_MARKERS = ("[REDACTED]", "[REDACTED_CREDENTIAL]", "[REDACTED_URL]")
_RUN_CMD_UNQUOTED_OPS = frozenset(";|&><()")
_ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.S)
_SEG_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_JWT_RE = re.compile(r"^eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*$")
_MODEL_NAME_FLAGS = frozenset({"--served-model-name", "--model-name"})
_MODEL_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+){2,}$")
_REAL_SK_PFX = ("sk-live-", "sk-test-", "sk-proj-", "sk-ant-")
_ENV_SECRET_SEGS = frozenset(
    {
        "pass",
        "passwd",
        "pwd",
        "secret",
        "token",
        "key",
        "auth",
        "cred",
        "bearer",
        "cookie",
    }
)
_FLAG_SECRET_SEGS = frozenset(
    {"auth", "cred", "passwd", "pwd", "pass", "secret", "bearer", "cookie", "apikey"}
)
_SHELL_WRAPPERS = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "ksh",
        "csh",
        "tcsh",
        "fish",
        "eval",
        "exec",
        "awk",
        "gawk",
        "mawk",
    }
)
_ENV_ARG_FLAGS = frozenset({"-u", "--unset", "-C", "--chdir", "-a", "--argv0"})
_PYTHON_BASE_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")
_LUA_BASE_RE = re.compile(r"^lua(?:\d+(?:\.\d+)*)?$")


def _split_leading_env(
    tokens: list[str],
) -> tuple[list[tuple[str, str]], list[str], bool]:
    assigns: list[tuple[str, str]] = []
    env_unsafe = False
    i, n = 0, len(tokens)
    while i < n and (m := _ENV_ASSIGN_RE.match(tokens[i])):
        assigns.append((m[1], m[2]))
        i += 1
    if i < n and tokens[i].rsplit("/", 1)[-1].lower() == "env":
        i += 1
        while i < n:
            tok = tokens[i]
            if tok == "--":
                i += 1
                break
            if tok == "-":
                i += 1
                continue
            if tok in _ENV_ARG_FLAGS:
                i += 2 if i + 1 < n else 1
                continue
            if tok in {"-S", "--split-string"} or tok.startswith(
                ("-S", "--split-string=")
            ):
                env_unsafe = True
                i += 2 if tok in {"-S", "--split-string"} and i + 1 < n else 1
                continue
            if tok.startswith(("--unset=", "--chdir=", "--argv0=", "-u", "-C", "-a")):
                i += 1
                continue
            if tok.startswith("-"):
                if not tok.startswith("--") and "S" in tok[1:]:
                    env_unsafe = True
                i += 1
                continue
            if (m := _ENV_ASSIGN_RE.match(tok)) is not None:
                assigns.append((m[1], m[2]))
                i += 1
                continue
            break
    return assigns, tokens[i:], env_unsafe


def _is_secret_token_value(raw: str, *, allow_model_slug: bool = False) -> bool:
    stripped = raw.strip("\"'")
    if _JWT_RE.fullmatch(stripped):
        return True
    low = stripped.lower()
    if len(low) < 12 or "/" in low or not low.startswith(TOKEN_PREFIXES):
        return False
    if low.startswith("hf_") and "_" in low[3:]:
        return False
    return not (
        allow_model_slug
        and _MODEL_SLUG_RE.fullmatch(stripped)
        and not low.startswith(_REAL_SK_PFX)
    )


def _has_unsafe_shell_ops(value: str) -> bool:
    quote: str | None = None
    i, n = 0, len(value)
    while i < n:
        ch = value[i]
        if quote is None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch in ("'", '"'):
                quote = ch
            elif ch in _RUN_CMD_UNQUOTED_OPS or ch in ("`", "$"):
                return True
        elif quote == '"':
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                quote = None
            elif ch in ("`", "$"):
                return True
        elif ch == "'":
            quote = None
        i += 1
    return False


def _has_inline_interp_eval(base: str, args: list[str]) -> bool:
    if _PYTHON_BASE_RE.fullmatch(base):
        bad_short, bad_long = frozenset("c"), frozenset()
        val_flags = frozenset({"-W", "-X", "--check-hash-based-pycs"})
        attached_pfx: tuple[str, ...] = ("-W", "-X")
        stop_short = "m"
    elif base == "perl":
        bad_short, bad_long = frozenset("eE"), frozenset()
        val_flags = frozenset({"-I"})
        attached_pfx = ("-I", "-M", "-m")
        stop_short = ""
    elif base == "ruby":
        bad_short, bad_long = frozenset("eE"), frozenset()
        val_flags = frozenset({"-I", "-r", "-C"})
        attached_pfx = ("-I", "-r", "-C")
        stop_short = ""
    elif base == "node":
        bad_short, bad_long = frozenset("ep"), frozenset({"--eval", "--print"})
        val_flags = frozenset(
            {"-r", "--require", "--import", "--loader", "--conditions", "-C"}
        )
        attached_pfx = ()
        stop_short = ""
    elif base == "php":
        bad_short, bad_long = frozenset("er"), frozenset({"--run"})
        val_flags = frozenset({"-c", "-d", "-f", "-z"})
        attached_pfx = ("-c", "-d", "-f", "-z")
        stop_short = ""
    elif _LUA_BASE_RE.fullmatch(base):
        bad_short, bad_long = frozenset("e"), frozenset()
        val_flags = frozenset({"-l"})
        attached_pfx = ("-l",)
        stop_short = ""
    else:
        return False

    i, n = 0, len(args)
    while i < n:
        arg = args[i]
        if arg == "--" or not arg.startswith("-") or arg == "-":
            return False
        if arg in val_flags:
            i += 2
            continue
        if arg.startswith("--"):
            if arg.partition("=")[0] in bad_long:
                return True
            i += 1
            continue
        if attached_pfx and arg.startswith(attached_pfx):
            i += 1
            continue
        chars = arg[1:]
        if stop_short:
            for ch in chars:
                if ch in bad_short:
                    return True
                if ch == stop_short:
                    return False
        elif bad_short & set(chars):
            return True
        i += 1
    return False


def _has_unsafe_command_tokens(tokens: list[str]) -> bool:
    assigns, cmd_tokens, env_unsafe = _split_leading_env(tokens)
    if assigns or env_unsafe or not cmd_tokens:
        return True
    base = cmd_tokens[0].rsplit("/", 1)[-1].lower()
    while base == "busybox" and len(cmd_tokens) > 1:
        cmd_tokens = cmd_tokens[1:]
        base = cmd_tokens[0].rsplit("/", 1)[-1].lower()
    if base in _SHELL_WRAPPERS:
        return True
    return _has_inline_interp_eval(base, cmd_tokens[1:])


def _has_run_command_secret(value: str, tokens: list[str] | None) -> bool:
    if any(marker in value for marker in _RED_MARKERS):
        return True
    if scrub_public(value, preserve_locations=True) != value:
        return True
    if _rd.scrub_public_text(value) != value:
        return True
    if tokens:
        if _rd.has_credential_arguments(tokens):
            return True
        assigns, _, _ = _split_leading_env(tokens)
        for name, rhs in assigns:
            segs = {s for s in _SEG_SPLIT_RE.split(name.lower()) if s}
            if (
                _rd.is_sensitive_field(name)
                or bool(segs & _ENV_SECRET_SEGS)
                or _is_secret_token_value(rhs)
            ):
                return True
        after_dd = False
        for i, tok in enumerate(tokens):
            if not after_dd:
                if tok == "--":
                    after_dd = True
                elif tok in {"-k", "-p"}:
                    if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                        return True
                elif tok.startswith(("-k=", "-p=")):
                    return True
                elif tok.startswith("--") and len(tok) > 2:
                    flag = tok[2:].partition("=")[0]
                    fsegs = {s for s in _SEG_SPLIT_RE.split(_rd._norm_key(flag)) if s}
                    if _rd.is_sensitive_field(flag) or bool(fsegs & _FLAG_SECRET_SEGS):
                        return True
            prev_is_model_flag = i > 0 and tokens[i - 1] in _MODEL_NAME_FLAGS
            if "=" in tok:
                lhs, _, rhs = tok.partition("=")
                if _is_secret_token_value(tok) or _is_secret_token_value(
                    rhs, allow_model_slug=lhs in _MODEL_NAME_FLAGS
                ):
                    return True
            elif _is_secret_token_value(tok, allow_model_slug=prev_is_model_flag):
                return True
    return False


def run_command_issue(value):
    """Validate single-line custom run_command input for secrets and shell safety."""
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        return "unsafe_value"
    if any((ord(c) < 32 and c != "\t") or ord(c) == 127 for c in value):
        return "unsafe_value"
    try:
        tokens: list[str] | None = shlex.split(value)
    except ValueError:
        tokens = None
    if _has_run_command_secret(value, tokens):
        return "redacted_secret"
    if not tokens or _has_unsafe_shell_ops(value) or _has_unsafe_command_tokens(tokens):
        return "unsafe_value"
    return None


_MP = "gpustack_control_"
_META_PATS = _z(
    _t(f"{_MP}plan_hash {_MP}plan_id {_MP}selection"), _HASH, _PLAN_ID, _P_SEL
)


def metadata_replayable(value):
    """Accept only typed CLI provenance and the observed context-length hint."""
    if value is None:
        return True
    if not isinstance(value, dict) or len(value) > 6:
        return False
    for k, v in value.items():
        if k == "max_model_len":
            if not (_is_int(v) and 0 < v <= 2**31 - 1):
                return False
            continue
        pat = _NAME if k in _META_NAMES else _META_PATS.get(k)
        if pat is None or not isinstance(v, str) or pat.fullmatch(v) is None:
            return False
    return True


def _schema_props(doc, schema, trail=(), *, exc_w=None):
    def _sreq(cond, msg):
        if cond:
            raise ValueError(msg)

    _sreq(not isinstance(schema, Mapping) or len(trail) > 16, "invalid_schema")
    amb = ("anyOf", "oneOf", "not", "patternProperties")
    _sreq(any(k in schema for k in amb), "ambiguous_schema")
    _sreq(schema.get("additionalProperties") not in (None, False), "open_schema")
    res = set()
    if "$ref" in schema:
        ref = schema["$ref"]
        bad_r = not isinstance(ref, str) or not ref.startswith("#/components/schemas/")
        _sreq(bad_r or ref in trail, "unresolved_schema")
        res.update(_schema_props(doc, _ptr(doc, ref), (*trail, ref), exc_w=exc_w))
    if "allOf" in schema:
        parts = schema["allOf"]
        _sreq(not isinstance(parts, list) or not parts, "invalid_schema")
        for part in parts:
            res.update(_schema_props(doc, part, (*trail, "allOf"), exc_w=exc_w))
    props = schema.get("properties", {})
    bad_p = not isinstance(props, Mapping) or any(not isinstance(k, str) for k in props)
    _sreq(bad_p, "invalid_properties")
    res.update(props)
    if exc_w is not None:
        _sreq(bool(schema.get("readOnly")), "read_only_schema")
        for n, f in props.items():
            if not isinstance(f, Mapping) or f.get("readOnly") or "$ref" in f:
                exc_w.add(n)
    return res


def writable_schema_properties(document, schema):
    """Resolve bounded local schema evidence; never infer writable response fields."""
    exc = set()
    return _schema_props(document, schema, exc_w=exc) - exc


def schema_evidence(document, server_url):
    """Interpret the fixed GPUStack schemas without fetching external references."""
    try:
        oa = str(document.get("openapi", "")) if isinstance(document, Mapping) else ""
        if not oa.startswith("3."):
            return None
        schemas = document["components"]["schemas"]
        fields = {n: sorted(_schema_props(document, schemas[n])) for n in _SCHEMA_NAMES}
        if any(not set(ns) >= _CORE_FIELDS for ns in fields.values()):
            return None
    except (KeyError, TypeError, ValueError):
        return None
    adv = {x for ns in fields.values() for x in ns}
    sb = _vu.derive_public_server_base(server_url)
    rec = {"version": 1, "server_url": sb, "schema_fields": fields}
    rec["not_applicable_fields"] = sorted(MODEL_UPDATE_VERSION_GATED_FIELDS - adv)
    if adv & NEUTRAL_FIELDS.keys():
        ps = [schemas[n].get("properties", {}) for n in _SCHEMA_NAMES]
        rp = reviewed_property
        rf = [f for f in NEUTRAL_FIELDS if all(rp(f, p.get(f)) for p in ps)]
        rec["reviewed_fields"] = sorted(rf)
    return rec | {"fingerprint": configuration_digest(rec)}


def validate_schema_evidence(record, *, server_url=None):
    """Validate saved schema evidence and its derived capability decision."""
    r, dsb = record, _vu.derive_public_server_base
    try:
        bad = not isinstance(r, dict) or set(r) - {"reviewed_fields"} != _REQ_EV_K
        sf, u, rev = r["schema_fields"], r["server_url"], r.get("reviewed_fields", [])
        bad_f = not isinstance(sf, dict) or set(sf) != set(_SCHEMA_NAMES)
        bad_u = not isinstance(u, str) or not u or u != dsb(u)
        bad |= type(r["version"]) is not int or r["version"] != 1 or bad_u or bad_f
        bad |= not _strs(rev, su=True) or not (set(rev) <= NEUTRAL_FIELDS.keys())
        rn = set(rev)
        for ns in sf.values():
            bad |= not _strs(ns, su=True) or not (rn <= set(ns) >= _CORE_FIELDS)
        adv = {x for ns in sf.values() for x in ns}
        na_exp = sorted(MODEL_UPDATE_VERSION_GATED_FIELDS - adv)
        body = {k: v for k, v in r.items() if k != "fingerprint"}
        ok_h = r["fingerprint"] == configuration_digest(body)
        bad |= r["not_applicable_fields"] != na_exp or not ok_h
        if not (bad or (server_url is not None and u != dsb(server_url))):
            return
    except (KeyError, TypeError, AttributeError):
        pass
    d = {"reason": "configuration_schema_invalid"}
    raise _V("Configuration schema evidence is invalid.", details=d)


def unmodeled_schema_fields(record):
    if record is None:
        return set()
    validate_schema_evidence(record)
    sf = record["schema_fields"]
    adv = {x for ns in sf.values() for x in ns} & NEUTRAL_FIELDS.keys()
    return (set(sf["ModelUpdate"]) | adv) - _MU.keys() - MODEL_UPDATE_PROTECTED_FIELDS


def read_configuration_schema(adapter, *, force=False):
    """Fetch and interpret the OpenAPI schema for one GPUStack server."""
    try:
        u = adapter.connection_identity()["server_url"]
        return schema_evidence(adapter.get_openapi_json(refresh=force), u)
    except _er.CLIError:
        return None


def run_command_summary(rc: str) -> dict[str, object]:
    """Return the non-secret digest summary used to project run_command on stdout."""
    return {
        "present": True,
        "length": len(rc),
        "sha256": hashlib.sha256(rc.encode("utf-8")).hexdigest(),
    }


def is_projected_run_command(val) -> bool:
    """Return True when val is a valid stdout-projected run_command summary."""
    if not isinstance(val, Mapping) or set(val) != {"present", "length", "sha256"}:
        return False
    return (
        val["present"] is True
        and _pint(val["length"])
        and isinstance(val["sha256"], str)
        and _HASH.fullmatch(val["sha256"]) is not None
    )


def configuration_digest(value):
    """Return the stable SHA-256 digest for a canonical configuration projection."""
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def project_configuration_details(
    model, *, require_complete=False, schema=None, preserve_environment=True
):
    if schema is not None:
        validate_schema_evidence(schema)
    absent = set(schema["not_applicable_fields"]) if schema else set()
    values, reasons, gf = {}, {}, _vu.get_field
    for f in _MU:
        if f == "access_policy":
            continue
        val, r = gf(model, f, _MISSING), None
        if f in absent:
            r = "not_applicable" if val is _MISSING else "schema_conflict"
        elif f in _PRF:
            r = "preserved_current"
        elif val is _MISSING:
            r = "unavailable"
        else:
            val, mr = _vu.jsonable(val), metadata_replayable
            if f == "meta":
                if val is None or val == {}:
                    continue
                r = None if mr(val) else "external_dependency"
            elif f == "env" and preserve_environment:
                r = environment_issue(val)
            elif f == "run_command" and preserve_environment:
                if val in (None, ""):
                    continue
                r = run_command_issue(val)
            elif f in _ECF:
                if not val:
                    continue
                r = "external_dependency"
            elif f == "backend_parameters":
                r = backend_parameters_issue(val, gf(model, "backend"))
            if r is None and scrub_public(val, preserve_locations=True) != val:
                r = "redacted_secret"
        if r is not None:
            reasons[f] = r
        else:
            values[f] = val
    nf = {f for f in NEUTRAL_FIELDS if gf(model, f, _MISSING) is not _MISSING}
    rf = schema.get("reviewed_fields", []) if schema is not None else []
    for f in unmodeled_schema_fields(schema) | nf:
        if f in rf and neutral_value(f, val := gf(model, f, _MISSING)):
            values[f] = val
        else:
            reasons[f] = "unsupported_server_field"
    if require_complete:
        values = validate_model_update_request(values)
    elif values:
        with suppress(Exception):
            values = validate_model_update_request(values)
    return values, sorted(reasons), reasons


def _rev_error(rev):
    rver = rev.get("version") if isinstance(rev, Mapping) else None
    if type(rver) is not int or rver not in {1, 2, 3}:
        return "configuration_revision"
    c, mf = rev.get("configuration"), rev.get("missing_fields")
    mr = rev.get("missing_field_reasons")
    bad_c = not isinstance(c, Mapping) or any(not isinstance(k, str) for k in c)
    if bad_c or not _strs(mf) or not isinstance(mr, Mapping):
        return "configuration_revision"
    rc_val = c.get("run_command")
    proj_rc = (
        "run_command" in c
        and is_projected_run_command(rc_val)
        and isinstance(rev.get("projected_configuration_hash"), str)
    )
    try:
        if proj_rc:
            ok_raw_h = (
                isinstance(rev.get("hash"), str)
                and _HASH.fullmatch(rev["hash"]) is not None
            )
            if not ok_raw_h or rev[
                "projected_configuration_hash"
            ] != configuration_digest(c):
                return "configuration_hash"
        elif rev.get("hash") != configuration_digest(c):
            return "configuration_hash"
    except (ValueError, TypeError):
        return "configuration_hash"
    se, nf = rev.get("schema_evidence"), NEUTRAL_FIELDS
    rev_f = (se or {}).get("reviewed_fields", [])
    bad_n = any(c[f] is not nf[f] or f not in rev_f for f in c.keys() & nf)
    bp, bk = c.get("backend_parameters"), c.get("backend")
    bp_bad = "backend_parameters" in c and not backend_parameters_replayable(bp, bk)
    bad_e = "env" in c and (rver != 3 or environment_issue(c["env"]) is not None)
    bad_rc = "run_command" in c and (
        rver != 3
        or (
            not proj_rc
            and (
                not isinstance(rc_val, str)
                or not rc_val.strip()
                or run_command_issue(rc_val) is not None
            )
        )
    )
    if (
        bad_n
        or bp_bad
        or ("meta" in c and not metadata_replayable(c["meta"]))
        or bad_e
        or bad_rc
    ):
        return "configuration_policy"
    if rver == 2 or (rver == 3 and se is not None):
        try:
            validate_schema_evidence(se)
            all_f = (_MU.keys() - {"access_policy"}) | unmodeled_schema_fields(se)
            se_na = set(se["not_applicable_fields"])
        except (_er.ValidationError, KeyError, TypeError, ValueError):
            return "configuration_schema"
        ab, em = rev.get("not_applicable_fields"), rev.get("empty_external_fields")
        if not (_strs(ab, su=True) and _strs(em, su=True)):
            return "configuration_schema"
        sets = (c_s, mf_s, ab_s, em_s) = (set(c), set(mf), set(ab), set(em))
        ok_s = ab_s <= se_na and em_s <= (_ECF - _PRF) and set(mr) == mf_s
        p_ok = all(f in _PRF for f, r in mr.items() if r == "preserved_current")
        ok_cov = ok_s and (c_s | mf_s | ab_s | em_s) == all_f
        if not (ok_cov and sum(map(len, sets)) == len(all_f) and p_ok):
            return "configuration_schema"
    return None


def compare_configuration_revisions(
    expected, observed, *, allow_runtime_meta_sync=False
):
    """Compare complete evidence without mistaking equal partial hashes for proof."""
    for rev in (expected, observed):
        if (err := _rev_error(rev)) is not None:
            return {"status": "unknown", "fields": [err]}
    if expected.get("schema_evidence") != observed.get("schema_evidence"):
        return {"status": "unknown", "fields": ["configuration_schema"]}
    before, after = dict(expected["configuration"]), observed["configuration"]
    diff_m = allow_runtime_meta_sync and before.get("meta") != after.get("meta")
    if diff_m and isinstance(after.get("meta"), Mapping):
        ps, clen = before.get("backend_parameters"), None
        items = backend_parameter_items(ps) if isinstance(ps, list) else ()
        for name, arg in items or ():
            if name in {"max-model-len", "context-length"} and arg is not None:
                with suppress(ValueError):
                    n = int(arg)
                    clen = n if 0 < n <= 2**31 - 1 else None
                break
        if clen is not None:
            synced = {**dict(before.get("meta") or {}), "max_model_len": clen}
            if metadata_replayable(synced) and after.get("meta") == synced:
                before["meta"] = synced

    def _field_matches(f, bv, av):
        if bv == av:
            return True
        if f == "run_command":
            if isinstance(bv, str) and bv and is_projected_run_command(av):
                return run_command_summary(bv) == av
            if isinstance(av, str) and av and is_projected_run_command(bv):
                return run_command_summary(av) == bv
        return False

    if mm := sorted(
        f
        for f in before.keys() & after.keys()
        if not _field_matches(f, before[f], after[f])
    ):
        return {"status": "mismatched", "fields": mm}
    unavail = set(before) ^ set(after)
    for rev in (expected, observed):
        mr, mf = rev["missing_field_reasons"], rev["missing_fields"]
        unavail |= {f for f in mf if mr.get(f) != "preserved_current"}
    if unavail:
        return {"status": "unknown", "fields": sorted(unavail)}
    any_proj_rc = is_projected_run_command(
        before.get("run_command")
    ) or is_projected_run_command(after.get("run_command"))
    if any_proj_rc and not diff_m and expected.get("hash") != observed.get("hash"):
        return {"status": "mismatched", "fields": ["run_command"]}
    return {"status": "matched", "fields": []}


def configuration_revision(model, *, schema=None, require_complete=False):
    """Return the shared, inspectable configuration revision projection."""
    kw = {"schema": schema, "require_complete": require_complete}
    cfg, missing, reasons = project_configuration_details(model, **kw)
    absent = [f for f in missing if reasons[f] == "not_applicable"]
    missing = [f for f in missing if f not in absent]
    reasons = {f: reasons[f] for f in missing}
    v0 = 2 if schema is not None else CONFIGURATION_REVISION_VERSION
    out = {"version": 3 if ("env" in cfg or "run_command" in cfg) else v0}
    if schema is not None:
        gf = _vu.get_field
        vals = ((f, gf(model, f, _MISSING)) for f in _ECF - _PRF if f not in cfg)
        out["schema_evidence"], out["not_applicable_fields"] = schema, absent
        out["empty_external_fields"] = sorted(f for f, v in vals if v in (None, {}, ""))
    out["hash"], out["configuration"] = configuration_digest(cfg), cfg
    out["missing_fields"], out["missing_field_reasons"] = missing, reasons
    comp = not any(r != "preserved_current" for r in reasons.values())
    return out | {"complete": comp if schema else not missing}
