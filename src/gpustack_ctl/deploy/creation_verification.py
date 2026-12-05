"""Post-creation configuration readback and field verification."""

from copy import deepcopy
from datetime import UTC, datetime

from ..clients.gpustack_adapter import adapt_client
from ..core import errors as _e
from ..core import read_deadline as _rd

_G = "gpu_selector gpu_type_selector extended_kv_cache speculative_config scaling_schedule disaggregation gather;;configuration runtime source checked_fields mismatched_fields missing_fields observed_at;;model verification phase request_outcome next_actions;;accelerator_sliced_memory_percentage accelerator_sliced_cores_percentage accelerator_partitioned_profile;;created_fields_not_verified created_model_readback_failed deployment_configuration_unverified model_detail;;Observe the created model in the original Server and organization context; do not replay creation.;;Model creation was accepted, but its persisted configuration could not be verified. The model was retained."
_GP = [x.split() for x in _G.split(";;")[:5]]
_DEFAULTED, _VK, _DK = frozenset(_GP[0]), tuple(_GP[1]), tuple(_GP[2])
_MEM, _CORE, _PROF = _GP[3]
_R_NV, _R_RF, _CODE, _MD = _GP[4]
_NXT, _ERR = _G.split(";;")[5:7]


def _z(ks, *vs):
    return dict(zip(ks, vs, strict=True))


def _norm_gpu(sel, *, with_prof=False):
    n = deepcopy(sel)
    if n.get(_PROF):
        return n
    if with_prof:
        n.setdefault(_PROF, None)
    m, c = n.get(_MEM), n.get(_CORE)
    mo, co = type(m) is int and m > 0, type(c) is int and c > 0
    if not mo and not co and m in (None, 0) and c in (None, 0):
        n[_MEM] = n[_CORE] = 0
    elif mo and c is None:
        n[_CORE] = 100
    return n


def _norm_sched(sc):
    n = deepcopy(sc)
    if not n.get("enabled", False) and "paused" in n:
        n["paused"] = False
    return n


def _norm_kv(ext, *, clear=False):
    n = deepcopy(ext)
    if n.get("enabled") is True and n.get("mode") == "shared":
        for k in ("ram_size", "ram_ratio"):
            if clear or k in n:
                n[k] = None
    return n


_FN_K = (("gpu_type_selector", _norm_gpu), ("extended_kv_cache", _norm_kv))


def _allowed_reps(sc):
    if not isinstance(sc, dict) or sc.get("enabled") is not True:
        return None
    if sc.get("paused") is True:
        return {0}
    b = sc.get("baseline_replicas")
    out = {b} if type(b) is int and b >= 0 else set()
    for r in sc.get("rules") or ():
        if isinstance(r, dict) and type(v := r.get("replicas")) is int and v >= 0:
            out.add(v)
    return out or None


def expected_model_configuration(
    create_payload, *, model_id=None, owner_principal_id=None
):
    """Project ModelCreate fields into their expected ModelPublic readback."""
    exp = deepcopy(create_payload)
    exp.pop("enable_model_route", None)
    for k, v in (("id", model_id), ("owner_principal_id", owner_principal_id)):
        if v is not None:
            exp[k] = v
    pfx = f"{exp.get('name')}:"
    for e in exp.get("lora_list") or ():
        if isinstance(e, dict) and isinstance(e.get("lora_name"), str):
            e["lora_name"] = e["lora_name"].strip().removeprefix(pfx)
    if exp.get("access_policy") == "allowed_users":
        exp["access_policy"] = "allowed_principals"
    if isinstance(exp.get("scaling_schedule"), dict):
        sc = exp["scaling_schedule"] = _norm_sched(exp["scaling_schedule"])
        if sc.get("enabled") is True and sc.get("paused") is True and "replicas" in exp:
            exp["replicas"] = 0
    for t in [exp, *(r for r in exp.get("roles") or () if isinstance(r, dict))]:
        for k, fn in _FN_K:
            if isinstance(t.get(k), dict):
                t[k] = fn(t[k])
    return exp


def verify_created_model(client, *, model_id, create_payload, owner_principal_id=None):
    """Read back the created model once and verify persisted fields."""
    ad, mid, pl, op = adapt_client(client), model_id, create_payload, owner_principal_id
    exp = expected_model_configuration(pl, model_id=mid, owner_principal_id=op)
    reps, miss, mism = _allowed_reps(exp.get("scaling_schedule")), [], []
    ver = _z(_VK, "unknown", "not_checked", _MD, sorted(exp), mism, miss, None)
    try:
        with _rd.read_timeout(10.0):
            obs = ad.get_item_json("models", mid, resource_name="model")
        ver["observed_at"] = datetime.now(UTC).isoformat()
        for f, v in exp.items():
            if f not in obs:
                miss.append(f)
            elif f == "replicas" and reps is not None:
                if type(obs[f]) is not int or obs[f] not in reps:
                    mism.append(f)
            elif not model_field_matches(f, v, obs[f]):
                mism.append(f)
        if not mism and not miss:
            ver["configuration"] = "matched"
            return ver
        ver["configuration"] = "mismatched" if mism else "unknown"
        cause = {"reason": _R_NV}
    except (Exception, KeyboardInterrupt, _rd.ReadDeadlineExpired) as exc:
        cc = exc.code if isinstance(exc, _e.CLIError) else type(exc).__name__
        cause = {"reason": _R_RF, "cause_code": cc}
        if isinstance(exc, _e.CLIError) and exc.details.get("status_code") is not None:
            cause["status_code"] = exc.details["status_code"]
    err = _e.APIError(_ERR, code=_CODE, details=cause)
    m_d = {"id": mid, "name": pl.get("name")}
    err.data = _z(_DK, m_d, ver, "configuration_verification", "succeeded", [_NXT])
    raise err from None


def model_field_matches(field, expected, observed):
    """Compare an expected field against readback while allowing schema defaults."""
    e, o = expected, observed
    d2 = isinstance(e, dict) and isinstance(o, dict)
    l2 = isinstance(e, list) and isinstance(o, list)
    if field == "access_policy":
        e, o = ("allowed_principals" if x == "allowed_users" else x for x in (e, o))
    elif field == "gpu_type_selector" and d2:
        e = _norm_gpu(e, with_prof=True)
        o = o if e.get(_PROF) else {**o, _PROF: o.get(_PROF)}
    elif field == "scaling_schedule" and d2:
        e = _norm_sched(e)
        if not e.get("enabled", False) and "paused" not in e and "paused" in o:
            e["paused"] = False
    elif field == "extended_kv_cache" and d2:
        e = _norm_kv(e, clear=True)
        if e.get("enabled") is True and e.get("mode") == "shared":
            o = {**o, "ram_size": o.get("ram_size"), "ram_ratio": o.get("ram_ratio")}
    elif field == "roles" and l2:
        return _all_match(e, o, _md)
    elif field == "lora_list" and l2:
        return _all_match(e, o, lambda a, b: _matches(a, b, True))
    return _matches(e, o, field in _DEFAULTED)


def _all_match(e, o, fn):
    return len(e) == len(o) and all(fn(a, b) for a, b in zip(e, o, strict=True))


def _md(a, b):
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    return all(k in b and model_field_matches(k, v, b[k]) for k, v in a.items())


def _matches(exp, obs, allow_defaults=False):
    ad = allow_defaults
    if isinstance(exp, dict):
        ok = isinstance(obs, dict) and (ad or set(exp) == set(obs))
        return ok and all(k in obs and _matches(v, obs[k], ad) for k, v in exp.items())
    if isinstance(exp, list):
        ok = isinstance(obs, list) and len(exp) == len(obs)
        return ok and all(_matches(a, b, ad) for a, b in zip(exp, obs, strict=True))
    num = (int, float)
    tok = type(obs) in num if type(exp) in num else type(exp) is type(obs)
    return tok and exp == obs
