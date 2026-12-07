"""Private, versioned configuration snapshots for existing deployments."""

from __future__ import annotations

import json
import re
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import UserActionRequiredError, ValidationError
from ..core.file_input import (
    read_record_bytes,
    read_record_bytes_with_privacy,
    write_private_file_atomic,
)
from ..core.value_utils import strict_json_loads
from ..deploy.deployment_identity import build_deployment_identity
from ..resources.route_management import resolve_route_identity
from . import configuration_identity as _ci

SNAPSHOT_VERSION = 3
_SNAP_ID_RE = re.compile(r"snapshot-[0-9a-f]{32}")
_ACT_S = "unavailable=Check model-read and OpenAPI permissions, then create a fresh snapshot.;;invalid_backend_parameters=Backend parameter encoding or values violate the bounded serialization contract; inspect the protected original configuration.;;unsafe_value=This parameter set is not replayable under the safe snapshot policy; retain its protected source configuration for manual recovery.;;external_dependency=Retain the original external configuration in its protected source; automatic full restoration is unavailable.;;invalid_environment=Environment values must be single-line strings; names must be nonempty and contain no equals sign, newline or NUL. Inspect the private source; do not drop the field.;;redacted_secret=Retain the original secret in its protected source; never replay a redacted placeholder.;;schema_conflict=The model response contradicts its schema; resolve the server capability mismatch before replanning.;;unsupported_server_field=This server exposes a writable setting unknown to the CLI; add a reviewed field policy before automatic restoration."
_w, _t, _z = _ci._w, _ci._t, _ci._z
_ACTIONS = dict(p.split("=", 1) for p in _ACT_S.split(";;"))
_KG = "snapshot_version snapshot_id created_at identity configuration configuration_hash missing_configuration_fields restoration_complete benchmark_result snapshot_hash;;missing_field_reasons configuration_revision preserved_configuration_fields empty_external_configuration_fields;;snapshot_version snapshot_id created_at identity configuration configuration_hash configuration_revision missing_configuration_fields preserved_configuration_fields empty_external_configuration_fields missing_field_reasons restoration_complete benchmark_result not_applicable_configuration_fields;;status blockers not_applicable_fields preserved_fields requires_fresh_observation"
_REQ_SNAP_K, _OPT_SNAP_K = (_w(x) for x in _KG.split(";;")[:2])
_SNAP_B_K, _ASS_K = (_t(x) for x in _KG.split(";;")[2:])
_MSG_S = "snapshot_target_missing=Select a route or --model-id for snapshot creation.;;snapshot_route_ambiguous=Select an explicit --route for this model.;;route_identity_unverified=Snapshot requires verified route identity.;;snapshot_target_ambiguous=Select an explicit --model-id for this route.;;snapshot_target_mismatch=Selected model is not a target of this route.;;snapshot_identity_incomplete=Model response lacks the selected deployment identity.;;snapshot_exists=Snapshot already exists; choose a new path."
_MSG = dict(p.split("=", 1) for p in _MSG_S.split(";;"))
_ID_INTS = ("model_id", "route_id", "cluster_id")
_M_INV = "Snapshot is invalid; no restoration plan was generated."
_M_NR = "Snapshot saved for inspection, but automatic restoration is blocked."


def _chk(cond, rsn, uare=False, **det):
    if not cond:
        cls = UserActionRequiredError if uare else ValidationError
        raise cls(_MSG.get(rsn, _M_INV), details={"reason": rsn, **det})


def _mt(ad, **p):
    kw = {"resource_name": "route targets", "params": p, "paginate": True}
    return ad.list_items_json("model_route_targets", **kw)


def read_snapshot_target(client, *, route_name, model_id, server_url, organization_id):
    """Resolve the exact route membership, then read the untruncated model."""
    ad = adapt_client(client)
    if route_name is None:
        _chk(model_id is not None, "snapshot_target_missing")
        mt = _mt(ad, model_id=model_id)
        rs = {x["route_id"] for x in mt if x.get("model_id") == model_id}
        rids = sorted(x for x in rs if _ci._is_int(x))
        _chk(len(rids) == 1, "snapshot_route_ambiguous", True, route_ids=rids)
        rec = ad.get_item_json("model_routes", rids[0], resource_name="route")
        route_name = str(rec.get("effective_name") or rec.get("name") or "").strip()
        _chk(route_name, "route_identity_unverified", True)
    route, warnings = resolve_route_identity(ad, route_name)
    _chk(route["identity_verified"], "route_identity_unverified", True)
    rid = route["id"]
    tgts = [x for x in _mt(ad, route_id=rid) if x.get("route_id") == rid]
    mids = sorted({x["model_id"] for x in tgts if type(x.get("model_id")) is int})
    ambig = len(tgts) != 1 or any(x.get("fallback_status_codes") for x in tgts)
    if model_id is None:
        ok_a = not ambig and len(mids) == 1
        _chk(ok_a, "snapshot_target_ambiguous", True, model_ids=mids)
        model_id = mids[0]
    _chk(model_id in mids, "snapshot_target_mismatch")
    model = ad.get_item_json("models", model_id, resource_name="model")
    ok_m = model.get("id") == model_id and type(model.get("cluster_id")) is int
    _chk(ok_m, "snapshot_identity_incomplete")
    kw = {"model": model, "route": route, "targets": tgts, "server_url": server_url}
    ident = build_deployment_identity(organization_id=organization_id, **kw)
    return model, ident, warnings


def _validate_benchmark_result(path: object) -> str:
    if not isinstance(path, (str, Path)) or not str(path).strip() or str(path) == "-":
        d = {"reason": "snapshot_reference_invalid"}
        raise ValidationError("Benchmark result path is invalid.", details=d)
    p = Path(path).expanduser()
    try:
        raw, _ = read_record_bytes_with_privacy(p, require_private=True)
        val = strict_json_loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, ValueError, RecursionError, TypeError) as exc:
        d = {"reason": "snapshot_reference_invalid", "path": str(p)}
        msg = "Benchmark result must be a private 0600 JSON object file."
        raise ValidationError(msg, details=d) from exc
    if not isinstance(val, dict):
        d = {"reason": "snapshot_reference_invalid", "path": str(p)}
        raise ValidationError("Benchmark result must be a JSON object.", details=d)
    return str(p.absolute())


def create_snapshot(
    client, *, route_name, model_id, server_url, organization_id, path, **kw
):
    """Create and atomically write a private deployment configuration snapshot."""
    dest, bres = Path(path).expanduser().absolute(), kw.get("benchmark_result")
    _chk(not (dest.exists() or dest.is_symlink()), "snapshot_exists")
    bm = _validate_benchmark_result(bres) if bres is not None else None
    tkw = {"route_name": route_name, "model_id": model_id, "server_url": server_url}
    tkw["organization_id"] = organization_id
    model, ident, warnings = read_snapshot_target(client, **tkw)
    schema = _ci.read_configuration_schema(adapt_client(client))
    rev = _ci.configuration_revision(model, schema=schema, require_complete=True)
    cfg, rm = rev["configuration"], rev["missing_fields"]
    rm_r = rev["missing_field_reasons"]
    pres = sorted(f for f in rm if rm_r.get(f) == "preserved_current")
    miss = sorted(set(rm) - set(pres))
    ext_req = _ci.EXTERNAL_CONFIGURATION_FIELDS - _ci.PRESERVED_CONFIGURATION_FIELDS
    evs = (None, {}, "")
    emp = sorted(f for f in ext_req if f not in cfg and model.get(f, 0) in evs)
    now, ch = datetime.now(UTC).isoformat(), _ci.configuration_digest(cfg)
    na, mrs = rev.get("not_applicable_fields", []), {f: rm_r[f] for f in miss}
    v1 = (SNAPSHOT_VERSION, f"snapshot-{uuid4().hex}", now, ident, cfg, ch, rev)
    snap = _z(_SNAP_B_K, *v1, miss, pres, emp, mrs, not miss, bm, na)
    snap["snapshot_hash"] = _ci.configuration_digest(snap)
    validate_snapshot(snap)
    try:
        raw_txt = json.dumps(snap, indent=2, sort_keys=True, allow_nan=False) + "\n"
    except (ValueError, TypeError) as exc:
        d = {"reason": "snapshot_write_failed"}
        raise ValidationError("Unable to finish writing snapshot.", details=d) from exc
    wks = _w("exists unavailable unsafe invalid_path")
    wkw = {f"{k}_reason": "snapshot_write_failed" for k in wks}
    write_private_file_atomic(dest, raw_txt, label="snapshot", **wkw)
    assess = restoration_assessment(snap)
    if assess["blockers"]:
        w = {"code": "snapshot_not_restorable", "message": _M_NR}
        warnings = [*warnings, w | {"details": {"fields": miss}}]
    out = {"snapshot": snap, "snapshot_file": str(dest), "restoration": assess}
    return out | {"remote_write": False}, warnings


def restoration_assessment(snapshot):
    """Explain recovery blockers without exposing values or weakening checks."""
    rsns, blks = snapshot.get("missing_field_reasons", {}), []
    for f in snapshot["missing_configuration_fields"]:
        r = rsns.get(f, "unavailable")
        act = _ACTIONS.get(r, _ACTIONS["unavailable"])
        blks.append({"field": f, "reason": r, "action": act})
    st = "blocked" if blks else "plan_available"
    na = snapshot.get("not_applicable_configuration_fields", [])
    pf = snapshot.get("preserved_configuration_fields", [])
    return _z(_ASS_K, st, blks, na, pf, True)


def load_snapshot(path):
    """Load and validate a private configuration snapshot JSON file."""
    try:
        snap = json.loads(read_record_bytes(path, require_private=True).decode("utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        d = {"reason": "snapshot_read_failed"}
        raise ValidationError("Unable to read snapshot JSON.", details=d) from exc
    validate_snapshot(snap)
    return snap


def validate_snapshot(snapshot):
    """Validate structure, identity, hashes, and replay safety of a snapshot."""
    s, _strs = snapshot, _ci._strs
    _R, _RV = "snapshot_dependencies_invalid", "snapshot_configuration_revision_invalid"
    _PRF, _EXT = _ci.PRESERVED_CONFIGURATION_FIELDS, _ci.EXTERNAL_CONFIGURATION_FIELDS
    _SCF = _ci.SNAPSHOT_CONFIGURATION_FIELDS
    sv = s.get("snapshot_version") if isinstance(s, dict) else None
    ok_v = isinstance(s, dict) and type(sv) is int and sv in {1, 2, SNAPSHOT_VERSION}
    _chk(ok_v, "unsupported_snapshot_version")
    ex = {"not_applicable_configuration_fields"} if sv in {2, 3} else set()
    alw_k = _REQ_SNAP_K | _OPT_SNAP_K | ex
    _chk(_REQ_SNAP_K <= set(s) <= alw_k, "snapshot_structure_invalid")
    sid = s["snapshot_id"]
    ok_sid = isinstance(sid, str) and bool(_SNAP_ID_RE.fullmatch(sid))
    _chk(ok_sid, "snapshot_identity_invalid")
    ok_ts = False
    with suppress(ValueError, TypeError):
        ok_ts = datetime.fromisoformat(s["created_at"]).tzinfo is not None
    _chk(ok_ts, "snapshot_timestamp_invalid")
    ident = s["identity"]
    ok_i = isinstance(ident, dict) and bool(ident.get("server_url"))
    ok_i = ok_i and all(type(ident.get(f)) is int for f in _ID_INTS)
    _chk(ok_i, "snapshot_identity_invalid")
    cfg, ch = s["configuration"], s["configuration_hash"]
    ok_c = isinstance(cfg, dict) and bool(cfg) and set(cfg) <= _SCF
    _chk(ok_c and not (sv < 3 and "env" in cfg), "snapshot_configuration_invalid")
    rev = s.get("configuration_revision")
    cap = rev.get("schema_evidence") if isinstance(rev, dict) else None
    if cap is not None:
        _ci.validate_schema_evidence(cap, server_url=ident["server_url"])
    unm, mf = _ci.unmodeled_schema_fields(cap), s["missing_configuration_fields"]
    alw, rc = _SCF | set(_ci.MODEL_UPDATE_SCHEMA) | set(unm), s["restoration_complete"]
    ok_mf = _strs(mf) and all(f in alw for f in mf)
    _chk(ok_mf and type(rc) is bool and rc == (not mf), _R)
    mr = s.get("missing_field_reasons", {f: "unavailable" for f in mf})
    _chk(_ci._kv_str(mr) and set(mr) == set(mf), _R)
    pf = s.get("preserved_configuration_fields", [])
    _chk(_strs(pf) and all(f in _PRF and f not in mf for f in pf), _R)
    if rev is not None:
        ok = isinstance(rev, dict) and rev.get("version") in {1, 2, 3}
        rmf = rev.get("missing_fields") if ok else None
        rmr = rev.get("missing_field_reasons") if ok else None
        ok_r = ok and rev.get("hash") == ch and rev.get("configuration") == cfg
        ok_r = ok_r and isinstance(rmf, list) and isinstance(rmr, dict)
        ok_r = ok_r and not (set(mf) - set(rmf))
        ok_r = ok_r and all(rmr.get(f) == r for f, r in mr.items())
        _chk(ok_r and all(rmr.get(f) == "preserved_current" for f in pf), _RV)
    ee = s.get("empty_external_configuration_fields", [])
    ok_e = _strs(ee) and len(ee) == len(set(ee)) and set(ee) <= (_EXT - _PRF)
    _chk(ok_e and not (set(ee) & set(mf)), _R)
    _chk(not (rev is not None and set(ee) & set(rev["missing_fields"])), _R)
    absent = s.get("not_applicable_configuration_fields", [])
    _chk(_strs(absent), _R)
    rv_n = rev.get("version") if rev is not None else None
    has_v23 = rev is not None and (rv_n == 2 or (rv_n == 3 and cap is not None))
    if absent or has_v23:
        _chk(isinstance(rev, dict), _RV)
        _ci.validate_schema_evidence(cap, server_url=ident["server_url"])
        ok_sd = sv in {2, 3} and rv_n in {2, 3}
        ok_sd = ok_sd and absent == rev.get("not_applicable_fields")
        ok_sd = ok_sd and set(absent) <= set(cap["not_applicable_fields"])
        _chk(ok_sd and not (set(absent) & (set(cfg) | set(mf))), _RV)
        _chk(set(ee) == set(rev.get("empty_external_fields", [])), _R)
        _chk(set(rev["missing_fields"]) == set(mf) | set(pf), _RV)
    else:
        _chk(cap is None, _RV)
    kw_p = {"schema": cap, "preserve_environment": sv >= 3, "require_complete": True}
    arg = {**cfg, **dict.fromkeys(ee)}
    proj, pmiss, _ = _ci.project_configuration_details(arg, **kw_p)
    pblk = {f for f in pmiss if f not in _PRF and f not in absent}
    _chk(proj == cfg and pblk.issubset(mf), "snapshot_configuration_unsafe")
    _chk({"name", "source"} <= cfg.keys(), "snapshot_configuration_incomplete")
    bm = s["benchmark_result"]
    _chk(bm is None or isinstance(bm, str), "snapshot_reference_invalid")
    _chk(ch == _ci.configuration_digest(cfg), "snapshot_configuration_hash_mismatch")
    body = {k: v for k, v in s.items() if k != "snapshot_hash"}
    _chk(s["snapshot_hash"] == _ci.configuration_digest(body), "snapshot_hash_mismatch")
