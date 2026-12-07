"""Project operation facts into a stable, non-executable follow-up view."""

import shlex
from contextlib import contextmanager
from contextvars import ContextVar

from ..core.api_surface import public_api_surface
from .rendering import as_dict as _d

_PREFIX = ContextVar("gpustack_follow_up_prefix", default=("gpustackctl",))
_G = "access show|config get|config list|models snapshot show;;access create|workers update|configure|config use|config clear-key|config delete;;server_url profile requested_organization_id organization_id model_id model_name cluster_id route_id route_name effective_name instance_id worker_id target_id;;plan_file:plan source_plan_file:source_plan snapshot_file:snapshot rollout_file:rollout result_file:result save_to:plan apply_result_file:apply_result;;suggested_commands recovery_commands continuation_commands recovery_command next_action help_command;;model:model_id:cluster_id instance:instance_id: route:route_id:route_id cluster:cluster_id:;;list get status wait logs files;;--profile --organization-id --output -o --jq;;--no-input --pretty --debug --compact --wide;;--profile= --organization-id= --output= --jq=;;command commands;;not_sent succeeded failed unknown;;| || && ; > >> <"
_T = [tuple(x.split("|" if i < 2 else None)) for i, x in enumerate(_G.split(";;"))]
_RO, _WO, _TS, _ARTS, _CMDS, _RES, _RDS, _O2, _O1, _OP, _NQ, _V, _BAD = _T
_FX: dict[str, str] = {}
for _e in public_api_surface()["entries"]:
    *_p, _a = _e["command"].split()
    for _x in _a.split("/"):
        _FX[" ".join([*_p, _x])] = "read" if _x in _RDS else _e["kind"]
_FX |= dict.fromkeys(_WO, "write") | dict.fromkeys(_RO, "read")
_HT = {"", "completion"} | {" ".join(c.split()[:n]) for n in (1, 2, 3) for c in _FX}


@contextmanager
def follow_up_scope(prefix: tuple[str, ...]):
    """Bind the active CLI prefix used to qualify follow-up commands."""
    tok = _PREFIX.set(prefix)
    try:
        yield
    finally:
        _PREFIX.reset(tok)


def _command(val: object, pfx: tuple[str, ...]) -> tuple[str, str] | None:
    try:
        ws = shlex.split(val) if isinstance(val, str) else []
    except ValueError:
        return None
    env = []
    while ws and ws[0].startswith(("GPUSTACK_URL=", "GPUSTACK_ORGANIZATION_ID=")):
        env.append(f"{(nv := ws.pop(0).split('=', 1))[0]}={shlex.quote(nv[1])}")
    if not ws or ws[0] != "gpustackctl" or any(w in _BAD for w in ws):
        return None
    r = ws[1:]
    while r and r[0].startswith("-") and (len(r) > 1 or r[0] not in {"--help", "-h"}):
        if not (s := 2 if r[0] in _O2 else int(r[0] in _O1 or r[0].startswith(_OP))):
            return None
        r = r[s:]
    if r and ws[-1] in {"--help", "-h"}:
        ok = all(not t.startswith("-") for t in r[:-1]) and " ".join(r[:-1]) in _HT
        return (" ".join([*env, shlex.join(ws)]), "read") if ok else None
    ks = (" ".join(r[:n]) for n in (3, 2, 1))
    if not (eff := next((_FX[k] for k in ks if k in _FX), None)):
        return None
    add: list[str] = []
    for o in ("--no-input", "--profile", "--organization-id"):
        if o in pfx and not any(w == o or w.startswith(f"{o}=") for w in ws[1:]):
            add += [o] if o == "--no-input" else [o, pfx[pfx.index(o) + 1]]
    return " ".join([*env, shlex.join([ws[0], *add, *ws[1:]])]), eff


def attach_follow_up(payload: dict, *, prefix: tuple[str, ...] | None = None) -> dict:
    """Attach normalized target, artifact, and command metadata under meta.follow_up."""
    pfx = _PREFIX.get() if prefix is None else prefix
    d, meta = _d(payload.get("data")), dict(_d(payload.get("meta")))
    e0 = _d(errs[0]) if isinstance(errs := payload.get("errors"), list) and errs else {}
    det, tg, arts, acts, its = _d(e0.get("details")), {}, {}, {}, []
    p1 = (_d(meta.get("follow_up")).get("target"), meta.get("environment"))
    p2 = (
        d.get("target_identity"),
        d.get("identity"),
        det.get("identity"),
        det,
    )
    sn, pl = _d(d.get("snapshot")).get("identity"), _d(d.get("plan"))
    rl = _d(_d(d.get("rollout")).get("spec")).get("identity")
    for src in (*p1, *p2, sn, pl.get("target_identity"), rl):
        tg |= {k: v for k, v in _d(src).items() if k in _TS and type(v) in (str, int)}
    rs = _d(d.get("restart"))
    rm = _d(rs.get("resumed") or rs.get("stopped"))
    fb = _d(d.get("model_after")) or _d(rm.get("model_after"))
    sel_i = _d(d.get("selected_instance")) or _d(
        _d(det.get("diagnostics")).get("selected_instance")
    )
    rd_res = _d(d.get("resource"))
    if isinstance(rid_ := rd_res.get("route_id"), int) and "route_id" not in tg:
        tg["route_id"] = rid_
    if isinstance(wid_ := rd_res.get("worker_id") or sel_i.get("worker_id"), int):
        tg.setdefault("worker_id", wid_)
    if isinstance(iid_ := sel_i.get("id"), int):
        tg.setdefault("instance_id", iid_)
    if isinstance(rtg_id := _d(d.get("route_target")).get("id"), int):
        tg.setdefault("target_id", rtg_id)
    for r, ik, ek in (s.split(":") for s in _RES):
        it = _d(d.get(r)) or (fb if r == "model" else {})
        if r == "model" and not it and "name" in rd_res and "replicas" in rd_res:
            it = rd_res
        for sk, tk in (("id", ik), (ek, ek), ("name", f"{r}_name")):
            if sk and type(v := it.get(sk)) is (str if sk == "name" else int):
                tg.setdefault(tk, v)
    if isinstance(sp_dl := _d(d.get("download")).get("saved_to"), str) and sp_dl:
        arts.setdefault(
            ("download", sp_dl),
            {"kind": "download", "path": sp_dl, "source": "data.download.saved_to"},
        )
    for key, src in (("meta", meta), ("data", d), ("errors[0].details", det)):
        for f, k in (x.split(":") for x in _ARTS):
            if isinstance(p := src.get(f), str) and p:
                arts.setdefault((k, p), {"kind": k, "path": p, "source": f"{key}.{f}"})
    for key, src in (("data", d), ("errors[0].details", det), ("meta", meta)):
        its += [(f"{key}.{f}", src.get(f)) for f in _CMDS]
        if isinstance(na := src.get("next_actions"), list):
            its += [(f"{key}.next_actions", _d(a).get(q)) for a in na for q in _NQ]
    for sn_i, raw in its:
        for val in raw if isinstance(raw, list) else [raw]:
            if p := _command(val, pfx):
                acts.setdefault(p[0], {"command": p[0], "effect": p[1], "source": sn_i})
    r0 = det.get("reason") or e0.get("code") or d.get("reason")
    b = (d.get("status") == "blocked" and d.get("blockers")) or det.get("blockers")
    r0 = _d(b[0]).get("code") if r0 is None and isinstance(b, list) and b else r0
    o = v if (v := det.get("request_outcome", d.get("request_outcome"))) in _V else None
    fu = {"version": 1, "target": tg, "authorization": "not_granted"}
    fu |= {"artifacts": [*arts.values()], "actions": [*acts.values()]}
    fu |= {"reason": r0 if isinstance(r0, str) else None, "request_outcome": o}
    return {**payload, "meta": {**meta, "follow_up": fu}}
