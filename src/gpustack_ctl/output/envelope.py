"""JSON envelope builders, event streaming, and dispatch/error rendering."""

import json
import shlex
import sys
import traceback
from contextlib import suppress
from datetime import UTC, datetime
from itertools import groupby

from ..core.redaction import public_text_or_none, redact_error_payload
from ..core.value_utils import render_issue
from . import pretty as P
from . import rendering as R
from .follow_up import attach_follow_up
from .pretty import PRETTY_RENDERERS as _PRETTY_RENDERERS
from .terminal import terminal_text

_G = "suggested_commands recovery_commands continuation_commands recovery_command next_action next_actions help_command;;operation_phase verification_phase remote_write inference_requests inference_request_count remote_consumption_unknown deletion_attempts journal_persistence journal_error rollout_file restore_success runtime_success;;attempts timeout_seconds model_ready route_ready;;id name backend;;status instance state state_message worker download_progress restart_count reason"
_FU_S, _FK_S, _WK_S, _MK_S, _DK_S = (x.split() for x in _G.split(";;"))
_FU, _FK, _RED = frozenset(_FU_S), _FK_S, "\x1b[1;31m"
_W, _H, _KV = R.write_line, R.write_heading, R.write_key_values
_D, _L, _S = R.as_dict, R.as_list, R.stringify_scalar


def render_meta(*, command: str, output: str, version: str) -> dict:
    """Build common metadata attached to every CLI response."""
    return {"command": command, "output": output, "version": version}


def ensure_payload_shape(p: dict, *, meta: dict) -> dict:
    """Normalize a handler payload to the standard top-level contract."""
    out = {"ok": True, "summary": None, "data": {}, "warnings": [], "errors": [], **p}
    out["meta"] = {**meta, **out.get("meta", {})}
    return attach_follow_up(out)


def render_success(*, data=None, summary=None, meta=None, warnings=None) -> dict:
    """Build a standard success payload."""
    body = {"summary": summary, "data": data or {}, "warnings": warnings or []}
    return ensure_payload_shape(body, meta=meta or {})


def _err_env(msg, code, det, data, warns, meta, rt) -> dict:
    if rt:
        ex = det.get("identity")
        det["identity"] = {**rt, **ex} if isinstance(ex, dict) else dict(rt)
    err = render_issue(code=code, message=msg, details=det)
    p = {"ok": False, "summary": msg, "data": data, "warnings": warns}
    p.update({"errors": [err], "meta": meta or {}})
    return attach_follow_up(redact_error_payload(p))


def render_error(
    e, *, debug=False, meta=None, traceback_text=None, runtime_identity=None
) -> dict:
    """Build a standard error payload from a CLIError."""
    det = dict(e.details)
    if debug and traceback_text:
        det["traceback"] = traceback_text
    return _err_env(e.message, e.code, det, e.data, e.warnings, meta, runtime_identity)


def render_unexpected_error(*, debug=False, meta=None, runtime_identity=None) -> dict:
    """Build a fallback payload for unexpected exceptions."""
    et, _v, tb = sys.exc_info()
    det = {}
    if debug:
        fr = [
            {"file": f.filename, "line": f.lineno, "function": f.name}
            for f in traceback.extract_tb(tb)
        ]
        det = {"exception_type": et.__name__ if et else "unknown", "traceback": fr}
    a = ("An unexpected error occurred.", "unexpected_error", det, {}, [])
    return _err_env(*a, meta, runtime_identity)


def print_json(payload: dict, *, stream=None, compact=False) -> None:
    """Write JSON output with a stable shape and formatting."""
    s = sys.stdout if stream is None else stream
    c = compact or R._COMPACT_JSON.get()
    kw = {"separators": (",", ":")} if c else {"indent": 2}
    rendered = json.dumps(
        payload, ensure_ascii=True, sort_keys=True, allow_nan=False, **kw
    )
    s.write(rendered + "\n")


def _cmd_sig(cmd) -> tuple[str, ...] | None:
    if not isinstance(cmd, str) or not cmd.strip():
        return None
    ws = cmd.split()
    with suppress(ValueError):
        ws = shlex.split(cmd)
    out, i = [], 0
    while i < len(ws):
        if (w := ws[i]) in {"--profile", "--organization-id"}:
            i += 2
        else:
            if w != "--no-input" and not w.startswith(
                ("--profile=", "--organization-id=")
            ):
                out.append(w)
            i += 1
    return tuple(out) or None


def _inline_sigs(cmd: str, payload: dict) -> set[tuple[str, ...]]:
    d, cmds = _D(payload.get("data")), []
    if cmd == "deploy apply":
        cmds = [_D(a).get("command") for a in _L(d.get("next_actions"))]
    elif cmd == "deploy":
        cmds = [_D(d.get("next_steps")).get("access_create")]
    elif cmd == "deploy evaluate":
        for f in ("next", "next_actions", "suggested_commands"):
            cs = [r] if isinstance(r := d.get(f), str) else _L(r)
            cmds.extend(_D(x).get("command") if isinstance(x, dict) else x for x in cs)
    return {s for c in cmds if (s := _cmd_sig(c)) is not None}


def _print_fu(p: dict, s, excl=None) -> None:
    acts = _L(_D(_D(p.get("meta")).get("follow_up")).get("actions"))
    if excl:
        acts = [a for a in acts if _cmd_sig(_D(a).get("command")) not in excl]
    if not acts:
        return
    _W(s)
    _H(s, "Next actions:")
    for ad in (_D(a) for a in acts):
        _W(s, f"- [{_S(ad.get('effect'))}] {_S(ad.get('command'))}")
    _W(s, "Review the JSON result; suggested actions do not grant authorization.")


def print_pretty(payload: dict, *, stream=None) -> None:
    """Write a compact human-readable representation."""
    s = sys.stdout if stream is None else stream
    cmd = " ".join(str(payload.get("meta", {}).get("command") or "").split()[1:])
    if cmd == "deploy evaluate":
        P.print_pretty_evaluation(payload, stream=s)
        return _print_fu(payload, s, _inline_sigs(cmd, payload))
    raw_v, bm = payload.get("data"), cmd == "models benchmark"
    raw = raw_v if isinstance(raw_v, dict) else {}
    rv = raw.get("result_version")
    tr = isinstance(rv, str) and rv in {"trials-v1", "trials-v2"}
    if tr or (bm and (isinstance(raw.get("trials"), list) or "trial_success" in raw)):
        P.print_pretty_trials(payload, stream=s)
        return _print_fu(payload, s)
    if bm and raw.get("counts"):
        P.print_pretty_benchmark(payload, stream=s)
        return _print_fu(payload, s)
    if not payload.get("ok"):
        return _print_pretty_error(payload, s)
    if cmd == "models" and isinstance(raw, dict):
        tm = {"status": "models status", "logs": "models logs", "access": "access show"}
        cmd = (
            "models list"
            if raw.get("task") is None and "models" in raw
            else tm.get(raw.get("task"), cmd)
        )
    if (fn := _PRETTY_RENDERERS.get(cmd)) is not None:
        fn(payload, stream=s)
        return _print_fu(payload, s, _inline_sigs(cmd, payload))
    _W(s, payload.get("summary") or "Command completed.")
    R.print_issue_section(s, "Warnings", payload.get("warnings"))
    _print_fu(payload, s)


def emit(payload: dict, *, pretty=False, stream=None, compact=False) -> None:
    """Keep machine envelopes on stdout and human diagnostics on stderr."""
    if not pretty:
        return print_json(payload, stream=stream, compact=compact)
    out = sys.stderr if stream is None and payload.get("ok") is False else stream
    print_pretty(payload, stream=out)


def _uncovered(val, cov: set[tuple[str, ...]]) -> tuple[bool, object]:
    if not cov:
        return True, val
    if isinstance(val, str):
        return (False, None) if _cmd_sig(val) in cov else (True, val)
    if isinstance(val, dict):
        c, rcs = val.get("command"), val.get("commands")
        hc = isinstance(c, str) and bool(c.strip())
        hcs = (
            isinstance(rcs, list) and bool(rcs) and all(isinstance(x, str) for x in rcs)
        )
        if not hc and not hcs:
            return True, val
        upd, rem = dict(val), hc and _cmd_sig(c) not in cov
        if hc and not rem:
            upd.pop("command", None)
        if hcs:
            if kept := [x for x in rcs if _cmd_sig(x) not in cov]:
                upd["commands"], rem = kept, True
            else:
                upd.pop("commands", None)
        return (True, upd) if rem else (False, None)
    if isinstance(val, list) and val:
        ps = [
            _uncovered(i, cov) if isinstance(i, str | dict) else (True, i) for i in val
        ]
        return bool(res := [f for k, f in ps if k]), res
    return True, val


def _next(s, cmds: list) -> None:
    if cmds:
        _H(s, "Next:")
        for c in cmds:
            _W(s, f"- {c}")


def _print_blocked(det: dict, s) -> None:
    m, diag = _D(det.get("model")), _D(det.get("diagnostics"))
    inst = _D(diag.get("selected_instance"))
    ks = ("model_id", "model", "instance_id", "instance_state", "reason")
    vs = [
        m.get("id"),
        m.get("name"),
        *(inst.get(k) for k in ("id", "state", "state_message")),
    ]
    _KV(s, "Blocked deployment", list(zip(ks, vs, strict=True)))
    P.print_log_analysis_section(s, _D(diag.get("analysis")))
    P.print_failure_log_tail(s, diag)
    R.write_resource_remediation(s, _D(det.get("resource_remediation")))
    _next(s, [c for c in _L(det.get("suggested_commands")) if isinstance(c, str) and c])


def _print_previous_log_tail(s, instance_id, raw: str) -> None:
    lines = raw.splitlines()
    enc = "\n".join(lines[-50:]).encode("utf-8")
    tr = " [truncated]:" if len(lines) > 50 or len(enc) > 16384 else ":"
    _W(s, f"Previous logs (instance {instance_id}){tr}")
    _W(s, terminal_text(enc[-16384:].decode("utf-8", errors="ignore")))


def _print_wait_timeout(err: dict, s) -> None:
    det = _D(err.get("details"))
    m, r, w, diag = (_D(det.get(k)) for k in ("model", "route", "wait", "diagnostics"))
    inst = _D(diag.get("selected_instance"))
    logs_d, prev_d = _D(diag.get("logs")), _D(diag.get("previous_logs"))
    has_log_text = isinstance(logs_d.get("text"), str) and bool(logs_d["text"])
    has_prev_text = isinstance(prev_d.get("text"), str) and bool(prev_d["text"])
    st_low = str(inst.get("state") or "").lower()
    stalled = {"error", "failed", "starting", "initializing", "downloading"}
    if has_log_text:
        P.print_failure_log_tail(s, diag)
        if has_prev_text:
            _print_previous_log_tail(s, inst.get("id"), prev_d["text"])
    elif has_prev_text:
        P.print_failure_log_tail(s, {**diag, "logs": prev_d})
    elif (
        st_low in stalled
        or diag.get("status") == "unavailable"
        or logs_d.get("status") == "unavailable"
    ):
        P.print_failure_log_tail(s, diag)
    rr = f"{m.get('ready_replicas')}/{m.get('replicas')}"
    rt = f"{r.get('ready_target_count')}/{r.get('target_count')}"
    _KV(s, "Model", [(k, m.get(k)) for k in _MK_S] + [("ready_replicas", rr)])
    _KV(s, "Route", [("name", r.get("name")), ("ready_targets", rt)])
    _KV(s, "Wait", [(k, w.get(k)) for k in _WK_S])
    if prog := [p for x in _L(det.get("progress")) if (p := _D(x))]:
        _H(s, "Progress:")
        nd = "No detail reported."
        its = ((o.get("phase") or "observation", o.get("message") or nd) for o in prog)
        for (ph, msg), grp in groupby(its):
            lbl = f"{ph} (x{n})" if (n := sum(1 for _ in grp)) > 1 else ph
            _W(s, f"- {lbl}: {msg}")
    raw_r, dr = diag.get("reason"), _D(diag.get("reason"))
    fb = raw_r if not dr and isinstance(raw_r, (str, int, float)) else None
    ins = f"{inst.get('name')} (id={_S(inst.get('id'))})" if inst else None
    raw_sm = inst.get("state_message")
    sm = (
        public_text_or_none(" ".join(raw_sm.split()), preserve_url_locations=False)
        if isinstance(raw_sm, str) and raw_sm.strip()
        else None
    )
    wn = inst.get("worker_name") or inst.get("worker_id")
    rsn = dr.get("message") or dr.get("code") or fb
    d_v = [diag.get("status"), ins, inst.get("state"), sm, wn]
    d_v += [inst.get("download_progress"), inst.get("restart_count"), rsn]
    _KV(s, "Diagnostics", list(zip(_DK_S, d_v, strict=True)))
    P.print_log_analysis_section(s, _D(diag.get("analysis")))
    R.write_resource_remediation(s, _D(det.get("resource_remediation")))
    nc, mid, iid = list(_L(det.get("suggested_commands"))), m.get("id"), inst.get("id")
    if mid is not None and not nc:
        c1, c2 = f"models status --id {mid}", f"--pretty models wait --id {mid}"
        nc = [f"gpustackctl {c1}", f"gpustackctl {c2} --wait-timeout 1800"]
    if iid is not None and mid is not None:
        nc += [f"gpustackctl models logs --instance-id {iid} --id {mid} --tail 1000"]
    _next(s, nc)


def _print_pretty_error(payload: dict, s) -> None:
    pfx = R.ansi_wrap(s, "error:", _RED)
    if not (errors := _L(payload.get("errors"))):
        _W(s, f"{pfx} Unknown error")
        return _print_fu(payload, s)
    fu = _D(_D(payload.get("meta")).get("follow_up"))
    fs = {sig for a in _L(fu.get("actions")) if (sig := _cmd_sig(_D(a).get("command")))}
    has_ded = any(
        (ed := _D(e)).get("code") == "wait_timeout"
        or _D(ed.get("details")).get("reason") == "readiness_blocked"
        or _L(_D(ed.get("details")).get("instances"))
        for e in errors
    )
    rsigs: set[tuple[str, ...]] = set()
    for idx, item in enumerate(errors):
        ed = _D(item)
        _W(s, f"{pfx} {terminal_text(str(ed.get('message', 'Unknown error')))}")
        det = _D(ed.get("details"))
        if rf := det.get("result_file"):
            _W(s, f"result_file: {rf}")
        if ed.get("code") == "wait_timeout":
            _print_wait_timeout(ed, s)
            continue
        if det.get("reason") == "readiness_blocked":
            _print_blocked(det, s)
            continue
        if insts := _L(det.get("instances")):
            if sr := det.get("selection_reason"):
                _W(s, f"Selection rule: {sr}")
            _H(s, "Candidate instances:")
            for x in (_D(i) for i in insts):
                w = x.get("worker_name") or x.get("worker_id") or "unknown"
                st, ua = x.get("state") or "unknown", x.get("updated_at") or "unknown"
                msg = f"id={_S(x.get('id'))} name={_S(x.get('name'))} state={st} worker={w}"
                _W(s, f"- {msg} updated_at={ua} restarts={_S(x.get('restart_count'))}")
                if sm := x.get("state_message"):
                    _W(s, f"  note: {sm}")
            _W(s, "Next: rerun with --instance-id <id>.")
            continue
        for k, v in det.items():
            if k == "result_file" and rf:
                continue
            if idx == 0 and not has_ded and k in _FU:
                keep, v = _uncovered(v, fs)
                if not keep:
                    continue
            if not isinstance(v, (dict, list)) or not v:
                _W(s, f"  {k}: {'(none)' if isinstance(v, (dict, list)) else _S(v)}")
            else:
                _W(s, f"  {k}:")
                R.write_nested(s, v, indent="    ", skip=False)
    data = _D(payload.get("data"))
    cmd = " ".join(str(_D(payload.get("meta")).get("command") or "").split()[1:])
    if cmd == "config check" and "checks" in data:
        P.print_config_check_sections(s, data)
        R.print_issue_section(s, "Warnings", payload.get("warnings"))
    if "operation_phase" in data or "verification_phase" in data:
        facts = [
            (k, "unknown" if data[k] is None else data[k]) for k in _FK if k in data
        ]
        _KV(s, "Retained operation facts", facts)
        if "smoke" in data:
            smk = _D(data["smoke"]).get("smoke_success")
            _KV(s, "Inference", [("smoke_success", smk)])
        _KV(s, "Recovery handoff", list(_D(data.get("recovery")).items()))
        acts = [c for a in _L(data.get("next_actions")) if (c := _D(a).get("command"))]
        for c in acts:
            _W(s, f"Observe: {c}")
        rsigs.update(g for c in acts if (g := _cmd_sig(c)) is not None)
    if not has_ded:
        _print_fu(payload, s, rsigs)


def scrub_event_identity(identity: dict | None) -> dict:
    """Redact credentials from event identity metadata."""
    c = redact_error_payload({"data": dict(identity)}) if identity else {}
    return c["data"] if isinstance(c, dict) and isinstance(c.get("data"), dict) else {}


class EventStream:
    """Emit structured JSONL events or plain terminal progress lines."""

    def __init__(self, stream, *, jsonl: bool, identity: dict | None = None):
        self.stream, self.jsonl, self.seq, self._open = stream, jsonl, 0, False
        self.identity = scrub_event_identity(identity)

    def emit(self, kind: str, data: dict) -> None:
        s, self.seq, p = self.stream, self.seq + 1, data
        if isinstance(data, dict):
            if kind in {"error", "warning"}:
                p = redact_error_payload(data)
            elif kind == "progress":
                p = scrub_event_identity(data)
            elif isinstance(data.get("identity"), dict):
                p = {**data, "identity": scrub_event_identity(data["identity"])}
        if self.jsonl:
            ev = {"schema_version": 1, "type": kind, "sequence": self.seq, "data": p}
            ev["observed_at"] = datetime.now(UTC).isoformat()
            ev["identity"] = scrub_event_identity(self.identity)
            s.write(json.dumps(ev, ensure_ascii=True, allow_nan=False) + "\n")
        elif kind == "log":
            txt = terminal_text(p["text"].replace("\r\n", "\n").replace("\r", "\n"))
            s.write(txt)
            self._open = bool(txt) and not txt.endswith("\n")
        else:
            msg = terminal_text(str(p.get("message") or p.get("reason") or kind))
            s.write(("\n" if self._open else "") + f"[{kind}] {msg}\n")
            self._open = False
        s.flush()

    def error(self, error) -> None:
        s = self.stream
        if not self.jsonl and s is not sys.stderr:
            es = EventStream(sys.stderr, jsonl=False, identity=self.identity)
            return es.error(error)
        raw = {"code": error.code, "message": error.message, "details": error.details}
        p = r if isinstance(r := redact_error_payload(raw), dict) else raw
        self.emit("error", p)
        if not self.jsonl and isinstance(det := p.get("details"), dict):
            raw_i = det.get("instances")
            insts = raw_i if isinstance(raw_i, list) else []
            for c in (x for x in insts if isinstance(x, dict)):
                st = terminal_text(str(c.get("state") or "unknown"))
                s.write(f"Instance {c.get('id')}: {st}; select with --instance-id\n")
            raw_c = det.get("suggested_commands")
            cmds = raw_c if isinstance(raw_c, list) else []
            s.writelines(f"Next: {terminal_text(str(x))}\n" for x in cmds)
        r_end = (
            det.get("reason")
            if isinstance(det := p.get("details"), dict)
            and isinstance(det.get("reason"), str)
            else None
        ) or error.code
        self.emit("end", {"reason": r_end, "exit_code": int(error.exit_code)})
