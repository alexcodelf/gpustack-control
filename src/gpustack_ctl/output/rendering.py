"""Shared helpers for human-readable CLI rendering."""

import json
import os
import shutil
import unicodedata
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from math import isfinite

from .terminal import ANSI_ESCAPE_RE, terminal_text

_WIDE_TABLES = ContextVar("gpustackctl_wide_tables", default=False)
_COMPACT_JSON = ContextVar("gpustackctl_compact_json", default=False)
_DIM, _RST, _EMPTY = "\x1b[2m", "\x1b[0m", (None, "", [], {})
_TR = str.maketrans("\n\r\t", "   ")
_S = "32:ready running succeeded matched ok healthy verified compatible complete completed passed supported;;31:error failed unhealthy mismatched incompatible aborted unverified unreachable;;33:stopped paused blocked partial warning degraded pending cleanup_pending deletion_pending starting downloading incomplete inconclusive maintenance;;2:unknown not_checked not_sent not_requested skipped unavailable"
_G = "state status health healthy phase verdict compatible outcome request_outcome observation configuration runtime verification run_status attribution eligible;;state status lifecycle_state run_status phase verdict feasible compatible request_outcome observation verification configuration runtime capacity_released replica_convergence health healthy attribution cleanup_status recreation_status route_cleanup resource;;FORCE_COLOR CLICOLOR_FORCE;;0 false no off;;_state _status _phase _outcome;;server_computed_at cache_age_seconds;;plan_id plan_hash status expires_at environment;;bytes KiB MiB GiB;;B KiB MiB GiB TiB"
_PT_S = "Server-assessed deployment; not a reservation or performance ranking.;;Proposed additions / explicit conflicts;;Exact reviewed specification;;Choose action 1 to confirm an available plan.;;Apply requires --confirm.;;Apply rechecks this specification. Unknown creation is not replayed."
_RT_S = "Resource actions (manual confirmation required):;;- The CLI will not stop or restart an existing model automatically.;;available VRAM;;known required floor;;- no running model with observable resource usage was found;;- model {0} (id={1}) has an observed claim of {2}; release and future placement are unverified;;- after a resource change: "
_T = [tuple(x.split()) for x in _G.split(";;")]
_SH, _SK, _FC, _OFF, _SFX, _FS, _PKS, _UB, _US = _T
_STATUS_H, _STATUS_K = frozenset(_SH), frozenset(_SK)
_PT, _RT = _PT_S.split(";;"), _RT_S.split(";;")
_SC: dict[str, str] = {}
for _grp in _S.split(";;"):
    _c, _ws = _grp.split(":")
    _SC |= dict.fromkeys(_ws.split(), f"\x1b[{_c}m")


def _scope(var: ContextVar[bool], en: bool):
    tok = var.set(bool(en))
    try:
        yield
    finally:
        var.reset(tok)


_WT, _CJ = _WIDE_TABLES, _COMPACT_JSON
wide_output_scope = contextmanager(lambda enabled=True: _scope(_WT, enabled))
compact_output_scope = contextmanager(lambda enabled=True: _scope(_CJ, enabled))


def as_dict(value):
    return value if isinstance(value, dict) else {}


def as_list(value):
    return value if isinstance(value, list) else []


def use_ansi_color(s) -> bool:
    """Enable ANSI styling on interactive color-capable terminals."""
    g = os.environ.get
    if g("NO_COLOR") is not None:
        return False
    if any((v := g(k)) and v.strip().lower() not in _OFF for k in _FC):
        return True
    if g("TERM") == "dumb" or (g("CLICOLOR") or "").strip().lower() in _OFF:
        return False
    with suppress(OSError, ValueError):
        return bool(fn()) if callable(fn := getattr(s, "isatty", None)) else False
    return False


def style_status_token(s, text: str, *, key: str | None = None) -> str:
    safe = terminal_text(text)
    tok = (key if key is not None else safe).strip().lower()
    ansi = _SC.get(tok) if use_ansi_color(s) else None
    return f"{ansi}{safe}{_RST}" if ansi else safe


def ansi_wrap(s, text: str, code: str) -> str:
    safe = terminal_text(text)
    return f"{code}{safe}{_RST}" if use_ansi_color(s) else safe


def stringify_scalar(v) -> str:
    if isinstance(v, (int, float, str)) and not isinstance(v, bool):
        return str(v)
    return json.dumps(v, ensure_ascii=True, sort_keys=True)


def write_line(s, text: str = "") -> None:
    s.write(terminal_text(text) + "\n")


def write_heading(s, title: str) -> None:
    s.write(ansi_wrap(s, title, "\x1b[1m") + "\n")


def _kv_fmt(s, k: str, v, color: bool) -> str:
    raw, low = stringify_scalar(v), k.strip().lower()
    st = low in _STATUS_K or low.endswith(_SFX)
    return style_status_token(s, raw) if color and st else terminal_text(raw)


def write_nested(s, val, *, indent, depth=0, color=False, skip=True, p0=None) -> None:
    lead, sf = (indent if p0 is None else p0), stringify_scalar
    if not isinstance(val, (dict, list)) or not val or depth >= 4:
        sfx = "(none)" if isinstance(val, (dict, list)) else sf(val)
        return write_line(s, f"{lead}{sfx}")
    kw = {"depth": depth + 1, "color": color, "skip": skip}
    if isinstance(val, dict):
        vis = [(k, v) for k, v in val.items() if not skip or v not in _EMPTY]
        if not vis:
            return write_line(s, f"{lead}(none)")
        for i, (k, v) in enumerate(vis):
            p, kt = (lead if i == 0 else indent), terminal_text(str(k))
            if isinstance(v, (dict, list)):
                write_line(s, f"{p}{kt}:")
                write_nested(s, v, indent=indent + "  ", **kw)
            else:
                s.write(f"{p}{kt}: {_kv_fmt(s, str(k), v, color)}\n")
        return None
    for it in val:
        if isinstance(it, dict):
            sub = {"depth": depth, "color": color, "skip": skip, "p0": f"{indent}- "}
            write_nested(s, it, indent=indent + "  ", **sub)
        elif not isinstance(it, list) or not it:
            write_line(s, f"{indent}- {'(none)' if it == [] else sf(it)}")
        elif not skip and all(not isinstance(x, (dict, list)) for x in it):
            write_line(s, f"{indent}- {', '.join(sf(x) for x in it)}")
        elif depth + 1 < 4:
            write_line(s, f"{indent}-")
            write_nested(s, it, indent=indent + "  ", **kw)
        else:
            write_line(s, f"{indent}- {sf(it)}")


def write_key_values(s, title: str, rows, *, multiline: bool = False) -> None:
    if not (filtered := [(k, v) for k, v in rows if v not in _EMPTY]):
        return
    color = use_ansi_color(s)
    write_heading(s, f"{title}:")
    for k, v in filtered:
        lbl = ansi_wrap(s, f"- {k}:", _DIM)
        if multiline and isinstance(v, (dict, list)):
            s.write(f"{lbl}\n")
            write_nested(s, v, indent="    ", color=color)
        else:
            s.write(f"{lbl} {_kv_fmt(s, k, v, True)}\n")


def print_issue_section(s, title: str, items) -> None:
    if not (issues := [d for item in as_list(items) if (d := as_dict(item))]):
        return
    write_heading(s, f"{title}:")
    for it in issues:
        pfx = f"[{it['code']}] " if it.get("code") else ""
        write_line(s, f"- {pfx}{it.get('message', 'Issue detected.')}")


def _cw(c: str) -> int:
    ea = unicodedata.east_asian_width(c)
    return 0 if unicodedata.combining(c) else 2 if ea in {"W", "F"} else 1


def display_width(text: str) -> int:
    """Compute terminal cell width, counting East Asian wide characters as 2."""
    return sum(_cw(c) for c in ANSI_ESCAPE_RE.sub("", text))


def truncate_cell(text: str, max_w: int) -> str:
    """Truncate text to max_w terminal cells, adding '...' when room allows."""
    if max_w <= 0 or display_width(text) <= max_w:
        return "" if max_w <= 0 else text
    sfx = "..." if max_w > 3 else ""
    budget, out = max_w - len(sfx), []
    for ch in text:
        if (budget := budget - _cw(ch)) < 0:
            break
        out.append(ch)
    return "".join(out) + sfx


def _tty_cols(s) -> int | None:
    with suppress(OSError, ValueError):
        if not (callable(fn := getattr(s, "isatty", None)) and fn()):
            return None
        if callable(fno := getattr(s, "fileno", None)):
            with suppress(OSError, ValueError):
                if (c := os.get_terminal_size(fno()).columns) > 0:
                    return c
        exp, st = getattr(s, "columns", None), shutil.get_terminal_size((80, 24))
        c = exp if isinstance(exp, int) and exp > 0 else st.columns
        return c if c > 0 else None
    return None


def write_table(
    s, headers, rows, *, separator="  ", protect_columns=("ID",), wide=None
):
    """Render an aligned plain-text table with CJK width and TTY truncation."""
    _dw = display_width
    sh = [terminal_text(str(h)).translate(_TR) for h in headers]
    sr = [[terminal_text(str(c)).translate(_TR) for c in r] for r in rows]
    ws = [max([_dw(h), *(_dw(r[i]) for r in sr)]) for i, h in enumerate(sh)]
    prot = {c.upper() for c in protect_columns}
    pi = {i for i, h in enumerate(sh) if h.upper() in prot}
    tty = None if (_WIDE_TABLES.get() if wide is None else wide) else _tty_cols(s)
    if tty is not None:
        sep_w, n = _dw(separator) * max(0, len(ws) - 1), len(sh)
        m = [ws[i] if i in pi else min(ws[i], max(4, _dw(sh[i]))) for i in range(n)]
        while sum(ws) + sep_w > tty:
            wm = max(
                ((w - m[i], i) for i, w in enumerate(ws) if w > m[i]), default=None
            )
            if wm is None:
                break
            ws[wm[1]] -= 1
    hs = [h + " " * max(0, w - _dw(h)) for h, w in zip(sh, ws, strict=True)]
    s.write(separator.join(hs).rstrip() + "\n")
    sti = set()
    if use_ansi_color(s):
        sk = _STATUS_H
        sti = {
            i
            for i, h in enumerate(sh)
            if (k := h.strip().lower()) in sk or k.endswith(_SFX)
        }
    for row in sr:
        cells = []
        for i, (cell, w) in enumerate(zip(row, ws, strict=True)):
            shown = truncate_cell(cell, w) if tty is not None and i not in pi else cell
            st = style_status_token(s, shown) if i in sti and shown == cell else shown
            cells.append(f"{st}{' ' * max(0, w - _dw(shown))}")
        s.write(separator.join(cells).rstrip() + "\n")


def write_server_plan_review(s, plan, *, interactive: bool = False) -> None:
    """Render reviewed spec and server assessment for a deployment plan."""
    ev = as_dict(plan.get("evaluation"))
    fr = dict(as_dict(ev.get("freshness")))
    fr |= {k: "unknown" for k in _FS if fr.get(k) is None}
    n0, t1, t2, a0, a1, a2 = _PT
    write_line(s, n0)
    ten = as_dict(ev.get("context")).get("effective_tenant")
    write_key_values(s, "Plan", [(k, plan.get(k)) for k in _PKS], multiline=True)
    for title, key in (
        ("Submitted assessment", "request"),
        ("Server result", "result"),
    ):
        write_key_values(s, title, as_dict(ev.get(key)).items(), multiline=True)
    fr_rows = [*fr.items(), ("effective_tenant", ten)]
    write_key_values(s, "Freshness and scope", fr_rows, multiline=True)
    write_key_values(s, t1, [("changes", plan.get("default_changes"))], multiline=True)
    write_key_values(s, t2, as_dict(plan.get("reviewed_spec")).items(), multiline=True)
    print_issue_section(s, "Execution blockers", plan.get("blockers"))
    write_line(s, f"{a0 if interactive else a1} {a2}")


def write_resource_remediation(s, rem: dict) -> None:
    """Render manual resource-release choices from structured plan evidence."""
    if not rem:
        return
    h, n, b1, b2, empty, ffmt, rfmt = _RT
    write_heading(s, h)
    write_line(s, n)
    for lbl, key in ((b1, "available_vram_bytes"), (b2, "required_vram_floor_bytes")):
        if fmt := format_bytes(rem.get(key)):
            write_line(s, f"- {lbl}: {fmt}")
    cands = [d for it in as_list(rem.get("stop_candidates")) if (d := as_dict(it))]
    if not cands:
        write_line(s, empty)
    for c in cands:
        ident = c.get("model_name") or c.get("model_id")
        mid = stringify_scalar(c.get("model_id"))
        claim = format_bytes(c.get("observed_vram_claim_bytes")) or "unknown"
        write_line(s, ffmt.format(ident, mid, claim))
        write_line(s, f"  stop: {c.get('stop_command')}")
        write_line(s, f"  restore: {c.get('restore_command')}")
    if rc := rem.get("replan_command"):
        write_line(s, f"{rfmt}{rc}")


def format_bytes(v, *, include_bytes: bool = True) -> str | None:
    if isinstance(v, bool):
        return None
    if type(v) is not int or v < 0:
        return v if include_bytes and v not in (None, "") else None
    units, size = (_UB if include_bytes else _US), float(v)
    sfx = f" ({v} bytes)" if include_bytes else ""
    for u in units:
        if size < 1024 or u == units[-1]:
            return f"{v} {u}" if u in {"B", "bytes"} else f"{size:.1f} {u}{sfx}"
        size /= 1024
    return None


def download_percentage(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (str, int, float)):
        return None
    with suppress(ValueError, OverflowError):
        return num if isfinite(num := float(v)) and 0 <= num <= 100 else None
    return None
