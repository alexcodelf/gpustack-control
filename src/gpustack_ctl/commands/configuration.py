"""Configuration profile and fleet status commands."""

from __future__ import annotations

import os
import sys
from argparse import ArgumentParser, Namespace
from contextlib import suppress
from pathlib import Path
from typing import Any

from . import _helpers as _h

_TREE = "+ configure ;; Save GPUStack connection settings to a local profile. ;; handle_configure ;; req=0 || --url ;; ;; GPUStack service root URL to store; no connection is made. || @mx || --api-key ;; ;; Explicit key value; prefer --api-key-file or --api-key-stdin to avoid exposing secrets in argv. || --api-key-file ;; ;; Read a UTF-8 key from a private regular file (maximum 8192 bytes). || --api-key-stdin ;; act=bool ;; Read a single key from piped stdin, never from a TTY (maximum 8192 bytes). || @mx0 || --inference-api-key-file ;; def=SUP ;; Path to a private UTF-8 inference API key file to reuse for smoke, benchmark, and verification commands; pass an empty string to clear. || --clear-organization-id ;; act=bool ;; Remove any stored organization_id from the saved profile. || --no-default ;; act=bool ;; Save the profile without making it the default profile. || --check ;; act=bool ;; Verify local config and read-only GPUStack management connectivity after saving. || --check-tenant ;; act=bool ;; Verify connectivity and probe caller identity and organization scope (read-only) after saving. || @rt\n+ config ;; Inspect local profiles and select the default connection profile. ;; ;; req=N ;; sub=subcommand:1 || ++ get ;; Show the selected effective configuration without revealing secrets. ;; handle_config_get ;; req=0 || ++ check ;; Check local configuration and read-only GPUStack management connectivity. ;; handle_config_check ;; req=0 || --check-tenant ;; act=bool ;; Probe caller identity, organization memberships, and effective X-Organization-Id scope (read-only). || --probes ;; act=bool ;; Also probe unauthenticated /healthz, /readyz, and /version server endpoints. || @rt || ++ whoami ;; Show caller identity, visible organizations, and effective organization scope (read-only). ;; handle_config_whoami || @rt || ++ list ;; List configured profiles without revealing secrets. ;; handle_config_list ;; req=0 || ++ use ;; Select an existing local default profile; never change Server defaults. ;; handle_config_use ;; req=0 || target_profile ;; mv=PROFILE ;; Existing profile to use by default in later commands. || ++ clear-key ;; Remove one profile's locally saved key; never revoke it on Server. ;; handle_clear_key ;; req=0 || target_profile ;; mv=PROFILE || @dry || @yes || ++ delete ;; Remove one local profile from config.toml; never revoke keys on Server. ;; handle_config_delete ;; req=0 || target_profile ;; mv=PROFILE || @dry || @yes"
_STATUS_DESC = "Show a read-only overview of clusters, workers, GPUs, models, and routes. Reads inventory collections only; no write or inference request is sent."
_ENV_MSG = "Environment credentials still apply; remote keys and backups are unchanged."


def handle_config_check(a: Namespace, ctx: Any, **kw: Any) -> dict[str, Any]:
    return _h.imp("resources.config_check").run_config_check(a, ctx, **kw)


def handle_config_whoami(a: Namespace, ctx: Any) -> dict[str, Any]:
    return _h.imp("resources.config_check").run_config_whoami(a, ctx)


def register(sp: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    _h.reg_tree(sp, _TREE, globals(), parents=parents)


def register_status(sp: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    """Register the top-level status command."""
    st = sys.modules.get(f"{__package__}.status")
    fn = getattr(st, "handle", handle_status) if st else handle_status
    opts = "--cluster-id ;; t=pid ;; Filter clusters, workers, GPUs, and models by one positive cluster ID.\n@rt"
    h = "Show a read-only overview of clusters, workers, GPUs, models, and routes."
    kw = {"handler": fn, "requires_settings": True, "description": _STATUS_DESC}
    _h.add_sub(sp, "status", h, parents=parents, opts=opts, **kw)


def handle_status(a: Namespace, ctx: Any) -> dict[str, Any]:
    """Collect and return the read-only fleet status summary."""
    kw = {"cluster_id": getattr(a, "cluster_id", None), **_h.org_kw(ctx)}
    fs = _h.imp("resources.fleet_status").collect_fleet_status
    data, warnings = fs(_h.client_of(ctx), **kw)
    return _h.ok(_format_status_summary(data), data, warnings or None)


def _format_status_summary(data: dict[str, Any]) -> str:
    cid, g = data.get("filters", {}).get("cluster_id"), data.get
    pfx = f"Cluster {cid} status" if cid is not None else "Fleet status"
    if data.get("healthy"):
        ns = {"clusters": "clusters", "workers": "workers", "models": "models ready"}
        ps = []
        for k, n in ns.items():
            ps.append(f"{g(k, {}).get('ready', 0)}/{g(k, {}).get('count', 0)} {n}")
        return f"{pfx}: healthy ({', '.join(ps)})."
    if deg := data.get("degraded_sections") or []:
        return f"{pfx}: degraded ({len(deg)} section(s) unavailable)."
    return f"{pfx}: attention needed ({len(data.get('attention') or [])} issue(s))."


def _ewarn(msg: str) -> list[dict[str, Any]]:
    return [{"code": "environment_overrides_preserved", "message": msg, "details": {}}]


def _prof_mut(a: Namespace, op: str, *, clear: bool) -> dict[str, Any]:
    if a.profile is not None and a.profile != a.target_profile:
        m = f"Remove the conflicting --profile; {op} selects PROFILE explicitly."
        _h.fail("A", m)
    cfg, tgt = _h.imp("core.config"), a.target_profile
    pub, dry = _h.scr(tgt), getattr(a, "dry_run", False)
    if dry:
        doc = cfg.load_config()
        _, sel = cfg.select_config_profile(doc, profile=tgt)
        det: dict[str, Any] = {"config_file": str(doc.path), "profile": tgt}
        det["remote_revocation"] = "not_requested"
        if clear:
            has_k = sel is not None and sel.api_key is not None
            det |= {"changed": has_k, "api_key_set": False}
        else:
            rem, dflt = sorted(k for k in doc.profiles if k != tgt), doc.default_profile
            if dflt == tgt:
                fb = rem[0] if len(rem) == 1 else None
                dflt = "default" if "default" in rem else fb
            det |= {"deleted": True, "default_profile": dflt, "remaining_profiles": rem}
        pl = {"profile": tgt, ("clear_api_key" if clear else "delete"): True}
        what = "clearing locally saved key on" if clear else "deleting local"
        m = _h.dry_msg(f"{what} profile {pub}")
        return _h.dry_ok(m, f"config {op}", "LOCAL_WRITE", str(doc.path), pl, det)
    if clear:
        doc, chg = cfg.clear_config_key(tgt)
        m = f"Profile {pub} has no saved key."
        if chg:
            m = f"Cleared locally saved key for profile {pub}."
        ex: dict[str, Any] = {"changed": chg, "api_key_set": False}
    else:
        doc = cfg.delete_config_profile(tgt)
        m = f"Deleted local profile {pub}."
        ex = {"deleted": True, "default_profile": doc.default_profile}
        ex["remaining_profiles"] = sorted(doc.profiles)
    d = {"config_file": str(doc.path), "profile": tgt, **ex}
    d |= {"remote_write": False, "remote_revocation": "not_requested"}
    return _h.ok(m, d, _ewarn(_ENV_MSG))


def handle_config_delete(a: Namespace, _ctx: Any) -> dict[str, Any]:
    return _prof_mut(a, "delete", clear=False)


def handle_clear_key(a: Namespace, _ctx: Any) -> dict[str, Any]:
    return _prof_mut(a, "clear-key", clear=True)


def handle_config_use(a: Namespace, _ctx: Any) -> dict[str, Any]:
    if a.profile is not None and a.profile != a.target_profile:
        m = "config use takes its target from PROFILE; remove the conflicting --profile."
        _h.fail("A", m)
    doc = _h.imp("core.config").use_config_profile(a.target_profile)
    dp = doc.default_profile
    d = {"config_file": str(doc.path), "default_profile": dp, "profile": dp}
    d["profile_values"] = _public_profile_values(doc.profiles[dp])
    d["remote_write"] = False
    m = "Environment variables still override profile values; inspect config get before remote operations."
    return _h.ok(f"Selected local default profile {_h.scr(dp)}.", d, _ewarn(m))


def _same_server_base(
    cfg: Any, url_a: str | None, url_b: str | None, *, allow_empty_target: bool = False
) -> bool:
    if allow_empty_target and not url_a:
        return True
    if not url_a or not url_b:
        return False
    with suppress(ValueError):
        return cfg.derive_public_server_base(url_a) == cfg.derive_public_server_base(
            url_b
        )
    return False


def _validate_distinct_inf_key_path(raw_inf: Any, mgmt_key_file: Any) -> str | None:
    if not isinstance(raw_inf, str) or any(c in raw_inf for c in "\n\r\x00"):
        _h.fail("V", "--inference-api-key-file must be a single-line file path.")
    st_inf = raw_inf.strip()
    if len(st_inf) > 4096:
        _h.fail("V", "--inference-api-key-file exceeds maximum path length.")
    if not st_inf:
        return None
    inf_p = Path(os.path.abspath(Path(st_inf).expanduser()))
    if mgmt_key_file:
        mgmt_p = Path(mgmt_key_file).expanduser()
        same_target = mgmt_p.resolve() == inf_p.resolve()
        if not same_target:
            with suppress(OSError):
                same_target = os.path.samefile(mgmt_p, inf_p)
        if same_target:
            _h.fail(
                "V",
                "--inference-api-key-file must be distinct from management --api-key-file.",
                "credential_role_conflict",
            )
    return str(inf_p)


def handle_configure(a: Namespace, ctx: Any) -> dict[str, Any]:
    cfg, err = _h.imp("core.config"), _h.imp("core.errors")
    rc = _h.imp("core.file_input").read_credential
    tty = sys.stdin.isatty() and not getattr(a, "no_input", False)
    key = rc(value=a.api_key, path=a.api_key_file, use_stdin=a.api_key_stdin)
    url = a.url.strip() if a.url else None
    has_inf = hasattr(a, "inference_api_key_file")
    clear_org = bool(getattr(a, "clear_organization_id", False))
    org_arg = _organization_id_arg(a)
    if clear_org and org_arg is not None:
        _h.fail(
            "A",
            "Cannot pass --clear-organization-id together with --organization-id.",
            "organization_id_conflict",
        )
    inf_file = (
        _validate_distinct_inf_key_path(a.inference_api_key_file, a.api_key_file)
        if has_inf
        else None
    )
    req_p, has_partial = _profile_arg(a), has_inf or clear_org
    doc_cur = None
    if has_partial:
        doc_cur = cfg.load_config()
    else:
        with suppress(err.ConfigError):
            doc_cur = cfg.load_config()
    existing = None
    if doc_cur is not None:
        hint_p = (
            req_p
            or doc_cur.default_profile
            or ("default" if "default" in doc_cur.profiles else None)
        )
        if hint_p:
            existing = doc_cur.profiles.get(hint_p)
    inherited_hint = False
    if existing is not None and has_partial:
        same_srv = _same_server_base(cfg, url, existing.url, allow_empty_target=True)
        if not url and existing.url:
            url = existing.url
            inherited_hint = True
        if same_srv:
            if not key and existing.api_key:
                key = existing.api_key
                inherited_hint = True
        elif existing.api_key and not key and not tty:
            _h.fail(
                "V",
                "Cannot reuse saved management API key for a different GPUStack Server URL; provide --api-key-file or --api-key-stdin.",
                "credential_server_mismatch",
            )
    missing = [o for o, v in (("--url", url), ("--api-key", key)) if not v]
    if missing and not tty:
        m = "configure requires explicit connection inputs with --no-input or outside a TTY; use --api-key-file or --api-key-stdin for the key."
        _h.fail("A", m, details={"missing": missing})
    prompting, dflt_p = tty and bool(missing), "default"
    if (
        existing is not None
        and inherited_hint
        and req_p is None
        and not prompting
        and hint_p is not None
    ):
        dflt_p = hint_p
    if prompting:
        dflt_p = _prompt("Save as profile [default]: ", "default")
    prof, org = req_p or dflt_p, org_arg
    if doc_cur is not None and prof != (
        req_p or (doc_cur.default_profile if doc_cur else None)
    ):
        existing = doc_cur.profiles.get(prof)
    if prompting and org is None and not clear_org:
        org = _prompt("Organization ID (optional): ", required=False)
    ak = key or rc(value=_prompt("API Key: ", secret=True))
    gu = url or _prompt("GPUStack URL: ")
    same_final_srv = existing is not None and _same_server_base(cfg, gu, existing.url)
    if (
        not prompting
        and org is None
        and not clear_org
        and existing is not None
        and existing.organization_id is not None
        and same_final_srv
    ):
        org = existing.organization_id
    if (
        not has_inf
        and existing is not None
        and existing.inference_api_key_file
        and same_final_srv
    ):
        inf_file = existing.inference_api_key_file
        if a.api_key_file:
            _validate_distinct_inf_key_path(inf_file, a.api_key_file)
    skw = {
        "gpustack_url": gu,
        "gpustack_api_key": ak,
        "gpustack_organization_id": org,
        "gpustack_inference_api_key_file": inf_file,
    }
    st, mk_dflt = cfg.Settings(**skw), not bool(getattr(a, "no_default", False))
    doc = cfg.save_config_profile(profile=prof, settings=st, make_default=mk_dflt)
    dp = doc.default_profile
    saved = {"config_file": str(doc.path), "profile": prof, "default_profile": dp}
    saved["values"] = _public_profile_values(doc.profiles[prof])
    pub, ct = _h.scr(prof), bool(getattr(a, "check_tenant", False))
    if not getattr(a, "check", False) and not ct:
        return _h.ok(f"Saved gpustackctl profile {pub}.", saved)
    rt = getattr(a, "read_timeout", None)
    cns = Namespace(profile=prof, organization_id=org, check_tenant=ct, read_timeout=rt)
    rd = _h.imp("core.read_deadline")
    try:
        try:
            chk = (
                handle_config_check(cns, ctx, check_tenant=ct)
                if rt is None or rd.is_deadline_active()
                else rd.bounded_read(
                    rt, lambda: handle_config_check(cns, ctx, check_tenant=ct)
                )
            )
        except rd.ReadDeadlineExpired:
            m = "The command read deadline expired; no complete result is available."
            d = {"read_timeout": rt, "complete": False}
            raise err.APIError(m, code="read_timeout", details=d) from None
    except err.CLIError as exc:
        ed = exc.data if isinstance(exc.data, dict) else {}
        exc.data = {**ed, "saved_profile": saved}
        raise
    d, w = {**saved, "check": chk["data"]}, chk.get("warnings", [])
    return _h.ok(f"Saved and verified gpustackctl profile {pub}.", d, w)


def handle_config_get(a: Namespace, _ctx: Any) -> dict[str, Any]:
    import os
    from dataclasses import replace

    cfg, err = _h.imp("core.config"), _h.imp("core.errors")
    req_p, warnings, doc = _profile_arg(a), [], None
    if cfg.is_pure_env_override(profile=req_p):
        st = cfg.load_settings(profile=None)
        try:
            doc = cfg.load_config()
        except err.ConfigError as exc:
            cp = cfg.default_config_path()
            cf, cex = str(exc.details.get("path") or cp), os.path.lexists(cp)
            dflt, sel = None, None
            rsn = str(exc.details.get("reason") or "config_file_warning")
            wd = dict(exc.details)
            if rsn == "config_credentials_not_private":
                wd.setdefault("suggested_commands", [f"chmod 600 {cf}"])
            warnings.append({"code": rsn, "message": exc.message, "details": wd})
    else:
        doc = cfg.load_config()
        st = cfg.load_settings(profile=req_p, document=doc)
    if doc is not None:
        cf, cex, dflt = str(doc.path), doc.exists, doc.default_profile
        sel = doc.profiles.get(st.profile) if st.profile else None
    if (org := _organization_id_arg(a)) is not None:
        srcs = {**st.sources, "organization_id": "argument:--organization-id"}
        st = replace(st, gpustack_organization_id=org, sources=srcs)
    u = _h.imp("core.value_utils").public_config_url(st.gpustack_url)
    vals = {
        "url": u,
        "api_key_set": st.gpustack_api_key is not None,
        "organization_id": st.gpustack_organization_id,
        "inference_api_key_file": st.gpustack_inference_api_key_file,
    }
    pv, src = _public_profile_values(sel), st.sources
    d = {"config_file": cf, "config_exists": cex, "profile": st.profile}
    d |= {"default_profile": dflt, "values": vals, "profile_values": pv, "sources": src}
    return _h.ok("Loaded gpustackctl configuration.", d, warnings)


def handle_config_list(_args: Namespace, _ctx: Any) -> dict[str, Any]:
    doc, warn = _h.imp("core.config").load_config_for_listing()
    profs = []
    for n, p in sorted(doc.profiles.items()):
        item = {"name": n, "default": n == doc.default_profile}
        profs.append(item | _public_profile_values(p))
    d = {"config_file": str(doc.path), "config_exists": doc.exists}
    d["default_profile"], d["profiles"] = doc.default_profile, profs
    ws = [warn] if warn is not None else []
    return _h.ok(f"Found {len(profs)} gpustackctl profile(s).", d, ws)


def _profile_arg(args: Namespace) -> str | None:
    p = getattr(args, "profile", None)
    return p.strip() if isinstance(p, str) and p.strip() else None


def _organization_id_arg(args: Namespace) -> str | None:
    o = getattr(args, "organization_id", None)
    return None if o is None else str(o)


def _prompt(prompt: str, default: str | None = None, **kw: bool) -> str | None:
    import getpass

    req, sec = kw.get("required", True), kw.get("secret", False)
    try:
        if sec:
            val = getpass.getpass(prompt, stream=sys.stderr)
        else:
            print(prompt, end="", file=sys.stderr, flush=True)
            val = input()
    except EOFError as exc:
        m = "configure requires non-interactive flags when stdin is unavailable."
        _h.fail("V", m, details={"prompt": prompt.strip()}, exc=exc)
    text = val.strip() or default
    if req and not text:
        m = "configure received an empty required value."
        _h.fail("V", m, details={"prompt": prompt.strip()})
    return text


def _public_profile_values(profile: Any) -> dict[str, Any]:
    if profile is None:
        return {
            "url": None,
            "api_key_set": False,
            "organization_id": None,
            "inference_api_key_file": None,
        }
    u = _h.imp("core.value_utils").public_config_url(profile.url)
    ak, oid = profile.api_key is not None, profile.organization_id
    return {
        "url": u,
        "api_key_set": ak,
        "organization_id": oid,
        "inference_api_key_file": profile.inference_api_key_file,
    }
