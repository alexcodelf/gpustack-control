"""Tests for core errors, exit codes, config, context, cli_schema, deadlines, and value utils."""

from __future__ import annotations

import argparse
import json
import os
import signal
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gpustack_ctl.core import (
    api_surface,
    cli_schema,
    config,
    context,
    control_input,
    errors,
    exit_codes,
    read_deadline,
    value_utils,
)
from tests.unit.fakes import make_settings

_BAD = pytest.raises


class _Color(Enum):
    RED = " red "


@dataclass
class _DC:
    a: int
    b: _Color = _Color.RED


def test_errors_and_exit_codes() -> None:
    ec = exit_codes.ExitCode
    rows = [
        (errors.ConfigError, "config_error", ec.CONFIG_ERROR),
        (errors.ValidationError, "validation_error", ec.ARGUMENT_ERROR),
        (errors.ArgumentError, "argument_error", ec.ARGUMENT_ERROR),
        (errors.PlanExpiredError, "plan_expired", ec.PLAN_INVALID),
        (errors.PlanInvalidError, "plan_invalid", ec.PLAN_INVALID),
        (
            errors.UserActionRequiredError,
            "user_action_required",
            ec.USER_ACTION_REQUIRED,
        ),
        (errors.WaitTimeoutError, "wait_timeout", ec.USER_ACTION_REQUIRED),
        (errors.DependencyError, "dependency_error", ec.UNKNOWN_ERROR),
    ]
    for cls, code, exp in rows:
        exc = cls("m")
        assert (exc.code, exc.exit_code) == (code, exp)
    ap = errors.APIError("ap", code="remote_not_found")
    assert (ap.code, ap.exit_code) == ("remote_not_found", ec.API_ERROR)
    base = errors.CLIError(
        code="x", message="m", data={"k": 1}, warnings=[{"code": "w"}]
    )
    assert base.data == {"k": 1} and base.warnings == [{"code": "w"}]


def test_api_surface_and_cli_schema() -> None:
    surf = api_surface.public_api_surface()
    assert surf["management_prefix"] == "/v2" and surf["inference_prefix"] == "/v1"
    with patch.dict(api_surface.CLI_WRITE_RESTRICTIONS, {"deploy apply": "held"}):
        s_f = api_surface.public_api_surface()
        filt = api_surface.filter_public_api_surface(
            s_f, {"models list", "deploy apply"}
        )
    cmds = {e["command"] for e in filt["entries"]}
    assert "deploy apply" in filt["execution_restrictions"]
    assert "models list/status/wait/logs" in cmds and "clusters list/get" not in cmds
    assert api_surface._expand_surface_entry_commands("") == ("",)

    p = argparse.ArgumentParser()
    p.add_argument("--output", choices=["json", "pretty"], default="json", help="fmt")
    p.add_argument("--wide", action="store_true")
    p.add_argument("--verbose", "-v", action="count", default=0)
    p.add_argument("--item", action="append", type=control_input.positive_int)
    p.add_argument("--tags", nargs=2, default=["a", "b"])
    p.add_argument("--extra", nargs="+", type=float)
    p.add_argument("--bad", default=object())
    read_deadline.register_read_timeout(p)
    mx = p.add_mutually_exclusive_group(required=True)
    mx.add_argument("--id", type=control_input.positive_id)
    mx.add_argument("--name")
    sub = p.add_subparsers().add_parser("sub", description="Sub desc\nmore")
    sub.set_defaults(
        handler=lambda *_: None, confirmation="yes", requires_settings=lambda *_: True
    )

    full = cli_schema.extract_parser_schema(p, exclude_dests=frozenset({"bad"}))
    cmp_s = cli_schema.extract_parser_schema(p, compact=True, include_schema_url=False)
    props = full["arguments_schema"]["properties"]
    assert full["arguments_schema"]["$schema"] == cli_schema.SCHEMA_DRAFT_URL
    assert (
        props["read_timeout"]["exclusiveMinimum"] == 0
        and props["tags"]["minItems"] == 2
    )
    assert (
        props["extra"]["minItems"] == 1
        and full["mutually_exclusive_groups"][0]["required"]
    )
    assert "flags" in cmp_s and "$schema" not in cmp_s["arguments_schema"]
    se = {"effect": "write", "confirmation": "yes", "requires_settings": "conditional"}
    assert cli_schema.classify_side_effect("sub", sub) == se
    assert cli_schema.suggest_commands("modls", ["models", "clusters"])
    ip_f = lambda _: [(sub, ("sub",))]  # noqa: E731
    ents, gopts, all_c = cli_schema.build_local_command_entries(
        p,
        iter_parsers_fn=ip_f,
        include_schema=True,
        command_filter="sub",
        full_schema=False,
    )
    assert ents and gopts is not None and all_c == ["sub"]
    assert cli_schema.build_local_command_entries(
        p, iter_parsers_fn=ip_f, command_filter="none"
    ) == ([], None, ["sub"])

    _g, _hv, _in = (
        value_utils.get_field,
        value_utils.header_value,
        value_utils.int_or_none,
    )
    _sn, _sl, _po = (
        value_utils.string_or_none,
        value_utils.string_list_or_empty,
        value_utils.normalize_positive_org_id,
    )
    _pu, _dm, _di = (
        value_utils.public_config_url,
        value_utils.derive_management_api_base,
        value_utils.derive_inference_api_base,
    )
    rows = [
        (_g, {"a": 1}, {"key": "a"}, 1),
        (_g, SimpleNamespace(a=2), {"key": "a"}, 2),
        (_g, None, {"key": "a", "default": 9}, 9),
        (_hv, {"Content-Type": "json"}, {"name": "content-type"}, "json"),
        (_hv, None, {"name": "x"}, None),
        (_in, True, {"coerce": True}, None),
        (_in, 5.0, {"coerce": True}, 5),
        (_in, " -7 ", {"coerce": True}, -7),
        (_in, "5", {"coerce": False}, None),
        (_sn, _Color.RED, {"allow_enum": True}, "red"),
        (_sn, _Color.RED, {"allow_enum": False}, None),
        (_sn, 42, {"coerce": True}, "42"),
        (_sl, ["a", "", 1], {}, ["a"]),
        (_sl, "x", {}, ["x"]),
        (_po, "007", {}, 7),
        (_po, "0", {}, None),
        (_pu, "https://u:p@h:8443/v2?q=1#f", {}, "https://h:8443/v2"),
        (_pu, "bad", {}, "[invalid URL]"),
        (_dm, "https://u:p@h/v2/", {}, "https://h/v2"),
        (_di, "https://h/v1", {}, "https://h/v1"),
    ]
    for fn, arg, kw, expected in rows:
        assert fn(arg, **kw) == expected


def test_value_utils_json_and_summaries() -> None:
    obj = SimpleNamespace(
        model_dump=lambda mode="json": {"dt": datetime(2026, 1, 1, tzinfo=UTC)}
    )
    j = value_utils.jsonable({"dc": _DC(1), "s": {2, 1}, "o": obj, "x": object()})
    assert j["dc"] == {"a": 1, "b": " red "} and j["s"] == [1, 2]
    assert value_utils.strict_json_loads('{"a": 1.5}') == {"a": 1.5}
    for bad in ('{"a":1,"a":2}', '{"a": NaN}', '{"a": 1e500}'):
        with _BAD(ValueError):
            value_utils.strict_json_loads(bad)
    for u in ("ftp://h", "https://u:p@h", "https://h?q=1", "https://h:0"):
        with _BAD(ValueError):
            value_utils.validate_server_url(u)
    w = value_utils.pinned_key_organization_mismatch_warning(
        [{"owner_principal_id": "2"}], requested_organization_id="1"
    )
    assert w is not None and w["code"] == "organization_header_ignored_by_pinned_key"
    assert (
        value_utils.pinned_key_organization_mismatch_warning(
            [], requested_organization_id=None
        )
        is None
    )

    s_kw = json.loads(
        '{"changed_fields":["a","b","c"],"public_before":{"a":["x"],"b":"[REDACTED]","c":1},"public_after":{"a":["y"],"b":"[REDACTED]","c":1}}'
    )
    summ = value_utils.summarize_update_changes(
        {"a": ["x"], "b": "s1", "c": 1}, {"a": ["y"], "b": "s2", "c": 1}, **s_kw
    )
    assert (
        summ["changed_count"],
        summ["added_entry_count"],
        summ["removed_entry_count"],
    ) == (2, 1, 1)
    assert "removed 1 collection entry" in value_utils.describe_update_changes(summ)

    env_summ = value_utils.summarize_update_changes(
        {"env": {"KEEP": "1", "SECRET": "s1", "OLD": "v1"}},
        {"env": {"KEEP": "1", "SECRET": "s2", "NEW": "v2"}},
        changed_fields=["env"],
        public_before={"env": {"KEEP": "1", "OLD": "v1"}},
        public_after={"env": {"KEEP": "1", "NEW": "v2"}},
    )
    ee = env_summ["fields"][0]
    assert ee["values_projected"] is True
    assert ee["added_keys"] == ["NEW"]
    assert ee["removed_keys"] == ["OLD"]
    assert ee["changed_keys"] == ["SECRET"]
    assert env_summ["added_entry_count"] == 1
    assert env_summ["removed_entry_count"] == 1
    assert "removed 1 collection entry" in value_utils.describe_update_changes(env_summ)
    assert "s1" not in str(env_summ) and "s2" not in str(env_summ)


def test_config_profiles_persistence_and_security(tmp_path) -> None:
    cfg_path, st_dir = tmp_path / "cfg" / "config.toml", tmp_path / "state"
    env = {
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "GPUSTACKCTL_STATE_DIR": str(st_dir),
    }
    assert (
        config.default_config_path(env)
        == tmp_path / "xdg" / "gpustackctl" / "config.toml"
    )
    assert (
        config.default_state_dir({"HOME": str(tmp_path)}) == tmp_path / ".gpustackctl"
    )
    resolved = config.resolve_state_path(
        None,
        category="plans",
        stem="plan",
        env=env,
        now=datetime(2026, 1, 2, tzinfo=UTC),
    )
    assert resolved.startswith(str(st_dir / "plans"))
    assert os.stat(st_dir / "plans").st_mode & 0o777 == 0o700

    assert not config.load_config(path=cfg_path).exists
    s_p = make_settings(url="https://a.example", api_key='k1\t"\\', org_id="12")
    config.save_config_profile(profile="prod", settings=s_p, path=cfg_path)
    s_d = make_settings(url="https://b.example", api_key="k2")
    config.save_config_profile(
        profile="dev", settings=s_d, make_default=False, path=cfg_path
    )
    doc = config.load_config(path=cfg_path)
    assert doc.default_profile == "prod" and set(doc.profiles) == {"prod", "dev"}
    assert config.use_config_profile("dev", path=cfg_path).default_profile == "dev"
    assert config.use_config_profile("dev", path=cfg_path).default_profile == "dev"
    assert (
        config.load_settings(env={}, config_path=cfg_path).gpustack_url
        == "https://b.example"
    )
    env_p = {"GPUSTACK_URL": "https://c.example", "GPUSTACK_API_KEY": "k3"}
    st_u = config.load_settings(env=env_p, config_path=tmp_path / "none.toml")
    assert st_u.sources["profile"] == "unset"
    with _BAD(errors.ConfigError):
        config.load_settings(
            env={"GPUSTACK_URL": "https://other.example"}, config_path=cfg_path
        )
    _, cleared = config.clear_config_key("dev", path=cfg_path)
    assert cleared and not config.clear_config_key("dev", path=cfg_path)[1]
    assert "dev" not in config.delete_config_profile("dev", path=cfg_path).profiles

    for bad_toml in (
        "not = [toml",
        "profiles = 1",
        "[profiles]\na = 1",
        "default_profile = 'missing'\n[profiles.a]\nurl = 'https://a'\n",
        "[profiles.a]\nurl = 123\n",
    ):
        bad_cfg = tmp_path / "bad.toml"
        bad_cfg.write_text(bad_toml, encoding="utf-8")
        bad_cfg.chmod(0o600)
        with _BAD(errors.ConfigError):
            config.load_config(path=bad_cfg)
    ps = {"a": config.ConfigProfile(), "b": config.ConfigProfile()}
    multi = config.ConfigDocument(cfg_path, True, None, ps)
    for args_sel in ({"profile": "missing"}, {}):
        with _BAD(errors.ConfigError):
            config.select_config_profile(multi, **args_sel)
    empty_doc = config.ConfigDocument(cfg_path, True, None, {})
    assert config.select_config_profile(empty_doc) == (None, None)
    cfg_int = tmp_path / "int_org.toml"
    cfg_int.write_text(
        "[profiles.p]\nurl = 'https://a'\napi_key = 'k'\norganization_id = 9\n",
        encoding="utf-8",
    )
    cfg_int.chmod(0o600)
    assert config.load_config(path=cfg_int).profiles["p"].organization_id == "9"

    bad_state_file = tmp_path / "file_not_dir"
    bad_state_file.write_text("x", encoding="utf-8")
    with _BAD(errors.ConfigError):
        config.state_category_dir(
            "plans", env={"GPUSTACKCTL_STATE_DIR": str(bad_state_file)}
        )

    cfg_path.chmod(0o644)
    with _BAD(errors.ConfigError):
        config.load_config(path=cfg_path)
    lc_f = config.load_config_for_listing(path=cfg_path)
    assert lc_f[1]["code"] == "config_credentials_not_private"
    cfg_path.chmod(0o600)

    bad_dir = tmp_path / "open_dir"
    bad_dir.mkdir(mode=0o777)
    bad_dir.chmod(0o777)
    with _BAD(errors.ConfigError):
        config.require_safe_config_parent(bad_dir)
    sym = tmp_path / "sym.toml"
    sym.symlink_to(cfg_path)
    with _BAD(errors.ConfigError):
        config.load_config(path=sym)
    for url_b, org_b in (("", None), ("bad", None), ("https://h", "abc")):
        with _BAD(errors.ConfigError):
            config.validate_settings(make_settings(url=url_b, org_id=org_b))
    for bad_p in ("", "bad name!"):
        with _BAD(errors.ConfigError):
            config._profile_name(bad_p)


def test_context_and_control_input() -> None:
    st = make_settings(org_id="5", profile="ops")
    ident = context.environment_identity(st)
    assert (
        ident["server_url"] == "https://gpu.example" and ident["organization_id"] == "5"
    )
    assert context.environment_identity(None) == {}

    closed: list[str] = []
    ns_c = SimpleNamespace(output="pretty", debug=True)
    with (
        patch("gpustack_ctl.core.context.load_required_settings", return_value=st),
        context.create_context(
            ns_c, command="test", version="0.1", require_settings=True
        ) as ctx,
    ):
        assert ctx.settings is st
        ctx.track_client(SimpleNamespace(close=lambda: closed.append("c1")))
        ctx.track_client(
            SimpleNamespace(close=lambda: (_ for _ in ()).throw(RuntimeError("x")))
        )
        assert ctx.pretty and ctx.debug
    assert closed == ["c1"]

    pfx = context.follow_up_prefix(
        SimpleNamespace(no_input=True, profile="ops", organization_id=None), st
    )
    assert pfx == (
        "gpustackctl",
        "--no-input",
        "--profile",
        "ops",
        "--organization-id",
        "5",
    )
    det_e = {"suggested_commands": ["GPUSTACK_URL=https://g gpustackctl models list"]}
    dat_e = {
        "next_actions": [{"commands": ["gpustackctl deploy plan --profile other"]}]
    }
    with _BAD(errors.CLIError) as caught, context.scoped_follow_up_errors(pfx):
        raise errors.CLIError(code="e", message="m", details=det_e, data=dat_e)
    assert (
        "--no-input --profile ops --organization-id 5"
        in caught.value.details["suggested_commands"][0]
    )
    assert "--profile other" in caught.value.data["next_actions"][0]["commands"][0]

    p = argparse.ArgumentParser()
    control_input.register_resource_selector(p)
    control_input.register_output_path_flag(
        p, primary="--save-to", aliases=("--out",), dest="save_to", help="h"
    )
    control_input.register_dry_run_option(p)
    control_input.register_write_confirmation(p)
    ns = p.parse_args(["42", "--out", "/tmp/p", "--dry-run", "--yes"])
    assert (ns.id, ns.save_to, ns.dry_run, ns.yes) == (42, "/tmp/p", True, True)
    assert p.parse_args(["my-model"]).resource_selector == "my-model"
    with _BAD(SystemExit):
        p.parse_args(["0"])

    p2 = argparse.ArgumentParser()
    control_input.register_resource_id(p2)
    control_input.register_route_argument(p2)
    control_input.register_apply_evidence(p2)
    ns2 = p2.parse_args(
        ["7", "demo", "--plan-file", "p.json", "--apply-result-file", "r.json"]
    )
    assert (ns2.id, ns2.route) == (7, "demo")
    control_input.validate_apply_evidence("p.json", "r.json", None)
    for ae in (("p.json", None, "linked.json"), ("p.json", None, None)):
        with _BAD(errors.ArgumentError):
            control_input.validate_apply_evidence(*ae)

    pv = control_input.build_dry_run_preview(
        operation="op", method="put", path="/v2/x", payload={"api_key": "secret"}
    )
    assert pv["planned_request"]["payload"] == {}
    with _BAD(errors.UserActionRequiredError):
        control_input.confirm_change(
            yes=False, url="https://gpu.example", operation="op", changes={"token": "x"}
        )
    with _BAD(errors.ValidationError):
        control_input.parse_json_argument('{"a": NaN}', option="--patch-json")
    assert (
        control_input.validate_sort_by("-name,id", allowed_fields=("name", "id"))
        == "-name,id"
    )
    for bad_sb in ("", "a,,b", "bad field", "other"):
        with _BAD(errors.ValidationError):
            control_input.validate_sort_by(bad_sb, allowed_fields=("name", "id"))
    control_input.validate_log_tail(-1)
    for bad_t in (0, -2, True):
        with _BAD(errors.ValidationError):
            control_input.validate_log_tail(bad_t)


def test_read_deadline_runtime_and_expiry() -> None:
    p = argparse.ArgumentParser()
    read_deadline.register_read_timeout(p)
    assert p.parse_args(["--read-timeout", "2.5"]).read_timeout == 2.5
    with _BAD(SystemExit):
        p.parse_args(["--read-timeout", "0"])

    err_list: list[errors.DependencyError] = []

    def _bg() -> None:
        with _BAD(errors.DependencyError) as exc:
            read_deadline.validate_read_deadline_runtime()
        err_list.append(exc.value)

    t = threading.Thread(target=_bg)
    t.start()
    t.join()
    assert (
        err_list[0].details["reason"] == "read_deadline_unavailable"
        and read_deadline.bounded_read(1.0, lambda: "ok") == "ok"
    )
    with _BAD(read_deadline.ReadDeadlineExpired), read_deadline.read_timeout(0.02):
        signal.pause()
    with _BAD(read_deadline.ReadDeadlineExpired):
        read_deadline.bounded_read(-1.0, lambda: 1)
    with patch("os.name", "nt"):
        assert read_deadline.bounded_read(1.0, lambda: 7) == 7
        with _BAD(read_deadline.ReadDeadlineExpired):
            read_deadline.bounded_read(0.0, lambda: 7)


def test_inference_api_key_file_config_and_cross_server_isolation(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.toml"
    inf_key = tmp_path / "inf.key"
    inf_key.write_text("inf-secret-val\n", encoding="utf-8")
    inf_key.chmod(0o600)

    s_prod = make_settings(
        url="https://a.example",
        api_key="mgmt-a",
        org_id="42",
        gpustack_inference_api_key_file=str(inf_key),
    )
    config.save_config_profile(profile="prod", settings=s_prod, path=cfg_path)
    loaded = config.load_settings(env={}, config_path=cfg_path)
    assert loaded.gpustack_inference_api_key_file == str(inf_key)
    assert loaded.sources["inference_api_key_file"] == "profile:prod"
    assert loaded.gpustack_organization_id == "42"
    assert loaded.sources["organization_id"] == "profile:prod"

    env_file = str(tmp_path / "override.key")
    st_env = config.load_settings(
        env={"GPUSTACK_INFERENCE_API_KEY_FILE": env_file}, config_path=cfg_path
    )
    assert st_env.gpustack_inference_api_key_file == env_file
    assert (
        st_env.sources["inference_api_key_file"]
        == "environment:GPUSTACK_INFERENCE_API_KEY_FILE"
    )

    # Cross-server URL override must NOT inherit inference_api_key_file or organization_id
    st_other = config.load_settings(
        env={"GPUSTACK_URL": "https://other.example", "GPUSTACK_API_KEY": "mgmt-b"},
        config_path=cfg_path,
    )
    assert st_other.gpustack_inference_api_key_file is None
    assert st_other.sources["inference_api_key_file"] == "unset"
    assert st_other.gpustack_organization_id is None
    assert st_other.sources["organization_id"] == "unset"

    st_other_org = config.load_settings(
        env={
            "GPUSTACK_URL": "https://other.example",
            "GPUSTACK_API_KEY": "mgmt-b",
            "GPUSTACK_ORGANIZATION_ID": "99",
        },
        config_path=cfg_path,
    )
    assert st_other_org.gpustack_organization_id == "99"
    assert (
        st_other_org.sources["organization_id"]
        == "environment:GPUSTACK_ORGANIZATION_ID"
    )

    for bad_inf in ("", "   ", "bad\npath"):
        with _BAD(errors.ConfigError):
            config.validate_settings(
                make_settings(
                    url="https://a.example",
                    api_key="k",
                    gpustack_inference_api_key_file=bad_inf,
                )
            )


def test_load_settings_malformed_url_and_cli_schema_hints(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    config.save_config_profile(
        profile="dev",
        settings=make_settings(url="https://a.example", api_key="mgmt-a", org_id="12"),
        path=cfg_path,
    )
    with _BAD(errors.ConfigError) as exc_mm:
        config.load_settings(env={"GPUSTACK_URL": "http://[::1"}, config_path=cfg_path)
    assert exc_mm.value.details["reason"] == "credential_server_mismatch"

    st_bad = config.load_settings(
        env={"GPUSTACK_URL": "http://[::1", "GPUSTACK_API_KEY": "k2"},
        config_path=cfg_path,
    )
    assert st_bad.gpustack_url == "http://[::1"
    assert st_bad.gpustack_organization_id is None
    with _BAD(errors.ConfigError) as exc_inv:
        config.validate_settings(st_bad)
    assert exc_inv.value.details["reason"] == "server_url_invalid"

    assert cli_schema._UPDATE_HINTS["cluster_id"]["x-value-type"] == "integer_or_null"
    assert (
        cli_schema._UPDATE_HINTS["revision_history_limit"]["x-value-type"] == "integer"
    )
    assert cli_schema._UPDATE_HINTS["placement_strategy"]["enum"] == [
        "binpack",
        "spread",
    ]
    assert cli_schema._UPDATE_HINTS["native_anthropic_api"] == {
        "enum": ["true", "false"],
        "x-value-type": "boolean",
    }
    assert cli_schema._UPDATE_HINTS["categories_json"] == {"x-value-type": "json_array"}
    assert cli_schema._UPDATE_HINTS["access_policy"]["enum"] == [
        "public",
        "authed",
        "allowed_users",
        "allowed_principals",
    ]
