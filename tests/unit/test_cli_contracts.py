"""CLI parser, help, dispatch, capabilities, completion, and config tests."""

from __future__ import annotations

import argparse
import io
import json
import os
import runpy
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import httpx
import pytest

import gpustack_ctl
from gpustack_ctl import cli, cli_help, commands
from gpustack_ctl.commands import _helpers, completion
from gpustack_ctl.core.config import save_config_profile
from gpustack_ctl.core.errors import CLIError
from gpustack_ctl.core.read_deadline import ReadDeadlineExpired
from tests.unit import fakes

_NS = argparse.Namespace
_BAD = pytest.raises


def _run(argv: list[str] | str, **kw):
    return fakes.invoke_cli(argv.split() if isinstance(argv, str) else argv, **kw)


def test_package_entry_and_lazy_attributes(monkeypatch):
    assert isinstance(gpustack_ctl.__version__, str) and gpustack_ctl.__version__
    assert cli.PRIMARY_CLI_NAME == "gpustackctl"
    assert cli.status is commands.status and cli.configuration is commands.configuration
    with _BAD(AttributeError):
        _ = cli.definitely_missing_submodule
    alias = commands.routes
    alias._test_tmp_attr = 42
    assert alias._test_tmp_attr == 42
    del alias._test_tmp_attr
    with _BAD(AttributeError):
        _ = commands.not_a_real_command_group

    monkeypatch.setattr(cli, "main", lambda: 0)
    with _BAD(SystemExit) as exc:
        runpy.run_module("gpustack_ctl.__main__", run_name="__main__")
    assert exc.value.code == 0

    code, out, _e, _ = _run("--version")
    assert code == 0 and gpustack_ctl.__version__ in out


@pytest.mark.slow
def test_python_module_entrypoint_subprocess_version():
    cmd = [sys.executable, "-m", "gpustack_ctl", "--version"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    assert proc.returncode == 0 and gpustack_ctl.__version__ in proc.stdout


@pytest.mark.parametrize(
    ("cmd", "needle"),
    [
        ("--help", "Global options"),
        ("api-keys list --help", "One-time secrets"),
        ("backends list --help", "inference backends"),
        ("config clear-key --help", "Local credential removal requires explicit --yes"),
        ("config delete --help", "Local profile deletion requires explicit --yes"),
        ("capabilities --help", "Server OpenAPI"),
        ("models update --help", "Remote write: requires --yes"),
        ("deploy plan --help", "--save-to"),
    ],
)
def test_help_rendering_for_root_and_leaf_commands(cmd, needle):
    code, out, err, _ = _run(cmd)
    txt = (out + err).lower()
    assert code == 0 and "global options" in txt and needle.lower() in txt


def test_help_formatter_and_complete_help_standalone():
    p = argparse.ArgumentParser(
        prog="gpustackctl", formatter_class=cli_help.HelpFormatter
    )
    p.add_argument("--dry-run", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--flag", action="store_true")
    p.add_argument("target", help=argparse.SUPPRESS)
    sp = p.add_subparsers(dest="cmd").add_parser("sub", help="Sub help")
    sp.add_argument("--yes", action="store_true")
    sp.set_defaults(confirmation="yes")
    cli_help.complete_help(p)
    assert "Flag." in p.format_help() and "Examples:" not in sp.format_help()


@pytest.mark.parametrize(
    ("cmd", "needle"),
    [
        ("stauts", "Did you mean"),
        ("config whomi", "Did you mean"),
        ("models list --json", "--output json"),
        ("models list --pretty -o json", "--pretty cannot be combined"),
        ("models list --pretty --compact", "--compact cannot be combined"),
        ("models list --jq .items -o pretty", "--jq prints a projected value"),
        ("status -o jsonl", "jsonl"),
        ("models logs 10 -o jsonl", "--follow or --watch"),
        ("models list --watch --jq .id", "--jq cannot be combined"),
        ("models list --jq .bad[ -o json", "unsupported_path"),
        ("models list --timeout 0 -o json", "timeout"),
        ("models list --timeout nan -o json", "timeout"),
    ],
)
def test_cli_validation_and_error_formatting(cmd, needle):
    code, out, err, pl = _run(cmd, service=fakes.FakeGPUStackService())
    assert code != 0 and needle.lower() in (out + err + json.dumps(pl or {})).lower()


def test_cli_dispatch_signals_timeout_and_write_prompts(monkeypatch):
    code, out, err, _ = _run([])
    assert code == 0 and "usage:" in (out + err).lower()

    def _run_fake(exc_factory, cmd):
        orig_bp = cli.build_parser

        def _bp():
            p = orig_bp()
            sub = next(
                a for a in p._actions if isinstance(a, argparse._SubParsersAction)
            )
            sub.choices["status"].set_defaults(handler=exc_factory)
            return p

        monkeypatch.setattr(cli, "build_parser", _bp)
        return _run(cmd)

    assert (
        _run_fake(
            lambda *_: (_ for _ in ()).throw(BrokenPipeError()), "status -o json"
        )[0]
        == 0
    )
    assert (
        _run_fake(
            lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()), "status -o json"
        )[0]
        == 130
    )
    assert (
        _run_fake(
            lambda *_: (_ for _ in ()).throw(ReadDeadlineExpired("to")),
            "status -o json",
        )[0]
        == 4
    )
    c3, _o, _e, p3 = _run_fake(
        lambda *_: (_ for _ in ()).throw(RuntimeError("boom-secret")),
        "--debug status -o json",
    )
    assert c3 == 1 and "traceback" in json.dumps(p3)
    c4, _o, _e, p4 = _run_fake(
        lambda *_: (_ for _ in ()).throw(RuntimeError("boom-secret")), "status -o json"
    )
    assert c4 == 1 and "traceback" not in json.dumps(p4)

    ctx = fakes.make_context(pretty=True)
    ak_kw = json.loads(
        '{"yes":false,"confirm":false,"confirmation":"yes","command":"api-keys"}'
    )
    ak_kw["command_path"] = ("api-keys", "create")
    with _BAD(CLIError) as err:
        cli._require_explicit_write(_NS(no_input=True, **ak_kw), ctx)
    assert err.value.details["reason"] == "confirmation_required_before_dispatch"

    tty_ns = _NS(no_input=False, **ak_kw)
    monkeypatch.setattr(cli, "_stream_is_tty", lambda _s: True)
    monkeypatch.setattr(sys, "stdin", io.StringIO("n\n"))
    with _BAD(CLIError) as err_no:
        cli._require_explicit_write(tty_ns, ctx)
    assert err_no.value.details["cancelled"] is True
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    cli._require_explicit_write(tty_ns, ctx)
    assert tty_ns.yes is True

    dep_ns = cli.build_parser().parse_args(["deploy", "--model", "m1", "--no-input"])
    with _BAD(CLIError) as err_dep:
        cli._require_explicit_write(dep_ns, ctx)
    assert "continuation_commands" in err_dep.value.details


def test_commands_helpers_surface(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    sv = fakes.FakeGPUStackService()
    ctx = fakes.make_context(client=sv.client)
    assert _helpers.pick(_NS(a=1, b=None, c=2), "a b c:z", nn=True) == {"a": 1, "z": 2}
    assert (
        _helpers.res_id(sv.client, _NS(id=7, name=None), "models", "model", "model")
        == 7
    )
    assert _helpers.dy(_NS(dry_run=True, yes=False)) == (True, False)
    assert "https://gpu.example" in _helpers.url_of(ctx)
    assert _helpers.client_of(ctx) is sv.client and isinstance(
        _helpers.state_path(None, "plans", "p1"), str
    )
    ctx_o = fakes.make_context(
        settings=fakes.make_settings(org_id="org-9"), client=sv.client
    )
    assert _helpers.org_kw(ctx_o)["organization_id"] == "org-9"

    jf = tmp_path / "payload.json"
    jf.write_text('{"k": 1}', encoding="utf-8")
    jf.chmod(0o600)
    assert _helpers.parse_json_arg('{"k": 1}', "--cfg", dict, "bad") == {"k": 1}
    assert _helpers.load_structured_object(str(jf)) == {"k": 1}
    assert _helpers.with_res(str(tmp_path / "out.json"), lambda: {"k": 1})["k"] == 1
    assert cli.main(["models", "list", "--profile", "bad!name", "-o", "json"]) != 0
    with _BAD(CLIError):
        _helpers.parse_json_arg("{bad", "--cfg", dict, "bad")
    with _BAD(CLIError) as fe:
        _helpers.fail("A", "nope", "bad_x", details={"hint": "fix"})
    assert fe.value.details["reason"] == "bad_x"
    assert _helpers.ok_res("created", {"id": 1})["data"]["resource"]["id"] == 1
    dr = _helpers.dry_ok("preview", "create", "POST", "/v2/api-keys", pl={"name": "k"})
    assert dr["data"]["dry_run"] is True and _helpers.dry_msg("create")

    ev_ns = _NS(watch=True, watch_timeout=0.5, max_events=1, log_events=None)
    assert _helpers.watch(_NS(watch=False), ctx) is False
    assert _helpers.watch(ev_ns, ctx, runner=lambda _ev: None) is None
    with _BAD(CLIError):
        _helpers.watch(
            ev_ns, ctx, runner=lambda *_: (_ for _ in ()).throw(KeyboardInterrupt())
        )

    rv_ns = _NS(result_file=None, plan_file="p", apply_result_file=None)
    rv_ns.receipt_file, rv_ns.progress = None, False
    rv_kw = dict(
        lp=lambda *_, **__: ({"plan_id": "p1"}, {}), wp=lambda *_, **__: nullcontext()
    )
    rv_kw |= dict(key="k", lbl="x", irq=("ic", "im"), ok_msg="ok")
    rv_res = _helpers.run_verify(
        rv_ns, ctx, vf=lambda *_, **__: ({"ok": 1}, []), **rv_kw
    )
    assert rv_res["summary"] == "ok"
    with _BAD(CLIError):
        _helpers.run_verify(
            rv_ns,
            ctx,
            vf=lambda *_, **__: (_ for _ in ()).throw(KeyboardInterrupt()),
            **rv_kw,
        )


def test_verify_and_plan_failure_receipts_and_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    sv, m_miss = fakes.FakeGPUStackService(), tmp_path / "missing.json"
    out_v = tmp_path / "rv.json"
    cmd_v = f"models runtime verify --plan-file {m_miss} --apply-result-file {m_miss} --api-key-file {m_miss} --result-file {out_v} -o json"
    c_v, _, _, p_v = _run(cmd_v, service=sv)
    assert c_v == 2 and out_v.is_file()
    assert p_v and p_v["errors"][0]["details"]["reason"] == "restore_record_invalid"
    assert (
        json.loads(out_v.read_text("utf-8"))["errors"][0]["details"]["reason"]
        == "restore_record_invalid"
    )

    out_r1 = tmp_path / "rr1.json"
    cmd_r1 = f"models restore-verify --plan-file {m_miss} --apply-result-file {m_miss} --api-key-file {m_miss} --result-file {out_r1} -o json"
    c_r1, _, _, p_r1 = _run(cmd_r1, service=sv)
    assert c_r1 == 2 and out_r1.is_file()
    assert p_r1 and p_r1["errors"][0]["details"]["reason"] == "restore_record_invalid"

    pf, rf = tmp_path / "plan.json", tmp_path / "rcpt.json"
    plan = {
        "plan_version": 1,
        "plan_id": "plan-1",
        "plan_hash": "a" * 64,
        "environment": {"server_url": sv.base_url},
        "target": {"model_id": 10},
        "before": {},
        "after": {},
    }
    pf.write_text(json.dumps(plan), encoding="utf-8")
    rf.write_text(json.dumps({"plan_id": "plan-1", "status": "ok"}), encoding="utf-8")
    pf.chmod(0o600)
    rf.chmod(0o600)
    out_r2 = tmp_path / "rr2.json"
    cmd_r2 = f"models restore-verify --plan-file {pf} --apply-result-file {rf} --api-key-file {m_miss} --result-file {out_r2} -o json"
    c_r2, _, _, p_r2 = _run(cmd_r2, service=sv)
    assert c_r2 == 2 and out_r2.is_file()
    assert p_r2 and p_r2["errors"][0]["details"]["reason"] == "credential_input_invalid"

    out_dp = tmp_path / "dp.json"
    cmd_dp = (
        f"deploy plan --spec-file {m_miss} --cluster-id 1 --save-to {out_dp} -o json"
    )
    c_dp, _, _, p_dp = _run(cmd_dp, service=sv)
    assert c_dp == 2 and out_dp.is_file()
    assert p_dp and p_dp["errors"][0]["details"]["reason"] == "spec_input_invalid"


@pytest.mark.parametrize(
    ("cmd", "expect_ok", "check_key"),
    [
        ("capabilities --local -o json", True, "environment"),
        ("capabilities --local --schema -o json", True, "environment"),
        ("capabilities --local --schema --full-schema -o json", True, "environment"),
        ("capabilities --local --command deploy -o json", True, "environment"),
        ("capabilities --resource models --operation update -o json", True, "versions"),
        (
            "capabilities --resource models --operation update --field scaling_schedule -o json",
            True,
            "versions",
        ),
        (
            "capabilities --local --resource models --operation update -o json",
            False,
            "errors",
        ),
        ("capabilities --schema -o json", False, "errors"),
        ("capabilities -o json", True, "backends"),
        ("capabilities --local -o pretty", True, None),
    ],
)
def test_capabilities_command(cmd, expect_ok, check_key):
    code, out, _e, pl = _run(cmd, service=fakes.FakeGPUStackService())
    assert (code == 0) is expect_ok
    if check_key and expect_ok:
        assert check_key in pl["data"]
    elif check_key:
        assert pl["ok"] is False
    else:
        assert out


@pytest.mark.parametrize(
    ("argv", "needle"),
    [
        (["completion", "bash"], "_gpustackctl"),
        (["completion", "zsh"], "compdef"),
        (["completion", "fish"], "complete -c"),
        (["completion", "powershell"], "Register-ArgumentCompleter"),
        (["completion", "--shell", "words"], "models"),
        (["completion", "--shell", "words", "--", "models", "lo"], "logs"),
        (["completion", "--shell", "words", "--", "models", ""], "list"),
        (
            ["completion", "--shell", "words", "--", "deploy", "plan", "--save-"],
            "--save-to",
        ),
        (["completion", "--shell", "words", "--", "models", "--out"], "--output"),
    ],
)
def test_completion_command(argv, needle):
    code, out, _e, _ = _run(argv)
    assert code == 0 and needle in out


def test_completion_direct_helpers(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    sv = fakes.FakeGPUStackService()
    save_config_profile(
        profile="demo", settings=fakes.make_settings(url=sv.base_url, api_key="k")
    )
    p, cw = cli.build_parser(), completion.completion_words
    assert "models" in cw(p, ["m"]) and "list" in cw(p, ["models", "l"])
    assert "list" in cw(p, ["models", "--output", "json", "l"])
    assert "json" in cw(p, ["models", "list", "--output", "j"])
    assert "--output=json" in cw(p, ["models", "list", "--output=j"])
    assert "--output=json" in cw(p, ["models", "list", "--output=json", "--output=j"])
    assert "demo" in cw(p, ["config", "use", "d"])
    assert "bash" in cw(p, ["completion", "b"]) and "bash" in cw(
        p, ["completion", "--shell", "b"]
    )
    assert (
        cw(p, ["--", "m"]) == []
        and cw(p, ["--bogus=1"]) == []
        and cw(p, ["bogus", "x"]) == []
    )
    assert any(o.startswith("--") for o in cw(p, ["models", "--"]))
    assert list(completion.iter_parsers(p))
    for sh, ws in (
        ("bash", ["models"]),
        (None, ["a", "b"]),
        (None, ["tcsh"]),
        ("bash", ["zsh"]),
        (None, []),
    ):
        with _BAD(CLIError):
            completion.validate_arguments(_NS(shell=sh, words=ws))


def test_configuration_lifecycle_and_errors(monkeypatch, tmp_path):
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    for k in ("GPUSTACK_URL", "GPUSTACK_API_KEY", "GPUSTACK_CTL_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    sv = fakes.FakeGPUStackService()
    for args, key in [
        ("status -o json", "healthy"),
        ("status --cluster-id 1 -o json", "clusters"),
    ]:
        c, _o, _e, p = _run(args, service=sv)
        assert c == 0 and key in p["data"]
    assert _run("status -o pretty", service=sv)[0] == 0

    sv.status_overrides[("GET", "/v2/clusters")] = 404
    assert (
        "clusters" in _run("status -o json", service=sv)[3]["data"]["degraded_sections"]
    )
    sv.status_overrides.clear()
    sv.clusters[1]["state"] = "not_ready"
    assert "attention" in _run("status -o json", service=sv)[3]["summary"]
    sv.clusters[1]["state"] = "ready"

    assert _run("configure --no-input -o json", service=sv)[0] != 0
    cmd_w = f"configure --url {sv.base_url} --api-key-stdin --profile work --no-input --check-tenant -o json"
    assert _run(cmd_w, service=sv, stdin_text="mgmt-secret-key\n")[0] == 0

    kf = tmp_path / "api.key"
    kf.write_text("file-secret-key\n", encoding="utf-8")
    kf.chmod(0o600)
    cmd_s = f"configure --url {sv.base_url} --api-key-file {kf} --profile stage --no-input -o json"
    assert _run(cmd_s, service=sv)[0] == 0

    sv.status_overrides[("GET", "/v2/clusters")] = 401
    cmd_bc = f"configure --url {sv.base_url} --api-key-file {kf} --profile badchk --no-input --check -o json"
    c_f, _o, _e, p_f = _run(cmd_bc, service=sv)
    assert c_f != 0 and "saved_profile" in p_f["data"]
    sv.status_overrides.clear()

    class _TTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    vals = iter(["interactive", "", sv.base_url])
    monkeypatch.setattr("builtins.input", lambda: next(vals))
    monkeypatch.setattr("getpass.getpass", lambda _p, stream=None: "prompt-key")
    with monkeypatch.context() as mp:
        mp.setattr(fakes, "StringIO", _TTY)
        assert _run("configure --profile interactive -o json", service=sv)[0] == 0
        monkeypatch.setattr("builtins.input", lambda: (_ for _ in ()).throw(EOFError()))
        assert _run("configure -o json", service=sv)[0] != 0

    for sub in (
        "config list -o json",
        "config list -o pretty",
        "config get --profile work --organization-id 2 -o json",
        "config use work -o json",
        "config clear-key work --dry-run -o json",
        "config clear-key work --yes -o json",
        "config clear-key work --yes -o json",
        "config delete stage --dry-run -o json",
        "config delete stage --yes -o json",
        "config delete badchk --dry-run -o json",
    ):
        assert _run(sub)[0] == 0, sub
    for bad in (
        "config get --profile miss -o json",
        "config use miss -o json",
        "config use work --profile stage -o json",
        "config clear-key work --profile stage --yes -o json",
        "config clear-key miss --yes -o json",
        "config delete miss --yes -o json",
    ):
        assert _run(bad)[0] != 0, bad

    cfg_f = xdg / "gpustackctl" / "config.toml"
    cfg_f.chmod(0o644)
    monkeypatch.setenv("GPUSTACK_URL", sv.base_url)
    monkeypatch.setenv("GPUSTACK_API_KEY", "k")
    _, _, _, p_pure = _run("config get -o json")
    assert p_pure["warnings"]
    cfg_f.chmod(0o600)
    monkeypatch.delenv("GPUSTACK_URL")
    monkeypatch.delenv("GPUSTACK_API_KEY")

    st_w = fakes.make_settings(url=sv.base_url, api_key="k", profile="work")
    save_config_profile(profile="work", settings=st_w)
    for ok_cmd in (
        "config check --profile work -o json",
        "config check --profile work -o pretty",
        "config whoami --profile work -o json",
        "config whoami --profile work -o pretty",
    ):
        assert _run(ok_cmd, service=sv)[0] == 0
    assert _run("config delete work --yes -o json")[0] == 0


def test_wave1_save_to_parent_creation_and_benchmark_stdin_conflict(tmp_path: Path):
    sv = fakes.FakeGPUStackService()
    nested = tmp_path / "nested" / "sub" / "plan.json"
    c, _, _, pl = _run(
        f"deploy plan --source local_path --model /models/demo --cluster-id 1 --save-to {nested} -o json",
        service=sv,
    )
    assert nested.is_file() and (nested.stat().st_mode & 0o777) == 0o600
    assert pl is not None and (c == 0 or pl.get("errors"))

    c_bm, _, _, p_bm = _run(
        "models benchmark demo -f - --api-key-stdin -o json",
        service=sv,
        stdin_text="hello\n",
    )
    assert (
        c_bm == 2
        and p_bm["errors"][0]["details"]["reason"] == "conflicting_stdin_inputs"
    )


def test_wave2_cli_error_meta_plan_json_and_wait_suggested_commands(tmp_path: Path):
    sv = fakes.FakeGPUStackService()
    c_p, _, _, p_p = _run("models logs --unknown-opt -o json --no-input", service=sv)
    assert c_p == 2 and p_p["meta"]["command"] == "gpustackctl models logs"

    c_d, _, _, p_d = _run("models list --pretty -o json --no-input", service=sv)
    assert c_d == 2 and p_d["meta"]["command"] == "gpustackctl models list"

    c_pre, _, _, p_pre = _run(
        "models logs --id 10 --follow --previous -o json --no-input", service=sv
    )
    assert c_pre == 2 and p_pre["ok"] is False and "errors" in p_pre

    c_cf, _, _, p_cf = _run(
        "models scale --id 10 --replicas 2 --no-input -o json", service=sv
    )
    assert c_cf != 0
    cmds_cf = p_cf["errors"][0]["details"]["suggested_commands"]
    assert cmds_cf and "--yes" in cmds_cf[0] and "--id 10" in cmds_cf[0]

    sv.models[10]["ready_replicas"] = 0
    sv.instances[20]["state"] = "starting"
    c_wt, _, _, p_wt = _run(
        "models wait --id 10 --wait-timeout 0.05 --wait-interval 0.01 -o json",
        service=sv,
    )
    assert c_wt != 0
    scmds = p_wt["errors"][0]["details"]["suggested_commands"]
    assert not any("--pretty" in s for s in scmds)
    assert any("--instance-id 20" in s for s in scmds)


def test_wave4_schema_hints_and_read_timeout_parity(monkeypatch, tmp_path: Path):
    sv = fakes.FakeGPUStackService()

    def _entry(cmd: str) -> dict:
        _, _, _, pl = _run(
            [
                "capabilities",
                "--local",
                "--schema",
                "--full-schema",
                "--command",
                cmd,
                "-o",
                "json",
            ]
        )
        return next(
            e
            for e in pl["data"]["environment"]["capabilities"]["cli"]["commands"]
            if e["command"] == cmd
        )

    da = _entry("deploy apply")
    assert da["side_effect"]["requires_settings"] == "conditional"
    assert "writes_plain_text" not in da["side_effect"]
    assert any("--timeout" in o["flags"] for o in da["options"])

    comp = _entry("completion")
    assert comp["side_effect"].get("writes_plain_text") is True

    mu_props = _entry("models update")["arguments_schema"]["properties"]
    assert mu_props["replicas"]["x-value-type"] == "integer"
    assert mu_props["generic_proxy"]["enum"] == ["true", "false", "null"]
    assert mu_props["env_json"]["x-value-type"] == "json_or_null"

    dep_props = _entry("deploy")["arguments_schema"]["properties"]
    assert dep_props["deploy_wait_timeout"]["x-runtime-default"] == 300.0

    # models files --read-timeout must not crash with nested SIGALRM timer_in_use
    c_mf, _, _, p_mf = _run("models files --read-timeout 10 -o json", service=sv)
    assert c_mf == 0 and "items" in p_mf["data"]

    # models logs --follow must bypass outer read_timeout
    seen_rsec: list[float | None] = []
    orig_run_read = cli._run_read

    def _spy_run_read(sec, fn):
        seen_rsec.append(sec)
        return orig_run_read(sec, fn)

    monkeypatch.setattr(cli, "_run_read", _spy_run_read)
    c_fl, _, _, _ = _run(
        "models logs --id 10 --follow --read-timeout 0.05 -o json", service=sv
    )
    assert c_fl == 0 and seen_rsec == [None]

    c_st, _, _, _ = _run("models status --id 10 --read-timeout 15 -o json", service=sv)
    assert c_st == 0

    ev_f = tmp_path / "eval.json"
    ev_f.write_text(
        json.dumps(
            {
                "cluster_id": 1,
                "model_specs": [{"source": "local_path", "local_path": "/models/a"}],
            }
        ),
        encoding="utf-8",
    )
    parser = cli.build_parser()
    ns_ev = parser.parse_args(
        ["deploy", "evaluate", "-f", str(ev_f), "--read-timeout", "15"]
    )
    assert ns_ev.timeout == 15.0
    ns_da = parser.parse_args(
        ["deploy", "apply", "--plan-file", "p.json", "--dry-run", "--timeout", "12"]
    )
    assert ns_da.wait_timeout == 12.0
    ns_rv = parser.parse_args(
        [
            "models",
            "restore-verify",
            "--plan-file",
            "p.json",
            "--apply-result-file",
            "r.json",
            "--timeout",
            "18",
        ]
    )
    assert ns_rv.wait_timeout == 18.0


def test_confirm_suggestion_preserves_flags_positionals_and_redacts_secrets(
    tmp_path: Path,
):
    sv = fakes.FakeGPUStackService()

    c_rt, _, _, p_rt = _run(
        "route-targets update --id 8 --model-id 12 --weight 70 --no-input -o json",
        service=sv,
    )
    assert c_rt != 0
    cmds_rt = p_rt["errors"][0]["details"]["suggested_commands"]
    assert len(cmds_rt) == 1
    assert (
        "--id 8" in cmds_rt[0]
        and "--model-id 12" in cmds_rt[0]
        and "--weight 70" in cmds_rt[0]
        and "--yes" in cmds_rt[0]
    )
    assert " -o " not in cmds_rt[0] and "--output" not in cmds_rt[0]

    c_wk, _, _, p_wk = _run(
        "workers update worker-1 --maintenance enabled --no-input -o json",
        service=sv,
    )
    assert c_wk != 0
    cmds_wk = p_wk["errors"][0]["details"]["suggested_commands"]
    assert len(cmds_wk) == 1
    assert (
        "workers update worker-1" in cmds_wk[0]
        and "--maintenance enabled" in cmds_wk[0]
        and "--yes" in cmds_wk[0]
    )

    c_mu, _, _, p_mu = _run(
        [
            "models",
            "update",
            "--id",
            "10",
            "--backend-parameters-json",
            '["--a=1"]',
            "--no-input",
            "-o",
            "json",
        ],
        service=sv,
    )
    assert c_mu != 0
    cmds_mu = p_mu["errors"][0]["details"]["suggested_commands"]
    assert len(cmds_mu) == 1
    assert (
        "--backend-parameters-json" in cmds_mu[0]
        and '["--a=1"]' in cmds_mu[0]
        and "--yes" in cmds_mu[0]
    )

    # Credential safety: omit suggested_commands instead of leaking or emitting [REDACTED]
    c_sec, _, _, p_sec = _run(
        [
            "models",
            "update",
            "--id",
            "10",
            "--backend-parameters-json",
            '["--api-key=secret123"]',
            "--no-input",
            "-o",
            "json",
        ],
        service=sv,
    )
    assert c_sec != 0
    assert "suggested_commands" not in p_sec["errors"][0]["details"]
    assert "secret123" not in json.dumps(p_sec)

    c_env, _, _, p_env = _run(
        [
            "models",
            "update",
            "--id",
            "10",
            "--env-json",
            '{"API_KEY":"secret123"}',
            "--no-input",
            "-o",
            "json",
        ],
        service=sv,
    )
    assert c_env != 0
    assert "suggested_commands" not in p_env["errors"][0]["details"]
    assert "secret123" not in json.dumps(p_env)

    ro_file = tmp_path / "rollout.json"
    ro_file.write_text("{}", encoding="utf-8")
    ro_file.chmod(0o600)
    key_file = tmp_path / "inf.key"
    key_file.write_text("k\n", encoding="utf-8")
    key_file.chmod(0o600)
    c_ro, _, _, p_ro = _run(
        [
            "models",
            "rollout",
            "apply",
            "-f",
            str(ro_file),
            "--api-key-file",
            str(key_file),
            "--no-input",
            "-o",
            "json",
        ],
        service=sv,
    )
    assert c_ro != 0
    assert "suggested_commands" not in p_ro["errors"][0]["details"]

    # Direct helper tests: raw_argv with `--` and raw_argv=None fallback
    with_dd = cli._confirm_suggestion(
        _NS(command_path=("models", "delete")),
        ("gpustackctl", "--no-input"),
        "yes",
        raw_argv=[
            "models",
            "delete",
            "--no-input",
            "-ojson",
            "--profile=dev",
            "--",
            "-demo",
            "--output",
        ],
    )
    assert with_dd == "gpustackctl --no-input models delete --yes -- -demo --output"

    fb_rt = cli._confirm_suggestion(
        _NS(command_path=("route-targets", "update"), id=8, model_id=12, weight=70),
        ("gpustackctl", "--no-input"),
        "yes",
    )
    assert fb_rt == (
        "gpustackctl --no-input route-targets update --id 8 --model-id 12 --weight 70 --yes"
    )

    fb_wk = cli._confirm_suggestion(
        _NS(
            command_path=("workers", "update"),
            resource_selector="worker-1",
            maintenance="enabled",
        ),
        ("gpustackctl", "--no-input"),
        "yes",
    )
    assert fb_wk == (
        "gpustackctl --no-input workers update worker-1 --maintenance enabled --yes"
    )

    fb_ms = cli._confirm_suggestion(
        _NS(command_path=("models", "scale"), model_id=10, replicas=2),
        ("gpustackctl", "--no-input"),
        "yes",
    )
    assert fb_ms == "gpustackctl --no-input models scale --id 10 --replicas 2 --yes"


def test_configure_inference_api_key_file_and_config_get(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.delenv("GPUSTACK_URL", raising=False)
    monkeypatch.delenv("GPUSTACK_API_KEY", raising=False)
    monkeypatch.delenv("GPUSTACK_INFERENCE_API_KEY_FILE", raising=False)
    sv = fakes.FakeGPUStackService()

    mgmt_f = tmp_path / "mgmt.key"
    inf_f = tmp_path / "inf.key"
    mgmt_f.write_text("mgmt-secret\n", encoding="utf-8")
    inf_f.write_text("inf-secret\n", encoding="utf-8")
    mgmt_f.chmod(0o600)
    inf_f.chmod(0o600)

    # Rejects identical management and inference key paths
    c_same, _, _, _ = _run(
        f"configure --url {sv.base_url} --api-key-file {mgmt_f} --inference-api-key-file {mgmt_f} --profile dev --no-input -o json",
        service=sv,
    )
    assert c_same == 2

    # Save profile with inference_api_key_file
    c1, _, _, p1 = _run(
        f"configure --url {sv.base_url} --api-key-file {mgmt_f} --inference-api-key-file {inf_f} --profile dev --no-input -o json",
        service=sv,
    )
    assert c1 == 0 and p1["data"]["values"]["inference_api_key_file"] == str(inf_f)

    # config get shows effective value, stored value, and source
    cg_c, _, _, p_cg = _run("config get --profile dev -o json", service=sv)
    assert cg_c == 0
    assert p_cg["data"]["values"]["inference_api_key_file"] == str(inf_f)
    assert p_cg["data"]["profile_values"]["inference_api_key_file"] == str(inf_f)
    assert p_cg["data"]["sources"]["inference_api_key_file"] == "profile:dev"

    # Update active profile's inference_api_key_file alone and clear it with ""
    inf2_f = tmp_path / "inf2.key"
    inf2_f.write_text("inf-secret-2\n", encoding="utf-8")
    inf2_f.chmod(0o600)
    c2, _, _, p2 = _run(
        f"configure --inference-api-key-file {inf2_f} --no-input -o json",
        service=sv,
    )
    assert c2 == 0 and p2["data"]["profile"] == "dev"
    assert p2["data"]["values"]["inference_api_key_file"] == str(inf2_f)

    c3, _, _, p3 = _run(
        [
            "configure",
            "--profile",
            "dev",
            "--inference-api-key-file",
            "",
            "--no-input",
            "-o",
            "json",
        ],
        service=sv,
    )
    assert c3 == 0 and p3["data"]["values"]["inference_api_key_file"] is None


def test_configure_cross_server_org_relative_and_hardlink_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    for k in ("GPUSTACK_URL", "GPUSTACK_API_KEY", "GPUSTACK_INFERENCE_API_KEY_FILE"):
        monkeypatch.delenv(k, raising=False)
    sv = fakes.FakeGPUStackService()

    mgmt_f = tmp_path / "mgmt.key"
    mgmt2_f = tmp_path / "mgmt2.key"
    rel_dir = tmp_path / "rel"
    rel_dir.mkdir()
    inf_rel = rel_dir / "inf.key"
    mgmt_f.write_text("mgmt-secret-1\n", encoding="utf-8")
    mgmt2_f.write_text("mgmt-secret-2\n", encoding="utf-8")
    inf_rel.write_text("inf-secret\n", encoding="utf-8")
    for p in (mgmt_f, mgmt2_f, inf_rel):
        p.chmod(0o600)

    # Hardlink to management key is rejected (file_input rejects st_nlink > 1, and _validate_distinct_inf_key_path checks samefile)
    hardlink_f = tmp_path / "mgmt_hardlink.key"
    os.link(mgmt_f, hardlink_f)
    c_hl, _, _, p_hl = _run(
        f"configure --url {sv.base_url} --api-key-file {mgmt_f} --inference-api-key-file {hardlink_f} --profile dev --no-input -o json",
        service=sv,
    )
    assert c_hl == 2 and p_hl["errors"][0]["details"]["reason"] in {
        "credential_role_conflict",
        "credential_input_invalid",
    }
    from gpustack_ctl.commands.configuration import _validate_distinct_inf_key_path

    with _BAD(CLIError) as hl_exc:
        _validate_distinct_inf_key_path(str(hardlink_f), str(mgmt_f))
    assert hl_exc.value.details["reason"] == "credential_role_conflict"
    hardlink_f.unlink()

    sym_f = tmp_path / "mgmt_sym.key"
    sym_f.symlink_to(mgmt_f)
    c_sym, _, _, p_sym = _run(
        f"configure --url {sv.base_url} --api-key-file {mgmt_f} --inference-api-key-file {sym_f} --profile dev --no-input -o json",
        service=sv,
    )
    assert (
        c_sym == 2
        and p_sym["errors"][0]["details"]["reason"] == "credential_role_conflict"
    )

    # Relative --inference-api-key-file is stored as an absolute CWD-independent path
    monkeypatch.chdir(tmp_path)
    c_ok, _, _, p_ok = _run(
        f"configure --url {sv.base_url} --api-key-file {mgmt_f} --inference-api-key-file rel/inf.key --organization-id 42 --profile dev --no-input -o json",
        service=sv,
    )
    assert c_ok == 0
    assert p_ok["data"]["values"]["inference_api_key_file"] == str(inf_rel)
    assert p_ok["data"]["values"]["organization_id"] == "42"

    # Switching --url to another server with --inference-api-key-file must NOT inherit old management key
    for inf_arg in (str(inf_rel), ""):
        c_ms, _, _, p_ms = _run(
            [
                "configure",
                "--profile",
                "dev",
                "--url",
                "https://other-server.example",
                "--inference-api-key-file",
                inf_arg,
                "--no-input",
                "-o",
                "json",
            ],
            service=sv,
        )
        assert (
            c_ms == 2
            and p_ms["errors"][0]["details"]["reason"] == "credential_server_mismatch"
        )
    _, _, _, p_kept = _run("config get --profile dev -o json", service=sv)
    assert p_kept["data"]["values"]["url"] == sv.base_url

    # Re-configuring same server with new management key preserves both organization_id and inference_api_key_file
    c_re, _, _, p_re = _run(
        f"configure --profile dev --url {sv.base_url} --api-key-file {mgmt2_f} --no-input -o json",
        service=sv,
    )
    assert c_re == 0
    assert p_re["data"]["values"]["organization_id"] == "42"
    assert p_re["data"]["values"]["inference_api_key_file"] == str(inf_rel)

    # Omitting --profile while passing same --url + --inference-api-key-file updates active profile 'dev' in place (no cloning into 'default')
    c_in, _, _, p_in = _run(
        f"configure --url {sv.base_url} --inference-api-key-file {inf_rel} --no-input -o json",
        service=sv,
    )
    assert c_in == 0
    assert p_in["data"]["profile"] == "dev"
    assert p_in["data"]["values"]["organization_id"] == "42"
    _, _, _, p_lst = _run("config list -o json", service=sv)
    assert [pr["name"] for pr in p_lst["data"]["profiles"]] == ["dev"]

    # --clear-organization-id conflicts with --organization-id, or clears stored organization_id in place while preserving inference_api_key_file
    c_cf, _, _, p_cf = _run(
        "configure --profile dev --organization-id 99 --clear-organization-id --no-input -o json",
        service=sv,
    )
    assert (
        c_cf == 2
        and p_cf["errors"][0]["details"]["reason"] == "organization_id_conflict"
    )

    c_clr, _, _, p_clr = _run(
        "configure --clear-organization-id --no-input -o json",
        service=sv,
    )
    assert c_clr == 0
    assert p_clr["data"]["profile"] == "dev"
    assert p_clr["data"]["values"]["organization_id"] is None
    assert p_clr["data"]["values"]["inference_api_key_file"] == str(inf_rel)

    c_restore, _, _, p_restore = _run(
        f"configure --profile dev --url {sv.base_url} --api-key-file {mgmt2_f} --organization-id 42 --no-input -o json",
        service=sv,
    )
    assert c_restore == 0 and p_restore["data"]["values"]["organization_id"] == "42"
    assert p_restore["data"]["values"]["inference_api_key_file"] == str(inf_rel)

    # Re-configuring to a different server with explicit key does NOT carry old organization_id or inference key
    c_other, _, _, p_other = _run(
        f"configure --profile dev --url https://staging.example --api-key-file {mgmt2_f} --no-input -o json",
        service=sv,
    )
    assert c_other == 0
    assert p_other["data"]["values"]["organization_id"] is None
    assert p_other["data"]["values"]["inference_api_key_file"] is None


def test_configure_inherited_inf_conflict_config_error_and_read_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    for k in ("GPUSTACK_URL", "GPUSTACK_API_KEY", "GPUSTACK_INFERENCE_API_KEY_FILE"):
        monkeypatch.delenv(k, raising=False)
    sv = fakes.FakeGPUStackService()

    mgmt_f = tmp_path / "mgmt.key"
    inf_f = tmp_path / "inf.key"
    inf2_f = tmp_path / "inf2.key"
    for f_p, txt in ((mgmt_f, "m1\n"), (inf_f, "i1\n"), (inf2_f, "i2\n")):
        f_p.write_text(txt, encoding="utf-8")
        f_p.chmod(0o600)

    c0, _, _, _ = _run(
        f"configure --profile dev --url {sv.base_url} --api-key-file {mgmt_f} --inference-api-key-file {inf_f} --no-input -o json",
        service=sv,
    )
    assert c0 == 0

    # Inherited inference_api_key_file must still be checked against --api-key-file
    monkeypatch.chdir(tmp_path)
    for bad_mgmt in (str(inf_f), "inf.key"):
        c_inh, _, _, p_inh = _run(
            f"configure --profile dev --url {sv.base_url} --api-key-file {bad_mgmt} --no-input -o json",
            service=sv,
        )
        assert (
            c_inh == 2
            and p_inh["errors"][0]["details"]["reason"] == "credential_role_conflict"
        )

    # Partial configure updates must surface ConfigError on 0644 or broken config.toml
    cfg_f = xdg / "gpustackctl" / "config.toml"
    cfg_f.chmod(0o644)
    for part_cmd in (
        f"configure --inference-api-key-file {inf2_f} --no-input -o json",
        "configure --clear-organization-id --no-input -o json",
    ):
        c_perm, _, _, p_perm = _run(part_cmd, service=sv)
        assert (
            c_perm == 3
            and p_perm["errors"][0]["details"]["reason"]
            == "config_credentials_not_private"
        )
    cfg_f.chmod(0o600)
    saved_toml = cfg_f.read_text(encoding="utf-8")
    cfg_f.write_text("not = [toml", encoding="utf-8")
    c_cor, _, _, p_cor = _run(
        "configure --clear-organization-id --no-input -o json", service=sv
    )
    assert (
        c_cor == 3 and p_cor["errors"][0]["details"]["reason"] == "config_input_invalid"
    )
    cfg_f.write_text(saved_toml, encoding="utf-8")

    # Configure error prose must not be redacted by scrub_log_text
    c_miss, _, _, p_miss = _run("configure --no-input -o json", service=sv)
    assert c_miss == 2
    assert (
        "--api-key-file or --api-key-stdin for the key."
        in p_miss["errors"][0]["message"]
    )
    assert "[REDACTED]" not in p_miss["errors"][0]["message"]
    c_srv, _, _, p_srv = _run(
        f"configure --profile dev --url https://other.example --inference-api-key-file {inf2_f} --no-input -o json",
        service=sv,
    )
    assert c_srv == 2
    assert "provide --api-key-file or --api-key-stdin." in p_srv["errors"][0]["message"]
    assert "[REDACTED]" not in p_srv["errors"][0]["message"]

    # Malformed GPUSTACK_URL with existing profile must not crash config get/status
    monkeypatch.setenv("GPUSTACK_URL", "http://[::1")
    c_cg1, _, _, p_cg1 = _run("config get -o json")
    assert c_cg1 == 3 and p_cg1["errors"][0]["code"] == "config_error"
    monkeypatch.setenv("GPUSTACK_API_KEY", "k2")
    c_cg2, _, _, p_cg2 = _run("config get -o json")
    assert c_cg2 == 0 and p_cg2["data"]["values"]["url"] == "[invalid URL]"
    st_out = io.StringIO()
    with monkeypatch.context() as mp:
        mp.setattr(sys, "stdout", st_out)
        c_st = cli.main(["status", "-o", "json"])
    p_st = json.loads(st_out.getvalue())
    assert c_st == 3 and p_st["errors"][0]["details"]["reason"] == "server_url_invalid"
    monkeypatch.delenv("GPUSTACK_URL")
    monkeypatch.delenv("GPUSTACK_API_KEY")

    # configure --check bypasses outer _run_read timer and bounds check post-save
    seen_rsec: list[float | None] = []
    orig_run_read = cli._run_read

    def _spy_run_read(sec, fn):
        seen_rsec.append(sec)
        return orig_run_read(sec, fn)

    monkeypatch.setattr(cli, "_run_read", _spy_run_read)
    c_chk, _, _, p_chk = _run(
        f"configure --profile dev --url {sv.base_url} --api-key-file {mgmt_f} --check --read-timeout 5 --no-input -o json",
        service=sv,
    )
    assert c_chk == 0 and seen_rsec == [None] and "check" in p_chk["data"]

    monkeypatch.setattr(
        commands.configuration,
        "handle_config_check",
        lambda *_a, **_kw: (_ for _ in ()).throw(ReadDeadlineExpired("to")),
    )
    c_to, _, _, p_to = _run(
        f"configure --profile dev --url {sv.base_url} --api-key-file {mgmt_f} --check --read-timeout 1 --no-input -o json",
        service=sv,
    )
    assert c_to == 4 and p_to["errors"][0]["code"] == "read_timeout"
    assert p_to["data"]["saved_profile"]["profile"] == "dev"


def test_models_update_schema_hints_match_model_update_schema() -> None:
    from gpustack_ctl.models.configuration_identity import MODEL_UPDATE_SCHEMA

    _, _, _, pl = _run(
        [
            "capabilities",
            "--local",
            "--schema",
            "--full-schema",
            "--command",
            "models update",
            "-o",
            "json",
        ]
    )
    props = pl["data"]["environment"]["capabilities"]["cli"]["commands"][0][
        "arguments_schema"
    ]["properties"]
    assert props["cluster_id"]["x-value-type"] == "integer_or_null"
    assert props["revision_history_limit"]["x-value-type"] == "integer"
    assert props["placement_strategy"]["enum"] == ["binpack", "spread"]
    assert props["native_anthropic_api"]["enum"] == ["true", "false"]
    assert props["native_anthropic_api"]["x-value-type"] == "boolean"
    assert props["categories_json"]["x-value-type"] == "json_array"
    assert props["access_policy"]["enum"] == list(
        MODEL_UPDATE_SCHEMA["access_policy"].choices
    )
    for field_name, spec in MODEL_UPDATE_SCHEMA.items():
        if spec.cli_json_kind is not None:
            dest = spec.cli_dest or f"{field_name}_json"
            exp_vt = (
                "json_or_null"
                if spec.nullable
                else f"json_{'array' if spec.cli_json_kind == 'list' else 'object'}"
            )
            assert props[dest]["x-value-type"] == exp_vt, dest


def test_rollout_recovery_two_file_downtime_result_file_and_next_actions(
    tmp_path: Path,
) -> None:
    import httpx

    from gpustack_ctl.core.file_input import write_private_file_atomic
    from gpustack_ctl.deploy import deployment_change as dc
    from gpustack_ctl.models import configuration_snapshot as cs

    log_ok = (
        "INFO 2026-09-20 00:00:00 [api_server.py:1] non-default args: "
        "{'max_model_len': 8192, 'kv_cache_dtype': 'fp8'}\n"
        "INFO 2026-09-20 00:00:01 [llm_engine.py:2] Initializing a V1 LLM engine "
        "(v0.11.0) with config: max_seq_len=8192, kv_cache_dtype=fp8, enforce_eager=False\n"
    )

    def _svc_ro(
        *, replicas: int = 1, bp: list[str] | None = None
    ) -> fakes.FakeGPUStackService:
        sv = fakes.FakeGPUStackService()
        sv.models[10].update(
            {
                "local_path": "/models/demo",
                "cluster_id": 1,
                "backend": "vllm",
                "owner_principal_id": 1,
                "replicas": replicas,
                "ready_replicas": replicas,
                "backend_parameters": bp
                or ["--max-model-len=8192", "--kv-cache-dtype=fp8"],
            }
        )
        sv.routes[7]["owner_principal_id"] = sv.clusters[1]["owner_principal_id"] = 1
        sv.api_keys[402] = fakes.make_api_key(
            id=402, name="inf", scope=["inference"], allowed_model_names=["demo"]
        )
        sv.instances = {
            20 + i: fakes.make_instance(
                id=20 + i, name=f"demo-inst-{20 + i}", state="running"
            )
            for i in range(replicas)
        }
        for iid in sv.instances:
            sv.logs_by_instance[iid] = log_ok
        sv.status_overrides[("POST", "/v1/chat/completions")] = httpx.Response(
            200,
            json={"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]},
        )
        return sv

    # 1. Recovery rollout plan auto-resolves plan["restore"]["snapshot_file"] for both
    #    two-file (--plan-file + --apply-result-file) and linked (--receipt-file), and
    #    includes --allow-downtime in suggested_commands.
    sv_rec = _svc_ro(replicas=2)
    snap_p = tmp_path / "base.json"
    cs.create_snapshot(
        sv_rec.client,
        route_name="demo",
        model_id=None,
        server_url=sv_rec.base_url,
        organization_id=None,
        path=snap_p,
    )
    sv_rec.models[10]["backend_parameters"] = ["--max-model-len=8192"]
    r_plan = dc.build_restore_plan(
        sv_rec.client,
        snapshot_path=str(snap_p),
        server_url=sv_rec.base_url,
        organization_id=None,
    )[0]
    r_rcpt = dc.apply_model_change_plan(
        sv_rec.client, plan=r_plan, confirmed=True, expected_url=sv_rec.base_url
    )[0]
    r_pf = tmp_path / "restore-plan.json"
    r_af = tmp_path / "restore-apply.json"
    r_rf = tmp_path / "restore-linked.json"
    write_private_file_atomic(r_pf, json.dumps(r_plan) + "\n", label="plan")
    write_private_file_atomic(r_af, json.dumps(r_rcpt) + "\n", label="apply")
    write_private_file_atomic(
        r_rf,
        json.dumps({**r_rcpt, "source_plan_file": str(r_pf)}) + "\n",
        label="receipt",
    )

    ro_rec_2 = tmp_path / "ro-rec-2.json"
    c_rp2, _, _, p_rp2 = _run(
        f"models rollout plan --plan-file {r_pf} --apply-result-file {r_af} --purpose recovery --save-to {ro_rec_2} -o json",
        service=sv_rec,
    )
    assert c_rp2 == 0
    assert p_rp2["data"]["rollout"]["spec"]["purpose"] == "recovery"
    assert (
        p_rp2["data"]["rollout"]["spec"]["recovery"]["snapshot_id"]
        == json.loads(snap_p.read_text())["snapshot_id"]
    )
    assert p_rp2["data"]["rollout"]["spec"]["downtime_ack_required"] is True
    assert p_rp2["meta"]["suggested_commands"][0].endswith(
        " --confirm --allow-downtime"
    )

    ro_rec_1 = tmp_path / "ro-rec-1.json"
    c_rp1, _, _, p_rp1 = _run(
        f"models rollout plan -f {r_rf} --purpose recovery --save-to {ro_rec_1} -o json",
        service=sv_rec,
    )
    assert c_rp1 == 0
    assert p_rp1["meta"]["suggested_commands"][0].endswith(
        " --confirm --allow-downtime"
    )

    # Apply recovery rollout with --result-file -> emits models restore-verify next_actions
    for idx, old_id in enumerate((20, 21), start=30):

        def _del_rec(
            _req: httpx.Request, oid: int = old_id, nid: int = idx
        ) -> httpx.Response:
            sv_rec.instances.pop(oid, None)
            sv_rec.instances[nid] = fakes.make_instance(
                id=nid, name=f"demo-inst-{nid}", state="running"
            )
            sv_rec.logs_by_instance[nid] = log_ok
            return httpx.Response(204)

        sv_rec.status_overrides[("DELETE", f"/v2/model-instances/{old_id}")] = _del_rec

    res_rec = tmp_path / "rollout-rec-result.json"
    c_ar, _, _, p_ar = _run(
        f"models rollout apply -f {ro_rec_2} --confirm --allow-downtime --wait-timeout 5 --wait-interval 0.01 --result-file {res_rec} -o json",
        service=sv_rec,
    )
    assert c_ar == 0 and res_rec.is_file()
    assert (res_rec.stat().st_mode & 0o777) == 0o600
    assert p_ar["meta"]["result_file"] == str(res_rec.absolute())
    assert p_ar["data"]["next_actions"][0]["action"] == "restore_verify"
    assert (
        "gpustackctl models restore-verify "
        in p_ar["data"]["next_actions"][0]["command"]
    )
    assert json.loads(res_rec.read_text())["meta"]["result_file"] == str(
        res_rec.absolute()
    )

    # 2. Update rollout plan: replicas=1 -> --allow-downtime; replicas=2 -> omitted
    sv_u1 = _svc_ro(replicas=1)
    from gpustack_ctl.models import model_observation as mo

    u1_plan = dc.build_model_change_plan(
        sv_u1.client,
        selector=mo.ModelSelector(model_id=10),
        changes={"backend_parameters": ["--max-model-len=8192"]},
        server_url=sv_u1.base_url,
        organization_id=None,
    )[0]
    u1_rcpt = dc.apply_model_change_plan(
        sv_u1.client, plan=u1_plan, confirmed=True, expected_url=sv_u1.base_url
    )[0]
    u1_pf, u1_af = tmp_path / "u1-p.json", tmp_path / "u1-a.json"
    write_private_file_atomic(u1_pf, json.dumps(u1_plan) + "\n", label="u1p")
    write_private_file_atomic(u1_af, json.dumps(u1_rcpt) + "\n", label="u1a")
    ro_u1 = tmp_path / "ro-u1.json"
    c_u1, _, _, p_u1 = _run(
        f"models rollout plan --plan-file {u1_pf} --apply-result-file {u1_af} --save-to {ro_u1} -o json",
        service=sv_u1,
    )
    assert c_u1 == 0 and p_u1["meta"]["suggested_commands"][0].endswith(
        " --confirm --allow-downtime"
    )

    # Failure on rollout apply --result-file retains error receipt; existing --result-file refuses overwrite
    res_err = tmp_path / "ro-u1-err.json"
    c_err, _, _, _ = _run(
        f"models rollout apply -f {ro_u1} --confirm --api-key-stdin --result-file {res_err} -o json",
        service=sv_u1,
        stdin_text="inf\n",
    )
    assert c_err != 0 and res_err.is_file()
    err_doc = json.loads(res_err.read_text())
    assert err_doc["ok"] is False
    assert err_doc["errors"][0]["details"]["reason"] == "rollout_downtime_ack_required"

    c_ex, _, _, p_ex = _run(
        f"models rollout apply -f {ro_u1} --confirm --allow-downtime --api-key-stdin --result-file {res_err} -o json",
        service=sv_u1,
        stdin_text="inf\n",
    )
    assert (
        c_ex == 2
        and p_ex["errors"][0]["details"]["reason"] == "result_file_unavailable"
    )

    # Successful update rollout with --result-file emits models runtime verify next_actions
    def _del_u1(_req: httpx.Request) -> httpx.Response:
        sv_u1.instances.clear()
        sv_u1.instances[25] = fakes.make_instance(
            id=25, name="demo-inst-25", state="running"
        )
        sv_u1.logs_by_instance[25] = log_ok
        return httpx.Response(204)

    sv_u1.status_overrides[("DELETE", "/v2/model-instances/20")] = _del_u1
    res_u1 = tmp_path / "ro-u1-ok.json"
    c_ok, _, _, p_ok = _run(
        f"models rollout apply -f {ro_u1} --confirm --allow-downtime --wait-timeout 5 --wait-interval 0.01 --api-key-stdin --result-file {res_u1} -o json",
        service=sv_u1,
        stdin_text="inf\n",
    )
    assert c_ok == 0 and res_u1.is_file()
    assert p_ok["meta"]["result_file"] == str(res_u1.absolute())
    assert p_ok["data"]["next_actions"][0]["action"] == "runtime_verify"
    assert (
        "gpustackctl models runtime verify "
        in p_ok["data"]["next_actions"][0]["command"]
    )
    assert any(
        a.get("kind") == "result" and a.get("path") == str(res_u1.absolute())
        for a in p_ok["meta"]["follow_up"]["artifacts"]
    )
    assert any(
        a["command"].startswith("gpustackctl models runtime verify ")
        for a in p_ok["meta"]["follow_up"]["actions"]
    )

    sv_u2 = _svc_ro(replicas=2)
    u2_plan = dc.build_model_change_plan(
        sv_u2.client,
        selector=mo.ModelSelector(model_id=10),
        changes={"backend_parameters": ["--max-model-len=8192"]},
        server_url=sv_u2.base_url,
        organization_id=None,
    )[0]
    u2_rcpt = dc.apply_model_change_plan(
        sv_u2.client, plan=u2_plan, confirmed=True, expected_url=sv_u2.base_url
    )[0]
    u2_pf, u2_af = tmp_path / "u2-p.json", tmp_path / "u2-a.json"
    write_private_file_atomic(u2_pf, json.dumps(u2_plan) + "\n", label="u2p")
    write_private_file_atomic(u2_af, json.dumps(u2_rcpt) + "\n", label="u2a")
    ro_u2 = tmp_path / "ro-u2.json"
    c_u2, _, _, p_u2 = _run(
        f"models rollout plan --plan-file {u2_pf} --apply-result-file {u2_af} --save-to {ro_u2} -o json",
        service=sv_u2,
    )
    assert c_u2 == 0 and "--allow-downtime" not in p_u2["meta"]["suggested_commands"][0]


def test_snapshot_create_validates_benchmark_result_before_connecting(
    tmp_path: Path,
) -> None:
    sv_ok = fakes.FakeGPUStackService()
    sv_ok.models[10].update(
        {"local_path": "/models/demo", "cluster_id": 1, "backend": "vllm"}
    )
    sv_ok.routes[7]["owner_principal_id"] = sv_ok.clusters[1]["owner_principal_id"] = 1
    sv_ok.models[10]["owner_principal_id"] = 1

    bm_ok = tmp_path / "bm-ok.json"
    bm_ok.write_text('{"benchmark_success": true}\n', encoding="utf-8")
    bm_ok.chmod(0o600)
    sp_ok = tmp_path / "snap-ok.json"
    c_ok, _, _, p_ok = _run(
        f"models snapshot create --route demo --benchmark-result {bm_ok} --save-to {sp_ok} -o json",
        service=sv_ok,
    )
    assert c_ok == 0
    assert p_ok["data"]["snapshot"]["benchmark_result"] == str(bm_ok.absolute())

    bm_open = tmp_path / "bm-open.json"
    bm_open.write_text('{"ok": true}\n', encoding="utf-8")
    bm_open.chmod(0o644)
    bm_sym = tmp_path / "bm-sym.json"
    bm_sym.symlink_to(bm_ok)
    bm_bad = tmp_path / "bm-bad.json"
    bm_bad.write_text("{bad json\n", encoding="utf-8")
    bm_bad.chmod(0o600)
    bm_arr = tmp_path / "bm-arr.json"
    bm_arr.write_text("[1, 2]\n", encoding="utf-8")
    bm_arr.chmod(0o600)

    for idx, bad_ref in enumerate(
        (tmp_path / "missing.json", bm_open, bm_sym, bm_bad, bm_arr)
    ):
        sv_none = fakes.FakeGPUStackService()
        sp_n = tmp_path / f"snap-bad-{idx}.json"
        c_b, _, _, p_b = _run(
            f"models snapshot create --route demo --benchmark-result {bad_ref} --save-to {sp_n} -o json",
            service=sv_none,
        )
        assert c_b == 2, (bad_ref, p_b)
        assert p_b["errors"][0]["code"] == "validation_error"
        assert len(sv_none.calls) == 0


def test_cli_help_and_schema_updates() -> None:
    for dest in (
        "set_backend_parameters",
        "remove_backend_parameters",
        "set_env",
        "unset_env",
        "runtime_plan_file",
        "runtime_receipt_file",
    ):
        assert dest in cli_help._OPTION_HELP
    assert ("models stop", "wait") in cli_help._COMMAND_OPTION_HELP
    assert ("models scale", "wait") in cli_help._COMMAND_OPTION_HELP
    assert ("models rollout apply", "result_file") in cli_help._COMMAND_OPTION_HELP

    _, _, _, pl = _run(
        [
            "capabilities",
            "--local",
            "--schema",
            "--full-schema",
            "--command",
            "models rollout apply",
            "-o",
            "json",
        ]
    )
    props = pl["data"]["environment"]["capabilities"]["cli"]["commands"][0][
        "arguments_schema"
    ]["properties"]
    assert "result_file" in props

    for cmd, needles in (
        ("deploy plan --help", ("--set-backend-parameter", "--flag=VALUE")),
        ("models update --help", ("--flag=VALUE", "image_backend_version_conflict")),
        ("models stop --help", ("--wait", "GPU device snapshot")),
        ("models scale --help", ("--wait", "replicas 0")),
        ("models rollout apply --help", ("--result-file", "next_actions")),
        (
            "models benchmark --help",
            (
                "--plan-file",
                "--receipt-file",
                "--temperature",
                "--top-p",
                "--seed",
                "--extra-body-json",
                "--cache-policy",
                "--cache-buster",
                "trial_budget_exceeds_max_duration",
            ),
        ),
        (
            "models runtime observe --help",
            ("engine_facts", "unverified_runtime_fields"),
        ),
    ):
        c, out, err, _ = _run(cmd)
        txt = out + err
        assert c == 0
        for needle in needles:
            assert needle in txt, (cmd, needle)


def test_models_benchmark_sampling_cli_schema_and_validation(tmp_path: Path) -> None:
    _, _, _, pl = _run(
        [
            "capabilities",
            "--local",
            "--schema",
            "--full-schema",
            "--command",
            "models benchmark",
            "-o",
            "json",
        ]
    )
    entry = next(
        e
        for e in pl["data"]["environment"]["capabilities"]["cli"]["commands"]
        if e["command"] == "models benchmark"
    )
    props = entry["arguments_schema"]["properties"]
    required = set(entry["arguments_schema"].get("required", []))
    assert props["cache_policy"]["type"] == "string"
    assert props["cache_policy"]["enum"] == ["uncontrolled", "bust_prefix"]
    assert "default" not in props["cache_policy"]
    assert props["cache_buster"]["type"] == "boolean"
    assert props["cache_buster"]["default"] is False
    assert required.isdisjoint({"cache_policy", "cache_buster"})
    assert props["temperature"]["type"] == "number"
    assert props["top_p"]["type"] == "number"
    assert props["seed"]["type"] == "integer"
    assert props["extra_body_json"]["type"] == "string"
    assert not (required & {"temperature", "top_p", "seed", "extra_body_json"})
    flags_by_name = {o["name"]: o["flags"] for o in entry["options"]}
    assert flags_by_name["temperature"] == ["--temperature"]
    assert flags_by_name["top_p"] == ["--top-p"]
    assert flags_by_name["seed"] == ["--seed"]
    assert flags_by_name["extra_body_json"] == ["--extra-body-json"]

    ns = cli.build_parser().parse_args(
        [
            "models",
            "benchmark",
            "demo",
            "-f",
            "prompts.txt",
            "--temperature",
            "0.6",
            "--top-p",
            "0.95",
            "--seed",
            "42",
            "--extra-body-json",
            '{"chat_template_kwargs":{"enable_thinking":false}}',
        ]
    )
    assert ns.temperature == 0.6
    assert ns.top_p == 0.95
    assert ns.seed == 42
    assert ns.extra_body_json == '{"chat_template_kwargs":{"enable_thinking":false}}'

    pfile = tmp_path / "prompts.txt"
    pfile.write_text("hi\n", encoding="utf-8")
    sv = fakes.FakeGPUStackService()

    for argv in (
        [
            "models",
            "benchmark",
            "demo",
            "-f",
            str(pfile),
            "--seed",
            "1.5",
            "-o",
            "json",
        ],
        [
            "models",
            "benchmark",
            "demo",
            "-f",
            str(pfile),
            "--temperature",
            "nan",
            "-o",
            "json",
        ],
        [
            "models",
            "benchmark",
            "demo",
            "-f",
            str(pfile),
            "--top-p",
            "0",
            "-o",
            "json",
        ],
        [
            "models",
            "benchmark",
            "demo",
            "-f",
            str(pfile),
            "--extra-body-json",
            '{"api_key":"secret-token-xyz"}',
            "-o",
            "json",
        ],
    ):
        c, _, _, p_err = _run(argv, service=sv)
        assert c == 2
        assert "secret-token-xyz" not in json.dumps(p_err)
    assert sv.calls == []


@pytest.mark.parametrize(
    ("flags", "policy", "buster"),
    [
        ([], None, False),
        (["--cache-buster"], None, True),
        (["--cache-policy", "bust_prefix"], "bust_prefix", False),
        (["--cache-policy", "uncontrolled"], "uncontrolled", False),
    ],
)
def test_benchmark_cache_options_parse(flags, policy, buster):
    args = cli.build_parser().parse_args(
        ["models", "benchmark", "demo", "-f", "-", *flags]
    )
    assert args.cache_policy == policy
    assert args.cache_buster is buster


def test_benchmark_cache_conflict_precedes_prompt_read(tmp_path: Path):
    sv = fakes.FakeGPUStackService()
    code, _, _, payload = _run(
        [
            "models",
            "benchmark",
            "demo",
            "-f",
            str(tmp_path / "missing"),
            "--cache-buster",
            "--cache-policy",
            "uncontrolled",
            "-o",
            "json",
        ],
        service=sv,
    )
    assert code == 2
    details = payload["errors"][0]["details"]
    assert details["reason"] == "conflicting_cache_policy"
    assert details["request_count"] == 0
    assert details["remote_consumption_unknown"] is False
    assert sv.calls == []


@pytest.mark.parametrize("with_snapshot", [False, True], ids=["route", "trials"])
def test_benchmark_cache_buster_requests_and_metrics(tmp_path: Path, with_snapshot):
    sv = fakes.FakeGPUStackService()
    sv.api_keys[402] = fakes.make_api_key(
        id=402, name="inf", scope=["inference"], allowed_model_names=["demo"]
    )
    sv.status_overrides[("POST", "/v1/chat/completions")] = httpx.Response(
        200,
        text=(
            'data: {"choices":[{"delta":{"content":"A"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"B"},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":8,"completion_tokens":2}}\n\n'
            "data: [DONE]\n\n"
        ),
    )
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("hello\n", encoding="utf-8")
    args = [
        "models",
        "benchmark",
        "demo",
        "-f",
        str(prompts),
        "--cache-buster",
        "--api-key-stdin",
        "-o",
        "json",
    ]
    if with_snapshot:
        sv.models[10].update(local_path="/models/demo", cluster_id=1, backend="vllm")
        sv.logs_by_instance[20] = (
            "INFO 2026-09-20 00:00:00 [api_server.py:1] non-default args: "
            "{'max_model_len': 131072, 'kv_cache_dtype': 'fp8'}\n"
            "INFO 2026-09-20 00:00:01 [llm_engine.py:2] Initializing a V1 LLM engine (v0.11.0) "
            "with config: max_seq_len=131072, kv_cache_dtype=fp8, enforce_eager=False, speculative_config=None\n"
        )
        for resource in (sv.models[10], sv.routes[7], sv.clusters[1]):
            resource["owner_principal_id"] = 1
        snapshot = tmp_path / "snapshot.json"
        code, _, _, payload = _run(
            [
                "models",
                "snapshot",
                "create",
                "--route",
                "demo",
                "--save-to",
                str(snapshot),
                "-o",
                "json",
            ],
            service=sv,
        )
        assert code == 0, payload
        args.extend(["--snapshot-file", str(snapshot), "--trials", "2"])
    code, _, _, payload = _run(args, service=sv, stdin_text="inf-secret\n")
    assert code == 0, payload
    data = payload["data"]
    if with_snapshot:
        assert data["trial_success"] is True
        assert data["workload"]["cache_policy"] == "bust_prefix"
        assert "cache_state_uncontrolled" not in data["comparison"]["reasons"]
        reports = [trial["benchmark"] for trial in data["trials"]]
        assert len(reports) == 2
    else:
        reports = [data]
    sent = [
        json.loads(req.content)["messages"][0]["content"]
        for req in sv.calls
        if req.url.path == "/v1/chat/completions"
    ]
    assert len(set(sent)) == len(sent) == len(reports)
    assert all(
        prompt.startswith("[cb:") and prompt.endswith("] hello") for prompt in sent
    )
    for report in reports:
        assert report["load"]["cache_policy"] == "bust_prefix"
        assert report["load"]["cache_buster"] is True
        metrics = report["metrics"]
        for name in ("tpot_seconds", "itl_seconds", "input_tokens_per_second"):
            assert metrics[name]["count"] == 1
            assert metrics[name]["p50"] >= 0
        assert metrics["overall_input_tokens_per_second"] > 0
        assert metrics["prompt_tokens_per_request"]["p50"] == 8


def test_benchmark_compare_to_cli_schema_help_and_preflight(tmp_path: Path) -> None:
    assert "compare_to" in cli_help._OPTION_HELP
    c_h, out_h, err_h, _ = _run("models benchmark --help")
    help_txt = out_h + err_h
    assert c_h == 0
    assert "--compare-to" in help_txt and "baseline_diff" in help_txt

    _, _, _, pl = _run(
        [
            "capabilities",
            "--local",
            "--schema",
            "--full-schema",
            "--command",
            "models benchmark",
            "-o",
            "json",
        ]
    )
    entry = next(
        e
        for e in pl["data"]["environment"]["capabilities"]["cli"]["commands"]
        if e["command"] == "models benchmark"
    )
    props = entry["arguments_schema"]["properties"]
    required = set(entry["arguments_schema"].get("required", []))
    assert props["compare_to"]["type"] == "string"
    assert "compare_to" not in required
    flags_by_name = {o["name"]: o["flags"] for o in entry["options"]}
    assert flags_by_name["compare_to"] == ["--compare-to"]

    # --compare-to validation runs in validate_benchmark_arguments before reading missing prompts
    v1_base = tmp_path / "base-v1.json"
    v1_base.write_text(
        json.dumps(
            {
                "result_version": "v1",
                "load": {"dataset_digest": "a" * 64},
                "counts": {"planned": 1, "succeeded": 1},
                "metrics": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    v1_base.chmod(0o600)
    snap_stub = tmp_path / "snap.json"
    snap_stub.write_text("{}\n", encoding="utf-8")
    snap_stub.chmod(0o600)

    sv = fakes.FakeGPUStackService()
    code, _, _, err_pl = _run(
        [
            "models",
            "benchmark",
            "-f",
            str(tmp_path / "missing-prompts.txt"),
            "--snapshot-file",
            str(snap_stub),
            "--trials",
            "2",
            "--compare-to",
            str(v1_base),
            "-o",
            "json",
        ],
        service=sv,
    )
    assert code == 2
    det = err_pl["errors"][0]["details"]
    assert det["reason"] == "baseline_report_kind_mismatch"
    assert det["request_count"] == 0
    assert det["remote_consumption_unknown"] is False
    assert sv.calls == []


def test_benchmark_rollout_file_alone_reports_accurate_message(tmp_path: Path) -> None:
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("hi\n", encoding="utf-8")
    ro = tmp_path / "rollout.json"
    ro.write_text("{}\n", encoding="utf-8")
    ro.chmod(0o600)
    sv = fakes.FakeGPUStackService()

    code, _, _, err_pl = _run(
        [
            "models",
            "benchmark",
            "--route",
            "demo",
            "-f",
            str(pfile),
            "--rollout-file",
            str(ro),
            "-o",
            "json",
        ],
        service=sv,
    )
    assert code == 2
    msg = err_pl["errors"][0]["message"]
    assert "--rollout-file" in msg
    assert "--runtime-plan-file" in msg
    assert "--runtime-receipt-file" in msg
    assert "Runtime receipts require" not in msg
    assert sv.calls == []
