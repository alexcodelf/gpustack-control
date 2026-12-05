"""CLI parser, help, dispatch, capabilities, completion, and config tests."""

from __future__ import annotations

import argparse
import io
import json
import runpy
import subprocess
import sys
from contextlib import nullcontext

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
