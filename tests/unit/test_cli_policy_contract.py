"""Permission and credential safety through the selected actual CLI entry point."""

from __future__ import annotations

import json
import os

import httpx
import pytest

from tests.unit.test_cli_interaction_contract import public_cli as public_cli


def install_policy_service(service, *, fault=None):
    previous = service.handler
    policy = {
        "access_policy": "authed",
        "principals": [{"principal_type": "org", "principal_id": 42}],
        "items": [{"user_id": 7}],
        "api_key": "policy-secret-must-not-leak",
    }

    def handler(request):
        if request.url.path != "/v2/model-routes/201/access":
            return previous(request)
        if request.method == "POST":
            requested = json.loads(request.content)
            if fault != "ignored":
                policy.update(requested)
            return httpx.Response(
                200,
                json=policy,
                extensions={"drop_connection": True} if fault == "lost" else {},
            )
        if fault == "missing_principals":
            return httpx.Response(
                200,
                json={
                    "access_policy": policy["access_policy"],
                    "items": policy["items"],
                },
            )
        return httpx.Response(200, json=policy)

    service.handler = handler
    return policy


@pytest.mark.parametrize("pretty", [False, True])
def test_policy_read_preserves_grant_semantics_without_credentials(public_cli, pretty):
    service, run, _ = public_cli
    install_policy_service(service)
    result = run(
        "routes", "policy", "get", "--id", "201", *(["--pretty"] if pretty else [])
    )
    assert result.returncode == 0
    assert "policy-secret-must-not-leak" not in result.stdout + result.stderr
    assert "org" in result.stdout
    if not pretty:
        resource = json.loads(result.stdout)["data"]["resource"]
        assert "items" not in resource and "api_key" not in resource
        assert resource["principals"] == [{"principal_type": "org", "principal_id": 42}]
    assert [(r.method, r.url.path) for r in service.wire_calls] == [
        ("GET", "/v2/model-routes/201/access")
    ]


@pytest.mark.parametrize(
    "grants", [None, [], [{"principal_type": "user", "principal_id": 7}]]
)
@pytest.mark.parametrize("policy_name", ["public", "allowed_principals"])
def test_policy_write_requires_matching_readback(public_cli, grants, policy_name):
    service, run, _ = public_cli
    policy = install_policy_service(service)
    flags = [] if grants is None else ["--principals-json", json.dumps(grants)]
    result = run(
        "routes",
        "policy",
        "set",
        "--id",
        "201",
        "--policy",
        policy_name,
        "--yes",
        *flags,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["data"]["observation"]["status"] == "verified"
    assert policy["access_policy"] == policy_name
    assert policy["principals"] == (
        grants
        if grants is not None
        else [{"principal_type": "org", "principal_id": 42}]
    )
    assert [r.method for r in service.wire_calls] == ["POST", "GET"]
    body = json.loads(service.wire_calls[0].content)
    assert ("principals" in body) is (grants is not None)


@pytest.mark.parametrize(
    "fault,outcome",
    [
        ("lost", "unknown"),
        ("ignored", "succeeded"),
        ("missing_principals", "succeeded"),
    ],
)
def test_policy_failure_preserves_outcome_without_replay(public_cli, fault, outcome):
    service, run, _ = public_cli
    install_policy_service(service, fault=fault)
    result = run(
        "routes",
        "policy",
        "set",
        "--id",
        "201",
        "--policy",
        "public",
        "--principals-json",
        "[]",
        "--yes",
    )
    assert result.returncode == 4, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["data"]["request_outcome"] == outcome
    assert "routes policy get --id 201" in payload["data"]["recovery_command"]
    assert sum(r.method == "POST" for r in service.wire_calls) == 1
    assert "policy-secret-must-not-leak" not in result.stdout + result.stderr


@pytest.mark.parametrize(
    "grants",
    [
        '[{"principal_type":"user","principal_id":true}]',
        '[{"principal_type":"user","principal_id":1,"principal_id":2}]',
        '[{"principal_type":"user","principal_id":NaN}]',
        '[{"principal_type":"USER","principal_id":7}]',
        '[{"principal_type":"system","principal_id":7}]',
    ],
)
def test_invalid_grants_refused_before_network_even_with_yes(public_cli, grants):
    service, run, _ = public_cli
    result = run(
        "routes",
        "policy",
        "set",
        "--id",
        "201",
        "--policy",
        "allowed_principals",
        "--principals-json",
        grants,
        "--yes",
    )
    assert result.returncode == 2
    assert not service.wire_calls


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_configure_refuses_unsafe_destination_without_modifying_target(
    public_cli, tmp_path, link_kind
):
    service, run, env = public_cli
    external = tmp_path / "original.toml"
    original = 'default_profile = "old"\n[profiles.old]\nurl = "https://old.example"\napi_key = "old-private-secret"\n'
    external.write_text(original)
    external.chmod(0o600)
    dest = tmp_path / "gpustackctl/config.toml"
    dest.parent.mkdir()
    if link_kind == "symlink":
        dest.symlink_to(external)
    else:
        os.link(external, dest)
    result = run(
        "configure",
        "--no-input",
        "--url",
        env["GPUSTACK_URL"],
        "--api-key-stdin",
        input_text="new-private-secret",
    )
    assert result.returncode != 0
    assert external.read_text() == original
    assert "new-private-secret" not in result.stdout + result.stderr
    assert "old-private-secret" not in result.stdout + result.stderr
    assert not service.wire_calls


@pytest.mark.parametrize(
    "options",
    [
        ["--api-key", "private-conflict-value", "--api-key-stdin"],
        ["--api-key-file", "missing.key", "--api-key-stdin"],
    ],
)
def test_credential_source_conflicts_do_not_leak_or_write(
    public_cli, tmp_path, options
):
    service, run, env = public_cli
    result = run("configure", "--url", env["GPUSTACK_URL"], "--no-input", *options)
    assert result.returncode == 2
    assert "private-conflict-value" not in result.stdout + result.stderr
    assert not (tmp_path / "gpustackctl/config.toml").exists()
    assert not service.wire_calls


def test_tty_stdin_credential_is_rejected_without_waiting(public_cli):
    service, run, env = public_cli
    result = run(
        "configure",
        "--url",
        env["GPUSTACK_URL"],
        "--api-key-stdin",
        "--no-input",
        tty=True,
    )
    assert result.returncode == 2
    assert not service.wire_calls


@pytest.mark.parametrize(
    "args",
    [
        ["models", "smoke", "--route", "demo", "--api-key-stdin"],
        ["access", "show", "--route", "demo", "--api-key-value-stdin"],
        ["access", "show", "demo", "--api-key-stdin"],
        ["deploy", "apply", "--plan-file", "-", "--confirm"],
        ["deploy", "apply", "-f", "-", "--confirm"],
    ],
)
def test_no_input_never_waits_for_data_on_a_terminal(public_cli, args):
    service, run, _ = public_cli
    result = run(*args, "--no-input", tty=True)
    assert result.returncode == 2
    assert (
        json.loads(result.stdout)["errors"][0]["details"]["reason"]
        == "terminal_input_disabled"
    )
    assert not service.wire_calls


def test_yes_is_not_plan_confirmation(public_cli):
    service, run, _ = public_cli
    result = run("deploy", "apply", "--plan-json", "{}", "--yes", "--no-input")
    assert result.returncode == 2
    assert not service.wire_calls
