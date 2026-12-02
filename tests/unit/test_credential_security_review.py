import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.clients.gpustack_adapter import adapt_client
from gpustack_ctl.core.config import (
    Settings,
    clear_config_key,
    load_config,
    load_settings,
    save_config_profile,
)
from gpustack_ctl.core.errors import CLIError


def configured(tmp_path):
    path = tmp_path / "private" / "config.toml"
    save_config_profile(
        profile="prod",
        settings=Settings("https://old.example", "synthetic-review-key"),
        path=path,
    )
    return path


def test_url_override_cannot_reuse_other_servers_profile_key(tmp_path):
    path = configured(tmp_path)
    with pytest.raises(CLIError):
        load_settings({"GPUSTACK_URL": "https://different.example"}, config_path=path)


def test_same_management_root_can_keep_profile_key(tmp_path):
    path = configured(tmp_path)
    settings = load_settings(
        {"GPUSTACK_URL": "https://old.example/v2/"}, config_path=path
    )
    assert settings.gpustack_api_key == "synthetic-review-key"


def test_read_refuses_public_credential_config(tmp_path):
    path = configured(tmp_path)
    path.chmod(0o644)
    with pytest.raises(CLIError):
        load_config(path=path)


def test_save_refuses_other_writable_parent_without_changing_it(tmp_path):
    path = tmp_path / "shared" / "config.toml"
    path.parent.mkdir(mode=0o777)
    path.parent.chmod(0o777)
    with pytest.raises(CLIError):
        save_config_profile(
            profile="prod",
            settings=Settings("https://old.example", "synthetic-review-key"),
            path=path,
        )
    assert not path.exists()
    assert path.parent.stat().st_mode & 0o777 == 0o777


def test_settings_and_profile_repr_do_not_include_credentials(tmp_path):
    path = configured(tmp_path)
    assert "synthetic-review-key" not in repr(load_settings({}, config_path=path))
    assert "synthetic-review-key" not in repr(load_config(path=path))


def test_http_error_does_not_return_opaque_response_body():
    transport = httpx.Client(
        base_url="https://old.example",
        headers={"Authorization": "Bearer synthetic-review-key"},
        transport=httpx.MockTransport(
            lambda _: httpx.Response(403, text="echo: synthetic-review-key")
        ),
    )
    adapter = adapt_client(
        SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: transport))
    )
    with pytest.raises(CLIError) as error:
        adapter.request("GET", "/v2/models")
    assert "synthetic-review-key" not in json.dumps(error.value.details)
    assert error.value.details["status_code"] == 403


def test_debug_does_not_return_exception_values(capsys):
    context = SimpleNamespace(
        settings=Settings("https://old.example", "synthetic-review-key"), pretty=False
    )
    with (
        patch("gpustack_ctl.cli.create_context", return_value=context),
        patch(
            "gpustack_ctl.cli.models.handle_list",
            side_effect=RuntimeError("echo synthetic-review-key"),
        ),
    ):
        assert main(["models", "list", "--output", "json", "--debug"]) == 1
    text = capsys.readouterr().out
    assert "synthetic-review-key" not in text
    assert "RuntimeError" in text


def test_clear_key_preserves_other_profiles_and_is_idempotent(tmp_path):
    path = configured(tmp_path)
    save_config_profile(
        profile="other",
        settings=Settings("https://other.example", "other-synthetic"),
        path=path,
        make_default=False,
    )
    document, changed = clear_config_key("prod", path=path)
    assert changed and document.profiles["prod"].api_key is None
    assert document.profiles["prod"].url == "https://old.example"
    assert document.profiles["other"].api_key == "other-synthetic"
    assert document.default_profile == "prod"
    assert "synthetic-review-key" not in path.read_text()
    assert clear_config_key("prod", path=path)[1] is False


def test_clear_key_cli_is_local_and_requires_confirmation(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("GPUSTACK_API_KEY", "environment-synthetic")
    path = tmp_path / "gpustackctl" / "config.toml"
    save_config_profile(
        profile="prod",
        settings=Settings("https://old.example", "synthetic-review-key"),
        path=path,
    )
    with patch("gpustack_ctl.core.context.build_client") as build:
        assert main(["config", "clear-key", "prod", "--output", "json"]) == 6
        assert load_config(path=path).profiles["prod"].api_key
        capsys.readouterr()
        assert (
            main(
                [
                    "config",
                    "clear-key",
                    "prod",
                    "--yes",
                    "--no-input",
                    "--output",
                    "json",
                ]
            )
            == 0
        )
        build.assert_not_called()
    payload = json.loads(capsys.readouterr().out)
    assert payload["data"]["remote_revocation"] == "not_requested"
    assert payload["data"]["changed"] is True
    assert load_config(path=path).profiles["prod"].api_key is None
    assert (
        load_settings(
            {"GPUSTACK_API_KEY": "environment-synthetic"}, config_path=path
        ).gpustack_api_key
        == "environment-synthetic"
    )


def test_explicit_environment_pair_can_select_a_new_server(tmp_path):
    path = configured(tmp_path)
    settings = load_settings(
        {"GPUSTACK_URL": "https://new.example", "GPUSTACK_API_KEY": "new-synthetic"},
        config_path=path,
    )
    assert settings.gpustack_api_key == "new-synthetic"


def test_credential_config_parent_symlink_is_rejected(tmp_path):
    path = configured(tmp_path)
    linked = tmp_path / "linked"
    linked.symlink_to(path.parent, target_is_directory=True)
    with pytest.raises(CLIError):
        load_config(path=linked / path.name)


def test_sdk_transport_reason_does_not_echo_exception_values():
    client = SimpleNamespace(
        models=SimpleNamespace(
            list=lambda **_: (_ for _ in ()).throw(
                ConnectionError("connection refused synthetic-review-key")
            )
        )
    )
    with pytest.raises(CLIError) as error:
        adapt_client(client).list_items("models", resource_name="models")
    assert "synthetic-review-key" not in json.dumps(error.value.details)
