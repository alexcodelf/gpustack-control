from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from stat import S_IMODE

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.core.config import (
    Settings,
    _toml_string,
    delete_config_profile,
    load_config,
    load_settings,
    save_config_profile,
    state_category_dir,
    validate_settings,
)
from gpustack_ctl.core.errors import ConfigError


class ConfigTests(unittest.TestCase):
    def test_load_settings_reads_environment(self) -> None:
        settings = load_settings(
            {
                "GPUSTACK_URL": "https://gpustack.example.com",
                "GPUSTACK_API_KEY": "gsk-test",
                "GPUSTACK_ORGANIZATION_ID": "42",
            }
        )
        self.assertEqual(settings.gpustack_url, "https://gpustack.example.com")
        self.assertEqual(settings.gpustack_api_key, "gsk-test")
        self.assertEqual(settings.gpustack_organization_id, "42")

    def test_load_settings_reads_default_config_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.toml"
            config_path.write_text(
                "\n".join(
                    [
                        'default_profile = "dev"',
                        "",
                        '[profiles."dev"]',
                        'url = "https://gpustack.example.com"',
                        'api_key = "gsk-file"',
                        "organization_id = 42",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            config_path.chmod(0o600)

            settings = load_settings(env={}, config_path=config_path)

            self.assertEqual(settings.gpustack_url, "https://gpustack.example.com")
            self.assertEqual(settings.gpustack_api_key, "gsk-file")
            self.assertEqual(settings.gpustack_organization_id, "42")

    def test_load_settings_uses_explicit_profile_before_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.toml"
            config_path.write_text(
                "\n".join(
                    [
                        'default_profile = "dev"',
                        "",
                        '[profiles."dev"]',
                        'url = "https://dev.example.com"',
                        'api_key = "gsk-dev"',
                        "",
                        '[profiles."prod"]',
                        'url = "https://prod.example.com"',
                        'api_key = "gsk-prod"',
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            config_path.chmod(0o600)

            settings = load_settings(env={}, profile="prod", config_path=config_path)

            self.assertEqual(settings.gpustack_url, "https://prod.example.com")
            self.assertEqual(settings.gpustack_api_key, "gsk-prod")

    def test_load_settings_environment_overrides_profile_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.toml"
            config_path.write_text(
                "\n".join(
                    [
                        '[profiles."default"]',
                        'url = "https://file.example.com"',
                        'api_key = "gsk-file"',
                        "organization_id = 42",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            config_path.chmod(0o600)

            settings = load_settings(
                env={
                    "GPUSTACK_URL": "https://env.example.com",
                    "GPUSTACK_API_KEY": "gsk-env",
                },
                config_path=config_path,
            )

            self.assertEqual(settings.gpustack_url, "https://env.example.com")
            self.assertEqual(settings.gpustack_api_key, "gsk-env")
            self.assertEqual(settings.gpustack_organization_id, "42")

    def test_load_settings_rejects_missing_explicit_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.toml"
            config_path.write_text(
                "\n".join(
                    [
                        '[profiles."dev"]',
                        'url = "https://dev.example.com"',
                        'api_key = "gsk-dev"',
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            config_path.chmod(0o600)

            with self.assertRaises(ConfigError) as ctx:
                load_settings(env={}, profile="missing", config_path=config_path)

            self.assertEqual(ctx.exception.details["profile"], "missing")

    def test_load_config_rejects_invalid_default_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.toml"
            config_path.write_text(
                "\n".join(
                    [
                        'default_profile = "missing"',
                        "",
                        '[profiles."dev"]',
                        'url = "https://dev.example.com"',
                        'api_key = "gsk-dev"',
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            config_path.chmod(0o600)

            with self.assertRaises(ConfigError) as ctx:
                load_config(path=config_path)

            self.assertEqual(ctx.exception.details["default_profile"], "missing")

    def test_save_config_profile_uses_user_only_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.toml"

            document = save_config_profile(
                profile="dev",
                settings=Settings(
                    gpustack_url="https://gpustack.example.com",
                    gpustack_api_key="gsk-test",
                    gpustack_organization_id="42",
                ),
                path=config_path,
            )

            self.assertEqual(document.default_profile, "dev")
            self.assertEqual(S_IMODE(config_path.stat().st_mode), 0o600)
            loaded = load_config(path=config_path)
            self.assertEqual(loaded.profiles["dev"].api_key, "gsk-test")

    def test_validate_requires_url(self) -> None:
        settings = Settings(gpustack_url=None, gpustack_api_key="gsk-test")
        with self.assertRaises(ConfigError) as ctx:
            validate_settings(settings)
        self.assertEqual(ctx.exception.code, "config_error")

    def test_validate_requires_api_key(self) -> None:
        settings = Settings(
            gpustack_url="https://gpustack.example.com", gpustack_api_key=None
        )
        with self.assertRaises(ConfigError):
            validate_settings(settings)

    def test_validate_rejects_invalid_url(self) -> None:
        settings = Settings(gpustack_url="ftp://bad", gpustack_api_key="gsk-test")
        with self.assertRaises(ConfigError):
            validate_settings(settings)

    def test_validate_rejects_invalid_organization_id(self) -> None:
        for bad_org_id in ("", "0", "000", "abc", "²", "١٢", "-1"):
            with self.subTest(bad_org_id=bad_org_id):
                settings = Settings(
                    gpustack_url="https://gpustack.example.com",
                    gpustack_api_key="gsk-test",
                    gpustack_organization_id=bad_org_id,
                )
                with self.assertRaises(ConfigError):
                    validate_settings(settings)

    def test_gpustack_profile_env_precedence_and_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.toml"
            save_config_profile(
                profile="dev",
                settings=Settings("https://dev.example.com", "gsk-dev", "1"),
                make_default=True,
                path=config_path,
            )
            save_config_profile(
                profile="prod",
                settings=Settings("https://prod.example.com", "gsk-prod", "2"),
                make_default=False,
                path=config_path,
            )

            default_settings = load_settings(env={}, config_path=config_path)
            self.assertEqual(default_settings.profile, "dev")
            self.assertEqual(
                default_settings.sources["profile"], "config:default_profile"
            )

            env_settings = load_settings(
                env={"GPUSTACK_PROFILE": "prod"}, config_path=config_path
            )
            self.assertEqual(env_settings.profile, "prod")
            self.assertEqual(env_settings.gpustack_url, "https://prod.example.com")
            self.assertEqual(
                env_settings.sources["profile"], "environment:GPUSTACK_PROFILE"
            )

            arg_settings = load_settings(
                env={"GPUSTACK_PROFILE": "prod"},
                profile="dev",
                config_path=config_path,
            )
            self.assertEqual(arg_settings.profile, "dev")
            self.assertEqual(arg_settings.gpustack_url, "https://dev.example.com")
            self.assertEqual(arg_settings.sources["profile"], "argument:--profile")

            with self.assertRaises(ConfigError) as ctx:
                load_settings(
                    env={"GPUSTACK_PROFILE": "missing"}, config_path=config_path
                )
            self.assertEqual(ctx.exception.details["profile"], "missing")

    def test_delete_config_profile_updates_default_and_preserves_0600(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.toml"
            save_config_profile(
                profile="dev",
                settings=Settings("https://dev.example.com", "gsk-dev"),
                make_default=True,
                path=config_path,
            )
            save_config_profile(
                profile="staging",
                settings=Settings("https://staging.example.com", "gsk-staging"),
                make_default=False,
                path=config_path,
            )
            save_config_profile(
                profile="prod",
                settings=Settings("https://prod.example.com", "gsk-prod"),
                make_default=False,
                path=config_path,
            )

            # Deleting active default when >1 non-default profiles remain clears default_profile.
            after_default_delete = delete_config_profile("dev", path=config_path)
            self.assertIsNone(after_default_delete.default_profile)
            self.assertEqual(sorted(after_default_delete.profiles), ["prod", "staging"])
            self.assertEqual(S_IMODE(config_path.stat().st_mode), 0o600)

            # Deleting staging leaves prod; set prod default then delete last profile.
            after_staging_delete = delete_config_profile("staging", path=config_path)
            self.assertEqual(list(after_staging_delete.profiles), ["prod"])

            after_last = delete_config_profile("prod", path=config_path)
            self.assertEqual(after_last.profiles, {})
            self.assertIsNone(after_last.default_profile)
            self.assertEqual(S_IMODE(config_path.stat().st_mode), 0o600)

            # Missing profile raises ConfigError.
            with self.assertRaises(ConfigError):
                delete_config_profile("missing", path=config_path)

    def test_toml_string_escapes_ascii_control_characters(self) -> None:
        import tomllib

        raw = 'a\x00b\x07c\x08d\x0be\x0cf\x1bg\x7fh\ti\nj\rk\\l"m'
        rendered = f"value = {_toml_string(raw)}\n"
        self.assertEqual(tomllib.loads(rendered)["value"], raw)

    def test_state_category_dir_hardens_parent_root_and_rejects_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "state-root"
            plans = state_category_dir(
                "plans", env={"GPUSTACKCTL_STATE_DIR": str(root)}
            )
            self.assertEqual(S_IMODE(root.stat().st_mode), 0o700)
            self.assertEqual(S_IMODE(plans.stat().st_mode), 0o700)

            target = Path(tmpdir) / "outside"
            target.mkdir(mode=0o755)
            target.chmod(0o755)
            link = Path(tmpdir) / "linked-root"
            link.symlink_to(target, target_is_directory=True)
            with self.assertRaises(ConfigError):
                state_category_dir("plans", env={"GPUSTACKCTL_STATE_DIR": str(link)})
            self.assertEqual(S_IMODE(target.stat().st_mode), 0o755)

    def test_load_config_reads_file_once_with_credentials(self) -> None:
        from unittest.mock import patch

        from gpustack_ctl.core import config as config_module

        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.toml"
            save_config_profile(
                profile="dev",
                settings=Settings("https://dev.example.com", "gsk-secret"),
                path=config_path,
            )
            calls = []
            original = config_module._read_config_file

            def spy(path: Path):
                calls.append(path)
                return original(path)

            with patch.object(config_module, "_read_config_file", side_effect=spy):
                doc = load_config(path=config_path)
            self.assertEqual(doc.profiles["dev"].api_key, "gsk-secret")
            self.assertEqual(len(calls), 1)

    def test_load_config_checks_parent_before_opening_config_file(self) -> None:
        import os
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "real"
            target.mkdir(mode=0o700)
            (target / "config.toml").write_text(
                'default_profile = "dev"\n[profiles.dev]\nurl = "https://example.com"\n',
                encoding="utf-8",
            )
            linked = root / "linked"
            linked.symlink_to(target, target_is_directory=True)

            opened: list[str] = []
            real_open = os.open

            def spy_open(path, flags, *args, **kwargs):
                opened.append(str(path))
                return real_open(path, flags, *args, **kwargs)

            with patch("gpustack_ctl.core.config.os.open", side_effect=spy_open):
                with self.assertRaises(ConfigError) as ctx:
                    load_config(path=linked / "config.toml")
            self.assertEqual(ctx.exception.details["reason"], "unsafe_config_parent")
            self.assertEqual(opened, [str(linked)])

            shared = root / "shared"
            shared.mkdir(mode=0o777)
            shared.chmod(0o777)
            (shared / "config.toml").write_text(
                'default_profile = "dev"\n[profiles.dev]\nurl = "https://example.com"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError) as shared_ctx:
                load_config(path=shared / "config.toml")
            self.assertEqual(
                shared_ctx.exception.details["reason"], "unsafe_config_parent"
            )

    def test_save_config_profile_rejects_unsafe_parent_before_mkdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            real = root / "real"
            real.mkdir(mode=0o700)
            linked = root / "linked"
            linked.symlink_to(real, target_is_directory=True)

            with self.assertRaises(ConfigError) as ctx:
                save_config_profile(
                    profile="dev",
                    settings=Settings("https://dev.example.com", "gsk-secret"),
                    path=linked / "nested" / "config.toml",
                )
            self.assertEqual(ctx.exception.details["reason"], "unsafe_config_parent")
            self.assertFalse((real / "nested").exists())

            shared = root / "shared"
            shared.mkdir(mode=0o777)
            shared.chmod(0o777)
            with self.assertRaises(ConfigError) as shared_ctx:
                save_config_profile(
                    profile="dev",
                    settings=Settings("https://dev.example.com", "gsk-secret"),
                    path=shared / "nested" / "config.toml",
                )
            self.assertEqual(
                shared_ctx.exception.details["reason"], "unsafe_config_parent"
            )
            self.assertFalse((shared / "nested").exists())
            self.assertEqual(S_IMODE(shared.stat().st_mode), 0o777)

    def test_clear_config_key_raises_config_error_for_missing_profile(self) -> None:
        from gpustack_ctl.core.config import clear_config_key

        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.toml"
            save_config_profile(
                profile="dev",
                settings=Settings("https://dev.example.com", "gsk-secret"),
                path=config_path,
            )
            with self.assertRaises(ConfigError) as ctx:
                clear_config_key("missing", path=config_path)
            self.assertEqual(ctx.exception.details["profile"], "missing")

    def test_load_settings_unblocks_pure_env_overrides_on_0644_or_no_default(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "gpustackctl"
            config_dir.mkdir(mode=0o700)
            config_path = config_dir / "config.toml"
            config_path.write_text(
                "\n".join(
                    [
                        '[profiles."dev"]',
                        'url = "https://dev.example.com"',
                        'api_key = "gsk-file-secret"',
                        "",
                        '[profiles."prod"]',
                        'url = "https://prod.example.com"',
                        'api_key = "gsk-prod-secret"',
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            config_path.chmod(0o644)

            env_pair = {
                "GPUSTACK_URL": "https://env.example.com",
                "GPUSTACK_API_KEY": "gsk-env-secret",
            }
            settings = load_settings(env=env_pair, config_path=config_path)
            self.assertEqual(settings.gpustack_url, "https://env.example.com")
            self.assertEqual(settings.gpustack_api_key, "gsk-env-secret")
            self.assertIsNone(settings.profile)
            self.assertEqual(settings.sources["profile"], "unset")
            self.assertEqual(settings.sources["url"], "environment:GPUSTACK_URL")
            self.assertEqual(
                settings.sources["api_key"], "environment:GPUSTACK_API_KEY"
            )

            # Multi-profile config without default_profile also falls back cleanly.
            config_path.chmod(0o600)
            no_default_settings = load_settings(env=env_pair, config_path=config_path)
            self.assertEqual(
                no_default_settings.gpustack_url, "https://env.example.com"
            )
            self.assertIsNone(no_default_settings.profile)
            self.assertEqual(no_default_settings.sources["profile"], "unset")

            # Explicit profile or GPUSTACK_PROFILE still enforces strict checks.
            config_path.chmod(0o644)
            with self.assertRaises(ConfigError) as profile_ctx:
                load_settings(env=env_pair, profile="dev", config_path=config_path)
            self.assertEqual(
                profile_ctx.exception.details["reason"],
                "config_credentials_not_private",
            )
            with self.assertRaises(ConfigError) as env_profile_ctx:
                load_settings(
                    env={**env_pair, "GPUSTACK_PROFILE": "dev"},
                    config_path=config_path,
                )
            self.assertEqual(
                env_profile_ctx.exception.details["reason"],
                "config_credentials_not_private",
            )

            # Explicit document or missing GPUSTACK_API_KEY still runs strict checks.
            config_path.chmod(0o600)
            loaded_doc = load_config(path=config_path)
            with self.assertRaises(ConfigError):
                load_settings(env=env_pair, document=loaded_doc)

            single_profile_path = config_dir / "single.toml"
            single_profile_path.write_text(
                "\n".join(
                    [
                        'default_profile = "dev"',
                        '[profiles."dev"]',
                        'url = "https://dev.example.com"',
                        'api_key = "gsk-file-secret"',
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            single_profile_path.chmod(0o600)
            with self.assertRaises(ConfigError) as mismatch_ctx:
                load_settings(
                    env={"GPUSTACK_URL": "https://other.example.com"},
                    config_path=single_profile_path,
                )
            self.assertEqual(
                mismatch_ctx.exception.details["reason"],
                "credential_server_mismatch",
            )

    def test_load_config_reports_octal_mode_and_chmod_remediation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "gpustackctl"
            config_dir.mkdir(mode=0o700)
            config_path = config_dir / "config.toml"
            config_path.write_text(
                "\n".join(
                    [
                        'default_profile = "dev"',
                        '[profiles."dev"]',
                        'url = "https://dev.example.com"',
                        'api_key = "gsk-file-secret"',
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            for bad_mode, expected_octal in ((0o644, "0644"), (0o640, "0640")):
                with self.subTest(mode=expected_octal):
                    config_path.chmod(bad_mode)
                    with self.assertRaises(ConfigError) as ctx:
                        load_config(path=config_path)
                    self.assertEqual(
                        ctx.exception.details["reason"],
                        "config_credentials_not_private",
                    )
                    self.assertEqual(ctx.exception.details["mode"], expected_octal)
                    self.assertEqual(ctx.exception.details["path"], str(config_path))
                    self.assertTrue(
                        ctx.exception.message.startswith(
                            "Credential configuration must be private (0600), owned by this user, "
                            "with one link and a non-shared parent. Fix permissions before retrying."
                        )
                    )
                    self.assertIn(
                        f"Run 'chmod 600 {config_path}' before retrying.",
                        ctx.exception.message,
                    )
