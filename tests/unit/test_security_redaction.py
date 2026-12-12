"""Tests for file_input, log_scrubbing, and redaction security controls."""

from __future__ import annotations

import base64
import os
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.core import errors, file_input, log_scrubbing, redaction

_BAD = pytest.raises


def test_credential_file_and_k8s_mount(tmp_path: Path) -> None:
    cred = tmp_path / "tok.txt"
    cred.write_text("gsk-secret-123\n", encoding="utf-8")
    cred.chmod(0o600)
    assert file_input.read_credential(path=str(cred)) == "gsk-secret-123"
    assert file_input.read_credential() is None
    with patch("sys.stdin", StringIO("  stdin-tok \n")):
        assert file_input.read_credential(use_stdin=True) == "stdin-tok"

    with _BAD(errors.ArgumentError):
        file_input.read_credential(value="a", path=str(cred))
    for bad in ("", "has space", "a\nb", "x" * 9000):
        with _BAD(errors.ArgumentError):
            file_input.read_credential(value=bad)

    cred.chmod(0o644)
    tmp_path.chmod(0o777)
    with _BAD(errors.ArgumentError):
        file_input.read_credential(path=str(cred))
    tmp_path.chmod(0o755)

    k8s = tmp_path / "k8s"
    k8s.mkdir(mode=0o755)
    back = k8s / "..2026_01" / "sub"
    back.mkdir(parents=True, mode=0o755)
    tok = back / "token"
    tok.write_text("k8s-secret-token\n", encoding="utf-8")
    tok.chmod(0o444)
    (k8s / "..data").symlink_to("..2026_01")
    link = k8s / "token"
    link.symlink_to("..data/sub/token")
    assert file_input.read_credential(path=str(link)) == "k8s-secret-token"

    tok.chmod(0o644)
    with _BAD(errors.ArgumentError):
        file_input.read_credential(path=str(link))
    tok.chmod(0o444)
    k8s.chmod(0o777)
    with _BAD(errors.ArgumentError):
        file_input.read_credential(path=str(link))
    k8s.chmod(0o755)

    (k8s / "bad_link").symlink_to("/etc/passwd")
    (k8s / "..data").unlink()
    (k8s / "..data").symlink_to("..")
    for p_err in (k8s / "bad_link", link):
        with _BAD(errors.ArgumentError):
            file_input.read_credential(path=str(p_err))


def test_record_input_and_atomic_private_writes(tmp_path: Path) -> None:
    rec = tmp_path / "rec.json"
    rec.write_text('{"api_key": "gsk-123"}', encoding="utf-8")
    rec.chmod(0o644)
    raw, priv = file_input.read_record_bytes_with_privacy(rec)
    assert b"gsk-123" in raw and not priv
    with _BAD(errors.ValidationError) as exc:
        file_input.enforce_private_if_secret_bearing({"api_key": "gsk-123"}, rec, priv)
    assert exc.value.details["reason"] == "verification_record_not_private"
    with _BAD(errors.ValidationError):
        file_input.read_record_bytes(rec, require_private=True)
    rec.chmod(0o600)
    assert file_input.read_record_bytes(rec, require_private=True) == raw
    file_input.enforce_private_if_secret_bearing({"api_key": "gsk-123"}, rec, True)

    with _BAD(errors.ValidationError):
        file_input.read_record_or_stdin_bytes("-", allow_stdin=False)
    with patch("sys.stdin", StringIO('{"ok": true}')):
        assert file_input.read_record_or_stdin_bytes("-") == b'{"ok": true}'
    with patch("sys.stdin", StringIO("0123456789")), _BAD(ValueError):
        file_input.read_stdin_bytes(max_bytes=4)

    dest = tmp_path / "out" / "plan.json"
    file_input.write_private_file_atomic(dest, '{"v":1}')
    assert dest.read_text() == '{"v":1}' and (os.stat(dest).st_mode & 0o777) == 0o600
    with _BAD(errors.ValidationError) as ex2:
        file_input.write_private_file_atomic(dest, '{"v":2}')
    assert ex2.value.details["reason"] == "destination_exists"
    file_input.overwrite_private_file_atomic(dest, b'{"v":3}', sync_parent=True)
    assert dest.read_bytes() == b'{"v":3}'

    for p_bad in ("-", ""):
        with _BAD(errors.ValidationError):
            file_input.write_private_file_atomic(p_bad, "x")
    with _BAD(RuntimeError):
        with file_input.reserve_private_file(tmp_path / "aborted.json") as res:
            res.stream.write(b"partial")
            raise RuntimeError("abort")
    assert not (tmp_path / "aborted.json").exists()

    slink = tmp_path / "symdir"
    slink.symlink_to(tmp_path)
    for bad_out in (
        tmp_path / "no_parent" / "f.json",
        slink / "f.json",
        rec / "child.json",
    ):
        kw = {"create_parents": False} if "no_parent" in str(bad_out) else {}
        with _BAD(errors.ValidationError):
            file_input.write_private_file_atomic(bad_out, "x", **kw)
    with _BAD(errors.ValidationError):
        file_input.overwrite_private_file_atomic(tmp_path / "missing" / "f", "x")

    with _BAD(IsADirectoryError):
        file_input.read_record_bytes(tmp_path)
    big_f = tmp_path / "big.txt"
    big_f.write_bytes(b"a" * 20)
    big_f.chmod(0o600)
    with _BAD(ValueError):
        file_input.read_record_bytes(big_f, max_bytes=10)
    with patch("sys.stdin") as fake_tty, _BAD(ValueError):
        fake_tty.isatty.return_value = True
        file_input.read_stdin_bytes()
    k8s = tmp_path / "k8s_bad"
    k8s.mkdir(mode=0o755)
    (k8s / "..data").write_text("not-symlink", encoding="utf-8")
    (k8s / "tok").symlink_to("..data/tok")
    with _BAD(errors.ArgumentError):
        file_input.read_credential(path=str(k8s / "tok"))


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("api_key", True),
        ("clientSecret", True),
        ("session_id", True),
        ("sessionKeys", False),
        ("session_affinity", False),
        ("max_tokens", False),
        ("completion_tokens", False),
        ("hf_token", True),
        ("tls.private_key", True),
        ("replicas", False),
    ],
)
def test_sensitive_field_classification(key: str, expected: bool) -> None:
    assert redaction.is_sensitive_field(key) is expected


def test_redaction_and_scrubbing() -> None:
    assert redaction.is_sensitive_label_key("auth.kubernetes.io/secret")
    assert redaction.scan_flag_rhs_span('--token="abc" next', 8) == (13, "abc")
    rkl = redaction.redact_kv_or_comma_list('"user=ok,password=pw"')[0]
    assert rkl == '"user=ok,password=[REDACTED]"'
    assert redaction.has_credential_arguments(["--api-key", "gsk-secret"])
    assert redaction.has_credential_arguments(["--env", "API_KEY=123"])
    assert not redaction.has_credential_arguments(["--max-model-len", "8192"])
    assert redaction.has_inline_auth_scheme("Authorization: Bearer tok123")
    assert redaction.has_credential_url("https://user:pass@gpu.example/v2")
    assert not redaction.has_credential_url(
        "https://gpu.example/v2", include_query=False
    )

    basic = base64.b64encode(b"alice:secret").decode()
    for obj in (
        {"api_tokens": ["gsk-1"]},
        {"files": {"cert.pem": "abc"}},
        {"files": {"cfg.txt": "-----BEGIN PRIVATE KEY-----\n"}},
        {"args": [f"Authorization: Basic {basic}"]},
        {"env": {"TOKEN": "x"}},
        {"notes": "Bearer realtokenvalue"},
        {"args": ["--env", "FOO=1,", "API_KEY=sec"]},
        {"files": {"cfg.json": '{"password":"p"}'}},
        {"files": {"env.conf": "TOKEN=abc\n"}},
        {"api_tokens": {"input": "raw"}},
    ):
        assert redaction.object_contains_secrets(obj), obj
    assert not redaction.object_contains_secrets(
        {"name": "demo", "notes": "Bearer is a word"}
    )

    pl = {
        "api_key": "raw",
        "api_tokens": [{"input": "raw", "hash": "abc"}],
        "files": {"key.pem": "x", "ok.txt": "hello"},
        "parameters": {"secret_p": "1", "ok_p": "2", "bad": "--api-key=secret"},
        "cache_config": {"env": {"SECRET_ENV": "x", "LOG_LEVEL": "info"}},
        "env": {"SECRET_ENV": "x", "LOG_LEVEL": "info"},
        "command": ["--api-key=abc"],
        "credential_source": "env",
    }
    cleaned = redaction.redact_sensitive_fields(pl, preserve_keys={"credential_source"})
    assert "api_key" not in cleaned and cleaned["credential_source"] == "env"
    assert cleaned["api_tokens"] == [{"hash": "abc"}]
    assert cleaned["files"] == {"ok.txt": "hello"}
    assert cleaned["parameters"] == {"ok_p": "2"}
    assert cleaned["cache_config"] == {"env": {"LOG_LEVEL": "info"}}
    tok_d = redaction.redact_sensitive_fields(
        {"api_tokens": {"input": "x", "hash": "h"}}
    )
    assert tok_d["api_tokens"] == {"hash": "h"}
    arg_o = redaction.redact_sensitive_fields(
        {"api_key": "keep", "args": ["--token", "sec"]}, argument_fields_only=True
    )
    assert arg_o == {"api_key": "keep"}

    err = redaction.redact_error_payload(
        {
            "message": "Authorization: Bearer s3cr3t at https://u:p@gpu.example/v2?x=1",
            "api_key": "k",
            "data": "https://gpu.example/v2",
        }
    )
    assert "s3cr3t" not in str(err) and "u:p" not in str(err) and "api_key" not in err
    dig = redaction.redact_error_payload("Authorization: Digest username=a, response=b")
    assert dig == "[REDACTED_CREDENTIAL]"

    raw_s = '{"api_key":"abc"} --token=secret --header="x=1,password=pw" https://u:p@h/x Authorization: Bearer xyz'
    scrubbed = redaction.scrub_log_text(raw_s, preserve_url_locations=False)
    assert all(s not in scrubbed for s in ("abc", "secret", "pw", "u:p", "xyz"))
    for raw_t, exp_t in (
        ("api_key: sk-live-abcdef123456", "api_key: [REDACTED]"),
        ("token: topsecret123", "token: [REDACTED]"),
        ("password = hunter2supersecret", "password = [REDACTED]"),
        ("warning: api_key: foo:bar:baz", "warning: api_key: [REDACTED]"),
        ("x api_key=topsecret123", "x api_key=[REDACTED]"),
        ("token: is expired", "token: is expired"),
        ("token: count", "token: count"),
        ("image: vllm:latest", "image: vllm:latest"),
        ("url: https://gpu.example", "url: https://gpu.example"),
    ):
        assert redaction.scrub_log_text(raw_t) == exp_t
    assert (
        redaction.scrub_log_text(
            "url: https://gpu.example/v2", preserve_url_locations=True
        )
        == "url: https://gpu.example/v2"
    )
    for sv in ("opaque-credential-12345", 12345):
        assert redaction.redact_sensitive_fields({"api_tokens": sv}) == {}
        assert redaction.redact_error_payload({"details": {"api_tokens": sv}}) == {}
        assert redaction.object_contains_secrets({"api_tokens": sv}) is True
    assert len(redaction._ST) == 19
    assert len(redaction._KP) == 5 and len(redaction._FP) == 9
    pub = redaction.scrub_public_text("see https://gpu.example/v2 Bearer secret")
    assert pub == "see https://gpu.example/v2 [REDACTED_CREDENTIAL]"
    assert redaction.public_text_or_none("  ") is None
    assert redaction.public_text_or_none("Bearer mytok") == "[REDACTED_CREDENTIAL]"


def test_log_fragments_and_rolling_scrubbing() -> None:
    class _Resp:
        def __init__(self, chunks):
            self._c = chunks

        def iter_text(self):
            yield from self._c

    frags = list(log_scrubbing.log_fragments(_Resp(["line1\r", "\nline2\n", "tail"])))
    assert frags == ["line1\r\n", "line2\n", "tail"]
    big = ('"tok ' + "a " * 32000 + 'end" ') + ("Authorization: Bearer " + ("z" * 4000))
    big_frags = list(log_scrubbing.log_fragments(_Resp([big])))
    assert len(big_frags) >= 2 and "".join(big_frags) == big

    class _FailResp:
        def iter_text(self):
            yield "partial"
            raise httpx.ReadError("drop")

    out: list[str] = []
    with _BAD(httpx.ReadError):
        for f in log_scrubbing.log_fragments(_FailResp()):
            out.append(f)
    assert out == ["partial"]

    scrubbed = "".join(
        log_scrubbing.scrub_log_fragments(
            ["", "Bearer ", "mysecret123\n", "ok ", "next " * 150]
        )
    )
    assert "mysecret123" not in scrubbed and "[REDACTED_CREDENTIAL]" in scrubbed


def test_agent_ux_redaction_precision_and_file_error_details(tmp_path: Path) -> None:
    for ml_key in (
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "token_id",
        "token_type_ids",
        "token_healing",
        "session_cache",
    ):
        assert not redaction.is_sensitive_field(ml_key), ml_key
    assert not redaction.has_credential_arguments(
        ["--bos-token-id", "1", "--token-healing"]
    )
    assert (
        redaction.scrub_log_text("token_type_ids: [0, 1]") == "token_type_ids: [0, 1]"
    )

    for line in (
        "ValueError: HuggingFace token missing or invalid",
        "Token generation failed: CUDA out of memory",
        "Basic model loading took 12.3s",
        "Digest mismatch for shard weights",
        "ERROR: token classification head failed",
    ):
        assert redaction.scrub_log_text(line) == line, line

    b64 = base64.b64encode(b"alice:secret").decode()
    assert redaction.scrub_log_text("Token gsk-secret123") == "[REDACTED_CREDENTIAL]"
    assert (
        redaction.scrub_log_text("ERROR upstream rejected Token abc123def456")
        == "ERROR upstream rejected [REDACTED_CREDENTIAL]"
    )
    assert redaction.scrub_log_text("Token AbCdEfGhIjKl") == "[REDACTED_CREDENTIAL]"
    assert redaction.scrub_log_text("Token deadbeef12345678") == "[REDACTED_CREDENTIAL]"
    assert (
        redaction.scrub_log_text("Token deadbeef_deadbeef") == "[REDACTED_CREDENTIAL]"
    )
    assert redaction.has_inline_auth_scheme("Token abc123def456") is True
    assert redaction.redact_url_credentials("Token abc123def456") == (
        "[REDACTED_CREDENTIAL]"
    )
    assert redaction.redact_error_payload(
        {"message": "ERROR upstream rejected Token abc123def456"}
    ) == {"message": "ERROR upstream rejected [REDACTED_CREDENTIAL]"}
    assert redaction.object_contains_secrets(
        {"notes": "ERROR upstream rejected Token abc123def456"}
    )
    for ml_line in (
        "token cross-attention failed",
        "token self-regularization failed",
        "token 151645",
        "token bfloat16",
        "token float16",
        "token float32",
        "token uint32",
        "token fp8",
        "token is invalid",
    ):
        assert redaction.scrub_log_text(ml_line) == ml_line, ml_line
        assert not redaction.has_inline_auth_scheme(ml_line), ml_line
    assert redaction.scrub_log_text(f"Basic {b64}") == "[REDACTED_CREDENTIAL]"
    assert (
        redaction.scrub_log_text(
            "GET https://huggingface.co/Qwen/Qwen4/resolve/main/config.json?sig=1 401"
        )
        == "GET https://huggingface.co 401"
    )
    assert (
        redaction.scrub_log_text(
            "GET https://huggingface.co/Qwen/Qwen4/resolve/main/config.json?sig=1 401",
            preserve_url_locations=True,
        )
        == "GET https://huggingface.co/Qwen/Qwen4/resolve/main/config.json 401"
    )

    bad_cred = tmp_path / "open.key"
    bad_cred.write_text("k\n", encoding="utf-8")
    bad_cred.chmod(0o644)
    with _BAD(errors.ArgumentError) as cred_exc:
        file_input.read_credential(path=str(bad_cred))
    assert cred_exc.value.details["path"] == str(bad_cred)
    assert cred_exc.value.details["cause"] == "unsafe_permissions"
    assert cred_exc.value.details["mode"] == "0o644"
    assert "chmod 600" in cred_exc.value.details["suggested_commands"][0]

    with _BAD(errors.ValidationError) as rec_exc:
        file_input.read_record_bytes_with_privacy(bad_cred, require_private=True)
    assert rec_exc.value.details["path"] == str(bad_cred)
    assert rec_exc.value.details["mode"] == "0o644"
    assert "chmod 600" in rec_exc.value.details["suggested_commands"][0]

    prov = redaction.redact_error_payload(
        {"details": {"inference_api_key_file": "/tmp/inf.key", "api_key": "sec"}}
    )
    assert prov["details"] == {"inference_api_key_file": "/tmp/inf.key"}

    mixed = redaction.redact_sensitive_fields(
        {
            "Args": ["--api-key=secret123", "--model=qwen"],
            "API_Tokens": [{"Input": "raw-tok", "sha256": "abc123"}],
            "Files": {"secret.pem": "CERT-DATA", "readme.txt": "safe"},
            "Parameters": {"Command": "--token=sk-secret-123"},
        }
    )
    assert "Args" not in mixed
    assert mixed["API_Tokens"] == [{"sha256": "abc123"}]
    assert "secret.pem" not in mixed["Files"]
    assert mixed["Files"] == {"readme.txt": "safe"}
    assert "Command" not in mixed.get("Parameters", {})

    for ctrl in ("bad\nname.key", "bad\rname.key", "bad\x00name.key"):
        with (
            _BAD(errors.ValidationError) as pf_exc,
            file_input.reserve_private_file(tmp_path / ctrl),
        ):
            pass
        assert pf_exc.value.details["reason"] == "invalid_output_path"
        assert not (tmp_path / "bad").exists()


def test_prose_flag_scrubbing_camelcase_redaction_and_broken_k8s_data(
    tmp_path: Path,
) -> None:
    for msg in (
        "configure requires explicit connection inputs with --no-input or outside a TTY; use --api-key-file or --api-key-stdin for the key.",
        "Cannot reuse saved management API key for a different GPUStack Server URL; provide --api-key-file or --api-key-stdin.",
        "gpustackctl models runtime verify --plan-file PLAN --apply-result-file RECEIPT --api-key-file KEYFILE",
        "pass --inference-api-key-file /tmp/inf.key and --api-key-file /tmp/mgmt.key",
        "Flag --token is required when --api-key for prod is unset",
    ):
        assert redaction.scrub_log_text(msg) == msg
        assert redaction.redact_error_payload({"message": msg}) == {"message": msg}

    assert (
        redaction.scrub_log_text("--api-key-stdin foo --api-key secret123")
        == "--api-key-stdin foo --api-key [REDACTED]"
    )
    assert (
        redaction.scrub_log_text("--api-key-file /tmp/k.pem Bearer tok123")
        == "--api-key-file /tmp/k.pem [REDACTED_CREDENTIAL]"
    )
    assert redaction.scrub_log_text("--token=for") == "--token=[REDACTED]"
    assert redaction.scrub_log_text('--token "for"') == "--token [REDACTED]"

    cam_params = {
        "parameters": {"clientSecret": "RAW", "sessionKeys": ["k"], "maxTokens": 64}
    }
    assert redaction.redact_sensitive_fields(cam_params) == {
        "parameters": {"sessionKeys": ["k"], "maxTokens": 64}
    }
    assert "RAW" not in str(
        redaction.redact_error_payload(
            {"details": {"parameters": {"clientSecret": "RAW"}}}
        )
    )
    assert redaction.redact_sensitive_fields({"apiTokens": "raw"}) == {}
    assert redaction.redact_sensitive_fields({"apiTokens": ["raw"]}) == {
        "apiTokens": []
    }
    assert redaction.redact_sensitive_fields(
        {"apiTokens": [{"input": "raw", "hash": "h"}]}
    ) == {"apiTokens": [{"hash": "h"}]}
    assert redaction.redact_sensitive_fields(
        {"cacheConfig": {"Env": {"FOO": "API_KEY=pw", "LOG_LEVEL": "info"}}}
    ) == {"cacheConfig": {"Env": {"LOG_LEVEL": "info"}}}
    assert (
        redaction.redact_sensitive_fields(
            {"cacheConfig": {"ENV": {"FOO": "PASSWORD=pw"}}}
        )
        == {}
    )
    assert (
        redaction.redact_sensitive_fields(
            {"cacheConfig": {"ENV": ["--api-key=secret"]}}
        )
        == {}
    )

    k8s_missing = tmp_path / "k8s_missing"
    k8s_missing.mkdir(mode=0o755)
    (k8s_missing / "token").symlink_to("..data/token")
    with _BAD(errors.ValidationError) as exc_m:
        file_input.read_credential_file_bytes(k8s_missing / "token")
    assert exc_m.value.details["reason"] == "credential_input_invalid"
    assert exc_m.value.details["cause"] == "missing_file"

    (k8s_missing / "..data").symlink_to("..2026_missing")
    with _BAD(errors.ValidationError) as exc_d:
        file_input.read_credential_file_bytes(k8s_missing / "token")
    assert exc_d.value.details["reason"] == "credential_input_invalid"
    assert exc_d.value.details["cause"] == "missing_file"
    with _BAD(errors.ArgumentError) as exc_rc:
        file_input.read_credential(path=str(k8s_missing / "token"))
    assert exc_rc.value.details["cause"] == "missing_file"


def test_url_path_redaction_and_inline_auth_fail_closed() -> None:
    assert len(redaction._ST) == 19
    assert redaction.TOKEN_PREFIXES == redaction._TP_T
    assert isinstance(redaction.TOKEN_PREFIXES, tuple)
    assert {"hf_", "sk-", "gsk-", "akia"} <= set(redaction.TOKEN_PREFIXES)

    # Default (preserve_locations=False) strips URL paths down to origin.
    assert (
        redaction.redact_url_credentials(
            "https://gpu.example:8443/v2/models/123?sig=1#frag"
        )
        == "https://gpu.example:8443"
    )
    assert (
        redaction.redact_url_credentials("https://u:p@gpu.example/v2/secret/path?a=1")
        == "https://gpu.example"
    )
    assert redaction.redact_error_payload(
        {"message": "GET https://gpu.example/v2/models/123 401"}
    ) == {"message": "GET https://gpu.example 401"}

    # preserve_locations=True keeps clean paths (stripping query/fragment)
    # and strips paths containing secret indicators down to origin.
    assert (
        redaction.redact_url_credentials(
            "https://huggingface.co/Qwen/Qwen4/resolve/main/config.json?sig=1#top",
            preserve_locations=True,
        )
        == "https://huggingface.co/Qwen/Qwen4/resolve/main/config.json"
    )
    assert (
        redaction.redact_url_credentials(
            "https://u:p@gpu.example/v2",
            preserve_locations=True,
        )
        == "[REDACTED_URL]"
    )
    for secret_url, expected_origin in (
        ("https://api.example/v1/hf_abc123456789/model", "https://api.example"),
        ("https://api.example/v1/sk-live123456", "https://api.example"),
        (("https://api.example/v1/AK" + "IAIOSFODNN7EXAMPLE"), "https://api.example"),
        (
            (
                "https://hooks.slack.com/services/"
                + "T00000000/B00000000/XXXXXXXXXXXXXXXX"
            ),
            "https://hooks.slack.com",
        ),
        (
            ("https://discord.com/api/webhooks/" + "123456789/secret-hook"),
            "https://discord.com",
        ),
        (
            (
                "https://api.telegram.org/bot"
                + "123456789:AAHdqTcvCH1vGWJxf/sendMessage"
            ),
            "https://api.telegram.org",
        ),
        ("https://vault.example/v1/token/abc123", "https://vault.example"),
        ("https://vault.example/v1/secret/data/db", "https://vault.example"),
        ("https://files.example/certs/server.key", "https://files.example"),
        ("https://files.example/certs/server.pem", "https://files.example"),
        ("https://files.example/certs/store.p12", "https://files.example"),
        ("https://files.example/certs/store.pfx", "https://files.example"),
        ("https://files.example/vault/db.kdbx", "https://files.example"),
        ("https://files.example/home/.netrc", "https://files.example"),
        ("https://files.example/auth/.htpasswd", "https://files.example"),
    ):
        assert (
            redaction.redact_url_credentials(secret_url, preserve_locations=True)
            == expected_origin
        ), secret_url
        assert (
            redaction.scrub_log_text(secret_url, preserve_url_locations=True)
            == expected_origin
        ), secret_url
        assert redaction.scrub_public_text(secret_url) == expected_origin, secret_url

    # (a) Standalone Basic/Token/Digest values fail closed.
    for standalone in (
        "Token mysecrettoken",
        "Basic synthetic-auth-value",
        "Token synthetic-auth-value",
        "Digest synthetic-auth-value",
        "Basic adminpass",
    ):
        assert redaction.scrub_log_text(standalone) == "[REDACTED_CREDENTIAL]", (
            standalone
        )
        assert (
            redaction.redact_url_credentials(standalone) == "[REDACTED_CREDENTIAL]"
        ), standalone
        assert redaction.has_inline_auth_scheme(standalone) is True, standalone
        assert redaction.object_contains_secrets({"notes": standalone}) is True, (
            standalone
        )

    # Stopwords and redaction markers are not redacted.
    for safe_auth in (
        "Token missing",
        "Token invalid",
        "Token expired",
        "Token is",
        "Token count",
        "Basic [REDACTED]",
        "Token [REDACTED_CREDENTIAL]",
        "401 Token expired",
        "403 Token invalid",
    ):
        assert redaction.scrub_log_text(safe_auth) == safe_auth, safe_auth
        assert not redaction.has_inline_auth_scheme(safe_auth), safe_auth

    # (b) HTTP auth / error markers fail closed.
    for raw_line, expected_line in (
        ("401 Basic adminpass", "401 [REDACTED_CREDENTIAL]"),
        ("403 Token mysecrettoken", "403 [REDACTED_CREDENTIAL]"),
        ("WWW-Authenticate: Basic myrealm", "WWW-Authenticate: [REDACTED_CREDENTIAL]"),
        ("--header Basic adminpass", "--header [REDACTED_CREDENTIAL]"),
        (
            "ERROR upstream rejected Basic adminpass",
            "ERROR upstream rejected [REDACTED_CREDENTIAL]",
        ),
        (
            "ERROR upstream rejected Digest opaqueval",
            "ERROR upstream rejected [REDACTED_CREDENTIAL]",
        ),
        (
            "Proxy-Authorization: Digest opaqueval",
            "[REDACTED_CREDENTIAL]",
        ),
    ):
        assert redaction.scrub_log_text(raw_line) == expected_line, raw_line
        assert redaction.has_inline_auth_scheme(raw_line) is True, raw_line

    # (c) Structured argument/env/header carriers detect and scrub secrets.
    for carrier_obj in (
        {"arguments": ["--header", "Basic adminpass"]},
        {"arguments": ["--header", "token mysecrettoken"]},
        {"arguments": ["--header", "Digest opaqueval"]},
        {"cache_config": {"env": {"BASIC_HEADER": "Basic env-secret-4"}}},
        {"cache_config": {"env": {"TOKEN_HEADER": "Token env-secret-4"}}},
        {"cache_config": {"env": {"DIGEST_HEADER": "Digest env-secret-4"}}},
    ):
        assert redaction.object_contains_secrets(carrier_obj) is True, carrier_obj
        assert redaction.redact_sensitive_fields(carrier_obj) == {}, carrier_obj

    # ML prose with sentence-initial Basic/Token/Digest + prose nouns stays unredacted.
    for prose_line in (
        "Token generation failed: CUDA out of memory",
        "Token throughput dropped to 10 tok/s",
        "Token latency exceeded budget",
        "Basic model loading took 12.3s",
        "Basic check completed successfully",
        "Digest mismatch for shard weights",
        "Digest cache warmed in 1.2s",
    ):
        assert redaction.scrub_log_text(prose_line) == prose_line, prose_line
        assert not redaction.has_inline_auth_scheme(prose_line), prose_line
        assert not redaction.object_contains_secrets({"notes": prose_line}), prose_line


def test_bare_auth_prose_precision_and_url_auth_edge_cases() -> None:
    # P1-R1: Prose phrases, ML dtypes, and lowercase carrier values must not false-positive.
    for prose_line in (
        "Using basic scheduler",
        "Verified shard digest successfully",
        "Token embeddings initialized",
        "INFO worker-1 Token embeddings initialized",
        "token float8_e4m3fn",
        "token float8_e5m2",
        "token fp8_e4m3",
        "token bf16",
        "token int4",
        "token uint8",
        "Basic check.",
        '{"mode": "basic mode"}',
        "python3 -m srv --mode 'basic server'",
    ):
        assert redaction.scrub_log_text(prose_line) == prose_line, prose_line
        assert not redaction.has_inline_auth_scheme(prose_line), prose_line
        assert not redaction.object_contains_secrets({"notes": prose_line}), prose_line

    assert not redaction.object_contains_secrets({"mode": "basic mode"})
    assert not redaction.object_contains_secrets({"LOG_STYLE": "basic format"})
    assert not redaction.object_contains_secrets(
        {"cache_config": {"env": {"LOG_STYLE": "basic format"}}}
    )
    assert redaction.redact_sensitive_fields(
        {"cache_config": {"env": {"LOG_STYLE": "basic format"}}}
    ) == {"cache_config": {"env": {"LOG_STYLE": "basic format"}}}
    assert not redaction.has_credential_arguments(
        "python3 -m srv --mode 'basic server'"
    )
    assert not redaction.object_contains_secrets(
        {"command": "python3 -m srv --mode 'basic server'"}
    )
    assert not redaction.object_contains_secrets(
        {"arguments": ["--mode", "basic custom"]}
    )

    # P1-9: Trailing punctuation on URLs is preserved outside redaction.
    assert (
        redaction.redact_url_credentials(
            "(https://files.example/certs/server.pem)", preserve_locations=True
        )
        == "(https://files.example)"
    )
    assert (
        redaction.redact_url_credentials(
            "fetch https://files.example/home/.netrc.", preserve_locations=True
        )
        == "fetch https://files.example."
    )
    assert (
        redaction.scrub_log_text(
            "(https://files.example/certs/server.pem)", preserve_url_locations=True
        )
        == "(https://files.example)"
    )
    assert (
        redaction.scrub_public_text("fetch https://files.example/home/.netrc.")
        == "fetch https://files.example."
    )
    assert (
        redaction.redact_url_credentials(
            "https://en.wikipedia.org/wiki/Foo_(bar)", preserve_locations=True
        )
        == "https://en.wikipedia.org/wiki/Foo_(bar)"
    )
    assert (
        redaction.redact_url_credentials(
            "(https://en.wikipedia.org/wiki/Foo_(bar)).", preserve_locations=True
        )
        == "(https://en.wikipedia.org/wiki/Foo_(bar))."
    )
    assert redaction.has_credential_url(
        "(https://files.example/certs/server.pem)", include_query=False
    )

    # P1-9: Percent-encoded and case-insensitive secret URL paths.
    for encoded_url, expected_origin in (
        ("https://vault.example/v1/%74oken/abc123", "https://vault.example"),
        ("https://vault.example/v1/%2573ecret/data/db", "https://vault.example"),
        ("https://vault.example/v1/TOKENS/abc123", "https://vault.example"),
        ("https://vault.example/v1/SECRETS/data/db", "https://vault.example"),
        ("https://files.example/certs/server%2epem", "https://files.example"),
        (
            (
                "https://hooks.slack.com/services/"
                + "t00000000/b00000000/xxxxxxxxxxxxxxxx"
            ),
            "https://hooks.slack.com",
        ),
        (
            ("https://api.telegram.org/bot" + "123456%3AAAHdqTcvCH1vGWJxf/sendMessage"),
            "https://api.telegram.org",
        ),
    ):
        assert (
            redaction.redact_url_credentials(encoded_url, preserve_locations=True)
            == expected_origin
        ), encoded_url
        assert redaction.has_credential_url(encoded_url, include_query=False), (
            encoded_url
        )

    # P1-9: has_credential_url detects secret-bearing paths in objects and arguments.
    assert redaction.object_contains_secrets(
        {
            "hook": (
                "https://api.telegram.org/bot" + "123456:AAHdqTcvCH1vGWJxf/sendMessage"
            )
        }
    )
    assert (
        redaction.redact_sensitive_fields(
            {
                "arguments": [
                    (
                        "--webhook=https://hooks.slack.com/services/"
                        + "T000/B000/secret-hook"
                    )
                ]
            }
        )
        == {}
    )

    # P1-9: Extended auth context (-H, header, *auth*:=), colon-form schemes, multi-part Digest.
    for raw_line, expected_line in (
        (
            'curl -H "X-Custom-Auth: token hunter2"',
            'curl -H "X-Custom-Auth: [REDACTED_CREDENTIAL]"',
        ),
        (
            "X-Custom-Auth: token hunter2",
            "X-Custom-Auth: [REDACTED_CREDENTIAL]",
        ),
        ("header: Basic mypass", "header: [REDACTED_CREDENTIAL]"),
        ('-H "Basic mypass"', '-H "[REDACTED_CREDENTIAL]"'),
        ("Basic: dXNlcjpwYXNz", "[REDACTED_CREDENTIAL]"),
        ("Bearer: tok123", "[REDACTED_CREDENTIAL]"),
        ("Token: mysecret", "[REDACTED_CREDENTIAL]"),
        ("Authorization: Digest opaque1, opaque2", "[REDACTED_CREDENTIAL]"),
        ("Proxy-Authorization: Digest opaque1, opaque2", "[REDACTED_CREDENTIAL]"),
        ("Authorization: Digest username=a, opaque2", "[REDACTED_CREDENTIAL]"),
    ):
        assert redaction.scrub_log_text(raw_line) == expected_line, raw_line
        assert redaction.redact_url_credentials(raw_line) == expected_line, raw_line
        assert redaction.has_inline_auth_scheme(raw_line) is True, raw_line

    assert (
        redaction.redact_error_payload("Authorization: Digest opaque1, opaque2")
        == "[REDACTED_CREDENTIAL]"
    )
    assert redaction.object_contains_secrets({"notes": "Basic: dXNlcjpwYXNz"}) is True
    assert (
        redaction.scrub_log_text("Basic: [REDACTED_CREDENTIAL]")
        == "Basic: [REDACTED_CREDENTIAL]"
    )


def test_split_stream_scrubbing_token_values_tight_colon_and_model_slugs() -> None:
    from types import SimpleNamespace

    from tests.unit.fakes import FakeGPUStackService, invoke_cli

    # 1. Cross-64KiB hard split never leaks trailing secret bytes (bare and quoted)
    long_line = "Authorization: Bearer " + "x" * 66000 + "DEMO_ONLY\n"
    resp = SimpleNamespace(
        iter_text=lambda: iter([long_line[:65536], long_line[65536:]])
    )
    streamed = "".join(
        log_scrubbing.scrub_log_fragments(log_scrubbing.log_fragments(resp))
    )
    assert "DEMO_ONLY" not in streamed
    assert streamed.endswith("\n")

    quoted_line = 'api_key="' + "x" * 66000 + 'DEMO_ONLY" trailing=ok\n'
    resp_q = SimpleNamespace(
        iter_text=lambda: iter([quoted_line[:65536], quoted_line[65536:]])
    )
    streamed_q = "".join(
        log_scrubbing.scrub_log_fragments(log_scrubbing.log_fragments(resp_q))
    )
    assert "DEMO_ONLY" not in streamed_q
    assert "trailing=ok" in streamed_q

    # 2. Token-prefix value redaction under non-sensitive keys (models status & confirm)
    secret = "hf_" + "demo0123456789"
    s = FakeGPUStackService()
    s.models[10].update(local_path="/models/demo", env={"APP_CONFIG": secret})
    rc_st, raw_st, _, _ = invoke_cli(["models", "status", "--id", "10"], service=s)
    assert rc_st == 0 and secret not in raw_st
    rc_cf, raw_cf, _, _ = invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--set-env",
            f"APP_CONFIG={secret}",
            "--no-input",
        ]
    )
    assert rc_cf == 6 and secret not in raw_cf

    # 3. Tight-colon HTTP auth header scrubbed in log text and error/pretty output
    assert "DEMO_ONLY" not in redaction.scrub_log_text(
        "curl -H X-API-Key:DEMO_ONLY https://example.invalid"
    )
    rc_p, out_p, err_p, _ = invoke_cli(
        [
            "--output",
            "pretty",
            "capabilities",
            "--local",
            "https://u:DEMO_ONLY@example.invalid/v2",
        ]
    )
    assert rc_p == 2 and "DEMO_ONLY" not in (out_p + err_p)

    # 4. Fine-grained format guard preserves benign model/cluster identifiers
    for benign in (
        "hf_internal_testing_model",
        "sk-model-v2-large",
        "asiapacific-cluster-01",
    ):
        assert redaction.is_secret_token_value(benign) is False, benign
        assert redaction.scrub_log_text(f"model={benign}") == f"model={benign}"
        assert redaction.redact_sensitive_fields({"name": benign}) == {"name": benign}
    for tok in (
        "AK" + "IAIOSFODNN7EXAMPLE",
        "AS" + "IAIOSFODNN7EXAMPLE",
        "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0.sigPart999",
    ):
        assert redaction.is_secret_token_value(tok) is True
        assert tok not in redaction.scrub_log_text(f"leak {tok} end")
