from __future__ import annotations

import sys
import unittest
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.core.redaction import (
    is_sensitive_field,
    redact_error_payload,
    redact_sensitive_fields,
    redact_url_credentials,
)
from gpustack_ctl.core.value_utils import (
    get_field,
    header_value,
    int_or_none,
    jsonable,
    string_or_none,
)


class _Backend(Enum):
    VLLM = "vllm"


class _Payload:
    def __init__(self) -> None:
        self.name = "qwen-main"


class _ModelDumpPayload:
    def model_dump(self, mode: str = "json") -> dict[str, object]:
        return {
            "backend": _Backend.VLLM,
            "created_at": datetime(2026, 5, 20, tzinfo=UTC),
        }


class ValueUtilsTests(unittest.TestCase):
    def test_get_field_supports_dict_object_and_default(self) -> None:
        self.assertEqual(get_field({"name": "qwen"}, "name"), "qwen")
        self.assertEqual(get_field(_Payload(), "name"), "qwen-main")
        self.assertEqual(get_field(None, "name", "fallback"), "fallback")

    def test_int_or_none_respects_strict_and_coerce_modes(self) -> None:
        self.assertEqual(int_or_none(12), 12)
        self.assertEqual(int_or_none("12"), None)
        self.assertEqual(int_or_none("12", coerce=True), 12)
        self.assertEqual(int_or_none("-12", coerce=True), -12)
        self.assertEqual(int_or_none(True, coerce=True), None)
        self.assertIsNone(int_or_none("--1", coerce=True))
        self.assertIsNone(int_or_none("-", coerce=True))
        self.assertIsNone(int_or_none("²", coerce=True))
        self.assertIsNone(int_or_none("١٢", coerce=True))

    def test_sensitive_field_detection_handles_mixed_acronyms(self) -> None:
        for key in (
            "myAPIKey",
            "hfTOKEN",
            "authSECRET",
            "dbPASSWORD",
            "APIKey",
            "HF_TOKEN",
            "session",
            "sessionID",
            "session_id",
            "session_key",
            "SESSION_KEYS",
            "session_token",
            "session_affinity_token",
            "api_token_hashes",
            "LMCACHE_AUTH_KEY",
            "hunyuanAuthKey",
            "auth_key",
            "db_passwd",
            "key_passphrase",
            "db_pwd",
        ):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_field(key))
        for safe in (
            "maxTokenCount",
            "tokenLimit",
            "maxSessionLen",
            "modelName",
            "session-affinity",
            "session_affinity",
            "sessionAffinity",
            "sessionKeys",
            "auth_type",
        ):
            with self.subTest(safe=safe):
                self.assertFalse(is_sensitive_field(safe))
        redacted = redact_sensitive_fields(
            {
                "myAPIKey": "secret-1",
                "hfTOKEN": "secret-2",
                "authSECRET": "secret-3",
                "dbPASSWORD": "secret-4",
                "sessionID": "sess-1",
                "session_key": "sess-2",
                "SESSION_KEYS": ["k1"],
                "session_affinity_token": "tok-1",
                "api_token_hashes": ["h1"],
                "maxTokenCount": 128,
                "plugins": {
                    "session-affinity": {
                        "sessionKeys": [{"header": "session-id"}],
                        "weight": 1,
                    }
                },
            }
        )
        self.assertEqual(
            redacted,
            {
                "maxTokenCount": 128,
                "plugins": {
                    "session-affinity": {
                        "sessionKeys": [{"header": "session-id"}],
                        "weight": 1,
                    }
                },
            },
        )

    def test_redact_sensitive_fields_scrubs_api_token_inputs_and_keeps_hashes(
        self,
    ) -> None:
        digest = "a" * 64
        digest_two = "b" * 64
        payload = {
            "name": "openai-main",
            "api_tokens": [
                {"input": "raw-secret"},
                {"hash": digest},
                {"input": "second-secret", "hash": digest_two},
            ],
        }
        redacted = redact_sensitive_fields(payload)
        self.assertEqual(
            redacted,
            {
                "name": "openai-main",
                "api_tokens": [{"hash": digest}, {"hash": digest_two}],
            },
        )
        # Error-report mode preserves non-argv fields intact.
        self.assertEqual(
            redact_sensitive_fields(payload, argument_fields_only=True),
            payload,
        )

    def test_redact_sensitive_fields_scrubs_arguments_args_and_cache_config(
        self,
    ) -> None:
        import json

        payload = {
            "distributed_servers": {
                "mode": "delegated",
                "subordinate_workers": [
                    {
                        "worker_id": 12,
                        "arguments": [
                            "--host",
                            "10.0.0.12",
                            "--access-token",
                            "sub-secret-1",
                        ],
                    },
                    {
                        "worker_id": 13,
                        "arguments": [
                            "--host",
                            "10.0.0.13",
                            "--url",
                            "https://cache.internal:8443/v1",
                        ],
                    },
                ],
            },
            "cache_config": {
                "cache_service_id": 3,
                "args": [
                    "--port",
                    "8443",
                    "--auth-key=cache-secret-1",
                    "REDIS_PASSWORD=cache-secret-2",
                ],
                "env": {
                    "LMCACHE_USE_EXPERIMENTAL": "True",
                    "REDIS_PASSWORD": "env-secret-1",
                    "LMCACHE_AUTH_KEY": "env-secret-2",
                    "AUTH_HEADER": "Bearer env-secret-3",
                    "BASIC_HEADER": "Basic env-secret-4",
                    "TOKEN_HEADER": "Token env-secret-5",
                    "DIGEST_HEADER": 'Digest username="u" env-secret-6',
                    "INLINE_CRED": "PASSWORD=env-secret-7",
                    "CACHE_DSN": "redis://default:env-secret-8@redis.internal:6379/0",
                },
                "files": {
                    "/etc/lmcache/safe.yaml": "chunk_size: 256\nurl: https://cache.internal:8443/v1\n",
                    "/etc/lmcache/config.yaml": "api_key: file-secret-1\nchunk_size: 256\n",
                    "/etc/lmcache/auth.json": json.dumps(
                        {"token": "file-secret-2", "chunk_size": 256}
                    ),
                    "/etc/lmcache/bearer.txt": "Authorization: Bearer file-secret-3",
                    "/etc/lmcache/dsn.conf": "remote=https://u:file-secret-4@cache.internal/api",
                    "/etc/lmcache/secret.token": "file-secret-5",
                    "/etc/lmcache/tls.key": "file-secret-6",
                    "/etc/lmcache/priv.txt": "-----BEGIN PRIVATE KEY-----\nfile-secret-7\n-----END PRIVATE KEY-----",
                },
            },
            "safe_args_holder": {
                "args": ["--port", "8443", "--url", "https://cache.internal:8443/v1"],
            },
            "safe_env": {"CUSTOM": "Bearer keep-for-url-masking"},
        }
        redacted = redact_sensitive_fields(payload)
        serialized = json.dumps(redacted)
        for secret in (
            "sub-secret-1",
            "cache-secret-1",
            "cache-secret-2",
            "env-secret-",
            "file-secret-",
        ):
            self.assertNotIn(secret, serialized)
        self.assertEqual(
            redacted["distributed_servers"]["subordinate_workers"],
            [
                {"worker_id": 12},
                {
                    "worker_id": 13,
                    "arguments": [
                        "--host",
                        "10.0.0.13",
                        "--url",
                        "https://cache.internal:8443/v1",
                    ],
                },
            ],
        )
        self.assertEqual(
            redacted["cache_config"],
            {
                "cache_service_id": 3,
                "env": {"LMCACHE_USE_EXPERIMENTAL": "True"},
                "files": {
                    "/etc/lmcache/safe.yaml": "chunk_size: 256\nurl: https://cache.internal:8443/v1\n"
                },
            },
        )
        self.assertEqual(
            redacted["safe_args_holder"]["args"],
            ["--port", "8443", "--url", "https://cache.internal:8443/v1"],
        )
        self.assertEqual(
            redacted["safe_env"],
            {"CUSTOM": "Bearer keep-for-url-masking"},
        )

        # All-secret files/env dictionaries drop cleanly without breaking safe error-report metadata.
        all_secret = {
            "credential_source": "environment",
            "arguments": ["--port", "8443", "Bearer err-secret-1"],
            "args": ["--api-key=err-secret-2"],
            "cache_config": {
                "env": {"REDIS_PASSWORD": "err-secret-3"},
                "files": {"/etc/lmcache/tls.key": "err-secret-4"},
            },
        }
        err_redacted = redact_sensitive_fields(all_secret, argument_fields_only=True)
        self.assertEqual(err_redacted["credential_source"], "environment")
        self.assertNotIn("arguments", err_redacted)
        self.assertNotIn("args", err_redacted)

        public_all_secret = redact_sensitive_fields(
            {
                "cache_config": {
                    "env": {"REDIS_PASSWORD": "err-secret-3"},
                    "files": {"/etc/lmcache/tls.key": "err-secret-4"},
                }
            }
        )
        self.assertEqual(public_all_secret, {})

    def test_redact_sensitive_fields_scrubs_cache_parameters_and_placeholders(
        self,
    ) -> None:
        import json

        cache_service = {
            "id": 1,
            "name": "kv-primary",
            "worker_selector": {"gpu": "true"},
            "config": {
                "image": "lmcache/kv:0.3.1",
                "management_url": "https://admin:********@cache.local:8443/ui",
                "env": {
                    "REDIS_PASSWORD": "********",
                    "LOG_LEVEL": "INFO",
                    "CACHE_DSN": "redis://default:********@redis.internal:6379/0",
                },
                "fields": {
                    "chunk_size": 256,
                    "auth_password": "********",
                },
                "parameters": {
                    "": ["--port", "8080", "--max-token-limit=1024"],
                    "server": ["--port", "8081", "--password", "********"],
                    "coordinator": ["--host", "10.0.0.1", "REDIS_PASSWORD=raw-secret"],
                    "router": [
                        "--port",
                        "9001",
                        "--api-key=inline-key",
                    ],
                    "proxy": [
                        "--endpoint",
                        "https://u:raw-url-pass@proxy.local:8443/v1",
                    ],
                    "bearer_comp": ["Bearer inline-bearer-tok"],
                    "safe_comp": ["--url", "https://cache.internal:8443/v1"],
                },
                "l2_storages": [
                    {
                        "backend": "s3",
                        "params": {
                            "bucket": "kv-a",
                            "port": 9000,
                            "aws_access_key_id": "AKIA_PLAIN_ID",
                            "aws_secret_access_key": "********",
                            "endpoint": "https://s3.local:9000",
                        },
                    }
                ],
            },
        }
        redacted = redact_url_credentials(
            redact_sensitive_fields(cache_service),
            preserve_locations=True,
        )
        serialized = json.dumps(redacted)
        for leaked in (
            "********",
            "raw-secret",
            "inline-key",
            "raw-url-pass",
            "inline-bearer-tok",
            "AKIA_PLAIN_ID",
        ):
            self.assertNotIn(leaked, serialized)
        self.assertEqual(
            redacted["config"]["parameters"],
            {
                "": ["--port", "8080", "--max-token-limit=1024"],
                "safe_comp": ["--url", "https://cache.internal:8443/v1"],
            },
        )
        self.assertEqual(
            redacted["config"]["fields"],
            {"chunk_size": 256},
        )
        self.assertEqual(
            redacted["config"]["env"],
            {"LOG_LEVEL": "INFO", "CACHE_DSN": "[REDACTED_URL]"},
        )
        self.assertEqual(redacted["config"]["management_url"], "[REDACTED_URL]")
        self.assertEqual(
            redacted["config"]["l2_storages"],
            [
                {
                    "backend": "s3",
                    "params": {
                        "bucket": "kv-a",
                        "port": 9000,
                        "endpoint": "https://s3.local:9000",
                    },
                }
            ],
        )

        # All-secret parameters dict drops cleanly while retaining non-secret siblings and model.env/cluster behavior.
        all_secret_params = {
            "config": {
                "image": "lmcache/kv:0.3.1",
                "parameters": {"server": ["--password", "********"]},
            },
            "parameters": {"BF16": 8_000_000_000},
            "env": {
                "HF_TOKEN": "hf_secret",
                "OMP_NUM_THREADS": "4",
                "CUSTOM": "Bearer model-env-secret",
            },
            "worker_config": {
                "huggingface_token": "**********",
                "image_repo": "registry.local/gpustack",
            },
            "k8s_options": {
                "namespace": "gpustack",
                "image_credentials": [{"username": "robot", "password": "**********"}],
            },
        }
        err_only = redact_sensitive_fields(
            {
                "credential_source": "payload",
                "parameters": {
                    "": ["--port", "8080"],
                    "server": ["--token", "sec"],
                },
            },
            argument_fields_only=True,
        )
        self.assertEqual(
            err_only,
            {
                "credential_source": "payload",
                "parameters": {"": ["--port", "8080"]},
            },
        )
        combined = redact_url_credentials(redact_sensitive_fields(all_secret_params))
        self.assertEqual(combined["config"], {"image": "lmcache/kv:0.3.1"})
        self.assertEqual(combined["parameters"], {"BF16": 8_000_000_000})
        self.assertEqual(
            combined["env"],
            {"OMP_NUM_THREADS": "4", "CUSTOM": "[REDACTED_CREDENTIAL]"},
        )
        self.assertEqual(
            combined["worker_config"],
            {"image_repo": "registry.local/gpustack"},
        )
        self.assertEqual(
            combined["k8s_options"],
            {"namespace": "gpustack"},
        )

    def test_string_or_none_supports_coercion_and_enum_values(self) -> None:
        self.assertEqual(string_or_none("  qwen  "), "qwen")
        self.assertEqual(string_or_none(12), None)
        self.assertEqual(string_or_none(12, coerce=True), "12")
        self.assertEqual(string_or_none(_Backend.VLLM, allow_enum=True), "vllm")

    def test_jsonable_serializes_common_nested_shapes(self) -> None:
        payload = {
            "backend": _Backend.VLLM,
            "gpu_indexes": {0, 1},
            "created_at": datetime(2026, 5, 20, tzinfo=UTC),
            "nested": _ModelDumpPayload(),
        }

        result = jsonable(payload)

        self.assertEqual(result["backend"], "vllm")
        self.assertCountEqual(result["gpu_indexes"], [0, 1])
        self.assertEqual(result["created_at"], "2026-05-20T00:00:00+00:00")
        self.assertEqual(result["nested"]["backend"], "vllm")

    def test_redact_sensitive_fields_preserve_keys_and_redact_error_payload(
        self,
    ) -> None:
        import json

        digest = "c" * 64
        payload = {
            "api_key": "gsk-secret-value",
            "payload": {"token": "nested-token-secret", "model": "qwen3"},
            "api_tokens": [
                {"input": "raw-token-secret"},
                {"hash": digest},
                "raw-string-token-secret",
            ],
            "files": {
                "/etc/lmcache/tls.key": "file-key-secret",
                "/etc/lmcache/config.yaml": "api_key: file-yaml-secret\nchunk_size: 256\n",
                "/etc/lmcache/safe.yaml": "chunk_size: 256\n",
            },
            "cache_config": {
                "env": {
                    "REDIS_PASSWORD": "cache-env-secret",
                    "LMCACHE_USE_EXPERIMENTAL": "True",
                }
            },
            "endpoint": "https://alice:url-secret@gpu.example:8443/v2/models?token=q",
            "credential_source": "environment",
            "credential_evidence": {
                "management_key_reused": False,
                "scope_status": "unknown",
                "api_key": "nested-evidence-secret",
            },
            "api_key_configured": True,
            "api_key_set": True,
            "api_key_id": 42,
            "api_key_file": True,
            "api_key_stdin": False,
            "secret_notice": "Keep private",
            "redacted_secret": "retained-reason",
        }
        redacted = redact_error_payload(payload)
        serialized = json.dumps(redacted)
        for secret in (
            "gsk-secret-value",
            "nested-token-secret",
            "raw-token-secret",
            "raw-string-token-secret",
            "file-key-secret",
            "file-yaml-secret",
            "cache-env-secret",
            "alice",
            "url-secret",
            "nested-evidence-secret",
        ):
            self.assertNotIn(secret, serialized)
        self.assertNotIn("api_key", redacted)
        self.assertEqual(redacted["payload"], {"model": "qwen3"})
        self.assertEqual(redacted["api_tokens"], [{"hash": digest}])
        self.assertEqual(
            redacted["files"], {"/etc/lmcache/safe.yaml": "chunk_size: 256\n"}
        )
        self.assertEqual(
            redacted["cache_config"], {"env": {"LMCACHE_USE_EXPERIMENTAL": "True"}}
        )
        self.assertEqual(redacted["endpoint"], "https://gpu.example:8443")
        self.assertEqual(redacted["credential_source"], "environment")
        self.assertEqual(
            redacted["credential_evidence"],
            {"management_key_reused": False, "scope_status": "unknown"},
        )
        self.assertTrue(redacted["api_key_configured"])
        self.assertTrue(redacted["api_key_set"])
        self.assertEqual(redacted["api_key_id"], 42)
        self.assertTrue(redacted["api_key_file"])
        self.assertFalse(redacted["api_key_stdin"])
        self.assertEqual(redacted["secret_notice"], "Keep private")
        self.assertEqual(redacted["redacted_secret"], "retained-reason")

        custom = redact_sensitive_fields(
            {"api_key_id": 9, "api_key": "secret"},
            preserve_keys=frozenset({"api_key_id"}),
        )
        self.assertEqual(custom, {"api_key_id": 9})

    def test_header_value_handles_none_dict_and_case_insensitive_mapping(self) -> None:
        from collections.abc import Mapping

        class _HeadersMap(Mapping[str, str]):
            def __init__(self, items: dict[str, str]) -> None:
                self._items = items

            def __getitem__(self, key: str) -> str:
                return self._items[key]

            def __iter__(self):
                return iter(self._items)

            def __len__(self) -> int:
                return len(self._items)

        self.assertIsNone(header_value(None, "Content-Type"))
        self.assertEqual(
            header_value({"Content-Type": "application/json"}, "content-type"),
            "application/json",
        )
        self.assertEqual(
            header_value(_HeadersMap({"X-Organization-Id": "42"}), "x-organization-id"),
            "42",
        )
        self.assertIsNone(header_value({"X-Other": "1"}, "Content-Type"))

    def test_redact_error_payload_preserves_clean_data_paths_only(self) -> None:
        envelope = {
            "ok": False,
            "summary": "Smoke failed at https://user:pw@gpu.example/v1/chat",
            "data": {
                "smoke": {
                    "endpoint": "https://gpu.example/v1/chat/completions",
                    "bad_url": "https://alice:secret@gpu.example/v1/chat?token=1",
                }
            },
            "errors": [
                {
                    "code": "api_error",
                    "details": {
                        "url": "https://gpu.example:8443/v2/models?token=q",
                    },
                }
            ],
        }
        redacted = redact_error_payload(envelope)
        self.assertEqual(redacted["summary"], "Smoke failed at https://gpu.example")
        self.assertEqual(
            redacted["data"]["smoke"]["endpoint"],
            "https://gpu.example/v1/chat/completions",
        )
        self.assertEqual(redacted["data"]["smoke"]["bad_url"], "[REDACTED_URL]")
        self.assertEqual(
            redacted["errors"][0]["details"]["url"],
            "https://gpu.example:8443",
        )

    def test_strict_redaction_covers_inline_auth_and_sensitive_token_modifiers(
        self,
    ) -> None:
        from gpustack_ctl.core.redaction import has_inline_auth_scheme

        for key in (
            "INPUT_API_TOKEN",
            "MAX_AUTH_TOKEN",
            "MAX_ACCESS_TOKEN",
            "OUTPUT_HF_TOKEN",
        ):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_field(key))
                self.assertEqual(redact_sensitive_fields({key: "sec"}), {})
        self.assertFalse(is_sensitive_field("VLLM_MAX_TOKEN"))

        for value in (
            "Bearer mysecret",
            "Bearer deadbeef",
            "Bearer cafe",
            "Bearer abc",
            "Bearer X1",
            "Token mysecrettoken",
            "Token my-secret-token",
            "Basic adminpass",
            "Authorization: Bearer sk-123456",
        ):
            with self.subTest(value=value):
                self.assertTrue(has_inline_auth_scheme(value))
                self.assertEqual(redact_url_credentials(value), "[REDACTED_CREDENTIAL]")
                self.assertEqual(
                    redact_error_payload({"message": value}),
                    {"message": "[REDACTED_CREDENTIAL]"},
                )
                self.assertEqual(
                    redact_sensitive_fields({"cache_config": {"env": {"AUTH": value}}}),
                    {},
                )
                self.assertEqual(
                    redact_sensitive_fields({"arguments": ["--header", value]}),
                    {},
                )
                self.assertEqual(
                    redact_sensitive_fields(
                        {"backend_parameters": ["--header", value]}
                    ),
                    {},
                )

        self.assertEqual(
            redact_url_credentials("Error: Authorization: Bearer sk-123456"),
            "Error: [REDACTED_CREDENTIAL]",
        )
        self.assertEqual(
            redact_url_credentials("401 Bearer mysecret"),
            "401 [REDACTED_CREDENTIAL]",
        )
        self.assertEqual(
            redact_url_credentials("401 Basic dXNlcjpwYXNz"),
            "401 [REDACTED_CREDENTIAL]",
        )
        self.assertEqual(
            redact_url_credentials("401 Basic adminpass"),
            "401 [REDACTED_CREDENTIAL]",
        )
        self.assertEqual(
            redact_url_credentials("Error: Basic adminpass"),
            "Error: [REDACTED_CREDENTIAL]",
        )
        self.assertEqual(
            redact_url_credentials("Error: Token my-secret-token"),
            "Error: [REDACTED_CREDENTIAL]",
        )
        self.assertEqual(
            redact_url_credentials("401 Token a-123"),
            "401 [REDACTED_CREDENTIAL]",
        )
        self.assertEqual(
            redact_error_payload({"message": "Failed with Token my-secret-token"}),
            {"message": "Failed with [REDACTED_CREDENTIAL]"},
        )
        self.assertEqual(
            redact_error_payload({"message": "Failed with Token sk-123456"}),
            {"message": "Failed with [REDACTED_CREDENTIAL]"},
        )
        prose = "Credential input must be one nonempty token of at most 8192 bytes"
        self.assertEqual(redact_url_credentials(prose), prose)
        self.assertEqual(
            redact_url_credentials("Authorization: Bearer [REDACTED]"),
            "Authorization: Bearer [REDACTED]",
        )

    def test_env_flag_assignment_redaction_and_safe_flags(self) -> None:
        from gpustack_ctl.core.redaction import has_credential_arguments

        for field in ("backend_parameters", "arguments", "args"):
            self.assertEqual(
                redact_sensitive_fields({field: ["--env=API_KEY=secret"]}),
                {},
            )
            self.assertEqual(
                redact_sensitive_fields({field: ["--env=HF_TOKEN=hf_123"]}),
                {},
            )
        self.assertEqual(
            redact_sensitive_fields(
                {"cache_config": {"args": ["--env=API_KEY=secret"]}}
            ),
            {},
        )
        self.assertTrue(has_credential_arguments(["--env=API_KEY=secret"]))
        self.assertTrue(has_credential_arguments(["--env=HF_TOKEN=hf_123"]))
        self.assertTrue(
            has_credential_arguments("vllm serve --env=API_KEY=secret --dtype=bfloat16")
        )
        self.assertFalse(has_credential_arguments(["--env=VLLM_MAX_TOKEN=1024"]))
        self.assertFalse(has_credential_arguments(["--dtype=bfloat16"]))
        safe_payload = {
            "backend_parameters": ["--env=VLLM_MAX_TOKEN=1024", "--dtype=bfloat16"]
        }
        self.assertEqual(redact_sensitive_fields(safe_payload), safe_payload)


if __name__ == "__main__":
    unittest.main()
