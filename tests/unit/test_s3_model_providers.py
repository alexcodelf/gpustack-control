"""Unit tests for read-only gpustackctl model-providers."""

from __future__ import annotations

import ast
import hashlib
import json
from copy import deepcopy
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import jsonschema
import pytest
from gpustack.schemas import model_provider as mp_schemas

from gpustack_ctl.cli import (
    _ArgumentParser,
    _bind_command_paths,
    _build_global_runtime_options_parent,
)
from gpustack_ctl.cli import (
    main as cli_main,
)
from gpustack_ctl.cli_help import complete_help
from gpustack_ctl.commands import model_providers
from gpustack_ctl.core.cli_schema import classify_side_effect, extract_parser_schema
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import ArgumentError, ValidationError
from gpustack_ctl.core.exit_codes import ExitCode
from gpustack_ctl.output import emit
from gpustack_ctl.output.pretty_providers import PRETTY_RENDERERS
from gpustack_ctl.resources.model_provider_management import (
    MODEL_PROVIDER_SORTABLE_FIELDS,
    get_provider,
    list_providers,
)

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
OWNED_RUNTIME_FILES = (
    ROOT / "src/gpustack_ctl/resources/model_provider_management.py",
    ROOT / "src/gpustack_ctl/commands/model_providers.py",
    ROOT / "src/gpustack_ctl/output/pretty_providers.py",
)

SECRET_TOKEN_1 = "sk-super-secret-provider-token-1"
SECRET_TOKEN_2 = "sk-super-secret-provider-token-2"
SECRET_PROXY_URL = "http://proxyuser:proxypass@proxy.internal:8080"
HASH_1 = hashlib.sha256(SECRET_TOKEN_1.encode("utf-8")).hexdigest()


def _build_standalone_parser() -> _ArgumentParser:
    global_options = _build_global_runtime_options_parent(defaults=True)
    subcommand_global_options = _build_global_runtime_options_parent(defaults=False)
    parser = _ArgumentParser(prog="gpustackctl", parents=[global_options])
    subparsers = parser.add_subparsers(dest="command")
    model_providers.register(subparsers, parents=(subcommand_global_options,))
    _bind_command_paths(parser)
    complete_help(parser)
    return parser


class _ProviderService:
    """Read-only /v2/model-providers double validated against gpustack==2.3.1."""

    def __init__(self, *, org_id: int = 42) -> None:
        self.org_id = org_id
        self.calls: list[tuple[str, str, Any]] = []
        now = datetime.now(UTC)
        self.providers: list[dict[str, Any]] = [
            {
                "id": 9,
                "name": "openai-prod",
                "description": "Primary OpenAI provider",
                "timeout": 120,
                "config": {
                    "type": "openai",
                    "openaiCustomUrl": "https://api.openai.com/v1",
                },
                "models": [
                    {"name": "gpt-4o", "category": "llm"},
                    {"name": "gpt-4o-mini", "category": "llm"},
                ],
                "proxy_url": SECRET_PROXY_URL,
                "proxy_timeout": 30,
                "raw_tokens": [SECRET_TOKEN_1],
                "owner_principal_id": org_id,
                "created_at": now.isoformat(),
                "updated_at": now.isoformat(),
            },
            {
                "id": 10,
                "name": "typesafe-prod",
                "description": "Decision service provider",
                "timeout": 60,
                "config": {
                    "type": "gpustack-lb-typesafe",
                    "endpoint": "https://decision.internal",
                    "model": "jev-latest",
                },
                "models": [{"name": "jev-latest", "category": "decision"}],
                "proxy_url": None,
                "proxy_timeout": None,
                "raw_tokens": [],
                "owner_principal_id": org_id,
                "created_at": now.isoformat(),
                "updated_at": now.isoformat(),
            },
        ]

    def _public_row(self, row: dict[str, Any]) -> dict[str, Any]:
        raw_tokens = list(row.get("raw_tokens") or [])
        payload: dict[str, Any] = {
            "id": row["id"],
            "name": row["name"],
            "description": row.get("description"),
            "timeout": row.get("timeout", 120),
            "config": deepcopy(row["config"]),
            "models": deepcopy(row["models"]),
            "proxy_url": row.get("proxy_url"),
            "proxy_timeout": row.get("proxy_timeout"),
            "owner_principal_id": row["owner_principal_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        if raw_tokens:
            payload["api_tokens"] = raw_tokens
            pub = mp_schemas.ModelProvider._convert_to_public_class(payload)
        else:
            pub = mp_schemas.ModelProviderPublic.model_validate(payload)
        return pub.model_dump(mode="json", exclude_none=True)

    @staticmethod
    def _page(items: list[dict[str, Any]]) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "items": items,
                "pagination": {
                    "page": 1,
                    "perPage": 200,
                    "totalPage": 1,
                    "total": len(items),
                },
            },
        )

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        body = json.loads(request.content) if request.content else None
        self.calls.append((method, path, body))

        if method == "GET" and path == "/v2/model-providers":
            search = request.url.params.get("search")
            name = request.url.params.get("name")
            rows = self.providers
            if search:
                rows = [r for r in rows if search in r["name"]]
            if name:
                rows = [r for r in rows if r["name"] == name]
            return self._page([self._public_row(r) for r in rows])

        if method == "GET" and path.startswith("/v2/model-providers/"):
            pid_str = path.removeprefix("/v2/model-providers/")
            if not pid_str.isdigit():
                return httpx.Response(404)
            pid = int(pid_str)
            row = next((p for p in self.providers if p["id"] == pid), None)
            if row is None:
                return httpx.Response(
                    404, json={"message": f"provider {pid} not found"}
                )
            return httpx.Response(200, json=self._public_row(row))

        return httpx.Response(404, json={"message": "not found"})


def _invoke_cli(
    service: _ProviderService,
    argv: list[str],
    *,
    organization_id: str | None = None,
    pretty: bool = False,
) -> tuple[int, Any, str]:
    headers = {"Authorization": "Bearer mgmt-secret"}
    if organization_id is not None:
        headers["X-Organization-Id"] = organization_id
    stdout, stderr = StringIO(), StringIO()
    settings = Settings(
        "http://test-server",
        "test-key",
        gpustack_organization_id=organization_id,
    )
    standalone = _build_standalone_parser()
    with httpx.Client(
        base_url="http://test-server",
        headers=headers,
        transport=httpx.MockTransport(service.handler),
    ) as http:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: http)
        )
        with (
            patch("gpustack_ctl.cli.build_parser", return_value=standalone),
            patch("gpustack_ctl.core.context.load_settings", return_value=settings),
            patch("gpustack_ctl.core.context.build_client", return_value=client),
            patch.dict(
                "gpustack_ctl.output.envelope._PRETTY_RENDERERS",
                PRETTY_RENDERERS,
            ),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = cli_main(
                [*argv, *(["--pretty"] if pretty else ["--output", "json"])]
            )
    out = stdout.getvalue()
    return code, (out if pretty else json.loads(out)), stderr.getvalue()


def _make_client(service: _ProviderService, *, organization_id: str | None = None):
    headers = {"Authorization": "Bearer mgmt-secret"}
    if organization_id is not None:
        headers["X-Organization-Id"] = organization_id
    http = httpx.Client(
        base_url="http://test-server",
        headers=headers,
        transport=httpx.MockTransport(service.handler),
    )
    return SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        close=http.close,
    )


def test_owned_runtime_modules_have_zero_gpustack_or_pydantic_imports() -> None:
    forbidden = ("gpustack", "pydantic")
    for file_path in OWNED_RUNTIME_FILES:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root not in forbidden, (file_path, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                assert root not in forbidden, (file_path, node.module)


def test_model_provider_sortable_fields_match_upstream_231() -> None:
    assert tuple(mp_schemas.ModelProviderListParams.sortable_fields) == (
        MODEL_PROVIDER_SORTABLE_FIELDS
    )


def test_standalone_parser_registration_schemas_selectors_and_no_inline_secrets() -> (
    None
):
    root = _build_standalone_parser()
    subparsers = next(a for a in root._actions if a.dest == "command").choices[
        "model-providers"
    ]
    children = next(a for a in subparsers._actions if a.dest == "subcommand").choices

    assert set(children) == {"list", "get"}

    for sub_name, leaf in children.items():
        schema_info = extract_parser_schema(leaf)
        jsonschema.Draft202012Validator.check_schema(schema_info["arguments_schema"])
        assert "UNSET" not in json.dumps(schema_info)
        flags = {flag for action in leaf._actions for flag in action.option_strings}
        for forbidden_flag in (
            "--api-token",
            "--api-tokens",
            "--api-tokens-json",
            "--api-key",
            "--api-key-file",
            "--api-key-stdin",
            "--watch",
        ):
            assert forbidden_flag not in flags, (sub_name, forbidden_flag)

        effect = classify_side_effect(f"model-providers {sub_name}", leaf)
        assert effect == {
            "effect": "read",
            "confirmation": "none",
            "requires_settings": True,
        }

    # Selector parsing on model-providers get.
    pos_num = root.parse_args(["model-providers", "get", "9"])
    assert pos_num.id == 9
    assert not hasattr(pos_num, "resource_selector")

    pos_name = root.parse_args(["model-providers", "get", "openai-prod"])
    assert pos_name.resource_selector == "openai-prod"

    by_name = root.parse_args(["model-providers", "get", "--name", "123"])
    assert by_name.selector_name == "123"

    for bad_num in ("0", "-5"):
        with pytest.raises(ArgumentError):
            root.parse_args(["model-providers", "get", bad_num])

    for conflict in (
        ["model-providers", "get", "openai-prod", "--id", "9"],
        ["model-providers", "get", "openai-prod", "--name", "openai-prod"],
        ["model-providers", "get", "--id", "9", "--name", "openai-prod"],
    ):
        with pytest.raises(ArgumentError):
            root.parse_args(conflict)


def test_list_and_get_redact_secrets_and_urls_and_support_selectors() -> None:
    svc = _ProviderService()
    svc.providers.append(
        {
            **deepcopy(svc.providers[0]),
            "id": 11,
            "name": "dup-provider",
            "config": {
                "type": "hunyuan",
                "hunyuanAuthId": "auth-id-1",
                "hunyuanAuthKey": "super-secret-hunyuan-key",
            },
            "raw_tokens": [SECRET_TOKEN_2],
        }
    )
    svc.providers.append(
        {
            **deepcopy(svc.providers[0]),
            "id": 12,
            "name": "dup-provider",
            "config": {
                "type": "bedrock",
                "awsAccessKey": "AKIATESTACCESS",
                "awsSecretKey": "super-secret-aws",
                "awsRegion": "us-east-1",
            },
            "raw_tokens": [SECRET_TOKEN_1],
        }
    )

    code, listed, _ = _invoke_cli(
        svc, ["model-providers", "list", "--search", "openai"]
    )
    assert code == 0, listed
    assert listed["data"]["count"] == 1
    item = listed["data"]["items"][0]
    assert item["api_tokens"] == [{"hash": HASH_1}]
    assert item["api_token_count"] == 1
    assert item["proxy_url"] == "[REDACTED_URL]"
    assert SECRET_TOKEN_1 not in json.dumps(listed)
    assert "proxypass" not in json.dumps(listed)

    # list --name filter
    code, named, _ = _invoke_cli(
        svc, ["model-providers", "list", "--name", "typesafe-prod"]
    )
    assert code == 0
    assert [i["id"] for i in named["data"]["items"]] == [10]

    # get by positional ID skips list
    svc.calls.clear()
    code, got_id, _ = _invoke_cli(svc, ["model-providers", "get", "9"])
    assert code == 0
    assert got_id["data"]["resource"]["id"] == 9
    assert got_id["data"]["resource"]["api_tokens"] == [{"hash": HASH_1}]
    assert [(m, p) for m, p, _ in svc.calls] == [("GET", "/v2/model-providers/9")]

    # get by --name resolves unique exact name
    code, got_name, _ = _invoke_cli(
        svc, ["model-providers", "get", "--name", "typesafe-prod"]
    )
    assert code == 0
    assert got_name["data"]["resource"]["id"] == 10
    assert got_name["data"]["resource"]["api_tokens"] == []
    assert got_name["data"]["resource"]["api_token_count"] == 0

    # get by ambiguous name returns UserActionRequiredError with sorted candidate_ids
    code, ambig, _ = _invoke_cli(svc, ["model-providers", "get", "dup-provider"])
    assert code == int(ExitCode.USER_ACTION_REQUIRED)
    assert ambig["errors"][0]["details"]["reason"] == "model-provider_name_ambiguous"
    assert ambig["errors"][0]["details"]["candidate_ids"] == [11, 12]

    # Bedrock & Hunyuan secret fields are stripped in public output
    for pid, secret in ((11, "super-secret-hunyuan-key"), (12, "super-secret-aws")):
        code, got_secret, _ = _invoke_cli(svc, ["model-providers", "get", str(pid)])
        assert code == 0
        dumped = json.dumps(got_secret)
        assert secret not in dumped
        assert "AKIATESTACCESS" not in dumped
        assert SECRET_TOKEN_1 not in dumped
        assert SECRET_TOKEN_2 not in dumped


def test_pretty_renderers_cover_list_and_get_and_never_leak_tokens() -> None:
    assert set(PRETTY_RENDERERS) == {
        "model-providers list",
        "model-providers get",
    }

    # Minimal payloads never crash
    for command in PRETTY_RENDERERS:
        buf = StringIO()
        with patch.dict(
            "gpustack_ctl.output.envelope._PRETTY_RENDERERS", PRETTY_RENDERERS
        ):
            emit(
                {"ok": True, "meta": {"command": f"gpustackctl {command}"}},
                pretty=True,
                stream=buf,
            )
        assert buf.getvalue().strip()

    # Full CLI --pretty runs across retained commands
    svc = _ProviderService()
    for argv in (
        ["model-providers", "list"],
        ["model-providers", "get", "9"],
    ):
        code, text, err = _invoke_cli(svc, argv, pretty=True)
        assert code == 0, (argv, text, err)
        assert SECRET_TOKEN_1 not in text + err
        assert "proxypass" not in text + err

    # Direct pretty rendering never reveals raw input even if passed unsanitized dict
    buf = StringIO()
    with patch.dict("gpustack_ctl.output.envelope._PRETTY_RENDERERS", PRETTY_RENDERERS):
        emit(
            {
                "ok": True,
                "summary": "Retrieved model provider 9.",
                "data": {
                    "resource": {
                        "id": 9,
                        "name": "openai-prod",
                        "config": {"type": "hunyuan", "hunyuanAuthKey": "leak-me"},
                        "proxy_url": SECRET_PROXY_URL,
                        "api_tokens": [{"input": SECRET_TOKEN_1, "hash": HASH_1}],
                        "api_token_count": 1,
                        "models": [{"name": "gpt-4o", "category": "llm"}],
                    }
                },
                "meta": {"command": "gpustackctl model-providers get"},
            },
            pretty=True,
            stream=buf,
        )
    rendered = buf.getvalue()
    assert HASH_1 in rendered
    assert SECRET_TOKEN_1 not in rendered
    assert "leak-me" not in rendered
    assert "proxypass" not in rendered


def test_direct_resource_module_calls_work_end_to_end() -> None:
    svc = _ProviderService()
    client = _make_client(svc)
    try:
        listed = list_providers(client)
        assert listed["count"] == 2
        got = get_provider(client, 9)
        assert got["name"] == "openai-prod"

        with pytest.raises(ValidationError):
            get_provider(client, 0)
    finally:
        client.close()
