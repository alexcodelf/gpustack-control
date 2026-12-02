"""Tests for pure-Python YAML+JSON structured input parsing and caller wiring."""

from __future__ import annotations

import json
import sys
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.errors import ValidationError
from gpustack_ctl.core.structured_input import (
    YAMLParseError,
    load_structured_file_or_stdin,
    parse_structured_bytes,
    parse_yaml_text,
)


def test_pure_python_yaml_parser_handles_common_constructs_without_pyyaml():
    text = """\
# Leading comment
---
cluster_id: 42
enabled: true
disabled: false
nothing: null
tilde: ~
ratio: 0.75
hex_num: 0x10
oct_num: 0o12
url_with_hash: https://example.com/model#main
inline_comment: hello world # trailing comment
quoted_single: 'it''s # not a comment'
quoted_double: "line1\\nline2\\t\\u0041"
block_literal: |
  first line
  second line
block_folded: >-
  folded
  line
flow_map: {alpha: 1, beta: [true, "two"]}
zero_indent_list:
- name: qwen3
  replicas: 2
  env:
    CUDA_VISIBLE_DEVICES: "0,1"
indented_list:
  - "item-one"
  - 99
...
"""
    parsed = parse_yaml_text(text)
    assert parsed == {
        "cluster_id": 42,
        "enabled": True,
        "disabled": False,
        "nothing": None,
        "tilde": None,
        "ratio": 0.75,
        "hex_num": 16,
        "oct_num": 10,
        "url_with_hash": "https://example.com/model#main",
        "inline_comment": "hello world",
        "quoted_single": "it's # not a comment",
        "quoted_double": "line1\nline2\tA",
        "block_literal": "first line\nsecond line\n",
        "block_folded": "folded line",
        "flow_map": {"alpha": 1, "beta": [True, "two"]},
        "zero_indent_list": [
            {
                "name": "qwen3",
                "replicas": 2,
                "env": {"CUDA_VISIBLE_DEVICES": "0,1"},
            }
        ],
        "indented_list": ["item-one", 99],
    }


@pytest.mark.parametrize(
    "bad_yaml",
    [
        "a: 1\na: 2\n",
        "x: .nan\n",
        "x: .inf\n",
        "x: -.Inf\n",
        "a:\n\tb: 1\n",
        "a: &anchor 1\nb: *anchor\n",
        "a: !!python/object:os.system [ls]\n",
        "a: 1\n---\nb: 2\n",
        "flow: {a: 1, a: 2}\n",
        "flow: [1, 2\n",
    ],
)
def test_pure_python_yaml_parser_rejects_unsafe_or_malformed_yaml(bad_yaml):
    with pytest.raises(YAMLParseError):
        parse_yaml_text(bad_yaml)
    with pytest.raises(ValidationError) as exc:
        parse_structured_bytes(
            bad_yaml.encode("utf-8"),
            source_name="spec.yaml",
            invalid_reason="evaluation_spec_invalid",
        )
    assert exc.value.details["reason"] == "yaml_parse_error"


def test_load_structured_file_or_stdin_supports_yaml_and_json_via_stdin(
    monkeypatch, tmp_path
):
    yaml_file = tmp_path / "eval.yaml"
    yaml_file.write_text(
        "cluster_id: 1\nmodel_specs:\n  - name: demo\n", encoding="utf-8"
    )
    yaml_file.chmod(0o644)
    loaded = load_structured_file_or_stdin(
        str(yaml_file),
        require_private=False,
        invalid_reason="evaluation_spec_invalid",
    )
    assert loaded == {"cluster_id": 1, "model_specs": [{"name": "demo"}]}

    import io

    stdin_stream = io.BytesIO(b"cluster_id: 2\nmodel_specs:\n- name: stdin-demo\n")
    fake_stdin = type(
        "_Stdin", (), {"isatty": lambda self: False, "buffer": stdin_stream}
    )()
    monkeypatch.setattr(sys, "stdin", fake_stdin)
    assert load_structured_file_or_stdin("-") == {
        "cluster_id": 2,
        "model_specs": [{"name": "stdin-demo"}],
    }


def test_deploy_evaluate_yaml_success_and_error_reasons(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GPUSTACK_URL", "https://gpustack.example")
    monkeypatch.setenv("GPUSTACK_API_KEY", "test-key")
    monkeypatch.delenv("GPUSTACK_PROFILE", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))

    eval_yaml = tmp_path / "eval.yaml"
    eval_yaml.write_text(
        """\
cluster_id: 1
model_specs:
  - name: qwen3-demo
    source: huggingface
    huggingface_repo_id: Qwen/Qwen3-8B
    backend: vLLM
""",
        encoding="utf-8",
    )
    eval_yaml.chmod(0o644)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "default"}],
                    "pagination": {"page": 1, "totalPage": 1},
                },
            )
        if request.url.path == "/v2/clusters/1":
            return httpx.Response(200, json={"id": 1, "name": "default"})
        if request.url.path == "/v2/model-evaluations":
            body = json.loads(request.content)
            assert body["cluster_id"] == 1
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "compatible": True,
                            "compatibility_messages": [],
                            "scheduling_messages": [],
                            "error": False,
                            "error_message": None,
                            "resource_claim": None,
                            "resource_claim_by_cluster_id": None,
                            "default_spec": body["model_specs"][0],
                        }
                    ]
                },
            )
        return httpx.Response(404, json={"message": "not found"})

    from types import SimpleNamespace

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(base_url="https://gpustack.example", transport=transport)
    client = SimpleNamespace(
        http_client=SimpleNamespace(
            get_httpx_client=lambda: http_client,
            close=http_client.close,
        ),
        base_url="https://gpustack.example",
    )
    with patch("gpustack_ctl.core.context.build_client", return_value=client):
        code = main(["deploy", "evaluate", "-f", str(eval_yaml), "--output", "json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["data"]["status"] == "compatible"

    # Invalid YAML reports yaml_parse_error (never restore_record_invalid)
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("cluster_id: 1\n\tbad: true\n", encoding="utf-8")
    bad_yaml.chmod(0o644)
    assert main(["deploy", "evaluate", "-f", str(bad_yaml), "--output", "json"]) == 2
    bad_err = json.loads(capsys.readouterr().out)["errors"][0]
    assert bad_err["details"]["reason"] == "yaml_parse_error"
    assert bad_err["details"]["reason"] != "restore_record_invalid"

    # Invalid top-level evaluation schema reports evaluation_spec_invalid (never restore_record_invalid)
    wrong_schema = tmp_path / "wrong.yaml"
    wrong_schema.write_text("name: missing-cluster-id\n", encoding="utf-8")
    wrong_schema.chmod(0o644)
    assert (
        main(["deploy", "evaluate", "-f", str(wrong_schema), "--output", "json"]) == 2
    )
    schema_err = json.loads(capsys.readouterr().out)["errors"][0]
    assert schema_err["details"]["reason"] == "evaluation_spec_invalid"
    assert schema_err["details"]["reason"] != "restore_record_invalid"


def test_yaml_inputs_supported_for_patch_change_and_payload_commands(tmp_path):
    from gpustack_ctl.commands._helpers import load_structured_object
    from gpustack_ctl.commands.deploy import _load_changes
    from gpustack_ctl.models.model_update_cli import _parse_update_patch

    change_yaml = tmp_path / "changes.yaml"
    change_yaml.write_text("replicas: 2\nbackend: SGLang\n", encoding="utf-8")
    change_yaml.chmod(0o644)
    changes = _load_changes(
        type("_Args", (), {"change_json": None, "change_file": str(change_yaml)})()
    )
    assert changes == {"replicas": 2, "backend": "SGLang"}

    patch_yaml = tmp_path / "patch.yaml"
    patch_yaml.write_text("replicas: 3\n", encoding="utf-8")
    patch_yaml.chmod(0o644)
    from gpustack_ctl.models.model_update_payload import UNSET

    patch_obj = _parse_update_patch(
        type("_Args", (), {"patch_json": UNSET, "patch_file": str(patch_yaml)})()
    )
    assert patch_obj == {"replicas": 3}

    payload_yaml = tmp_path / "payload.yaml"
    payload_yaml.write_text("name: bm1\ndescription: demo\n", encoding="utf-8")
    payload_yaml.chmod(0o600)
    assert load_structured_object(
        str(payload_yaml),
        error_message="Benchmark payload file error",
        invalid_reason="benchmark_payload_invalid",
    ) == {
        "name": "bm1",
        "description": "demo",
    }


@pytest.mark.parametrize(
    "bad_escape_yaml",
    [
        'k: "\\xZZ"\n',
        'k: "\\uZZZZ"\n',
        'k: "\\U99999999"\n',
        'k: "\\uD800"\n',
        'k: "\\x4"\n',
        'k: "\\x+1"\n',
    ],
)
def test_invalid_unicode_and_hex_escapes_raise_yaml_parse_error_and_exit_2(
    bad_escape_yaml, tmp_path, monkeypatch, capsys
):
    with pytest.raises(YAMLParseError):
        parse_yaml_text(bad_escape_yaml)

    monkeypatch.setenv("GPUSTACK_URL", "https://gpustack.example")
    monkeypatch.setenv("GPUSTACK_API_KEY", "test-key")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    bad_file = tmp_path / "bad_hex_eval.yaml"
    bad_file.write_text(bad_escape_yaml, encoding="utf-8")
    bad_file.chmod(0o644)

    code = main(["deploy", "evaluate", "-f", str(bad_file), "--output", "json"])
    assert code == 2
    err = json.loads(capsys.readouterr().out)["errors"][0]
    assert err["details"]["reason"] == "yaml_parse_error"


def test_flow_sequence_allows_unquoted_colons_while_rejecting_mapping_syntax():
    assert parse_yaml_text("a: [http://a:b]\n") == {"a": ["http://a:b"]}
    assert parse_yaml_text("a: [http://localhost:8080, vllm:v1]\n") == {
        "a": ["http://localhost:8080", "vllm:v1"]
    }
    with pytest.raises(YAMLParseError):
        parse_yaml_text("a: [foo: bar]\n")


def test_block_scalar_allows_tabs_after_indent_and_exact_keep_chomping():
    assert parse_yaml_text("doc: |\n  line1\n  \tline2\n") == {
        "doc": "line1\n\tline2\n"
    }
    with pytest.raises(YAMLParseError):
        parse_yaml_text("doc: |\n  line1\n\tline2\n")
    with pytest.raises(YAMLParseError):
        parse_yaml_text("doc: |\n  line1\n \tline2\n")

    assert parse_yaml_text("a: |+\n  x\n\n") == {"a": "x\n\n"}
    assert parse_yaml_text("a: |+\n  x\n") == {"a": "x\n"}
    assert parse_yaml_text("a: |+\n  x") == {"a": "x"}
    assert parse_yaml_text("a: |+\n\n") == {"a": "\n"}
    assert parse_yaml_text("a: |+\n  x\n\nb: 1\n") == {"a": "x\n\n", "b": 1}
    assert parse_yaml_text("a: |\n  x\n\n") == {"a": "x\n"}
    assert parse_yaml_text("a: |-\n  x\n\n") == {"a": "x"}


def test_block_scalar_auto_indented_leading_tabs_and_keep_eof_without_newline():
    assert parse_yaml_text("a: |\n  \tline1\n") == {"a": "\tline1\n"}
    assert parse_yaml_text("a: >\n  \tline1\n  line2\n") == {"a": "\tline1\nline2\n"}
    assert parse_yaml_text("root:\n  a: |\n   \tline1\n") == {
        "root": {"a": "\tline1\n"}
    }
    assert parse_yaml_text("- |\n  \tline1\n") == ["\tline1\n"]

    with pytest.raises(YAMLParseError):
        parse_yaml_text("a: |\n\tline1\n")
    with pytest.raises(YAMLParseError):
        parse_yaml_text("root:\n  a: |\n  \tline1\n")
    with pytest.raises(YAMLParseError):
        parse_yaml_text("a: |\n  line1\n \tline2\n")

    assert parse_yaml_text("a: |+\n  x\n ") == {"a": "x\n"}
    assert parse_yaml_text("a: |+\n  x\n  ") == {"a": "x\n"}
    assert parse_yaml_text("a: >+\n  x\n  y\n ") == {"a": "x y\n"}
    assert parse_yaml_text("a: |+\n  x\n \n ") == {"a": "x\n\n"}
    assert parse_yaml_text("a: |+\n ") == {"a": ""}
    assert parse_yaml_text("a: |+\n \n ") == {"a": "\n"}


_YAML_LINEAR_TIME_BUDGET_SECONDS = 2.0


def test_multiline_flow_parsing_is_linear_and_preserves_error_diagnostics():
    import time

    text_5k = "items: [\n" + ("  1,\n" * 5000) + "]\n"
    t0 = time.perf_counter()
    parsed_5k = parse_yaml_text(text_5k)
    dt_5k = time.perf_counter() - t0
    assert len(parsed_5k["items"]) == 5000
    assert dt_5k < _YAML_LINEAR_TIME_BUDGET_SECONDS, (
        f"Multiline flow parse too slow at N=5000: {dt_5k:.4f}s"
    )

    text_20k = "items: [\n" + ("  1,\n" * 20000) + "]\n"
    t1 = time.perf_counter()
    parsed_20k = parse_yaml_text(text_20k)
    dt_20k = time.perf_counter() - t1
    assert len(parsed_20k["items"]) == 20000
    assert dt_20k < _YAML_LINEAR_TIME_BUDGET_SECONDS, (
        f"Multiline flow parse too slow at N=20000: {dt_20k:.4f}s"
    )

    # Preserves plain apostrophes, multiline quotes, trailing comments, and early line diagnostics
    assert parse_yaml_text(
        'items: [\n  it\'s ok,\n  "hello \\\n  world"\n] # comment\nnext: 3\n'
    ) == {"items": ["it's ok", "hello world"], "next": 3}

    with pytest.raises(YAMLParseError, match=r"^Line 2: expected ',' or '\]'"):
        parse_yaml_text("items: [\n  foo: bar,\n  1,\n]\n")

    with pytest.raises(YAMLParseError, match=r"^Line 3: unexpected trailing content"):
        parse_yaml_text("items: [\n  1\n] extra\n")


def test_deeply_nested_yaml_raises_yaml_parse_error_and_cli_exit_2(
    tmp_path, monkeypatch, capsys
):
    deep_map = "\n".join(("  " * i) + f"k{i}:" for i in range(1200)) + "\n"
    deep_seq = ("- " * 1200) + "x\n"
    deep_flow = "x: " + ("[" * 1200) + ("]" * 1200) + "\n"

    for bad in (deep_map, deep_seq, deep_flow):
        with pytest.raises(YAMLParseError, match="nesting depth"):
            parse_yaml_text(bad)
        with pytest.raises(ValidationError) as exc:
            parse_structured_bytes(bad.encode("utf-8"), source_name="nested.yaml")
        assert exc.value.details["reason"] == "yaml_parse_error"

    nested_file = tmp_path / "nested.yaml"
    nested_file.write_text(deep_map, encoding="utf-8")
    nested_file.chmod(0o644)

    monkeypatch.setenv("GPUSTACK_URL", "https://gpustack.example")
    monkeypatch.setenv("GPUSTACK_API_KEY", "test-key")
    monkeypatch.delenv("GPUSTACK_PROFILE", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))

    code = main(
        [
            "models",
            "update",
            "--id",
            "1",
            "-f",
            str(nested_file),
            "--dry-run",
            "--output",
            "json",
        ]
    )
    assert code == 2
    err = json.loads(capsys.readouterr().out)["errors"][0]
    assert err["details"]["reason"] == "yaml_parse_error"


@pytest.mark.parametrize(
    "trailing_yaml",
    [
        "{\n  a: 1\n}\nb: 2\n",
        "{cluster_id: 1}\n\tbad_tab: true\n",
        "[1]\na: 1\na: 2\n",
        "- 1\nextra: 2\n",
        "|\n  block\nextra: 2\n",
        '"ok"\n!!python/object:os.system [ls]\n',
    ],
)
def test_root_document_rejects_trailing_content_after_any_node(trailing_yaml):
    with pytest.raises(YAMLParseError):
        parse_yaml_text(trailing_yaml)
