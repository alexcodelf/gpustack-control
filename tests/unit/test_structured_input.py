"""Tests for core.structured_input pure-Python YAML 1.2 subset and strict JSON loader."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

from gpustack_ctl.core import errors, structured_input


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a: 1\nb: true\nc: null\nd: ~", {"a": 1, "b": True, "c": None, "d": None}),
        (
            "hex: 0x10\noct: 0o10\nfl: 1.5e2\nq: 'it''s'\ndq: \"a\\nb\\u0041\"",
            {"hex": 16, "oct": 8, "fl": 150.0, "q": "it's", "dq": "a\nbA"},
        ),
        (
            "items:\n  - one\n  - name: two\n    vals: [1, 2, {x: true}]",
            {"items": ["one", {"name": "two", "vals": [1, 2, {"x": True}]}]},
        ),
        (
            "lit: |\n  line1\n  line2\nfld: >-\n  para1\n\n  para2",
            {"lit": "line1\nline2\n", "fld": "para1\npara2"},
        ),
        ("---\n# comment\nk: v\n...", {"k": "v"}),
        ("", None),
        ("%YAML 1.2\n---\na: 1", {"a": 1}),
    ],
)
def test_parse_yaml_text_valid_cases(text: str, expected) -> None:
    assert structured_input.parse_yaml_text(text) == expected


@pytest.mark.parametrize(
    "bad_yaml",
    [
        "a: &anc 1\nb: *anc",
        "a: !tag val",
        "a: .nan",
        "a: .inf",
        "a: 1\na: 2",
        "{a: 1, a: 2}",
        "\ta: 1",
        'a: "\\uD800"',
        'a: "\\q"',
        'a: "unterminated',
        "---\na: 1\n---\nb: 2",
        "a: 1\n...\ntrailing: 2",
        "  indented: 1",
        "a: [1, 2",
        "<<: {a: 1}",
        "[\n" * 260 + "]" * 260,
        "a:\n" + "".join("  " * i + f"k{i}:\n" for i in range(1, 258)),
    ],
)
def test_parse_yaml_text_rejects_unsafe_or_invalid_inputs(bad_yaml: str) -> None:
    with pytest.raises(structured_input.YAMLParseError):
        structured_input.parse_yaml_text(bad_yaml)


def test_parse_structured_bytes_and_file_or_stdin(tmp_path: Path) -> None:
    assert structured_input.parse_structured_bytes(
        b'{"k": 1}', source_name="a.json"
    ) == {"k": 1}
    assert structured_input.parse_structured_bytes(b"k: 1", source_name="a.yaml") == {
        "k": 1
    }
    assert structured_input.parse_structured_bytes(b"[1, 2]", expect_object=False) == [
        1,
        2,
    ]

    for raw, src in (
        (b'{"a":1,"a":2}', "a.json"),
        (b'{"a": NaN}', None),
        (b"[1, 2]", "a.yaml"),
        (b"\xff", None),
    ):
        with pytest.raises(errors.ValidationError):
            structured_input.parse_structured_bytes(
                raw, source_name=src, expect_object=True
            )

    f = tmp_path / "spec.yaml"
    f.write_text("name: demo\napi_key: secret\n", encoding="utf-8")
    f.chmod(0o644)
    with pytest.raises(errors.ValidationError) as exc:
        structured_input.load_structured_file_or_stdin(
            str(f), require_private=False, include_request_outcome=True
        )
    assert exc.value.details["reason"] == "verification_record_not_private"
    assert exc.value.details["request_outcome"] == "not_sent"

    f.chmod(0o600)
    assert structured_input.load_structured_file_or_stdin(
        str(f), require_private=True
    ) == {"name": "demo", "api_key": "secret"}

    with patch("sys.stdin", StringIO("name: stdin-demo\n")):
        assert structured_input.load_structured_file_or_stdin(
            "-", allow_stdin=True
        ) == {"name": "stdin-demo"}
    with pytest.raises(errors.ValidationError):
        structured_input.load_structured_file_or_stdin("-", allow_stdin=False)
    with pytest.raises(errors.ValidationError):
        structured_input.load_structured_file_or_stdin(str(tmp_path / "missing.yaml"))


def test_yaml_flow_mapping_preserves_embedded_hash() -> None:
    parsed = structured_input.parse_yaml_text("env: {APP_LABEL: build#17} # trailing\n")
    assert parsed == {"env": {"APP_LABEL": "build#17"}}
