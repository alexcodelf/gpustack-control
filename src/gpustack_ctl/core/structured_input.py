"""Pure-Python YAML and JSON structured input parsing without PyYAML."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .errors import ValidationError
from .file_input import (
    MAX_RECORD_BYTES,
    enforce_private_if_secret_bearing,
    read_record_or_stdin_bytes_with_privacy,
)
from .value_utils import strict_json_loads

_INT_DECIMAL_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
_INT_HEX_RE = re.compile(r"^0x[0-9a-fA-F]+$")
_INT_OCTAL_RE = re.compile(r"^0o[0-7]+$")
_FLOAT_RE = re.compile(
    r"^[+-]?(?:(?:0|[1-9][0-9]*)\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?$"
)
_NON_FINITE_YAML_RE = re.compile(r"^[+-]?\.(?:nan|inf)$", re.IGNORECASE)
_BLOCK_SCALAR_HEADER_RE = re.compile(r"^([|>])([+-]?[1-9]?|[1-9]?[+-]?)$")
MAX_YAML_NESTING_DEPTH = 256


class YAMLParseError(ValueError):
    """Raised when YAML input violates supported YAML syntax or safety rules."""


def _strip_comment(line: str) -> str:
    """Strip an unquoted `# ...` YAML comment (must start at col 0 or follow space)."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                # Peek for escaped '' handled naturally by toggling twice
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "#" and (idx == 0 or line[idx - 1] in (" ", "\t")):
                return line[:idx].rstrip()
    return line.rstrip()


def _count_indent(line: str, line_no: int) -> int:
    count = 0
    for ch in line:
        if ch == " ":
            count += 1
        elif ch == "\t":
            raise YAMLParseError(
                f"Line {line_no}: tabs are not allowed in YAML indentation."
            )
        else:
            break
    return count


def _is_doc_start(raw_line: str) -> bool:
    return raw_line == "---" or raw_line.startswith("--- ")


def _is_doc_end(raw_line: str) -> bool:
    return raw_line == "..." or raw_line.startswith("... ")


def _validate_unsupported_prefix(text: str, line_no: int) -> None:
    stripped = text.lstrip()
    if stripped.startswith("!"):
        raise YAMLParseError(f"Line {line_no}: YAML tags are not supported.")
    if stripped.startswith("&"):
        raise YAMLParseError(f"Line {line_no}: YAML anchors are not supported.")
    if stripped.startswith("*"):
        raise YAMLParseError(f"Line {line_no}: YAML aliases are not supported.")


def _parse_plain_scalar(text: str, line_no: int) -> Any:
    stripped = text.strip()
    if not stripped or stripped in {"null", "Null", "NULL", "~"}:
        return None
    if stripped in {"true", "True", "TRUE"}:
        return True
    if stripped in {"false", "False", "FALSE"}:
        return False
    if _NON_FINITE_YAML_RE.fullmatch(stripped):
        raise YAMLParseError(
            f"Line {line_no}: non-finite numbers ({stripped}) are not allowed in YAML."
        )
    if _INT_DECIMAL_RE.fullmatch(stripped):
        return int(stripped, 10)
    if _INT_HEX_RE.fullmatch(stripped):
        return int(stripped, 16)
    if _INT_OCTAL_RE.fullmatch(stripped):
        return int(stripped, 8)
    if _FLOAT_RE.fullmatch(stripped):
        try:
            value = float(stripped)
        except ValueError as exc:
            raise YAMLParseError(
                f"Line {line_no}: invalid numeric value {stripped!r}."
            ) from exc
        if not math.isfinite(value):
            raise YAMLParseError(
                f"Line {line_no}: non-finite float value {stripped!r} is not allowed."
            )
        return value
    return stripped


def _find_mapping_colon(text: str) -> int | None:
    """Return index of block-mapping ':' separator, or None if not a mapping entry."""
    in_single = False
    in_double = False
    escaped = False
    flow_depth = 0
    length = len(text)
    for idx, ch in enumerate(text):
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                if idx + 1 < length and text[idx + 1] == "'":
                    # Handled cleanly as next iteration exits/enters single quote
                    pass
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch in "{[":
            flow_depth += 1
        elif ch in "}]":
            if flow_depth > 0:
                flow_depth -= 1
        elif (
            ch == ":"
            and flow_depth == 0
            and (idx + 1 == length or text[idx + 1] in (" ", "\t"))
        ):
            return idx
    return None


def _decode_double_quoted(raw: str, line_no: int) -> str:
    out: list[str] = []
    idx = 0
    length = len(raw)
    escapes = {
        "0": "\0",
        "a": "\a",
        "b": "\b",
        "t": "\t",
        "n": "\n",
        "v": "\v",
        "f": "\f",
        "r": "\r",
        "e": "\x1b",
        " ": " ",
        '"': '"',
        "/": "/",
        "\\": "\\",
    }
    while idx < length:
        ch = raw[idx]
        if ch != "\\":
            out.append(ch)
            idx += 1
            continue
        idx += 1
        if idx >= length:
            raise YAMLParseError(
                f"Line {line_no}: trailing backslash in double-quoted string."
            )
        esc = raw[idx]
        idx += 1
        if esc == "\n":
            while idx < length and raw[idx] in (" ", "\t"):
                idx += 1
            continue
        if esc in escapes:
            out.append(escapes[esc])
        elif esc in ("x", "u", "U"):
            width = 2 if esc == "x" else 4 if esc == "u" else 8
            if idx + width > length:
                raise YAMLParseError(
                    f"Line {line_no}: truncated '\\{esc}' escape sequence in YAML string."
                )
            hex_digits = raw[idx : idx + width]
            if not all(c in "0123456789abcdefABCDEF" for c in hex_digits):
                raise YAMLParseError(
                    f"Line {line_no}: invalid escape sequence '\\{esc}{hex_digits}' in YAML string."
                )
            try:
                code = int(hex_digits, 16)
                if code < 0 or code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
                    raise ValueError("code point out of Unicode scalar range")
                out.append(chr(code))
            except (ValueError, OverflowError) as exc:
                raise YAMLParseError(
                    f"Line {line_no}: invalid escape sequence '\\{esc}{hex_digits}' in YAML string."
                ) from exc
            idx += width
        else:
            raise YAMLParseError(
                f"Line {line_no}: unsupported escape '\\{esc}' in YAML string."
            )
    return "".join(out)


def _decode_single_quoted(raw: str) -> str:
    return raw.replace("''", "'")


def _parse_key_token(raw_key: str, line_no: int) -> Any:
    key_text = raw_key.strip()
    if not key_text:
        raise YAMLParseError(f"Line {line_no}: empty mapping key is not supported.")
    _validate_unsupported_prefix(key_text, line_no)
    if key_text.startswith('"') and key_text.endswith('"') and len(key_text) >= 2:
        return _decode_double_quoted(key_text[1:-1], line_no)
    if key_text.startswith("'") and key_text.endswith("'") and len(key_text) >= 2:
        return _decode_single_quoted(key_text[1:-1])
    if key_text.startswith(("{", "[")):
        raise YAMLParseError(f"Line {line_no}: complex mapping keys are not supported.")
    if key_text == "<<":
        raise YAMLParseError(
            f"Line {line_no}: YAML merge keys ('<<') are not supported."
        )
    return _parse_plain_scalar(key_text, line_no)


class _FlowParser:
    def __init__(
        self,
        text: str,
        start_line: int,
        *,
        fetch_line: Callable[[], str | None] | None = None,
        initial_depth: int = 0,
        max_depth: int = MAX_YAML_NESTING_DEPTH,
    ) -> None:
        self._lines: list[str] = text.split("\n") if "\n" in text else [text]
        self._line_idx = 0
        self._col = 0
        self.line_no = start_line
        self._fetch_line = fetch_line
        self._eof = fetch_line is None
        self._depth = initial_depth
        self._max_depth = max_depth

    def _enter_depth(self) -> None:
        self._depth += 1
        if self._depth > self._max_depth:
            raise YAMLParseError(
                f"Line {self.line_no}: YAML nesting depth exceeds maximum ({self._max_depth})."
            )

    def _exit_depth(self) -> None:
        self._depth -= 1

    def _ensure_next_line(self) -> bool:
        if self._line_idx + 1 < len(self._lines):
            return True
        if self._eof or self._fetch_line is None:
            return False
        nxt = self._fetch_line()
        if nxt is None:
            self._eof = True
            return False
        self._lines.append(nxt)
        return True

    def _skip_ws_and_comments(self, *, allow_fetch: bool = True) -> None:
        while True:
            line = self._lines[self._line_idx]
            line_len = len(line)
            if self._col < line_len:
                ch = line[self._col]
                if ch in (" ", "\t", "\r"):
                    self._col += 1
                    continue
                if ch == "#" and (self._col == 0 or line[self._col - 1] in (" ", "\t")):
                    self._col = line_len
                    continue
                break
            if not allow_fetch or not self._ensure_next_line():
                break
            self._line_idx += 1
            self._col = 0
            self.line_no += 1

    def check_trailing(self) -> None:
        while True:
            self._skip_ws_and_comments(allow_fetch=False)
            line = self._lines[self._line_idx]
            if self._col < len(line):
                trailing = line[self._col :].strip()
                if trailing:
                    raise YAMLParseError(
                        f"Line {self.line_no}: unexpected trailing content {trailing!r}."
                    )
            if self._line_idx + 1 < len(self._lines):
                self._line_idx += 1
                self._col = 0
                self.line_no += 1
                continue
            break

    def parse_value(
        self, *, stop_chars: str = "", stop_on_mapping_colon: bool = False
    ) -> Any:
        self._skip_ws_and_comments()
        line = self._lines[self._line_idx]
        if self._col >= len(line):
            raise YAMLParseError(
                f"Line {self.line_no}: unexpected end of YAML flow expression."
            )
        ch = line[self._col]
        if ch in ("!", "&", "*"):
            raise YAMLParseError(
                f"Line {self.line_no}: YAML tags/anchors/aliases are not supported."
            )
        if ch == "{":
            return self._parse_mapping()
        if ch == "[":
            return self._parse_sequence()
        if ch == '"':
            return self._parse_double_quoted()
        if ch == "'":
            return self._parse_single_quoted()
        return self._parse_plain(
            stop_chars=stop_chars, stop_on_mapping_colon=stop_on_mapping_colon
        )

    def _parse_double_quoted(self) -> str:
        start_line = self.line_no
        self._col += 1  # consume opening "
        buf: list[str] = []
        while True:
            line = self._lines[self._line_idx]
            line_len = len(line)
            if self._col < line_len:
                ch = line[self._col]
                if ch == '"':
                    self._col += 1
                    return _decode_double_quoted("".join(buf), start_line)
                if ch == "\\":
                    if self._col + 1 < line_len:
                        buf.append(ch)
                        buf.append(line[self._col + 1])
                        self._col += 2
                        continue
                    if not self._ensure_next_line():
                        raise YAMLParseError(
                            f"Line {start_line}: unterminated double-quoted string."
                        )
                    buf.append(ch)
                    buf.append("\n")
                    self._line_idx += 1
                    self._col = 0
                    self.line_no += 1
                    continue
                buf.append(ch)
                self._col += 1
                continue
            if not self._ensure_next_line():
                raise YAMLParseError(
                    f"Line {start_line}: unterminated double-quoted string."
                )
            buf.append("\n")
            self._line_idx += 1
            self._col = 0
            self.line_no += 1

    def _parse_single_quoted(self) -> str:
        start_line = self.line_no
        self._col += 1  # consume opening '
        buf: list[str] = []
        while True:
            line = self._lines[self._line_idx]
            line_len = len(line)
            if self._col < line_len:
                ch = line[self._col]
                if ch == "'":
                    if self._col + 1 < line_len and line[self._col + 1] == "'":
                        buf.append("''")
                        self._col += 2
                        continue
                    self._col += 1
                    return _decode_single_quoted("".join(buf))
                buf.append(ch)
                self._col += 1
                continue
            if not self._ensure_next_line():
                raise YAMLParseError(
                    f"Line {start_line}: unterminated single-quoted string."
                )
            buf.append("\n")
            self._line_idx += 1
            self._col = 0
            self.line_no += 1

    def _parse_plain(
        self, *, stop_chars: str, stop_on_mapping_colon: bool = False
    ) -> Any:
        start_line = self.line_no
        line = self._lines[self._line_idx]
        line_len = len(line)
        start = self._col
        while self._col < line_len:
            ch = line[self._col]
            if ch in stop_chars:
                break
            if stop_on_mapping_colon and ch == ":":
                next_col = self._col + 1
                if next_col >= line_len or line[next_col] in (
                    " ",
                    "\t",
                    "\r",
                    ",",
                    "]",
                    "}",
                    "[",
                    "{",
                ):
                    break
            if ch == "#" and self._col > start and line[self._col - 1] in (" ", "\t"):
                break
            self._col += 1
        raw = line[start : self._col].strip()
        return _parse_plain_scalar(raw, start_line)

    def _parse_sequence(self) -> list[Any]:
        start_line = self.line_no
        self._enter_depth()
        try:
            self._col += 1  # consume [
            items: list[Any] = []
            while True:
                self._skip_ws_and_comments()
                line = self._lines[self._line_idx]
                if self._col >= len(line):
                    raise YAMLParseError(
                        f"Line {start_line}: unclosed '[' in YAML flow sequence."
                    )
                if line[self._col] == "]":
                    self._col += 1
                    return items
                items.append(
                    self.parse_value(stop_chars=",]}", stop_on_mapping_colon=True)
                )
                self._skip_ws_and_comments()
                line = self._lines[self._line_idx]
                if self._col >= len(line):
                    raise YAMLParseError(
                        f"Line {start_line}: unclosed '[' in YAML flow sequence."
                    )
                if line[self._col] == ",":
                    self._col += 1
                    continue
                if line[self._col] == "]":
                    self._col += 1
                    return items
                raise YAMLParseError(
                    f"Line {self.line_no}: expected ',' or ']' in YAML flow sequence."
                )
        finally:
            self._exit_depth()

    def _parse_mapping(self) -> dict[Any, Any]:
        start_line = self.line_no
        self._enter_depth()
        try:
            self._col += 1  # consume {
            mapping: dict[Any, Any] = {}
            while True:
                self._skip_ws_and_comments()
                line = self._lines[self._line_idx]
                if self._col >= len(line):
                    raise YAMLParseError(
                        f"Line {start_line}: unclosed '{{' in YAML flow mapping."
                    )
                if line[self._col] == "}":
                    self._col += 1
                    return mapping
                key = self.parse_value(stop_chars=":,}")
                if isinstance(key, (dict, list)):
                    raise YAMLParseError(
                        f"Line {self.line_no}: complex mapping keys are not supported."
                    )
                if key == "<<":
                    raise YAMLParseError(
                        f"Line {self.line_no}: YAML merge keys ('<<') are not supported."
                    )
                self._skip_ws_and_comments()
                line = self._lines[self._line_idx]
                if self._col >= len(line) or line[self._col] != ":":
                    raise YAMLParseError(
                        f"Line {self.line_no}: expected ':' after flow mapping key."
                    )
                self._col += 1
                self._skip_ws_and_comments()
                line = self._lines[self._line_idx]
                if self._col < len(line) and line[self._col] in (",", "}"):
                    value = None
                else:
                    value = self.parse_value(stop_chars=",}")
                if key in mapping:
                    raise YAMLParseError(
                        f"Line {self.line_no}: duplicate YAML mapping key {key!r}."
                    )
                mapping[key] = value
                self._skip_ws_and_comments()
                line = self._lines[self._line_idx]
                if self._col >= len(line):
                    raise YAMLParseError(
                        f"Line {start_line}: unclosed '{{' in YAML flow mapping."
                    )
                if line[self._col] == ",":
                    self._col += 1
                    continue
                if line[self._col] == "}":
                    self._col += 1
                    return mapping
                raise YAMLParseError(
                    f"Line {self.line_no}: expected ',' or '}}' in YAML flow mapping."
                )
        finally:
            self._exit_depth()


class _YAMLParser:
    def __init__(
        self,
        lines: list[tuple[int, str]],
        *,
        ends_with_newline: bool = True,
        max_depth: int = MAX_YAML_NESTING_DEPTH,
    ) -> None:
        self.lines = lines
        self.idx = 0
        self.total = len(lines)
        self.ends_with_newline = ends_with_newline
        self._depth = 0
        self._max_depth = max_depth

    def _enter_depth(self, line_no: int) -> None:
        self._depth += 1
        if self._depth > self._max_depth:
            raise YAMLParseError(
                f"Line {line_no}: YAML nesting depth exceeds maximum ({self._max_depth})."
            )

    def _exit_depth(self) -> None:
        self._depth -= 1

    def _peek_significant(
        self, start: int | None = None
    ) -> tuple[int, int, str] | None:
        pos = self.idx if start is None else start
        while pos < self.total:
            line_no, raw = self.lines[pos]
            _count_indent(raw, line_no)
            cleaned = _strip_comment(raw)
            if cleaned.strip():
                indent = _count_indent(cleaned, line_no)
                return pos, indent, cleaned
            pos += 1
        return None

    def _advance_blank_and_comments(self) -> None:
        sig = self._peek_significant()
        self.idx = self.total if sig is None else sig[0]

    def parse_document(self) -> Any:
        self._advance_blank_and_comments()
        if self.idx >= self.total:
            return None
        sig = self._peek_significant()
        assert sig is not None
        pos, indent, _cleaned = sig
        if indent != 0:
            line_no, _ = self.lines[pos]
            raise YAMLParseError(f"Line {line_no}: unexpected top-level indentation.")
        value = self.parse_node(min_indent=0)
        self._advance_blank_and_comments()
        if self.idx < self.total:
            line_no, _ = self.lines[self.idx]
            raise YAMLParseError(
                f"Line {line_no}: unexpected trailing content in YAML document."
            )
        return value

    def parse_node(self, *, min_indent: int) -> Any:
        sig = self._peek_significant()
        if sig is None:
            return None
        pos, indent, cleaned = sig
        self.idx = pos
        line_no, _ = self.lines[pos]
        content = cleaned[indent:]
        _validate_unsupported_prefix(content, line_no)
        if content == "-" or content.startswith("- "):
            return self._parse_sequence(indent)
        if content.startswith(("{", "[")):
            self.idx = pos + 1
            return self._parse_multiline_flow(content, line_no)
        if content.startswith(('"', "'")):
            colon_idx = _find_mapping_colon(content)
            if colon_idx is not None:
                return self._parse_mapping(indent)
            self.idx = pos + 1
            return self._parse_multiline_flow(content, line_no)
        colon_idx = _find_mapping_colon(content)
        if colon_idx is not None:
            return self._parse_mapping(indent)
        return self._parse_scalar_line(content, line_no, parent_indent=indent)

    def _parse_multiline_flow(self, initial: str, start_line: int) -> Any:
        def _fetch_next() -> str | None:
            if self.idx >= self.total:
                return None
            _, raw = self.lines[self.idx]
            self.idx += 1
            return raw

        parser = _FlowParser(
            initial,
            start_line,
            fetch_line=_fetch_next,
            initial_depth=self._depth,
            max_depth=self._max_depth,
        )
        value = parser.parse_value()
        parser.check_trailing()
        return value

    def _parse_scalar_line(self, text: str, line_no: int, *, parent_indent: int) -> Any:
        stripped = text.strip()
        _validate_unsupported_prefix(stripped, line_no)
        header_match = _BLOCK_SCALAR_HEADER_RE.fullmatch(stripped)
        if header_match is not None:
            self.idx += 1
            return self._parse_block_scalar(
                style=header_match.group(1),
                modifiers=header_match.group(2),
                parent_indent=parent_indent,
                header_line=line_no,
            )
        if stripped.startswith(("{", "[", '"', "'")):
            self.idx += 1
            return self._parse_multiline_flow(stripped, line_no)
        self.idx += 1
        return _parse_plain_scalar(stripped, line_no)

    def _parse_block_scalar(
        self,
        *,
        style: str,
        modifiers: str,
        parent_indent: int,
        header_line: int,
    ) -> str:
        chomp = "clip"
        explicit_indent: int | None = None
        for ch in modifiers:
            if ch == "-":
                chomp = "strip"
            elif ch == "+":
                chomp = "keep"
            elif ch.isdigit():
                explicit_indent = int(ch)
        block_indent: int | None = (
            parent_indent + explicit_indent if explicit_indent is not None else None
        )
        collected: list[str] = []
        while self.idx < self.total:
            line_no, raw = self.lines[self.idx]
            indent = 0
            while indent < len(raw) and raw[indent] == " ":
                indent += 1
            if (
                indent < len(raw)
                and raw[indent] == "\t"
                and (
                    (block_indent is None and indent <= parent_indent)
                    or (block_indent is not None and indent < block_indent)
                )
            ):
                raise YAMLParseError(
                    f"Line {line_no}: tabs are not allowed in YAML indentation."
                )
            if not raw.strip(" "):
                if block_indent is not None and indent > block_indent:
                    collected.append(raw[block_indent:])
                else:
                    collected.append("")
                self.idx += 1
                continue
            if block_indent is None:
                if indent <= parent_indent:
                    break
                block_indent = indent
            elif indent < block_indent:
                break
            collected.append(raw[block_indent:])
            self.idx += 1

        if not collected:
            return ""
        last_line_has_nl = self.idx < self.total or self.ends_with_newline
        # Separate trailing empty lines for chomping
        trailing_count = 0
        while (
            trailing_count < len(collected)
            and collected[len(collected) - 1 - trailing_count] == ""
        ):
            trailing_count += 1
        body = collected[: len(collected) - trailing_count]
        if style == "|":
            result = "\n".join(body)
        else:
            # Folded '>' scalar
            parts: list[str] = []
            prev_indented = False
            blank_run = 0
            for line in body:
                if line == "":
                    blank_run += 1
                    continue
                is_indented = line.startswith((" ", "\t"))
                if not parts:
                    parts.append(line)
                elif blank_run > 0:
                    parts.append("\n" * blank_run + line)
                elif is_indented or prev_indented:
                    parts.append("\n" + line)
                else:
                    parts.append(" " + line)
                blank_run = 0
                prev_indented = is_indented
            result = "".join(parts)

        if not body and chomp != "keep":
            return ""
        if chomp == "strip":
            return result
        if chomp == "keep":
            kept_trailing = (
                trailing_count if last_line_has_nl else max(0, trailing_count - 1)
            )
            if body:
                extra = 1 if last_line_has_nl or trailing_count > 0 else 0
                return result + "\n" * (extra + kept_trailing)
            return "\n" * kept_trailing
        return result + (
            "\n" if (body and (last_line_has_nl or trailing_count > 0)) else ""
        )

    def _parse_mapping(self, map_indent: int) -> dict[Any, Any]:
        mapping: dict[Any, Any] = {}
        entered = False
        try:
            while True:
                sig = self._peek_significant()
                if sig is None:
                    break
                pos, indent, cleaned = sig
                if indent < map_indent:
                    break
                if indent > map_indent:
                    line_no, _ = self.lines[pos]
                    raise YAMLParseError(
                        f"Line {line_no}: unexpected indentation inside mapping."
                    )
                content = cleaned[indent:]
                if content == "-" or content.startswith("- "):
                    break
                line_no, _ = self.lines[pos]
                if not entered:
                    self._enter_depth(line_no)
                    entered = True
                colon_idx = _find_mapping_colon(content)
                if colon_idx is None:
                    raise YAMLParseError(
                        f"Line {line_no}: expected ':' in YAML mapping entry."
                    )
                key = _parse_key_token(content[:colon_idx], line_no)
                rest = content[colon_idx + 1 :].lstrip()
                self.idx = pos + 1
                if rest:
                    value = self._parse_inline_or_multiline_value(
                        rest, line_no, parent_indent=map_indent
                    )
                else:
                    next_sig = self._peek_significant()
                    if next_sig is None:
                        value = None
                    else:
                        _, next_indent, next_cleaned = next_sig
                        next_content = next_cleaned[next_indent:]
                        if next_indent > map_indent:
                            value = self.parse_node(min_indent=next_indent)
                        elif next_indent == map_indent and (
                            next_content == "-" or next_content.startswith("- ")
                        ):
                            value = self._parse_sequence(next_indent)
                        else:
                            value = None
                if key in mapping:
                    raise YAMLParseError(
                        f"Line {line_no}: duplicate YAML mapping key {key!r}."
                    )
                mapping[key] = value
            return mapping
        finally:
            if entered:
                self._exit_depth()

    def _parse_inline_or_multiline_value(
        self, rest: str, line_no: int, *, parent_indent: int
    ) -> Any:
        _validate_unsupported_prefix(rest, line_no)
        header_match = _BLOCK_SCALAR_HEADER_RE.fullmatch(rest.strip())
        if header_match is not None:
            return self._parse_block_scalar(
                style=header_match.group(1),
                modifiers=header_match.group(2),
                parent_indent=parent_indent,
                header_line=line_no,
            )
        if rest.startswith(("{", "[", '"', "'")):
            return self._parse_multiline_flow(rest, line_no)
        return _parse_plain_scalar(rest, line_no)

    def _parse_sequence(self, seq_indent: int) -> list[Any]:
        items: list[Any] = []
        entered = False
        try:
            while True:
                sig = self._peek_significant()
                if sig is None:
                    break
                pos, indent, cleaned = sig
                if indent < seq_indent:
                    break
                if indent > seq_indent:
                    line_no, _ = self.lines[pos]
                    raise YAMLParseError(
                        f"Line {line_no}: unexpected indentation inside sequence."
                    )
                content = cleaned[indent:]
                if not (content == "-" or content.startswith("- ")):
                    break
                line_no, _ = self.lines[pos]
                if not entered:
                    self._enter_depth(line_no)
                    entered = True
                after_dash = content[1:]
                if not after_dash:
                    self.idx = pos + 1
                    next_sig = self._peek_significant()
                    if next_sig is not None and next_sig[1] > seq_indent:
                        items.append(self.parse_node(min_indent=next_sig[1]))
                    else:
                        items.append(None)
                    continue

                # Preserve exact column offset for nested inline mapping/sequence after '-'
                leading_spaces = len(after_dash) - len(after_dash.lstrip(" "))
                item_indent = seq_indent + 1 + leading_spaces
                rest = after_dash.lstrip(" ")
                _validate_unsupported_prefix(rest, line_no)
                if rest == "-" or rest.startswith("- "):
                    # Nested sequence on same line: `- - x`
                    synthetic_line = (" " * item_indent) + rest
                    orig = self.lines[pos]
                    self.lines[pos] = (line_no, synthetic_line)
                    self.idx = pos
                    try:
                        items.append(self._parse_sequence(item_indent))
                    finally:
                        self.lines[pos] = orig
                    continue

                colon_idx = _find_mapping_colon(rest)
                if colon_idx is not None and not rest.startswith(("{", "[")):
                    synthetic_line = (" " * item_indent) + rest
                    orig = self.lines[pos]
                    self.lines[pos] = (line_no, synthetic_line)
                    self.idx = pos
                    try:
                        items.append(self._parse_mapping(item_indent))
                    finally:
                        self.lines[pos] = orig
                    continue

                self.idx = pos + 1
                items.append(
                    self._parse_inline_or_multiline_value(
                        rest, line_no, parent_indent=seq_indent
                    )
                )
            return items
        finally:
            if entered:
                self._exit_depth()


def _split_single_yaml_document(
    text: str,
) -> tuple[list[tuple[int, str]], bool]:
    """Extract lines of a single YAML document, rejecting multi-document streams."""
    if text.startswith("\ufeff"):
        text = text[1:]
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    ends_with_newline = normalized.endswith("\n")
    raw_lines = normalized.split("\n")
    if ends_with_newline:
        raw_lines.pop()
    docs: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    seen_end_marker = False
    for idx, line in enumerate(raw_lines, start=1):
        if line.startswith("%"):
            if line.startswith("%YAML "):
                if docs or any(_strip_comment(item).strip() for _, item in current):
                    raise YAMLParseError(f"Line {idx}: unexpected YAML directive.")
                continue
            raise YAMLParseError(f"Line {idx}: unsupported YAML directive {line!r}.")
        if _is_doc_start(line):
            if current:
                docs.append(current)
                current = []
            seen_end_marker = False
            inline = line[3:].strip()
            if inline:
                current.append((idx, inline))
            continue
        if _is_doc_end(line):
            if current:
                docs.append(current)
                current = []
            seen_end_marker = True
            continue
        if seen_end_marker and _strip_comment(line).strip():
            raise YAMLParseError(
                f"Line {idx}: unexpected content after YAML document end marker '...'."
            )
        current.append((idx, line))
    if current:
        docs.append(current)

    non_empty = [
        doc for doc in docs if any(_strip_comment(raw).strip() for _, raw in doc)
    ]
    if len(non_empty) > 1:
        raise YAMLParseError(
            "Multi-document YAML streams are not supported for single-object input."
        )
    return (non_empty[0] if non_empty else []), (ends_with_newline or seen_end_marker)


def parse_yaml_text(text: str) -> Any:
    """Parse one bounded YAML document into Python objects without PyYAML."""
    lines, ends_with_newline = _split_single_yaml_document(text)
    if not lines:
        return None
    try:
        return _YAMLParser(lines, ends_with_newline=ends_with_newline).parse_document()
    except RecursionError:
        raise YAMLParseError(
            f"YAML nesting depth exceeds maximum ({MAX_YAML_NESTING_DEPTH})."
        ) from None


def parse_structured_bytes(
    raw: bytes,
    *,
    source_name: str | None = None,
    error_message: str = "Unable to read the structured input file.",
    invalid_reason: str = "structured_input_invalid",
    yaml_reason: str = "yaml_parse_error",
    type_error_message: str | None = None,
    expect_object: bool = True,
) -> Any:
    """Decode UTF-8 bytes as strict JSON or pure-Python YAML and validate container type."""
    try:
        text = raw.decode("utf-8")
    except UnicodeError as exc:
        raise ValidationError(
            error_message,
            details={"reason": invalid_reason},
        ) from exc

    lowered = (source_name or "").strip().lower()
    if lowered.endswith(".json"):
        try:
            parsed = strict_json_loads(text)
        except (ValueError, RecursionError):
            raise ValidationError(
                error_message,
                details={"reason": invalid_reason},
            ) from None
    elif lowered.endswith((".yaml", ".yml")):
        try:
            parsed = parse_yaml_text(text)
        except (YAMLParseError, RecursionError) as exc:
            detail = (
                exc
                if isinstance(exc, YAMLParseError)
                else f"YAML nesting depth exceeds maximum ({MAX_YAML_NESTING_DEPTH})."
            )
            raise ValidationError(
                f"{error_message} ({detail})",
                details={"reason": yaml_reason},
            ) from None
    else:
        stripped = text.lstrip()
        parsed = None
        if stripped.startswith(("{", "[")):
            try:
                parsed = strict_json_loads(text)
            except ValueError as json_exc:
                if "duplicate JSON key" in str(
                    json_exc
                ) or "non-finite JSON number" in str(json_exc):
                    raise ValidationError(
                        error_message,
                        details={"reason": invalid_reason},
                    ) from None
                try:
                    parsed = parse_yaml_text(text)
                except (YAMLParseError, RecursionError) as yaml_exc:
                    detail = (
                        yaml_exc
                        if isinstance(yaml_exc, YAMLParseError)
                        else f"YAML nesting depth exceeds maximum ({MAX_YAML_NESTING_DEPTH})."
                    )
                    raise ValidationError(
                        f"{error_message} ({detail})",
                        details={"reason": yaml_reason},
                    ) from None
            except RecursionError:
                raise ValidationError(
                    error_message,
                    details={"reason": invalid_reason},
                ) from None
        else:
            try:
                parsed = parse_yaml_text(text)
            except (YAMLParseError, RecursionError) as yaml_exc:
                detail = (
                    yaml_exc
                    if isinstance(yaml_exc, YAMLParseError)
                    else f"YAML nesting depth exceeds maximum ({MAX_YAML_NESTING_DEPTH})."
                )
                raise ValidationError(
                    f"{error_message} ({detail})",
                    details={"reason": yaml_reason},
                ) from None

    if expect_object and not isinstance(parsed, dict):
        raise ValidationError(
            type_error_message
            or "Structured input must be a JSON or YAML mapping object.",
            details={"reason": invalid_reason},
        )
    return parsed


def load_structured_file_or_stdin(
    path: str,
    *,
    allow_stdin: bool = True,
    require_private: bool = True,
    require_private_if_secrets: bool = True,
    max_bytes: int = MAX_RECORD_BYTES,
    error_message: str = "Unable to read the structured input file.",
    invalid_reason: str = "structured_input_invalid",
    yaml_reason: str = "yaml_parse_error",
    type_error_message: str | None = None,
    expect_object: bool = True,
    include_request_outcome: bool = False,
) -> Any:
    """Read one bounded JSON or YAML object from a local file or piped stdin ('-')."""
    if path == "-" and not allow_stdin:
        details: dict[str, Any] = {"reason": invalid_reason}
        if include_request_outcome:
            details["request_outcome"] = "not_sent"
        raise ValidationError(
            "Standard input '-' is not supported for this input; use a saved file path.",
            details=details,
        )
    try:
        raw, is_private = read_record_or_stdin_bytes_with_privacy(
            path,
            allow_stdin=allow_stdin,
            require_private=require_private,
            max_bytes=max_bytes,
        )
    except ValidationError as exc:
        if include_request_outcome and "request_outcome" not in exc.details:
            exc.details["request_outcome"] = "not_sent"
        raise
    except (OSError, ValueError):
        details = {"reason": invalid_reason}
        if include_request_outcome:
            details["request_outcome"] = "not_sent"
        raise ValidationError(error_message, details=details) from None

    try:
        parsed = parse_structured_bytes(
            raw,
            source_name=None if path == "-" else path,
            error_message=error_message,
            invalid_reason=invalid_reason,
            yaml_reason=yaml_reason,
            type_error_message=type_error_message,
            expect_object=expect_object,
        )
    except ValidationError as exc:
        if include_request_outcome and "request_outcome" not in exc.details:
            exc.details["request_outcome"] = "not_sent"
        raise

    if require_private_if_secrets and not require_private and path != "-":
        try:
            enforce_private_if_secret_bearing(
                parsed,
                path=Path(path).expanduser(),
                is_private=is_private,
            )
        except ValidationError as exc:
            if include_request_outcome and "request_outcome" not in exc.details:
                exc.details["request_outcome"] = "not_sent"
            raise
    return parsed
