#!/usr/bin/env python3
"""Offline stdlib-only helper for agent route payload generation and result analysis."""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import stat
import statistics
import struct
import sys
import tempfile
import uuid
import zlib
from contextlib import suppress
from pathlib import Path
from typing import Any

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2

MAX_PROMPTS_BYTES = 8_000_000
MAX_REF_BYTES = 16_000_000
MAX_RESPONSE_BYTES = 16_000_000

_COLOR_RGB: dict[str, tuple[int, int, int]] = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
}
_REMOTE_EXECUTION_FLAGS = frozenset(
    {
        "--base-url",
        "--api-key-file",
        "--api-key-stdin",
        "--suites",
        "--ca-bundle",
        "--concurrency",
        "--timeout",
        "--max-tokens",
        "--temperature",
        "--top-p",
        "--seed",
        "--extra-body-json",
        "--save-logprobs-ref",
        "--compare-logprobs-ref",
        "--model",
    }
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

DEFAULT_KL_PROMPTS = (
    "Explain in one concise sentence why KV cache isolation matters in multi-tenant LLM serving.",
    "Write a Python function def clamp(x: int, lo: int, hi: int) -> int using only built-ins.",
    "请用一句话说明推理引擎前缀缓存 (prefix caching) 命中与多租户隔离的关系。",
    "Summarize the difference between FP8 and W4A4 weight quantization for tool-calling stability.",
)


class ProbeError(Exception):
    """Structured error carrying exit code and safe machine-readable metadata."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "validation_error",
        reason: str = "invalid_argument",
        exit_code: int = EXIT_USAGE,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.reason = reason
        self.exit_code = exit_code
        self.details = dict(details or {})


def render_error_payload(err: ProbeError) -> dict[str, Any]:
    """Build a structured JSON error envelope without echoing secrets."""
    safe_message = _redact_inline_secrets(err.message)
    safe_details = _redact_value({"reason": err.reason, **err.details})
    return {
        "ok": False,
        "error": err.reason or err.code,
        "code": err.code,
        "reason": err.reason,
        "message": safe_message,
        "errors": [
            {
                "code": err.code,
                "message": safe_message,
                "details": safe_details,
            }
        ],
    }


def strict_json_loads(raw: str | bytes) -> Any:
    """Parse JSON while rejecting duplicate object keys and non-finite numbers."""

    def _uniq_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k}")
            out[k] = v
        return out

    def _finite_num(text: str) -> float:
        val = float(text)
        if not math.isfinite(val):
            raise ValueError("non-finite JSON number")
        return val

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"invalid JSON constant: {tok}")

    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    return json.loads(
        text,
        object_pairs_hook=_uniq_pairs,
        parse_float=_finite_num,
        parse_constant=_reject_const,
    )


def _open_readonly_nofollow(path: Path) -> Any:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise


def read_bounded_regular_file(path_str: str, *, max_bytes: int, label: str) -> bytes:
    """Read a regular non-symlink file with bounded size."""
    if not path_str.strip() or any(c in path_str for c in "\n\r\x00"):
        raise ProbeError(
            f"{label} must be a valid single-line file path.", reason="invalid_path"
        )
    path = Path(path_str).expanduser()
    try:
        with _open_readonly_nofollow(path) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ProbeError(
                    f"{label} must be a regular file.",
                    reason="not_regular_file",
                    details={"path": str(path)},
                )
            data = stream.read(max_bytes + 1)
    except ProbeError:
        raise
    except OSError as exc:
        raise ProbeError(
            f"Cannot read {label}: {path}",
            reason="unreadable_file",
            details={"path": str(path), "os_error": type(exc).__name__},
        ) from None
    if len(data) > max_bytes:
        raise ProbeError(
            f"{label} exceeds maximum allowed size ({max_bytes} bytes).",
            reason="file_too_large",
            details={"path": str(path), "max_bytes": max_bytes},
        )
    return data


def _check_parent_dir(parent: Path, *, create: bool, label: str) -> None:
    if create and not os.path.lexists(parent):
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ProbeError(
                f"Cannot create parent directory for {label}.",
                reason="destination_unavailable",
                details={"path": str(parent), "os_error": type(exc).__name__},
            ) from None
    if not os.path.lexists(parent):
        return
    try:
        info = os.lstat(parent)
        if stat.S_ISLNK(info.st_mode):
            if info.st_uid != 0:
                raise ProbeError(
                    f"{label} parent directory cannot be a user-owned symbolic link.",
                    reason="destination_unsafe",
                    details={"path": str(parent)},
                )
            info = os.stat(parent)
    except ProbeError:
        raise
    except OSError as exc:
        raise ProbeError(
            f"Cannot inspect parent directory for {label}.",
            reason="destination_unavailable",
            details={"path": str(parent), "os_error": type(exc).__name__},
        ) from None
    if not stat.S_ISDIR(info.st_mode):
        raise ProbeError(
            f"Parent path for {label} is not a directory.",
            reason="destination_unavailable",
            details={"path": str(parent)},
        )


def check_new_output_path(path_str: str, *, label: str) -> Path:
    """Validate that an output destination path is valid and does not already exist."""
    raw = str(path_str)
    stripped = raw.strip()
    if not stripped or stripped == "-" or any(c in raw for c in "\n\r\x00"):
        raise ProbeError(
            f"{label} must be a non-empty single-line file path (not '-').",
            reason="invalid_output_path",
            details={"label": label},
        )
    dest = Path(stripped).expanduser()
    if dest.exists() or os.path.lexists(dest):
        raise ProbeError(
            f"{label} destination already exists and will not be overwritten: {dest}",
            reason="destination_exists",
            details={"path": str(dest), "label": label},
        )
    _check_parent_dir(dest.parent, create=False, label=label)
    return dest


def _check_private_meta(
    info: os.stat_result, role: str, expected: tuple[int, int] | None
) -> tuple[int, int]:
    ok = (
        stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.getuid()
    )
    if not ok or (info.st_mode & 0o077) != 0:
        raise OSError(f"unexpected {role} file metadata")
    ident = (info.st_dev, info.st_ino)
    if expected is not None and ident != expected:
        raise OSError(f"{role} file changed before atomic replace")
    return ident


def write_private_json_atomic(path_str: str, payload: Any, *, label: str) -> Path:
    """Atomically create a new 0600 JSON file using O_CREAT | O_EXCL (never overwrite)."""
    dest = check_new_output_path(path_str, label=label)
    _check_parent_dir(dest.parent, create=True, label=label)
    rendered = (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    dfd: int | None = None
    created = False
    dest_id: tuple[int, int] | None = None
    tmp_path: str | None = None
    replaced = False
    try:
        dfd = os.open(dest, flags, 0o600)
        created = True
        dest_id = _check_private_meta(os.fstat(dfd), "destination", None)
        os.close(dfd)
        dfd = None

        tfd, tmp_path = tempfile.mkstemp(
            prefix=f".{dest.name}.",
            suffix=".tmp",
            dir=dest.parent,
        )
        try:
            os.fchmod(tfd, 0o600)
            tmp_id = _check_private_meta(os.fstat(tfd), "temporary", None)
            stream = os.fdopen(tfd, "w", encoding="utf-8")
        except BaseException:
            with suppress(OSError):
                os.close(tfd)
            raise
        with stream:
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
        _check_private_meta(os.lstat(dest), "destination", dest_id)
        _check_private_meta(os.lstat(tmp_path), "temporary", tmp_id)
        os.replace(tmp_path, dest)
        replaced = True
        return dest
    except FileExistsError:
        raise ProbeError(
            f"{label} destination already exists and will not be overwritten: {dest}",
            reason="destination_exists",
            details={"path": str(dest), "label": label},
        ) from None
    except OSError as exc:
        raise ProbeError(
            f"Cannot write {label}: {dest}",
            reason="destination_unavailable",
            details={"path": str(dest), "os_error": type(exc).__name__},
        ) from None
    finally:
        if dfd is not None:
            with suppress(OSError):
                os.close(dfd)
        if not replaced:
            if tmp_path is not None:
                with suppress(OSError):
                    os.unlink(tmp_path)
            if created and dest_id is not None:
                with suppress(OSError):
                    _check_private_meta(os.lstat(dest), "destination", dest_id)
                    os.unlink(dest)


def load_kl_prompts(path_str: str) -> list[str]:
    """Load non-empty prompts from a UTF-8 text file or JSON string array."""
    raw = read_bounded_regular_file(
        path_str, max_bytes=MAX_PROMPTS_BYTES, label="--prompts-file"
    )
    try:
        text = raw.decode("utf-8")
    except UnicodeError:
        raise ProbeError(
            "--prompts-file must be valid UTF-8.",
            reason="invalid_prompts_file",
            details={"path": path_str},
        ) from None
    stripped = text.strip()
    if stripped.startswith("["):
        with suppress(ValueError):
            parsed = strict_json_loads(stripped)
            if (
                isinstance(parsed, list)
                and parsed
                and all(isinstance(x, str) and x.strip() for x in parsed)
            ):
                return [x.strip() for x in parsed]
    prompts = [line.strip() for line in text.splitlines() if line.strip()]
    if not prompts:
        raise ProbeError(
            "--prompts-file must contain at least one non-empty prompt.",
            reason="invalid_prompts_file",
            details={"path": path_str},
        )
    return prompts


def _has_think_markup(text: str) -> bool:
    low = text.lower()
    return "<think>" in low or "</think>" in low


def _strip_clean_inline_think(text: str) -> tuple[str, bool, bool]:
    """Strip balanced <think>...</think> blocks and detect unclosed/stray tags."""
    had_tags = _has_think_markup(text)
    if not had_tags:
        return text.strip(), False, False
    for match in _THINK_BLOCK_RE.finditer(text):
        inner = match.group(0)[len("<think>") : -len("</think>")]
        if _has_think_markup(inner):
            return text.strip(), True, True
    stripped = _THINK_BLOCK_RE.sub(" ", text).strip()
    leaked = _has_think_markup(stripped)
    return stripped, True, leaked


def _build_needle_prompt(
    *, target_tokens: int, service: str, port: int, checksum: str
) -> tuple[str, float, int]:
    """Generate realistic cluster telemetry filler with a JSON needle at ~55% depth."""
    target_chars = max(1024, target_tokens * 4)
    needle_json = json.dumps(
        {"service": service, "port": port, "checksum": checksum},
        ensure_ascii=False,
    )
    needle_line = f"[CONFIG_RECORD service_override] {needle_json}"
    components = (
        "scheduler",
        "router",
        "kv-cache",
        "worker-pool",
        "ingress",
        "healthz",
    )
    regions = ("cn-hangzhou", "us-west-2", "eu-central-1", "ap-southeast-1")
    lines: list[str] = []
    char_count = 0
    idx = 0
    while char_count < target_chars:
        comp = components[idx % len(components)]
        reg = regions[(idx // 3) % len(regions)]
        lat = 12 + ((idx * 17) % 185)
        qps = 40 + ((idx * 31) % 320)
        line = (
            f"2026-12-08T10:{(idx // 60) % 60:02d}:{idx % 60:02d}Z "
            f"INFO [{comp}@{reg}] shard={idx:04d} active_slots={(idx % 16) + 1} "
            f"queue_depth={idx % 9} p95_ms={lat} throughput_rps={qps} state=healthy"
        )
        lines.append(line)
        char_count += len(line) + 1
        idx += 1

    insert_at = max(1, min(len(lines) - 1, round(len(lines) * 0.55)))
    prefix_chars = sum(len(x) + 1 for x in lines[:insert_at])
    lines.insert(insert_at, needle_line)
    filler = "\n".join(lines)
    depth_ratio = prefix_chars / max(len(filler), 1)
    est_tokens = max(1, len(filler) // 4)
    return filler, depth_ratio, est_tokens


def generate_needle_prompt(
    *, context_tokens: int = 8192, seed_token: str | None = None
) -> dict[str, Any]:
    """Build an offline long-context needle test payload for external inspection."""
    if type(context_tokens) is not int or not (1024 <= context_tokens <= 1_048_576):
        raise ProbeError(
            "--context-tokens must be between 1024 and 1048576.",
            reason="out_of_range",
            details={"option": "--context-tokens", "min": 1024, "max": 1_048_576},
        )
    if seed_token is not None:
        cleaned_seed = seed_token.strip()
        if (
            not cleaned_seed
            or len(cleaned_seed) > 64
            or any(c.isspace() for c in cleaned_seed)
        ):
            raise ProbeError(
                "--seed-token must be a short non-whitespace token.",
                reason="invalid_seed_token",
            )
        token_hex = cleaned_seed
    else:
        token_hex = uuid.uuid4().hex[:16]
    digest_num = sum(ord(ch) * (i + 1) for i, ch in enumerate(token_hex))
    service = f"svc-{token_hex[:6]}"
    port = 18000 + (digest_num % 20000)
    checksum = f"chk-{token_hex[:8]}"
    reserve = min(512, max(128, context_tokens // 2))
    target_prompt_tokens = max(256, context_tokens - reserve - 64)
    prompt, depth_ratio, est_tokens = _build_needle_prompt(
        target_tokens=target_prompt_tokens,
        service=service,
        port=port,
        checksum=checksum,
    )
    return {
        "mode": "offline_needle_generate",
        "context_tokens": context_tokens,
        "estimated_prompt_tokens": est_tokens,
        "needle_depth_ratio": round(depth_ratio, 4),
        "expected": {"service": service, "port": port, "checksum": checksum},
        "prompt": prompt,
    }


def _finite_float(val: Any) -> float | None:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (OverflowError, ValueError, TypeError):
        return None
    return fv if math.isfinite(fv) else None


def _validate_top_k(top_k: int | None) -> int | None:
    if top_k is None:
        return None
    if type(top_k) is not int or top_k < 1:
        raise ProbeError(
            "--top-k must be a positive integer (>= 1).",
            reason="out_of_range",
            details={"option": "--top-k", "min": 1},
        )
    return top_k


def _infer_ranked_top_k(raw_plp: list[Any]) -> int | None:
    """Infer top-K cutoff across ranked vLLM prompt_logprobs entries."""
    inferred: list[int] = []
    for entry in raw_plp:
        if not isinstance(entry, dict) or not entry:
            continue
        if "top_logprobs" in entry and isinstance(entry["top_logprobs"], dict):
            continue
        ranks: list[int] = []
        for val in entry.values():
            if isinstance(val, dict) and _finite_float(val.get("logprob")) is not None:
                rank = val.get("rank")
                if type(rank) is int and rank >= 1:
                    ranks.append(rank)
        if not ranks:
            continue
        rank_set = set(ranks)
        contiguous = 0
        while (contiguous + 1) in rank_set:
            contiguous += 1
        inferred.append(contiguous if contiguous >= 1 else len(ranks))
    if not inferred:
        return None
    return max(1, min(inferred))


def _truncate_top_logprobs(top_map: dict[str, float], top_k: int) -> dict[str, float]:
    if len(top_map) <= top_k:
        return dict(top_map)
    ranked = sorted(top_map.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return dict(ranked)


def _infer_record_top_k(parsed: Any) -> int | None:
    if not isinstance(parsed, dict) or "prompts" in parsed or "choices" not in parsed:
        return None
    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    ch = choices[0]
    raw_plp = ch.get("prompt_logprobs")
    if raw_plp is None:
        raw_plp = parsed.get("prompt_logprobs")
    if not isinstance(raw_plp, list) or not raw_plp:
        return None
    return _infer_ranked_top_k(raw_plp)


def _extract_prompt_logprob_positions(
    body: dict[str, Any], *, mode: str, top_k: int | None = None
) -> list[dict[str, Any]] | None:
    """Normalize prompt_logprobs or echo logprobs into a list of position dicts."""
    validated_k = _validate_top_k(top_k)
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    ch = choices[0]

    if mode == "prompt_logprobs":
        raw_plp = ch.get("prompt_logprobs")
        if raw_plp is None:
            raw_plp = body.get("prompt_logprobs")
        if not isinstance(raw_plp, list) or not raw_plp:
            return None
        effective_k = (
            validated_k if validated_k is not None else _infer_ranked_top_k(raw_plp)
        )
        lp_obj = ch.get("logprobs") if isinstance(ch.get("logprobs"), dict) else {}
        tokens_list = (
            lp_obj.get("tokens") if isinstance(lp_obj.get("tokens"), list) else []
        )
        tok_lps = (
            lp_obj.get("token_logprobs")
            if isinstance(lp_obj.get("token_logprobs"), list)
            else []
        )
        positions: list[dict[str, Any]] = []
        for idx, entry in enumerate(raw_plp):
            if not isinstance(entry, dict) or not entry:
                continue
            top_map: dict[str, float] = {}
            actual_tok = (
                tokens_list[idx]
                if idx < len(tokens_list) and isinstance(tokens_list[idx], str)
                else None
            )
            actual_lp: float | None = (
                _finite_float(tok_lps[idx]) if idx < len(tok_lps) else None
            )
            if "top_logprobs" in entry and isinstance(entry["top_logprobs"], dict):
                for tk, lv in entry["top_logprobs"].items():
                    if (lp_v := _finite_float(lv)) is not None:
                        top_map[str(tk)] = lp_v
                if isinstance(entry.get("token"), str):
                    actual_tok = entry["token"]
                if (tlp := _finite_float(entry.get("token_logprob"))) is not None:
                    actual_lp = tlp
                if (
                    actual_lp is None
                    and actual_tok is not None
                    and actual_tok in top_map
                ):
                    actual_lp = top_map[actual_tok]
                if validated_k is not None:
                    top_map = _truncate_top_logprobs(top_map, validated_k)
            else:
                dec_counts: dict[str, int] = {}
                for val in entry.values():
                    if (
                        isinstance(val, dict)
                        and _finite_float(val.get("logprob")) is not None
                    ):
                        dec = val.get("decoded_token")
                        if isinstance(dec, str) and dec:
                            dec_counts[dec] = dec_counts.get(dec, 0) + 1
                ranked_candidates: list[tuple[int, str, float]] = []
                for tk, val in entry.items():
                    if isinstance(val, dict):
                        if (lp_v := _finite_float(val.get("logprob"))) is None:
                            continue
                        dec = val.get("decoded_token")
                        if isinstance(dec, str) and dec:
                            tok_name = (
                                f"id:{tk}"
                                if ("\ufffd" in dec or dec_counts.get(dec, 0) > 1)
                                else dec
                            )
                        else:
                            tok_name = str(tk)
                        rank = val.get("rank")
                        if type(rank) is int:
                            ranked_candidates.append((rank, tok_name, lp_v))
                            if effective_k is not None and rank > effective_k:
                                continue
                        top_map[tok_name] = lp_v
                    elif (lp_v := _finite_float(val)) is not None:
                        top_map[str(tk)] = lp_v
                if not top_map and ranked_candidates:
                    fallback = sorted(
                        ranked_candidates, key=lambda item: (item[0], item[1])
                    )
                    if effective_k is not None:
                        fallback = fallback[:effective_k]
                    for _, fb_tok, fb_lp in fallback:
                        top_map[fb_tok] = fb_lp
                if (
                    actual_lp is None
                    and actual_tok is not None
                    and actual_tok in top_map
                ):
                    actual_lp = top_map[actual_tok]
                if actual_lp is None and ranked_candidates and effective_k is not None:
                    top_entries = [
                        item
                        for item in ranked_candidates
                        if 1 <= item[0] <= effective_k
                    ]
                    extra_entries = [
                        item for item in ranked_candidates if item[0] > effective_k
                    ]
                    if (
                        len(top_entries) == effective_k
                        and {item[0] for item in top_entries}
                        == set(range(1, effective_k + 1))
                        and len(extra_entries) == 1
                    ):
                        actual_tok = extra_entries[0][1]
                        actual_lp = extra_entries[0][2]
                if validated_k is not None:
                    top_map = _truncate_top_logprobs(top_map, validated_k)
            if top_map:
                positions.append(
                    {
                        "position": idx,
                        "token": actual_tok,
                        "token_logprob": actual_lp,
                        "top_logprobs": top_map,
                    }
                )
        return positions if positions else None

    lp = ch.get("logprobs")
    if not isinstance(lp, dict):
        return None
    top_lps = lp.get("top_logprobs")
    if not isinstance(top_lps, list) or not top_lps:
        return None
    tokens = lp.get("tokens") if isinstance(lp.get("tokens"), list) else []
    token_lps = (
        lp.get("token_logprobs") if isinstance(lp.get("token_logprobs"), list) else []
    )
    positions = []
    for idx, entry in enumerate(top_lps):
        if not isinstance(entry, dict) or not entry:
            continue
        top_map = {}
        for tk, val in entry.items():
            raw_v = val.get("logprob") if isinstance(val, dict) else val
            if (lp_v := _finite_float(raw_v)) is not None:
                top_map[str(tk)] = lp_v
        if not top_map:
            continue
        tok_s = (
            tokens[idx] if idx < len(tokens) and isinstance(tokens[idx], str) else None
        )
        tok_lp = _finite_float(token_lps[idx]) if idx < len(token_lps) else None
        if tok_lp is None and tok_s is not None and tok_s in top_map:
            tok_lp = top_map[tok_s]
        if validated_k is not None:
            top_map = _truncate_top_logprobs(top_map, validated_k)
        positions.append(
            {
                "position": idx,
                "token": tok_s,
                "token_logprob": tok_lp,
                "top_logprobs": top_map,
            }
        )
    return positions if positions else None


def _clean_top_logprobs(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for tk, val in raw.items():
        if (fv := _finite_float(val)) is not None:
            if fv > 1e-6:
                raise ProbeError(
                    "Logprob values must be non-positive (<= 0).",
                    reason="invalid_logprobs_value",
                    details={"token": str(tk)},
                )
            out[str(tk)] = fv
    return out


def _compute_position_kl_and_metrics(
    ref_pos: dict[str, Any], cand_pos: dict[str, Any]
) -> tuple[float, bool, float | None, bool] | None:
    """Compute union-support Top-K KL(p_ref || q_cand), top1 agreement, delta_nll, and token_mismatch."""
    ref_lp = _clean_top_logprobs(ref_pos.get("top_logprobs"))
    cand_lp = _clean_top_logprobs(cand_pos.get("top_logprobs"))
    if not ref_lp or not cand_lp:
        return None

    m_ref = max(ref_lp.values())
    w_ref = {t: math.exp(lp - m_ref) for t, lp in ref_lp.items()}
    z_ref = sum(w_ref.values())
    if z_ref <= 0.0 or not math.isfinite(z_ref):
        return None
    log_z_ref = math.log(z_ref)
    p_ref = {t: w / z_ref for t, w in w_ref.items()}
    log_p_ref = {t: (lp - m_ref - log_z_ref) for t, lp in ref_lp.items()}

    union_tokens = set(ref_lp) | set(cand_lp)
    missing = [t for t in ref_lp if t not in cand_lp]
    cand_vals: dict[str, float] = {}
    if missing:
        min_obs_lp = min(cand_lp.values())
        cand_mass = sum(math.exp(min(lp, 0.0)) for lp in cand_lp.values())
        tail_mass = max(1e-12, 1.0 - cand_mass)
        floor_lp = min(
            min_obs_lp - 1e-6,
            math.log(max(tail_mass / len(missing), 1e-12)),
        )
        for t in union_tokens:
            cand_vals[t] = cand_lp.get(t, floor_lp)
    else:
        for t in union_tokens:
            cand_vals[t] = cand_lp[t]

    m_cand = max(cand_vals.values())
    w_cand = {t: math.exp(lp - m_cand) for t, lp in cand_vals.items()}
    z_cand = sum(w_cand.values())
    if z_cand <= 0.0 or not math.isfinite(z_cand):
        return None
    log_z_cand = math.log(z_cand)
    log_q_cand = {t: (lp - m_cand - log_z_cand) for t, lp in cand_vals.items()}

    kl = sum(p_ref[t] * (log_p_ref[t] - log_q_cand[t]) for t in ref_lp)
    if not math.isfinite(kl):
        return None
    if abs(kl) < 1e-15 or kl < 0.0:
        kl = 0.0

    ref_top1 = max(ref_lp.items(), key=lambda kv: (kv[1], kv[0]))[0]
    cand_top1 = max(cand_lp.items(), key=lambda kv: (kv[1], kv[0]))[0]
    top1_ok = ref_top1 == cand_top1

    delta_nll: float | None = None
    ref_tok = ref_pos.get("token") if isinstance(ref_pos.get("token"), str) else None
    cand_tok = cand_pos.get("token") if isinstance(cand_pos.get("token"), str) else None
    tok_mismatch = bool(
        ref_tok is not None and cand_tok is not None and ref_tok != cand_tok
    )
    ref_tok_lp = _finite_float(ref_pos.get("token_logprob"))
    cand_tok_lp = _finite_float(cand_pos.get("token_logprob"))
    if (ref_tok_lp is not None and ref_tok_lp > 1e-6) or (
        cand_tok_lp is not None and cand_tok_lp > 1e-6
    ):
        raise ProbeError(
            "token_logprob values must be non-positive (<= 0).",
            reason="invalid_logprobs_value",
        )
    if not tok_mismatch:
        actual_tok = ref_tok if ref_tok is not None else cand_tok
        if actual_tok is not None:
            if ref_tok_lp is None:
                ref_tok_lp = ref_lp.get(actual_tok)
            if cand_tok_lp is None:
                cand_tok_lp = cand_lp.get(actual_tok)
        if (ref_tok_lp is not None and ref_tok_lp > 1e-6) or (
            cand_tok_lp is not None and cand_tok_lp > 1e-6
        ):
            raise ProbeError(
                "token_logprob values must be non-positive (<= 0).",
                reason="invalid_logprobs_value",
            )
        if ref_tok_lp is not None and cand_tok_lp is not None:
            dnll = (-cand_tok_lp) - (-ref_tok_lp)
            if math.isfinite(dnll):
                delta_nll = dnll

    return kl, top1_ok, delta_nll, tok_mismatch


def _normalize_logprobs_record(
    parsed: Any,
    *,
    label: str,
    path_str: str | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    validated_k = _validate_top_k(top_k)
    det = {"path": path_str} if path_str is not None else {}
    if not isinstance(parsed, dict):
        raise ProbeError(
            f"{label} must contain a JSON object.",
            reason="invalid_logprobs_ref",
            details=det,
        )
    if "choices" in parsed and "prompts" not in parsed:
        mode = "prompt_logprobs"
        positions = _extract_prompt_logprob_positions(
            parsed, mode="prompt_logprobs", top_k=validated_k
        )
        if positions is None:
            mode = "echo"
            positions = _extract_prompt_logprob_positions(
                parsed, mode="echo", top_k=validated_k
            )
        if not positions:
            raise ProbeError(
                f"{label} completion payload contains no usable logprobs.",
                reason="invalid_logprobs_ref",
                details=det,
            )
        raw_prompt = parsed.get("prompt")
        prompt_str = (
            raw_prompt
            if isinstance(raw_prompt, str) and raw_prompt
            else "<completion_0>"
        )
        return {
            "version": 1,
            "mode": mode,
            "prompts": [{"prompt": prompt_str, "positions": positions}],
        }
    prompts = parsed.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ProbeError(
            f"{label} must contain a non-empty 'prompts' list or raw completion 'choices'.",
            reason="invalid_logprobs_ref",
            details=det,
        )
    normalized_prompts: list[dict[str, Any]] = []
    for item in prompts:
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            raise ProbeError(
                f"{label} contains malformed prompt entries.",
                reason="invalid_logprobs_ref",
                details=det,
            )
        pos_list = item.get("positions")
        if not isinstance(pos_list, list) or not pos_list:
            raise ProbeError(
                f"{label} contains malformed token positions.",
                reason="invalid_logprobs_ref",
                details=det,
            )
        for pos in pos_list:
            if not isinstance(pos, dict) or not isinstance(
                pos.get("top_logprobs"), dict
            ):
                raise ProbeError(
                    f"{label} contains malformed token logprob entries.",
                    reason="invalid_logprobs_ref",
                    details=det,
                )
        if validated_k is not None:
            new_positions: list[dict[str, Any]] = []
            for pos in pos_list:
                cleaned = _clean_top_logprobs(pos.get("top_logprobs"))
                new_pos = dict(pos)
                new_pos["top_logprobs"] = _truncate_top_logprobs(cleaned, validated_k)
                new_positions.append(new_pos)
            normalized_prompts.append({**item, "positions": new_positions})
        else:
            normalized_prompts.append(item)
    return {
        "version": parsed.get("version", 1),
        "mode": parsed.get("mode", "offline"),
        "prompts": normalized_prompts,
    }


def _load_raw_logprobs_json(path_str: str, *, label: str) -> Any:
    """Read and strictly parse an offline logprobs JSON file without normalizing."""
    raw = read_bounded_regular_file(path_str, max_bytes=MAX_REF_BYTES, label=label)
    try:
        return strict_json_loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ProbeError(
            f"Invalid JSON in {label}: {path_str}",
            reason="invalid_logprobs_ref",
            details={"path": path_str, "error": type(exc).__name__},
        ) from None


def load_logprobs_file(
    path_str: str, *, label: str, top_k: int | None = None
) -> dict[str, Any]:
    """Load and normalize a saved offline logprobs JSON record."""
    parsed = _load_raw_logprobs_json(path_str, label=label)
    return _normalize_logprobs_record(
        parsed, label=label, path_str=path_str, top_k=top_k
    )


def compare_logprob_records(
    ref_record: dict[str, Any],
    cand_record: dict[str, Any],
    *,
    prompts: list[str] | None = None,
    top_k: int | None = None,
    _ref_path: str | None = None,
    _cand_path: str | None = None,
) -> dict[str, Any]:
    """Compute offline KL divergence, Top-1 agreement, and delta_nll without threshold gates."""
    validated_k = _validate_top_k(top_k)
    if validated_k is not None:
        effective_k: int | None = validated_k
    else:
        inferred = [
            k
            for k in (_infer_record_top_k(ref_record), _infer_record_top_k(cand_record))
            if k is not None
        ]
        effective_k = min(inferred) if inferred else None
    ref_norm = _normalize_logprobs_record(
        ref_record, label="--ref", path_str=_ref_path, top_k=effective_k
    )
    cand_norm = _normalize_logprobs_record(
        cand_record, label="--candidate", path_str=_cand_path, top_k=effective_k
    )

    ref_prompts = [item["prompt"] for item in ref_norm["prompts"]]
    cand_prompts = [item["prompt"] for item in cand_norm["prompts"]]
    if ref_prompts != cand_prompts:
        raise ProbeError(
            "Candidate logprobs prompts do not match reference logprobs prompts.",
            reason="prompts_ref_mismatch",
        )
    if prompts is not None and prompts != ref_prompts:
        raise ProbeError(
            "--prompts-file does not match prompts stored in reference logprobs.",
            reason="prompts_ref_mismatch",
        )

    all_kls: list[float] = []
    all_top1: list[int] = []
    all_dnll: list[float] = []
    all_unidentified = 0
    total_unaligned = 0
    total_tok_mismatch = 0
    per_prompt: list[dict[str, Any]] = []

    def _safe_mean(vals: list[float]) -> float:
        try:
            res = statistics.fmean(vals)
        except OverflowError as exc:
            raise ProbeError(
                "Logprobs metric aggregation overflowed.",
                reason="logprobs_numeric_overflow",
            ) from exc
        if not math.isfinite(res):
            raise ProbeError(
                "Logprobs metric aggregation produced a non-finite value.",
                reason="logprobs_numeric_overflow",
            )
        return res

    def _safe_se(vals: list[float]) -> float:
        if len(vals) < 2:
            return 0.0
        try:
            res = statistics.stdev(vals) / math.sqrt(len(vals))
        except OverflowError as exc:
            raise ProbeError(
                "Logprobs standard error overflowed.",
                reason="logprobs_numeric_overflow",
            ) from exc
        return res if math.isfinite(res) else 0.0

    for idx, (ref_item, cand_item) in enumerate(
        zip(ref_norm["prompts"], cand_norm["prompts"], strict=True)
    ):
        ref_pos_list = ref_item["positions"]
        cand_pos_list = cand_item["positions"]
        ref_by_pos: dict[int, dict[str, Any]] = {}
        for i, p in enumerate(ref_pos_list):
            pk = p["position"] if type(p.get("position")) is int else i
            if pk in ref_by_pos:
                raise ProbeError(
                    f"Duplicate token position {pk} in --ref prompt {idx}.",
                    reason="invalid_logprobs_ref",
                )
            ref_by_pos[pk] = p
        cand_by_pos: dict[int, dict[str, Any]] = {}
        for i, p in enumerate(cand_pos_list):
            pk = p["position"] if type(p.get("position")) is int else i
            if pk in cand_by_pos:
                raise ProbeError(
                    f"Duplicate token position {pk} in --candidate prompt {idx}.",
                    reason="invalid_logprobs_ref",
                )
            cand_by_pos[pk] = p
        common_positions = sorted(ref_by_pos.keys() & cand_by_pos.keys())
        unaligned = len(ref_by_pos.keys() ^ cand_by_pos.keys())
        total_unaligned += unaligned
        p_kls: list[float] = []
        p_top1: list[int] = []
        p_dnll: list[float] = []
        p_unidentified = 0
        p_tok_mismatch = 0
        for pos_key in common_positions:
            metrics = _compute_position_kl_and_metrics(
                ref_by_pos[pos_key], cand_by_pos[pos_key]
            )
            if metrics is None:
                continue
            kl_v, top1_v, dnll_v, tok_mm = metrics
            if tok_mm:
                p_tok_mismatch += 1
                total_tok_mismatch += 1
            p_kls.append(kl_v)
            p_top1.append(1 if top1_v else 0)
            all_kls.append(kl_v)
            all_top1.append(1 if top1_v else 0)
            if dnll_v is not None:
                p_dnll.append(dnll_v)
                all_dnll.append(dnll_v)
            else:
                p_unidentified += 1
                all_unidentified += 1
        p_mean = _safe_mean(p_kls) if p_kls else 0.0
        p_se = _safe_se(p_kls)
        per_prompt.append(
            {
                "prompt_index": idx,
                "aligned_tokens": len(p_kls),
                "unaligned_positions": unaligned,
                "token_mismatch_positions": p_tok_mismatch,
                "ref_tokens": len(ref_pos_list),
                "cand_tokens": len(cand_pos_list),
                "unidentified_prompt_positions": p_unidentified,
                "kl_mean": round(p_mean, 9),
                "kl_se": round(p_se, 9),
                "top1_agreement": round(_safe_mean(p_top1), 6) if p_top1 else 0.0,
                "delta_nll": round(_safe_mean(p_dnll), 6) if p_dnll else None,
            }
        )

    if not all_kls:
        return {
            "mode": "offline_logprob_compare",
            "status": "error",
            "passed": False,
            "quality_judgement": "error",
            "evaluation_status": "error",
            "reason": "zero_aligned_tokens",
            "prompt_count": len(per_prompt),
            "aligned_tokens": 0,
            "unaligned_positions": total_unaligned,
            "token_mismatch_positions": total_tok_mismatch,
            "unidentified_prompt_positions": 0,
            "kl_se_note": "token_level_iid_unadjusted",
        }

    g_mean = _safe_mean(all_kls)
    g_se = _safe_se(all_kls)
    g_top1 = _safe_mean(all_top1)
    g_dnll = _safe_mean(all_dnll) if all_dnll else None

    return {
        "mode": "offline_logprob_compare",
        "status": "compared",
        "passed": None,
        "quality_judgement": "not_evaluated",
        "evaluation_status": "inconclusive",
        "prompt_count": len(per_prompt),
        "aligned_tokens": len(all_kls),
        "unaligned_positions": total_unaligned,
        "token_mismatch_positions": total_tok_mismatch,
        "unidentified_prompt_positions": all_unidentified,
        "kl_mean": round(g_mean, 9),
        "kl_se": round(g_se, 9),
        "kl_se_note": "token_level_iid_unadjusted",
        "top1_agreement": round(g_top1, 6),
        "delta_nll": round(g_dnll, 6) if g_dnll is not None else None,
        "per_prompt": per_prompt,
    }


def _solid_png_base64(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    """Build a solid-color RGB PNG encoded in base64 using Python stdlib only."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    r, g, b = rgb
    row = b"\x00" + bytes((r, g, b)) * width
    raw_img = row * height
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_img)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def generate_vision_image(
    *, width: int = 64, height: int = 64, color: str = "red"
) -> dict[str, Any]:
    """Generate a solid-color PNG payload offline without third-party dependencies."""
    if type(width) is not int or not (16 <= width <= 1024):
        raise ProbeError(
            "--width must be between 16 and 1024.",
            reason="out_of_range",
            details={"option": "--width", "min": 16, "max": 1024},
        )
    if type(height) is not int or not (16 <= height <= 1024):
        raise ProbeError(
            "--height must be between 16 and 1024.",
            reason="out_of_range",
            details={"option": "--height", "min": 16, "max": 1024},
        )
    norm_color = str(color).strip().lower()
    if norm_color not in _COLOR_RGB:
        raise ProbeError(
            "Unsupported --color value. Choose from: black, blue, green, red, white.",
            reason="invalid_color",
            details={"valid_colors": sorted(_COLOR_RGB)},
        )
    png_b64 = _solid_png_base64(width, height, _COLOR_RGB[norm_color])
    return {
        "mode": "offline_vision_generate",
        "expected_color": norm_color,
        "image_size": [width, height],
        "prompt": "What single solid color fills this entire image? Reply with one English color word only.",
        "data_url": f"data:image/png;base64,{png_b64}",
    }


def _normalize_single_color_answer(text: str) -> str:
    candidate = text.strip()
    if (
        len(candidate) >= 2
        and candidate[0] == candidate[-1]
        and candidate[0] in {"'", '"', "`"}
    ):
        candidate = candidate[1:-1].strip()
    return candidate.rstrip(".!?,;:").strip().lower()


def evaluate_vision_answer(
    raw_content: Any,
    *,
    expected_color: str = "red",
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """Strictly verify a single-word color response after stripping clean <think> blocks."""
    exp = str(expected_color).strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", exp):
        raise ProbeError(
            "--expected-color must be a single non-empty English color word.",
            reason="invalid_color",
        )
    text = raw_content if isinstance(raw_content, str) else ""
    cleaned, _, leaked_think = _strip_clean_inline_think(text)
    normalized = _normalize_single_color_answer(cleaned)
    matched = bool(not leaked_think and normalized == exp)

    if leaked_think:
        passed, failure_reason = False, "unclosed_think_markup"
    elif not cleaned and finish_reason == "length":
        passed, failure_reason = False, "truncated_before_answer"
    elif matched:
        passed, failure_reason = True, None
    else:
        passed, failure_reason = False, "color_mismatch"

    return {
        "mode": "offline_vision_evaluate",
        "passed": passed,
        "status": "passed" if passed else "failed",
        "expected_color": exp,
        "matched_expected_color": passed,
        "normalized_answer": normalized,
        "finish_reason": finish_reason,
        "failure_reason": failure_reason,
    }


def run_self_test() -> dict[str, Any]:
    """Run offline deterministic self-checks across generation, KL comparison, and vision parsing."""
    needle = generate_needle_prompt(context_tokens=1024, seed_token="selftest0001")
    needle_ok = (
        needle["mode"] == "offline_needle_generate"
        and needle["expected"]["service"] in needle["prompt"]
    )

    vision_img = generate_vision_image()
    raw_png = base64.b64decode(vision_img["data_url"].split(",", 1)[1])
    w, h = struct.unpack(">II", raw_png[16:24])
    img_ok = (
        raw_png.startswith(b"\x89PNG\r\n\x1a\n")
        and vision_img["image_size"] == [64, 64]
        and (w, h) == (64, 64)
    )

    ref_doc = {
        "version": 1,
        "prompts": [
            {
                "prompt": "test",
                "positions": [
                    {
                        "token": "a",
                        "token_logprob": -0.1,
                        "top_logprobs": {"a": -0.1, "b": -2.5},
                    }
                ],
            }
        ],
    }
    degraded_doc = {
        "version": 1,
        "prompts": [
            {
                "prompt": "test",
                "positions": [
                    {
                        "token": "a",
                        "token_logprob": -9.0,
                        "top_logprobs": {"a": -9.0, "b": -0.1},
                    }
                ],
            }
        ],
    }
    kl_same = compare_logprob_records(ref_doc, ref_doc)
    kl_deg = compare_logprob_records(ref_doc, degraded_doc)
    top10_entry = {
        f"t{r}": {"logprob": -0.2 * r, "rank": r, "decoded_token": f"t{r}"}
        for r in range(1, 11)
    }
    top10_doc = {"choices": [{"prompt_logprobs": [top10_entry]}]}
    kl_top10 = compare_logprob_records(top10_doc, top10_doc)
    top5_ref_entry = {
        f"t{r}": {"logprob": -0.3 * r, "rank": r, "decoded_token": f"t{r}"}
        for r in range(1, 6)
    }
    top5_ref_entry["t8"] = {"logprob": -3.0, "rank": 8, "decoded_token": "t8"}
    top5_cand_entry = {
        f"t{r}": {"logprob": -0.3 * r, "rank": r, "decoded_token": f"t{r}"}
        for r in range(1, 6)
    }
    top5_cand_entry["t8"] = {"logprob": -4.5, "rank": 8, "decoded_token": "t8"}
    kl_top5_extra = compare_logprob_records(
        {"choices": [{"prompt_logprobs": [top5_ref_entry]}]},
        {"choices": [{"prompt_logprobs": [top5_cand_entry]}]},
    )
    kl_ok = (
        kl_same["status"] == "compared"
        and kl_same["kl_mean"] == 0.0
        and kl_same["passed"] is None
        and kl_same["quality_judgement"] == "not_evaluated"
        and kl_same["kl_se_note"] == "token_level_iid_unadjusted"
        and kl_same["unidentified_prompt_positions"] == 0
        and "ok" not in kl_same
        and kl_deg["status"] == "compared"
        and kl_deg["top1_agreement"] == 0.0
        and kl_deg["delta_nll"] == 8.9
        and kl_deg["passed"] is None
        and kl_deg["quality_judgement"] == "not_evaluated"
        and kl_deg["kl_se_note"] == "token_level_iid_unadjusted"
        and kl_deg["unidentified_prompt_positions"] == 0
        and "ok" not in kl_deg
        and kl_top10["status"] == "compared"
        and kl_top10["unidentified_prompt_positions"] == 1
        and kl_top10["delta_nll"] is None
        and kl_top10["kl_se_note"] == "token_level_iid_unadjusted"
        and kl_top5_extra["status"] == "compared"
        and kl_top5_extra["unidentified_prompt_positions"] == 0
        and kl_top5_extra["delta_nll"] == 1.5
    )

    vis_pos = [
        evaluate_vision_answer(ans)
        for ans in ("red", "RED", "red.", "<think>solid</think>\nRed.")
    ]
    vis_neg = [
        evaluate_vision_answer(ans)
        for ans in (
            "The image is blue rather than red.",
            "Blue. Red is my second guess.",
            "blue",
            "not a red image",
        )
    ]
    vision_ok = all(
        r["passed"] is True and r["matched_expected_color"] is True for r in vis_pos
    ) and all(
        r["passed"] is False and r["matched_expected_color"] is False for r in vis_neg
    )

    overall = bool(needle_ok and img_ok and kl_ok and vision_ok)
    return {
        "ok": overall,
        "mode": "offline_self_test",
        "checks": {
            "needle_generate": needle_ok,
            "vision_image_generate": img_ok,
            "logprob_compare": kl_ok,
            "vision_answer_evaluate": vision_ok,
        },
        "samples": {
            "vision_image_size": vision_img["image_size"],
            "kl_degraded": kl_deg,
        },
    }


# ---------------------------------------------------------------------------
# CLI argument parser and entrypoint
# ---------------------------------------------------------------------------


_INVALID_CHOICE_RE = re.compile(
    r"(invalid choice:\s*)(?:'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\")"
)
_IGNORED_EXPLICIT_RE = re.compile(
    r"(ignored explicit argument\s+)(?:'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\")"
)
_UNRECOGNIZED_ARGS_RE = re.compile(r"(unrecognized arguments:\s*)(.+)$", re.DOTALL)
_INLINE_FLAG_VAL_RE = re.compile(r"(--?[A-Za-z0-9][A-Za-z0-9_-]*)=[^\s]+")
_AUTH_TOKEN_RE = re.compile(r"(?i)\b(Bearer|Basic|Token)\s+\S+")
_SECRET_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"(?i:sk-|pk-|rk-|gsk[-_]|hf_|ghp[-_]|gho[-_]|ghu_|ghs_|ghr_|"
    r"github_pat_|glpat-|xox[abprs]-|akia|asia|gpustack_)[A-Za-z0-9._-]+"
    r"|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*"
    r")"
)
_CLEAN_FLAG_RE = re.compile(r"^--?[a-z][a-z0-9-]*$")


def _redact_inline_secrets(text: str) -> str:
    text = _INLINE_FLAG_VAL_RE.sub(r"\1=[REDACTED]", text)
    text = _AUTH_TOKEN_RE.sub(r"\1 [REDACTED]", text)
    return _SECRET_PREFIX_RE.sub("[REDACTED]", text)


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_inline_secrets(value)
    if isinstance(value, dict):
        return {k: _redact_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_value(item) for item in value]
    return value


def _sanitize_unrecognized_args(match: re.Match[str]) -> str:
    prefix, tail = match.group(1), match.group(2)
    redacted_tokens: list[str] = []
    for tok in tail.split():
        if "=" in tok:
            flag, _ = tok.split("=", 1)
            if _CLEAN_FLAG_RE.fullmatch(flag) and not _SECRET_PREFIX_RE.search(flag):
                redacted_tokens.append(f"{flag}=[REDACTED]")
            else:
                redacted_tokens.append("[REDACTED]")
        elif _CLEAN_FLAG_RE.fullmatch(tok) and not _SECRET_PREFIX_RE.search(tok):
            redacted_tokens.append(tok)
        else:
            redacted_tokens.append("[REDACTED]")
    return prefix + " ".join(redacted_tokens)


def _sanitize_parser_error(message: str) -> str:
    """Redact potential secret values from argparse error messages."""
    sanitized = _INVALID_CHOICE_RE.sub(r"\1'[REDACTED]'", message)
    sanitized = _IGNORED_EXPLICIT_RE.sub(r"\1'[REDACTED]'", sanitized)
    sanitized = _UNRECOGNIZED_ARGS_RE.sub(_sanitize_unrecognized_args, sanitized)
    return _redact_inline_secrets(sanitized)


class _StrictParser(argparse.ArgumentParser):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            allow_abbrev=False,
            **kwargs,
        )

    def error(self, message: str) -> None:
        raise ProbeError(
            _sanitize_parser_error(message),
            code="argument_error",
            reason="invalid_cli_arguments",
        )


def _parse_int_range(raw: str, *, flag: str, lo: int, hi: int) -> int:
    s = raw.strip()
    if not re.fullmatch(r"[+-]?[0-9]+", s):
        raise ProbeError(
            f"{flag} must be an integer.",
            reason="invalid_number",
            details={"option": flag},
        )
    val = int(s)
    if val < lo or val > hi:
        raise ProbeError(
            f"{flag} must be between {lo} and {hi}.",
            reason="out_of_range",
            details={"option": flag, "min": lo, "max": hi},
        )
    return val


def _parse_positive_int(raw: str, *, flag: str) -> int:
    s = raw.strip()
    if not re.fullmatch(r"[+-]?[0-9]+", s):
        raise ProbeError(
            f"{flag} must be an integer.",
            reason="invalid_number",
            details={"option": flag},
        )
    val = int(s)
    if val < 1:
        raise ProbeError(
            f"{flag} must be a positive integer (>= 1).",
            reason="out_of_range",
            details={"option": flag, "min": 1},
        )
    return val


def build_parser() -> argparse.ArgumentParser:
    """Create the offline CLI argument parser for probe_agent_route.py."""
    parser = _StrictParser(
        prog="probe_agent_route.py",
        description=__doc__,
    )
    parser.add_argument(
        "--output-file",
        dest="top_output_file",
        help="Write offline JSON output atomically (0600, no overwrite).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in offline verification checks.",
    )

    sub = parser.add_subparsers(dest="command", parser_class=_StrictParser)

    p_needle = sub.add_parser(
        "generate-needle",
        help="Generate a synthetic offline long-context needle prompt.",
    )
    p_needle.add_argument(
        "--context-tokens",
        default="8192",
        help="Target context length in tokens (1024..1048576).",
    )
    p_needle.add_argument("--seed-token", help="Optional deterministic needle token.")
    p_needle.add_argument("--output-file", dest="sub_output_file")

    p_img = sub.add_parser(
        "generate-vision-image",
        help="Generate an offline solid-color RGB PNG payload.",
    )
    p_img.add_argument("--width", default="64", help="PNG width in pixels (16..1024).")
    p_img.add_argument(
        "--height", default="64", help="PNG height in pixels (16..1024)."
    )
    p_img.add_argument(
        "--color",
        default="red",
        help="Solid fill color name (red, green, blue, white, black).",
    )
    p_img.add_argument("--output-file", dest="sub_output_file")

    p_kl = sub.add_parser(
        "compare-logprobs",
        help="Compare saved baseline and candidate logprob JSON payloads offline.",
    )
    p_kl.add_argument("--ref", required=True, help="Baseline logprobs JSON file.")
    p_kl.add_argument(
        "--candidate", required=True, help="Candidate logprobs JSON file."
    )
    p_kl.add_argument(
        "--prompts-file", help="Optional prompts file to verify alignment."
    )
    p_kl.add_argument(
        "--top-k",
        default=None,
        help="Optional positive integer top-K cutoff for ranked prompt_logprobs (inferred if omitted).",
    )
    p_kl.add_argument("--output-file", dest="sub_output_file")

    p_vis = sub.add_parser(
        "evaluate-vision",
        help="Validate a vision answer strictly against a single expected color word.",
    )
    vis_src = p_vis.add_mutually_exclusive_group(required=True)
    vis_src.add_argument("--text", help="Raw assistant text response.")
    vis_src.add_argument(
        "--response-file",
        help="Saved JSON completion response containing choices[0].message.content.",
    )
    p_vis.add_argument(
        "--expected-color",
        default="red",
        help="Expected single English color word (default: red).",
    )
    p_vis.add_argument(
        "--finish-reason",
        default=None,
        help="Optional completion finish_reason when using --text.",
    )
    p_vis.add_argument("--output-file", dest="sub_output_file")

    return parser


def _has_flag(argv: list[str], flags: frozenset[str] | set[str]) -> bool:
    for tok in argv:
        if tok == "--":
            break
        opt = tok.split("=", 1)[0]
        if opt in flags:
            return True
    return False


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(
        json.dumps(
            payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
        )
        + "\n"
    )


def _load_vision_response_file(path_str: str) -> tuple[str, str | None]:
    raw = read_bounded_regular_file(
        path_str, max_bytes=MAX_RESPONSE_BYTES, label="--response-file"
    )
    try:
        parsed = strict_json_loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ProbeError(
            f"Invalid JSON in --response-file: {path_str}",
            reason="invalid_response_file",
            details={"path": path_str, "error": type(exc).__name__},
        ) from None
    if not isinstance(parsed, dict):
        raise ProbeError(
            "--response-file must contain a JSON object.",
            reason="invalid_response_file",
            details={"path": path_str},
        )
    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ProbeError(
            "--response-file must contain a non-empty 'choices' list.",
            reason="invalid_vision_response",
            details={"path": path_str},
        )
    ch = choices[0]
    msg = ch.get("message")
    if not isinstance(msg, dict):
        raise ProbeError(
            "--response-file choice must contain a 'message' object.",
            reason="invalid_vision_response",
            details={"path": path_str},
        )
    finish_reason = (
        ch.get("finish_reason") if isinstance(ch.get("finish_reason"), str) else None
    )
    content = msg.get("content")
    if content is None and finish_reason == "length":
        raw_content = ""
    elif isinstance(content, str):
        raw_content = content
    else:
        raise ProbeError(
            "--response-file choice message.content must be a string.",
            reason="invalid_vision_response",
            details={"path": path_str},
        )
    return raw_content, finish_reason


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, enforce offline boundary, and emit JSON."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if _has_flag(raw_argv, {"--api-key", "--api-key-value"}):
            raise ProbeError(
                "Raw API keys in argv (--api-key / --api-key-value) are disallowed.",
                reason="raw_api_key_in_argv_disallowed",
            )
        if _has_flag(raw_argv, _REMOTE_EXECUTION_FLAGS):
            raise ProbeError(
                "Remote /v1 execution has been removed from probe_agent_route.py; route GPUStack requests through gpustackctl and use offline subcommands here.",
                reason="remote_execution_disabled",
            )

        parser = build_parser()
        args = parser.parse_args(raw_argv)

        output_file = getattr(args, "sub_output_file", None) or getattr(
            args, "top_output_file", None
        )
        if output_file is not None:
            check_new_output_path(output_file, label="--output-file")

        if args.self_test:
            res = run_self_test()
            if output_file is not None:
                saved = write_private_json_atomic(
                    output_file, res, label="--output-file"
                )
                res["output_file"] = str(saved)
            _emit_json(res)
            return EXIT_OK if res["ok"] else EXIT_FAILED

        if args.command == "generate-needle":
            ctx = _parse_int_range(
                args.context_tokens, flag="--context-tokens", lo=1024, hi=1_048_576
            )
            res = generate_needle_prompt(context_tokens=ctx, seed_token=args.seed_token)
            rc = EXIT_OK
        elif args.command == "generate-vision-image":
            width = _parse_int_range(args.width, flag="--width", lo=16, hi=1024)
            height = _parse_int_range(args.height, flag="--height", lo=16, hi=1024)
            res = generate_vision_image(width=width, height=height, color=args.color)
            rc = EXIT_OK
        elif args.command == "compare-logprobs":
            top_k = (
                _parse_positive_int(args.top_k, flag="--top-k")
                if args.top_k is not None
                else None
            )
            ref_raw = _load_raw_logprobs_json(args.ref, label="--ref")
            cand_raw = _load_raw_logprobs_json(args.candidate, label="--candidate")
            kl_prompts = (
                load_kl_prompts(args.prompts_file)
                if args.prompts_file is not None
                else None
            )
            res = compare_logprob_records(
                ref_raw,
                cand_raw,
                prompts=kl_prompts,
                top_k=top_k,
                _ref_path=args.ref,
                _cand_path=args.candidate,
            )
            rc = EXIT_OK if res["status"] == "compared" else EXIT_FAILED
        elif args.command == "evaluate-vision":
            if args.response_file is not None:
                raw_text, fin_reason = _load_vision_response_file(args.response_file)
                if args.finish_reason is not None:
                    fin_reason = args.finish_reason
            else:
                raw_text, fin_reason = str(args.text), args.finish_reason
            res = evaluate_vision_answer(
                raw_text,
                expected_color=args.expected_color,
                finish_reason=fin_reason,
            )
            rc = EXIT_OK if res["passed"] else EXIT_FAILED
        else:
            raise ProbeError(
                "Specify --self-test or one offline subcommand: generate-needle, generate-vision-image, compare-logprobs, evaluate-vision.",
                reason="missing_command",
            )

        if output_file is not None:
            saved = write_private_json_atomic(output_file, res, label="--output-file")
            res["output_file"] = str(saved)
        _emit_json(res)
        return rc
    except ProbeError as err:
        _emit_json(render_error_payload(err))
        return err.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
