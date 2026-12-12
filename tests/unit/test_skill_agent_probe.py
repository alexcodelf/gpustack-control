"""Unit tests for the offline stdlib-only agent route helper script."""

from __future__ import annotations

import ast
import base64
import importlib.util
import io
import json
import os
import stat
import struct
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROBE_SCRIPT = ROOT / "skills/gpustack-model-ops/scripts/probe_agent_route.py"


def _load_probe_module() -> Any:
    spec = importlib.util.spec_from_file_location("probe_agent_route", PROBE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


probe = _load_probe_module()


def _run_cli(argv: list[str]) -> tuple[int, dict[str, Any], str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = probe.main(argv)
    raw = buf.getvalue()
    return rc, json.loads(raw), raw


def test_probe_script_uses_offline_stdlib_only_via_ast() -> None:
    source = PROBE_SCRIPT.read_text(encoding="utf-8")
    assert source.startswith("#!/usr/bin/env python3\n")
    assert os.access(PROBE_SCRIPT, os.X_OK)

    tree = ast.parse(source, filename=str(PROBE_SCRIPT))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"Relative import forbidden: {ast.dump(node)}"
            assert node.module is not None
            imported.add(node.module.split(".")[0])

    non_stdlib = sorted(imported - sys.stdlib_module_names)
    assert not non_stdlib, f"Non-stdlib imports detected: {non_stdlib}"
    forbidden = {
        "gpustack_ctl",
        "httpx",
        "http",
        "urllib",
        "socket",
        "ssl",
        "subprocess",
        "requests",
        "numpy",
        "safetensors",
        "jsonschema",
        "truststore",
    }
    assert not (imported & forbidden), (
        f"Forbidden network/third-party imports: {imported & forbidden}"
    )


def test_cli_rejects_raw_api_key_and_remote_execution_flags() -> None:
    secret = "gsk_super_secret_token_never_echo"
    for bad_argv in (
        ["--base-url", "https://gpustack.example.com/v1", "--api-key", secret],
        ["--api-key=" + secret],
        ["--api-key-value", secret],
    ):
        rc, payload, raw = _run_cli(bad_argv)
        assert rc == 2
        assert payload["ok"] is False
        assert payload["reason"] == "raw_api_key_in_argv_disallowed"
        assert secret not in raw

    for remote_argv in (
        [
            "--base-url",
            "https://gpustack.example.com/v1",
            "--model",
            "demo",
            "--suites",
            "quality",
        ],
        ["--api-key-file", "/tmp/inference.key"],
        ["--api-key-stdin"],
        ["--suites", "vision"],
    ):
        rc, payload, _ = _run_cli(remote_argv)
        assert rc == 2
        assert payload["ok"] is False
        assert payload["reason"] == "remote_execution_disabled"


def test_offline_generators_and_private_output_file(tmp_path: Path) -> None:
    out_img = tmp_path / "vision.json"
    rc_img, img_payload, _ = _run_cli(
        ["generate-vision-image", "--output-file", str(out_img)]
    )
    assert rc_img == 0
    assert img_payload["mode"] == "offline_vision_generate"
    assert img_payload["image_size"] == [64, 64]
    assert img_payload["expected_color"] == "red"
    raw_png = base64.b64decode(img_payload["data_url"].split(",", 1)[1])
    assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"IHDR" in raw_png and b"IEND" in raw_png
    assert struct.unpack(">II", raw_png[16:24]) == (64, 64)
    assert stat.S_IMODE(out_img.stat().st_mode) == 0o600

    # --output-file must never overwrite an existing file
    rc_exists, err_exists, _ = _run_cli(
        ["generate-vision-image", "--output-file", str(out_img)]
    )
    assert rc_exists == 2
    assert err_exists["reason"] == "destination_exists"

    rc_nd, nd_payload, _ = _run_cli(
        ["generate-needle", "--context-tokens", "1024", "--seed-token", "seed1234"]
    )
    assert rc_nd == 0
    assert nd_payload["mode"] == "offline_needle_generate"
    assert nd_payload["expected"]["service"] in nd_payload["prompt"]
    assert 0.3 <= nd_payload["needle_depth_ratio"] <= 0.8


def test_compare_logprobs_distinguishes_comparison_from_quality_gate(
    tmp_path: Path,
) -> None:
    ref_path = tmp_path / "ref.json"
    cand_same_path = tmp_path / "cand-same.json"
    cand_deg_path = tmp_path / "cand-degraded.json"

    ref_doc = {
        "version": 1,
        "mode": "prompt_logprobs",
        "prompts": [
            {
                "prompt": "p0",
                "positions": [
                    {
                        "token": "yes",
                        "token_logprob": -0.1,
                        "top_logprobs": {"yes": -0.1, "no": -3.0},
                    }
                ],
            }
        ],
    }
    deg_doc = {
        "version": 1,
        "mode": "prompt_logprobs",
        "prompts": [
            {
                "prompt": "p0",
                "positions": [
                    {
                        "token": "yes",
                        "token_logprob": -9.0,
                        "top_logprobs": {"yes": -9.0, "no": -0.1},
                    }
                ],
            }
        ],
    }
    ref_path.write_text(json.dumps(ref_doc), encoding="utf-8")
    cand_same_path.write_text(json.dumps(ref_doc), encoding="utf-8")
    cand_deg_path.write_text(json.dumps(deg_doc), encoding="utf-8")

    rc_same, p_same, _ = _run_cli(
        ["compare-logprobs", "--ref", str(ref_path), "--candidate", str(cand_same_path)]
    )
    assert rc_same == 0
    assert p_same["status"] == "compared"
    assert p_same["passed"] is None
    assert p_same["quality_judgement"] == "not_evaluated"
    assert p_same["evaluation_status"] == "inconclusive"
    assert "ok" not in p_same
    assert p_same["kl_mean"] == pytest.approx(0.0)
    assert p_same["top1_agreement"] == pytest.approx(1.0)
    assert p_same["kl_se_note"] == "token_level_iid_unadjusted"
    assert p_same["unidentified_prompt_positions"] == 0

    rc_deg, p_deg, _ = _run_cli(
        ["compare-logprobs", "--ref", str(ref_path), "--candidate", str(cand_deg_path)]
    )
    assert rc_deg == 0
    assert p_deg["status"] == "compared"
    assert p_deg["passed"] is None
    assert p_deg["quality_judgement"] == "not_evaluated"
    assert p_deg["evaluation_status"] == "inconclusive"
    assert "ok" not in p_deg
    assert p_deg["top1_agreement"] == pytest.approx(0.0)
    assert p_deg["delta_nll"] == pytest.approx(8.9)
    assert p_deg["kl_mean"] > 1.0

    # Zero aligned tokens fails explicitly
    empty_pos_ref = {
        "prompts": [{"prompt": "p0", "positions": [{"top_logprobs": {"a": 10**400}}]}]
    }
    res_zero = probe.compare_logprob_records(empty_pos_ref, ref_doc)
    assert res_zero["status"] == "error"
    assert res_zero["passed"] is False
    assert res_zero["reason"] == "zero_aligned_tokens"

    # Huge int inside raw response is safely ignored without OverflowError
    huge_raw_ref = {
        "choices": [
            {
                "prompt_logprobs": [
                    {
                        "yes": {"logprob": 10**400, "rank": 1, "decoded_token": "yes"},
                        "no": {"logprob": -0.2, "rank": 2, "decoded_token": "no"},
                    }
                ]
            }
        ]
    }
    huge_raw_cand = {
        "choices": [
            {
                "prompt_logprobs": [
                    {
                        "no": {"logprob": -0.3, "rank": 1, "decoded_token": "no"},
                    }
                ]
            }
        ]
    }
    res_huge = probe.compare_logprob_records(huge_raw_ref, huge_raw_cand)
    assert res_huge["status"] == "compared"
    assert res_huge["passed"] is None
    assert res_huge["aligned_tokens"] == 1


@pytest.mark.parametrize(
    "raw_text",
    [
        "red",
        "RED",
        "red.",
        "  Red!  ",
        "<think>solid pixels observed</think>\nred.",
        '"red."',
    ],
)
def test_evaluate_vision_accepts_single_normalized_color_word(raw_text: str) -> None:
    rc, payload, _ = _run_cli(["evaluate-vision", "--text", raw_text])
    assert rc == 0
    assert payload["passed"] is True
    assert payload["matched_expected_color"] is True
    assert payload["normalized_answer"] == "red"
    assert payload["failure_reason"] is None


@pytest.mark.parametrize(
    ("raw_text", "finish_reason", "expected_reason"),
    [
        ("The image is blue rather than red.", "stop", "color_mismatch"),
        ("Blue. Red is my second guess.", "stop", "color_mismatch"),
        ("Blue, although red was another possibility.", "stop", "color_mismatch"),
        ("not a red image", "stop", "color_mismatch"),
        ("red and blue", "stop", "color_mismatch"),
        ("blue", "stop", "color_mismatch"),
        ("<think>unclosed reasoning red", "stop", "unclosed_think_markup"),
        ("<think>thinking only</think>", "length", "truncated_before_answer"),
    ],
)
def test_evaluate_vision_rejects_multi_word_negated_and_incomplete_answers(
    raw_text: str, finish_reason: str, expected_reason: str
) -> None:
    rc, payload, _ = _run_cli(
        [
            "evaluate-vision",
            "--text",
            raw_text,
            "--finish-reason",
            finish_reason,
        ]
    )
    assert rc == 1
    assert payload["passed"] is False
    assert payload["matched_expected_color"] is False
    assert payload["failure_reason"] == expected_reason


def test_evaluate_vision_response_file_and_self_test(tmp_path: Path) -> None:
    resp_path = tmp_path / "vision-resp.json"
    resp_path.write_text(
        json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": "The image is blue rather than red."},
                        "finish_reason": "stop",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    rc_bad, p_bad, _ = _run_cli(["evaluate-vision", "--response-file", str(resp_path)])
    assert rc_bad == 1
    assert p_bad["passed"] is False
    assert p_bad["failure_reason"] == "color_mismatch"

    rc_st, p_st, _ = _run_cli(["--self-test"])
    assert rc_st == 0
    assert p_st["ok"] is True
    assert all(p_st["checks"].values())


@pytest.mark.parametrize(
    ("argv", "secret", "expect_flag"),
    [
        (["sk-SECRET123"], "sk-SECRET123", None),
        (["hf_SECRET123456"], "hf_SECRET123456", None),
        (["--bearer", "sk-SECRET123"], "sk-SECRET123", None),
        (["--unknown-flag", "hf_SECRET123456"], "hf_SECRET123456", None),
        (["--bearer=sk-SECRET123"], "sk-SECRET123", "--bearer=[REDACTED]"),
        (["--token=hf_SECRET123456"], "hf_SECRET123456", "--token=[REDACTED]"),
        (["--self-test=sk-SECRET123"], "sk-SECRET123", "--self-test"),
        (
            ["generate-needle", "--unknown-flag", "sk-SECRET123"],
            "sk-SECRET123",
            "--unknown-flag",
        ),
        (
            ["generate-needle", "--unknown-flag", "hf_SECRET123456"],
            "hf_SECRET123456",
            "--unknown-flag",
        ),
        (
            ["generate-needle", "--unknown-flag", "Bearer sk-SECRET123"],
            "sk-SECRET123",
            "--unknown-flag",
        ),
    ],
)
def test_cli_parser_errors_never_echo_argv_secrets(
    argv: list[str], secret: str, expect_flag: str | None
) -> None:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = probe.main(argv)
    stdout_raw = out_buf.getvalue()
    stderr_raw = err_buf.getvalue()
    assert rc == 2
    payload = json.loads(stdout_raw)
    assert payload["ok"] is False
    assert payload["code"] == "argument_error"
    assert payload["reason"] == "invalid_cli_arguments"
    assert secret not in stdout_raw
    assert secret not in stderr_raw
    assert "[REDACTED]" in payload["message"]
    if expect_flag is not None:
        assert expect_flag in payload["message"]


def test_cli_parser_errors_keep_safe_unknown_flag_readable() -> None:
    rc, payload, _ = _run_cli(["--unknown-flag"])
    assert rc == 2
    assert payload["code"] == "argument_error"
    assert "--unknown-flag" in payload["message"]


def test_compare_logprobs_vllm_top10_preserved_and_rank10_not_mispicked(
    tmp_path: Path,
) -> None:
    # Actual token is at rank 1 (within top-10): entries have ranks 1..10 only.
    ref_entry = {
        f"tok{r}": {
            "logprob": -0.2 * r,
            "rank": r,
            "decoded_token": f"tok{r}",
        }
        for r in range(1, 11)
    }
    cand_entry = {
        f"tok{r}": {
            "logprob": (-0.2 * r) if r <= 5 else (-0.2 * r - 1.5),
            "rank": r,
            "decoded_token": f"tok{r}",
        }
        for r in range(1, 11)
    }
    ref_raw = {"choices": [{"prompt_logprobs": [None, ref_entry]}]}
    cand_raw = {"choices": [{"prompt_logprobs": [None, cand_entry]}]}

    # Verify extracted top_logprobs keeps all 10 ranks (not truncated to 5)
    # and does not misidentify rank 10 as the actual prompt token.
    positions = probe._extract_prompt_logprob_positions(ref_raw, mode="prompt_logprobs")
    assert positions is not None and len(positions) == 1
    assert len(positions[0]["top_logprobs"]) == 10
    assert "tok10" in positions[0]["top_logprobs"]
    assert positions[0]["token"] is None
    assert positions[0]["token_logprob"] is None

    ref_path = tmp_path / "vllm-top10-ref.json"
    cand_path = tmp_path / "vllm-top10-cand.json"
    ref_path.write_text(json.dumps(ref_raw), encoding="utf-8")
    cand_path.write_text(json.dumps(cand_raw), encoding="utf-8")

    rc, payload, _ = _run_cli(
        ["compare-logprobs", "--ref", str(ref_path), "--candidate", str(cand_path)]
    )
    assert rc == 0
    assert payload["status"] == "compared"
    assert payload["unidentified_prompt_positions"] == 1
    assert payload["delta_nll"] is None
    assert payload["kl_se_note"] == "token_level_iid_unadjusted"
    # Ranks 6..10 differ between ref and cand, so KL must be > 0 (proves top-10 wasn't truncated to 5).
    assert payload["kl_mean"] > 0.0

    # With explicit --top-k 5, ranks 6..10 are excluded so top-5 matches identically (KL == 0).
    rc_k5, payload_k5, _ = _run_cli(
        [
            "compare-logprobs",
            "--ref",
            str(ref_path),
            "--candidate",
            str(cand_path),
            "--top-k",
            "5",
        ]
    )
    assert rc_k5 == 0
    assert payload_k5["kl_mean"] == pytest.approx(0.0)
    assert payload_k5["unidentified_prompt_positions"] == 1
    assert payload_k5["delta_nll"] is None


def test_compare_logprobs_vllm_top5_with_unique_extra_rank8_identifies_actual_token(
    tmp_path: Path,
) -> None:
    ref_entry = {
        f"tok{r}": {
            "logprob": -0.3 * r,
            "rank": r,
            "decoded_token": f"tok{r}",
        }
        for r in range(1, 6)
    }
    ref_entry["tok8"] = {"logprob": -3.2, "rank": 8, "decoded_token": "tok8"}

    cand_entry = {
        f"tok{r}": {
            "logprob": -0.3 * r,
            "rank": r,
            "decoded_token": f"tok{r}",
        }
        for r in range(1, 6)
    }
    cand_entry["tok8"] = {"logprob": -4.7, "rank": 8, "decoded_token": "tok8"}

    ref_raw = {"choices": [{"prompt_logprobs": [None, ref_entry]}]}
    cand_raw = {"choices": [{"prompt_logprobs": [None, cand_entry]}]}

    positions = probe._extract_prompt_logprob_positions(ref_raw, mode="prompt_logprobs")
    assert positions is not None and len(positions) == 1
    assert set(positions[0]["top_logprobs"]) == {"tok1", "tok2", "tok3", "tok4", "tok5"}
    assert positions[0]["token"] == "tok8"
    assert positions[0]["token_logprob"] == pytest.approx(-3.2)

    ref_path = tmp_path / "vllm-top5-ref.json"
    cand_path = tmp_path / "vllm-top5-cand.json"
    ref_path.write_text(json.dumps(ref_raw), encoding="utf-8")
    cand_path.write_text(json.dumps(cand_raw), encoding="utf-8")

    for extra_args in ([], ["--top-k", "5"]):
        rc, payload, _ = _run_cli(
            [
                "compare-logprobs",
                "--ref",
                str(ref_path),
                "--candidate",
                str(cand_path),
                *extra_args,
            ]
        )
        assert rc == 0
        assert payload["status"] == "compared"
        assert payload["unidentified_prompt_positions"] == 0
        assert payload["delta_nll"] == pytest.approx(1.5)
        assert payload["kl_se_note"] == "token_level_iid_unadjusted"

    # Invalid --top-k values are rejected with exit code 2.
    for bad_k in ("0", "-3", "abc"):
        rc_bad, err_bad, _ = _run_cli(
            [
                "compare-logprobs",
                "--ref",
                str(ref_path),
                "--candidate",
                str(cand_path),
                "--top-k",
                bad_k,
            ]
        )
        assert rc_bad == 2
        assert err_bad["ok"] is False


def test_dead_reject_raw_key_action_removed() -> None:
    assert not hasattr(probe, "_RejectRawKeyAction")


def test_compare_logprobs_joint_top_k_inference_eliminates_false_kl(
    tmp_path: Path,
) -> None:
    # Actual token is at rank=6 (K+1) in ref (contiguous 1..6 -> ref_k=6)
    # and at rank=7 (K+2) in cand (contiguous 1..5 + 7 -> cand_k=5).
    # Joint inference uses min(6, 5) = 5 for both, yielding KL == 0.0 and delta_nll == 1.2.
    ref_entry = {
        f"t{r}": {"logprob": -0.3 * r, "rank": r, "decoded_token": f"t{r}"}
        for r in range(1, 6)
    }
    ref_entry["actual"] = {"logprob": -2.0, "rank": 6, "decoded_token": "actual"}

    cand_entry = {
        f"t{r}": {"logprob": -0.3 * r, "rank": r, "decoded_token": f"t{r}"}
        for r in range(1, 6)
    }
    cand_entry["actual"] = {"logprob": -3.2, "rank": 7, "decoded_token": "actual"}

    ref_raw = {"choices": [{"prompt_logprobs": [None, ref_entry]}]}
    cand_raw = {"choices": [{"prompt_logprobs": [None, cand_entry]}]}

    res_direct = probe.compare_logprob_records(ref_raw, cand_raw)
    assert res_direct["kl_mean"] == pytest.approx(0.0)
    assert res_direct["top1_agreement"] == pytest.approx(1.0)
    assert res_direct["delta_nll"] == pytest.approx(1.2)
    assert res_direct["unidentified_prompt_positions"] == 0

    ref_path = tmp_path / "joint-ref.json"
    cand_path = tmp_path / "joint-cand.json"
    ref_path.write_text(json.dumps(ref_raw), encoding="utf-8")
    cand_path.write_text(json.dumps(cand_raw), encoding="utf-8")
    rc, payload, _ = _run_cli(
        ["compare-logprobs", "--ref", str(ref_path), "--candidate", str(cand_path)]
    )
    assert rc == 0
    assert payload["kl_mean"] == pytest.approx(0.0)
    assert payload["delta_nll"] == pytest.approx(1.2)
    assert payload["unidentified_prompt_positions"] == 0


def test_compare_logprobs_explicit_top_k_truncates_all_record_formats(
    tmp_path: Path,
) -> None:
    # 1. Saved {"prompts": [...]} format
    saved_ref = {
        "version": 1,
        "prompts": [
            {
                "prompt": "p0",
                "positions": [
                    {
                        "token": "t1",
                        "token_logprob": -0.1,
                        "top_logprobs": {
                            "t1": -0.1,
                            "t2": -0.5,
                            "t3": -1.0,
                            "t4": -2.0,
                            "t5": -3.0,
                        },
                    }
                ],
            }
        ],
    }
    saved_cand = {
        "version": 1,
        "prompts": [
            {
                "prompt": "p0",
                "positions": [
                    {
                        "token": "t1",
                        "token_logprob": -0.1,
                        "top_logprobs": {
                            "t1": -0.1,
                            "t2": -0.5,
                            "t3": -1.0,
                            "t4": -8.0,
                            "t6": -4.0,
                        },
                    }
                ],
            }
        ],
    }
    assert probe.compare_logprob_records(saved_ref, saved_cand)["kl_mean"] > 0.0
    assert probe.compare_logprob_records(saved_ref, saved_cand, top_k=3)[
        "kl_mean"
    ] == pytest.approx(0.0)

    # 2. Echo mode format
    echo_ref = {
        "choices": [
            {
                "logprobs": {
                    "tokens": ["t1"],
                    "token_logprobs": [-0.1],
                    "top_logprobs": [
                        {"t1": -0.1, "t2": -0.5, "t3": -1.0, "t4": -2.0, "t5": -3.0}
                    ],
                }
            }
        ]
    }
    echo_cand = {
        "choices": [
            {
                "logprobs": {
                    "tokens": ["t1"],
                    "token_logprobs": [-0.1],
                    "top_logprobs": [
                        {"t1": -0.1, "t2": -0.5, "t3": -1.0, "t4": -8.0, "t6": -4.0}
                    ],
                }
            }
        ]
    }
    assert probe.compare_logprob_records(echo_ref, echo_cand)["kl_mean"] > 0.0
    assert probe.compare_logprob_records(echo_ref, echo_cand, top_k=3)[
        "kl_mean"
    ] == pytest.approx(0.0)

    # 3. entry["top_logprobs"] dict mode inside prompt_logprobs
    dict_ref = {
        "choices": [
            {
                "prompt_logprobs": [
                    {
                        "token": "t1",
                        "token_logprob": -0.1,
                        "top_logprobs": {
                            "t1": -0.1,
                            "t2": -0.5,
                            "t3": -1.0,
                            "t4": -2.0,
                            "t5": -3.0,
                        },
                    }
                ]
            }
        ]
    }
    dict_cand = {
        "choices": [
            {
                "prompt_logprobs": [
                    {
                        "token": "t1",
                        "token_logprob": -0.1,
                        "top_logprobs": {
                            "t1": -0.1,
                            "t2": -0.5,
                            "t3": -1.0,
                            "t4": -8.0,
                            "t6": -4.0,
                        },
                    }
                ]
            }
        ]
    }
    assert probe.compare_logprob_records(dict_ref, dict_cand)["kl_mean"] > 0.0
    assert probe.compare_logprob_records(dict_ref, dict_cand, top_k=3)[
        "kl_mean"
    ] == pytest.approx(0.0)


def test_compare_logprobs_prevents_decoded_token_collisions() -> None:
    # Two distinct BPE token IDs with "\ufffd" and two with duplicate " " in reversed key order
    ref_entry = {
        "1001": {"logprob": -0.2, "rank": 1, "decoded_token": "\ufffd"},
        "1002": {"logprob": -1.1, "rank": 2, "decoded_token": "\ufffd"},
        "220": {"logprob": -2.0, "rank": 3, "decoded_token": " "},
        "256": {"logprob": -3.0, "rank": 4, "decoded_token": " "},
    }
    cand_entry = dict(reversed(list(ref_entry.items())))
    ref_raw = {"choices": [{"prompt_logprobs": [ref_entry]}]}
    cand_raw = {"choices": [{"prompt_logprobs": [cand_entry]}]}

    res = probe.compare_logprob_records(ref_raw, cand_raw)
    assert res["status"] == "compared"
    assert res["kl_mean"] == pytest.approx(0.0)
    assert res["top1_agreement"] == pytest.approx(1.0)


def test_compare_logprobs_cross_lookup_delta_nll_and_mismatch_guard() -> None:
    # Actual token "t3" is inside Top-5 in ref (rank 3, lp -0.9), degraded to rank 8 in cand (lp -4.9)
    ref_entry = {
        f"t{r}": {"logprob": -0.3 * r, "rank": r, "decoded_token": f"t{r}"}
        for r in range(1, 6)
    }
    cand_entry = {
        "t1": {"logprob": -0.3, "rank": 1, "decoded_token": "t1"},
        "t2": {"logprob": -0.6, "rank": 2, "decoded_token": "t2"},
        "t4": {"logprob": -1.2, "rank": 3, "decoded_token": "t4"},
        "t5": {"logprob": -1.5, "rank": 4, "decoded_token": "t5"},
        "t6": {"logprob": -1.8, "rank": 5, "decoded_token": "t6"},
        "t3": {"logprob": -4.9, "rank": 8, "decoded_token": "t3"},
    }
    res_deg = probe.compare_logprob_records(
        {"choices": [{"prompt_logprobs": [ref_entry]}]},
        {"choices": [{"prompt_logprobs": [cand_entry]}]},
    )
    assert res_deg["unidentified_prompt_positions"] == 0
    assert res_deg["delta_nll"] == pytest.approx(4.0)

    # Reverse direction: rank 8 in ref -> Top-5 in cand
    res_imp = probe.compare_logprob_records(
        {"choices": [{"prompt_logprobs": [cand_entry]}]},
        {"choices": [{"prompt_logprobs": [ref_entry]}]},
    )
    assert res_imp["unidentified_prompt_positions"] == 0
    assert res_imp["delta_nll"] == pytest.approx(-4.0)

    # Explicit mismatched tokens must NOT compute delta_nll
    pos_a = {
        "token": "tokA",
        "token_logprob": -0.2,
        "top_logprobs": {"tokA": -0.2, "tokB": -1.5},
    }
    pos_b = {
        "token": "tokB",
        "token_logprob": -1.5,
        "top_logprobs": {"tokA": -0.2, "tokB": -1.5},
    }
    res_mis = probe.compare_logprob_records(
        {"prompts": [{"prompt": "p0", "positions": [pos_a]}]},
        {"prompts": [{"prompt": "p0", "positions": [pos_b]}]},
    )
    assert res_mis["delta_nll"] is None
    assert res_mis["unidentified_prompt_positions"] == 1


def test_probe_scrubs_remaining_secret_echoes() -> None:
    # 1. Invalid --color must never echo raw value
    secret_color = "sk-COLORSECRET123456"
    rc, payload, raw = _run_cli(["generate-vision-image", "--color", secret_color])
    assert rc == 2
    assert payload["reason"] == "invalid_color"
    assert secret_color not in raw
    assert (
        payload["message"]
        == "Unsupported --color value. Choose from: black, blue, green, red, white."
    )

    # 2. Unreadable --ref path containing secret must be scrubbed in both message and details.path
    secret_path = "/nonexistent/sk-PATHSECRET123456.json"
    rc2, payload2, raw2 = _run_cli(
        ["compare-logprobs", "--ref", secret_path, "--candidate", "/nonexistent/c.json"]
    )
    assert rc2 == 2
    assert "sk-PATHSECRET123456" not in raw2
    assert "sk-PATHSECRET123456" not in payload2["errors"][0]["details"]["path"]

    # 3. Unrecognized args with mixed-case/secret flags and space-split tails are redacted
    jwt_secret = (
        "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0.sigSecretPart999"
    )
    for bad_argv, leaked_substr in (
        (["--self-test", "-xCustomPassword123"], "CustomPassword123"),
        (
            ["--self-test", ("--github_" + "pat_11ABCDEF123456")],
            ("github_" + "pat_11ABCDEF123456"),
        ),
        (
            ["--self-test", "--unknown=first", "-SecondSecretPart"],
            "SecondSecretPart",
        ),
        (["--self-test", ("gh" + "p-SecretToken12345")], ("gh" + "p-SecretToken12345")),
        (["--self-test", ("gh" + "o_SecretToken12345")], ("gh" + "o_SecretToken12345")),
        (
            ["--self-test", ("gl" + "pat-SecretToken12345")],
            ("gl" + "pat-SecretToken12345"),
        ),
        (
            ["--self-test", ("xo" + "xb-SecretToken12345")],
            ("xo" + "xb-SecretToken12345"),
        ),
        (["--self-test", ("AK" + "IAIOSFODNN7EXAMPLE")], ("AK" + "IAIOSFODNN7EXAMPLE")),
        (["--self-test", ("AS" + "IAIOSFODNN7EXAMPLE")], ("AS" + "IAIOSFODNN7EXAMPLE")),
        (["--self-test", "gpustack_SecretToken123"], "gpustack_SecretToken123"),
        (["--self-test", jwt_secret], "sigSecretPart999"),
    ):
        rc_u, payload_u, raw_u = _run_cli(bad_argv)
        assert rc_u == 2
        assert payload_u["ok"] is False
        assert leaked_substr not in raw_u


def test_probe_position_alignment_union_kl_needle_escaping_and_vision_schema(
    tmp_path: Path,
) -> None:
    # 1. Position-indexed alignment reports unaligned positions instead of shifting indices
    r1 = {
        "choices": [
            {
                "logprobs": {
                    "tokens": ["a", "b", "c"],
                    "token_logprobs": [-1.0, -2.0, -3.0],
                    "top_logprobs": [{"a": -1.0}, None, {"c": -3.0}],
                }
            }
        ]
    }
    r2 = {
        "choices": [
            {
                "logprobs": {
                    "tokens": ["a", "b", "c"],
                    "token_logprobs": [-1.0, -2.0, -3.0],
                    "top_logprobs": [{"a": -1.0}, {"b": -2.0}, None],
                }
            }
        ]
    }
    res_mis = probe.compare_logprob_records(r1, r2)
    assert res_mis["aligned_tokens"] == 1
    assert res_mis["unaligned_positions"] == 2

    # 2. Disjoint Top-1 distributions produce positive union-support KL (> 1.0)
    dis_a = {
        "choices": [
            {
                "logprobs": {
                    "tokens": ["a"],
                    "token_logprobs": [0.0],
                    "top_logprobs": [{"a": 0.0}],
                }
            }
        ]
    }
    dis_b = {
        "choices": [
            {
                "logprobs": {
                    "tokens": ["x"],
                    "token_logprobs": [0.0],
                    "top_logprobs": [{"x": 0.0}],
                }
            }
        ]
    }
    res_dis = probe.compare_logprob_records(dis_a, dis_b)
    assert res_dis["kl_mean"] > 1.0
    assert res_dis["token_mismatch_positions"] == 1
    assert res_dis["delta_nll"] is None

    # 3. Single-choice prompt mismatch and positive logprobs rejected
    with pytest.raises(probe.ProbeError) as exc_pos:
        probe.compare_logprob_records(
            {**dis_a, "prompt": "one"}, {**dis_a, "prompt": "two"}
        )
    assert exc_pos.value.reason == "prompts_ref_mismatch"

    with pytest.raises(probe.ProbeError) as exc_gt0:
        probe.compare_logprob_records(
            {
                "choices": [
                    {
                        "logprobs": {
                            "tokens": ["a"],
                            "token_logprobs": [1.0],
                            "top_logprobs": [{"a": 1.0}],
                        }
                    }
                ]
            },
            dis_a,
        )
    assert exc_gt0.value.reason == "invalid_logprobs_value"

    # 4. generate-needle escapes quotes in seed token into valid JSON
    rc_n, p_n, _ = _run_cli(["generate-needle", "--seed-token", 'A"B'])
    assert rc_n == 0
    embedded = (
        p_n["prompt"].split("[CONFIG_RECORD service_override] ", 1)[1].splitlines()[0]
    )
    assert json.loads(embedded) == p_n["expected"]

    # 5. evaluate-vision word-boundary <think>, invalid color, and bad response schema
    assert probe.evaluate_vision_answer("re<think>guess</think>d")["passed"] is False
    rc_c, p_c, _ = _run_cli(
        ["evaluate-vision", "--expected-color", "123", "--text", "123"]
    )
    assert rc_c == 2 and p_c["reason"] == "invalid_color"
    bad_resp = tmp_path / "bad-vision.json"
    bad_resp.write_text(json.dumps({"choices": []}), encoding="utf-8")
    rc_v, p_v, _ = _run_cli(["evaluate-vision", "--response-file", str(bad_resp)])
    assert rc_v == 2 and p_v["reason"] == "invalid_vision_response"
