"""Tests for bounded log text filtering."""

import pytest

from gpustack_ctl.core.errors import ValidationError
from gpustack_ctl.models.log_filter import (
    MAX_GREP_CONTEXT,
    filter_log_text,
    validate_grep,
)

SAMPLE = "\n".join(
    [
        "INFO engine starting",
        "INFO cudagraph_capture_sizes [1, 2, 4, 8, 16]",
        "INFO moe_backend auto",
        "WARNING causal_conv1d missing",
        "INFO ready",
    ]
)


def test_no_pattern_returns_original_text():
    result = filter_log_text(SAMPLE, pattern=None)
    assert result["text"] == SAMPLE
    assert result["matched_line_count"] == 5
    assert result["selected_line_count"] == 5


def test_pattern_selects_only_matching_lines():
    result = filter_log_text(SAMPLE, pattern="cudagraph_capture_sizes")
    assert result["text"] == "INFO cudagraph_capture_sizes [1, 2, 4, 8, 16]"
    assert result["matched_line_count"] == 1
    assert result["total_line_count"] == 5


def test_context_widens_window_without_duplicating_lines():
    result = filter_log_text(SAMPLE, pattern="moe_backend", context=1)
    assert result["text"].splitlines() == [
        "INFO cudagraph_capture_sizes [1, 2, 4, 8, 16]",
        "INFO moe_backend auto",
        "WARNING causal_conv1d missing",
    ]
    assert result["matched_line_count"] == 1
    assert result["selected_line_count"] == 3


def test_overlapping_context_merges_once():
    # Both matches fall inside one window; their context must not repeat lines.
    result = filter_log_text(SAMPLE, pattern="cudagraph|moe_backend", context=0)
    assert result["matched_line_count"] == 2
    assert result["selected_line_count"] == 2


def test_regex_is_case_sensitive():
    assert filter_log_text(SAMPLE, pattern="warning")["matched_line_count"] == 0
    assert filter_log_text(SAMPLE, pattern="WARNING")["matched_line_count"] == 1


def test_invalid_regex_is_rejected():
    with pytest.raises(ValidationError):
        filter_log_text(SAMPLE, pattern="[unclosed")


def test_validate_rejects_negative_context():
    with pytest.raises(ValidationError):
        validate_grep("x", -1)


def test_validate_rejects_oversized_context():
    with pytest.raises(ValidationError):
        validate_grep("x", MAX_GREP_CONTEXT + 1)


def test_validate_rejects_context_without_pattern():
    with pytest.raises(ValidationError):
        validate_grep(None, 2)


def test_validate_rejects_empty_pattern():
    with pytest.raises(ValidationError):
        validate_grep("   ", 0)


def test_validate_accepts_plain_pattern():
    validate_grep("engine", 0)
    validate_grep(None, 0)
