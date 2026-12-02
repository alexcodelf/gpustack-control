"""Tests for the two diagnosability additions.

Both changes only enrich failure reporting: they add no request, no retry and
no change to when a write or a measurement is considered successful.
"""

from gpustack_ctl.commands.models import _benchmark_sample_errors
from gpustack_ctl.resources.access_management import _key_creation_failure_message


def test_conflict_message_names_the_field_and_the_retry():
    message = _key_creation_failure_message(
        {"name": "gpustack-route-demo"}, rejected=True, conflicted=True
    )
    assert "gpustack-route-demo" in message
    assert "--key-name" in message


def test_plain_rejection_keeps_the_generic_message():
    message = _key_creation_failure_message(
        {"name": "demo"}, rejected=True, conflicted=False
    )
    assert message == "GPUStack rejected API key creation."


def test_unknown_outcome_is_not_reported_as_a_conflict():
    message = _key_creation_failure_message(
        {"name": "demo"}, rejected=False, conflicted=False
    )
    assert "unknown" in message
    assert "--key-name" not in message


def test_sample_errors_are_capped():
    result = {"errors": [{"code": f"e{index}"} for index in range(10)]}
    assert len(_benchmark_sample_errors(result)) == 3
    assert _benchmark_sample_errors(result)[0]["code"] == "e0"


def test_missing_errors_key_yields_empty_list():
    assert _benchmark_sample_errors({}) == []
