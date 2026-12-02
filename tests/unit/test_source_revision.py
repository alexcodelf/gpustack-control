"""Source revisions are observed metadata, never inferred from request intent."""

from copy import deepcopy
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest

from gpustack_ctl.models.sources import (
    fetch_huggingface_metadata,
    fetch_modelscope_metadata,
)
from tests.unit.test_model_sources import HF_PAYLOAD, MODELSCOPE_PAYLOAD


@pytest.mark.parametrize("reported", ["master", None])
def test_modelscope_requested_revision_does_not_replace_reported_revision(reported):
    payload = deepcopy(MODELSCOPE_PAYLOAD)
    payload["Data"]["Revision"] = reported
    with patch(
        "gpustack_ctl.models.sources.modelscope.fetch_json", return_value=payload
    ):
        metadata = fetch_modelscope_metadata(
            model="Qwen/Qwen3-8B", revision="requested-tag"
        )
    assert metadata.revision == reported
    warning = next(
        item
        for item in metadata.warnings
        if item["code"] == "source_revision_unverified"
    )
    assert warning["details"] == {
        "requested_revision": "requested-tag",
        "reported_revision": reported,
    }


def test_huggingface_missing_sha_is_not_filled_from_requested_branch():
    payload = deepcopy(HF_PAYLOAD)
    payload.pop("sha")
    with patch(
        "gpustack_ctl.models.sources.huggingface.fetch_json", return_value=payload
    ):
        metadata = fetch_huggingface_metadata(model="Qwen/Qwen3-8B", revision="main")
    assert metadata.revision is None
    assert "revision" in metadata.to_profile_dict()["missing_evidence"]


def test_huggingface_revision_uses_the_documented_revision_endpoint():
    with patch(
        "gpustack_ctl.models.sources.huggingface.fetch_json",
        return_value=deepcopy(HF_PAYLOAD),
    ) as fetch:
        metadata = fetch_huggingface_metadata(
            model="Qwen/Qwen3-8B", revision="refs/pr/3"
        )
    target = urlsplit(fetch.call_args.args[0])
    assert target.path == "/api/models/Qwen/Qwen3-8B/revision/refs%2Fpr%2F3"
    assert parse_qs(target.query) == {"blobs": ["true"]}
    assert metadata.revision == "abc123"
