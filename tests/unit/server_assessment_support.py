"""Version-scoped Server assessment responses for legacy execution fixtures."""

import json
from contextlib import contextmanager
from copy import deepcopy

import httpx


def evaluation_response(*, compatible=True, default_spec=None, cluster_id=1):
    claim = {"ram": 1024, "vram": 2048} if compatible else None
    return {
        "results": [
            {
                "compatible": compatible,
                "compatibility_messages": []
                if compatible
                else ["No suitable worker was found by Server."],
                "scheduling_messages": [],
                "default_spec": deepcopy(default_spec),
                "resource_claim": claim,
                "resource_claim_by_cluster_id": {str(cluster_id): claim}
                if compatible
                else {},
                "error": None,
                "error_message": None,
            }
        ]
    }


@contextmanager
def evaluation_stream(method, url, **kwargs):
    """No local inventory rule derives this fixture's Server decision."""
    assert method == "POST" and str(url).endswith("/v2/model-evaluations")
    body = json.loads(kwargs["content"])
    response = httpx.Response(
        200,
        json=evaluation_response(cluster_id=body["cluster_id"]),
        request=httpx.Request(method, url),
    )
    try:
        yield response
    finally:
        response.close()
