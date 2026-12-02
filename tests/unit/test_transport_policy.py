from __future__ import annotations

from gpustack_ctl.clients.transport_policy import MANAGEMENT_TRANSPORT_POLICY


def test_management_policy_requires_positive_legacy_evidence() -> None:
    policy = MANAGEMENT_TRANSPORT_POLICY
    path = "/v2/models/10"
    assert policy.list_path("model_files") == "/v2/model-files"
    assert policy.select_path(method="PUT", path=path, document=None) == path
    assert (
        policy.select_path(
            method="PUT", path=path, document={"paths": {"/models/{id}": {"get": {}}}}
        )
        == path
    )
    assert (
        policy.select_path(
            method="PUT", path=path, document={"paths": {"/models/{id}": {"put": {}}}}
        )
        == "/models/10"
    )
    assert (
        policy.select_path(
            method="PUT",
            path=path,
            document={
                "paths": {"/models/{id}": {"put": {}}, "/v2/models/{id}": {"put": {}}}
            },
        )
        == path
    )


def test_management_policy_does_not_expand_collection_fallback_scope() -> None:
    policy = MANAGEMENT_TRANSPORT_POLICY

    assert policy.collection_supports_legacy_write("models")
    assert policy.collection_supports_legacy_write("api_keys")
    assert not policy.collection_supports_legacy_write("inference_backends")
