"""Management transport compatibility rules for the GPUStack adapter."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ManagementTransportPolicy:
    """Describe the narrow, documented path compatibility surface."""

    list_fallback_paths: dict[str, str]
    write_fallback_collections: frozenset[str]

    def list_path(self, collection_name: str) -> str | None:
        return self.list_fallback_paths.get(collection_name)

    def select_path(self, *, method: str, path: str, document: Mapping | None) -> str:
        """Only positive schema evidence selects a different path before sending."""
        if not path.startswith("/v2/") or not isinstance(document, Mapping):
            return path
        paths = document.get("paths")
        if not isinstance(paths, Mapping):
            return path

        def declared(candidate: str) -> bool:
            parts = candidate.strip("/").split("/")
            for template, operation in paths.items():
                if not isinstance(template, str) or not isinstance(operation, Mapping):
                    continue
                expected = template.strip("/").split("/")
                if (
                    len(parts) == len(expected)
                    and all(
                        a == b or (b.startswith("{") and b.endswith("}"))
                        for a, b in zip(parts, expected, strict=True)
                    )
                    and method.lower() in operation
                ):
                    return True
            return False

        legacy = self.legacy_path(path)
        return legacy if not declared(path) and declared(legacy) else path

    def collection_supports_legacy_write(self, collection_name: str) -> bool:
        return collection_name in self.write_fallback_collections

    @staticmethod
    def legacy_path(path: str) -> str:
        return path[3:] if path.startswith("/v2/") else path


MANAGEMENT_TRANSPORT_POLICY = ManagementTransportPolicy(
    list_fallback_paths={
        "inference_backends": "/v2/inference-backends",
        "model_route_targets": "/v2/model-route-targets",
        "model_files": "/v2/model-files",
    },
    write_fallback_collections=frozenset(
        {
            "models",
            "model_routes",
            "model_route_targets",
            "api_keys",
        }
    ),
)
