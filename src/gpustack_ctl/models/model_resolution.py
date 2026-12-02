"""Read-only model candidate resolution for agent deployment flows."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import APIError, CLIError, DependencyError, ValidationError
from ..core.issues import render_issue
from ..core.value_utils import get_field, int_or_none, string_or_none
from .sources import (
    ModelMetadata,
    fetch_huggingface_metadata,
    fetch_modelscope_metadata,
    search_huggingface_models,
    search_modelscope_models,
)

SUPPORTED_RESOLVE_SOURCES = ("catalog", "huggingface", "modelscope", "local_path")
REMOTE_RESOLVE_SOURCES = ("huggingface", "modelscope")
DEFAULT_RESOLVE_SOURCES = ("catalog", "huggingface", "modelscope")

_CONFIDENCE_RANK = {"high": 0, "medium": 1, "low": 2}
_SOURCE_RANK = {source: index for index, source in enumerate(SUPPORTED_RESOLVE_SOURCES)}


@dataclass(slots=True)
class ModelCandidate:
    """One read-only model reference candidate."""

    candidate_id: str
    source: str
    display_name: str
    confidence: str
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)
    model_set_id: int | None = None
    model_set_name: str | None = None
    model: str | None = None
    revision: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return {key: value for key, value in payload.items() if value is not None}


RemoteFetcher = Callable[..., ModelMetadata]
RemoteSearcher = Callable[..., list[ModelMetadata]]


def parse_resolve_sources(value: str | None) -> tuple[str, ...]:
    """Parse a comma-separated `models resolve --sources` value."""

    if value is None:
        return DEFAULT_RESOLVE_SOURCES

    raw_items = [item.strip().lower() for item in value.split(",")]
    normalized = [item for item in raw_items if item]
    if not normalized:
        raise ValidationError(
            "At least one model source must be provided.",
            details={"sources": value},
        )

    unsupported = [item for item in normalized if item not in SUPPORTED_RESOLVE_SOURCES]
    if unsupported:
        raise ValidationError(
            "Unsupported model resolve source.",
            details={
                "sources": value,
                "unsupported": unsupported,
                "supported": list(SUPPORTED_RESOLVE_SOURCES),
            },
        )

    selected = set(normalized)
    return tuple(source for source in SUPPORTED_RESOLVE_SOURCES if source in selected)


def split_candidate_id(candidate_id: str) -> tuple[str, str]:
    """Split a `source:<source-native-id>` candidate id on the first separator."""

    source, separator, native_id = candidate_id.partition(":")
    if not separator or not source or not native_id:
        raise ValidationError(
            "Candidate id must use source:<source-native-id> format.",
            details={"candidate_id": candidate_id},
        )
    if source not in SUPPORTED_RESOLVE_SOURCES:
        raise ValidationError(
            "Candidate id uses an unsupported source.",
            details={
                "candidate_id": candidate_id,
                "source": source,
                "supported": list(SUPPORTED_RESOLVE_SOURCES),
            },
        )
    return source, native_id


def resolve_model_candidates(
    client: Any,
    *,
    query: str,
    sources: Sequence[str] = DEFAULT_RESOLVE_SOURCES,
    explicit_sources: bool = False,
    remote_fetchers: dict[str, RemoteFetcher] | None = None,
    remote_searchers: dict[str, RemoteSearcher] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Resolve read-only model candidates without writing GPUStack resources."""

    normalized_query = _normalize_query(query)
    normalized_sources = _normalize_sources(sources)
    if normalized_query.startswith("/"):
        if explicit_sources and "local_path" not in normalized_sources:
            raise ValidationError(
                "A Worker path requires --sources local_path or automatic source selection."
            )
        candidate = ModelCandidate(
            candidate_id=f"local_path:{normalized_query}",
            source="local_path",
            display_name=normalized_query,
            confidence="high",
            reason="explicit_worker_path",
            model=normalized_query,
        )
        return {
            "query": normalized_query,
            "sources": ["local_path"],
            "recommended_candidate_id": candidate.candidate_id,
            "candidates": [candidate.to_dict()],
        }, [
            render_issue(
                "worker_path_requires_server_assessment",
                "This identifies a Worker path only; Server assessment and deployment must verify availability.",
            )
        ]
    if "local_path" in normalized_sources:
        raise ValidationError(
            "local_path model identifier must be an absolute Worker path."
        )
    fetchers = {
        "huggingface": fetch_huggingface_metadata,
        "modelscope": fetch_modelscope_metadata,
        **(remote_fetchers or {}),
    }
    searchers = {
        "huggingface": search_huggingface_models,
        "modelscope": search_modelscope_models,
        **(remote_searchers or {}),
    }

    warnings: list[dict[str, Any]] = []
    candidates: list[ModelCandidate] = []

    if "catalog" in normalized_sources:
        candidates.extend(_catalog_candidates(client, normalized_query))

    if _should_probe_remote(normalized_query, explicit_sources):
        remote_failures_are_errors = _is_explicit_remote_only_request(
            normalized_sources, explicit_sources=explicit_sources
        )
        for source in REMOTE_RESOLVE_SOURCES:
            if source not in normalized_sources:
                continue
            candidate = _remote_candidate(
                source,
                normalized_query,
                fetcher=fetchers[source],
                failures_are_errors=remote_failures_are_errors,
                warnings=warnings,
            )
            if candidate is not None:
                candidates.append(candidate)

    if _should_search_remote(normalized_query, explicit_sources) and not (
        _has_high_confidence_catalog_candidate(candidates)
    ):
        remote_failures_are_errors = _is_explicit_remote_only_request(
            normalized_sources, explicit_sources=explicit_sources
        )
        for source in REMOTE_RESOLVE_SOURCES:
            if source not in normalized_sources:
                continue
            if _has_candidate_from_source(candidates, source):
                continue
            candidates.extend(
                _remote_search_candidates(
                    source,
                    normalized_query,
                    searcher=searchers[source],
                    failures_are_errors=remote_failures_are_errors,
                    warnings=warnings,
                )
            )

    candidates = _sort_and_dedupe_candidates(candidates)
    if not candidates:
        warnings.append(
            render_issue(
                "no_candidates",
                "No deployable model candidates were found for the query.",
                details={
                    "query": normalized_query,
                    "sources": list(normalized_sources),
                },
            )
        )

    result = {
        "query": normalized_query,
        "sources": list(normalized_sources),
        "recommended_candidate_id": _recommended_candidate_id(candidates),
        "candidates": [candidate.to_dict() for candidate in candidates],
    }
    return result, warnings


def _normalize_query(query: str) -> str:
    normalized = query.strip()
    if not normalized:
        raise ValidationError("Model query cannot be empty.")
    return normalized


def _normalize_sources(sources: Sequence[str]) -> tuple[str, ...]:
    selected = set(sources)
    unsupported = [
        source for source in selected if source not in SUPPORTED_RESOLVE_SOURCES
    ]
    if unsupported:
        raise ValidationError(
            "Unsupported model resolve source.",
            details={
                "unsupported": sorted(unsupported),
                "supported": list(SUPPORTED_RESOLVE_SOURCES),
            },
        )
    if not selected:
        raise ValidationError(
            "At least one model source must be provided.",
            details={"supported": list(SUPPORTED_RESOLVE_SOURCES)},
        )
    return tuple(source for source in SUPPORTED_RESOLVE_SOURCES if source in selected)


def _catalog_candidates(client: Any, query: str) -> list[ModelCandidate]:
    adapter = adapt_client(client)
    candidates: list[ModelCandidate] = []
    for search_term in _catalog_search_terms(query):
        payload = adapter.get_json(
            "/model-sets",
            params={"search": search_term, "page": 1, "perPage": 200},
        )
        items = adapter.extract_items(payload, "model sets")
        for item in items:
            model_set_id = int_or_none(get_field(item, "id"), coerce=True)
            model_set_name = string_or_none(get_field(item, "name"), coerce=True)
            if model_set_id is None or model_set_name is None:
                continue
            confidence, reason = _catalog_match(
                search_term, model_set_id, model_set_name
            )
            candidates.append(
                ModelCandidate(
                    candidate_id=_candidate_id("catalog", str(model_set_id)),
                    source="catalog",
                    model_set_id=model_set_id,
                    model_set_name=model_set_name,
                    display_name=model_set_name,
                    confidence=confidence,
                    reason=reason,
                    metadata={
                        "match": {
                            "query": query,
                            "search_term": search_term,
                            "model_set_id": model_set_id,
                            "model_set_name": model_set_name,
                        }
                    },
                )
            )
    return candidates


def _catalog_search_terms(query: str) -> list[str]:
    terms = [query]
    if _looks_source_native_id(query):
        terms.append(query.rsplit("/", 1)[-1])
    deduped: list[str] = []
    for term in terms:
        if term and term not in deduped:
            deduped.append(term)
    return deduped


def _catalog_match(
    query: str, model_set_id: int, model_set_name: str
) -> tuple[str, str]:
    normalized_query = _casefold(query)
    normalized_name = _casefold(model_set_name)
    if normalized_query == str(model_set_id):
        return "high", "catalog_id_exact_match"
    if normalized_query == normalized_name:
        return "high", "catalog_name_exact_match"
    return "medium", "catalog_name_search_match"


def _remote_candidate(
    source: str,
    query: str,
    *,
    fetcher: RemoteFetcher,
    failures_are_errors: bool,
    warnings: list[dict[str, Any]],
) -> ModelCandidate | None:
    try:
        metadata = fetcher(model=query)
    except APIError as exc:
        if _is_remote_not_found(exc):
            return None
        if failures_are_errors:
            raise
        warnings.append(_remote_probe_warning(source, query, exc))
        return None
    except DependencyError as exc:
        if failures_are_errors:
            raise
        warnings.append(_remote_probe_warning(source, query, exc))
        return None

    return ModelCandidate(
        candidate_id=_candidate_id(source, metadata.canonical_model_id),
        source=source,
        model=metadata.canonical_model_id,
        revision=metadata.revision,
        display_name=metadata.canonical_model_id,
        confidence="low",
        reason="remote_exact_id_probe",
        metadata=metadata.to_profile_dict(),
    )


def _remote_search_candidates(
    source: str,
    query: str,
    *,
    searcher: RemoteSearcher,
    failures_are_errors: bool,
    warnings: list[dict[str, Any]],
) -> list[ModelCandidate]:
    try:
        results = searcher(query=query, limit=5)
    except APIError as exc:
        if failures_are_errors:
            raise
        warnings.append(_remote_search_warning(source, query, exc))
        return []
    except DependencyError as exc:
        if failures_are_errors:
            raise
        warnings.append(_remote_search_warning(source, query, exc))
        return []

    candidates: list[ModelCandidate] = []
    for metadata in results:
        confidence, reason = _remote_search_match(query, metadata)
        if confidence is None:
            continue
        candidates.append(
            ModelCandidate(
                candidate_id=_candidate_id(source, metadata.canonical_model_id),
                source=source,
                model=metadata.canonical_model_id,
                revision=metadata.revision,
                display_name=metadata.canonical_model_id,
                confidence=confidence,
                reason=reason,
                metadata={
                    **metadata.to_profile_dict(),
                    "match": {"query": query, "search_source": source},
                },
            )
        )
    return candidates


def _remote_search_match(
    query: str,
    metadata: ModelMetadata,
) -> tuple[str | None, str]:
    normalized_query = _casefold(query)
    searchable = _casefold(
        " ".join(
            [
                metadata.canonical_model_id,
                metadata.model_id,
                metadata.pipeline_tag or "",
                " ".join(metadata.tasks),
                " ".join(metadata.tags),
            ]
        )
    )
    query_tail = _casefold(query.rsplit("/", 1)[-1])
    if normalized_query in {
        _casefold(metadata.canonical_model_id),
        _casefold(metadata.model_id),
    }:
        return "high", "remote_search_exact_match"

    tokens = _query_tokens(query_tail if "/" in query else query)
    if tokens and all(token in searchable for token in tokens):
        return "medium", "remote_search_token_match"
    if tokens and any(token in searchable for token in tokens):
        return "low", "remote_search_partial_match"
    return None, "remote_search_no_match"


def _remote_probe_warning(source: str, query: str, exc: CLIError) -> dict[str, Any]:
    return render_issue(
        "remote_probe_failed",
        f"Remote exact-id probe failed for {source}.",
        details={
            "source": source,
            "query": query,
            "error_code": exc.code,
            "error_message": exc.message,
            "error_details": exc.details,
        },
    )


def _remote_search_warning(source: str, query: str, exc: CLIError) -> dict[str, Any]:
    return render_issue(
        "remote_search_failed",
        f"Remote fuzzy search failed for {source}.",
        details={
            "source": source,
            "query": query,
            "error_code": exc.code,
            "error_message": exc.message,
            "error_details": exc.details,
        },
    )


def _should_probe_remote(query: str, explicit_sources: bool) -> bool:
    if _looks_source_native_id(query):
        return True
    return explicit_sources and _looks_remote_exact_probe_candidate(query)


def _should_search_remote(query: str, explicit_sources: bool) -> bool:
    return explicit_sources or not _looks_source_native_id(query)


def _looks_source_native_id(query: str) -> bool:
    if query.startswith("/"):
        return False
    if "/" not in query:
        return False
    namespace, _, model = query.partition("/")
    return bool(namespace.strip() and model.strip())


def _looks_remote_exact_probe_candidate(query: str) -> bool:
    if query.startswith("/"):
        return False
    return bool(query.strip()) and not any(char.isspace() for char in query)


def _is_explicit_remote_only_request(
    sources: Sequence[str], *, explicit_sources: bool
) -> bool:
    if not explicit_sources:
        return False
    return set(sources).issubset(set(REMOTE_RESOLVE_SOURCES))


def _is_remote_not_found(exc: APIError) -> bool:
    status_code = exc.details.get("status_code")
    payload_code = exc.details.get("payload_code")
    return exc.code == "remote_not_found" or status_code == 404 or payload_code == 404


def _sort_and_dedupe_candidates(
    candidates: list[ModelCandidate],
) -> list[ModelCandidate]:
    sorted_candidates = sorted(
        candidates,
        key=lambda item: (
            _SOURCE_RANK.get(item.source, 99),
            _CONFIDENCE_RANK.get(item.confidence, 99),
            item.display_name.lower(),
        ),
    )
    deduped: list[ModelCandidate] = []
    seen: set[str] = set()
    for candidate in sorted_candidates:
        if candidate.candidate_id in seen:
            continue
        seen.add(candidate.candidate_id)
        deduped.append(candidate)
    return deduped


def _recommended_candidate_id(candidates: list[ModelCandidate]) -> str | None:
    high_confidence = [
        candidate for candidate in candidates if candidate.confidence == "high"
    ]
    if len(high_confidence) == 1:
        return high_confidence[0].candidate_id
    return None


def _has_high_confidence_catalog_candidate(candidates: list[ModelCandidate]) -> bool:
    return any(
        candidate.source == "catalog" and candidate.confidence == "high"
        for candidate in candidates
    )


def _has_candidate_from_source(candidates: list[ModelCandidate], source: str) -> bool:
    return any(candidate.source == source for candidate in candidates)


def _candidate_id(source: str, native_id: str) -> str:
    return f"{source}:{native_id}"


def _casefold(value: str) -> str:
    return " ".join(value.casefold().split())


def _query_tokens(value: str) -> list[str]:
    normalized = _casefold(value).replace("/", " ").replace("-", " ")
    return [item for item in normalized.split() if item]
