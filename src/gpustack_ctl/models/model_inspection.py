"""Exact model-reference inspection and public profile normalization."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from ..clients.gpustack_adapter import adapt_client
from ..core import errors as _er
from ..core.redaction import scrub_log_text
from ..core.value_utils import int_or_none, render_issue
from ..resources import inventory as _inv
from .model_observation import model_file_path, model_file_ready, safe_model_file
from .model_resolution import split_candidate_id
from .sources import ModelMetadata, fetch_model_metadata

SOURCE_RESPONSE_SOURCES = frozenset({"huggingface", "modelscope"})
_FS_S = "revision=source_reported_not_deployment_pin;backend_candidates=source_hints_not_server_compatibility;quantizations=source_text_hints_not_weight_validation;weight_bytes=listed_weight_file_sizes_not_runtime_memory;context_window=unambiguous_declared_text_limit_not_runtime_limit;gated=source_access_policy_not_server_credential_access"
_FIELD_SEMANTICS = dict(p.split("=") for p in _FS_S.split(";"))
_W = "Wait for the model file to become ready or provide a worker-visible path."
_M = "Do not treat management-host access as proof of Worker visibility."
_N1 = "Run models inspect --local-path <path> --probe-remote when GPUStack settings are available."
_N2 = "Keep Worker visibility unknown until /v2/model-files reports the exact path as ready."
_CM = "A catalog candidate is a GPUStack model set; planning must select one executable spec."
_SM = "Source response inspection is available only for Hugging Face or ModelScope references."


def _ve(msg, **det):
    return _er.ValidationError(msg, details=det or None)


_NK = ("management_host", "server", "workers", "next_actions")


def _pe(mgmt, srv, wrk, code, det, acts=None):
    sev = {"source": "gpu_stack_server", "code": code, "details": det}
    wev = {"source": "gpu_stack_worker", "code": code, "details": det}
    s, w = {"status": srv, "evidence": sev}, {"status": wrk, "evidence": wev}
    acts_l = [_N1, _N2] if acts is None else acts
    return dict(zip(_NK, (mgmt, s, w, acts_l), strict=True))


def _unprobed(local_path, mgmt=None):
    if mgmt is None:
        p = Path(local_path)
        ex = p.exists()
        k = "file" if p.is_file() else ("directory" if p.is_dir() else "unknown")
        ev = {"source": "management_host"}
        ev["code"] = "path_observed" if ex else "path_not_observed"
        mgmt = {"status": "supported" if ex else "unknown", "exists": ex}
        mgmt["kind"], mgmt["evidence"] = k, ev
    det = {"path": scrub_log_text(local_path, preserve_url_locations=True)}
    return _pe(mgmt, "unknown", "unknown", "remote_probe_not_requested", det)


def _profile_payload(md, cid, rkind, isr=False):
    p = md.to_profile_dict()
    if isr:
        p["source_response"] = md.to_source_response_dict()
    src = md.source
    _SRS = SOURCE_RESPONSE_SOURCES
    b = "source_metadata" if src in _SRS else "control_machine_metadata"
    ins = {"basis": "server_catalog" if src == "catalog" else b}
    ins["observed_at"] = datetime.now(UTC).isoformat()
    ins["deployment_evaluated"] = ins["runtime_verified"] = False
    ins["field_semantics"] = _FIELD_SEMANTICS
    return p | {"candidate_id": cid, "reference_kind": rkind, "inspection": ins}


def inspect_local_path_visibility(client, *, local_path):
    """Compare control-machine evidence with read-only GPUStack model-file evidence."""
    unp = _unprobed(local_path)
    mgmt = unp["management_host"]
    if client is None:
        return unp
    ad, mf = adapt_client(client), "model_files"
    try:
        items = ad.list_items_json(mf, resource_name=mf, paginate=True)
    except _er.DependencyError as exc:
        return _pe(mgmt, "unknown", "unknown", "remote_probe_unavailable", exc.details)
    except _er.APIError as exc:
        sc = exc.details.get("status_code")
        fb = "unsupported" if sc == 404 else "unknown"
        st = "forbidden" if sc in {401, 403} else fb
        return _pe(mgmt, st, "unknown", exc.code, exc.details)
    except Exception as exc:
        det = {"reason": scrub_log_text(str(exc), preserve_url_locations=True)}
        return _pe(mgmt, "unknown", "unknown", "remote_probe_failed", det)
    matches = [x for x in items if model_file_path(x) == local_path]
    if not matches:
        det = {"path": scrub_log_text(local_path, preserve_url_locations=True)}
        det["observed_file_count"] = len(items)
        return _pe(mgmt, "supported", "unknown", "path_not_listed", det)
    ready = [x for x in matches if model_file_ready(x)]
    w_items = [safe_model_file(x) for x in (ready or matches)]
    w_cd = "path_ready" if ready else "path_not_ready"
    w_ev = [{"source": "gpu_stack_worker", "code": w_cd, "items": w_items}]
    sev = {"source": "gpu_stack_server", "code": "path_listed"}
    sev["match_count"] = len(matches)
    srv = {"status": "supported", "evidence": sev}
    wrk = {"status": "supported" if ready else "unknown", "evidence": w_ev}
    acts = [] if ready else [_W, _M]
    return dict(zip(_NK, (mgmt, srv, wrk, acts), strict=True))


def inspect_model_profile(client, **kw):
    """Inspect one exact candidate or explicit worker-visible local path."""
    g = kw.get
    cid, lp = g("candidate_id"), g("local_path")
    ft = g("metadata_fetcher") or fetch_model_metadata
    isr = g("include_source_response", False)
    if bool(cid) == bool(lp):
        m = "Model inspection requires exactly one of candidate_id or local_path."
        raise _ve(m, candidate_id=cid, local_path=lp)
    src, nid = ("local_path", lp) if lp is not None else split_candidate_id(cid or "")
    if isr and src not in SOURCE_RESPONSE_SOURCES:
        raise _ve(_SM, source=src, supported_sources=sorted(SOURCE_RESPONSE_SOURCES))
    if lp is not None:
        md = ft(source="local_path", model=lp)
        prof = _profile_payload(md, None, "local_path", isr)
        if g("probe_remote", False):
            pe = inspect_local_path_visibility(client, local_path=lp)
        else:
            pe = _unprobed(lp)
        return prof | {"path_evidence": pe}, list(prof["warnings"])
    if src != "catalog":
        prof = _profile_payload(ft(source=src, model=nid), cid, "model", isr)
        return prof, list(prof["warnings"])
    if (ms_id := int_or_none(nid, coerce=True)) is None:
        m = "Catalog candidate id must contain an integer model-set id."
        raise _ve(m, candidate_id=f"catalog:{nid}")
    ad = adapt_client(client)
    if (ms := _inv.find_catalog_model_set(ad, ms_id)) is None:
        raise _ve("Catalog model set was not found.", model_set_id=ms_id)
    if (name := ms.get("name")) is None:
        raise _ve("Catalog model set is missing a name.", model_set_id=ms_id)
    specs = _inv.list_catalog_specs(ad, ms_id)
    det = {"model_set_id": ms_id, "spec_count": len(specs)}
    warn = render_issue("catalog_model_set_not_executable", _CM, details=det)
    md = ModelMetadata("catalog", str(ms_id), name, *(None,) * 5, warnings=[warn])
    prof = _profile_payload(md, f"catalog:{ms_id}", "catalog_model_set")
    prof["catalog_model_set"] = {"id": ms_id, "name": name}
    norm = _inv.normalize_catalog_spec
    prof["available_specs"] = [p for s in specs if (p := norm(s)) is not None]
    return prof, list(prof["warnings"])
