"""One Server assessment; no client compatibility or scheduling predictions."""

from __future__ import annotations

import json
import re
from contextlib import suppress
from datetime import UTC, datetime
from math import isfinite
from urllib.parse import parse_qsl, urlsplit

from ..clients.gpustack_adapter import adapt_client
from ..core import errors as _er
from ..core import file_input as _fi
from ..core import read_deadline as _rd_dl
from ..core import redaction as _rd
from ..core.value_utils import derive_public_server_base
from . import configuration_identity as _ci
from .model_update_payload import field_schema, validate_patch_value

MAX_EVALUATION_SPECS = 20
_MU, _NF, _w, _t = _ci.MODEL_UPDATE_SCHEMA, _ci.NEUTRAL_FIELDS, _ci._w, _ci._t
_SF_S = "huggingface=huggingface_repo_id;model_scope=model_scope_model_id;local_path=local_path"
_SOURCE_FIELDS = dict(p.split("=") for p in _SF_S.split(";"))
_G_S = "source huggingface_repo_id huggingface_filename model_scope_model_id model_scope_file_path local_path name description meta replicas categories placement_strategy cpu_offloading distributed_inference_across_workers worker_selector gpu_selector gpu_type_selector backend backend_version backend_parameters image_name run_command env restart_on_error scaling_schedule distributable extended_kv_cache speculative_config generic_proxy native_anthropic_api lora_list quantization mode gpu_filters;;compatible compatibility_messages scheduling_messages default_spec resource_claim resource_claim_by_cluster_id error error_message;;role_resource_claims role_resource_claims_by_cluster_id role_resource_demands_by_cluster_id;;name replicas backend backend_version image_name run_command backend_parameters env gpu_selector worker_selector gpu_type_selector extended_kv_cache speculative_config lora_list dependencies resources"
_G0, _G1, _G2, _G3 = _G_S.split(";;")
_SPEC_FIELDS, _REQUIRED_RESULT_FIELDS = _w(_G0), _w(_G1)
_OPTIONAL_RESULT_FIELDS, _ROLE_FIELDS = _w(_G2), _w(_G3)
_RESULT_FIELDS = _REQUIRED_RESULT_FIELDS | _OPTIONAL_RESULT_FIELDS
_GROUP_EXCLUDED = _w("name description roles disaggregation gather")
_CHK_F = (set(_MU) | _NF.keys()) - _GROUP_EXCLUDED
_RK_S = "evaluation_version schema_baseline status request request_outcome context phase evaluation_requests deployment_mutation inference_requests remote_execution_unknown freshness result result_redacted"
_REP_K = _t(_RK_S)
_E_S = "int=Evaluation was interrupted; Server computation may continue. Do not infer compatibility or retry automatically.;;env=Environment settings are outside this reviewable input contract; use supported non-secret process settings.;;sens=This evaluation input cannot safely represent credential-bearing configuration.;;one=Evaluation requires exactly one non-empty model specification.;;fin=Evaluation input must contain finite JSON values.;;uncorr=GPUStack returned an uncorrelatable model evaluation.;;fail1=GPUStack could not complete the model assessment.;;failn=GPUStack could not complete any model assessment.;;role_sens=Credential-bearing or opaque role configuration cannot be evaluated.;;role_env=Role environment must map usable names to single-line strings.;;to=Evaluation timeout must be between 0.01 and 3600 seconds.;;bad_src=Use a concrete native model source, not a Catalog set or an inferred source.;;no_ref=The selected source requires its exact model reference.;;mix_src=Evaluation cannot mix model source identities.;;abs_lp=Evaluation requires an absolute Worker model path.;;lbl_s=Evaluation label fields must be strings or null.;;req_obj=Evaluation requires one positive cluster_id and model_specs.;;min_1=Evaluation requires at least one non-empty model specification.;;non_emp=Evaluation requires non-empty model specification objects.;;size=Evaluation input exceeds 1000000 bytes.;;role_miss=Role placement requires explicit roles.;;role_cnt=Declare one to three explicit deployment roles.;;role_sup=Role fields or name are not supported.;;role_rep=Role replicas must be positive integers.;;role_uniq=Roles must be unique and model replicas must be 0 or 1.;;gpu_u=gpu_filters contains unreviewed fields.;;gpu_bad=Invalid GPU filter input.;;grp_unsup=Server does not support the requested group field.;;grp_bad=Group request shape is not declared by Server.;;grp_abs=Group input contains fields absent from Server schema.;;ev_inc=GPUStack returned incomplete or inconsistent evaluation fields.;;unrev=Evaluation includes server-owned or unreviewed fields.;;grp_sch=Server does not declare a supported group assessment request.;;deep=Evaluation response is too deeply nested to inspect safely.;;max_sp=Evaluation accepts at most 20 model specifications per request."
_E = dict(p.split("=", 1) for p in _E_S.split(";;"))
_err, _req = _ci._errs(_E, dflt=_er.ValidationError, none_if_empty=True, neg=True)


def _ae(k, code):
    return _err(k, cls=_er.APIError, code=code)


def evaluate_model(client, *, request, server_url, **kw):
    """Return the selected Server's result without applying its proposed defaults."""
    to = kw.get("timeout_seconds", 60.0)
    ploc = kw.get("preserve_locations", False)
    ams = kw.get("allow_multiple_specs", False)
    _req(isfinite(to) and 0.01 <= to <= 3600, "to")
    validate_evaluation_request(request, allow_multiple_specs=ams)
    ad, sb = adapt_client(client), derive_public_server_base(server_url)
    now = datetime.now(UTC).isoformat()
    ctx = {"server_url": sb, "effective_tenant": "unknown"}
    ctx["requested_organization_id"] = ad.requested_organization_id()
    fr = {"requested_at": now, "received_at": None, "server_computed_at": None}
    fr["cache_age_seconds"] = None
    pr = _ci.scrub_public(_rd.redact_sensitive_fields(request), preserve_locations=ploc)
    v1 = (1, "GPUStack v2.3.1", "unknown", pr, "not_sent", ctx, "preflight")
    rep = dict(zip(_REP_K, (*v1, 0, False, 0, False, fr, None, None), strict=True))
    specs, n = request["model_specs"], len(request["model_specs"])
    try:
        with _rd_dl.read_timeout(to):
            if rs := [s for s in specs if s.get("roles")]:
                doc = ad.get_openapi_json()
                try:
                    post = doc["paths"]["/v2/model-evaluations"]["post"]
                    sch = post["requestBody"]["content"]["application/json"]["schema"]
                    arr = field_schema(sch, doc)["properties"]["model_specs"]
                    props = arr.get("anyOf", [arr])[0]["items"]["properties"]
                except (KeyError, TypeError):
                    raise _err("grp_sch", "group_schema_unavailable") from None
                for sp in rs:
                    validate_group_properties(doc, sp, props)
                rep["schema_baseline"] = "observed group request schema"
            rep["evaluation_requests"], rep["phase"] = 1, "request"
            rep["request_outcome"] = "unknown"
            resp = ad.evaluate_model_json(request, timeout_seconds=to)
        rep["request_outcome"], rep["phase"] = "succeeded", "response_validation"
        fr["received_at"] = datetime.now(UTC).isoformat()
        rs = resp.get("results") if isinstance(resp, dict) else None
        bad_rs = not isinstance(rs, list) or len(rs) != n
        if bad_rs or any(not isinstance(x, dict) for x in rs):
            raise _ae("uncorr", "evaluation_response_invalid")
        pub = [public_evaluation_result(x, preserve_locations=ploc) for x in rs]
        for item in rs:
            validate_evaluation_result(item, request["cluster_id"])
        if n == 1:
            rep["result"], rep["result_redacted"] = pub[0], pub[0] != rs[0]
            if rs[0].get("error") is True:
                rep["status"] = "failed"
                raise _ae("fail1", "evaluation_failed")
            rep["status"] = "compatible" if rs[0]["compatible"] else "incompatible"
        else:
            err_n = sum(1 for x in rs if x.get("error") is True)
            ok_n = sum(not x.get("error") and x.get("compatible") is True for x in rs)
            bad_n = n - err_n - ok_n
            rep |= {"results": pub, "result": pub[0], "result_redacted": pub != rs}
            rep |= {"spec_count": n, "compatible_count": ok_n, "error_count": err_n}
            rep["incompatible_count"], rep["independent_evaluation"] = bad_n, True
            if err_n == n:
                rep["status"] = "failed"
                raise _ae("failn", "evaluation_failed")
            st = "compatible" if ok_n == n else "partial"
            rep["status"] = "incompatible" if bad_n == n else st
        rep["phase"] = "complete"
    except (_rd_dl.ReadDeadlineExpired, KeyboardInterrupt, RecursionError) as cause:
        if isinstance(cause, RecursionError):
            rep["result"] = None
            if "results" in rep:
                rep["results"] = None
            err = _ae("deep", "evaluation_response_invalid")
        else:
            rep["remote_execution_unknown"] = True
            t_exp = isinstance(cause, _rd_dl.ReadDeadlineExpired)
            rc = "evaluation_timeout" if t_exp else "evaluation_interrupted"
            err = _ae("int", rc)
        err.data = rep
        raise err from None
    except _er.CLIError as err:
        if rep["request_outcome"] != "succeeded":
            ev = err.details.get("evaluation_requests", rep["evaluation_requests"])
            out = err.details.get("request_outcome", "unknown" if ev else "not_sent")
            unk = err.details.get("remote_execution_unknown", out == "unknown")
            rep |= {"evaluation_requests": ev, "request_outcome": out}
            rep["remote_execution_unknown"] = unk
            ph = "preflight" if not ev else rep["phase"]
            rep["phase"] = "response_validation" if out == "succeeded" else ph
        err.data = rep
        raise
    return rep


_SENS_Q = re.compile(
    r"(?:^|[_-])(tok|token|key|sig|signature|sec|secret|pass|password|auth|cred|credential|x-amz-)",
    re.I,
)
_DESC_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s<>\"'\\\x00-\x1f\x7f]+")


def _desc_has_secret_query(text: str) -> bool:
    for m in _DESC_URL.finditer(text):
        p = None
        with suppress(ValueError):
            p = urlsplit(m[0])
        if p is not None and p.query:
            for k, _ in parse_qsl(p.query, keep_blank_values=True):
                if _rd.is_sensitive_field(k) or _SENS_Q.search(k):
                    return True
    return False


def _has_cred_url(value, *, key: str | None = None):
    if isinstance(value, str):
        if key == "description":
            return _rd.has_credential_url(
                value, include_query=False
            ) or _desc_has_secret_query(value)
        return _rd.has_credential_url(value)
    if isinstance(value, dict):
        return any(
            _has_cred_url(k) or _has_cred_url(v, key=str(k)) for k, v in value.items()
        )
    return isinstance(value, list) and any(_has_cred_url(item) for item in value)


def _validate_evaluation_spec(spec):
    if unknown := set(spec) - _SPEC_FIELDS - _NF.keys():
        raise _err("unrev", fields=sorted(unknown))
    src = spec.get("source")
    _req(isinstance(src, str) and src in _SOURCE_FIELDS, "bad_src")
    ref = spec.get(_SOURCE_FIELDS[src])
    _req(isinstance(ref, str) and bool(ref.strip()), "no_ref")
    mix = any(spec.get(f) is not None for o, f in _SOURCE_FIELDS.items() if o != src)
    _req(not mix, "mix_src")
    _req(src != "local_path" or ref.startswith("/"), "abs_lp")
    for f in ("name", "description", "quantization", "mode"):
        _req(spec.get(f) is None or isinstance(spec[f], str), "lbl_s", field=f)
    r_env = "evaluation_environment_unsupported"
    _req(_ci.environment_issue(spec.get("env")) is None, "env", r_env)
    # Reuse structural checks only; never let normalized defaults alter caller input.
    _ci.validate_model_update_request({k: v for k, v in spec.items() if k in _CHK_F})
    if (roles := spec.get("roles")) is None:
        ok_dg = spec.get("disaggregation") is None and spec.get("gather") is None
        _req(ok_dg, "role_miss")
    else:
        _req(isinstance(roles, list) and 1 <= len(roles) <= 3, "role_cnt")
        names = []
        for role in roles:
            bad_r = not isinstance(role, dict) or set(role) - _ROLE_FIELDS
            ok_n = not bad_r and role.get("name") in {"prefill", "decode", "router"}
            _req(ok_n, "role_sup")
            names.append(role["name"])
            rep = role.get("replicas", 1)
            _req(type(rep) is int and rep >= 1, "role_rep")
            bps = role.get("backend_parameters")
            sens_r = role.get("run_command") or _rd.has_credential_arguments(bps)
            _req(not sens_r, "role_sens", "evaluation_sensitive_input")
            _req(_ci.environment_issue(role.get("env")) is None, "role_env", r_env)
            if local := {k: v for k, v in role.items() if k in _MU and k != "name"}:
                _ci.validate_model_update_request(local)
        ok_u = len(set(names)) == len(names) and spec.get("replicas", 1) in (0, 1)
        _req(ok_u, "role_uniq")
    if (filters := spec.get("gpu_filters")) is not None:
        alw = {"vendor", "vendor_variant", "compute_capability"}
        _req(isinstance(filters, dict) and not (set(filters) - alw), "gpu_u")
        for key, val in filters.items():
            ok_s = isinstance(val, list) and all(isinstance(x, str) for x in val)
            ok = val is None or isinstance(val, str)
            _req(ok or (key != "compute_capability" and ok_s), "gpu_bad", field=key)
    try:
        s1 = bool(spec.get("run_command")) or _rd.redact_sensitive_fields(spec) != spec
        s2 = _fi.object_contains_secrets(spec) or _has_cred_url(spec)
        sens = s1 or s2 or _rd.has_credential_arguments(spec.get("backend_parameters"))
    except (ValueError, TypeError, RecursionError):
        raise _err("fin") from None
    _req(not sens, "sens", "evaluation_sensitive_input")


def validate_evaluation_request(request, *, allow_multiple_specs=False):
    """Validate representable input, not compatibility, placement or backend choice."""
    ok_r = isinstance(request, dict) and set(request) == {"cluster_id", "model_specs"}
    ok_r = ok_r and _ci._pint(request["cluster_id"])
    _req(ok_r, "req_obj", "evaluation_spec_invalid")
    specs, k1 = request["model_specs"], "min_1" if allow_multiple_specs else "one"
    _req(isinstance(specs, list) and bool(specs), k1, "evaluation_spec_invalid")
    _req(allow_multiple_specs or len(specs) == 1, "one", "evaluation_spec_invalid")
    if allow_multiple_specs and len(specs) > MAX_EVALUATION_SPECS:
        kw = {"spec_count": len(specs), "max_specs": MAX_EVALUATION_SPECS}
        raise _err("max_sp", "evaluation_spec_count_exceeded", **kw)
    bad_sp = any(not isinstance(s, dict) or not s for s in specs)
    rk = "non_emp" if allow_multiple_specs else "one"
    _req(not bad_sp, rk, "evaluation_spec_invalid")
    for spec in specs:
        _validate_evaluation_spec(spec)
    try:
        size = len(json.dumps(request, allow_nan=False).encode("utf-8"))
    except (ValueError, TypeError, RecursionError):
        raise _err("fin") from None
    _req(size <= 1_000_000, "size")


def validate_group_properties(document, spec, properties):
    """Require declared group fields and reject fields Server would silently ignore."""
    for field in ("roles", "disaggregation", "gather"):
        if field not in spec:
            continue
        _req(field in properties, "grp_unsup", field=field)
        sch = field_schema(properties[field], document)
        validate_patch_value(field, spec[field], sch)
        if spec[field] is None:
            continue
        ao, ts = sch.get("anyOf", [sch]), {"array", "object"}
        cands = [p for p in ao if isinstance(p, dict) and p.get("type") in ts]
        member = cands[0] if cands else None
        _req(member is not None, "grp_bad")
        if field == "roles":
            dec = member.get("items", {}).get("properties", {})
            unknown = set().union(*(set(r) - set(dec) for r in spec[field]))
        else:
            unknown = set(spec[field]) - set(member.get("properties", {}))
        _req(not unknown, "grp_abs", field=field, fields=sorted(unknown))


def _project_process_fields(public, original, *, preserve_locations):
    for field in ("env", "run_command"):
        if field in original and original[field] in (None, "", {}):
            public[field] = original[field]
    src_env = original.get("env")
    env = {}
    if isinstance(src_env, dict):
        for k, v in src_env.items():
            e = {k: v}
            ok = _ci.environment_issue(e) is None
            ok = ok and _rd.redact_sensitive_fields(e) == e
            if ok and _rd.redact_url_credentials(e, preserve_locations=True) == e:
                env[k] = v
    if env:
        public["env"] = _ci.scrub_public(env, preserve_locations=preserve_locations)
    if isinstance(src_env, dict) and len(env) != len(src_env):
        om = sorted(set(src_env) - set(env))
        public["env_omitted_fields"] = _ci.scrub_public(om, preserve_locations=False)


def public_evaluation_result(result, *, preserve_locations=False):
    """Remove opaque inputs and project locations for the selected consumer."""
    kw = {"preserve_locations": preserve_locations}
    pub = _ci.scrub_public(result, **kw, drop_fields={"env", "run_command"})
    ods, pds = result.get("default_spec"), pub.get("default_spec")
    if isinstance(ods, dict) and isinstance(pds, dict):
        ors, prs = ods.get("roles"), pds.get("roles")
        if isinstance(ors, list) and isinstance(prs, list):
            for o, c in zip(ors, prs, strict=False):
                if isinstance(o, dict) and isinstance(c, dict):
                    _project_process_fields(c, o, preserve_locations=preserve_locations)
        _project_process_fields(pds, ods, preserve_locations=preserve_locations)
    bp = pds.get("backend_parameters") if isinstance(pds, dict) else None
    if _rd.has_credential_arguments(bp):
        pds.pop("backend_parameters", None)
    return pub


def _ints(obj, keys):
    if not isinstance(obj, dict):
        return False
    return all(type(obj.get(f)) is int and obj[f] >= 0 for f in keys)


def _role_ok(item, demand=False):
    if not _ints(item, ("replicas", "ram", "vram")):
        return False
    role, pr = item.get("role"), item.get("per_replica")
    ok_d = not demand or (type(item.get("placeable")) is int and item["placeable"] >= 0)
    ok_p = pr is None or _ints(pr, ("ram", "vram"))
    return isinstance(role, str) and bool(role.strip()) and ok_p and ok_d


def validate_evaluation_result(result, cluster_id):
    """Validate returned facts without filling Server defaults or deriving feasibility."""
    invalid = set(_REQUIRED_RESULT_FIELDS) - set(result)
    if type(result.get("compatible")) is not bool:
        invalid.add("compatible")
    if result.get("error") is not None and type(result["error"]) is not bool:
        invalid.add("error")
    em = result.get("error_message")
    bad_em = em is not None and not isinstance(em, str)
    if bad_em or (result.get("error") is not True and em):
        invalid.add("error_message")
    for field in ("compatibility_messages", "scheduling_messages"):
        val = result.get(field)
        if val is not None and not _ci._strs(val):
            invalid.add(field)
    if (default := result.get("default_spec")) is not None:
        source = default.get("source") if isinstance(default, dict) else None
        if not isinstance(source, str) or source not in _SOURCE_FIELDS:
            invalid.add("default_spec.source")
        else:
            ref = default.get(_SOURCE_FIELDS[source])
            if not isinstance(ref, str) or not ref.strip():
                invalid.add("default_spec.reference")
            try:
                ex = {"name", "description"}
                d = {k: v for k, v in default.items() if k in _MU and k not in ex}
                _ci.validate_model_update_request(d)
            except _er.ValidationError:
                invalid.add("default_spec")
    cid, cl = str(cluster_id), result.get("resource_claim")
    if cl is not None and not _ints(cl, ("ram", "vram")):
        invalid.add("resource_claim")
    rc = result.get("role_resource_claims")
    bad_rc = not isinstance(rc, list) or any(not _role_ok(x) for x in rc)
    if rc is not None and bad_rc:
        invalid.add("role_resource_claims")
    for k, dm in (
        ("resource_claim_by_cluster_id", "claim"),
        ("role_resource_claims_by_cluster_id", False),
        ("role_resource_demands_by_cluster_id", True),
    ):
        if (val := result.get(k)) is None:
            continue
        ok = isinstance(val, dict) and not (set(val) - {cid})
        if ok and dm == "claim":
            ok = all(_ints(v, ("ram", "vram")) for v in val.values())
        elif ok:
            vs, rf = val.values(), _role_ok
            ok = all(isinstance(v, list) and all(rf(i, dm) for i in v) for v in vs)
        if not ok:
            invalid.add(k)
    if invalid:
        d = {"fields": sorted(invalid)}
        raise _err("ev_inc", cls=_er.APIError, code="evaluation_response_invalid", **d)
