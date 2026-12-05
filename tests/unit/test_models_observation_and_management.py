"""Unit tests for models observation, management, and CLI handlers."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.core.errors import CLIError as _C
from gpustack_ctl.core.errors import UserActionRequiredError as _U
from gpustack_ctl.core.errors import ValidationError as _V
from gpustack_ctl.models import model_management as mm
from gpustack_ctl.models import model_observation as mo
from gpustack_ctl.output.envelope import EventStream

from . import fakes as _f


def _svc(*, restart: bool = False) -> _f.FakeGPUStackService:
    s = _f.FakeGPUStackService()
    s.models[10]["local_path"] = "/models/demo"
    if restart:
        paths = dict(_f.make_openapi_spec()["paths"])
        paths["/v2/models/{id}/restart"] = {"post": {"responses": {"200": {}}}}
        s.openapi_spec = _f.make_openapi_spec(paths=paths)
    return s


def _tty(*, tty: bool = True) -> io.StringIO:
    buf = io.StringIO()
    buf.isatty = lambda: tty  # type: ignore[method-assign]
    return buf


def _fail(exc: type[Any], fn: object, *a: object, **kw: object) -> Any:
    with pytest.raises(exc) as ei:
        fn(*a, **kw)  # type: ignore[operator]
    return ei.value


def test_model_file_projection_and_redaction() -> None:
    c1 = dict(id=1, local_path="/m/a", state="ready", token="s")
    c2 = dict(id=2, resolved_paths=["rel/b"], state="downloading")
    c3 = dict(id=3, path="/cache/c", ready=True)
    for raw, ep, ea, er in (
        (c1, "/m/a", "/m/a", True),
        (c2, "rel/b", None, False),
        (c3, "/cache/c", "/cache/c", True),
    ):
        assert mo.model_file_path(raw) == ep
        assert mo.absolute_model_file_path(raw) == ea
        assert mo.model_file_ready(raw) is er
        rec = mo.model_file_record(raw)
        assert "token" not in rec and rec["id"] == raw["id"]
        assert mo.safe_model_file(raw)["id"] == raw["id"]
    scrub = mo.redact_model_file_changed_fields(
        dict(instances=[1], token="abc", state="ready")
    )
    assert "instances" not in scrub and scrub.get("token") != "abc"
    assert scrub["state"] == "ready"


def test_derive_lifecycle_state_variants() -> None:
    d_rdy = dict(
        roles=[dict(name="p", replicas=2)],
        state="running",
        role_status={"p": {"ready": 2}},
    )
    d_rdy["disaggregation"] = {"readiness": "all"}
    d_err = dict(roles=[dict(name="p", replicas=2)], state="error", role_status={})
    cases = (
        (dict(replicas=0, ready_replicas=0), [], "stopped"),
        (dict(replicas=2, ready_replicas=2), ["running", "running"], "ready"),
        (dict(replicas=2, ready_replicas=1), ["running", "error"], "error"),
        (dict(replicas=2, ready_replicas=1), ["running", "starting"], "degraded"),
        (dict(replicas=2, ready_replicas=0), ["initializing"], "not_ready"),
        (dict(replicas=-1, ready_replicas=0), [], "unknown"),
        (dict(roles=[dict(name="p", replicas=1)], replicas=0), [], "stopped"),
        (d_rdy, [], "ready"),
        (d_err, [], "error"),
    )
    for over, states, exp in cases:
        insts = [_f.make_instance(id=20 + i, state=st) for i, st in enumerate(states)]
        assert mo.derive_lifecycle_state(_f.make_model(**over), insts) == exp


def test_list_watch_and_status_observation() -> None:
    s = _svc()
    s.models[10].update(ready_replicas=0, env={"OPENAI_API_KEY": "sk-secret-123"})
    s.instances[21] = _f.make_instance(id=21, state="error", state_message="OOM")
    res = mo.list_deployed_models(s.client, backend="vllm", limit=10, sort_by="-name")[
        0
    ]
    assert res["count"] == 1 and res["filters"]["backend"] == "vllm"
    for bad in ({"limit": 0}, {"cluster_id": 0}, {"sort_by": "id"}):
        _fail(_V, mo.list_deployed_models, s.client, **bad)
    st = mo.get_model_status(s.client, selector=mo.ModelSelector(route="demo"))[0]
    assert st["lifecycle_state"] == "error"
    assert st["recent_issues"][0]["instance_id"] == 21
    assert "env" in st["identity"]["configuration_revision"]["missing_fields"]
    ev_pl = json.dumps({"type": 1, "data": _f.make_model(id=10, ready_replicas=1)})
    s.stream_events = [f"data: {ev_pl}", ""]
    out = io.StringIO()
    ev = EventStream(out, jsonl=True)
    wres = mo.watch_models(
        s.client, events=ev, limit=5, max_events=1, watch_timeout=1.0
    )
    assert wres["event_count"] == 1 and "watch_client_filter_ignored" in out.getvalue()


def test_observe_route_targets_degraded_and_selector_errors() -> None:
    s, sel_nm = _svc(), mo.ModelSelector(name="demo")
    s.status_overrides[("GET", "/v2/model-route-targets")] = 500
    obs, warns = mo.observe_model(s.client, selector=sel_nm)
    assert not obs.route_targets_observed
    assert warns[0]["code"] == "route_target_lookup_failed"
    _fail(_C, mo.observe_model, s.client, selector=sel_nm, route_targets_required=True)
    for sel in (mo.ModelSelector(), mo.ModelSelector(name="missing")):
        _fail(_V, mo.resolve_model_selector, s.client, sel)
    s.models[11] = _f.make_model(id=11, name="demo")
    _fail(_V, mo.resolve_model_selector, s.client, sel_nm)
    s2 = _svc()
    s2.route_targets[8]["model_id"] = None
    _fail(_U, mo.resolve_model_selector, s2.client, mo.ModelSelector(route="demo"))
    s2.route_targets[8]["model_id"] = 10
    s2.route_targets[9] = _f.make_route_target(id=9, model_id=12)
    s2.models[12] = _f.make_model(id=12, name="other")
    _fail(_U, mo.resolve_model_selector, s2.client, mo.ModelSelector(route="demo"))


def test_reset_model_file_paths() -> None:
    s = _svc()
    _fail(_V, mo.reset_model_file, s.client, file_id=0)
    _fail(_U, mo.reset_model_file, s.client, file_id=1)
    assert mo.reset_model_file(s.client, file_id=1, dry_run=True)["preflight_blocker"]
    s.model_files[1]["state"] = "error"
    assert "preflight_blocker" not in mo.reset_model_file(
        s.client, file_id=1, dry_run=True
    )

    def _reset_ok(_req: httpx.Request) -> httpx.Response:
        s.model_files[1]["state"] = "downloading"
        return httpx.Response(200, json={})

    rp = ("POST", "/v2/model-files/1/reset")
    s.status_overrides[rp] = _reset_ok
    assert (
        mo.reset_model_file(s.client, file_id=1, yes=True)["resource"]["state"]
        == "downloading"
    )
    s.model_files[1]["state"] = "error"
    s.status_overrides[rp] = 500
    err = _fail(_C, mo.reset_model_file, s.client, file_id=1, yes=True)
    assert "gpustackctl models files" in err.details.get("recovery_command", "")


def test_wait_progress_modes() -> None:
    insts = [dict(id=i, state="downloading", download_progress=40.0) for i in range(6)]
    e1 = dict(phase="downloading", download_progress=40.0, elapsed_seconds=1.0)
    e1 |= dict(identity={"model_id": 10}, instances=insts)
    e2 = dict(
        phase="starting", elapsed_seconds=40.0, ready_replicas=1, expected_replicas=2
    )
    e2 |= dict(
        observation_stale=True,
        last_observed_at="2026-09-20T00:00:00Z",
        message="wait",
        instances=[],
    )
    buf = _tty(tty=True)
    with mo.WaitProgress("tty", pretty=True, stream=buf, label="deploy") as wp:
        wp(e1)
        wp(e2)
    assert "40.00% (files)" in buf.getvalue() and "\x1b[?25h" in buf.getvalue()
    jbuf = io.StringIO()
    with pytest.raises(_V), mo.WaitProgress("jsonl", pretty=False, stream=jbuf) as jp:
        jp(e1)
        raise _V("bad")
    assert '"type": "error"' in jbuf.getvalue()
    pbuf = _tty(tty=False)
    with mo.WaitProgress("plain", pretty=True, stream=pbuf) as pp:
        pp(e1)
        pp({**e1, "elapsed_seconds": 5.0})
        pp({**e1, "elapsed_seconds": 40.0})
    assert pbuf.getvalue().count("[deploy] downloading") == 2


def test_scale_stop_update_runtime_and_error_mapping() -> None:
    s, sel = _svc(), mo.ModelSelector(model_id=10)
    dry_s = mm.scale_model(s.client, selector=sel, replicas=2, dry_run=True)[0]
    assert dry_s["planned_request"]["payload"] == {"replicas": 2}
    res = mm.scale_model(s.client, selector=sel, replicas=2)[0]
    assert res["model_after"]["replicas"] == 2 and not res["restart_required"]
    assert mm.stop_model(s.client, selector=sel)[0]["model_after"]["replicas"] == 0
    rt_res = mm.update_model_runtime(
        s.client, selector=sel, backend_parameters=["--tp=1"]
    )[0]
    assert rt_res["model_after"]["backend_parameters"] == ["--tp=1"]
    _fail(_V, mm.update_model_runtime, s.client, selector=sel)
    s.models[10]["scaling_schedule"] = {"enabled": True}
    e_s = _fail(_C, mm.scale_model, s.client, selector=sel, replicas=1)
    assert e_s.details["reason"] == "replicas_managed_by_scaling_schedule"
    s.models[10]["scaling_schedule"] = None
    put10 = ("PUT", "/v2/models/10")
    s.status_overrides[put10] = httpx.ReadTimeout("slow")
    assert (
        _fail(_C, mm.scale_model, s.client, selector=sel, replicas=3).code
        == "write_outcome_unknown"
    )
    s.status_overrides[put10] = 422
    assert (
        _fail(_C, mm.scale_model, s.client, selector=sel, replicas=3).details[
            "request_outcome"
        ]
        == "failed"
    )


def test_restart_and_delete_paths() -> None:
    s, sel = _svc(), mo.ModelSelector(route="demo")
    kw = dict(wait_timeout_seconds=5.0, wait_interval_seconds=0.01)

    def _put_m(req: httpx.Request) -> httpx.Response:
        pl = json.loads(req.content)
        s.models[10].update(pl | {"ready_replicas": pl.get("replicas", 1)})
        s.instances = {}
        if pl.get("replicas") != 0:
            s.instances[21] = _f.make_instance(
                id=21, name="demo-inst-21", state="running"
            )
        return httpx.Response(200, json=s.models[10])

    s.status_overrides[("PUT", "/v2/models/10")] = _put_m
    rs = mm.restart_model
    assert (
        rs(s.client, selector=sel, **kw, dry_run=True)[0]["restart"]["mode"]
        == "replica"
    )
    ok = rs(s.client, selector=sel, **kw)[0]
    assert ok["restart"]["resumed"]["model_after"]["replicas"] == 1
    s.models[10]["replicas"] = 0
    sel_id = mo.ModelSelector(model_id=10)
    _fail(_V, rs, s.client, selector=sel_id, **kw)
    s.models[10].update(replicas=1, roles=[{"name": "p"}])
    _fail(_C, rs, s.client, selector=sel_id, **kw)
    s.models[10]["roles"] = None
    with patch(
        "gpustack_ctl.models.model_management.wait_for_instances_stopped",
        side_effect=KeyboardInterrupt,
    ):
        assert (
            _fail(_C, rs, s.client, selector=sel_id, **kw).details["stage"]
            == "wait_for_stop"
        )
    sn = _svc(restart=True)
    assert (
        rs(sn.client, selector=sel, **kw, dry_run=True)[0]["restart"]["mode"]
        == "native"
    )
    rp = ("POST", "/v2/models/10/restart")
    nr = dict(restarted=False, spec_digest="d1", deleted_instances=[])
    sn.status_overrides[rp] = httpx.Response(200, json=nr)
    assert not rs(sn.client, selector=sel, **kw)[0]["restart"]["generation_verified"]

    def _do_restart(_req: httpx.Request) -> httpx.Response:
        sn.instances = {
            21: _f.make_instance(id=21, name="demo-inst-21", state="running")
        }
        pl = dict(
            restarted=True,
            spec_digest="d2",
            deleted_instances=["demo-inst-20"],
            completed=True,
        )
        return httpx.Response(200, json=pl)

    sn.status_overrides[rp] = _do_restart
    done = rs(sn.client, selector=sel, **kw)[0]
    assert done["restart"]["generation_verified"] and done["restart"][
        "new_instance_ids"
    ] == [21]
    sn.status_overrides[rp] = httpx.Response(
        200, json=dict(restarted=True, spec_digest="", deleted_instances=[])
    )
    assert _fail(_C, rs, sn.client, selector=sel, **kw).details["stage"] == "response"
    sd = _svc()
    dry = mm.delete_model(sd.client, selector=sel_id, dry_run=True)[0]
    assert not dry["deleted"] and dry["route_cleanup"]["targets_before_count"] == 1
    sd2 = _svc()
    sd2.route_targets.clear()
    res = mm.delete_model(sd2.client, selector=sel_id)[0]
    assert res["deleted"] and res["route_cleanup"]["status"] == "observed_empty"
    sd3 = _svc()

    def _pend(_req: httpx.Request) -> httpx.Response:
        sd3.models[10]["deleted_at"] = "2026-09-20T00:01:00Z"
        return httpx.Response(202, json={"deleted_at": "2026-09-20T00:01:00Z"})

    sd3.status_overrides[("DELETE", "/v2/models/10")] = _pend
    pend, warns = mm.delete_model(sd3.client, selector=sel_id)
    assert (
        pend["cleanup_pending"] and warns[0]["code"] == "model_deletion_cleanup_pending"
    )
    sd4 = _svc()

    def _fail_after_del(_req: httpx.Request) -> httpx.Response:
        if len([c for c in sd4.calls if c.url.path == "/v2/model-route-targets"]) >= 2:
            raise RuntimeError("boom")
        return httpx.Response(200, json={"items": list(sd4.route_targets.values())})

    sd4.status_overrides[("GET", "/v2/model-route-targets")] = _fail_after_del
    assert (
        _fail(_C, mm.delete_model, sd4.client, selector=sel_id).data["phase"]
        == "cleanup_observation"
    )


def test_file_usage_disk_summary_and_interactive() -> None:
    s = _svc()
    _fail(_V, mm.get_model_file, s.client, file_id=0)
    assert mm.get_model_file(s.client, file_id=1)["resource"]["id"] == 1
    f1 = dict(
        id=1, source="local_path", path="/models/demo", size=100, worker_name="worker-a"
    )
    files = [
        f1,
        dict(id=2, path="/cache/model_scope/Qwen/Q1", size=200),
        dict(id=3, path="/cache/huggingface/meta/L1", size=300),
        dict(id=4, path="/unknown/../p", size=50),
    ]
    m1 = _f.make_model(
        id=10, source="local_path", local_path="/models/demo", replicas=1
    )
    m1["worker_selector"] = {"worker-name": "worker-a"}
    m2 = _f.make_model(
        id=11, source="huggingface", huggingface_repo_id="meta/L1", replicas=0
    )
    du = mm.summarise_disk_use(mm.summarise_file_usage(files, [m1, m2]))
    assert du["total_bytes"] == 650 and du["unreferenced_bytes"] == 200
    assert du["inactive_reference_bytes"] == 300
    s.instances[21] = _f.make_instance(id=21, model_id=10, name="demo-21")
    s.routes[8] = _f.make_route(id=8, name="demo-2")
    s.route_targets[9] = _f.make_route_target(
        id=9, route_id=8, route_name="demo-2", model_id=10
    )
    ikw = dict(
        management_base_url=s.base_url,
        environment={"url": s.base_url},
        command_prefix=("gpustackctl",),
    )
    ob = mm.observe_interactively
    for picks, task in (
        ("1\n1\n", "status"),
        ("1\n2\n1\n", "logs"),
        ("1\n3\n1\n", "access"),
    ):
        assert (
            ob(s.client, stdin=io.StringIO(picks), stderr=io.StringIO(), **ikw)[0][
                "task"
            ]
            == task
        )
    _fail(_C, ob, s.client, stdin=io.StringIO("x\nq\n"), stderr=io.StringIO(), **ikw)


def _cli(
    s: Any, line: str, *, stdin_text: str = "", out: bool = True
) -> tuple[int, dict]:
    args = [*line.split(), *(["--output", "json"] if out else [])]
    c, _, _, p = _f.invoke_cli(args, service=s, stdin_text=stdin_text)
    return c, p


def test_models_obs_and_mgmt_cli_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _svc(restart=True)
    cases = (
        ("models list", "count", 1),
        ("models status --route demo", "lifecycle_state", "ready"),
        ("models scale --id 10 --replicas 2 --dry-run", "dry_run", True),
        ("models restart --route demo --dry-run", "dry_run", True),
        ("models delete --id 10 --dry-run", "deleted", False),
        ("models files --ready-only", "count", 1),
        ("models files --sort-by source", "count", 1),
        ("models", "count", 1),
    )
    for cmd, k, exp in cases:
        c, p = _cli(s, cmd)
        assert c == 0 and p["data"][k] == exp
    assert (
        _cli(s, "models stop --id 10 --yes")[1]["data"]["model_after"]["replicas"] == 0
    )
    assert _cli(s, "models file-get --id 1")[1]["data"]["resource"]["id"] == 1
    assert (
        _cli(s, "models file-reset --id 1 --dry-run")[1]["warnings"][0]["code"]
        == "model_file_already_ready"
    )
    s.models[10].update(replicas=1, ready_replicas=1)
    assert _cli(s, "models wait --id 10 --wait-timeout 5")[0] == 0

    def _cli_restart(_r: httpx.Request) -> httpx.Response:
        s.instances = {
            21: _f.make_instance(id=21, name="demo-inst-21", state="running")
        }
        pl = dict(restarted=True, spec_digest="d2", completed=True)
        return httpx.Response(200, json=pl | {"deleted_instances": ["demo-inst-20"]})

    s.status_overrides[("POST", "/v2/models/10/restart")] = _cli_restart
    assert _cli(s, "models restart --id 10 --wait-timeout 5 --yes")[0] == 0
    s.model_files[1]["state"] = "error"

    def _reset_cli(_r: httpx.Request) -> httpx.Response:
        s.model_files[1]["state"] = "downloading"
        return httpx.Response(200, json={})

    s.status_overrides[("POST", "/v2/model-files/1/reset")] = _reset_cli
    assert _cli(s, "models file-reset --id 1 --yes")[0] == 0
    s.route_targets.clear()
    assert _cli(s, "models delete --id 10 --yes")[0] == 0
    for bad in (
        "models snapshot create",
        "models wait --id 10 --wait-timeout -1",
        "models logs --id 10 --follow --previous",
        "models logs --id 10 --follow --offset 0 --limit 5",
        "models logs --id 10 --follow --grep x",
        "models logs --id 10 --follow --tail -1",
        "models catalog --cluster-id 1",
        "models files --limit 0",
    ):
        assert _cli(s, bad)[0] != 0
    s2 = _svc(restart=True)
    s2.models[10]["ready_replicas"] = 0

    def _ki_logs(_r: httpx.Request) -> httpx.Response:
        raise KeyboardInterrupt()

    s2.status_overrides[("GET", "/v2/model-instances/20/logs")] = _ki_logs
    assert _cli(s2, "models logs --id 10 --follow --tail 5", out=False)[0] != 0
    assert (
        _cli(s2, "models wait --id 10 --wait-timeout 0.01 --wait-interval 0.01")[0] != 0
    )
    s2.instances[20]["state"] = "running"
    s2.models[10]["ready_replicas"] = 0
    u_cmd = "models update --id 10 --replicas 2 --yes --wait --wait-timeout 0.01 --wait-interval 0.01"
    assert _cli(s2, u_cmd)[0] != 0
    ev_m = json.dumps({"type": 1, "data": _f.make_model(id=10, ready_replicas=1)})
    s2.stream_events = [f"data: {ev_m}", ""]
    with redirect_stdout(io.StringIO()):
        assert _cli(s2, "models list --watch --max-events 1", out=False)[0] == 0
    monkeypatch.setattr("sys.stdin", _tty(tty=True))
    assert _cli(_svc(), "models", stdin_text="1\n1\n")[0] == 0
    with redirect_stdout(io.StringIO()):
        assert (
            _cli(
                s,
                "models files --watch --max-events 1 --ready-only --limit 1",
                out=False,
            )[0]
            == 0
        )
