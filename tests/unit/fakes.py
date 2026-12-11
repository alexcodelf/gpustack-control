"""Shared in-memory GPUStack v2.3.1 test doubles and fixture builders."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from io import StringIO
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx

from gpustack_ctl.cli import main as cli_main
from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.context import CLIContext

NOW, EXPIRES = "2026-09-20T00:00:00+00:00", "2026-09-20T00:15:00+00:00"
RUNTIME_PARAMS = ["--max-model-len=131072", "--kv-cache-dtype=fp8"]
_CS = (
    "clusters:clusters workers:workers inference-backends:backends models:models "
    "model-instances:instances model-routes:routes model-route-targets:route_targets "
    "model-files:model_files api-keys:api_keys model-providers:providers "
    "benchmarks:benchmarks cache-services:cache_services gpu-devices:gpu_devices "
    "cache-providers:cache_providers cache-service-instances:cache_service_instances "
    "pd-modes:pd_modes draft-models:draft_models model-sets:model_sets"
)
_COL_ATTRS = dict(p.split(":") for p in _CS.split())
_TS = {"created_at": NOW, "updated_at": NOW}
_FIX = json.loads(
    r"""{
"meta":{"gpustack_control_deployment_name":"demo","gpustack_control_route_name":"demo","gpustack_control_plan_hash":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","gpustack_control_plan_id":"plan-aaaaaaaaaaaa","max_model_len":131072},
"cluster":{"id":1,"name":"prod","state":"ready","provider":"Docker","workers":1,"ready_workers":1,"gpus":2,"models":1,"owner_principal_id":"1"},
"gpu_device":{"id":"11-0","name":"NVIDIA L40S","index":0,"cluster_id":1,"worker_id":11,"worker_name":"worker-a","vendor":"NVIDIA","type":"cuda","temperature":42,"memory":{"total":51539607552,"used":8589934592,"allocated":8589934592,"is_unified_memory":false,"utilization_rate":16.7},"core":{"utilization_rate":12.5}},
"worker":{"id":11,"name":"worker-a","hostname":"worker-a","ip":"192.0.2.11","ifname":"eth0","port":10150,"labels":{"env":"prod"},"state":"ready","provider":"Docker","cluster_id":1,"cluster_name":"prod","owner_principal_id":"1","maintenance":{"enabled":false,"message":null},"status":{"cpu":{"utilization_rate":5.0}}},
"backend":{"id":1,"backend_name":"vllm","enabled":true,"is_built_in":true,"default_version":"0.11.0","version_configs":{"0.11.0":{}}},
"provider":{"id":1,"name":"openai-compat","config":{"type":"openai"},"api_tokens":[{"hash":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}]},
"api_key":{"id":401,"name":"ci-key","description":"Test key","scope":["management"],"allowed_model_names":[],"owner_principal_id":"1"},
"model":{"id":10,"name":"demo","source":"local_path","local_path":"/models/demo","replicas":1,"ready_replicas":1,"backend":"vllm","backend_version":"0.11.0","cluster_id":1,"placement_strategy":"spread","access_policy":"public","categories":["llm"],"env":{},"description":null,"revision_history_limit":10,"native_anthropic_api":false,"restart_on_error":true,"owner_principal_id":"1"},
"instance":{"id":20,"model_id":10,"name":"demo-inst-20","model_name":"demo","worker_id":11,"worker_name":"worker-a","cluster_id":1,"pid":2020,"state":"running","restart_count":0,"last_restart_time":null,"distributed_servers":null},
"route":{"id":7,"name":"demo","effective_name":"demo","targets":1,"ready_targets":1,"categories":["llm"],"models":[10],"owner_id":1,"owner_principal_id":"1","access_policy":"public"},
"route_target":{"id":8,"name":"demo","route_id":7,"route_name":"demo","model_id":10,"weight":100,"state":"active","provider_id":null,"fallback_status_codes":null,"overridden_model_name":null},
"plan":{"plan_version":1,"plan_kind":"deployment","status":"ready","requested":{"source":"local_path","model":"/models/demo","input":"native"},"environment":{"server_url":"https://gpu.example","organization_id":null},"cluster":{"id":1,"name":"prod","owner_principal_id":"1"},"evaluation":{"compatible":true,"compatibility_messages":[],"scheduling_messages":[],"default_spec":null},"reviewed_spec":{"name":"demo","source":"local_path","local_path":"/models/demo","backend":"vllm","replicas":1},"default_changes":[],"blockers":[],"backend_dependency":{"backend":"vllm","status":"supported"}},
"snapshot":{"snapshot_version":3,"snapshot_id":"snapshot-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","identity":{"server_url":"https://gpu.example","model_id":10,"route_id":7,"cluster_id":1,"model_name":"demo","route_name":"demo","effective_route_name":"demo"},"missing_configuration_fields":[],"empty_external_configuration_fields":["run_command"],"missing_field_reasons":{},"restoration_complete":true,"benchmark_result":null,"not_applicable_configuration_fields":[]},
"rollout_spec":{"identity":{"model_id":10,"route_id":7,"cluster_id":1,"server_url":"https://gpu.example"},"changed_fields":["backend_parameters"],"replicas":1,"strategy":"serial","max_unavailable":1,"downtime_possible":true,"downtime_ack_required":false,"purpose":"update","recovery":null},
"svc":{"users_me":{"id":1,"username":"admin","is_admin":true},"organizations":[{"id":1,"name":"default","is_personal":true,"role":"owner"}],"eval_result":{"compatible":true,"compatibility_messages":[],"scheduling_messages":[],"default_spec":null},"model_file":{"id":1,"source":"local_path","local_path":"/models/demo","state":"ready","worker_id":11,"cluster_id":1,"size":1024},"model_set":{"id":1,"name":"qwen-set"},"model_set_spec":{"source":"local_path","local_path":"/models/demo","backend":"vllm"},"log_opts":{"main_worker_id":11,"workers":[{"worker_id":11,"worker_name":"worker-a"}]},"bp":{"concurrency":1,"requests":10}},
"sse_ok":"data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}\n\ndata: [DONE]\n\n",
"chat_ok":{"choices":[{"message":{"content":"OK"},"finish_reason":"stop"}],"usage":{"completion_tokens":1}}
}"""
)
RUNTIME_META = deepcopy(_FIX["meta"])


def _digest(v: Any) -> str:
    s = json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _mk(k: str, ex: dict[str, Any] | None = None, **over: Any) -> dict[str, Any]:
    return deepcopy(_FIX[k]) | _TS | (ex or {}) | over


def _builder(kind: str):
    def _fn(**over: Any) -> dict[str, Any]:
        return _mk(kind, **over)

    return _fn


make_cluster = _builder("cluster")
make_gpu_device = _builder("gpu_device")
make_backend = _builder("backend")
make_provider = _builder("provider")
_UNSET: Any = object()


def make_instance(*, backend: Any = _UNSET, **over: Any) -> dict[str, Any]:
    inst = _mk("instance", **over)
    if backend is not _UNSET:
        inst["backend"] = backend
    return inst


make_route = _builder("route")
make_route_target = _builder("route_target")


def make_worker(**over: Any) -> dict[str, Any]:
    w = _mk("worker", **over)
    w["status"].setdefault("gpu_devices", [make_gpu_device()])
    return w


def make_api_key(**over: Any) -> dict[str, Any]:
    return _mk("api_key", {"expires_at": EXPIRES}, **over)


def make_model(**over: Any) -> dict[str, Any]:
    from gpustack_ctl.models.configuration_identity import MODEL_UPDATE_SCHEMA

    n = {k: None for k, sp in MODEL_UPDATE_SCHEMA.items() if sp.nullable}
    ex = n | {
        "backend_parameters": list(RUNTIME_PARAMS),
        "meta": deepcopy(RUNTIME_META),
    }
    return _mk("model", ex, **over)


def make_openapi_spec(
    *,
    version: str = "2.3.1",
    model_fields=None,
    paths=None,
    extended_docs: bool = False,
) -> dict[str, Any]:
    """Build an OpenAPI 3.1 schema matching GPUStack v2.3.1."""
    from gpustack_ctl.models.configuration_identity import MODEL_UPDATE_SCHEMA

    props = {f: {} for f in sorted(model_fields or set(MODEL_UPDATE_SCHEMA))}
    ps = {f"/v2/{c}": {"get": {}, "post": {}} for c in _COL_ATTRS}
    for rp in ("/v2/models/{id}", "/v2/model-routes/{id}"):
        ps[rp] = {"get": {}, "put": {}, "delete": {}}
    ps["/v2/model-evaluations"] = {"post": {}}
    ps["/v2/benchmark-profiles/default-config"] = {"get": {}}
    if extended_docs:
        ps["/v2/users/me/organizations"] = {"get": {}}
        ps["/v2/clusters/{id}/access"] = {"get": {}}
    sch = {"type": "object", "properties": props}
    comps = {
        "schemas": {
            n: deepcopy(sch) for n in ("ModelCreate", "ModelUpdate", "ModelPublic")
        }
    }
    return {
        "openapi": "3.1.0",
        "info": {"title": "GPUStack", "version": version},
        "paths": ps if paths is None else paths,
        "components": comps,
    }


def make_plan(**over: Any) -> dict[str, Any]:
    """Return a valid plan_version=1 deployment plan."""
    d = deepcopy(_FIX["plan"]) | {"created_at": NOW, "expires_at": EXPIRES} | over
    d["reviewed_spec"].setdefault("backend_parameters", list(RUNTIME_PARAMS))
    ph = _digest({k: v for k, v in d.items() if k not in {"plan_hash", "plan_id"}})
    return d | {"plan_hash": ph, "plan_id": f"plan-{ph[:12]}"}


def make_snapshot(**over: Any) -> dict[str, Any]:
    """Return a valid snapshot_version=3 configuration snapshot."""
    from gpustack_ctl.models.configuration_identity import configuration_revision

    m = make_model(**over.pop("model_overrides", {}))
    rev = configuration_revision(m, require_complete=True)
    cfg = over.pop("configuration", rev["configuration"])
    ex = dict(created_at=NOW, configuration=cfg, configuration_hash=_digest(cfg))
    ex |= dict(
        configuration_revision=rev,
        preserved_configuration_fields=list(rev["missing_fields"]),
    )
    d = deepcopy(_FIX["snapshot"]) | ex | over
    return d | {
        "snapshot_hash": _digest({k: v for k, v in d.items() if k != "snapshot_hash"})
    }


def make_rollout(**over: Any) -> dict[str, Any]:
    """Return a valid version=2 rollout journal."""
    from gpustack_ctl.models.configuration_identity import configuration_revision

    rev, sph = configuration_revision(make_model(), require_complete=True), "a" * 64
    ex = dict(
        configuration_revision=rev,
        source_plan_hash=sph,
        source_plan_id=f"plan-{sph[:12]}",
    )
    ex |= dict(
        old_instances=[make_instance()],
        affected_targets=[make_route_target()],
        created_at=NOW,
    )
    spec = (
        deepcopy(_FIX["rollout_spec"])
        | ex
        | {"expires_at": EXPIRES}
        | over.pop("spec", {})
    )
    dels = {str(i["id"]): "pending" for i in spec["old_instances"]}
    rec = dict(version=2, spec=spec, spec_hash=_digest(spec), phase="planned")
    rec |= dict(deletions=dels, replacements=[], last_error=None) | over
    return rec | {
        "record_hash": _digest({k: v for k, v in rec.items() if k != "record_hash"})
    }


def make_settings(
    url: str = "https://gpu.example",
    api_key: str = "mgmt-secret-key",
    org_id: str | None = None,
    profile: str | None = "default",
    **over: Any,
) -> Settings:
    """Return a Settings instance for tests."""
    srcs = over.pop("sources", {"url": "test", "api_key": "test"})
    return Settings(url, api_key, org_id, profile, srcs, **over)


def make_context(
    settings: Settings | None = None,
    *,
    output: str = "json",
    command: str = "test",
    client: Any = None,
    **over: Any,
) -> CLIContext:
    """Build a CLIContext wired to an optional fake client."""
    st, dbg = settings or make_settings(), bool(over.pop("debug", False))
    b = (lambda _s: client) if client else (lambda _s: FakeGPUStackService().client)
    pr = bool(over.pop("pretty", output == "pretty"))
    return CLIContext(st, output, pr, dbg, command, over.pop("version", "0.1.0"), b)


class FakeGPUStackService:
    """In-memory GPUStack v2.3.1 HTTP + adapter test double."""

    def __init__(
        self, base_url: str = "https://gpu.example", api_key: str = "mgmt-secret-key"
    ) -> None:
        self.base_url, self.api_key = base_url.rstrip("/"), api_key
        self.calls, self.status_overrides = [], {}
        for attr in _COL_ATTRS.values():
            setattr(self, attr, {})
        mks = [
            ("models", make_model),
            ("instances", make_instance),
            ("routes", make_route),
            ("route_targets", make_route_target),
            ("workers", make_worker),
            ("clusters", make_cluster),
            ("gpu_devices", make_gpu_device),
            ("api_keys", make_api_key),
            ("providers", make_provider),
            ("backends", make_backend),
        ]
        for attr, fn in mks:
            it = fn()
            setattr(self, attr, {it["id"]: it})
        sv = deepcopy(_FIX["svc"])
        self.model_files, self.model_sets = {1: sv["model_file"]}, {1: sv["model_set"]}
        self.model_set_specs = {1: [sv["model_set_spec"]]}
        self.users_me, self.organizations = sv["users_me"], sv["organizations"]
        self.eval_result = sv["eval_result"]
        self.cluster_access = {1: [{"id": 1, "username": "admin"}]}
        self.route_access = {7: {"access_policy": "public", "principals": []}}
        self.openapi_spec, self.stream_events = make_openapi_spec(), []
        self.logs_by_instance = {20: "INFO startup max_model_len=131072\n"}
        hdrs, tr = (
            {"Authorization": f"Bearer {api_key}"},
            httpx.MockTransport(self.handler),
        )
        self.http = httpx.Client(
            base_url=f"{self.base_url}/v2", headers=hdrs, transport=tr
        )
        self.close_calls = 0
        wh = lambda _h: SimpleNamespace(get_async_httpx_client=self.make_async_client)  # noqa: E731
        hc = SimpleNamespace(get_httpx_client=lambda: self.http, with_headers=wh)
        ic = self.make_async_client
        self.client = SimpleNamespace(
            base_url=self.base_url,
            headers=hdrs,
            http_client=hc,
            inference_client_factory=ic,
            close=self._close_client,
        )
        self.adapter = GPUStackAdapter(self.client)

    def _close_client(self) -> None:
        self.close_calls += 1

    def make_async_client(self) -> httpx.AsyncClient:
        tr = httpx.MockTransport(self.handler)
        return httpx.AsyncClient(base_url=self.base_url, transport=tr)

    def _serialize_instance(self, inst: dict[str, Any]) -> dict[str, Any]:
        if "backend" in inst:
            return inst
        bk = self.models.get(inst.get("model_id"), {}).get("backend", "vllm")
        return {**inst, "backend": bk}

    def _page(self, items: list[Any], req: httpx.Request) -> httpx.Response:
        qp = req.url.params
        pg, pp = int(qp.get("page", 1)), int(qp.get("perPage", 200))
        tp = max(1, (len(items) + pp - 1) // pp) if items else 0
        pag = {"page": pg, "perPage": pp, "totalPage": tp, "total": len(items)}
        sl = items[(pg - 1) * pp : pg * pp]
        return httpx.Response(200, json={"items": sl, "pagination": pag})

    def handler(self, req: httpx.Request) -> httpx.Response:
        self.calls.append(req)
        m, p, R = req.method, req.url.path, httpx.Response
        if (ov := self.status_overrides.get((m, p))) is not None:
            if isinstance(ov, Exception):
                raise ov
            return (
                ov(req)
                if callable(ov)
                else (ov if isinstance(ov, R) else R(int(ov), json={}))
            )
        st = {
            "/openapi.json": deepcopy(self.openapi_spec),
            "/healthz": {"status": "ok"},
            "/readyz": {"status": "ok"},
            "/version": {"version": "2.3.1", "git_commit": "abc1234"},
            "/v2/users/me": self.users_me,
            "/v2/users/me/organizations": self.organizations,
            "/v2/inference-backends/list": {"items": list(self.backends.values())},
            "/v2/benchmark-profiles/default-config": _FIX["svc"]["bp"],
        }
        if m == "GET" and p in st:
            return R(200, json=st[p])
        if m == "POST" and p == "/v2/model-evaluations":
            return R(200, json={"results": [deepcopy(self.eval_result)]})
        if m == "POST" and p.startswith("/v1/"):
            stm = json.loads(req.content or b"{}").get("stream")
            return R(200, text=_FIX["sse_ok"]) if stm else R(200, json=_FIX["chat_ok"])
        ps = [s for s in p.strip("/").split("/") if s]
        if (
            m == "GET"
            and len(ps) == 3
            and ps[:2] in (["v2", "my-models"], ["v2", "organizations"])
        ):
            k: Any = int(ps[2]) if ps[2].isdigit() else ps[2]
            if ps[1] == "my-models" and k in self.routes:
                rt = self.routes[k]
                nm, ow = (
                    rt.get("effective_name") or rt["name"],
                    rt.get("owner_principal_id"),
                )
                return R(200, json={"id": k, "name": nm, "owner_principal_id": ow})
            if ps[1] == "organizations":
                org = next((o for o in self.organizations if o.get("id") == k), None)
                if org is not None:
                    return R(200, json=org)
        if not (len(ps) >= 2 and ps[0] == "v2" and ps[1] in _COL_ATTRS):
            return R(404, json={})
        col = getattr(self, _COL_ATTRS[ps[1]])
        if len(ps) == 2 and m == "GET":
            if req.url.params.get("watch") == "true" and self.stream_events:
                tx = "\n".join(self.stream_events) + "\n"
                return R(200, headers={"content-type": "text/event-stream"}, text=tx)
            items = list(col.values())
            if ps[1] == "model-instances":
                items = [self._serialize_instance(i) for i in items]
            return self._page(items, req)
        if len(ps) == 2 and m == "POST":
            pl = json.loads(req.content or b"{}")
            nid = max([i for i in col if isinstance(i, int)] or [100]) + 1
            col[nid] = it = {"id": nid, **_TS, **pl}
            if ps[1] == "models":
                it.setdefault("ready_replicas", it.get("replicas", 1))
            if ps[1] == "api-keys" and pl.get("expires_in"):
                dt = datetime.now(UTC) + timedelta(seconds=int(pl["expires_in"]))
                it["expires_at"] = dt.isoformat()
            out_p = it | {"value": "gsk-created-secret"} if ps[1] == "api-keys" else it
            return R(200, json=out_p)
        key: Any = int(ps[2]) if ps[2].isdigit() else ps[2]
        if len(ps) == 3:
            if m == "GET" and key in col:
                item = (
                    self._serialize_instance(col[key])
                    if ps[1] == "model-instances"
                    else col[key]
                )
                return R(200, json=item)
            if m == "PUT" and key in col:
                res = self._apply_put(ps[1], col, key, json.loads(req.content or b"{}"))
                return R(200, json=res)
            if m == "DELETE" and col.pop(key, None) is not None:
                return R(204)
        if (
            len(ps) == 4
            and m == "POST"
            and (ps[1], ps[3]) == ("model-route-targets", "set-fallback")
            and key in col
        ):
            codes = json.loads(req.content or b"{}").get("fallback_status_codes")
            rid = col[key].get("route_id")
            for t in col.values():
                if t["id"] == key:
                    t["fallback_status_codes"] = codes
                elif t.get("route_id") == rid and codes is not None:
                    t["fallback_status_codes"] = None
            return R(200, json={})
        if (
            len(ps) == 4
            and m in ("POST", "PUT")
            and (ps[1], ps[3]) == ("model-routes", "access")
        ):
            self.route_access[key] = pl = json.loads(req.content or b"{}")
            return R(200, json=pl)
        if len(ps) == 4 and m == "GET":
            pair = (ps[1], ps[3])
            if pair == ("models", "instances"):
                rows = [
                    self._serialize_instance(i)
                    for i in self.instances.values()
                    if i.get("model_id") == key
                ]
                return self._page(rows, req)
            if pair == ("model-sets", "specs"):
                return self._page(self.model_set_specs.get(key, []), req)
            if pair == ("model-instances", "logs"):
                txt = self.logs_by_instance.get(key, "")
                return R(200, headers={"content-type": "text/plain"}, text=txt)
            dflt_acc = {"access_policy": "public", "principals": []}
            topo = {
                "cluster": self.clusters.get(key, {}),
                "workers": list(self.workers.values()),
            }
            jmap = {
                ("clusters", "access"): self.cluster_access.get(key, []),
                ("clusters", "topology"): topo,
                ("model-routes", "access"): self.route_access.get(key, dflt_acc),
                ("model-instances", "log-options"): _FIX["svc"]["log_opts"],
            }
            if pair in jmap:
                return R(200, json=jmap[pair])
        if (
            len(ps) == 5
            and ps[1] == "model-instances"
            and ps[3:] == ["logs", "download"]
        ):
            raw_l = self.logs_by_instance.get(key, "").encode()
            return R(200, headers={"content-type": "text/plain"}, content=raw_l)
        return R(404, json={})

    def _apply_put(
        self, col_name: str, col: dict[Any, Any], key: Any, pl: dict[str, Any]
    ) -> Any:
        if col_name == "model-route-targets":
            pl.pop("fallback_status_codes", None)
        col[key].update(pl)
        if col_name == "model-routes" and ("plugins" in pl or "targets" in pl):
            old_ts = [
                t for t in self.route_targets.values() if t.get("route_id") == key
            ]
            ts = pl.get("targets") if "targets" in pl else old_ts
            if "targets" in pl:
                for ko in [
                    k for k, t in self.route_targets.items() if t.get("route_id") == key
                ]:
                    self.route_targets.pop(ko)
                for idx, t in enumerate(ts, 1):
                    ids = [i for i in self.route_targets if isinstance(i, int)] or [100]
                    tid = t.get("id") or (max(ids) + idx)
                    self.route_targets[tid] = {"id": tid, "route_id": key, **t}
            cur_p = dict(col[key].get("plugins") or {})
            for pn, pv in (pl.get("plugins") or {}).items():
                cur_p.pop(pn, None) if pv is None else cur_p.__setitem__(pn, pv)
            ws = [
                t.get("weight", 0) or 0
                for t in ts
                if not t.get("fallback_status_codes")
            ]
            lm = ("weighted" if all(w > 0 for w in ws) else "scoring") if ws else None
            col[key]["lb_mode"] = lm
            lb_c = {"config": cur_p["lb"]} if "lb" in cur_p else {}
            cur_p["lb"] = {"mode": lm, **lb_c} if lm else None
            col[key]["plugins"] = {
                k: v for k, v in cur_p.items() if v is not None
            } or None
        return col[key]


def invoke_cli(
    argv: list[str],
    *,
    service: FakeGPUStackService | None = None,
    settings: Settings | None = None,
    stdin_text: str = "",
) -> tuple[int, str, str, dict[str, Any] | None]:
    """Run gpustackctl CLI in-process against FakeGPUStackService."""
    svc, out, err = service or FakeGPUStackService(), StringIO(), StringIO()
    st = settings or make_settings(url=svc.base_url, api_key=svc.api_key)
    with ExitStack() as stk:
        for tg, v in (("load_settings", st), ("build_client", svc.client)):
            stk.enter_context(patch(f"gpustack_ctl.core.context.{tg}", return_value=v))
        for tg, v in (
            ("stdin", StringIO(stdin_text)),
            ("stdout", out),
            ("stderr", err),
        ):
            stk.enter_context(patch(f"sys.{tg}", v))
        try:
            code = int(cli_main(argv))
        except SystemExit as exc:
            code = 0 if exc.code is None else int(exc.code)
    raw = out.getvalue()
    try:
        dec = json.loads(raw)
        parsed = dec if isinstance(dec, dict) else None
    except ValueError:
        parsed = None
    return code, raw, err.getvalue(), parsed
