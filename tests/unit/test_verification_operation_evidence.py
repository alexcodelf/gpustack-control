"""A failed verification still reports the operations that already happened."""

import httpx
import pytest

from tests.unit.test_change_effect_verification import (
    ActiveService,
    noop_restore,
    verify,
)

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("command", ["restore-verify", "runtime verify"])
@pytest.mark.parametrize("failure", ["generation", "logs", "interrupt", "before_smoke"])
def test_verification_keeps_completed_stages(tmp_path, command, failure):
    service = ActiveService()
    try:
        plan, receipt = noop_restore(service, tmp_path)
        if failure == "generation":
            service.smoke_hook = lambda: service.instances[0].update(restart_count=1)
        elif failure == "logs":
            service.smoke_hook = lambda: setattr(service, "log_available", False)
        elif failure == "interrupt":
            original = service.client.http_client.get_httpx_client

            def interrupted():
                raise KeyboardInterrupt

            service.smoke_hook = lambda: setattr(
                service.client.http_client, "get_httpx_client", interrupted
            )
        else:
            service.log_available = False
        service.calls.clear()
        code, result, _ = verify(service, plan, receipt, command)
        assert code == 6, result
        report = result["data"]
        sent = 0 if failure == "before_smoke" else 1
        assert sum(r.method == "POST" for r in service.calls) == sent
        assert report["inference_request_count"] == sent
        assert report["remote_consumption_unknown"] is False
        assert report["remote_write"] is False
        assert not report.get("restore_success", report.get("runtime_success"))
        assert report["plan_id"]
        assert report["configuration"]["status"] == "matched"
        if sent:
            assert report["smoke"]["smoke_success"] is True
            assert report["runtime_configuration"]["status"] == "matched"
        else:
            assert "smoke" not in report
        if failure == "interrupt":
            service.client.http_client.get_httpx_client = original
    finally:
        service.http.close()


@pytest.mark.parametrize("response", ["lost", "denied"])
def test_failed_smoke_distinguishes_unknown_consumption(tmp_path, response):
    class FailedSmoke(ActiveService):
        def handler(self, request):
            if request.url.path == "/v1/chat/completions":
                self.calls.append(request)
                if response == "lost":
                    raise httpx.ReadTimeout("response lost")
                return httpx.Response(401)
            return super().handler(request)

    service = FailedSmoke()
    try:
        plan, receipt = noop_restore(service, tmp_path)
        service.calls.clear()
        code, result, _ = verify(service, plan, receipt)
        assert code != 0
        assert sum(r.method == "POST" for r in service.calls) == 1
        report = result["data"]
        assert report["inference_request_count"] == 1
        assert report["remote_consumption_unknown"] is (response == "lost")
        assert report["smoke"]["smoke_success"] is False
        assert report["verification_phase"] == "smoke"
    finally:
        service.http.close()
