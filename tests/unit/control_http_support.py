"""In-process CLI entry with a real adapter and isolated HTTP transport."""

import json
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings


def invoke(arguments, handler):
    stdout, stderr = StringIO(), StringIO()
    with httpx.Client(
        base_url="http://test-server", transport=httpx.MockTransport(handler)
    ) as http:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: http)
        )
        with (
            patch(
                "gpustack_ctl.core.context.load_settings",
                return_value=Settings("http://test-server", "test-key"),
            ),
            patch("gpustack_ctl.core.context.build_client", return_value=client),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main([*arguments, "--output", "json"])
    return code, json.loads(stdout.getvalue())
