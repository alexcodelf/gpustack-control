"""Public documentation uses placeholders for private test-server endpoints."""

import ipaddress
import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[2]
PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(network)
    for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
)


def _private_server_urls(text: str) -> list[str]:
    endpoints = []
    for match in re.finditer(
        r"""https?://[^\s`<>"'()\u2018-\u201f\u3001\u3002\uff08\uff09\uff0c\uff1a\uff1b\uff01\uff1f]+""",
        text,
    ):
        url = match.group().rstrip(".,;:!?")
        hostname = urlsplit(url).hostname
        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            continue
        if any(address in network for network in PRIVATE_NETWORKS):
            endpoints.append(url)
    return endpoints


def test_public_documentation_redacts_private_server_endpoints():
    documents = [
        ROOT / "README.md",
        ROOT / "README.zh-CN.md",
        ROOT / "CHANGELOG.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "SECURITY.md",
        *sorted((ROOT / ".github" / "ISSUE_TEMPLATE").glob("*.yml")),
        *sorted((ROOT / "docs").rglob("*.md")),
        *sorted((ROOT / "skills").rglob("*.md")),
    ]
    exposed = [
        str(path.relative_to(ROOT))
        for path in documents
        if _private_server_urls(path.read_text())
    ]
    assert not exposed, f"Replace private server URLs with <GPUSTACK_URL>: {exposed}"


@pytest.mark.parametrize(
    "url",
    [
        "http://10.0.0.1/openapi.json",
        "https://172.16.0.1:8443/v2",
        "http://192.168.1.1/",
        "https://[fd00::1]:8443/v2",
    ],
)
def test_private_endpoint_check_handles_paths_ports_and_ipv6(url, subtests):
    parsed = urlsplit(url)
    for endpoint in (url, f"{parsed.scheme}://{parsed.netloc}"):
        for template in (
            "{}",
            "`{}`",
            "[server]({})",
            '"{}"',
            "'{}'",
            "({})",
            "<{}>",
            "{}.",
            "{},",
            "{};",
            "{}:",
            "{}!",
            "{}?",
            "服务器\uff1a{}\u3002",
            "服务器\uff1a{}\uff0c继续",
            "\u201c{}\u201d",
            "\u2018{}\u2019",
            "\uff08{}\uff09",
        ):
            with subtests.test(endpoint=endpoint, template=template):
                assert _private_server_urls(template.format(endpoint)) == [endpoint]


@pytest.mark.parametrize(
    "example",
    [
        "<GPUSTACK_URL>/openapi.json",
        "http://gpustack.example.invalid/",
        "https://docs.gpustack.ai/",
        "http://127.0.0.1:8080/",
        "http://localhost:8080/",
        "http://192.0.2.1/",
        "https://[2001:db8::1]/",
    ],
)
def test_private_endpoint_check_allows_placeholders_and_local_examples(example):
    assert _private_server_urls(example) == []
