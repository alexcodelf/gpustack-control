"""Real TLS handshakes through the runtime HTTP client and public CLI entrypoint."""

from __future__ import annotations

import ipaddress
import ssl
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from tests.unit.cli_runtime_support import http_cli

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def certificates(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tls-certificates")
    now = datetime.now(UTC)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "CLI test CA")])
    ca = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=2))
        .not_valid_after(now + timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(key, hashes.SHA256())
    )
    ca_path = directory / "ca.pem"
    ca_path.write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    pairs = {}
    for kind in ("valid", "wrong_host", "expired"):
        leaf_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        host = "127.0.0.2" if kind == "wrong_host" else "127.0.0.1"
        leaf = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)]))
            .issuer_name(name)
            .public_key(leaf_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=2))
            .not_valid_after(
                now - timedelta(days=1)
                if kind == "expired"
                else now + timedelta(days=1)
            )
            .add_extension(
                x509.BasicConstraints(ca=False, path_length=None), critical=True
            )
            .add_extension(
                x509.SubjectAlternativeName(
                    [x509.IPAddress(ipaddress.ip_address(host))]
                ),
                critical=False,
            )
            .add_extension(
                x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
            )
            .sign(key, hashes.SHA256())
        )
        cert_path, key_path = directory / f"{kind}.pem", directory / f"{kind}.key"
        cert_path.write_bytes(leaf.public_bytes(serialization.Encoding.PEM))
        key_path.write_bytes(
            leaf_key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        key_path.chmod(0o600)
        pairs[kind] = (cert_path, key_path)
    return ca_path, pairs


@contextmanager
def tls_cli(tmp_path, certificates, *, kind="valid", trust=False, service=None):
    ca_path, pairs = certificates
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(*pairs[kind])

    class TLSServer(ThreadingHTTPServer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.socket = context.wrap_socket(self.socket, server_side=True)

    with patch("tests.unit.cli_runtime_support.ThreadingHTTPServer", TLSServer):
        with http_cli(tmp_path, service) as (service, cli, environment):
            environment["GPUSTACK_URL"] = environment["GPUSTACK_URL"].replace(
                "http:", "https:", 1
            )
            environment.pop("SSL_CERT_FILE", None)
            environment.pop("SSL_CERT_DIR", None)
            if trust:
                environment["SSL_CERT_FILE"] = str(ca_path)
            yield service, cli, environment


def test_localhost_https_rejects_unknown_ca_before_sending_credentials(
    tmp_path, certificates
):
    with tls_cli(tmp_path, certificates) as (service, cli, _):
        result = cli("models", "status", "--id", 10, expected=4)
        assert result["ok"] is False
        assert service.wire_calls == []


@pytest.mark.parametrize("kind", ["wrong_host", "expired"])
def test_custom_ca_does_not_disable_hostname_or_expiry_checks(
    tmp_path, certificates, kind
):
    with tls_cli(tmp_path, certificates, kind=kind, trust=True) as (service, cli, _):
        cli("models", "status", "--id", 10, expected=4)
        assert service.wire_calls == []


def test_custom_ca_is_shared_by_management_and_restricted_inference(
    tmp_path, certificates
):
    with tls_cli(tmp_path, certificates, trust=True) as (service, cli, _):
        cli("models", "status", "--id", 10)
        key = tmp_path / "inference.key"
        key.write_text("scoped-test")
        key.chmod(0o600)
        cli("models", "smoke", "--route", "demo", "--api-key-file", key)
        inference = [
            r for r in service.wire_calls if r.url.path == "/v1/chat/completions"
        ]
        assert len(inference) == 1
        assert inference[0].headers["Authorization"] == "Bearer scoped-test"
        assert all(
            r.headers["Authorization"] == "Bearer management-test"
            for r in service.wire_calls
            if r.url.path.startswith("/v2/")
        )


@pytest.mark.parametrize(
    "invalid", ["missing_file", "invalid_pem", "missing_directory"]
)
def test_invalid_explicit_ca_configuration_stops_before_network(
    tmp_path, certificates, invalid
):
    with tls_cli(tmp_path, certificates) as (service, cli, environment):
        path = tmp_path / invalid
        if invalid == "invalid_pem":
            path.write_text("not a certificate")
        environment[
            "SSL_CERT_DIR" if invalid == "missing_directory" else "SSL_CERT_FILE"
        ] = str(path)
        result = cli("models", "status", "--id", 10, expected=3)
        assert result["errors"][0]["details"]["reason"] == "tls_ca_invalid"
        assert service.wire_calls == []
