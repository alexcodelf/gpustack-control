"""Hermetic configuration isolation for offline unit tests."""

from __future__ import annotations

from pathlib import Path

import pytest

_AMBIENT_CONFIG_VARS = (
    "GPUSTACK_URL",
    "GPUSTACK_API_KEY",
    "GPUSTACK_ORGANIZATION_ID",
    "GPUSTACK_PROFILE",
    "GPUSTACK_INFERENCE_API_KEY",
    "GPUSTACK_INFERENCE_API_KEY_FILE",
    "GPUSTACK_EXTENDED_API_DOCS",
    "NO_COLOR",
    "FORCE_COLOR",
)


@pytest.fixture(autouse=True)
def isolated_unit_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep offline unit tests independent of host GPUStack profiles and env vars."""
    xdg_dir = tmp_path / "xdg-config-home"
    xdg_dir.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
    for key in _AMBIENT_CONFIG_VARS:
        monkeypatch.delenv(key, raising=False)
