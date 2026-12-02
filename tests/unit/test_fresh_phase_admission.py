"""Side-effect phases fail before reading credentials or launching a process."""

from __future__ import annotations

import pytest

from tests.live.run_fresh_cli import PHASES, main


@pytest.mark.parametrize(
    "phase", [name for name, (_, effects) in PHASES.items() if effects]
)
def test_effectful_phase_needs_explicit_admission(tmp_path, monkeypatch, phase):
    def forbidden(*args, **kwargs):
        raise AssertionError("A process must not start before admission")

    monkeypatch.setattr("tests.live.run_fresh_cli.subprocess.run", forbidden)
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--phase",
                phase,
                "--run-dir",
                str(tmp_path / "new"),
                "--cli-bin",
                "/missing/cli",
                "--wheel",
                "/missing/wheel",
                "--expected-server",
                "http://example.invalid",
            ]
        )
    assert error.value.code == 2
    assert not (tmp_path / "new").exists()


def test_readonly_phases_do_not_require_mutation_admission():
    for name in ("inventory", "snapshot-runtime", "infrastructure", "postflight"):
        assert PHASES[name][1] == set()
