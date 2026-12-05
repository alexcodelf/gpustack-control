"""Repository docs, links, privacy, skill verification, and release contracts."""

from __future__ import annotations

import argparse
import io
import ipaddress
import json
import re
import shlex
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from gpustack_ctl import cli
from scripts import verify_skills

ROOT = Path(__file__).resolve().parents[2]
_DOC_IP_ALLOW = ("192.0.2.", "198.51.100.", "203.0.113.")
_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_URL_IP_RE = re.compile(r"https?://([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+|\[[0-9a-fA-F:]+\])")
_FENCE_RE = re.compile(r"```(?:bash|sh|shell|zsh|console)?\n(.*?)```", re.DOTALL)


def _all_md_files() -> list[Path]:
    cand = [
        ROOT / "AGENTS.md",
        *ROOT.glob("*.md"),
        *(ROOT / "docs").rglob("*.md"),
        *(ROOT / "skills").rglob("*.md"),
    ]
    return sorted({p.resolve() for p in cand if p.exists()})


def test_markdown_links_and_public_privacy():
    mds = _all_md_files()
    assert len(mds) >= 25
    for md in mds:
        txt = md.read_text(encoding="utf-8")
        no_code = re.sub(r"```.*?```", "", txt, flags=re.DOTALL)
        for m in _LINK_RE.finditer(no_code):
            tgt = m.group(1)
            if "://" in tgt or tgt.startswith(("#", "mailto:")):
                assert ".scratch" not in tgt, (md, tgt)
                assert "/alexcodelf/gpustack-control/blob/" not in tgt, (md, tgt)
                assert "/alexcodelf/gpustack-control/commit/" not in tgt, (md, tgt)
                continue
            resolved = (md.parent / tgt.split("#", 1)[0]).resolve()
            assert resolved.is_relative_to(ROOT) and resolved.exists(), (md, tgt)
        for ip_m in _URL_IP_RE.finditer(txt):
            host = ip_m.group(1).strip("[]")
            addr = ipaddress.ip_address(host)
            is_priv = addr.is_private or addr.is_link_local or addr.is_reserved
            assert not is_priv or str(addr).startswith(_DOC_IP_ALLOW), (md, host)


def test_required_oss_agents_and_skill_verification(monkeypatch):
    req = "LICENSE CONTRIBUTING.md SECURITY.md CHANGELOG.md CONTEXT.md AGENTS.md pyproject.toml constraints/mvp.txt scripts/verify_skills.py scripts/verify_wheel_install.py docs/agents/domain.md docs/agents/issue-tracker.md docs/agents/triage-labels.md docs/adr/0013-agent-led-tuning-and-cli-primitives.md skills/gpustack-model-ops/references/tuning.md"
    for rel in req.split():
        assert (ROOT / rel).is_file(), rel

    rep = verify_skills.verify_skill(ROOT / "skills/gpustack-model-ops")
    assert rep["max_hop_depth"] <= 1 and rep["entry_characters"] > 0
    buf = io.StringIO()
    monkeypatch.setattr(sys, "argv", ["verify_skills.py"])
    with redirect_stdout(buf):
        assert verify_skills.main() == 0
    out = json.loads(buf.getvalue())
    assert out["ok"] is True and len(out["skills"]) == 1


def test_readme_bilingual_consistency_and_cli_examples():
    en = (ROOT / "README.md").read_text(encoding="utf-8")
    zh = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    parser = cli.build_parser()
    top = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    assert str(len(top.choices)) in en and str(len(top.choices)) in zh
    for tok in (
        "81",
        "plan_version: 1",
        "constraints/mvp.txt",
        "gpustack-model-ops",
        "httpx",
        "jsonschema",
        "truststore",
    ):
        assert tok in en and tok in zh
    assert "(README.zh-CN.md)" in en and "(README.md)" in zh

    doc_mds = sorted(
        {
            *ROOT.glob("README*.md"),
            *(ROOT / "docs").rglob("*.md"),
            *(ROOT / "skills").rglob("*.md"),
        }
    )
    for md in doc_mds:
        for blk in _FENCE_RE.findall(md.read_text(encoding="utf-8")):
            joined = re.sub(r"\\\n\s*", " ", blk)
            for ln in joined.splitlines():
                s = ln.strip().lstrip("$ ").strip()
                if not s.startswith("gpustackctl "):
                    continue
                for sep in (" | ", " >", " <", " && ", " || ", " #"):
                    if sep in s:
                        s = s.split(sep, 1)[0]
                toks = shlex.split(s)[1:]
                if (
                    toks
                    and not toks[0].startswith("-")
                    and not toks[0].isupper()
                    and toks[0] not in ("COMMAND", "<command>")
                ):
                    parser.parse_args(toks)


_MARKERS = [
    (
        "docs/specs/gpustack-cli-mvp-spec.md",
        "plan_version: 1|verification.configuration|deployment_configuration_unverified",
    ),
    (
        "docs/release/mvp-release-checklist.md",
        "plan_version: 1|verification.configuration|deployment_configuration_unverified|scripts/verify_skills.py",
    ),
    (
        "docs/contracts/cli-command-contract.md",
        "deployment_configuration_unverified|0|1|2|3|4|5|6|130",
    ),
    (
        "skills/gpustack-model-ops/SKILL.md",
        "gpustackctl|agent runtime contract|deployment.md|execution.md|models-and-logs.md|tuning.md",
    ),
    (
        "skills/gpustack-model-ops/references/execution.md",
        "deployment_configuration_unverified|130",
    ),
    (
        "skills/gpustack-model-ops/references/deployment.md",
        "plan_version: 1|verification.configuration|deployment_configuration_unverified|runner_image_pull_failed|runtime_bind_address_unavailable|distributed_store_unreachable|runtime_label_invalid|runtime_readiness_not_reported",
    ),
]


@pytest.mark.parametrize(("rel", "tokens_pipe"), _MARKERS)
def test_spec_release_and_skill_contract_markers(rel, tokens_pipe):
    txt = (ROOT / rel).read_text(encoding="utf-8")
    for tok in tokens_pipe.split("|"):
        assert tok in txt, (rel, tok)
