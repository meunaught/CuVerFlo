"""The stage-S1 gate must reject incomplete or unreviewed semantics records."""
from __future__ import annotations

from pathlib import Path

import pytest

from kbv import config, entries
from kbv.config import ConfigError

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)
TEMPLATE = (ROOT / "templates" / "entry" / "semantics.md").read_text(encoding="utf-8")


def filled(reviewer="Jane Doe", decision="approved", date="2026-09-24", minutes="15") -> str:
    text = TEMPLATE
    for sec in entries.SEM_SECTIONS[:-1]:
        text = text.replace(f"## {entries.SEM_SECTIONS.index(sec) + 1}. {sec}\n\nTODO", f"## {entries.SEM_SECTIONS.index(sec) + 1}. {sec}\n\nFilled")
    # A human may sign the semantics checklist directly.
    return text.replace("Recorded by `kbv review` in `reviews/` (docs/06 §2).",
                        f"Reviewer: {reviewer}\nDate: {date}\nMinutes: {minutes}\nDecision: {decision}\n"
                        "Open questions: none")


def check(tmp_path: Path, text: str) -> list[str]:
    (tmp_path / "semantics.md").write_text(text, encoding="utf-8")
    return entries.sem_check(CFG, tmp_path)


def test_template_is_rejected(tmp_path):
    problems = check(tmp_path, TEMPLATE)
    assert any("TODO" in p for p in problems) and any("approved" in p for p in problems)


def test_complete_and_approved_passes(tmp_path):
    assert check(tmp_path, filled()) == []


def test_pending_review_is_rejected(tmp_path):
    assert any("approved" in p for p in check(tmp_path, filled(decision="pending")))


def test_agent_reviewer_is_rejected(tmp_path):
    assert any("named human" in p for p in check(tmp_path, filled(reviewer="Claude")))


def test_explicit_agent_signoff_records_the_actual_reviewer(tmp_path):
    from kbv import reviews
    text = filled(reviewer="Codex, independent session").replace("Reviewer:", "Kind: agent\nReviewer:")
    assert check(tmp_path, text) == []
    state = entries.review_record(CFG, tmp_path)["semantics"]
    assert state["kind"] == "agent" and state["reviewer"] == "Codex, independent session"
    with pytest.raises(ConfigError, match="only one review"):
        reviews.request(CFG, tmp_path, "Constructor")


def test_missing_section_is_rejected(tmp_path):
    text = filled().replace("## 7. Reduction orders", "## 7. Orders")
    assert any("section 7" in p for p in check(tmp_path, text))


def test_missing_file(tmp_path):
    assert entries.sem_check(CFG, tmp_path) == ["semantics.md missing (copy templates/entry/semantics.md)"]
