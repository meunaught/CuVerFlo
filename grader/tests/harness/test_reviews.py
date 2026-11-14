"""Single semantics review, honest identity, draft binding and machine acceptance."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from kbv import config, entries, reviews as R, stages, trials
from kbv.config import ConfigError

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)
TEMPLATE = (ROOT / "templates/entry/semantics.md").read_text(encoding="utf-8")


def semantics():
    text = TEMPLATE
    for i, section in enumerate(entries.SEM_SECTIONS[:-1], 1):
        text = text.replace(f"## {i}. {section}\n\nTODO", f"## {i}. {section}\n\nFilled")
    return text


def make_entry(tmp_path):
    d = tmp_path / "L1-999-example"
    (d / "provenance").mkdir(parents=True)
    (d / "provenance/reference.py").write_text("x = 1\n", encoding="utf-8")
    (d / "provenance/PROVENANCE.toml").write_text('sha256 = "0"\n', encoding="utf-8")
    (d / "kernel").mkdir()
    (d / "kernel/kernel.rs").write_text("// kernel\n", encoding="utf-8")
    (d / "semantics.md").write_text(semantics(), encoding="utf-8")
    entries.write_manifest(d, {"task": {"id": 999}, "status": {"value": "IN-PROGRESS", "stage": "S1", "claims": []}})
    return d


BLOCKER = {"id": "S1", "blocking": True, "location": "semantics.md §5", "claim": "affine parameters omitted",
           "evidence": "nn.GroupNorm defaults to affine=True", "required": "state the parameters"}


def report(tmp_path, verdict="approved", name="Reviewer B", kind="agent", findings=(), drop=None, **extra):
    doc = {"reviewer": {"kind": kind, "name": name}, "verdict": verdict, "summary": "Checked task semantics",
           "criteria": {c: {"status": "ok", "note": "checked"} for c in R.CRITERIA if c != drop},
           "findings": list(findings), **extra}
    p = tmp_path / "report.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def test_missing_and_pending_review_block_construction(tmp_path):
    d = make_entry(tmp_path)
    assert entries.sem_check(CFG, d, draft=True) == []
    assert entries.sem_check(CFG, d)
    R.request(CFG, d, "Constructor A")
    assert any("not yet recorded" in p for p in entries.sem_check(CFG, d))
    R.record(CFG, d, report(tmp_path))
    assert entries.sem_check(CFG, d) == []
    (d / R.RECORD).unlink()
    assert entries.sem_check(CFG, d)


def test_only_one_request_and_one_report(tmp_path):
    d = make_entry(tmp_path)
    R.request(CFG, d, "Constructor A")
    with pytest.raises(ConfigError, match="only one"):
        R.request(CFG, d, "Constructor A")
    R.record(CFG, d, report(tmp_path))
    with pytest.raises(ConfigError, match="no pending"):
        R.record(CFG, d, report(tmp_path))
    with pytest.raises(ConfigError, match="only one"):
        R.request(CFG, d, "Constructor A")


def test_change_during_review_is_refused(tmp_path):
    d = make_entry(tmp_path)
    R.request(CFG, d, "Constructor A")
    (d / "semantics.md").write_text(semantics() + "\nedit\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="changed since"):
        R.record(CFG, d, report(tmp_path))


@pytest.mark.parametrize("extra,match", [
    ({"name": "constructor a"}, "must not be the requester"),
    ({"kind": "owner"}, "reviewer.kind"),
    ({"drop": "domains"}, "criterion domains"),
    ({"findings": [BLOCKER]}, "approved with blocking"),
    ({"verdict": "changes-requested"}, "needs a blocking finding"),
    ({"round": 2}, "unknown report fields"),
    ({"closes": []}, "unknown report fields"),
])
def test_invalid_reports_are_refused(tmp_path, extra, match):
    d = make_entry(tmp_path)
    R.request(CFG, d, "Constructor A")
    with pytest.raises(ConfigError, match=match):
        R.record(CFG, d, report(tmp_path, **extra))


def test_constructor_corrections_do_not_require_rereview(tmp_path):
    d = make_entry(tmp_path)
    R.request(CFG, d, "Constructor A")
    R.record(CFG, d, report(tmp_path, verdict="changes-requested", findings=[BLOCKER]))
    original = (d / R.RECORD).read_bytes()
    assert any("corrections required" in p for p in entries.sem_check(CFG, d))
    (d / "semantics.md").write_text(semantics() + "\nweight and bias are inputs\n", encoding="utf-8")
    assert entries.sem_check(CFG, d) == []
    assert (d / R.RECORD).read_bytes() == original
    state = R.state(d)
    assert state["completed"] and state["verdict"] == "changes-requested"
    assert "approved" not in state
    (d / "provenance/reference.py").write_text("different task", encoding="utf-8")
    assert any("provenance changed" in p for p in entries.sem_check(CFG, d))


def test_blocked_review_is_not_completion(tmp_path):
    d = make_entry(tmp_path)
    R.request(CFG, d, "Constructor A")
    R.record(CFG, d, report(tmp_path, verdict="blocked", summary="source unavailable"))
    (d / "semantics.md").write_text(semantics() + "\nedit\n", encoding="utf-8")
    assert any("source unavailable" in p for p in entries.sem_check(CFG, d))


@pytest.mark.parametrize("content", ["{", "[]"])
def test_corrupt_review_fails_closed_and_has_a_reportable_state(tmp_path, content):
    d = make_entry(tmp_path)
    R.request(CFG, d, "Constructor A")
    (d / R.RECORD).write_text(content, encoding="utf-8")
    assert entries.sem_check(CFG, d)
    state = R.state(d)
    assert not state["completed"] and "unreadable" in state["detail"]


def test_attachments_are_bounded_and_checked(tmp_path):
    d = make_entry(tmp_path)
    R.request(CFG, d, "Constructor A")
    local_cfg = config.Config(tmp_path)
    outside = tmp_path.parent / "outside-probe.py"
    outside.write_text("probe", encoding="utf-8")
    with pytest.raises(ConfigError, match="outside the repository"):
        R.record(local_cfg, d, report(tmp_path, attachments=[str(outside)]))
    probe = tmp_path / "probe.py"
    probe.write_text("probe", encoding="utf-8")
    R.record(local_cfg, d, report(tmp_path, attachments=["probe.py"]))
    assert R.check(d) == []
    (d / "reviews/semantics/probe.py").write_text("changed", encoding="utf-8")
    assert any("attachment changed" in p for p in R.check(d))
    assert not R.current(d)[0]


@pytest.mark.parametrize("fault", ["missing-review", "freeze", "tcb", "evidence", "reproduction", None])
def test_accept_uses_machine_gates_without_final_review(tmp_path, monkeypatch, fault):
    d = make_entry(tmp_path)
    if fault != "missing-review":
        R.request(CFG, d, "Constructor A")
        R.record(CFG, d, report(tmp_path))
    e = stages.EB.Entry(d)
    monkeypatch.setattr(stages, "frozen_ok", lambda e: (fault != "freeze", "freeze mismatch"))
    monkeypatch.setattr(stages.tcb, "check", lambda cfg: ["changed"] if fault == "tcb" else [])
    def evidence(cfg, e, stage, reasons, blocked):
        if fault == "evidence": reasons.append("failing evidence")
    def reproduction(cfg, e, reasons, blocked):
        if fault == "reproduction": reasons.append("does not reproduce")
    monkeypatch.setattr(stages, "_check_evidence", evidence)
    monkeypatch.setattr(stages, "_check_reproducible", reproduction)
    monkeypatch.setattr(entries, "ledger", lambda cfg: None)
    import kbv.adapters
    monkeypatch.setattr(kbv.adapters, "load_adapter", lambda d: type("A", (), {"CLAIM": "G2"}))
    assert stages.accept(CFG, e, log=lambda *_: None) == ("ACCEPTED" if fault is None else "IN-PROGRESS")
    man = tomllib.loads((d / "manifest.toml").read_text(encoding="utf-8"))
    assert "final" not in man["review"] and "protocol" not in man["review"]
    assert not any("final review" in p for p in man["status"]["open"])


def test_trials_record_review_verdict_without_counting_it_as_a_repair_failure(tmp_path, monkeypatch):
    from kbv import commands
    d = make_entry(tmp_path)
    trials.start(CFG, d, "t1", "model-x", "agent", log=lambda *_: None)
    def fake(args, cfg):
        print("review verdict: CHANGES-REQUESTED")
        return 1
    run = commands._recorded("review-record", fake, locate=lambda a, c: d)
    run(None, CFG)
    recs = [r for r in trials.records(d, "t1") if r.get("event") == "attempt"]
    assert [r["result"] for r in recs] == ["CHANGES-REQUESTED"]
    assert trials.check_budget(CFG, d, "review-record") is None


def test_review_cli_has_no_scope_response_or_resolution_command():
    from kbv.cli import main
    for argv in (["review", "request", "19", "--by", "A", "--scope", "final"],
                 ["review", "request", "19", "--by", "A", "--response", "file"],
                 ["review", "resolve", "19"]):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
