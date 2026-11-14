"""Construction trials (harness/kbv/trials.py, docs/06 §3): attempts are recorded, the budgets are enforced, and a
stage command in an open trial is refused once its budget is exhausted."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from kbv import commands, entries, trials as T
from kbv.config import ConfigError

BUDGETS = {"repair_attempts_per_stage": 12, "identical_failure_limit": 3, "verus_rlimit_max": 50,
           "verus_minutes_per_crate": 20}


@pytest.fixture
def entry(tmp_path):
    d = tmp_path / "entries" / "L1-047-sum"
    (d / "kernel").mkdir(parents=True)
    (d / "kernel" / "kernel.rs").write_text("fn k() {}\n", encoding="utf-8")
    (d / "semantics.md").write_text("# s\n", encoding="utf-8")
    return SimpleNamespace(budgets=BUDGETS, root=tmp_path), d


def test_start_record_end_summary(entry):
    cfg, d = entry
    T.start(cfg, d, "t1", "model-x", "agent", log=lambda *_: None)
    assert T.active(d) == "t1"
    with pytest.raises(ConfigError):
        T.start(cfg, d, "t2", "model-x", "agent", log=lambda *_: None)  # one open trial per entry
    T.record(cfg, d, "test", "FAIL", "error: mismatch at 3", 1.5)
    T.record(cfg, d, "test", "PASS", "ok", 2.0)
    T.end(cfg, d, 1000, 5, 1, "one hint", log=lambda *_: None)
    assert T.active(d) is None
    s = T.summary(d, "t1")
    assert s["attempts"] == 2 and s["per_stage"]["test"] == {"attempts": 2, "passed": True, "seconds": 3.5}
    assert (s["tokens"], s["human_minutes"], s["interventions"], s["open"]) == (1000, 5, 1, False)


def test_attempt_budget(entry):
    cfg, d = entry
    T.start(cfg, d, "t", "m", "agent", log=lambda *_: None)
    k = d / "kernel" / "kernel.rs"
    for i in range(12):
        assert T.check_budget(cfg, d, "test") is None
        k.write_text(f"fn k() {{ {i} }}\n", encoding="utf-8")  # a new candidate each time
        T.record(cfg, d, "test", "FAIL", f"error {i}", 1.0)
    assert "12 attempts" in T.check_budget(cfg, d, "test")
    assert T.check_budget(cfg, d, "mutate") is None  # budgets are per stage


def test_identical_failures_stop(entry):
    cfg, d = entry
    T.start(cfg, d, "t", "m", "agent", log=lambda *_: None)
    for _ in range(3):
        assert T.check_budget(cfg, d, "test") is None
        T.record(cfg, d, "test", "FAIL", "error: output 0 mismatch (took 1.2s)", 1.0)
    assert "identical failures" in T.check_budget(cfg, d, "test")
    (d / "kernel" / "kernel.rs").write_text("fn k() { changed }\n", encoding="utf-8")
    assert T.check_budget(cfg, d, "test") is None  # a changed candidate is a new attempt


def test_infra_blocked_is_not_a_failure(entry):
    cfg, d = entry
    T.start(cfg, d, "t", "m", "agent", log=lambda *_: None)
    for _ in range(3):
        T.record(cfg, d, "v1", "INFRA-BLOCKED", "no CUDA: INFRA-BLOCKED", 0.1)
    assert T.check_budget(cfg, d, "v1") is None


def test_freeze_attempt_binds_interface_and_named_corpora(entry):
    cfg, d = entry
    (d / "task.toml").write_text('schema=1\ntask_id=47\n[interface]\nconditions=["E1-S","E1-K","E1-E","E2-S","E2-K","E2-E","E3"]\n[abi]\n[state]\ndescription="stateless"\n[orders]\n[checks]\nrequired=["contract","proof","build","ptx","gpu","sanitizer"]\n[audit]\nhidden="private-cases.json"\nsmoke="public-cases.json"\n')
    for name in ("private-cases.json", "public-cases.json"):
        (d / name).write_text('{}')
    before = T.candidate_hash(d, "freeze")
    (d / "private-cases.json").write_text('{"changed":true}')
    assert T.candidate_hash(d, "freeze") != before
    (d / "task.toml").write_text('[broken')
    # An invalid candidate still has a hash, so failed attempts remain logged.
    T.start(cfg, d, "invalid-interface", "model", "agent", log=lambda *_: None)
    T.record(cfg, d, "eval-prepare", "FAIL", "invalid interface", 0.1)
    assert T.records(d, "invalid-interface")[-1]["result"] == "FAIL"


def test_stage_command_refused_when_exhausted(entry, monkeypatch, capsys):
    cfg, d = entry
    monkeypatch.setattr(entries, "entry_dir", lambda c, i: d)
    T.start(cfg, d, "t", "m", "agent", log=lambda *_: None)
    calls = []

    def stage(args, c):
        calls.append(1)
        print("  error: mismatch")
        return 1
    run = commands._recorded("test", stage)
    args = SimpleNamespace(id=47)
    assert [run(args, cfg) for _ in range(3)] == [1, 1, 1]
    assert run(args, cfg) == 3 and len(calls) == 3  # the fourth identical failure is not run
    recs = T.records(d, "t")
    assert [r["event"] for r in recs] == ["start", "attempt", "attempt", "attempt", "budget-exhausted"]
    assert "refused" in capsys.readouterr().out


def test_no_trial_no_recording(entry, monkeypatch):
    cfg, d = entry
    monkeypatch.setattr(entries, "entry_dir", lambda c, i: d)
    assert commands._recorded("test", lambda a, c: 0)(SimpleNamespace(id=47), cfg) == 0
    assert not (d / "attempts").exists()


def test_errors_and_stderr_are_recorded(entry, monkeypatch):
    cfg, d = entry
    monkeypatch.setattr(entries, "entry_dir", lambda c, i: d)
    T.start(cfg, d, "t", "m", "agent", log=lambda *_: None)

    def stage(args, c):
        raise ConfigError("frozen files changed without a change request")
    with pytest.raises(ConfigError):
        commands._recorded("freeze", stage)(SimpleNamespace(id=47), cfg)
    rec = [r for r in T.records(d, "t") if r["event"] == "attempt"][-1]
    assert rec["result"] == "FAIL" and rec["diagnostic"] != T.diagnostic_digest("")


def test_digest_falls_back_to_the_whole_output():
    a = T.diagnostic_digest("  - section 10 still contains TODO")
    b = T.diagnostic_digest("  - section 6 still contains TODO")
    assert T.diagnostic_digest("") not in (a, b) and a != b


def test_direct_checks_on_entry_files_are_recorded(entry):
    cfg, d = entry
    T.start(cfg, d, "t", "m", "agent", log=lambda *_: None)
    args = SimpleNamespace(files=[str(d / "kernel" / "kernel.rs")])
    assert commands._recorded("verify", lambda a, c: 1, commands._entry_of_files)(args, cfg) == 1
    rec = [r for r in T.records(d, "t") if r["event"] == "attempt"][-1]
    assert rec["stage"] == "verify" and rec["result"] == "FAIL"
    # files outside entries/ are not recorded
    other = SimpleNamespace(files=[str(cfg.root / "templates" / "x.rs")])
    assert commands._recorded("verify", lambda a, c: 0, commands._entry_of_files)(other, cfg) == 0
    assert len([r for r in T.records(d, "t") if r["event"] == "attempt"]) == 1
