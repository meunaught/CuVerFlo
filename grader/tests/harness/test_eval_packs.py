import json
from pathlib import Path
import shutil

import pytest

from kbv.config import Config, ConfigError
from kbv import entrybuild as EB, evaluate, eval_source

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def cfg(tmp_path):
    # A private independent copy protects the real entry records and keeps all
    # generated evaluation artifacts in this fixture's build/eval directory.
    for name in ("harness", "lint", "gpu_model", "lib", "toolchain/patches", "docs/eval", "entries", "tests"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__", "attempts"))
    for name in ("AGENTS.md", "kbv.toml", "TCB.toml"): shutil.copyfile(ROOT / name, tmp_path / name)
    return Config(tmp_path)


def test_pack_export_all_conditions_and_no_hidden_answer_files(cfg):
    e = next(e for e in EB.entries(cfg) if e.id == 19)
    before = {p.relative_to(e.dir).as_posix(): evaluate.sha(p) for p in e.dir.rglob("*") if p.is_file()}
    for condition, (mode, names) in eval_source.CONDITIONS.items():
        pack = evaluate.pack(cfg, e, condition, development=True)
        output = evaluate.export(cfg, pack, cfg.build / "eval/workspaces" / condition)
        assert (output / "supplied_spec.rs").exists() == (mode == "specification")
        assert (output / "reference.py").exists() == (mode == "pytorch")
        assert (output / "semantics.md").exists() == (mode == "semantics")
        assert (output / "kernel.scaffold.rs").exists() == ("kernel.rs" in names)
        files = [p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()]
        assert not any("eval-hidden" in p or "ref_exec" in p or "evidence" in p or "contract.json" in p for p in files)
        if mode != "specification":
            for p in output.glob("*.rs"):
                assert "if lt_zero(x)" not in p.read_text()
                assert "out.write(" not in p.read_text()
    after = {p.relative_to(e.dir).as_posix(): evaluate.sha(p) for p in e.dir.rglob("*") if p.is_file()}
    assert before == after


def test_scored_pack_refuses_incomplete_keys_and_tampering(cfg):
    import tomllib
    from kbv import entries
    e = next(e for e in EB.entries(cfg) if e.id == 19)
    # This private fixture must stay incomplete when the real key is accepted.
    man = tomllib.loads((e.dir / "manifest.toml").read_text())
    man["status"]["value"] = "IN-PROGRESS"
    entries.write_manifest(e.dir, man)
    with pytest.raises(ConfigError, match="not ACCEPTED"): evaluate.pack(cfg, e, "E3")
    pack = evaluate.pack(cfg, e, "E3", development=True)
    (pack / "runtime" / "entries" / e.dir.name / "spec/spec.rs").write_text("forged")
    with pytest.raises(ConfigError, match="integrity"): evaluate.read_pack(pack)


def test_scored_eligibility_requires_machine_evidence_without_final_review(cfg, monkeypatch):
    from kbv import entries, stages
    import tomllib
    e = next(e for e in EB.entries(cfg) if e.id == 19)
    man = tomllib.loads((e.dir / "manifest.toml").read_text())
    man["status"]["value"] = "ACCEPTED"
    man["review"] = {"semantics": {"completed": True, "kind": "agent"}}
    entries.write_manifest(e.dir, man)
    monkeypatch.setattr(stages, "_entry_gates", lambda *a: [])
    monkeypatch.setattr(stages, "read_evidence", lambda *a: {"result": stages.PASS})
    monkeypatch.setattr(stages, "stale", lambda *a: False)
    freeze = e.dir / "spec/FROZEN.sha256"
    doc = json.loads(freeze.read_text())
    doc["files"].update({"task.toml": "hash", "kernel/contract.json": "hash"})
    freeze.write_text(json.dumps(doc))
    assert evaluate.eligible(cfg, e) == []
    monkeypatch.setattr(stages, "stale", lambda cfg, e, stage: stage == "verify")
    assert evaluate.eligible(cfg, e) == ["missing, failing or stale verify"]


def test_grade_missing_native_runtime_records_infrastructure_and_seals_result(cfg, monkeypatch):
    from kbv import eval_native
    monkeypatch.setattr(eval_native, "run", lambda *a, **kw: {"outcome": "INFRA_BLOCKED", "detail": "pinned runtime unavailable"})
    e = next(e for e in EB.entries(cfg) if e.id == 19)
    pack = evaluate.pack(cfg, e, "E1-S", development=True)
    candidate = cfg.build / "eval/candidate"; candidate.mkdir()
    shutil.copyfile(e.spec.root, candidate / "spec.rs")
    result = evaluate.grade(cfg, pack, candidate)
    report = evaluate.report(result)
    assert report["execution"]["outcome"] == "INFRA_BLOCKED" and not report["study_credit"]
    doc = json.loads((result / "result.json").read_text());doc["study_credit"] = True
    (result / "result.json").write_text(json.dumps(doc))
    with pytest.raises(ConfigError, match="modified after sealing"): evaluate.report(result)


def test_exports_cannot_write_outside_evaluation_tree(cfg, tmp_path):
    e = next(e for e in EB.entries(cfg) if e.id == 19)
    pack = evaluate.pack(cfg, e, "E1-S", development=True)
    with pytest.raises(ConfigError, match="build/eval"): evaluate.export(cfg, pack, tmp_path / "outside")


@pytest.mark.parametrize("field", ["metadata", "entry", "task_id"])
def test_pack_controller_metadata_must_match_frozen_runtime(cfg, field):
    e = next(e for e in EB.entries(cfg) if e.id == 19)
    pack = evaluate.pack(cfg, e, "E1-S", development=True)
    path = pack / "pack.json"
    doc = json.loads(path.read_text())
    if field == "metadata": doc[field]["audit"]["hidden"] = doc[field]["audit"]["smoke"]
    elif field == "entry": doc[field] = "../outside"
    elif field == "task_id": doc[field] = 1
    path.write_text(json.dumps(doc))
    with pytest.raises(ConfigError): evaluate.read_pack(pack)
