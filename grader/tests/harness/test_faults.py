"""Infrastructure fault injection (docs/07 §4): every listed fault must be detected, i.e. give a non-ACCEPTED status
with a reason that names the fault. Faults that change files are injected into a temporary copy of the repository's
tracked files; the rest are injected by replacing a harness function for one call. Tests that need Verus, the device
toolchain or PyTorch are skipped without them (CI runs them with Verus and the device toolchain)."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from kbv import config, device, entrybuild as EB, stages as S
from kbv import verus as V
from kbv.toolchain import locate_verus

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)
VERUS = locate_verus(CFG)
needs_verus = pytest.mark.skipif(VERUS is None, reason="Verus not available (kbv toolchain fetch)")
ENTRY = "L1-047-sum-reduction-over-a-dimension"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A copy of the tracked files (committed evidence included), sharing the pinned Verus."""
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                           cwd=ROOT, capture_output=True, check=True).stdout.split(b"\0")
    dst = tmp_path / "repo"
    for f in filter(None, files):
        src = ROOT / f.decode()
        if src.is_file():
            (dst / f.decode()).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst / f.decode())
    for d in ("devlibs", "hostlibs"):  # prebuilt toolchain libraries, when present
        if (ROOT / "build" / d).is_dir():
            shutil.copytree(ROOT / "build" / d, dst / "build" / d)
    if VERUS is not None:
        monkeypatch.setenv("KBV_VERUS_DIR", str(VERUS.dir))
    cfg = config.Config(dst)
    # These fault injections exercise the normal acceptance path. A copied
    # owner resource park would stop before the injected fault is inspected.
    # Clear it only in this disposable fixture through the normal API; no
    # checks or results are promoted to PASS.
    for name in (ENTRY, "L1-023-softmax"):
        candidate = EB.Entry(dst / "entries" / name)
        if S.resource_park(candidate):
            S.unpark(cfg, candidate, "isolated fault-injection fixture", log=lambda *_: None)
        assert S.resource_park(candidate) is None
    return cfg, EB.Entry(dst / "entries" / ENTRY)


def _open(e) -> list[str]:
    import tomllib
    return tomllib.loads((e.dir / "manifest.toml").read_text(encoding="utf-8"))["status"]["open"]


def _accept(cfg, e) -> tuple[str, list[str]]:
    v = S.accept(cfg, e, log=lambda *_: None)
    return v, _open(e)


# ---------------- Verus not invoked, or invoked on the wrong file; a crate-type mismatch ----------------

def _fake_run(result_for):
    real = V.run

    def run(cfg, crate, deps, extra=None, verus=None):
        r = result_for(crate)
        return r if r is not None else real(cfg, crate, deps, extra, verus)
    return run


@needs_verus
def test_verus_not_invoked(repo, monkeypatch):
    cfg, e = repo
    fake = lambda c: V.VerusResult(c.name, 0, None, None, [], "", 0.0, V._sha(c.root)) if c.name.startswith("kernel_") else None
    monkeypatch.setattr(V, "run", _fake_run(fake))
    assert S.run_verify(cfg, e, log=lambda *_: None) == S.FAIL


@needs_verus
def test_verus_invoked_on_the_wrong_file(repo, monkeypatch):
    cfg, e = repo
    other = cfg.root / "templates" / "kernels" / "block_reduce.rs"
    real = V.run
    monkeypatch.setattr(V, "run", lambda c_, crate, deps, extra=None, verus=None: real(
        c_, V.Crate(crate.name, other, crate.kind) if crate.name.startswith("kernel_") else crate, deps, extra, verus))
    assert S.run_verify(cfg, e, log=lambda *_: None) == S.FAIL
    doc = S.read_evidence(e, "verify")
    assert doc["details"]["crates"]["kernel"]["sha256"] != doc["sources"]["kernel/kernel.rs"]


@needs_verus
def test_crate_type_mismatch_that_skips_functions(repo, monkeypatch):
    cfg, e = repo
    fake = lambda c: V.VerusResult(c.name, 0, 1, 0, [], "verification results:: 1 verified, 0 errors", 0.0,
                                   V._sha(c.root)) if c.name.startswith("kernel_") else None
    monkeypatch.setattr(V, "run", _fake_run(fake))
    assert S.run_verify(cfg, e, log=lambda *_: None) == S.FAIL
    assert V.min_verified(e.kernel.root) > 1


# ---------------- stale model hash, stale spec hash ----------------

@needs_verus
def test_stale_model_hash(repo):
    cfg, e = repo
    f = cfg.root / "gpu_model" / "src" / "float.rs"
    f.write_text(f.read_text(encoding="utf-8") + "\n// changed\n", encoding="utf-8")
    verdict, why = _accept(cfg, e)
    assert verdict != "ACCEPTED" and "TCB changed" in why


@needs_verus
def test_stale_spec_hash(repo):
    cfg, e = repo
    e.spec.root.write_text(e.spec.root.read_text(encoding="utf-8") + "\n// changed\n", encoding="utf-8")
    verdict, why = _accept(cfg, e)
    assert verdict != "ACCEPTED" and "verify: stale" in why and "spec_check: stale" in why


# ---------------- a fabricated verify.json ----------------

@needs_verus
def test_fabricated_verify_json(repo):
    cfg, e = repo
    k = e.kernel.root
    original = k.read_text(encoding="utf-8")
    assert original.count("acc = (acc + v);") == 1, "fault must alter the native accumulator"
    k.write_text(original.replace("acc = (acc + v);", "acc = (acc - v);"), encoding="utf-8")
    assert S.run_verify(cfg, e, log=lambda *_: None) == S.FAIL
    p = S.evidence_file(e, "verify")
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["result"] = S.PASS  # fabricated: the file claims a pass for the current (broken) sources
    for c in doc["details"]["crates"].values():
        c["errors"] = 0
    p.write_text(json.dumps(doc), encoding="utf-8")
    assert not S.stale(cfg, e, "verify")  # the hashes are right: only a re-run can tell
    verdict, why = _accept(cfg, e)
    assert verdict != "ACCEPTED" and any("verify.json does not reproduce" in r for r in why)


# ---------------- a zero-launch GPU run, a GPU run on the wrong PTX ----------------

class _FakeGpu:
    def __init__(self):
        self.launches = 0
        self.loaded_ptx = []


def test_zero_launch_gpu_run():
    np = pytest.importorskip("numpy")
    y = np.zeros(4, np.float32)
    ad = SimpleNamespace(run_gpu=lambda g, fn, c: [y],  # returns an output without launching the kernel
                         run_ref=lambda lib, c: [y], post_check=lambda lib, c, out: True)
    ok, detail = S.run_gpu_case(ad, _FakeGpu(), None, None, None, "feq")
    assert not ok and "no kernel launch" in detail


@needs_verus
@pytest.mark.skipif(not device.available(CFG)[0], reason="device toolchain not available")
def test_gpu_run_on_the_wrong_ptx(repo):
    cfg, e = repo
    p = S.evidence_file(e, "gpu_test")
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["result"] = S.PASS
    doc["details"]["ptx_sha256"] = "0" * 64  # the run used other PTX than the sources build
    p.write_text(json.dumps(doc), encoding="utf-8")
    verdict, why = _accept(cfg, e)
    assert verdict != "ACCEPTED" and any("gpu_test ran PTX" in r for r in why)


# ---------------- a KernelBench exception treated as a pass ----------------

def test_kernelbench_exception_is_never_a_pass():
    assert S.v1_verdict(RuntimeError("CUDA error: illegal memory access"))[0] is False
    assert S.v1_verdict(None)[0] is False
    ok_but_error = SimpleNamespace(compiled=True, correctness=True, metadata={"runtime_error": "boom"})
    assert S.v1_verdict(ok_but_error)[0] is False
    assert S.v1_verdict(SimpleNamespace(compiled=False, correctness=True, metadata={}))[0] is False
    assert S.v1_verdict(SimpleNamespace(compiled=True, correctness=False, metadata={"correctness_issue": "x"}))[0] is False
    assert S.v1_verdict(SimpleNamespace(compiled=True, correctness=True, metadata={"hardware": "A100"}))[0] is True


# ---------------- a modified tolerance ----------------

@needs_verus
def test_modified_tolerance(repo):
    cfg, _ = repo
    e = EB.Entry(cfg.root / "entries" / "L1-023-softmax")
    ad = e.dir / "adapter.py"
    text = ad.read_text(encoding="utf-8")
    assert "V2B_TOL = (1e-05, 1e-12)" in text or "V2B_TOL = (1e-5, 1e-12)" in text
    # unfrozen: the recorded spec check no longer describes the adapter
    ad.write_text(text.replace("V2B_TOL = (1e-5", "V2B_TOL = (1e-3").replace("V2B_TOL = (1e-05", "V2B_TOL = (1e-3"),
                  encoding="utf-8")
    assert S.stale(cfg, e, "spec_check")
    # frozen: the frozen files changed without a change request
    ad.write_text(text, encoding="utf-8")
    (e.dir / "spec" / "FROZEN.sha256").write_text(json.dumps({"files": S.frozen_hashes(e), "date": "2026-01-01",
                                                               "history": []}), encoding="utf-8")
    ad.write_text(text.replace("V2B_TOL = (1e-5", "V2B_TOL = (1e-3").replace("V2B_TOL = (1e-05", "V2B_TOL = (1e-3"),
                  encoding="utf-8")
    assert S.frozen_ok(e) == (False, "frozen files changed without a change request")
    verdict, why = _accept(cfg, e)
    assert verdict != "ACCEPTED" and "frozen files changed without a change request" in why


def test_min_verified_never_exceeds_a_recorded_count():
    # the lower bound must hold for every committed crate, or run_verify would fail a correct entry
    for e in EB.entries(CFG):
        if not e.has_code():
            continue
        doc = S.read_evidence(e, "verify")
        if doc is None or doc["result"] != S.PASS:
            continue
        for k, c in {"spec": e.spec, "ref": e.ref, "kernel": e.kernel}.items():
            got = doc["details"]["crates"][k]["verified"]
            assert V.min_verified(c.root) <= got, (e.dir.name, k, V.min_verified(c.root), got)
