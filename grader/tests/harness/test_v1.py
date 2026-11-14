"""Original-workload CLI and CUDA semantic-validation integration."""
from __future__ import annotations

from pathlib import Path

import pytest

from kbv import cli, config
from kbv.toolchain import locate_verus

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)
needs_verus = pytest.mark.skipif(locate_verus(CFG) is None, reason="Verus not available (kbv toolchain fetch)")


@needs_verus
def test_spec_check_validates_semantics_on_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA fidelity runs on the GPU worker")
    from kbv import adapters as A, entrybuild as EB, stages as S
    e = next(x for x in EB.entries(CFG) if x.dir.name.startswith("L1-047"))
    assert S.spec_check(CFG, e) == S.PASS
    r = S.read_evidence(e, "spec_check")
    assert r["details"]["device"] == "cuda"
    assert {c["suite"] for c in r["details"]["v2"]} == {"v2a", "v2c"}


def test_v1_all_and_id_are_exclusive(capsys):
    assert cli.main(["v1", "--all", "47"]) != 0
    assert cli.main(["v1"]) != 0


def test_semantics_and_original_workload_reject_an_unpinned_cuda_build(monkeypatch):
    from types import SimpleNamespace
    from kbv import adapters as A, stages as S
    monkeypatch.setattr(A, "require_cuda", lambda: SimpleNamespace(__version__="0.0+wrong"))
    reports=[]
    monkeypatch.setattr(S,"write_evidence",lambda cfg,e,stage,result,details: reports.append((stage,result,details)))
    assert S.spec_check(CFG,None,log=lambda *_:None)==S.BLOCKED
    assert S.v1(CFG,None,log=lambda *_:None)==S.BLOCKED
    assert {r[0] for r in reports}=={"spec_check","v1_original"}
    assert all("pin requires" in r[2]["reason"] for r in reports)
