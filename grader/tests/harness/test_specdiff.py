"""SPECDIFF (harness/kbv/specdiff.py): alignment units without Verus, and obligations with Verus (skipped when the
pinned Verus is not available)."""
from __future__ import annotations

from pathlib import Path

import pytest

from kbv import config, specdiff as SD
from kbv.toolchain import locate_verus

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)
SPEC = (ROOT / "entries" / "L1-047-sum-reduction-over-a-dimension" / "spec" / "spec.rs").read_text(encoding="utf-8")

needs_verus = pytest.mark.skipif(locate_verus(CFG) is None, reason="Verus not available (kbv toolchain fetch)")


def test_spec_fns_and_sharing():
    _, block = SD.split_spec(SPEC)
    fns = SD.spec_fns(block)
    assert {"terms", "pre", "cell_ok", "post"} <= set(fns)
    assert [n for n, _ in fns["post"].params] == ["x", "d0", "d1", "d2", "y", "o"]
    assert SD.shared_fns(fns, fns) == set(fns)
    # a change in `terms` unshares every function that (transitively) calls it
    changed = SPEC.replace("x[idx3(d1 as int, d2 as int, b, k, j)]", "x[idx3(d1 as int, d2 as int, b, k, j) + 1]")
    new = SD.spec_fns(SD.split_spec(changed)[1])
    assert SD.shared_fns(fns, new) == {"pre"}


def test_incomparable_signature():
    renamed = SPEC.replace("pub open spec fn pre(x: Seq<f32>, d0: nat, d1: nat, d2: nat)",
                           "pub open spec fn pre(x: Seq<f32>, d0: nat, d1: nat, d3: nat)")
    assert isinstance(SD.render(SPEC, renamed), str)


@needs_verus
def test_type_layout_preserves_signature_and_formal_equivalence(tmp_path):
    source = """use vstd::prelude::*;
verus! {
pub open spec fn pre(g: (u64,u64)) -> bool { g.0 > 0 }
pub open spec fn post(g: (u64,u64), y: Seq<f32>) -> bool { y.len() == g.0 as nat }
}
"""
    formatted = source.replace("u64,u64", "u64, u64").replace("Seq<f32>", "Seq < f32 >")
    result = SD.compare(CFG, source, formatted, tmp_path)
    assert result.verdict == "EQUIVALENT", result.as_dict()
    for different in ([("x", "Seqf32")], [("x", "Seq<u32>")], [("y", "Seq<f32>")]):
        assert not SD.same_params([("x", "Seq < f32 >")], different)


def _cmp(tmp_path, new):
    return SD.compare(CFG, SPEC, new, tmp_path)


@needs_verus
def test_self_comparison_is_equivalent(tmp_path):
    r = _cmp(tmp_path, SPEC)
    assert r.verdict == "EQUIVALENT", r.as_dict()
    assert r.controls == {"CTL_PRE_OLD": "not detected", "CTL_POST_NEW": "not detected"}


@needs_verus
def test_welford_self_comparison_keeps_dependency_import_order(tmp_path):
    source = (ROOT / "entries/L1-035-groupnorm/spec/spec.rs").read_text(encoding="utf-8")
    result = SD.compare(CFG, source, source, tmp_path)
    assert result.verdict == "EQUIVALENT", result.as_dict()
    assert result.controls == {"CTL_PRE_OLD": "not detected", "CTL_POST_NEW": "not detected"}


@needs_verus
def test_weaker_postcondition_is_not_proved_not_weaker(tmp_path):
    # the new postcondition drops the per-cell clause: any output of the right length is accepted
    weaker = SPEC.replace("y.len() == d0 * d2 && forall|b: int, j: int|", "y.len() == d0 * d2 || forall|b: int, j: int|")
    r = _cmp(tmp_path, weaker)
    assert r.obligations["B1"] == "UNKNOWN" and r.obligations["B2"] == "PROVED"
    assert not r.not_weaker


@needs_verus
def test_narrower_precondition_is_not_proved_not_weaker(tmp_path):
    narrower = SPEC.replace("x.len() == d0 * d1 * d2\n}", "x.len() == d0 * d1 * d2 && d1 >= 1\n}")
    assert narrower != SPEC
    r = _cmp(tmp_path, narrower)
    assert r.obligations["A1"] == "UNKNOWN" and r.obligations["A2"] == "PROVED"
    assert not r.not_weaker


@needs_verus
def test_stronger_postcondition_is_not_weaker(tmp_path):
    stronger = SPEC.replace("y.len() == d0 * d2 && forall|b: int, j: int|", "y.len() == d0 * d2 && d2 == d2 && forall|b: int, j: int|")
    assert stronger != SPEC
    r = _cmp(tmp_path, stronger)
    assert r.not_weaker, r.as_dict()


@needs_verus
def test_unsatisfiable_postcondition_is_vacuous(tmp_path):
    vacuous = SPEC.replace("y.len() == d0 * d2 && forall|b: int, j: int|", "false && forall|b: int, j: int|")
    r = _cmp(tmp_path, vacuous)
    assert r.verdict == "VACUOUS" and r.controls["CTL_POST_NEW"] == "FIRED"
    assert not r.not_weaker


def test_change_request_fields(tmp_path):
    from kbv import stages as S
    from kbv.config import ConfigError
    cr = tmp_path / "cr.md"
    cr.write_text("Reason: fix the axis\nApproved-by: A. Reviewer\nDate: 2026-10-01\n", encoding="utf-8")
    assert S._change_request(cr).get("Weaker-accepted") is None
    cr.write_text("Reason: r\nApproved-by: A. Reviewer\nDate: 2026-10-01\nWeaker-accepted: the old clause was wrong\n",
                  encoding="utf-8")
    assert S._change_request(cr)["Weaker-accepted"] == "the old clause was wrong"
    cr.write_text("Reason: r\nApproved-by: claude\nDate: 2026-10-01\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        S._change_request(cr)  # an agent cannot approve
    cr.write_text("Reason: r\nDate: 2026-10-01\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        S._change_request(cr)
