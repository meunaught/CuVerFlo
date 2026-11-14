"""SPECDIFF must never manufacture established relations from incomplete diagnostics."""
from pathlib import Path

import pytest

from kbv import config, specdiff as SD, verus as V

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)
SPEC = """use vstd::prelude::*;
verus! {
pub open spec fn pre(x: int) -> bool { x >= 0 }
pub open spec fn post(x: int, y: int) -> bool { y == x }
}
"""


@pytest.mark.parametrize("fault", ["outside", "missing_span", "abnormal_exit"])
def test_unattributable_errors_make_every_relation_unknown(tmp_path, monkeypatch, fault):
    _, where, _ = SD.render(SPEC, SPEC)
    f = str(tmp_path / "specdiff_cmp.rs")
    errors = [V.VerusError("postcondition not satisfied", None, [(f, where["A1"] + 2)])]
    if fault == "outside":
        errors.append(V.VerusError("postcondition not satisfied", None, [(f, 8)]))
    elif fault == "missing_span":
        errors.append(V.VerusError("solver failure", None, []))
    else:
        errors = []
    r = V.VerusResult("specdiff_cmp", 1, 5, 0 if fault == "abnormal_exit" else 2, errors, "", 0)
    monkeypatch.setattr(V, "build_base", lambda *a, **k: [])
    monkeypatch.setattr(V, "run", lambda *a, **k: r)
    out = SD.compare(CFG, SPEC, SPEC, tmp_path)
    assert out.verdict == "UNKNOWN"
    assert set(out.obligations.values()) == {"UNKNOWN"}
    assert not out.not_weaker
    assert "FIRED" not in out.controls.values()


def test_partial_summary_with_no_reported_error_does_not_establish_relations(tmp_path, monkeypatch):
    r = V.VerusResult("specdiff_cmp", 1, 3, 2, [], "", 0)
    monkeypatch.setattr(V, "build_base", lambda *a, **k: [])
    monkeypatch.setattr(V, "run", lambda *a, **k: r)
    out = SD.compare(CFG, SPEC, SPEC, tmp_path)
    assert set(out.obligations.values()) == {"UNKNOWN"}
    assert out.verdict == "UNKNOWN"


def test_zero_functions_checked_cannot_fire_vacuity_controls(tmp_path, monkeypatch):
    r = V.VerusResult("specdiff_cmp", 0, 0, 0, [], "", 0)
    monkeypatch.setattr(V, "build_base", lambda *a, **k: [])
    monkeypatch.setattr(V, "run", lambda *a, **k: r)
    out = SD.compare(CFG, SPEC, SPEC, tmp_path)
    assert out.verdict == "UNKNOWN"
    assert set(out.controls.values()) == {"UNKNOWN"}
