"""Float64 formula coverage must not depend on a float32 tolerance."""
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from kbv import adapters as A, stages as S, v2b64 as V64


@pytest.fixture
def diagnostic(monkeypatch, tmp_path):
    monkeypatch.setattr(V64, "build_host_ref64", lambda *args: tmp_path / "ref.so")
    monkeypatch.setattr(S.ctypes, "CDLL", lambda path: object())
    monkeypatch.setattr(A, "run_torch64_formula", lambda *args, **kwargs: [np.array([1.0])])
    entry = SimpleNamespace(id=94, dir=tmp_path)
    case = A.Case("formula-regression", [np.array([1.0], dtype=np.float32)])
    adapter = SimpleNamespace(V2B64_TOL=(1e-9, 0.0),
                              run_ref=lambda lib, c: [np.array([2.0])])
    return entry, case, adapter


def test_declared_v2b_runs_without_float32_tolerance(diagnostic):
    entry, case, adapter = diagnostic
    adapter.cases = lambda suite: [case] if suite == "v2b" else []
    result = S.v2b64_check(None, entry, adapter)
    assert result["result"] == S.FAIL
    assert [(r["suite"], r["case"]) for r in result["cases"]] == [("v2b", case.name)]


def test_host_reference_finishes_before_cuda_allocations(diagnostic, monkeypatch):
    entry, case, adapter = diagnostic
    adapter.cases = lambda suite: [case] if suite == "v2b" else []
    calls = []
    def reference(lib, c):
        calls.append(("host", c))
        return [np.array([1.0])]
    def oracle(task, directory, c, **kwargs):
        calls.append(("cuda", c))
        return [np.array([1.0])]
    adapter.run_ref = reference
    monkeypatch.setattr(A, "run_torch64_formula", oracle)
    result = S.v2b64_check(None, entry, adapter)
    assert result["result"] == S.PASS
    assert [name for name, c in calls] == ["host", "cuda"]
    assert calls[0][1] is calls[1][1]
    assert calls[0][1].inputs[0].dtype == np.float64


def test_promoted_case_releases_unneeded_original_storage(diagnostic, monkeypatch):
    entry, _, adapter = diagnostic
    originals = []
    def cases(suite):
        if suite != "v2b":
            return []
        array = np.array([1.25], dtype=np.float32)
        originals.append(weakref.ref(array))
        return [A.Case("promoted", [array], note="preserved metadata")]
    def reference(lib, c):
        assert originals[-1]() is None
        assert c.name == "promoted" and c.note == "preserved metadata"
        np.testing.assert_array_equal(c.inputs[0], np.array([1.25], dtype=np.float64))
        return [np.array([1.0])]
    adapter.cases = cases
    adapter.run_ref = reference
    result = S.v2b64_check(None, entry, adapter)
    assert result["result"] == S.PASS
    assert result["cases"][0]["case"] == "promoted"


def test_absent_optional_suite_is_explicit(diagnostic):
    entry, _, adapter = diagnostic
    def cases(suite):
        if suite == "v2b":
            raise KeyError(suite)
        return []
    adapter.cases = cases
    result = S.v2b64_check(None, entry, adapter)
    assert result["result"] == S.PASS
    assert result["not_applicable"] == ["v2b: adapter declares no suite and no float32 tolerance"]


@pytest.mark.parametrize("tolerance,missing_key", [(None, "broken-field"), ((1e-3, 0), "v2b")])
def test_missing_required_suite_or_broken_adapter_is_not_hidden(diagnostic, tolerance, missing_key):
    entry, _, adapter = diagnostic
    if tolerance is not None:
        adapter.V2B_TOL = tolerance
    def cases(suite):
        if suite == "v2b":
            raise KeyError(missing_key)
        return []
    adapter.cases = cases
    with pytest.raises(KeyError, match=missing_key):
        S.v2b64_check(None, entry, adapter)
