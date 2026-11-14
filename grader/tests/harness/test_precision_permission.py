"""Whole-output precision permission must not admit elementwise mixtures."""
from types import SimpleNamespace

import numpy as np
import pytest

from kbv import adapters as A, stages as S


@pytest.mark.parametrize('kind', ['bits', 'feq', 'tol'])
def test_comparison_rejects_wrong_dtype(kind):
    good = np.array([1, 2], np.float32)
    ok, message = A.compare(kind, [good.astype(np.float64)], [good], (0, 0))
    assert not ok and 'dtype' in message


@pytest.mark.parametrize('permission,framework,expected', [
    (True, 'ieee', S.PASS), (True, 'tf32', S.PASS),
    (True, 'mixed', S.FAIL), (True, 'wrong', S.FAIL),
    (True, 'dtype', S.FAIL), (True, 'shape', S.FAIL),
    (False, 'ieee', S.PASS), (False, 'tf32', S.FAIL),
])
def test_actual_fidelity_gate_requires_complete_graph(monkeypatch, permission, framework, expected):
    # Deliberately permissive fake executable post checks isolate the harness's
    # independent comparison: those checks cannot rescue a mixed output.
    ieee = np.array([1 + 2**-11, 1 + 2**-11], np.float32)
    tf32 = np.array([1 + 2**-10, 1 + 2**-10], np.float32)
    outputs = {'ieee': ieee, 'tf32': tf32,
               'mixed': np.array([ieee[0], tf32[1]], np.float32),
               'wrong': np.array([321, 321], np.float32),
               'dtype': tf32.astype(np.float64), 'shape': tf32.reshape(1, 2)}
    case = A.Case('precision-control', [np.ones(2, np.float32)], cudnn_tf32=permission)
    adapter = SimpleNamespace(CLAIM='G2', ORDER='Linear',
        cases=lambda suite: [case] if suite == 'v2a' else [],
        run_ref=lambda lib, c: [tf32 if c.cudnn_tf32 else ieee],
        post_check=lambda *args: True, task_post_check=lambda *args: True,
        output_mutants=lambda *args: [])
    monkeypatch.setattr(S, 'host_available', lambda cfg: (True, 'available'))
    monkeypatch.setattr(S.V, 'build_base', lambda *a, **k: [])
    monkeypatch.setattr(S.EB, 'verify', lambda *a: [('spec', SimpleNamespace(ok=True)), ('ref', SimpleNamespace(ok=True))])
    monkeypatch.setattr(S.EB, 'build_host_ref', lambda *a: 'unused')
    monkeypatch.setattr(S.ctypes, 'CDLL', lambda *a: object())
    monkeypatch.setattr(A, 'load_adapter', lambda *a: adapter)
    monkeypatch.setattr(A, 'run_torch', lambda *a: [outputs[framework]])
    monkeypatch.setattr(S, 'v2b64_check', lambda *a: {'result': S.PASS, 'cases': [], 'reason': 'separate test'})
    monkeypatch.setattr(S, 'specdiff_report', lambda *a: {'self_check': {'verdict': 'EQUIVALENT'}})
    torch = SimpleNamespace(__version__='test', cuda=SimpleNamespace(get_device_name=lambda _: 'test'),
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
                                 cudnn=SimpleNamespace(allow_tf32=False)))
    records = []
    result = S._spec_check_ieee(None, SimpleNamespace(dir=None), torch, lambda *a: None,
        lambda *a: records.append(a))
    assert result == expected
    assert records[-1][3] == expected
    assert records[-1][4]['v2'][0]['result'] == expected
