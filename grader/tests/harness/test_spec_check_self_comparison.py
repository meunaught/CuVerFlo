"""An unusable specification self-comparison cannot support a passing stage."""
from types import SimpleNamespace as NS

import pytest

from kbv import adapters, stages as S


@pytest.mark.parametrize('verdict', ['EQUIVALENT', 'UNKNOWN', 'VACUOUS',
                                   'NOT_ELABORABLE', 'INCOMPARABLE_SIGNATURE', 'NOT_WEAKER'])
def test_spec_check_requires_equivalent_self_comparison(tmp_path, monkeypatch, verdict):
    monkeypatch.setattr(S, 'host_available', lambda cfg: (True, 'ok'))
    monkeypatch.setattr(S.V, 'build_base', lambda *a, **k: [])
    monkeypatch.setattr(S.EB, 'verify', lambda *a: [('spec', NS(ok=True)), ('ref', NS(ok=True))])
    monkeypatch.setattr(S.EB, 'build_host_ref', lambda *a: tmp_path / 'unused.so')
    monkeypatch.setattr(S.ctypes, 'CDLL', lambda *a: object())
    monkeypatch.setattr(adapters, 'load_adapter', lambda *a: NS(CLAIM='G2', cases=lambda suite: []))
    monkeypatch.setattr(S, 'v2b64_check', lambda *a: {'result': S.PASS, 'cases': [], 'reason': 'fixture'})
    monkeypatch.setattr(S, 'specdiff_report', lambda *a: {'self_check': {'verdict': verdict}, 'against_frozen': None})
    torch = NS(__version__='fixture', cuda=NS(get_device_name=lambda _: 'fixture'),
               backends=NS(cuda=NS(matmul=NS(allow_tf32=False)),
                           cudnn=NS(allow_tf32=False, deterministic=False, benchmark=False)))
    records = []
    result = S._spec_check_ieee(None, NS(dir=tmp_path), torch, lambda *_: None,
                               lambda cfg, entry, stage, status, details: records.append(status))
    expected = S.PASS if verdict == 'EQUIVALENT' else S.FAIL
    assert result == expected
    assert records == [expected]
