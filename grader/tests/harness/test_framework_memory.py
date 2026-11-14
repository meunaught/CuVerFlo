"""Allocator limits and cleanup failures cannot turn a failed run into evidence."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from kbv import framework_memory as M, stages as S
from kbv.config import ConfigError


def cfg(**values):
    return SimpleNamespace(data={'validation': values})


def test_native_default_has_no_torch_or_allocator_requirement():
    with M.allocation_scope(cfg(), None) as report:
        assert report == {'mode': 'device'}


@pytest.mark.parametrize('values', [
    {'cuda_allocator': 'unknown'},
    {'cuda_allocator': 'managed'},
    {'cuda_allocator': 'managed', 'managed_limit_bytes': True},
    {'cuda_allocator': 'managed', 'managed_limit_bytes': -1},
    {'cuda_allocator': 'managed', 'managed_limit_bytes': 1, 'managed_host_reserve_bytes': -1},
])
def test_bad_or_unbounded_configuration_rejected(values):
    with pytest.raises(ConfigError):
        M.settings(cfg(**values))


def test_host_reserve_checked_before_cuda_or_compilation(monkeypatch):
    monkeypatch.setattr(M.sys, 'platform', 'linux')
    monkeypatch.setattr(M, 'host_available_bytes', lambda: 15)
    with pytest.raises(ConfigError, match='requires 16 available host bytes'):
        with M.allocation_scope(cfg(cuda_allocator='managed', managed_limit_bytes=10,
                                    managed_host_reserve_bytes=6), None):
            pytest.fail('scope must not start')


@pytest.mark.parametrize('failure', ['setup', 'cleanup', 'body', None])
def test_stage_records_only_successful_cleanup(monkeypatch, failure):
    reports = {}
    monkeypatch.setattr(S, '_cuda_torch', lambda cfg: object())
    monkeypatch.setattr(S, 'read_evidence', lambda e, stage: reports.get(stage))
    def write(cfg, e, stage, result, details):
        reports[stage] = {'result': result, 'details': details}
    monkeypatch.setattr(S, 'write_evidence', write)
    @contextmanager
    def scope(cfg, torch):
        if failure == 'setup':
            raise ConfigError('capability absent')
        report = {'mode': 'managed', 'peak_backing_bytes': 123}
        try:
            yield report
        finally:
            report['live_backing_bytes_after_cleanup'] = 1 if failure == 'cleanup' else 0
            if failure == 'cleanup':
                raise ConfigError('callback failure after apparent PASS')
    monkeypatch.setattr(M, 'allocation_scope', scope)
    def run(record):
        if failure == 'body':
            raise RuntimeError('CUDA execution failed')
        record(config, entry, 'spec_check', S.PASS, {'all_original_cases': True})
        return S.PASS
    config = cfg(cuda_allocator='managed', managed_limit_bytes=1024)
    entry = object()
    result = S._framework_stage(config, entry, 'spec_check', run, lambda *_: None)
    expected = S.BLOCKED if failure == 'setup' else S.FAIL if failure else S.PASS
    assert result == reports['spec_check']['result'] == expected
    if not failure:
        assert reports['spec_check']['details']['all_original_cases']
        assert reports['spec_check']['details']['cuda_memory']['live_backing_bytes_after_cleanup'] == 0
    if failure == 'cleanup':
        assert 'callback failure after apparent PASS' in reports['spec_check']['details']['reason']


def test_memory_mode_does_not_change_trial_parameters(monkeypatch):
    captured = []
    monkeypatch.setattr(S, '_framework_stage', lambda cfg, e, stage, run, log: run(None))
    monkeypatch.setattr(S, '_v1', lambda cfg, e, seeds, log, **kwargs: captured.append((cfg, e, seeds, log)))
    marker, entry, logger = object(), object(), object()
    S.v1(marker, entry, seeds=5, log=logger)
    assert captured == [(marker, entry, 5, logger)]


def test_abrupt_cleanup_cannot_leave_pass_on_disk(monkeypatch):
    reports = []
    monkeypatch.setattr(S, '_cuda_torch', lambda cfg: object())
    monkeypatch.setattr(S, 'write_evidence', lambda cfg, e, stage, result, details: reports.append(result))
    @contextmanager
    def scope(cfg, torch):
        yield {'mode': 'managed'}
        raise SystemExit('native cleanup did not finish')
    monkeypatch.setattr(M, 'allocation_scope', scope)
    config, entry = cfg(cuda_allocator='managed', managed_limit_bytes=1024), object()
    def run(record):
        record(config, entry, 'spec_check', S.PASS, {})
        assert reports == [S.BLOCKED]
        return S.PASS
    with pytest.raises(SystemExit):
        S._framework_stage(config, entry, 'spec_check', run, lambda *_: None)
    assert reports == [S.BLOCKED]


@pytest.mark.parametrize('matmul,cudnn', [(False,False),(True,False),(False,True),(True,True)])
@pytest.mark.parametrize('raises', [False,True])
def test_semantics_disables_tf32_and_restores_default_for_v1(matmul,cudnn,raises):
    mm=SimpleNamespace(allow_tf32=matmul)
    conv=SimpleNamespace(allow_tf32=cudnn)
    torch=SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=mm),cudnn=conv))
    try:
        with M.full_precision_semantics(torch):
            assert mm.allow_tf32 is False and conv.allow_tf32 is False
            if raises:
                raise RuntimeError('failed fidelity case')
    except RuntimeError:
        assert raises
    assert (mm.allow_tf32,conv.allow_tf32)==(matmul,cudnn)


def test_spec_check_applies_protocol_and_records_inside_scope(monkeypatch):
    mm=SimpleNamespace(allow_tf32=True)
    conv=SimpleNamespace(allow_tf32=True)
    torch=SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=mm),cudnn=conv))
    monkeypatch.setattr(S,'_cuda_torch',lambda cfg:torch)
    def check(cfg,e,actual,log,record):
        assert actual is torch
        assert mm.allow_tf32 is False and conv.allow_tf32 is False
        return S.PASS
    monkeypatch.setattr(S,'_spec_check_ieee',check)
    assert S._spec_check(object(),object(),lambda *_:None)==S.PASS
    assert mm.allow_tf32 is True and conv.allow_tf32 is True
