"""A complete gate reuses freshly verified dependencies, never entry proofs."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from kbv import commands, contracts, entrybuild as EB, stages as S
from kbv.config import Config, ConfigError


def test_device_gate_verifies_base_once_and_keeps_every_entry(tmp_path, monkeypatch):
    cfg = Config(tmp_path)
    entries = []
    for number in (1, 2):
        entry = EB.Entry(tmp_path / f'entries/L1-{number:03d}-case')
        for path in (entry.spec.root, entry.ref.root, entry.kernel.root):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('source')
        entries.append(entry)
    base = [object()]
    builds = []
    base_calls = []
    monkeypatch.setattr(commands.device, 'available', lambda cfg: (True, 'ok'))
    monkeypatch.setattr(commands, 'kernel_files', lambda cfg: [])
    monkeypatch.setattr(commands, 'code_entries', lambda cfg: entries)
    monkeypatch.setattr(commands.V, 'build_base', lambda *a, **k: base_calls.append(1) or base)
    def build(cfg, entry, *, base=None):
        builds.append((entry.id, base))
        return SimpleNamespace(ptx=Path('kernel.ptx'), bar_sync_sites=0, ok=True)
    monkeypatch.setattr(EB, 'build_device', build)
    assert commands.step_device(cfg)[0] == 'PASS'
    assert base_calls == [1]
    assert builds == [(1, base), (2, base)]


@pytest.mark.parametrize('provided', [False, True])
def test_shared_base_cannot_bypass_entry_or_caller_verification(tmp_path, monkeypatch, provided):
    cfg = Config(tmp_path)
    cfg.__dict__['data'] = {'device': {'default_sm': 'sm_70'}}
    entry = EB.Entry(tmp_path / 'entries/L1-001-case')
    base = [object()]
    calls = []
    monkeypatch.setattr(contracts, 'check', lambda *a: [])
    monkeypatch.setattr(EB.V, 'build_base', lambda *a, **k: calls.append('base') or base)
    def verify(cfg, entry, dependencies):
        assert dependencies is base
        calls.append('entry and caller')
        return [('spec', SimpleNamespace(ok=True)), ('ref', SimpleNamespace(ok=True)),
                ('kernel', SimpleNamespace(ok=True)), ('contract', SimpleNamespace(ok=False))]
    monkeypatch.setattr(EB, 'verify', verify)
    monkeypatch.setattr(EB.device, 'build_libs', lambda *a: pytest.fail('failed caller must prevent device compilation'))
    with pytest.raises(ConfigError, match='full-domain caller'):
        EB.build_device(cfg, entry, **({'base': base} if provided else {}))
    assert calls == (['entry and caller'] if provided else ['base', 'entry and caller'])


def test_acceptance_rebuild_uses_its_freshly_verified_dependencies(tmp_path, monkeypatch):
    cfg = Config(tmp_path)
    entry = EB.Entry(tmp_path / 'entries/L1-001-case')
    base = [object()]
    counts = {'spec': 1, 'ref': 2, 'kernel': 3, 'contract': 4}
    records = {
        'verify': {'result': S.PASS, 'details': {'crates': {
            name: {'verified': count, 'errors': 0} for name, count in counts.items()}}},
        'gpu_test': {'result': S.PASS, 'details': {'ptx_sha256': 'same-ptx'}},
    }
    calls = []
    monkeypatch.setattr(S, 'read_evidence', lambda e, stage: records[stage])
    monkeypatch.setattr(S.V, 'build_base', lambda *a, **k: calls.append('base') or base)
    def verify(cfg, entry, dependencies):
        assert dependencies is base
        calls.append('proof replay')
        return [(name, SimpleNamespace(ok=True, verified=count)) for name, count in counts.items()]
    monkeypatch.setattr(EB, 'verify', verify)
    monkeypatch.setattr(S.device, 'available', lambda cfg: (True, 'ok'))
    fresh_base = base
    def build(cfg, entry, *, base=None):
        assert base is fresh_base, 'acceptance must pass its freshly verified dependencies'
        calls.append('device rebuild')
        return SimpleNamespace(ptx=tmp_path / 'same.ptx')
    monkeypatch.setattr(EB, 'build_device', build)
    monkeypatch.setattr(S, '_sha', lambda path: 'same-ptx')
    reasons, blocked = [], []
    S._check_reproducible(cfg, entry, reasons, blocked)
    assert not reasons and not blocked
    assert calls == ['base', 'proof replay', 'device rebuild']
