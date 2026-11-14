"""Reproduction audits recorded claims without pretending incomplete drafts passed."""
import json
from pathlib import Path

import pytest

from kbv import config, entrybuild, stages as S


def fixture(tmp_path, monkeypatch, status='IN-PROGRESS', result=S.SKIP):
    e = entrybuild.Entry(tmp_path / 'entries/L1-999-draft')
    e.spec.root.parent.mkdir(parents=True)
    e.spec.root.write_text('draft spec')
    (e.dir / 'manifest.toml').write_text(f'[status]\nvalue="{status}"\nclaims=[]\n')
    (e.dir / 'evidence').mkdir()
    for stage in ('verify', 'mutation'):
        if result is not None:
            (e.dir / f'evidence/{stage}.json').write_text(json.dumps(
                {'stage': stage, 'result': result, 'sources': {}, 'details': {}}))
    monkeypatch.setattr(S.EB, 'entries', lambda cfg: [e])
    monkeypatch.setattr(S, 'stale', lambda *args: False)
    return config.Config(tmp_path), e


def test_spec_only_draft_has_no_proof_or_mutation_claim(tmp_path, monkeypatch):
    cfg, e = fixture(tmp_path, monkeypatch)
    for name in ('run_verify', 'mutate'):
        monkeypatch.setattr(S, name, lambda *a, **k: pytest.fail('draft has no kernel or passing claim'))
    messages = []
    assert S.rederive(cfg, proof_only=True, log=messages.append)
    assert any('SKIP' in message and 'no passing claim' in message for message in messages)
    assert not e.kernel.root.exists()
    assert S.read_evidence(e, 'verify')['result'] == S.SKIP


@pytest.mark.parametrize('result', [None, S.SKIP, S.FAIL, S.BLOCKED])
def test_accepted_entry_cannot_omit_a_passing_claim(tmp_path, monkeypatch, result):
    cfg, e = fixture(tmp_path, monkeypatch, 'ACCEPTED', result)
    monkeypatch.setattr(S, 'run_verify', lambda *a, **k: pytest.fail('missing accepted evidence'))
    monkeypatch.setattr(S, 'mutate', lambda *a, **k: pytest.fail('missing accepted evidence'))
    assert not S.rederive(cfg, proof_only=True, log=lambda *_: None)


@pytest.mark.parametrize('result', [S.PASS, S.SKIP])
def test_stale_claim_never_reproduces(tmp_path, monkeypatch, result):
    cfg, e = fixture(tmp_path, monkeypatch, result=result)
    monkeypatch.setattr(S, 'stale', lambda *args: True)
    monkeypatch.setattr(S, 'run_verify', lambda *a, **k: pytest.fail('stale evidence'))
    monkeypatch.setattr(S, 'mutate', lambda *a, **k: pytest.fail('stale evidence'))
    assert not S.rederive(cfg, proof_only=True, log=lambda *_: None)


def test_failure_restores_original_evidence_and_continues(tmp_path, monkeypatch):
    cfg, e = fixture(tmp_path, monkeypatch, result=S.PASS)
    original = (e.dir / 'evidence/verify.json').read_bytes()
    calls = []
    def fail(cfg, e, log):
        (e.dir / 'evidence/verify.json').write_text('interrupted write')
        raise RuntimeError('verification interrupted')
    def mutation(cfg, e, log):
        calls.append('mutation')
    monkeypatch.setattr(S, 'run_verify', fail)
    monkeypatch.setattr(S, 'mutate', mutation)
    assert not S.rederive(cfg, proof_only=True, log=lambda *_: None)
    assert (e.dir / 'evidence/verify.json').read_bytes() == original
    assert calls == ['mutation']
