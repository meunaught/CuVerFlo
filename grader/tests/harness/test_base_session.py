"""A regeneration may reuse only dependencies verified in its live process."""
from types import SimpleNamespace

import pytest

from kbv import verus as V
from kbv.config import Config, ConfigError


@pytest.fixture
def setup(tmp_path, monkeypatch):
    cfg = Config(tmp_path)
    cfg.__dict__['data'] = {'libs': {'order': []}, 'verus': {'release': 'test'}}
    cfg.gpu_model_src.parent.mkdir(parents=True)
    cfg.gpu_model_src.write_text('model')
    (tmp_path / 'kbv.toml').write_text('pins')
    (tmp_path / 'TCB.toml').write_text('tcb')
    exe = tmp_path / 'verus'
    exe.write_text('verifier')
    monkeypatch.setattr(V, 'require_verus', lambda cfg: SimpleNamespace(
        exe=exe, version='test', rust_toolchain='test'))
    calls = []
    def run(cfg, crate, deps, **kwargs):
        calls.append(crate.name)
        cfg.verus_build.mkdir(parents=True, exist_ok=True)
        for path in (cfg.verus_build / (crate.name + '.vir'),
                     cfg.verus_build / ('lib' + crate.name + '.rlib')):
            path.write_text('fresh export')
        return SimpleNamespace(ok=True, verified=1, errors=0, seconds=0)
    monkeypatch.setattr(V, 'run', run)
    return cfg, calls, exe


def test_session_verifies_once_but_new_session_verifies_again(setup):
    cfg, calls, _ = setup
    with V.base_session(cfg):
        first = V.build_base(cfg)
        first.clear()  # Callers cannot mutate the session's dependency list.
        assert len(V.build_base(cfg)) == 1
    with V.base_session(cfg):
        assert len(V.build_base(cfg)) == 1
    V.build_base(cfg)  # Standalone builds remain fresh.
    assert calls == ['gpu_model'] * 3


@pytest.mark.parametrize('changed', ['source', 'added_source', 'pins', 'export', 'missing_export', 'verifier'])
def test_session_rejects_changed_inputs_or_exports(setup, changed):
    cfg, calls, exe = setup
    with V.base_session(cfg):
        V.build_base(cfg)
        paths = {'source': cfg.gpu_model_src,
                 'added_source': cfg.gpu_model_src.parent / 'new.rs',
                 'pins': cfg.root / 'kbv.toml',
                 'export': cfg.verus_build / 'gpu_model.vir',
                 'missing_export': cfg.verus_build / 'libgpu_model.rlib',
                 'verifier': exe}
        if changed == 'missing_export':
            paths[changed].unlink()
        else:
            paths[changed].write_text('changed')
        with pytest.raises(ConfigError, match='changed'):
            V.build_base(cfg)
    assert calls == ['gpu_model']


def test_failed_verification_is_never_reused(setup, monkeypatch):
    cfg, _, _ = setup
    original = V.run
    with V.base_session(cfg):
        monkeypatch.setattr(V, 'run', lambda *a, **k: SimpleNamespace(
            ok=False, verified=0, errors=1, seconds=0, returncode=1, output='bad model'))
        with pytest.raises(RuntimeError, match='failed verification'):
            V.build_base(cfg)
        monkeypatch.setattr(V, 'run', original)
        assert len(V.build_base(cfg)) == 1


def test_session_cannot_cross_build_namespaces(setup, monkeypatch):
    cfg, _, _ = setup
    with V.base_session(cfg):
        V.build_base(cfg)
        monkeypatch.setenv('KBV_TOOLCHAIN', 'candidate')
        with pytest.raises(ConfigError, match='changed'):
            V.build_base(cfg)


def test_changes_during_verification_cannot_enter_session(setup, monkeypatch):
    cfg, _, _ = setup
    original = V.run
    def changing_run(*args, **kwargs):
        result = original(*args, **kwargs)
        cfg.gpu_model_src.write_text('changed while checking')
        return result
    monkeypatch.setattr(V, 'run', changing_run)
    with V.base_session(cfg), pytest.raises(ConfigError, match='during verification'):
        V.build_base(cfg)
    monkeypatch.setattr(V, 'run', original)
    assert len(V.build_base(cfg)) == 1


@pytest.mark.parametrize('command', ['regenerate', 'rederive'])
def test_batch_command_owns_and_releases_its_session(setup, monkeypatch, command):
    from kbv import stages
    cfg, calls, _ = setup
    def regenerate(cfg, *args, **kwargs):
        V.build_base(cfg)
        V.build_base(cfg)
        raise RuntimeError('interrupted gate')
    monkeypatch.setattr(stages, '_' + command, regenerate)
    with pytest.raises(RuntimeError, match='interrupted gate'):
        getattr(stages, command)(cfg)
    V.build_base(cfg)
    assert calls == ['gpu_model', 'gpu_model']
