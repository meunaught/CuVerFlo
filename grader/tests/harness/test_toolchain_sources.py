"""Source and CPU pins must follow the selected toolchain, not mutable defaults."""
import io
import json
import tarfile
from pathlib import Path

import pytest

from kbv.config import Config, ConfigError
from kbv import toolchain as T


def cfg_at(root):
    cfg = Config(root)
    cfg.__dict__['data'] = {
        'verus': {'release': 'pinned', 'source': {'commit': 'old', 'tree_sha256': 'old'},
                  'candidate': {'release': 'candidate', 'default_sm': 'sm_80', 'native_sm': 'sm_70',
                                'source': {'commit': 'new', 'tree_sha256': 'new'}}},
        'device': {'default_sm': 'sm_70', 'native_sm': 'sm_70'},
    }
    return cfg


def test_cpu_override_is_not_mistaken_for_compiler_default(tmp_path, monkeypatch):
    cfg = cfg_at(tmp_path)
    monkeypatch.setenv('KBV_SM', 'sm_86')
    assert T.device_cpu_args(cfg, cfg.default_sm) == ['-C', 'target-cpu=sm_86']
    assert T.device_cpu_args(cfg, 'sm_70') == []


def test_candidate_cpu_is_not_mistaken_for_compiler_default(tmp_path, monkeypatch):
    cfg = cfg_at(tmp_path)
    monkeypatch.setenv('KBV_TOOLCHAIN', 'candidate')
    monkeypatch.delenv('KBV_SM', raising=False)
    assert T.device_cpu_args(cfg, cfg.default_sm) == ['-C', 'target-cpu=sm_80']


def source_fixture(tmp_path, monkeypatch):
    cfg = cfg_at(tmp_path)
    monkeypatch.setenv('KBV_TOOLCHAIN', 'candidate')
    root = tmp_path / 'fixture' / 'verus-new' / 'source'
    (root / 'vstd').mkdir(parents=True)
    (root / 'builtin/src').mkdir(parents=True)
    (root / 'vstd/vstd.rs').write_text('candidate vstd')
    (root / 'builtin/src/lib.rs').write_text('candidate builtin')
    cfg.data['verus']['candidate']['source']['tree_sha256'] = T.source_tree_sha256(root, ['vstd', 'builtin'])
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as archive:
        archive.add(root.parent, arcname='verus-new')
    requests = []
    def download(url):
        requests.append(url)
        return io.BytesIO(buf.getvalue())
    monkeypatch.setattr(T.urllib.request, 'urlopen', download)
    dest = tmp_path / 'release'
    dest.mkdir()
    (dest / 'version.json').write_text(json.dumps({'verus': {'version': 'candidate', 'toolchain': 'test'}}))
    return cfg, T.Verus(dest), requests


def test_source_fetch_uses_candidate_pin_and_checks_cached_tree(tmp_path, monkeypatch):
    cfg, verus, requests = source_fixture(tmp_path, monkeypatch)
    T.fetch_verus_sources(cfg, verus, log=lambda *_: None)
    assert requests == [T.VERUS_SOURCE_URL.format(commit='new')]
    assert (verus.dir / 'builtin/src/lib.rs').read_text() == 'candidate builtin'
    T.fetch_verus_sources(cfg, verus, log=lambda *_: None)
    assert len(requests) == 1
    (verus.dir / 'builtin/src/lib.rs').write_text('different code')
    with pytest.raises(ConfigError, match='source tree hash mismatch'):
        T.fetch_verus_sources(cfg, verus)


def test_wrong_source_hash_never_installs_sources(tmp_path, monkeypatch):
    cfg, verus, requests = source_fixture(tmp_path, monkeypatch)
    cfg.data['verus']['candidate']['source']['tree_sha256'] = 'wrong'
    with pytest.raises(ConfigError, match='source tree hash mismatch'):
        T.fetch_verus_sources(cfg, verus, log=lambda *_: None)
    assert not (verus.dir / 'vstd').exists()
    assert not (verus.dir / 'builtin').exists()
