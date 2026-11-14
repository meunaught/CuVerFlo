"""The evaluator correction is an explicit source patch, with no task-specific dispatch."""
import hashlib
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
from kbv import kernelbench_runtime as K
from kbv.config import ConfigError

ROOT = Path(__file__).resolve().parents[2]
SNIPPET = '''def _process_input_tensor(input, device, backend="cuda", precision=torch.float32):
    if not isinstance(input, torch.Tensor):
        return input

    # cast to the desired percision dtype for activations
    input_tensor = input.to(dtype=precision)

    # Default for all other backends and float types
    return input_tensor.to(device=device)
'''


@pytest.fixture
def cfg(tmp_path):
    source = tmp_path / '.tools/kernelbench'
    source.mkdir(parents=True)
    subprocess.run(['git', 'init', '--quiet', str(source)], check=True)
    file = source / 'src/kernelbench/eval.py'
    file.parent.mkdir(parents=True)
    file.write_text(SNIPPET.replace('\n\n', '\n    \n'))
    (source / 'untouched.txt').write_text('original contents\n')
    subprocess.run(['git', '-C', str(source), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(source), '-c', 'user.name=Regression', '-c', 'user.email=regression@example.invalid', 'commit', '--quiet', '-m', 'fixture'], check=True)
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    return SimpleNamespace(root=ROOT, tools=tmp_path / '.tools', build=tmp_path / 'build', kernelbench_commit=commit)


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch):
    monkeypatch.setattr(K, '_loaded', None)


def test_archive_uses_pin_and_only_changes_the_tensor_dtype_line(cfg):
    source = cfg.tools / 'kernelbench'
    # A dirty checkout is neither executed nor overwritten: Git objects are the source.
    path = source / 'src/kernelbench/eval.py'
    path.write_text('unrelated uncommitted work')
    runtime, protocol = K.prepare(cfg)
    patched = (runtime / 'src/kernelbench/eval.py').read_text()
    assert patched == SNIPPET.replace('\n\n', '\n    \n').replace('input.to(dtype=precision)', 'input.to(dtype=precision) if input.is_floating_point() else input')
    assert path.read_text() == 'unrelated uncommitted work'
    assert (runtime / 'untouched.txt').read_text() == 'original contents\n'
    assert protocol['upstream_commit'] == cfg.kernelbench_commit
    assert protocol['patches'][K.PATCH] == hashlib.sha256((ROOT / K.PATCH).read_bytes()).hexdigest()


def test_missing_or_wrong_pin_fails(cfg):
    cfg.kernelbench_commit = '0' * 40
    with pytest.raises(ConfigError, match='preparation failed'):
        K.prepare(cfg)


def test_preimported_evaluator_is_rejected(cfg, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'kernelbench', object())
    with pytest.raises(ConfigError, match='imported before'):
        K.evaluator(cfg)


def test_reuse_is_bound_to_the_prepared_file(cfg, monkeypatch):
    import sys
    real_prepare = K.prepare
    prepared=[]
    def prepare(c):
        value=real_prepare(c);prepared.append(value);return value
    monkeypatch.setattr(K, 'prepare', prepare)
    def imported(name):
        module=SimpleNamespace(__file__=str(prepared[-1][0]/'src/kernelbench/eval.py'),
                               eval_kernel_against_ref=object())
        monkeypatch.setitem(sys.modules, 'kernelbench.eval', module)
        return module
    monkeypatch.setattr(K.importlib, 'import_module', imported)
    first=K.evaluator(cfg)
    assert K.evaluator(cfg)==first and len(prepared)==1
    path=Path(sys.modules['kernelbench.eval'].__file__)
    path.write_bytes(path.read_bytes()+b'\n# changed\n')
    with pytest.raises(ConfigError, match='changed within'):
        K.evaluator(cfg)


def test_extra_patch_changes_are_rejected(cfg, tmp_path):
    patch=tmp_path/K.PATCH;patch.parent.mkdir(parents=True)
    patch.write_bytes((ROOT/K.PATCH).read_bytes()+b'\n-extra\n+replacement\n')
    cfg.root=tmp_path
    with pytest.raises(ConfigError, match='exactly one'):
        K.prepare(cfg)
