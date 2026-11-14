"""Build an explicitly patched evaluator from immutable pinned upstream Git objects.

The upstream checkout and task sources are never edited. The correction preserves
discrete input dtypes for every task and leaves shapes, values, comparisons and
tolerances unchanged. Every V1 run records the patch hash.
"""
from __future__ import annotations

import hashlib
import importlib
import io
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from .config import ConfigError

PATCH = 'toolchain/patches/kernelbench-discrete-input-dtypes.patch'
PROTOCOL = 'kernelbench-discrete-dtypes-v1'
_loaded = None


def _git(root, *args):
    p = subprocess.run(['git', '-C', str(root), *args], capture_output=True)
    if p.returncode:
        raise ConfigError('KernelBench source preparation failed: ' + p.stderr.decode(errors='replace')[-2000:])
    return p.stdout


def fetch(cfg):
    source = cfg.tools / 'kernelbench'
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(['git', 'clone', '--no-checkout', cfg.kernelbench_repo, str(source)], capture_output=True)
        if p.returncode:
            raise ConfigError('KernelBench clone failed: ' + p.stderr.decode(errors='replace')[-2000:])
    # Fetch the exact pin; never reset or edit a user's source checkout.
    _git(source, 'fetch', '--depth=1', 'origin', cfg.kernelbench_commit)
    return source


def prepare(cfg):
    source = cfg.tools / 'kernelbench'
    if not source.is_dir():
        raise ConfigError('pinned KernelBench sources missing; run kbv toolchain kernelbench')
    revision = _git(source, 'rev-parse', cfg.kernelbench_commit + '^{commit}').decode().strip()
    if revision != cfg.kernelbench_commit:
        raise ConfigError('KernelBench commit differs from kbv.toml')
    patch = cfg.root / PATCH
    patch_bytes = patch.read_bytes()
    archive = _git(source, 'archive', '--format=tar', revision)
    parent = cfg.build / 'kernelbench-runtime'
    parent.mkdir(parents=True, exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix=revision[:12] + '-', dir=parent))
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for m in tar.getmembers():
            if not (m.isfile() or m.isdir()) or not (runtime / m.name).resolve().is_relative_to(runtime.resolve()):
                raise ConfigError('unsafe path or link in KernelBench source archive')
        tar.extractall(runtime, filter='data')
    original = (runtime / 'src/kernelbench/eval.py').read_bytes()
    # This protocol supports exactly one line replacement. Replay that hunk
    # directly so upstream CRLF/trailing whitespace is preserved byte-for-byte;
    # no general patch engine, imports or in-memory function substitution.
    patch_lines = patch_bytes.splitlines()
    removed = [x[1:] for x in patch_lines if x.startswith(b'-') and not x.startswith(b'---')]
    added = [x[1:] for x in patch_lines if x.startswith(b'+') and not x.startswith(b'+++')]
    if len(removed) != 1 or len(added) != 1 or original.count(removed[0]) != 1:
        raise ConfigError('KernelBench correction must replace exactly one unique source line')
    patched = original.replace(removed[0], added[0])
    before = b'input_tensor = input.to(dtype=precision)'
    after = before + b' if input.is_floating_point() else input'
    if original.count(before) != 1 or patched != original.replace(before, after):
        raise ConfigError('KernelBench patch changed more than discrete input dtype preservation')
    (runtime / 'src/kernelbench/eval.py').write_bytes(patched)
    return runtime, {'name': PROTOCOL, 'upstream_commit': revision,
                     'patches': {PATCH: hashlib.sha256(patch_bytes).hexdigest()},
                     'evaluator_sha256': hashlib.sha256(patched).hexdigest()}


def evaluator(cfg):
    global _loaded
    identity = (cfg.root.resolve(), cfg.kernelbench_commit,
                hashlib.sha256((cfg.root / PATCH).read_bytes()).hexdigest())
    if _loaded is not None:
        old_identity, module, protocol, path = _loaded
        if (identity != old_identity or sys.modules.get('kernelbench.eval') is not module
                or Path(module.__file__).resolve() != path
                or hashlib.sha256(path.read_bytes()).hexdigest() != protocol['evaluator_sha256']):
            raise ConfigError('prepared KernelBench evaluator changed within this process')
        return module.eval_kernel_against_ref, protocol
    if 'kernelbench' in sys.modules:
        raise ConfigError('KernelBench was imported before the recorded evaluator was prepared')
    runtime, protocol = prepare(cfg)
    sys.path.insert(0, str(runtime / 'src'))
    module = importlib.import_module('kernelbench.eval')
    if Path(module.__file__).resolve() != (runtime / 'src/kernelbench/eval.py').resolve():
        raise ConfigError('loaded KernelBench evaluator differs from the prepared source')
    _loaded = identity, module, protocol, Path(module.__file__).resolve()
    return module.eval_kernel_against_ref, protocol
