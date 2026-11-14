"""Scoped host-backed CUDA storage; tensor operations and comparisons stay on CUDA.

The allocation scope changes storage residency only. Separate V2 math scopes
pin documented reproducibility settings and restore them on exit. V1 retains
the upstream operators, shapes, seeds, dtypes, backend defaults and comparison.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import gc
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .config import ConfigError
from .toolchain import rustc_cmd


@contextmanager
def full_precision_semantics(torch):
    """Reproducible V2 protocol; restore every caller setting before V1."""
    matmul = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    previous = (matmul.allow_tf32, cudnn.allow_tf32, getattr(cudnn, 'deterministic', False), getattr(cudnn, 'benchmark', False))
    try:
        cudnn.deterministic = False
        cudnn.benchmark = False
        matmul.allow_tf32 = False
        cudnn.allow_tf32 = False
        yield
    finally:
        matmul.allow_tf32, cudnn.allow_tf32, cudnn.deterministic, cudnn.benchmark = previous


@contextmanager
def case_math_settings(torch, cudnn_tf32, cudnn_deterministic=False):
    if type(cudnn_tf32) is not bool or type(cudnn_deterministic) is not bool:
        raise ConfigError('case cudnn_tf32 state must be a boolean')
    mm, conv = torch.backends.cuda.matmul, torch.backends.cudnn
    old = mm.allow_tf32, conv.allow_tf32, getattr(conv, 'deterministic', False), getattr(conv, 'benchmark', False)
    try:
        mm.allow_tf32, conv.allow_tf32, conv.deterministic, conv.benchmark = False, cudnn_tf32, cudnn_deterministic, False
        yield
    finally:
        mm.allow_tf32, conv.allow_tf32, conv.deterministic, conv.benchmark = old


def settings(cfg):
    data = cfg.data.get('validation', {})
    mode = data.get('cuda_allocator', 'device')
    if mode not in ('device', 'managed'):
        raise ConfigError('validation.cuda_allocator must be device or managed')
    limit = data.get('managed_limit_bytes', 0)
    reserve = data.get('managed_host_reserve_bytes', 0)
    if mode == 'managed' and (type(limit) is not int or type(reserve) is not int or limit <= 0 or reserve < 0):
        raise ConfigError('managed CUDA storage needs a positive byte limit and nonnegative host reserve')
    return mode, limit, reserve


def host_available_bytes():
    try:
        fields = {line.split(':')[0]: int(line.split()[1]) * 1024
                  for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')}
        return fields['MemAvailable']
    except (OSError, ValueError, KeyError) as exc:
        raise ConfigError('managed CUDA storage requires Linux MemAvailable accounting') from exc


def _runtime_library(torch):
    # Read the runtime already loaded by the pinned torch build, not an ambient
    # toolkit installation or a recursively discovered unrelated CUDA library.
    paths = {Path(line.split()[-1]) for line in Path('/proc/self/maps').read_text().splitlines()
             if '/' in line and Path(line.split()[-1]).name.startswith('libcudart.so.')}
    if len(paths) != 1:
        raise ConfigError(f'expected one loaded CUDA runtime, found {len(paths)}')
    return paths.pop().resolve()


def _build(cfg, runtime):
    source = cfg.root / 'harness/kbv/managed_allocator.rs'
    src = source.read_bytes()
    command = rustc_cmd(cfg.rust_toolchain_version)
    version = subprocess.run([*command, '--version'], capture_output=True, text=True, check=True).stdout.strip()
    if not version.startswith('rustc ' + cfg.rust_toolchain_version + ' '):
        raise ConfigError('managed allocator compiler differs from the pinned Rust version')
    runtime_hash = hashlib.sha256(runtime.read_bytes()).hexdigest()
    identity = hashlib.sha256(src + version.encode() + runtime_hash.encode()).hexdigest()
    parent = cfg.build / 'managed-allocator'
    parent.mkdir(parents=True, exist_ok=True)
    # Rebuild from the bound source for each process. Never execute an unchecked
    # cached .so supplied by an earlier run.
    directory = Path(tempfile.mkdtemp(prefix=identity[:16] + '-', dir=parent))
    output = directory / 'libkbv_managed.so'
    p = subprocess.run([*command, '--edition=2024', '--crate-type=cdylib', str(source), '-o', str(output),
                        '-C', 'opt-level=2', '-L', str(runtime.parent), '-l', 'dylib:+verbatim=' + runtime.name,
                        '-C', 'link-arg=-Wl,-rpath,' + str(runtime.parent)], capture_output=True, text=True)
    if p.returncode:
        raise ConfigError('managed allocator host compilation failed: ' + p.stderr[-2000:])
    return output, {'source_sha256': hashlib.sha256(src).hexdigest(), 'compiler': version,
                    'cuda_runtime_sha256': runtime_hash, 'library_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}


@contextmanager
def allocation_scope(cfg, torch):
    mode, limit, reserve = settings(cfg)
    report = {'mode': mode}
    if mode == 'device':
        yield report
        return
    if not sys.platform.startswith('linux'):
        raise ConfigError('managed CUDA validation currently requires Linux')
    available = host_available_bytes()
    if available < limit + reserve:
        raise ConfigError(f'managed CUDA storage requires {limit + reserve} available host bytes; found {available}')
    torch.cuda.init()
    runtime_path = _runtime_library(torch)
    runtime = ctypes.CDLL(str(runtime_path))
    capabilities = {}
    for name, number in (('managed_memory', 83), ('concurrent_managed_access', 89)):
        value = ctypes.c_int()
        code = runtime.cudaDeviceGetAttribute(ctypes.byref(value), number, torch.cuda.current_device())
        if code != 0 or value.value != 1:
            raise ConfigError(f'CUDA device does not support {name} (status {code}, value {value.value})')
        capabilities[name] = True
    library, identity = _build(cfg, runtime_path)
    # Failure tracebacks can retain tensors beyond scope cleanup. Keep the
    # callback text mapped until process exit even on those failing paths.
    api = ctypes.CDLL(str(library), mode=os.RTLD_LOCAL | os.RTLD_NODELETE)
    api.kbv_managed_begin.argtypes = [ctypes.c_size_t]
    api.kbv_managed_begin.restype = ctypes.c_int
    api.kbv_managed_live.restype = ctypes.c_size_t
    api.kbv_managed_peak.restype = ctypes.c_size_t
    api.kbv_managed_error.restype = ctypes.c_int
    if api.kbv_managed_begin(limit) != 0:
        raise ConfigError('managed CUDA allocator could not begin an empty bounded scope')
    allocator = torch.cuda.memory.CUDAPluggableAllocator(str(library), 'kbv_managed_alloc', 'kbv_managed_free')
    pool = torch.cuda.MemPool(allocator.allocator())
    report.update(identity, capabilities=capabilities, limit_bytes=limit, host_reserve_bytes=reserve,
                  initial_host_available_bytes=available, device_capacity_bytes=torch.cuda.get_device_properties(0).total_memory,
                  paging='CUDA managed global attachment; GPU operations unchanged', performance_measured=False)
    try:
        with torch.cuda.use_mem_pool(pool):
            yield report
            torch.cuda.synchronize()
    finally:
        # Destroy the pool while its callback library and CUDA runtime remain
        # loaded. Interpreter-shutdown destruction can call unloaded code.
        torch.cuda.synchronize()
        # Pinned PyTorch retains cuBLAS handle/stream workspaces independently
        # of tensor locals. Release them after execution, before pool deletion.
        # This changes cache lifetime only, never an operation's workspace.
        torch._C._cuda_clearCublasWorkspaces()
        report['cublas_workspaces_released_after_execution'] = True
        gc.collect()
        del pool
        gc.collect()
        report.update(peak_backing_bytes=api.kbv_managed_peak(), live_backing_bytes_after_cleanup=api.kbv_managed_live(),
                      cuda_allocator_error=api.kbv_managed_error())
        if report['cuda_allocator_error'] or report['live_backing_bytes_after_cleanup']:
            raise ConfigError('managed CUDA allocator failed cleanup: ' + str(report))
