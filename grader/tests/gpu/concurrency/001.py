"""Launch module of kernel variant `tierb` of L1-001 (kbv.adapters.load_variant): the tiled GEMM, one block of
16 x 16 = 256 threads per 16 x 16 output tile, 2 KiB of dynamic shared memory (As and Bs), declared order
Blocked(16, Linear, Linear)."""
from __future__ import annotations

import ctypes

import numpy as np

KERNEL = "matmul_tierb"
TIER = "TierB"
ORDER = "Blocked(16, Linear, Linear)"
TS = 16
BLOCK = TS * TS
SHARED_BYTES = 2 * BLOCK * 4


def _grid(n: int) -> int:
    g = (n + TS - 1) // TS
    return g * g


def run_gpu(gpu, fn, case) -> list[np.ndarray]:
    a, b = (np.ascontiguousarray(v, dtype=np.float32) for v in case.inputs)
    n = int(a.shape[0])
    y = np.empty((n, n), np.float32)
    if n == 0:  # no output, no launch (the executable domain needs n >= 1)
        return [y]
    da, db, dy = gpu.upload_bytes(a), gpu.upload_bytes(b), gpu.alloc(n * n * 4)
    gpu.launch(fn, (_grid(n), 1, 1), (BLOCK, 1, 1), SHARED_BYTES,
               [ctypes.c_uint64(da), ctypes.c_uint64(db), ctypes.c_uint64(dy), ctypes.c_uint64(n)])
    y = gpu.download_array(dy, (n, n), np.float32)
    for p in (da, db, dy):
        gpu.free(p)
    return [y]


def run_torch_cuda(gpu, fn, args, init, module=None):
    """V1: run the verified PTX on CUDA tensors owned by PyTorch (same primary context)."""
    import torch
    a, b = (v.contiguous() for v in args)
    n = a.shape[0]
    y = torch.empty((n, n), dtype=a.dtype, device=a.device)
    if n:
        torch.cuda.synchronize()
        gpu.launch(fn, (_grid(n), 1, 1), (BLOCK, 1, 1), SHARED_BYTES,
                   [ctypes.c_uint64(a.data_ptr()), ctypes.c_uint64(b.data_ptr()), ctypes.c_uint64(y.data_ptr()),
                    ctypes.c_uint64(n)])
    return y
