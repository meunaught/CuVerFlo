"""Launch module of kernel variant `tierb` of L1-047 (kbv.adapters.load_variant): one block of 256 threads per
output cell, 1 KiB of dynamic shared memory, declared order TwoLevel(256)."""
from __future__ import annotations

import ctypes

import numpy as np

KERNEL = "sum_dim1_tierb"
TIER = "TierB"
ORDER = "TwoLevel(256)"
BLOCK = 256
SHARED_BYTES = BLOCK * 4


def run_gpu(gpu, fn, case) -> list[np.ndarray]:
    x = np.ascontiguousarray(case.inputs[0], dtype=np.float32)
    d0, d1, d2 = (int(d) for d in x.shape)
    n = d0 * d2
    y = np.empty((d0, 1, d2), np.float32)
    if n == 0:  # no output cell, no launch (the executable domain needs gridDim.x >= 1)
        return [y]
    dx, dy = gpu.upload_bytes(x) if x.size else gpu.alloc(4), gpu.alloc(n * 4)
    gpu.launch(fn, (n, 1, 1), (BLOCK, 1, 1), SHARED_BYTES,
               [ctypes.c_uint64(dx), ctypes.c_uint64(dy), ctypes.c_uint64(d0), ctypes.c_uint64(d1), ctypes.c_uint64(d2)])
    y = gpu.download_array(dy, (d0, 1, d2), np.float32)
    gpu.free(dx)
    gpu.free(dy)
    return [y]


def run_torch_cuda(gpu, fn, args, init, module=None):
    """V1: run the verified PTX on CUDA tensors owned by PyTorch (same primary context)."""
    import torch
    (x,) = args
    x = x.contiguous()
    d0, d1, d2 = x.shape
    y = torch.empty((d0, 1, d2), dtype=x.dtype, device=x.device)
    n = d0 * d2
    if n:
        torch.cuda.synchronize()
        gpu.launch(fn, (n, 1, 1), (BLOCK, 1, 1), SHARED_BYTES,
                   [ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(y.data_ptr()), ctypes.c_uint64(d0),
                    ctypes.c_uint64(d1), ctypes.c_uint64(d2)])
    return y
