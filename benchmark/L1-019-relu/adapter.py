"""Harness adapter for L1-019 ReLU (see harness/kbv/adapters.py for the contract)."""
from __future__ import annotations

import ctypes

import numpy as np

from kbv.adapters import Case, ptr

CLAIM = "G2E"
V2B64_NA = "no floating-point arithmetic; every V2 probe compares bitwise at float32"  # semantics.md section 7
KERNEL = "relu_kernel"
EXHAUSTIVE_UNARY = True
BLOCK = 256

SPECIAL_BITS = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
                0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
                0x7FC00000, 0xFFC00000, 0x7FC00001, 0xFFC12345, 0x7F800001, 0xFF800001]


def _f32(bits_list) -> np.ndarray:
    return np.array(bits_list, dtype=np.uint32).view(np.float32)


def cases(suite: str) -> list[Case]:
    rng = np.random.default_rng(19)
    if suite == "v2a":
        # exact probes: ReLU performs no arithmetic, so every input is an exact probe
        return [Case("uniform[-1,1)", [rng.uniform(-1, 1, (64, 257)).astype(np.float32)]),
                Case("wide-range", [(rng.standard_normal(4099) * 1e30).astype(np.float32)]),
                Case("original-distribution", [rng.random((8, 1024), dtype=np.float32)])]
    if suite == "v2c":
        return [Case("minus-zero", [_f32([0x80000000])], note="torch.relu(-0.0): sign of the result"),
                Case("plus-zero", [_f32([0x00000000])]),
                Case("nan-payloads", [_f32([0x7FC00000, 0xFFC00000, 0x7FC00001, 0xFFC12345, 0x7F800001, 0xFF800001])],
                     note="NaN sign and payload preserved?"),
                Case("infinities", [_f32([0x7F800000, 0xFF800000])]),
                Case("subnormals", [_f32([0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF])])]
    if suite == "stress":
        return [Case("specials", [_f32(SPECIAL_BITS)]),
                Case("n=1", [_f32([0xBF800000])]),
                Case("n=257", [rng.standard_normal(257).astype(np.float32)]),
                Case("n=2^20+7", [rng.standard_normal((1 << 20) + 7).astype(np.float32)]),
                Case("2d", [rng.standard_normal((33, 65)).astype(np.float32)])]
    raise KeyError(suite)


def exhaustive_case(start: int, count: int) -> Case:
    return Case(f"bits[{start:#x}..{start + count:#x})", [np.arange(start, start + count, dtype=np.uint64).astype(np.uint32).view(np.float32)])


def run_ref(lib, case: Case) -> list[np.ndarray]:
    x = np.ascontiguousarray(case.inputs[0], dtype=np.float32)
    y = np.empty_like(x)
    rc = lib.kbv_ref(ptr(x), ptr(y), ctypes.c_uint64(x.size))
    assert rc == 0
    return [y]


def run_gpu(gpu, fn, case: Case) -> list[np.ndarray]:
    x = np.ascontiguousarray(case.inputs[0], dtype=np.float32)
    n = x.size
    dx, dy = gpu.upload_bytes(x), gpu.alloc(max(n, 1) * 4)
    grid = max(1, (n + BLOCK - 1) // BLOCK)
    gpu.launch(fn, (grid, 1, 1), (BLOCK, 1, 1), 0, [ctypes.c_uint64(dx), ctypes.c_uint64(dy), ctypes.c_uint64(n)])
    y = gpu.download_array(dy, x.shape, np.float32)
    gpu.free(dx)
    gpu.free(dy)
    return [y]


def post_check(lib, case: Case, outputs) -> bool:
    x = np.ascontiguousarray(case.inputs[0], dtype=np.float32)
    y = np.ascontiguousarray(outputs[0], dtype=np.float32)
    if y.shape != x.shape:
        return False
    return lib.kbv_post_check(ptr(x), ptr(y), ctypes.c_uint64(x.size)) == 1


def run_torch_cuda(gpu, fn, args, init, module=None):
    """V1: run the verified PTX on CUDA tensors owned by PyTorch (same primary context)."""
    import torch
    (x,) = args
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    grid = max(1, (n + BLOCK - 1) // BLOCK)
    torch.cuda.synchronize()
    gpu.launch(fn, (grid, 1, 1), (BLOCK, 1, 1), 0, [ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(y.data_ptr()), ctypes.c_uint64(n)])
    return y
