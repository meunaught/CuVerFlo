"""Harness adapter for L1-047 sum over dim 1 (see harness/kbv/adapters.py for the contract)."""
from __future__ import annotations

import ctypes

import numpy as np

from kbv.adapters import Case, generic_output_mutants, order_code, ptr

CLAIM = "G2"
KERNEL = "sum_dim1_kernel"
ORDER = "Linear"   # the kernel's declared order (kbv_orders::Order; kbv.adapters.order_code)
V2B64_TOL = (1e-9, 0.0)  # V2b-f64: the float64 twin against PyTorch float64; semantics.md section 7
BLOCK = 256
INIT = [1]         # get_init_inputs(): reduce_dim = 1

SPECIAL_BITS = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
                0x7FC00000, 0xFFC12345, 0x3F800000, 0xBF800000]


def _f32(bits_list) -> np.ndarray:
    return np.array(bits_list, dtype=np.uint32).view(np.float32)


def _c(name, x, note=""):
    return Case(name, [np.ascontiguousarray(x, dtype=np.float32)], init=INIT, note=note)


def cases(suite: str) -> list[Case]:
    rng = np.random.default_rng(47)
    if suite == "v2a":
        # exact probes: |x| <= 2^10 integers (or multiples of 2^-8 in [0, 1)) with d1 <= 2^12, so every partial
        # sum is exact in float32 and every order gives the same bits
        ints = lambda *s: rng.integers(-1024, 1025, s).astype(np.float32)
        return [_c("ints(4,256,7)", ints(4, 256, 7)),
                _c("ints(2,4096,3)", ints(2, 4096, 3)),
                _c("ints(5,1,9)", ints(5, 1, 9)),
                _c("ints(3,257,1)", ints(3, 257, 1)),
                _c("ints(1,3,4095)", ints(1, 3, 4095)),
                _c("dyadic[0,1)(8,1024,5)", (rng.integers(0, 256, (8, 1024, 5)) / 256).astype(np.float32),
                   note="original distribution U[0,1), quantised to multiples of 2^-8")]
    if suite == "v2c":
        return [_c("minus-zero-column", _f32([0x80000000, 0x80000000]).reshape(1, 2, 1),
                   note="sum([-0.0, -0.0]): +0.0 means a +0.0 initial accumulator"),
                _c("single-minus-zero", _f32([0x80000000]).reshape(1, 1, 1), note="sum([-0.0])"),
                _c("inf-minus-inf", _f32([0x7F800000, 0xFF800000]).reshape(1, 2, 1), note="inf + -inf is NaN"),
                _c("inf-plus-finite", _f32([0x7F800000, 0x3F800000, 0xBF800000]).reshape(1, 3, 1)),
                _c("nan-propagates", _f32([0x3F800000, 0x7FC00001, 0x3F800000]).reshape(1, 3, 1)),
                _c("empty-axis", np.zeros((2, 0, 3), np.float32), note="d1 = 0 gives +0.0"),
                _c("keepdim-shape", rng.integers(-8, 9, (2, 3, 4)).astype(np.float32), note="output [d0, 1, d2]")]
    if suite == "stress":
        out = [_c(f"normal(3,{d1},5)", rng.standard_normal((3, d1, 5)).astype(np.float32))
               for d1 in (1, 3, 255, 256, 257, 4097)]
        out += [_c("specials(4,64,9)", _f32(rng.choice(SPECIAL_BITS, (4, 64, 9)))),
                _c("wide(2,300,33)", (rng.standard_normal((2, 300, 33)) * 1e36).astype(np.float32)),
                _c("d2=1(7,1000,1)", rng.standard_normal((7, 1000, 1)).astype(np.float32)),
                _c("uniform(8,1024,1023)", rng.random((8, 1024, 1023), dtype=np.float32)),
                _c("empty-axis(2,0,3)", np.zeros((2, 0, 3), np.float32))]
        return out
    raise KeyError(suite)


def _dims(case: Case):
    x = case.inputs[0]
    assert x.ndim == 3
    return x, tuple(int(d) for d in x.shape)


def run_ref(lib, case: Case, order: str = ORDER) -> list[np.ndarray]:
    code = order_code(order)
    x, (d0, d1, d2) = _dims(case)
    y = np.empty((d0, 1, d2), x.dtype)
    rc = lib.kbv_ref(ptr(x), ptr(y), ctypes.c_uint64(d0), ctypes.c_uint64(d1), ctypes.c_uint64(d2), ptr(code))
    assert rc == 0, rc
    return [y]


def run_gpu(gpu, fn, case: Case) -> list[np.ndarray]:
    x, (d0, d1, d2) = _dims(case)
    n = d0 * d2
    dx, dy = gpu.upload_bytes(x) if x.size else gpu.alloc(4), gpu.alloc(max(n, 1) * 4)
    grid = max(1, (n + BLOCK - 1) // BLOCK)
    gpu.launch(fn, (grid, 1, 1), (BLOCK, 1, 1), 0,
               [ctypes.c_uint64(dx), ctypes.c_uint64(dy), ctypes.c_uint64(d0), ctypes.c_uint64(d1), ctypes.c_uint64(d2)])
    y = gpu.download_array(dy, (d0, 1, d2), np.float32)
    gpu.free(dx)
    gpu.free(dy)
    return [y]


def post_check(lib, case: Case, outputs, order: str = ORDER) -> bool:
    code = order_code(order)
    x, (d0, d1, d2) = _dims(case)
    y = np.ascontiguousarray(outputs[0], dtype=np.float32)
    if y.shape != (d0, 1, d2):
        return False
    return lib.kbv_post_check(ptr(x), ptr(y), ctypes.c_uint64(d0), ctypes.c_uint64(d1), ctypes.c_uint64(d2), ptr(code)) == 1


def _linear(x: np.ndarray, first_term_init: bool = False) -> np.ndarray:
    """Zero-initialised left fold over axis 1 in float32 (numpy float32 addition rounds to nearest)."""
    d0, d1, d2 = x.shape
    if first_term_init and d1:
        acc, rest = x[:, 0, :].copy(), range(1, d1)
    else:
        acc, rest = np.zeros((d0, d2), np.float32), range(d1)
    with np.errstate(invalid="ignore", over="ignore"):
        for k in rest:
            acc = acc + x[:, k, :]
    return acc.reshape(d0, 1, d2)


def output_mutants(case: Case, outputs) -> list[tuple[str, list[np.ndarray]]]:
    """Task-specific wrong outputs (dropped terms, wrong accumulator, shifted column) plus the generic ones."""
    x, (d0, d1, d2) = _dims(case)
    y = outputs[0]
    muts = []
    if d1 >= 2:
        muts.append(("drop-last-term", [_linear(x[:, :-1, :])]))
        muts.append(("skip-first-term", [_linear(x[:, 1:, :])]))
    if d1 >= 1:
        muts.append(("first-term-init", [_linear(x, first_term_init=True)]))
    if d2 >= 2:
        muts.append(("column-shift", [np.roll(y, 1, axis=2)]))
    muts = [(n, o) for n, o in muts if not (o[0].view(np.uint32) == y.view(np.uint32)).all()]
    return muts + generic_output_mutants(outputs)


def run_torch_cuda(gpu, fn, args, init, module=None):
    """V1: run the verified PTX on CUDA tensors owned by PyTorch (same primary context)."""
    import torch
    (x,) = args
    x = x.contiguous()
    d0, d1, d2 = x.shape
    y = torch.empty((d0, 1, d2), dtype=x.dtype, device=x.device)
    n = d0 * d2
    grid = max(1, (n + BLOCK - 1) // BLOCK)
    torch.cuda.synchronize()
    gpu.launch(fn, (grid, 1, 1), (BLOCK, 1, 1), 0,
               [ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(y.data_ptr()), ctypes.c_uint64(d0), ctypes.c_uint64(d1),
                ctypes.c_uint64(d2)])
    return y
