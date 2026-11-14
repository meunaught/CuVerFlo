"""Harness adapter for L1-001 square matmul (see harness/kbv/adapters.py for the contract)."""
from __future__ import annotations

import ctypes

import numpy as np

from kbv.adapters import Case, generic_output_mutants, order_code, ptr

CLAIM = "G2"
KERNEL = "matmul_kernel"
ORDER = "Linear"   # the kernel's declared order (kbv_orders::Order; kbv.adapters.order_code)
V2B64_TOL = (1e-9, 0.0)  # V2b-f64: the float64 twin against PyTorch float64; semantics.md section 7
BLOCK = 256

SPECIAL_BITS = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
                0x7FC00000, 0xFFC12345, 0x3F800000, 0xBF800000, 0x40000000]


def _f32(bits_list) -> np.ndarray:
    return np.array(bits_list, dtype=np.uint32).view(np.float32)


def _c(name, a, b, note=""):
    return Case(name, [np.ascontiguousarray(a, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)], note=note)


def cases(suite: str) -> list[Case]:
    rng = np.random.default_rng(1)
    if suite == "v2a":
        # exact probes: |a|, |b| <= 2^5 integers (or multiples of 2^-4 in [0, 1)) with n <= 2^12: every product and
        # every partial sum is exact in float32, so every order (and FMA) gives the same bits
        ints = lambda n: rng.integers(-32, 33, (n, n)).astype(np.float32)
        out = [_c(f"ints n={n}", ints(n), ints(n)) for n in (1, 2, 3, 64, 255, 256)]
        q = lambda n: (rng.integers(0, 16, (n, n)) / 16).astype(np.float32)
        out.append(_c("dyadic[0,1) n=128", q(128), q(128), note="original distribution U[0,1), quantised to 2^-4"))
        return out
    if suite == "v2c":
        one = np.ones((1, 1), np.float32)
        return [_c("minus-zero-product", _f32([0x80000000]).reshape(1, 1), one,
                   note="(-0.0)*1 summed from +0.0: +0.0 means a +0.0 initial accumulator"),
                _c("minus-zero-row", _f32([0x80000000, 0x80000000, 0x3F800000, 0x3F800000]).reshape(2, 2),
                   np.ones((2, 2), np.float32), note="row of -0.0: sum of two -0.0 products is +0.0"),
                _c("inf-times-zero", _f32([0x7F800000, 0x3F800000, 0x3F800000, 0x3F800000]).reshape(2, 2),
                   _f32([0x00000000, 0x3F800000, 0x3F800000, 0x3F800000]).reshape(2, 2), note="inf * 0 is NaN"),
                _c("inf-minus-inf", _f32([0x7F800000, 0xFF800000, 0x3F800000, 0x3F800000]).reshape(2, 2),
                   np.ones((2, 2), np.float32), note="inf + -inf is NaN"),
                _c("nan-propagates", _f32([0x7FC00001, 0x3F800000, 0x3F800000, 0x3F800000]).reshape(2, 2),
                   np.ones((2, 2), np.float32))]
    if suite == "stress":
        out = [_c(f"normal n={n}", rng.standard_normal((n, n)).astype(np.float32),
                  rng.standard_normal((n, n)).astype(np.float32)) for n in (1, 2, 3, 17, 255, 256, 257)]
        out += [_c("specials n=24", _f32(rng.choice(SPECIAL_BITS, (24, 24))), _f32(rng.choice(SPECIAL_BITS, (24, 24)))),
                _c("wide n=100", (rng.standard_normal((100, 100)) * 1e19).astype(np.float32),
                   (rng.standard_normal((100, 100)) * 1e19).astype(np.float32)),
                _c("uniform n=1024", rng.random((1024, 1024), dtype=np.float32), rng.random((1024, 1024), dtype=np.float32))]
        return out
    raise KeyError(suite)


def _dims(case: Case):
    a, b = case.inputs
    assert a.ndim == 2 and a.shape[0] == a.shape[1] and b.shape == a.shape
    return a, b, int(a.shape[0])


def run_ref(lib, case: Case, order: str = ORDER) -> list[np.ndarray]:
    code = order_code(order)
    a, b, n = _dims(case)
    y = np.empty((n, n), a.dtype)
    rc = lib.kbv_ref(ptr(a), ptr(b), ptr(y), ctypes.c_uint64(n), ptr(code))
    assert rc == 0, rc
    return [y]


def run_gpu(gpu, fn, case: Case) -> list[np.ndarray]:
    a, b, n = _dims(case)
    da, db, dy = gpu.upload_bytes(a), gpu.upload_bytes(b), gpu.alloc(max(n * n, 1) * 4)
    grid = max(1, (n * n + BLOCK - 1) // BLOCK)
    gpu.launch(fn, (grid, 1, 1), (BLOCK, 1, 1), 0, [ctypes.c_uint64(da), ctypes.c_uint64(db), ctypes.c_uint64(dy), ctypes.c_uint64(n)])
    y = gpu.download_array(dy, (n, n), np.float32)
    for p in (da, db, dy):
        gpu.free(p)
    return [y]


def post_check(lib, case: Case, outputs, order: str = ORDER) -> bool:
    code = order_code(order)
    a, b, n = _dims(case)
    y = np.ascontiguousarray(outputs[0], dtype=np.float32)
    if y.shape != (n, n):
        return False
    return lib.kbv_post_check(ptr(a), ptr(b), ptr(y), ctypes.c_uint64(n), ptr(code)) == 1


def _linear(a: np.ndarray, b: np.ndarray, ks=None, first_term_init: bool = False) -> np.ndarray:
    """Zero-initialised linear fold of products over k in float32 (multiply, round, add, round)."""
    n = a.shape[0]
    ks = list(range(n)) if ks is None else list(ks)
    acc = np.zeros((n, n), np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        if first_term_init and ks:
            acc = np.multiply.outer(a[:, ks[0]], b[ks[0], :]).astype(np.float32)
            ks = ks[1:]
        for k in ks:
            acc = acc + np.multiply.outer(a[:, k], b[k, :]).astype(np.float32)
    return acc


def output_mutants(case: Case, outputs) -> list[tuple[str, list[np.ndarray]]]:
    """Task-specific wrong outputs (dropped terms, wrong accumulator, transposes) plus the generic ones."""
    a, b, n = _dims(case)
    y = outputs[0]
    muts = []
    if n >= 2:
        muts += [("drop-last-term", [_linear(a, b, range(n - 1))]),
                 ("skip-first-term", [_linear(a, b, range(1, n))]),
                 ("transpose-output", [np.ascontiguousarray(y.T)]),
                 ("transpose-A", [_linear(np.ascontiguousarray(a.T), b)])]
    if n >= 1:
        muts.append(("first-term-init", [_linear(a, b, first_term_init=True)]))
    muts = [(nm, o) for nm, o in muts if not (o[0].view(np.uint32) == y.view(np.uint32)).all()]
    return muts + generic_output_mutants(outputs)


def run_torch_cuda(gpu, fn, args, init, module=None):
    """V1: run the verified PTX on CUDA tensors owned by PyTorch (same primary context)."""
    import torch
    a, b = (t.contiguous() for t in args)
    n = a.shape[0]
    y = torch.empty((n, n), dtype=a.dtype, device=a.device)
    grid = max(1, (n * n + BLOCK - 1) // BLOCK)
    torch.cuda.synchronize()
    gpu.launch(fn, (grid, 1, 1), (BLOCK, 1, 1), 0,
               [ctypes.c_uint64(a.data_ptr()), ctypes.c_uint64(b.data_ptr()), ctypes.c_uint64(y.data_ptr()), ctypes.c_uint64(n)])
    return y
