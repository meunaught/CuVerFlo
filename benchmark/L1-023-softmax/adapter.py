"""Harness adapter for L1-023 softmax over dim 1 (see harness/kbv/adapters.py for the contract)."""
from __future__ import annotations

import ctypes

import numpy as np

from kbv.adapters import Case, generic_output_mutants, order_code, ptr

CLAIM = "G2"
KERNEL = "softmax_kernel"
ORDER = "Blocked(256, Linear, Linear)"   # the kernel's declared order of the row sum (kbv.adapters.order_code)
BLOCK = 1
V2B_TOL = (1e-5, 1e-12)  # PyTorch uses its own exponential and reduction; semantics.md section 7
V2B64_TOL = (1e-9, 0.0)  # V2b-f64: the float64 twin against PyTorch float64; semantics.md section 7

SPECIAL_BITS = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
                0x7FC00000, 0xFFC12345, 0x3F800000, 0xBF800000, 0x42C80000, 0xC2C80000]


def _f32(bits_list) -> np.ndarray:
    return np.array(bits_list, dtype=np.uint32).view(np.float32)


def _c(name, x, note=""):
    return Case(name, [np.ascontiguousarray(x, dtype=np.float32)], note=note)


def cases(suite: str) -> list[Case]:
    rng = np.random.default_rng(23)
    ninf = -np.inf
    if suite == "v2a":
        # exact probes: every x - max is 0 or -inf, so exp gives exactly 1 or 0 in any exponential, the row sum is a
        # small integer and each output is 1/count or 0, correctly rounded
        return [_c("equal rows d=7", np.full((3, 7), 0.5, np.float32)),
                _c("equal rows d=256", np.full((2, 256), -3.0, np.float32)),
                _c("equal rows d=1000", np.full((2, 1000), 1000.0, np.float32), note="no overflow: max-shifted"),
                _c("d=1", rng.standard_normal((5, 1)).astype(np.float32)),
                _c("with -inf entries", np.array([[2.0, ninf, 2.0], [ninf, ninf, -1e30], [7.0, 7.0, ninf]], np.float32)),
                _c("large magnitude", np.array([[1e38, 1e38, ninf, 1e38]], np.float32))]
    if suite == "v2c":
        return [_c("NaN in a row", _f32([0x3F800000, 0x7FC00001, 0x40000000]).reshape(1, 3), note="whole row NaN"),
                _c("+inf in a row", _f32([0x3F800000, 0x7F800000, 0x40000000]).reshape(1, 3), note="whole row NaN"),
                _c("all -inf", _f32([0xFF800000, 0xFF800000]).reshape(1, 2), note="whole row NaN"),
                _c("-0 and +0", np.array([[-0.0, 0.0]], np.float32), note="exp(+-0) = 1: [0.5, 0.5]"),
                _c("single -0", np.array([[-0.0]], np.float32)),
                _c("empty rows", np.empty((0, 3), np.float32)),
                _c("empty features", np.empty((2, 0), np.float32)),
                _c("empty both", np.empty((0, 0), np.float32))]
    if suite == "v2b":
        return [_c("normal (4,1000)", rng.standard_normal((4, 1000)).astype(np.float32)),
                _c("normal*10 (3,257)", (rng.standard_normal((3, 257)) * 10).astype(np.float32)),
                _c("original distribution (2,4096)", rng.random((2, 4096), dtype=np.float32)),
                _c("wide (2,64)", (rng.standard_normal((2, 64)) * 80).astype(np.float32)),
                _c("original width (1,393216), review seed 0",
                   np.random.default_rng(0).random((1, 393216), dtype=np.float32),
                   note="review regression: original reduction length; retain the unchanged V2B_TOL")]
    if suite == "stress":
        out = [_c(f"normal d={d}", rng.standard_normal((7, d)).astype(np.float32)) for d in (1, 3, 255, 256, 257, 4097)]
        out += [_c("specials (5,40)", _f32(rng.choice(SPECIAL_BITS, (5, 40)))),
                _c("wide (9,300)", (rng.standard_normal((9, 300)) * 1e3).astype(np.float32)),
                _c("uniform (1024,512)", rng.random((1024, 512), dtype=np.float32))]
        return out
    raise KeyError(suite)


def _dims(case: Case):
    x = case.inputs[0]
    assert x.ndim == 2
    return x, int(x.shape[0]), int(x.shape[1])


def run_ref(lib, case: Case, order: str = ORDER) -> list[np.ndarray]:
    code = order_code(order)
    x, rows, d = _dims(case)
    y = np.empty_like(x)
    rc = lib.kbv_ref(ptr(x), ptr(y), ctypes.c_uint64(rows), ctypes.c_uint64(d), ptr(code))
    assert rc == 0, rc
    return [y]


def _launch(rows):
    # One row per block limits simultaneous managed-memory working sets.
    # Retain the previous launch coverage for row counts beyond grid.x's limit.
    block = BLOCK if rows <= 0x7fffffff else 256
    return max(1, (rows + block - 1) // block), block


def run_gpu(gpu, fn, case: Case) -> list[np.ndarray]:
    x, rows, d = _dims(case)
    dx, dy = gpu.upload_bytes(x), gpu.alloc(max(x.size, 1) * 4)
    grid, block = _launch(rows)
    gpu.launch(fn, (grid, 1, 1), (block, 1, 1), 0, [ctypes.c_uint64(dx), ctypes.c_uint64(dy), ctypes.c_uint64(rows), ctypes.c_uint64(d)])
    y = gpu.download_array(dy, x.shape, np.float32)
    gpu.free(dx)
    gpu.free(dy)
    return [y]


def post_check(lib, case: Case, outputs, order: str = ORDER) -> bool:
    code = order_code(order)
    x, rows, d = _dims(case)
    y = np.ascontiguousarray(outputs[0], dtype=np.float32)
    if y.shape != x.shape:
        return False
    return lib.kbv_post_check(ptr(x), ptr(y), ctypes.c_uint64(rows), ctypes.c_uint64(d), ptr(code)) == 1


def _expf(x: np.ndarray) -> np.ndarray:
    """numpy port of gpu_model::expf_pinned (same float32 operations), for mutants only."""
    f = np.float32
    x = x.astype(np.float32)
    with np.errstate(all="ignore"):
        t = x * f(1.44269502162933349609375) + f(12582912.0)
        kf = t - f(12582912.0)
        r = (x - kf * f(0.693359375)) + kf * f(2.12194440e-4)
        z = r * r
        p = ((((f(1.9875691500e-4) * r + f(1.3981999507e-3)) * r + f(8.3334519073e-3)) * r + f(4.1665795894e-2)) * r
             + f(1.6666665459e-1)) * r + f(5.0000001201e-1)
        y = p * z + r + f(1.0)
        k = np.nan_to_num(kf, nan=0.0, posinf=0.0, neginf=0.0).astype(np.int32)
        k1 = np.trunc(k / 2).astype(np.int32)
        k2 = k - k1
        s1 = ((np.clip(k1, -126, 127) + 127).astype(np.uint32) << 23).view(np.float32)
        s2 = ((np.clip(k2, -126, 127) + 127).astype(np.uint32) << 23).view(np.float32)
        out = y * s1 * s2
    out = np.where(x > f(88.72283935546875), f(np.inf), out)
    out = np.where(x < f(-103.972076416015625), f(0), out)
    return np.where(np.isnan(x), x, out).astype(np.float32)


def _softmax(x: np.ndarray, shift: bool = True, drop_last: bool = False, axis: int = 1) -> np.ndarray:
    xs = x if axis == 1 else np.ascontiguousarray(x.T)
    with np.errstate(all="ignore"):
        m = np.max(xs, axis=1, keepdims=True) if shift else np.zeros((xs.shape[0], 1), np.float32)
        e = _expf(xs - m)
        acc = np.zeros((xs.shape[0], 1), np.float32)
        for j in range(xs.shape[1] - (1 if drop_last else 0)):
            acc = acc + e[:, j:j + 1]
        y = (e / acc).astype(np.float32)
    return y if axis == 1 else np.ascontiguousarray(y.T)


def output_mutants(case: Case, outputs) -> list[tuple[str, list[np.ndarray]]]:
    """Wrong semantics (no max shift, a dropped term in the sum, the wrong axis, uniform output) plus generic ones."""
    x, rows, d = _dims(case)
    y = outputs[0]
    if x.size == 0:
        return generic_output_mutants(outputs)
    muts = [("no-max-shift", [_softmax(x, shift=False)]),
            ("uniform", [np.full_like(y, np.float32(1.0) / np.float32(max(d, 1)))])]
    if d >= 2:
        muts.append(("sum-drops-last", [_softmax(x, drop_last=True)]))
    if rows >= 2:
        muts.append(("wrong-axis", [_softmax(x, axis=0)]))
    muts = [(nm, o) for nm, o in muts if not (o[0].view(np.uint32) == y.view(np.uint32)).all()]
    return muts + generic_output_mutants(outputs)


def run_torch_cuda(gpu, fn, args, init, module=None):
    """V1: run the verified PTX on CUDA tensors owned by PyTorch (same primary context)."""
    import torch
    (x,) = args
    x = x.contiguous()
    rows, d = x.shape
    y = torch.empty_like(x)
    grid, block = _launch(rows)
    torch.cuda.synchronize()
    gpu.launch(fn, (grid, 1, 1), (block, 1, 1), 0,
               [ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(y.data_ptr()), ctypes.c_uint64(rows), ctypes.c_uint64(d)])
    return y
