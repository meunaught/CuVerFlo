"""Harness adapter for L1-042 MaxPool2d (see harness/kbv/adapters.py for the contract)."""
from __future__ import annotations

import ctypes

import numpy as np

from kbv.adapters import Case, generic_output_mutants, ptr

CLAIM = "G2E"
V2B64_NA = "no floating-point arithmetic; every V2 probe compares bitwise at float32"  # semantics.md section 7
KERNEL = "maxpool2d_kernel"
BLOCK = 256
INIT = [4, 1, 1, 1]  # get_init_inputs(): kernel_size, stride, padding, dilation

SPECIAL_BITS = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
                0x7FC00000, 0xFFC12345, 0x7F800001, 0x3F800000, 0xBF800000]


def _f32(bits_list) -> np.ndarray:
    return np.array(bits_list, dtype=np.uint32).view(np.float32)


def _c(name, x, init=INIT, note=""):
    return Case(name, [np.ascontiguousarray(x, dtype=np.float32)], init=list(init), note=note)


def cases(suite: str) -> list[Case]:
    rng = np.random.default_rng(42)
    normal = lambda *s: rng.standard_normal(s).astype(np.float32)
    if suite == "v2a":
        # comparisons only: every input is an exact probe; also other kernel/stride/padding/dilation settings
        return [_c("task params (2,3,17,19)", normal(2, 3, 17, 19)),
                _c("k3 s2 p1 d2 (1,2,23,20)", normal(1, 2, 23, 20), [3, 2, 1, 2]),
                _c("k2 s2 p0 d1 (2,2,16,15)", normal(2, 2, 16, 15), [2, 2, 0, 1]),
                _c("k5 s3 p2 d1 (1,3,31,29)", normal(1, 3, 31, 29), [5, 3, 2, 1]),
                _c("k1 s1 p0 d1 (1,1,4,5)", normal(1, 1, 4, 5), [1, 1, 0, 1]),
                _c("all negative (1,2,9,9)", -np.abs(normal(1, 2, 9, 9)) - 1, note="-inf padding, not 0"),
                _c("original distribution (2,4,32,32)", rng.random((2, 4, 32, 32), dtype=np.float32))]
    if suite == "v2c":
        k2 = [2, 1, 0, 1]
        return [_c("tie -0 then +0", np.array([[[[-0.0, 0.0], [-1.0, -1.0]]]], np.float32), k2, note="ties keep the earlier value"),
                _c("tie +0 then -0", np.array([[[[0.0, -0.0], [-1.0, -1.0]]]], np.float32), k2),
                _c("two NaNs", _f32([0x7FC00001, 0x7FC00002, 0xBF800000, 0xBF800000]).reshape(1, 1, 2, 2), k2,
                   note="the last NaN in scan order wins, payload preserved"),
                _c("NaN then number", _f32([0x7FC00001, 0x3F800000, 0xBF800000, 0xBF800000]).reshape(1, 1, 2, 2), k2),
                _c("signalling NaN", _f32([0x7F800001, 0x3F800000, 0xBF800000, 0xBF800000]).reshape(1, 1, 2, 2), k2,
                   note="not quieted"),
                _c("all -inf", _f32([0xFF800000] * 4).reshape(1, 1, 2, 2), k2),
                _c("padding is -inf", np.full((1, 1, 2, 2), -1.0, np.float32), [2, 1, 1, 1])]
    if suite == "stress":
        return [_c("task params (2,3,33,35)", normal(2, 3, 33, 35)),
                _c("specials (1,4,20,20)", _f32(rng.choice(SPECIAL_BITS, (1, 4, 20, 20)))),
                _c("specials k3 s2 p1 d2 (2,2,19,21)", _f32(rng.choice(SPECIAL_BITS, (2, 2, 19, 21))), [3, 2, 1, 2]),
                _c("small h=w=3 (3,1,3,3)", normal(3, 1, 3, 3)),
                _c("uniform (4,8,256,256)", rng.random((4, 8, 256, 256), dtype=np.float32))]
    raise KeyError(suite)


def _dims(case: Case):
    x = case.inputs[0]
    n, c, h, w = (int(v) for v in x.shape)
    k, s, p, d = (int(v) for v in case.init)
    oh = (h + 2 * p - d * (k - 1) - 1) // s + 1
    ow = (w + 2 * p - d * (k - 1) - 1) // s + 1
    return x, (n, c, h, w), (k, s, p, d), (oh, ow)


def _params(np_, h, w, k, s, p, d):
    return [ctypes.c_uint64(v) for v in (np_, h, w, k, s, p, d)]


def run_ref(lib, case: Case) -> list[np.ndarray]:
    x, (n, c, h, w), (k, s, p, d), (oh, ow) = _dims(case)
    y = np.empty((n, c, oh, ow), np.float32)
    rc = lib.kbv_ref(ptr(x), ptr(y), *_params(n * c, h, w, k, s, p, d))
    assert rc == 0, rc
    return [y]


def run_gpu(gpu, fn, case: Case) -> list[np.ndarray]:
    x, (n, c, h, w), (k, s, p, d), (oh, ow) = _dims(case)
    nout = n * c * oh * ow
    dx, dy = gpu.upload_bytes(x), gpu.alloc(max(nout, 1) * 4)
    grid = max(1, (nout + BLOCK - 1) // BLOCK)
    gpu.launch(fn, (grid, 1, 1), (BLOCK, 1, 1), 0, [ctypes.c_uint64(dx), ctypes.c_uint64(dy), *_params(n * c, h, w, k, s, p, d)])
    y = gpu.download_array(dy, (n, c, oh, ow), np.float32)
    gpu.free(dx)
    gpu.free(dy)
    return [y]


def post_check(lib, case: Case, outputs) -> bool:
    x, (n, c, h, w), (k, s, p, d), (oh, ow) = _dims(case)
    y = np.ascontiguousarray(outputs[0], dtype=np.float32)
    if y.shape != (n, c, oh, ow):
        return False
    return lib.kbv_post_check(ptr(x), ptr(y), *_params(n * c, h, w, k, s, p, d)) == 1


def _pool(x, k, s, p, d, pad_value=None, nan_rule="last", tie="first", kmax=None):
    """numpy scan in row-major window order (bit-preserving selections), for rule mutants."""
    n, c, h, w = x.shape
    oh, ow = (h + 2 * p - d * (k - 1) - 1) // s + 1, (w + 2 * p - d * (k - 1) - 1) // s + 1
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), constant_values=0)
    valid = np.pad(np.ones((h, w), bool), ((p, p), (p, p)), constant_values=False)
    acc = np.full((n, c, oh, ow), -np.inf, np.float32)
    first = np.ones((n, c, oh, ow), bool)
    with np.errstate(invalid="ignore"):
        for kh in range(kmax or k):
            for kw in range(k):
                rs, cs = slice(kh * d, kh * d + s * (oh - 1) + 1, s), slice(kw * d, kw * d + s * (ow - 1) + 1, s)
                v, ok = xp[:, :, rs, cs], np.broadcast_to(valid[rs, cs], acc.shape)
                if pad_value is not None:
                    v, ok = np.where(ok, v, np.float32(pad_value)), np.ones_like(ok)
                gt = (v >= acc) if tie == "last" else (v > acc)
                nan = {"last": np.isnan(v), "first": np.isnan(v) & ~np.isnan(acc), "ignore": np.zeros_like(ok)}[nan_rule]
                take = ok & (gt | nan | first)
                acc = np.where(take, v, acc)
                first &= ~ok
    return acc


def output_mutants(case: Case, outputs) -> list[tuple[str, list[np.ndarray]]]:
    """Wrong rules (zero padding, first NaN wins, ties keep the later value, NaN ignored, short window)."""
    x, _, (k, s, p, d), _ = _dims(case)
    y = outputs[0]
    muts = [("zero-padding", [_pool(x, k, s, p, d, pad_value=0.0)]),
            ("first-nan-wins", [_pool(x, k, s, p, d, nan_rule="first")]),
            ("ties-keep-later", [_pool(x, k, s, p, d, tie="last")]),
            ("nan-ignored", [_pool(x, k, s, p, d, nan_rule="ignore")])]
    if k >= 2:
        muts.append(("window-missing-last-row", [_pool(x, k, s, p, d, kmax=k - 1)]))
    muts = [(nm, o) for nm, o in muts if not (o[0].view(np.uint32) == y.view(np.uint32)).all()]
    return muts + generic_output_mutants(outputs)


def run_torch_cuda(gpu, fn, args, init, module=None):
    """V1: run the verified PTX on CUDA tensors owned by PyTorch (same primary context)."""
    import torch
    (x,) = args
    x = x.contiguous()
    n, c, h, w = x.shape
    k, s, p, d = init
    oh, ow = (h + 2 * p - d * (k - 1) - 1) // s + 1, (w + 2 * p - d * (k - 1) - 1) // s + 1
    y = torch.empty((n, c, oh, ow), dtype=x.dtype, device=x.device)
    nout = n * c * oh * ow
    grid = max(1, (nout + BLOCK - 1) // BLOCK)
    torch.cuda.synchronize()
    gpu.launch(fn, (grid, 1, 1), (BLOCK, 1, 1), 0,
               [ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(y.data_ptr()), *_params(n * c, h, w, k, s, p, d)])
    return y
