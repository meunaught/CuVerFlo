"""Harness adapter for L1-079 ConvTranspose1d (see harness/kbv/adapters.py for the contract)."""
from __future__ import annotations

import ctypes

import numpy as np

from kbv.adapters import Case, generic_output_mutants, order_code, ptr

CLAIM = "G2"
KERNEL = "conv_transpose1d_kernel"
ORDER = "Linear"   # the kernel's declared order: taps increasing, then input channels
V2B64_TOL = (1e-9, 0.0)  # V2b-f64: the float64 twin against PyTorch float64; semantics.md section 7
BLOCK = 256
INIT = [32, 64, 3, 2, 1, 2]   # get_init_inputs(): in_channels, out_channels, kernel_size, stride, padding, dilation
WEIGHT = "conv1d_transpose.weight"

SPECIAL_BITS = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
                0x7FC00000, 0xFFC12345, 0x3F800000, 0xBF800000, 0x40000000]


def _f32(bits_list) -> np.ndarray:
    return np.array(bits_list, dtype=np.uint32).view(np.float32)


def _c(name, x, w, init, note=""):
    return Case(name, [np.ascontiguousarray(x, dtype=np.float32)], init=list(init),
                state={WEIGHT: np.ascontiguousarray(w, dtype=np.float32)}, note=note)


def _dims(case: Case):
    x, w = case.inputs[0], case.state[WEIGHT]
    ic, oc, k, s, p, d = (int(v) for v in case.init)
    n, ic2, l = (int(v) for v in x.shape)
    assert ic2 == ic and w.shape == (ic, oc, k)
    lo = (l - 1) * s - 2 * p + d * (k - 1) + 1
    return x, w, (n, ic, oc, l, k, s, p, d, lo)


def cases(suite: str) -> list[Case]:
    rng = np.random.default_rng(79)
    ints = lambda *sh: rng.integers(-8, 9, sh).astype(np.float32)
    normal = lambda *sh: rng.standard_normal(sh).astype(np.float32)
    if suite == "v2a":
        # exact probes: |x|, |w| <= 8 integers, at most 4096 terms per output: every product and partial sum is exact
        return [_c("task params (2,32,64)->64", ints(2, 32, 64), ints(32, 64, 3), INIT),
                _c("k=1 s=1 p=0 d=1", ints(2, 3, 17), ints(3, 4, 1), [3, 4, 1, 1, 0, 1]),
                _c("k=4 s=3 p=2 d=1", ints(1, 5, 20), ints(5, 3, 4), [5, 3, 4, 3, 2, 1]),
                _c("k=5 s=1 p=4 d=3", ints(2, 2, 30), ints(2, 2, 5), [2, 2, 5, 1, 4, 3]),
                _c("l=1", ints(3, 4, 1), ints(4, 2, 3), [4, 2, 3, 2, 1, 2]),
                _c("dyadic[0,1) task params", (rng.integers(0, 16, (2, 32, 40)) / 16).astype(np.float32),
                   (rng.integers(-16, 16, (32, 64, 3)) / 16).astype(np.float32), INIT,
                   note="original distribution U[0,1), quantised to 2^-4")]
    if suite == "v2c":
        one = np.ones((1, 1, 3), np.float32)
        return [_c("minus-zero-product", _f32([0x80000000, 0x80000000]).reshape(1, 1, 2), one, [1, 1, 3, 2, 1, 2],
                   note="(-0.0)*1 summed from +0.0: +0.0"),
                _c("outputs with no taps", np.ones((1, 1, 4), np.float32), one, [1, 1, 3, 2, 1, 2],
                   note="s=2, d=2, p=1: even positions receive no tap; +0.0"),
                _c("inf-times-zero", _f32([0x7F800000, 0x3F800000]).reshape(1, 1, 2), np.zeros((1, 1, 3), np.float32),
                   [1, 1, 3, 2, 1, 2], note="inf * 0 is NaN"),
                _c("nan-propagates", _f32([0x7FC00001, 0x3F800000, 0x3F800000]).reshape(1, 1, 3), one, [1, 1, 3, 2, 1, 2]),
                _c("inf-minus-inf", _f32([0x7F800000, 0xFF800000]).reshape(1, 2, 1), np.ones((2, 1, 1), np.float32),
                   [2, 1, 1, 1, 0, 1], note="inf + -inf is NaN")]
    if suite == "stress":
        return [_c("task params (2,32,1000)", normal(2, 32, 1000), normal(32, 64, 3), INIT),
                _c("specials task params (1,32,50)", _f32(rng.choice(SPECIAL_BITS, (1, 32, 50))),
                   _f32(rng.choice(SPECIAL_BITS, (32, 64, 3))), INIT),
                _c("k=4 s=3 p=2 d=1 (3,7,99)", normal(3, 7, 99), normal(7, 5, 4), [7, 5, 4, 3, 2, 1]),
                _c("k=5 s=1 p=4 d=3 (2,3,64)", normal(2, 3, 64), normal(3, 6, 5), [3, 6, 5, 1, 4, 3]),
                _c("uniform task params (4,32,4096)", rng.random((4, 32, 4096), dtype=np.float32),
                   (rng.random((32, 64, 3), dtype=np.float32) - 0.5) * 0.2, INIT)]
    raise KeyError(suite)


def _params(n, ic, oc, l, k, s, p, d):
    return [ctypes.c_uint64(v) for v in (n, ic, oc, l, k, s, p, d)]


def run_ref(lib, case: Case, order: str = ORDER) -> list[np.ndarray]:
    code = order_code(order)
    x, w, (n, ic, oc, l, k, s, p, d, lo) = _dims(case)
    y = np.empty((n, oc, lo), x.dtype)
    rc = lib.kbv_ref(ptr(x), ptr(w), ptr(y), *_params(n, ic, oc, l, k, s, p, d), ptr(code))
    assert rc == 0, rc
    return [y]


def run_gpu(gpu, fn, case: Case) -> list[np.ndarray]:
    x, w, (n, ic, oc, l, k, s, p, d, lo) = _dims(case)
    total = n * oc * lo
    dx, dw, dy = gpu.upload_bytes(x), gpu.upload_bytes(w), gpu.alloc(max(total, 1) * 4)
    grid = max(1, (total + BLOCK - 1) // BLOCK)
    gpu.launch(fn, (grid, 1, 1), (BLOCK, 1, 1), 0,
               [ctypes.c_uint64(dx), ctypes.c_uint64(dw), ctypes.c_uint64(dy), *_params(n, ic, oc, l, k, s, p, d)])
    y = gpu.download_array(dy, (n, oc, lo), np.float32)
    for q in (dx, dw, dy):
        gpu.free(q)
    return [y]


def post_check(lib, case: Case, outputs, order: str = ORDER) -> bool:
    code = order_code(order)
    x, w, (n, ic, oc, l, k, s, p, d, lo) = _dims(case)
    y = np.ascontiguousarray(outputs[0], dtype=np.float32)
    if y.shape != (n, oc, lo):
        return False
    return lib.kbv_post_check(ptr(x), ptr(w), ptr(y), *_params(n, ic, oc, l, k, s, p, d), ptr(code)) == 1


def _gather(x, w, k, s, p, d, lo, kmax=None):
    """numpy gather in the declared order (taps increasing, then channels; multiply, round, add, round)."""
    n, ic, l = x.shape
    oc = w.shape[1]
    acc = np.zeros((n, oc, lo), np.float32)
    t = np.arange(lo)
    with np.errstate(invalid="ignore", over="ignore"):
        for j in range(kmax if kmax is not None else k):
            u = t + p - j * d
            ok = (u >= 0) & (u % s == 0) & (u // s < l)
            i = (u // s)[ok]
            for c in range(ic):
                acc[:, :, ok] = acc[:, :, ok] + (x[:, c, i][:, None, :] * w[c, :, j][None, :, None]).astype(np.float32)
    return acc


def output_mutants(case: Case, outputs) -> list[tuple[str, list[np.ndarray]]]:
    """Wrong semantics (padding or dilation ignored, a dropped tap, channel axes swapped) plus the generic ones."""
    x, w, (n, ic, oc, l, k, s, p, d, lo) = _dims(case)
    y = outputs[0]
    muts = [("padding-ignored", [_gather(x, w, k, s, 0, d, lo)]),
            ("dilation-ignored", [_gather(x, w, k, s, p, 1, lo)])]
    if k >= 2:
        muts.append(("drop-last-tap", [_gather(x, w, k, s, p, d, lo, kmax=k - 1)]))
    muts.append(("weight-axes-swapped", [_gather(x, np.ascontiguousarray(w.reshape(oc, ic, k).transpose(1, 0, 2)), k, s, p, d, lo)]))
    muts = [(nm, o) for nm, o in muts if not (o[0].view(np.uint32) == y.view(np.uint32)).all()]
    return muts + generic_output_mutants(outputs)


def init_module(module, init):
    """Create the reference Model's only parameter module exactly as it does (same RNG consumption)."""
    import torch.nn as nn
    ic, oc, k, s, p, d = init
    module.conv1d_transpose = nn.ConvTranspose1d(ic, oc, k, stride=s, padding=p, dilation=d, bias=False)


def run_torch_cuda(gpu, fn, args, init, module=None):
    """V1: run the verified PTX on CUDA tensors owned by PyTorch (same primary context)."""
    import torch
    (x,) = args
    x = x.contiguous()
    w = module.conv1d_transpose.weight.detach().contiguous()
    ic, oc, k, s, p, d = init
    n, _, l = x.shape
    lo = (l - 1) * s - 2 * p + d * (k - 1) + 1
    y = torch.empty((n, oc, lo), dtype=x.dtype, device=x.device)
    total = n * oc * lo
    grid = max(1, (total + BLOCK - 1) // BLOCK)
    torch.cuda.synchronize()
    gpu.launch(fn, (grid, 1, 1), (BLOCK, 1, 1), 0,
               [ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(w.data_ptr()), ctypes.c_uint64(y.data_ptr()),
                *_params(n, ic, oc, l, k, s, p, d)])
    return y
