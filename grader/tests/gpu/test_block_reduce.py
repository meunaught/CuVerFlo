"""GPU test for templates/kernels/block_reduce.rs and its phase-skeleton port block_reduce_skel.rs
(tested evidence, not proof).

The PTX is built by the harness from the verified source. Each block's output must equal, bitwise modulo
NaN payload (feq), a host evaluation of the DECLARED order (the strided tree the proof names), for inputs
that include NaN, +/-inf, +/-0 and subnormals. Skipped when no GPU or device toolchain is available.
"""
from __future__ import annotations

import ctypes
import random
from array import array
from pathlib import Path

import pytest

from kbv import config, cuda, device
from kbv.cuda import f32, feq, from_bits

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)
KERNELS = {"direct": ("block_reduce.rs", "block_sum"), "skeleton": ("block_reduce_skel.rs", "block_sum_skel")}

gpu_ok, gpu_why = cuda.available()
dev_ok, dev_why = device.available(CFG)
pytestmark = [pytest.mark.skipif(not gpu_ok, reason=gpu_why), pytest.mark.skipif(not dev_ok, reason=dev_why)]

SPECIALS = [float("nan"), from_bits(0xFFC00001), float("inf"), float("-inf"), 0.0, -0.0,
            from_bits(0x00000001), from_bits(0x80000001), from_bits(0x007FFFFF), 3.4028234663852886e38, -3.4028234663852886e38]


def tree(v: list[float]) -> float:
    """Strided-tree order of the plan: s[t] = s[t] + s[t + stride], stride = B/2, B/4, ..., 1."""
    s = list(v)
    st = len(s) // 2
    while st > 0:
        for t in range(st):
            s[t] = f32(s[t] + s[t + st])
        st //= 2
    return s[0]


@pytest.fixture(scope="module", params=sorted(KERNELS))
def kernel(request):
    src, name = KERNELS[request.param]
    rep = device.build_kernel(CFG, ROOT / "templates" / "kernels" / src, src[:-3].lower())
    assert rep.ok, rep.violations
    assert rep.bar_sync_sites >= 1
    return rep.ptx, name


@pytest.mark.parametrize("k", [1, 3, 5, 8, 10])
def test_matches_declared_order(kernel, k):
    ptx, name = kernel
    rng = random.Random(1234 + k)
    b, nb = 1 << k, 512
    x = [f32(rng.uniform(-1000.0, 1000.0)) for _ in range(nb * b)]
    for blk in range(64):  # special values in the first blocks
        x[blk * b + (7 * blk) % b] = SPECIALS[blk % len(SPECIALS)]
        if blk % 3 == 0:
            x[blk * b + (5 * blk + 1) % b] = SPECIALS[(blk + 4) % len(SPECIALS)]
    with cuda.Gpu() as g:
        fn = g.function(g.load_ptx(ptx), name)
        dx = g.upload_f32(array("f", x))
        dy = g.alloc(nb * 4)
        g.launch(fn, (nb, 1, 1), (b, 1, 1), b * 4, [ctypes.c_uint64(dx), ctypes.c_uint64(dy), ctypes.c_uint32(k), ctypes.c_uint32(nb)])
        y = g.download_f32(dy, nb)
    bad = [i for i in range(nb) if not feq(y[i], tree(x[i * b:(i + 1) * b]))]
    assert not bad, f"{len(bad)} mismatching blocks, first {bad[:5]}"


def test_wrong_launch_geometry_is_a_uniform_noop(kernel):
    """The entry glue returns (uniformly, before any barrier) when blockDim != 2^k: outputs untouched."""
    ptx, name = kernel
    with cuda.Gpu() as g:
        fn = g.function(g.load_ptx(ptx), name)
        dx = g.upload_f32(array("f", [1.0] * 64))
        sentinel = array("f", [42.0] * 4)
        dy = g.upload_f32(sentinel)
        g.launch(fn, (4, 1, 1), (8, 1, 1), 64, [ctypes.c_uint64(dx), ctypes.c_uint64(dy), ctypes.c_uint32(4), ctypes.c_uint32(4)])
        assert list(g.download_f32(dy, 4)) == [42.0] * 4
