"""GPU self-test of the pinned exponential bound to `fexp` (gpu_model/src/float.rs, docs/03 §3.4).

The binding is trusted to compute the same function on host and device. This test compares the device build
(`.rn` PTX) with the host build (SSE) bitwise: on every special value, on a strided sample of all 2^32 bit
patterns, and on all 2^32 when KBV_EXHAUSTIVE=1. Skipped without a GPU, device toolchain or host libraries.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import pytest

from kbv import config, cuda, device, entrybuild as EB
from kbv.toolchain import host_available

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)
HERE = Path(__file__).resolve().parent / "exp"

reasons = [w for ok, w in (cuda.available(), device.available(CFG), host_available(CFG)) if not ok]
pytestmark = pytest.mark.skipif(bool(reasons), reason="; ".join(reasons))

SPECIALS = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x3F800000, 0xBF800000,
            0x42B17217, 0x42B17218, 0x42B17219, 0xC2CFF1B4, 0xC2CFF1B5, 0xC2CFF1B6, 0xC2B00000, 0x7F7FFFFF,
            0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC12345, 0x7F800001]


def test_pinned_exp_host_device_bitwise():
    np = pytest.importorskip("numpy")
    rep = device.build_kernel(CFG, HERE / "exp_device.rs", "exp_selftest")
    assert rep.ok, rep.violations
    lib = ctypes.CDLL(str(EB.build_host_cdylib(CFG, "exp_selftest_host", HERE / "exp_host.rs")))
    exhaustive = os.environ.get("KBV_EXHAUSTIVE") == "1"
    step = 1 if exhaustive else 251
    span = 1 << 24
    # generated lazily: all 2^32 inputs at once would not fit in memory
    chunks = (c for g in ([np.array(SPECIALS, np.uint32)],
                          (np.arange(s, s + span, step, dtype=np.uint64).astype(np.uint32) for s in range(0, 1 << 32, span)))
              for c in g)
    with cuda.Gpu() as g:
        fn = g.function(g.load_ptx(rep.ptx), "exp_kernel")
        for bits in chunks:
            x = bits.view(np.float32)
            n = x.size
            dx, dy = g.upload_bytes(x), g.alloc(n * 4)
            g.launch(fn, ((n + 255) // 256, 1, 1), (256, 1, 1), 0, [ctypes.c_uint64(dx), ctypes.c_uint64(dy), ctypes.c_uint64(n)])
            yd = g.download_array(dy, (n,), np.float32)
            g.free(dx)
            g.free(dy)
            yh = np.empty_like(x)
            lib.kbv_exp(ctypes.c_void_p(x.ctypes.data), ctypes.c_void_p(yh.ctypes.data), ctypes.c_uint64(n))
            bad = np.flatnonzero(yd.view(np.uint32) != yh.view(np.uint32))
            assert bad.size == 0, f"{bad.size} mismatches; first x bits {int(bits[bad[0]]):#010x}: " \
                                  f"device {int(yd.view(np.uint32)[bad[0]]):#010x} host {int(yh.view(np.uint32)[bad[0]]):#010x}"


def test_pinned_exp_special_values():
    np = pytest.importorskip("numpy")
    lib = ctypes.CDLL(str(EB.build_host_cdylib(CFG, "exp_selftest_host", HERE / "exp_host.rs")))
    x = np.array([0.0, -0.0, -np.inf, np.inf, np.nan], np.float32)
    y = np.empty_like(x)
    lib.kbv_exp(ctypes.c_void_p(x.ctypes.data), ctypes.c_void_p(y.ctypes.data), ctypes.c_uint64(x.size))
    assert y.view(np.uint32)[:4].tolist() == [0x3F800000, 0x3F800000, 0x00000000, 0x7F800000]
    assert np.isnan(y[4])
