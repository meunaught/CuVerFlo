"""GPU self-test of the pinned transcendentals bound to `flog`, `flog1p`, `fexpm1`, `ftanh`, `ferf`, and of the
square-root binding `fsqrt` (gpu_model/src/pinned.rs, float.rs; docs/03 §3.4).

The trusted fact is that host and device compute the same function: the device build (`.rn` PTX) is compared
with the host build (SSE) bitwise for the pinned functions and modulo NaN payload for `sqrt` (a correctly rounded
IEEE operation whose NaN payload the targets choose differently). Inputs: every special value, a strided sample of
all 2^32 bit patterns, and all 2^32 when KBV_EXHAUSTIVE=1. The documented accuracy (max ulp against a float64
reference, finite results) is checked on the same inputs; it is tested, not proved. With KBV_PINNED_REPORT=path
the measured results are written there as JSON. Skipped without a GPU, device toolchain or host libraries.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import pytest

from kbv import config, cuda, device, entrybuild as EB
from kbv.toolchain import host_available

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)
HERE = Path(__file__).resolve().parent / "pinned"

reasons = [w for ok, w in (cuda.available(), device.available(CFG), host_available(CFG)) if not ok]
pytestmark = pytest.mark.skipif(bool(reasons), reason="; ".join(reasons))

# which -> (name, documented max ulp error on finite results, compare mode)
FUNCS = {0: ("log", 1.0, "bits"), 1: ("log1p", 1.0, "bits"), 2: ("expm1", 1.0, "bits"), 3: ("tanh", 2.5, "bits"),
         4: ("erf", 1.0, "bits"), 5: ("sqrt", 0.5, "feq")}
SPECIALS = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
            0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000, 0x3F7FFFFF, 0xBF7FFFFF, 0x3F800001, 0x40000000,
            0x41100000, 0xC1100000, 0x40C00000, 0xC0C00000, 0x42B17217, 0x42B17218, 0xC2B17218, 0x4195B844,
            0xC195B844, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC12345, 0x7F800001]


@pytest.mark.parametrize('which',[0,5],ids=['log-interpreter','sqrt-interpreter'])
def test_interpreter_matches_pinned_host_and_gpu(which):
    from kbv.eval_f32 import F32,pinned_log,sqrt_rn
    np=pytest.importorskip('numpy')
    bits=np.concatenate((np.array(SPECIALS,np.uint32),np.random.default_rng(7123).integers(0,2**32,2048,dtype=np.uint32)))
    x=bits.view(np.float32);host=np.empty_like(x)
    rep=device.build_kernel(CFG,HERE/'pinned_device.rs','pinned_interpreter')
    assert rep.ok,rep.violations
    lib=ctypes.CDLL(str(EB.build_host_cdylib(CFG,'pinned_interpreter_host',HERE/'pinned_host.rs')))
    lib.kbv_pinned(ctypes.c_void_p(x.ctypes.data),ctypes.c_void_p(host.ctypes.data),ctypes.c_uint64(len(x)),ctypes.c_uint32(which))
    with cuda.Gpu() as g:
        fn=g.function(g.load_ptx(rep.ptx),'pinned_kernel');src,out=g.upload_bytes(x),g.alloc(x.nbytes)
        try:
            g.launch(fn,((len(x)+255)//256,1,1),(256,1,1),0,[ctypes.c_uint64(src),ctypes.c_uint64(out),ctypes.c_uint64(len(x)),ctypes.c_uint32(which)])
            got=g.download_array(out,x.shape,np.float32)
        finally:g.free(src);g.free(out)
    operation=pinned_log if which==0 else sqrt_rn
    for b,h,d in zip(bits,host.view(np.uint32),got.view(np.uint32)):
        value=operation(F32(int(b)))
        assert value.feq(F32(int(h))) and value.feq(F32(int(d))),hex(int(b))


def _reference(name, d):
    np = pytest.importorskip("numpy")
    if name == "erf":
        torch = pytest.importorskip("torch")
        return torch.special.erf(torch.from_numpy(d)).numpy()
    return {"log": np.log, "log1p": np.log1p, "expm1": np.expm1, "tanh": np.tanh, "sqrt": np.sqrt}[name](d)


@pytest.mark.parametrize("which", sorted(FUNCS), ids=[FUNCS[w][0] for w in sorted(FUNCS)])
def test_pinned_host_device(which):
    np = pytest.importorskip("numpy")
    name, max_ulp, mode = FUNCS[which]
    rep = device.build_kernel(CFG, HERE / "pinned_device.rs", "pinned_selftest")
    assert rep.ok, rep.violations
    lib = ctypes.CDLL(str(EB.build_host_cdylib(CFG, "pinned_selftest_host", HERE / "pinned_host.rs")))
    exhaustive = os.environ.get("KBV_EXHAUSTIVE") == "1"
    step, span = (1 if exhaustive else 251), 1 << 24
    # generated lazily: all 2^32 inputs at once would not fit in memory
    chunks = [np.array(SPECIALS, np.uint32)]
    chunks = (c for g in (chunks, (np.arange(s, s + span, step, dtype=np.uint64).astype(np.uint32)
                                   for s in range(0, 1 << 32, span))) for c in g)
    worst, worst_x, count = 0.0, None, 0
    with cuda.Gpu() as g:
        fn = g.function(g.load_ptx(rep.ptx), "pinned_kernel")
        for bits in chunks:
            x = bits.view(np.float32)
            n = x.size
            dx, dy = g.upload_bytes(x), g.alloc(n * 4)
            g.launch(fn, ((n + 255) // 256, 1, 1), (256, 1, 1), 0,
                     [ctypes.c_uint64(dx), ctypes.c_uint64(dy), ctypes.c_uint64(n), ctypes.c_uint32(which)])
            yd = g.download_array(dy, (n,), np.float32)
            g.free(dx)
            g.free(dy)
            yh = np.empty_like(x)
            lib.kbv_pinned(ctypes.c_void_p(x.ctypes.data), ctypes.c_void_p(yh.ctypes.data), ctypes.c_uint64(n),
                           ctypes.c_uint32(which))
            same = yd.view(np.uint32) == yh.view(np.uint32)
            if mode == "feq":
                same |= np.isnan(yd) & np.isnan(yh)
            bad = np.flatnonzero(~same)
            assert bad.size == 0, f"{name}: {bad.size} host/device mismatches; first x bits {int(bits[bad[0]]):#010x}: " \
                                  f"device {int(yd.view(np.uint32)[bad[0]]):#010x} host {int(yh.view(np.uint32)[bad[0]]):#010x}"
            assert bool(np.isnan(yd[np.isnan(x)]).all()), f"{name}: a NaN input must give a NaN"
            # documented accuracy on finite results (tested, not proved)
            with np.errstate(all="ignore"):
                ref = _reference(name, x.astype(np.float64))
                fin = np.isfinite(x) & np.isfinite(ref) & (np.abs(ref) <= 3.4028234663852886e38)
                r32 = ref[fin].astype(np.float32)
                ulp = np.spacing(np.abs(r32)).astype(np.float64)
                err = np.abs(yh[fin].astype(np.float64) - ref[fin]) / ulp
            count += int(n)
            if err.size and err.max() > worst:
                worst, worst_x = float(err.max()), float(x[fin][int(np.argmax(err))])
    report = os.environ.get("KBV_PINNED_REPORT")
    if report:
        p = Path(report)
        doc = json.loads(p.read_text()) if p.is_file() else {}
        doc[name] = {"inputs": count, "exhaustive": exhaustive, "host_equals_device": True,
                     "max_ulp": round(worst, 3), "at": worst_x}
        p.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    assert worst <= max_ulp, f"{name}: max error {worst:.3f} ulp at {worst_x!r} exceeds the documented {max_ulp}"
