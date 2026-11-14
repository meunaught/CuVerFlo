"""V2b-f64 (harness/kbv/v2b64.py, docs/07 §2): the f32 -> f64 substitution, the pinned float64 functions of the
shim (accuracy against mpmath, special values) and the spec-check step (skipped when the pinned Verus toolchain,
PyTorch or mpmath is not available)."""
from __future__ import annotations

import ctypes
import hashlib
import math
import struct
from pathlib import Path

import pytest

from kbv import config, v2b64 as V64
from kbv.config import ConfigError
from kbv.toolchain import locate_verus

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)

needs_verus = pytest.mark.skipif(locate_verus(CFG) is None, reason="Verus not available (kbv toolchain fetch)")


def test_to_f64_substitutes_every_f32_token():
    src = "fn g(a: f32, v: &Vec<f32>) -> f32 { let z = 0.0f32; f32::MAX + a }  // my_f32 f32x"
    out = V64.to_f64(src)
    assert out == "fn g(a: f64, v: &Vec<f64>) -> f64 { let z = 0.0f64; f64::MAX + a }  // my_f32 f32x"


def test_to_f64_refuses_bit_manipulation():
    with pytest.raises(ConfigError):
        V64.to_f64("let b = f_bits(x);")
    with pytest.raises(ConfigError):
        V64.to_f64("let x = f_from_bits(0x7f80_0000u32);")


FUNCS = ["exp", "log", "log1p", "expm1", "tanh", "erf"]


def _shim_lib():
    from kbv import entrybuild as EB
    arms = "\n".join(f"            {i} => {n}_f64_pinned(x[j])," for i, n in enumerate(FUNCS))
    src = V64.SHIM + f'''
#[no_mangle]
pub extern "C" fn kbv_pinned64(x: *const f64, y: *mut f64, n: u64, which: u32) {{
    let (x, y) = unsafe {{ (core::slice::from_raw_parts(x, n as usize), core::slice::from_raw_parts_mut(y, n as usize)) }};
    for j in 0..x.len() {{
        y[j] = match which {{
{arms}
            _ => f64::NAN,
        }};
    }}
}}
'''
    base, ht = EB._host_rustc(CFG)
    out = CFG.build / "host64" / ("shim_" + hashlib.sha256(src.encode()).hexdigest()[:16])
    lib = out / f"shim64{ht.dylib}"
    if not lib.is_file():
        out.mkdir(parents=True, exist_ok=True)
        f = out / "shim64.rs"
        f.write_text(src, encoding="utf-8", newline="\n")
        EB._run(base + ht.link_args + ["--crate-type", "cdylib", "--crate-name", "shim64", "-A", "warnings", str(f),
                                       "-o", str(lib)], ht.env, "float64 shim test build")
    return ctypes.CDLL(str(lib))


def _run(lib, name, xs):
    np = pytest.importorskip("numpy")
    xs = np.ascontiguousarray(xs, np.float64)
    ys = np.empty_like(xs)
    lib.kbv_pinned64(ctypes.c_void_p(xs.ctypes.data), ctypes.c_void_p(ys.ctypes.data), ctypes.c_uint64(xs.size),
                     ctypes.c_uint32(FUNCS.index(name)))
    return ys


def _bits(v: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(v)))[0]


# the documented bounds: below 1 ulp, except tanh (below 2.5 ulp, as for the float32 port; measured 1.98)
MAX_ULP = {"exp": 1.0, "log": 1.0, "log1p": 1.0, "expm1": 1.0, "tanh": 2.5, "erf": 1.0}
DOMAIN = {"exp": (-745, 709.7), "log": (0, 1e300), "log1p": (-0.999999, 1e10), "expm1": (-40, 709.7),
          "tanh": (-25, 25), "erf": (-6.5, 6.5)}


def _oracle(name: str):
    mp = pytest.importorskip("mpmath")
    mp.mp.prec = 140
    return {"exp": mp.exp, "log": mp.log, "log1p": mp.log1p, "expm1": mp.expm1, "tanh": mp.tanh, "erf": mp.erf}[name], mp


@needs_verus
@pytest.mark.parametrize("name", FUNCS)
def test_pinned_f64_accuracy(name):
    np = pytest.importorskip("numpy")
    f, mp = _oracle(name)
    lib = _shim_lib()
    rng = np.random.default_rng(64 + FUNCS.index(name))
    lo, hi = DOMAIN[name]
    xs = [rng.uniform(lo, hi, 4000), rng.uniform(-1, 1, 3000), rng.standard_normal(1000) * 1e-9,
          rng.uniform(-2, 2, 2000)]
    if name == "log":
        xs = [np.exp(rng.uniform(-744, 709, 6000)), rng.uniform(0.5, 2, 3000), 1 + rng.standard_normal(1000) * 1e-7]
    if name == "log1p":
        xs = [np.expm1(rng.uniform(-30, 30, 6000)), rng.standard_normal(4000) * 1e-3]
    x = np.concatenate(xs)
    y = _run(lib, name, x)
    worst, at = 0.0, None
    for xi, yi in zip(x.tolist(), y.tolist()):
        want = f(mp.mpf(xi))
        r = float(want)
        if not (math.isfinite(r) and abs(r) >= 2.2250738585072014e-308):
            continue  # accuracy on normal results only (subnormal results carry fewer significant bits)
        err = float(abs(mp.mpf(yi) - want) / mp.mpf(math.ulp(r)))
        if err > worst:
            worst, at = err, xi
    print(f"pinned float64 {name}: max {worst:.3f} ulp at {at!r}")
    assert worst < MAX_ULP[name], f"pinned float64 {name}: {worst:.3f} ulp at {at!r}"


@needs_verus
def test_pinned_f64_special_values():
    lib = _shim_lib()
    inf, nan = math.inf, math.nan
    y = lambda n, *xs: _run(lib, n, list(xs)).tolist()
    assert [_bits(v) for v in y("exp", 0.0, -0.0, -inf, -746.0)] == [_bits(1.0), _bits(1.0), 0, 0]
    assert y("exp", inf, 709.79) == [inf, inf]
    # fdlibm's exp(1) is 2.7182818284590455 (0.68 ulp; math.e is the correctly rounded 2.718281828459045); Java's
    # StrictMath, which is fdlibm, returns the same value, so this pins the port to its source
    assert _bits(y("exp", 1.0)[0]) == _bits(2.7182818284590455)
    assert y("log", 1.0, 0.0, -0.0, inf) == [0.0, -inf, -inf, inf] and math.isnan(y("log", -1.0)[0])
    assert y("log1p", 0.0, -1.0, inf) == [0.0, -inf, inf] and math.isnan(y("log1p", -2.0)[0])
    assert _bits(y("log1p", -0.0)[0]) == _bits(-0.0) and _bits(y("expm1", -0.0)[0]) == _bits(-0.0)
    assert y("expm1", 0.0, inf, -inf, -50.0, 710.0) == [0.0, inf, -1.0, -1.0, inf]
    assert y("tanh", 0.0, inf, -inf, 30.0, -30.0) == [0.0, 1.0, -1.0, 1.0, -1.0]
    assert _bits(y("tanh", -0.0)[0]) == _bits(-0.0) and _bits(y("erf", -0.0)[0]) == _bits(-0.0)
    assert y("erf", 0.0, inf, -inf, 7.0, -7.0) == [0.0, 1.0, -1.0, 1.0, -1.0]
    for n in FUNCS:
        assert math.isnan(y(n, nan)[0]), n


@needs_verus
def test_v2b64_check_passes_and_detects_a_formula_difference():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA formula diagnostic runs on the GPU worker")
    from kbv import adapters as A, entrybuild as EB, stages as ST
    e = next(x for x in EB.entries(CFG) if x.dir.name.startswith("L1-047"))
    ad = A.load_adapter(e.dir)
    assert ST.v2b64_check(CFG, e, ad)["result"] == ST.PASS
    # a reference off by a relative 1e-8 (far below float32 resolution, far above the tolerance) is rejected
    run_ref = ad.run_ref
    ad.run_ref = lambda lib, case, *a: [y * (1 + 1e-8) for y in run_ref(lib, case, *a)]
    res = ST.v2b64_check(CFG, e, ad)
    assert res["result"] == ST.FAIL and any(r["result"] == ST.FAIL for r in res["cases"])


def test_v2b64_check_requires_a_declaration():
    from kbv import stages as ST

    class Ad:
        CLAIM = "G2"
    assert ST.v2b64_check(CFG, None, Ad())["result"] == ST.FAIL
    Ad.V2B64_NA = "bitwise at float32"
    assert ST.v2b64_check(CFG, None, Ad()) == {"result": "N/A", "reason": "bitwise at float32"}
