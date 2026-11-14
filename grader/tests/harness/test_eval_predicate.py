"""Independent numeric vectors and predicate witnesses, including failure outcomes."""
from fractions import Fraction
from pathlib import Path
import random

import pytest

from kbv.eval_f32 import F32, ZERO, NAN, pinned_exp, reduce_order
from kbv.eval_predicate import Predicate

ROOT = Path(__file__).resolve().parents[2]


def spec(task):
    return next((ROOT / "entries").glob(f"L1-{task:03}-*/spec/spec.rs")).read_text()


def test_binary32_known_rounding_and_specials():
    assert F32.rounded(Fraction(1, 1 << 150)).bits == 0
    assert F32.rounded(Fraction(3, 1 << 150)).bits == 2
    assert F32.rounded(Fraction(1) + Fraction(1, 1 << 24)).bits == 0x3f800000
    assert F32(0x80000000).add(F32(0x80000000)).bits == 0x80000000
    assert F32(0x80000000).add(ZERO).bits == 0
    assert F32(0x7f800000).mul(ZERO).nan
    assert ZERO.div(ZERO).nan
    assert F32(0xff800000).lt(F32(0x7f800000))
    assert not NAN.lt(ZERO)
    assert not ZERO.feq(F32(0x80000000))
    assert NAN.feq(F32(0xffc00123))


def test_basic_ops_against_independent_numpy_binary32():
    import numpy as np
    rng = random.Random(7821)
    bits = [0, 0x80000000, 1, 0x7fffff, 0x800000, 0x7f7fffff, 0x7f800000,
            0xff800000, 0x7fc00001] + [rng.randrange(1 << 32) for _ in range(256)]
    with np.errstate(all="ignore"):
        for ba, bb in zip(bits, reversed(bits)):
            a, b = F32(ba), F32(bb)
            x, y = np.array([ba, bb], dtype=np.uint32).view(np.float32)
            for method, expected in (("add", x + y), ("sub", x - y), ("mul", x * y), ("div", x / y)):
                actual = getattr(a, method)(b)
                oracle = F32(int(np.array([expected], dtype=np.float32).view(np.uint32)[0]))
                assert actual.feq(oracle), (method, hex(ba), hex(bb), actual, oracle)


def test_relu_bits_with_signed_zeros_nan_and_invalid_output():
    p = Predicate(spec(19))
    x = [F32(b) for b in (0xbf800000, 0x80000000, 0, 0x3f800000, 0x7fc01234, 0xff800000)]
    y = [ZERO, x[1], x[2], x[3], x[4], ZERO]
    assert p.check("pre", [x])["outcome"] == "TRUE"
    assert p.check("post", [x, y])["outcome"] == "TRUE"
    y[1] = ZERO
    assert p.check("post", [x, y])["outcome"] == "FALSE"


def test_sum_axis_shape_and_order_witness():
    p = Predicate(spec(47))
    x = [F32.literal(str(v)) for v in (1, 2, 3, 4, 5, 6)]
    y = [F32.literal("9"), F32.literal("12")]
    assert p.check("pre", [x, 1, 3, 2])["outcome"] == "TRUE"
    assert p.check("pre", [x, 1, 4, 2])["outcome"] == "FALSE"
    assert p.check("post", [x, 1, 3, 2, y, ("Linear",)])["outcome"] == "TRUE"
    assert p.check("post", [x, 1, 3, 2, list(reversed(y)), ("Linear",)])["outcome"] == "FALSE"
    values = [F32.literal(v) for v in ("16777216", "1", "-16777216", "1")]
    assert reduce_order(("Linear",), values) != reduce_order(("Tree", 4), values)


def test_softmax_equal_values_empty_rows_and_nan():
    p = Predicate(spec(23))
    half = F32.literal("0.5")
    assert p.check("post", [[ZERO, ZERO], 1, 2, [half, half], ("Linear",)])["outcome"] == "TRUE"
    assert p.check("post", [[ZERO, ZERO], 1, 2, [ZERO, ZERO], ("Linear",)])["outcome"] == "FALSE"
    assert p.check("post", [[], 2, 0, [], ("Linear",)])["outcome"] == "TRUE"
    assert p.check("post", [[NAN, ZERO], 1, 2, [NAN, NAN], ("Linear",)])["outcome"] == "TRUE"
    assert pinned_exp(ZERO).bits == 0x3f800000


def test_outcomes_do_not_conflate_unsupported_timeout_undefined():
    src = "use vstd::prelude::*; verus! {pub open spec fn pre(x: Seq<f32>) -> bool { true } pub open spec fn post(x: Seq<f32>, y: Seq<f32>) -> bool { EXPRESSION }}"
    assert Predicate(src.replace("EXPRESSION", "mystery(x)" )).check("post", [[], []])["outcome"] == "UNSUPPORTED"
    assert Predicate(src.replace("EXPRESSION", "bits(y[0]) == 0u32")).check("post", [[], []])["outcome"] == "UNDEFINED"
    assert Predicate(spec(19), max_steps=4).check("post", [[ZERO], [ZERO]])["outcome"] == "TIMEOUT"


def test_faithful_helper_decomposition_and_bounded_quantifier():
    s = spec(19).replace("bits(y[i]) == relu_bits(x[i])", "same(x[i], y[i])")
    s = s.replace("verus! {", "verus! { pub open spec fn same(a: f32, b: f32) -> bool { bits(b) == relu_bits(a) }")
    assert Predicate(s).check("post", [[ZERO], [ZERO]])["outcome"] == "TRUE"


def test_existential_implication_is_not_reinterpreted_as_bounded_search():
    src = "use vstd::prelude::*; verus! { pub open spec fn pre() -> bool {true} pub open spec fn post() -> bool { exists|i: int| 0 <= i < 0 ==> false } }"
    # The mathematical existential is true outside the empty guard. This
    # fragment supports only bounded universal implications, so do not return
    # false from an empty bounded search.
    assert Predicate(src).check("post", [])["outcome"] == "UNSUPPORTED"


def test_order_validation_does_not_turn_resource_exhaustion_into_false():
    src = "use vstd::prelude::*; verus! { pub open spec fn pre() -> bool {true} pub open spec fn post() -> bool { valid(Order::Linear, 65537nat) } }"
    assert Predicate(src).check("post", [])["outcome"] == "TIMEOUT"


def test_conv_transpose_stride_padding_and_dilation_against_scatter():
    libs = [(ROOT / "lib/kbv_conv/src/lib.rs").read_text()]
    p = Predicate(spec(79), libraries=libs)
    # Independent scatter oracle with integer-exact f32 terms. Gather tap
    # enumeration in the predicate must recover the same padded/strided cells.
    x = [F32.literal(str(v)) for v in (1, 2, 3)]
    w = [F32.literal(str(v)) for v in (4, 5, 6)]
    params = [1, 1, 1, 3, 3, 2, 1, 2]
    y = [ZERO] * 7
    for i, xv in enumerate(x):
        for j, wv in enumerate(w):
            t = i * 2 - 1 + j * 2
            if 0 <= t < len(y): y[t] = y[t].add(xv.mul(wv))
    assert p.check("pre", [x, w, *params])["outcome"] == "TRUE"
    assert p.check("post", [x, w, *params, y, ("Linear",)])["outcome"] == "TRUE"
    y[1] = ZERO
    assert p.check("post", [x, w, *params, y, ("Linear",)])["outcome"] == "FALSE"
    bad = [1, 1, 1, 3, 3, 0, 1, 2]
    assert p.check("pre", [x, w, *bad])["outcome"] == "FALSE"


def test_pool_scan_ties_and_last_nan_payload():
    libs = [(ROOT / "lib/kbv_pool/src/lib.rs").read_text()]
    p = Predicate(spec(42), libraries=libs)
    a, b = F32(0x7fc00001), F32(0xffc01234)
    x = [a, ZERO, F32(0x80000000), b]
    args = [x, 1, 2, 2, 2, 1, 0, 1]
    assert p.check("pre", args)["outcome"] == "TRUE"
    assert p.check("post", [*args, [b]])["outcome"] == "TRUE"
    assert p.check("post", [*args, [a]])["outcome"] == "FALSE"
