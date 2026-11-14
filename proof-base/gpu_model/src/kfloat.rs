//! `kfloat`: what Rust's plain f32 operators mean to Verus. TRUSTED where marked (docs/03-semantics.md §3).
//!
//! vstd specifies an executable `a + b` only by a receipt, `add_ensures(a, b, o)`, with no axiom saying what
//! `o` is. Each trusted axiom below is triggered on such a receipt, so a kernel just writes `a * x + b`. Three
//! layers:
//!
//!   ieee    TRUSTED: an exec operator is the spec operator, up to a NaN's bits; a comparison is exact.
//!   facts   PROVED by(bit_vector) from Z3's IEEE theory; nothing is trusted.
//!   approx  TRUSTED: the IEEE rounding model over `real`, with proved lemmas on real sums and dots.
use crate::float::*;
use vstd::prelude::*;
// Ghost-only names: absent from the erased device build.
#[cfg(verus_keep_ghost)]
use vstd::float::FloatBitsProperties;
#[cfg(verus_keep_ghost)]
use vstd::std_specs::cmp::{eq_ensures, ge_ensures, gt_ensures, le_ensures, lt_ensures};
#[cfg(verus_keep_ghost)]
use vstd::std_specs::ops::{add_ensures, div_ensures, mul_ensures, sub_ensures};

verus! {

pub mod ieee {
    use super::*;

    // ---- TRUSTED. Rust and an IEEE platform (`.rn`, no FTZ, no contraction: the PTX scan) back these: only a
    // NaN result's bits are left open.
    pub broadcast axiom fn add_leaf(a: f32, b: f32, o: f32)
        ensures #[trigger] add_ensures::<f32>(a, b, o) ==> feq(o, fadd(a, b));
    pub broadcast axiom fn sub_leaf(a: f32, b: f32, o: f32)
        ensures #[trigger] sub_ensures::<f32>(a, b, o) ==> feq(o, fsub(a, b));
    pub broadcast axiom fn mul_leaf(a: f32, b: f32, o: f32)
        ensures #[trigger] mul_ensures::<f32>(a, b, o) ==> feq(o, fmul(a, b));
    pub broadcast axiom fn div_leaf(a: f32, b: f32, o: f32)
        ensures #[trigger] div_ensures::<f32>(a, b, o) ==> feq(o, fdiv(a, b));

    // ---- TRUSTED. A comparison is exact: Rust specifies it fully, and a bool has no NaN bits.
    pub broadcast axiom fn lt_leaf(a: f32, b: f32, o: bool)
        ensures #[trigger] lt_ensures::<f32>(a, b, o) ==> o == ieee_lt(a, b);
    pub broadcast axiom fn le_leaf(a: f32, b: f32, o: bool)
        ensures #[trigger] le_ensures::<f32>(a, b, o) ==> o == ieee_le(a, b);
    pub broadcast axiom fn gt_leaf(a: f32, b: f32, o: bool)
        ensures #[trigger] gt_ensures::<f32>(a, b, o) ==> o == ieee_lt(b, a);
    pub broadcast axiom fn ge_leaf(a: f32, b: f32, o: bool)
        ensures #[trigger] ge_ensures::<f32>(a, b, o) ==> o == ieee_le(b, a);
    pub broadcast axiom fn eq_leaf(a: f32, b: f32, o: bool)
        ensures #[trigger] eq_ensures::<f32>(a, b, o) ==> o == ieee_eq(a, b);

    /// In force in every crate that imports `gpu_model`, so a kernel just writes `a * x + b`.
    #[cfg_attr(verus_keep_ghost, verifier::broadcast_use_by_default_when_this_crate_is_imported)]
    pub broadcast group ops {
        add_leaf, sub_leaf, mul_leaf, div_leaf,
        lt_leaf, le_leaf, gt_leaf, ge_leaf, eq_leaf,
    }
}

pub mod facts {
    use super::*;

    // PROVED by(bit_vector). Called by hand, like lemmas: a broadcast trigger on a built-in op never fires.
    pub proof fn lemma_mul_comm(a: f32, b: f32)
        ensures a * b == b * a,
    {
        assert(a * b == b * a) by(bit_vector);
    }

    /// Unbounded, it needs a raised rlimit: about 12 s, paid once when the library builds.
    #[verifier::rlimit(200)]
    pub proof fn lemma_add_comm(a: f32, b: f32)
        ensures a + b == b + a,
    {
        assert(a + b == b + a) by(bit_vector);
    }

    pub proof fn lemma_lt_flip(a: f32, b: f32)
        ensures (a < b) == (b > a),
    {
        assert((a < b) == (b > a)) by(bit_vector);
    }

    pub proof fn lemma_le_flip(a: f32, b: f32)
        ensures (a <= b) == (b >= a),
    {
        assert((a <= b) == (b >= a)) by(bit_vector);
    }

    /// `x * 1.0` is `x`, except for a NaN's bits.
    pub proof fn lemma_mul_one(a: f32)
        ensures !a.ieee_is_nan() ==> a * 1.0f32 == a,
    {
        assert(!a.ieee_is_nan() ==> a * 1.0f32 == a) by(bit_vector);
    }

    /// `x + -0.0` is `x` (but `x + 0.0` is not, at `x = -0.0`).
    pub proof fn lemma_add_neg_zero(a: f32)
        ensures !a.ieee_is_nan() ==> a + (-0.0f32) == a,
    {
        assert(!a.ieee_is_nan() ==> a + (-0.0f32) == a) by(bit_vector);
    }
}

pub mod approx {
    use super::*;

    pub open spec fn rabs(x: real) -> real { if x < 0real { -x } else { x } }

    /// Unit roundoff of binary32 round-to-nearest, 2^-24. Written as a decimal: a quotient of literals
    /// multiplying a variable is nonlinear to Z3, and the proof fails.
    pub open spec fn unit() -> real { 0.000000059604644775390625real }

    /// An absolute bound on the underflow error of a product, at least 2^-150 (half the smallest subnormal).
    /// 1e-40 is larger, so the axiom using it is weaker, and still true.
    pub open spec fn eta() -> real { 0.0000000000000000000000000000000000000001real }

    /// 2^127: a real sum or product at most this large does not overflow binary32 (max ~ 2^128).
    pub open spec fn big() -> real { 170141183460469231731687303715884105728real }

    // ---- TRUSTED. The standard rounding model of IEEE binary32, round to nearest, no FTZ:
    //   fl(a + b) = (a + b)(1 + d),          |d| <= u   (sums and differences are exact when subnormal)
    //   fl(a * b) = (a * b)(1 + d) + e,      |d| <= u, |e| <= 2^-150
    // given finite operands and no overflow; the result is then finite. `x as real` is the exact value of a
    // finite float.
    pub broadcast axiom fn add_round(a: f32, b: f32, o: f32)
        ensures #[trigger] add_ensures::<f32>(a, b, o) && a.is_finite_spec() && b.is_finite_spec()
            && rabs(a as real + b as real) <= big() ==>
                o.is_finite_spec()
                && rabs(o as real - (a as real + b as real)) <= unit() * rabs(a as real + b as real);
    pub broadcast axiom fn sub_round(a: f32, b: f32, o: f32)
        ensures #[trigger] sub_ensures::<f32>(a, b, o) && a.is_finite_spec() && b.is_finite_spec()
            && rabs(a as real - b as real) <= big() ==>
                o.is_finite_spec()
                && rabs(o as real - (a as real - b as real)) <= unit() * rabs(a as real - b as real);
    pub broadcast axiom fn mul_round(a: f32, b: f32, o: f32)
        ensures #[trigger] mul_ensures::<f32>(a, b, o) && a.is_finite_spec() && b.is_finite_spec()
            && rabs(a as real * b as real) <= big() ==>
                o.is_finite_spec()
                && rabs(o as real - a as real * b as real)
                    <= unit() * rabs(a as real * b as real) + eta();

    // ---- TRUSTED. On finite floats, a comparison is the comparison of their real values: IEEE orders finite
    // floats by value, and -0.0, 0.0 are both the real 0.
    pub broadcast axiom fn lt_real(a: f32, b: f32, o: bool)
        ensures #[trigger] lt_ensures::<f32>(a, b, o) && a.is_finite_spec() && b.is_finite_spec() ==>
            o == ((a as real) < (b as real));
    pub broadcast axiom fn le_real(a: f32, b: f32, o: bool)
        ensures #[trigger] le_ensures::<f32>(a, b, o) && a.is_finite_spec() && b.is_finite_spec() ==>
            o == ((a as real) <= (b as real));
    pub broadcast axiom fn gt_real(a: f32, b: f32, o: bool)
        ensures #[trigger] gt_ensures::<f32>(a, b, o) && a.is_finite_spec() && b.is_finite_spec() ==>
            o == ((a as real) > (b as real));
    pub broadcast axiom fn ge_real(a: f32, b: f32, o: bool)
        ensures #[trigger] ge_ensures::<f32>(a, b, o) && a.is_finite_spec() && b.is_finite_spec() ==>
            o == ((a as real) >= (b as real));

    pub broadcast group rounding {
        add_round, sub_round, mul_round,
        lt_real, le_real, gt_real, ge_real,
    }

    // ---- PROVED. Real sums over index ranges [lo, hi). Order-free by construction: any kernel order is related
    // to them by the lemmas below, which are real (exact) arithmetic.
    pub open spec fn rsum(s: Seq<f32>, lo: int, hi: int) -> real
        decreases hi - lo,
    {
        if hi <= lo { 0real } else { rsum(s, lo, hi - 1) + s[hi - 1] as real }
    }

    pub open spec fn rabs_sum(s: Seq<f32>, lo: int, hi: int) -> real
        decreases hi - lo,
    {
        if hi <= lo { 0real } else { rabs_sum(s, lo, hi - 1) + rabs(s[hi - 1] as real) }
    }

    /// The dot product of a and b over [lo, hi), in reals.
    pub open spec fn rdot(a: Seq<f32>, b: Seq<f32>, lo: int, hi: int) -> real
        decreases hi - lo,
    {
        if hi <= lo { 0real } else { rdot(a, b, lo, hi - 1) + a[hi - 1] as real * b[hi - 1] as real }
    }

    pub open spec fn rabs_dot(a: Seq<f32>, b: Seq<f32>, lo: int, hi: int) -> real
        decreases hi - lo,
    {
        if hi <= lo { 0real } else {
            rabs_dot(a, b, lo, hi - 1) + rabs(a[hi - 1] as real * b[hi - 1] as real)
        }
    }

    pub proof fn lemma_zero_real()
        ensures 0.0f32 as real == 0real,
    {
        assert(0.0f32 as real == 0real) by(bit_vector);
    }

    /// |rsum| <= rabs_sum, and rabs_sum >= 0.
    pub proof fn lemma_rsum_abs(s: Seq<f32>, lo: int, hi: int)
        ensures rabs(rsum(s, lo, hi)) <= rabs_sum(s, lo, hi), 0real <= rabs_sum(s, lo, hi),
        decreases hi - lo,
    {
        if lo < hi { lemma_rsum_abs(s, lo, hi - 1); }
    }

    /// rabs_sum grows with the range.
    pub proof fn lemma_rabs_sum_mono(s: Seq<f32>, lo: int, k: int, hi: int)
        requires lo <= k <= hi,
        ensures rabs_sum(s, lo, k) <= rabs_sum(s, lo, hi), rabs_sum(s, k, hi) <= rabs_sum(s, lo, hi),
    {
        lemma_rabs_sum_split(s, lo, k, hi);
        lemma_rsum_abs(s, lo, k);
        lemma_rsum_abs(s, k, hi);
    }

    /// Splitting a range: what a tree or tiled reduction needs.
    pub proof fn lemma_rsum_split(s: Seq<f32>, lo: int, k: int, hi: int)
        requires lo <= k <= hi,
        ensures rsum(s, lo, hi) == rsum(s, lo, k) + rsum(s, k, hi),
        decreases hi - k,
    {
        if k < hi { lemma_rsum_split(s, lo, k, hi - 1); }
    }

    pub proof fn lemma_rabs_sum_split(s: Seq<f32>, lo: int, k: int, hi: int)
        requires lo <= k <= hi,
        ensures rabs_sum(s, lo, hi) == rabs_sum(s, lo, k) + rabs_sum(s, k, hi),
        decreases hi - k,
    {
        if k < hi { lemma_rabs_sum_split(s, lo, k, hi - 1); }
    }

    pub proof fn lemma_rdot_abs(a: Seq<f32>, b: Seq<f32>, lo: int, hi: int)
        ensures rabs(rdot(a, b, lo, hi)) <= rabs_dot(a, b, lo, hi), 0real <= rabs_dot(a, b, lo, hi),
        decreases hi - lo,
    {
        if lo < hi { lemma_rdot_abs(a, b, lo, hi - 1); }
    }

    pub proof fn lemma_rabs_dot_mono(a: Seq<f32>, b: Seq<f32>, lo: int, k: int, hi: int)
        requires lo <= k <= hi,
        ensures rabs_dot(a, b, lo, k) <= rabs_dot(a, b, lo, hi),
        decreases hi - k,
    {
        if k < hi {
            lemma_rabs_dot_mono(a, b, lo, k, hi - 1);
        }
    }
}

} // verus!
