//! Rust's plain f32 operators carry the same guarantees as the float bindings, with nothing imported to enable them.
use gpu_model::*;
use gpu_model::kfloat::approx::*;
use gpu_model::kfloat::facts::*;
use vstd::float::FloatBitsProperties;
use vstd::prelude::*;
verus! {
pub fn add(a: f32, b: f32) -> (r: f32) ensures feq(r, fadd(a, b)) { a + b }
pub fn sub(a: f32, b: f32) -> (r: f32) ensures feq(r, fsub(a, b)) { a - b }
pub fn mul(a: f32, b: f32) -> (r: f32) ensures feq(r, fmul(a, b)) { a * b }
pub fn div(a: f32, b: f32) -> (r: f32) ensures feq(r, fdiv(a, b)) { a / b }
pub fn lt(a: f32, b: f32) -> (r: bool) ensures r == ieee_lt(a, b) { a < b }
pub fn le(a: f32, b: f32) -> (r: bool) ensures r == ieee_le(a, b) { a <= b }
pub fn gt(a: f32, b: f32) -> (r: bool) ensures r == ieee_lt(b, a) { a > b }
pub fn ge(a: f32, b: f32) -> (r: bool) ensures r == ieee_le(b, a) { a >= b }
pub fn eq(a: f32, b: f32) -> (r: bool) ensures r == ieee_eq(a, b) { a == b }

/// Nested operators compose through the congruence of `feq`.
pub fn dot2(a: f32, b: f32, c: f32, d: f32) -> (r: f32)
    ensures feq(r, fadd(fmul(a, b), fmul(c, d))),
{
    let p = a * b;
    let q = c * d;
    let r = p + q;
    proof { lemma_feq_congruence(p, fmul(a, b), q, fmul(c, d)); }
    r
}

/// A proved fact, from Z3's IEEE theory: nothing trusted.
pub proof fn mul_commutes(a: f32, b: f32)
    ensures fmul(a, b) == fmul(b, a),
{
    lemma_mul_comm(a, b);
}

/// The rounding model, opt-in: a bound on one addition.
pub fn add_bound(a: f32, b: f32) -> (r: f32)
    requires a.is_finite_spec(), b.is_finite_spec(), rabs(a as real + b as real) <= big(),
    ensures
        r.is_finite_spec(),
        rabs(r as real - (a as real + b as real)) <= unit() * rabs(a as real + b as real),
{
    broadcast use gpu_model::kfloat::approx::rounding;
    a + b
}
}
