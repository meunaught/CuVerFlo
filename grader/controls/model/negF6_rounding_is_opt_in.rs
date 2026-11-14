// A TRUE claim that needs the rounding model, made WITHOUT `broadcast use gpu_model::kfloat::approx::rounding`.
// Must be REJECTED as a failed postcondition in this file: the rounding axioms are opt-in, and must not reach a
// kernel that did not ask for them. `add_bound` in tests/model/pos07_kfloat_plain_ops.rs is the same claim with
// the group in use, and verifies.
use gpu_model::*;
use gpu_model::kfloat::approx::*;
use vstd::float::FloatBitsProperties;
use vstd::prelude::*;
verus! {
pub fn claim(a: f32, b: f32) -> (r: f32)
    requires a.is_finite_spec(), b.is_finite_spec(), rabs(a as real + b as real) <= big(),
    ensures
        r.is_finite_spec(),
        rabs(r as real - (a as real + b as real)) <= unit() * rabs(a as real + b as real),
{
    a + b
}
}
