// FALSE claim: binary32 addition of finite, non-overflowing operands is exact (e.g. 1.0 + 2^-30 rounds to 1.0).
// Must be REJECTED as a failed postcondition in this file; every trusted float axiom is in scope.
use gpu_model::*;
use gpu_model::kfloat::approx::*;
use vstd::float::FloatBitsProperties;
use vstd::prelude::*;
verus! {
pub fn claim(a: f32, b: f32) -> (r: f32)
    requires a.is_finite_spec(), b.is_finite_spec(), rabs(a as real + b as real) <= big(),
    ensures r as real == a as real + b as real,
{
    broadcast use gpu_model::kfloat::approx::rounding;
    a + b
}
}
