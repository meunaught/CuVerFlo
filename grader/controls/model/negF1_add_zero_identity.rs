// FALSE claim: x + 0.0 == x for every f32 x (fails at x = -0.0, where the sum is +0.0, and at NaN).
// Must be REJECTED as a failed postcondition in this file; every trusted float axiom is in scope.
use gpu_model::*;
use gpu_model::kfloat::approx::*;
use vstd::float::FloatBitsProperties;
use vstd::prelude::*;
verus! {
pub fn claim(x: f32) -> (r: f32)
    ensures r == x,
{
    broadcast use gpu_model::kfloat::approx::rounding;
    x + 0.0f32
}
}
