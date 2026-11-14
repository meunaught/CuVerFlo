// FALSE claim: x == x for every f32 x under the IEEE `==` operator (false when x is a NaN).
// Must be REJECTED as a failed postcondition in this file; every trusted float axiom is in scope.
use gpu_model::*;
use gpu_model::kfloat::approx::*;
use vstd::float::FloatBitsProperties;
use vstd::prelude::*;
verus! {
pub fn claim(x: f32) -> (r: bool)
    ensures r,
{
    broadcast use gpu_model::kfloat::approx::rounding;
    x == x
}
}
