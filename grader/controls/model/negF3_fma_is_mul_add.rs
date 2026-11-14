// FALSE claim: the fused multiply-add (one rounding) equals a rounded multiply followed by a rounded add.
// Must be REJECTED as a failed postcondition in this file; every trusted float axiom is in scope.
use gpu_model::*;
use gpu_model::kfloat::approx::*;
use vstd::float::FloatBitsProperties;
use vstd::prelude::*;
verus! {
pub fn claim(a: f32, b: f32, c: f32) -> (r: f32)
    ensures feq(r, fadd(fmul(a, b), c)),
{
    broadcast use gpu_model::kfloat::approx::rounding;
    f_fma(a, b, c)
}
}
