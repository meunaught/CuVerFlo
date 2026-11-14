// A claim the model does NOT support: an f64 sum is the IEEE sum, up to a NaN's bits. Must be REJECTED as a
// failed postcondition in this file: every axiom of `kfloat` is stated for f32, and none may fire on an f64
// operator. Every trusted float axiom is in scope.
use gpu_model::*;
use gpu_model::kfloat::approx::*;
use vstd::float::FloatBitsProperties;
use vstd::prelude::*;
verus! {
pub fn claim(a: f64, b: f64) -> (r: f64)
    ensures r == a + b || (r.is_nan_spec() && (a + b).is_nan_spec()),
{
    broadcast use gpu_model::kfloat::approx::rounding;
    a + b
}
}
