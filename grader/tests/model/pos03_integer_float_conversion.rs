use gpu_model::*;
use vstd::prelude::*;

verus! {
pub fn mean_divisor(sum: f32, n: u64) -> (result: f32)
    ensures feq(result, fdiv(sum, u64_to_f32(n))),
{
    let divisor = f_from_u64(n);
    f_div(sum, divisor)
}
}
