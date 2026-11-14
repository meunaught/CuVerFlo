use gpu_model::*;
use vstd::prelude::*;
verus! {
pub fn product(a:f32,b:f32)->(r:f32)
 ensures feq(r,fftz_mul(a,b)),
{f_ftz_mul(a,b)}
pub fn addition(a:f32,b:f32)->(r:f32)
 ensures feq(r,fftz_add(a,b)),
{f_ftz_add(a,b)}
}
