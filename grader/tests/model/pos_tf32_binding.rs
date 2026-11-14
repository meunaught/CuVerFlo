use gpu_model::*;
use vstd::prelude::*;
verus! {
pub fn explicit_tf32_operand(x:f32)->(r:f32)
 ensures feq(r,fround_tf32(x)),
{f_round_tf32(x)}
pub proof fn nan_stays_nan(x:f32)
 requires is_nan(x),
 ensures is_nan(fround_tf32(x)),
{axiom_tf32_nan(x);}
}
