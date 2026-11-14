use gpu_model::*;
use vstd::prelude::*;
verus! {
pub fn client(a:f32,b:f32,c:f32)->(r:f32)
    ensures feq(r,ffma(a,b,c)),
{ f_fma(a,b,c) }
pub proof fn nan_category(a:f32,b:f32,c:f32)
    requires is_nan(a),
    ensures is_nan(ffma(a,b,c)),
{ axiom_fma_nan(a,b,c); }
}
