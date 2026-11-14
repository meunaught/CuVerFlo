// FALSE claim: binary32 addition is associative, (a + b) + c == a + (b + c) up to NaN payload
// (fails e.g. at a = 1e20, b = -1e20, c = 1). Must be REJECTED as a failed assertion in this file.
use gpu_model::*;
use gpu_model::kfloat::approx::*;
use vstd::float::FloatBitsProperties;
use vstd::prelude::*;
verus! {
pub fn claim(a: f32, b: f32, c: f32) {
    broadcast use gpu_model::kfloat::approx::rounding;
    let ab = a + b;
    let l = ab + c;
    let bc = b + c;
    let r = a + bc;
    proof {
        lemma_feq_congruence(ab, fadd(a, b), c, c);
        lemma_feq_congruence(a, a, bc, fadd(b, c));
    }
    assert(feq(l, r));
}
}
