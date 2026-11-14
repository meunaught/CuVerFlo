// L1-031 candidate: checks are recorded by kbv.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use vstd::prelude::*;
verus! {
pub open spec fn formula(x:f32,s:f32)->f32 { if ieee_lt(0.0f32,x) {fmul(x,1.0f32)} else {fmul(fexpm1(x),s)} }
pub open spec fn pre(x: Seq<f32>, s: f32) -> bool { true }
pub open spec fn post(x: Seq<f32>, s: f32, y: Seq<f32>) -> bool {
    y.len() == x.len() && forall|i: int| 0 <= i < x.len() ==> #[trigger] feq(y[i],formula(x[i],s))
}
}
