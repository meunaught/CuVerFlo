// L1-021 candidate: checks are recorded by kbv.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use vstd::prelude::*;
verus! {
pub open spec fn formula(x:f32)->f32 { fdiv(1.0f32,fadd(1.0f32,fexp(fneg(x)))) }
pub open spec fn pre(x: Seq<f32>) -> bool { true }
pub open spec fn post(x: Seq<f32>, y: Seq<f32>) -> bool {
    y.len() == x.len() && forall|i: int| 0 <= i < x.len() ==> #[trigger] feq(y[i],formula(x[i]))
}
}
