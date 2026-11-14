#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
verus! {
pub open spec fn term(x:f32,y:f32)->f32 { if ieee_lt(if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}},1.0f32) {fdiv(fmul(fmul(0.5f32,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}),if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}),1.0f32)} else {fsub(if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}},fmul(0.5f32,1.0f32))} }
pub open spec fn pre(a:Seq<f32>,b:Seq<f32>,n:nat)->bool { a.len()==n && b.len()==n }

pub open spec fn terms(a:Seq<f32>,b:Seq<f32>)->Seq<f32> {
    Seq::new(a.len(),|i:int| term(a[i],b[i]))
}
pub open spec fn value(a:Seq<f32>,b:Seq<f32>,n:nat,q:int,o:Order)->f32 {
    fmul(reduce(o,terms(a,b)),fdiv(1.0f32,u64_to_f32(n as u64)))
}

pub open spec fn cell_ok(a:Seq<f32>,b:Seq<f32>,n:nat,y:Seq<f32>,q:int,o:Order)->bool { feq(y[q],value(a,b,n,q,o)) }
pub open spec fn post(a:Seq<f32>,b:Seq<f32>,n:nat,y:Seq<f32>,o:Order)->bool {
    y.len()==1 && forall|q:int| 0<=q<y.len() ==> #[trigger] cell_ok(a,b,n,y,q,o)
}
} // verus!
