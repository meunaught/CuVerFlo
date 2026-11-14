#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*; use vstd::prelude::*;
verus! {
pub open spec fn pre(a:Seq<f32>,x:Seq<f32>,n:nat,m:nat)->bool {a.len()==n && x.len()==n*m}
pub open spec fn post(a:Seq<f32>,x:Seq<f32>,n:nat,m:nat,y:Seq<f32>)->bool {
 y.len()==n*m && forall|i:int| 0<=i<y.len() ==> #[trigger] feq(y[i],fmul(a[i/m as int],x[i]))
}
}
