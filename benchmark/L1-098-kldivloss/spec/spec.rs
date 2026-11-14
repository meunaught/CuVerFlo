#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
verus! {
pub open spec fn term(x:f32,y:f32)->f32 { fsub(if (ieee_le(y,0.0f32) && ieee_le(0.0f32,y)) {0.0f32} else {fmul(y,flog(y))},fmul(y,flog(x))) }
pub open spec fn pre(a:Seq<f32>,b:Seq<f32>,n:nat,rows:nat)->bool { a.len()==n && b.len()==n && (rows==0 ==> n==0) && (rows>0 ==> n%rows==0) }

pub open spec fn terms(a:Seq<f32>,b:Seq<f32>)->Seq<f32> {
    Seq::new(a.len(),|i:int| term(a[i],b[i]))
}
pub open spec fn value(a:Seq<f32>,b:Seq<f32>,n:nat,rows:nat,q:int,o:Order)->f32 {
    fdiv(reduce(o,terms(a,b)),u64_to_f32(rows as u64))
}

pub open spec fn cell_ok(a:Seq<f32>,b:Seq<f32>,n:nat,rows:nat,y:Seq<f32>,q:int,o:Order)->bool { feq(y[q],value(a,b,n,rows,q,o)) }
pub open spec fn post(a:Seq<f32>,b:Seq<f32>,n:nat,rows:nat,y:Seq<f32>,o:Order)->bool {
    y.len()==1 && forall|q:int| 0<=q<y.len() ==> #[trigger] cell_ok(a,b,n,rows,y,q,o)
}
} // verus!
