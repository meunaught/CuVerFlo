#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
verus! {
pub open spec fn pre(x:Seq<f32>,d0:nat,d1:nat,d2:nat)->bool { d1>0 && x.len()==d0*d1*d2 }

pub open spec fn column(x:Seq<f32>,d1:nat,d2:nat,q:int)->Seq<f32> {
    Seq::new(d1,|i:int| x[((q/d2 as int)*d1 as int+i)*d2 as int+q%d2 as int])
}
pub open spec fn winner(s:Seq<f32>)->int
    recommends s.len()>0,
    decreases s.len(),
{
    if s.len()<=1 {0} else {
        let j=winner(s.drop_last()); let a=s[j]; let b=s.last();
        if !is_nan(a) && (is_nan(b) || ieee_lt(a,b)) {s.len() as int-1} else {j}
    }
}
pub open spec fn value(x:Seq<f32>,d0:nat,d1:nat,d2:nat,q:int,o:Order)->u32 {
    let ts=column(x,d1,d2,q); bits(ts[winner(ts)])
}

pub open spec fn cell_ok(x:Seq<f32>,d0:nat,d1:nat,d2:nat,y:Seq<f32>,q:int,o:Order)->bool { bits(y[q])==value(x,d0,d1,d2,q,o) }
pub open spec fn post(x:Seq<f32>,d0:nat,d1:nat,d2:nat,y:Seq<f32>,o:Order)->bool {
    y.len()==d0*d2 && forall|q:int| 0<=q<y.len() ==> #[trigger] cell_ok(x,d0,d1,d2,y,q,o)
}
} // verus!
