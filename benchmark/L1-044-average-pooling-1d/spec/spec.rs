#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
verus! {
pub open spec fn pre(x:Seq<f32>,bc:nat,length:nat,k:nat,stride:nat,pad:nat,ow:nat)->bool { length>0 && k>0 && stride>0 && pad<=k/2 && length+2*pad>=k && ow==(length+2*pad-k)/(stride as int)+1 && x.len()==bc*length }

pub open spec fn lo(length:nat,k:nat,stride:nat,pad:nat,t:int)->nat {
    if (t*stride as int) < pad {0} else {(t*stride as int-pad as int) as nat}
}
pub open spec fn hi(length:nat,k:nat,stride:nat,pad:nat,t:int)->nat {
    let h=t*stride as int-pad as int+k as int;
    if h>length {length} else if h<0 {0} else {h as nat}
}
pub open spec fn terms(x:Seq<f32>,length:nat,k:nat,stride:nat,pad:nat,ow:nat,q:int)->Seq<f32> {
    let a=lo(length,k,stride,pad,q%ow as int); let z=hi(length,k,stride,pad,q%ow as int);
    Seq::new((z-a) as nat,|i:int| x[(q/ow as int)*length as int+a as int+i])
}
pub open spec fn value(x:Seq<f32>,bc:nat,length:nat,k:nat,stride:nat,pad:nat,ow:nat,q:int,o:Order)->f32 {
    fdiv(reduce(o,terms(x,length,k,stride,pad,ow,q)),u64_to_f32(k as u64))
}

pub open spec fn cell_ok(x:Seq<f32>,bc:nat,length:nat,k:nat,stride:nat,pad:nat,ow:nat,y:Seq<f32>,q:int,o:Order)->bool { feq(y[q],value(x,bc,length,k,stride,pad,ow,q,o)) }
pub open spec fn post(x:Seq<f32>,bc:nat,length:nat,k:nat,stride:nat,pad:nat,ow:nat,y:Seq<f32>,o:Order)->bool {
    y.len()==bc*ow && forall|q:int| 0<=q<y.len() ==> #[trigger] cell_ok(x,bc,length,k,stride,pad,ow,y,q,o)
}
} // verus!
