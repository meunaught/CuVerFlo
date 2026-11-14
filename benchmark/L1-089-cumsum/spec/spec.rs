#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
verus! {
pub open spec fn pre(x:Seq<f32>,rows:nat,d:nat)->bool { x.len()==rows*d }

pub open spec fn terms(x:Seq<f32>,d:nat,q:int)->Seq<f32> {
    Seq::new((q%d as int+1) as nat,|i:int| x[(q/d as int)*d as int+i])
}
pub proof fn lemma_prefix_step(acc:f32,v:f32,s:Seq<f32>,k:int)
 requires 1<=k<s.len(),feq(acc,inclusive_fold(s.take(k))),feq(v,s[k]),
 ensures feq(fadd(acc,v),inclusive_fold(s.take(k+1))),
{
 assert(s.take(k+1).drop_last()=~=s.take(k));
 lemma_feq_congruence(acc,inclusive_fold(s.take(k)),v,s[k]);
}
pub open spec fn value(x:Seq<f32>,rows:nat,d:nat,q:int,o:Order)->f32 {
    inclusive_fold(terms(x,d,q))
}

pub open spec fn cell_ok(x:Seq<f32>,rows:nat,d:nat,y:Seq<f32>,q:int,o:Order)->bool { feq(y[q],value(x,rows,d,q,o)) }
pub open spec fn post(x:Seq<f32>,rows:nat,d:nat,y:Seq<f32>,o:Order)->bool {
    y.len()==rows*d && forall|q:int| 0<=q<y.len() ==> #[trigger] cell_ok(x,rows,d,y,q,o)
}
} // verus!
