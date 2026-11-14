#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
verus! {
pub open spec fn pre(a:Seq<f32>,b:Seq<f32>,c:Seq<f32>,batch:nat,heads:nat,l:nat,s:nat,e:nat,ev:nat)->bool { e>0 && ev>0 && a.len()==batch*heads*l*e && b.len()==batch*heads*s*e && c.len()==batch*heads*s*ev }

pub open spec fn scale(e:nat)->f32 {attention_scale(e as u64)}
pub open spec fn dot_terms(a:Seq<f32>,b:Seq<f32>,l:nat,s:nat,e:nat,r:int,j:int)->Seq<f32> {
 Seq::new(e,|k:int| fmul(a[r*e as int+k],b[((r/l as int)*s as int+j)*e as int+k]))
}
pub open spec fn scores(a:Seq<f32>,b:Seq<f32>,l:nat,s:nat,e:nat,r:int,o:Order)->Seq<f32> {
 Seq::new(s,|j:int| fmul(reduce(o,dot_terms(a,b,l,s,e,r,j)),scale(e)))
}
pub open spec fn select_max(a:f32,b:f32)->f32 {
 if is_nan(a) {a} else if is_nan(b)||ieee_lt(a,b) {b} else {a}
}
pub open spec fn rmax(xs:Seq<f32>)->f32 decreases xs.len(), {
 if xs.len()==0 {0.0f32} else if xs.len()==1 {xs[0]}
 else {select_max(rmax(xs.drop_last()),xs.last())}
}
pub proof fn lemma_max_step(a:f32,b:f32,xs:Seq<f32>,j:int)
 requires 1<=j<xs.len(),feq(a,rmax(xs.take(j))),feq(b,xs[j]),
 ensures feq(select_max(a,b),rmax(xs.take(j+1))),
{
 assert(xs.take(j+1).drop_last()=~=xs.take(j));
}
pub open spec fn exps(xs:Seq<f32>)->Seq<f32> {
 Seq::new(xs.len(),|i:int| fexp(fsub(xs[i],rmax(xs))))
}
pub open spec fn weighted(c:Seq<f32>,l:nat,s:nat,ev:nat,r:int,col:int,es:Seq<f32>,z:f32)->Seq<f32> {
 Seq::new(s,|j:int| fmul(fdiv(es[j],z),c[((r/l as int)*s as int+j)*ev as int+col]))
}
pub open spec fn value(a:Seq<f32>,b:Seq<f32>,c:Seq<f32>,batch:nat,heads:nat,l:nat,s:nat,e:nat,ev:nat,q:int,o:Order)->f32 {
 if s==0 {0.0f32} else {
  let r=q/ev as int;let es=exps(scores(a,b,l,s,e,r,o));
  reduce(o,weighted(c,l,s,ev,r,q%ev as int,es,reduce(o,es)))
 }
}

pub open spec fn cell_ok(a:Seq<f32>,b:Seq<f32>,c:Seq<f32>,batch:nat,heads:nat,l:nat,s:nat,e:nat,ev:nat,y:Seq<f32>,q:int,o:Order)->bool { feq(y[q],value(a,b,c,batch,heads,l,s,e,ev,q,o)) }
pub open spec fn post(a:Seq<f32>,b:Seq<f32>,c:Seq<f32>,batch:nat,heads:nat,l:nat,s:nat,e:nat,ev:nat,y:Seq<f32>,o:Order)->bool {
    y.len()==batch*heads*l*ev && forall|q:int| 0<=q<y.len() ==> #[trigger] cell_ok(a,b,c,batch,heads,l,s,e,ev,y,q,o)
}
} // verus!
