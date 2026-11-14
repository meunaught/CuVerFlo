// K=1 shape-specific CUDA rule, owner authorized 2026-10-15.
// Task-specific stored index map.
#![cfg_attr(target_arch = "nvptx64", no_std)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
verus! {
pub open spec fn terms(a:Seq<f32>,b:Seq<f32>,m:nat,k:nat,n:nat,c:int,i:int,j:int)->Seq<f32> {
    Seq::new(k,|r:int| fmul(a[(c*m+i)*k+r],b[(c*k+r)*n+j]))
}
pub open spec fn pre(a:Seq<f32>,b:Seq<f32>,batch:nat,m:nat,k:nat,n:nat)->bool {
    batch==1 && m==k && k==n && (forall|i:int,j:int| 0<=i<m && 0<=j<m && i > j ==> #[trigger] is_zero(a[i*m+j]) && #[trigger] is_zero(b[i*m+j])) && a.len()==batch*m*k && b.len()==batch*k*n
}
pub open spec fn cell_ok(a:Seq<f32>,b:Seq<f32>,m:nat,k:nat,n:nat,y:Seq<f32>,q:int,ord:Order)->bool {
    let ts=terms(a,b,m,k,n,(q/n as int)/m as int,(q/n as int)%m as int,q%n as int);
    if (q/n as int)%m as int > q%n as int {feq(y[q],0.0f32)} else {if k==1 && (a.len()>1 || b.len()>1) {feq(y[q],ts[0])} else {in_order(y[q],ts,ord)}}
}
pub open spec fn post(a:Seq<f32>,b:Seq<f32>,batch:nat,m:nat,k:nat,n:nat,y:Seq<f32>,ord:Order)->bool {
    y.len()==batch*m*n && forall|q:int| 0<=q<y.len() ==> #[trigger] cell_ok(a,b,m,k,n,y,q,ord)
}
} // verus!
