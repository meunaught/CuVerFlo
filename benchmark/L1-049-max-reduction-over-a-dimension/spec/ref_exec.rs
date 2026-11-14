#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
use spec_l1_049::*;
verus! {
global size_of usize == 8;
pub open spec fn in_domain(x:Seq<f32>,d0:nat,d1:nat,d2:nat)->bool {pre(x,d0,d1,d2) && d0<=0x100_0000_0000 && d1<=0x100_0000_0000 && d2<=0x100_0000_0000 && d0*d1*d2<=0x100_0000_0000 && d0*d2<=0x100_0000_0000}

pub fn compute_cell(x:&Vec<f32>,d0:usize,d1:usize,d2:usize,q:usize,ord:&OrderX)->(v:f32)
    requires in_domain(x@,d0 as nat,d1 as nat,d2 as nat),q<d0*d2,ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures bits(v)==value(x@,d0 as nat,d1 as nat,d2 as nat,q as int,ord@),
{

    assert(d2>0) by (nonlinear_arith) requires q<d0*d2,d0>=0,d2>=0,q>=0;
    proof {lemma_split2(d0 as int,d2 as int,q as int);
      lemma_idx3_bounds(d0 as int,d1 as int,d2 as int,(q/d2) as int,0,(q%d2) as int);}
    let b=q/d2; let j=q%d2; let ghost ts=column(x@,d1 as nat,d2 as nat,q as int);
    let mut best=x[(b*d1)*d2+j]; let mut index:usize=0; let mut k:usize=1;
    assert(ts.take(1).len()==1);
    while k<d1
      invariant in_domain(x@,d0 as nat,d1 as nat,d2 as nat),d1>0,d2>0,q<d0*d2,
        b==q/d2,j==q%d2,b<d0,j<d2,1<=k<=d1,index<k,
        ts==column(x@,d1 as nat,d2 as nat,q as int),
        index==winner(ts.take(k as int)),best==ts[index as int],
      decreases d1-k,
    {
      proof {lemma_idx3_bounds(d0 as int,d1 as int,d2 as int,b as int,k as int,j as int);}
      let v=x[(b*d1+k)*d2+j];
      assert(ts.take(k+1).drop_last()=~=ts.take(k as int));
      assert(ts.take(k+1).last()==v);
      if !f_is_nan(best) && (f_is_nan(v) || f_lt(best,v)) {best=v;index=k;}
      k=k+1;
    }
    assert(ts.take(d1 as int)=~=ts); best

}

pub fn reference(x:&Vec<f32>,d0:usize,d1:usize,d2:usize,ord:&OrderX)->(y:Vec<f32>)
    requires in_domain(x@,d0 as nat,d1 as nat,d2 as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures post(x@,d0 as nat,d1 as nat,d2 as nat,y@,ord@),
{
    let mut y:Vec<f32>=Vec::new(); let mut q:usize=0;
    while q<d0*d2
        invariant in_domain(x@,d0 as nat,d1 as nat,d2 as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),q<=d0*d2,y.len()==q,
          forall|i:int| 0<=i<q ==> #[trigger] cell_ok(x@,d0 as nat,d1 as nat,d2 as nat,y@,i,ord@),
        decreases d0*d2-q,
    {let v=compute_cell(x,d0,d1,d2,q,ord); let ghost old=y@; y.push(v);
      assert forall|i:int| 0<=i<q+1 implies #[trigger] cell_ok(x@,d0 as nat,d1 as nat,d2 as nat,y@,i,ord@) by {
        if i<q {assert(cell_ok(x@,d0 as nat,d1 as nat,d2 as nat,old,i,ord@)); assert(y@[i]==old[i]);}
      }
      q=q+1;}
    y
}
pub fn post_check(x:&Vec<f32>,d0:usize,d1:usize,d2:usize,y:&Vec<f32>,ord:&OrderX)->(ok:bool)
    requires in_domain(x@,d0 as nat,d1 as nat,d2 as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures ok==post(x@,d0 as nat,d1 as nat,d2 as nat,y@,ord@),
{
    if y.len()!=d0*d2 {return false;} let mut q:usize=0;
    while q<d0*d2
        invariant in_domain(x@,d0 as nat,d1 as nat,d2 as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),q<=d0*d2,y.len()==d0*d2,
          forall|i:int| 0<=i<q ==> #[trigger] cell_ok(x@,d0 as nat,d1 as nat,d2 as nat,y@,i,ord@),
        decreases d0*d2-q,
    {let v=compute_cell(x,d0,d1,d2,q,ord);
      if f_bits(y[q])!=f_bits(v) {
        assert(!cell_ok(x@,d0 as nat,d1 as nat,d2 as nat,y@,q as int,ord@));
        assert(!post(x@,d0 as nat,d1 as nat,d2 as nat,y@,ord@));
        return false;
      } q=q+1;}
    true
}
} // verus!
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {
use super::*;
#[no_mangle]
pub unsafe extern "C" fn kbv_ref(x:*const f32,y:*mut f32,d0:u64,d1:u64,d2:u64,code:*const u64)->i32 {
let Some(n_x)=d0.checked_mul(d1).and_then(|v| v.checked_mul(d2)) else {return -2;};
let Some(n_ny)=d0.checked_mul(d2) else {return -2;};
if d0>0x100_0000_0000 || d1>0x100_0000_0000 || d2>0x100_0000_0000 || n_x>0x100_0000_0000 || n_ny>0x100_0000_0000 {return -2;}
if d1==0 {return -2;}
let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};
if !valid_for_all(&ord) {return -1;}
let vv_x=core::slice::from_raw_parts(x,n_x as usize).to_vec();
let yy=reference(&vv_x,d0 as usize,d1 as usize,d2 as usize,&ord); core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len()); 0
}
#[no_mangle]
pub unsafe extern "C" fn kbv_post_check(x:*const f32,y:*const f32,d0:u64,d1:u64,d2:u64,code:*const u64)->i32 {
let Some(n_x)=d0.checked_mul(d1).and_then(|v| v.checked_mul(d2)) else {return -2;};
let Some(n_ny)=d0.checked_mul(d2) else {return -2;};
if d0>0x100_0000_0000 || d1>0x100_0000_0000 || d2>0x100_0000_0000 || n_x>0x100_0000_0000 || n_ny>0x100_0000_0000 {return -2;}
if d1==0 {return -2;}
let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};
if !valid_for_all(&ord) {return -1;}
let vv_x=core::slice::from_raw_parts(x,n_x as usize).to_vec();
let yy=core::slice::from_raw_parts(y,n_ny as usize).to_vec(); post_check(&vv_x,d0 as usize,d1 as usize,d2 as usize,&yy,&ord) as i32
}
}
