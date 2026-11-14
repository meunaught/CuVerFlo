#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
use spec_l1_089::*;
verus! {
global size_of usize == 8;
pub open spec fn in_domain(x:Seq<f32>,rows:nat,d:nat)->bool {pre(x,rows,d) && rows<=0x100_0000_0000 && d<=0x100_0000_0000 && rows*d<=0x100_0000_0000 && rows*d<=0x100_0000_0000}

pub fn compute_cell(x:&Vec<f32>,rows:usize,d:usize,q:usize,ord:&OrderX)->(v:f32)
    requires in_domain(x@,rows as nat,d as nat),q<rows*d,ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures feq(v,value(x@,rows as nat,d as nat,q as int,ord@)),
{

    assert(d>0) by (nonlinear_arith) requires q<rows*d,d>=0,rows>=0,q>=0;
    proof {lemma_split2(rows as int,d as int,q as int);}
    let row=q/d; let last=q%d; let ghost ts=terms(x@,d as nat,q as int);
    proof {lemma_idx2_bounds(rows as int,d as int,row as int,0);}
    let mut acc=x[row*d]; let mut k:usize=1;
    while k<=last
        invariant in_domain(x@,rows as nat,d as nat),q<rows*d,d>0,
          row==q/d,last==q%d,row<rows,last<d,1<=k<=last+1,
          ts==terms(x@,d as nat,q as int),feq(acc,inclusive_fold(ts.take(k as int))),
        decreases last+1-k,
    {
        proof {lemma_idx2_bounds(rows as int,d as int,row as int,k as int);}
        let index=row*d+k; let v=x[index];
        proof {lemma_prefix_step(acc,v,ts,k as int);}
        acc=f_add(acc,v); k=k+1;
    }
    assert(ts.take(k as int)=~=ts);
    acc

}

pub fn reference(x:&Vec<f32>,rows:usize,d:usize,ord:&OrderX)->(y:Vec<f32>)
    requires in_domain(x@,rows as nat,d as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures post(x@,rows as nat,d as nat,y@,ord@),
{
    let mut y:Vec<f32>=Vec::new(); let mut q:usize=0;
    while q<rows*d
        invariant in_domain(x@,rows as nat,d as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),q<=rows*d,y.len()==q,
          forall|i:int| 0<=i<q ==> #[trigger] cell_ok(x@,rows as nat,d as nat,y@,i,ord@),
        decreases rows*d-q,
    {let v=compute_cell(x,rows,d,q,ord); let ghost old=y@; y.push(v);
      assert forall|i:int| 0<=i<q+1 implies #[trigger] cell_ok(x@,rows as nat,d as nat,y@,i,ord@) by {
        if i<q {assert(cell_ok(x@,rows as nat,d as nat,old,i,ord@)); assert(y@[i]==old[i]);}
      }
      q=q+1;}
    y
}
pub fn post_check(x:&Vec<f32>,rows:usize,d:usize,y:&Vec<f32>,ord:&OrderX)->(ok:bool)
    requires in_domain(x@,rows as nat,d as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures ok==post(x@,rows as nat,d as nat,y@,ord@),
{
    if y.len()!=rows*d {return false;} let mut q:usize=0;
    while q<rows*d
        invariant in_domain(x@,rows as nat,d as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),q<=rows*d,y.len()==rows*d,
          forall|i:int| 0<=i<q ==> #[trigger] cell_ok(x@,rows as nat,d as nat,y@,i,ord@),
        decreases rows*d-q,
    {let v=compute_cell(x,rows,d,q,ord);
      if !f_feq(y[q],v) {
        assert(!cell_ok(x@,rows as nat,d as nat,y@,q as int,ord@));
        assert(!post(x@,rows as nat,d as nat,y@,ord@));
        return false;
      } q=q+1;}
    true
}
} // verus!
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {
use super::*;
#[no_mangle]
pub unsafe extern "C" fn kbv_ref(x:*const f32,y:*mut f32,rows:u64,d:u64,code:*const u64)->i32 {
let Some(n_x)=rows.checked_mul(d) else {return -2;};
let Some(n_ny)=rows.checked_mul(d) else {return -2;};
if rows>0x100_0000_0000 || d>0x100_0000_0000 || n_x>0x100_0000_0000 || n_ny>0x100_0000_0000 {return -2;}
if false {return -2;}
let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};
if !valid_for_all(&ord) {return -1;}
let vv_x=core::slice::from_raw_parts(x,n_x as usize).to_vec();
let yy=reference(&vv_x,rows as usize,d as usize,&ord); core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len()); 0
}
#[no_mangle]
pub unsafe extern "C" fn kbv_post_check(x:*const f32,y:*const f32,rows:u64,d:u64,code:*const u64)->i32 {
let Some(n_x)=rows.checked_mul(d) else {return -2;};
let Some(n_ny)=rows.checked_mul(d) else {return -2;};
if rows>0x100_0000_0000 || d>0x100_0000_0000 || n_x>0x100_0000_0000 || n_ny>0x100_0000_0000 {return -2;}
if false {return -2;}
let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};
if !valid_for_all(&ord) {return -1;}
let vv_x=core::slice::from_raw_parts(x,n_x as usize).to_vec();
let yy=core::slice::from_raw_parts(y,n_ny as usize).to_vec(); post_check(&vv_x,rows as usize,d as usize,&yy,&ord) as i32
}
}
