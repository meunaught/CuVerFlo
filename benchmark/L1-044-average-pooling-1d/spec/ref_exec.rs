#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
use spec_l1_044::*;
verus! {
global size_of usize == 8;
pub open spec fn in_domain(x:Seq<f32>,bc:nat,length:nat,k:nat,stride:nat,pad:nat,ow:nat)->bool {pre(x,bc,length,k,stride,pad,ow) && bc<=0x100_0000_0000 && length<=0x100_0000_0000 && k<=0x100_0000_0000 && stride<=0x100_0000_0000 && pad<=0x100_0000_0000 && ow<=0x100_0000_0000 && bc*length<=0x100_0000_0000 && bc*ow<=0x100_0000_0000}

pub fn compute_cell(x:&Vec<f32>,bc:usize,length:usize,k:usize,stride:usize,pad:usize,ow:usize,q:usize,ord:&OrderX)->(v:f32)
    requires in_domain(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat),q<bc*ow,ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures feq(v,value(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat,q as int,ord@)),
{


    assert(ow>0) by (nonlinear_arith) requires q<bc*ow,q>=0,bc>=0,ow>=0;
    proof {lemma_split2(bc as int,ow as int,q as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod((length+2*pad-k) as int,stride as int);}
    let row=q/ow; let t=q%ow;
    assert(t*stride<=length+2*pad-k) by (nonlinear_arith)
        requires t<ow,ow==(length+2*pad-k)/(stride as int)+1,stride>0,
            length+2*pad-k==stride*((length+2*pad-k)/(stride as int))+(length+2*pad-k)%(stride as int),
            0<=(length+2*pad-k)%(stride as int);
    let start=t*stride;
    let low=if start<pad {0} else {start-pad};
    let high=if start+k<pad {0} else if start+k-pad>length {length} else {start+k-pad};
    assert(low<=high<=length) by (nonlinear_arith)
        requires start<=length+2*pad-k,pad<=k/2,k>0,length>0,
            low==if start<pad {0} else {start-pad},
            high==if start+k<pad {0} else if start+k-pad>length {length as int} else {start+k-pad};
    let ghost expected=terms(x@,length as nat,k as nat,stride as nat,pad as nat,ow as nat,q as int);
    assert(expected.len()==high-low);
    let mut gathered:Vec<f32>=Vec::new(); let mut i:usize=low;
    while i<high
        invariant in_domain(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat),
            ord.wf(),(forall|m:nat| valid(ord@,m)),row<bc,row==q/ow,low==lo(length as nat,k as nat,stride as nat,pad as nat,(q%ow) as int),
            low<=i<=high<=length,
            expected==terms(x@,length as nat,k as nat,stride as nat,pad as nat,ow as nat,q as int),
            expected.len()==high-low,gathered.len()==i-low,
            forall|j:int| 0<=j<i-low ==> #[trigger] gathered@[j]==expected[j],
        decreases high-i,
    {proof {lemma_idx2_bounds(bc as int,length as int,row as int,i as int);}
        gathered.push(x[row*length+i]); i=i+1;}
    assert(gathered@=~=expected);
    let sum=reduce_order(ord,gathered.as_slice());
    let divisor=f_from_u64(k as u64);
    proof {lemma_feq_congruence(sum,reduce(ord@,expected),divisor,divisor);}
    f_div(sum,divisor)


}

pub fn reference(x:&Vec<f32>,bc:usize,length:usize,k:usize,stride:usize,pad:usize,ow:usize,ord:&OrderX)->(y:Vec<f32>)
    requires in_domain(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures post(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat,y@,ord@),
{
    let mut y:Vec<f32>=Vec::new(); let mut q:usize=0;
    while q<bc*ow
        invariant in_domain(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),q<=bc*ow,y.len()==q,
          forall|i:int| 0<=i<q ==> #[trigger] cell_ok(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat,y@,i,ord@),
        decreases bc*ow-q,
    {let v=compute_cell(x,bc,length,k,stride,pad,ow,q,ord); let ghost old=y@; y.push(v);
      assert forall|i:int| 0<=i<q+1 implies #[trigger] cell_ok(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat,y@,i,ord@) by {
        if i<q {assert(cell_ok(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat,old,i,ord@)); assert(y@[i]==old[i]);}
      }
      q=q+1;}
    y
}
pub fn post_check(x:&Vec<f32>,bc:usize,length:usize,k:usize,stride:usize,pad:usize,ow:usize,y:&Vec<f32>,ord:&OrderX)->(ok:bool)
    requires in_domain(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures ok==post(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat,y@,ord@),
{
    if y.len()!=bc*ow {return false;} let mut q:usize=0;
    while q<bc*ow
        invariant in_domain(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),q<=bc*ow,y.len()==bc*ow,
          forall|i:int| 0<=i<q ==> #[trigger] cell_ok(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat,y@,i,ord@),
        decreases bc*ow-q,
    {let v=compute_cell(x,bc,length,k,stride,pad,ow,q,ord);
      if !f_feq(y[q],v) {
        assert(!cell_ok(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat,y@,q as int,ord@));
        assert(!post(x@,bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat,y@,ord@)); return false;
      } q=q+1;}
    true
}
} // verus!
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {
use super::*;
#[no_mangle]
pub unsafe extern "C" fn kbv_ref(x:*const f32,y:*mut f32,bc:u64,length:u64,k:u64,stride:u64,pad:u64,ow:u64,code:*const u64)->i32 {
let Some(n_x)=bc.checked_mul(length) else {return -2;};
let Some(n_ny)=bc.checked_mul(ow) else {return -2;};
if bc>0x100_0000_0000 || length>0x100_0000_0000 || k>0x100_0000_0000 || stride>0x100_0000_0000 || pad>0x100_0000_0000 || ow>0x100_0000_0000 || n_x>0x100_0000_0000 || n_ny>0x100_0000_0000 {return -2;}
if length==0 || k==0 || stride==0 || pad>k/2 || length+2*pad<k || ow!=(length+2*pad-k)/stride+1 {return -2;}
let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};
if !valid_for_all(&ord) {return -1;}
let vv_x=core::slice::from_raw_parts(x,n_x as usize).to_vec();
let yy=reference(&vv_x,bc as usize,length as usize,k as usize,stride as usize,pad as usize,ow as usize,&ord); core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len()); 0
}
#[no_mangle]
pub unsafe extern "C" fn kbv_post_check(x:*const f32,y:*const f32,bc:u64,length:u64,k:u64,stride:u64,pad:u64,ow:u64,code:*const u64)->i32 {
let Some(n_x)=bc.checked_mul(length) else {return -2;};
let Some(n_ny)=bc.checked_mul(ow) else {return -2;};
if bc>0x100_0000_0000 || length>0x100_0000_0000 || k>0x100_0000_0000 || stride>0x100_0000_0000 || pad>0x100_0000_0000 || ow>0x100_0000_0000 || n_x>0x100_0000_0000 || n_ny>0x100_0000_0000 {return -2;}
if length==0 || k==0 || stride==0 || pad>k/2 || length+2*pad<k || ow!=(length+2*pad-k)/stride+1 {return -2;}
let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};
if !valid_for_all(&ord) {return -1;}
let vv_x=core::slice::from_raw_parts(x,n_x as usize).to_vec();
let yy=core::slice::from_raw_parts(y,n_ny as usize).to_vec(); post_check(&vv_x,bc as usize,length as usize,k as usize,stride as usize,pad as usize,ow as usize,&yy,&ord) as i32
}
}
