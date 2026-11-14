#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
use spec_l1_094::*;
verus! {
global size_of usize == 8;
pub open spec fn in_domain(a:Seq<f32>,b:Seq<f32>,n:nat)->bool {pre(a,b,n) && n<=0x100_0000_0000 && n<=0x100_0000_0000 && n<=0x100_0000_0000 && 1<=0x100_0000_0000}

pub fn compute_cell(a:&Vec<f32>,b:&Vec<f32>,n:usize,q:usize,ord:&OrderX)->(v:f32)
    requires in_domain(a@,b@,n as nat),q<1,ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures feq(v,value(a@,b@,n as nat,q as int,ord@)),
{

let mut ts:Vec<f32>=Vec::new(); let mut i:usize=0;
while i<n invariant in_domain(a@,b@,n as nat),ord.wf(),(forall|m:nat| valid(ord@,m)),i<=n,ts.len()==i,
  forall|j:int| 0<=j<i ==> #[trigger] feq(ts@[j],terms(a@,b@)[j]), decreases n-i,
{let z=f_sub(a[i],b[i]);
 proof {lemma_feq_congruence(z,fsub(a@[i as int],b@[i as int]),z,fsub(a@[i as int],b@[i as int]));}
 ts.push(f_mul(z,z)); i=i+1;}
assert(seq_feq(ts@,terms(a@,b@)));
let sum=reduce_order(ord,ts.as_slice()); let count=f_from_u64(n as u64);let divisor=f_div(1.0f32,count);
proof {lemma_reduce_feq(ord@,ts@,terms(a@,b@));
 lemma_feq_congruence(sum,reduce(ord@,terms(a@,b@)),divisor,fdiv(1.0f32,u64_to_f32(n as u64)));}
f_mul(sum,divisor)

}

pub fn reference(a:&Vec<f32>,b:&Vec<f32>,n:usize,ord:&OrderX)->(y:Vec<f32>)
    requires in_domain(a@,b@,n as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures post(a@,b@,n as nat,y@,ord@),
{
    let mut y:Vec<f32>=Vec::new(); let mut q:usize=0;
    while q<1
        invariant in_domain(a@,b@,n as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),q<=1,y.len()==q,
          forall|i:int| 0<=i<q ==> #[trigger] cell_ok(a@,b@,n as nat,y@,i,ord@),
        decreases 1-q,
    {let v=compute_cell(a,b,n,q,ord); let ghost old=y@; y.push(v);
      assert forall|i:int| 0<=i<q+1 implies #[trigger] cell_ok(a@,b@,n as nat,y@,i,ord@) by {
        if i<q {assert(cell_ok(a@,b@,n as nat,old,i,ord@)); assert(y@[i]==old[i]);}
      }
      q=q+1;}
    y
}
pub fn post_check(a:&Vec<f32>,b:&Vec<f32>,n:usize,y:&Vec<f32>,ord:&OrderX)->(ok:bool)
    requires in_domain(a@,b@,n as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures ok==post(a@,b@,n as nat,y@,ord@),
{
    if y.len()!=1 {return false;} let mut q:usize=0;
    while q<1
        invariant in_domain(a@,b@,n as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),q<=1,y.len()==1,
          forall|i:int| 0<=i<q ==> #[trigger] cell_ok(a@,b@,n as nat,y@,i,ord@),
        decreases 1-q,
    {let v=compute_cell(a,b,n,q,ord);
      if !f_feq(y[q],v) {
        assert(!cell_ok(a@,b@,n as nat,y@,q as int,ord@));
        assert(!post(a@,b@,n as nat,y@,ord@)); return false;
      } q=q+1;}
    true
}
} // verus!
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {
use super::*;
#[no_mangle]
pub unsafe extern "C" fn kbv_ref(a:*const f32,b:*const f32,y:*mut f32,n:u64,code:*const u64)->i32 {
let n_a=n;
let n_b=n;
let n_ny=1u64;
if n>0x100_0000_0000 || n_a>0x100_0000_0000 || n_b>0x100_0000_0000 || n_ny>0x100_0000_0000 {return -2;}
if false {return -2;}
let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};
if !valid_for_all(&ord) {return -1;}
let vv_a=core::slice::from_raw_parts(a,n_a as usize).to_vec();
let vv_b=core::slice::from_raw_parts(b,n_b as usize).to_vec();
let yy=reference(&vv_a,&vv_b,n as usize,&ord); core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len()); 0
}
#[no_mangle]
pub unsafe extern "C" fn kbv_post_check(a:*const f32,b:*const f32,y:*const f32,n:u64,code:*const u64)->i32 {
let n_a=n;
let n_b=n;
let n_ny=1u64;
if n>0x100_0000_0000 || n_a>0x100_0000_0000 || n_b>0x100_0000_0000 || n_ny>0x100_0000_0000 {return -2;}
if false {return -2;}
let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};
if !valid_for_all(&ord) {return -1;}
let vv_a=core::slice::from_raw_parts(a,n_a as usize).to_vec();
let vv_b=core::slice::from_raw_parts(b,n_b as usize).to_vec();
let yy=core::slice::from_raw_parts(y,n_ny as usize).to_vec(); post_check(&vv_a,&vv_b,n as usize,&yy,&ord) as i32
}
}
