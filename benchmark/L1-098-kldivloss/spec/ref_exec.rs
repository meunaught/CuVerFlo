#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
use spec_l1_098::*;
verus! {
pub fn loss_term(x:f32,y:f32)->(r:f32) ensures feq(r,term(x,y)), {
proof { assert(ieee_le(y,0.0f32)==ieee_le(y,0.0f32)); }
let v1=f_le(y,0.0f32);
assert(v1==ieee_le(y,0.0f32));
proof { assert(ieee_le(0.0f32,y)==ieee_le(0.0f32,y)); }
let v2=f_le(0.0f32,y);
assert(v2==ieee_le(0.0f32,y));
let v3=v1 && v2;
assert(v3==(ieee_le(y,0.0f32) && ieee_le(0.0f32,y)));
let v6=if v3 {
 0.0f32
} else {
 proof { lemma_feq_congruence(y,y,0.0f32,0.0f32); }
 let v4=f_log(y);
 assert(feq(v4,flog(y)));
 proof { lemma_feq_congruence(y,y,v4,flog(y)); }
 let v5=f_mul(y,v4);
 assert(feq(v5,fmul(y,flog(y))));
 v5
};
assert(feq(v6,if (ieee_le(y,0.0f32) && ieee_le(0.0f32,y)) {0.0f32} else {fmul(y,flog(y))}));
proof { lemma_feq_congruence(x,x,0.0f32,0.0f32); }
let v7=f_log(x);
assert(feq(v7,flog(x)));
proof { lemma_feq_congruence(y,y,v7,flog(x)); }
let v8=f_mul(y,v7);
assert(feq(v8,fmul(y,flog(x))));
proof { lemma_feq_congruence(v6,if (ieee_le(y,0.0f32) && ieee_le(0.0f32,y)) {0.0f32} else {fmul(y,flog(y))},v8,fmul(y,flog(x))); }
let v9=f_sub(v6,v8);
assert(feq(v9,fsub(if (ieee_le(y,0.0f32) && ieee_le(0.0f32,y)) {0.0f32} else {fmul(y,flog(y))},fmul(y,flog(x)))));
v9
}

global size_of usize == 8;
pub open spec fn in_domain(a:Seq<f32>,b:Seq<f32>,n:nat,rows:nat)->bool {pre(a,b,n,rows) && n<=0x100_0000_0000 && n<=0x100_0000_0000 && n<=0x100_0000_0000 && 1<=0x100_0000_0000}

pub fn compute_cell(a:&Vec<f32>,b:&Vec<f32>,n:usize,rows:usize,q:usize,ord:&OrderX)->(v:f32)
    requires in_domain(a@,b@,n as nat,rows as nat),q<1,ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures feq(v,value(a@,b@,n as nat,rows as nat,q as int,ord@)),
{

let mut ts:Vec<f32>=Vec::new(); let mut i:usize=0;
while i<n invariant in_domain(a@,b@,n as nat,rows as nat),ord.wf(),(forall|m:nat| valid(ord@,m)),i<=n,ts.len()==i,
  forall|j:int| 0<=j<i ==> #[trigger] feq(ts@[j],terms(a@,b@)[j]), decreases n-i,
{ts.push(loss_term(a[i],b[i]));i=i+1;}
assert(seq_feq(ts@,terms(a@,b@)));
let sum=reduce_order(ord,ts.as_slice()); let divisor=f_from_u64(rows as u64);
proof {lemma_reduce_feq(ord@,ts@,terms(a@,b@));
 lemma_feq_congruence(sum,reduce(ord@,terms(a@,b@)),divisor,divisor);}
f_div(sum,divisor)

}

pub fn reference(a:&Vec<f32>,b:&Vec<f32>,n:usize,rows:usize,ord:&OrderX)->(y:Vec<f32>)
    requires in_domain(a@,b@,n as nat,rows as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures post(a@,b@,n as nat,rows as nat,y@,ord@),
{
    let mut y:Vec<f32>=Vec::new(); let mut q:usize=0;
    while q<1
        invariant in_domain(a@,b@,n as nat,rows as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),q<=1,y.len()==q,
          forall|i:int| 0<=i<q ==> #[trigger] cell_ok(a@,b@,n as nat,rows as nat,y@,i,ord@),
        decreases 1-q,
    {let v=compute_cell(a,b,n,rows,q,ord); let ghost old=y@; y.push(v);
      assert forall|i:int| 0<=i<q+1 implies #[trigger] cell_ok(a@,b@,n as nat,rows as nat,y@,i,ord@) by {
        if i<q {assert(cell_ok(a@,b@,n as nat,rows as nat,old,i,ord@)); assert(y@[i]==old[i]);}
      }
      q=q+1;}
    y
}
pub fn post_check(a:&Vec<f32>,b:&Vec<f32>,n:usize,rows:usize,y:&Vec<f32>,ord:&OrderX)->(ok:bool)
    requires in_domain(a@,b@,n as nat,rows as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures ok==post(a@,b@,n as nat,rows as nat,y@,ord@),
{
    if y.len()!=1 {return false;} let mut q:usize=0;
    while q<1
        invariant in_domain(a@,b@,n as nat,rows as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),q<=1,y.len()==1,
          forall|i:int| 0<=i<q ==> #[trigger] cell_ok(a@,b@,n as nat,rows as nat,y@,i,ord@),
        decreases 1-q,
    {let v=compute_cell(a,b,n,rows,q,ord);
      if !f_feq(y[q],v) {
        assert(!cell_ok(a@,b@,n as nat,rows as nat,y@,q as int,ord@));
        assert(!post(a@,b@,n as nat,rows as nat,y@,ord@)); return false;
      } q=q+1;}
    true
}
} // verus!
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {
use super::*;
#[no_mangle]
pub unsafe extern "C" fn kbv_ref(a:*const f32,b:*const f32,y:*mut f32,n:u64,rows:u64,code:*const u64)->i32 {
let n_a=n;
let n_b=n;
let n_ny=1u64;
if n>0x100_0000_0000 || n_a>0x100_0000_0000 || n_b>0x100_0000_0000 || n_ny>0x100_0000_0000 {return -2;}
if (rows==0 && n!=0) || (rows>0 && n%rows!=0) {return -2;}
let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};
if !valid_for_all(&ord) {return -1;}
let vv_a=core::slice::from_raw_parts(a,n_a as usize).to_vec();
let vv_b=core::slice::from_raw_parts(b,n_b as usize).to_vec();
let yy=reference(&vv_a,&vv_b,n as usize,rows as usize,&ord); core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len()); 0
}
#[no_mangle]
pub unsafe extern "C" fn kbv_post_check(a:*const f32,b:*const f32,y:*const f32,n:u64,rows:u64,code:*const u64)->i32 {
let n_a=n;
let n_b=n;
let n_ny=1u64;
if n>0x100_0000_0000 || n_a>0x100_0000_0000 || n_b>0x100_0000_0000 || n_ny>0x100_0000_0000 {return -2;}
if (rows==0 && n!=0) || (rows>0 && n%rows!=0) {return -2;}
let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};
if !valid_for_all(&ord) {return -1;}
let vv_a=core::slice::from_raw_parts(a,n_a as usize).to_vec();
let vv_b=core::slice::from_raw_parts(b,n_b as usize).to_vec();
let yy=core::slice::from_raw_parts(y,n_ny as usize).to_vec(); post_check(&vv_a,&vv_b,n as usize,rows as usize,&yy,&ord) as i32
}
}
