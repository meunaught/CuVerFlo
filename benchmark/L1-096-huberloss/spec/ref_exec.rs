#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
use spec_l1_096::*;
verus! {
pub fn loss_term(x:f32,y:f32)->(r:f32) ensures feq(r,term(x,y)), {
proof { lemma_feq_congruence(x,x,y,y); }
let v1=f_sub(x,y);
assert(feq(v1,fsub(x,y)));
proof { assert(ieee_le(v1,0.0f32)==ieee_le(fsub(x,y),0.0f32)); }
let v2=f_le(v1,0.0f32);
assert(v2==ieee_le(fsub(x,y),0.0f32));
proof { lemma_feq_congruence(x,x,y,y); }
let v3=f_sub(x,y);
assert(feq(v3,fsub(x,y)));
proof { assert(ieee_le(0.0f32,v3)==ieee_le(0.0f32,fsub(x,y))); }
let v4=f_le(0.0f32,v3);
assert(v4==ieee_le(0.0f32,fsub(x,y)));
let v5=v2 && v4;
assert(v5==(ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))));
let v12=if v5 {
 0.0f32
} else {
 proof { lemma_feq_congruence(x,x,y,y); }
 let v6=f_sub(x,y);
 assert(feq(v6,fsub(x,y)));
 proof { assert(ieee_lt(v6,0.0f32)==ieee_lt(fsub(x,y),0.0f32)); }
 let v7=f_lt(v6,0.0f32);
 assert(v7==ieee_lt(fsub(x,y),0.0f32));
 let v11=if v7 {
  proof { lemma_feq_congruence(x,x,y,y); }
  let v8=f_sub(x,y);
  assert(feq(v8,fsub(x,y)));
  proof { lemma_feq_congruence(v8,fsub(x,y),0.0f32,0.0f32); }
  let v9=f_neg(v8);
  assert(feq(v9,fneg(fsub(x,y))));
  v9
 } else {
  proof { lemma_feq_congruence(x,x,y,y); }
  let v10=f_sub(x,y);
  assert(feq(v10,fsub(x,y)));
  v10
 };
 assert(feq(v11,if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}));
 v11
};
assert(feq(v12,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}));
proof { assert(ieee_lt(v12,1.0f32)==ieee_lt(if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}},1.0f32)); }
let v13=f_lt(v12,1.0f32);
assert(v13==ieee_lt(if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}},1.0f32));
let v55=if v13 {
 proof { lemma_feq_congruence(x,x,y,y); }
 let v14=f_sub(x,y);
 assert(feq(v14,fsub(x,y)));
 proof { assert(ieee_le(v14,0.0f32)==ieee_le(fsub(x,y),0.0f32)); }
 let v15=f_le(v14,0.0f32);
 assert(v15==ieee_le(fsub(x,y),0.0f32));
 proof { lemma_feq_congruence(x,x,y,y); }
 let v16=f_sub(x,y);
 assert(feq(v16,fsub(x,y)));
 proof { assert(ieee_le(0.0f32,v16)==ieee_le(0.0f32,fsub(x,y))); }
 let v17=f_le(0.0f32,v16);
 assert(v17==ieee_le(0.0f32,fsub(x,y)));
 let v18=v15 && v17;
 assert(v18==(ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))));
 let v25=if v18 {
  0.0f32
 } else {
  proof { lemma_feq_congruence(x,x,y,y); }
  let v19=f_sub(x,y);
  assert(feq(v19,fsub(x,y)));
  proof { assert(ieee_lt(v19,0.0f32)==ieee_lt(fsub(x,y),0.0f32)); }
  let v20=f_lt(v19,0.0f32);
  assert(v20==ieee_lt(fsub(x,y),0.0f32));
  let v24=if v20 {
   proof { lemma_feq_congruence(x,x,y,y); }
   let v21=f_sub(x,y);
   assert(feq(v21,fsub(x,y)));
   proof { lemma_feq_congruence(v21,fsub(x,y),0.0f32,0.0f32); }
   let v22=f_neg(v21);
   assert(feq(v22,fneg(fsub(x,y))));
   v22
  } else {
   proof { lemma_feq_congruence(x,x,y,y); }
   let v23=f_sub(x,y);
   assert(feq(v23,fsub(x,y)));
   v23
  };
  assert(feq(v24,if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}));
  v24
 };
 assert(feq(v25,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}));
 proof { lemma_feq_congruence(0.5f32,0.5f32,v25,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}); }
 let v26=f_mul(0.5f32,v25);
 assert(feq(v26,fmul(0.5f32,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}})));
 proof { lemma_feq_congruence(x,x,y,y); }
 let v27=f_sub(x,y);
 assert(feq(v27,fsub(x,y)));
 proof { assert(ieee_le(v27,0.0f32)==ieee_le(fsub(x,y),0.0f32)); }
 let v28=f_le(v27,0.0f32);
 assert(v28==ieee_le(fsub(x,y),0.0f32));
 proof { lemma_feq_congruence(x,x,y,y); }
 let v29=f_sub(x,y);
 assert(feq(v29,fsub(x,y)));
 proof { assert(ieee_le(0.0f32,v29)==ieee_le(0.0f32,fsub(x,y))); }
 let v30=f_le(0.0f32,v29);
 assert(v30==ieee_le(0.0f32,fsub(x,y)));
 let v31=v28 && v30;
 assert(v31==(ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))));
 let v38=if v31 {
  0.0f32
 } else {
  proof { lemma_feq_congruence(x,x,y,y); }
  let v32=f_sub(x,y);
  assert(feq(v32,fsub(x,y)));
  proof { assert(ieee_lt(v32,0.0f32)==ieee_lt(fsub(x,y),0.0f32)); }
  let v33=f_lt(v32,0.0f32);
  assert(v33==ieee_lt(fsub(x,y),0.0f32));
  let v37=if v33 {
   proof { lemma_feq_congruence(x,x,y,y); }
   let v34=f_sub(x,y);
   assert(feq(v34,fsub(x,y)));
   proof { lemma_feq_congruence(v34,fsub(x,y),0.0f32,0.0f32); }
   let v35=f_neg(v34);
   assert(feq(v35,fneg(fsub(x,y))));
   v35
  } else {
   proof { lemma_feq_congruence(x,x,y,y); }
   let v36=f_sub(x,y);
   assert(feq(v36,fsub(x,y)));
   v36
  };
  assert(feq(v37,if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}));
  v37
 };
 assert(feq(v38,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}));
 proof { lemma_feq_congruence(v26,fmul(0.5f32,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}),v38,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}); }
 let v39=f_mul(v26,v38);
 assert(feq(v39,fmul(fmul(0.5f32,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}),if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}})));
 proof { lemma_feq_congruence(v39,fmul(fmul(0.5f32,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}),if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}),1.0f32,1.0f32); }
 let v40=f_div(v39,1.0f32);
 assert(feq(v40,fdiv(fmul(fmul(0.5f32,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}),if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}),1.0f32)));
 v40
} else {
 proof { lemma_feq_congruence(x,x,y,y); }
 let v41=f_sub(x,y);
 assert(feq(v41,fsub(x,y)));
 proof { assert(ieee_le(v41,0.0f32)==ieee_le(fsub(x,y),0.0f32)); }
 let v42=f_le(v41,0.0f32);
 assert(v42==ieee_le(fsub(x,y),0.0f32));
 proof { lemma_feq_congruence(x,x,y,y); }
 let v43=f_sub(x,y);
 assert(feq(v43,fsub(x,y)));
 proof { assert(ieee_le(0.0f32,v43)==ieee_le(0.0f32,fsub(x,y))); }
 let v44=f_le(0.0f32,v43);
 assert(v44==ieee_le(0.0f32,fsub(x,y)));
 let v45=v42 && v44;
 assert(v45==(ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))));
 let v52=if v45 {
  0.0f32
 } else {
  proof { lemma_feq_congruence(x,x,y,y); }
  let v46=f_sub(x,y);
  assert(feq(v46,fsub(x,y)));
  proof { assert(ieee_lt(v46,0.0f32)==ieee_lt(fsub(x,y),0.0f32)); }
  let v47=f_lt(v46,0.0f32);
  assert(v47==ieee_lt(fsub(x,y),0.0f32));
  let v51=if v47 {
   proof { lemma_feq_congruence(x,x,y,y); }
   let v48=f_sub(x,y);
   assert(feq(v48,fsub(x,y)));
   proof { lemma_feq_congruence(v48,fsub(x,y),0.0f32,0.0f32); }
   let v49=f_neg(v48);
   assert(feq(v49,fneg(fsub(x,y))));
   v49
  } else {
   proof { lemma_feq_congruence(x,x,y,y); }
   let v50=f_sub(x,y);
   assert(feq(v50,fsub(x,y)));
   v50
  };
  assert(feq(v51,if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}));
  v51
 };
 assert(feq(v52,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}));
 proof { lemma_feq_congruence(0.5f32,0.5f32,1.0f32,1.0f32); }
 let v53=f_mul(0.5f32,1.0f32);
 assert(feq(v53,fmul(0.5f32,1.0f32)));
 proof { lemma_feq_congruence(v52,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}},v53,fmul(0.5f32,1.0f32)); }
 let v54=f_sub(v52,v53);
 assert(feq(v54,fsub(if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}},fmul(0.5f32,1.0f32))));
 v54
};
assert(feq(v55,if ieee_lt(if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}},1.0f32) {fdiv(fmul(fmul(0.5f32,if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}),if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}}),1.0f32)} else {fsub(if (ieee_le(fsub(x,y),0.0f32) && ieee_le(0.0f32,fsub(x,y))) {0.0f32} else {if ieee_lt(fsub(x,y),0.0f32) {fneg(fsub(x,y))} else {fsub(x,y)}},fmul(0.5f32,1.0f32))}));
v55
}

global size_of usize == 8;
pub open spec fn in_domain(a:Seq<f32>,b:Seq<f32>,n:nat)->bool {pre(a,b,n) && n<=0x100_0000_0000 && n<=0x100_0000_0000 && n<=0x100_0000_0000 && 1<=0x100_0000_0000}

pub fn compute_cell(a:&Vec<f32>,b:&Vec<f32>,n:usize,q:usize,ord:&OrderX)->(v:f32)
    requires in_domain(a@,b@,n as nat),q<1,ord.wf(),(forall|n:nat| valid(ord@,n)),
    ensures feq(v,value(a@,b@,n as nat,q as int,ord@)),
{

let mut ts:Vec<f32>=Vec::new(); let mut i:usize=0;
while i<n invariant in_domain(a@,b@,n as nat),ord.wf(),(forall|m:nat| valid(ord@,m)),i<=n,ts.len()==i,
  forall|j:int| 0<=j<i ==> #[trigger] feq(ts@[j],terms(a@,b@)[j]), decreases n-i,
{ts.push(loss_term(a[i],b[i]));i=i+1;}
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
