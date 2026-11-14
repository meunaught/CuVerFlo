#![allow(unused)]
use gpu_model::*;use kbv_idx::*;use kbv_orders::*;use vstd::prelude::*;
use spec_l1_099::*;
verus! {
global size_of usize == 8;
pub open spec fn in_domain(a:Seq<f32>,p:Seq<f32>,b:Seq<f32>,rows:nat,d:nat)->bool {pre(a,p,b,rows,d) && rows<=0x100_0000_0000 && d<=0x100_0000_0000 && rows*d<=0x100_0000_0000}
pub fn square_exec(x:f32,y:f32)->(r:f32) ensures feq(r,square_term(x,y)), {
proof { lemma_feq_congruence(x,x,y,y); }
let v1=f_sub(x,y);
assert(feq(v1,fsub(x,y)));
proof { lemma_feq_congruence(v1,fsub(x,y),0.000001f32,0.000001f32); }
let v2=f_add(v1,0.000001f32);
assert(feq(v2,fadd(fsub(x,y),0.000001f32)));
proof { assert(ieee_lt(v2,0.0f32)==ieee_lt(fadd(fsub(x,y),0.000001f32),0.0f32)); }
let v3=f_lt(v2,0.0f32);
assert(v3==ieee_lt(fadd(fsub(x,y),0.000001f32),0.0f32));
let v9=if v3 {
 proof { lemma_feq_congruence(x,x,y,y); }
 let v4=f_sub(x,y);
 assert(feq(v4,fsub(x,y)));
 proof { lemma_feq_congruence(v4,fsub(x,y),0.000001f32,0.000001f32); }
 let v5=f_add(v4,0.000001f32);
 assert(feq(v5,fadd(fsub(x,y),0.000001f32)));
 proof { lemma_feq_congruence(v5,fadd(fsub(x,y),0.000001f32),0.0f32,0.0f32); }
 let v6=f_neg(v5);
 assert(feq(v6,fneg(fadd(fsub(x,y),0.000001f32))));
 v6
} else {
 proof { lemma_feq_congruence(x,x,y,y); }
 let v7=f_sub(x,y);
 assert(feq(v7,fsub(x,y)));
 proof { lemma_feq_congruence(v7,fsub(x,y),0.000001f32,0.000001f32); }
 let v8=f_add(v7,0.000001f32);
 assert(feq(v8,fadd(fsub(x,y),0.000001f32)));
 v8
};
assert(feq(v9,if ieee_lt(fadd(fsub(x,y),0.000001f32),0.0f32) {fneg(fadd(fsub(x,y),0.000001f32))} else {fadd(fsub(x,y),0.000001f32)}));
proof { lemma_feq_congruence(x,x,y,y); }
let v10=f_sub(x,y);
assert(feq(v10,fsub(x,y)));
proof { lemma_feq_congruence(v10,fsub(x,y),0.000001f32,0.000001f32); }
let v11=f_add(v10,0.000001f32);
assert(feq(v11,fadd(fsub(x,y),0.000001f32)));
proof { assert(ieee_lt(v11,0.0f32)==ieee_lt(fadd(fsub(x,y),0.000001f32),0.0f32)); }
let v12=f_lt(v11,0.0f32);
assert(v12==ieee_lt(fadd(fsub(x,y),0.000001f32),0.0f32));
let v18=if v12 {
 proof { lemma_feq_congruence(x,x,y,y); }
 let v13=f_sub(x,y);
 assert(feq(v13,fsub(x,y)));
 proof { lemma_feq_congruence(v13,fsub(x,y),0.000001f32,0.000001f32); }
 let v14=f_add(v13,0.000001f32);
 assert(feq(v14,fadd(fsub(x,y),0.000001f32)));
 proof { lemma_feq_congruence(v14,fadd(fsub(x,y),0.000001f32),0.0f32,0.0f32); }
 let v15=f_neg(v14);
 assert(feq(v15,fneg(fadd(fsub(x,y),0.000001f32))));
 v15
} else {
 proof { lemma_feq_congruence(x,x,y,y); }
 let v16=f_sub(x,y);
 assert(feq(v16,fsub(x,y)));
 proof { lemma_feq_congruence(v16,fsub(x,y),0.000001f32,0.000001f32); }
 let v17=f_add(v16,0.000001f32);
 assert(feq(v17,fadd(fsub(x,y),0.000001f32)));
 v17
};
assert(feq(v18,if ieee_lt(fadd(fsub(x,y),0.000001f32),0.0f32) {fneg(fadd(fsub(x,y),0.000001f32))} else {fadd(fsub(x,y),0.000001f32)}));
proof { lemma_feq_congruence(v9,if ieee_lt(fadd(fsub(x,y),0.000001f32),0.0f32) {fneg(fadd(fsub(x,y),0.000001f32))} else {fadd(fsub(x,y),0.000001f32)},v18,if ieee_lt(fadd(fsub(x,y),0.000001f32),0.0f32) {fneg(fadd(fsub(x,y),0.000001f32))} else {fadd(fsub(x,y),0.000001f32)}); }
let v19=f_mul(v9,v18);
assert(feq(v19,fmul(if ieee_lt(fadd(fsub(x,y),0.000001f32),0.0f32) {fneg(fadd(fsub(x,y),0.000001f32))} else {fadd(fsub(x,y),0.000001f32)},if ieee_lt(fadd(fsub(x,y),0.000001f32),0.0f32) {fneg(fadd(fsub(x,y),0.000001f32))} else {fadd(fsub(x,y),0.000001f32)})));
v19
}
pub fn clamp_exec(x:f32,y:f32,margin:f32)->(r:f32) ensures feq(r,clamp_term(x,y,margin)), {
proof { lemma_feq_congruence(margin,margin,x,x); }
let v20=f_add(margin,x);
assert(feq(v20,fadd(margin,x)));
proof { lemma_feq_congruence(v20,fadd(margin,x),y,y); }
let v21=f_sub(v20,y);
assert(feq(v21,fsub(fadd(margin,x),y)));
proof { assert(ieee_lt(v21,0.0f32)==ieee_lt(fsub(fadd(margin,x),y),0.0f32)); }
let v22=f_lt(v21,0.0f32);
assert(v22==ieee_lt(fsub(fadd(margin,x),y),0.0f32));
let v25=if v22 {
 0.0f32
} else {
 proof { lemma_feq_congruence(margin,margin,x,x); }
 let v23=f_add(margin,x);
 assert(feq(v23,fadd(margin,x)));
 proof { lemma_feq_congruence(v23,fadd(margin,x),y,y); }
 let v24=f_sub(v23,y);
 assert(feq(v24,fsub(fadd(margin,x),y)));
 v24
};
assert(feq(v25,if ieee_lt(fsub(fadd(margin,x),y),0.0f32) {0.0f32} else {fsub(fadd(margin,x),y)}));
v25
}
pub proof fn lemma_clamp_feq(x:f32,x2:f32,y:f32,y2:f32,margin:f32)
 requires feq(x,x2),feq(y,y2),
 ensures feq(clamp_term(x,y,margin),clamp_term(x2,y2,margin)),
{lemma_feq_congruence(margin,margin,x,x2);lemma_feq_congruence(fadd(margin,x),fadd(margin,x2),y,y2);let q=fsub(fadd(margin,x),y);let q2=fsub(fadd(margin,x2),y2);assert(ieee_lt(q,0.0f32)==ieee_lt(q2,0.0f32));}
pub fn copy_squares(a:&Vec<f32>,b:&Vec<f32>,rows:usize,d:usize,row:usize)->(v:Vec<f32>)
 requires a.len()==rows*d,b.len()==a.len(),rows*d<=0x100_0000_0000,row<rows,d<=0x100_0000_0000,
 ensures seq_feq(v@,squares(a@,b@,d as nat,row as int)),v.len()==d,
{
 let mut v=Vec::new();let mut i:usize=0;
 while i<d
 invariant a.len()==rows*d,b.len()==a.len(),rows*d<=0x100_0000_0000,row<rows,d<=0x100_0000_0000,i<=d,v.len()==i,
  forall|j:int| 0<=j<i ==> #[trigger] feq(v@[j],squares(a@,b@,d as nat,row as int)[j]),
 decreases d-i,
 {proof {lemma_idx2_bounds(rows as int,d as int,row as int,i as int);}v.push(square_exec(a[row*d+i],b[row*d+i]));i=i+1;}
 v
}
pub fn reference(a:&Vec<f32>,p:&Vec<f32>,b:&Vec<f32>,rows:usize,d:usize,margin:f32,inner:&OrderX,outer:&OrderX)->(y:Vec<f32>)
 requires in_domain(a@,p@,b@,rows as nat,d as nat),inner.wf(),outer.wf(),valid(inner@,d as nat),valid(outer@,rows as nat),
 ensures post(a@,p@,b@,rows as nat,d as nat,margin,y@,inner@,outer@),
{
 let mut ts=Vec::new();let mut r:usize=0;
 while r<rows
 invariant in_domain(a@,p@,b@,rows as nat,d as nat),inner.wf(),outer.wf(),valid(inner@,d as nat),valid(outer@,rows as nat),r<=rows,ts.len()==r,
  forall|j:int| 0<=j<r ==> #[trigger] feq(ts@[j],terms(a@,p@,b@,rows as nat,d as nat,margin,inner@)[j]),
 decreases rows-r,
 {
  let ap=copy_squares(a,p,rows,d,r);let an=copy_squares(a,b,rows,d,r);
  let sp=reduce_order(inner,&ap);let sn=reduce_order(inner,&an);
  proof {lemma_reduce_feq(inner@,ap@,squares(a@,p@,d as nat,r as int));lemma_reduce_feq(inner@,an@,squares(a@,b@,d as nat,r as int));
   lemma_feq_congruence(sp,reduce(inner@,squares(a@,p@,d as nat,r as int)),0.0f32,0.0f32);lemma_feq_congruence(sn,reduce(inner@,squares(a@,b@,d as nat,r as int)),0.0f32,0.0f32);}
  let dp=f_sqrt(sp);let dn=f_sqrt(sn);
  let term=clamp_exec(dp,dn,margin);
  proof {lemma_clamp_feq(dp,distance(a@,p@,d as nat,r as int,inner@),dn,distance(a@,b@,d as nat,r as int,inner@),margin);}
  ts.push(term);r=r+1;
 }
 let sum=reduce_order(outer,&ts);let factor=f_div(1.0f32,f_from_u64(rows as u64));
 proof {lemma_reduce_feq(outer@,ts@,terms(a@,p@,b@,rows as nat,d as nat,margin,inner@));lemma_feq_congruence(sum,reduce(outer@,terms(a@,p@,b@,rows as nat,d as nat,margin,inner@)),factor,fdiv(1.0f32,u64_to_f32(rows as u64)));}
 let result=f_mul(sum,factor);let mut y=Vec::new();y.push(result);y
}
pub fn post_check(a:&Vec<f32>,p:&Vec<f32>,b:&Vec<f32>,rows:usize,d:usize,margin:f32,y:&Vec<f32>,inner:&OrderX,outer:&OrderX)->(r:bool)
 requires in_domain(a@,p@,b@,rows as nat,d as nat),inner.wf(),outer.wf(),valid(inner@,d as nat),valid(outer@,rows as nat),
 ensures r==post(a@,p@,b@,rows as nat,d as nat,margin,y@,inner@,outer@),
{
 if y.len()!=1 {return false;}
 let expected=reference(a,p,b,rows,d,margin,inner,outer);
 assert(feq(y@[0],expected@[0])==feq(y@[0],value(a@,p@,b@,rows as nat,d as nat,margin,inner@,outer@)));
 f_feq(y[0],expected[0])
}
}
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {use super::*;
#[no_mangle]
pub unsafe extern "C" fn kbv_ref(a:*const f32,p:*const f32,b:*const f32,y:*mut f32,rows:u64,d:u64,margin:f32,ic:*const u64,oc:*const u64)->i32 {
 let Some(n)=rows.checked_mul(d) else {return -2;};if rows>0x100_0000_0000 || d>0x100_0000_0000 || n>0x100_0000_0000 {return -2;}
 let Some(inner)=order_from_code(core::slice::from_raw_parts(ic,6)) else {return -1;};let Some(outer)=order_from_code(core::slice::from_raw_parts(oc,6)) else {return -1;};if !valid_exec(&inner,d)||!valid_exec(&outer,rows){return -1;}
 let aa=core::slice::from_raw_parts(a,n as usize).to_vec();let pp=core::slice::from_raw_parts(p,n as usize).to_vec();let bb=core::slice::from_raw_parts(b,n as usize).to_vec();let yy=reference(&aa,&pp,&bb,rows as usize,d as usize,margin,&inner,&outer);*y=yy[0];0
}
#[no_mangle]
pub unsafe extern "C" fn kbv_post_check(a:*const f32,p:*const f32,b:*const f32,y:*const f32,rows:u64,d:u64,margin:f32,ic:*const u64,oc:*const u64)->i32 {
 let Some(n)=rows.checked_mul(d) else {return -2;};if rows>0x100_0000_0000 || d>0x100_0000_0000 || n>0x100_0000_0000 {return -2;}
 let Some(inner)=order_from_code(core::slice::from_raw_parts(ic,6)) else {return -1;};let Some(outer)=order_from_code(core::slice::from_raw_parts(oc,6)) else {return -1;};if !valid_exec(&inner,d)||!valid_exec(&outer,rows){return -1;}
 let aa=core::slice::from_raw_parts(a,n as usize).to_vec();let pp=core::slice::from_raw_parts(p,n as usize).to_vec();let bb=core::slice::from_raw_parts(b,n as usize).to_vec();let yy=core::slice::from_raw_parts(y,1).to_vec();post_check(&aa,&pp,&bb,rows as usize,d as usize,margin,&yy,&inner,&outer) as i32
}}
