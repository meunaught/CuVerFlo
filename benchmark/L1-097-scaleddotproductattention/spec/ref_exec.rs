#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
use spec_l1_097::*;
verus! {
global size_of usize == 8;
pub open spec fn in_domain(a:Seq<f32>,b:Seq<f32>,c:Seq<f32>,batch:nat,heads:nat,l:nat,s:nat,e:nat,ev:nat)->bool {pre(a,b,c,batch,heads,l,s,e,ev) && batch<=0x100_0000_0000 && heads<=0x100_0000_0000 && l<=0x100_0000_0000 && s<=0x100_0000_0000 && e<=0x100_0000_0000 && ev<=0x100_0000_0000 && batch*heads*l*e<=0x100_0000_0000 && batch*heads*s*e<=0x100_0000_0000 && batch*heads*s*ev<=0x100_0000_0000 && batch*heads*l*ev<=0x100_0000_0000}

pub fn score(a:&Vec<f32>,b:&Vec<f32>,c:&Vec<f32>,batch:usize,heads:usize,l:usize,s:usize,e:usize,ev:usize,r:usize,j:usize,ord:&OrderX)->(v:f32)
 requires in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,r<batch*heads*l,j<s,ord.wf(),(forall|n:nat| valid(ord@,n)),
 ensures feq(v,scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@)[j as int]),
{
 if l==0 {return 0.0f32;}
 assert(batch*heads*l<=0x100_0000_0000) by (nonlinear_arith)
  requires batch*heads*l*e<=0x100_0000_0000,e>0;
 assert(batch*heads<=0x100_0000_0000) by (nonlinear_arith)
  requires batch*heads*l<=0x100_0000_0000,l>0;
 proof {lemma_split2((batch*heads) as int,l as int,r as int);}
 let group=r/l;
 let ghost terms=dot_terms(a@,b@,l as nat,s as nat,e as nat,r as int,j as int);
 let mut terms_exec:Vec<f32>=Vec::new();let mut k:usize=0;
 while k<e
 invariant in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,r<batch*heads*l,j<s,group==r/l,group<batch*heads,
  batch*heads<=0x100_0000_0000,batch*heads*l<=0x100_0000_0000,k<=e,terms_exec.len()==k,
  terms==dot_terms(a@,b@,l as nat,s as nat,e as nat,r as int,j as int),forall|i:int| 0<=i<k ==> #[trigger] feq(terms_exec@[i],terms[i]),
 decreases e-k,
 {
  proof {lemma_idx2_bounds((batch*heads*l) as int,e as int,r as int,k as int);
   lemma_idx3_bounds((batch*heads) as int,s as int,e as int,group as int,j as int,k as int);}
  terms_exec.push(f_mul(a[r*e+k],b[(group*s+j)*e+k]));k=k+1;
 }
 proof {lemma_reduce_feq(ord@,terms_exec@,terms);}
 let acc=reduce_order(ord,terms_exec.as_slice());
 let scale=f_attention_scale(e as u64);
 proof {lemma_feq_congruence(acc,reduce(ord@,terms),scale,scale);}
 f_mul(acc,scale)
}

pub fn row_max(a:&Vec<f32>,b:&Vec<f32>,c:&Vec<f32>,batch:usize,heads:usize,l:usize,s:usize,e:usize,ev:usize,r:usize,ord:&OrderX)->(mx:f32)
 requires in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,r<batch*heads*l,s>0,ord.wf(),(forall|n:nat| valid(ord@,n)),
 ensures feq(mx,rmax(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@))),
{
 let ghost expected=scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@);
 let mut mx=score(a,b,c,batch,heads,l,s,e,ev,r,0,ord);let mut j:usize=1;
 assert(expected.take(1).len()==1);
 while j<s
 invariant in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,r<batch*heads*l,s>0,1<=j<=s,ord.wf(),(forall|n:nat| valid(ord@,n)),
  expected==scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@),feq(mx,rmax(expected.take(j as int))),
 decreases s-j,
 {
  let v=score(a,b,c,batch,heads,l,s,e,ev,r,j,ord);
  proof {lemma_max_step(mx,v,expected,j as int);}
  if !f_is_nan(mx)&&(f_is_nan(v)||f_lt(mx,v)) {mx=v;}
  j=j+1;
 }
 assert(expected.take(s as int)=~=expected);
 mx
}

pub fn exp_term(a:&Vec<f32>,b:&Vec<f32>,c:&Vec<f32>,batch:usize,heads:usize,l:usize,s:usize,e:usize,ev:usize,r:usize,j:usize,mx:f32,ord:&OrderX)->(v:f32)
 requires in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,r<batch*heads*l,j<s,feq(mx,rmax(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@))),ord.wf(),(forall|n:nat| valid(ord@,n)),
 ensures feq(v,exps(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@))[j as int]),
{
 let score=score(a,b,c,batch,heads,l,s,e,ev,r,j,ord);
 proof {lemma_feq_congruence(score,scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@)[j as int],mx,rmax(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@)));}
 let delta=f_sub(score,mx);
 proof {lemma_feq_congruence(delta,fsub(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@)[j as int],rmax(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@))),delta,fsub(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@)[j as int],rmax(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@))));}
 f_exp(delta)
}

pub fn weights(a:&Vec<f32>,b:&Vec<f32>,c:&Vec<f32>,batch:usize,heads:usize,l:usize,s:usize,e:usize,ev:usize,r:usize,ord:&OrderX)->(out:(Vec<f32>,f32))
 requires in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,r<batch*heads*l,s>0,ord.wf(),(forall|n:nat| valid(ord@,n)),
 ensures seq_feq(out.0@,exps(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@))),feq(out.1,reduce(ord@,exps(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@)))),
{
 let mx=row_max(a,b,c,batch,heads,l,s,e,ev,r,ord);
 let ghost expected=exps(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@));
 let mut values:Vec<f32>=Vec::new();let mut j:usize=0;
 while j<s
 invariant in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,r<batch*heads*l,s>0,j<=s,values.len()==j,ord.wf(),(forall|n:nat| valid(ord@,n)),
  expected==exps(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@)),feq(mx,rmax(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@))),
  forall|i:int| 0<=i<j ==> #[trigger] feq(values@[i],expected[i]),
 decreases s-j,
 {values.push(exp_term(a,b,c,batch,heads,l,s,e,ev,r,j,mx,ord));j=j+1;}
 proof {lemma_reduce_feq(ord@,values@,expected);}
 let z=reduce_order(ord,values.as_slice());
 (values,z)
}

pub fn output_cell(a:&Vec<f32>,b:&Vec<f32>,c:&Vec<f32>,batch:usize,heads:usize,l:usize,s:usize,e:usize,ev:usize,q:usize,values:&Vec<f32>,z:f32,ord:&OrderX)->(v:f32)
 requires in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),q<batch*heads*l*ev,ord.wf(),(forall|n:nat| valid(ord@,n)),
  seq_feq(values@,exps(scores(a@,b@,l as nat,s as nat,e as nat,(q/ev) as int,ord@))),
  feq(z,reduce(ord@,exps(scores(a@,b@,l as nat,s as nat,e as nat,(q/ev) as int,ord@)))),
 ensures feq(v,value(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,q as int,ord@)),
{
 if s==0 {return 0.0f32;}
 assert(l>0) by (nonlinear_arith) requires q<batch*heads*l*ev,l>=0,batch>=0,heads>=0,ev>0,q>=0;
 assert(batch*heads*l<=0x100_0000_0000) by (nonlinear_arith)
  requires batch*heads*l*ev<=0x100_0000_0000,ev>0;
 assert(batch*heads<=0x100_0000_0000) by (nonlinear_arith)
  requires batch*heads*l<=0x100_0000_0000,l>0;
 proof {lemma_split2((batch*heads*l) as int,ev as int,q as int);}
 let r=q/ev;let col=q%ev;
 proof {lemma_split2((batch*heads) as int,l as int,r as int);}
 let group=r/l;let ghost expected=exps(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@));let ghost terms=weighted(c@,l as nat,s as nat,ev as nat,r as int,col as int,expected,reduce(ord@,expected));
 let mut products:Vec<f32>=Vec::new();let mut j:usize=0;
 while j<s
 invariant in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,ev>0,r<batch*heads*l,group==r/l,group<batch*heads,col<ev,
  batch*heads<=0x100_0000_0000,batch*heads*l<=0x100_0000_0000,
  r==q/ev,col==q%ev,j<=s,products.len()==j,expected==exps(scores(a@,b@,l as nat,s as nat,e as nat,r as int,ord@)),terms==weighted(c@,l as nat,s as nat,ev as nat,r as int,col as int,expected,reduce(ord@,expected)),ord.wf(),(forall|n:nat| valid(ord@,n)),
  seq_feq(values@,expected),feq(z,reduce(ord@,expected)),
  forall|i:int| 0<=i<j ==> #[trigger] feq(products@[i],terms[i]),
 decreases s-j,
 {
  proof {lemma_idx3_bounds((batch*heads) as int,s as int,ev as int,group as int,j as int,col as int);
   lemma_feq_congruence(values@[j as int],expected[j as int],z,reduce(ord@,expected));}
  let p=f_div(values[j],z);let v=c[(group*s+j)*ev+col];
  proof {lemma_feq_congruence(p,fdiv(expected[j as int],reduce(ord@,expected)),v,v);}
  products.push(f_mul(p,v));j=j+1;
 }
 proof {lemma_reduce_feq(ord@,products@,terms);}
 reduce_order(ord,products.as_slice())
}

pub fn reference(a:&Vec<f32>,b:&Vec<f32>,c:&Vec<f32>,batch:usize,heads:usize,l:usize,s:usize,e:usize,ev:usize,ord:&OrderX)->(y:Vec<f32>)
 requires in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),
 ensures post(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,y@,ord@),
{
 if batch==0||heads==0||l==0 {
  assert(batch*heads*l*ev==0) by (nonlinear_arith) requires batch==0||heads==0||l==0;
  return Vec::new();
 }
 assert(batch*heads*l<=0x100_0000_0000) by (nonlinear_arith)
  requires batch*heads*l*ev<=0x100_0000_0000,ev>0;
 assert(batch*heads<=0x100_0000_0000) by (nonlinear_arith)
  requires batch*heads*l<=0x100_0000_0000,l>0;
 let rows=batch*heads*l;let mut row:usize=0;let mut y:Vec<f32>=Vec::new();
 while row<rows
 invariant in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,ev>0,rows==batch*heads*l,rows<=0x100_0000_0000,
  batch*heads<=0x100_0000_0000,row<=rows,y.len()==row*ev,ord.wf(),(forall|n:nat| valid(ord@,n)),
  forall|u:int| 0<=u<y.len() ==> #[trigger] cell_ok(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,y@,u,ord@),
 decreases rows-row,
 {
  let (values,z)=if s>0 {weights(a,b,c,batch,heads,l,s,e,ev,row,ord)} else {
   let values:Vec<f32>=Vec::new();
   assert(values@=~=exps(scores(a@,b@,l as nat,s as nat,e as nat,row as int,ord@)));
   let z=reduce_order(ord,values.as_slice());(values,z)
  };
  let mut col:usize=0;
  while col<ev
  invariant in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,ev>0,rows==batch*heads*l,rows<=0x100_0000_0000,
   batch*heads<=0x100_0000_0000,row<rows,col<=ev,y.len()==row*ev+col,ord.wf(),(forall|n:nat| valid(ord@,n)),
   seq_feq(values@,exps(scores(a@,b@,l as nat,s as nat,e as nat,row as int,ord@))),
   feq(z,reduce(ord@,exps(scores(a@,b@,l as nat,s as nat,e as nat,row as int,ord@)))),
   forall|u:int| 0<=u<y.len() ==> #[trigger] cell_ok(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,y@,u,ord@),
  decreases ev-col,
  {
   assert(row*ev+col<rows*ev) by (nonlinear_arith) requires row<rows,col<ev,ev>0;
   proof {lemma_join2(ev as int,row as int,col as int);}
   let q=row*ev+col;let v=output_cell(a,b,c,batch,heads,l,s,e,ev,q,&values,z,ord);
   let ghost old=y@;y.push(v);
   assert forall|u:int| 0<=u<y.len() implies #[trigger] cell_ok(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,y@,u,ord@) by {
    if u<q {assert(cell_ok(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,old,u,ord@));}
   }
   col=col+1;
  }
  assert(y.len()==(row+1)*ev) by (nonlinear_arith) requires y.len()==row*ev+col,col==ev;
  row=row+1;
 }
 y
}

pub fn post_check(a:&Vec<f32>,b:&Vec<f32>,c:&Vec<f32>,batch:usize,heads:usize,l:usize,s:usize,e:usize,ev:usize,y:&Vec<f32>,ord:&OrderX)->(ok:bool)
 requires in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),ord.wf(),(forall|n:nat| valid(ord@,n)),
 ensures ok==post(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,y@,ord@),
{
 if batch==0||heads==0||l==0 {
  assert(batch*heads*l*ev==0) by (nonlinear_arith) requires batch==0||heads==0||l==0;
  return y.len()==0;
 }
 assert(batch*heads*l<=0x100_0000_0000) by (nonlinear_arith)
  requires batch*heads*l*ev<=0x100_0000_0000,ev>0;
 assert(batch*heads<=0x100_0000_0000) by (nonlinear_arith)
  requires batch*heads*l<=0x100_0000_0000,l>0;
 let total=batch*heads*l*ev;if y.len()!=total {return false;}
 let expected=reference(a,b,c,batch,heads,l,s,e,ev,ord);let mut q:usize=0;
 while q<total
 invariant in_domain(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),total==batch*heads*l*ev,y.len()==total,expected.len()==total,q<=total,ord.wf(),(forall|n:nat| valid(ord@,n)),
  post(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,expected@,ord@),
  forall|u:int| 0<=u<q ==> #[trigger] cell_ok(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,y@,u,ord@),
 decreases total-q,
 {
  assert(cell_ok(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,expected@,q as int,ord@));
  if !f_feq(y[q],expected[q]) {
   assert(!cell_ok(a@,b@,c@,batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,y@,q as int,ord@));
   return false;
  }
  q=q+1;
 }
 true
}
} // verus!
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {
use super::*;
#[no_mangle]
pub unsafe extern "C" fn kbv_ref(a:*const f32,b:*const f32,c:*const f32,y:*mut f32,batch:u64,heads:u64,l:u64,s:u64,e:u64,ev:u64,code:*const u64)->i32 {
let Some(n_a)=batch.checked_mul(heads).and_then(|v| v.checked_mul(l)).and_then(|v| v.checked_mul(e)) else {return -2;};
let Some(n_b)=batch.checked_mul(heads).and_then(|v| v.checked_mul(s)).and_then(|v| v.checked_mul(e)) else {return -2;};
let Some(n_c)=batch.checked_mul(heads).and_then(|v| v.checked_mul(s)).and_then(|v| v.checked_mul(ev)) else {return -2;};
let Some(n_ny)=batch.checked_mul(heads).and_then(|v| v.checked_mul(l)).and_then(|v| v.checked_mul(ev)) else {return -2;};
if batch>0x100_0000_0000 || heads>0x100_0000_0000 || l>0x100_0000_0000 || s>0x100_0000_0000 || e>0x100_0000_0000 || ev>0x100_0000_0000 || n_a>0x100_0000_0000 || n_b>0x100_0000_0000 || n_c>0x100_0000_0000 || n_ny>0x100_0000_0000 {return -2;}
if e==0 || ev==0 {return -2;}
let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};
if !valid_for_all(&ord) {return -1;}
let vv_a=core::slice::from_raw_parts(a,n_a as usize).to_vec();
let vv_b=core::slice::from_raw_parts(b,n_b as usize).to_vec();
let vv_c=core::slice::from_raw_parts(c,n_c as usize).to_vec();
let yy=reference(&vv_a,&vv_b,&vv_c,batch as usize,heads as usize,l as usize,s as usize,e as usize,ev as usize,&ord); core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len()); 0
}
#[no_mangle]
pub unsafe extern "C" fn kbv_post_check(a:*const f32,b:*const f32,c:*const f32,y:*const f32,batch:u64,heads:u64,l:u64,s:u64,e:u64,ev:u64,code:*const u64)->i32 {
let Some(n_a)=batch.checked_mul(heads).and_then(|v| v.checked_mul(l)).and_then(|v| v.checked_mul(e)) else {return -2;};
let Some(n_b)=batch.checked_mul(heads).and_then(|v| v.checked_mul(s)).and_then(|v| v.checked_mul(e)) else {return -2;};
let Some(n_c)=batch.checked_mul(heads).and_then(|v| v.checked_mul(s)).and_then(|v| v.checked_mul(ev)) else {return -2;};
let Some(n_ny)=batch.checked_mul(heads).and_then(|v| v.checked_mul(l)).and_then(|v| v.checked_mul(ev)) else {return -2;};
if batch>0x100_0000_0000 || heads>0x100_0000_0000 || l>0x100_0000_0000 || s>0x100_0000_0000 || e>0x100_0000_0000 || ev>0x100_0000_0000 || n_a>0x100_0000_0000 || n_b>0x100_0000_0000 || n_c>0x100_0000_0000 || n_ny>0x100_0000_0000 {return -2;}
if e==0 || ev==0 {return -2;}
let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};
if !valid_for_all(&ord) {return -1;}
let vv_a=core::slice::from_raw_parts(a,n_a as usize).to_vec();
let vv_b=core::slice::from_raw_parts(b,n_b as usize).to_vec();
let vv_c=core::slice::from_raw_parts(c,n_c as usize).to_vec();
let yy=core::slice::from_raw_parts(y,n_ny as usize).to_vec(); post_check(&vv_a,&vv_b,&vv_c,batch as usize,heads as usize,l as usize,s as usize,e as usize,ev as usize,&yy,&ord) as i32
}
}
