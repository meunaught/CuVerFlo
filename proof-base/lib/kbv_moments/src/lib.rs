//! Explicit CUDA Welford graphs, executed sequentially on either target.
//! The lane order and fused operations are part of the graph; no floating-point
//! associativity, statistical accuracy or PyTorch equivalence is assumed.
#![cfg_attr(target_arch="nvptx64",no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_orders::*;
use vstd::arithmetic::power2::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
verus! {
global size_of usize == 8;

pub trait Input {
 spec fn input_values(&self)->Seq<f32>;
 fn input_read(&self,i:u64)->(r:f32)
  requires i<self.input_values().len(),
  ensures r==self.input_values()[i as int];
}
pub struct HostInput<'a> {pub values:&'a [f32]}
impl<'a> Input for HostInput<'a> {
 open spec fn input_values(&self)->Seq<f32> {self.values@}
 fn input_read(&self,i:u64)->(r:f32)
 {
  match self.values.get(i as usize) {Some(v)=>*v,None=>0.0f32}
 }
}

#[derive(Copy,Clone)]
pub struct Moment {pub mean:f32,pub m2:f32,pub nf:f32,pub count:u64,pub group:bool}
pub open spec fn empty(group:bool)->Moment {
 Moment{mean:0.0f32,m2:0.0f32,nf:0.0f32,count:0,group}
}
pub open spec fn moment_feq(a:Moment,b:Moment)->bool {
 a.group==b.group && a.count==b.count && feq(a.mean,b.mean) && feq(a.m2,b.m2) && feq(a.nf,b.nf)
}
pub open spec fn moment_step(a:Moment,x:f32,count:u64)->Moment {
 let nf=u64_to_f32(count);let delta=fsub(x,a.mean);
 let mean=fadd(a.mean,fdiv(delta,nf));
 Moment{mean,m2:ffma(delta,fsub(x,mean),a.m2),nf,count,group:a.group}
}
pub open spec fn merge(a:Moment,b:Moment)->Moment {
 let count=(a.count+b.count) as u64;
 if a.group {
  if a.count==0 {b} else if b.count==0 {a} else {
   let delta=fsub(b.mean,a.mean);let nf=fadd(a.nf,b.nf);let ratio=fdiv(b.nf,nf);
   Moment{mean:ffma(delta,ratio,a.mean),m2:ffma(fmul(fmul(delta,delta),a.nf),ratio,fadd(a.m2,b.m2)),nf,count,group:true}
  }
 } else {
  let na=u64_to_f32(a.count);let nb=u64_to_f32(b.count);
  let nf=u64_to_f32(count);let factor=if count==0 {1.0f32} else {fdiv(1.0f32,nf)};
  let delta=fsub(a.mean,b.mean);
  Moment{mean:fmul(ffma(na,a.mean,fmul(nb,b.mean)),factor),
   m2:fadd(a.m2,ffma(fmul(fmul(fmul(delta,delta),na),nb),factor,b.m2)),nf,count,group:false}
 }
}
impl AddOp for Moment {
 open spec fn op(a:Moment,b:Moment)->Moment {merge(a,b)}
 open spec fn zero()->Moment {empty(true)}
}

pub proof fn lemma_step_feq(a:Moment,a2:Moment,x:f32,x2:f32,count:u64)
 requires moment_feq(a,a2),feq(x,x2),
 ensures moment_feq(moment_step(a,x,count),moment_step(a2,x2,count)),
{
 let nf=u64_to_f32(count);
 lemma_feq_congruence(x,x2,a.mean,a2.mean);
 let d=fsub(x,a.mean);let d2=fsub(x2,a2.mean);
 lemma_feq_congruence(d,d2,nf,nf);
 lemma_feq_congruence(a.mean,a2.mean,fdiv(d,nf),fdiv(d2,nf));
 let m=fadd(a.mean,fdiv(d,nf));let m2=fadd(a2.mean,fdiv(d2,nf));
 lemma_feq_congruence(x,x2,m,m2);
 lemma_fma_feq(d,d2,fsub(x,m),fsub(x2,m2),a.m2,a2.m2);
}
pub proof fn lemma_merge_feq(a:Moment,a2:Moment,b:Moment,b2:Moment)
 requires moment_feq(a,a2),moment_feq(b,b2),a.count<=0x1000_0000_0000_0000,b.count<=0x1000_0000_0000_0000,
 ensures moment_feq(merge(a,b),merge(a2,b2)),
{
 if a.group {
  if a.count>0 && b.count>0 {
   lemma_feq_congruence(b.mean,b2.mean,a.mean,a2.mean);
   lemma_feq_congruence(a.nf,a2.nf,b.nf,b2.nf);
   let d=fsub(b.mean,a.mean);let d2=fsub(b2.mean,a2.mean);
   let nf=fadd(a.nf,b.nf);let nf2=fadd(a2.nf,b2.nf);
   lemma_feq_congruence(b.nf,b2.nf,nf,nf2);
   let r=fdiv(b.nf,nf);let r2=fdiv(b2.nf,nf2);
   lemma_fma_feq(d,d2,r,r2,a.mean,a2.mean);
   lemma_feq_congruence(d,d2,d,d2);
   lemma_feq_congruence(fmul(d,d),fmul(d2,d2),a.nf,a2.nf);
   lemma_feq_congruence(a.m2,a2.m2,b.m2,b2.m2);
   lemma_fma_feq(fmul(fmul(d,d),a.nf),fmul(fmul(d2,d2),a2.nf),r,r2,fadd(a.m2,b.m2),fadd(a2.m2,b2.m2));
  }
 } else {
  let na=u64_to_f32(a.count);let nb=u64_to_f32(b.count);
  let nf=u64_to_f32((a.count+b.count) as u64);
  let factor=if a.count+b.count==0 {1.0f32} else {fdiv(1.0f32,nf)};
  lemma_feq_congruence(nb,nb,b.mean,b2.mean);
  lemma_fma_feq(na,na,a.mean,a2.mean,fmul(nb,b.mean),fmul(nb,b2.mean));
  lemma_feq_congruence(ffma(na,a.mean,fmul(nb,b.mean)),ffma(na,a2.mean,fmul(nb,b2.mean)),factor,factor);
  lemma_feq_congruence(a.mean,a2.mean,b.mean,b2.mean);
  let d=fsub(a.mean,b.mean);let d2=fsub(a2.mean,b2.mean);
  lemma_feq_congruence(d,d2,d,d2);
  lemma_feq_congruence(fmul(d,d),fmul(d2,d2),na,na);
  lemma_feq_congruence(fmul(fmul(d,d),na),fmul(fmul(d2,d2),na),nb,nb);
  lemma_fma_feq(fmul(fmul(fmul(d,d),na),nb),fmul(fmul(fmul(d2,d2),na),nb),factor,factor,b.m2,b2.m2);
  lemma_feq_congruence(a.m2,a2.m2,ffma(fmul(fmul(fmul(d,d),na),nb),factor,b.m2),ffma(fmul(fmul(fmul(d2,d2),na),nb),factor,b2.m2));
 }
}

pub fn step_exec(a:Moment,x:f32,count:u64)->(r:Moment)
 ensures moment_feq(r,moment_step(a,x,count)),r.count==count,r.group==a.group,
{
 let nf=f_from_u64(count);let delta=x - a.mean;let d=delta / nf;
 proof {lemma_feq_congruence(delta,fsub(x,a.mean),nf,nf);}
 let mean=a.mean + d;
 proof {lemma_feq_congruence(a.mean,a.mean,d,fdiv(fsub(x,a.mean),nf));}
 let rest=x - mean;
 proof {lemma_feq_congruence(x,x,mean,fadd(a.mean,fdiv(fsub(x,a.mean),nf)));}
 let m2=f_fma(delta,rest,a.m2);
 proof {lemma_fma_feq(delta,fsub(x,a.mean),rest,fsub(x,fadd(a.mean,fdiv(fsub(x,a.mean),nf))),a.m2,a.m2);}
 Moment{mean,m2,nf,count,group:a.group}
}

pub fn merge_exec(a:Moment,b:Moment)->(r:Moment)
 requires a.group==b.group,a.count<=0x1000_0000_0000_0000,b.count<=0x1000_0000_0000_0000,
 ensures moment_feq(r,merge(a,b)),r.count==a.count+b.count,r.group==a.group,
{
 let count=a.count+b.count;
 if a.group {
  if a.count==0 {return b;}if b.count==0 {return a;}
  let delta=b.mean - a.mean;let nf=a.nf + b.nf;let ratio=b.nf / nf;
  proof {lemma_feq_congruence(b.nf,b.nf,nf,fadd(a.nf,b.nf));}
  let mean=f_fma(delta,ratio,a.mean);
  proof {lemma_fma_feq(delta,fsub(b.mean,a.mean),ratio,fdiv(b.nf,fadd(a.nf,b.nf)),a.mean,a.mean);}
  let square=delta * delta;
  proof {lemma_feq_congruence(delta,fsub(b.mean,a.mean),delta,fsub(b.mean,a.mean));}
  let scaled=square * a.nf;
  proof {lemma_feq_congruence(square,fmul(fsub(b.mean,a.mean),fsub(b.mean,a.mean)),a.nf,a.nf);}
  let sum=a.m2 + b.m2;let m2=f_fma(scaled,ratio,sum);
  proof {lemma_fma_feq(scaled,fmul(fmul(fsub(b.mean,a.mean),fsub(b.mean,a.mean)),a.nf),ratio,fdiv(b.nf,fadd(a.nf,b.nf)),sum,fadd(a.m2,b.m2));}
  Moment{mean,m2,nf,count,group:true}
 } else {
  let na=f_from_u64(a.count);let nb=f_from_u64(b.count);let nf=f_from_u64(count);
  let factor=if count==0 {1.0f32} else {1.0f32 / nf};
  let ghost fac=if count==0 {1.0f32} else {fdiv(1.0f32,u64_to_f32(count))};
  let mb=nb * b.mean;let numerator=f_fma(na,a.mean,mb);
  proof {lemma_fma_feq(na,na,a.mean,a.mean,mb,fmul(nb,b.mean));}
  let mean=numerator * factor;
  proof {lemma_feq_congruence(numerator,ffma(na,a.mean,fmul(nb,b.mean)),factor,fac);}
  let delta=a.mean - b.mean;let square=delta * delta;
  proof {lemma_feq_congruence(delta,fsub(a.mean,b.mean),delta,fsub(a.mean,b.mean));}
  let left=square * na;
  proof {lemma_feq_congruence(square,fmul(fsub(a.mean,b.mean),fsub(a.mean,b.mean)),na,na);}
  let product=left * nb;
  proof {lemma_feq_congruence(left,fmul(fmul(fsub(a.mean,b.mean),fsub(a.mean,b.mean)),na),nb,nb);}
  let tail=f_fma(product,factor,b.m2);
  proof {lemma_fma_feq(product,fmul(fmul(fmul(fsub(a.mean,b.mean),fsub(a.mean,b.mean)),na),nb),factor,fac,b.m2,b.m2);}
  let m2=a.m2 + tail;
  proof {lemma_feq_congruence(a.m2,a.m2,tail,ffma(fmul(fmul(fmul(fsub(a.mean,b.mean),fsub(a.mean,b.mean)),na),nb),fac,b.m2));}
  Moment{mean,m2,nf,count,group:false}
 }
}

pub open spec fn fold(xs:Seq<f32>,group:bool)->Moment decreases xs.len(), {
 if xs.len()==0 {empty(group)} else {moment_step(fold(xs.drop_last(),group),xs.last(),xs.len() as u64)}
}
pub proof fn lemma_fold_step(a:Moment,x:f32,xs:Seq<f32>,i:int,group:bool)
 requires 0<=i<xs.len(),moment_feq(a,fold(xs.take(i),group)),feq(x,xs[i]),
 ensures moment_feq(moment_step(a,x,(i+1) as u64),fold(xs.take(i+1),group)),
{
 assert(xs.take(i+1).drop_last()=~=xs.take(i));
 lemma_step_feq(a,fold(xs.take(i),group),x,xs[i],(i+1) as u64);
}
pub open spec fn stride(n:nat,group:bool)->nat {
 if group {if n<512 {32} else {512}}
 else {if n<=32 {32} else if n<=64 {64} else if n<=128 {128} else if n<=256 {256} else {512}}
}
pub open spec fn reverse10(x:u64)->u64 {
 ((x&1)<<9)|((x&2)<<7)|((x&4)<<5)|((x&8)<<3)|((x&16)<<1)|
 ((x&32)>>1)|((x&64)>>3)|((x&128)>>5)|((x&256)>>7)|((x&512)>>9)
}
pub fn reverse10_exec(x:u64)->(r:u64)
 ensures r==reverse10(x),r<1024,
{
 let r=((x&1)<<9)|((x&2)<<7)|((x&4)<<5)|((x&8)<<3)|((x&16)<<1)|
       ((x&32)>>1)|((x&64)>>3)|((x&128)>>5)|((x&256)>>7)|((x&512)>>9);
 assert(r<1024) by (bit_vector)
  requires r==(((x&1)<<9)|((x&2)<<7)|((x&4)<<5)|((x&8)<<3)|((x&16)<<1)|
       ((x&32)>>1)|((x&64)>>3)|((x&128)>>5)|((x&256)>>7)|((x&512)>>9));
 r
}
pub open spec fn leaf_count(n:nat,group:bool)->nat {if group {if n<512 {32} else {512}} else {1024}}
pub open spec fn levels(n:nat,group:bool)->nat {if group {if n<512 {5} else {9}} else {10}}
pub open spec fn lane_map(pos:nat,n:nat,group:bool)->nat {
 if group {if n<512 {pos} else {(pos%16)*32+pos/16}} else {reverse10(pos as u64) as nat}
}
pub open spec fn lane(xs:Seq<f32>,index:nat,group:bool)->Moment {
 let p=stride(xs.len(),group);
 if index>=p {empty(group)} else {fold(kbv_orders::sub(xs,index as int,p as int,cnt(xs.len(),index,p)),group)}
}
pub open spec fn leaves(xs:Seq<f32>,group:bool)->Seq<Moment> {
 Seq::new(leaf_count(xs.len(),group),|i:int| lane(xs,lane_map(i as nat,xs.len(),group),group))
}
pub open spec fn moments(xs:Seq<f32>,group:bool)->Moment {tree(leaves(xs,group),levels(xs.len(),group))}

pub open spec fn variance(m:Moment,n:u64)->f32 {
 fdiv(m.m2,if m.group {m.nf} else {u64_to_f32(n)})
}
pub open spec fn invstd(m:Moment,n:u64,eps:f32)->f32 {
 fsqrt(fdiv(1.0f32,fadd(variance(m,n),eps)))
}
pub proof fn lemma_invstd_feq(a:Moment,b:Moment,n:u64,eps:f32)
 requires moment_feq(a,b),
 ensures feq(invstd(a,n,eps),invstd(b,n,eps)),
{
 let x=if a.group {a.nf} else {u64_to_f32(n)};
 let y=if b.group {b.nf} else {u64_to_f32(n)};
 lemma_feq_congruence(a.m2,b.m2,x,y);
 lemma_feq_congruence(variance(a,n),variance(b,n),eps,eps);
 lemma_feq_congruence(1.0f32,1.0f32,fadd(variance(a,n),eps),fadd(variance(b,n),eps));
 let x=fdiv(1.0f32,fadd(variance(a,n),eps));let y=fdiv(1.0f32,fadd(variance(b,n),eps));
 lemma_feq_congruence(x,y,x,y);
}
pub fn invstd_exec(m:Moment,n:u64,eps:f32)->(r:f32)
 ensures feq(r,invstd(m,n,eps)),
{
 let divisor=if m.group {m.nf} else {f_from_u64(n)};
 let v=m.m2 / divisor;let e=v + eps;
 proof {lemma_feq_congruence(v,variance(m,n),eps,eps);}
 let reciprocal=1.0f32 / e;
 proof {lemma_feq_congruence(1.0f32,1.0f32,e,fadd(variance(m,n),eps));}
 proof {lemma_feq_congruence(reciprocal,fdiv(1.0f32,fadd(variance(m,n),eps)),reciprocal,fdiv(1.0f32,fadd(variance(m,n),eps)));}
 f_sqrt(reciprocal)
}

pub fn lane_exec<S:Input>(src:&S,base:u64,n:u64,index:u64,group:bool)->(r:Moment)
 requires base+n<=src.input_values().len(),src.input_values().len()<=0x100_0000_0000,
 ensures moment_feq(r,lane(src.input_values().subrange(base as int,(base+n) as int),index as nat,group)),
  r.group==group,r.count<=n,
{
 let p=if group {if n<512 {32u64} else {512u64}}
  else {if n<=32 {32} else if n<=64 {64} else if n<=128 {128} else if n<=256 {256} else {512}};
 let mut acc=Moment{mean:0.0f32,m2:0.0f32,nf:0.0f32,count:0,group};
 if index>=p {return acc;}
 if p==0 {return acc;}
 let count=if index<n {(n-1-index)/p+1} else {0};
 let ghost xs=src.input_values().subrange(base as int,(base+n) as int);
 let ghost terms=kbv_orders::sub(xs,index as int,p as int,count as nat);
 assert(count==cnt(n as nat,index as nat,p as nat));
 if index<n {proof {lemma_fundamental_div_mod((n-1-index) as int,p as int);}}
 let mut i:u64=0;
 while i<count
 invariant base+n<=src.input_values().len(),src.input_values().len()<=0x100_0000_0000,n<=0x100_0000_0000,
  p==stride(n as nat,group),0<p<=512,index<p,count==cnt(n as nat,index as nat,p as nat),count<=n,
  xs==src.input_values().subrange(base as int,(base+n) as int),terms==kbv_orders::sub(xs,index as int,p as int,count as nat),
  i<=count,acc.count==i,acc.group==group,moment_feq(acc,fold(terms.take(i as int),group)),
  index<n ==> (n-1-index)==p*((n-1-index)/(p as int))+(n-1-index)%(p as int),
 decreases count-i,
 {
  assert(index+i*p<n) by (nonlinear_arith)
   requires i<count,count==(n-1-index)/(p as int)+1,
    (n-1-index)==p*((n-1-index)/(p as int))+(n-1-index)%(p as int),
    0<=(n-1-index)%(p as int),p>0;
  let x=src.input_read(base+index+i*p);
  proof {lemma_fold_step(acc,x,terms,i as int,group);}
  acc=step_exec(acc,x,i+1);i=i+1;
 }
 assert(terms.take(count as int)=~=terms);
 acc
}

pub proof fn lemma_sub_head<T>(xs:Seq<T>,off:int,st:int,n:nat)
 requires n>0,0<=off<xs.len(),
 ensures kbv_orders::sub(xs,off,st,n)[0] === xs[off],
{}

pub fn tree_0<S:Input>(src:&S,base:u64,n:u64,group:bool,off:u64,st:u64,k:u32)->(r:Moment)
 requires base+n<=src.input_values().len(),src.input_values().len()<=0x100_0000_0000,k==0,st>0,
  off+(pow2(k as nat)-1)*st<leaf_count(n as nat,group),
 ensures moment_feq(r,tree(kbv_orders::sub(leaves(src.input_values().subrange(base as int,(base+n) as int),group),off as int,st as int,pow2(k as nat)),k as nat)),
  r.group==group,r.count<=pow2(k as nat)*n,
{
 let ghost xs=src.input_values().subrange(base as int,(base+n) as int);
 let ghost all=leaves(xs,group);
 let ghost ss=kbv_orders::sub(all,off as int,st as int,pow2(k as nat));
  proof {lemma2_to64();assert(pow2(0)==1);reveal(kbv_orders::sub);reveal_with_fuel(tree,2);}
  assert(xs.len()==n);
  assert(off<all.len());
  assert(ss.len()==1);
  proof {lemma_sub_head(all,off as int,st as int,1);}
  let index=if group {if n<512 {off} else {(off%16)*32+off/16}} else {reverse10_exec(off)};
  assert(index==lane_map(off as nat,n as nat,group));
  let result=lane_exec(src,base,n,index,group);
  assert(result.count<=pow2(k as nat)*n) by (nonlinear_arith)
   requires result.count<=n,pow2(k as nat)==1;
  result

}

// A statically bounded call graph lets the CUDA compiler account for stack use.
// Every level retains the same tree contract and is checked by Verus.
macro_rules! moment_level {
 ($name:ident,$child:ident,$limit:expr) => {
 verus! {
pub fn $name<S:Input>(src:&S,base:u64,n:u64,group:bool,off:u64,st:u64,k:u32)->(r:Moment)
 requires base+n<=src.input_values().len(),src.input_values().len()<=0x100_0000_0000,k<=$limit,k<=10,st>0,
  off+(pow2(k as nat)-1)*st<leaf_count(n as nat,group),
 ensures moment_feq(r,tree(kbv_orders::sub(leaves(src.input_values().subrange(base as int,(base+n) as int),group),off as int,st as int,pow2(k as nat)),k as nat)),
  r.group==group,r.count<=pow2(k as nat)*n,
{
 let ghost xs=src.input_values().subrange(base as int,(base+n) as int);
 let ghost all=leaves(xs,group);
 let ghost ss=kbv_orders::sub(all,off as int,st as int,pow2(k as nat));
 if k==0 {
  proof {lemma2_to64();assert(pow2(0)==1);}
  let index=if group {if n<512 {off} else {(off%16)*32+off/16}} else {reverse10_exec(off)};
  assert(index==lane_map(off as nat,n as nat,group));
  let result=lane_exec(src,base,n,index,group);
  assert(result.count<=pow2(k as nat)*n) by (nonlinear_arith)
   requires result.count<=n,pow2(k as nat)==1;
  result
 } else {
  let ghost h=pow2((k-1) as nat);
  proof {
   lemma_pow2_unfold(k as nat);lemma_pow2_pos((k-1) as nat);
   assert(off+st<=off+(2*h-1)*st) by (nonlinear_arith) requires h>=1;
   assert(st<=(2*h-1)*st) by (nonlinear_arith) requires h>=1;
   assert(off+(h-1)*(2*st)<=off+(2*h-1)*st) by (nonlinear_arith) requires h>=1;
   assert(off+st+(h-1)*(2*st)==off+(2*h-1)*st) by (nonlinear_arith);
  }
  let a= $child(src,base,n,group,off,2*st,k-1);
  let b= $child(src,base,n,group,off+st,2*st,k-1);
  proof {
   lemma2_to64();
   if k-1<10 {lemma_pow2_strictly_increases((k-1) as nat,10);}
   assert(pow2(10)==1024) by {lemma2_to64();}
   assert(a.count<=0x1000_0000_0000_0000 && b.count<=0x1000_0000_0000_0000) by (nonlinear_arith)
    requires a.count<=h*n,b.count<=h*n,h<=1024,n<=0x100_0000_0000;
   lemma_tree_split(ss,k as nat);
   let sa=kbv_orders::sub(all,off as int,2*st as int,h);let sb=kbv_orders::sub(all,off+st as int,2*st as int,h);
   assert forall|j:int| 0<=j<h implies #[trigger] kbv_orders::sub(ss,0,2,h)[j]==sa[j] by {
    assert((j*2)*st==j*(2*st)) by (nonlinear_arith);
   }
   assert forall|j:int| 0<=j<h implies #[trigger] kbv_orders::sub(ss,1,2,h)[j]==sb[j] by {
    assert((1+j*2)*st==st+j*(2*st)) by (nonlinear_arith);
   }
   assert(kbv_orders::sub(ss,0,2,h)=~=sa);assert(kbv_orders::sub(ss,1,2,h)=~=sb);
   lemma_merge_feq(a,tree(sa,(k-1) as nat),b,tree(sb,(k-1) as nat));
  }
  let result=merge_exec(a,b);
  assert(result.count<=pow2(k as nat)*n) by (nonlinear_arith)
   requires result.count==a.count+b.count,a.count<=h*n,b.count<=h*n,pow2(k as nat)==2*h;
  result
 }
}

}
 };
}

moment_level!(tree_1,tree_0,1);
moment_level!(tree_2,tree_1,2);
moment_level!(tree_3,tree_2,3);
moment_level!(tree_4,tree_3,4);
moment_level!(tree_5,tree_4,5);
moment_level!(tree_6,tree_5,6);
moment_level!(tree_7,tree_6,7);
moment_level!(tree_8,tree_7,8);
moment_level!(tree_9,tree_8,9);
moment_level!(tree_10,tree_9,10);

pub fn moments_exec<S:Input>(src:&S,base:u64,n:u64,group:bool)->(r:Moment)
 requires base+n<=src.input_values().len(),src.input_values().len()<=0x100_0000_0000,
 ensures moment_feq(r,moments(src.input_values().subrange(base as int,(base+n) as int),group)),
{
 let k=if group {if n<512 {5u32} else {9u32}} else {10u32};
 proof {lemma2_to64();lemma2_to64();assert(pow2(k as nat)==leaf_count(n as nat,group));}
 let ghost all=leaves(src.input_values().subrange(base as int,(base+n) as int),group);
 assert(kbv_orders::sub(all,0,1,pow2(k as nat))=~=all);
 tree_10(src,base,n,group,0,1,k)
}
}
