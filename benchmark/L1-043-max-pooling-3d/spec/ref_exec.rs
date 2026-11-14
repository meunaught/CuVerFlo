#![allow(unused)]
use gpu_model::*;use kbv_idx::*;use kbv_orders::*;use spec_l1_043::*;use vstd::prelude::*;
verus! {
global size_of usize == 8;
pub fn make_geo(n:u64,ic:u64,oc:u64,groups:u64,i0:u64,i1:u64,i2:u64,k0:u64,k1:u64,k2:u64,s0:u64,s1:u64,s2:u64,p0:u64,p1:u64,p2:u64,d0:u64,d1:u64,d2:u64,op0:u64,op1:u64,op2:u64,o0:u64,o1:u64,o2:u64,transposed:bool,has_bias:bool)->(r:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool)) ensures r==((n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,transposed,has_bias)),
{(n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,transposed,has_bias)}
pub fn task_geometry_exec(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->(b:bool) ensures b==task_geometry(g), {g.1==1 && g.2==1 && g.3==1}
pub open spec fn domain(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->bool {
 geometry(g) &&
 g.0<=0x10_0000 && g.1<=0x10_0000 && g.2<=0x10_0000 && g.3<=0x10_0000 &&
 g.4<=0x10_0000 && g.5<=0x10_0000 && g.6<=0x10_0000 &&
 g.7<=0x10_0000 && g.8<=0x10_0000 && g.9<=0x10_0000 &&
 g.10<=0x10_0000 && g.11<=0x10_0000 && g.12<=0x10_0000 &&
 g.13<=0x10_0000 && g.14<=0x10_0000 && g.15<=0x10_0000 &&
 g.16<=0x10_0000 && g.17<=0x10_0000 && g.18<=0x10_0000 &&
 g.19<=0x10_0000 && g.20<=0x10_0000 && g.21<=0x10_0000 &&
 g.22<=0x10_0000 && g.23<=0x10_0000 && g.24<=0x10_0000 &&
 iv(g)<=0x100_0000_0000 && ov(g)<=0x100_0000_0000 && kv(g)<=0x100_0000_0000 &&
 g.1 as nat*iv(g)<=0x100_0000_0000 && g.2 as nat*ov(g)<=0x100_0000_0000 &&
 ni(g)<=0x100_0000_0000 && no(g)<=0x100_0000_0000 && nw(g)<=0x100_0000_0000 && count(g)<=0x100_0000_0000
}
pub proof fn group_facts(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))
 requires geometry(g),
 ensures g.1 as int/g.3 as int>0,g.2 as int/g.3 as int>0,
  (g.1 as int/g.3 as int)*g.3 as int==g.1,
  (g.2 as int/g.3 as int)*g.3 as int==g.2,
{
 assert(g.1 as int%g.3 as int==0);
 assert(g.2 as int%g.3 as int==0);
 vstd::arithmetic::div_mod::lemma_fundamental_div_mod(g.1 as int,g.3 as int);
 vstd::arithmetic::div_mod::lemma_fundamental_div_mod(g.2 as int,g.3 as int);
 vstd::arithmetic::div_mod::lemma_div_pos_is_pos(g.1 as int,g.3 as int);
 vstd::arithmetic::div_mod::lemma_div_pos_is_pos(g.2 as int,g.3 as int);
 assert(g.3 as int*(g.1 as int/g.3 as int)==g.1);
 assert(g.3 as int*(g.2 as int/g.3 as int)==g.2);
 assert((g.1 as int/g.3 as int)*g.3 as int==g.1) by (nonlinear_arith)
  requires g.3 as int*(g.1 as int/g.3 as int)==g.1;
 assert((g.2 as int/g.3 as int)*g.3 as int==g.2) by (nonlinear_arith)
  requires g.3 as int*(g.2 as int/g.3 as int)==g.2;
 assert(g.1 as int/g.3 as int>0) by (nonlinear_arith)
  requires (g.1 as int/g.3 as int)*g.3 as int==g.1,g.1>0,g.3>0;
 assert(g.2 as int/g.3 as int>0) by (nonlinear_arith)
  requires (g.2 as int/g.3 as int)*g.3 as int==g.2,g.2>0,g.3>0;
}
pub proof fn assoc4(a:int,b:int,c:int,d:int)
 ensures a*(b*c*d)==a*b*c*d,
{assert(a*(b*c*d)==a*b*c*d) by (nonlinear_arith);}
pub proof fn commute(a:int,b:int)
 ensures a*b==b*a,
{assert(a*b==b*a) by (nonlinear_arith);}
pub proof fn geometry_algebra(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))
 requires g.3>0,
 ensures ni(g)==g.0 as int*g.1 as int*g.4 as int*g.5 as int*g.6 as int,
  no(g)==g.0 as int*g.2 as int*g.22 as int*g.23 as int*g.24 as int,
  g.1 as int*iv(g) as int==g.1 as int*g.4 as int*g.5 as int*g.6 as int,
  g.2 as int*ov(g) as int==g.2 as int*g.22 as int*g.23 as int*g.24 as int,
  nw(g)==(if g.25 {g.1 as int*(g.2 as int/g.3 as int)*g.7 as int*g.8 as int*g.9 as int} else {g.2 as int*(g.1 as int/g.3 as int)*g.7 as int*g.8 as int*g.9 as int}),
  count(g)==(g.1 as int/g.3 as int)*g.7 as int*g.8 as int*g.9 as int,
  count(g)==kv(g) as int*(g.1 as int/g.3 as int),
{
 let icg=g.1 as int/g.3 as int;let ocg=g.2 as int/g.3 as int;
 assert(g.1 as nat/g.3 as nat==icg);
 assert(g.2 as nat/g.3 as nat==ocg);
 assert(count(g)==icg*kv(g) as int);
 assert(kv(g)==g.7 as int*g.8 as int*g.9 as int);
 assert(ni(g)==g.0 as int*g.1 as int*g.4 as int*g.5 as int*g.6 as int) by (nonlinear_arith);
 assert(no(g)==g.0 as int*g.2 as int*g.22 as int*g.23 as int*g.24 as int) by (nonlinear_arith);
 assert(g.1 as int*iv(g) as int==g.1 as int*g.4 as int*g.5 as int*g.6 as int) by (nonlinear_arith);
 assert(g.2 as int*ov(g) as int==g.2 as int*g.22 as int*g.23 as int*g.24 as int) by (nonlinear_arith);
 assoc4(icg,g.7 as int,g.8 as int,g.9 as int);
 commute(icg,kv(g) as int);
 if g.25 {
  assert(nw(g)==g.1 as int*ocg*kv(g) as int);
  assoc4(g.1 as int*ocg,g.7 as int,g.8 as int,g.9 as int);
 } else {
  assert(nw(g)==g.2 as int*icg*kv(g) as int);
  assoc4(g.2 as int*icg,g.7 as int,g.8 as int,g.9 as int);
 }
}
pub proof fn axis_bounds(t:int,k:int,i:int,s:int,p:int,d:int,tr:bool)
 requires i>0,s>0,d>0,
 ensures axis_input(t,k,i,s,p,d,tr) is Some ==> 0<=axis_input(t,k,i,s,p,d,tr)->Some_0<i,
{
 if tr && axis_input(t,k,i,s,p,d,tr) is Some {
  vstd::arithmetic::div_mod::lemma_div_pos_is_pos(t+p-k*d,s);
 }
}
pub open spec fn ix5(d1:int,d2:int,d3:int,d4:int,b:int,c:int,z0:int,z1:int,z2:int)->int {
 (((b*d1+c)*d2+z0)*d3+z1)*d4+z2
}
pub proof fn bounds5(d0:int,d1:int,d2:int,d3:int,d4:int,b:int,c:int,z0:int,z1:int,z2:int)
 requires 0<=b<d0,0<=c<d1,0<=z0<d2,0<=z1<d3,0<=z2<d4,
 ensures 0<=ix5(d1,d2,d3,d4,b,c,z0,z1,z2)<d0*d1*d2*d3*d4,
  0<=b*d1<=b*d1+c<=((b*d1+c)*d2+z0)<=(((b*d1+c)*d2+z0)*d3+z1)<=ix5(d1,d2,d3,d4,b,c,z0,z1,z2),
{
 lemma_idx3_bounds(d0,d1,d2,b,c,z0);
 let a=(b*d1+c)*d2+z0;
 assert(a<=a*d3) by (nonlinear_arith) requires a>=0,d3>=1;
 lemma_idx3_bounds(d0*d1*d2,d3,d4,a,z1,z2);
}
pub proof fn operands_bounds(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:int,r:int)
 requires geometry(g),0<=q<no(g),0<=r<count(g),
 ensures operands(g,q,r) is Some ==> 0<=operands(g,q,r)->Some_0.0<ni(g) && 0<=operands(g,q,r)->Some_0.1<nw(g),
{
 group_facts(g);geometry_algebra(g);
 assert(ov(g)>0) by (nonlinear_arith) requires g.22>0,g.23>0,g.24>0;
 assert(kv(g)>0) by (nonlinear_arith) requires g.7>0,g.8>0,g.9>0;
 let icg=g.1 as int/g.3 as int;let ocg=g.2 as int/g.3 as int;
 lemma_split3(g.0 as int,g.2 as int,ov(g) as int,q);
 let b=(q/ov(g) as int)/g.2 as int;let oc=och(g,q);let t=q%ov(g) as int;
 lemma_split3(g.22 as int,g.23 as int,g.24 as int,t);
 lemma_split2(kv(g) as int,icg,r);let kp=r/icg;let local=r%icg;
 lemma_split3(g.7 as int,g.8 as int,g.9 as int,kp);
 assert(g.3 as int*ocg==g.2) by (nonlinear_arith)
  requires ocg*g.3 as int==g.2;
 lemma_split2(g.3 as int,ocg,oc);
 lemma_idx2_bounds(g.3 as int,icg,oc/ocg,local);
 let c=(oc/ocg)*icg+local;
 assert(0<=c<g.1) by (nonlinear_arith)
  requires 0<=c<g.3 as int*icg,icg*g.3 as int==g.1;
 let t0=(t/g.24 as int)/g.23 as int;let t1=(t/g.24 as int)%g.23 as int;let t2=t%g.24 as int;
 let k0=(kp/g.9 as int)/g.8 as int;let k1=(kp/g.9 as int)%g.8 as int;let k2=kp%g.9 as int;
 axis_bounds(t0,k0,g.4 as int,g.10 as int,g.13 as int,g.16 as int,false);
 axis_bounds(t1,k1,g.5 as int,g.11 as int,g.14 as int,g.17 as int,false);
 axis_bounds(t2,k2,g.6 as int,g.12 as int,g.15 as int,g.18 as int,false);
 let a0=axis_input(t0,k0,g.4 as int,g.10 as int,g.13 as int,g.16 as int,false);
 let a1=axis_input(t1,k1,g.5 as int,g.11 as int,g.14 as int,g.17 as int,false);
 let a2=axis_input(t2,k2,g.6 as int,g.12 as int,g.15 as int,g.18 as int,false);
 if a0 is Some && a1 is Some && a2 is Some {
  bounds5(g.0 as int,g.1 as int,g.4 as int,g.5 as int,g.6 as int,b,c,a0->Some_0,a1->Some_0,a2->Some_0);
  if false {bounds5(g.1 as int,ocg,g.7 as int,g.8 as int,g.9 as int,c,oc%ocg,k0,k1,k2);}
  else {bounds5(g.2 as int,icg,g.7 as int,g.8 as int,g.9 as int,oc,local,k0,k1,k2);}
 }
}
pub fn flat5_exec(d0:u64,d1:u64,d2:u64,d3:u64,d4:u64,b:u64,c:u64,z0:u64,z1:u64,z2:u64)->(v:u64)
 requires b<d0,c<d1,z0<d2,z1<d3,z2<d4,d0*d1*d2*d3*d4<=0x100_0000_0000,
 ensures v==ix5(d1 as int,d2 as int,d3 as int,d4 as int,b as int,c as int,z0 as int,z1 as int,z2 as int),v<d0*d1*d2*d3*d4,
{proof {bounds5(d0 as int,d1 as int,d2 as int,d3 as int,d4 as int,b as int,c as int,z0 as int,z1 as int,z2 as int);}
 (((b*d1+c)*d2+z0)*d3+z1)*d4+z2}
pub fn axis_exec(t:u64,k:u64,i:u64,s:u64,p:u64,d:u64,tr:bool)->(v:Option<u64>)
 requires t<=0x10_0000,k<=0x10_0000,0<i<=0x10_0000,0<s<=0x10_0000,p<=0x10_0000,0<d<=0x10_0000,
 ensures (match v {Some(a)=>axis_input(t as int,k as int,i as int,s as int,p as int,d as int,tr)==Some(a as int),None=>axis_input(t as int,k as int,i as int,s as int,p as int,d as int,tr) is None}),
{
 assert(k*d<=0x100_0000_0000) by (nonlinear_arith) requires k<=0x10_0000,d<=0x10_0000;
 let kd=k*d;
 if tr {
  let v=t+p;
  if v>=kd && s>0 {let u=v-kd;if u%s==0 && u/s<i {return Some(u/s);}}
 } else {
  assert(t*s<=0x100_0000_0000) by (nonlinear_arith) requires t<=0x10_0000,s<=0x10_0000;
  let v=t*s+kd;if v>=p {let u=v-p;if u<i {return Some(u);}}
 }
 None
}
pub fn product5(a:u64,b:u64,c:u64,d:u64,e:u64)->(v:Option<u64>)
 requires b>0,c>0,d>0,e>0,
 ensures (match v {Some(n)=>n==a*b*c*d*e,None=>a*b*c*d*e>0xffff_ffff_ffff_ffff}),
{
 assert(a*b<=a*b*c<=a*b*c*d<=a*b*c*d*e) by (nonlinear_arith)
  requires a>=0,b>0,c>0,d>0,e>0;
 let first=match a.checked_mul(b) {Some(v)=>v,None=>return None};
 let second=match first.checked_mul(c) {Some(v)=>v,None=>return None};
 let third=match second.checked_mul(d) {Some(v)=>v,None=>return None};
 third.checked_mul(e)
}
pub fn check_domain(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->(ok:bool)
 ensures ok==domain(g),
{
 if g.0>0x10_0000 || g.1>0x10_0000 || g.2>0x10_0000 || g.3>0x10_0000 || g.4>0x10_0000 || g.5>0x10_0000 || g.6>0x10_0000 || g.7>0x10_0000 || g.8>0x10_0000 || g.9>0x10_0000 || g.10>0x10_0000 || g.11>0x10_0000 || g.12>0x10_0000 || g.13>0x10_0000 || g.14>0x10_0000 || g.15>0x10_0000 || g.16>0x10_0000 || g.17>0x10_0000 || g.18>0x10_0000 || g.19>0x10_0000 || g.20>0x10_0000 || g.21>0x10_0000 || g.22>0x10_0000 || g.23>0x10_0000 || g.24>0x10_0000 {return false;}
 if g.1==0 || g.2==0 || g.3==0 || g.1%g.3!=0 || g.2%g.3!=0 {return false;}
 proof {geometry_algebra(g);}
 if !task_geometry_exec(g) {return false;}
 if !axis_shape_exec(g.4,g.7,g.10,g.13,g.16,g.19,g.22,g.25) ||
    !axis_shape_exec(g.5,g.8,g.11,g.14,g.17,g.20,g.23,g.25) ||
    !axis_shape_exec(g.6,g.9,g.12,g.15,g.18,g.21,g.24,g.25) {return false;}
 proof {group_facts(g);geometry_algebra(g);}
 let icg=g.1/g.3;let ocg=g.2/g.3;
 let iv=match product5(g.4,g.5,g.6,1,1) {Some(v)=>v,None=>return false};
 let ov=match product5(g.22,g.23,g.24,1,1) {Some(v)=>v,None=>return false};
 let kv=match product5(g.7,g.8,g.9,1,1) {Some(v)=>v,None=>return false};
 let ip=match product5(g.1,g.4,g.5,g.6,1) {Some(v)=>v,None=>return false};
 let op=match product5(g.2,g.22,g.23,g.24,1) {Some(v)=>v,None=>return false};
 let nin=match product5(g.0,g.1,g.4,g.5,g.6) {Some(v)=>v,None=>return false};
 let nout=match product5(g.0,g.2,g.22,g.23,g.24) {Some(v)=>v,None=>return false};
 let nw=if g.25 {product5(g.1,ocg,g.7,g.8,g.9)} else {product5(g.2,icg,g.7,g.8,g.9)};
 let nw=match nw {Some(v)=>v,None=>return false};
 let count=match product5(icg,g.7,g.8,g.9,1) {Some(v)=>v,None=>return false};
 iv<=0x100_0000_0000 && ov<=0x100_0000_0000 && kv<=0x100_0000_0000 &&
 ip<=0x100_0000_0000 && op<=0x100_0000_0000 && nin<=0x100_0000_0000 && nout<=0x100_0000_0000 && nw<=0x100_0000_0000 && count<=0x100_0000_0000
}
pub fn sizes(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->(v:(u64,u64,u64,u64,u64))
 requires domain(g),
 ensures v.0==ni(g),v.1==nw(g),v.2==no(g),v.3==count(g),v.4==ov(g),
{
 proof {group_facts(g);geometry_algebra(g);}
 if g.3==0 {return (0,0,0,0,0);}
 let icg=g.1/g.3;let ocg=g.2/g.3;
 let nin=match product5(g.0,g.1,g.4,g.5,g.6) {Some(v)=>v,None=>return (0,0,0,0,0)};
 let nout=match product5(g.0,g.2,g.22,g.23,g.24) {Some(v)=>v,None=>return (0,0,0,0,0)};
 let nw=if g.25 {product5(g.1,ocg,g.7,g.8,g.9)} else {product5(g.2,icg,g.7,g.8,g.9)};
 let nw=match nw {Some(v)=>v,None=>return (0,0,0,0,0)};
 let count=match product5(icg,g.7,g.8,g.9,1) {Some(v)=>v,None=>return (0,0,0,0,0)};
 let ov=match product5(g.22,g.23,g.24,1,1) {Some(v)=>v,None=>return (0,0,0,0,0)};
 (nin,nw,nout,count,ov)
}
pub fn operands_exec(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:u64,r:u64)->(result:Option<(u64,u64)>)
 requires domain(g),q<no(g),r<count(g),
 ensures (match result {Some((a,b))=>operands(g,q as int,r as int)==Some((a as int,b as int)) && a<ni(g) && b<nw(g),None=>operands(g,q as int,r as int) is None}),
{
 if g.3==0 || g.1==0 || g.2==0 || g.8==0 || g.9==0 || g.23==0 || g.24==0 {return None;}
 let (_,_,_,_,ov)=sizes(g);
 if ov==0 {return None;}
 proof {group_facts(g);geometry_algebra(g);lemma_split3(g.0 as int,g.2 as int,ov as int,q as int);}
 let icg=g.1/g.3;let ocg=g.2/g.3;
 if icg==0 || ocg==0 {return None;}
 let b=(q/ov)/g.2;let oc=(q/ov)%g.2;let t=q%ov;
 let kp=r/icg;let local=r%icg;
 proof {
  lemma_split3(g.22 as int,g.23 as int,g.24 as int,t as int);
  lemma_split2(kv(g) as int,icg as int,r as int);
  lemma_split3(g.7 as int,g.8 as int,g.9 as int,kp as int);
  assert(g.3 as int*ocg as int==g.2) by (nonlinear_arith) requires ocg as int*g.3 as int==g.2;
  lemma_split2(g.3 as int,ocg as int,oc as int);
  lemma_idx2_bounds(g.3 as int,icg as int,(oc/ocg) as int,local as int);
  assert((oc/ocg)*icg+local<g.1) by (nonlinear_arith)
   requires (oc/ocg)*icg+local<g.3 as int*icg as int,icg as int*g.3 as int==g.1;
 }
 let c=(oc/ocg)*icg+local;
 let t0=(t/g.24)/g.23;let t1=(t/g.24)%g.23;let t2=t%g.24;
 let k0=(kp/g.9)/g.8;let k1=(kp/g.9)%g.8;let k2=kp%g.9;
 let a0=axis_exec(t0,k0,g.4,g.10,g.13,g.16,false);
 let a1=axis_exec(t1,k1,g.5,g.11,g.14,g.17,false);
 let a2=axis_exec(t2,k2,g.6,g.12,g.15,g.18,false);
 match (a0,a1,a2) {
  (Some(z0),Some(z1),Some(z2))=>{
   proof {
    axis_bounds(t0 as int,k0 as int,g.4 as int,g.10 as int,g.13 as int,g.16 as int,false);
    axis_bounds(t1 as int,k1 as int,g.5 as int,g.11 as int,g.14 as int,g.17 as int,false);
    axis_bounds(t2 as int,k2 as int,g.6 as int,g.12 as int,g.15 as int,g.18 as int,false);
   }
   let i=flat5_exec(g.0,g.1,g.4,g.5,g.6,b,c,z0,z1,z2);
   let j=if false {flat5_exec(g.1,ocg,g.7,g.8,g.9,c,oc%ocg,k0,k1,k2)}
         else {flat5_exec(g.2,icg,g.7,g.8,g.9,oc,local,k0,k1,k2)};
   Some((i,j))
  },
  _=>None,
 }
}
pub fn axis_shape_exec(i:u64,k:u64,s:u64,p:u64,d:u64,op:u64,o:u64,tr:bool)->(ok:bool)
 requires i<=0x10_0000,k<=0x10_0000,s<=0x10_0000,p<=0x10_0000,d<=0x10_0000,op<=0x10_0000,o<=0x10_0000,
 ensures ok==axis_shape(i as nat,k as nat,s as nat,p as nat,d as nat,op as nat,o as nat,tr),
{
 if i==0 || k==0 || s==0 || d==0 || o==0 || 2*p>k || op!=0 {return false;}
 assert(d*(k-1)<=0x100_0000_0000) by (nonlinear_arith) requires d<=0x10_0000,1<=k<=0x10_0000;
 let extent=d*(k-1)+1;let mut padding=i+2*p;if tr {padding=padding+s-1;}
 if padding<extent {return false;}
 let raw=(padding-extent)/s+1;
 proof {vstd::arithmetic::div_mod::lemma_fundamental_div_mod((padding-extent) as int,s as int);vstd::arithmetic::div_mod::lemma_mod_bound((padding-extent) as int,s as int);}
 assert((raw-1)*s<=padding-extent && raw<=padding+1) by (nonlinear_arith)
  requires s>=1,padding>=extent,(padding-extent) as int==s as int*(raw as int-1)+(padding-extent) as int%s as int,(padding-extent) as int%s as int>=0;
 let out=if tr && (raw-1)*s>=i+p {raw-1} else {raw};o==out
}
pub fn start_exec(t:u64,s:u64,p:u64,d:u64)->(v:u64)
 requires t<=0x10_0000,s<=0x10_0000,p<=0x10_0000,1<=d<=0x10_0000,
 ensures v==adjusted_start(t as int,s as int,p as int,d as int),v<=0x200_0000_0000,
{
 assert(t*s<=0x100_0000_0000) by (nonlinear_arith) requires t<=0x10_0000,s<=0x10_0000;
 let raw=t*s;if raw>=p {raw-p} else {
  if d==0 {return 0;}
  let diff=p-raw;let steps=(diff+d-1)/d;
  proof {vstd::arithmetic::div_mod::lemma_fundamental_div_mod((diff+d-1) as int,d as int);vstd::arithmetic::div_mod::lemma_mod_bound((diff+d-1) as int,d as int);}
  assert(steps<=diff+d-1) by (nonlinear_arith) requires d>=1,(diff+d-1) as int==steps as int*d as int+(diff+d-1) as int%d as int,(diff+d-1) as int%d as int>=0;
  assert(diff<=steps*d && steps*d<=0x200_0000_0000) by (nonlinear_arith)
   requires diff<=0x10_0000,d<=0x10_0000,d>=1,steps<=diff+d-1,(diff+d-1) as int==steps as int*d as int+(diff+d-1) as int%d as int,0<=((diff+d-1) as int%d as int)<d;
  steps*d-diff
 }
}
pub fn initial_index_exec(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:u64)->(i:i64)
 requires domain(g),q<no(g),
 ensures i==initial_index(g,q as int),
{
 let (_,_,_,_,v)=sizes(g);if v==0 || g.24==0 || g.23==0 {return 0;}
 let t=q%v;proof {lemma_split3(g.22 as int,g.23 as int,g.24 as int,t as int);}
 let z=start_exec((t/g.24)/g.23,g.10,g.13,g.16) as u32;let h=start_exec((t/g.24)%g.23,g.11,g.14,g.17) as u32;let w=start_exec(t%g.24,g.12,g.15,g.18) as u32;
 assert(z as int*g.5+h as int<=0xffff_ffff_ffff_ffff) by (nonlinear_arith) requires z as int<=0xffff_ffff,h as int<=0xffff_ffff,g.5<=0x10_0000;
 let row=(z as u64*g.5+h as u64) as u32;
 assert(row as int*g.6+w as int<=0xffff_ffff_ffff_ffff) by (nonlinear_arith) requires row as int<=0xffff_ffff,w as int<=0xffff_ffff,g.6<=0x10_0000;
 ((row as u64*g.6+w as u64) as u32 as i32) as i64
}
pub fn pool_step_exec(acc:Option<(f32,i64)>,v:f32,i:i64)->(out:Option<(f32,i64)>)
 ensures out==pool_step(acc,v,i),
{
 match acc {None=>if f_bits(v)==0xff80_0000u32 {None} else {Some((v,i))},Some((a,j))=>if f_lt(a,v)||f_is_nan(v){Some((v,i))}else{Some((a,j))}}
}
pub fn result_bits(acc:Option<(f32,i64)>,initial:i64,slot:u64)->(bits_out:u32)
 ensures bits_out==if slot==0 {selected_bits(acc)} else if slot==1 {0u32} else if slot==2 {(match acc {None=>initial,Some((v,i))=>i}) as u32} else {((match acc {None=>initial,Some((v,i))=>i}) as u64>>32) as u32},
{
 if slot==0 {match acc {None=>0xff80_0000u32,Some((v,i))=>f_bits(v)}} else if slot==1 {0u32} else {
  let index=match acc {None=>initial,Some((v,i))=>i};if slot==2 {index as u32} else {(index as u64>>32) as u32}
 }
}
pub fn output_sizes(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->(v:(u64,u64,u64,u64))
 requires domain(g),
 ensures v.0==ni(g),v.1==no(g),v.2==no(g)*width(g),v.3==width(g),1<=v.3<=4,
{
 let (nx,_,ny,_,_)=sizes(g);let width=if g.26 {4u64} else {1u64};(nx,ny,ny*width,width)
}
pub fn input_volume(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->(v:u64)
 requires domain(g),
 ensures v==iv(g),1<=v<=0x100_0000_0000,
{
 assert(iv(g)>0) by (nonlinear_arith) requires g.4>=1,g.5>=1,g.6>=1;
 match product5(g.4,g.5,g.6,1,1) {Some(v)=>v,None=>0}
}
pub fn gather(x:&Vec<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:u64)->(a:Option<(f32,i64)>)
 requires domain(g),x.len()==ni(g),q<no(g),
 ensures a==win(x@,g,q as int,count(g)),
{
 let (_,_,_,cnt,_)=sizes(g);let volume=input_volume(g);let mut r:u64=0;let mut a:Option<(f32,i64)>=None;
 if volume==0 {return a;}
 while r<cnt
 invariant domain(g),x.len()==ni(g),q<no(g),cnt==count(g),volume==iv(g),r<=cnt,a==win(x@,g,q as int,r as nat),
 decreases cnt-r,
 {
  match operands_exec(g,q,r) {None=>{},Some((i,j))=>{a=pool_step_exec(a,x[i as usize],((i%volume) as i32) as i64);}}
  r=r+1;
 }
 a
}
pub fn reference(x:&Vec<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->(y:Vec<f32>)
 requires domain(g),x.len()==ni(g),
 ensures post(x@,g,y@),
{
 let (_,ny,_,word_count)=output_sizes(g);let mut y=Vec::new();let mut q:u64=0;
 while q<ny
 invariant domain(g),x.len()==ni(g),ny==no(g),word_count==width(g),1<=word_count<=4,q<=ny,y.len()==q*word_count,
  forall|i:int| 0<=i<y.len() ==> #[trigger] bits(y@[i])==packed_bits(x@,g,i),
 decreases ny-q,
 {
  let a=gather(x,g,q);let initial=initial_index_exec(g,q);let mut slot:u64=0;
  while slot<word_count
  invariant domain(g),x.len()==ni(g),ny==no(g),word_count==width(g),1<=word_count<=4,q<ny,slot<=word_count,y.len()==q*word_count+slot,
   a==win(x@,g,q as int,count(g)),initial==initial_index(g,q as int),
   forall|i:int| 0<=i<y.len() ==> #[trigger] bits(y@[i])==packed_bits(x@,g,i),
  decreases word_count-slot,
  {
   proof {lemma_join2(word_count as int,q as int,slot as int);}
   let bits=result_bits(a,initial,slot);let value=f_from_bits(bits);y.push(value);slot=slot+1;
  }
  q=q+1;
 }
 y
}
pub fn post_check(x:&Vec<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),y:&Vec<f32>)->(b:bool)
 requires domain(g),x.len()==ni(g),
 ensures b==post(x@,g,y@),
{
 let (_,_,n,_)=output_sizes(g);if y.len()!=n as usize {return false;}
 let expected=reference(x,g);let mut i:usize=0;
 while i<y.len()
 invariant domain(g),x.len()==ni(g),y.len()==no(g)*width(g),post(x@,g,expected@),i<=y.len(),
  forall|j:int| 0<=j<i ==> #[trigger] bits(y@[j])==packed_bits(x@,g,j),
 decreases y.len()-i,
 {if f_bits(y[i])!=f_bits(expected[i]) {return false;}i=i+1;}
 true
}
}
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {use super::*;
#[no_mangle]
pub unsafe extern "C" fn kbv_ref(x:*const f32,y:*mut f32,n:u64,ic:u64,oc:u64,groups:u64,i0:u64,i1:u64,i2:u64,k0:u64,k1:u64,k2:u64,s0:u64,s1:u64,s2:u64,p0:u64,p1:u64,p2:u64,d0:u64,d1:u64,d2:u64,op0:u64,op1:u64,op2:u64,o0:u64,o1:u64,o2:u64,transposed:bool,has_bias:bool)->i32 {let g=make_geo(n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,transposed,has_bias);if !check_domain(g){return -2;}let (nx,_,nwords,_)=output_sizes(g);let xx=core::slice::from_raw_parts(x,nx as usize).to_vec();let yy=reference(&xx,g);core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len());0}

#[no_mangle]
pub unsafe extern "C" fn kbv_post_check(x:*const f32,y:*const f32,n:u64,ic:u64,oc:u64,groups:u64,i0:u64,i1:u64,i2:u64,k0:u64,k1:u64,k2:u64,s0:u64,s1:u64,s2:u64,p0:u64,p1:u64,p2:u64,d0:u64,d1:u64,d2:u64,op0:u64,op1:u64,op2:u64,o0:u64,o1:u64,o2:u64,transposed:bool,has_bias:bool)->i32 {let g=make_geo(n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,transposed,has_bias);if !check_domain(g){return -2;}let (nx,_,nwords,_)=output_sizes(g);let xx=core::slice::from_raw_parts(x,nx as usize).to_vec();let yy=core::slice::from_raw_parts(y,nwords as usize).to_vec();post_check(&xx,g,&yy) as i32}

}
