#![allow(unused)]
use gpu_model::*;use kbv_idx::*;use kbv_orders::*;use spec_l1_054::*;use vstd::prelude::*;
verus! {
global size_of usize == 8;
pub fn make_geo(n:u64,ic:u64,oc:u64,groups:u64,i0:u64,i1:u64,i2:u64,k0:u64,k1:u64,k2:u64,s0:u64,s1:u64,s2:u64,p0:u64,p1:u64,p2:u64,d0:u64,d1:u64,d2:u64,op0:u64,op1:u64,op2:u64,o0:u64,o1:u64,o2:u64,has_bias:bool,tf32:bool)->(r:Geo) ensures r==((n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,false,has_bias,tf32)),
{(n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,false,has_bias,tf32)}
pub fn task_geometry_exec(g:Geo)->(b:bool) ensures b==task_geometry(g), { g.8==g.7 && g.9==g.7 && g.19==0 && g.20==0 && g.21==0 }
pub open spec fn domain(g:Geo)->bool {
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
pub proof fn group_facts(g:Geo)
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
pub proof fn geometry_algebra(g:Geo)
 requires g.3>0,
 ensures ni(g)==g.0 as int*g.1 as int*g.4 as int*g.5 as int*g.6 as int,
  no(g)==g.0 as int*g.2 as int*g.22 as int*g.23 as int*g.24 as int,
  g.1 as int*iv(g) as int==g.1 as int*g.4 as int*g.5 as int*g.6 as int,
  g.2 as int*ov(g) as int==g.2 as int*g.22 as int*g.23 as int*g.24 as int,
  nw(g)==if g.25 {g.1 as int*(g.2 as int/g.3 as int)*g.7 as int*g.8 as int*g.9 as int} else {g.2 as int*(g.1 as int/g.3 as int)*g.7 as int*g.8 as int*g.9 as int},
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
pub proof fn operands_bounds(g:Geo,q:int,r:int)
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
 axis_bounds(t0,k0,g.4 as int,g.10 as int,g.13 as int,g.16 as int,g.25);
 axis_bounds(t1,k1,g.5 as int,g.11 as int,g.14 as int,g.17 as int,g.25);
 axis_bounds(t2,k2,g.6 as int,g.12 as int,g.15 as int,g.18 as int,g.25);
 let a0=axis_input(t0,k0,g.4 as int,g.10 as int,g.13 as int,g.16 as int,g.25);
 let a1=axis_input(t1,k1,g.5 as int,g.11 as int,g.14 as int,g.17 as int,g.25);
 let a2=axis_input(t2,k2,g.6 as int,g.12 as int,g.15 as int,g.18 as int,g.25);
 if a0 is Some && a1 is Some && a2 is Some {
  bounds5(g.0 as int,g.1 as int,g.4 as int,g.5 as int,g.6 as int,b,c,a0->Some_0,a1->Some_0,a2->Some_0);
  if g.25 {bounds5(g.1 as int,ocg,g.7 as int,g.8 as int,g.9 as int,c,oc%ocg,k0,k1,k2);}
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
 ensures match v {Some(a)=>axis_input(t as int,k as int,i as int,s as int,p as int,d as int,tr)==Some(a as int),None=>axis_input(t as int,k as int,i as int,s as int,p as int,d as int,tr) is None},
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
 ensures match v {Some(n)=>n==a*b*c*d*e,None=>a*b*c*d*e>0xffff_ffff_ffff_ffff},
{
 assert(a*b<=a*b*c<=a*b*c*d<=a*b*c*d*e) by (nonlinear_arith)
  requires a>=0,b>0,c>0,d>0,e>0;
 let first=match a.checked_mul(b) {Some(v)=>v,None=>return None};
 let second=match first.checked_mul(c) {Some(v)=>v,None=>return None};
 let third=match second.checked_mul(d) {Some(v)=>v,None=>return None};
 third.checked_mul(e)
}
pub fn axis_shape_exec(i:u64,k:u64,s:u64,p:u64,d:u64,op:u64,o:u64,tr:bool)->(ok:bool)
 requires i<=0x10_0000,k<=0x10_0000,s<=0x10_0000,p<=0x10_0000,d<=0x10_0000,op<=0x10_0000,o<=0x10_0000,
 ensures ok==axis_shape(i as nat,k as nat,s as nat,p as nat,d as nat,op as nat,o as nat,tr),
{
 if i==0 || k==0 || s==0 || d==0 || o==0 {return false;}
 assert(d*(k-1)<=0x100_0000_0000) by (nonlinear_arith) requires d<=0x10_0000,1<=k<=0x10_0000;
 let extent=d*(k-1);
 if tr {
  assert((i-1)*s<=0x100_0000_0000) by (nonlinear_arith) requires 1<=i<=0x10_0000,s<=0x10_0000;
  let v=(i-1)*s+extent+op+1;
  (op<s || op<d) && v>=2*p && o==v-2*p
 } else {
  let v=i+2*p;
  if v<extent+1 {return false;}
  op==0 && o==(v-extent-1)/s+1
 }
}
pub fn check_domain(g:Geo)->(ok:bool)
 ensures ok==domain(g),
{
 if g.0>0x10_0000 || g.1>0x10_0000 || g.2>0x10_0000 || g.3>0x10_0000 || g.4>0x10_0000 || g.5>0x10_0000 || g.6>0x10_0000 || g.7>0x10_0000 || g.8>0x10_0000 || g.9>0x10_0000 || g.10>0x10_0000 || g.11>0x10_0000 || g.12>0x10_0000 || g.13>0x10_0000 || g.14>0x10_0000 || g.15>0x10_0000 || g.16>0x10_0000 || g.17>0x10_0000 || g.18>0x10_0000 || g.19>0x10_0000 || g.20>0x10_0000 || g.21>0x10_0000 || g.22>0x10_0000 || g.23>0x10_0000 || g.24>0x10_0000 {return false;}
 if g.1==0 || g.2==0 || g.3==0 || g.1%g.3!=0 || g.2%g.3!=0 {return false;}
 proof {geometry_algebra(g);}
 if !task_geometry_exec(g) || g.25!=false {return false;}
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
pub fn sizes(g:Geo)->(v:(u64,u64,u64,u64,u64))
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
pub fn pad_weight_exec(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool,bool),q:u64,r:u64)->(v:u64)
 requires domain(g),q<no(g),r<count(g),
 ensures v==pad_weight(g,q as int,r as int),v<nw(g),
{
 if g.3==0 || g.1==0 || g.2==0 || g.8==0 || g.9==0 || g.23==0 || g.24==0 {return 0;}
 let (_,_,_,_,ov)=sizes(g);
 if ov==0 {return 0;}
 proof {group_facts(g);geometry_algebra(g);lemma_split3(g.0 as int,g.2 as int,ov as int,q as int);}
 let icg=g.1/g.3;let ocg=g.2/g.3;
 if icg==0 || ocg==0 {return 0;}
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
 let j=flat5_exec(g.2,icg,g.7,g.8,g.9,oc,local,k0,k1,k2);
 j
}
pub fn operands_exec(g:Geo,q:u64,r:u64)->(result:Option<(u64,u64)>)
 requires domain(g),q<no(g),r<count(g),
 ensures match result {Some((a,b))=>operands(g,q as int,r as int)==Some((a as int,b as int)) && a<ni(g) && b<nw(g),None=>operands(g,q as int,r as int) is None},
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
 let a0=axis_exec(t0,k0,g.4,g.10,g.13,g.16,g.25);
 let a1=axis_exec(t1,k1,g.5,g.11,g.14,g.17,g.25);
 let a2=axis_exec(t2,k2,g.6,g.12,g.15,g.18,g.25);
 match (a0,a1,a2) {
  (Some(z0),Some(z1),Some(z2))=>{
   proof {
    axis_bounds(t0 as int,k0 as int,g.4 as int,g.10 as int,g.13 as int,g.16 as int,g.25);
    axis_bounds(t1 as int,k1 as int,g.5 as int,g.11 as int,g.14 as int,g.17 as int,g.25);
    axis_bounds(t2 as int,k2 as int,g.6 as int,g.12 as int,g.15 as int,g.18 as int,g.25);
   }
   let i=flat5_exec(g.0,g.1,g.4,g.5,g.6,b,c,z0,z1,z2);
   let j=if g.25 {flat5_exec(g.1,ocg,g.7,g.8,g.9,c,oc%ocg,k0,k1,k2)}
         else {flat5_exec(g.2,icg,g.7,g.8,g.9,oc,local,k0,k1,k2)};
   Some((i,j))
  },
  _=>None,
 }
}
pub fn product_exec(g:Geo,a:f32,b:f32)->(r:f32)
 requires domain(g),
 ensures feq(r,product(g,a,b)),
{
 let active=g.27 && !native_depthwise_exec(g);
 let aa=if active {f_round_tf32(a)} else {a};
 let bb=if active {f_round_tf32(b)} else {b};
 proof {lemma_feq_congruence(aa,operand_value(g,a),bb,operand_value(g,b));}
 f_mul(aa,bb)
}
pub fn gather(x:&Vec<f32>,w:&Vec<f32>,g:Geo,q:u64)->(ts:Vec<f32>)
 requires domain(g),x.len()==ni(g),w.len()==nw(g),q<no(g),
 ensures seq_feq(ts@,terms(x@,w@,g,q as int)),ts.len()<=count(g),
{
 let (_,_,_,cnt,_)=sizes(g);let mut r:u64=0;let mut ts:Vec<f32>=Vec::new();
 assert(seq_feq(ts@,terms_prefix(x@,w@,g,q as int,0)));
 while r<cnt
 invariant domain(g),x.len()==ni(g),w.len()==nw(g),q<no(g),cnt==count(g),r<=cnt,ts.len()<=r,
  seq_feq(ts@,terms_prefix(x@,w@,g,q as int,r as nat)),
 decreases cnt-r,
 {
  let ghost old=ts@;let ghost before=terms_prefix(x@,w@,g,q as int,r as nat);
  match operands_exec(g,q,r) {
   Some((i,j))=>{
    let v=product_exec(g,x[i as usize],w[j as usize]);ts.push(v);
    assert(terms_prefix(x@,w@,g,q as int,(r+1) as nat)==before.push(product(g,x@[i as int],w@[j as int])));
    assert forall|k:int| 0<=k<ts.len() implies #[trigger] feq(ts@[k],terms_prefix(x@,w@,g,q as int,(r+1) as nat)[k]) by {
     if k<old.len() {assert(feq(old[k],before[k]));} else {assert(k==old.len());}
    }
   },
   None=>{
    let j=pad_weight_exec(g,q,r);let v=product_exec(g,0.0f32,w[j as usize]);ts.push(v);
    assert(terms_prefix(x@,w@,g,q as int,(r+1) as nat)==before.push(product(g,0.0f32,w@[j as int])));
    assert forall|k:int| 0<=k<ts.len() implies #[trigger] feq(ts@[k],terms_prefix(x@,w@,g,q as int,(r+1) as nat)[k]) by {
     if k<old.len() {assert(feq(old[k],before[k]));} else {assert(k==old.len());}
    }
   },
  }
  r=r+1;
 }
 ts
}
pub fn native_depthwise_exec(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool,bool))->(yes:bool)
 requires domain(g),
 ensures yes==native_depthwise(g),
{let (nx,nw,_,_,_)=sizes(g);g.1>1 && g.1==g.3 && nx<0x7fff_ffff && nw<0x7fff_ffff}
pub fn depthwise_cell(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool,bool),q:u64)->(v:f32)
 requires domain(g),pre(x@,w@,bias@,g),q<no(g),
 ensures feq(v,depthwise_prefix(x@,w@,bias@,g,q as int,count(g))),
{
 let (_,_,_,cnt,output_volume)=sizes(g);let mut acc=0.0f32;
 let mut r:u64=0;
 while r<cnt
 invariant domain(g),pre(x@,w@,bias@,g),q<no(g),cnt==count(g),r<=cnt,
  feq(acc,depthwise_prefix(x@,w@,bias@,g,q as int,r as nat)),
 decreases cnt-r,
 {
  match operands_exec(g,q,r) {
   Some((i,j))=>{
    let a=w[j as usize];let b=x[i as usize];
    proof {lemma_fma_feq(a,w@[j as int],b,x@[i as int],acc,depthwise_prefix(x@,w@,bias@,g,q as int,r as nat));}
    acc=f_fma(a,b,acc);
   },
   None=>{},
  }
  r=r+1;
 }
 acc
}
pub fn compute_cell(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo,q:u64,ord:&OrderX)->(v:f32)
 requires domain(g),pre(x@,w@,bias@,g),q<no(g),ord.wf(),(forall|n:nat| valid(ord@,n)),
 ensures feq(v,value(x@,w@,bias@,g,q as int,ord@)),
{
 if native_depthwise_exec(g) {
  let sum=depthwise_cell(x,w,bias,g,q);
  proof {assert(ov(g)>0) by (nonlinear_arith) requires g.22>0,g.23>0,g.24>0;}
  if g.26 {
   let (_,_,_,_,volume)=sizes(g);if volume==0 || g.2==0 {return 0.0f32;}
   let j=(q/volume)%g.2;
   proof {vstd::arithmetic::div_mod::lemma_mod_bound((q/volume) as int,g.2 as int);}
   let b=bias[j as usize];
   proof {lemma_feq_congruence(sum,depthwise_prefix(x@,w@,bias@,g,q as int,count(g)),b,b);}
   return f_add(sum,b);
  } else {return sum;}
 }

 let ts=gather(x,w,g,q);let sum=reduce_order(ord,ts.as_slice());
 proof {lemma_reduce_feq(ord@,ts@,terms(x@,w@,g,q as int));
  assert(ov(g)>0) by (nonlinear_arith) requires g.22>0,g.23>0,g.24>0;}
 if g.26 {
  let (_,_,_,_,ov)=sizes(g);if ov==0 || g.2==0 {return 0.0f32;}
  let j=(q/ov)%g.2;
  proof {vstd::arithmetic::div_mod::lemma_mod_bound((q/ov) as int,g.2 as int);}
  let b=bias[j as usize];
  proof {lemma_feq_congruence(sum,reduce(ord@,terms(x@,w@,g,q as int)),b,b);}
  f_add(sum,b)
 } else {sum}
}
pub fn reference(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo,ord:&OrderX)->(y:Vec<f32>)
 requires domain(g),pre(x@,w@,bias@,g),ord.wf(),(forall|n:nat| valid(ord@,n)),
 ensures post(x@,w@,bias@,g,y@,ord@),
{
 let (_,_,total,_,_)=sizes(g);let mut q:u64=0;let mut y:Vec<f32>=Vec::new();
 while q<total
 invariant domain(g),pre(x@,w@,bias@,g),ord.wf(),(forall|n:nat| valid(ord@,n)),total==no(g),q<=total,y.len()==q,
  forall|i:int| 0<=i<q ==> #[trigger] cell_ok(x@,w@,bias@,g,y@,i,ord@),
 decreases total-q,
 {
  let v=compute_cell(x,w,bias,g,q,ord);let ghost old=y@;y.push(v);
  assert forall|i:int| 0<=i<q+1 implies #[trigger] cell_ok(x@,w@,bias@,g,y@,i,ord@) by {
   if i<q {assert(cell_ok(x@,w@,bias@,g,old,i,ord@));}
  }
  q=q+1;
 }
 y
}
pub fn uniform_precision_post_check(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo,y:&Vec<f32>,ord:&OrderX)->(ok:bool)
 requires domain(g),pre(x@,w@,bias@,g),ord.wf(),(forall|n:nat| valid(ord@,n)),
 ensures ok==uniform_precision_post(x@,w@,bias@,g,y@,ord@),
{
 let (_,_,total,_,_)=sizes(g);if y.len()!=total as usize {return false;}let mut q:u64=0;
 while q<total
 invariant domain(g),pre(x@,w@,bias@,g),ord.wf(),(forall|n:nat| valid(ord@,n)),total==no(g),q<=total,y.len()==total,
  forall|i:int| 0<=i<q ==> #[trigger] cell_ok(x@,w@,bias@,g,y@,i,ord@),
 decreases total-q,
 {
  let v=compute_cell(x,w,bias,g,q,ord);
  if !f_feq(y[q as usize],v) {
   assert(!cell_ok(x@,w@,bias@,g,y@,q as int,ord@));assert(!uniform_precision_post(x@,w@,bias@,g,y@,ord@));return false;
  }
  q=q+1;
 }
 true
}
pub fn ieee_geo_exec(g:Geo)->(r:Geo) ensures r==ieee_geo(g), {(g.0,g.1,g.2,g.3,g.4,g.5,g.6,g.7,g.8,g.9,g.10,g.11,g.12,g.13,g.14,g.15,g.16,g.17,g.18,g.19,g.20,g.21,g.22,g.23,g.24,g.25,g.26,false)}

pub fn task_linear(ord:&OrderX)->(yes:bool)
 ensures yes==(ord@==Order::Linear),
{match ord {OrderX::Linear=>true,_=>false}}
pub fn round_operand_exec(g:Geo,a:f32)->(r:f32)
 requires domain(g),
 ensures feq(r,operand_value(g,a)),
{if g.27 && !native_depthwise_exec(g) {f_round_tf32(a)} else {a}}
pub fn fma_cell(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo,q:u64)->(v:f32)
 requires domain(g),pre(x@,w@,bias@,g),q<no(g),!native_depthwise(g),
 ensures feq(v,fma_value(x@,w@,bias@,g,q as int)),
{
 let (_,_,_,cnt,_)=sizes(g);let mut acc=0.0f32;let mut r:u64=0;
 while r<cnt
 invariant domain(g),pre(x@,w@,bias@,g),q<no(g),!native_depthwise(g),cnt==count(g),r<=cnt,
  feq(acc,fma_prefix(x@,w@,g,q as int,r as nat)),
 decreases cnt-r,
 {
  match operands_exec(g,q,r) {
   Some((i,j))=>{
    let a=round_operand_exec(g,x[i as usize]);let b=round_operand_exec(g,w[j as usize]);
    proof {lemma_fma_feq(a,operand_value(g,x@[i as int]),b,operand_value(g,w@[j as int]),acc,fma_prefix(x@,w@,g,q as int,r as nat));}
    acc=f_fma(a,b,acc);
   },
   None=>{
    let j=pad_weight_exec(g,q,r);
    let a=round_operand_exec(g,0.0f32);let b=round_operand_exec(g,w[j as usize]);
    proof {lemma_fma_feq(a,operand_value(g,0.0f32),b,operand_value(g,w@[j as int]),acc,fma_prefix(x@,w@,g,q as int,r as nat));}
    acc=f_fma(a,b,acc);
   },
  }
  r=r+1;
 }
 if g.26 {
  let (_,_,_,_,ov)=sizes(g);if ov==0 || g.2==0 {return 0.0f32;}
  let j=(q/ov)%g.2;
  proof {vstd::arithmetic::div_mod::lemma_mod_bound((q/ov) as int,g.2 as int);}
  let b=bias[j as usize];
  proof {lemma_feq_congruence(acc,fma_prefix(x@,w@,g,q as int,count(g)),b,b);}
  f_add(acc,b)
 } else {acc}
}
pub fn ftz_cell(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo,q:u64)->(v:f32)
 requires domain(g),pre(x@,w@,bias@,g),q<no(g),!native_depthwise(g),
 ensures feq(v,ftz_value(x@,w@,bias@,g,q as int)),
{
 let (_,_,_,cnt,_)=sizes(g);let mut acc=0.0f32;let mut r:u64=0;
 while r<cnt
 invariant domain(g),pre(x@,w@,bias@,g),q<no(g),!native_depthwise(g),cnt==count(g),r<=cnt,
  feq(acc,ftz_prefix(x@,w@,g,q as int,r as nat)),
 decreases cnt-r,
 {
  match operands_exec(g,q,r) {
   Some((i,j))=>{
    let term=product_exec(g,x[i as usize],w[j as usize]);
    proof {lemma_ftz_congruence(acc,ftz_prefix(x@,w@,g,q as int,r as nat),term,product(g,x@[i as int],w@[j as int]));}
    acc=f_ftz_add(acc,term);
   },
   None=>{
    let j=pad_weight_exec(g,q,r);
    let term=product_exec(g,0.0f32,w[j as usize]);
    proof {lemma_ftz_congruence(acc,ftz_prefix(x@,w@,g,q as int,r as nat),term,product(g,0.0f32,w@[j as int]));}
    acc=f_ftz_add(acc,term);
   },
  }
  r=r+1;
 }
 if g.26 {
  let (_,_,_,_,ov)=sizes(g);if ov==0 || g.2==0 {return 0.0f32;}
  let j=(q/ov)%g.2;
  proof {vstd::arithmetic::div_mod::lemma_mod_bound((q/ov) as int,g.2 as int);}
  let b=bias[j as usize];
  proof {lemma_ftz_congruence(acc,ftz_prefix(x@,w@,g,q as int,count(g)),b,b);}
  f_ftz_add(acc,b)
 } else {
  proof {lemma_ftz_congruence(acc,ftz_prefix(x@,w@,g,q as int,count(g)),0.0f32,0.0f32);}
  f_ftz_add(acc,0.0f32)
 }
}
pub fn single_cell(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo,q:u64)->(v:f32)
 requires domain(g),pre(x@,w@,bias@,g),q<no(g),count(g)==1,!native_depthwise(g),
 ensures feq(v,single_value(x@,w@,bias@,g,q as int)),
{
 let ts=gather(x,w,g,q);let v=if ts.len()==0 {0.0f32} else {ts[0]};
 if g.26 {
  let (_,_,_,_,ov)=sizes(g);if ov==0 || g.2==0 {return 0.0f32;}
  let j=(q/ov)%g.2;
  proof {vstd::arithmetic::div_mod::lemma_mod_bound((q/ov) as int,g.2 as int);}
  let b=bias[j as usize];
  proof {lemma_feq_congruence(v,if terms(x@,w@,g,q as int).len()==0 {0.0f32} else {terms(x@,w@,g,q as int)[0]},b,b);}
  f_add(v,b)
 } else {v}
}

pub fn fma_reference(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo)->(y:Vec<f32>)
 requires domain(g),pre(x@,w@,bias@,g),!native_depthwise(g),
 ensures fma_post(x@,w@,bias@,g,y@),
{
 let (_,_,total,_,_)=sizes(g);let mut y:Vec<f32>=Vec::new();let mut q:u64=0;
 while q<total
 invariant domain(g),pre(x@,w@,bias@,g),!native_depthwise(g),total==no(g),q<=total,y.len()==q,
  forall|i:int| 0<=i<q ==> #[trigger] feq(y@[i],fma_value(x@,w@,bias@,g,i)),
 decreases total-q,
 {let v=fma_cell(x,w,bias,g,q);y.push(v);q=q+1;}
 y
}
pub fn fma_post_check(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo,y:&Vec<f32>)->(ok:bool)
 requires domain(g),pre(x@,w@,bias@,g),
 ensures ok==fma_post(x@,w@,bias@,g,y@),
{
 let (_,_,total,cnt,_)=sizes(g);
 if native_depthwise_exec(g) || y.len()!=total as usize {return false;}
 let mut q:u64=0;
 while q<total
 invariant domain(g),pre(x@,w@,bias@,g),!native_depthwise(g),total==no(g),q<=total,y.len()==total,
  forall|i:int| 0<=i<q ==> #[trigger] feq(y@[i],fma_value(x@,w@,bias@,g,i)),
 decreases total-q,
 {
  let v=fma_cell(x,w,bias,g,q);
  if !f_feq(y[q as usize],v) {
   assert(!feq(y@[q as int],fma_value(x@,w@,bias@,g,q as int)));
   assert(!fma_post(x@,w@,bias@,g,y@));return false;
  }
  q=q+1;
 }
 true
}

pub fn ftz_reference(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo)->(y:Vec<f32>)
 requires domain(g),pre(x@,w@,bias@,g),!native_depthwise(g),
 ensures ftz_post(x@,w@,bias@,g,y@),
{
 let (_,_,total,_,_)=sizes(g);let mut y:Vec<f32>=Vec::new();let mut q:u64=0;
 while q<total
 invariant domain(g),pre(x@,w@,bias@,g),!native_depthwise(g),total==no(g),q<=total,y.len()==q,
  forall|i:int| 0<=i<q ==> #[trigger] feq(y@[i],ftz_value(x@,w@,bias@,g,i)),
 decreases total-q,
 {let v=ftz_cell(x,w,bias,g,q);y.push(v);q=q+1;}
 y
}
pub fn ftz_post_check(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo,y:&Vec<f32>)->(ok:bool)
 requires domain(g),pre(x@,w@,bias@,g),
 ensures ok==ftz_post(x@,w@,bias@,g,y@),
{
 let (_,_,total,cnt,_)=sizes(g);
 if native_depthwise_exec(g) || y.len()!=total as usize {return false;}
 let mut q:u64=0;
 while q<total
 invariant domain(g),pre(x@,w@,bias@,g),!native_depthwise(g),total==no(g),q<=total,y.len()==total,
  forall|i:int| 0<=i<q ==> #[trigger] feq(y@[i],ftz_value(x@,w@,bias@,g,i)),
 decreases total-q,
 {
  let v=ftz_cell(x,w,bias,g,q);
  if !f_feq(y[q as usize],v) {
   assert(!feq(y@[q as int],ftz_value(x@,w@,bias@,g,q as int)));
   assert(!ftz_post(x@,w@,bias@,g,y@));return false;
  }
  q=q+1;
 }
 true
}

pub fn single_reference(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo)->(y:Vec<f32>)
 requires domain(g),pre(x@,w@,bias@,g),!native_depthwise(g),count(g)==1,
 ensures single_post(x@,w@,bias@,g,y@),
{
 let (_,_,total,_,_)=sizes(g);let mut y:Vec<f32>=Vec::new();let mut q:u64=0;
 while q<total
 invariant domain(g),pre(x@,w@,bias@,g),!native_depthwise(g),count(g)==1,total==no(g),q<=total,y.len()==q,
  forall|i:int| 0<=i<q ==> #[trigger] feq(y@[i],single_value(x@,w@,bias@,g,i)),
 decreases total-q,
 {let v=single_cell(x,w,bias,g,q);y.push(v);q=q+1;}
 y
}
pub fn single_post_check(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo,y:&Vec<f32>)->(ok:bool)
 requires domain(g),pre(x@,w@,bias@,g),
 ensures ok==single_post(x@,w@,bias@,g,y@),
{
 let (_,_,total,cnt,_)=sizes(g);
 if cnt!=1 || native_depthwise_exec(g) || y.len()!=total as usize {return false;}
 let mut q:u64=0;
 while q<total
 invariant domain(g),pre(x@,w@,bias@,g),!native_depthwise(g),count(g)==1,total==no(g),q<=total,y.len()==total,
  forall|i:int| 0<=i<q ==> #[trigger] feq(y@[i],single_value(x@,w@,bias@,g,i)),
 decreases total-q,
 {
  let v=single_cell(x,w,bias,g,q);
  if !f_feq(y[q as usize],v) {
   assert(!feq(y@[q as int],single_value(x@,w@,bias@,g,q as int)));
   assert(!single_post(x@,w@,bias@,g,y@));return false;
  }
  q=q+1;
 }
 true
}

pub fn task_post_check(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo,y:&Vec<f32>,ord:&OrderX)->(ok:bool)
 requires domain(g),pre(x@,w@,bias@,g),ord.wf(),(forall|n:nat| valid(ord@,n)),
 ensures ok==task_post(x@,w@,bias@,g,y@,ord@),
{
 if uniform_precision_post_check(x,w,bias,g,y,ord) {return true;}
 let linear=task_linear(ord);
 if linear && ftz_post_check(x,w,bias,g,y) {return true;}
 if linear && fma_post_check(x,w,bias,g,y) {return true;}
 if !g.27 {return false;}
 let gg=ieee_geo_exec(g);proof {assert(domain(gg));assert(pre(x@,w@,bias@,gg));}
 if uniform_precision_post_check(x,w,bias,gg,y,ord) {return true;}
 if !linear {return false;}
 if ftz_post_check(x,w,bias,gg,y) {return true;}
 if fma_post_check(x,w,bias,gg,y) {return true;}
 if single_post_check(x,w,bias,g,y) {return true;}
 single_post_check(x,w,bias,gg,y)
}

pub fn post_check(x:&Vec<f32>,w:&Vec<f32>,bias:&Vec<f32>,g:Geo,y:&Vec<f32>,ord:&OrderX)->(ok:bool)
 requires domain(g),pre(x@,w@,bias@,g),ord.wf(),(forall|n:nat| valid(ord@,n)),
 ensures ok==post(x@,w@,bias@,g,y@,ord@),
{uniform_precision_post_check(x,w,bias,g,y,ord)}


}
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {use super::*;
#[no_mangle]
pub unsafe extern "C" fn kbv_ref(x:*const f32,w:*const f32,bias:*const f32,y:*mut f32,n:u64,ic:u64,oc:u64,groups:u64,i0:u64,i1:u64,i2:u64,k0:u64,k1:u64,k2:u64,s0:u64,s1:u64,s2:u64,p0:u64,p1:u64,p2:u64,d0:u64,d1:u64,d2:u64,op0:u64,op1:u64,op2:u64,o0:u64,o1:u64,o2:u64,has_bias:bool,tf32:bool,code:*const u64)->i32 {
 let g=make_geo(n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,has_bias,tf32);if !check_domain(g) {return -2;}
 let (nx,nw,_,_,_)=sizes(g);let nbias=if has_bias {oc} else {0};
 let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};if !valid_for_all(&ord) {return -1;}
 let xx=core::slice::from_raw_parts(x,nx as usize).to_vec();let ww=core::slice::from_raw_parts(w,nw as usize).to_vec();let bb=core::slice::from_raw_parts(bias,nbias as usize).to_vec();
 let yy=reference(&xx,&ww,&bb,g,&ord);core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len());0
}
#[no_mangle]
pub unsafe extern "C" fn kbv_fma_ref(x:*const f32,w:*const f32,bias:*const f32,y:*mut f32,n:u64,ic:u64,oc:u64,groups:u64,i0:u64,i1:u64,i2:u64,k0:u64,k1:u64,k2:u64,s0:u64,s1:u64,s2:u64,p0:u64,p1:u64,p2:u64,d0:u64,d1:u64,d2:u64,op0:u64,op1:u64,op2:u64,o0:u64,o1:u64,o2:u64,has_bias:bool,tf32:bool,code:*const u64)->i32 {
 let g=make_geo(n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,has_bias,tf32);if !check_domain(g) {return -2;}
 let (nx,nw,_,_,_)=sizes(g);let (_,_,_,cnt,_)=sizes(g);if native_depthwise_exec(g) {return 1;}let nbias=if has_bias {oc} else {0};
 let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};if !valid_for_all(&ord) {return -1;}if !task_linear(&ord) {return 1;}
 let xx=core::slice::from_raw_parts(x,nx as usize).to_vec();let ww=core::slice::from_raw_parts(w,nw as usize).to_vec();let bb=core::slice::from_raw_parts(bias,nbias as usize).to_vec();
 let yy=fma_reference(&xx,&ww,&bb,g);core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len());0
}
#[no_mangle]
pub unsafe extern "C" fn kbv_ftz_ref(x:*const f32,w:*const f32,bias:*const f32,y:*mut f32,n:u64,ic:u64,oc:u64,groups:u64,i0:u64,i1:u64,i2:u64,k0:u64,k1:u64,k2:u64,s0:u64,s1:u64,s2:u64,p0:u64,p1:u64,p2:u64,d0:u64,d1:u64,d2:u64,op0:u64,op1:u64,op2:u64,o0:u64,o1:u64,o2:u64,has_bias:bool,tf32:bool,code:*const u64)->i32 {
 let g=make_geo(n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,has_bias,tf32);if !check_domain(g) {return -2;}
 let (nx,nw,_,_,_)=sizes(g);let (_,_,_,cnt,_)=sizes(g);if native_depthwise_exec(g) {return 1;}let nbias=if has_bias {oc} else {0};
 let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};if !valid_for_all(&ord) {return -1;}if !task_linear(&ord) {return 1;}
 let xx=core::slice::from_raw_parts(x,nx as usize).to_vec();let ww=core::slice::from_raw_parts(w,nw as usize).to_vec();let bb=core::slice::from_raw_parts(bias,nbias as usize).to_vec();
 let yy=ftz_reference(&xx,&ww,&bb,g);core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len());0
}

#[no_mangle]
pub unsafe extern "C" fn kbv_single_ref(x:*const f32,w:*const f32,bias:*const f32,y:*mut f32,n:u64,ic:u64,oc:u64,groups:u64,i0:u64,i1:u64,i2:u64,k0:u64,k1:u64,k2:u64,s0:u64,s1:u64,s2:u64,p0:u64,p1:u64,p2:u64,d0:u64,d1:u64,d2:u64,op0:u64,op1:u64,op2:u64,o0:u64,o1:u64,o2:u64,has_bias:bool,tf32:bool,code:*const u64)->i32 {
 let g=make_geo(n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,has_bias,tf32);if !check_domain(g) {return -2;}
 let (nx,nw,_,_,_)=sizes(g);let (_,_,_,cnt,_)=sizes(g);if cnt!=1 || native_depthwise_exec(g) {return 1;}let nbias=if has_bias {oc} else {0};
 let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};if !valid_for_all(&ord) {return -1;}if !task_linear(&ord) {return 1;}
 let xx=core::slice::from_raw_parts(x,nx as usize).to_vec();let ww=core::slice::from_raw_parts(w,nw as usize).to_vec();let bb=core::slice::from_raw_parts(bias,nbias as usize).to_vec();
 let yy=single_reference(&xx,&ww,&bb,g);core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len());0
}
#[no_mangle]
pub unsafe extern "C" fn kbv_post_check(x:*const f32,w:*const f32,bias:*const f32,y:*const f32,n:u64,ic:u64,oc:u64,groups:u64,i0:u64,i1:u64,i2:u64,k0:u64,k1:u64,k2:u64,s0:u64,s1:u64,s2:u64,p0:u64,p1:u64,p2:u64,d0:u64,d1:u64,d2:u64,op0:u64,op1:u64,op2:u64,o0:u64,o1:u64,o2:u64,has_bias:bool,tf32:bool,code:*const u64)->i32 {
 let g=make_geo(n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,has_bias,tf32);if !check_domain(g) {return -2;}
 let (nx,nw,ny,_,_)=sizes(g);let nbias=if has_bias {oc} else {0};
 let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};if !valid_for_all(&ord) {return -1;}
 let xx=core::slice::from_raw_parts(x,nx as usize).to_vec();let ww=core::slice::from_raw_parts(w,nw as usize).to_vec();let bb=core::slice::from_raw_parts(bias,nbias as usize).to_vec();let yy=core::slice::from_raw_parts(y,ny as usize).to_vec();
 post_check(&xx,&ww,&bb,g,&yy,&ord) as i32
}
#[no_mangle]
pub unsafe extern "C" fn kbv_task_post_check(x:*const f32,w:*const f32,bias:*const f32,y:*const f32,n:u64,ic:u64,oc:u64,groups:u64,i0:u64,i1:u64,i2:u64,k0:u64,k1:u64,k2:u64,s0:u64,s1:u64,s2:u64,p0:u64,p1:u64,p2:u64,d0:u64,d1:u64,d2:u64,op0:u64,op1:u64,op2:u64,o0:u64,o1:u64,o2:u64,has_bias:bool,tf32:bool,code:*const u64)->i32 {
 let g=make_geo(n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,has_bias,tf32);if !check_domain(g) {return -2;}
 let (nx,nw,ny,_,_)=sizes(g);let nbias=if has_bias {oc} else {0};
 let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else {return -1;};if !valid_for_all(&ord) {return -1;}
 let xx=core::slice::from_raw_parts(x,nx as usize).to_vec();let ww=core::slice::from_raw_parts(w,nw as usize).to_vec();let bb=core::slice::from_raw_parts(bias,nbias as usize).to_vec();let yy=core::slice::from_raw_parts(y,ny as usize).to_vec();
 task_post_check(&xx,&ww,&bb,g,&yy,&ord) as i32
}
}
