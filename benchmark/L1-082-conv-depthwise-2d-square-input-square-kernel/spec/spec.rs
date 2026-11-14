// Candidate convolution semantics; kbv records all check results.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_orders::*;
use vstd::prelude::*;
verus! {
pub open spec fn iv(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->nat {g.4 as nat*g.5 as nat*g.6 as nat}
pub open spec fn ov(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->nat {g.22 as nat*g.23 as nat*g.24 as nat}
pub open spec fn kv(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->nat {g.7 as nat*g.8 as nat*g.9 as nat}
pub open spec fn ni(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->nat {g.0 as nat*g.1 as nat*iv(g)}
pub open spec fn no(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->nat {g.0 as nat*g.2 as nat*ov(g)}
pub open spec fn nw(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->nat {
 if g.25 {g.1 as nat*(g.2 as nat/g.3 as nat)*kv(g)}
 else {g.2 as nat*(g.1 as nat/g.3 as nat)*kv(g)}
}
pub open spec fn count(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->nat {(g.1 as nat/g.3 as nat)*kv(g)}
pub open spec fn axis_shape(i:nat,k:nat,s:nat,p:nat,d:nat,op:nat,o:nat,tr:bool)->bool {
 i>0 && k>0 && s>0 && d>0 && o>0 &&
 if tr {(op<s || op<d) && o as int==(i as int-1)*s as int-2*p as int+d as int*(k as int-1)+op as int+1}
 else {op==0 && i as int+2*p as int-d as int*(k as int-1)-1>=0 && o as int==(i as int+2*p as int-d as int*(k as int-1)-1)/s as int+1}
}
// Literal constructor bindings.
pub open spec fn task_geometry(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->bool {
 g.2==g.1 && g.3==g.1 && g.8==g.9 && g.11==g.12 && g.14==g.15 && g.17==1 && g.18==1 && g.7==1 && g.10==1 && g.13==0 && g.16==1 && g.20==0 && g.21==0 && g.19==0 && g.4==1 && g.22==1
}
pub open spec fn geometry(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->bool {
 task_geometry(g) &&
 g.1>0 && g.2>0 && g.3>0 && g.1%g.3==0 && g.2%g.3==0 &&
 g.25==false &&
 axis_shape(g.4 as nat,g.7 as nat,g.10 as nat,g.13 as nat,g.16 as nat,g.19 as nat,g.22 as nat,g.25) &&
 axis_shape(g.5 as nat,g.8 as nat,g.11 as nat,g.14 as nat,g.17 as nat,g.20 as nat,g.23 as nat,g.25) &&
 axis_shape(g.6 as nat,g.9 as nat,g.12 as nat,g.15 as nat,g.18 as nat,g.21 as nat,g.24 as nat,g.25)
}
pub open spec fn pre(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->bool {
 geometry(g) && x.len()==ni(g) && w.len()==nw(g) && bias.len()==if g.26 {g.2 as nat} else {0}
}
pub open spec fn axis_input(t:int,k:int,i:int,s:int,p:int,d:int,tr:bool)->Option<int> {
 if tr {let u=t+p-k*d;if u>=0 && u%s==0 && u/s<i {Some(u/s)} else {None}}
 else {let u=t*s-p+k*d;if 0<=u<i {Some(u)} else {None}}
}
pub open spec fn och(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:int)->int {(q/ov(g) as int)%g.2 as int}
pub open spec fn operands(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:int,r:int)->Option<(int,int)> {
 let icg=g.1 as int/g.3 as int;let ocg=g.2 as int/g.3 as int;
 let oc=och(g,q);let batch=(q/ov(g) as int)/g.2 as int;
 let t=q%ov(g) as int;let kp=r/icg;let local=r%icg;
 let c=(oc/ocg)*icg+local;
 let t0=(t/g.24 as int)/g.23 as int;let t1=(t/g.24 as int)%g.23 as int;let t2=t%g.24 as int;
 let k0=(kp/g.9 as int)/g.8 as int;let k1=(kp/g.9 as int)%g.8 as int;let k2=kp%g.9 as int;
 let a0=axis_input(t0,k0,g.4 as int,g.10 as int,g.13 as int,g.16 as int,g.25);
 let a1=axis_input(t1,k1,g.5 as int,g.11 as int,g.14 as int,g.17 as int,g.25);
 let a2=axis_input(t2,k2,g.6 as int,g.12 as int,g.15 as int,g.18 as int,g.25);
 if a0 is Some && a1 is Some && a2 is Some {
  let xi=((((batch*g.1 as int+c)*g.4 as int+a0->Some_0)*g.5 as int+a1->Some_0)*g.6 as int+a2->Some_0);
  let head=if g.25 {c*ocg+oc%ocg} else {oc*icg+local};
  let wi=((head*g.7 as int+k0)*g.8 as int+k1)*g.9 as int+k2;
  Some((xi,wi))
 } else {None}
}
pub open spec fn pad_weight(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:int,r:int)->int {
 let icg=g.1 as int/g.3 as int;let oc=och(g,q);let kp=r/icg;let local=r%icg;
 let k0=(kp/g.9 as int)/g.8 as int;let k1=(kp/g.9 as int)%g.8 as int;let k2=kp%g.9 as int;
 (((oc*icg+local)*g.7 as int+k0)*g.8 as int+k1)*g.9 as int+k2
}
pub open spec fn terms_prefix(x:Seq<f32>,w:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:int,r:nat)->Seq<f32>
 decreases r,
{
 if r==0 {Seq::empty()} else {
  let previous=terms_prefix(x,w,g,q,(r-1) as nat);
  match operands(g,q,r as int-1) {Some((i,j))=>previous.push(fmul(x[i],w[j])),None=>previous.push(fmul(0.0f32,w[pad_weight(g,q,r as int-1)]))}
 }
}
pub open spec fn terms(x:Seq<f32>,w:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:int)->Seq<f32> {terms_prefix(x,w,g,q,count(g))}
pub open spec fn native_depthwise(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->bool {g.1>1 && ni(g)<0x7fff_ffff && nw(g)<0x7fff_ffff}
pub open spec fn depthwise_prefix(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:int,r:nat)->f32
 decreases r,
{
 if r==0 {if g.26 {bias[och(g,q)]} else {0.0f32}} else {
  let before=depthwise_prefix(x,w,bias,g,q,(r-1) as nat);
  match operands(g,q,r as int-1) {Some((i,j))=>ffma(w[j],x[i],before),None=>before}
 }
}
pub open spec fn value(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:int,o:Order)->f32 {
 if native_depthwise(g) {depthwise_prefix(x,w,bias,g,q,count(g))} else {
 let sum=reduce(o,terms(x,w,g,q));if g.26 {fadd(sum,bias[och(g,q)])} else {sum}
 }
}
pub open spec fn cell_ok(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),y:Seq<f32>,q:int,o:Order)->bool {
 valid(o,terms(x,w,g,q).len()) && feq(y[q],value(x,w,bias,g,q,o))
}
pub open spec fn post(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),y:Seq<f32>,o:Order)->bool {
 y.len()==no(g) && forall|q:int| 0<=q<y.len() ==> #[trigger] cell_ok(x,w,bias,g,y,q,o)
}
}
