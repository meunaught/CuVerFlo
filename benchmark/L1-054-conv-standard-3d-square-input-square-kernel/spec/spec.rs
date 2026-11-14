// Candidate convolution semantics; kbv records all check results.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_orders::*;
use vstd::prelude::*;
verus! {
pub type Geo = (u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool,bool);
pub open spec fn iv(g:Geo)->nat {g.4 as nat*g.5 as nat*g.6 as nat}
pub open spec fn ov(g:Geo)->nat {g.22 as nat*g.23 as nat*g.24 as nat}
pub open spec fn kv(g:Geo)->nat {g.7 as nat*g.8 as nat*g.9 as nat}
pub open spec fn ni(g:Geo)->nat {g.0 as nat*g.1 as nat*iv(g)}
pub open spec fn no(g:Geo)->nat {g.0 as nat*g.2 as nat*ov(g)}
pub open spec fn nw(g:Geo)->nat {
 if g.25 {g.1 as nat*(g.2 as nat/g.3 as nat)*kv(g)}
 else {g.2 as nat*(g.1 as nat/g.3 as nat)*kv(g)}
}
pub open spec fn count(g:Geo)->nat {(g.1 as nat/g.3 as nat)*kv(g)}
pub open spec fn axis_shape(i:nat,k:nat,s:nat,p:nat,d:nat,op:nat,o:nat,tr:bool)->bool {
 i>0 && k>0 && s>0 && d>0 && o>0 &&
 if tr {(op<s || op<d) && o as int==(i as int-1)*s as int-2*p as int+d as int*(k as int-1)+op as int+1}
 else {op==0 && i as int+2*p as int-d as int*(k as int-1)-1>=0 && o as int==(i as int+2*p as int-d as int*(k as int-1)-1)/s as int+1}
}
// Literal constructor bindings.
pub open spec fn task_geometry(g:Geo)->bool {
 g.8==g.7 && g.9==g.7 && g.19==0 && g.20==0 && g.21==0
}
pub open spec fn geometry(g:Geo)->bool {
 task_geometry(g) &&
 g.1>0 && g.2>0 && g.3>0 && g.1%g.3==0 && g.2%g.3==0 &&
 g.25==false &&
 axis_shape(g.4 as nat,g.7 as nat,g.10 as nat,g.13 as nat,g.16 as nat,g.19 as nat,g.22 as nat,g.25) &&
 axis_shape(g.5 as nat,g.8 as nat,g.11 as nat,g.14 as nat,g.17 as nat,g.20 as nat,g.23 as nat,g.25) &&
 axis_shape(g.6 as nat,g.9 as nat,g.12 as nat,g.15 as nat,g.18 as nat,g.21 as nat,g.24 as nat,g.25)
}
pub open spec fn pre(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool,bool))->bool {
 geometry(g) && x.len()==ni(g) && w.len()==nw(g) && bias.len()==if g.26 {g.2 as nat} else {0}
}
pub open spec fn axis_input(t:int,k:int,i:int,s:int,p:int,d:int,tr:bool)->Option<int> {
 if tr {let u=t+p-k*d;if u>=0 && u%s==0 && u/s<i {Some(u/s)} else {None}}
 else {let u=t*s-p+k*d;if 0<=u<i {Some(u)} else {None}}
}
pub open spec fn och(g:Geo,q:int)->int {(q/ov(g) as int)%g.2 as int}
pub open spec fn operands(g:Geo,q:int,r:int)->Option<(int,int)> {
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
pub open spec fn pad_weight(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool,bool),q:int,r:int)->int {
 let icg=g.1 as int/g.3 as int;let oc=och(g,q);let kp=r/icg;let local=r%icg;
 let k0=(kp/g.9 as int)/g.8 as int;let k1=(kp/g.9 as int)%g.8 as int;let k2=kp%g.9 as int;
 (((oc*icg+local)*g.7 as int+k0)*g.8 as int+k1)*g.9 as int+k2
}
pub open spec fn operand_value(g:Geo,a:f32)->f32 {if g.27 && !native_depthwise(g) {fround_tf32(a)} else {a}}
pub open spec fn product(g:Geo,a:f32,b:f32)->f32 {fmul(operand_value(g,a),operand_value(g,b))}
pub open spec fn terms_prefix(x:Seq<f32>,w:Seq<f32>,g:Geo,q:int,r:nat)->Seq<f32>
 decreases r,
{
 if r==0 {Seq::empty()} else {
  let previous=terms_prefix(x,w,g,q,(r-1) as nat);
  match operands(g,q,r as int-1) {Some((i,j))=>previous.push(product(g,x[i],w[j])),None=>previous.push(product(g,0.0f32,w[pad_weight(g,q,r as int-1)]))}
 }
}
pub open spec fn terms(x:Seq<f32>,w:Seq<f32>,g:Geo,q:int)->Seq<f32> {terms_prefix(x,w,g,q,count(g))}
pub open spec fn native_depthwise(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool,bool))->bool {g.1>1 && g.1==g.3 && ni(g)<0x7fff_ffff && nw(g)<0x7fff_ffff}
pub open spec fn depthwise_prefix(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool,bool),q:int,r:nat)->f32
 decreases r,
{
 if r==0 {0.0f32} else {
  let before=depthwise_prefix(x,w,bias,g,q,(r-1) as nat);
  match operands(g,q,r as int-1) {Some((i,j))=>ffma(w[j],x[i],before),None=>before}
 }
}
pub open spec fn value(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:Geo,q:int,o:Order)->f32 {
 if native_depthwise(g) {let sum=depthwise_prefix(x,w,bias,g,q,count(g));if g.26 {fadd(sum,bias[och(g,q)])} else {sum}} else {
 let sum=reduce(o,terms(x,w,g,q));if g.26 {fadd(sum,bias[och(g,q)])} else {sum}
 }
}
pub open spec fn cell_ok(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:Geo,y:Seq<f32>,q:int,o:Order)->bool {
 valid(o,terms(x,w,g,q).len()) && feq(y[q],value(x,w,bias,g,q,o))
}
pub open spec fn uniform_precision_post(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool,bool),y:Seq<f32>,o:Order)->bool {
 y.len()==no(g) && forall|q:int| 0<=q<y.len() ==> #[trigger] cell_ok(x,w,bias,g,y,q,o)
}
pub open spec fn ieee_geo(g:Geo)->Geo {(g.0,g.1,g.2,g.3,g.4,g.5,g.6,g.7,g.8,g.9,g.10,g.11,g.12,g.13,g.14,g.15,g.16,g.17,g.18,g.19,g.20,g.21,g.22,g.23,g.24,g.25,g.26,false)}

pub open spec fn fma_prefix(x:Seq<f32>,w:Seq<f32>,g:Geo,q:int,r:nat)->f32
 decreases r,
{
 if r==0 {0.0f32} else {
  let before=fma_prefix(x,w,g,q,(r-1) as nat);
  match operands(g,q,r as int-1) {
   Some((i,j))=>ffma(operand_value(g,x[i]),operand_value(g,w[j]),before),
   None=>ffma(operand_value(g,0.0f32),operand_value(g,w[pad_weight(g,q,r as int-1)]),before),
  }
 }
}
pub open spec fn fma_value(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:Geo,q:int)->f32 {
 let v=fma_prefix(x,w,g,q,count(g));if g.26 {fadd(v,bias[och(g,q)])} else {v}
}
pub open spec fn fma_post(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:Geo,y:Seq<f32>)->bool {
 !native_depthwise(g) && y.len()==no(g)
 && forall|q:int| 0<=q<y.len() ==> #[trigger] feq(y[q],fma_value(x,w,bias,g,q))
}
pub open spec fn ftz_prefix(x:Seq<f32>,w:Seq<f32>,g:Geo,q:int,r:nat)->f32
 decreases r,
{
 if r==0 {0.0f32} else {
  let before=ftz_prefix(x,w,g,q,(r-1) as nat);
  match operands(g,q,r as int-1) {
   Some((i,j))=>fftz_add(before,product(g,x[i],w[j])),
   None=>fftz_add(before,product(g,0.0f32,w[pad_weight(g,q,r as int-1)])),
  }
 }
}
pub open spec fn ftz_value(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:Geo,q:int)->f32 {
 let v=ftz_prefix(x,w,g,q,count(g));fftz_add(v,if g.26 {bias[och(g,q)]} else {0.0f32})
}
pub open spec fn ftz_post(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:Geo,y:Seq<f32>)->bool {
 !native_depthwise(g) && y.len()==no(g)
 && forall|q:int| 0<=q<y.len() ==> #[trigger] feq(y[q],ftz_value(x,w,bias,g,q))
}
pub open spec fn single_value(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:Geo,q:int)->f32 {
 let ts=terms(x,w,g,q);let v=if ts.len()==0 {0.0f32} else {ts[0]};
 if g.26 {fadd(v,bias[och(g,q)])} else {v}
}
pub open spec fn single_post(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:Geo,y:Seq<f32>)->bool {
 count(g)==1 && !native_depthwise(g) && y.len()==no(g)
 && forall|q:int| 0<=q<y.len() ==> #[trigger] feq(y[q],single_value(x,w,bias,g,q))
}
pub open spec fn task_post(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:Geo,y:Seq<f32>,o:Order)->bool {
 uniform_precision_post(x,w,bias,g,y,o) || (g.27 && uniform_precision_post(x,w,bias,ieee_geo(g),y,o))
 || (o==Order::Linear && (fma_post(x,w,bias,g,y)
     || (g.27 && (fma_post(x,w,bias,ieee_geo(g),y)
               || single_post(x,w,bias,g,y) || single_post(x,w,bias,ieee_geo(g),y)))))
 || (o==Order::Linear && (ftz_post(x,w,bias,g,y) || (g.27 && ftz_post(x,w,bias,ieee_geo(g),y))))
}
pub open spec fn post(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool,bool),y:Seq<f32>,o:Order)->bool {
 uniform_precision_post(x,w,bias,g,y,o)
}
pub proof fn implementation_refines_task(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:Geo,y:Seq<f32>,o:Order)
 requires post(x,w,bias,g,y,o),
 ensures task_post(x,w,bias,g,y,o),
{}

pub proof fn full_precision_is_permitted(x:Seq<f32>,w:Seq<f32>,bias:Seq<f32>,g:Geo,y:Seq<f32>,o:Order)
 requires g.27,post(x,w,bias,ieee_geo(g),y,o),
 ensures task_post(x,w,bias,g,y,o),
{}

}
