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
pub open spec fn axis_out(i:nat,k:nat,s:nat,p:nat,d:nat,ceil:bool)->int {
 let num=i as int+2*p as int-d as int*(k as int-1)-1+if ceil {s as int-1} else {0int};
 let raw=num/s as int+1;
 if ceil && (raw-1)*s as int>=i+p {raw-1} else {raw}
}
pub open spec fn axis_shape(i:nat,k:nat,s:nat,p:nat,d:nat,op:nat,o:nat,ceil:bool)->bool {
 i>0 && k>0 && s>0 && d>0 && o>0 && 2*p<=k && op==0 &&
 i as int+2*p as int-d as int*(k as int-1)-1+if ceil {s as int-1} else {0int}>=0 && o as int==axis_out(i,k,s,p,d,ceil)
}
pub open spec fn task_geometry(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->bool {g.1==1 && g.2==1 && g.3==1}
pub open spec fn geometry(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->bool {
 task_geometry(g) &&
 axis_shape(g.4 as nat,g.7 as nat,g.10 as nat,g.13 as nat,g.16 as nat,g.19 as nat,g.22 as nat,g.25) &&
 axis_shape(g.5 as nat,g.8 as nat,g.11 as nat,g.14 as nat,g.17 as nat,g.20 as nat,g.23 as nat,g.25) &&
 axis_shape(g.6 as nat,g.9 as nat,g.12 as nat,g.15 as nat,g.18 as nat,g.21 as nat,g.24 as nat,g.25)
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
 let a0=axis_input(t0,k0,g.4 as int,g.10 as int,g.13 as int,g.16 as int,false);
 let a1=axis_input(t1,k1,g.5 as int,g.11 as int,g.14 as int,g.17 as int,false);
 let a2=axis_input(t2,k2,g.6 as int,g.12 as int,g.15 as int,g.18 as int,false);
 if a0 is Some && a1 is Some && a2 is Some {
  let xi=((((batch*g.1 as int+c)*g.4 as int+a0->Some_0)*g.5 as int+a1->Some_0)*g.6 as int+a2->Some_0);
  let head=if false {c*ocg+oc%ocg} else {oc*icg+local};
  let wi=((head*g.7 as int+k0)*g.8 as int+k1)*g.9 as int+k2;
  Some((xi,wi))
 } else {None}
}
pub open spec fn width(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->nat {if g.26 {4} else {1}}
pub open spec fn pre(x:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->bool {geometry(g) && x.len()==ni(g)}
pub open spec fn adjusted_start(t:int,s:int,p:int,d:int)->int {
 let raw=t*s-p;if raw>=0 {raw} else {raw+((-raw+d-1)/d)*d}
}
pub open spec fn initial_index(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:int)->i64 {
 let t=q%ov(g) as int;
 let z=adjusted_start((t/g.24 as int)/g.23 as int,g.10 as int,g.13 as int,g.16 as int) as u32;
 let h=adjusted_start((t/g.24 as int)%g.23 as int,g.11 as int,g.14 as int,g.17 as int) as u32;
 let w=adjusted_start(t%g.24 as int,g.12 as int,g.15 as int,g.18 as int) as u32;
 let row=(z as u64*g.5+h as u64) as u32;
 ((row as u64*g.6+w as u64) as u32 as i32) as i64
}
pub open spec fn pool_step(acc:Option<(f32,i64)>,v:f32,i:i64)->Option<(f32,i64)> {
 match acc {
  None=>if bits(v)==0xff80_0000u32 {None} else {Some((v,i))},
  Some((a,j))=>if ieee_lt(a,v) || is_nan(v) {Some((v,i))} else {Some((a,j))},
 }
}
pub open spec fn win(x:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:int,r:nat)->Option<(f32,i64)>
 decreases r,
{
 if r==0 {None} else {
  let previous=win(x,g,q,(r-1) as nat);
  match operands(g,q,r as int-1) {None=>previous,Some((i,j))=>pool_step(previous,x[i],((i%iv(g) as int) as i32) as i64)}
 }
}
pub open spec fn selected_bits(a:Option<(f32,i64)>)->u32 {match a {None=>0xff80_0000u32,Some((v,i))=>bits(v)}}
pub open spec fn selected_index(a:Option<(f32,i64)>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:int)->i64 {match a {None=>initial_index(g,q),Some((v,i))=>i}}
pub open spec fn packed_bits(x:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),j:int)->u32 {
 let q=j/width(g) as int;let slot=j%width(g) as int;let a=win(x,g,q,count(g));
 if slot==0 {selected_bits(a)} else if slot==1 {0u32} else if slot==2 {selected_index(a,g,q) as u32} else {(selected_index(a,g,q) as u64>>32) as u32}
}
pub open spec fn post(x:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),y:Seq<f32>)->bool {
 y.len()==no(g)*width(g) && forall|i:int| 0<=i<y.len() ==> #[trigger] bits(y[i])==packed_bits(x,g,i)
}
}
