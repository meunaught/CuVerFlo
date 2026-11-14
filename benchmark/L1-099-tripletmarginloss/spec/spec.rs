#![cfg_attr(target_arch="nvptx64",no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
verus! {
pub open spec fn square_term(x:f32,y:f32)->f32 {fmul(if ieee_lt(fadd(fsub(x,y),0.000001f32),0.0f32) {fneg(fadd(fsub(x,y),0.000001f32))} else {fadd(fsub(x,y),0.000001f32)},if ieee_lt(fadd(fsub(x,y),0.000001f32),0.0f32) {fneg(fadd(fsub(x,y),0.000001f32))} else {fadd(fsub(x,y),0.000001f32)})}
pub open spec fn clamp_term(x:f32,y:f32,margin:f32)->f32 {if ieee_lt(fsub(fadd(margin,x),y),0.0f32) {0.0f32} else {fsub(fadd(margin,x),y)}}
pub open spec fn inner_order(d:nat)->Order {if d<=256 {Order::Linear} else {Order::Blocked {t:256,inner:Flat::TwoLevel {k:8},outer:Flat::TwoLevel {k:8}}}}
pub open spec fn pre(a:Seq<f32>,p:Seq<f32>,b:Seq<f32>,rows:nat,d:nat)->bool {a.len()==rows*d && p.len()==a.len() && b.len()==a.len()}
pub open spec fn squares(a:Seq<f32>,b:Seq<f32>,d:nat,row:int)->Seq<f32> {Seq::new(d,|i:int| square_term(a[row*d as int+i],b[row*d as int+i]))}
pub open spec fn distance(a:Seq<f32>,b:Seq<f32>,d:nat,row:int,inner:Order)->f32 {fsqrt(reduce(inner,squares(a,b,d,row)))}
pub open spec fn terms(a:Seq<f32>,p:Seq<f32>,b:Seq<f32>,rows:nat,d:nat,margin:f32,inner:Order)->Seq<f32> {Seq::new(rows,|r:int|clamp_term(distance(a,p,d,r,inner),distance(a,b,d,r,inner),margin))}
pub open spec fn value(a:Seq<f32>,p:Seq<f32>,b:Seq<f32>,rows:nat,d:nat,margin:f32,inner:Order,outer:Order)->f32 {fmul(reduce(outer,terms(a,p,b,rows,d,margin,inner)),fdiv(1.0f32,u64_to_f32(rows as u64)))}
pub open spec fn post(a:Seq<f32>,p:Seq<f32>,b:Seq<f32>,rows:nat,d:nat,margin:f32,y:Seq<f32>,inner:Order,outer:Order)->bool {valid(inner,d) && valid(outer,rows) && y.len()==1 && feq(y[0],value(a,p,b,rows,d,margin,inner,outer))}
}
