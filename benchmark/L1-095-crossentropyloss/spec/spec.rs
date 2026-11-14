#![cfg_attr(target_arch = "nvptx64",no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
verus! {
pub open spec fn mx(acc: Option<f32>, v: f32) -> Option<f32> {
    match acc {
        None => Some(v),
        Some(a) => if is_nan(a) { Some(a) } else if is_nan(v) || ieee_lt(a, v) { Some(v) } else { Some(a) },
    }
}

pub open spec fn rmax(s: Seq<f32>) -> Option<f32>
    decreases s.len(),
{
    if s.len() == 0 {
        None
    } else {
        mx(rmax(s.drop_last()), s.last())
    }
}

pub open spec fn exps(s: Seq<f32>) -> Seq<f32> {
    Seq::new(s.len(), |i: int| fexp(fsub(s[i], rmax(s)->Some_0)))
}

pub open spec fn row(x: Seq<f32>, d: nat, r: int) -> Seq<f32> {
    Seq::new(d, |i: int| x[r * d + i])
}

pub open spec fn pre(x:Seq<f32>,t:Seq<i64>,rows:nat,d:nat)->bool {
 d>0 && x.len()==rows*d && t.len()==rows && forall|i:int| 0<=i<rows ==> #[trigger] t[i]==-100 || 0<=t[i]<d
}
pub open spec fn valid_count(t:Seq<i64>,n:nat)->nat decreases n, {if n==0 {0} else {valid_count(t,(n-1) as nat)+if t[n as int-1]==-100 {0nat} else {1nat}}}
pub open spec fn loss(x:Seq<f32>,t:Seq<i64>,d:nat,r:int,inner:Order)->f32 {
 if t[r]==-100 {0.0f32} else {let xs=row(x,d,r);let m=rmax(xs)->Some_0;fneg(fsub(fsub(xs[t[r] as int],m),flog(reduce(inner,exps(xs)))))}
}
pub open spec fn terms(x:Seq<f32>,t:Seq<i64>,rows:nat,d:nat,inner:Order)->Seq<f32> {Seq::new(rows,|r:int|loss(x,t,d,r,inner))}
pub open spec fn count_order()->Order {Order::TwoLevel {k:10}}
pub open spec fn count_terms(t:Seq<i64>,rows:nat)->Seq<f32> {Seq::new(rows,|i:int|if t[i]==-100 {0.0f32} else {1.0f32})}
pub open spec fn value(x:Seq<f32>,t:Seq<i64>,rows:nat,d:nat,inner:Order,outer:Order)->f32 {fdiv(reduce(outer,terms(x,t,rows,d,inner)),reduce(count_order(),count_terms(t,rows)))}
pub open spec fn post(x:Seq<f32>,t:Seq<i64>,rows:nat,d:nat,y:Seq<f32>,inner:Order,outer:Order)->bool {
 valid(inner,d) && valid(outer,rows) && y.len()==1 && feq(y[0],value(x,t,rows,d,inner,outer))
}
pub open spec fn inner_order(d:nat)->Order {if d<=256 {Order::Linear} else {Order::Blocked{t:256,inner:Flat::TwoLevel{k:8},outer:Flat::TwoLevel{k:8}}}}
}
