#![allow(unused)]
use gpu_model::*;use kbv_idx::*;use kbv_orders::*;use vstd::prelude::*;
use spec_l1_095::*;
verus! {
global size_of usize == 8;
pub open spec fn in_domain(x:Seq<f32>,t:Seq<i64>,rows:nat,d:nat)->bool {pre(x,t,rows,d) && rows<=0x100_0000_0000 && d<=0x100_0000_0000 && rows*d<=0x100_0000_0000}
pub fn mx_exec(acc: Option<f32>, v: f32) -> (r: Option<f32>)
    ensures
        r == mx(acc, v),
{
    match acc {
        None => Some(v),
        Some(a) => if f_is_nan(a) { Some(a) } else if f_is_nan(v) || f_lt(a, v) { Some(v) } else { Some(a) },
    }
}

pub fn row_max(xs: &Vec<f32>) -> (m: f32)
    requires
        xs.len() >= 1,
    ensures
        rmax(xs@) == Some(m),
{
    let mut acc: Option<f32> = None;
    let mut i: usize = 0;
    assert(xs@.take(0) =~= Seq::<f32>::empty());
    while i < xs.len()
        invariant
            i <= xs.len(),
            acc == rmax(xs@.take(i as int)),
            i >= 1 ==> acc is Some,
        decreases xs.len() - i,
    {
        assert(xs@.take(i + 1).drop_last() =~= xs@.take(i as int));
        acc = mx_exec(acc, xs[i]);
        i = i + 1;
    }
    assert(xs@.take(xs.len() as int) =~= xs@);
    match acc {
        Some(m) => m,
        None => 0.0f32,  // unreachable: the row is not empty
    }
}

pub fn row_exps(xs: &Vec<f32>, m: f32) -> (es: Vec<f32>)
    requires
        xs.len() >= 1,
        rmax(xs@) == Some(m),
    ensures
        seq_feq(es@, exps(xs@)),
{
    let mut es: Vec<f32> = Vec::new();
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs.len(),
            rmax(xs@) == Some(m),
            es.len() == i,
            forall|q: int| 0 <= q < i ==> #[trigger] feq(es@[q], exps(xs@)[q]),
        decreases xs.len() - i,
    {
        let a = f_sub(xs[i], m);
        let e = f_exp(a);
        proof {
            lemma_feq_congruence(a, fsub(xs@[i as int], m), a, a);
        }
        es.push(e);
        i = i + 1;
    }
    es
}

pub fn row_loss(x:&Vec<f32>,t:&Vec<i64>,rows:usize,d:usize,r:usize,inner:&OrderX)->(v:f32)
 requires in_domain(x@,t@,rows as nat,d as nat),r<rows,inner.wf(),valid(inner@,d as nat),
 ensures feq(v,loss(x@,t@,d as nat,r as int,inner@)),
{
 if t[r]==-100 {return 0.0f32;}
 let mut xs=Vec::new();let mut i:usize=0;
 while i<d
 invariant in_domain(x@,t@,rows as nat,d as nat),r<rows,i<=d,xs.len()==i,
  forall|j:int| 0<=j<i ==> #[trigger] xs@[j]==x@[r*d+j],
 decreases d-i,
 {proof {lemma_idx2_bounds(rows as int,d as int,r as int,i as int);}xs.push(x[r*d+i]);i=i+1;}
 assert(xs@=~=row(x@,d as nat,r as int));let m=row_max(&xs);let es=row_exps(&xs,m);let sum=reduce_order(inner,&es);
 proof {lemma_reduce_feq(inner@,es@,exps(xs@));lemma_feq_congruence(sum,reduce(inner@,exps(xs@)),0.0f32,0.0f32);}
 let log=f_log(sum);let chosen=xs[t[r] as usize];let diff=f_sub(chosen,m);
 proof {lemma_feq_congruence(diff,fsub(chosen,m),log,flog(reduce(inner@,exps(xs@))));}
 let lp=f_sub(diff,log);proof {lemma_feq_congruence(lp,fsub(fsub(chosen,m),flog(reduce(inner@,exps(xs@)))),0.0f32,0.0f32);}
 f_neg(lp)
}
pub fn reference(x:&Vec<f32>,t:&Vec<i64>,rows:usize,d:usize,inner:&OrderX,outer:&OrderX)->(y:Vec<f32>)
 requires in_domain(x@,t@,rows as nat,d as nat),inner.wf(),outer.wf(),valid(inner@,d as nat),valid(outer@,rows as nat),
 ensures post(x@,t@,rows as nat,d as nat,y@,inner@,outer@),
{
 let mut ts=Vec::new();let mut ws:Vec<f32>=Vec::new();let mut r:usize=0;
 while r<rows
 invariant in_domain(x@,t@,rows as nat,d as nat),inner.wf(),outer.wf(),valid(inner@,d as nat),valid(outer@,rows as nat),r<=rows,ts.len()==r,ws.len()==r,forall|i:int| 0<=i<r ==> #[trigger] feq(ws@[i],count_terms(t@,rows as nat)[i]),
  forall|i:int| 0<=i<r ==> #[trigger] feq(ts@[i],terms(x@,t@,rows as nat,d as nat,inner@)[i]),
 decreases rows-r,
 {ts.push(row_loss(x,t,rows,d,r,inner));ws.push(if t[r]==-100 {0.0f32} else {1.0f32});r=r+1;}
 let sum=reduce_order(outer,&ts);let count_ord=OrderX::TwoLevel {k:10};let divisor=reduce_order(&count_ord,&ws);
 proof {lemma_reduce_feq(count_order(),ws@,count_terms(t@,rows as nat));lemma_reduce_feq(outer@,ts@,terms(x@,t@,rows as nat,d as nat,inner@));lemma_feq_congruence(sum,reduce(outer@,terms(x@,t@,rows as nat,d as nat,inner@)),divisor,reduce(count_order(),count_terms(t@,rows as nat)));}
 let result=f_div(sum,divisor);let mut y=Vec::new();y.push(result);y
}
pub fn post_check(x:&Vec<f32>,t:&Vec<i64>,rows:usize,d:usize,y:&Vec<f32>,inner:&OrderX,outer:&OrderX)->(r:bool)
 requires in_domain(x@,t@,rows as nat,d as nat),inner.wf(),outer.wf(),valid(inner@,d as nat),valid(outer@,rows as nat),
 ensures r==post(x@,t@,rows as nat,d as nat,y@,inner@,outer@),
{
 if y.len()!=1 {return false;}
 let expected=reference(x,t,rows,d,inner,outer);assert(feq(y@[0],expected@[0])==feq(y@[0],value(x@,t@,rows as nat,d as nat,inner@,outer@)));f_feq(y[0],expected[0])
}
}
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {use super::*;
#[no_mangle]
pub unsafe extern "C" fn kbv_ref(x:*const f32,t:*const i64,y:*mut f32,rows:u64,d:u64,ic:*const u64,oc:*const u64)->i32 {
let Some(n)=rows.checked_mul(d) else {return -2;};if d==0 || rows>0x100_0000_0000 || d>0x100_0000_0000 || n>0x100_0000_0000 {return -2;}
 let Some(inner)=order_from_code(core::slice::from_raw_parts(ic,6)) else {return -1;};let Some(outer)=order_from_code(core::slice::from_raw_parts(oc,6)) else {return -1;};if !valid_exec(&inner,d)||!valid_exec(&outer,rows){return -1;}
 let xx=core::slice::from_raw_parts(x,n as usize).to_vec();let tt=core::slice::from_raw_parts(t,rows as usize).to_vec();if tt.iter().any(|v| *v != -100 && (*v<0 || *v as u64>=d)){return -2;}
 let yy=reference(&xx,&tt,rows as usize,d as usize,&inner,&outer);*y=yy[0];0
}
#[no_mangle]
pub unsafe extern "C" fn kbv_post_check(x:*const f32,t:*const i64,y:*const f32,rows:u64,d:u64,ic:*const u64,oc:*const u64)->i32 {
let Some(n)=rows.checked_mul(d) else {return -2;};if d==0 || rows>0x100_0000_0000 || d>0x100_0000_0000 || n>0x100_0000_0000 {return -2;}
 let Some(inner)=order_from_code(core::slice::from_raw_parts(ic,6)) else {return -1;};let Some(outer)=order_from_code(core::slice::from_raw_parts(oc,6)) else {return -1;};if !valid_exec(&inner,d)||!valid_exec(&outer,rows){return -1;}
 let xx=core::slice::from_raw_parts(x,n as usize).to_vec();let tt=core::slice::from_raw_parts(t,rows as usize).to_vec();if tt.iter().any(|v| *v != -100 && (*v<0 || *v as u64>=d)){return -2;}
 let yy=core::slice::from_raw_parts(y,1).to_vec();post_check(&xx,&tt,rows as usize,d as usize,&yy,&inner,&outer) as i32
}
}
