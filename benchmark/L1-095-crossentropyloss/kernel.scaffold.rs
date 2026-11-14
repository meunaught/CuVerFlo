#![cfg_attr(target_arch = "nvptx64",no_std,feature(abi_ptx,stdarch_nvptx,asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;use kbv_idx::*;use kbv_orders::*;use spec_l1_095::*;use vstd::arithmetic::power2::*;use vstd::prelude::*;
verus! {
pub fn mx_exec(acc: Option<f32>, v: f32) -> (r: Option<f32>)
    ensures
        r == mx(acc, v),
{ /* candidate body */ }

pub trait StreamInput {
 spec fn values(&self)->Seq<f32>;
 fn stream_read(&self,i:u64)->(v:f32)
  requires i<self.values().len(),
  ensures feq(v,self.values()[i as int]);
}
pub open spec fn stream_order()->Order { /* candidate body */ }
proof fn mse_bnd_mono(n:nat,len:nat,i:nat)
    ensures bnd(n,len,i)<=bnd(n,len,i+1)<=n,
{ /* candidate body */ }
pub fn mse_sum_strided_range<S:StreamInput>(src: &S, n: u64, lo: u64, hi: u64, t: u64, p: u64) -> (r: f32)
    requires
        src.values().len()==n && n<=0x100_0000_0000,
        lo <= hi <= n,
        n <= 0x100_0000_0000,
        t < p,
        p <= 0x10_0000,
    ensures
        feq(r, partials(src.values().subrange(lo as int, hi as int), p as nat)[t as int]),
{ /* candidate body */ }
pub fn mse_tree(mut lanes:[f32;256],Ghost(leaves):Ghost<Seq<f32>>)->(v:f32)
 requires leaves.len()==256,seq_feq(lanes@,leaves),
 ensures feq(v,tree(leaves,8)),
{ /* candidate body */ }
pub fn mse_chunk<S:StreamInput>(src:&S,n:u64,lo:u64,hi:u64)->(v:f32)
 requires src.values().len()==n && n<=0x100_0000_0000,lo<=hi<=n,
 ensures feq(v,flat_reduce(Flat::TwoLevel {k:8},src.values().subrange(lo as int,hi as int))),
{ /* candidate body */ }
pub fn mse_seg_get<S:StreamInput>(src: &S, n: u64, empty:f32, len: u64, m: u64, inner: &FlatX, i: u64) -> (r: f32)
    requires
        src.values().len()==n && n<=0x100_0000_0000,
        feq(empty,flat_reduce(Flat::TwoLevel {k:8},Seq::<f32>::empty())),
        n <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(), inner@==(Flat::TwoLevel {k:8}),
        i < m,
        segs_valid(n as nat, len as nat, m as nat, inner@),
    ensures
        feq(r, seg_sums(src.values(), len as nat, m as nat, inner@)[i as int]),
{ /* candidate body */ }
pub fn mse_seg_strided<S:StreamInput>(src: &S, n: u64, empty:f32, len: u64, m: u64, inner: &FlatX, t: u64, p: u64) -> (r: f32)
    requires
        src.values().len()==n && n<=0x100_0000_0000,
        feq(empty,flat_reduce(Flat::TwoLevel {k:8},Seq::<f32>::empty())),
        n <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(), inner@==(Flat::TwoLevel {k:8}),
        segs_valid(n as nat, len as nat, m as nat, inner@),
        t < p,
        p <= 0x10_0000,
    ensures
        feq(r, partials(seg_sums(src.values(), len as nat, m as nat, inner@), p as nat)[t as int]),
{ /* candidate body */ }
pub fn stream_reduce<S:StreamInput>(src:&S,n:u64)->(v:f32)
    requires src.values().len()==n && n<=0x100_0000_0000,
    ensures feq(v,reduce(stream_order(),src.values())),
{ /* candidate body */ }
pub trait DistanceStreamInput {
 spec fn distance_values(&self)->Seq<f32>;
 fn distance_read(&self,i:u64)->(v:f32)
  requires i<self.distance_values().len(),
  ensures feq(v,self.distance_values()[i as int]);
}
pub open spec fn distance_stream_order()->Order { /* candidate body */ }
proof fn distance_mse_bnd_mono(n:nat,len:nat,i:nat)
    ensures bnd(n,len,i)<=bnd(n,len,i+1)<=n,
{ /* candidate body */ }
pub fn distance_mse_sum_strided_range<S:DistanceStreamInput>(src: &S, n: u64, lo: u64, hi: u64, t: u64, p: u64) -> (r: f32)
    requires
        src.distance_values().len()==n && n<=0x100_0000_0000,
        lo <= hi <= n,
        n <= 0x100_0000_0000,
        t < p,
        p <= 0x10_0000,
    ensures
        feq(r, partials(src.distance_values().subrange(lo as int, hi as int), p as nat)[t as int]),
{ /* candidate body */ }
pub fn distance_mse_tree(mut lanes:[f32;256],Ghost(leaves):Ghost<Seq<f32>>)->(v:f32)
 requires leaves.len()==256,seq_feq(lanes@,leaves),
 ensures feq(v,tree(leaves,8)),
{ /* candidate body */ }
pub fn distance_mse_chunk<S:DistanceStreamInput>(src:&S,n:u64,lo:u64,hi:u64)->(v:f32)
 requires src.distance_values().len()==n && n<=0x100_0000_0000,lo<=hi<=n,
 ensures feq(v,flat_reduce(Flat::TwoLevel {k:8},src.distance_values().subrange(lo as int,hi as int))),
{ /* candidate body */ }
pub fn distance_mse_seg_get<S:DistanceStreamInput>(src: &S, n: u64, empty:f32, len: u64, m: u64, inner: &FlatX, i: u64) -> (r: f32)
    requires
        src.distance_values().len()==n && n<=0x100_0000_0000,
        feq(empty,flat_reduce(Flat::TwoLevel {k:8},Seq::<f32>::empty())),
        n <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(), inner@==(Flat::TwoLevel {k:8}),
        i < m,
        segs_valid(n as nat, len as nat, m as nat, inner@),
    ensures
        feq(r, seg_sums(src.distance_values(), len as nat, m as nat, inner@)[i as int]),
{ /* candidate body */ }
pub fn distance_mse_seg_strided<S:DistanceStreamInput>(src: &S, n: u64, empty:f32, len: u64, m: u64, inner: &FlatX, t: u64, p: u64) -> (r: f32)
    requires
        src.distance_values().len()==n && n<=0x100_0000_0000,
        feq(empty,flat_reduce(Flat::TwoLevel {k:8},Seq::<f32>::empty())),
        n <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(), inner@==(Flat::TwoLevel {k:8}),
        segs_valid(n as nat, len as nat, m as nat, inner@),
        t < p,
        p <= 0x10_0000,
    ensures
        feq(r, partials(seg_sums(src.distance_values(), len as nat, m as nat, inner@), p as nat)[t as int]),
{ /* candidate body */ }
pub fn distance_stream_reduce<S:DistanceStreamInput>(src:&S,n:u64)->(v:f32)
    requires src.distance_values().len()==n && n<=0x100_0000_0000,
    ensures feq(v,reduce(distance_stream_order(),src.distance_values())),
{ /* candidate body */ }
pub open spec fn label_words(t:Seq<f32>)->Seq<i64> {Seq::new(t.len()/2,|i:int|((bits(t[2*i]) as u64)|((bits(t[2*i+1]) as u64)<<32)) as i64)}
pub open spec fn encoded_domain(x:Seq<f32>,t:Seq<f32>,rows:nat,d:nat)->bool {rows<=0x100_0000_0000 && t.len()==2*rows && d<=0x100_0000_0000 && rows*d<=0x100_0000_0000 && pre(x,label_words(t),rows,d)}
pub fn read_label(t:&GlobalIn,rows:u64,r:u64)->(v:i64)
 requires rows<=0x100_0000_0000,t.view().len()==2*rows,r<rows,
 ensures v==label_words(t.view())[r as int],
{ /* candidate body */ }
pub struct ExpInput<'a> {pub x:&'a GlobalIn,pub rows:u64,pub d:u64,pub r:u64,pub m:f32}
impl<'a> DistanceStreamInput for ExpInput<'a> {
 open spec fn distance_values(&self)->Seq<f32> { /* candidate body */ }
 fn distance_read(&self,i:u64)->(v:f32) { /* candidate body */ }
}
pub fn exp_sum(src:&ExpInput)->(v:f32)
 requires src.distance_values().len()==src.d,src.d<=0x100_0000_0000,
 ensures feq(v,reduce(inner_order(src.d as nat),src.distance_values())),
{ /* candidate body */ }
pub fn row_loss_device(x:&GlobalIn,t:&GlobalIn,rows:u64,d:u64,r:u64)->(v:f32)
 requires encoded_domain(x.view(),t.view(),rows as nat,d as nat),r<rows,
 ensures feq(v,loss(x.view(),label_words(t.view()),d as nat,r as int,inner_order(d as nat))),
{ /* candidate body */ }
pub struct NllInput<'a> {pub x:&'a GlobalIn,pub t:&'a GlobalIn,pub rows:u64,pub d:u64,pub counts:bool}
impl<'a> StreamInput for NllInput<'a> {
 open spec fn values(&self)->Seq<f32> { /* candidate body */ }
 fn stream_read(&self,i:u64)->(v:f32) { /* candidate body */ }
}
pub fn count_tree(mut lanes:[f32;1024],Ghost(leaves):Ghost<Seq<f32>>)->(v:f32)
 requires leaves.len()==1024,seq_feq(lanes@,leaves),
 ensures feq(v,tree(leaves,10)),
{ /* candidate body */ }
pub fn count_reduce<S:StreamInput>(src:&S,n:u64)->(v:f32)
 requires src.values().len()==n,n<=0x100_0000_0000,
 ensures feq(v,reduce(count_order(),src.values())),
{ /* candidate body */ }
pub open spec fn kout(x:Seq<f32>,t:Seq<f32>,rows:nat,d:nat)->spec_fn(int)->f32 { /* candidate body */ }
pub fn device_cell(x:&GlobalIn,t:&GlobalIn,rows:u64,d:u64)->(v:f32)
 requires encoded_domain(x.view(),t.view(),rows as nat,d as nat),
 ensures feq(v,value(x.view(),label_words(t.view()),rows as nat,d as nat,inner_order(d as nat),stream_order())),
{ /* candidate body */ }
pub fn candidate_body(x:&GlobalIn,t:&GlobalIn,rows:u64,d:u64,bdim:u32,nb:u32,bid:u32,tid:u32,out:&GlobalOut,Tracked(l):Tracked<Launch>)->(res:(Tracked<Phase>,Tracked<Map<int,OutTok>>))
 requires 1<=bdim<=1024,1<=nb<=0x7fff_ffff,bid<nb,tid<bdim,encoded_domain(x.view(),t.view(),rows as nat,d as nat),out.len_spec()==1,1<=nb as int*bdim as int,
  l.tid()==tid,l.bid()==bid,l.oid()==out.id(),l.bplan()==no_shared(bdim as nat),l.gplan()==thread_per_output(1,nb as nat,bdim as nat),
 ensures res.0@.p()+1==no_shared(bdim as nat).nphases,body_post(thread_per_output(1,nb as nat,bdim as nat),bid as int,tid as int,res.1@,kout(x.view(),t.view(),rows as nat,d as nat)),
{ /* candidate body */ }
pub proof fn launch_meets_spec(x:Seq<f32>,t:Seq<f32>,rows:nat,d:nat,y:Seq<f32>)
 requires pre(x,label_words(t),rows,d),t.len()==2*rows,launch_post(y,1,kout(x,t,rows,d)),
 ensures post(x,label_words(t),rows,d,y,inner_order(d),stream_order()),
{ /* candidate body */ }
}
#[cfg(target_arch = "nvptx64")]
mod entry {use super::*;use core::arch::nvptx::*;
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cross_entropy_kernel(x:*const f32,t:*const i64,y:*mut f32,rows:u64,d:u64) {
 let bdim=_block_dim_x() as u32;let nb=_grid_dim_x() as u32;let Some(n)=rows.checked_mul(d) else {return;};let Some(nt)=rows.checked_mul(2) else {return;};
 if bdim<1 || bdim>1024 || nb<1 || nb>0x7fff_ffff || d==0 || rows>0x100_0000_0000 || d>0x100_0000_0000 || n>0x100_0000_0000 {return;}
 let xx=GlobalIn::from_raw(x as u64,n);let tt=GlobalIn::from_raw(t as u64,nt);let yy=GlobalOut::from_raw(y as u64,1);
 let _=candidate_body(&xx,&tt,rows,d,bdim,nb,_block_idx_x() as u32,_thread_idx_x() as u32,&yy,Tracked::assume_new());
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {unsafe {trap()}}
}
