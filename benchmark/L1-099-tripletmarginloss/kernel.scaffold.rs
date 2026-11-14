#![cfg_attr(target_arch="nvptx64",no_std,feature(abi_ptx,stdarch_nvptx,asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;use kbv_idx::*;use kbv_orders::*;use spec_l1_099::*;use vstd::arithmetic::power2::*;use vstd::prelude::*;
verus! {
pub open spec fn in_domain(a:Seq<f32>,p:Seq<f32>,b:Seq<f32>,rows:nat,d:nat)->bool {pre(a,p,b,rows,d) && rows<=0x100_0000_0000 && d<=0x100_0000_0000 && rows*d<=0x100_0000_0000}
pub fn square_exec(x:f32,y:f32)->(r:f32) ensures feq(r,square_term(x,y)), { /* candidate body */ }
pub fn clamp_exec(x:f32,y:f32,margin:f32)->(r:f32) ensures feq(r,clamp_term(x,y,margin)), { /* candidate body */ }
pub proof fn lemma_clamp_feq(x:f32,x2:f32,y:f32,y2:f32,margin:f32)
 requires feq(x,x2),feq(y,y2),
 ensures feq(clamp_term(x,y,margin),clamp_term(x2,y2,margin)),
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
pub struct DistanceInput<'a> {pub a:&'a GlobalIn,pub b:&'a GlobalIn,pub rows:u64,pub d:u64,pub row:u64}
impl<'a> DistanceStreamInput for DistanceInput<'a> {
 open spec fn distance_values(&self)->Seq<f32> { /* candidate body */ }
 fn distance_read(&self,i:u64)->(v:f32) { /* candidate body */ }
}
pub struct TripletInput<'a> {pub a:&'a GlobalIn,pub p:&'a GlobalIn,pub b:&'a GlobalIn,pub rows:u64,pub d:u64,pub margin:f32}
pub fn distance_sum(src:&DistanceInput)->(v:f32)
 requires src.distance_values().len()==src.d,src.d<=0x100_0000_0000,
 ensures feq(v,reduce(inner_order(src.d as nat),src.distance_values())),
{ /* candidate body */ }
impl<'a> StreamInput for TripletInput<'a> {
 open spec fn values(&self)->Seq<f32> { /* candidate body */ }
 fn stream_read(&self,i:u64)->(v:f32) { /* candidate body */ }
}
pub open spec fn kout(a:Seq<f32>,p:Seq<f32>,b:Seq<f32>,rows:nat,d:nat,margin:f32)->spec_fn(int)->f32 { /* candidate body */ }
pub fn device_cell(a:&GlobalIn,p:&GlobalIn,b:&GlobalIn,rows:u64,d:u64,margin:f32)->(v:f32)
 requires in_domain(a.view(),p.view(),b.view(),rows as nat,d as nat),
 ensures feq(v,value(a.view(),p.view(),b.view(),rows as nat,d as nat,margin,inner_order(d as nat),stream_order())),
{ /* candidate body */ }
pub fn candidate_body(a:&GlobalIn,p:&GlobalIn,b:&GlobalIn,rows:u64,d:u64,margin:f32,bdim:u32,nb:u32,bid:u32,tid:u32,out:&GlobalOut,Tracked(l):Tracked<Launch>)->(res:(Tracked<Phase>,Tracked<Map<int,OutTok>>))
 requires 1<=bdim<=1024,1<=nb<=0x7fff_ffff,bid<nb,tid<bdim,
  in_domain(a.view(),p.view(),b.view(),rows as nat,d as nat),out.len_spec()==1,1<=nb as int*bdim as int,
  l.tid()==tid,l.bid()==bid,l.oid()==out.id(),l.bplan()==no_shared(bdim as nat),l.gplan()==thread_per_output(1,nb as nat,bdim as nat),
 ensures res.0@.p()+1==no_shared(bdim as nat).nphases,
  body_post(thread_per_output(1,nb as nat,bdim as nat),bid as int,tid as int,res.1@,kout(a.view(),p.view(),b.view(),rows as nat,d as nat,margin)),
{ /* candidate body */ }
pub proof fn launch_meets_spec(a:Seq<f32>,p:Seq<f32>,b:Seq<f32>,rows:nat,d:nat,margin:f32,y:Seq<f32>)
 requires pre(a,p,b,rows,d),launch_post(y,1,kout(a,p,b,rows,d,margin)),
 ensures post(a,p,b,rows,d,margin,y,inner_order(d),stream_order()),
{ /* candidate body */ }
}
#[cfg(target_arch = "nvptx64")]
mod entry {use super::*;use core::arch::nvptx::*;
#[no_mangle]
pub unsafe extern "ptx-kernel" fn triplet_kernel(a:*const f32,p:*const f32,b:*const f32,y:*mut f32,rows:u64,d:u64,margin:f32) {
 let bdim=_block_dim_x() as u32;let nb=_grid_dim_x() as u32;let Some(n)=rows.checked_mul(d) else {return;};
 if bdim<1 || bdim>1024 || nb<1 || nb>0x7fff_ffff || rows>0x100_0000_0000 || d>0x100_0000_0000 || n>0x100_0000_0000 {return;}
 let aa=GlobalIn::from_raw(a as u64,n);let pp=GlobalIn::from_raw(p as u64,n);let bb=GlobalIn::from_raw(b as u64,n);let yy=GlobalOut::from_raw(y as u64,1);
 let _=candidate_body(&aa,&pp,&bb,rows,d,margin,bdim,nb,_block_idx_x() as u32,_thread_idx_x() as u32,&yy,Tracked::assume_new());
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {unsafe {trap()}}
}
