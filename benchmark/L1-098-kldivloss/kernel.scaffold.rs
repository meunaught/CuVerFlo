#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx,stdarch_nvptx,asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
use vstd::arithmetic::power2::*;
use spec_l1_098::*;
verus! {
pub fn loss_term(x:f32,y:f32)->(r:f32) ensures feq(r,term(x,y)), { /* candidate body */ }

pub open spec fn in_domain(a:Seq<f32>,b:Seq<f32>,n:nat,rows:nat)->bool {pre(a,b,n,rows) && n<=0x100_0000_0000 && n<=0x100_0000_0000 && n<=0x100_0000_0000 && 1<=0x100_0000_0000}

pub open spec fn declared_order()->Order { /* candidate body */ }
pub open spec fn kout(a:Seq<f32>,b:Seq<f32>,n:nat,rows:nat)->spec_fn(int)->f32 { /* candidate body */ }
pub fn mse_term(a:&GlobalIn,b:&GlobalIn,n:u64,rows:u64,i:u64)->(v:f32)
    requires in_domain(a.view(),b.view(),n as nat,rows as nat),i<n,
    ensures feq(v,terms(a.view(),b.view())[i as int]),
{ /* candidate body */ }
proof fn mse_bnd_mono(n:nat,len:nat,i:nat)
    ensures bnd(n,len,i)<=bnd(n,len,i+1)<=n,
{ /* candidate body */ }
pub fn mse_sum_strided_range(a: &GlobalIn, b: &GlobalIn, n: u64, rows:u64, lo: u64, hi: u64, t: u64, p: u64) -> (r: f32)
    requires
        in_domain(a.view(),b.view(),n as nat,rows as nat),
        lo <= hi <= n,
        n <= 0x100_0000_0000,
        t < p,
        p <= 0x10_0000,
    ensures
        feq(r, partials(terms(a.view(),b.view()).subrange(lo as int, hi as int), p as nat)[t as int]),
{ /* candidate body */ }
pub fn mse_tree(mut lanes:[f32;256],Ghost(leaves):Ghost<Seq<f32>>)->(v:f32)
 requires leaves.len()==256,seq_feq(lanes@,leaves),
 ensures feq(v,tree(leaves,8)),
{ /* candidate body */ }
pub fn mse_chunk(a:&GlobalIn,b:&GlobalIn,n:u64,rows:u64,lo:u64,hi:u64)->(v:f32)
 requires in_domain(a.view(),b.view(),n as nat,rows as nat),lo<=hi<=n,
 ensures feq(v,flat_reduce(Flat::TwoLevel {k:8},terms(a.view(),b.view()).subrange(lo as int,hi as int))),
{ /* candidate body */ }
pub fn mse_seg_get(a: &GlobalIn, b: &GlobalIn, n: u64, rows:u64, empty:f32, len: u64, m: u64, inner: &FlatX, i: u64) -> (r: f32)
    requires
        in_domain(a.view(),b.view(),n as nat,rows as nat),
        feq(empty,flat_reduce(Flat::TwoLevel {k:8},Seq::<f32>::empty())),
        n <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(), inner@==(Flat::TwoLevel {k:8}),
        i < m,
        segs_valid(n as nat, len as nat, m as nat, inner@),
    ensures
        feq(r, seg_sums(terms(a.view(),b.view()), len as nat, m as nat, inner@)[i as int]),
{ /* candidate body */ }
pub fn mse_seg_strided(a: &GlobalIn, b: &GlobalIn, n: u64, rows:u64, empty:f32, len: u64, m: u64, inner: &FlatX, t: u64, p: u64) -> (r: f32)
    requires
        in_domain(a.view(),b.view(),n as nat,rows as nat),
        feq(empty,flat_reduce(Flat::TwoLevel {k:8},Seq::<f32>::empty())),
        n <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(), inner@==(Flat::TwoLevel {k:8}),
        segs_valid(n as nat, len as nat, m as nat, inner@),
        t < p,
        p <= 0x10_0000,
    ensures
        feq(r, partials(seg_sums(terms(a.view(),b.view()), len as nat, m as nat, inner@), p as nat)[t as int]),
{ /* candidate body */ }
pub fn device_cell(a:&GlobalIn,b:&GlobalIn,n:u64,rows:u64,q:u64)->(v:f32)
    requires in_domain(a.view(),b.view(),n as nat,rows as nat),q<1,
    ensures feq(v,value(a.view(),b.view(),n as nat,rows as nat,q as int,declared_order())),
{ /* candidate body */ }

pub fn candidate_body(a:&GlobalIn,b:&GlobalIn,n:u64,rows:u64,bdim:u32,nb:u32,bid:u32,tid:u32,out:&GlobalOut,Tracked(l):Tracked<Launch>)->(res:(Tracked<Phase>,Tracked<Map<int,OutTok>>))
    requires 1<=bdim<=1024,1<=nb<=0x7fff_ffff,bid<nb,tid<bdim,
      in_domain(a.view(),b.view(),n as nat,rows as nat),1<=nb as int*bdim as int,out.len_spec()==1,
      l.tid()==tid,l.bid()==bid,l.oid()==out.id(),l.bplan()==no_shared(bdim as nat),
      l.gplan()==thread_per_output((1) as nat,nb as nat,bdim as nat),
    ensures res.0@.p()+1==no_shared(bdim as nat).nphases,
      body_post(thread_per_output((1) as nat,nb as nat,bdim as nat),bid as int,tid as int,res.1@,kout(a.view(),b.view(),n as nat,rows as nat)),
{ /* candidate body */ }
pub proof fn launch_meets_spec(a:Seq<f32>,b:Seq<f32>,n:nat,rows:nat,y:Seq<f32>)
    requires pre(a,b,n,rows),launch_post(y,1,kout(a,b,n,rows)),
    ensures post(a,b,n,rows,y,declared_order()),
{ /* candidate body */ }
}          
#[cfg(target_arch = "nvptx64")]
mod entry {
use super::*;use core::arch::nvptx::*;
#[no_mangle]
pub unsafe extern "ptx-kernel" fn candidate_kernel(a:*const f32,b:*const f32,y:*mut f32,n:u64,rows:u64) {
let bdim=_block_dim_x() as u32;let nb=_grid_dim_x() as u32;
let n_a=n;
let n_b=n;
let n_ny=1u64;
if bdim<1 || bdim>1024 || nb<1 || nb>0x7fff_ffff || n>0x100_0000_0000 || n_a>0x100_0000_0000 || n_b>0x100_0000_0000 || n_ny>0x100_0000_0000 || n_ny>nb as u64*bdim as u64 {return;}
if (rows==0 && n!=0) || (rows>0 && n%rows!=0) {return;}
let vv_a=GlobalIn::from_raw(a as u64,n_a);
let vv_b=GlobalIn::from_raw(b as u64,n_b);
let yy=GlobalOut::from_raw(y as u64,n_ny);
let _=candidate_body(&vv_a,&vv_b,n,rows,bdim,nb,_block_idx_x() as u32,_thread_idx_x() as u32,&yy,Tracked::assume_new());
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {unsafe {trap()}}
}
