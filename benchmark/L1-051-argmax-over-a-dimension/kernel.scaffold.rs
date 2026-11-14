#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx,stdarch_nvptx,asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
use spec_l1_051::*;
verus! {
pub open spec fn in_domain(x:Seq<f32>,d0:nat,d1:nat,d2:nat)->bool {pre(x,d0,d1,d2) && d0<=0x100_0000_0000 && d1<=0x100_0000_0000 && d2<=0x100_0000_0000 && d0*d1*d2<=0x100_0000_0000 && d0*d2<=0x100_0000_0000}

pub open spec fn declared_order()->Order { /* candidate body */ }
pub open spec fn kout(x:Seq<f32>,d0:nat,d1:nat,d2:nat)->spec_fn(int)->i64 { /* candidate body */ }
pub fn device_cell(x:&GlobalIn,d0:u64,d1:u64,d2:u64,q:u64)->(v:i64)
    requires in_domain(x.view(),d0 as nat,d1 as nat,d2 as nat),q<d0*d2,
    ensures v==value(x.view(),d0 as nat,d1 as nat,d2 as nat,q as int,declared_order()),
{ /* candidate body */ }

pub fn candidate_body(x:&GlobalIn,d0:u64,d1:u64,d2:u64,bdim:u32,nb:u32,bid:u32,tid:u32,out:&GlobalOutI64,Tracked(l):Tracked<Launch>)->(res:(Tracked<Phase>,Tracked<Map<int,OutTokI64>>))
    requires 1<=bdim<=1024,1<=nb<=0x7fff_ffff,bid<nb,tid<bdim,
      in_domain(x.view(),d0 as nat,d1 as nat,d2 as nat),d0*d2<=nb as int*bdim as int,out.len_spec()==d0*d2,
      l.tid()==tid,l.bid()==bid,l.oid()==out.id(),l.bplan()==no_shared(bdim as nat),
      l.gplan()==thread_per_output((d0*d2) as nat,nb as nat,bdim as nat),
    ensures res.0@.p()+1==no_shared(bdim as nat).nphases,
      body_post_i64(thread_per_output((d0*d2) as nat,nb as nat,bdim as nat),bid as int,tid as int,res.1@,kout(x.view(),d0 as nat,d1 as nat,d2 as nat)),
{ /* candidate body */ }
pub proof fn launch_meets_spec(x:Seq<f32>,d0:nat,d1:nat,d2:nat,y:Seq<i64>)
    requires pre(x,d0,d1,d2),launch_post_i64(y,d0*d2,kout(x,d0,d1,d2)),
    ensures post(x,d0,d1,d2,y,declared_order()),
{ /* candidate body */ }
}          
#[cfg(target_arch = "nvptx64")]
mod entry {
use super::*;use core::arch::nvptx::*;
#[no_mangle]
pub unsafe extern "ptx-kernel" fn candidate_kernel(x:*const f32,y:*mut i64,d0:u64,d1:u64,d2:u64) {
let bdim=_block_dim_x() as u32;let nb=_grid_dim_x() as u32;
let Some(n_x)=d0.checked_mul(d1).and_then(|v| v.checked_mul(d2)) else {return;};
let Some(n_ny)=d0.checked_mul(d2) else {return;};
if bdim<1 || bdim>1024 || nb<1 || nb>0x7fff_ffff || d0>0x100_0000_0000 || d1>0x100_0000_0000 || d2>0x100_0000_0000 || n_x>0x100_0000_0000 || n_ny>0x100_0000_0000 || n_ny>nb as u64*bdim as u64 {return;}
if d1==0 {return;}
let vv_x=GlobalIn::from_raw(x as u64,n_x);
let yy=GlobalOutI64::from_raw(y as u64,n_ny);
let _=candidate_body(&vv_x,d0,d1,d2,bdim,nb,_block_idx_x() as u32,_thread_idx_x() as u32,&yy,Tracked::assume_new());
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {unsafe {trap()}}
}
