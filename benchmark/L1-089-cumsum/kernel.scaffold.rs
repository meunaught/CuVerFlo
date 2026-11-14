#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx,stdarch_nvptx,asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
use spec_l1_089::*;
verus! {
pub open spec fn in_domain(x:Seq<f32>,rows:nat,d:nat)->bool {pre(x,rows,d) && rows<=0x100_0000_0000 && d<=0x100_0000_0000 && rows*d<=0x100_0000_0000 && rows*d<=0x100_0000_0000}

pub open spec fn declared_order()->Order { /* candidate body */ }
pub open spec fn kout(x:Seq<f32>,rows:nat,d:nat)->spec_fn(int)->f32 { /* candidate body */ }
pub fn candidate_body(x:&GlobalIn,rows:u64,d:u64,bdim:u32,nb:u32,bid:u32,tid:u32,
    out:&GlobalOut,Tracked(l):Tracked<Launch>)->(res:(Tracked<Phase>,Tracked<Map<int,OutTok>>))
    requires 1<=bdim<=1024,1<=nb<=0x7fff_ffff,bid<nb,tid<bdim,
        in_domain(x.view(),rows as nat,d as nat),rows<=nb as int*bdim as int,out.len_spec()==rows*d,
        l.tid()==tid,l.bid()==bid,l.oid()==out.id(),l.bplan()==no_shared(bdim as nat),
        l.gplan()==thread_per_row(rows as nat,d as nat,nb as nat,bdim as nat),
    ensures res.0@.p()+1==no_shared(bdim as nat).nphases,
        body_post(thread_per_row(rows as nat,d as nat,nb as nat,bdim as nat),bid as int,tid as int,res.1@,kout(x.view(),rows as nat,d as nat)),
{ /* candidate body */ }
pub proof fn launch_meets_spec(x:Seq<f32>,rows:nat,d:nat,y:Seq<f32>)
    requires pre(x,rows,d),launch_post(y,rows*d,kout(x,rows,d)),
    ensures post(x,rows,d,y,declared_order()),
{ /* candidate body */ }
}          
#[cfg(target_arch = "nvptx64")]
mod entry {
use super::*;use core::arch::nvptx::*;
#[no_mangle]
pub unsafe extern "ptx-kernel" fn candidate_kernel(x:*const f32,y:*mut f32,rows:u64,d:u64) {
let bdim=_block_dim_x() as u32;let nb=_grid_dim_x() as u32;
let Some(n_x)=rows.checked_mul(d) else {return;};
let Some(n_ny)=rows.checked_mul(d) else {return;};
if bdim<1 || bdim>1024 || nb<1 || nb>0x7fff_ffff || rows>0x100_0000_0000 || d>0x100_0000_0000 || n_x>0x100_0000_0000 || n_ny>0x100_0000_0000 || rows>nb as u64*bdim as u64 {return;}
if false {return;}
let vv_x=GlobalIn::from_raw(x as u64,n_x);
let yy=GlobalOut::from_raw(y as u64,n_ny);
let _=candidate_body(&vv_x,rows,d,bdim,nb,_block_idx_x() as u32,_thread_idx_x() as u32,&yy,Tracked::assume_new());
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {unsafe {trap()}}
}
