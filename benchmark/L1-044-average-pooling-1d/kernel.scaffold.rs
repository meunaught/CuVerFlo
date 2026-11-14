#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx,stdarch_nvptx,asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
use spec_l1_044::*;
verus! {
pub open spec fn in_domain(x:Seq<f32>,bc:nat,length:nat,k:nat,stride:nat,pad:nat,ow:nat)->bool {pre(x,bc,length,k,stride,pad,ow) && bc<=0x100_0000_0000 && length<=0x100_0000_0000 && k<=0x100_0000_0000 && stride<=0x100_0000_0000 && pad<=0x100_0000_0000 && ow<=0x100_0000_0000 && bc*length<=0x100_0000_0000 && bc*ow<=0x100_0000_0000}

pub open spec fn declared_order()->Order { /* candidate body */ }
pub open spec fn kout(x:Seq<f32>,bc:nat,length:nat,k:nat,stride:nat,pad:nat,ow:nat)->spec_fn(int)->f32 { /* candidate body */ }
pub fn device_cell(x:&GlobalIn,bc:u64,length:u64,k:u64,stride:u64,pad:u64,ow:u64,q:u64)->(v:f32)
    requires in_domain(x.view(),bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat),q<bc*ow,
    ensures feq(v,value(x.view(),bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat,q as int,declared_order())),
{ /* candidate body */ }

pub fn candidate_body(x:&GlobalIn,bc:u64,length:u64,k:u64,stride:u64,pad:u64,ow:u64,bdim:u32,nb:u32,bid:u32,tid:u32,out:&GlobalOut,Tracked(l):Tracked<Launch>)->(res:(Tracked<Phase>,Tracked<Map<int,OutTok>>))
    requires 1<=bdim<=1024,1<=nb<=0x7fff_ffff,bid<nb,tid<bdim,
      in_domain(x.view(),bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat),bc*ow<=nb as int*bdim as int,out.len_spec()==bc*ow,
      l.tid()==tid,l.bid()==bid,l.oid()==out.id(),l.bplan()==no_shared(bdim as nat),
      l.gplan()==thread_per_output((bc*ow) as nat,nb as nat,bdim as nat),
    ensures res.0@.p()+1==no_shared(bdim as nat).nphases,
      body_post(thread_per_output((bc*ow) as nat,nb as nat,bdim as nat),bid as int,tid as int,res.1@,kout(x.view(),bc as nat,length as nat,k as nat,stride as nat,pad as nat,ow as nat)),
{ /* candidate body */ }
pub proof fn launch_meets_spec(x:Seq<f32>,bc:nat,length:nat,k:nat,stride:nat,pad:nat,ow:nat,y:Seq<f32>)
    requires pre(x,bc,length,k,stride,pad,ow),launch_post(y,bc*ow,kout(x,bc,length,k,stride,pad,ow)),
    ensures post(x,bc,length,k,stride,pad,ow,y,declared_order()),
{ /* candidate body */ }
}          
#[cfg(target_arch = "nvptx64")]
mod entry {
use super::*;use core::arch::nvptx::*;
#[no_mangle]
pub unsafe extern "ptx-kernel" fn candidate_kernel(x:*const f32,y:*mut f32,bc:u64,length:u64,k:u64,stride:u64,pad:u64,ow:u64) {
let bdim=_block_dim_x() as u32;let nb=_grid_dim_x() as u32;
let Some(n_x)=bc.checked_mul(length) else {return;};
let Some(n_ny)=bc.checked_mul(ow) else {return;};
if bdim<1 || bdim>1024 || nb<1 || nb>0x7fff_ffff || bc>0x100_0000_0000 || length>0x100_0000_0000 || k>0x100_0000_0000 || stride>0x100_0000_0000 || pad>0x100_0000_0000 || ow>0x100_0000_0000 || n_x>0x100_0000_0000 || n_ny>0x100_0000_0000 || n_ny>nb as u64*bdim as u64 {return;}
if length==0 || k==0 || stride==0 || pad>k/2 || length+2*pad<k || ow!=(length+2*pad-k)/stride+1 {return;}
let vv_x=GlobalIn::from_raw(x as u64,n_x);
let yy=GlobalOut::from_raw(y as u64,n_ny);
let _=candidate_body(&vv_x,bc,length,k,stride,pad,ow,bdim,nb,_block_idx_x() as u32,_thread_idx_x() as u32,&yy,Tracked::assume_new());
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {unsafe {trap()}}
}
