                                                
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use spec_l1_012::*;
use vstd::prelude::*;

verus! {
pub open spec fn max_n() -> nat {
    0x100_0000_0000
}

pub open spec fn kout(a:Seq<f32>,x: Seq<f32>,m:nat) -> spec_fn(int) -> f32 { /* candidate body */ }

pub fn unary_body(n: u64,m:u64, bdim: u32, nb: u32, bid: u32, tid: u32, a:&GlobalIn,x: &GlobalIn, out: &GlobalOut,
                 Tracked(l): Tracked<Launch>) -> (res: (Tracked<Phase>, Tracked<Map<int, OutTok>>))
    requires
        1 <= bdim <= 1024,
        1 <= nb <= 0x7fff_ffff,
        bid < nb,
        tid < bdim,
        n <= max_n(),
        n <= nb as int * bdim as int,
        m<=max_n(),m==0 ==> n==0,
        a.view().len()<=max_n(),
        n==a.view().len()*m,
        x.view().len() == n,
        out.len_spec() == n,
        l.tid() == tid,
        l.bid() == bid,
        l.oid() == out.id(),
        l.bplan() == no_shared(bdim as nat),
        l.gplan() == thread_per_output(n as nat, nb as nat, bdim as nat),
    ensures
        res.0@.p() + 1 == no_shared(bdim as nat).nphases,
        body_post(thread_per_output(n as nat, nb as nat, bdim as nat), bid as int, tid as int, res.1@, kout(a.view(),x.view(),m as nat)),
{ /* candidate body */ }

pub proof fn launch_meets_spec(a:Seq<f32>,x:Seq<f32>,n:nat,m:nat,y:Seq<f32>)
 requires pre(a,x,n,m),launch_post(y,n*m,kout(a,x,m)),
 ensures post(a,x,n,m,y), { /* candidate body */ }

}          

#[cfg(target_arch = "nvptx64")]
mod entry {use super::*;use core::arch::nvptx::*;
#[no_mangle]
pub unsafe extern "ptx-kernel" fn diag_kernel(a:*const f32,x:*const f32,y:*mut f32,rows:u64,m:u64) {
let bdim=_block_dim_x() as u32;let nb=_grid_dim_x() as u32;
let Some(n)=rows.checked_mul(m) else {return;};
if bdim<1 || bdim>1024 || nb<1 || nb>0x7fff_ffff || rows>0x100_0000_0000 || m>0x100_0000_0000 || n>0x100_0000_0000 || n>nb as u64*bdim as u64 {return;}
let aa=GlobalIn::from_raw(a as u64,rows);let xx=GlobalIn::from_raw(x as u64,n);let yy=GlobalOut::from_raw(y as u64,n);
let _=unary_body(n,m,bdim,nb,_block_idx_x() as u32,_thread_idx_x() as u32,&aa,&xx,&yy,Tracked::assume_new());
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {unsafe {trap()}}
}
