                                                             
                                  
#![cfg_attr(target_arch = "nvptx64",no_std,feature(abi_ptx,stdarch_nvptx,asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use spec_l1_014::*;
use vstd::prelude::*;
verus! {
pub open spec fn in_domain(a:Seq<f32>,b:Seq<f32>,batch:nat,m:nat,k:nat,n:nat)->bool {
    pre(a,b,batch,m,k,n) && batch<=0x10_0000 && m<=0x10_0000 && k<=0x10_0000 && n<=0x10_0000
        && batch*m*k<=0x100_0000_0000 && batch*k*n<=0x100_0000_0000 && batch*m*n<=0x100_0000_0000
}

pub open spec fn kout(a:Seq<f32>,b:Seq<f32>,m:nat,k:nat,n:nat)->spec_fn(int)->f32 { /* candidate body */ }
pub fn matmul_body(batch:u64,m:u64,k:u64,n:u64,bdim:u32,nb:u32,bid:u32,tid:u32,a:&GlobalIn,b:&GlobalIn,out:&GlobalOut,Tracked(l):Tracked<Launch>)->(res:(Tracked<Phase>,Tracked<Map<int,OutTok>>))
    requires 1<=bdim<=1024,1<=nb<=0x7fff_ffff,bid<nb,tid<bdim,
             in_domain(a.view(),b.view(),batch as nat,m as nat,k as nat,n as nat),batch*m*n<=nb as int*bdim as int,
             out.len_spec()==batch*m*n,l.tid()==tid,l.bid()==bid,l.oid()==out.id(),l.bplan()==no_shared(bdim as nat),
             l.gplan()==thread_per_output((batch*m*n) as nat,nb as nat,bdim as nat),
    ensures res.0@.p()+1==no_shared(bdim as nat).nphases,
            body_post(thread_per_output((batch*m*n) as nat,nb as nat,bdim as nat),bid as int,tid as int,res.1@,kout(a.view(),b.view(),m as nat,k as nat,n as nat)),
{ /* candidate body */ }
pub proof fn launch_meets_spec(a:Seq<f32>,b:Seq<f32>,batch:nat,m:nat,k:nat,n:nat,y:Seq<f32>)
    requires pre(a,b,batch,m,k,n),launch_post(y,batch*m*n,kout(a,b,m,k,n)),
    ensures post(a,b,batch,m,k,n,y,kbv_order()),
{ /* candidate body */ }

pub open spec fn kbv_order() -> Order { /* candidate order */ }}          
#[cfg(target_arch = "nvptx64")]
mod entry {
    use super::*;use core::arch::nvptx::*;
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn matmul_kernel(a:*const f32,b:*const f32,y:*mut f32,batch:u64,m:u64,k:u64,n:u64) {
        let bdim=_block_dim_x() as u32;let nb=_grid_dim_x() as u32;
        if bdim<1 || bdim>1024 || nb<1 || nb>0x7fff_ffff || batch!=1 || m!=k || k!=n || batch>0x10_0000 || m>0x10_0000 || k>0x10_0000 || n>0x10_0000 { return; }
        let na=batch*m*k;let nn=batch*k*n;let total=batch*m*n;
        if na>0x100_0000_0000 || nn>0x100_0000_0000 || total>0x100_0000_0000 || total>nb as u64*bdim as u64 { return; }
        let aa=GlobalIn::from_raw(a as u64,na);let bb=GlobalIn::from_raw(b as u64,nn);let yy=GlobalOut::from_raw(y as u64,total);
        let _=matmul_body(batch,m,k,n,bdim,nb,_block_idx_x() as u32,_thread_idx_x() as u32,&aa,&bb,&yy,Tracked::assume_new());
    }
    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo)->! { unsafe { trap() } }
}
