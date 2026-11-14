                                                                                                               
                                                                                                       
                                                                                                                
                     
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use spec_l1_001::*;
use vstd::prelude::*;

verus! {

                                                        
pub open spec fn max_n() -> nat {
    0x100_0000_0000
}

                                                                                        
pub open spec fn kout(a: Seq<f32>, b: Seq<f32>, n: nat) -> spec_fn(int) -> f32 { /* candidate body */ }

pub fn matmul_body(n: u64, bdim: u32, nb: u32, bid: u32, tid: u32, a: &GlobalIn, b: &GlobalIn, out: &GlobalOut,
                   Tracked(l): Tracked<Launch>) -> (res: (Tracked<Phase>, Tracked<Map<int, OutTok>>))
    requires
        1 <= bdim <= 1024,
        1 <= nb <= 0x7fff_ffff,
        bid < nb,
        tid < bdim,
        n * n <= max_n(),
        n * n <= nb as int * bdim as int,
        a.view().len() == n * n,
        b.view().len() == n * n,
        out.len_spec() == n * n,
        l.tid() == tid,
        l.bid() == bid,
        l.oid() == out.id(),
        l.bplan() == no_shared(bdim as nat),
        l.gplan() == thread_per_output((n * n) as nat, nb as nat, bdim as nat),
    ensures
        res.0@.p() + 1 == no_shared(bdim as nat).nphases,
        body_post(thread_per_output((n * n) as nat, nb as nat, bdim as nat), bid as int, tid as int, res.1@,
            kout(a.view(), b.view(), n as nat)),
{ /* candidate body */ }

                                                                                                     
                                                                   
pub proof fn launch_meets_spec(a: Seq<f32>, b: Seq<f32>, n: nat, y: Seq<f32>)
    requires
        pre(a, b, n),
        launch_post(y, n * n, kout(a, b, n)),
    ensures
        post(a, b, n, y, kbv_order()),
{ /* candidate body */ }


pub open spec fn kbv_order() -> Order { /* candidate order */ }}          

                                                                                                      
                                                                                                        
                                                                                                           
#[cfg(target_arch = "nvptx64")]
mod entry {
    use super::*;
    use core::arch::nvptx::*;

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn matmul_kernel(a: *const f32, b: *const f32, y: *mut f32, n: u64) {
        let bdim = _block_dim_x() as u32;
        let nb = _grid_dim_x() as u32;
        let nn = match n.checked_mul(n) {
            Some(v) => v,
            None => return,
        };
        if bdim < 1 || bdim > 1024 || nb < 1 || nb > 0x7fff_ffff || nn > 0x100_0000_0000 || nn > nb as u64 * bdim as u64 {
            return;
        }
        let ai = GlobalIn::from_raw(a as u64, nn);
        let bi = GlobalIn::from_raw(b as u64, nn);
        let yo = GlobalOut::from_raw(y as u64, nn);
        let _ = matmul_body(n, bdim, nb, _block_idx_x() as u32, _thread_idx_x() as u32, &ai, &bi, &yo, Tracked::assume_new());
    }

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        unsafe { trap() }
    }
}
