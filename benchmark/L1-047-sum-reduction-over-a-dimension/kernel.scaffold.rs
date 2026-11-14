                                                                                                               
                                                                                                              
                                                                                                     
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use spec_l1_047::*;
use vstd::prelude::*;

verus! {

                                                                                                 
pub open spec fn max_n() -> nat {
    0x100_0000_0000
}

                                                                                      
pub open spec fn kout(x: Seq<f32>, d1: nat, d2: nat) -> spec_fn(int) -> f32 { /* candidate body */ }

pub fn sum_body(d0: u64, d1: u64, d2: u64, bdim: u32, nb: u32, bid: u32, tid: u32, x: &GlobalIn, out: &GlobalOut,
                Tracked(l): Tracked<Launch>) -> (res: (Tracked<Phase>, Tracked<Map<int, OutTok>>))
    requires
        1 <= bdim <= 1024,
        1 <= nb <= 0x7fff_ffff,
        bid < nb,
        tid < bdim,
        d0 * d1 * d2 <= max_n(),
        d0 * d2 <= max_n(),
        d1 <= max_n(),
        d0 * d2 <= nb as int * bdim as int,
        x.view().len() == d0 * d1 * d2,
        out.len_spec() == d0 * d2,
        l.tid() == tid,
        l.bid() == bid,
        l.oid() == out.id(),
        l.bplan() == no_shared(bdim as nat),
        l.gplan() == thread_per_output((d0 * d2) as nat, nb as nat, bdim as nat),
    ensures
        res.0@.p() + 1 == no_shared(bdim as nat).nphases,
        body_post(thread_per_output((d0 * d2) as nat, nb as nat, bdim as nat), bid as int, tid as int, res.1@,
            kout(x.view(), d1 as nat, d2 as nat)),
{ /* candidate body */ }

                                                                                                     
                                                                   
pub proof fn launch_meets_spec(x: Seq<f32>, d0: nat, d1: nat, d2: nat, y: Seq<f32>)
    requires
        pre(x, d0, d1, d2),
        launch_post(y, d0 * d2, kout(x, d1, d2)),
    ensures
        post(x, d0, d1, d2, y, kbv_order()),
{ /* candidate body */ }


pub open spec fn kbv_order() -> Order { /* candidate order */ }}          

                                                                                                      
                                                                                                            
                                                                                                             
#[cfg(target_arch = "nvptx64")]
mod entry {
    use super::*;
    use core::arch::nvptx::*;

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn sum_dim1_kernel(x: *const f32, y: *mut f32, d0: u64, d1: u64, d2: u64) {
        let bdim = _block_dim_x() as u32;
        let nb = _grid_dim_x() as u32;
        let max = 0x100_0000_0000u64;
        let (n_in, n_out) = match (d0.checked_mul(d1).and_then(|v| v.checked_mul(d2)), d0.checked_mul(d2)) {
            (Some(a), Some(b)) => (a, b),
            _ => return,
        };
        if bdim < 1 || bdim > 1024 || nb < 1 || nb > 0x7fff_ffff || n_in > max || n_out > max || d1 > max
            || n_out > nb as u64 * bdim as u64 {
            return;
        }
        let xi = GlobalIn::from_raw(x as u64, n_in);
        let yo = GlobalOut::from_raw(y as u64, n_out);
        let _ = sum_body(d0, d1, d2, bdim, nb, _block_idx_x() as u32, _thread_idx_x() as u32, &xi, &yo, Tracked::assume_new());
    }

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        unsafe { trap() }
    }
}
