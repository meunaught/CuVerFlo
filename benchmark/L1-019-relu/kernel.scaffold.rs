                                                                                                   
                                                                                                      
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use spec_l1_019::*;
use vstd::prelude::*;

verus! {

                                                           
pub open spec fn max_n() -> nat {
    0x100_0000_0000
}

                                                                              
pub open spec fn kout(x: Seq<f32>) -> spec_fn(int) -> u32 { /* candidate body */ }

pub fn relu_body(n: u64, bdim: u32, nb: u32, bid: u32, tid: u32, x: &GlobalIn, out: &GlobalOut,
                 Tracked(l): Tracked<Launch>) -> (res: (Tracked<Phase>, Tracked<Map<int, OutTok>>))
    requires
        1 <= bdim <= 1024,
        1 <= nb <= 0x7fff_ffff,
        bid < nb,
        tid < bdim,
        n <= max_n(),
        n <= nb as int * bdim as int,
        x.view().len() == n,
        out.len_spec() == n,
        l.tid() == tid,
        l.bid() == bid,
        l.oid() == out.id(),
        l.bplan() == no_shared(bdim as nat),
        l.gplan() == thread_per_output(n as nat, nb as nat, bdim as nat),
    ensures
        res.0@.p() + 1 == no_shared(bdim as nat).nphases,
        body_post_bits(thread_per_output(n as nat, nb as nat, bdim as nat), bid as int, tid as int, res.1@, kout(x.view())),
{ /* candidate body */ }

                                                                                                     
                                   
pub proof fn launch_meets_spec(x: Seq<f32>, y: Seq<f32>)
    requires
        pre(x),
        launch_post_bits(y, x.len(), kout(x)),
    ensures
        post(x, y),
{ /* candidate body */ }

}          

                                                                                                      
                                                                                                        
                                                                                                        
#[cfg(target_arch = "nvptx64")]
mod entry {
    use super::*;
    use core::arch::nvptx::*;

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn relu_kernel(x: *const f32, y: *mut f32, n: u64) {
        let bdim = _block_dim_x() as u32;
        let nb = _grid_dim_x() as u32;
        if bdim < 1 || bdim > 1024 || nb < 1 || nb > 0x7fff_ffff || n > 0x100_0000_0000 || n > nb as u64 * bdim as u64 {
            return;
        }
        let xi = GlobalIn::from_raw(x as u64, n);
        let yo = GlobalOut::from_raw(y as u64, n);
        let _ = relu_body(n, bdim, nb, _block_idx_x() as u32, _thread_idx_x() as u32, &xi, &yo, Tracked::assume_new());
    }

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        unsafe { trap() }
    }
}
