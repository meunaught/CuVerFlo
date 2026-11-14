                                                                                                               
                                                                                                        
                                                                                                      
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_pool::*;
use spec_l1_042::*;
use vstd::prelude::*;

verus! {

                                                                                                          
pub open spec fn kout(x: Seq<f32>, h: nat, w: nat, k: nat, s: nat, p: nat, d: nat) -> spec_fn(int) -> u32 { /* candidate body */ }

pub fn pool_body(np: u64, h: u64, w: u64, k: u64, s: u64, p: u64, d: u64, bdim: u32, nb: u32, bid: u32, tid: u32,
                 x: &GlobalIn, out: &GlobalOut, Tracked(l): Tracked<Launch>) -> (res: (Tracked<Phase>, Tracked<Map<int, OutTok>>))
    requires
        1 <= bdim <= 1024,
        1 <= nb <= 0x7fff_ffff,
        bid < nb,
        tid < bdim,
        pool2d_ok(np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat),
        np * out_dim(h as nat, k as nat, s as nat, p as nat, d as nat) * out_dim(w as nat, k as nat, s as nat, p as nat, d as nat)
            <= nb as int * bdim as int,
        x.view().len() == np * h * w,
        out.len_spec() == np * out_dim(h as nat, k as nat, s as nat, p as nat, d as nat) * out_dim(w as nat, k as nat, s as nat, p as nat, d as nat),
        l.tid() == tid,
        l.bid() == bid,
        l.oid() == out.id(),
        l.bplan() == no_shared(bdim as nat),
        l.gplan() == thread_per_output(np as nat * out_dim(h as nat, k as nat, s as nat, p as nat, d as nat)
            * out_dim(w as nat, k as nat, s as nat, p as nat, d as nat), nb as nat, bdim as nat),
    ensures
        res.0@.p() + 1 == no_shared(bdim as nat).nphases,
        body_post_bits(thread_per_output(np as nat * out_dim(h as nat, k as nat, s as nat, p as nat, d as nat)
            * out_dim(w as nat, k as nat, s as nat, p as nat, d as nat), nb as nat, bdim as nat), bid as int, tid as int,
            res.1@, kout(x.view(), h as nat, w as nat, k as nat, s as nat, p as nat, d as nat)),
{ /* candidate body */ }

                                                                                                     
                                   
pub proof fn launch_meets_spec(x: Seq<f32>, np: nat, h: nat, w: nat, k: nat, s: nat, p: nat, d: nat, y: Seq<f32>)
    requires
        pre(x, np, h, w, k, s, p, d),
        launch_post_bits(y, np * out_dim(h, k, s, p, d) * out_dim(w, k, s, p, d), kout(x, h, w, k, s, p, d)),
    ensures
        post(x, np, h, w, k, s, p, d, y),
{ /* candidate body */ }

}          

                                                                                                      
                                                                                                              
                                                                                                               
                                                                            
#[cfg(target_arch = "nvptx64")]
mod entry {
    use super::*;
    use core::arch::nvptx::*;

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn maxpool2d_kernel(x: *const f32, y: *mut f32, np: u64, h: u64, w: u64, k: u64, s: u64,
                                                       p: u64, d: u64) {
        let bdim = _block_dim_x() as u32;
        let nb = _grid_dim_x() as u32;
        if bdim < 1 || bdim > 1024 || nb < 1 || nb > 0x7fff_ffff || !check_pool2d(np, h, w, k, s, p, d) {
            return;
        }
        let n_out = np * out_dim_exec(h, k, s, p, d) * out_dim_exec(w, k, s, p, d);
        if n_out > nb as u64 * bdim as u64 {
            return;
        }
        let xi = GlobalIn::from_raw(x as u64, np * h * w);
        let yo = GlobalOut::from_raw(y as u64, n_out);
        let _ = pool_body(np, h, w, k, s, p, d, bdim, nb, _block_idx_x() as u32, _thread_idx_x() as u32, &xi, &yo,
                          Tracked::assume_new());
    }

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        unsafe { trap() }
    }
}
