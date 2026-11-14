                                                                                                               
                                                                                                              
                                                                                                                                         
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use spec_l1_023::*;
use vstd::prelude::*;

verus! {

                                                                      
pub open spec fn sorder() -> Order { /* candidate body */ }

                                                                                                              
pub open spec fn kout(x: Seq<f32>, d: nat) -> spec_fn(int) -> f32 { /* candidate body */ }

pub fn softmax_body(rows: u64, d: u64, bdim: u32, nb: u32, bid: u32, tid: u32, x: &GlobalIn, out: &GlobalOut,
                    Tracked(l): Tracked<Launch>) -> (res: (Tracked<Phase>, Tracked<Map<int, OutTok>>))
    requires
        1 <= bdim <= 1024,
        1 <= nb <= 0x7fff_ffff,
        bid < nb,
        tid < bdim,
        rows * d <= 0x100_0000_0000,
        d <= 0x100_0000_0000,
        rows <= nb as int * bdim as int,
        x.view().len() == rows * d,
        out.len_spec() == rows * d,
        l.tid() == tid,
        l.bid() == bid,
        l.oid() == out.id(),
        l.bplan() == no_shared(bdim as nat),
        l.gplan() == thread_per_row(rows as nat, d as nat, nb as nat, bdim as nat),
    ensures
        res.0@.p() + 1 == no_shared(bdim as nat).nphases,
        body_post(thread_per_row(rows as nat, d as nat, nb as nat, bdim as nat), bid as int, tid as int, res.1@,
            kout(x.view(), d as nat)),
{ /* candidate body */ }

                                                                                                     
                                                                                         
pub proof fn launch_meets_spec(x: Seq<f32>, rows: nat, d: nat, y: Seq<f32>)
    requires
        pre(x, rows, d),
        launch_post(y, rows * d, kout(x, d)),
    ensures
        post(x, rows, d, y, sorder()),
{ /* candidate body */ }

}          

                                                                                                      
                                                                                                             
                                                                                               
#[cfg(target_arch = "nvptx64")]
mod entry {
    use super::*;
    use core::arch::nvptx::*;

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn softmax_kernel(x: *const f32, y: *mut f32, rows: u64, d: u64) {
        let bdim = _block_dim_x() as u32;
        let nb = _grid_dim_x() as u32;
        let max = 0x100_0000_0000u64;
        let n = match rows.checked_mul(d) {
            Some(v) => v,
            None => return,
        };
        if bdim < 1 || bdim > 1024 || nb < 1 || nb > 0x7fff_ffff || n > max || d > max || rows > nb as u64 * bdim as u64 {
            return;
        }
        let xi = GlobalIn::from_raw(x as u64, n);
        let yo = GlobalOut::from_raw(y as u64, n);
        let _ = softmax_body(rows, d, bdim, nb, _block_idx_x() as u32, _thread_idx_x() as u32, &xi, &yo, Tracked::assume_new());
    }

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        unsafe { trap() }
    }
}
