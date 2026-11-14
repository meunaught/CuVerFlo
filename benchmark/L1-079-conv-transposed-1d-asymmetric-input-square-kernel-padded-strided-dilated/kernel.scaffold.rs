                                                                                                            
                                                                                                                   
                                                                                                       
                                          
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_conv::*;
use kbv_idx::*;
use kbv_orders::*;
use spec_l1_079::*;
use vstd::prelude::*;

verus! {

                                                                                                    
pub open spec fn kout(x: Seq<f32>, w: Seq<f32>, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat) -> spec_fn(int) -> f32 { /* candidate body */ }

pub fn convt_body(n: u64, ic: u64, oc: u64, l: u64, k: u64, s: u64, p: u64, d: u64, lo: u64, bdim: u32, nb: u32, bid: u32,
                  tid: u32, x: &GlobalIn, w: &GlobalIn, out: &GlobalOut, Tracked(tl): Tracked<Launch>)
    -> (res: (Tracked<Phase>, Tracked<Map<int, OutTok>>))
    requires
        1 <= bdim <= 1024,
        1 <= nb <= 0x7fff_ffff,
        bid < nb,
        tid < bdim,
        convt1d_ok(n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat),
        lo == convt_out_len(l as nat, k as nat, s as nat, p as nat, d as nat),
        n * oc * lo <= nb as int * bdim as int,
        x.view().len() == n * ic * l,
        w.view().len() == ic * oc * k,
        out.len_spec() == n * oc * lo,
        tl.tid() == tid,
        tl.bid() == bid,
        tl.oid() == out.id(),
        tl.bplan() == no_shared(bdim as nat),
        tl.gplan() == thread_per_output((n * oc * lo) as nat, nb as nat, bdim as nat),
    ensures
        res.0@.p() + 1 == no_shared(bdim as nat).nphases,
        body_post(thread_per_output((n * oc * lo) as nat, nb as nat, bdim as nat), bid as int, tid as int, res.1@,
            kout(x.view(), w.view(), ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat)),
{ /* candidate body */ }

                                                                                                     
                                                                   
pub proof fn launch_meets_spec(x: Seq<f32>, w: Seq<f32>, n: nat, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat, y: Seq<f32>)
    requires
        pre(x, w, n, ic, oc, l, k, s, p, d),
        launch_post(y, (n * oc * convt_out_len(l, k, s, p, d)) as nat, kout(x, w, ic, oc, l, k, s, p, d)),
    ensures
        post(x, w, n, ic, oc, l, k, s, p, d, y, kbv_order()),
{ /* candidate body */ }


pub open spec fn kbv_order() -> Order { /* candidate order */ }}          

                                                                                                      
                                                                                                                  
                                                                                                          
                                                                                                
#[cfg(target_arch = "nvptx64")]
mod entry {
    use super::*;
    use core::arch::nvptx::*;

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn conv_transpose1d_kernel(x: *const f32, w: *const f32, y: *mut f32, n: u64, ic: u64,
                                                              oc: u64, l: u64, k: u64, s: u64, p: u64, d: u64) {
        let bdim = _block_dim_x() as u32;
        let nb = _grid_dim_x() as u32;
        let lo = match check_convt1d(n, ic, oc, l, k, s, p, d) {
            Some(v) => v,
            None => return,
        };
        if bdim < 1 || bdim > 1024 || nb < 1 || nb > 0x7fff_ffff || n * oc * lo > nb as u64 * bdim as u64 {
            return;
        }
        let xi = GlobalIn::from_raw(x as u64, n * ic * l);
        let wi = GlobalIn::from_raw(w as u64, ic * oc * k);
        let yo = GlobalOut::from_raw(y as u64, n * oc * lo);
        let _ = convt_body(n, ic, oc, l, k, s, p, d, lo, bdim, nb, _block_idx_x() as u32, _thread_idx_x() as u32, &xi, &wi, &yo,
                           Tracked::assume_new());
    }

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        unsafe { trap() }
    }
}
