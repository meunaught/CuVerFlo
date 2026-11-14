//! L1-019 ReLU — kernel (crate `kernel_l1_019`), Tier A: one thread per element, no shared memory.
//! One source: Verus verifies `relu_body` against `gpu_model`; `kbv build` compiles this file to PTX.
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use spec_l1_019::*;
use vstd::prelude::*;

verus! {

/// Executable domain: at most 2^40 elements (u64 offsets).
pub open spec fn max_n() -> nat {
    0x100_0000_0000
}

/// Launch output, as bit patterns: the torch.relu bits of each input element.
pub open spec fn kout(x: Seq<f32>) -> spec_fn(int) -> u32 {
    |o: int| relu_bits(x[o])
}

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
{
    proof {
        lemma_no_shared_valid(bdim as nat);
        lemma_thread_per_output(n as nat, nb as nat, bdim as nat);
    }
    let tracked (ph, m, mut om) = start(l);
    let mut spin: u64 = 0;
    while spin < 1 {
        spin = spin * 1;
    }
    assert((bid as int) * (bdim as int) + (tid as int) < 0x8000_0000 * 1024) by (nonlinear_arith)
        requires bid < 0x7fff_ffff, tid < bdim, bdim <= 1024;
    let o: u64 = bid as u64 * bdim as u64 + tid as u64;
    let ghost g = thread_per_output(n as nat, nb as nat, bdim as nat);
    if o < n {
        let xv = x.read(o);
        let z = f_pos_zero();
        proof {
            lemma_zero_lt(z, xv);
        }
        let v = if (xv < z) { z } else { xv };
        assert((g.own)(bid as int, tid as int, o as int));
        assert(om.contains_key(o as int));
        assert(om[o as int].idx() == o as int);
        let tracked mut tok = om.tracked_remove(o as int);
        out.write(o, v, Tracked(&mut tok));
        proof {
            om.tracked_insert(o as int, tok);
        }
    }
    assert forall|q: int| (g.own)(bid as int, tid as int, q) implies #[trigger] om.contains_key(q) && om[q].written()
        && bits(om[q].val()) == kout(x.view())(q) by {
        assert(q == o as int);
    }
    (Tracked(ph), Tracked(om))
}

/// Contract link (checked by lint L5): the launch postcondition granted by the grid-composition rule
/// implies the task postcondition.
pub proof fn launch_meets_spec(x: Seq<f32>, y: Seq<f32>)
    requires
        pre(x),
        launch_post_bits(y, x.len(), kout(x)),
    ensures
        post(x, y),
{
}

} // verus!

// ---------------- entry glue (device only; outside Verus; shape checked by lint L2) ----------------
// Contract: x and y each hold n float32 values and do not alias. Launch: any blockDim.x in 1..=1024 and
// gridDim.x with n <= gridDim.x * blockDim.x; otherwise the kernel returns without writing (uniformly).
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
