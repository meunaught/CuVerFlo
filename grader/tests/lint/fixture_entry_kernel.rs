//! L1-019 ReLU — kernel (crate `kernel_l1_019`), Tier A: one thread per element, no shared memory.
//! One source: Verus verifies `relu_body` against `gpu_model`; `kbv build` compiles this file to PTX.
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use spec_l1_019::*;
use vstd::prelude::*;

verus! {

/// Executable domain: at most 2^40 elements (u64 offsets).
pub open spec fn max_n() -> nat {
    0x100_0000_0000
}

/// Thread `t` of block `b` owns element `b * bdim + t` (if it exists).
pub open spec fn kgrid(n: nat, nb: nat, bdim: nat) -> GridPlan {
    GridPlan { nblocks: nb, nthreads: bdim, nout: n, own: |b: int, t: int, o: int| o == b * bdim + t && o < n }
}

/// Launch output, as bit patterns: the torch.relu bits of each input element.
pub open spec fn kout(x: Seq<f32>) -> spec_fn(int) -> u32 {
    |o: int| relu_bits(x[o])
}

proof fn lemma_kgrid(n: nat, nb: nat, bdim: nat)
    requires
        bdim >= 1,
        n <= nb * bdim,
    ensures
        grid_plan_valid(kgrid(n, nb, bdim)),
        grid_plan_covers(kgrid(n, nb, bdim)),
{
    let g = kgrid(n, nb, bdim);
    assert forall|b: int, t: int, b2: int, t2: int, o: int|
        0 <= b < g.nblocks && 0 <= t < g.nthreads && 0 <= b2 < g.nblocks && 0 <= t2 < g.nthreads && (b != b2 || t != t2)
        implies !(#[trigger] (g.own)(b, t, o) && #[trigger] (g.own)(b2, t2, o)) by {
        if (g.own)(b, t, o) && (g.own)(b2, t2, o) {
            if b < b2 {
                assert(b * bdim + bdim <= b2 * bdim) by (nonlinear_arith) requires b < b2, bdim >= 1;
            } else if b2 < b {
                assert(b2 * bdim + bdim <= b * bdim) by (nonlinear_arith) requires b2 < b, bdim >= 1;
            }
        }
    }
    assert forall|o: int| 0 <= o < g.nout implies #[trigger] has_owner(g, o) by {
        let b = o / bdim as int;
        let t = o % bdim as int;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(o, bdim as int);
        vstd::arithmetic::div_mod::lemma_mod_bound(o, bdim as int);
        assert(0 <= b) by (nonlinear_arith) requires o >= 0, bdim >= 1, b == o / bdim as int;
        if b >= nb {
            assert(b * bdim >= nb * bdim) by (nonlinear_arith) requires b >= nb, bdim >= 1;
        }
        assert((g.own)(b, t, o));
    }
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
        l.gplan() == kgrid(n as nat, nb as nat, bdim as nat),
    ensures
        res.0@.p() + 1 == no_shared(bdim as nat).nphases,
        body_post_bits(kgrid(n as nat, nb as nat, bdim as nat), bid as int, tid as int, res.1@, kout(x.view())),
{
    proof {
        lemma_no_shared_valid(bdim as nat);
        lemma_kgrid(n as nat, nb as nat, bdim as nat);
    }
    let tracked (ph, m, mut om) = start(l);
    assert((bid as int) * (bdim as int) + (tid as int) < 0x8000_0000 * 1024) by (nonlinear_arith)
        requires bid < 0x7fff_ffff, tid < bdim, bdim <= 1024;
    let o: u64 = bid as u64 * bdim as u64 + tid as u64;
    let ghost g = kgrid(n as nat, nb as nat, bdim as nat);
    if o < n {
        let xv = x.read(o);
        let z = f_pos_zero();
        proof {
            lemma_zero_lt(z, xv);
        }
        let v = if f_lt(xv, z) { z } else { xv };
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
