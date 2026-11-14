//! L1-047 Sum reduction over a dimension — kernel variant `tierb` (crate `kernel_l1_047_tierb`), Tier B: one block
//! of 256 threads per output cell `(b, j)`, written with the phase skeleton (`kbv_skeleton`). Declared order:
//! `TwoLevel(256)`.
//! * Phase 0: thread `t` sums `x[b, k, j]` for `k = t, t + 256, ...` linearly in a register (from `+0.0`) and
//!   writes the partial to `s[t]`.
//! * Phases 1-8: the strided tree over the 256 partials in shared memory.
//! * Phase 9: thread 0 writes `s[0]` to the output.
//! The block plan is `kbv_plans::tree_plan` with the `TwoLevel` partials as leaves; `run_block` places the
//! barriers. One source: Verus verifies `sum_tierb_body` against `gpu_model`; `kbv build` compiles this file to PTX.
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use kbv_plans::*;
use kbv_skeleton::*;
use spec_l1_047::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Executable domain: at most 2^40 input elements, one block per output (at most 2^31 - 1 outputs).
pub open spec fn max_n() -> nat {
    0x100_0000_0000
}

/// The block plan of output cell `o = b * d2 + j`: the strided tree over the `TwoLevel(256)` partials of its terms.
pub open spec fn plan(x: Seq<f32>, d1: nat, d2: nat, o: int) -> BlockPlan {
    tree_plan(8, twolevel_leaf(terms(x, d1, d2, o / d2 as int, o % d2 as int), 8))
}

/// Launch output: cell `o` is the `TwoLevel(256)` sum of the terms of `(o / d2, o % d2)`.
pub open spec fn kout(x: Seq<f32>, d1: nat, d2: nat) -> spec_fn(int) -> f32 {
    |o: int| reduce(Order::TwoLevel { k: 8 }, terms(x, d1, d2, o / d2 as int, o % d2 as int))
}

/// The uniform arguments of one block (the same in every thread of the block).
pub struct SumTierB<'a> {
    pub d0: u64,
    pub d1: u64,
    pub d2: u64,
    pub nb: u32,
    pub bid: u32,
    pub x: &'a GlobalIn,
    pub s: &'a Shared,
    pub out: &'a GlobalOut,
}

impl<'a> BlockKernel for SumTierB<'a> {
    type Local = ();

    open spec fn wf(&self) -> bool {
        &&& self.d0 * self.d1 * self.d2 <= max_n()
        &&& self.nb as int == self.d0 * self.d2
        &&& 1 <= self.nb <= 0x7fff_ffff
        &&& self.bid < self.nb
        &&& self.x.view().len() == self.d0 * self.d1 * self.d2
        &&& self.s.len_spec() == 256
        &&& self.out.len_spec() == self.nb
        &&& block_plan_valid(self.plan())
    }

    open spec fn plan(&self) -> BlockPlan {
        plan(self.x.view(), self.d1 as nat, self.d2 as nat, self.bid as int)
    }

    open spec fn sid(&self) -> int {
        self.s.id()
    }

    open spec fn inv(&self, p: nat, tid: int, local: (), om: Map<int, OutTok>) -> bool {
        &&& 0 <= tid < 256
        &&& if p <= 9 {
            out_toks(one_per_block(self.nb as nat, 256), self.out.id(), self.bid as int, tid, om)
        } else {
            body_post(one_per_block(self.nb as nat, 256), self.bid as int, tid, om,
                kout(self.x.view(), self.d1 as nat, self.d2 as nat))
        }
    }

    fn nphases(&self) -> (n: u32) {
        10
    }

    fn phase(&self, p: u32, tid: u32, local: (), Tracked(ph): Tracked<&Phase>, Tracked(m): Tracked<&mut Map<int, Tok>>,
             Tracked(om): Tracked<&mut Map<int, OutTok>>) -> (r: ()) {
        let (d0, d1, d2, nb, bid, x, s, out) = (self.d0, self.d1, self.d2, self.nb, self.bid, self.x, self.s, self.out);
        let ghost pl = self.plan();
        proof {
            lemma2_to64();
            assert(pow2(8) == 256);
        }
        if p == 0 {
            // phase 0: s[t] = x[b, t, j] + x[b, t + 256, j] + ... (from +0.0)
            assert(d2 >= 1) by (nonlinear_arith) requires bid < nb, nb as int == d0 * d2;
            proof {
                lemma_split2(d0 as int, d2 as int, bid as int);
            }
            // `d2 > 0` is implied (nb == d0 * d2 >= 1); the test lets rustc drop the division-by-zero panic path
            let (b, j): (u64, u64) = if d2 > 0 { (bid as u64 / d2, bid as u64 % d2) } else { (0, 0) };
            let ghost ts = terms(x.view(), d1 as nat, d2 as nat, b as int, j as int);
            let ghost c = cnt(d1 as nat, tid as nat, 256);
            let ghost g = kbv_orders::sub(ts, tid as int, 256, c);
            let mut acc: f32 = 0.0f32;
            let mut k: u64 = tid as u64;
            let ghost mut jj: int = 0;
            assert(g.take(0) =~= Seq::<f32>::empty());
            while k < d1
                invariant
                    d0 * d1 * d2 <= max_n(),
                    x.view().len() == d0 * d1 * d2,
                    b < d0,
                    j < d2,
                    tid < 256,
                    ts == terms(x.view(), d1 as nat, d2 as nat, b as int, j as int),
                    c == cnt(d1 as nat, tid as nat, 256),
                    g == kbv_orders::sub(ts, tid as int, 256, c),
                    0 <= jj <= c,
                    k as int == tid + jj * 256,
                    feq(acc, fold_z(g.take(jj))),
                decreases d1 + 256 - k,
            {
                proof {
                    lemma_cnt_bound(d1 as nat, tid as nat, 256, jj);
                    lemma_fold_feq_step(acc, g, jj);
                    lemma_idx3_bounds(d0 as int, d1 as int, d2 as int, b as int, k as int, j as int);
                }
                let v = x.read((b * d1 + k) * d2 + j);
                acc = f_add(acc, v);
                k = k + 256;
                proof {
                    jj = jj + 1;
                    assert(k as int == tid + jj * 256) by (nonlinear_arith) requires k as int == tid + (jj - 1) * 256 + 256;
                }
            }
            proof {
                lemma_cnt_bound(d1 as nat, tid as nat, 256, jj);
                assert(g.take(c as int) =~= g);
                assert((bid as int) / (d2 as int) == b && (bid as int) % (d2 as int) == j);
                assert((pl.v)(1, tid as int) == partials(ts, 256)[tid as int]);
            }
            assert((pl.w)(0, tid as int, tid as int));
            assert(m.contains_key(tid as int));
            assert(m[tid as int].idx() == tid as int);
            let tracked mut tk = m.tracked_remove(tid as int);
            s.write(tid, acc, Tracked(ph), Tracked(&mut tk));
            proof {
                m.tracked_insert(tid as int, tk);
            }
            assert(feq(m[tid as int].val(), (pl.v)(1, tid as int)));
        } else if p <= 8 {
            // phases 1..8: s[t] = s[t] + s[t + st] for t < st = 2^(8 - p)
            let st: u32 = 256u32 >> p;
            proof {
                lemma_stride_le(8, p as nat);
                assert(st == stride(8, p as nat)) by {
                    assert(256u32 >> p == 256u32 / (1u32 << p)) by (bit_vector) requires p <= 8;
                    vstd::bits::lemma_u32_shl_is_mul(1, p);
                    vstd::arithmetic::power2::lemma_pow2_adds((8 - p) as nat, p as nat);
                    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(stride(8, p as nat) as int, pow2(p as nat) as int);
                    lemma_pow2_pos(p as nat);
                    assert(stride(8, p as nat) * pow2(p as nat) == 256);
                }
            }
            if tid < st {
                assert((pl.w)(p as nat, tid as int, tid as int));
                assert((pl.r)(p as nat, tid as int, (tid + st) as int));
                assert(m.contains_key(tid as int) && m.contains_key((tid + st) as int));
                assert(m[tid as int].idx() == tid as int);
                assert(m[(tid + st) as int].idx() == (tid + st) as int);
                assert((pl.w)(0, tid as int, tid as int) && (pl.w)(0, (tid + st) as int, (tid + st) as int));
                let tracked mut ta = m.tracked_remove(tid as int);
                let tracked tb = m.tracked_remove((tid + st) as int);
                let a = s.read(tid, Tracked(ph), Tracked(&ta));
                let bv = s.read(tid + st, Tracked(ph), Tracked(&tb));
                let sum = f_add(a, bv);
                proof {
                    lemma_feq_congruence(a, (pl.v)(p as nat, tid as int), bv, (pl.v)(p as nat, (tid + st) as int));
                }
                s.write(tid, sum, Tracked(ph), Tracked(&mut ta));
                proof {
                    m.tracked_insert(tid as int, ta);
                    m.tracked_insert((tid + st) as int, tb);
                }
                assert((pl.v)((p + 1) as nat, tid as int) == fadd((pl.v)(p as nat, tid as int),
                    (pl.v)(p as nat, (tid + st) as int)));
            }
        } else {
            // phase 9: thread 0 publishes s[0]
            if tid == 0 {
                assert((pl.r)(9, 0, 0));
                assert((pl.w)(0, 0, 0));
                assert(m.contains_key(0));
                assert(m[0].idx() == 0);
                let tracked t0 = m.tracked_remove(0);
                let v = s.read(0, Tracked(ph), Tracked(&t0));
                proof {
                    let ts = terms(x.view(), d1 as nat, d2 as nat, bid as int / d2 as int, bid as int % d2 as int);
                    lemma_twolevel_plan_value(ts, 8);
                }
                assert(om.contains_key(bid as int));
                assert(om[bid as int].idx() == bid as int);
                let tracked mut ot = om.tracked_remove(bid as int);
                out.write(bid as u64, v, Tracked(&mut ot));
                proof {
                    om.tracked_insert(bid as int, ot);
                }
            }
        }
    }
}

pub fn sum_tierb_body(d0: u64, d1: u64, d2: u64, nb: u32, bid: u32, tid: u32, x: &GlobalIn, s: &Shared, out: &GlobalOut,
                      Tracked(l): Tracked<Launch>) -> (res: (Tracked<Phase>, Tracked<Map<int, OutTok>>))
    requires
        d0 * d1 * d2 <= max_n(),
        nb as int == d0 * d2,
        1 <= nb <= 0x7fff_ffff,
        bid < nb,
        tid < 256,
        x.view().len() == d0 * d1 * d2,
        s.len_spec() == 256,
        out.len_spec() == nb,
        l.tid() == tid,
        l.bid() == bid,
        l.sid() == s.id(),
        l.oid() == out.id(),
        l.bplan() == plan(x.view(), d1 as nat, d2 as nat, bid as int),
        l.gplan() == one_per_block(nb as nat, 256),
    ensures
        res.0@.p() + 1 == plan(x.view(), d1 as nat, d2 as nat, bid as int).nphases,
        body_post(one_per_block(nb as nat, 256), bid as int, tid as int, res.1@, kout(x.view(), d1 as nat, d2 as nat)),
{
    proof {
        lemma2_to64();
        lemma_tree_plan_valid(8, twolevel_leaf(terms(x.view(), d1 as nat, d2 as nat, bid as int / d2 as int,
            bid as int % d2 as int), 8));
        lemma_one_per_block(nb as nat, 256);
    }
    let tracked (ph, m, om) = start(l);
    let kern = SumTierB { d0, d1, d2, nb, bid, x, s, out };
    let (_, ph, om) = run_block(&kern, tid, (), Tracked(ph), Tracked(m), Tracked(om));
    (ph, om)
}

/// Contract link (checked by lint L5): the launch postcondition granted by the grid-composition rule
/// implies the task postcondition for the declared order `TwoLevel(256)`.
pub proof fn launch_meets_spec(x: Seq<f32>, d0: nat, d1: nat, d2: nat, y: Seq<f32>)
    requires
        pre(x, d0, d1, d2),
        launch_post(y, d0 * d2, kout(x, d1, d2)),
    ensures
        post(x, d0, d1, d2, y, Order::TwoLevel { k: 8 }),
{
    assert forall|b: int, j: int| 0 <= b < d0 && 0 <= j < d2 implies #[trigger] cell_ok(x, d1, d2, y, b, j,
        Order::TwoLevel { k: 8 }) by {
        lemma_join2(d2 as int, b, j);
        assert(b * d2 + j < d0 * d2) by (nonlinear_arith) requires 0 <= b < d0, 0 <= j < d2;
        assert(feq(y[b * d2 + j], kout(x, d1, d2)(b * d2 + j)));
    }
}

} // verus!

// ---------------- entry glue (device only; outside Verus; shape checked by lint L2) ----------------
// Contract: x holds d0*d1*d2 and y holds d0*d2 float32 values; they do not alias. Launch: blockDim.x == 256,
// gridDim.x == d0*d2 (1 ..= 2^31 - 1), dynamic shared memory >= 1024 bytes; otherwise the kernel returns
// without writing (all checks are block-uniform).
#[cfg(target_arch = "nvptx64")]
mod entry {
    use super::*;
    use core::arch::{asm, global_asm, nvptx::*};
    global_asm!(".extern .shared .align 16 .b8 dyn_smem[];");

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn sum_dim1_tierb(x: *const f32, y: *mut f32, d0: u64, d1: u64, d2: u64) {
        let (n_in, n_out) = match (d0.checked_mul(d1).and_then(|v| v.checked_mul(d2)), d0.checked_mul(d2)) {
            (Some(a), Some(b)) => (a, b),
            _ => return,
        };
        let nb = _grid_dim_x() as u32;
        if _block_dim_x() != 256 || n_in > 0x100_0000_0000 || n_out < 1 || n_out > 0x7fff_ffff || nb as u64 != n_out {
            return;
        }
        let base: u64;
        asm!("cvta.shared.u64 {0}, dyn_smem;", out(reg64) base);
        let s = Shared::from_raw(base, 256);
        let xi = GlobalIn::from_raw(x as u64, n_in);
        let yo = GlobalOut::from_raw(y as u64, n_out);
        let _ = sum_tierb_body(d0, d1, d2, nb, _block_idx_x() as u32, _thread_idx_x() as u32, &xi, &s, &yo,
                               Tracked::assume_new());
    }

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        unsafe { trap() }
    }
}
