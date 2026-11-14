//! Template: cooperative block reduction written with the phase skeleton (`kbv_skeleton`, docs/04 §4.6).
//! Same plans, lemmas and phases as `block_reduce.rs`; the phases are methods of a `BlockKernel` and
//! the generic `run_block` places the barriers, so barrier uniformity holds by construction (no lint L4).
//!
//! out[b] = strided-tree sum, in the declared order, of x[b*B .. b*B+B), with B = 2^k threads per block.
//! One source: Verus verifies `block_sum_body` against `gpu_model`, and `kbv build` compiles the same
//! file to PTX; the barrier is the model's executable `sync_threads` (emits `bar.sync 0`).
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use vstd::prelude::*;
use vstd::arithmetic::power2::*;
use gpu_model::*;
use kbv_orders::*;
use kbv_plans::*;
use kbv_skeleton::*;

verus! {

pub open spec fn xb(x: Seq<f32>, k: nat, b: int, c: int) -> f32 { x[b * pow2(k) + c] }

/// The leaves of block `b`: its slice `x[b*B .. b*B+B)`.
pub open spec fn leaves(x: Seq<f32>, k: nat, b: int) -> spec_fn(int) -> f32 { |c: int| xb(x, k, b, c) }

/// The block plan is the standard strided-tree plan of `kbv_plans` over these leaves.
pub open spec fn bplan(k: nat, b: int, x: Seq<f32>) -> BlockPlan { tree_plan(k, leaves(x, k, b)) }
pub open spec fn gplan(k: nat, nb: nat) -> GridPlan { one_per_block(nb, pow2(k)) }

/// Launch output: out[b] is the declared-order tree sum of block b.
pub open spec fn out_fn(k: nat, x: Seq<f32>) -> spec_fn(int) -> f32 { |o: int| tree_val(k, leaves(x, k, o), k + 1, 0) }

/// The kernel's uniform arguments (the same in every thread of the block).
pub struct BlockSum<'a> {
    pub k: u32,
    pub bid: u32,
    pub nb: u32,
    pub x: &'a GlobalIn,
    pub s: &'a Shared,
    pub out: &'a GlobalOut,
}

impl<'a> BlockKernel for BlockSum<'a> {
    type Local = ();

    open spec fn wf(&self) -> bool {
        &&& 1 <= self.k <= 10 && self.bid < self.nb && self.nb <= 0x7fff_ffff
        &&& self.x.view().len() == self.nb * pow2(self.k as nat) && self.s.len_spec() == pow2(self.k as nat)
        &&& self.out.len_spec() == self.nb
        &&& block_plan_valid(self.plan())
    }

    open spec fn plan(&self) -> BlockPlan {
        bplan(self.k as nat, self.bid as int, self.x.view())
    }

    open spec fn sid(&self) -> int {
        self.s.id()
    }

    open spec fn inv(&self, p: nat, tid: int, local: (), om: Map<int, OutTok>) -> bool {
        &&& 0 <= tid < pow2(self.k as nat)
        &&& if p <= self.k + 1 {
            out_toks(gplan(self.k as nat, self.nb as nat), self.out.id(), self.bid as int, tid, om)
        } else {
            body_post(gplan(self.k as nat, self.nb as nat), self.bid as int, tid, om, out_fn(self.k as nat, self.x.view()))
        }
    }

    fn nphases(&self) -> (n: u32) {
        self.k + 2
    }

    fn phase(&self, p: u32, tid: u32, local: (), Tracked(ph): Tracked<&Phase>, Tracked(m): Tracked<&mut Map<int, Tok>>,
             Tracked(om): Tracked<&mut Map<int, OutTok>>) -> (r: ()) {
        let (k, bid, nb, x, s, out) = (self.k, self.bid, self.nb, self.x, self.s, self.out);
        let ghost kk = k as nat;
        let ghost pl = self.plan();
        proof {
            lemma_pow2_pos(kk);
            lemma2_to64();
            if kk < 10 {
                lemma_pow2_strictly_increases(kk, 10);
            }
        }
        if p == 0 {
            // phase 0: s[t] = x[b*B + t]
            let bdim: u32 = 1u32 << k;
            proof {
                vstd::bits::lemma_u32_shl_is_mul(1, k);
            }
            assert((bid as int) * pow2(kk) + (tid as int) < (nb as int) * pow2(kk)) by (nonlinear_arith)
                requires bid < nb, tid < pow2(kk);
            assert((bid as int) * pow2(kk) <= 0x7fff_ffff * 1024) by (nonlinear_arith)
                requires bid < 0x7fff_ffff, pow2(kk) <= 1024;
            let gi: u64 = bid as u64 * bdim as u64 + tid as u64;
            let xv0 = x.read(gi);
            assert((pl.w)(0, tid as int, tid as int));
            assert(m.contains_key(tid as int));
            assert(m[tid as int].idx() == tid as int);
            let tracked mut tk = m.tracked_remove(tid as int);
            s.write(tid, xv0, Tracked(ph), Tracked(&mut tk));
            proof {
                m.tracked_insert(tid as int, tk);
            }
            assert(feq(m[tid as int].val(), (pl.v)(1, tid as int)));
        } else if p <= k {
            // phases 1..k: s[t] = s[t] + s[t + st] for t < st = 2^(k-p)
            let st: u32 = 1u32 << (k - p);
            proof {
                if kk - p < 10 {
                    lemma_pow2_strictly_increases((kk - p) as nat, 10);
                }
                vstd::bits::lemma_u32_shl_is_mul(1, (k - p) as u32);
            }
            if tid < st {
                proof {
                    lemma_stride_le(kk, p as nat);
                }
                assert((pl.w)(p as nat, tid as int, tid as int));
                assert((pl.r)(p as nat, tid as int, (tid + st) as int));
                assert(m.contains_key(tid as int) && m.contains_key((tid + st) as int));
                assert(m[tid as int].idx() == tid as int);
                assert(m[(tid + st) as int].idx() == (tid + st) as int);
                assert((pl.w)(0, tid as int, tid as int) && (pl.w)(0, (tid + st) as int, (tid + st) as int));
                let tracked mut ta = m.tracked_remove(tid as int);
                let tracked tb = m.tracked_remove((tid + st) as int);
                let a = s.read(tid, Tracked(ph), Tracked(&ta));
                let b = s.read(tid + st, Tracked(ph), Tracked(&tb));
                let sum = a + b;
                proof {
                    lemma_feq_congruence(a, (pl.v)(p as nat, tid as int), b, (pl.v)(p as nat, (tid + st) as int));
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
            // phase k+1: thread 0 publishes s[0]
            if tid == 0 {
                assert((pl.r)((k + 1) as nat, 0, 0));
                assert((pl.w)(0, 0, 0));
                assert(m.contains_key(0));
                assert(m[0].idx() == 0);
                let tracked t0 = m.tracked_remove(0);
                let v = s.read(0, Tracked(ph), Tracked(&t0));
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

pub fn block_sum_skel_body(k: u32, bid: u32, tid: u32, nb: u32, x: &GlobalIn, s: &Shared, out: &GlobalOut,
                           Tracked(l): Tracked<Launch>) -> (res: (Tracked<Phase>, Tracked<Map<int, OutTok>>))
    requires
        1 <= k <= 10,
        tid < pow2(k as nat),
        bid < nb,
        nb <= 0x7fff_ffff,
        x.view().len() == nb * pow2(k as nat),
        s.len_spec() == pow2(k as nat),
        out.len_spec() == nb,
        l.tid() == tid,
        l.bid() == bid,
        l.sid() == s.id(),
        l.oid() == out.id(),
        l.bplan() == bplan(k as nat, bid as int, x.view()),
        l.gplan() == gplan(k as nat, nb as nat),
    ensures
        res.0@.p() + 1 == bplan(k as nat, bid as int, x.view()).nphases,
        body_post(gplan(k as nat, nb as nat), bid as int, tid as int, res.1@, out_fn(k as nat, x.view())),
{
    proof {
        lemma_tree_plan_valid(k as nat, leaves(x.view(), k as nat, bid as int));
        lemma_pow2_pos(k as nat);
        lemma_one_per_block(nb as nat, pow2(k as nat));
    }
    let tracked (ph, m, om) = start(l);
    let kern = BlockSum { k, bid, nb, x, s, out };
    let (_, ph, om) = run_block(&kern, tid, (), Tracked(ph), Tracked(m), Tracked(om));
    (ph, om)
}

} // verus!

// ---------------- entry glue (device only; outside Verus; shape checked by lint L2) ----------------
// Contract (checked at runtime where cheap): blockDim.x == 2^k, gridDim.x == nb, dynamic shared
// memory >= 2^k * 4 bytes, x has nb*2^k elements, out has nb elements, x and out do not alias.
#[cfg(target_arch = "nvptx64")]
mod entry {
    use super::*;
    use core::arch::{asm, global_asm, nvptx::*};
    global_asm!(".extern .shared .align 16 .b8 dyn_smem[];");

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn block_sum_skel(x: *const f32, out: *mut f32, k: u32, nb: u32) {
        if k < 1 || k > 10 || nb > 0x7fff_ffff { return; }                       // block-uniform checks
        let b = 1u32 << k;
        if _block_dim_x() as u32 != b || _grid_dim_x() as u32 != nb { return; }  // block-uniform checks
        let base: u64;
        asm!("cvta.shared.u64 {0}, dyn_smem;", out(reg64) base);
        let s = Shared::from_raw(base, b);
        let xi = GlobalIn::from_raw(x as u64, nb as u64 * b as u64);
        let o = GlobalOut::from_raw(out as u64, nb as u64);
        let _ = block_sum_skel_body(k, _block_idx_x() as u32, _thread_idx_x() as u32, nb, &xi, &s, &o, Tracked::assume_new());
    }

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! { unsafe { trap() } }
}

#[cfg(not(target_arch = "nvptx64"))]
fn main() {}
