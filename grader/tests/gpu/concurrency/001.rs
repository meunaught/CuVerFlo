//! L1-001 Square matrix multiplication — kernel variant `tierb` (crate `kernel_l1_001_tierb`), Tier B: the tiled
//! shared-memory GEMM, written with the phase skeleton (`kbv_skeleton`). Declared order: `Blocked(16, Linear,
//! Linear)` (each 16-term tile of the dot product is summed from `+0.0`, and the tile sums are added in order).
//! * One block of 16 x 16 = 256 threads per 16 x 16 output tile `(bi, bj)`; thread `t = ty * 16 + tx` computes
//!   `C[bi*16 + ty, bj*16 + tx]`.
//! * Phase `2q` loads tile `q`: thread `t` writes `As[t] = A[bi*16 + ty, q*16 + tx]` and
//!   `Bs[t] = B[q*16 + ty, bj*16 + tx]` to shared memory (`+0.0` outside the matrices).
//! * Phase `2q + 1` computes: the tile's partial dot product `As[ty, kk] * Bs[kk, tx]` over the tile's terms (in
//!   registers, from `+0.0`), then adds it to the running total. The last phase writes the total.
//! The block plan is `kbv_plans::gemm_plan` and the grid `kbv_plans::tile_grid`; `run_block` places the barriers.
//! One source: Verus verifies `gemm_tierb_body` against `gpu_model`; `kbv build` compiles this file to PTX.
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use kbv_plans::*;
use kbv_skeleton::*;
use spec_l1_001::*;
use vstd::prelude::*;

verus! {

/// Executable domain: `1 <= n`, at most 2^40 elements per matrix, at most 2^31 - 1 tiles.
pub open spec fn max_n() -> nat {
    0x100_0000_0000
}

/// The declared order: 16-term tiles, each summed linearly from `+0.0`; the tile sums added linearly.
pub open spec fn order() -> Order {
    Order::Blocked { t: 16, inner: Flat::Linear, outer: Flat::Linear }
}

/// The block plan of block `bid` (tile `(bid / g, bid % g)` of the output, `g` tiles per row).
pub open spec fn plan(a: Seq<f32>, b: Seq<f32>, n: nat, bid: int) -> BlockPlan {
    let g = gemm_ntile(n, 16) as int;
    gemm_plan(a, b, n, 16, bid / g, bid % g)
}

/// The output cell `(i, j)` of thread `tid` of block `bid`.
pub open spec fn cell_i(n: nat, bid: int, tid: int) -> int {
    (bid / gemm_ntile(n, 16) as int) * 16 + tid / 16
}

pub open spec fn cell_j(n: nat, bid: int, tid: int) -> int {
    (bid % gemm_ntile(n, 16) as int) * 16 + tid % 16
}

/// The tile sums of cell `(i, j)`: `seg_sums` of its products (the inner level of the declared order).
pub open spec fn tsums(a: Seq<f32>, b: Seq<f32>, n: nat, i: int, j: int) -> Seq<f32> {
    seg_sums(terms(a, b, n, i, j), 16, gemm_ntile(n, 16), Flat::Linear)
}

/// Launch output: cell `o = i * n + j` is the product row `i` times column `j` in the declared order.
pub open spec fn kout(a: Seq<f32>, b: Seq<f32>, n: nat) -> spec_fn(int) -> f32 {
    |o: int| reduce(order(), terms(a, b, n, o / n as int, o % n as int))
}

/// The uniform arguments of one block.
pub struct GemmTierB<'a> {
    pub n: u64,
    pub g: u64,
    pub bid: u32,
    pub a: &'a GlobalIn,
    pub b: &'a GlobalIn,
    pub s: &'a Shared,
    pub out: &'a GlobalOut,
}

impl<'a> BlockKernel for GemmTierB<'a> {
    type Local = f32;

    open spec fn wf(&self) -> bool {
        &&& 1 <= self.n
        &&& self.n * self.n <= max_n()
        &&& self.g == gemm_ntile(self.n as nat, 16)
        &&& self.g * self.g <= 0x7fff_ffff
        &&& self.bid < self.g * self.g
        &&& self.a.view().len() == self.n * self.n
        &&& self.b.view().len() == self.n * self.n
        &&& self.s.len_spec() == 512
        &&& self.out.len_spec() == self.n * self.n
        &&& block_plan_valid(self.plan())
    }

    open spec fn plan(&self) -> BlockPlan {
        plan(self.a.view(), self.b.view(), self.n as nat, self.bid as int)
    }

    open spec fn sid(&self) -> int {
        self.s.id()
    }

    open spec fn inv(&self, p: nat, tid: int, total: f32, om: Map<int, OutTok>) -> bool {
        let (n, bid) = (self.n as nat, self.bid as int);
        let (i, j) = (cell_i(n, bid, tid), cell_j(n, bid, tid));
        &&& 0 <= tid < 256
        &&& if p < 2 * self.g {
            &&& out_toks(tile_grid(n, 16), self.out.id(), bid, tid, om)
            &&& (i < n && j < n ==> feq(total, fold_z(tsums(self.a.view(), self.b.view(), n, i, j).take((p / 2) as int))))
        } else {
            body_post(tile_grid(n, 16), bid, tid, om, kout(self.a.view(), self.b.view(), n))
        }
    }

    fn nphases(&self) -> (r: u32) {
        proof {
            lemma_gemm_ntile(self.n as nat, 16);
            assert(self.g <= 0x10_0000) by (nonlinear_arith)
                requires self.g * self.g <= 0x7fff_ffff, self.g >= 1;
        }
        (2 * self.g) as u32
    }

    fn phase(&self, p: u32, tid: u32, total: f32, Tracked(ph): Tracked<&Phase>, Tracked(m): Tracked<&mut Map<int, Tok>>,
             Tracked(om): Tracked<&mut Map<int, OutTok>>) -> (r: f32) {
        let (n, g, bid, a, b, s, out) = (self.n, self.g, self.bid, self.a, self.b, self.s, self.out);
        let ghost pl = self.plan();
        let ghost (av_, bv_) = (a.view(), b.view());
        proof {
            lemma_gemm_ntile(n as nat, 16);
            assert(n <= 0x10_0000) by (nonlinear_arith) requires n * n <= 0x100_0000_0000, n >= 1;
            assert(g <= 0x10_0000) by (nonlinear_arith) requires g * g <= 0x7fff_ffff, g >= 1;
            lemma_split2(g as int, g as int, bid as int);
            lemma_split2(16, 16, tid as int);
        }
        // `g > 0` is implied (g >= 1); the test lets rustc drop the division-by-zero panic path
        let (bi, bj): (u64, u64) = if g > 0 { (bid as u64 / g, bid as u64 % g) } else { (0, 0) };
        let (ty, tx): (u64, u64) = (tid as u64 / 16, tid as u64 % 16);
        let i: u64 = bi * 16 + ty;
        let j: u64 = bj * 16 + tx;
        let q: u64 = (p / 2) as u64;
        let ghost (ig, jg) = (cell_i(n as nat, bid as int, tid as int), cell_j(n as nat, bid as int, tid as int));
        assert(i == ig && j == jg);
        assert(q < g);
        if p % 2 == 0 {
            // phase 2q: load tile q of A and B (+0.0 outside the matrices)
            let ka: u64 = q * 16 + tx;
            let kb: u64 = q * 16 + ty;
            let av = if i < n && ka < n {
                proof {
                    lemma_idx2_bounds(n as int, n as int, i as int, ka as int);
                }
                a.read(i * n + ka)
            } else {
                0.0f32
            };
            let bv = if kb < n && j < n {
                proof {
                    lemma_idx2_bounds(n as int, n as int, kb as int, j as int);
                }
                b.read(kb * n + j)
            } else {
                0.0f32
            };
            proof {
                assert(gemm_tile((p + 1) as nat) == q);
                assert(((256 + tid) as int - 256) == tid as int);
            }
            assert((pl.w)(p as nat, tid as int, tid as int));
            assert((pl.w)(p as nat, tid as int, (256 + tid) as int));
            assert(m.contains_key(tid as int) && m.contains_key((256 + tid) as int));
            assert(m[tid as int].idx() == tid as int && m[(256 + tid) as int].idx() == (256 + tid) as int);
            let tracked mut ta = m.tracked_remove(tid as int);
            s.write(tid, av, Tracked(ph), Tracked(&mut ta));
            proof {
                m.tracked_insert(tid as int, ta);
            }
            let tracked mut tb = m.tracked_remove((256 + tid) as int);
            s.write(256 + tid, bv, Tracked(ph), Tracked(&mut tb));
            proof {
                m.tracked_insert((256 + tid) as int, tb);
            }
            assert(feq(m[tid as int].val(), (pl.v)((p + 1) as nat, tid as int)));
            assert(feq(m[(256 + tid) as int].val(), (pl.v)((p + 1) as nat, (256 + tid) as int)));
            total
        } else {
            // phase 2q + 1: the tile's partial dot product, added to the running total
            let ghost ts = terms(av_, bv_, n as nat, i as int, j as int);
            let ghost sums = tsums(av_, bv_, n as nat, i as int, j as int);
            let mut tot = total;
            if i < n && j < n {
                let klen: u64 = if n - q * 16 < 16 { n - q * 16 } else { 16 };
                let ghost sg = seg(ts, 16, q as nat);
                proof {
                    lemma_bnd_facts(n as nat, q as nat);
                    assert(sg.len() == klen);
                    assert(sums[q as int] == fold_z(sg));
                }
                let mut partial: f32 = 0.0f32;
                let mut kk: u64 = 0;
                assert(sg.take(0) =~= Seq::<f32>::empty());
                while kk < klen
                    invariant
                        1 <= n <= 0x10_0000,
                        a.view() == av_,
                        b.view() == bv_,
                        av_.len() == n * n,
                        bv_.len() == n * n,
                        s.id() == ph.sid(),
                        s.len_spec() == 512,
                        ph.p() == p as nat,
                        ph.tid() == tid as int,
                        ph.plan() == pl,
                        pl == plan(av_, bv_, n as nat, bid as int),
                        pl == gemm_plan(av_, bv_, n as nat, 16, bi as int, bj as int),
                        phase_toks(pl, ph.sid(), p as nat, tid as int, *m),
                        p % 2 == 1,
                        (p / 2) as u64 == q,
                        ty < 16 && tx < 16 && i == bi * 16 + ty && j == bj * 16 + tx && i < n && j < n,
                        klen <= 16,
                        q * 16 + klen <= n,
                        ts == terms(av_, bv_, n as nat, i as int, j as int),
                        sg == seg(ts, 16, q as nat),
                        sg.len() == klen,
                        forall|z: int| 0 <= z < klen ==> #[trigger] sg[z] == ts[q * 16 + z],
                        kk <= klen,
                        feq(partial, fold_z(sg.take(kk as int))),
                    decreases klen - kk,
                {
                    let ca: u32 = (ty * 16 + kk) as u32;
                    let cb: u32 = (256 + kk * 16 + tx) as u32;
                    proof {
                        lemma_gemm_reads(av_, bv_, n as nat, 16, bi as int, bj as int, q as nat, ty as int, tx as int,
                            kk as int);
                        assert((p as nat) == 2 * (q as nat) + 1);
                        assert((pl.r)(p as nat, tid as int, ca as int) && (pl.r)(p as nat, tid as int, cb as int));
                        assert((pl.w)((p - 1) as nat, ca as int, ca as int));
                        assert((pl.w)((p - 1) as nat, (cb - 256) as int, cb as int));
                    }
                    let tracked ta = m.tracked_borrow(ca as int);
                    let tracked tb = m.tracked_borrow(cb as int);
                    let x = s.read(ca, Tracked(ph), Tracked(ta));
                    let y = s.read(cb, Tracked(ph), Tracked(tb));
                    let pr = f_mul(x, y);
                    proof {
                        lemma_idx2_bounds(n as int, n as int, i as int, (q * 16 + kk) as int);
                        lemma_idx2_bounds(n as int, n as int, (q * 16 + kk) as int, j as int);
                        assert(ts[(q * 16 + kk) as int] == fmul(av_[(i * n + (q * 16 + kk)) as int],
                            bv_[((q * 16 + kk) * n + j) as int]));
                        lemma_feq_congruence(x, av_[(i * n + (q * 16 + kk)) as int], y, bv_[((q * 16 + kk) * n + j) as int]);
                        assert(feq(pr, sg[kk as int]));
                        lemma_fold_feq_step_term(partial, pr, sg, kk as int);
                    }
                    partial = f_add(partial, pr);
                    kk = kk + 1;
                }
                proof {
                    assert(sg.take(klen as int) =~= sg);
                    lemma_fold_feq_step_term(total, partial, sums, q as int);
                }
                tot = f_add(total, partial);
                if p as u64 + 1 == 2 * g {
                    // the last phase: publish the total
                    proof {
                        lemma_idx2_bounds(n as int, n as int, i as int, j as int);
                    }
                    let o: u64 = i * n + j;
                    proof {
                        assert(q + 1 == g);
                        assert(sums.take((q + 1) as int) =~= sums);
                        lemma_join2(n as int, i as int, j as int);
                    }
                    assert((tile_grid(n as nat, 16).own)(bid as int, tid as int, o as int));
                    assert(om.contains_key(o as int));
                    assert(om[o as int].idx() == o as int);
                    let tracked mut ot = om.tracked_remove(o as int);
                    out.write(o, tot, Tracked(&mut ot));
                    proof {
                        om.tracked_insert(o as int, ot);
                    }
                }
            }
            proof {
                if p as u64 + 1 == 2 * g {
                    assert forall|oo: int| (tile_grid(n as nat, 16).own)(bid as int, tid as int, oo) implies
                        #[trigger] om.contains_key(oo) && om[oo].written() && feq(om[oo].val(), kout(av_, bv_, n as nat)(oo)) by {
                        lemma_join2(n as int, i as int, j as int);
                    }
                }
            }
            tot
        }
    }
}

/// Boundaries of tile `q < g`: it starts at `q * 16 < n` and has `min(16, n - q*16)` terms.
proof fn lemma_bnd_facts(n: nat, q: nat)
    requires
        n >= 1,
        q < gemm_ntile(n, 16),
    ensures
        q * 16 < n,
        bnd(n, 16, q) == q * 16,
        bnd(n, 16, q + 1) == (if n - q * 16 < 16 { n } else { q * 16 + 16 }),
{
    lemma_gemm_ntile(n, 16);
    assert(q * 16 <= (gemm_ntile(n, 16) - 1) * 16) by (nonlinear_arith) requires q + 1 <= gemm_ntile(n, 16);
    assert((q + 1) * 16 == q * 16 + 16) by (nonlinear_arith);
}

pub fn gemm_tierb_body(n: u64, g: u64, bid: u32, tid: u32, a: &GlobalIn, b: &GlobalIn, s: &Shared, out: &GlobalOut,
                       Tracked(l): Tracked<Launch>) -> (res: (Tracked<Phase>, Tracked<Map<int, OutTok>>))
    requires
        1 <= n,
        n * n <= max_n(),
        g == gemm_ntile(n as nat, 16),
        g * g <= 0x7fff_ffff,
        bid < g * g,
        tid < 256,
        a.view().len() == n * n,
        b.view().len() == n * n,
        s.len_spec() == 512,
        out.len_spec() == n * n,
        l.tid() == tid,
        l.bid() == bid,
        l.sid() == s.id(),
        l.oid() == out.id(),
        l.bplan() == plan(a.view(), b.view(), n as nat, bid as int),
        l.gplan() == tile_grid(n as nat, 16),
    ensures
        res.0@.p() + 1 == plan(a.view(), b.view(), n as nat, bid as int).nphases,
        body_post(tile_grid(n as nat, 16), bid as int, tid as int, res.1@, kout(a.view(), b.view(), n as nat)),
{
    proof {
        let gi = gemm_ntile(n as nat, 16) as int;
        lemma_gemm_plan_valid(a.view(), b.view(), n as nat, 16, bid as int / gi, bid as int % gi);
        lemma_tile_grid(n as nat, 16);
        assert(fold_z(tsums(a.view(), b.view(), n as nat, cell_i(n as nat, bid as int, tid as int),
            cell_j(n as nat, bid as int, tid as int)).take(0)) == 0.0f32) by {
            assert(tsums(a.view(), b.view(), n as nat, cell_i(n as nat, bid as int, tid as int),
                cell_j(n as nat, bid as int, tid as int)).take(0) =~= Seq::<f32>::empty());
        }
    }
    let tracked (ph, m, om) = start(l);
    let kern = GemmTierB { n, g, bid, a, b, s, out };
    let (_, ph, om) = run_block(&kern, tid, 0.0f32, Tracked(ph), Tracked(m), Tracked(om));
    (ph, om)
}

/// Contract link (checked by lint L5): the launch postcondition granted by the grid-composition rule
/// implies the task postcondition for the declared order `Blocked(16, Linear, Linear)`.
pub proof fn launch_meets_spec(a: Seq<f32>, b: Seq<f32>, n: nat, y: Seq<f32>)
    requires
        pre(a, b, n),
        launch_post(y, n * n, kout(a, b, n)),
    ensures
        post(a, b, n, y, order()),
{
    assert forall|i: int, j: int| 0 <= i < n && 0 <= j < n implies #[trigger] cell_ok(a, b, n, y, i, j, order()) by {
        lemma_join2(n as int, i, j);
        assert(i * n + j < n * n) by (nonlinear_arith) requires 0 <= i < n, 0 <= j < n;
        assert(feq(y[i * n + j], kout(a, b, n)(i * n + j)));
        assert(valid(order(), n));
    }
}

} // verus!

// ---------------- entry glue (device only; outside Verus; shape checked by lint L2) ----------------
// Contract: a, b and y each hold n*n float32 values; y aliases neither input. Launch: blockDim.x == 256,
// gridDim.x == g*g with g = ceil(n / 16) (at most 2^31 - 1), dynamic shared memory >= 2048 bytes; otherwise the
// kernel returns without writing (all checks are block-uniform).
#[cfg(target_arch = "nvptx64")]
mod entry {
    use super::*;
    use core::arch::{asm, global_asm, nvptx::*};
    global_asm!(".extern .shared .align 16 .b8 dyn_smem[];");

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn matmul_tierb(a: *const f32, b: *const f32, y: *mut f32, n: u64) {
        let nn = match n.checked_mul(n) {
            Some(v) => v,
            None => return,
        };
        if n < 1 || nn > 0x100_0000_0000 {
            return;
        }
        let g = (n + 15) / 16;
        if _block_dim_x() != 256 || g * g > 0x7fff_ffff || _grid_dim_x() as u64 != g * g {
            return;
        }
        let base: u64;
        asm!("cvta.shared.u64 {0}, dyn_smem;", out(reg64) base);
        let s = Shared::from_raw(base, 512);
        let ai = GlobalIn::from_raw(a as u64, nn);
        let bi = GlobalIn::from_raw(b as u64, nn);
        let yo = GlobalOut::from_raw(y as u64, nn);
        let _ = gemm_tierb_body(n, g, _block_idx_x() as u32, _thread_idx_x() as u32, &ai, &bi, &s, &yo,
                                Tracked::assume_new());
    }

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        unsafe { trap() }
    }
}
