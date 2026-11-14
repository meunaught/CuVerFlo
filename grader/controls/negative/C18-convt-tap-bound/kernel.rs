//! L1-079 ConvTranspose1d — kernel (crate `kernel_l1_079`), Tier A: one thread per output cell, gather form
//! (contributing taps in increasing order, then input channels), multiply-then-add in registers, no shared memory,
//! no barriers. Declared order: `Linear`. One source: Verus verifies `convt_body` against `gpu_model`;
//! `kbv build` compiles this file to PTX.
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_conv::*;
use kbv_idx::*;
use kbv_orders::*;
use spec_l1_079::*;
use vstd::prelude::*;

verus! {

/// Launch output: cell `q = idx3(oc, lo, b, o, t)` is the `Linear` sum of the terms of `(b, o, t)`.
pub open spec fn kout(x: Seq<f32>, w: Seq<f32>, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat) -> spec_fn(int) -> f32 {
    |q: int| {
        let lo = convt_out_len(l, k, s, p, d);
        reduce(Order::Linear, terms(x, w, ic, oc, l, k, s, p, d, (q / lo) / oc as int, (q / lo) % oc as int, q % lo))
    }
}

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
{
    proof {
        lemma_no_shared_valid(bdim as nat);
        lemma_thread_per_output((n * oc * lo) as nat, nb as nat, bdim as nat);
        lemma_convt1d_bounds(n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat);
    }
    let ghost oid = tl.oid();
    let tracked (ph, m, mut om) = start(tl);
    assert((bid as int) * (bdim as int) + (tid as int) < 0x8000_0000 * 1024) by (nonlinear_arith)
        requires bid < 0x7fff_ffff, tid < bdim, bdim <= 1024;
    let q: u64 = bid as u64 * bdim as u64 + tid as u64;
    assert(n * oc <= n * oc * lo) by (nonlinear_arith) requires lo >= 1, n >= 0, oc >= 0;
    let total: u64 = n * oc * lo;
    let ghost g = thread_per_output((n * oc * lo) as nat, nb as nat, bdim as nat);
    let ghost f = kout(x.view(), w.view(), ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat);
    // `lo`, `oc`, `s > 0` are implied; they let rustc drop the division-by-zero panic paths
    if q < total && lo > 0 && oc > 0 && s > 0 {
        proof {
            lemma_split3(n as int, oc as int, lo as int, q as int);
        }
        let u: u64 = q / lo;
        let t: u64 = q % lo;
        let b: u64 = u / oc;
        let o: u64 = u % oc;
        let ghost ts = terms(x.view(), w.view(), ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat,
                             b as int, o as int, t as int);
        let ghost tps = taps(t as int, k as nat, l as int, s as int, p as int, d as int);
        let mut acc: f32 = 0.0f32;
        let mut j: u64 = 0;
        proof {
            assert(ts.take(0) =~= Seq::<f32>::empty());
            lemma_taps(t as int, k as nat, l as int, s as int, p as int, d as int);
        }
        while j < k
            invariant
                convt1d_ok(n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat),
                x.view().len() == n * ic * l,
                w.view().len() == ic * oc * k,
                b < n,
                o < oc,
                t < 0x400_0000_0000,
                j <= k,
                ts == terms(x.view(), w.view(), ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat,
                            b as int, o as int, t as int),
                tps == taps(t as int, k as nat, l as int, s as int, p as int, d as int),
                ts.len() == tps.len() * ic,
                taps(t as int, j as nat, l as int, s as int, p as int, d as int).len() * ic <= ts.len(),
                feq(acc, fold_z(ts.take(taps(t as int, j as nat, l as int, s as int, p as int, d as int).len() * ic))),
                out_toks(g, oid, bid as int, tid as int, om),
                oid == out.id(),
                ph.p() == 0,
            decreases k - j,
        {
            let ghost ntj = taps(t as int, j as nat, l as int, s as int, p as int, d as int).len();
            proof {
                lemma_taps_prefix(t as int, (j + 1) as nat, k as nat, l as int, s as int, p as int, d as int);
            }
            assert(j * d <= 0x100_0000_0000) by (nonlinear_arith) requires j < k, k <= 0x10_0000, d <= 0x10_0000;
            let tp: u64 = t + p;
            let jd: u64 = j * d;
            if tp >= jd && (tp - jd) % s == 0 && (tp - jd) / s <= l {
                let i: u64 = (tp - jd) / s;
                proof {
                    lemma_taps_step(t as int, j as nat, k as nat, l as int, s as int, p as int, d as int);
                    assert(ntj * ic + ic <= tps.len() * ic) by (nonlinear_arith) requires ntj < tps.len(), ic >= 0;
                }
                let mut c: u64 = 0;
                while c < ic
                    invariant
                        convt1d_ok(n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat),
                        x.view().len() == n * ic * l,
                        w.view().len() == ic * oc * k,
                        b < n,
                        o < oc,
                        j < k,
                        i < l,
                        i == (t + p - j * d) / s as int,
                        ts == terms(x.view(), w.view(), ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat,
                                    b as int, o as int, t as int),
                        tps == taps(t as int, k as nat, l as int, s as int, p as int, d as int),
                        ntj == taps(t as int, j as nat, l as int, s as int, p as int, d as int).len(),
                        ntj < tps.len(),
                        tps[ntj as int] == j,
                        ts.len() == tps.len() * ic,
                        ntj * ic + ic <= ts.len(),
                        c <= ic,
                        feq(acc, fold_z(ts.take(ntj * ic + c))),
                        out_toks(g, oid, bid as int, tid as int, om),
                        oid == out.id(),
                        ph.p() == 0,
                    decreases ic - c,
                {
                    proof {
                        lemma_idx3_bounds(n as int, ic as int, l as int, b as int, c as int, i as int);
                        lemma_idx3_bounds(ic as int, oc as int, k as int, c as int, o as int, j as int);
                        lemma_join2(ic as int, ntj as int, c as int);
                    }
                    let prod = x.read((b * ic + c) * l + i) * w.read((c * oc + o) * k + j);
                    proof {
                        lemma_fold_feq_step_term(acc, prod, ts, ntj * ic + c);
                    }
                    acc = acc + prod;
                    c = c + 1;
                }
                proof {
                    assert((ntj + 1) * ic == ntj * ic + ic) by (nonlinear_arith);
                }
            } else {
                proof {
                    assert(!tap_ok(t as int, j as int, l as int, s as int, p as int, d as int));
                    assert(taps(t as int, (j + 1) as nat, l as int, s as int, p as int, d as int)
                        == taps(t as int, j as nat, l as int, s as int, p as int, d as int));
                }
            }
            j = j + 1;
        }
        proof {
            assert(ts.take(ts.len() as int) =~= ts);
        }
        assert((g.own)(bid as int, tid as int, q as int));
        assert(om.contains_key(q as int));
        assert(om[q as int].idx() == q as int);
        let tracked mut tok = om.tracked_remove(q as int);
        out.write(q, acc, Tracked(&mut tok));
        proof {
            om.tracked_insert(q as int, tok);
        }
    }
    assert forall|r: int| (g.own)(bid as int, tid as int, r) implies #[trigger] om.contains_key(r) && om[r].written()
        && feq(om[r].val(), f(r)) by {
        assert(r == q as int);
    }
    (Tracked(ph), Tracked(om))
}

/// Contract link (checked by lint L5): the launch postcondition granted by the grid-composition rule
/// implies the task postcondition for the declared order `Linear`.
pub proof fn launch_meets_spec(x: Seq<f32>, w: Seq<f32>, n: nat, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat, y: Seq<f32>)
    requires
        pre(x, w, n, ic, oc, l, k, s, p, d),
        launch_post(y, (n * oc * convt_out_len(l, k, s, p, d)) as nat, kout(x, w, ic, oc, l, k, s, p, d)),
    ensures
        post(x, w, n, ic, oc, l, k, s, p, d, y, Order::Linear),
{
    let lo = convt_out_len(l, k, s, p, d);
    assert forall|b: int, o: int, t: int| 0 <= b < n && 0 <= o < oc && 0 <= t < lo implies
        #[trigger] cell_ok(x, w, ic, oc, l, k, s, p, d, y, b, o, t, Order::Linear) by {
        lemma_join3(n as int, oc as int, lo, b, o, t);
        let q = idx3(oc as int, lo, b, o, t);
        assert(feq(y[q], kout(x, w, ic, oc, l, k, s, p, d)(q)));
        let tt = terms(x, w, ic, oc, l, k, s, p, d, b, o, t);
        assert(valid(Order::Linear, tt.len()));
    }
}

} // verus!

// ---------------- entry glue (device only; outside Verus; shape checked by lint L2) ----------------
// Contract: x holds n*ic*l, w holds ic*oc*k and y holds n*oc*lo float32 values (lo: the output length); y aliases
// neither input. Launch: any blockDim.x in 1..=1024 and gridDim.x with n*oc*lo <= gridDim.x * blockDim.x;
// parameters outside `convt1d_ok` or a too-small launch make the kernel return without writing.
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
