//! L1-023 Softmax — kernel (crate `kernel_l1_023`), Tier A: one thread per row, three passes in registers (row
//! maximum; tiled sum of the shifted exponentials; quotients), no shared memory, no barriers. Declared order:
//! `Blocked(256, Linear, Linear)`. One source: Verus verifies `softmax_body` against `gpu_model`; `kbv build` compiles this file to PTX.
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use spec_l1_023::*;
use vstd::prelude::*;

verus! {

/// The declared order of the row sum: `Blocked(256, Linear, Linear)`.
pub open spec fn sorder() -> Order {
    Order::Blocked { t: 256, inner: Flat::Linear, outer: Flat::Linear }
}

/// Launch output: cell `o` of row `o / d` is its shifted exponential divided by the row's declared-order sum.
pub open spec fn kout(x: Seq<f32>, d: nat) -> spec_fn(int) -> f32 {
    |o: int| {
        let e = exps(row(x, d, o / d as int));
        fdiv(e[o % d as int], reduce(sorder(), e))
    }
}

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
{
    proof {
        lemma_no_shared_valid(bdim as nat);
        lemma_thread_per_row(rows as nat, d as nat, nb as nat, bdim as nat);
    }
    let ghost oid = l.oid();
    let tracked (ph, m, mut om) = start(l);
    assert((bid as int) * (bdim as int) + (tid as int) < 0x8000_0000 * 1024) by (nonlinear_arith)
        requires bid < 0x7fff_ffff, tid < bdim, bdim <= 1024;
    let r: u64 = bid as u64 * bdim as u64 + tid as u64;
    let ghost g = thread_per_row(rows as nat, d as nat, nb as nat, bdim as nat);
    let ghost f = kout(x.view(), d as nat);
    if r < rows && d > 0 {
        proof {
            lemma_idx2_bounds(rows as int, d as int, r as int, 0);
        }
        let base: u64 = r * d;
        let ghost xs = row(x.view(), d as nat, r as int);
        // pass 1: the row maximum
        let mut mx_acc: Option<f32> = None;
        let mut i: u64 = 0;
        proof {
            assert(xs.take(0) =~= Seq::<f32>::empty());
        }
        while i < d
            invariant
                rows * d <= 0x100_0000_0000,
                x.view().len() == rows * d,
                r < rows,
                base == r * d,
                xs == row(x.view(), d as nat, r as int),
                i <= d,
                mx_acc == rmax(xs.take(i as int)),
                i >= 1 ==> mx_acc is Some,
                out_toks(g, oid, bid as int, tid as int, om),
                oid == out.id(),
                ph.p() == 0,
            decreases d - i,
        {
            proof {
                lemma_idx2_bounds(rows as int, d as int, r as int, i as int);
                assert(xs.take(i + 1).drop_last() =~= xs.take(i as int));
            }
            let v = x.read(base + i);
            mx_acc = match mx_acc {
                None => Some(v),
                Some(a) => if f_is_nan(a) { Some(a) } else if f_is_nan(v) || (a < v) { Some(v) } else { Some(a) },
            };
            i = i + 1;
        }
        proof {
            assert(xs.take(d as int) =~= xs);
        }
        let mv: f32 = match mx_acc {
            Some(a) => a,
            None => f_pos_zero(),  // unreachable: the row is not empty
        };
        let ghost es = exps(xs);
        // pass 2: the Blocked(256, Linear, Linear) sum of the shifted exponentials: tiles of 256 consecutive terms,
        // each summed linearly from +0.0, and the tile sums summed linearly from +0.0
        let m: u64 = (d + 255) / 256;
        let ghost v = seg_sums(es, 256, m as nat, Flat::Linear);
        proof {
            assert(m as nat == ntiles(d as nat, 256));
            assert(v.take(0) =~= Seq::<f32>::empty());
        }
        let mut acc: f32 = 0.0f32;
        let mut b: u64 = 0;
        while b < m
            invariant
                rows * d <= 0x100_0000_0000,
                d <= 0x100_0000_0000,
                x.view().len() == rows * d,
                r < rows,
                base == r * d,
                xs == row(x.view(), d as nat, r as int),
                rmax(xs) == Some(mv),
                es == exps(xs),
                m as nat == ntiles(d as nat, 256),
                v == seg_sums(es, 256, m as nat, Flat::Linear),
                b <= m,
                feq(acc, fold_z(v.take(b as int))),
                out_toks(g, oid, bid as int, tid as int, om),
                oid == out.id(),
                ph.p() == 0,
            decreases m - b,
        {
            let lo = bnd_exec(d, 256, b);
            let hi = bnd_exec(d, 256, b + 1);
            let ghost sg = seg(es, 256, b as nat);
            proof {
                assert((b + 1) * 256 == b * 256 + 256);
                assert(lo <= hi);
                assert(sg.take(0) =~= Seq::<f32>::empty());
            }
            let mut tile: f32 = 0.0f32;
            let mut j: u64 = lo;
            while j < hi
                invariant
                    rows * d <= 0x100_0000_0000,
                    x.view().len() == rows * d,
                    r < rows,
                    base == r * d,
                    xs == row(x.view(), d as nat, r as int),
                    rmax(xs) == Some(mv),
                    es == exps(xs),
                    lo <= j <= hi,
                    hi <= d,
                    lo == bnd(d as nat, 256, b as nat),
                    hi == bnd(d as nat, 256, (b + 1) as nat),
                    sg == seg(es, 256, b as nat),
                    feq(tile, fold_z(sg.take(j - lo))),
                decreases hi - j,
            {
                proof {
                    lemma_idx2_bounds(rows as int, d as int, r as int, j as int);
                }
                let a = (x.read(base + j) - mv);
                let e = f_exp(a);
                proof {
                    lemma_feq_congruence(a, fsub(xs[j as int], mv), a, a);
                    assert(sg[j - lo] == es[j as int]);
                    lemma_fold_feq_step_term(tile, e, sg, j - lo);
                }
                tile = (tile + e);
                j = j + 1;
            }
            proof {
                assert(sg.take(hi - lo) =~= sg);
                assert(v[b as int] == flat_reduce(Flat::Linear, sg));
                lemma_fold_feq_step_term(acc, tile, v, b as int);
            }
            acc = (acc + tile);
            b = b + 1;
        }
        proof {
            assert(v.take(m as int) =~= v);
            assert(reduce(sorder(), es) == fold_z(v));
        }
        // pass 3: the quotients
        i = 0;
        proof {
            assert forall|q: int| base <= q < base + d implies om.contains_key(q) && (#[trigger] om[q]).idx() == q
                && om[q].oid() == oid && !om[q].written() by {
                assert((g.own)(bid as int, tid as int, q));
                assert(om.contains_key(q));
                assert(om[q].idx() == q);
            }
        }
        while i < d
            invariant
                rows * d <= 0x100_0000_0000,
                x.view().len() == rows * d,
                out.len_spec() == rows * d,
                r < rows,
                d > 0,
                base == r * d,
                xs == row(x.view(), d as nat, r as int),
                rmax(xs) == Some(mv),
                es == exps(xs),
                feq(acc, reduce(sorder(), es)),
                i <= d,
                oid == out.id(),
                ph.p() == 0,
                forall|q: int| #[trigger] om.contains_key(q) <==> (g.own)(bid as int, tid as int, q),
                r == bid as int * bdim as int + tid as int,
                g == thread_per_row(rows as nat, d as nat, nb as nat, bdim as nat),
                f == kout(x.view(), d as nat),
                forall|q: int| base <= q < base + d ==> om.contains_key(q) && (#[trigger] om[q]).idx() == q && om[q].oid() == oid,
                forall|q: int| base <= q < base + i ==> om.contains_key(q) && (#[trigger] om[q]).written() && feq(om[q].val(), f(q)),
                forall|q: int| base + i <= q < base + d ==> om.contains_key(q) && !(#[trigger] om[q]).written(),
            decreases d - i,
        {
            proof {
                lemma_idx2_bounds(rows as int, d as int, r as int, i as int);
                lemma_join2(d as int, r as int, i as int);
            }
            let a = (x.read(base + i) - mv);
            let e = f_exp(a);
            let v = (e / acc);
            proof {
                lemma_feq_congruence(a, fsub(xs[i as int], mv), a, a);
                lemma_feq_congruence(e, es[i as int], acc, reduce(sorder(), es));
            }
            let o: u64 = base + i;
            assert(r * d <= o < r * d + d);
            assert((g.own)(bid as int, tid as int, o as int));
            assert(om[o as int].idx() == o as int);
            let tracked mut tok = om.tracked_remove(o as int);
            out.write(o, v, Tracked(&mut tok));
            proof {
                om.tracked_insert(o as int, tok);
            }
            i = i + 1;
        }
    }
    assert forall|q: int| (g.own)(bid as int, tid as int, q) implies #[trigger] om.contains_key(q) && om[q].written()
        && feq(om[q].val(), f(q)) by {
        if !(r < rows && d > 0) {
            if r < rows {
                assert(d == 0);
            }
        }
    }
    (Tracked(ph), Tracked(om))
}

/// Contract link (checked by lint L5): the launch postcondition granted by the grid-composition rule
/// implies the task postcondition for the declared order `Blocked(256, Linear, Linear)`.
pub proof fn launch_meets_spec(x: Seq<f32>, rows: nat, d: nat, y: Seq<f32>)
    requires
        pre(x, rows, d),
        launch_post(y, rows * d, kout(x, d)),
    ensures
        post(x, rows, d, y, sorder()),
{
    assert forall|r: int| 0 <= r < rows implies #[trigger] row_ok(row(x, d, r), row(y, d, r), sorder()) by {
        let (xs, ys) = (row(x, d, r), row(y, d, r));
        let es = exps(xs);
        let z = reduce(sorder(), es);
        assert(segs_valid(d, 256, ntiles(d, 256), Flat::Linear));
        assert forall|i: int| 0 <= i < xs.len() implies feq(#[trigger] ys[i], fdiv(es[i], z)) by {
            lemma_idx2_bounds(rows as int, d as int, r, i);
            lemma_join2(d as int, r, i);
            assert(feq(y[r * d + i], kout(x, d)(r * d + i)));
        }
    }
}

} // verus!

// ---------------- entry glue (device only; outside Verus; shape checked by lint L2) ----------------
// Contract: x and y each hold rows*d float32 values and do not alias. Launch: any blockDim.x in 1..=1024 and
// gridDim.x with rows <= gridDim.x * blockDim.x; otherwise the kernel returns without writing.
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
