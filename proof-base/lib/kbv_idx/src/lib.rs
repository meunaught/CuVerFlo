//! `kbv_idx` — index arithmetic and standard grid ownership plans (docs/06-construction-workflow.md §6).
//! Verified code; not trusted.
//!
//! * `thread_per_output`: thread `t` of block `b` owns output `b * bdim + t` (if it exists); proved valid
//!   (disjoint) and covering for every launch with `n <= nb * bdim`.
//! * Row-major 3-D linearisation `(b * d1 + k) * d2 + j` of `[d0, d1, d2]`: bounds, the step along axis 1,
//!   and the div/mod decomposition of a flattened `[d0, d2]` index.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Thread `t` of block `b` owns output `b * bdim + t` when it is `< n`.
pub open spec fn thread_per_output(n: nat, nb: nat, bdim: nat) -> GridPlan {
    GridPlan { nblocks: nb, nthreads: bdim, nout: n, own: |b: int, t: int, o: int| o == b * bdim + t && o < n }
}

pub proof fn lemma_thread_per_output(n: nat, nb: nat, bdim: nat)
    requires
        bdim >= 1,
        n <= nb * bdim,
    ensures
        grid_plan_valid(thread_per_output(n, nb, bdim)),
        grid_plan_covers(thread_per_output(n, nb, bdim)),
{
    let g = thread_per_output(n, nb, bdim);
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
        lemma_fundamental_div_mod(o, bdim as int);
        lemma_mod_bound(o, bdim as int);
        assert(0 <= b) by (nonlinear_arith) requires o >= 0, bdim >= 1, b == o / bdim as int;
        if b >= nb {
            assert(b * bdim >= nb * bdim) by (nonlinear_arith) requires b >= nb, bdim >= 1;
        }
        assert((g.own)(b, t, o));
    }
}

/// Thread `t` of block `b` owns the whole row `r = b * bdim + t` of a `[rows, d]` output: cells
/// `r * d .. r * d + d` (if the row exists).
pub open spec fn thread_per_row(rows: nat, d: nat, nb: nat, bdim: nat) -> GridPlan {
    GridPlan {
        nblocks: nb,
        nthreads: bdim,
        nout: rows * d,
        own: |b: int, t: int, o: int| (b * bdim + t) * d <= o < (b * bdim + t) * d + d && b * bdim + t < rows,
    }
}

pub proof fn lemma_thread_per_row(rows: nat, d: nat, nb: nat, bdim: nat)
    requires
        bdim >= 1,
        rows <= nb * bdim,
    ensures
        grid_plan_valid(thread_per_row(rows, d, nb, bdim)),
        grid_plan_covers(thread_per_row(rows, d, nb, bdim)),
{
    let g = thread_per_row(rows, d, nb, bdim);
    let tp = thread_per_output(rows, nb, bdim);
    lemma_thread_per_output(rows, nb, bdim);
    assert forall|b: int, t: int, o: int| 0 <= b < g.nblocks && 0 <= t < g.nthreads && #[trigger] (g.own)(b, t, o)
        implies 0 <= o < g.nout by {
        let r = b * bdim + t;
        assert(0 <= r) by (nonlinear_arith) requires r == b * bdim + t, 0 <= b, 0 <= t, bdim >= 1;
        assert(0 <= r * d) by (nonlinear_arith) requires 0 <= r, d >= 0;
        assert(r * d + d <= rows * d) by (nonlinear_arith) requires r + 1 <= rows, d >= 0;
    }
    assert forall|b: int, t: int, b2: int, t2: int, o: int|
        0 <= b < g.nblocks && 0 <= t < g.nthreads && 0 <= b2 < g.nblocks && 0 <= t2 < g.nthreads && (b != b2 || t != t2)
        implies !(#[trigger] (g.own)(b, t, o) && #[trigger] (g.own)(b2, t2, o)) by {
        if (g.own)(b, t, o) && (g.own)(b2, t2, o) {
            let (r, r2) = (b * bdim + t, b2 * bdim + t2);
            assert(!((tp.own)(b, t, r) && (tp.own)(b2, t2, r)));
            if r < r2 {
                assert(r * d + d <= r2 * d) by (nonlinear_arith) requires r < r2, d >= 0;
            } else if r2 < r {
                assert(r2 * d + d <= r * d) by (nonlinear_arith) requires r2 < r, d >= 0;
            }
        }
    }
    assert forall|o: int| 0 <= o < g.nout implies #[trigger] has_owner(g, o) by {
        assert(d >= 1) by (nonlinear_arith) requires 0 <= o < rows * d, d >= 0;
        lemma_split2(rows as int, d as int, o);
        let r = o / d as int;
        assert(has_owner(tp, r));
        let (b, t) = choose|b: int, t: int| 0 <= b < tp.nblocks && 0 <= t < tp.nthreads && #[trigger] (tp.own)(b, t, r);
        assert(r * d <= o < r * d + d);
        assert((g.own)(b, t, o));
    }
}

/// Row-major offset `i * n2 + j` of `[i, j]` in an `[n1, n2]` matrix is in range.
pub proof fn lemma_idx2_bounds(n1: int, n2: int, i: int, j: int)
    requires
        0 <= i < n1,
        0 <= j < n2,
    ensures
        0 <= i * n2 <= i * n2 + j < n1 * n2,
{
    assert(0 <= i * n2) by (nonlinear_arith) requires 0 <= i, 0 <= j < n2;
    assert(i * n2 + j < (i + 1) * n2) by (nonlinear_arith) requires 0 <= j < n2;
    assert((i + 1) * n2 <= n1 * n2) by (nonlinear_arith) requires i + 1 <= n1, 0 <= j < n2;
}

/// Row-major offset of `[b, k, j]` in a `[d0, d1, d2]` tensor.
pub open spec fn idx3(d1: int, d2: int, b: int, k: int, j: int) -> int {
    (b * d1 + k) * d2 + j
}

pub proof fn lemma_idx3_bounds(d0: int, d1: int, d2: int, b: int, k: int, j: int)
    requires
        0 <= b < d0,
        0 <= k < d1,
        0 <= j < d2,
    ensures
        0 <= idx3(d1, d2, b, k, j) < d0 * d1 * d2,
        0 <= b * d1 <= b * d1 + k,
        d2 >= 1 ==> b * d1 + k <= (b * d1 + k) * d2 <= idx3(d1, d2, b, k, j),
{
    assert(0 <= b * d1) by (nonlinear_arith) requires 0 <= b, 0 <= k < d1;
    if d2 >= 1 {
        assert(b * d1 + k <= (b * d1 + k) * d2) by (nonlinear_arith) requires 0 <= b * d1 + k, d2 >= 1;
    }
    assert(0 <= b * d1 + k < d0 * d1) by (nonlinear_arith) requires 0 <= b < d0, 0 <= k < d1;
    assert(0 <= (b * d1 + k) * d2 + j < (b * d1 + k + 1) * d2) by (nonlinear_arith)
        requires 0 <= b * d1 + k, 0 <= j < d2;
    assert((b * d1 + k + 1) * d2 <= d0 * d1 * d2) by (nonlinear_arith) requires b * d1 + k + 1 <= d0 * d1, d2 >= 0;
}

/// One step along axis 1 moves the offset by `d2`.
pub proof fn lemma_idx3_step(d1: int, d2: int, b: int, k: int, j: int)
    ensures
        idx3(d1, d2, b, k + 1, j) == idx3(d1, d2, b, k, j) + d2,
        idx3(d1, d2, b, 0, j) == b * d1 * d2 + j,
{
    assert((b * d1 + k + 1) * d2 == (b * d1 + k) * d2 + d2) by (nonlinear_arith);
    assert((b * d1 + 0) * d2 == b * d1 * d2) by (nonlinear_arith);
}

/// A flattened `[d0, d2]` index `o` is `(o / d2) * d2 + o % d2`, with both parts in range.
pub proof fn lemma_split2(d0: int, d2: int, o: int)
    requires
        d2 >= 1,
        0 <= o < d0 * d2,
    ensures
        0 <= o / d2 < d0,
        0 <= o % d2 < d2,
        o == (o / d2) * d2 + o % d2,
{
    lemma_fundamental_div_mod(o, d2);
    lemma_mod_bound(o, d2);
    lemma_div_pos_is_pos(o, d2);
    if o / d2 >= d0 {
        assert((o / d2) * d2 >= d0 * d2) by (nonlinear_arith) requires o / d2 >= d0, d2 >= 1;
    }
    assert(d2 * (o / d2) == (o / d2) * d2) by (nonlinear_arith);
}

/// ... and `(b * d2 + j) / d2 == b`, `(b * d2 + j) % d2 == j` for `0 <= j < d2`.
pub proof fn lemma_join2(d2: int, b: int, j: int)
    requires
        d2 >= 1,
        b >= 0,
        0 <= j < d2,
    ensures
        (b * d2 + j) / d2 == b,
        (b * d2 + j) % d2 == j,
{
    lemma_fundamental_div_mod_converse(b * d2 + j, d2, b, j);
}

/// A flattened `[d0, d1, d2]` index `o` decomposes as `idx3(d1, d2, c, i, j)` with `c = (o / d2) / d1`,
/// `i = (o / d2) % d1`, `j = o % d2`, each in range.
pub proof fn lemma_split3(d0: int, d1: int, d2: int, o: int)
    requires
        d1 >= 1,
        d2 >= 1,
        0 <= o < d0 * d1 * d2,
    ensures
        0 <= (o / d2) / d1 < d0,
        0 <= (o / d2) % d1 < d1,
        0 <= o % d2 < d2,
        o == idx3(d1, d2, (o / d2) / d1, (o / d2) % d1, o % d2),
{
    assert(d0 * d1 * d2 == (d0 * d1) * d2) by (nonlinear_arith);
    lemma_split2(d0 * d1, d2, o);
    lemma_split2(d0, d1, o / d2);
}

/// ... and conversely, `idx3(d1, d2, c, i, j)` decomposes back into `(c, i, j)`.
pub proof fn lemma_join3(d0: int, d1: int, d2: int, c: int, i: int, j: int)
    requires
        0 <= c < d0,
        0 <= i < d1,
        0 <= j < d2,
    ensures
        (idx3(d1, d2, c, i, j) / d2) / d1 == c,
        (idx3(d1, d2, c, i, j) / d2) % d1 == i,
        idx3(d1, d2, c, i, j) % d2 == j,
        0 <= idx3(d1, d2, c, i, j) < d0 * d1 * d2,
{
    lemma_idx3_bounds(d0, d1, d2, c, i, j);
    assert(0 <= c * d1 + i) by (nonlinear_arith) requires 0 <= c, 0 <= i < d1;
    lemma_join2(d2, c * d1 + i, j);
    lemma_join2(d1, c, i);
}

} // verus!
