//! `kbv_plans` — standard block and grid plans with their validity lemmas, proved once
//! (docs/06-construction-workflow.md §6). Verified code; not trusted.
//!
//! * `tree_plan(k, leaf)`: the block reduce over `2^k` threads. Phase 0 writes the leaves `leaf(t)` to
//!   `s[t]`, phases `1..=k` are the strided tree levels, and phase `k + 1` publishes `s[0]`. Lemma
//!   `lemma_tree_plan_value` shows that the published value is `kbv_orders::tree` of the leaves. With
//!   the `TwoLevel` partials as leaves it is `reduce(TwoLevel { k }, terms)` (`lemma_twolevel_plan_value`).
//! * `one_per_block(nb, nthreads)`: thread 0 of block `b` owns output `b`.
//! * `gemm_plan(..)` / `tile_grid(..)`: the tiled GEMM stages (`ts x ts` tiles, `ts^2` threads). Phase `2q`
//!   loads tile `q` of A and B into shared memory (zero-padded outside the matrices), and phase `2q + 1`
//!   computes with it. The grid has one block per `ts x ts` output tile.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_orders::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

// ---------------- the strided-tree block reduce ----------------

/// The tree stride of phase `p` (`1 <= p <= k`): `2^(k - p)`.
pub open spec fn stride(k: nat, p: nat) -> nat {
    pow2((k - p) as nat)
}

pub open spec fn tree_w(k: nat, p: nat, t: int, c: int) -> bool {
    if p == 0 {
        c == t
    } else if p <= k {
        t < stride(k, p) && c == t
    } else {
        false
    }
}

pub open spec fn tree_r(k: nat, p: nat, t: int, c: int) -> bool {
    if p == 0 {
        false
    } else if p <= k {
        t < stride(k, p) && (c == t || c == t + stride(k, p))
    } else {
        t == 0 && c == 0
    }
}

/// The value of `s[c]` at the start of phase `p`, for leaves `leaf(c)` written in phase 0.
pub open spec fn tree_val(k: nat, leaf: spec_fn(int) -> f32, p: nat, c: int) -> f32
    decreases p,
{
    if p <= 1 {
        leaf(c)
    } else {
        let q = (p - 1) as nat;
        if q <= k && 0 <= c < stride(k, q) {
            fadd(tree_val(k, leaf, q, c), tree_val(k, leaf, q, c + stride(k, q)))
        } else {
            tree_val(k, leaf, q, c)
        }
    }
}

pub open spec fn tree_plan(k: nat, leaf: spec_fn(int) -> f32) -> BlockPlan {
    BlockPlan {
        nthreads: pow2(k),
        ncells: pow2(k),
        nphases: k + 2,
        w: |p: nat, t: int, c: int| tree_w(k, p, t, c),
        r: |p: nat, t: int, c: int| tree_r(k, p, t, c),
        v: |p: nat, c: int| tree_val(k, leaf, p, c),
    }
}

pub proof fn lemma_stride_le(k: nat, p: nat)
    requires
        1 <= p <= k,
    ensures
        1 <= stride(k, p) <= pow2(k),
        2 * stride(k, p) <= pow2(k),
        2 * stride(k, p) == stride(k, (p - 1) as nat),
{
    lemma_pow2_pos((k - p) as nat);
    lemma_pow2_adds((k - p) as nat, 1);
    lemma2_to64();
    if ((k - p + 1) as nat) < k {
        lemma_pow2_strictly_increases((k - p + 1) as nat, k);
    }
    assert(pow2((k - p + 1) as nat) == 2 * pow2((k - p) as nat)) by {
        lemma_pow2_unfold((k - p + 1) as nat);
    }
}

/// The tree plan is valid (bounds, race freedom, frame, reads-defined).
pub proof fn lemma_tree_plan_valid(k: nat, leaf: spec_fn(int) -> f32)
    requires
        k >= 1,
    ensures
        block_plan_valid(tree_plan(k, leaf)),
{
    let pl = tree_plan(k, leaf);
    lemma_pow2_pos(k);
    assert forall|p: nat, t: int, c: int|
        p < pl.nphases && 0 <= t < pl.nthreads && (#[trigger] (pl.w)(p, t, c) || #[trigger] (pl.r)(p, t, c))
        implies 0 <= c < pl.ncells by {
        if 1 <= p <= k {
            lemma_stride_le(k, p);
        }
    }
    assert forall|p: nat, t: int, u: int, c: int|
        p < pl.nphases && 0 <= t < pl.nthreads && 0 <= u < pl.nthreads && t != u
        implies !(#[trigger] (pl.w)(p, t, c) && (#[trigger] (pl.w)(p, u, c) || #[trigger] (pl.r)(p, u, c))) by {}
    assert forall|p: nat, c: int|
        p + 1 < pl.nphases && (forall|t: int| 0 <= t < pl.nthreads ==> !#[trigger] (pl.w)(p, t, c))
        implies #[trigger] (pl.v)(p + 1, c) == (pl.v)(p, c) by {
        if p >= 1 && p <= k && 0 <= c < stride(k, p) {
            lemma_stride_le(k, p);
            assert((pl.w)(p, c, c));
        }
    }
    assert forall|p: nat, t: int, c: int| p < pl.nphases && 0 <= t < pl.nthreads && #[trigger] (pl.r)(p, t, c)
        implies written_before(pl, p, c) by {
        if 1 <= p <= k {
            lemma_stride_le(k, p);
        }
        assert((pl.w)(0, c, c));
    }
}

/// The first `q` tree levels applied to `s` (level `j` halves with stride `2^(k - j - 1)`).
pub open spec fn levels(s: Seq<f32>, k: nat, q: nat) -> Seq<f32>
    decreases q,
{
    if q == 0 {
        s
    } else {
        level(levels(s, k, (q - 1) as nat), pow2((k - q) as nat))
    }
}

proof fn lemma_levels_tree(s: Seq<f32>, k: nat, q: nat)
    requires
        q <= k,
    ensures
        tree(levels(s, k, q), (k - q) as nat) == tree(s, k),
    decreases q,
{
    if q > 0 {
        lemma_levels_tree(s, k, (q - 1) as nat);
        assert(((k - (q - 1)) as nat - 1) as nat == (k - q) as nat);
    }
}

proof fn lemma_levels_len(s: Seq<f32>, k: nat, q: nat)
    requires
        q <= k,
        s.len() == pow2(k),
    ensures
        levels(s, k, q).len() == pow2((k - q) as nat),
    decreases q,
{
    if q > 0 {
        lemma_levels_len(s, k, (q - 1) as nat);
    }
}

/// At the start of phase `p`, the first `2^(k - p + 1)` cells hold the `p - 1` levels of the leaves.
proof fn lemma_tree_val_levels(k: nat, leaf: spec_fn(int) -> f32, p: nat, c: int)
    requires
        1 <= p <= k + 1,
        0 <= c < pow2((k - (p - 1)) as nat),
    ensures
        tree_val(k, leaf, p, c) == levels(Seq::new(pow2(k), |i: int| leaf(i)), k, (p - 1) as nat)[c],
    decreases p,
{
    let l = Seq::new(pow2(k), |i: int| leaf(i));
    if p > 1 {
        let q = (p - 1) as nat;
        lemma_stride_le(k, q);
        assert(stride(k, q) == pow2((k - q) as nat));
        lemma_tree_val_levels(k, leaf, q, c);
        lemma_tree_val_levels(k, leaf, q, c + stride(k, q));
        lemma_levels_len(l, k, (q - 1) as nat);
    }
}

/// The published value `s[0]` at the start of phase `k + 1` is the strided tree of the leaves.
pub proof fn lemma_tree_plan_value(k: nat, leaf: spec_fn(int) -> f32)
    ensures
        tree_val(k, leaf, k + 1, 0) == tree(Seq::new(pow2(k), |i: int| leaf(i)), k),
{
    let l = Seq::new(pow2(k), |i: int| leaf(i));
    lemma_pow2_pos(0);
    lemma2_to64();
    lemma_tree_val_levels(k, leaf, k + 1, 0);
    lemma_levels_tree(l, k, k);
}

/// The leaves of `TwoLevel(2^k)`: partial `t` of the terms.
pub open spec fn twolevel_leaf(s: Seq<f32>, k: nat) -> spec_fn(int) -> f32 {
    |t: int| partials(s, pow2(k))[t]
}

/// With the `TwoLevel` partials as leaves, the tree plan publishes `reduce(TwoLevel { k }, s)`.
pub proof fn lemma_twolevel_plan_value(s: Seq<f32>, k: nat)
    ensures
        tree_val(k, twolevel_leaf(s, k), k + 1, 0) == reduce(Order::TwoLevel { k }, s),
{
    lemma_tree_plan_value(k, twolevel_leaf(s, k));
    assert(Seq::new(pow2(k), |i: int| twolevel_leaf(s, k)(i)) =~= partials(s, pow2(k)));
}

/// Thread 0 of block `b` owns output `b`.
pub open spec fn one_per_block(nb: nat, nthreads: nat) -> GridPlan {
    GridPlan { nblocks: nb, nthreads, nout: nb, own: |b: int, t: int, o: int| t == 0 && o == b }
}

pub proof fn lemma_one_per_block(nb: nat, nthreads: nat)
    requires
        nthreads >= 1,
    ensures
        grid_plan_valid(one_per_block(nb, nthreads)),
        grid_plan_covers(one_per_block(nb, nthreads)),
{
    let g = one_per_block(nb, nthreads);
    assert forall|o: int| 0 <= o < g.nout implies #[trigger] has_owner(g, o) by {
        assert((g.own)(o, 0, o));
    }
}

// ---------------- the tiled GEMM stages ----------------

/// The number of `ts`-wide tiles covering `n` (`ceil(n / ts)`; equal to `kbv_orders::ntiles`).
pub open spec fn gemm_ntile(n: nat, ts: nat) -> nat {
    ntiles(n, ts)
}

/// Cell `c < ts^2` of `As` in tile `q` of block row `bi`: `A[bi*ts + c/ts, q*ts + c%ts]`, or `+0.0` outside A.
pub open spec fn gemm_a(a: Seq<f32>, n: nat, ts: nat, bi: int, q: nat, c: int) -> f32 {
    let (i, k) = (bi * ts + c / ts as int, q * ts + c % ts as int);
    if i < n && k < n {
        a[i * n + k]
    } else {
        0.0f32
    }
}

/// Cell `c < ts^2` of `Bs` in tile `q` of block column `bj`: `B[q*ts + c/ts, bj*ts + c%ts]`, or `+0.0` outside B.
pub open spec fn gemm_b(b: Seq<f32>, n: nat, ts: nat, bj: int, q: nat, c: int) -> f32 {
    let (k, j) = (q * ts + c / ts as int, bj * ts + c % ts as int);
    if k < n && j < n {
        b[k * n + j]
    } else {
        0.0f32
    }
}

/// The tile of phase `p`: the last one loaded before `p` starts (tile 0 before any load).
pub open spec fn gemm_tile(p: nat) -> nat {
    if p == 0 {
        0
    } else {
        ((p - 1) as int / 2) as nat
    }
}

/// The value of cell `c` at the start of phase `p`: `As` at `[0, ts^2)`, `Bs` at `[ts^2, 2 ts^2)`.
pub open spec fn gemm_val(a: Seq<f32>, b: Seq<f32>, n: nat, ts: nat, bi: int, bj: int, p: nat, c: int) -> f32 {
    let tsq = (ts * ts) as int;
    if 0 <= c < tsq {
        gemm_a(a, n, ts, bi, gemm_tile(p), c)
    } else if tsq <= c < 2 * tsq {
        gemm_b(b, n, ts, bj, gemm_tile(p), c - tsq)
    } else {
        0.0f32
    }
}

/// Block `(bi, bj)` of the tiled GEMM: in the load phase `2q` thread `t` writes `As[t]` and `Bs[t]`; in the
/// compute phase `2q + 1` every thread may read every cell.
pub open spec fn gemm_plan(a: Seq<f32>, b: Seq<f32>, n: nat, ts: nat, bi: int, bj: int) -> BlockPlan {
    BlockPlan {
        nthreads: ts * ts,
        ncells: 2 * ts * ts,
        nphases: 2 * gemm_ntile(n, ts),
        w: |p: nat, t: int, c: int| p % 2 == 0 && (c == t || c == ts * ts + t),
        r: |p: nat, t: int, c: int| p % 2 == 1 && 0 <= c < 2 * ts * ts,
        v: |p: nat, c: int| gemm_val(a, b, n, ts, bi, bj, p, c),
    }
}

pub proof fn lemma_gemm_ntile(n: nat, ts: nat)
    requires
        n >= 1,
        ts >= 1,
    ensures
        gemm_ntile(n, ts) >= 1,
        gemm_ntile(n, ts) * ts >= n,
        (gemm_ntile(n, ts) - 1) * ts < n,
{
    let x = (n + ts - 1) as int;
    let q = x / ts as int;
    lemma_fundamental_div_mod(x, ts as int);
    lemma_mod_bound(x, ts as int);
    let r = x % ts as int;
    assert(x == q * ts + r) by (nonlinear_arith) requires x == ts * (x / ts as int) + x % ts as int, q == x / ts as int, r == x % ts as int;
    assert(q >= 1) by (nonlinear_arith) requires x == q * ts + r, 0 <= r < ts, x >= ts;
    assert(q * ts >= n) by (nonlinear_arith) requires x == q * ts + r, r < ts, x == n + ts - 1;
    assert((q - 1) * ts < n) by (nonlinear_arith) requires x == q * ts + r, r >= 0, x == n + ts - 1;
}

/// The GEMM plan is valid for `n >= 1`.
pub proof fn lemma_gemm_plan_valid(a: Seq<f32>, b: Seq<f32>, n: nat, ts: nat, bi: int, bj: int)
    requires
        n >= 1,
        ts >= 1,
    ensures
        block_plan_valid(gemm_plan(a, b, n, ts, bi, bj)),
{
    let pl = gemm_plan(a, b, n, ts, bi, bj);
    let tsq = (ts * ts) as int;
    assert(tsq >= 1) by (nonlinear_arith) requires ts >= 1, tsq == ts * ts;
    assert(2 * ts * ts == 2 * tsq) by (nonlinear_arith) requires tsq == ts * ts;
    lemma_gemm_ntile(n, ts);
    assert(pl.nphases >= 1);
    assert forall|p: nat, t: int, c: int|
        p < pl.nphases && 0 <= t < pl.nthreads && (#[trigger] (pl.w)(p, t, c) || #[trigger] (pl.r)(p, t, c))
        implies 0 <= c < pl.ncells by {}
    assert forall|p: nat, t: int, u: int, c: int|
        p < pl.nphases && 0 <= t < pl.nthreads && 0 <= u < pl.nthreads && t != u
        implies !(#[trigger] (pl.w)(p, t, c) && (#[trigger] (pl.w)(p, u, c) || #[trigger] (pl.r)(p, u, c))) by {}
    assert forall|p: nat, c: int|
        p + 1 < pl.nphases && (forall|t: int| 0 <= t < pl.nthreads ==> !#[trigger] (pl.w)(p, t, c))
        implies #[trigger] (pl.v)(p + 1, c) == (pl.v)(p, c) by {
        if p % 2 == 0 {
            if 0 <= c < tsq {
                assert((pl.w)(p, c, c));
            } else if tsq <= c < 2 * tsq {
                assert((pl.w)(p, c - tsq, c));
            }
        } else {
            assert(gemm_tile(p + 1) == gemm_tile(p));
        }
    }
    assert forall|p: nat, t: int, c: int| p < pl.nphases && 0 <= t < pl.nthreads && #[trigger] (pl.r)(p, t, c)
        implies written_before(pl, p, c) by {
        let q = (p - 1) as nat;
        assert(q < p && q % 2 == 0);
        if c < tsq {
            assert((pl.w)(q, c, c));
        } else {
            assert((pl.w)(q, c - tsq, c));
        }
    }
}

/// `(y * d + x) / d == y` and `% d == x` for `0 <= x < d`.
pub proof fn lemma_divmod_pair(y: int, x: int, d: int)
    requires
        d >= 1,
        0 <= x < d,
    ensures
        (y * d + x) / d == y,
        (y * d + x) % d == x,
{
    lemma_fundamental_div_mod_converse(y * d + x, d, y, x);
}

/// What a compute-phase read of `As[ty*ts + kk]` and `Bs[ts^2 + kk*ts + tx]` returns in tile `q`: the elements
/// `A[i, q*ts + kk]` and `B[q*ts + kk, j]` of the output cell `(i, j)` of thread `(ty, tx)`.
pub proof fn lemma_gemm_reads(a: Seq<f32>, b: Seq<f32>, n: nat, ts: nat, bi: int, bj: int, q: nat, ty: int, tx: int, kk: int)
    requires
        ts >= 1,
        0 <= ty < ts,
        0 <= tx < ts,
        0 <= kk < ts,
        bi * ts + ty < n,
        bj * ts + tx < n,
        q * ts + kk < n,
    ensures
        0 <= ty * ts + kk < ts * ts,
        ts * ts <= ts * ts + kk * ts + tx < 2 * ts * ts,
        gemm_val(a, b, n, ts, bi, bj, 2 * q + 1, ty * ts + kk) == a[(bi * ts + ty) * n + (q * ts + kk)],
        gemm_val(a, b, n, ts, bi, bj, 2 * q + 1, ts * ts + kk * ts + tx) == b[(q * ts + kk) * n + (bj * ts + tx)],
{
    lemma_divmod_pair(ty, kk, ts as int);
    lemma_divmod_pair(kk, tx, ts as int);
    assert(2 * ts * ts == ts * ts + ts * ts) by (nonlinear_arith);
    assert(gemm_tile(2 * q + 1) == q);
    assert(0 <= ty * ts + kk < ts * ts) by (nonlinear_arith) requires 0 <= ty < ts, 0 <= kk < ts;
    assert(0 <= kk * ts + tx < ts * ts) by (nonlinear_arith) requires 0 <= kk < ts, 0 <= tx < ts;
    assert(ts * ts + kk * ts + tx - ts * ts == kk * ts + tx);
}

/// The tile grid: block `bid = bi * g + bj` (`g = ceil(n / ts)`), thread `t = ty * ts + tx` owns output
/// `(bi*ts + ty, bj*ts + tx)` of the `n x n` result when it exists.
pub open spec fn tile_grid(n: nat, ts: nat) -> GridPlan {
    let g = gemm_ntile(n, ts);
    GridPlan {
        nblocks: g * g,
        nthreads: ts * ts,
        nout: n * n,
        own: |bid: int, t: int, o: int| {
            let (i, j) = ((bid / g as int) * ts + t / ts as int, (bid % g as int) * ts + t % ts as int);
            i < n && j < n && o == i * n + j
        },
    }
}

pub proof fn lemma_tile_grid(n: nat, ts: nat)
    requires
        n >= 1,
        ts >= 1,
    ensures
        grid_plan_valid(tile_grid(n, ts)),
        grid_plan_covers(tile_grid(n, ts)),
{
    let gp = tile_grid(n, ts);
    let g = gemm_ntile(n, ts) as int;
    let tsi = ts as int;
    let ni = n as int;
    lemma_gemm_ntile(n, ts);
    assert forall|bid: int, t: int, o: int| 0 <= bid < gp.nblocks && 0 <= t < gp.nthreads && #[trigger] (gp.own)(bid, t, o)
        implies 0 <= o < gp.nout by {
        lemma_div_pos_is_pos(bid, g);
        lemma_mod_bound(bid, g);
        lemma_div_pos_is_pos(t, tsi);
        lemma_mod_bound(t, tsi);
        let (i, j) = ((bid / g) * tsi + t / tsi, (bid % g) * tsi + t % tsi);
        assert(0 <= i) by (nonlinear_arith) requires i == (bid / g) * tsi + t / tsi, bid / g >= 0, t / tsi >= 0, tsi >= 1;
        assert(0 <= j) by (nonlinear_arith) requires j == (bid % g) * tsi + t % tsi, bid % g >= 0, t % tsi >= 0, tsi >= 1;
        assert(0 <= i * ni + j < ni * ni) by (nonlinear_arith) requires 0 <= i < ni, 0 <= j < ni;
    }
    assert forall|bid: int, t: int, bid2: int, t2: int, o: int|
        0 <= bid < gp.nblocks && 0 <= t < gp.nthreads && 0 <= bid2 < gp.nblocks && 0 <= t2 < gp.nthreads
        && (bid != bid2 || t != t2)
        implies !(#[trigger] (gp.own)(bid, t, o) && #[trigger] (gp.own)(bid2, t2, o)) by {
        if (gp.own)(bid, t, o) && (gp.own)(bid2, t2, o) {
            let (i, j) = ((bid / g) * tsi + t / tsi, (bid % g) * tsi + t % tsi);
            let (i2, j2) = ((bid2 / g) * tsi + t2 / tsi, (bid2 % g) * tsi + t2 % tsi);
            lemma_mod_bound(t, tsi);
            lemma_mod_bound(t2, tsi);
            lemma_mod_bound(bid, g);
            lemma_mod_bound(bid2, g);
            lemma_div_pos_is_pos(bid, g);
            lemma_div_pos_is_pos(bid2, g);
            lemma_div_pos_is_pos(t, tsi);
            lemma_div_pos_is_pos(t2, tsi);
            assert(0 <= i && 0 <= j && 0 <= i2 && 0 <= j2) by (nonlinear_arith)
                requires i == (bid / g) * tsi + t / tsi, j == (bid % g) * tsi + t % tsi,
                    i2 == (bid2 / g) * tsi + t2 / tsi, j2 == (bid2 % g) * tsi + t2 % tsi,
                    bid / g >= 0, t / tsi >= 0, bid % g >= 0, t % tsi >= 0, bid2 / g >= 0, t2 / tsi >= 0,
                    bid2 % g >= 0, t2 % tsi >= 0, tsi >= 1;
            assert(t / tsi < tsi) by {
                assert(tsi * tsi - 1 == (tsi - 1) * tsi + (tsi - 1)) by (nonlinear_arith);
                lemma_div_is_ordered(t, tsi * tsi - 1, tsi);
                lemma_fundamental_div_mod_converse(tsi * tsi - 1, tsi, tsi - 1, tsi - 1);
            }
            assert(t2 / tsi < tsi) by {
                assert(tsi * tsi - 1 == (tsi - 1) * tsi + (tsi - 1)) by (nonlinear_arith);
                lemma_div_is_ordered(t2, tsi * tsi - 1, tsi);
                lemma_fundamental_div_mod_converse(tsi * tsi - 1, tsi, tsi - 1, tsi - 1);
            }
            // i * n + j == i2 * n + j2 with j, j2 < n: same row and column
            lemma_divmod_pair(i, j, ni);
            lemma_divmod_pair(i2, j2, ni);
            // same (tile, offset) within the row and the column
            lemma_divmod_pair(bid / g, t / tsi, tsi);
            lemma_divmod_pair(bid2 / g, t2 / tsi, tsi);
            lemma_divmod_pair(bid % g, t % tsi, tsi);
            lemma_divmod_pair(bid2 % g, t2 % tsi, tsi);
            lemma_fundamental_div_mod(bid, g);
            lemma_fundamental_div_mod(bid2, g);
            lemma_fundamental_div_mod(t, tsi);
            lemma_fundamental_div_mod(t2, tsi);
        }
    }
    assert forall|o: int| 0 <= o < gp.nout implies #[trigger] has_owner(gp, o) by {
        let (i, j) = (o / ni, o % ni);
        lemma_fundamental_div_mod(o, ni);
        lemma_mod_bound(o, ni);
        lemma_div_pos_is_pos(o, ni);
        assert(i < ni) by {
            assert(ni * ni - 1 == (ni - 1) * ni + (ni - 1)) by (nonlinear_arith);
            lemma_div_is_ordered(o, ni * ni - 1, ni);
            lemma_fundamental_div_mod_converse(ni * ni - 1, ni, ni - 1, ni - 1);
        }
        let (bi, ty) = (i / tsi, i % tsi);
        let (bj, tx) = (j / tsi, j % tsi);
        lemma_fundamental_div_mod(i, tsi);
        lemma_fundamental_div_mod(j, tsi);
        lemma_mod_bound(i, tsi);
        lemma_mod_bound(j, tsi);
        lemma_div_pos_is_pos(i, tsi);
        lemma_div_pos_is_pos(j, tsi);
        assert(bi < g) by (nonlinear_arith) requires i == tsi * bi + ty, ty >= 0, i < ni, g * tsi >= ni, tsi >= 1;
        assert(bj < g) by (nonlinear_arith) requires j == tsi * bj + tx, tx >= 0, j < ni, g * tsi >= ni, tsi >= 1;
        let bid = bi * g + bj;
        let t = ty * tsi + tx;
        lemma_divmod_pair(bi, bj, g);
        lemma_divmod_pair(ty, tx, tsi);
        assert(0 <= bid < g * g) by (nonlinear_arith) requires 0 <= bi < g, 0 <= bj < g, bid == bi * g + bj;
        assert(0 <= t < tsi * tsi) by (nonlinear_arith) requires 0 <= ty < tsi, 0 <= tx < tsi, t == ty * tsi + tx;
        assert(i == bi * tsi + ty) by (nonlinear_arith) requires i == tsi * bi + ty;
        assert(j == bj * tsi + tx) by (nonlinear_arith) requires j == tsi * bj + tx;
        assert(o == i * ni + j) by (nonlinear_arith) requires o == ni * (o / ni) + o % ni, i == o / ni, j == o % ni;
        assert((gp.own)(bid, t, o));
    }
}

} // verus!
