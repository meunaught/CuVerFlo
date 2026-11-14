//! `kbv_orders` — the verified order library (docs/03-semantics.md §3.2). Verified code; not trusted.
//!
//! A task spec fixes the TERMS of each output; the order in which a kernel combines them is any member of
//! `Order` that is `valid` for the number of terms. Every order is zero-initialised (PyTorch's reductions
//! start from +0.0; `sum([-0.0, -0.0])` is `+0.0`, confirmed by V2c).
//!
//! Theorem 2 (`theorem_order_free`): in every commutative monoid, every valid order computes the same value
//! as the zero-initialised left fold `fold_z`, i.e. the order-free sum. f32 is deliberately NOT given a
//! commutative-monoid instance: for f32 each order is its own exact IEEE evaluation.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

// Both targets (x86_64 host, nvptx64 device) have 64-bit usize; rustc checks this at compile time.
global size_of usize == 8;

/// A binary operation with an identity element (only the operation is interpreted for f32).
pub trait AddOp: Sized {
    spec fn op(a: Self, b: Self) -> Self;

    spec fn zero() -> Self;
}

/// Commutative monoid laws (for the algebraic meaning of every order).
pub trait CMonoid: AddOp {
    proof fn assoc(a: Self, b: Self, c: Self)
        ensures
            Self::op(Self::op(a, b), c) == Self::op(a, Self::op(b, c)),
    ;

    proof fn comm(a: Self, b: Self)
        ensures
            Self::op(a, b) == Self::op(b, a),
    ;

    proof fn ident(a: Self)
        ensures
            Self::op(Self::zero(), a) == a,
    ;
}

/// f32: IEEE-754 binary32 addition, identity +0.0 (no monoid laws are claimed for f32).
impl AddOp for f32 {
    open spec fn op(a: f32, b: f32) -> f32 {
        fadd(a, b)
    }

    open spec fn zero() -> f32 {
        0.0f32
    }
}

/// Zero-initialised left fold: `((0 + s0) + s1) + ...`.
pub open spec fn fold_z<T: AddOp>(s: Seq<T>) -> T
    decreases s.len(),
{
    if s.len() == 0 {
        T::zero()
    } else {
        T::op(fold_z(s.drop_last()), s.last())
    }
}

/// Inclusive linear fold: the first term is the seed, so its zero sign is preserved.
pub open spec fn inclusive_fold<T:AddOp>(s:Seq<T>)->T decreases s.len(), {
    if s.len()==0 {T::zero()} else if s.len()==1 {s[0]}
    else {T::op(inclusive_fold(s.drop_last()),s.last())}
}
pub proof fn lemma_inclusive_order_free<T:CMonoid>(s:Seq<T>)
    ensures inclusive_fold(s)==fold_z(s),
    decreases s.len(),
{
    reveal_with_fuel(inclusive_fold,2);
    reveal_with_fuel(fold_z,2);
    if s.len()==0 {assert(s=~=Seq::<T>::empty());}
    else if s.len()==1 {
        assert(s.drop_last()=~=Seq::<T>::empty());
        assert(s.last()==s[0]);
        T::ident(s[0]);
    }
    else if s.len()>1 {lemma_inclusive_order_free(s.drop_last());}
}

/// One level of the strided tree: `t[i] = s[i] + s[i + h]` (length 2h -> h).
pub open spec fn level<T: AddOp>(s: Seq<T>, h: nat) -> Seq<T> {
    Seq::new(h, |i: int| T::op(s[i], s[i + h]))
}

/// Strided (halving) tree over `2^k` leaves.
pub open spec fn tree<T: AddOp>(s: Seq<T>, k: nat) -> T
    decreases k,
{
    if k == 0 {
        s[0]
    } else {
        tree(level(s, pow2((k - 1) as nat)), (k - 1) as nat)
    }
}

/// The subsequence `s[off], s[off + st], s[off + 2 st], ...` of length `n`.
pub open spec fn sub<T>(s: Seq<T>, off: int, st: int, n: nat) -> Seq<T> {
    Seq::new(n, |j: int| s[off + j * st])
}

/// How many of the indices `0 .. n` are `t` modulo `p` (for `t < p`).
pub open spec fn cnt(n: nat, t: nat, p: nat) -> nat {
    if t < n && p > 0 {
        ((n - 1 - t) as int / p as int + 1) as nat
    } else {
        0
    }
}

/// The `p` strided linear partials of `TwoLevel`: partial `t` is the zero-initialised left fold of
/// `s[t], s[t + p], s[t + 2p], ...` (what thread `t` of a `p`-thread block accumulates in registers).
pub open spec fn partials<T: AddOp>(s: Seq<T>, p: nat) -> Seq<T> {
    Seq::new(p, |t: int| fold_z(sub(s, t, p as int, cnt(s.len(), t as nat, p))))
}

/// An order that combines the terms themselves; the building blocks of the segmented orders.
pub enum Flat {
    /// one accumulator: `((0 + t0) + t1) + ...`
    Linear,
    /// strided tree over `2^k` terms, then `0 + result`
    Tree { k: nat },
    /// `2^k` strided linear partials, combined by the strided tree over them (no extra `0 +`)
    TwoLevel { k: nat },
}

pub open spec fn flat_valid(f: Flat, n: nat) -> bool {
    match f {
        Flat::Linear => true,
        Flat::Tree { k } => n == pow2(k),
        Flat::TwoLevel { k } => true,
    }
}

pub open spec fn flat_reduce<T: AddOp>(f: Flat, s: Seq<T>) -> T {
    match f {
        Flat::Linear => fold_z(s),
        Flat::Tree { k } => T::op(T::zero(), tree(s, k)),
        Flat::TwoLevel { k } => tree(partials(s, pow2(k)), k),
    }
}

/// Segment boundary `i` of `n` terms cut every `len` terms: `min(i * len, n)`.
pub open spec fn bnd(n: nat, len: nat, i: nat) -> nat {
    if i * len <= n {
        i * len
    } else {
        n
    }
}

/// Segment `i`: the terms between boundaries `i` and `i + 1`.
pub open spec fn seg<T>(s: Seq<T>, len: nat, i: nat) -> Seq<T> {
    s.subrange(bnd(s.len(), len, i) as int, bnd(s.len(), len, i + 1) as int)
}

pub open spec fn seg_len(n: nat, len: nat, i: nat) -> nat {
    (bnd(n, len, i + 1) - bnd(n, len, i)) as nat
}

/// The `m` segment sums, each reduced by `inner`.
pub open spec fn seg_sums<T: AddOp>(s: Seq<T>, len: nat, m: nat, inner: Flat) -> Seq<T> {
    Seq::new(m, |i: int| flat_reduce(inner, seg(s, len, i as nat)))
}

/// `inner` is valid for each of the first `m` segments.
pub open spec fn segs_valid(n: nat, len: nat, m: nat, inner: Flat) -> bool {
    forall|i: nat| i < m ==> flat_valid(inner, #[trigger] seg_len(n, len, i))
}

/// `Blocked`: the number of tiles of `t` terms, `ceil(n / t)`.
pub open spec fn ntiles(n: nat, t: nat) -> nat {
    ((n + t - 1) as int / t as int) as nat
}

/// `Chunked`: the length of each of `c` chunks, `ceil(n / c)` (trailing chunks may be shorter or empty).
pub open spec fn chunk_len(n: nat, c: nat) -> nat {
    ((n + c - 1) as int / c as int) as nat
}

/// The verified order library (docs/03-semantics.md §3.2).
pub enum Order {
    /// one accumulator: `((0 + t0) + t1) + ...`
    Linear,
    /// strided tree over `2^k` terms, then `0 + result`
    Tree { k: nat },
    /// `TwoLevel(2^k)`: partial `t < 2^k` sums terms `t, t + 2^k, ...` linearly from `+0.0`; the strided tree
    /// combines the partials (a block reduce over `2^k` threads)
    TwoLevel { k: nat },
    /// `Blocked(t, inner, outer)`: consecutive tiles of `t` terms (the last one shorter), each reduced by
    /// `inner`; the tile sums reduced by `outer` (tiled GEMM, split-K)
    Blocked { t: nat, inner: Flat, outer: Flat },
    /// `Chunked(c, inner, outer)`: exactly `c` consecutive chunks of `ceil(n / c)` terms (trailing ones shorter
    /// or empty), each reduced by `inner`; the `c` chunk sums reduced by `outer` (one launch per level: a
    /// fixed grid of `c` partial sums, then a final reduce)
    Chunked { c: nat, inner: Flat, outer: Flat },
}

pub open spec fn valid(o: Order, n: nat) -> bool {
    match o {
        Order::Linear => true,
        Order::Tree { k } => n == pow2(k),
        Order::TwoLevel { k } => true,
        Order::Blocked { t, inner, outer } => t >= 1 && segs_valid(n, t, ntiles(n, t), inner)
            && flat_valid(outer, ntiles(n, t)),
        Order::Chunked { c, inner, outer } => c >= 1 && segs_valid(n, chunk_len(n, c), c, inner)
            && flat_valid(outer, c),
    }
}

pub open spec fn reduce<T: AddOp>(o: Order, s: Seq<T>) -> T {
    match o {
        Order::Linear => fold_z(s),
        Order::Tree { k } => T::op(T::zero(), tree(s, k)),
        Order::TwoLevel { k } => tree(partials(s, pow2(k)), k),
        Order::Blocked { t, inner, outer } => flat_reduce(outer, seg_sums(s, t, ntiles(s.len(), t), inner)),
        Order::Chunked { c, inner, outer } => flat_reduce(outer, seg_sums(s, chunk_len(s.len(), c), c, inner)),
    }
}

// ---------------- Theorem 2 ----------------

proof fn lemma_fold_split<T: CMonoid>(a: Seq<T>, b: Seq<T>)
    ensures
        fold_z(a + b) == T::op(fold_z(a), fold_z(b)),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
        T::comm(fold_z(a), T::zero());
        T::ident(fold_z(a));
    } else {
        assert((a + b).drop_last() =~= a + b.drop_last());
        lemma_fold_split(a, b.drop_last());
        T::assoc(fold_z(a), fold_z(b.drop_last()), b.last());
    }
}

proof fn lemma_fold_zip<T: CMonoid>(a: Seq<T>, b: Seq<T>)
    requires
        a.len() == b.len(),
    ensures
        fold_z(Seq::new(a.len(), |i: int| T::op(a[i], b[i]))) == T::op(fold_z(a), fold_z(b)),
    decreases a.len(),
{
    let z = Seq::new(a.len(), |i: int| T::op(a[i], b[i]));
    if a.len() == 0 {
        T::ident(T::zero());
    } else {
        let (a1, b1) = (a.drop_last(), b.drop_last());
        lemma_fold_zip(a1, b1);
        assert(z.drop_last() =~= Seq::new(a1.len(), |i: int| T::op(a1[i], b1[i])));
        let (x, y, u, v) = (fold_z(a1), fold_z(b1), a.last(), b.last());
        // (x + y) + (u + v) == (x + u) + (y + v)
        T::assoc(x, y, T::op(u, v));
        T::assoc(y, u, v);
        T::comm(y, u);
        T::assoc(u, y, v);
        T::assoc(x, u, T::op(y, v));
    }
}

proof fn lemma_level_preserves<T: CMonoid>(s: Seq<T>, h: nat)
    requires
        s.len() == 2 * h,
    ensures
        fold_z(level(s, h)) == fold_z(s),
{
    let (a, b) = (s.subrange(0, h as int), s.subrange(h as int, 2 * h as int));
    assert(s =~= a + b);
    lemma_fold_split(a, b);
    lemma_fold_zip(a, b);
    assert(level(s, h) =~= Seq::new(a.len(), |i: int| T::op(a[i], b[i])));
}

proof fn lemma_tree<T: CMonoid>(s: Seq<T>, k: nat)
    requires
        s.len() == pow2(k),
    ensures
        tree(s, k) == fold_z(s),
    decreases k,
{
    if k == 0 {
        assert(s.len() == 1) by { lemma2_to64(); }
        assert(s.drop_last() =~= Seq::<T>::empty());
        assert(fold_z(s.drop_last()) == T::zero());
        T::ident(s[0]);
        assert(fold_z(s) == T::op(T::zero(), s[0]));
    } else {
        let h = pow2((k - 1) as nat);
        lemma_pow2_unfold(k);
        lemma_level_preserves(s, h);
        lemma_tree(level(s, h), (k - 1) as nat);
    }
}

/// `fold_z` of a sequence grown by one term.
pub proof fn lemma_fold_push_any<T: AddOp>(s: Seq<T>, y: T)
    ensures
        fold_z(s.push(y)) == T::op(fold_z(s), y),
{
    assert(s.push(y).drop_last() =~= s);
}

proof fn lemma_fold_zeros<T: CMonoid>(m: nat)
    ensures
        fold_z(Seq::new(m, |i: int| T::zero())) == T::zero(),
    decreases m,
{
    if m > 0 {
        assert(Seq::new(m, |i: int| T::zero()).drop_last() =~= Seq::new((m - 1) as nat, |i: int| T::zero()));
        lemma_fold_zeros::<T>((m - 1) as nat);
        T::ident(T::zero());
    }
}

/// Adding `y` to one element adds `y` to the fold (commutativity and associativity).
proof fn lemma_fold_update<T: CMonoid>(a: Seq<T>, i: int, y: T)
    requires
        0 <= i < a.len(),
    ensures
        fold_z(a.update(i, T::op(a[i], y))) == T::op(fold_z(a), y),
    decreases a.len(),
{
    let b = a.update(i, T::op(a[i], y));
    if i == a.len() - 1 {
        assert(b.drop_last() =~= a.drop_last());
        T::assoc(fold_z(a.drop_last()), a.last(), y);
    } else {
        let a1 = a.drop_last();
        assert(b.drop_last() =~= a1.update(i, T::op(a1[i], y)));
        lemma_fold_update(a1, i, y);
        let (f, l) = (fold_z(a1), a.last());
        // ((f + y) + l) == ((f + l) + y)
        T::assoc(f, y, l);
        T::comm(y, l);
        T::assoc(f, l, y);
    }
}

/// How the residue-class counts change when the last index `n - 1` is added.
pub proof fn lemma_cnt(n: nat, t: nat, p: nat)
    requires
        p >= 1,
        t < p,
        n >= 1,
    ensures
        t == (n - 1) as int % p as int ==> cnt(n, t, p) == cnt((n - 1) as nat, t, p) + 1
            && t + cnt((n - 1) as nat, t, p) * p == n - 1,
        t != (n - 1) as int % p as int ==> cnt(n, t, p) == cnt((n - 1) as nat, t, p),
{
    let m = (n - 1) as nat;
    if t >= n {
        vstd::arithmetic::div_mod::lemma_small_mod(m, p);
    } else if t == m {
        vstd::arithmetic::div_mod::lemma_small_mod(m, p);
        vstd::arithmetic::div_mod::lemma_div_basics(p as int);
        assert(cnt(n, t, p) == 1) by {
            assert((n - 1 - t) as int == 0);
        }
        assert(cnt(m, t, p) == 0);
        assert(0 * p == 0);
    } else {
        let q = (m - t) as int;
        let pi = p as int;
        let a = q / pi;
        let r = q % pi;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(q, pi);
        vstd::arithmetic::div_mod::lemma_mod_bound(q, pi);
        assert(q == a * pi + r) by (nonlinear_arith) requires q == pi * (q / pi) + q % pi, a == q / pi, r == q % pi;
        if r == 0 {
            assert(a >= 1) by (nonlinear_arith) requires q == a * pi + r, r == 0, q >= 1, pi >= 1;
            assert(q - 1 == (a - 1) * pi + (pi - 1)) by (nonlinear_arith) requires q == a * pi + r, r == 0;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(q - 1, pi, a - 1, pi - 1);
            assert(m as int == a * pi + t);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(m as int, pi, a, t as int);
            assert(t + a * pi == n - 1);
            assert(cnt(m, t, p) == a);
        } else {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(q - 1, pi, a, r - 1);
            assert(m as int == a * pi + (t + r));
            if t + r < pi {
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(m as int, pi, a, t + r);
            } else {
                assert(m as int == (a + 1) * pi + (t + r - pi)) by (nonlinear_arith) requires m as int == a * pi + (t + r);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(m as int, pi, a + 1, t + r - pi);
            }
        }
    }
}

/// Index `j` of residue class `t` exists below `n` iff `j < cnt(n, t, p)`.
pub proof fn lemma_cnt_bound(n: nat, t: nat, p: nat, j: int)
    requires
        p >= 1,
        t < p,
        j >= 0,
    ensures
        j < cnt(n, t, p) <==> t + j * p < n,
{
    let pi = p as int;
    if t < n {
        let q = (n - 1 - t) as int;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(q, pi);
        vstd::arithmetic::div_mod::lemma_mod_bound(q, pi);
        if j < cnt(n, t, p) {
            assert(j <= q / pi);
            vstd::arithmetic::mul::lemma_mul_inequality(j, q / pi, pi);
            assert(j * pi <= q) by (nonlinear_arith) requires j * pi <= (q / pi) * pi, q == pi * (q / pi) + q % pi, q % pi >= 0;
        }
        if t + j * p < n {
            assert(j * pi <= q);
            vstd::arithmetic::div_mod::lemma_div_is_ordered(j * pi, q, pi);
            vstd::arithmetic::div_mod::lemma_div_multiples_vanish(j, pi);
            assert(pi * j == j * pi) by (nonlinear_arith);
        }
    } else {
        assert(j * pi >= 0) by (nonlinear_arith) requires j >= 0, pi >= 1;
    }
}

/// Theorem 2, `TwoLevel` case: the partials together sum to the whole sequence.
pub proof fn lemma_partials<T: CMonoid>(s: Seq<T>, p: nat)
    requires
        p >= 1,
    ensures
        fold_z(partials(s, p)) == fold_z(s),
    decreases s.len(),
{
    if s.len() == 0 {
        assert(partials(s, p) =~= Seq::new(p, |i: int| T::zero())) by {
            assert forall|t: int| 0 <= t < p implies #[trigger] partials(s, p)[t] == T::zero() by {
                assert(sub(s, t, p as int, 0) =~= Seq::<T>::empty());
            }
        }
        lemma_fold_zeros::<T>(p);
    } else {
        let n = s.len();
        let m = (n - 1) as nat;
        let s1 = s.drop_last();
        let ts = m as int % p as int;
        vstd::arithmetic::div_mod::lemma_mod_bound(m as int, p as int);
        lemma_partials(s1, p);
        let a = partials(s1, p);
        let y = s.last();
        assert(partials(s, p) =~= a.update(ts, T::op(a[ts], y))) by {
            assert forall|t: int| 0 <= t < p implies #[trigger] partials(s, p)[t] == a.update(ts, T::op(a[ts], y))[t] by {
                lemma_cnt(n, t as nat, p);
                let c1 = cnt(m, t as nat, p);
                assert forall|j: int| 0 <= j < c1 implies #[trigger] sub(s, t, p as int, c1)[j] == sub(s1, t, p as int, c1)[j] by {
                    lemma_cnt_bound(m, t as nat, p, j);
                }
                assert(sub(s, t, p as int, c1) =~= sub(s1, t, p as int, c1));
                if t == ts {
                    assert(sub(s, t, p as int, c1 + 1) =~= sub(s1, t, p as int, c1).push(y)) by {
                        assert(s[t + c1 * p] == y);
                    }
                    lemma_fold_push_any(sub(s1, t, p as int, c1), y);
                }
            }
        }
        lemma_fold_update(a, ts, y);
        assert(s1.push(y) =~= s);
        lemma_fold_push_any(s1, y);
    }
}

proof fn lemma_bnd_mono(n: nat, len: nat, i: nat)
    ensures
        bnd(n, len, i) <= bnd(n, len, i + 1) <= n,
        bnd(n, len, 0) == 0,
{
    assert((i + 1) * len == i * len + len) by (nonlinear_arith);
    assert(0 * len == 0) by (nonlinear_arith);
}

/// The segment sums together sum to the prefix up to boundary `m`.
proof fn lemma_segs<T: CMonoid>(s: Seq<T>, len: nat, m: nat)
    ensures
        fold_z(Seq::new(m, |i: int| fold_z(seg(s, len, i as nat)))) == fold_z(
            s.subrange(0, bnd(s.len(), len, m) as int),
        ),
    decreases m,
{
    let n = s.len();
    lemma_bnd_mono(n, len, 0);
    if m == 0 {
        assert(s.subrange(0, 0) =~= Seq::<T>::empty());
        assert(Seq::new(0, |i: int| fold_z(seg(s, len, i as nat))) =~= Seq::<T>::empty());
    } else {
        let f = Seq::new(m, |i: int| fold_z(seg(s, len, i as nat)));
        assert(f.drop_last() =~= Seq::new((m - 1) as nat, |i: int| fold_z(seg(s, len, i as nat))));
        lemma_segs(s, len, (m - 1) as nat);
        lemma_bnd_mono(n, len, (m - 1) as nat);
        let (b0, b1) = (bnd(n, len, (m - 1) as nat) as int, bnd(n, len, m) as int);
        assert(s.subrange(0, b1) =~= s.subrange(0, b0) + s.subrange(b0, b1));
        lemma_fold_split(s.subrange(0, b0), s.subrange(b0, b1));
    }
}

/// `ceil(n / d) * d >= n`.
pub proof fn lemma_ceil_div(n: nat, d: nat)
    requires
        d >= 1,
    ensures
        ((n + d - 1) as int / d as int) * d >= n,
        (n + d - 1) as int / d as int >= 0,
{
    let x = (n + d - 1) as int;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x, d as int);
    vstd::arithmetic::div_mod::lemma_mod_bound(x, d as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(x, d as int);
    let di = d as int;
    assert((x / di) * di >= n) by (nonlinear_arith)
        requires x == di * (x / di) + x % di, x % di < di, x == n + di - 1;
}

/// Segment sums reduced by a valid `inner` are the segment folds (commutative monoid).
proof fn lemma_seg_sums<T: CMonoid>(s: Seq<T>, len: nat, m: nat, inner: Flat)
    requires
        segs_valid(s.len(), len, m, inner),
    ensures
        seg_sums(s, len, m, inner) =~= Seq::new(m, |i: int| fold_z(seg(s, len, i as nat))),
{
    assert forall|i: int| 0 <= i < m implies #[trigger] seg_sums(s, len, m, inner)[i] == fold_z(seg(s, len, i as nat)) by {
        lemma_bnd_mono(s.len(), len, i as nat);
        assert(flat_valid(inner, seg_len(s.len(), len, i as nat)));
        theorem_flat_order_free(inner, seg(s, len, i as nat));
    }
}

/// Theorem 2 for the flat orders.
pub proof fn theorem_flat_order_free<T: CMonoid>(f: Flat, s: Seq<T>)
    requires
        flat_valid(f, s.len()),
    ensures
        flat_reduce(f, s) == fold_z(s),
{
    match f {
        Flat::Linear => {},
        Flat::Tree { k } => {
            lemma_tree(s, k);
            T::ident(tree(s, k));
        },
        Flat::TwoLevel { k } => {
            lemma_pow2_pos(k);
            lemma_tree(partials(s, pow2(k)), k);
            lemma_partials(s, pow2(k));
        },
    }
}

/// Theorem 2: in every commutative monoid, every valid order equals the order-free sum.
pub proof fn theorem_order_free<T: CMonoid>(o: Order, s: Seq<T>)
    requires
        valid(o, s.len()),
    ensures
        reduce(o, s) == fold_z(s),
{
    let n = s.len();
    match o {
        Order::Linear => {},
        Order::Tree { k } => theorem_flat_order_free(Flat::Tree { k }, s),
        Order::TwoLevel { k } => theorem_flat_order_free(Flat::TwoLevel { k }, s),
        Order::Blocked { t, inner, outer } => {
            let m = ntiles(n, t);
            lemma_ceil_div(n, t);
            lemma_seg_sums(s, t, m, inner);
            theorem_flat_order_free(outer, seg_sums(s, t, m, inner));
            lemma_segs(s, t, m);
            assert(bnd(n, t, m) == n) by (nonlinear_arith) requires m * t >= n, m >= 0;
            assert(s.subrange(0, n as int) =~= s);
        },
        Order::Chunked { c, inner, outer } => {
            let l = chunk_len(n, c);
            lemma_ceil_div(n, c);
            lemma_seg_sums(s, l, c, inner);
            theorem_flat_order_free(outer, seg_sums(s, l, c, inner));
            lemma_segs(s, l, c);
            assert(c * l >= n) by (nonlinear_arith) requires l * c >= n;
            assert(s.subrange(0, n as int) =~= s);
        },
    }
}

// ---------------- f32 facts used by kernels and references ----------------

/// `fold_z` of a prefix grows by one `fadd` per term (the loop invariant of linear accumulation).
pub proof fn lemma_fold_push(s: Seq<f32>, i: int)
    requires
        0 <= i < s.len(),
    ensures
        fold_z(s.take(i + 1)) == fadd(fold_z(s.take(i)), s[i]),
{
    assert(s.take(i + 1).drop_last() =~= s.take(i));
}

/// Congruence of `fold_z` under `feq` of the accumulator (NaN results are nondeterministic in payload).
pub proof fn lemma_fold_feq_step(acc: f32, s: Seq<f32>, i: int)
    requires
        0 <= i < s.len(),
        feq(acc, fold_z(s.take(i))),
    ensures
        feq(fadd(acc, s[i]), fold_z(s.take(i + 1))),
{
    lemma_fold_push(s, i);
    lemma_feq_congruence(acc, fold_z(s.take(i)), s[i], s[i]);
}

/// As `lemma_fold_feq_step`, for a computed term `t` equal to `s[i]` modulo NaN payload (e.g. `f_mul(a, b)`).
pub proof fn lemma_fold_feq_step_term(acc: f32, t: f32, s: Seq<f32>, i: int)
    requires
        0 <= i < s.len(),
        feq(acc, fold_z(s.take(i))),
        feq(t, s[i]),
    ensures
        feq(fadd(acc, t), fold_z(s.take(i + 1))),
{
    lemma_fold_push(s, i);
    lemma_feq_congruence(acc, fold_z(s.take(i)), t, s[i]);
}

/// `tree` respects `feq` of its leaves.
pub proof fn lemma_tree_feq(a: Seq<f32>, b: Seq<f32>, k: nat)
    requires
        a.len() == pow2(k),
        b.len() == pow2(k),
        forall|i: int| 0 <= i < a.len() ==> #[trigger] feq(a[i], b[i]),
    ensures
        feq(tree(a, k), tree(b, k)),
    decreases k,
{
    if k > 0 {
        let h = pow2((k - 1) as nat);
        lemma_pow2_unfold(k);
        let (la, lb) = (level(a, h), level(b, h));
        assert forall|i: int| 0 <= i < la.len() implies #[trigger] feq(la[i], lb[i]) by {
            assert(feq(a[i], b[i]));
            assert(feq(a[i + h], b[i + h]));
            lemma_feq_congruence(a[i], b[i], a[i + h], b[i + h]);
        }
        lemma_tree_feq(la, lb, (k - 1) as nat);
    } else {
        assert(a.len() == 1) by { lemma2_to64(); }
        assert(feq(a[0], b[0]));
    }
}

/// A strided tree splits into the trees over the even-indexed and the odd-indexed leaves.
pub proof fn lemma_tree_split<T: AddOp>(s: Seq<T>, k: nat)
    requires
        k >= 1,
        s.len() == pow2(k),
    ensures
        tree(s, k) == T::op(tree(sub(s, 0, 2, pow2((k - 1) as nat)), (k - 1) as nat),
            tree(sub(s, 1, 2, pow2((k - 1) as nat)), (k - 1) as nat)),
    decreases k,
{
    let h = pow2((k - 1) as nat);
    lemma_pow2_unfold(k);
    if k == 1 {
        assert(h == 1) by { lemma2_to64(); }
        assert(tree(s, k) == tree(level(s, h), 0));
        assert(level(s, h)[0] == T::op(s[0], s[1]));
        assert(sub(s, 0, 2, h)[0] == s[0]);
        assert(sub(s, 1, 2, h)[0] == s[1]);
    } else {
        let l = level(s, h);
        let h2 = pow2((k - 2) as nat);
        lemma_pow2_unfold((k - 1) as nat);
        lemma_tree_split(l, (k - 1) as nat);
        let (e, od) = (sub(s, 0, 2, h), sub(s, 1, 2, h));
        assert(tree(s, k) == tree(l, (k - 1) as nat));
        assert(sub(l, 0, 2, h2) =~= level(e, h2));
        assert(sub(l, 1, 2, h2) =~= level(od, h2));
        assert(tree(e, (k - 1) as nat) == tree(level(e, h2), (k - 2) as nat));
        assert(tree(od, (k - 1) as nat) == tree(level(od, h2), (k - 2) as nat));
    }
}

/// Exec, allocation-free (also on the device): the strided tree over `sub(s, off, st, 2^k)`.
pub fn tree_strided(s: &[f32], off: usize, st: usize, k: u32) -> (r: f32)
    requires
        k <= 60,
        s.len() <= 0x1000_0000_0000_0000,
        off + (pow2(k as nat) - 1) * st < s.len(),
    ensures
        feq(r, tree(sub(s@, off as int, st as int, pow2(k as nat)), k as nat)),
    decreases k,
{
    let ghost ss = sub(s@, off as int, st as int, pow2(k as nat));
    if k == 0 {
        proof {
            lemma2_to64();
            assert(pow2(k as nat) == 1);
            assert(0 * (st as int) == 0);
            assert(ss[0] == s@[off as int]);
        }
        s[off]
    } else {
        let ghost h = pow2((k - 1) as nat);
        proof {
            lemma_pow2_unfold(k as nat);
            lemma_pow2_pos((k - 1) as nat);
            assert(off + st <= off + (2 * h - 1) * st) by (nonlinear_arith) requires h >= 1;
            assert(st <= (2 * h - 1) * st) by (nonlinear_arith) requires h >= 1;
            assert(off + (h - 1) * (2 * st) <= off + (2 * h - 1) * st) by (nonlinear_arith) requires h >= 1;
            assert(off + st + (h - 1) * (2 * st) == off + (2 * h - 1) * st) by (nonlinear_arith);
        }
        let a = tree_strided(s, off, 2 * st, k - 1);
        let b = tree_strided(s, off + st, 2 * st, k - 1);
        proof {
            lemma_tree_split(ss, k as nat);
            let (sa, sb) = (sub(s@, off as int, 2 * st as int, h), sub(s@, off + st as int, 2 * st as int, h));
            assert forall|j: int| 0 <= j < h implies #[trigger] sub(ss, 0, 2, h)[j] == sa[j] by {
                assert((0 + j * 2) * st == j * (2 * st)) by (nonlinear_arith);
            }
            assert forall|j: int| 0 <= j < h implies #[trigger] sub(ss, 1, 2, h)[j] == sb[j] by {
                assert((1 + j * 2) * st == st + j * (2 * st)) by (nonlinear_arith);
            }
            assert(sub(ss, 0, 2, h) =~= sa);
            assert(sub(ss, 1, 2, h) =~= sb);
            lemma_feq_congruence(a, tree(sa, (k - 1) as nat), b, tree(sb, (k - 1) as nat));
            assert(pow2((k - 1) as nat) == h);
        }
        a + b
    }
}

/// Exec: `reduce(Tree { k }, s)` (modulo NaN payload), allocation-free.
pub fn sum_tree(s: &[f32], k: u32) -> (r: f32)
    requires
        k <= 60,
        s.len() == pow2(k as nat),
    ensures
        feq(r, reduce(Order::Tree { k: k as nat }, s@)),
{
    proof {
        lemma_pow2_strictly_increases(k as nat, 61);
        lemma2_to64();
        lemma2_to64_rest();
        assert(sub(s@, 0, 1, pow2(k as nat)) =~= s@);
    }
    let t = tree_strided(s, 0, 1, k);
    proof {
        lemma_feq_congruence(0.0f32, 0.0f32, t, tree(s@, k as nat));
    }
    0.0f32 + t
}

/// `pow2` is injective: at most one `Tree` order is valid for a given number of terms.
pub proof fn lemma_pow2_injective(a: nat, b: nat)
    requires
        pow2(a) == pow2(b),
    ensures
        a == b,
{
    if a < b {
        lemma_pow2_strictly_increases(a, b);
    } else if b < a {
        lemma_pow2_strictly_increases(b, a);
    }
}

/// Exec: `Some(k)` iff `n == 2^k`.
pub fn exact_log2(n: u64) -> (r: Option<u32>)
    requires
        n <= 0x4000_0000_0000_0000,
    ensures
        r matches Some(k) ==> k <= 62 && n == pow2(k as nat),
        r is None ==> forall|k: nat| #[trigger] pow2(k) != n,
{
    let mut p: u64 = 1;
    let mut k: u32 = 0;
    proof {
        lemma2_to64();
        lemma2_to64_rest();
    }
    while p < n
        invariant
            k <= 62,
            p == pow2(k as nat),
            n <= pow2(62),
            pow2(62) == 0x4000_0000_0000_0000,
            k == 0 || pow2((k - 1) as nat) < n,
        decreases 62 - k,
    {
        proof {
            if k >= 62 {
                if k > 62 { lemma_pow2_strictly_increases(62, k as nat); }
            }
            assert(k < 62);
            lemma_pow2_unfold((k + 1) as nat);
            lemma_pow2_strictly_increases(k as nat, 62);
        }
        p = p * 2;
        k = k + 1;
    }
    if p == n {
        Some(k)
    } else {
        proof {
            assert forall|j: nat| #[trigger] pow2(j) != n by {
                if j < k {
                    if j < k - 1 { lemma_pow2_strictly_increases(j, (k - 1) as nat); }
                } else if j > k {
                    lemma_pow2_strictly_increases(k as nat, j);
                }
            }
        }
        None
    }
}

/// Exec: `2^k`.
pub fn pow2_exec(k: u32) -> (r: u64)
    requires
        k <= 62,
    ensures
        r == pow2(k as nat),
{
    let mut p: u64 = 1;
    let mut j: u32 = 0;
    proof {
        lemma2_to64();
        lemma2_to64_rest();
    }
    while j < k
        invariant
            j <= k,
            k <= 62,
            p == pow2(j as nat),
            pow2(62) == 0x4000_0000_0000_0000,
        decreases k - j,
    {
        proof {
            lemma_pow2_unfold((j + 1) as nat);
            if j + 1 < 62 {
                lemma_pow2_strictly_increases((j + 1) as nat, 62);
            }
        }
        p = p * 2;
        j = j + 1;
    }
    p
}

// ---------------- exec reducers over a range `s[lo..hi)` (allocation-free; also on the device) ----------------

/// Exec: zero-initialised linear sum of `s[lo..hi)`, equal (modulo NaN payload) to its `fold_z`.
pub fn sum_linear_range(s: &[f32], lo: usize, hi: usize) -> (r: f32)
    requires
        lo <= hi <= s.len(),
    ensures
        feq(r, fold_z(s@.subrange(lo as int, hi as int))),
{
    let ghost ss = s@.subrange(lo as int, hi as int);
    let mut acc: f32 = 0.0f32;
    let mut i: usize = lo;
    assert(ss.take(0) =~= Seq::<f32>::empty());
    while i < hi
        invariant
            lo <= i <= hi,
            hi <= s.len(),
            ss == s@.subrange(lo as int, hi as int),
            feq(acc, fold_z(ss.take(i - lo))),
        decreases hi - i,
    {
        proof {
            lemma_fold_feq_step(acc, ss, i - lo);
        }
        acc = acc + s[i];
        i = i + 1;
    }
    assert(ss.take(hi - lo) =~= ss);
    acc
}

/// Exec: zero-initialised linear sum of a vector, equal (modulo NaN payload) to `reduce(Linear, s)`.
pub fn sum_linear(s: &[f32]) -> (r: f32)
    ensures
        feq(r, reduce(Order::Linear, s@)),
{
    let r = sum_linear_range(s, 0, s.len());
    assert(s@.subrange(0, s.len() as int) =~= s@);
    r
}

/// Exec: the `Tree { k }` sum of `s[lo .. lo + 2^k)`.
pub fn sum_tree_range(s: &[f32], lo: usize, k: u32) -> (r: f32)
    requires
        k <= 40,
        s.len() <= 0x100_0000_0000,
        lo + pow2(k as nat) <= s.len(),
    ensures
        feq(r, flat_reduce(Flat::Tree { k: k as nat }, s@.subrange(lo as int, lo + pow2(k as nat)))),
{
    proof {
        lemma_pow2_pos(k as nat);
        assert(sub(s@, lo as int, 1, pow2(k as nat)) =~= s@.subrange(lo as int, lo + pow2(k as nat)));
    }
    let t = tree_strided(s, lo, 1, k);
    proof {
        lemma_feq_congruence(0.0f32, 0.0f32, t, tree(s@.subrange(lo as int, lo + pow2(k as nat)), k as nat));
    }
    0.0f32 + t
}

/// Exec: partial `t` of `TwoLevel` with `p` partials over `s[lo..hi)`: what thread `t` sums in registers.
pub fn sum_strided_range(s: &[f32], lo: usize, hi: usize, t: usize, p: usize) -> (r: f32)
    requires
        lo <= hi <= s.len(),
        s.len() <= 0x100_0000_0000,
        t < p,
        p <= 0x10_0000,
    ensures
        feq(r, partials(s@.subrange(lo as int, hi as int), p as nat)[t as int]),
{
    let ghost ss = s@.subrange(lo as int, hi as int);
    let ghost n = (hi - lo) as nat;
    let ghost c = cnt(n, t as nat, p as nat);
    let ghost g = sub(ss, t as int, p as int, c);
    let mut acc: f32 = 0.0f32;
    let mut i: usize = lo + t;
    let ghost mut j: int = 0;
    assert(g.take(0) =~= Seq::<f32>::empty());
    while i < hi
        invariant
            lo <= hi <= s.len(),
            s.len() <= 0x100_0000_0000,
            t < p,
            p <= 0x10_0000,
            ss == s@.subrange(lo as int, hi as int),
            n == hi - lo,
            c == cnt(n, t as nat, p as nat),
            g == sub(ss, t as int, p as int, c),
            0 <= j <= c,
            i as int == lo + t + j * p,
            feq(acc, fold_z(g.take(j))),
        decreases hi + p - i,
    {
        proof {
            lemma_cnt_bound(n, t as nat, p as nat, j);
            lemma_fold_feq_step(acc, g, j);
        }
        acc = acc + s[i];
        i = i + p;
        proof {
            j = j + 1;
            assert(i as int == lo + t + j * p) by (nonlinear_arith)
                requires i as int == lo + t + (j - 1) * p + p;
        }
    }
    proof {
        lemma_cnt_bound(n, t as nat, p as nat, j);
        assert(g.take(c as int) =~= g);
    }
    acc
}

/// Exec: the strided tree over `sub(partials(s[lo..hi), p), off, st, 2^k)`, each leaf summed in place.
pub fn twolevel_tree(s: &[f32], lo: usize, hi: usize, p: usize, off: usize, st: usize, k: u32) -> (r: f32)
    requires
        lo <= hi <= s.len(),
        s.len() <= 0x100_0000_0000,
        p <= 0x10_0000,
        k <= 20,
        off + (pow2(k as nat) - 1) * st < p,
    ensures
        feq(r, tree(sub(partials(s@.subrange(lo as int, hi as int), p as nat), off as int, st as int, pow2(k as nat)), k as nat)),
    decreases k,
{
    let ghost pt = partials(s@.subrange(lo as int, hi as int), p as nat);
    let ghost ss = sub(pt, off as int, st as int, pow2(k as nat));
    if k == 0 {
        proof {
            lemma2_to64();
            assert(pow2(k as nat) == 1);
            assert(0 * (st as int) == 0);
            assert(ss[0] == pt[off as int]);
        }
        sum_strided_range(s, lo, hi, off, p)
    } else {
        let ghost h = pow2((k - 1) as nat);
        proof {
            lemma_pow2_unfold(k as nat);
            lemma_pow2_pos((k - 1) as nat);
            assert(off + st <= off + (2 * h - 1) * st) by (nonlinear_arith) requires h >= 1;
            assert(st <= (2 * h - 1) * st) by (nonlinear_arith) requires h >= 1;
            assert(off + (h - 1) * (2 * st) <= off + (2 * h - 1) * st) by (nonlinear_arith) requires h >= 1;
            assert(off + st + (h - 1) * (2 * st) == off + (2 * h - 1) * st) by (nonlinear_arith);
        }
        let a = twolevel_tree(s, lo, hi, p, off, 2 * st, k - 1);
        let b = twolevel_tree(s, lo, hi, p, off + st, 2 * st, k - 1);
        proof {
            lemma_tree_split(ss, k as nat);
            let (sa, sb) = (sub(pt, off as int, 2 * st as int, h), sub(pt, off + st as int, 2 * st as int, h));
            assert forall|j: int| 0 <= j < h implies #[trigger] sub(ss, 0, 2, h)[j] == sa[j] by {
                assert((0 + j * 2) * st == j * (2 * st)) by (nonlinear_arith);
            }
            assert forall|j: int| 0 <= j < h implies #[trigger] sub(ss, 1, 2, h)[j] == sb[j] by {
                assert((1 + j * 2) * st == st + j * (2 * st)) by (nonlinear_arith);
            }
            assert(sub(ss, 0, 2, h) =~= sa);
            assert(sub(ss, 1, 2, h) =~= sb);
            lemma_feq_congruence(a, tree(sa, (k - 1) as nat), b, tree(sb, (k - 1) as nat));
            assert(pow2((k - 1) as nat) == h);
        }
        a + b
    }
}

/// Exec: the `TwoLevel(2^k)` sum of `s[lo..hi)`.
pub fn sum_twolevel_range(s: &[f32], lo: usize, hi: usize, k: u32) -> (r: f32)
    requires
        lo <= hi <= s.len(),
        s.len() <= 0x100_0000_0000,
        k <= 20,
    ensures
        feq(r, flat_reduce(Flat::TwoLevel { k: k as nat }, s@.subrange(lo as int, hi as int))),
{
    let p = pow2_exec(k) as usize;
    proof {
        lemma_pow2_pos(k as nat);
        lemma2_to64();
        if k < 20 {
            lemma_pow2_strictly_increases(k as nat, 20);
        }
        let pt = partials(s@.subrange(lo as int, hi as int), p as nat);
        assert(sub(pt, 0, 1, pow2(k as nat)) =~= pt);
    }
    twolevel_tree(s, lo, hi, p, 0, 1, k)
}

/// A flat order, executable (bounded parameters).
pub enum FlatX {
    Linear,
    Tree { k: u32 },
    TwoLevel { k: u32 },
}

impl FlatX {
    pub open spec fn view(&self) -> Flat {
        match *self {
            FlatX::Linear => Flat::Linear,
            FlatX::Tree { k } => Flat::Tree { k: k as nat },
            FlatX::TwoLevel { k } => Flat::TwoLevel { k: k as nat },
        }
    }

    pub open spec fn wf(&self) -> bool {
        match *self {
            FlatX::Linear => true,
            FlatX::Tree { k } => k <= 40,
            FlatX::TwoLevel { k } => k <= 20,
        }
    }
}

/// Exec: `s[lo..hi)` reduced by the flat order `f` (valid for it).
pub fn reduce_flat_range(f: &FlatX, s: &[f32], lo: usize, hi: usize) -> (r: f32)
    requires
        f.wf(),
        lo <= hi <= s.len(),
        s.len() <= 0x100_0000_0000,
        flat_valid(f@, (hi - lo) as nat),
    ensures
        feq(r, flat_reduce(f@, s@.subrange(lo as int, hi as int))),
{
    match f {
        FlatX::Linear => sum_linear_range(s, lo, hi),
        FlatX::Tree { k } => sum_tree_range(s, lo, *k),
        FlatX::TwoLevel { k } => sum_twolevel_range(s, lo, hi, *k),
    }
}

/// Exec: `flat_valid(f, n)`.
pub fn flat_valid_exec(f: &FlatX, n: u64) -> (r: bool)
    requires
        f.wf(),
        n <= 0x4000_0000_0000_0000,
    ensures
        r == flat_valid(f@, n as nat),
{
    match f {
        FlatX::Tree { k } => match exact_log2(n) {
            Some(j) => {
                proof {
                    if j != *k && pow2(j as nat) == pow2(*k as nat) {
                        lemma_pow2_injective(j as nat, *k as nat);
                    }
                }
                j == *k
            },
            None => false,
        },
        _ => true,
    }
}

// ---------------- exec reducers over segment sums (Blocked, Chunked; allocation-free) ----------------

/// Exec: `bnd(n, len, i)` without overflow.
pub fn bnd_exec(n: u64, len: u64, i: u64) -> (r: u64)
    requires
        n <= 0x100_0000_0000,
    ensures
        r == bnd(n as nat, len as nat, i as nat),
        r <= n,
{
    if len == 0 {
        assert(i * 0 == 0) by (nonlinear_arith);
        return 0;
    }
    let q = n / len;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, len as int);
        vstd::arithmetic::div_mod::lemma_mod_bound(n as int, len as int);
    }
    if i <= q {
        assert(i * len <= n) by (nonlinear_arith)
            requires i <= q, n == len * q + n % len, n % len >= 0, len >= 1;
        i * len
    } else {
        assert(i * len > n) by (nonlinear_arith)
            requires i >= q + 1, n == len * q + n % len, n % len < len, len >= 1;
        n
    }
}

/// Exec: segment sum `i` of `seg_sums(s, len, m, inner)`.
pub fn seg_get(s: &[f32], len: u64, m: u64, inner: &FlatX, i: u64) -> (r: f32)
    requires
        s.len() <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(),
        i < m,
        segs_valid(s.len() as nat, len as nat, m as nat, inner@),
    ensures
        feq(r, seg_sums(s@, len as nat, m as nat, inner@)[i as int]),
{
    let n = s.len() as u64;
    let lo = bnd_exec(n, len, i);
    let hi = bnd_exec(n, len, i + 1);
    proof {
        lemma_bnd_mono(n as nat, len as nat, i as nat);
        assert(flat_valid(inner@, seg_len(n as nat, len as nat, i as nat)));
    }
    reduce_flat_range(inner, s, lo as usize, hi as usize)
}

/// Exec: the linear sum of the segment sums.
pub fn seg_linear(s: &[f32], len: u64, m: u64, inner: &FlatX) -> (r: f32)
    requires
        s.len() <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(),
        segs_valid(s.len() as nat, len as nat, m as nat, inner@),
    ensures
        feq(r, fold_z(seg_sums(s@, len as nat, m as nat, inner@))),
{
    let ghost v = seg_sums(s@, len as nat, m as nat, inner@);
    let mut acc: f32 = 0.0f32;
    let mut i: u64 = 0;
    assert(v.take(0) =~= Seq::<f32>::empty());
    while i < m
        invariant
            s.len() <= 0x100_0000_0000,
            m <= 0x200_0000_0000,
            inner.wf(),
            segs_valid(s.len() as nat, len as nat, m as nat, inner@),
            v == seg_sums(s@, len as nat, m as nat, inner@),
            i <= m,
            feq(acc, fold_z(v.take(i as int))),
        decreases m - i,
    {
        let x = seg_get(s, len, m, inner, i);
        proof {
            lemma_fold_feq_step_term(acc, x, v, i as int);
        }
        acc = acc + x;
        i = i + 1;
    }
    assert(v.take(m as int) =~= v);
    acc
}

/// Exec: partial `t` of `TwoLevel` with `p` partials over the segment sums.
pub fn seg_strided(s: &[f32], len: u64, m: u64, inner: &FlatX, t: u64, p: u64) -> (r: f32)
    requires
        s.len() <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(),
        segs_valid(s.len() as nat, len as nat, m as nat, inner@),
        t < p,
        p <= 0x10_0000,
    ensures
        feq(r, partials(seg_sums(s@, len as nat, m as nat, inner@), p as nat)[t as int]),
{
    let ghost v = seg_sums(s@, len as nat, m as nat, inner@);
    let ghost c = cnt(m as nat, t as nat, p as nat);
    let ghost g = sub(v, t as int, p as int, c);
    let mut acc: f32 = 0.0f32;
    let mut i: u64 = t;
    let ghost mut j: int = 0;
    assert(g.take(0) =~= Seq::<f32>::empty());
    while i < m
        invariant
            s.len() <= 0x100_0000_0000,
            m <= 0x200_0000_0000,
            inner.wf(),
            segs_valid(s.len() as nat, len as nat, m as nat, inner@),
            t < p,
            p <= 0x10_0000,
            v == seg_sums(s@, len as nat, m as nat, inner@),
            c == cnt(m as nat, t as nat, p as nat),
            g == sub(v, t as int, p as int, c),
            0 <= j <= c,
            i as int == t + j * p,
            feq(acc, fold_z(g.take(j))),
        decreases m + p - i,
    {
        let x = seg_get(s, len, m, inner, i);
        proof {
            lemma_cnt_bound(m as nat, t as nat, p as nat, j);
            lemma_fold_feq_step_term(acc, x, g, j);
        }
        acc = acc + x;
        i = i + p;
        proof {
            j = j + 1;
            assert(i as int == t + j * p) by (nonlinear_arith) requires i as int == t + (j - 1) * p + p;
        }
    }
    proof {
        lemma_cnt_bound(m as nat, t as nat, p as nat, j);
        assert(g.take(c as int) =~= g);
    }
    acc
}

/// Exec: the strided tree over `sub(seg_sums(..), off, st, 2^k)`.
pub fn seg_tree(s: &[f32], len: u64, m: u64, inner: &FlatX, off: u64, st: u64, k: u32) -> (r: f32)
    requires
        s.len() <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(),
        segs_valid(s.len() as nat, len as nat, m as nat, inner@),
        k <= 41,
        off + (pow2(k as nat) - 1) * st < m,
    ensures
        feq(r, tree(sub(seg_sums(s@, len as nat, m as nat, inner@), off as int, st as int, pow2(k as nat)), k as nat)),
    decreases k,
{
    let ghost v = seg_sums(s@, len as nat, m as nat, inner@);
    let ghost ss = sub(v, off as int, st as int, pow2(k as nat));
    if k == 0 {
        proof {
            lemma2_to64();
            assert(pow2(k as nat) == 1);
            assert(0 * (st as int) == 0);
            assert(ss[0] == v[off as int]);
        }
        seg_get(s, len, m, inner, off)
    } else {
        let ghost h = pow2((k - 1) as nat);
        proof {
            lemma_pow2_unfold(k as nat);
            lemma_pow2_pos((k - 1) as nat);
            assert(off + st <= off + (2 * h - 1) * st) by (nonlinear_arith) requires h >= 1;
            assert(st <= (2 * h - 1) * st) by (nonlinear_arith) requires h >= 1;
            assert(off + (h - 1) * (2 * st) <= off + (2 * h - 1) * st) by (nonlinear_arith) requires h >= 1;
            assert(off + st + (h - 1) * (2 * st) == off + (2 * h - 1) * st) by (nonlinear_arith);
        }
        let a = seg_tree(s, len, m, inner, off, 2 * st, k - 1);
        let b = seg_tree(s, len, m, inner, off + st, 2 * st, k - 1);
        proof {
            lemma_tree_split(ss, k as nat);
            let (sa, sb) = (sub(v, off as int, 2 * st as int, h), sub(v, off + st as int, 2 * st as int, h));
            assert forall|j: int| 0 <= j < h implies #[trigger] sub(ss, 0, 2, h)[j] == sa[j] by {
                assert((0 + j * 2) * st == j * (2 * st)) by (nonlinear_arith);
            }
            assert forall|j: int| 0 <= j < h implies #[trigger] sub(ss, 1, 2, h)[j] == sb[j] by {
                assert((1 + j * 2) * st == st + j * (2 * st)) by (nonlinear_arith);
            }
            assert(sub(ss, 0, 2, h) =~= sa);
            assert(sub(ss, 1, 2, h) =~= sb);
            lemma_feq_congruence(a, tree(sa, (k - 1) as nat), b, tree(sb, (k - 1) as nat));
            assert(pow2((k - 1) as nat) == h);
        }
        a + b
    }
}

/// Exec: the strided tree over `sub(partials(seg_sums(..), p), off, st, 2^k)`.
pub fn seg_twolevel_tree(s: &[f32], len: u64, m: u64, inner: &FlatX, p: u64, off: u64, st: u64, k: u32) -> (r: f32)
    requires
        s.len() <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(),
        segs_valid(s.len() as nat, len as nat, m as nat, inner@),
        p <= 0x10_0000,
        k <= 20,
        off + (pow2(k as nat) - 1) * st < p,
    ensures
        feq(r, tree(sub(partials(seg_sums(s@, len as nat, m as nat, inner@), p as nat), off as int, st as int, pow2(k as nat)), k as nat)),
    decreases k,
{
    let ghost pt = partials(seg_sums(s@, len as nat, m as nat, inner@), p as nat);
    let ghost ss = sub(pt, off as int, st as int, pow2(k as nat));
    if k == 0 {
        proof {
            lemma2_to64();
            assert(pow2(k as nat) == 1);
            assert(0 * (st as int) == 0);
            assert(ss[0] == pt[off as int]);
        }
        seg_strided(s, len, m, inner, off, p)
    } else {
        let ghost h = pow2((k - 1) as nat);
        proof {
            lemma_pow2_unfold(k as nat);
            lemma_pow2_pos((k - 1) as nat);
            assert(off + st <= off + (2 * h - 1) * st) by (nonlinear_arith) requires h >= 1;
            assert(st <= (2 * h - 1) * st) by (nonlinear_arith) requires h >= 1;
            assert(off + (h - 1) * (2 * st) <= off + (2 * h - 1) * st) by (nonlinear_arith) requires h >= 1;
            assert(off + st + (h - 1) * (2 * st) == off + (2 * h - 1) * st) by (nonlinear_arith);
        }
        let a = seg_twolevel_tree(s, len, m, inner, p, off, 2 * st, k - 1);
        let b = seg_twolevel_tree(s, len, m, inner, p, off + st, 2 * st, k - 1);
        proof {
            lemma_tree_split(ss, k as nat);
            let (sa, sb) = (sub(pt, off as int, 2 * st as int, h), sub(pt, off + st as int, 2 * st as int, h));
            assert forall|j: int| 0 <= j < h implies #[trigger] sub(ss, 0, 2, h)[j] == sa[j] by {
                assert((0 + j * 2) * st == j * (2 * st)) by (nonlinear_arith);
            }
            assert forall|j: int| 0 <= j < h implies #[trigger] sub(ss, 1, 2, h)[j] == sb[j] by {
                assert((1 + j * 2) * st == st + j * (2 * st)) by (nonlinear_arith);
            }
            assert(sub(ss, 0, 2, h) =~= sa);
            assert(sub(ss, 1, 2, h) =~= sb);
            lemma_feq_congruence(a, tree(sa, (k - 1) as nat), b, tree(sb, (k - 1) as nat));
            assert(pow2((k - 1) as nat) == h);
        }
        a + b
    }
}

/// Exec: the segment sums reduced by the flat order `outer`.
pub fn reduce_segs(s: &[f32], len: u64, m: u64, inner: &FlatX, outer: &FlatX) -> (r: f32)
    requires
        s.len() <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(),
        outer.wf(),
        segs_valid(s.len() as nat, len as nat, m as nat, inner@),
        flat_valid(outer@, m as nat),
    ensures
        feq(r, flat_reduce(outer@, seg_sums(s@, len as nat, m as nat, inner@))),
{
    let ghost v = seg_sums(s@, len as nat, m as nat, inner@);
    match outer {
        FlatX::Linear => seg_linear(s, len, m, inner),
        FlatX::Tree { k } => {
            proof {
                assert(sub(v, 0, 1, pow2(*k as nat)) =~= v);
                lemma_pow2_pos(*k as nat);
            }
            let t = seg_tree(s, len, m, inner, 0, 1, *k);
            proof {
                lemma_feq_congruence(0.0f32, 0.0f32, t, tree(v, *k as nat));
            }
            0.0f32 + t
        },
        FlatX::TwoLevel { k } => {
            let p = pow2_exec(*k);
            proof {
                lemma_pow2_pos(*k as nat);
                lemma2_to64();
                if *k < 20 {
                    lemma_pow2_strictly_increases(*k as nat, 20);
                }
                assert(sub(partials(v, p as nat), 0, 1, pow2(*k as nat)) =~= partials(v, p as nat));
            }
            seg_twolevel_tree(s, len, m, inner, p, 0, 1, *k)
        },
    }
}

// ---------------- the G2 relations ----------------

/// Elementwise `feq` of two term sequences.
pub open spec fn seq_feq(a: Seq<f32>, b: Seq<f32>) -> bool {
    a.len() == b.len() && forall|i: int| 0 <= i < a.len() ==> #[trigger] feq(a[i], b[i])
}

/// `fold_z` respects `seq_feq`.
pub proof fn lemma_fold_feq(a: Seq<f32>, b: Seq<f32>)
    requires
        seq_feq(a, b),
    ensures
        feq(fold_z(a), fold_z(b)),
    decreases a.len(),
{
    if a.len() > 0 {
        let (a1, b1) = (a.drop_last(), b.drop_last());
        assert(feq(a.last(), b.last()));
        assert forall|i: int| 0 <= i < a1.len() implies #[trigger] feq(a1[i], b1[i]) by {
            assert(feq(a[i], b[i]));
        }
        lemma_fold_feq(a1, b1);
        lemma_feq_congruence(fold_z(a1), fold_z(b1), a.last(), b.last());
    }
}

/// The `TwoLevel` partials respect `seq_feq`.
pub proof fn lemma_partials_feq(a: Seq<f32>, b: Seq<f32>, p: nat)
    requires
        seq_feq(a, b),
        p >= 1,
    ensures
        seq_feq(partials(a, p), partials(b, p)),
{
    assert forall|t: int| 0 <= t < p implies #[trigger] feq(partials(a, p)[t], partials(b, p)[t]) by {
        let c = cnt(a.len(), t as nat, p);
        let (sa, sb) = (sub(a, t, p as int, c), sub(b, t, p as int, c));
        assert forall|j: int| 0 <= j < c implies #[trigger] feq(sa[j], sb[j]) by {
            lemma_cnt_bound(a.len(), t as nat, p, j);
            assert(feq(a[t + j * p], b[t + j * p]));
        }
        lemma_fold_feq(sa, sb);
    }
}

/// Every flat order respects `seq_feq`.
pub proof fn lemma_flat_reduce_feq(f: Flat, a: Seq<f32>, b: Seq<f32>)
    requires
        seq_feq(a, b),
        flat_valid(f, a.len()),
    ensures
        feq(flat_reduce(f, a), flat_reduce(f, b)),
{
    match f {
        Flat::Linear => lemma_fold_feq(a, b),
        Flat::Tree { k } => {
            lemma_tree_feq(a, b, k);
            lemma_feq_congruence(0.0f32, 0.0f32, tree(a, k), tree(b, k));
        },
        Flat::TwoLevel { k } => {
            lemma_pow2_pos(k);
            lemma_partials_feq(a, b, pow2(k));
            lemma_tree_feq(partials(a, pow2(k)), partials(b, pow2(k)), k);
        },
    }
}

/// Segment sums respect `seq_feq`.
proof fn lemma_seg_sums_feq(a: Seq<f32>, b: Seq<f32>, len: nat, m: nat, inner: Flat)
    requires
        seq_feq(a, b),
        segs_valid(a.len(), len, m, inner),
    ensures
        seq_feq(seg_sums(a, len, m, inner), seg_sums(b, len, m, inner)),
{
    assert forall|i: int| 0 <= i < m implies #[trigger] feq(seg_sums(a, len, m, inner)[i], seg_sums(b, len, m, inner)[i]) by {
        lemma_bnd_mono(a.len(), len, i as nat);
        let (sa, sb) = (seg(a, len, i as nat), seg(b, len, i as nat));
        assert forall|j: int| 0 <= j < sa.len() implies #[trigger] feq(sa[j], sb[j]) by {
            assert(feq(a[bnd(a.len(), len, i as nat) + j], b[bnd(a.len(), len, i as nat) + j]));
        }
        assert(flat_valid(inner, seg_len(a.len(), len, i as nat)));
        lemma_flat_reduce_feq(inner, sa, sb);
    }
}

/// Every order respects `seq_feq`.
pub proof fn lemma_reduce_feq(o: Order, a: Seq<f32>, b: Seq<f32>)
    requires
        seq_feq(a, b),
        valid(o, a.len()),
    ensures
        feq(reduce(o, a), reduce(o, b)),
{
    match o {
        Order::Linear => lemma_fold_feq(a, b),
        Order::Tree { k } => lemma_flat_reduce_feq(Flat::Tree { k }, a, b),
        Order::TwoLevel { k } => lemma_flat_reduce_feq(Flat::TwoLevel { k }, a, b),
        Order::Blocked { t, inner, outer } => {
            let m = ntiles(a.len(), t);
            lemma_seg_sums_feq(a, b, t, m, inner);
            lemma_flat_reduce_feq(outer, seg_sums(a, t, m, inner), seg_sums(b, t, m, inner));
        },
        Order::Chunked { c, inner, outer } => {
            let l = chunk_len(a.len(), c);
            lemma_seg_sums_feq(a, b, l, c, inner);
            lemma_flat_reduce_feq(outer, seg_sums(a, l, c, inner), seg_sums(b, l, c, inner));
        },
    }
}

/// `v` is the value of `s` in some valid order, modulo NaN sign/payload: the order-free G2 relation of one
/// output. Task specs state the stronger declared-order relation `in_order`, which implies it.
pub open spec fn in_some_order(v: f32, s: Seq<f32>) -> bool {
    exists|o: Order| valid(o, s.len()) && feq(v, #[trigger] reduce(o, s))
}

/// `in_some_order` depends on the terms only modulo NaN sign/payload.
pub proof fn lemma_in_some_order_feq(v: f32, a: Seq<f32>, b: Seq<f32>)
    requires
        seq_feq(a, b),
    ensures
        in_some_order(v, a) == in_some_order(v, b),
{
    if in_some_order(v, a) {
        let o = choose|o: Order| valid(o, a.len()) && feq(v, #[trigger] reduce(o, a));
        lemma_reduce_feq(o, a, b);
    }
    if in_some_order(v, b) {
        let o = choose|o: Order| valid(o, b.len()) && feq(v, #[trigger] reduce(o, b));
        assert forall|i: int| 0 <= i < b.len() implies #[trigger] feq(b[i], a[i]) by {
            assert(feq(a[i], b[i]));
        }
        lemma_reduce_feq(o, b, a);
    }
}

/// `v` is the value of `s` in the order `o`, and `o` is valid for `s`, modulo NaN sign/payload. A task spec
/// states each output with this relation for an order `o` that is a parameter of its postcondition; every
/// kernel declares the `o` it realises. It implies the order-free G2 relation `in_some_order`.
pub open spec fn in_order(v: f32, s: Seq<f32>, o: Order) -> bool {
    valid(o, s.len()) && feq(v, reduce(o, s))
}

pub proof fn lemma_in_order_some(v: f32, s: Seq<f32>, o: Order)
    requires
        in_order(v, s, o),
    ensures
        in_some_order(v, s),
{
}

/// `in_order` depends on the terms only modulo NaN sign/payload.
pub proof fn lemma_in_order_feq(v: f32, a: Seq<f32>, b: Seq<f32>, o: Order)
    requires
        seq_feq(a, b),
    ensures
        in_order(v, a, o) == in_order(v, b, o),
{
    if valid(o, a.len()) {
        lemma_reduce_feq(o, a, b);
    }
}

/// ... and on the value only modulo NaN sign/payload.
pub proof fn lemma_in_order_feq_value(v: f32, w: f32, s: Seq<f32>, o: Order)
    requires
        feq(v, w),
    ensures
        in_order(v, s, o) == in_order(w, s, o),
{
}

// ---------------- executable orders ----------------

/// An executable order (the exec counterpart of `Order`, with bounded parameters). Harness order codes
/// (`kbv.adapters.order_code`) decode to it with `order_from_code`.
pub enum OrderX {
    Linear,
    Tree { k: u32 },
    TwoLevel { k: u32 },
    Blocked { t: u64, inner: FlatX, outer: FlatX },
    Chunked { c: u64, inner: FlatX, outer: FlatX },
}

impl OrderX {
    pub open spec fn view(&self) -> Order {
        match self {
            OrderX::Linear => Order::Linear,
            OrderX::Tree { k } => Order::Tree { k: *k as nat },
            OrderX::TwoLevel { k } => Order::TwoLevel { k: *k as nat },
            OrderX::Blocked { t, inner, outer } => Order::Blocked { t: *t as nat, inner: inner@, outer: outer@ },
            OrderX::Chunked { c, inner, outer } => Order::Chunked { c: *c as nat, inner: inner@, outer: outer@ },
        }
    }

    /// Bounds the exec reducers need.
    pub open spec fn wf(&self) -> bool {
        match self {
            OrderX::Linear => true,
            OrderX::Tree { k } => *k <= 40,
            OrderX::TwoLevel { k } => *k <= 20,
            OrderX::Blocked { t, inner, outer } => 1 <= *t <= 0x100_0000_0000 && inner.wf() && outer.wf(),
            OrderX::Chunked { c, inner, outer } => 1 <= *c <= 0x100_0000_0000 && inner.wf() && outer.wf(),
        }
    }
}

fn flat_from_code(kind: u64, a: u64) -> (r: Option<FlatX>)
    ensures
        r matches Some(f) ==> f.wf(),
{
    if kind == 0 && a == 0 {
        Some(FlatX::Linear)
    } else if kind == 1 && a <= 40 {
        Some(FlatX::Tree { k: a as u32 })
    } else if kind == 2 && a <= 20 {
        Some(FlatX::TwoLevel { k: a as u32 })
    } else {
        None
    }
}

/// Decodes a six-word order code `[kind, a, inner kind, inner a, outer kind, outer a]` (kbv.adapters.order_code):
/// kind 0 `Linear`, 1 `Tree { k: a }`, 2 `TwoLevel { k: a }`, 3 `Blocked { t: a, .. }`, 4 `Chunked { c: a, .. }`;
/// flat kinds 0-2 for inner/outer. Unused words must be zero. `None` for anything else.
pub fn order_from_code(code: &[u64]) -> (r: Option<OrderX>)
    ensures
        r matches Some(o) ==> o.wf(),
{
    if code.len() != 6 {
        return None;
    }
    let (kind, a) = (code[0], code[1]);
    if kind <= 2 {
        if code[2] != 0 || code[3] != 0 || code[4] != 0 || code[5] != 0 {
            return None;
        }
        return match flat_from_code(kind, a) {
            Some(FlatX::Linear) => Some(OrderX::Linear),
            Some(FlatX::Tree { k }) => Some(OrderX::Tree { k }),
            Some(FlatX::TwoLevel { k }) => Some(OrderX::TwoLevel { k }),
            None => None,
        };
    }
    if (kind == 3 || kind == 4) && 1 <= a && a <= 0x100_0000_0000 {
        match (flat_from_code(code[2], code[3]), flat_from_code(code[4], code[5])) {
            (Some(inner), Some(outer)) => {
                if kind == 3 {
                    Some(OrderX::Blocked { t: a, inner, outer })
                } else {
                    Some(OrderX::Chunked { c: a, inner, outer })
                }
            },
            _ => None,
        }
    } else {
        None
    }
}

/// Exec: `segs_valid(n, len, m, inner)`.
pub fn segs_valid_exec(n: u64, len: u64, m: u64, inner: &FlatX) -> (r: bool)
    requires
        n <= 0x100_0000_0000,
        m <= 0x200_0000_0000,
        inner.wf(),
    ensures
        r == segs_valid(n as nat, len as nat, m as nat, inner@),
{
    match inner {
        FlatX::Tree { k } => {
            let mut i: u64 = 0;
            while i < m
                invariant
                    n <= 0x100_0000_0000,
                    m <= 0x200_0000_0000,
                    inner.wf(),
                    *inner == (FlatX::Tree { k: *k }),
                    i <= m,
                    forall|j: nat| j < i ==> flat_valid(inner@, #[trigger] seg_len(n as nat, len as nat, j)),
                decreases m - i,
            {
                let lo = bnd_exec(n, len, i);
                let hi = bnd_exec(n, len, i + 1);
                proof {
                    lemma_bnd_mono(n as nat, len as nat, i as nat);
                }
                if !flat_valid_exec(inner, hi - lo) {
                    assert(!flat_valid(inner@, seg_len(n as nat, len as nat, i as nat)));
                    return false;
                }
                i = i + 1;
            }
            true
        },
        _ => true,
    }
}

/// Exec: `valid(o, n)`.
pub fn valid_exec(o: &OrderX, n: u64) -> (r: bool)
    requires
        o.wf(),
        n <= 0x100_0000_0000,
    ensures
        r == valid(o@, n as nat),
{
    match o {
        OrderX::Linear => true,
        OrderX::Tree { k } => flat_valid_exec(&FlatX::Tree { k: *k }, n),
        OrderX::TwoLevel { k } => true,
        OrderX::Blocked { t, inner, outer } => {
            let m = (n + *t - 1) / *t;
            proof {
                vstd::arithmetic::div_mod::lemma_div_is_ordered((n + *t - 1) as int, 0x200_0000_0000, *t as int);
                vstd::arithmetic::div_mod::lemma_div_basics(0x200_0000_0000);
            }
            segs_valid_exec(n, *t, m, inner) && flat_valid_exec(outer, m)
        },
        OrderX::Chunked { c, inner, outer } => {
            let l = (n + *c - 1) / *c;
            segs_valid_exec(n, l, *c, inner) && flat_valid_exec(outer, *c)
        },
    }
}

fn is_tree(f: &FlatX) -> (r: bool)
    ensures
        r == (f@ is Tree),
{
    match f {
        FlatX::Tree { k } => true,
        _ => false,
    }
}

/// Exec: `true` only for an order valid for every number of terms (for outputs whose term count varies).
pub fn valid_for_all(o: &OrderX) -> (r: bool)
    requires
        o.wf(),
    ensures
        r ==> forall|m: nat| #[trigger] valid(o@, m),
{
    match o {
        OrderX::Linear => true,
        OrderX::TwoLevel { k } => true,
        OrderX::Blocked { t, inner, outer } => !is_tree(inner) && !is_tree(outer),
        OrderX::Chunked { c, inner, outer } => !is_tree(inner) && !is_tree(outer),
        OrderX::Tree { k } => false,
    }
}

/// Exec: `s` reduced in the order `o` (which must be valid for `s`), modulo NaN payload; allocation-free.
pub fn reduce_order(o: &OrderX, s: &[f32]) -> (r: f32)
    requires
        o.wf(),
        s.len() <= 0x100_0000_0000,
        valid(o@, s.len() as nat),
    ensures
        feq(r, reduce(o@, s@)),
{
    let n = s.len();
    match o {
        OrderX::Linear => sum_linear(s),
        OrderX::Tree { k } => {
            let r = sum_tree_range(s, 0, *k);
            assert(s@.subrange(0, n as int) =~= s@);
            r
        },
        OrderX::TwoLevel { k } => {
            let r = sum_twolevel_range(s, 0, n, *k);
            assert(s@.subrange(0, n as int) =~= s@);
            r
        },
        OrderX::Blocked { t, inner, outer } => {
            let m = (n as u64 + *t - 1) / *t;
            proof {
                vstd::arithmetic::div_mod::lemma_div_is_ordered((n + *t - 1) as int, 0x200_0000_0000, *t as int);
                vstd::arithmetic::div_mod::lemma_div_basics(0x200_0000_0000);
            }
            reduce_segs(s, *t, m, inner, outer)
        },
        OrderX::Chunked { c, inner, outer } => {
            let l = (n as u64 + *c - 1) / *c;
            reduce_segs(s, l, *c, inner, outer)
        },
    }
}

/// Exec: decides `in_order(v, s, o)`.
pub fn check_in_order(v: f32, s: &[f32], o: &OrderX) -> (r: bool)
    requires
        o.wf(),
        s.len() <= 0x100_0000_0000,
    ensures
        r == in_order(v, s@, o@),
{
    if !valid_exec(o, s.len() as u64) {
        return false;
    }
    f_feq(v, reduce_order(o, s))
}

} // verus!
