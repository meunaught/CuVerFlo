//! `kbv_conv` — convolution index arithmetic (docs/06-construction-workflow.md §6). Verified code; not trusted.
//!
//! Transposed convolution scatters input position `i` through kernel tap `j` to output position
//! `t = i*s - p + j*d`. Its gather form enumerates, for each output `t`, the taps `j` (in increasing order) for
//! which `t + p - j*d` is a non-negative multiple of `s` below `l*s`:
//! * `tap_ok`, `taps`: the gather form; `lemma_tap_iff` proves it equals the scatter definition;
//! * `lemma_taps`, `lemma_taps_prefix`, `lemma_taps_step`: the facts a kernel's tap loop needs;
//! * `convt_out_len`, `convt1d_ok` / `check_convt1d`: ConvTranspose1d output length and executable domain.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Kernel tap `j` contributes to output `t` (input position `(t + p - j*d) / s`, `l` input positions).
pub open spec fn tap_ok(t: int, j: int, l: int, s: int, p: int, d: int) -> bool {
    let u = t + p - j * d;
    u >= 0 && u % s == 0 && u / s < l
}

/// The contributing taps among `0..jn`, in increasing order.
pub open spec fn taps(t: int, jn: nat, l: int, s: int, p: int, d: int) -> Seq<int>
    decreases jn,
{
    if jn == 0 {
        Seq::empty()
    } else {
        let prev = taps(t, (jn - 1) as nat, l, s, p, d);
        if tap_ok(t, jn - 1, l, s, p, d) {
            prev.push(jn - 1)
        } else {
            prev
        }
    }
}

/// Scatter-to-gather: tap `j` contributes to `t` exactly when some input position `0 <= i < l` scatters to `t`
/// through it, and that position is `(t + p - j*d) / s`.
pub proof fn lemma_tap_iff(t: int, j: int, l: int, s: int, p: int, d: int)
    requires
        s >= 1,
    ensures
        tap_ok(t, j, l, s, p, d) <==> exists|i: int| 0 <= i < l && #[trigger] (i * s) - p + j * d == t,
        tap_ok(t, j, l, s, p, d) ==> ((t + p - j * d) / s) * s - p + j * d == t,
{
    let u = t + p - j * d;
    lemma_fundamental_div_mod(u, s);
    lemma_mod_bound(u, s);
    if tap_ok(t, j, l, s, p, d) {
        let i = u / s;
        lemma_div_pos_is_pos(u, s);
        assert(i * s == s * i) by (nonlinear_arith);
        assert(0 <= i < l && i * s - p + j * d == t);
    }
    if exists|i: int| 0 <= i < l && #[trigger] (i * s) - p + j * d == t {
        let i = choose|i: int| 0 <= i < l && #[trigger] (i * s) - p + j * d == t;
        assert(u == i * s);
        assert(u >= 0) by (nonlinear_arith) requires u == i * s, i >= 0, s >= 1;
        lemma_fundamental_div_mod_converse(u, s, i, 0);
    }
    if tap_ok(t, j, l, s, p, d) {
        assert((u / s) * s == s * (u / s)) by (nonlinear_arith);
    }
}

/// Every listed tap is below `jn` and contributes; the list is strictly increasing.
pub proof fn lemma_taps(t: int, jn: nat, l: int, s: int, p: int, d: int)
    ensures
        taps(t, jn, l, s, p, d).len() <= jn,
        forall|q: int| 0 <= q < taps(t, jn, l, s, p, d).len() ==>
            0 <= #[trigger] taps(t, jn, l, s, p, d)[q] < jn && tap_ok(t, taps(t, jn, l, s, p, d)[q], l, s, p, d),
    decreases jn,
{
    if jn > 0 {
        lemma_taps(t, (jn - 1) as nat, l, s, p, d);
    }
}

/// `taps(t, j)` is a prefix of `taps(t, jn)` for `j <= jn`.
pub proof fn lemma_taps_prefix(t: int, j: nat, jn: nat, l: int, s: int, p: int, d: int)
    requires
        j <= jn,
    ensures
        taps(t, j, l, s, p, d).len() <= taps(t, jn, l, s, p, d).len(),
        forall|q: int| 0 <= q < taps(t, j, l, s, p, d).len() ==>
            #[trigger] taps(t, jn, l, s, p, d)[q] == taps(t, j, l, s, p, d)[q],
    decreases jn - j,
{
    if j < jn {
        lemma_taps_prefix(t, j, (jn - 1) as nat, l, s, p, d);
        let prev = taps(t, (jn - 1) as nat, l, s, p, d);
        assert forall|q: int| 0 <= q < taps(t, j, l, s, p, d).len() implies
            #[trigger] taps(t, jn, l, s, p, d)[q] == taps(t, j, l, s, p, d)[q] by {
            assert(prev[q] == taps(t, j, l, s, p, d)[q]);
        }
    }
}

/// A contributing tap `j < jn` sits at position `|taps(t, j)|` of `taps(t, jn)`, and `taps(t, j + 1)` extends
/// `taps(t, j)` by it.
pub proof fn lemma_taps_step(t: int, j: nat, jn: nat, l: int, s: int, p: int, d: int)
    requires
        j < jn,
        tap_ok(t, j as int, l, s, p, d),
    ensures
        taps(t, (j + 1) as nat, l, s, p, d).len() == taps(t, j, l, s, p, d).len() + 1,
        taps(t, j, l, s, p, d).len() < taps(t, jn, l, s, p, d).len(),
        taps(t, jn, l, s, p, d)[taps(t, j, l, s, p, d).len() as int] == j,
{
    lemma_taps_prefix(t, (j + 1) as nat, jn, l, s, p, d);
    let n = taps(t, j, l, s, p, d).len() as int;
    assert(taps(t, (j + 1) as nat, l, s, p, d)[n] == j);
}

/// ConvTranspose1d output length (output_padding = 0): `(l-1)*s - 2p + d*(k-1) + 1`.
pub open spec fn convt_out_len(l: nat, k: nat, s: nat, p: nat, d: nat) -> int {
    (l - 1) * s - 2 * p + d * (k - 1) + 1
}

/// Executable domain of a ConvTranspose1d `[n, ic, l] -> [n, oc, lo]` with weight `[ic, oc, k]`: positive
/// parameters and channel counts, a non-empty output, sizes up to 2^20 and at most 2^40 elements per tensor.
pub open spec fn convt1d_ok(n: nat, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat) -> bool {
    &&& k >= 1 && s >= 1 && d >= 1 && l >= 1 && ic >= 1 && oc >= 1
    &&& convt_out_len(l, k, s, p, d) >= 1
    &&& l <= 0x10_0000 && k <= 0x10_0000 && s <= 0x10_0000 && p <= 0x10_0000 && d <= 0x10_0000
    &&& ic <= 0x10_0000 && oc <= 0x10_0000
    &&& n * ic * l <= 0x100_0000_0000
    &&& ic * oc * k <= 0x100_0000_0000
    &&& n * oc * convt_out_len(l, k, s, p, d) <= 0x100_0000_0000
}

/// Exec: `Some(lo)` iff `convt1d_ok`, with `lo = convt_out_len` (host and device glue check parameters with it).
#[inline(always)]
pub fn check_convt1d(n: u64, ic: u64, oc: u64, l: u64, k: u64, s: u64, p: u64, d: u64) -> (r: Option<u64>)
    ensures
        r is Some <==> convt1d_ok(n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat),
        r matches Some(lo) ==> lo == convt_out_len(l as nat, k as nat, s as nat, p as nat, d as nat),
{
    if !(k >= 1 && s >= 1 && d >= 1 && l >= 1 && ic >= 1 && oc >= 1 && l <= 0x10_0000 && k <= 0x10_0000 && s <= 0x10_0000
        && p <= 0x10_0000 && d <= 0x10_0000 && ic <= 0x10_0000 && oc <= 0x10_0000) {
        return None;
    }
    assert((l - 1) * s <= 0x10_0000 * 0x10_0000) by (nonlinear_arith) requires 1 <= l <= 0x10_0000, s <= 0x10_0000;
    assert(d * (k - 1) <= 0x10_0000 * 0x10_0000) by (nonlinear_arith) requires 1 <= k <= 0x10_0000, d <= 0x10_0000;
    let a = (l - 1) * s + d * (k - 1) + 1;
    if a < 2 * p + 1 {
        return None;
    }
    let lo = a - 2 * p;
    let nin = match n.checked_mul(ic) { Some(v) => v.checked_mul(l), None => None };
    let nw = match ic.checked_mul(oc) { Some(v) => v.checked_mul(k), None => None };
    let nout = match n.checked_mul(oc) { Some(v) => v.checked_mul(lo), None => None };
    match (nin, nw, nout) {
        (Some(x), Some(y), Some(z)) => {
            if x <= 0x100_0000_0000 && y <= 0x100_0000_0000 && z <= 0x100_0000_0000 { Some(lo) } else { None }
        },
        _ => {
            proof {
                if convt1d_ok(n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat) {
                    assert(n * ic <= n * ic * l) by (nonlinear_arith) requires l >= 1, n >= 0, ic >= 0;
                    assert(ic * oc <= ic * oc * k) by (nonlinear_arith) requires k >= 1, ic >= 0, oc >= 0;
                    assert(n * oc <= n * oc * lo) by (nonlinear_arith) requires lo >= 1, n >= 0, oc >= 0;
                    assert(false);
                }
            }
            None
        },
    }
}

/// Bounds used by kernels and references: the output length is below 2^42 (so `t + p` fits in u64).
pub proof fn lemma_convt1d_bounds(n: nat, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat)
    requires
        convt1d_ok(n, ic, oc, l, k, s, p, d),
    ensures
        1 <= convt_out_len(l, k, s, p, d) < 0x400_0000_0000,
{
    assert((l - 1) * s <= 0x100_0000_0000) by (nonlinear_arith) requires 1 <= l <= 0x10_0000, s <= 0x10_0000;
    assert(d * (k - 1) <= 0x100_0000_0000) by (nonlinear_arith) requires 1 <= k <= 0x10_0000, d <= 0x10_0000;
}

} // verus!
