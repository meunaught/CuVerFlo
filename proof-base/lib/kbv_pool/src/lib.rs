//! `kbv_pool` — pooling-window arithmetic (docs/06-construction-workflow.md §6). Verified code; not trusted.
//!
//! * `out_dim`: PyTorch's floor-mode output size `(h + 2p - d(k-1) - 1) / s + 1`, with an executable twin.
//! * `lemma_window_offset`: the unpadded offset `i*s + kh*d` of every window position of every output is below
//!   `h + 2p` (so window arithmetic fits in u64 for bounded parameters).
//! * `pool2d_ok` / `check_pool2d`: the executable domain of a 2-D pooling, decided.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Output size along one axis (floor mode).
pub open spec fn out_dim(h: nat, k: nat, s: nat, p: nat, d: nat) -> nat {
    ((h + 2 * p - d * (k - 1) - 1) / (s as int) + 1) as nat
}

/// The window fits the padded axis: `d(k-1) + 1 <= h + 2p` (PyTorch rejects an empty output).
pub open spec fn axis_ok(h: nat, k: nat, s: nat, p: nat, d: nat) -> bool {
    k >= 1 && s >= 1 && d >= 1 && d * (k - 1) + 1 <= h + 2 * p
}

pub proof fn lemma_out_dim(h: nat, k: nat, s: nat, p: nat, d: nat)
    requires
        axis_ok(h, k, s, p, d),
    ensures
        1 <= out_dim(h, k, s, p, d) <= h + 2 * p,
        (out_dim(h, k, s, p, d) - 1) * s <= h + 2 * p - d * (k - 1) - 1,
{
    let num = h + 2 * p - d * (k - 1) - 1;
    assert(d * (k - 1) >= 0) by (nonlinear_arith) requires d >= 1, k >= 1;
    lemma_fundamental_div_mod(num, s as int);
    lemma_mod_bound(num, s as int);
    lemma_div_pos_is_pos(num, s as int);
    assert(num / (s as int) <= num) by (nonlinear_arith)
        requires num == (s as int) * (num / (s as int)) + num % (s as int), num % (s as int) >= 0, num / (s as int) >= 0, s >= 1;
    assert((num / (s as int)) * (s as int) <= num) by (nonlinear_arith)
        requires num == (s as int) * (num / (s as int)) + num % (s as int), num % (s as int) >= 0;
}

/// Every window position of every output lies at unpadded offset `i*s + kh*d < h + 2p`.
pub proof fn lemma_window_offset(h: nat, k: nat, s: nat, p: nat, d: nat, i: int, kh: int)
    requires
        axis_ok(h, k, s, p, d),
        0 <= i < out_dim(h, k, s, p, d),
        0 <= kh < k,
    ensures
        0 <= i * s,
        0 <= kh * d,
        i * s + kh * d < h + 2 * p,
{
    lemma_out_dim(h, k, s, p, d);
    let oh = out_dim(h, k, s, p, d);
    assert(0 <= i * s <= (oh - 1) * s) by (nonlinear_arith) requires 0 <= i <= oh - 1, s >= 1;
    assert(0 <= kh * d <= (k - 1) * d) by (nonlinear_arith) requires 0 <= kh <= k - 1, d >= 1;
    assert((k - 1) * d == d * (k - 1)) by (nonlinear_arith);
}

/// Exec: `out_dim` for parameters of at most 2^20 (inlined, so device kernels can use it).
#[inline(always)]
pub fn out_dim_exec(h: u64, k: u64, s: u64, p: u64, d: u64) -> (r: u64)
    requires
        axis_ok(h as nat, k as nat, s as nat, p as nat, d as nat),
        h <= 0x10_0000,
        k <= 0x10_0000,
        s <= 0x10_0000,
        p <= 0x10_0000,
        d <= 0x10_0000,
    ensures
        r == out_dim(h as nat, k as nat, s as nat, p as nat, d as nat),
{
    proof {
        lemma_out_dim(h as nat, k as nat, s as nat, p as nat, d as nat);
        assert(d * (k - 1) <= 0x10_0000 * 0x10_0000) by (nonlinear_arith) requires d <= 0x10_0000, 1 <= k <= 0x10_0000;
    }
    if s == 0 {
        0  // unreachable (s >= 1); lets rustc drop the division-by-zero panic path
    } else {
        (h + 2 * p - d * (k - 1) - 1) / s + 1
    }
}

/// Executable domain of a 2-D pooling over `np` planes of `[h, w]`: PyTorch's parameter checks (`p <= k / 2`,
/// non-empty output), non-empty planes, parameters up to 2^20 (kernel and dilation up to 2^10), at most 2^40
/// input and output elements.
pub open spec fn pool2d_ok(np: nat, h: nat, w: nat, k: nat, s: nat, p: nat, d: nat) -> bool {
    &&& axis_ok(h, k, s, p, d) && axis_ok(w, k, s, p, d)
    &&& 2 * p <= k
    &&& 1 <= h <= 0x10_0000 && 1 <= w <= 0x10_0000 && s <= 0x10_0000 && k <= 0x400 && d <= 0x400
    &&& np * h * w <= 0x100_0000_0000
    &&& np * out_dim(h, k, s, p, d) * out_dim(w, k, s, p, d) <= 0x100_0000_0000
}

/// Exec: decides `pool2d_ok` (host and device glue check their parameters with it).
#[inline(always)]
pub fn check_pool2d(np: u64, h: u64, w: u64, k: u64, s: u64, p: u64, d: u64) -> (r: bool)
    ensures
        r == pool2d_ok(np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat),
{
    if !(k >= 1 && s >= 1 && d >= 1 && 1 <= h && h <= 0x10_0000 && 1 <= w && w <= 0x10_0000 && s <= 0x10_0000
        && k <= 0x400 && d <= 0x400 && p <= k / 2) {
        return false;
    }
    assert(d * (k - 1) <= 0x10_0000) by (nonlinear_arith) requires d <= 0x400, 1 <= k <= 0x400;
    if !(d * (k - 1) + 1 <= h + 2 * p && d * (k - 1) + 1 <= w + 2 * p) {
        return false;
    }
    let oh = out_dim_exec(h, k, s, p, d);
    let ow = out_dim_exec(w, k, s, p, d);
    proof {
        lemma_out_dim(h as nat, k as nat, s as nat, p as nat, d as nat);
        lemma_out_dim(w as nat, k as nat, s as nat, p as nat, d as nat);
    }
    let nin = match np.checked_mul(h) { Some(v) => v.checked_mul(w), None => None };
    let nout = match np.checked_mul(oh) { Some(v) => v.checked_mul(ow), None => None };
    match (nin, nout) {
        (Some(a), Some(b)) => a <= 0x100_0000_0000 && b <= 0x100_0000_0000,
        _ => {
            proof {
                if pool2d_ok(np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat) {
                    assert(np * h <= np * h * w) by (nonlinear_arith) requires w >= 1, np >= 0, h >= 0;
                    assert(np * oh <= np * oh * ow) by (nonlinear_arith) requires ow >= 1, np >= 0, oh >= 0;
                    assert(false);
                }
            }
            false
        },
    }
}

} // verus!
