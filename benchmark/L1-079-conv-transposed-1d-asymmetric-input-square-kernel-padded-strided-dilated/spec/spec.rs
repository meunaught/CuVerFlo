//! L1-079 ConvTranspose1d (padded, strided, dilated) — task specification (crate `spec_l1_079`).
//! Implementation-independent.
//!
//! `nn.ConvTranspose1d(ic, oc, k, stride=s, padding=p, dilation=d, bias=False)` on a float32 input `x` of shape
//! `[n, ic, l]` with weight `w` of shape `[ic, oc, k]` (groups = 1, output_padding = 0). Output `[n, oc, lo]`,
//! `lo = (l-1)*s - 2p + d*(k-1) + 1`. Input position `i` scatters through tap `j` to `t = i*s - p + j*d`; output
//! cell `(b, o, t)` is the float32 sum of the products `x[b, c, i] * w[c, o, j]` over its contributing taps `j`
//! (increasing) and channels `c`, combined in an order `o` of the verified order library from `+0.0` (claim G2); `o` is a parameter of the
//! postcondition that every kernel declares.
//! The gather form equals the scatter definition (`kbv_conv::lemma_tap_iff`). Rules confirmed against PyTorch by
//! V2 (semantics.md section 6).
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_conv::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;

verus! {

/// The terms of output cell `(b, o, t)`: for each contributing tap `j` (increasing), for each input channel `c`,
/// the product `x[b, c, (t + p - j*d) / s] * w[c, o, j]`.
pub open spec fn terms(x: Seq<f32>, w: Seq<f32>, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat, b: int, o: int, t: int) -> Seq<f32> {
    let tp = taps(t, k, l as int, s as int, p as int, d as int);
    Seq::new(tp.len() * ic, |q: int| {
        let (j, c) = (tp[q / ic as int], q % ic as int);
        fmul(x[idx3(ic as int, l as int, b, c, (t + p - j * d) / s as int)], w[idx3(oc as int, k as int, c, o, j)])
    })
}

/// Precondition: positive kernel, stride, dilation and input length; a non-empty output; `x` and `w` hold the
/// elements of `[n, ic, l]` and `[ic, oc, k]` (any float32 values).
pub open spec fn pre(x: Seq<f32>, w: Seq<f32>, n: nat, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat) -> bool {
    &&& k >= 1 && s >= 1 && d >= 1 && l >= 1
    &&& convt_out_len(l, k, s, p, d) >= 1
    &&& x.len() == n * ic * l
    &&& w.len() == ic * oc * k
}

/// Output cell `(b, o, t)` of `y` (flattened `[n, oc, lo]`) is the sum of its terms in the order `ord`, which is
/// valid for their number (`kbv_orders::in_order`).
pub open spec fn cell_ok(x: Seq<f32>, w: Seq<f32>, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat, y: Seq<f32>,
                         b: int, o: int, t: int, ord: Order) -> bool {
    in_order(y[idx3(oc as int, convt_out_len(l, k, s, p, d), b, o, t)], terms(x, w, ic, oc, l, k, s, p, d, b, o, t), ord)
}

/// Postcondition for the order `ord`: `y` has `n * oc * lo` elements, each the sum of its terms in the order `ord`.
pub open spec fn post(x: Seq<f32>, w: Seq<f32>, n: nat, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat, y: Seq<f32>,
                      ord: Order) -> bool {
    let lo = convt_out_len(l, k, s, p, d);
    &&& y.len() == n * oc * lo
    &&& forall|b: int, o: int, t: int| 0 <= b < n && 0 <= o < oc && 0 <= t < lo ==>
        #[trigger] cell_ok(x, w, ic, oc, l, k, s, p, d, y, b, o, t, ord)
}

} // verus!
