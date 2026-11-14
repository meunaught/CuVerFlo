//! L1-047 Sum reduction over a dimension — task specification (crate `spec_l1_047`). Implementation-independent.
//!
//! `torch.sum(x, dim=1, keepdim=True)` on a float32 tensor `x` of shape `[d0, d1, d2]` (row-major): the output
//! has shape `[d0, 1, d2]`, and cell `(b, 0, j)` is the float32 sum of the `d1` terms `x[b, k, j]`, combined in
//! an order `o` of the verified order library, starting from `+0.0` (claim level G2). The order is a parameter
//! of the postcondition: every kernel declares the `o` it realises, so the claim names the order, and every
//! library order is algebraically the column sum (Theorem 2). Bit-equality with PyTorch's own order is not
//! claimed. Rules confirmed against PyTorch by V2 (semantics.md section 6).
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;

verus! {

/// The terms of output cell `(b, j)`: `x[b, k, j]` for `k < d1`, in axis order.
pub open spec fn terms(x: Seq<f32>, d1: nat, d2: nat, b: int, j: int) -> Seq<f32> {
    Seq::new(d1, |k: int| x[idx3(d1 as int, d2 as int, b, k, j)])
}

/// Precondition: `x` holds the `d0 * d1 * d2` elements of a `[d0, d1, d2]` tensor (any float32 values).
pub open spec fn pre(x: Seq<f32>, d0: nat, d1: nat, d2: nat) -> bool {
    x.len() == d0 * d1 * d2
}

/// Output cell `(b, 0, j)` of `y` (flattened `[d0, d2]`) is the sum of its terms in the order `o`, which is valid
/// for `d1` terms, modulo NaN sign/payload (`kbv_orders::in_order`).
pub open spec fn cell_ok(x: Seq<f32>, d1: nat, d2: nat, y: Seq<f32>, b: int, j: int, o: Order) -> bool {
    in_order(y[b * d2 + j], terms(x, d1, d2, b, j), o)
}

/// Postcondition for the order `o`: `y` has `d0 * d2` elements (shape `[d0, 1, d2]`), each the sum of its column
/// of terms in the order `o`.
pub open spec fn post(x: Seq<f32>, d0: nat, d1: nat, d2: nat, y: Seq<f32>, o: Order) -> bool {
    y.len() == d0 * d2 && forall|b: int, j: int| 0 <= b < d0 && 0 <= j < d2 ==> #[trigger] cell_ok(x, d1, d2, y, b, j, o)
}

} // verus!
