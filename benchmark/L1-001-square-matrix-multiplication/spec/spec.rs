//! L1-001 Square matrix multiplication — task specification (crate `spec_l1_001`). Implementation-independent.
//!
//! `torch.matmul(A, B)` for float32 `A`, `B` of shape `[n, n]` (row-major): `C[i, j]` is the float32 sum of the
//! `n` products `A[i, k] * B[k, j]` (each an IEEE float32 multiplication, not fused), combined in an order `o` of
//! the verified order library, starting from `+0.0` (claim level G2). The order is a parameter of the
//! postcondition: every kernel declares the `o` it realises, and every library order is algebraically the dot
//! product (Theorem 2). Bit-equality with PyTorch's own order is not claimed. Rules confirmed against PyTorch by V2 (semantics.md section 6).
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_orders::*;
use vstd::prelude::*;

verus! {

/// The terms of output cell `(i, j)`: the products `A[i, k] * B[k, j]` for `k < n`, in `k` order.
pub open spec fn terms(a: Seq<f32>, b: Seq<f32>, n: nat, i: int, j: int) -> Seq<f32> {
    Seq::new(n, |k: int| fmul(a[i * n + k], b[k * n + j]))
}

/// Precondition: `a` and `b` hold the `n * n` elements of `[n, n]` matrices (any float32 values).
pub open spec fn pre(a: Seq<f32>, b: Seq<f32>, n: nat) -> bool {
    a.len() == n * n && b.len() == n * n
}

/// Output cell `(i, j)` of `y` is the sum of its products in the order `o`, valid for `n` terms (modulo NaN
/// sign/payload; `kbv_orders::in_order`).
pub open spec fn cell_ok(a: Seq<f32>, b: Seq<f32>, n: nat, y: Seq<f32>, i: int, j: int, o: Order) -> bool {
    in_order(y[i * n + j], terms(a, b, n, i, j), o)
}

/// Postcondition for the order `o`: `y` has `n * n` elements (shape `[n, n]`), each the dot product of its row
/// and column in the order `o`.
pub open spec fn post(a: Seq<f32>, b: Seq<f32>, n: nat, y: Seq<f32>, o: Order) -> bool {
    y.len() == n * n && forall|i: int, j: int| 0 <= i < n && 0 <= j < n ==> #[trigger] cell_ok(a, b, n, y, i, j, o)
}

} // verus!
