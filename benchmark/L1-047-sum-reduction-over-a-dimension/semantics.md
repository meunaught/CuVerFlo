# Semantics record: L1-047 Sum reduction over a dimension

<!-- Owner-authorized delegated review: performed by Codex on 2026-09-25.
See section 10 for attribution, decision, and remaining validation obligations. -->

## 1. Operator and defaults

`forward(x) = torch.sum(x, dim=self.dim, keepdim=True)` with `self.dim = 1` (`get_init_inputs()` returns
`[reduce_dim]`, `reduce_dim = 1`). The torch.sum documentation is at
<https://docs.pytorch.org/docs/2.14/generated/torch.sum.html>. The call passes no `dtype`, so the result has the
input dtype (float32). `keepdim=True` keeps the reduced axis with size 1. The module has no parameters. The
PyTorch version used for V1/V2 is pinned when those checks run and recorded in the evidence.

Review sources: the immutable `provenance/reference.py`, the linked PyTorch 2.14 API documentation,
and the installed PyTorch `2.14.0+cpu` (source revision
`08187d9e0fba026dc8217405802ab5381dc88d90`), inspected on 2026-09-25 (same-day review).

## 2. Dtypes

Input `x`: float32 (`torch.rand` default dtype). Output: float32.

## 3. Layout

- Input shape `[d0, d1, d2]`, contiguous, row-major: element `[b, k, j]` is at offset `(b*d1 + k)*d2 + j`.
- Output shape `[d0, 1, d2]`, contiguous: element `[b, 0, j]` is at offset `b*d2 + j`.
- The spec fixes rank 3 and `dim = 1`, as the task does. The operator itself accepts other ranks and
  dimensions, but the task never uses them.

## 4. Preconditions

`len(x) = d0*d1*d2` (spec `pre`). There is no condition on values: the operator is defined for every
float32 input and for every shape, including `d1 = 0`.

## 5. Parameters and state

No parameters, no buffers, no state; training/eval mode is irrelevant. The input is not modified.

## 6. Special values

Each output cell is an IEEE float32 sum of its terms, so the special values follow from addition in the
chosen order. Rules confirmed against PyTorch 2.14.0 on CPU by V2c (evidence/spec_check.json):

- **Initial accumulator `+0.0`:** `sum([-0.0, -0.0])` and `sum([-0.0])` give `+0.0`. A first-term start
  would give `-0.0`. (confirmed in V2, CPU)
- `inf + (-inf)` gives NaN. (confirmed in V2, CPU; compared modulo NaN sign/payload)
- `inf` plus finite terms gives `inf`. (confirmed in V2, CPU)
- A NaN term makes the result NaN. (confirmed in V2, CPU; compared modulo NaN sign/payload)
- An empty axis (`d1 = 0`) gives `+0.0`. (confirmed in V2, CPU)
- Overflow to `inf` and cancellation depend on the order. The claim is exact for the declared order and does
  not predict PyTorch's order.

Rust leaves the sign and payload of a NaN produced by arithmetic nondeterministic, so the claim is modulo
NaN sign/payload (`feq`, G2) rather than bitwise.

## 7. Reduction orders

- **Terms:** output `(b, j)` combines `x[b, k, j]` for `k < d1`, in axis order (spec `terms`).
- **Admissible orders:** any order in the order library that is valid for `d1` terms (docs/03 §3.2). All
  are zero-initialised. The order is a parameter of the spec's `post`: each kernel declares the order it
  realises, and the claim names it.
- **Declared order:** the canonical kernel (`kernel/kernel.rs`) uses `Linear` for every output. GPU tests
  compare it with `ref_exec` in that order. The specification remains order-parameterised.
- **Algebraic meaning:** in every commutative monoid, every admissible order equals the order-free sum
  (Theorem 2, `kbv_orders::theorem_order_free`).

**V2b-f64** (docs/07 §2): the float64 twin of `ref_exec` (the same program text at float64; not verified) is compared with PyTorch float64 (the module in `.double()`) on the V2 and stress suites at `V2B64_TOL = (1e-9, 0.0)` (rtol, atol), with NaN, ±inf and ±0 matching categorically. Only the order of the sum differs from PyTorch's. Every case matches exactly: float32 inputs of these magnitudes sum without rounding in float64.

## 8. Domains

- **Original workload:** `x ~ U[0,1)`, float32, shape `[128, 4096, 4095]`: 2,146,959,360 elements (8 GiB);
  output `[128, 1, 4095]`.
- **Specification domain:** every float32 input of shape `[d0,d1,d2]` satisfying `pre`.
  Executable reference and kernel proofs additionally require their stated bounds.
- **Executable domain:** `d0*d1*d2`, `d0*d2` and `d1` each at most 2^40 (u64 offsets), within device memory.
  The launch needs `d0*d2 <= gridDim.x * blockDim.x` with `gridDim.x <= 2^31 - 1`; the original workload
  uses 2048 blocks of 256 threads. The main adapter uses `max(1, ceil(d0*d2/256))` blocks.
  No automatic chunking beyond that grid limit is implemented in this variant.
- **Stress domain:**
  - `d1 ∈ {0, 1, 3, 255, 256, 257, 1000, 1024, 4097}`, with `d2 = 1` and larger `d2`;
  - special-value mixes (±0, subnormals, ±max, ±inf, NaNs);
  - wide-range (`|x| ~ 1e36`) values that overflow in some columns.

All executable-domain statements also require correctly sized, aligned buffers, non-aliasing
outputs, launch y/z dimensions equal to 1 for these adapters, and sufficient device memory.
A mathematical specification over larger shapes is not a claim that every such shape can be launched.

## 9. KernelBench blind spots

`torch.rand` produces only values in `[0, 1)`, and KernelBench compares with `allclose(atol = rtol = 1e-4)`.
Column sums are about 2048, so each cell tolerates an error of about 0.2. Its test therefore:

- **never exercises** negative terms, cancellation, signed zeros, infinities or NaN. A kernel that starts
  from the first term instead of `+0.0`, or mishandles `inf - inf`, passes it;
- **cannot see** an error of up to about 0.2 per cell. Examples are a dropped small term in some columns, or
  a different but still accurate order.

The V2a exact probes and V2c confirmations cover these behaviours. So do the output mutants
(`drop-last-term`, `skip-first-term`, `first-term-init`, `column-shift`) and the program mutants
(`loop-skip-last`, `acc-init-neg-zero`).

## 10. Review

Kind: agent
Reviewer: Codex (owner-authorized delegated review)
Date: 2026-09-25
Minutes: 0
Decision: approved
Human-review minutes: 0; this does not satisfy the stratified human review sample.
Supporting probes: [pilot review](../../docs/reports/six-entry-review-2026-09-25/README.md).
