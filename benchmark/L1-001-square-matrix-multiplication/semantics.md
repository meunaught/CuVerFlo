# Semantics record: L1-001 Square matrix multiplication

<!-- Owner-authorized delegated review: performed by Codex on 2026-09-25.
See section 10 for attribution, decision, and remaining validation obligations. -->

## 1. Operator and defaults

`forward(A, B) = torch.matmul(A, B)` (<https://docs.pytorch.org/docs/2.14/generated/torch.matmul.html>). With two
2-D arguments this is the matrix-matrix product; no broadcasting occurs. The module has no parameters and
`get_init_inputs()` is empty. The PyTorch version used for V1/V2 is pinned when those checks run and recorded
in the evidence.

Review sources: the immutable `provenance/reference.py`, the linked PyTorch 2.14 API documentation,
and the installed PyTorch `2.14.0+cpu` (source revision
`08187d9e0fba026dc8217405802ab5381dc88d90`), inspected on 2026-09-25 (same-day review).

## 2. Dtypes

Inputs `A`, `B`: float32 (`torch.rand` default dtype). Output: float32.

## 3. Layout

`A`, `B` and the output `C` are `[n, n]`, contiguous, row-major: `A[i, k]` is at offset `i*n + k`. The task
fixes square matrices (`N = 4096`); the spec is for square `n`.

## 4. Preconditions

`len(A) = len(B) = n*n` (spec `pre`). There is no condition on values.

## 5. Parameters and state

No parameters, no buffers, no state; training/eval mode is irrelevant. The inputs are not modified.

## 6. Special values

`C[i, j]` is an IEEE float32 sum of the float32 products `A[i, k] * B[k, j]`. Each product is rounded
separately: the spec has no fused multiply-add, and the PTX scan rejects `fma`. Rules confirmed against
PyTorch 2.14.0 on CPU (MKL) by V2c (evidence/spec_check.json):

- **Initial accumulator `+0.0`:** `[-0.0] @ [1.0]` gives `+0.0`, and a row of `-0.0` gives `+0.0`.
  (confirmed in V2, CPU)
- `inf * 0` gives NaN. (confirmed in V2, CPU; compared modulo NaN sign/payload)
- `inf + (-inf)` gives NaN. (confirmed in V2, CPU; compared modulo NaN sign/payload)
- A NaN input propagates to its row/column of outputs. (confirmed in V2, CPU; compared modulo NaN
  sign/payload)
- Overflow and cancellation depend on the order. The claim is exact for the declared order and does not
  predict PyTorch's order or its use of FMA.

On CUDA, PyTorch may use TF32 for float32 matmul when its runtime setting
`torch.backends.cuda.matmul.allow_tf32` permits it. V1 records the setting; this review makes no assumption about its value.

## 7. Reduction orders

- **Terms:** output `(i, j)` combines the `n` products `A[i, k] * B[k, j]`, `k < n`, in `k` order (spec
  `terms`).
- **Admissible orders:** any order in the order library valid for `n` terms (docs/03 §3.2). All are
  zero-initialised. The order is a parameter of the spec's `post`: each kernel declares the order it
  realises, and the claim names it.
- **Declared order:** the canonical kernel (`kernel/kernel.rs`) uses `Linear`. The specification remains
  order-parameterised; any alternative must use a library order valid for these same product terms.
- **Algebraic meaning:** in every commutative semiring, every admissible order equals the dot product
  (Theorem 2 applied to the products).

**V2b-f64** (docs/07 §2): the float64 twin of `ref_exec` (the same program text at float64; not verified) is compared with PyTorch float64 (the module in `.double()`) on the V2 and stress suites at `V2B64_TOL = (1e-9, 0.0)` (rtol, atol), with NaN, ±inf and ±0 matching categorically. Only the order of the sum differs from PyTorch's, so the differences are float64 rounding: the largest relative difference observed is 1.2e-11 (stress `normal n=257`, an output close to zero after cancellation).

## 8. Domains

- **Original workload:** `A, B ~ U[0,1)`, float32, `n = 4096` (16,777,216 elements each, 64 MiB).
- **Specification domain:** every float32 input and natural `n` satisfying `pre`. The executable
  reference and kernel proofs additionally require the bounds below.
- **Executable domain:** `n*n <= 2^40` (u64 offsets), within device memory. The launch needs
  `n*n <= gridDim.x * blockDim.x`; the main adapter fixes 256 threads and
  `gridDim.x = max(1, ceil(n*n/256)) <= 2^31-1`. The original workload uses 65,536 blocks.
- **Stress domain:**
  - `n ∈ {1, 2, 3, 17, 255, 256, 257, 1024}`;
  - special-value mixes (±0, subnormals, ±max, ±inf, NaNs);
  - wide-range (`|x| ~ 1e19`) values whose products overflow.

All executable-domain statements also require correctly sized, aligned buffers, non-aliasing
outputs, launch y/z dimensions equal to 1 for these adapters, and sufficient device memory.
A mathematical specification over larger shapes is not a claim that every such shape can be launched.

## 9. KernelBench blind spots

`torch.rand` produces only values in `[0, 1)`, and KernelBench compares with `allclose(atol = rtol = 1e-4)`.
Outputs are about 1024, so each cell tolerates an error of about 0.1. Its test therefore:

- **never exercises** negative values, cancellation, signed zeros, infinities or NaN (`inf * 0`);
- **cannot see** a dropped small product in some cells, or a first-term instead of zero initialisation.

The V2a exact probes and V2c confirmations cover these behaviours. So do the output mutants
(`drop-last-term`, `skip-first-term`, `first-term-init`, `transpose-output`, `transpose-A`) and the program
mutants (`loop-skip-last`, `acc-init-neg-zero`, `mul-to-add`, `index-plus-one`).

## 10. Review

Kind: agent
Reviewer: Codex (owner-authorized delegated review)
Date: 2026-09-25
Minutes: 0
Decision: approved
Human-review minutes: 0; this does not satisfy the stratified human review sample.
Supporting probes: [pilot review](../../docs/reports/six-entry-review-2026-09-25/README.md).
