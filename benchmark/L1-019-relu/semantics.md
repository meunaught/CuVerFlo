# Semantics record: L1-019 ReLU

<!-- Owner-authorized delegated review: performed by Codex on 2026-09-25.
See section 10 for attribution, decision, and remaining validation obligations. -->

## 1. Operator and defaults

`forward(x) = torch.relu(x)`: elementwise `max(x, 0)` (torch.relu documentation,
<https://docs.pytorch.org/docs/2.14/generated/torch.relu.html>). No arguments beyond the input; not in-place
(`torch.relu`, not `torch.relu_`); the module has no parameters. The PyTorch version used for V1/V2 is
pinned when those checks run and recorded in the evidence.

Review sources: the immutable `provenance/reference.py`, the linked PyTorch 2.14 API documentation,
and the installed PyTorch `2.14.0+cpu` (source revision
`08187d9e0fba026dc8217405802ab5381dc88d90`), inspected on 2026-09-25 (same-day review).

## 2. Dtypes

Input `x`: float32 (`torch.rand` default dtype). Output: float32, same dtype as the input.

## 3. Layout

Input shape in the original workload: `[4096, 393216]` (the operator accepts any shape). Contiguous,
row-major, treated as a flat sequence of `n = numel(x)` elements; the output has the same shape and element
order.

## 4. Preconditions

None on values: the operator is defined for every float32 input. Shape precondition for the executable
domain only (section 8): `n` fits the u64 index arithmetic and allocation limits.

## 5. Parameters and state

No parameters, no buffers, no state; training/eval mode is irrelevant. The input is not modified.

## 6. Special values

Rule: the output is `+0.0` exactly when `x < 0` under IEEE comparison, and `x` itself (bit for bit)
otherwise. Confirmed against PyTorch 2.14.0 on CPU by V2c (evidence/spec_check.json):

- `x > 0` (including `+inf` and positive subnormals): output is `x`, bit for bit. (confirmed in V2, CPU)
- `x < 0` (including `-inf` and negative subnormals): output is `+0.0`. (confirmed in V2, CPU)
- `x = +0.0` gives `+0.0`; `x = -0.0` gives **`-0.0`** (it is not `< 0`). (confirmed in V2, CPU)
- `x` NaN: output is the same NaN, sign and payload preserved, including signalling NaNs. (confirmed in V2, CPU)

KernelBench runs the reference on CUDA; the same four rules must be re-confirmed on the CUDA device when V1
runs (open question below).

## 7. Reduction orders

None: each output depends on exactly one input element, and no floating-point arithmetic is performed
(selection only), so the claim level is G2E (bit-exact).

**V2b-f64** does not apply (`V2B64_NA`): no floating-point arithmetic is performed, and every V2 probe already compares bitwise at float32.

## 8. Domains

- Original workload: `x ~ U[0,1)`, float32, shape `[4096, 393216]` (1,610,612,736 elements, 6 GiB).
- Specification domain: every float32 input of any length `n`; executable proofs require the bounds below.
- Executable domain: `n <= 2^40` elements and `n <= gridDim.x * blockDim.x`, within device memory.
  The kernel processes one element per thread; there is no grid-stride loop. The adapter uses
  `blockDim.x=256`, `gridDim.x=max(1, ceil(n/256)) <= 2^31-1`. Thus its current single launch also
  requires `n <= 256*(2^31-1)`. No larger-launch capability is claimed.
- Stress domain: every one of the 2^32 float32 bit patterns (exhaustive), plus lengths
  {1, 2, 255, 256, 257, 2^20 + 7}.

All executable-domain statements also require correctly sized, aligned buffers, non-aliasing
outputs, launch y/z dimensions equal to 1 for these adapters, and sufficient device memory.
A mathematical specification over larger shapes is not a claim that every such shape can be launched.

## 9. KernelBench blind spots

`torch.rand` produces only values in `[0, 1)`, so KernelBench's own test never exercises the negative
branch, `-0.0`, infinities or NaN: a kernel returning `x` unchanged (the identity) passes it. The exhaustive
stress-domain test and V2c close this gap.

## 10. Review

Kind: agent
Reviewer: Codex (owner-authorized delegated review)
Date: 2026-09-25
Minutes: 0
Decision: approved
Human-review minutes: 0; this does not satisfy the stratified human review sample.
Supporting probes: [pilot review](../../docs/reports/six-entry-review-2026-09-25/README.md).
