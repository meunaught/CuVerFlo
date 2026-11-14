# Semantics record: L1-042 Max pooling 2D

<!-- Owner-authorized delegated review: performed by Codex on 2026-09-25.
See section 10 for attribution, decision, and remaining validation obligations. -->

## 1. Operator and defaults

- **Operator:** `forward(x) = nn.MaxPool2d(kernel_size=k, stride=s, padding=p, dilation=d)(x)`
  (<https://docs.pytorch.org/docs/2.14/generated/torch.nn.MaxPool2d.html>).
- **Arguments:** `get_init_inputs()` gives `[4, 1, 1, 1]`, so `k = 4, s = 1, p = 1, d = 1`, square in both
  axes. The defaults `return_indices=False` and `ceil_mode=False` apply.
- **Reference:** the CPU kernel is `aten/src/ATen/native/cpu/MaxPoolKernel.cpp`. It scans the valid window
  positions in row-major order, starting from `-inf`, and replaces the maximum when `val > maxval ||
  isnan(val)`.
- **Version:** the PyTorch version used for V1/V2 is pinned when those checks run and recorded in the
  evidence.

Review sources: the immutable `provenance/reference.py`, the linked PyTorch 2.14 API documentation,
and the installed PyTorch `2.14.0+cpu` (source revision
`08187d9e0fba026dc8217405802ab5381dc88d90`), inspected on 2026-09-25 (same-day review).

## 2. Dtypes

Input `x`: float32 (`torch.rand` default dtype). Output: float32.

## 3. Layout

- **Input:** `[N, C, H, W]`, contiguous, row-major. Pooling acts on each of the `np = N*C` planes
  independently, so the spec flattens `(N, C)` into planes of `[H, W]`.
- **Output:** `[N, C, OH, OW]` with `OH = (H + 2p - d(k-1) - 1) / s + 1` (floor), and likewise `OW`.
- **Parameters:** the spec is generic in `k, s, p, d`; V2a also exercises settings other than the task's.

## 4. Preconditions

These are PyTorch's parameter checks, as spec `pre`:

- `k, s, d >= 1`;
- `p <= k / 2` ("pad should be at most half of kernel size");
- a non-empty output: `d(k-1) + 1 <= H + 2p`, and likewise for `W`;
- `len(x) = np*H*W`.

There is no condition on values. The flattened specification is an extension: PyTorch additionally
requires non-empty channel and spatial dimensions (an empty batch is allowed). The executable
reference requires positive H,W; np=0 represents an empty batch when the tensor is passed to PyTorch.

## 5. Parameters and state

No parameters, no buffers, no state; training/eval mode is irrelevant. The input is not modified.

## 6. Special values

Each output is selected from its valid window inputs, or is `-inf` if the dilated window
contains no valid input. Selection is bit-exact (G2E).
Rules confirmed against PyTorch 2.14.0 on CPU by V2c (evidence/spec_check.json):

- **Padding** is skipped, i.e. `-inf`, not `0`: an all-negative window next to the padding gives its
  negative maximum. (confirmed in V2, CPU)
- **Ties keep the earlier value in scan order:** window `[-0.0, +0.0]` gives `-0.0`, and `[+0.0, -0.0]` gives
  `+0.0`. (confirmed in V2, CPU)
- **NaN wins, and the last NaN in scan order wins**, with its sign and payload unchanged. Two NaNs give the
  second; a signalling NaN is returned unquieted. (confirmed in V2, CPU)
- An all-`-inf` window gives `-inf`. (confirmed in V2, CPU)

## 7. Reduction orders

None in the floating-point sense: no arithmetic is performed. The row-major scan order matters only for
ties and NaN payloads, and it is fixed in the spec (`win`).

**V2b-f64** does not apply (`V2B64_NA`): no floating-point arithmetic is performed, and every V2 probe already compares bitwise at float32.

## 8. Domains

- **Original workload:** `x ~ U[0,1)`, float32, `[32, 64, 512, 512]` (536,870,912 elements, 2 GiB);
  output `[32, 64, 511, 511]`.
- **Specification domain:** every float32 input and parameter setting satisfying `pre`; runtime
  alignment with PyTorch additionally uses its tensor-shape validity conditions in section 4.
- **Executable domain:** non-empty planes (`H, W >= 1`); `H, W, s <= 2^20`; `k, d <= 2^10`; at most 2^40
  input and output elements (`kbv_pool::pool2d_ok`). The launch needs `np*OH*OW <= gridDim.x * blockDim.x`.
  The adapter fixes 256 threads and `gridDim.x=max(1, ceil(np*OH*OW/256)) <= 2^31-1`.
- **Stress domain:**
  - the task parameters and `k=3, s=2, p=1, d=2`;
  - special-value mixes (±0, subnormals, ±max, ±inf, quiet and signalling NaNs);
  - planes down to `3 x 3`.

All executable-domain statements also require correctly sized, aligned buffers, non-aliasing
outputs, launch y/z dimensions equal to 1 for these adapters, and sufficient device memory.
A mathematical specification over larger shapes is not a claim that every such shape can be launched.

## 9. KernelBench blind spots

`torch.rand` produces only values in `[0, 1)`, and KernelBench compares with `allclose(atol = rtol = 1e-4)`.
Its test therefore never exercises:

- negative values: zero padding instead of `-inf` padding is invisible, because every window maximum is
  positive;
- signed-zero ties, NaN selection and NaN payloads.

A truncated window, by contrast, changes many maxima by far more than the tolerance, so KernelBench does
detect it. The V2c confirmations, the output mutants (`zero-padding`, `first-nan-wins`, `ties-keep-later`,
`nan-ignored`, `window-missing-last-row`) and the program mutants close these gaps.

## 10. Review

Kind: agent
Reviewer: Codex (owner-authorized delegated review)
Date: 2026-09-25
Minutes: 0
Decision: approved
Human-review minutes: 0; this does not satisfy the stratified human review sample.
Supporting probes: [pilot review](../../docs/reports/six-entry-review-2026-09-25/README.md).
