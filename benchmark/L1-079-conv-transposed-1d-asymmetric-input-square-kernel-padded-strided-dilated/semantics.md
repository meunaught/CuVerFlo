# Semantics record: L1-079 ConvTranspose1d (padded, strided, dilated)

<!-- Owner-authorized delegated review: performed by Codex on 2026-09-25.
See section 10 for attribution, decision, and remaining validation obligations. -->

## 1. Operator and defaults

- **Operator:** `forward(x) = nn.ConvTranspose1d(ic, oc, k, stride=s, padding=p, dilation=d, bias=False)(x)`
  (<https://docs.pytorch.org/docs/2.14/generated/torch.nn.ConvTranspose1d.html>).
- **Arguments:** `get_init_inputs()` gives `[32, 64, 3, 2, 1, 2]`, so `ic = 32, oc = 64, k = 3, s = 2, p = 1,
  d = 2`. The defaults `output_padding = 0` and `groups = 1` apply, and `bias = False`.
- **Semantics:** input position `i` scatters through tap `j` to output position `t = i*s - p + j*d`.
- **Version:** the PyTorch version used for V1/V2 is pinned when those checks run and recorded in the
  evidence.

Review sources: the immutable `provenance/reference.py`, the linked PyTorch 2.14 API documentation,
and the installed PyTorch `2.14.0+cpu` (source revision
`08187d9e0fba026dc8217405802ab5381dc88d90`), inspected on 2026-09-25 (same-day review).

## 2. Dtypes

Input `x` and weight: float32. Output: float32.

## 3. Layout

- **Input** `x`: `[n, ic, l]`, contiguous, row-major.
- **Weight:** `[ic, oc, k]`, the parameter `conv1d_transpose.weight` (layout per the PyTorch
  documentation).
- **Output:** `[n, oc, lo]` with `lo = (l-1)*s - 2p + d*(k-1) + 1`.
- **Parameters:** the spec is generic in `ic, oc, k, s, p, d`; V2a also exercises settings other than the
  task's.

## 4. Preconditions

- `k, s, d, l >= 1`;
- a non-empty output (`lo >= 1`);
- `len(x) = n*ic*l` and `len(w) = ic*oc*k`.

There is no condition on values. The abstract `pre` also admits zero channels; the executable
reference and kernel require positive ic,oc, matching valid task execution. Groups other than 1,
nonzero output_padding, bias=True and an explicit output_size are outside this entry's task-specific scope.

## 5. Parameters and state

The only parameter is the weight, which is an input of the spec. It is initialised by
`nn.ConvTranspose1d` from PyTorch's RNG.

- **V2 and the GPU tests** supply the weight per case (`Case.state`, loaded into the reference with
  `load_state_dict(strict=True)` and passed to `ref_exec` and the kernel).
- **V1** gets identical weights because `ModelNew` builds the same module first (`adapter.init_module`), so
  KernelBench's seeding initialises both alike.

There is no bias and no buffer. Training/eval mode is irrelevant.

## 6. Special values

Output `(b, o, t)` is an IEEE float32 sum of products `x[b, c, i] * w[c, o, j]`, one product per
contributing tap `j` and channel `c`. The specification rounds each product separately and contracts none
into a fused multiply-add. This is the specification's arithmetic convention (docs/03 §3), not a property of
PyTorch: PyTorch's CPU path contracts products (a probe gives `2^-24` for `-1*(1+2^-11) + (1+2^-12)^2`,
the fused value, where separately rounded products give 0), and cuDNN kernels may contract too. Finite
results and overflow categories can therefore differ from PyTorch for reasons other than order; bit agreement
is claimed only on exact-arithmetic probes and for the rules below. Unmodified PyTorch on the RTX 3070 also
permits cuDNN TF32 for this convolution (`torch.backends.cudnn.allow_tf32` defaults to `True`); the
specification models the IEEE float32 operator with TF32 disabled. V2 ran with TF32 disabled, V1 with the
default. Rules confirmed against PyTorch 2.14.0+cu130 on CUDA (RTX 3070, TF32 disabled) by V2c
(evidence/spec_check.json):

- **Initial accumulator `+0.0`:** a sum of `-0.0` products gives `+0.0`. (confirmed in V2, CUDA)
- **Outputs that receive no tap are `+0.0`.** With `s = 2, d = 2, p = 1`, every even output position
  receives none, which is 131,073 of the original 262,145 positions per output channel (about half). (confirmed in V2, CUDA)
- `inf * 0` gives NaN, and `inf + (-inf)` gives NaN. (confirmed in V2, CUDA; compared modulo NaN
  sign/payload)
- A NaN input propagates to outputs to which it contributes through a valid tap; unreachable
  output positions stay +0.0. (confirmed in V2, CUDA; compared modulo NaN sign/payload)
- Overflow and cancellation depend on the order and on contraction. The claim is exact for the declared
  order under separate rounding. PyTorch uses a different order (on CPU, GEMM then col2im) and may contract:
  an accumulator holding `-FLT_MAX` plus the product `(-FLT_MAX)*(-2)` gives `FLT_MAX` when fused, while the
  specification gives `+inf` (probe at the task parameters: PyTorch returns `FLT_MAX` on CPU and on CUDA).

## 7. Reduction orders

- **Terms:** output `(b, o, t)` combines, for each contributing tap `j` in increasing order and each input
  channel `c`, the product `x[b, c, (t + p - j*d)/s] * w[c, o, j]` (spec `terms`), each rounded separately
  (the convention in section 6).
- **Taps:** a tap contributes when `t + p - j*d` is a non-negative multiple of `s` below `l*s`. This gather
  form equals the scatter definition (`kbv_conv::lemma_tap_iff`, verified).
- **Admissible orders:** any order in the order library valid for the number of terms (docs/03 §3.2). All
  are zero-initialised. The order is a parameter of the spec's `post`: each kernel declares the order it
  realises, and the claim names it.
- **Kernel's declared order:** `Linear`, taps first, then channels.

**V2b-f64** (docs/07 §2): the float64 twin of `ref_exec` (the same program text at float64; not verified) is compared with PyTorch float64 (the module in `.double()`) on the V2 and stress suites at `V2B64_TOL = (1e-9, 0.0)` (rtol, atol), with NaN, ±inf and ±0 matching categorically. Only the order of the sum differs from PyTorch's, so the differences are float64 rounding: the largest relative difference observed is 3.3e-11 (stress `uniform task params`, an output close to zero after cancellation).

## 8. Domains

- **Original workload:** `x ~ U[0,1)`, float32, `[16, 32, 131072]` (67,108,864 elements); output
  `[16, 64, 262145]`.
- **Specification domain:** every float32 input and weight satisfying `pre`; executable proofs
  additionally require the bounds below. This entry does not claim all ConvTranspose1d configurations.
- **Executable domain:** `ic, oc >= 1`; `l, k, s, p, d, ic, oc <= 2^20`; at most 2^40 elements per tensor
  (`kbv_conv::convt1d_ok`). The launch needs `n*oc*lo <= gridDim.x * blockDim.x`.
  The adapter fixes 256 threads and `gridDim.x=max(1, ceil(n*oc*lo/256)) <= 2^31-1`.
  The input and weight are read-only and the output must alias neither allocation.
- **Stress domain:**
  - the task parameters, `k=4, s=3, p=2, d=1` and `k=5, s=1, p=4, d=3`;
  - special-value mixes;
  - `l` from 1 to 4096.

All executable-domain statements also require correctly sized, aligned buffers, non-aliasing
outputs, launch y/z dimensions equal to 1 for these adapters, and sufficient device memory.
A mathematical specification over larger shapes is not a claim that every such shape can be launched.

## 9. KernelBench blind spots

`torch.rand` inputs lie in `[0, 1)`, and KernelBench compares with `allclose(atol = rtol = 1e-4)`. Its
test therefore never exercises:

- NaN, infinities or signed zeros;
- the rule that non-receiving positions are exactly `+0.0`: a kernel writing `-0.0` there would pass.

Semantic errors that change values (padding or dilation ignored, a dropped tap, swapped weight axes) do
shift outputs well beyond the tolerance. The V2a probes at several parameter settings pin the index
semantics exactly, and the output mutants (`padding-ignored`, `dilation-ignored`, `drop-last-tap`,
`weight-axes-swapped`) measure the spec's strength.

## 10. Review

Kind: agent
Reviewer: Codex (owner-authorized delegated review)
Date: 2026-09-25
Minutes: 0
Decision: approved
Human-review minutes: 0; this does not satisfy the stratified human review sample.
Supporting probes: [pilot review](../../docs/reports/six-entry-review-2026-09-25/README.md).
