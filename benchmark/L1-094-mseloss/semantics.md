# Semantics record: L1-094 MSELoss

Source basis: the immutable [KernelBench reference](provenance/reference.py), imported by `kbv`
from commit `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, and PyTorch **2.14.0+cu130**
(revision `08187d9e0fba026dc8217405802ab5381dc88d90`). CUDA source/default inspection: **2026-11-06**.
This is an S1 draft for independent review: proposed domains and G2/G2E relations are not recorded claims.
All special-value rules remain to be confirmed by harness V2; small orientation probes are not V2 evidence.

## 1. Operator and defaults

The task directly evaluates `torch.mean((predictions - targets) ** 2)`, not an nn.MSELoss module. `torch.mean` reduces all elements to a scalar, keepdim=False, dtype omitted. [torch.mean, PyTorch 2.14](https://docs.pytorch.org/docs/2.14/generated/torch.mean.html), [torch.sub, PyTorch 2.14](https://docs.pytorch.org/docs/2.14/generated/torch.sub.html), [torch.pow, PyTorch 2.14](https://docs.pytorch.org/docs/2.14/generated/torch.pow.html). The operation graph is rounded float32 subtraction, then `pow(delta,2)` specialised to `delta*delta` ([CUDA PowKernel.cu](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/PowKernel.cu#L135-L145)). CUDA mean converts the element count to float32, rounds `1.0f32/count`, then multiplies the reduced sum by that rounded factor ([ReduceMomentKernel.cu](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/ReduceMomentKernel.cu#L36-L45), [MeanOps projection](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/SharedReduceOps.h#L143-L168)). Do not fuse the subtraction/square or substitute a library loss with a different backend graph. The module-global `dim=1` is unused in forward.

## 2. Dtypes

Predictions, targets and result float32. The scalar random `scale` in get_inputs is float32 and only constructs predictions; it is not a forward argument or learned state. Float64-twin diagnostics cast both forward tensors and evaluate subtraction/squaring in float64.

## 3. Layout

Original predictions and targets each `[32768,32768]`, contiguous row-major. Result is rank-0 shape `[]`, not `[1]`, per mean over all dimensions. Proposed interface uses equal rank-2 operand shapes `[B,L]`, flattened in row-major order, and one scalar output. Although tensor subtraction supports broadcast, the task supplies matching shapes; broadcast shapes are outside this entry’s proposed interface.

## 4. Preconditions

Equal operand shapes/dtypes and exact B*L lengths with B,L nonnegative. No value conditions: predictions being scaled random nonnegative data is a workload generator, not a semantic range precondition. The empty equal-shaped input is included with NaN mean, rather than forbidden for division convenience.

## 5. Parameters and state

No parameters, buffers, or state updates. Training/eval mode does not affect this forward call. Inputs are read-only; the return is a separate tensor. `get_init_inputs()` is empty. In get_inputs, a freshly sampled scalar `scale~U[0,1)` is shared across all prediction entries for that call; it has no persistent state and is not supplied to forward.

## 6. Special values

- An arithmetic NaN propagates; no NaN sign or payload equality is promised by the proposed G2 relation (`feq`). (confirm in V2)
- Either sign of an infinite difference squares to positive infinity. A positive-infinite square with finite nonnegative terms gives positive infinity; any NaN term propagates. (confirm in V2)
- Overflow, underflow, subnormals, cancellation, and the sign of an exact zero depend on the declared operation order. No flush-to-zero is allowed in the proposed reference. (confirm in V2)
- Zero-initialised sums of negative-zero terms yield positive zero for the planned orders. (confirm in V2)
- Squared finite differences are nonnegative; large differences may overflow their float32 square before averaging. (confirm in V2)
- Equal-signed infinite operands give NaN subtraction; unequal infinities can give infinite square; any NaN term propagates to the scalar. (confirm in V2)
- Identical finite inputs give +0 after squared differences and zero-initialised mean; empty inputs give NaN. (confirm in V2)
- There is no comparison tie rule. (confirm in V2)

## 7. Reduction orders

Let n=B*L. Terms in flattening order are `delta_i=fsub(predictions[i],targets[i])`, `t_i=fmul(delta_i,delta_i)`. For n>0 proposed scalar is `fmul(reduce(o,t),fdiv(1.0f32,f32(n)))`; n=0 produces NaN from zero times the infinite reciprocal.

The sum relation admits any OrderLib member valid for the term count (docs/03 §3.2); the eventual implementation must declare one uniform order and validate it. Each flat linear partial begins at `+0.0`; tree and segmented initialisation follows OrderLib exactly. Separate f32 products and additions are planned, without FMA; this is not a statement that PyTorch uses that association.

The original n=2^30 requires a segmented reduction plan: `Chunked(65536,TwoLevel(256),TwoLevel(256))` as the initial candidate for n=2^30: each chunk has 16384 terms but each inner Linear thread partial has only 64; the outer TwoLevel partials have 256 chunk sums each. Both are flat OrderLib members, so no unsupported nested Blocked order is implied. C and both flat orders must be documented in the S2 interface; other valid segmented orders require equally explicit short-partial numerical plans. This record fixes the terms and permits valid OrderLib orders without asserting a launch design. A single long f32 accumulator is not the default numerical plan.

V2a uses small exact integer/dyadic cases to test indices and operation structure bitwise. A single nonzero square, `[5,0,0]` against zeros, additionally isolates CUDA’s rounded reciprocal projection: summation is exact while final rounding distinguishes multiplication by the reciprocal from division. V2c confirms section 6 categorically, including signed zero where the comparison can observe it. V2b must distinguish order/association differences from semantic defects; there are no pinned transcendentals in this task, so no transcendental `V2B_TOL` is justified. If finite f32 comparisons need a diagnostic tolerance, it must be justified before freeze, separately from the unchanged KernelBench V1 tolerance. `V2B64_TOL = (1e-9, 0.0)` is the initial float64-twin policy (rtol, atol); cancellation cases near zero and special categories still need explicit tests. Measurements belong in harness evidence, not this record.

Original n=2^30 converts exactly to float32. The reciprocal-multiply projection applies to every count; no dtype/denominator shortcut is justified for other counts.

## 8. Domains

Original: predictions=`torch.rand(32768,32768)*scale`, targets=`torch.rand(32768,32768)`, scale=`torch.rand(())`; each tensor is 4 GiB, output is one float32 scalar. Proposed specification: all float32 equal-shaped rank-2 pairs, including empty inputs and nonfinite values.

Executable limits will be specified and checked in the S2 interface and launch glue: u64 element/byte offsets without overflow, matching buffer lengths, aligned allocations, non-aliasing outputs, and device memory and launch limits. They must include the original workload; no machine or grid limit is imposed as a mathematical precondition here.

Stress: n=0,1,3 and around 255/256/257 and chunk boundaries; distinct dyadic targets/predictions, swapped axes, one nonzero error, negatives, nonfinites, wide-range squared differences. An original n=2^30 numerical diagnostic is mandatory, with the declared order and original scalar output. On insufficient-memory hardware it remains explicitly unmet/INFRA-BLOCKED; a smaller case never replaces it. The original-count V2b case runs in the float64 twin without introducing a float32 tolerance for an arithmetic-only task. Never infer original V1 from a short substitute.

## 9. KernelBench blind spots

A single aggregate loss may hide local indexing errors and small dropped regions under allclose, even when their individual squared errors differ. Positive bounded inputs do not exercise subtraction/square overflow, NaNs, empty mean or zero signs. Returning an unscaled sum is usually detected and is a useful control, not an undetectable original-case error. Planned wrong-denominator, abs-instead-of-square, missing-tail and rank-1-output controls probe different obligations.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
