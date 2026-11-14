# Semantics record: L1-049 max reduction over a dimension

## 1. Operator and defaults

`torch.max(x, dim=self.dim)[0]` over dim=1. keepdim=False by default; max/min return a (values,indices) pair but this reference selects only [0]. Sources: [torch.max (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.max.html); [aten/src/ATen/native/SharedReduceOps.h:480](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/SharedReduceOps.h#L480-L515); [aten/src/ATen/native/cuda/ReduceMaxValuesKernel.cu:1](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/ReduceMaxValuesKernel.cu#L1-L16). [aten/src/ATen/native/SharedReduceOps.h:436](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/SharedReduceOps.h#L436-L452)

## 2. Dtypes

Input float32; output float32 selected values; no arithmetic or narrowing on the selected cell.

## 3. Layout

Original x [128,4096,4095], contiguous; output [128,4095] because axis 1 is removed. For output (b,j), scan x[b,k,j] over k; strided input access uses offset (b*d1+k)*d2+j.

## 4. Preconditions

Valid rank/axis, d1>0: min/max/argmin of an empty reduced axis has no identity and errors. Outer zero dimensions may yield an empty output. No restriction on input value categories.

## 5. Parameters and state

No tensor parameters, buffers, or observable state updates. Inputs are read-only. Training/eval mode does not change this forward computation. dim is constructor metadata, original 1.

## 6. Special values

Choose the first maximum in increasing axis-index order, including the first NaN if any (NaN dominates finite values for this selection comparator). Equal finite extrema and ±0 ties choose the smallest index; returned value bits correspond to that selected input. Both infinities and subnormals participate in IEEE ordering; NaN payload/quieting behavior needs bitwise witnesses, and the empty reduction error must be explicit. (confirm in V2)

## 7. Reduction orders

Terms are the (value,k) pairs on the reduced axis. A comparison/index reducer carries the earliest winning k; there is no floating accumulator or additive OrderLib order. Proposed G2E: integer indices exact; selected value bits exact. V2B64_NA: no numerical reduction or transcendental approximation; V2a/V2c compare exact outcomes.

## 8. Domains

Original [128,4096,4095] U[0,1), dim=1. Intended specification domain: variable d0,d1,d2 and all f32 values with a nonempty reduced axis. Executable restrictions belong in the later interface: u64 element and byte offsets without overflow, correctly sized/aligned buffers, output non-aliasing, sufficient allocation and device launch resources. They must cover the original workload; available GPU memory does not narrow the intended specification domain. One canonical GPU kernel per task is required; no multi-launch design is proposed here. Stress: duplicated extrema, signed-zero ties, multiple NaNs, ±infinity, singleton axis, outer empty axes and invalid d1=0.

Construction hardware stop (2026-10-15, owner-authorized): the original framework inputs and simultaneously required outputs/temporaries need at least 8,592,030,720 bytes, exceeding the RTX 3070 capacity of 8,218,804,224 bytes. This is a necessary-memory lower bound, independent of candidate kernel optimization. Park original-workload validation as infrastructure-blocked on this worker; retain the original domain, suites and tolerances. This note does not change the harness status or turn a failed/skipped check into a pass.

## 9. KernelBench blind spots

A value-only allclose hides zero signs and NaN payload changes; continuously random data seldom establishes tie order. The discarded indices do not excuse selecting the wrong zero/NaN encoding. One seeded random workload and an allclose comparison do not establish indexing for boundary shapes, special values, or general parameters. Small errors and different rounded graphs can pass; a passing original test is not semantic approval.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
