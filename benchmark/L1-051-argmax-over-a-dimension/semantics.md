# Semantics record: L1-051 Argmax over a dimension

Source basis: the immutable [KernelBench reference](provenance/reference.py), imported by `kbv`
from commit `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, and PyTorch **2.14.0+cpu**
(revision `08187d9e0fba026dc8217405802ab5381dc88d90`). Source/default inspection: **2026-10-13 (same day)**.
This is an S1 draft for independent review: proposed domains and G2/G2E relations are not recorded claims.
All special-value rules remain to be confirmed by harness V2; small orientation probes are not V2 evidence.

## 1. Operator and defaults

`forward(x) = torch.argmax(x, dim=self.dim)`, dim=1, `keepdim=False`. [torch.argmax, PyTorch 2.14](https://docs.pytorch.org/docs/2.14/generated/torch.argmax.html). ATen comparator [aten/src/ATen/native/SharedReduceOps.h:436–495](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/SharedReduceOps.h#L436-L495) gives NaN priority and chooses the lower original index for equal values or two NaNs; the reduction projects the index. Proposed rule: if there is a NaN in a column, return its smallest k; otherwise return the smallest k attaining the column maximum. CPU implementation: [aten/src/ATen/native/cpu/ReduceOpsKernel.cpp:381–402](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cpu/ReduceOpsKernel.cpp#L381-L402).

## 2. Dtypes

Input float32; output torch.int64 (`LongTensor`), not float32 and not maximum values. Indices are exact integers into dimension 1; do not round/store them as float.

## 3. Layout

x `[d0,d1,d2]` row-major with offset `(b*d1+k)*d2+j`; result `[d0,d2]`, offset `b*d2+j`. Each returned integer lies in [0,d1), referring to k, not a flattened tensor index.

## 4. Preconditions

d1>0 is required by documented/ATen argmax semantics; d0,d2 are nonnegative and the input length matches their product. Zero batch or zero non-reduced dimensions may produce empty results; V2 checks them. No input value restrictions, uniqueness condition, or finite-only assumption is introduced.

## 5. Parameters and state

Only constructor metadata `self.dim=1`; no learned parameters, buffers or state updates. x remains unchanged; train/eval is irrelevant.

## 6. Special values

- Tied finite maxima return the smallest original k, including equal ±0. (confirm in V2)
- Any NaN wins over non-NaNs; among multiple quiet/signalling NaNs return the smallest k, independent of payload or sign. (confirm in V2)
- All −inf, all +inf, or all-equal columns return index 0. (confirm in V2)
- Nonempty finite singleton columns return 0; subnormals are ordered without FTZ. (confirm in V2)
- Empty reduced axes are rejected; empty outer dimensions preserve `[d0,d2]`. (confirm in V2)

## 7. Reduction orders

No floating sum and no additive OrderLib parameter. The logical relation compares (value, original-index) pairs with NaN priority and lower-index ties; scanning k in ascending order is one realization. A tree must preserve original indices, so “first encountered in a tree” is insufficient. Planned G2E outputs are exact int64 indices. V2a/V2c compare indices and shapes exactly. `V2B_TOL` is not applicable and `V2B64_NA` states that an integer selection has no arithmetic float64 twin; it is never justified by excluding NaNs.

## 8. Domains

Original: x~U[0,1), `[128,4096,4095]` (8 GiB minus 2 MiB); int64 output `[128,4095]`. Proposed specification: every float32 input with positive d1 and matching rank-3 shape.

Executable limits will be specified and checked in the S2 interface and launch glue: u64 element/byte offsets without overflow, matching buffer lengths, aligned allocations, non-aliasing outputs, and device memory and launch limits. They must include the original workload; no machine or grid limit is imposed as a mathematical precondition here.

Stress: d1=1,2,3,255,256,257,4096; repeated maxima at different positions, multiple NaNs including payload variants, ±0 ties, ±inf, all-equal columns, and empty outer dimensions. d1=0 is a rejection probe rather than an executable precondition loophole.

## 9. KernelBench blind spots

Random positive columns rarely contain deliberate equal maxima, and contain no NaNs, infinities or zero-sign ties. Last-index-on-tie and ignore-NaN variants can pass; float output or flattened indices may evade weak dtype checks. Future controls target each rule explicitly, with exact index and dtype comparisons.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
