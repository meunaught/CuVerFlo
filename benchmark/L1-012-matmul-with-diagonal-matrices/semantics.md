# Semantics record: L1-012 matmul with diagonal matrices

## 1. Operator and defaults

`A.unsqueeze(1) * B` broadcasts a diagonal vector over rows. This is direct scaling, not materialized diag(A) followed by matmul; zero-times-infinity behavior can distinguish those programs. Sources: [torch.unsqueeze (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.unsqueeze.html), [torch.mul (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.mul.html).

## 2. Dtypes

A, B and output float32; unsqueeze changes shape only. One rounded binary32 multiplication per output, no accumulator.

## 3. Layout

A [N], B [N,M], output [N,M], original N=M=4096. Contiguous inputs; unsqueeze is a [N,1] view broadcast along M.

## 4. Preconditions

Matching row count N; no task-derived value restriction. Empty dimensions are allowed by the pointwise/broadcast operators.

## 5. Parameters and state

No tensor parameters, buffers, or observable state updates. Inputs are read-only. Training/eval mode does not change this forward computation.

## 6. Special values

The direct product follows IEEE category and sign rules: 0*infinity is NaN, product zero has operand-sign XOR, NaNs propagate modulo payload, subnormals are not intentionally flushed. Empty outputs have no cells. (confirm in V2)

## 7. Reduction orders

No reduction. `y[i,j]=fmul(A[i],B[i,j])`; no extra +0 step. V2a uses bitwise exact dyadic/integer witnesses with representable intermediates to test the index map and graph; V2c checks exceptional categories and zero signs without a tolerance waiver. This task has no pinned transcendental, so it does not justify a transcendental V2B_TOL. Finite f32 order differences are diagnostics, not an exact PyTorch target; any additional numeric tolerance needs measured task-specific justification before freeze. V2B64_TOL = (1e-9, 0.0) (rtol, atol) diagnoses the float64 graph against CUDA PyTorch; near-zero cancellation still needs exact controls. The independent CPU executable reference replays the declared graph and is not required to match CPU PyTorch dispatch. Keep the original KernelBench V1 tolerance unchanged and separate.

## 8. Domains

Original: [4096] and [4096,4096], independent U[0,1). Intended specification domain: arbitrary N,M and all float32 values. Executable restrictions belong in the later interface: u64 element and byte offsets without overflow, correctly sized/aligned buffers, output non-aliasing, sufficient allocation and device launch resources. They must cover the original workload; available GPU memory does not narrow the intended specification domain. One canonical GPU kernel per task is required; no multi-launch design is proposed here. Stress: negative/zero diagonal, infinity columns, NaNs, empty/singleton axes and irregular M.

## 9. KernelBench blind spots

All-positive data misses direct-scale versus dense-diagonal multiplication on special values; equal or repeated diagonal values can hide a wrong broadcast axis. One seeded random workload and an allclose comparison do not establish indexing for boundary shapes, special values, or general parameters. Small errors and different rounded graphs can pass; a passing original test is not semantic approval.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
