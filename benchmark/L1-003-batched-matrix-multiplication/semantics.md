# Semantics record: L1-003 Batched matrix multiplication

Source basis: the immutable [KernelBench reference](provenance/reference.py), pinned at
`423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, and CUDA PyTorch **2.14.0+cu130**
(revision `08187d9e0fba026dc8217405802ab5381dc88d90`). Constructor corrections: **2026-10-15**.
CUDA is the framework fidelity target. Recorded harness results determine which checks pass;
this semantics record does not itself establish a claim.

## 1. Operator and defaults

`forward(A, B) = torch.bmm(A, B)`. [torch.bmm, PyTorch 2.14](https://docs.pytorch.org/docs/2.14/generated/torch.bmm.html). Both operands are rank 3 with the same batch count; bmm does not broadcast batches. No `out`, transpose, dtype, or activation is requested. The operator combines products over the common inner dimension. ATen dispatch/index structure: [aten/src/ATen/native/LinearAlgebra.cpp:1730–1850](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/LinearAlgebra.cpp#L1730-L1850). PyTorch may call BLAS or backend kernels with a different accumulation order and FMA; the proposed contract below does not assert bit-equality to them.

## 2. Dtypes

A and B: float32 from `torch.rand` under the benchmark default dtype. C: float32. The planned float64 twin changes both operand dtypes together; integer and mixed-dtype matmul are outside this entry.

## 3. Layout

A `[NB,M,K]`, B `[NB,K,N]`, C `[NB,M,N]`, all logical row-major contiguous tensors. NB denotes the batch count, distinct from operand B; 0<=b<NB. Input offsets: `(b*M+i)*K+q` and `(b*K+q)*N+j`; output: `(b*M+i)*N+j`. Every batch is independent; no sharing/broadcast across batch planes.

## 4. Preconditions

Matching rank-3 batch dimensions, the same K in both operands, and lengths `NB*M*K`, `NB*K*N`. Dimensions are nonnegative. These are shape requirements of the API and the shapes in `get_inputs`. There is no value precondition: `[0,1)` is the original distribution, not a restriction of the proposed specification. Zero outer dimensions produce empty outputs; K=0 is included for nonempty outputs, subject to V2 confirmation.

## 5. Parameters and state

No parameters, buffers, or state updates. Training/eval mode does not affect this forward call. Inputs are read-only; the return is a separate tensor. `get_init_inputs()` is empty.

## 6. Special values

- An arithmetic NaN propagates; no NaN sign or payload equality is promised by the declared G2 relation (`feq`). (checked by V2)
- Opposite infinities combine to NaN; a single infinity with finite terms has its sign. (checked by V2)
- Overflow, underflow, subnormals, cancellation, and the sign of an exact zero depend on the declared operation order. No flush-to-zero is allowed in the proposed reference. (checked by V2)
- For K>=2, zero-initialised sums of negative-zero terms yield positive zero for the planned orders; K=1 emits the product directly and preserves its zero sign. (checked by V2)
- A zero inner dimension gives a zero output matrix; empty outer dimensions preserve the derived shape. (checked by V2)
- `inf*0` and a NaN product yield NaN in every dependent output cell. (checked by V2)
- CUDA TF32/reduced-precision settings and BLAS arithmetic are recorded at V1; CUDA special-value agreement remains to be checked. (checked by V2)

## 7. Reduction orders

The contraction terms are separately rounded binary32 products. For K=1 the declared
graph emits that single product directly, preserving its signed zero. Otherwise it
uses the declared admissible reduction order from +0. The kernel declares Linear.
The strict probes and existing tolerances remain unchanged. No global bit-equality
with cuBLAS is claimed.

## 8. Domains

Original: NB=128, M=512, K=1024, N=2048; A `[128,512,1024]` (256 MiB), B `[128,1024,2048]` (1 GiB), C `[128,512,2048]` (512 MiB), inputs from U[0,1).

Proposed specification: every float32 pair with the shapes in sections 3–4, including zero dimensions and nonfinite values.

Executable limits will be specified and checked in the S2 interface and launch glue: u64 element/byte offsets without overflow, matching buffer lengths, aligned allocations, non-aliasing outputs, and device memory and launch limits. They must include the original workload; no machine or grid limit is imposed as a mathematical precondition here.

Stress: independent unequal M,K,N; batches 0,1,2,3; dimensions 0,1,3,255,256,257; one dot at original K; sparse/dyadic values, per-batch sentinels, cancellation, wide-range products, signed zeros and NaNs. The original workload is retained for V1.

## 9. KernelBench blind spots

Positive random inputs do not exercise negative products, cancellation, exceptional values, signed-zero accumulation or empty axes. One allclose can tolerate small dropped terms and cannot distinguish FMA/TF32 or alternate orders. Batch-specific adversarial matrices are needed to expose accidental broadcasting, sharing one batch, or a shifted batch offset. Planned controls include dropped/shifted K terms and transposed output; these are future checks, not recorded mutant outcomes.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
