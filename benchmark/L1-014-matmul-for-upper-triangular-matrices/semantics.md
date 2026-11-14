# Semantics record: L1-014 matmul for upper triangular matrices

## 1. Operator and defaults

Actual forward: `torch.triu(torch.matmul(A, B))`. No out argument or dtype override; matmul broadcasts batch dimensions where present; task 11 explicitly contracts only l in `bijl,lk->bijk`. Sources: [torch.matmul (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.matmul.html); [aten/src/ATen/native/LinearAlgebra.cpp:1991](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/LinearAlgebra.cpp#L1991-L2026). Constructor correction of the recorded review; supporting observations are the immutable [review report](reviews/semantics.json) and its attachments. The recorded verdict does not approve these corrections.

## 2. Dtypes

A, B and output: float32 (default torch.rand dtype); no integer replacement, widening of returned values, or implicit output conversion. Accumulation precision is declared in section 7.

## 3. Layout

Original A [4096, 4096], B [4096, 4096], output [4096, 4096]. Stored inputs are contiguous row-major. Output has the conventional matrix-product row/column indexing.

## 4. Preconditions

Compatible contraction dimensions; ranks and batch prefixes as in section 3. No value restriction follows from matmul itself. Both inputs are upper triangular, from torch.triu/tril in get_inputs.

## 5. Parameters and state

No tensor parameters, buffers, or observable state updates. Inputs are read-only. Training/eval mode does not change this forward computation. get_init_inputs() is empty.

## 6. Special values

Arithmetic NaNs propagate modulo NaN sign/payload; infinities of opposite sign can produce NaN, overflow can produce infinity, and zero signs/subnormals depend on the explicit graph and reduction order. The proposed bindings use round-to-nearest binary32 without FTZ. No real-arithmetic cancellation or associativity is assumed. (confirm in V2) K=0 returns +0. On the pinned CUDA build, K=1 uses the shape-specific rule resolved below; K>=2 uses a +0-initialized reduction for the all-negative-zero probes. The recorded CUDA review probe covers matrix and matrix-vector shapes; retain K=1 negative-zero V2c cases for each index-map variant. This is evidence for the probed build, not a universal claim across future dispatches. (confirm in V2)

## 7. Reduction orders

Each output combines products `A[i,q] * B[q,j]` for q in [0,K), in increasing q as the natural term sequence. After the full dot product, triu(diagonal=0) replaces the other triangle with +0; do not remove this explicit output mask or rely on real zero-product algebra for nonfinite values. The reduction relation admits OrderLib members valid for each term count; an implementation must declare one uniform choice. Linear partials start at +0; trees and segmented orders use the library initialization exactly. Products are rounded to f32 before addition, with no implicit FMA. CUDA library contraction/reassociation is a framework fidelity question, not an identity of this graph. Original K=4096; Linear, TwoLevel, or a valid segmented order are candidates. Include boundary K=0,1,255,256,257. V2a uses bitwise exact dyadic/integer witnesses with representable intermediates to test the index map and graph; V2c checks exceptional categories and zero signs without a tolerance waiver. This task has no pinned transcendental, so it does not justify a transcendental V2B_TOL. Finite f32 order differences are diagnostics, not an exact PyTorch target; any additional numeric tolerance needs measured task-specific justification before freeze. V2B64_TOL = (1e-9, 0.0) (rtol, atol) diagnoses the float64 graph against CUDA PyTorch; near-zero cancellation still needs exact controls. The independent CPU executable reference replays the declared graph and is not required to match CPU PyTorch dispatch. Keep the original KernelBench V1 tolerance unchanged and separate. Record CUDA matmul precision/TF32 settings; do not claim TF32 and binary32 products are bit-equivalent. For K=1 the cell relation follows the owner-resolved shape-specific rule below; K=0 returns positive zero; for K>=2 use the declared OrderLib sum.

Owner-resolved K=1 refinement (2026-10-15): pinned CUDA probes in build/remaining77-mm-k1-probe.log distinguish scalar dispatch. For ordinary matmul, a single 1x1 output with K=1 accumulates from +0; larger K=1 matrices return the direct product, including -0. Task 10 flattens leading batches into the effective row count: two scalar batches take the direct-product path. Task 11 einsum returns the direct product even for one scalar output. Thus the direct-product predicate is K=1 and (the stored A or B has more than one element), except task 11 where it is always K=1. K=0 and K>=2 retain the declared +0-initialized reduction. Square-only tasks 13-15 therefore accumulate +0 at K=1. The owner authorized this evidence-based refinement; the recorded review is unchanged. Preserve scalar, one-row, one-column, multi-output and applicable batched signed-zero controls.

## 8. Domains

Original workload: A [4096, 4096], B [4096, 4096], output [4096, 4096]; K=4096. U[0,1) followed by upper-triangle masking. Intended specification domain: matching ranks with arbitrary compatible dimensions and all f32 values, subject to the structural conditions in section 4. Executable restrictions belong in the later interface: u64 element and byte offsets without overflow, correctly sized/aligned buffers, output non-aliasing, sufficient allocation and device launch resources. They must cover the original workload; available GPU memory does not narrow the intended specification domain. One canonical GPU kernel per task is required; no multi-launch design is proposed here. Stress: cancellation, negative products, zero rows, nonfinite terms, singleton/empty contractions, irregular dimensions and nontrivial transpose strides.

## 9. KernelBench blind spots

Positive random operands miss cancellation, zero signs, overflow and NaN products. The explicit output-triangle mask needs negative/nonfinite and off-triangle controls. One seeded random workload and an allclose comparison do not establish indexing for boundary shapes, special values, or general parameters. Small errors and different rounded graphs can pass; a passing original test is not semantic approval.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 Â§2).
