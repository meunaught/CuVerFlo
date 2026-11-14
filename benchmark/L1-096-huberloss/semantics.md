# Semantics record: L1-096 huberloss

## 1. Operator and defaults

Actual forward: `return torch.nn.functional.smooth_l1_loss(predictions, targets)`. beta=1.0, reduction="mean", size_average=None, reduce=None. This is SmoothL1Loss, not the general Huber(delta) rescaling. z=abs(fsub(predictions,targets)); term=0.5*z*z/beta when z<beta, otherwise z-0.5*beta; beta=1 originally. Mean of all broadcast terms, not per-batch sum. Sources: [torch.nn.functional.smooth_l1_loss (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.smooth_l1_loss.html); [aten/src/ATen/native/Loss.cpp:112](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/Loss.cpp#L112-L134). [aten/src/ATen/native/cuda/BinaryMiscOpsKernels.cu:15](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/BinaryMiscOpsKernels.cu#L15-L25) Constructor correction of the recorded review; supporting observations are the immutable [review report](reviews/semantics.json) and its attachments. The recorded verdict does not approve these corrections.

## 2. Dtypes

predictions, targets, each rounded pointwise loss and scalar output float32. The generatorâ€™s scale is a float32 scalar shared by predictions, not a model parameter.

## 3. Layout

Original both inputs [32768,32768], contiguous; scalar output. Standard right-aligned broadcasting must be explicit if supported in the generalized domain.

## 4. Preconditions

Matching/broadcast-compatible shapes. No value constraint from the operator; beta=1 in this reference, nonnegative beta if exposed elsewhere. Do not assume all differences lie in the quadratic branch for the generalized domain.

## 5. Parameters and state

No tensor parameters, buffers, or observable state updates. Inputs are read-only. Training/eval mode does not change this forward computation.

## 6. Special values

z=beta uses the linear branch. NaNs propagate, Â±infinity differences give infinity or NaN as the subtractions dictate, and signed-zero differences yield zero loss. Empty mean gives NaN. Subnormal squared differences may underflow. (confirm in V2)

## 7. Reduction orders

Pointwise terms are rounded to f32 before the scalar reduction. The sum relation admits valid OrderLib choices; the kernel selects Chunked(65536, TwoLevel(256), TwoLevel(256)) for this long flat loss, using 65536 contiguous segments so each segment is consumed before moving to the next, with +0-initialized inner partials and explicit final normalization. For a mean of materialized terms, CUDA MeanOps projects with multiplication by a rounded reciprocal count; for explicit sum/divide (batchmean) retain the literal final division. Keep the original reduction length in the validation plan; reducing it to fit memory is not equivalent. Original full workloads may require a larger GPU. Original scalar loss has 1,073,741,824 terms; even one flat reduction must keep that count in planned validation. V2a uses bitwise exact dyadic/integer witnesses with representable intermediates to test the index map and graph; V2c checks exceptional categories and zero signs without a tolerance waiver. This task has no pinned transcendental, so it does not justify a transcendental V2B_TOL. Finite f32 order differences are diagnostics, not an exact PyTorch target; any additional numeric tolerance needs measured task-specific justification before freeze. V2B64_TOL = (1e-9, 0.0) (rtol, atol) diagnoses the float64 graph against CUDA PyTorch; near-zero cancellation still needs exact controls. The independent CPU executable reference replays the declared graph and is not required to match CPU PyTorch dispatch. Keep the original KernelBench V1 tolerance unchanged and separate. No algebraic equivalence or accuracy bound relative to framework transcendentals is claimed. The mean factor is fdiv(u64_to_f32(num_out),u64_to_f32(numel)), where num_out is the total number of reduced output elements and numel the total number of input terms in that mean operator; each integer count is converted to f32 before the one f32 division. Projection is fmul(sum,factor). Pinned source: [ReduceMomentKernel.cu:44–45](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/ReduceMomentKernel.cu#L44-L45); [MeanOps projection](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/SharedReduceOps.h#L152-L165). Required V2c nonrepresentable count: 16777217 mean terms (num_out=1), one nonzero exact loss term and all other terms zero; preserve the complete term count. Use prediction[0]=1 and zero elsewhere with zero targets, giving one 0.5 term.

## 8. Domains

Original input shape [32768, 32768] and configuration []; Independent U[0,1) target; prediction is U[0,1) multiplied by one U[0,1) scale. Intended domain: compatible shapes, arbitrary f32 values and the reference beta=1. Executable restrictions belong in the later interface: u64 element and byte offsets without overflow, correctly sized/aligned buffers, output non-aliasing, sufficient allocation and device launch resources. They must cover the original workload; available GPU memory does not narrow the intended specification domain. One canonical GPU kernel per task is required; no multi-launch design is proposed here. Stress: exact dyadic loss terms, branch boundaries and their neighbors, cancellation, extreme magnitudes, NaNs/infinities/zero signs, empty and singleton axes, and nondefault supported constructor settings.

Construction hardware stop (2026-10-15, owner-authorized): the original framework inputs and simultaneously required outputs/temporaries need at least 8,589,934,600 bytes, exceeding the RTX 3070 capacity of 8,218,804,224 bytes. This is a necessary-memory lower bound, independent of candidate kernel optimization. Park original-workload validation as infrastructure-blocked on this worker; retain the original domain, suites and tolerances. This note does not change the harness status or turn a failed/skipped check into a pass.

## 9. KernelBench blind spots

Original differences have |d|<1 and therefore exercise only the quadratic branch, not the linear branch or boundary at beta. A pure MSE/2 implementation can pass that distribution. One seeded random workload and an allclose comparison do not establish indexing for boundary shapes, special values, or general parameters. Small errors and different rounded graphs can pass; a passing original test is not semantic approval.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 Â§2).
