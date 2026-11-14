# Semantics record: L1-095 crossentropyloss

## 1. Operator and defaults

Actual forward: `return torch.nn.functional.cross_entropy(predictions, targets)`. weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean", label_smoothing=0.0; hard class-index targets. For each row b, m=max_j predictions[b,j], s=sum_j exp(predictions[b,j]-m), logp[b,j]=(predictions[b,j]-m)-log(s). Loss term is -logp[b,targets[b]]. Mean over nonignored examples; all original labels participate. Sources: [torch.nn.functional.cross_entropy (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.cross_entropy.html); [aten/src/ATen/native/LossNLL.cpp:632](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/LossNLL.cpp#L632-L672); [aten/src/ATen/native/cuda/SoftMax.cu:40](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/SoftMax.cu#L40-L55). Constructor correction of the recorded review; supporting observations are the immutable [review report](reviews/semantics.json) and its attachments. The recorded verdict does not approve these corrections.

## 2. Dtypes

predictions float32 [B,C], targets int64 [B], scalar float32 output. No target float conversion or soft-label reinterpretation.

## 3. Layout

Original predictions [32768,4096], targets [32768], both contiguous. Class axis 1; output rank zero. No broadcast of labels over classes.

## 4. Preconditions

C>0, matching batch size, and original labels in [0,C) from randint. The documented ignore_index=-100 case is a useful extension; other out-of-range labels are errors, not clamped indices.

## 5. Parameters and state

No tensor parameters, buffers, or observable state updates. Inputs are read-only. Training/eval mode does not change this forward computation.

## 6. Special values

Finite rows use stable log-softmax. NaN, +infinity logits and all-negative-infinity rows can contaminate loss; -infinity at the selected class may yield +infinity. Zero nonignored count/empty batch can produce NaN under mean reduction; ignored examples contribute no denominator weight. Tie maxima do not select a class target. (confirm in V2)

## 7. Reduction orders

Class sums use exp(prediction-m) over C; original C=4096 is retained with any valid declared OrderLib order, and the outer reduction has B=32768 loss terms. Plan a blocked order for the outer long reduction; establish CUDA NLL mean normalization association separately from generic mean. Pinned cuda/Loss.cu settles the NLL mean association: negate the selected log-probabilities, sum those terms, then divide once by the floating reduction of unit weights for valid targets (not per-term division). Retain non-power-of-two and nonrepresentable-count probes of this final divisor. V2a: exact small integer/dyadic witnesses, chosen to keep all intermediate results representable, compare bitwise. V2c: classify NaNs/infinities and check zero signs rather than absorbing them into a tolerance. Proposed finite V2b policy is relative error 1e-5 with absolute floor 1e-7, for rounding/association (and pinned transcendental differences where present); near-zero cancellation requires separate exact controls. This is a pre-validation policy, not a measured bound; a failure must be investigated before freezing, not waived or silently relaxed. V2B64_TOL = (1e-9, 0.0) is the float64-twin diagnostic policy (rtol, atol). All PyTorch comparisons, including float64, run on the pinned CUDA worker. The independent CPU reference will replay the declared graph; CPU PyTorch dispatch is not an extra exact target. Keep the unmodified KernelBench V1 tolerance separately. No algebraic equivalence or accuracy bound relative to framework transcendentals is claimed.

Construction interface: targets remain int64 in the independent host reference and framework calls. The device ABI reads each int64 as its two unmodified 32-bit words, reconstructs the signed integer with bit shifts/casts, and proves the integer equals label_words of that byte representation. No floating arithmetic or numerical float conversion is applied to labels. The launch theorem relates these decoded integer labels to the public int64 specification. The kernel uses Linear class reductions for C<=256 and Blocked(256, TwoLevel(256), TwoLevel(256)) otherwise, and the latter order for the outer NLL sum, followed by one division by a separate floating unit-weight reduction, declared as TwoLevel(1024). The full 16777217-row count probe has one exact loss 100 and otherwise zero losses, with every label counted.

Construction denominator refinement (2026-10-15): pinned [cuda/Loss.cu lines 202-245](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/Loss.cu#L202-L245) accumulates valid-label unit weights in floating per-lane partials and then a halving tree. The candidate denominator therefore uses a separate TwoLevel(1024) reduction of 1 for a valid label and 0 for ignore_index, rather than one conversion of an exact integer count. CUDA selects 32-1024 lanes; at the small row counts selecting fewer lanes, every count addition is exact, while the large-count probes use 1024 lanes. Keep the 16777217-row case and add 33554435 rows with one exact loss 100: the latter distinguishes count-tree rounding from an integer conversion. The numerator still sums negated selected log-probabilities and divides once; no tolerance, input domain or existing case is changed. These are candidate semantics until the replacement checks pass.

## 8. Domains

Original input shape [32768, 4096] and configuration []; U[0,1) logits and independent int64 uniform labels in [0,4096). Intended domain: arbitrary B,C, all f32 logits, original valid labels and documented ignored-label extension. Executable restrictions belong in the later interface: u64 element and byte offsets without overflow, correctly sized/aligned buffers, output non-aliasing, sufficient allocation and device launch resources. They must cover the original workload; available GPU memory does not narrow the intended specification domain. One canonical GPU kernel per task is required; no multi-launch design is proposed here. Stress: exact dyadic loss terms, branch boundaries and their neighbors, cancellation, extreme magnitudes, NaNs/infinities/zero signs, empty and singleton axes, and nondefault supported constructor settings.

Construction V1 protocol stop (2026-10-15): the official unchanged-default V1 records FAIL (5 seeds; incorrect (runtime_error, runtime_error_name)) with RuntimeError: expected target dtype to be Long or Byte, but got Float. The verbatim get_inputs creates int64 labels. The pinned KernelBench eval.py _process_input_tensor casts every tensor to its default precision=torch.float32 before calling the unchanged reference; its tolerance API accepts floating precisions, not a preserve-dtype mode. This breaks the reference cross_entropy call independently of candidate optimization or GPU capacity. The entry native ABI now explicitly rejects a non-int64 target rather than interpreting a smaller float buffer as int64 words. Keep the original source, input types and recorded FAIL; do not cast/reinterpret labels or patch the pinned harness to obtain PASS. A separate benchmark/TCB input-dtype fix is required before release. The original generated failure is preserved unchanged in build/remaining77-095-v1-before-interface-guard.json.

## 9. KernelBench blind spots

Random small logits do not test max-shift stability, confident wrong classes, ignored labels, nonfinite rows, or a wrong normalization denominator. One seeded random workload and an allclose comparison do not establish indexing for boundary shapes, special values, or general parameters. Small errors and different rounded graphs can pass; a passing original test is not semantic approval.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 Â§2).
