# Semantics record: L1-098 kldivloss

## 1. Operator and defaults

Actual forward: `return torch.nn.functional.kl_div(torch.log(predictions), targets, reduction='batchmean')`. reduction="batchmean", log_target=False, weight absent; the reference first applies torch.log(predictions). Targets are probabilities, not log probabilities. l=flog(predictions); term=xlogy(target,target)-fmul(target,l). xlogy checks isnan(its second operand) first and returns NaN, then returns +0 when its first operand equals zero; for positive target it is fmul(target,flog(target)). Sum every term then fdiv(total,f32(B)). This is not mean over B*C, and algebraically factoring target*(log(target)-log(predictions)) changes rounding. Sources: [torch.nn.functional.kl_div (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.kl_div.html); [aten/src/ATen/native/Loss.cpp:241](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/Loss.cpp#L241-L264); [torch/nn/functional.py:3401](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/torch/nn/functional.py#L3401-L3501). [aten/src/ATen/native/cuda/BinaryMiscOpsKernels.cu:44](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/BinaryMiscOpsKernels.cu#L44-L59)

## 2. Dtypes

predictions, targets, materialized log predictions, per-element terms and scalar output float32. Log and xlogy use the pinned graph in the independent reference, not an integer approximation.

## 3. Layout

Original predictions and targets [16384,16384], contiguous row-major. Scalar output. Batchmean divides by input size(0), not number of all elements.

## 4. Preconditions

Original predictions are strictly positive, and both inputs are row-softmax probability distributions from get_inputs. Intended domain allows positive predictions and nonnegative targets of matching shape; normalization to unit row sum is original data generation, not required by kl_div’s pointwise definition. Zero/negative prediction is an explicit extension/error-category probe, not silently clamped.

## 5. Parameters and state

No tensor parameters, buffers, or observable state updates. Inputs are read-only. Training/eval mode does not change this forward computation.

## 6. Special values

For target=0 and finite log prediction, the xlogy term contributes +0, with the subtraction still evaluated. target=0 with nonfinite log prediction can give NaN through 0*infinity; do not blanket-replace the whole KL term by zero. Negative target generates invalid-log NaN; NaN target/log inputs, signed zeros, subnormals, zero batch and empty nonbatch axes need categorical probes. (confirm in V2)

## 7. Reduction orders

Pointwise terms are rounded to f32 before the scalar reduction. The sum relation admits valid OrderLib choices; plan Blocked(256, TwoLevel(256), TwoLevel(256)) for long flat losses, with +0-initialized inner partials and explicit final normalization. For a mean of materialized terms, CUDA MeanOps projects with multiplication by a rounded reciprocal count; for explicit sum/divide (batchmean) retain the literal final division. Keep the original reduction length in the validation plan; reducing it to fit memory is not equivalent. Original full workloads may require a larger GPU. Original flat sum length is 268,435,456. Preserve the cited xlogy guards exactly; validate underflow of positive softmax probabilities before broadening the input domain. V2a: exact small integer/dyadic witnesses, chosen to keep all intermediate results representable, compare bitwise. V2c: classify NaNs/infinities and check zero signs rather than absorbing them into a tolerance. Proposed finite V2b policy is relative error 1e-5 with absolute floor 1e-7, for rounding/association (and pinned transcendental differences where present); near-zero cancellation requires separate exact controls. This is a pre-validation policy, not a measured bound; a failure must be investigated before freezing, not waived or silently relaxed. V2B64_TOL = (1e-9, 0.0) is the float64-twin diagnostic policy (rtol, atol). All PyTorch comparisons, including float64, run on the pinned CUDA worker. The independent CPU reference will replay the declared graph; CPU PyTorch dispatch is not an extra exact target. Keep the unmodified KernelBench V1 tolerance separately. No algebraic equivalence or accuracy bound relative to framework transcendentals is claimed.

## 8. Domains

Original input shape [16384, 16384] and configuration []; Both inputs are softmax(dim=-1) rows; predictions use an additional shared random scale before softmax. Intended domain: arbitrary B,C with positive predictions, nonnegative targets and all documented special-value extensions stated separately. Executable restrictions belong in the later interface: u64 element and byte offsets without overflow, correctly sized/aligned buffers, output non-aliasing, sufficient allocation and device launch resources. They must cover the original workload; available GPU memory does not narrow the intended specification domain. One canonical GPU kernel per task is required; no multi-launch design is proposed here. Stress: exact dyadic loss terms, branch boundaries and their neighbors, cancellation, extreme magnitudes, NaNs/infinities/zero signs, empty and singleton axes, and nondefault supported constructor settings.

Recorded device-only validation: the original-count float64 CUDA formula fails allocating a further 2,147,483,648-byte materialized KL tensor with 6 GiB already allocated by PyTorch, exceeding the RTX 3070 capacity of 8,218,804,224 bytes. The unchanged forward fails before candidate execution in the float64 diagnostic; this is framework allocation, independent of candidate optimization. Original float32 V1 and candidate GPU tests passed. Preserve the full float64 case for revalidation with bounded managed storage. The failed official spec-check remains failed; no status or evidence is relabeled.

Current resource policy: the owner authorizes full original-workload validation with bounded CUDA managed storage backed by the existing worker host RAM. This entry is outside the 44 explicitly deferred resource parks. The earlier device-only failure or VRAM lower bound does not establish a managed-storage capacity bound. Retain every original input, output, seed requirement, comparison and tolerance; only current generated checks can establish a pass. Numerical fidelity and construction requirements remain independent of capacity.

## 9. KernelBench blind spots

Positive dense probability rows miss target=0 and invalid-log behavior, and do not establish the distinction between xlogy-minus-product and a factored formula. A wrong batchmean divisor needs a non-square B,C probe. One seeded random workload and an allclose comparison do not establish indexing for boundary shapes, special values, or general parameters. Small errors and different rounded graphs can pass; a passing original test is not semantic approval.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
