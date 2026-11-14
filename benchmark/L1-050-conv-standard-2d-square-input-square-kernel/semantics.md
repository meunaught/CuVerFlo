# Semantics record: L1-050 conv standard 2d square input square kernel

## 1. Operator and defaults

Actual forward: `x = self.conv1(x); return x`.

`conv1`: nn.Conv2d, input [256, 3, 224, 224], output [256, 96, 55, 55], kernel=[11, 11], stride=[4, 4], padding=[2, 2], dilation=[1, 1], groups=1, bias=True.

num_classes is accepted but unused: forward computes only conv1, not a classifier. This module leaves bias=True at the PyTorch default. PyTorch defaults not overridden: padding_mode="zeros", dilation=1, stride=1, padding=0, groups=1, bias=True, and output_padding=0 for transposed modules; the effective settings above override them. Sources: [torch.nn.Conv2d (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Conv2d.html); [torch/nn/modules/conv.py:388](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/torch/nn/modules/conv.py#L388-L448); [aten/src/ATen/native/Convolution.cpp:1236](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/Convolution.cpp#L1236-L1286). Constructor correction of the recorded review; supporting observations are the immutable [review report](reviews/semantics.json) and its attachments. The recorded verdict does not approve these corrections.

## 2. Dtypes

Input, every weight/bias, rounded intermediate and final output: float32. No integer reformulation or f64 output. Proposed multiply/add accumulator precision is f32. The pinned CUDA build allows cuDNN TF32 by default (cudnn.allow_tf32=True, conv.fp32_precision="tf32"). This task’s recorded review configuration stayed fp32-accurate; that observation does not guarantee a different shape or batch chooses the same algorithm. Record the effective precision and configuration on every original-shape run; contraction/reassociation remains a separate arithmetic question.

## 3. Layout

Contiguous logical N,C,spatial tensors; original input [256, 3, 224, 224], output [256, 96, 55, 55]. Spatial order is exactly the order of arguments in reference.py, not the English variable names. `conv1.weight` f32 [96, 3, 11, 11]; `conv1.bias` f32 [96]. Weight layout differs between standard [OC,IC/G,K...] and transposed [IC,OC/G,K...].

## 4. Preconditions

Positive IC,OC,groups with divisibility by groups; kernel,stride,dilation positive; padding nonnegative and computed spatial output positive. Weight/bias shape must match the constructor and input. No positivity restriction on x, weights or bias. num_classes is accepted but unused: forward computes only conv1, not a classifier. This module leaves bias=True at the PyTorch default.

## 5. Parameters and state

All listed weights and present biases are input parameters, snapshot as data and vary in validation; random initialization is not a permanent constant. No running buffers or forward state updates. Training/eval does not change these convolution calls; no gradient/backward contract is claimed. Constructor settings, including ignored arguments noted above, are metadata.

## 6. Special values

Every spatial tap contributes one rounded product. An out-of-input coordinate supplies positive zero while its weight is still read, so padded 0*infinity or 0*NaN contributes NaN. A window touching only padding still reduces these products; it is not an empty reduction. Read input NaNs and 0*infinity contaminate the sum. Cancellation, overflow and zero signs follow the declared rounded graph; bias, if present, is added once after the sum. The unchanged CUDA f32 and f64 directed first-infinite-tap probe on 2026-10-15 demonstrates this padding rule with TF32 disabled. Keep both the old probes and the added padded-infinite-first-tap regression. This replaces the omitted-tap interpretation that the old all-infinite-weight/zero-input probe could not distinguish; it is not a tolerance waiver or a domain restriction.

## 7. Reduction orders

For each output coordinate t, tap k maps to i=t*s-p+k*d on each spatial axis; use the read input when all coordinates are inside, otherwise positive zero. Include the product with the tap weight in both cases. For output channel o, g=floor(o/(OC/G)); c ranges over g*(IC/G)..(g+1)*(IC/G)-1. Terms are x[n,c,i]*weight[o,c-g*(IC/G),k], without reversing k (cross-correlation). Output size per axis is floor((I+2P-D*(K-1)-1)/S)+1. Natural term sequence: lexicographic spatial taps, then increasing input channel within each tap; maximum original term count per convolution is 363. The reduction relation admits OrderLib members valid for each term count; an implementation must declare one uniform choice. Linear partials start at +0; trees and segmented orders use the library initialization exactly. Products are rounded to f32 before addition, with no implicit FMA. CUDA library contraction/reassociation is a framework fidelity question, not an identity of this graph. Bias, if present, is added once after the sum in the proposed graph; confirm CUDA association. Use Linear or another valid uniform OrderLib order; each output has (IC/G)*product(K) products, including padded taps; the selected order must be valid for that count. V2a uses bitwise exact dyadic/integer witnesses with representable intermediates to test the index map and graph; V2c checks exceptional categories and zero signs without a tolerance waiver. This task has no pinned transcendental, so it does not justify a transcendental V2B_TOL. Finite f32 order differences are diagnostics, not an exact PyTorch target; any additional numeric tolerance needs measured task-specific justification before freeze. V2B64_TOL = (1e-9, 0.0) (rtol, atol) diagnoses the float64 graph against CUDA PyTorch; near-zero cancellation still needs exact controls. The independent CPU executable reference replays the declared graph and is not required to match CPU PyTorch dispatch. Keep the original KernelBench V1 tolerance unchanged and separate. Fidelity protocol: run the declared f32 graph against the verbatim CUDA PyTorch forward with cuDNN TF32 disabled explicitly for V2, including its float64 diagnostic. The standard kbv CLI can run in a process configured with torch.backends.cudnn.allow_tf32=False before entering its __main__; run_torch/stages use that process setting and the evidence records the resulting false flag. Do not change harness/kbv, the reference, or an entry adapter to hide the setting. V1 runs in a separate process with the pinned defaults unchanged; any default-TF32 deviations/failures are REFERENCE-NUMERICS (docs/06 §5), not permission to add or relax V2B_TOL or the V1 tolerance. A full-original-shape V1 result is still required; the reduced-batch review observation is not its replacement. Evidence: [recorded precision probe](reviews/semantics/probe_conv_tf32.out), [environment](reviews/semantics/probe_env.out), [KernelBench precision inspection](reviews/semantics/probe_kernelbench_tf32.out).

## 8. Domains

Original workload: input [256, 3, 224, 224], U[0,1), constructor arguments [1000]; output [256, 96, 55, 55] with initialized parameter snapshots. Intended specification domain: matching rank, arbitrary legal dimensions and values of all input/state tensors, preserving the actual constructor behavior and exposing its forwarded options. Executable restrictions belong in the later interface: u64 element and byte offsets without overflow, correctly sized/aligned buffers, output non-aliasing, sufficient allocation and device launch resources. They must cover the original workload; available GPU memory does not narrow the intended specification domain. One canonical GPU kernel per task is required; no multi-launch design is proposed here. Stress: asymmetric shapes/filters, nontrivial stride/dilation/padding, group isolation, boundaries/no-tap outputs, nonzero bias when exposed, negative weights, special categories and singleton/invalid-empty spatial inputs.

Construction padding correction (2026-10-15, under the owner authorization to apply needed corrections): build/remaining77-conv-padding-probe.log records the counterexample to omitted padded products for this task. The candidate graph now includes the zero-filled product for every out-of-input tap, with the unchanged input/weight index map and all existing cases/tolerances. The padded-infinite-first-tap case is retained. Its replacement proof, CUDA fidelity, GPU/sanitizer and original-workload checks must pass before release; historical evidence of the earlier graph is not acceptance of this correction.

## 9. KernelBench blind spots

num_classes is accepted but unused: forward computes only conv1, not a classifier. This module leaves bias=True at the PyTorch default. Random positive inputs with one initialized state do not exercise varied bias/weight, category-sensitive padding, grouped channel independence or other legal configurations. Wrong tap direction, channel transposition and wrong output_padding need exact basis/impulse witnesses. One seeded random workload and an allclose comparison do not establish indexing for boundary shapes, special values, or general parameters. Small errors and different rounded graphs can pass; a passing original test is not semantic approval.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 Â§2).
