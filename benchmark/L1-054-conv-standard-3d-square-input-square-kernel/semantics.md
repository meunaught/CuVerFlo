# Semantics record: L1-054 conv standard 3d square input square kernel

## 1. Operator and defaults

Actual forward: `return self.conv3d(x)`.

`conv3d`: nn.Conv3d, input [16, 3, 64, 64, 64], output [16, 64, 62, 62, 62], kernel=[3, 3, 3], stride=[1, 1, 1], padding=[0, 0, 0], dilation=[1, 1, 1], groups=1, bias=False.

 PyTorch defaults not overridden: padding_mode="zeros", dilation=1, stride=1, padding=0, groups=1, bias=True, and output_padding=0 for transposed modules; the effective settings above override them. Sources: [torch.nn.Conv3d (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Conv3d.html); [torch/nn/modules/conv.py:568](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/torch/nn/modules/conv.py#L568-L628); [aten/src/ATen/native/Convolution.cpp:1236](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/Convolution.cpp#L1236-L1286). Constructor correction of the recorded review; supporting observations are the immutable [review report](reviews/semantics.json) and its attachments. The recorded verdict does not approve these corrections.

## 2. Dtypes

Input, every weight/bias, rounded intermediate and final output: float32. No integer reformulation or f64 output. Proposed multiply/add accumulator precision is f32. The pinned CUDA build allows cuDNN TF32 by default (cudnn.allow_tf32=True, conv.fp32_precision="tf32"). This task’s recorded review configuration stayed fp32-accurate; that observation does not guarantee a different shape or batch chooses the same algorithm. Record the effective precision and configuration on every original-shape run; contraction/reassociation remains a separate arithmetic question.

## 3. Layout

Contiguous logical N,C,spatial tensors; original input [16, 3, 64, 64, 64], output [16, 64, 62, 62, 62]. Spatial order is exactly the order of arguments in reference.py, not the English variable names. `conv3d.weight` f32 [64, 3, 3, 3, 3]; bias is absent under the original constructor. Weight layout differs between standard [OC,IC/G,K...] and transposed [IC,OC/G,K...].

## 4. Preconditions

Positive IC,OC,groups with divisibility by groups; kernel,stride,dilation positive; padding nonnegative and computed spatial output positive. Weight/bias shape must match the constructor and input. No positivity restriction on x, weights or bias.

## 5. Parameters and state

All listed weights and present biases are input parameters, snapshot as data and vary in validation; random initialization is not a permanent constant. No running buffers or forward state updates. Training/eval does not change these convolution calls; no gradient/backward contract is claimed. Constructor settings, including ignored arguments noted above, are metadata.

## 6. Special values

NaN terms and 0*infinity products can contaminate sums; cancellation and overflow depend on the order. Padding is mathematically zero, while the proposed gather omits out-of-input taps; inserting 0*nonfinite-weight terms is not equivalent. The recorded review probe was interpreted as padded-tap omission, but the 2026-10-15 directed CUDA counterexample below disproves that interpretation for this ordinary convolution. The observations of +0 and read-input NaN propagation describe only the configurations tested. Keep these directed cases in V2c; they settle those observed configurations rather than proving all future cuDNN algorithms identical. An output receiving no valid terms uses +0 before optional bias; adding bias to an empty sum versus returning bias directly can distinguish -0. (confirm in V2)

## 7. Reduction orders

At each output coordinate, the ordinary cuDNN comparison graph includes every spatial tap and input channel within the selected group. Out-of-input coordinates contribute the IEEE binary32 product of positive zero and that tap's stored weight, including its NaN/infinity behavior. Terms are reduced in one declared uniform OrderLib order and bias is added once after the sum. Cross-correlation does not reverse the kernel. The fixed ABI and operator geometry retain every exposed constructor parameter and state tensor.

For contiguous NCDHW 3D depthwise dispatch, IC>1, groups=IC and indexable input/weight tensors below INT_MAX select the source-derived valid-tap fold. It starts at positive zero and adds bias only after the fold. The CUDA source uses sum += weight*input; the proposed explicit FMA contraction must be confirmed by the retained CUDA controls. Output channel multipliers are retained.

The native branches skip out-of-input taps. In 2D the bias seeds the FMA chain; in 3D bias is added after the zero-seeded chain. The same operation graph is used by the executable reference and single-source kernel. Existing suites are retained; additional channel-multiplier, fused-cancellation, bias-association and padded-infinite-tap cases exercise the dispatch boundary. These are candidate graph corrections pending all required checks, not an acceptance claim. The ordinary branch is a declared comparison graph; it does not assert identity with every cuDNN/TF32 algorithm. Precision settings are recorded by each run, and the original V1 workload and default backend remain required.

V2a and V2c retain their existing bitwise/category requirements. V2B64_TOL remains (1e-9,0.0); every old case, numerical policy and tolerance is unchanged. Remaining original-shape TF32, float64 signed-zero and algorithm-association failures must stay visible. No dtype-specific twin, case-specific arithmetic adjustment or weaker output gate is introduced.




### Explicit arithmetic policies and fidelity scope

The executable kernel and its `post` select one graph for the entire output. Ordinary convolution uses the declared OrderLib order over rounded products, then adds bias once. Native depthwise paths retain their source-derived FMA fold and rank-specific bias placement. The `tf32` ABI flag applies TF32 round-to-nearest with ties away from zero to both operands of each ordinary product; bias is not quantized. Native depthwise ignores this permission because that path uses full binary32 operands. Shapes, values, labels and case names never select arithmetic policies.

`task_post` is a distinct, explicit task relation. It permits the selected graph, and when TF32 is allowed it also permits the full-precision graph. For Linear order, a zero-seeded binary32 FMA fold with the same operand policy and bias placement is also permitted. With TF32 allowed and exactly one contraction term, a direct rounded-product graph is permitted as well. A further Linear alternative rounds products gradually, then flushes subnormal add operands and results to signed zero at each accumulation step; it ends with the same flushed add of bias or positive zero. This explicitly models the retained default-backend subnormal counterexamples. Products are not flushed before multiplication. Every alternative applies uniformly to the entire output. Alternatives do not permit per-element mixtures, arbitrary rounding intervals, changed padding, changed weights or different constructor semantics. The reference proves each executable predicate equal to its specification, and proves that the kernel postcondition implies the task relation. This changes the fidelity relation; it is not a proof of bit equality or a proved tolerance against PyTorch.

The versioned V2 protocol is `cuda-fp32-backend-states-v4`: the original nondeterministic cuDNN state is retained in every baseline case, with deterministic counterparts using identical inputs and state. Both states run with cuDNN TF32 disabled and with its permission enabled. Benchmarking remains false and CUDA matmul TF32 remains false. Every previous case and tolerance remains. The original float32 Model forward is executed on CUDA for each case. A comparison must match one entire declared graph and its verified task predicate. The kernel's own GPU checks and program mutation checks still use its exact selected postcondition. All four caller settings are restored on success or failure. Original-size V1 uses KernelBench's original workload, at least five seeds, original tolerance and the unmodified default backend settings; a V2 pass cannot replace V1.

The float64 diagnostic explicitly extends the zero-seeded contraction formula: CUDA float64 convolution without bias, add a positive-zero tensor, then add bias once. This preserves the specified initialization instead of adopting a double backend's direct-product zero sign. TF32 operand conversion is extended independently using CUDA float64 exponent/significand operations. Native depthwise retains its existing float64 forward. The diagnostic requires a single direct convolution forward, rejects compositions, and retains strict dtype, NaN, infinity and signed-zero comparisons at V2B64_TOL=(1e-9,0). It does not replace the float32 fidelity oracle. No tolerance, original workload or domain is reduced.

The application runner always chooses full binary32 operands for this entry, for every shape and value. This is a fixed implementation policy; it does not inspect dtype, data, case name or workload geometry. The original CUDA PyTorch reference retains its default TF32 permission. The proof `full_precision_is_permitted` establishes that the full-precision kernel graph meets the TF32-allowed task relation. The same single-source kernel's explicit TF32 mode remains covered by synthetic ABI tests and its exact postcondition. Original-workload compatibility still requires the unchanged five-seed V1 check; choosing full precision supplies no automatic passing result.


The flushed-add rule matches the numerical rule specified for global
`atom.add.f32` in the [CUDA 13.0 PTX ISA](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom):
round to nearest-even, with subnormal add inputs and results replaced by signed
zero. This identifies a documented CUDA arithmetic rule, not cuDNN's selected
algorithm. The actual cuDNN path has not been established; the retained CUDA
counterexamples and both backend states remain the fidelity evidence.

## 8. Domains

Original workload: input [16, 3, 64, 64, 64], U[0,1), constructor arguments [3, 64, 3]; output [16, 64, 62, 62, 62] with initialized parameter snapshots. Intended specification domain: matching rank, arbitrary legal dimensions and values of all input/state tensors, preserving the actual constructor behavior and exposing its forwarded options. Executable restrictions belong in the later interface: u64 element and byte offsets without overflow, correctly sized/aligned buffers, output non-aliasing, sufficient allocation and device launch resources. They must cover the original workload; available GPU memory does not narrow the intended specification domain. One canonical GPU kernel per task is required; no multi-launch design is proposed here. Stress: asymmetric shapes/filters, nontrivial stride/dilation/padding, group isolation, boundaries/no-tap outputs, nonzero bias when exposed, negative weights, special categories and singleton/invalid-empty spatial inputs.

Construction gate: numerical fidelity and original-workload compatibility require current generated passing records before freeze or acceptance. A proof against the selected arithmetic graph alone does not settle a framework mismatch.

Construction gate: numerical fidelity and original-workload compatibility require current generated passing records before freeze or acceptance. A proof against the selected arithmetic graph alone does not settle a framework mismatch.

## 9. KernelBench blind spots

Random positive inputs with one initialized state do not exercise varied bias/weight, category-sensitive padding, grouped channel independence or other legal configurations. Wrong tap direction, channel transposition and wrong output_padding need exact basis/impulse witnesses. One seeded random workload and an allclose comparison do not establish indexing for boundary shapes, special values, or general parameters. Small errors and different rounded graphs can pass; a passing original test is not semantic approval.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 Â§2).
