# Semantics record: L1-067 Standard convolution 1D

Source basis: the immutable [KernelBench reference](provenance/reference.py), pinned at
`423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, and CUDA PyTorch **2.14.0+cu130**
(revision `08187d9e0fba026dc8217405802ab5381dc88d90`). Constructor corrections: **2026-10-15**.
CUDA is the framework fidelity target. Recorded harness results determine which checks pass;
this semantics record does not itself establish a claim.

## 1. Operator and defaults

`Model(64,128,3)` constructs `nn.Conv1d(64,128,3,stride=1,padding=0,dilation=1,groups=1,bias=False)`. The wrapper explicitly overrides PyTorch’s `bias=True` default; `padding_mode='zeros'`, factory device/dtype None apply. [torch.nn.Conv1d, PyTorch 2.14](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Conv1d.html); [torch/nn/modules/conv.py:327–385](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/torch/nn/modules/conv.py#L327-L385). This is cross-correlation (no kernel reversal): for output t, sum x[b,c,t+r]*w[o,c,r] over r and c. ATen dispatch maps 1-D to supported convolution backends: [aten/src/ATen/native/Convolution.cpp:981–1004](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/Convolution.cpp#L981-L1004). Ordinary CPU lowering can use im2col+GEMM ([aten/src/ATen/native/ConvolutionMM2d.cpp:224–284](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/ConvolutionMM2d.cpp#L224-L284)); CUDA backend choice is recorded during V1. No bias is added and there is no activation.

## 2. Dtypes

x, `conv1d.weight` and y float32. Factory dtype is the benchmark default float32; any float64-twin module must convert weight and x together. Mixed-dtype/integer convolution is outside this entry.

## 3. Layout

x `[B,IC,L]`, w `[OC,IC,K]`, y `[B,OC,O]`, contiguous row-major, O=L−K+1 for the fixed s=1,p=0,d=1. Offsets: `(b*IC+c)*L+t+r`, `(o*IC+c)*K+r`, `(b*OC+o)*O+t`. Weight layout is output-channel first, unlike ConvTranspose.

## 4. Preconditions

B>=0; IC,OC,K,L>0; L>=K; exact x and weight lengths. These follow the task/default convolution shape rules. This intended task contract fixes stride=1,padding=0,dilation=1,groups=1,bias=False; no additional bounds on tensor values. Square matrices, positive weights or integerized floats are not preconditions.

## 5. Parameters and state

State key: `conv1d.weight`, original shape `[128,64,3]`.

The module weight is a specification input even though forward receives only x. Preserve its state key and snapshot/load it with `Case.state` (strict state-dict loading) in S2. The constructor uses PyTorch random parameter initialization; V1’s replacement module must reproduce that initialization and its seeding order. Do not reinterpret weights as constants, omit them because they were initialized once, or independently randomize the compared modules. No bias tensor or running buffers exist for the recorded task settings. The weight and x are read-only during forward; train/eval does not change it.

## 6. Special values

- An arithmetic NaN propagates; no NaN sign or payload equality is promised by the declared G2 relation (`feq`). (checked by V2)
- Opposite infinities combine to NaN; a single infinity with finite terms has its sign. (checked by V2)
- Overflow, underflow, subnormals, cancellation, and the sign of an exact zero depend on the declared operation order. No flush-to-zero is allowed in the proposed reference. (checked by V2)
- Zero-initialised sums of negative-zero terms yield positive zero for the planned orders. (checked by V2)
- Products are separately rounded in the declared G2 graph. `0*inf`, nonfinite weights, and cancellation of infinite products can produce NaN; PyTorch backend FMA/order is not assumed identical. (checked by V2)
- NaN influence follows the channel and spatial contributions in the recorded formula; unrelated outputs are not automatically poisoned by a NaN elsewhere. (checked by V2)
- Empty batch shape handling must be checked against the selected backend; zero spatial/channel sizes are rejected by the intended shape domain. There is no comparison tie rule. (checked by V2)
- Zero-initialised reductions of negative-zero products give +0 for the planned orders; no padding arithmetic occurs at the recorded p=0. (checked by V2)
- Retain `K1-backend-negative-zero`: CUDA returns +0 for the recorded negative-zero products, matching the +0-initialized declared sum.

- The pinned default is `torch.backends.cudnn.conv.fp32_precision="tf32"` / `cudnn.allow_tf32=True`, unlike CUDA matmul’s `fp32_precision="none"` on this build. This permits TF32 convolution on supported hardware; it does not establish the selected cuDNN algorithm actually uses it. Actual backend/flags must be recorded at V1 and v2_cuda. Source: [aten/src/ATen/Context.h:546–560](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/Context.h#L546-L560) and [aten/src/ATen/Context.cpp:219–239](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/Context.cpp#L219-L239). (checked by V2)

## 7. Reduction orders

The original contraction capacity is 192 terms per output before boundary gathers. The original-length validation cases remain required. Leading unit spatial dimensions represent 1D/2D tensors in the common three-axis ABI; this adds no elements or arithmetic. A forward tap reads t*s-p+k*d. A transposed tap reads u/s only when u=t+p-k*d is nonnegative, divisible by s and inside the input. Forward output sizes are floor((I+2P-D*(K-1)-1)/S)+1; transposed sizes are (I-1)*S-2P+D*(K-1)+output_padding+1. The actual source constructor bindings, weight layout, state and task_geometry predicate determine the legal parameters.


At each output coordinate, the ordinary cuDNN comparison graph includes every spatial tap and input channel within the selected group. Out-of-input coordinates contribute the IEEE binary32 product of positive zero and that tap's stored weight, including its NaN/infinity behavior. Terms are reduced in one declared uniform OrderLib order and bias is added once after the sum. Cross-correlation does not reverse the kernel. The fixed ABI and operator geometry retain every exposed constructor parameter and state tensor.

Groups are fixed at one by this constructor, so no native depthwise branch is introduced.

The native branches skip out-of-input taps. In 2D the bias seeds the FMA chain; in 3D bias is added after the zero-seeded chain. The same operation graph is used by the executable reference and single-source kernel. Existing suites are retained; additional channel-multiplier, fused-cancellation, bias-association and padded-infinite-tap cases exercise the dispatch boundary. These are candidate graph corrections pending all required checks, not an acceptance claim. The ordinary branch is a declared comparison graph; it does not assert identity with every cuDNN/TF32 algorithm. Precision settings are recorded by each run, and the original V1 workload and default backend remain required.

V2a and V2c retain their existing bitwise/category requirements. V2B64_TOL remains (1e-9,0.0); every old case, numerical policy and tolerance is unchanged. Remaining original-shape TF32, float64 signed-zero and algorithm-association failures must stay visible. No dtype-specific twin, case-specific arithmetic adjustment or weaker output gate is introduced.




### Explicit arithmetic policies and fidelity scope

The executable kernel and its `post` select one graph for the entire output. Ordinary convolution uses the declared OrderLib order over rounded products, then adds bias once. Native depthwise paths retain their source-derived FMA fold and rank-specific bias placement. The `tf32` ABI flag applies TF32 round-to-nearest with ties away from zero to both operands of each ordinary product; bias is not quantized. Native depthwise ignores this permission because that path uses full binary32 operands. Precision permission is an explicit ABI input. Native depthwise dispatch, where present, follows only the pinned source predicate described above; no case name, tensor value or arbitrary workload threshold selects a graph.

`task_post` is a distinct, explicit task relation. It permits the selected graph, and when TF32 is allowed it also permits the full-precision graph. For Linear order, a zero-seeded binary32 FMA fold with the same operand policy and bias placement is also permitted. With TF32 allowed and exactly one contraction term, a direct rounded-product graph is permitted as well. A further Linear alternative rounds products gradually, then flushes subnormal add operands and results to signed zero at each accumulation step; it ends with the same flushed add of bias or positive zero. This explicitly models the retained default-backend subnormal counterexamples. Products are not flushed before multiplication. Every alternative applies uniformly to the entire output. Alternatives do not permit per-element mixtures, arbitrary rounding intervals, changed padding, changed weights or different constructor semantics. The reference proves each executable predicate equal to its specification, and proves that the kernel postcondition implies the task relation. This changes the fidelity relation; it is not a proof of bit equality or a proved tolerance against PyTorch.

The versioned V2 protocol is `cuda-fp32-backend-states-v4`: the original nondeterministic cuDNN state is retained in every baseline case, with deterministic counterparts using identical inputs and state. Both states run with cuDNN TF32 disabled and with its permission enabled. Benchmarking remains false and CUDA matmul TF32 remains false. Every previous case and tolerance remains. The original float32 Model forward is executed on CUDA for each case. A comparison must match one entire declared graph and its verified task predicate. The kernel's own GPU checks and program mutation checks still use its exact selected postcondition. All four caller settings are restored on success or failure. Original-size V1 uses KernelBench's original workload, at least five seeds, original tolerance and the unmodified default backend settings; a V2 pass cannot replace V1.

The float64 diagnostic explicitly extends the zero-seeded contraction formula: CUDA float64 convolution without bias, add a positive-zero tensor, then add bias once. This preserves the specified initialization instead of adopting a double backend's direct-product zero sign. TF32 operand conversion is extended independently using CUDA float64 exponent/significand operations. Native depthwise retains its existing float64 forward. The diagnostic requires a single direct convolution forward, rejects compositions, and retains strict dtype, NaN, infinity and signed-zero comparisons at V2B64_TOL=(1e-9,0). It does not replace the float32 fidelity oracle. No tolerance, original workload or domain is reduced.


The flushed-add rule matches the numerical rule specified for global
`atom.add.f32` in the [CUDA 13.0 PTX ISA](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom):
round to nearest-even, with subnormal add inputs and results replaced by signed
zero. This identifies a documented CUDA arithmetic rule, not cuDNN's selected
algorithm. The actual cuDNN path has not been established; the retained CUDA
counterexamples and both backend states remain the fidelity evidence.

The V1 candidate launcher selects full IEEE binary32 operands uniformly for every shape and state, as justified by full_precision_is_permitted. TF32 permission does not require quantization. PyTorch retains all original default flags. V2 still exercises both precision permissions and both backend states. No workload size or tensor value selects this launcher policy.

## 8. Domains

Original x~U[0,1), `[32,64,131072]` (1 GiB); w `[128,64,3]`; y `[32,128,131070]`; constructor [64,128,3]. Proposed specification: all float32 x and weights with section-4 shapes and the recorded fixed defaults.

Executable limits will be specified and checked in the S2 interface and launch glue: u64 element/byte offsets without overflow, matching buffer lengths, aligned allocations, non-aliasing outputs, and device memory and launch limits. They must include the original workload; no machine or grid limit is imposed as a mathematical precondition here.

Stress: B=0,1,2; independent IC/OC; K=1,2,3; L=K and lengths near 255/256/257; channel/tap impulses, non-palindromic weights, negative weights and nonfinite products. The original dimensions remain a V1 requirement.

## 9. KernelBench blind spots

Positive random x does not exercise negative input, signed zeros or nonfinite products, though randomly initialized weights may have both signs. Large overlapping reductions can hide a small missing term under allclose. Exact impulse/non-palindromic tests distinguish cross-correlation from kernel reversal and swapped channel axes. Missing bias is not a blind spot for a task whose constructor disables it; parameter omission/seed mismatch is still a possible defect.

The original bounded distribution does not establish whether TF32 and separate-f32 arithmetic agree at the unchanged V1 threshold; cuDNN’s TF32 permission is a reference-numerics risk requiring measured original-workload evidence.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
