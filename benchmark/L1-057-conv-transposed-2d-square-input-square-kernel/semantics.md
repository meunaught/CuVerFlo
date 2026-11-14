# Semantics record: L1-057 Transposed convolution 2D, square input and kernel

Source basis: the immutable [KernelBench reference](provenance/reference.py), imported by `kbv`
from commit `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, and PyTorch **2.14.0+cpu**
(revision `08187d9e0fba026dc8217405802ab5381dc88d90`). Source/default inspection: **2026-10-13 (same day)**.
This is an S1 draft for independent review: proposed domains and G2/G2E relations are not recorded claims.
All special-value rules remain to be confirmed by harness V2; small orientation probes are not V2 evidence.

## 1. Operator and defaults

`Model(64,64,3)` constructs nn.ConvTranspose2d with stride=1, padding=0, output_padding=0, groups=1, bias=False. The wrapper default disables bias despite the PyTorch module’s `bias=True` default; omitted dilation=1, padding_mode='zeros', device/dtype factory None. [torch.nn.ConvTranspose2d, PyTorch 2.14](https://docs.pytorch.org/docs/2.14/generated/torch.nn.ConvTranspose2d.html); [torch/nn/modules/conv.py:1133–1209](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/torch/nn/modules/conv.py#L1133-L1209). This is the transpose of the cross-correlation map, not an inverse convolution. Each input scatters through every kernel tap to (h+r,w+s) in the output. The pinned CPU backend selects oneDNN `ConvBackend::MkldnnTranspose` under the original-shape heuristic (CPU float, batch>1, kernel width 3): [aten/src/ATen/native/Convolution.cpp:502–545](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/Convolution.cpp#L502-L545) and [aten/src/ATen/native/Convolution.cpp:1315–1318](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/Convolution.cpp#L1315-L1318). The following naive fallback illustrates the scatter definition, not the selected backend: [aten/src/ATen/native/NaiveConvolutionTranspose2d.cpp:316–381](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/NaiveConvolutionTranspose2d.cpp#L316-L381); the proposed specification gathers those same contributions per output, without asserting PyTorch’s arithmetic order.

## 2. Dtypes

x, `conv_transpose2d.weight`, y float32. No bias tensor. A float64-twin run converts both x and weight; integer arithmetic must not replace the tensor values.

## 3. Layout

x `[B,IC,H,W]`, weight `[IC,OC,K,K]`, y `[B,OC,OH,OW]`, OH=H+K−1, OW=W+K−1 for the recorded defaults. Weight offset `((c*OC+o)*K+r)*K+s`; input offset `((b*IC+c)*H+h)*W+w`. The weight layout is input-channel first, transposed relative to ordinary convolution.

General documented output length per spatial axis is `(input−1)*stride−2*padding+dilation*(kernel−1)+output_padding+1`; for this task the recorded defaults give the sizes above. `output_padding` resolves a shape ambiguity; it is not zero-filled input padding. All tensors are logical row-major contiguous.

## 4. Preconditions

B>=0; IC,OC,K,H,W>0; exact x length B*IC*H*W and weight IC*OC*K*K. These come from the reference constructor and module shape rules. Intended task contract fixes stride=1,padding=0,output_padding=0,dilation=1,groups=1,bias=False and does not pass output_size. No restrictions on input/weight signs, finiteness or structure.

## 5. Parameters and state

State key `conv_transpose2d.weight`, original shape `[64,64,3,3]`.

The module weight is a specification input even though forward receives only x. Preserve its state key and snapshot/load it with `Case.state` (strict state-dict loading) in S2. The constructor uses PyTorch random parameter initialization; V1’s replacement module must reproduce that initialization and its seeding order. Do not reinterpret weights as constants, omit them because they were initialized once, or independently randomize the compared modules. No bias tensor or running buffers exist for the recorded task settings. The weight and x are read-only during forward; train/eval does not change it.

## 6. Special values

- An arithmetic NaN propagates; no NaN sign or payload equality is promised by the proposed G2 relation (`feq`). (confirm in V2)
- Opposite infinities combine to NaN; a single infinity with finite terms has its sign. (confirm in V2)
- Overflow, underflow, subnormals, cancellation, and the sign of an exact zero depend on the declared operation order. No flush-to-zero is allowed in the proposed reference. (confirm in V2)
- Zero-initialised sums of negative-zero terms yield positive zero for the planned orders. (confirm in V2)
- Products are separately rounded in the proposed G2 graph. `0*inf`, nonfinite weights, and cancellation of infinite products can produce NaN; PyTorch backend FMA/order is not assumed identical. (confirm in V2)
- NaN influence follows the channel and spatial contributions in the recorded formula; unrelated outputs are not automatically poisoned by a NaN elsewhere. (confirm in V2)
- Empty batch shape handling must be checked against the selected backend; zero spatial/channel sizes are rejected by the intended shape domain. There is no comparison tie rule. (confirm in V2)
- Every valid output at the recorded stride/dilation has at least one spatial contribution; negative-zero products follow the +0 initialisation. If a later reviewed strided/dilated extension has zero contributions, it must give +0 without bias and explicitly test that rule. (confirm in V2)

- The pinned default is `torch.backends.cudnn.conv.fp32_precision="tf32"` / `cudnn.allow_tf32=True`, unlike CUDA matmul’s `fp32_precision="none"` on this build. This permits TF32 convolution on supported hardware; it does not establish the selected cuDNN algorithm actually uses it. Actual backend/flags must be recorded at V1 and v2_cuda. Source: [aten/src/ATen/Context.h:546–560](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/Context.h#L546-L560) and [aten/src/ATen/Context.cpp:219–239](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/Context.cpp#L219-L239). (confirm in V2)

## 7. Reduction orders

The original contraction capacity is 576 terms per output before boundary gathers. The original-length validation cases remain required. Leading unit spatial dimensions represent 1D/2D tensors in the common three-axis ABI; this adds no elements or arithmetic. A forward tap reads t*s-p+k*d. A transposed tap reads u/s only when u=t+p-k*d is nonnegative, divisible by s and inside the input. Forward output sizes are floor((I+2P-D*(K-1)-1)/S)+1; transposed sizes are (I-1)*S-2P+D*(K-1)+output_padding+1. The actual source constructor bindings, weight layout, state and task_geometry predicate determine the legal parameters.


For each output coordinate t and tap k, include an input coordinate i only if t+p-k*d is divisible by s on every spatial axis and i=(t+p-k*d)/s lies in the input. For output channel o, g=floor(o/(OC/G)); input c ranges over g*(IC/G)..(g+1)*(IC/G)-1. Terms are x[n,c,i]*weight[c,o-g*(OC/G),k]. Output size per axis is (I-1)*S-2P+D*(K-1)+output_padding+1. output_padding selects output extent; it is not a tensor of extra zero inputs. Natural term sequence: lexicographic spatial taps, then increasing input channel within each tap; maximum original term count per convolution is 288. The reduction relation admits OrderLib members valid for each term count; an implementation must declare one uniform choice. Linear partials start at +0; trees and segmented orders use the library initialization exactly. Products are rounded to f32 before addition, with no implicit FMA. CUDA library contraction/reassociation is a framework fidelity question, not an identity of this graph. Bias, if present, is added once after the sum in the proposed graph; confirm CUDA association. Use Linear or another valid uniform OrderLib order; variable gather counts need an order valid for every count. V2a uses bitwise exact dyadic/integer witnesses with representable intermediates to test the index map and graph; V2c checks exceptional categories and zero signs without a tolerance waiver. This task has no pinned transcendental, so it does not justify a transcendental V2B_TOL. Finite f32 order differences are diagnostics, not an exact PyTorch target; any additional numeric tolerance needs measured task-specific justification before freeze. V2B64_TOL = (1e-9, 0.0) (rtol, atol) diagnoses the float64 graph against CUDA PyTorch; near-zero cancellation still needs exact controls. The independent CPU executable reference replays the declared graph and is not required to match CPU PyTorch dispatch. Keep the original KernelBench V1 tolerance unchanged and separate.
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

## 8. Domains

Original x~U[0,1), `[8,64,1024,1024]` (2 GiB); w `[64,64,3,3]`; y `[8,64,1026,1026]`; constructor [64,64,3].

Proposed specification: all float32 input/weight pairs satisfying section 4, generic tensor/channel sizes, with the recorded task defaults.

Executable limits will be specified and checked in the S2 interface and launch glue: u64 element/byte offsets without overflow, matching buffer lengths, aligned allocations, non-aliasing outputs, and device memory and launch limits. They must include the original workload; no machine or grid limit is imposed as a mathematical precondition here.

Stress: spatial size 1,2,3 and launch boundaries; unequal IC/OC to detect weight-axis swaps; K=1,2,3; non-palindromic impulse filters; signed and nonfinite tensors. Use asymmetric H,W despite square original shapes. CUDA V1 and the original memory footprint remain future requirements.

## 9. KernelBench blind spots

Original positive x never exercises nonfinite or signed-zero contributions; initialized weights can be negative and must be preserved. IC=OC=64 hides the shape error of swapping weight channel axes, although values usually differ. Symmetric random-distribution statistics do not replace asymmetric-channel/impulse probes. Allclose can hide small missed border terms and zero-sign errors; planned reversed-tap, swapped-channel and omitted-border controls diagnose the gather map.

The original bounded distribution does not establish whether TF32 and separate-f32 arithmetic agree at the unchanged V1 threshold; cuDNN’s TF32 permission is a reference-numerics risk requiring measured original-workload evidence.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
