# Semantics record: L1-082 Depthwise convolution 2D, square input and kernel

Source basis: the immutable [KernelBench reference](provenance/reference.py), imported by `kbv`
from commit `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, and PyTorch **2.14.0+cpu**
(revision `08187d9e0fba026dc8217405802ab5381dc88d90`). Source/default inspection: **2026-10-13 (three days before this correction)**.
The immutable independent review is recorded; these are constructor-owned corrections, not acceptance claims.
All special-value rules remain to be confirmed by harness V2; small orientation probes are not V2 evidence.

## 1. Operator and defaults

`Model(64,3,1,0)` constructs `nn.Conv2d(64,64,3,stride=1,padding=0,groups=64,bias=False)`. Omitted dilation=1 and `padding_mode='zeros'`; factory device/dtype None. This is depthwise cross-correlation with channel multiplier 1: each output channel sees only the matching input channel. [torch.nn.Conv2d, PyTorch 2.14](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Conv2d.html); grouping and weight allocation: [torch/nn/modules/conv.py:104–174](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/torch/nn/modules/conv.py#L104-L174); forward call: [torch/nn/modules/conv.py:544–568](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/torch/nn/modules/conv.py#L544-L568). `groups=C` is task behavior, not a tuning choice. No pointwise stage, activation or kernel reversal is present; optional bias is added only when the constructor flag is true.

CUDA depthwise dispatch can choose cuDNN when `use_cudnn_depthwise` holds, otherwise native `CudaDepthwise2d`: [aten/src/ATen/native/Convolution.cpp:1289–1300](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/Convolution.cpp#L1289-L1300). Thus the cuDNN precision setting is not evidence that every depthwise CUDA execution uses TF32.

## 2. Dtypes

x, `conv2d.weight`, y float32. Weight is a learned tensor, not a bool mask or fixed filter. The float64 twin converts the parameter and input together.

## 3. Layout

x `[B,C,H,W]`; weight `[C,1,K,K]`; y `[B,C,OH,OW]` where OH=floor((H+2P−K)/S)+1, OW=floor((W+2P−K)/S)+1. Row-major offsets: `((b*C+c)*H+h)*W+w`; weight `c*K*K+r*K+s` (the second channel dimension has length 1). Output channel c accesses only input c. Square original inputs/kernels are given; allowing rectangular H,W is an extension with the same scalar square K.

## 4. Preconditions

B>=0; C,K,H,W,S>0; P>=0; H+2P>=K and W+2P>=K; exact tensor lengths; groups=C, out_channels=C. Stride S, padding P and optional bias are constructor inputs. Dilation is fixed at 1 and the channel multiplier is 1. No input or parameter value restriction is introduced. The scalar square-kernel constructor permits rectangular spatial inputs and integer stride/padding.

## 5. Parameters and state

State key `conv2d.weight`, original shape `[64,1,3,3]`.

The module weight is a specification input even though forward receives only x. Preserve its state key and snapshot/load it with `Case.state` (strict state-dict loading) in S2. The constructor uses PyTorch random parameter initialization; V1’s replacement module must reproduce that initialization and its seeding order. Do not reinterpret weights as constants, omit them because they were initialized once, or independently randomize the compared modules. The original workload has no bias; when the exposed bias constructor flag is true, `conv2d.bias` is also an explicit state input. There are no running buffers. The weight and x are read-only during forward; train/eval does not change it.

## 6. Special values

Dispatch is part of the rounded graph. For canonical contiguous NCHW binary32/binary64 inputs, IC=OC=groups>1 and both input/weight element counts strictly below INT_MAX select native CudaDepthwise2d in the pinned build. Its accumulator starts at the bias (or positive zero), visits spatial taps in lexicographic order, skips out-of-input taps, and performs fused weight*input+accumulator. A padding-only window returns the seed, including its zero sign. The other branch uses the declared cuDNN comparison graph: every tap contributes a separately rounded product with positive zero substituted outside the input, an OrderLib reduction starts at its prescribed seed, then bias is added once. Thus an invalid infinite-weight tap contaminates the cuDNN graph but is unread by the native graph. Do not identify these branches or their zero signs.

## 7. Reduction orders

For the cuDNN comparison branch, at each output coordinate t, tap k maps to i=t*s-p+k*d on each spatial axis; use the read input when all coordinates are inside, otherwise positive zero. Include the product with the tap weight in both cases. For output channel o, g=floor(o/(OC/G)); c ranges over g*(IC/G)..(g+1)*(IC/G)-1. Terms are x[n,c,i]*weight[o,c-g*(IC/G),k], without reversing k (cross-correlation). Output size per axis is floor((I+2P-D*(K-1)-1)/S)+1. Natural term sequence: lexicographic spatial taps, then increasing input channel within each tap; maximum original term count per output is 9. The reduction relation admits OrderLib members valid for each term count; an implementation must declare one uniform choice. Linear partials start at +0; trees and segmented orders use the library initialization exactly. In the native branch, the fixed bias-seeded FMA fold over valid taps replaces the following OrderLib sum. In the cuDNN comparison branch products are rounded to f32 before addition, with no implicit FMA. CUDA library contraction/reassociation is a framework fidelity question, not an identity of this graph. Bias is seeded before native FMA accumulation, and added once after the cuDNN comparison sum. Use Linear or another valid uniform OrderLib order; each output has (IC/G)*product(K) products, including padded taps; the selected order must be valid for that count. V2a uses bitwise exact dyadic/integer witnesses with representable intermediates to test the index map and graph; V2c checks exceptional categories and zero signs without a tolerance waiver. This task has no pinned transcendental, so it does not justify a transcendental V2B_TOL. Finite f32 order differences are diagnostics, not an exact PyTorch target; any additional numeric tolerance needs measured task-specific justification before freeze. V2B64_TOL = (1e-9, 0.0) (rtol, atol) diagnoses the float64 graph against CUDA PyTorch; near-zero cancellation still needs exact controls. The independent CPU executable reference replays the declared graph and is not required to match CPU PyTorch dispatch. Keep the original KernelBench V1 tolerance unchanged and separate. Fidelity is checked against the verbatim CUDA forward. Precision settings are recorded; V1 uses the pinned defaults. Default-TF32 deviations are recorded numerical failures, with no backend substitution or tolerance waiver. The native depthwise graph follows the pinned public CudaDepthwise2d implementation; IC=1 remains an independently tested comparison branch.

## 8. Domains

Original x~U[0,1), `[16,64,512,512]` (1 GiB); w `[64,1,3,3]`; y `[16,64,510,510]`; constructor [64,3,1,0]. Proposed specification: all float32 inputs and weights with section-4 shapes/defaults, with generic B,C,H,W,K and square kernel.

Executable limits will be specified and checked in the S2 interface and launch glue: u64 element/byte offsets without overflow, matching buffer lengths, aligned allocations, non-aliasing outputs, and device memory and launch limits. They must include the original workload; no machine or grid limit is imposed as a mathematical precondition here.

Stress: C=1,2,3; distinct channel impulses/filters; unequal H,W; K=1,2,3; H or W=K; lengths near tiling boundaries; ±0, subnormals, infinities and NaNs; a channel-local NaN probe.

## 9. KernelBench blind spots

Uniform random tensors do not exercise nonfinites, signed zeros or deliberate isolation of one channel’s contribution. Exact non-palindromic filters expose flipped taps; unique channel sentinels expose accidental dense/channel-mixed convolution. A dense-channel variant generally changes the original values, so it is a negative control rather than something asserted invisible. Original square H=W can mask a swapped H/W shape calculation until asymmetric stress cases are used.

The original bounded distribution does not establish whether TF32 and separate-f32 arithmetic agree at the unchanged V1 threshold; cuDNN’s TF32 permission is a reference-numerics risk requiring measured original-workload evidence.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).

Constructor correction for task 82: all public stride/padding/bias parameters are retained. The standard NCHW depthwise selector and valid-tap, bias-seeded FMA graph are shared with tasks 83/85; square K applies to both spatial axes, dilation is fixed at one. IC=1 uses the ordinary zero-filled product reduction branch. Native selection also requires input and weight indexability below INT_MAX. These are dispatch rules, not restrictions on numeric data. The original [16,64,512,512] workload and every old adapter case are preserved. Wider-precision diagnostics use the same graph without dtype-specific dispatch. The immutable review is not rewritten; this is the constructor's correction.
