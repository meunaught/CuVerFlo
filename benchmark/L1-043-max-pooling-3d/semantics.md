# Semantics record: L1-043 max pooling 3d

## 1. Operator and defaults

`self.maxpool(x)` instantiates torch.nn.MaxPool3d. Effective original settings: kernel_size=3, stride=2, padding=1, dilation=3, return_indices=False, ceil_mode=False. Scalars expand to all spatial dimensions; AvgPool stride=None resolves to kernel_size. Sources: [torch.nn.MaxPool3d (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.nn.MaxPool3d.html); [aten/src/ATen/native/cuda/DilatedMaxPool3d.cu:1](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/DilatedMaxPool3d.cu#L1-L16); [torch/nn/modules/pooling.py:235](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/torch/nn/modules/pooling.py#L235-L270).

## 2. Dtypes

Input/output float32. No indices are returned for the original configuration; return_indices=True would additionally return int64 indices and must be a distinct explicit interface case.

## 3. Layout

Contiguous N,C,spatial input [16, 32, 128, 128, 128], output [16, 32, 62, 62, 62]. For each spatial axis O=floor((I+2P-D*(K-1)-1)/S)+1; output (n,c,t) reads taps at t*S-P+j*D. Preserve the input dimension order, with last spatial axis fastest.

## 4. Preconditions

Valid positive kernel/stride/dilation, nonnegative padding satisfying PyTorch pooling validation, and a positive computed spatial output. No restriction to positive values. Empty batch is separate from an empty spatial dimension, which pooling rejects. Constructor-exposed legal scalar/tuple settings belong to the generalized domain.

## 5. Parameters and state

No tensor parameters, buffers, or observable state updates. Inputs are read-only. Training/eval mode does not change this forward computation. The pooling module stores configuration only; there are no weights or running statistics.

## 6. Special values

Initialize max to -infinity, traverse valid taps in depth/height/width order, update if current<tap OR isnan(tap). Equal finite values keep the earlier tap; successive NaNs replace the accumulator, so the CUDA loop selects the last NaN, unlike the family note’s first-NaN suggestion. ±0 ties preserve the selected tap sign. Padding behaves as -infinity; an all-padding sampled window returns -infinity. Payload preservation for signaling NaNs and the exact returned index under ties require V2. (confirm in V2)

## 7. Reduction orders

No arithmetic reduction: bit-defined selection with the traversal and NaN rule above. Proposed G2E comparisons are bitwise (including signed zero and payload when preserved), and int64 exact if indices are exposed. V2B64_NA: selection/movement has no float64 numerical twin requirement.

Construction interface: a launch returns values and, when requested, exact int64 indices through a four-word aligned per-output buffer (value, padding word, low index word, high index word). The adapter exposes the words as the original float32 values and int64 indices without numerical conversion. The original return_indices=False interface uses one word per value. The pinned CUDA kernel initializes the index from the first dilation-aligned nonnegative start on each axis, including all-padding sampled windows; it keeps that index for all-negative-infinity taps. Its spatial index arithmetic is signed 32-bit before sign extension to int64. Optional-index controls retain this rule, finite ties, both zero signs and multiple NaN payloads. Ceil-mode output sizing removes a final window whose start is in the right padding, matching the forwarded operator setting.

## 8. Domains

Original: [16, 32, 128, 128, 128] U[0,1), constructor [3, 2, 1, 3], output [16, 32, 62, 62, 62]. Intended specification domain: compatible rank and arbitrary f32 values, with valid pooling configuration. Executable restrictions belong in the later interface: u64 element and byte offsets without overflow, correctly sized/aligned buffers, output non-aliasing, sufficient allocation and device launch resources. They must cover the original workload; available GPU memory does not narrow the intended specification domain. One canonical GPU kernel per task is required; no multi-launch design is proposed here. Stress: negative borders, all-padding sampled windows, distinct tie encodings, multiple NaNs, asymmetric spatial sizes, padding, strides and singleton/invalid empty spatial axes.

## 9. KernelBench blind spots

Positive random data does not expose a zero-padding substitute for -infinity or finite/NaN tie rules; exact returned indices are absent from the original configuration. One seeded random workload and an allclose comparison do not establish indexing for boundary shapes, special values, or general parameters. Small errors and different rounded graphs can pass; a passing original test is not semantic approval.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
