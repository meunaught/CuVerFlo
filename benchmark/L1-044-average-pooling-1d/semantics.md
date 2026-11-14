# Semantics record: L1-044 Average pooling 1D

Source basis: the immutable [KernelBench reference](provenance/reference.py), pinned at
`423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, and CUDA PyTorch **2.14.0+cu130**
(revision `08187d9e0fba026dc8217405802ab5381dc88d90`). Constructor corrections: **2026-10-15**.
CUDA is the framework fidelity target. Recorded harness results determine which checks pass;
this semantics record does not itself establish a claim.

## 1. Operator and defaults

`nn.AvgPool1d(k, stride=s, padding=p)` with k=8,s=1,p=4. Omitted `ceil_mode=False`, `count_include_pad=True`; unlike the PyTorch stride default None→k, the wrapper default is s=1. [torch.nn.AvgPool1d, PyTorch 2.14](https://docs.pytorch.org/docs/2.14/generated/torch.nn.AvgPool1d.html). ATen maps this to a height-1 AvgPool2d: [aten/src/ATen/native/Pooling.cpp:114–143](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/Pooling.cpp#L114-L143). The divisor includes the specified padding; for ceil_mode=False every full padded window has k entries, so y is the valid-input sum divided by k. No dilation, divisor_override, or return_indices is part of this wrapper.

## 2. Dtypes

x and y float32. The declared CUDA graph accumulates in float32, then divides by the integer divisor converted for that operation. A float64-twin case uses float64 arithmetic.

## 3. Layout

x `[B,C,L]`, output `[B,C,O]` with `O=floor((L+2p-k)/s)+1`. Original O=65537, so padding makes the output one element longer than the input. Window i=t*s-p+r, 0<=r<k; out-of-input taps are the padding and count in the divisor. Both tensors are logically row-major contiguous.

## 4. Preconditions

B>=0, C,L,k,s>0, 0<=p<=floor(k/2), O>0 and exact buffer size; conditions follow the pooling API. No restriction to nonnegative or finite values. `ceil_mode=False` and `count_include_pad=True` are fixed; varying them would change the contract.

## 5. Parameters and state

No parameters, buffers, state updates, or training/eval dependence. k,s,p are constructor metadata. x is not modified.

## 6. Special values

- An arithmetic NaN propagates; no NaN sign or payload equality is promised by the declared G2 relation (`feq`). (checked by V2)
- Opposite infinities combine to NaN; a single infinity with finite terms has its sign. (checked by V2)
- Overflow, underflow, subnormals, cancellation, and the sign of an exact zero depend on the declared operation order. No flush-to-zero is allowed in the proposed reference. (checked by V2)
- Zero-initialised sums of negative-zero terms yield positive zero for the planned orders. (checked by V2)
- Padding has no data value read; it counts in k, so a border window of all-one valid data is below one when partly padded. (checked by V2)
- A window with no valid inputs returns +0 if the API admits that geometry; valid windows of all −0 use the sum’s +0 initialisation. (checked by V2)
- Empty batch gives `[0,C,O]`; invalid empty spatial dimensions are rejected. There is no comparison tie selection. (checked by V2)

- A negative quotient can underflow to −0 in the declared division-only graph. (checked by V2)

## 7. Reduction orders

Gather the in-bounds window terms, sum them in the declared order from +0, then divide
once by the full kernel width (count_include_pad=True). The default divisor is exact
for the power-of-two exact probes. Preserve CUDA's signed zeros on underflow; do not
replace this graph with per-term division. The existing cases and tolerances remain
unchanged.

## 8. Domains

Original: `[64,128,65536]`, float32 U[0,1), 536,870,912 elements (2 GiB); output `[64,128,65537]`. Proposed specification: all float32 values and valid rank-3 shapes for the fixed divisor policy; k,s,p may vary within the documented constructor domain for stress.

Executable limits will be specified and checked in the S2 interface and launch glue: u64 element/byte offsets without overflow, matching buffer lengths, aligned allocations, non-aliasing outputs, and device memory and launch limits. They must include the original workload; no machine or grid limit is imposed as a mathematical precondition here.

Stress: k=1,3,4,8; padding 0 and half-k; non-power-of-two divisors; border impulses, all-one borders, negatives, special values, empty batch and boundary lengths. Retain original k,s,p and O=65537 as a shape check.

## 9. KernelBench blind spots

One positive random workload never tests signed zeros, NaNs, overflow or cancellation. Allclose can hide small dropped contributions, and k=8 does not distinguish some reciprocal-versus-division roundings. Excluding padding from the divisor changes borders and should be detectable even on the original data; it is a future negative control, not a claimed blind spot. Explicit shape checks detect dropping the final padded output.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
