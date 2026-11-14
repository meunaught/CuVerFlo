# Semantics record: L1-031 elu

## 1. Operator and defaults

Actual forward: `F.elu(x, alpha=self.alpha)`. alpha=1.0 from get_init_inputs; scale=input_scale=1 internally; inplace=False. self.alpha is a constructor scalar, not a trained parameter. Sources: [torch.nn.functional.elu (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.elu.html); [aten/src/ATen/native/cuda/ActivationEluKernel.cu:22](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/ActivationEluKernel.cu#L22-L45). 

## 2. Dtypes

Input/output float32, same dtype and shape. Python floating scalars are wrapped scalars converted to the tensor/opmath dtype, not integer ABI values. Each tensor-producing operation rounds its result to f32.

## 3. Layout

Original contiguous row-major input/output [4096, 393216]; pointwise map preserves every logical index. Intended layout is arbitrary contiguous shape; a later flattened ABI must preserve that shape.

## 4. Preconditions

No restriction on f32 input values. Pointwise empty tensors are meaningful. Constructor scalar values are inputs to the formula where exposed, not assumptions about the random draw.

## 5. Parameters and state

No tensor parameters, buffers, or observable state updates. Inputs are read-only. Training/eval mode does not change this forward computation. Constructor scalar settings: {'alpha': 1.0}; preserve nondefault values where the constructor exposes them, with scalar-to-f32 conversion at the CUDA opmath boundary.

## 6. Special values

The nonpositive branch includes signed zero; -infinity approaches -alpha; alpha=0 times a nonfinite intermediate must retain IEEE categories. Empty tensors return empty tensors; ties at branch thresholds follow the stated strict/non-strict comparison. Every rule in this section remains a validation obligation. (confirm in V2)

## 7. Reduction orders

No reduction or accumulator. Proposed graph: `x>0 ? fmul(x,1) : fmul(fexpm1(x),f32(alpha))` (f32 at every displayed fop). Pinned exp/log1p/expm1/tanh/erf replace CUDA library functions only in the independent declared graph; their numerical fidelity must be validated. No implicit FMA or reassociation. V2a: exact small integer/dyadic witnesses, chosen to keep all intermediate results representable, compare bitwise. V2c: classify NaNs/infinities and check zero signs rather than absorbing them into a tolerance. Proposed finite V2b policy is relative error 1e-5 with absolute floor 1e-7, for rounding/association (and pinned transcendental differences where present); near-zero cancellation requires separate exact controls. This is a pre-validation policy, not a measured bound; a failure must be investigated before freezing, not waived or silently relaxed. V2B64_TOL = (1e-9, 0.0) is the float64-twin diagnostic policy (rtol, atol). All PyTorch comparisons, including float64, run on the pinned CUDA worker. The independent CPU reference will replay the declared graph; CPU PyTorch dispatch is not an extra exact target. Keep the unmodified KernelBench V1 tolerance separately.

## 8. Domains

Original [4096, 393216], torch.rand U[0,1); get_init_inputs=[1.0]. Intended specification domain: all float32 encodings and all contiguous shapes, preserving constructor configuration. Executable restrictions belong in the later interface: u64 element and byte offsets without overflow, correctly sized/aligned buffers, output non-aliasing, sufficient allocation and device launch resources. They must cover the original workload; available GPU memory does not narrow the intended specification domain. One canonical GPU kernel per task is required; no multi-launch design is proposed here. Stress: ±0, subnormals, smallest/largest finite values, ±infinity, several NaN encodings, immediate neighbors of branch boundaries and empty/singleton shapes.

Construction hardware stop (2026-10-15, owner-authorized): the original framework inputs and simultaneously required outputs/temporaries need at least 19,327,352,832 bytes, exceeding the RTX 3070 capacity of 8,218,804,224 bytes. This is a necessary-memory lower bound, independent of candidate kernel optimization. Park original-workload validation as infrastructure-blocked on this worker; retain the original domain, suites and tolerances. This note does not change the harness status or turn a failed/skipped check into a pass.

## 9. KernelBench blind spots

The positive original input bypasses the negative branch and cannot test alpha. One seeded random workload and an allclose comparison do not establish indexing for boundary shapes, special values, or general parameters. Small errors and different rounded graphs can pass; a passing original test is not semantic approval.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
