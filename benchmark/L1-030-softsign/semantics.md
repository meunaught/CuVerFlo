# Semantics record: L1-030 softsign

## 1. Operator and defaults

Actual forward: `x / (1 + torch.abs(x))`. Explicit x / (1 + torch.abs(x)), with a materialized abs and rounded add; no softsign module defaults are involved. Sources: [torch.abs (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.abs.html); [torch.abs (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.abs.html). 

## 2. Dtypes

Input/output float32, same dtype and shape. Python floating scalars are wrapped scalars converted to the tensor/opmath dtype, not integer ABI values. Each tensor-producing operation rounds its result to f32.

## 3. Layout

Original contiguous row-major input/output [4096, 393216]; pointwise map preserves every logical index. Intended layout is arbitrary contiguous shape; a later flattened ABI must preserve that shape.

## 4. Preconditions

No restriction on f32 input values. Pointwise empty tensors are meaningful. Constructor scalar values are inputs to the formula where exposed, not assumptions about the random draw.

## 5. Parameters and state

No tensor parameters, buffers, or observable state updates. Inputs are read-only. Training/eval mode does not change this forward computation.

## 6. Special values

Finite zero retains its sign under division; infinity/infinity yields NaN rather than a real limiting value ±1; abs clears the sign on finite magnitudes. Empty tensors return empty tensors; ties at branch thresholds follow the stated strict/non-strict comparison. Every rule in this section remains a validation obligation. (confirm in V2)

## 7. Reduction orders

No reduction or accumulator. Proposed graph: `fdiv(x,fadd(1,abs(x)))` (f32 at every displayed fop). Pinned exp/log1p/expm1/tanh/erf replace CUDA library functions only in the independent declared graph; their numerical fidelity must be validated. No implicit FMA or reassociation. V2a uses bitwise exact dyadic/integer witnesses with representable intermediates to test the index map and graph; V2c checks exceptional categories and zero signs without a tolerance waiver. This task has no pinned transcendental, so it does not justify a transcendental V2B_TOL. Finite f32 order differences are diagnostics, not an exact PyTorch target; any additional numeric tolerance needs measured task-specific justification before freeze. V2B64_TOL = (1e-9, 0.0) (rtol, atol) diagnoses the float64 graph against CUDA PyTorch; near-zero cancellation still needs exact controls. The independent CPU executable reference replays the declared graph and is not required to match CPU PyTorch dispatch. Keep the original KernelBench V1 tolerance unchanged and separate.

## 8. Domains

Original [4096, 393216], torch.rand U[0,1); get_init_inputs=[]. Intended specification domain: all float32 encodings and all contiguous shapes, preserving constructor configuration. Executable restrictions belong in the later interface: u64 element and byte offsets without overflow, correctly sized/aligned buffers, output non-aliasing, sufficient allocation and device launch resources. They must cover the original workload; available GPU memory does not narrow the intended specification domain. One canonical GPU kernel per task is required; no multi-launch design is proposed here. Stress: ±0, subnormals, smallest/largest finite values, ±infinity, several NaN encodings, immediate neighbors of branch boundaries and empty/singleton shapes.

Construction hardware stop (2026-10-15, owner-authorized): the original framework inputs and simultaneously required outputs/temporaries need at least 19,327,352,832 bytes, exceeding the RTX 3070 capacity of 8,218,804,224 bytes. This is a necessary-memory lower bound, independent of candidate kernel optimization. Park original-workload validation as infrastructure-blocked on this worker; retain the original domain, suites and tolerances. This note does not change the harness status or turn a failed/skipped check into a pass.

## 9. KernelBench blind spots

Positive bounded data misses odd symmetry, infinities and overflow/underflow. One seeded random workload and an allclose comparison do not establish indexing for boundary shapes, special values, or general parameters. Small errors and different rounded graphs can pass; a passing original test is not semantic approval.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
