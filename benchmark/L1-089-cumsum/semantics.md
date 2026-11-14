# Semantics record: L1-089 Cumsum

Source basis: the immutable [KernelBench reference](provenance/reference.py), pinned at
`423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, and CUDA PyTorch **2.14.0+cu130**
(revision `08187d9e0fba026dc8217405802ab5381dc88d90`). Constructor corrections: **2026-10-15**.
CUDA is the framework fidelity target. Recorded harness results determine which checks pass;
this semantics record does not itself establish a claim.

## 1. Operator and defaults

`forward(x)=torch.cumsum(x,dim=1)`, with no dtype/out argument: inclusive row prefixes.
The CUDA implementation dispatches between CUB scans for a single flattened row and
the innermost-dimension scan for multiple rows. The task graph declares binary32
inclusive Linear evaluation; it does not assert PyTorch's parallel association is
identical for every shape. See the pinned `aten/src/ATen/native/cuda/ScanUtils.cuh`.

## 2. Dtypes

Inputs, carried accumulators and outputs are binary32. Integer/complex promotion
cases are outside this entry.

## 3. Layout

Original and intended x/y `[B,L]`, contiguous row-major; scan axis 1. Prefix at `[b,j]` contains x[b,0] through x[b,j], inclusive. No mixing rows and no extra leading zero in the returned tensor.

## 4. Preconditions

B,L nonnegative, exact B*L input length and fixed dim=1, traced to get_inputs/get_init_inputs and cumsum semantics. No positivity, finite-only, or “exactly summable” precondition; those would erase the numerical distinction. Empty rows/empty batches keep their shapes, subject to V2.

## 5. Parameters and state

Only constructor metadata `self.dim=1`; no parameters, buffers, updates or training/eval dependence. x is unchanged.

## 6. Special values

- The first input seeds an inclusive prefix; no +0 is added to that input.
- Negative-zero prefixes preserve the result of the stated binary32 additions.
- A NaN contaminates subsequent prefixes; NaN sign/payload is unclaimed.
- Opposite infinities produce NaN. Binary32 overflow remains in the carried state;
  emitting an output does not reset or widen it.
- Cancellation and subnormals follow the declared order without FTZ.
- Empty rows/batches preserve their shapes. All existing probes remain mandatory.

## 7. Reduction orders

Each output is the inclusive binary32 Linear fold of its row prefix, seeded by the
first input. `inclusive_fold` in the verified order library states this graph and
proves its algebraic equality to the identity-seeded fold for commutative monoids;
no associativity or identity law is asserted for floating-point addition.
The same graph is executed by the CPU reference and single-source GPU kernel.
The float64 twin substitutes binary64 operations for the numerical diagnostic.
`V2B64_TOL=(1e-9,0.0)` and the original KernelBench tolerance are unchanged.

## 8. Domains

Original x~U[0,1), `[32768,32768]`, 1,073,741,824 entries (4 GiB), same-size output; dim=1. Intended specification: all float32 rows with section-4 shapes; the candidate relation is the explicit section-7 inclusive binary32 prefix.

The executable interface bounds rows, width and total elements by `2^40`,
uses u64 offsets, and requires matching aligned buffers and non-aliasing
outputs. A thread owns a complete row and emits each prefix while traversing
that row once, retaining the first input as the accumulator seed. Coverage
requires `rows <= gridDim.x*blockDim.x`, with up to 1024 threads per block
and `2^31-1` blocks. The adapter uses 32 threads per block; empty dimensions
retain their empty output. These resource bounds include the original
workload and do not narrow the mathematical precondition.

Stress: empty dimensions; L=1,2,3,255,256,257,32768; impulses first/last, negative prefixes, large-plus-small cancellation, nonfinite transition points, ±0 and subnormals. Keep the original row length in numerical diagnostics.

## 9. KernelBench blind spots

Positive random data rarely exposes catastrophic cancellation and never tests nonfinites or zero signs. An allclose on growing prefixes can hide missed small additions and source-precision differences. Wrong exclusive/reverse scans often change the original values and are detectable, but first/last impulses diagnose them clearly. Prefix-local sentinels are required to detect row mixing, block carry errors and wrong accumulator precision.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
