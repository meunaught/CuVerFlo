# Semantics record: L1-023 Softmax

## 1. Operator and defaults

`forward(x) = torch.softmax(x, dim=1)`. No dtype argument is supplied;
the result retains the input dtype. `get_init_inputs()` is empty.
The documented real-arithmetic formula is `exp(x_i) / sum_j exp(x_j)`.
The fidelity target is CUDA PyTorch 2.14.0+cu130, source revision
`08187d9e0fba026dc8217405802ab5381dc88d90`.

The original long-row CUDA path computes a row maximum, exponentiates
`x_i - max(x)`, sums the exponentials, and divides by that sum.
Float32 inputs use float32 accumulation. Sources:
[CUDA epilogue](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/SoftMax.cu#L59-L70),
[dispatch and empty guard](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/SoftMax.cu#L970-L1079),
[CUDA accumulation types](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/AccumulateType.h#L129).

## 2. Dtypes

Input and output are float32 (`torch.rand` default dtype).

## 3. Layout

Contiguous row-major rank-2 `[rows, d]`, reduced along dimension 1.
The output has the same shape, including when a dimension is empty.

## 4. Preconditions

`len(x) = rows*d` (spec `pre`). There is no restriction on values.

## 5. Parameters and state

No parameters, buffers or mutable state. Training and evaluation compute
the same operation. The input is not modified.

## 6. Special values

The spec uses the max-shifted computation. There is no proof here of
floating-point equivalence to the unshifted real-arithmetic formula.

- Empty rows or empty features produce an empty output of the same shape.
- A nonempty row containing NaN, positive infinity, or only negative
  infinities produces NaNs, compared modulo sign and payload.
- With a finite maximum and no NaN or positive infinity, negative infinity
  contributes `+0.0`; the other entries share the mass.
- `[-0.0, +0.0]` produces `[0.5, 0.5]`. A finite singleton produces 1.
- Equal finite rows use exponentials equal to 1. Their normalization still
  depends on float32 accumulation and division; no arbitrary-length
  correctly rounded `1/d` guarantee is claimed.

The independent CUDA probes and exact outputs are attached to the generated
semantics review. Persistent V2a/V2c cases exercise these rules; current
check outcomes belong in generated evidence.

## 7. Reduction orders

The terms are the shifted exponentials (`exps`). The spec admits the order
library's valid zero-initialized reductions of these terms. One row sum
divides every exponential in that row. The kernel declares
`Blocked(256, Linear, Linear)`: consecutive tiles summed from `+0.0`,
then tile sums summed from `+0.0`.

`fexp` is the pinned `gpu_model::expf_pinned`. Its implementation and
host/device bridge are part of the trusted model. Sampled GPU tests and
the optional exhaustive encoding comparison are empirical checks;
neither their availability nor this document claims they have run.
No universal ulp accuracy bound is claimed.

G2 describes the declared order with pinned exponentials and IEEE
subtraction/division, bitwise modulo NaN. It does not prove agreement
with PyTorch, which uses its own exponential and reduction implementation.
The existing V2b tolerance remains `(rtol=1e-5, atol=1e-12)`.
NaN, infinity and signed zero are compared categorically. V2a exercises
exact cases; V2b includes the original reduction length.

The float64 twin is an unverified diagnostic with the same program text,
the harness's pinned float64 exponential and unchanged
`V2B64_TOL = (1e-9, 0.0)`. Current measurements, including failures,
are recorded only in `evidence/spec_check.json`.

## 8. Domains

- Original workload: `x ~ U[0,1)`, float32 `[4096, 393216]`,
  1,610,612,736 elements (6 GiB input storage).
- Specification: every float32 rank-2 input satisfying `pre`, including
  empty dimensions.
- Executable bounds: `rows*d <= 2^40`, `d <= 2^40`; launch coverage
  `rows <= gridDim.x * blockDim.x`. The canonical adapter launch uses one
  thread per block and `gridDim.x=max(1, rows)`, limiting concurrently resident
  rows during host-backed validation. For `rows > 2^31-1`, the adapter retains
  256 threads and `gridDim.x=max(1, ceil(rows/256)) <= 2^31-1`, preserving the
  previous launch coverage. Both launches execute the same per-row graph.
- Stress: lengths 1, 3, 255, 256, 257, 4097; special-value mixtures,
  wide-range values and a `[1024,512]` uniform case. V2 also covers empty
  shapes and the original width 393216.

Execution requires correctly sized aligned buffers, non-aliasing outputs,
launch y/z dimensions equal to 1, and sufficient storage. Managed backing
storage is a resource mechanism, not a restriction of the value domain.
The order-exact theorem supplies no error bound against PyTorch.

## 9. KernelBench blind spots

The original inputs contain only values in `[0,1)`, so they do not expose
overflow from omitting the max shift. At the original width, typical
outputs are smaller than KernelBench's absolute tolerance `1e-4`; even
zero outputs can pass that comparison. Original inputs also omit NaNs,
infinities, signed zeros and empty dimensions. V2a/V2c, the original-width
V2b case, and output mutants address these blind spots. Their results
must be assessed from generated evidence, not inferred from test presence.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 section 2).
