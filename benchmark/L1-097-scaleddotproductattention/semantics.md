# Semantics record: L1-097 Scaled dot-product attention

Source basis: the immutable [KernelBench reference](provenance/reference.py), pinned at
`423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, and CUDA PyTorch **2.14.0+cu130**
(revision `08187d9e0fba026dc8217405802ab5381dc88d90`). Constructor corrections: **2026-10-15**.
CUDA is the framework fidelity target. Recorded harness results determine which checks pass;
this semantics record does not itself establish a claim.

## 1. Operator and defaults

`forward(Q,K,V) = F.scaled_dot_product_attention(Q,K,V)`. Defaults: attn_mask=None, dropout_p=0.0, is_causal=False, scale=None (1/sqrt(E)), enable_gqa=False; no explicit backend context is requested. [torch.nn.functional.scaled_dot_product_attention, PyTorch 2.14](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html). No dropout is introduced by train mode. Mathematical stages: score dot products, scale, softmax along key positions, then a value-weighted sum. The scale helper uses SymFloat 1/sqrt(E): [aten/src/ATen/native/transformers/sdp_utils_cpp.h:68–76](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/transformers/sdp_utils_cpp.h#L68-L76). For original E=1024 the scale is exactly 1/32.

CUDA dispatch depends on dtype, shape, alignment and device capability.
The pinned source permits float32 memory-efficient attention when eligible;
math is a fallback. Flash/cuDNN attention require half or bfloat16 in this pin:
[CUDA selection rules](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp).
The unmodified forward runs under its default dispatch for empirical fidelity;
no backend is forced to make a comparison pass.

The declared graph in section 7 materializes postscaled scores and ordinary
max-shifted softmax. The float64 diagnostic explicitly composes those CUDA
operations: default double SDPA uses safe-softmax, which changes all-minus-infinity
rows to zero. This diagnostic checks the formula; the original float32 forward
remains the fidelity target (docs/07 section 2).

## 2. Dtypes

Q,K,V and returned O float32 in the original task. No mask/label/bool tensor is supplied. Scale is a backend scalar, derived rather than a module parameter. Pinned fexp defines the proposed §7 graph; it is not asserted to be PyTorch’s exponential. Float64 diagnostics must address backend selection as well as the operand dtypes.

## 3. Layout

Q `[B,H,L,E]`, K `[B,H,S,E]`, V `[B,H,S,EV]`, returned O `[B,H,L,EV]`; original S=L=512 and EV=E=1024. Contiguous row-major operands. The task-specific domain matches B,H exactly (no batch/head broadcast, no GQA). Score storage, if materialised, is `[B,H,L,S]`; softmax is over S, not heads or E. Each output row sees every key, since there is no causal or explicit mask.

## 4. Preconditions

B,H,L,S nonnegative, E,EV positive; Q/K share E, K/V share S, all operands share B,H/dtype and match their buffer lengths. These are the original rank-4 shapes and SDPA compatibility conditions. The intended extension allows L!=S and EV!=E with the math fallback when the API supports them; does not reinterpret enable_gqa or dropout. Empty-sequence clauses are fixed in §7 and require V2 confirmation; no finite-only or positive-value restriction is introduced.

## 5. Parameters and state

No parameters, buffers, or state updates. Training/eval mode does not affect this forward call. Inputs are read-only; the return is a separate tensor. `get_init_inputs()` is empty. There are no projections, learned attention parameters, cache buffers, mask state, or RNG consumption from dropout_p=0. Runtime backend flags, precision/TF32 settings, gradients enabled/disabled and hardware affect dispatch and must be recorded with subsequent evidence.

## 6. Special values

The graph uses row-max subtraction. With a nonempty key axis, NaN scores and
all-minus-infinity scores produce NaN probabilities and outputs; these categories
are checked against the CUDA target. Nonfinite values retain separately rounded
product semantics, so zero times infinity produces NaN. Empty query/batch/head
dimensions yield shaped empty outputs; S=0 yields +0 without taking an empty maximum.
NaN payload/sign is unclaimed. Existing categorical cases remain mandatory.

## 7. Reduction orders

The adopted declared G2 contract is the following **materialised postscaled f32 graph**, with one declared OrderLib parameter `o` shared by score, exponential and value reductions. For S>0:

1. `scale(E)=f32(1/sqrt(double(E)))`, rounded once from the backend double scalar; do not use `fdiv(1,fsqrt(f32(E)))` as a silently different formula. At E=1024 this is exactly 1/32, bits `0x3D000000`. It is constructor shape metadata, not a learned tensor. Generic conversion must be specified/validated in S2 using the pinned shape-scalar convention; the textual f64 twin uses double `1/sqrt(E)`, rather than widening an already-rounded f32 bit literal.
2. `S_ij=fmul(reduce(o,[fmul(Q_i,k,K_j,k)]_k),scale(E))`, products over k=0..E−1, followed by that single postscale.
3. Select row max m in increasing j, first NaN wins, otherwise strict ieee_lt replacement so finite ties keep the first score. `e_j=fexp(fsub(S_ij,m))`, `z=reduce(o,e)`, `P_ij=fdiv(e_j,z)`.
4. `O_i,v=reduce(o,[fmul(P_ij,V_j,v)]_j)` over j=0..S−1.

All products/additions/divisions are separate RN f32 operations, +0 initial partials, no FMA or FTZ. fexp is the pinned software binding of docs/03 §3.4, rather than the CUDA exponential. Empty-output shapes and S=0 use the explicit §6 clauses, avoiding a maximum on an empty row. For S>0 the graph deliberately has no safe-zero exceptional-row branch: NaN/+inf/all−inf rules are §6. Orders are valid for their respective term counts; the original E=1024,S=512 permits initial Linear for all three. Longer generic axes use `Blocked(256,Linear,Linear)` while partials are short, or Blocked with valid TwoLevel flat inner/outer orders when needed to avoid long Linear partials. The graph admits those explicit declared-order choices; it does not assert algebraic equivalence to online attention, prescaled matmul or PyTorch’s approximate exponential.

Prospective `V2B_TOL=(1e-4,1e-5)` (rtol,atol): a finite-diagnostic ceiling for pinned-exp differences, separately rounded products, online rescaling and division versus reciprocal normalisation; the absolute term covers near-zero value sums with signed V. It is not a proved PyTorch tolerance and does not alter KernelBench V1 rtol=atol=1e-4. Retain original E=1024,S=L=512 with smaller B,H only for diagnostics; complete original V1 remains mandatory. Initial twin policy `V2B64_TOL=(1e-9,1e-12)` allows an absolute component near zero and uses double scale and pinned double exp. S2 must measure deviations and margin through the harness before freeze; finite failures exceeding these ceilings require investigation without tolerance inflation.

V2a: exact dyadic score terms, E a power of four, equal finite scores and exact uniform probabilities/value sums. V2c: first-tie maxima, nonfinite score/V rows, S=0 and other empty axes, and generic scale conversion/prescale-postscale diagnostics. V2b/stress retain large finite scores beyond 88, signed/cancelling V, original widths, and exceptional rows. A no-max-shift control must be rejected on those large finite cases, even though it can pass original U[0,1) allclose.

## 8. Domains

Original Q,K,V~U[0,1), each `[32,32,512,1024]` (2 GiB each, 6 GiB combined); output `[32,32,512,1024]` (2 GiB). A materialised score/probability array `[32,32,512,512]` has 268,435,456 floats (1 GiB per such buffer), so memory accounting must include all intermediates. Intended specification: all rank-4 float32 operands satisfying section 4, under the explicit §6–7 graph, with A97-fidelity still an unmet validation obligation.

The executable interface checks u64 element offsets, matching buffer lengths,
and the launch coverage for one thread per query row, with 32 threads per block.
The kernel reuses up to 512 exponential weights in a thread-local array across
the row's output columns. Larger key axes use direct recomputation of the same
graph; no shape is excluded by the cache capacity. All sums retain Linear order,
and the maximum, division, separate products and pinned exponential are unchanged.
Aligned allocations and non-aliasing outputs remain launch obligations. These
executable bounds include the original workload and do not narrow the mathematical
precondition.

Stress: tiny distinct head/sample sentinels; L!=S, EV!=E; E=1,4,16 and original E=1024; S around 255/256/257 and original 512; finite large-offset scores, nonfinites, zero signs, equal-score averages and empty-sequence dispatch. The original workload is required for V1 and cannot be inferred from small probes.

## 9. KernelBench blind spots

Positive finite Q/K do not test score cancellation, NaNs, infinities, safe-softmax or empty sequences. Max-shift omission is a blind spot: original E=1024 and Q,K in [0,1) bound postscaled real scores by 32, so even unshifted exponentials and 512-term denominators stay far below float32 overflow. A no-max-shift candidate can pass original allclose. Retain a no-max-shift output mutant/control and finite V2 cases with scores near/above 88 (e.g. equal scores around 100, then unequal large scores), where the unshifted denominator overflows while the adopted graph remains finite. Uniformly distributed rows can hide wrong head/batch sharing or approximate probabilities under an aggregate allclose. Original equal L=S and E=EV mask some shape errors. Planned head/axis sentinels, equal-score exact averages, wrong scale, causal-mask, dropped-key and nontrivial-V controls test those obligations. Original forward has no nonzero dropout or masks; evidence must not imply those features were exercised.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 §2).
