# Semantics: task meaning, numerics, concurrency, domains

## 1. What a task means

**The reference.** The meaning of a task is the pinned CUDA PyTorch operator its `forward` computes, with the module's constructor arguments and parameters. CUDA is the sole framework fidelity target. The CPU executable reference implements the declared arithmetic graph for proof replay and GPU comparison; it is not required to reproduce PyTorch CPU dispatch. All framework comparisons, including float64 diagnostics, and all device tests run on the GPU worker.

**Where hidden preconditions come from.** Preconditions that live only in `get_inputs` become explicit spec preconditions:

| Tasks | Precondition |
|---|---|
| #13 | A and B symmetric |
| #14 / #15 | A and B triangular |
| #95 | Labels in [0, C) |
| #98 | Predictions > 0 |
| #37–39 | Non-zero norm |
| #100 | Labels ∈ {−1, +1} |

**The semantics record.** `semantics.md` records every PyTorch default the task relies on. For each decision it gives the PyTorch source or documentation reference, and **V2 checks it**:

| Area | Defaults recorded |
|---|---|
| Normalisation | Training vs eval mode; biased variance; `eps`; `momentum` |
| Pooling | `count_include_pad`; `ceil_mode`; −inf padding |
| Convolution | `dilation`; `groups`; `output_padding` |
| Losses | Reduction modes (`mean`, `batchmean`); the triplet-loss `eps` |
| GELU | The `approximate` flag |
| Arg-reductions | argmax/argmin tie and NaN rules |

**Parameters and state.**
- Weights are *inputs*: the harness snapshots the initialised tensors as hashed data.
- Running statistics (#33) are *outputs*: both the new state and the result are specified.
- Whether the harness compares the state is recorded separately. KernelBench's harness does not compare it.

## 2. Three domains per entry

The executable domain must include the original workload, or the entry cannot claim the original task (R3).

| Domain | Content | Used for |
|---|---|---|
| **Original workload** | KernelBench's shapes, dtype, `get_inputs` distribution (U[0,1)), `get_init_inputs` | G0 / V1 |
| **Proved (mathematical) domain** | All shapes and values satisfying the spec preconditions | G1 / G2 statements |
| **Executable domain** | ⊆ proved domain: index width (u64), allocation sizes, grid/block limits, shared-memory bytes | Kernel preconditions + glue checks |
| **Stress domain** | Negatives, NaN, ±inf, ±0, subnormals, ties, boundary shapes (1, 2^k ± 1, non-divisible), non-default parameters | V2 diagnostics; bitwise GPU tests |

Stress results are reported as *extension evidence*. They never redefine the task, and failing them never counts as failing the original task. It does count as a spec or kernel defect against the proved domain.

## 3. Numerics

### 3.1 Float operations (the binding table; each row is a TCB item)

| Spec symbol | Exec wrapper guarantee | Bound to | Justification |
|---|---|---|---|
| `fadd`, `fsub`, `fmul`, `fdiv` (Verus's spec `+ - * /`) | `feq(o, fop(a, b))` for a plain Rust `a + b` etc., by the receipt axioms in `gpu_model/src/kfloat.rs` (`ieee::ops`, in force in every crate importing `gpu_model`) | PTX `add.rn.f32`, `sub.rn.f32`, `mul.rn.f32`, `div.rn.f32` (no `.ftz`) | Rust forbids FP contraction. The device build emits `add.rn.f32` without `.ftz`; checked on every build by a PTX scan (§3.6). `f_add` and the others are verified wrappers over the plain operators, used by frozen references |
| `fneg` (uninterpreted) | `feq(r, fneg(a))` | PTX `neg.f32`; a binding because Verus does not support `-x` on f32 at the pin | Sign-bit flip |
| `ffma(a,b,c)` | `feq(r,ffma(a,b,c))` | Explicit `fma.rn.f32`, without FTZ or saturation; host `mul_add` | One rounding after the exact product and sum; independent libm/host/device regression in `tests/gpu/test_numeric_bindings.py` |
| `fround_tf32(a)` | `feq(r,fround_tf32(a))` | Pinned sign-preserving integer-bit rounding to 10 stored fraction bits, nearest with ties away from zero | Same pure Rust source on host and device; infinity and NaN are returned unchanged. No tensor-core instruction or accuracy theorem is assumed; host/device and format-boundary regression tests bind this operation. |
| `fflush(a)` | `feq(r,fflush(a))` | Pure Rust exponent/sign bit classification, returning signed zero for f32 subnormals and the input otherwise | Host/device format regression on every subnormal encoding and both signs, normal values, infinity and NaN; its NaN preservation fact is trusted. `fftz_add` and `fftz_mul` are defined and verified compositions of this binding with ordinary rounded operations. |
| `attention_scale(n)` | exact scalar | `f32(1 / sqrt(f64(n)))`; binary64 `sqrt.rn` and `div.rn` before narrowing | Same host/device regression covers nonsquare widths and large integer conversions |
| `fsqrt` | `feq(r, fsqrt(a))` | `sqrt.rn.f32` (inline PTX) on the device, `f32::sqrt` (SSE `sqrtss`) on the host; both correctly rounded | IEEE-754 requires a correctly rounded square root, so the targets agree except in NaN payload; checked by `tests/gpu/test_pinned.py` |
| `fexp`, `flog`, `flog1p`, `fexpm1`, `ftanh`, `ferf` | `feq(r, f(a))` | **One pinned software implementation** (`gpu_model/src/pinned.rs`: a Cephes-style `exp` and ports of FreeBSD msun's float `log`, `log1p`, `expm1`, `tanh`, `erf`), compiled for both host and device | Makes GPU-vs-host tests bitwise. Accuracy is the implementation's documented property: **tested, not proved**. No Level-1 task needs `pow`: ATen evaluates `pow(x, 3.0)` as `x*x*x` |
| `ieee_lt`, `ieee_le`, `ieee_eq`, `is_nan`, max/min select (bit-defined, *not* uninterpreted) | exact, for a plain Rust `<`, `<=`, `>`, `>=`, `==` (receipt axioms in `kfloat::ieee`) | `setp.*.f32`, selection | Defined from IEEE bit patterns in `gpu_model/`. `f_lt`, `f_le` and `f_is_nan` are verified wrappers |
| constants (`+0.0` etc.) | exact bits | literals | One-line bindings (works around a Verus bit-blasting panic) |

**Equality modulo NaN.** `feq(a, b) := a == b ∨ (is_nan(a) ∧ is_nan(b))`. There is one trusted axiom per arithmetic op: "any NaN operand ⇒ NaN result". It is true of IEEE-754, and it is what makes `feq` a congruence (`lemma_fadd_feq`, verified in `gpu_model/`).

**Beyond the bindings.** `kfloat::facts` holds lemmas proved `by(bit_vector)` from Z3's IEEE theory, with nothing trusted (`lemma_mul_comm`, `lemma_add_comm`, ...). `kfloat::approx` holds the standard rounding model over `real` (`|fl(a op b) - a op b| <= u|a op b|`, plus `eta` for an underflowing product), seven trusted axioms in the opt-in broadcast group `rounding`, with proved lemmas on real sums and dots.

**Why `feq` and not `==`.** Rust leaves NaN sign and payload nondeterministic, and nvptx64 allows any payload (Rust `f32` documentation). A deterministic `==` would be unsound for NaN-producing operations. Pure data movement (loads, stores, selects) *does* preserve bits, which is why G2E can be bitwise.

**Signed zero and subnormals.** These are exact under the no-FTZ binding. The GPU tests inject ±0 and subnormals. Every build rejects `.ftz`, unsupported fused operations, `.approx` and `ex2.approx`. Only the explicit `f_fma` binding permits plain `fma.rn.f32`.

### 3.2 Reductions: the order library (G2)

A task spec fixes the *terms* of every output (for example `x[b, k, j]` for k < d1). The order they are combined in is a **parameter of the postcondition**, which every kernel instantiates with the order it declares:

```
post(x, y, o)  :=  ∀ i.  in_order(y[i], terms(i), o)
in_order(v, s, o)  :=  valid(o, |s|) ∧ v ≈feq reduce_f32(o, s)
```

The entry's G2 claim is `post(x, y, o_k)` for the declared order `o_k` of kernel k. It implies the order-free relation of docs/02 §4 (`in_some_order(v, s) := ∃ o ∈ OrderLib. valid(o, |s|) ∧ v ≈feq reduce(o, s)`, lemma `lemma_in_order_some`), and it also names the order that was used.

**Arithmetic graph.** G2 covers the complete stated arithmetic graph, including
pointwise products, divisions and conversions. The order-library rule applies
to its reduction nodes. A direct single product has no additive-identity step;
L1-002's K=1, M,N>=2 shape rule states that case explicitly.

**Declared precision.** Existing f32 reductions retain their f32 terms and operations.
Cumsum uses `inclusive_fold`: binary32 additions seeded by the first prefix term,
without an extra +0 operation. `lemma_inclusive_order_free` proves this named
evaluation equals the identity-seeded fold in every commutative monoid. No such
identity or associativity law is assumed for floating point. The graph states
the arithmetic that is proved; PyTorch CUDA fidelity remains empirical.

**Fixed statistics graphs.** InstanceNorm and GroupNorm use the explicit Welford
lane and merge graphs in the verified `lib/kbv_moments` library. The library
reuses the generic halving tree over moment states; it assumes no floating-point
monoid laws. Its CPU and device executors are proved against that same graph.
The verified `kbv_moments_gpu` library supplies its read-only GPU input adapter.
These postconditions omit `Order`, because an arbitrary additive order would
not describe the statistics recurrence. CUDA fidelity is measured by V2.

**Why the order is a parameter (decision D3).** With `TwoLevel`, `Blocked` and `Chunked` the library has infinitely many members, so a postcondition quantified over "some order" is no longer decidable by an executable check: `post_check` could not be proved equal to `post`. The declared order makes each executable postcondition a decision procedure again (`check_in_order` tries exactly one order), and it keeps the rest of the design:

- **The spec stays implementation-independent.** It admits every library order; nothing about a particular kernel is frozen with it.
- **One kernel declares its order.** Supported order changes must preserve the frozen task relation and reviewed interface. Interface/oracle changes require the frozen-change process; no second kernel or tier is added.
- **The claim is stronger.** The order is uniform across the launch and named in the evidence, whereas "some order per output" allowed a different order for every output.
- **Output mutants are measured at the declared order.** V3 rejects an output that equals the terms in another library order. For G2 this is the right strength: the kernel is proved to realise its declared order exactly.

Terms whose count varies per output (e.g. transposed convolution) need an order valid for every count (`Linear`, `TwoLevel`, and the segmented orders built from them); `valid_for_all` checks this.

`OrderLib` is the ghost datatype `Order` in `lib/kbv_orders` (verified, not trusted), shared and versioned. `valid(o, n)` says which term counts an order accepts. `reduce(o, s)` is its value over any `AddOp` type; for f32 the operation is `fadd`, Verus's spec addition operator from §3.1. The segmented orders are built from the three *flat* orders (`Flat`: `Linear`, `Tree`, `TwoLevel`). Harness order codes (`kbv.adapters.order_code`, e.g. `"Blocked(16, Linear, Linear)"`) decode to the executable `OrderX` with the verified `order_from_code`.

| Order | Structure | Valid for | Used by |
|---|---|---|---|
| `Linear` | `((0 + t0) + t1) + …` (`fold_z`) | every n | One thread per output |
| `Tree { k }` | `0 + ` a halving (strided) tree over 2^k terms: level `t[i] = s[i] + s[i+h]` | n = 2^k | Block reduce of exactly 2^k terms |
| `TwoLevel { k }` = `TwoLevel(P)`, P = 2^k | Partial t < P sums terms t, t+P, t+2P, … linearly from `+0.0` (`partials`); the strided tree combines the P partials, with no extra `0 +` | every n (partials of missing terms are `+0.0`) | Block reduce over long rows: P threads, one partial each |
| `Blocked { t, inner, outer }` | Consecutive tiles of t terms (the last one shorter), each reduced by the flat order `inner`; the ⌈n/t⌉ tile sums reduced by the flat order `outer` | t ≥ 1, `inner` valid for every tile, `outer` for ⌈n/t⌉ | Tiled GEMM with per-tile partial sums, split-K |
| `Chunked { c, inner, outer }` | Exactly c consecutive chunks of ⌈n/c⌉ terms (trailing chunks shorter or empty), each reduced by `inner`; the c chunk sums reduced by `outer` | c ≥ 1, `inner` valid for every chunk, `outer` for c | Two launches: a fixed grid of c partial sums, then a final reduce (losses, global norms) |

A GEMM tile loop that keeps **one** running accumulator across tiles computes `Linear`, not `Blocked`; `Blocked` is the order of kernels that sum each tile from `+0.0` and then add the tile sums.

A new member is added to the library, with its case of Theorem 2, never inside a task (06 §4).

**Theorem 2 (library, proved once, generic).** `theorem_order_free`: for every valid `o` and every type with a commutative-monoid instance (`CMonoid`), `reduce(o, s) = fold_z(s)`, the order-free sum. The cases are proved from these lemmas:

- `lemma_tree`: the tree case.
- `lemma_partials`: the strided partials sum to the whole, by induction on the terms (`lemma_cnt`, `lemma_fold_update`).
- `lemma_segs` and `lemma_ceil_div`: segment sums concatenate.
- `theorem_flat_order_free`: the flat orders inside a segmented order.

f32 has no `CMonoid` instance: no false associativity axiom exists anywhere. Dot products and convolutions reduce over their products `a·b` as the terms.

**Executable building blocks.** References (`ref_exec.rs`) and kernels use these instead of re-proving them. All are allocation-free, so they can also run on the device:

- `reduce_order(o, s)` is proved `feq` to `reduce(o, s)`. Its parts are:
  - over a range `s[lo..hi)`: `sum_linear_range`, `sum_tree_range`, `sum_strided_range` (one `TwoLevel` partial), `twolevel_tree`, `reduce_flat_range`;
  - over segment sums computed on demand: `seg_get`, `seg_linear`, `seg_strided`, `seg_tree`, `seg_twolevel_tree`, `reduce_segs`.
- `check_in_order(v, s, o)` decides `in_order`, using `valid_exec` for `valid`.
- `seq_feq`, `lemma_reduce_feq`, `lemma_in_order_feq` and `lemma_in_some_order_feq` let references reduce computed terms (e.g. products from `f_mul`), which equal the spec's terms only modulo NaN payload.
- `lemma_fold_feq_step` (and `lemma_fold_feq_step_term` for a computed term) is the loop invariant of a linear accumulator.
- `lemma_tree_split` and `lemma_tree_feq` cover the even/odd decomposition of a tree and its congruence under `feq`.
- `sub`, `cnt` and `lemma_cnt_bound` describe a thread's strided subsequence, e.g. a `TwoLevel` partial.

**Special values.** G2 holds for all f32 inputs, because it is exact with respect to the operations. Overflow to inf, cancellation and NaN all depend on the order, and the statement is honest about which order was used.

**Initial accumulator.** Every order starts from `+0.0`. PyTorch's reductions do (V2c: `sum([-0.0, -0.0])` is `+0.0`, whereas a first-term start gives `-0.0`). `TwoLevel` starts every partial from `+0.0`, and its tree adds no further `0 +`. A first-term variant is added only if a task's V2 shows PyTorch needs it.

### 3.3 Comparison and selection families (G2E)

ReLU, LeakyReLU (the selection part), HardTanh, HardSigmoid (the clamp part), max/min reductions, max-pooling and argmax/argmin are specified with the bit-defined `ieee_lt`/`is_nan` functions.

**NaN behaviour.** Per-task NaN rules come from PyTorch and are checked by V2, including:
- does `max` propagate NaN?
- does argmax treat NaN as the maximum?
- what does ReLU(−0.0) return?

Entry L1-019 (ReLU) is the reference example of a G2E proof under the NaN-propagating rule.

### 3.4 Transcendental and composite formulas

These tasks are elementwise, softmax, log-softmax, norms, losses and GELU. Their spec is the PyTorch formula written over the `fops` (for example SiLU = `fmul(x, fdiv(1, fadd(1, fexp(fneg(x)))))`). G2 then means *"bitwise (modulo NaN) the formula evaluated in the stated association."*

**Pinned transcendentals.** `fexp`, `flog`, `flog1p`, `fexpm1`, `ftanh` and `ferf` are uninterpreted. Their trusted bindings (`f_exp`, `f_log`, ...) are bound to one implementation each in `gpu_model/src/pinned.rs`, the same code on host and device.
- They use only round-to-nearest `+`, `-`, `*`, `/` (emitted as `.rn`, so never contracted to FMA; LLVM lowers `1.0 / x` to the equally correctly rounded `rcp.rn`), comparisons, integral conversions and bit operations.
- A NaN input is returned unchanged, and a NaN from a non-NaN input is the constant `0x7FC00000`, so no NaN payload depends on the target.
- The GPU self-tests compare finite results against a float64 reference, with test thresholds of 1 ulp (`log`, `log1p`, `expm1`, `erf`), 2.5 ulp (`tanh`) and 0.5 ulp (`sqrt`). These are test criteria, not proved accuracy bounds. Record actual results and hardware for each run; unresolved discrepancies require investigation.

The only trusted facts are:

- a NaN input gives a NaN;
- host and device compute the same function. The GPU self-tests `tests/gpu/test_exp.py` and `tests/gpu/test_pinned.py` compare them bitwise (`sqrt`: modulo NaN payload) on a strided sample in every `kbv check --require-gpu`, and on all 2^32 inputs with `KBV_EXHAUSTIVE=1`.

Transcendental accuracy is not claimed (§3.5).

**Stabilised formulas.** Where PyTorch's documented formula overflows but its implementation is stabilised (softmax, log-softmax, logsumexp: max-shifted), the spec states the stabilised formula PyTorch evaluates, because the task's meaning is the runtime behaviour and V2 checks it.

- **Exponentials differ from PyTorch's.** V2 compares these tasks at a frozen per-task tolerance (V2b, docs/07 §2) plus exact probes where every order and every exponential agree.
- **Not proved:** algebraic equality with the documented formula in an abstract "ordered field with exp/log laws" (**G2-algebraic**). The semantics record states that it is not proved.

### Explicit convolution task relations

A convolution entry may define `task_post` separately from its selected kernel
`post`. The permitted whole-output relations are documented in that entry's
semantics: one uniform operand precision, reduction/fusion graph and accumulator
initialization, with the same indexing and bias placement. A Linear FTZ-add
alternative retains gradual products and explicitly flushes add operands and
results, including its final bias/positive-zero add. This is an exact declared
graph, not an interval or a tolerance waiver. `post` implies
`task_post` by a checked proof. The kernel, GPU comparison and mutation checks
continue to target its selected exact graph. The executable task predicate is
proved equal to `task_post`; V2 requires a whole-output graph match and a task
predicate witness. Per-element mixtures and arbitrary rounding intervals are
excluded. This changes the admitted task relation and must be disclosed in the
claim; it supplies neither PyTorch bit equality nor a proved tolerance.

### 3.5 What numerics are *not* claimed

- Tolerance relative to PyTorch. G0 is empirical, and proving it would also need an error bound for PyTorch's own result.
- Transcendental accuracy.
- G3, unless R15 is delivered. G3 means: an error bound derived under trusted per-operation rounding axioms `fl(a∘b) = (a∘b)(1+δ)`, |δ| ≤ 2^-24, no overflow or underflow, proved with Verus's `real` type (feasible for sums and dots; the related-work probe p4b verified a sum).

### 3.6 Per-build numeric checks (harness)

- **PTX scan.** Explicit `f_fma` uses plain `fma.rn.f32`; compiler contraction of separately written operations remains forbidden. Basic `add`, `sub`, `mul`, `div`, `sqrt` and `rcp` instructions on f32/f64 must use plain `.rn`, with no other modifier. Alternate or omitted rounding and saturation fail. Any of the following also fails the build: `.ftz`, floating-point `mad`, any `fma` other than plain `fma.rn.f32`, `.approx`, `rcp.approx` (and every `rcp` except the correctly rounded `rcp.rn`, LLVM's lowering of `1.0 / x`), `div.approx`, `div.full`, `sqrt.approx`, `rsqrt`, `ex2`, `lg2`, `sin`, `cos`, or an unresolved external function. Integer index arithmetic and exact float negation do not require a rounding modifier. Comments and string literals are excluded from instruction scanning; source line numbers are preserved. This is a policy scan of compiler output, not a general PTX validator or a compiler proof.
- **Transcendental self-test** (`tests/gpu/test_exp.py`, `tests/gpu/test_pinned.py`, part of every `kbv check --require-gpu`). Each pinned function runs on host and device on the special values and on every 251st bit pattern of all 2^32 (about 17 million inputs), or on all 2^32 with `KBV_EXHAUSTIVE=1`. The results must match bitwise (`sqrt`: modulo NaN payload), and the documented accuracy must hold.

## 4. Executable domain and launch plans

Every kernel's preconditions state:

- **Index width:** all element and byte offsets are computed in u64, with a proved bound. #4, #45 and #46 exceed 2^31 elements.
- **Allocation:** each buffer length is `numel`. `numel · 4` must fit the device allocation; the host check is performed and recorded, not proved.
- **Launch:** `gridDim.x ≤ 2^31 − 1`, `gridDim.y/z ≤ 65535`, `blockDim ≤ 1024`, dynamic shared memory ≤ the device limit. Kernels whose natural grid would exceed a limit use a *grid-stride* loop or *chunked* launches. The chunking is part of the verified host plan.
- **Glue checks at runtime:** block-uniform checks (`blockDim`, `gridDim`, parameters) run before any barrier. A failing check returns *uniformly*.

## 5. Concurrency properties

| ID | Property | How it is established |
|---|---|---|
| C1 | Memory safety: in-bounds global and shared accesses; no access without a token for the right allocation | Verus (model v2) |
| C2 | Data-race freedom: within a barrier interval, no two distinct threads access the same cell with at least one write; kernel boundaries order launches | Verus: plan validity is a precondition of `start` and `sync_threads`; output ownership is grid-disjoint |
| C3 | Initialisation: no read of shared memory not written in an earlier phase | Verus (`written_before` + `defined`) |
| C4a | Barrier count: every thread of a block executes the same number of barriers | Verus (`Phase` is linear; the postcondition fixes the final phase) |
| C4b | Barrier sites: barriers only at block-uniform program points; no early exit under thread-varying control | **Trusted lint L4**, which also covers the phase skeleton's driver `run_block` (04-trusted-model §4.6) |
| C4c | Plan uniformity: the plan does not depend on the thread | **Trusted lint L3** |
| C5 | Termination: each thread's code terminates; with C4a/b this gives no barrier deadlock | Verus (`decreases`) + C4 |
| C6 | Launch validity: geometry and resource limits, index-overflow freedom | Verus (host plan + kernel preconditions) + glue runtime checks |
| — | Determinism | Follows from C2 and no atomics |
| — | Corroboration on the executed binary | `compute-sanitizer` memcheck, racecheck, synccheck and initcheck (tested, not proved) |

The flushed-add rule matches the numerical rule specified for global
`atom.add.f32` in the [CUDA 13.0 PTX ISA](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom):
round to nearest-even, with subnormal add inputs and results replaced by signed
zero. This identifies a documented CUDA arithmetic rule, not cuDNN's selected
algorithm. The actual cuDNN path has not been established; the retained CUDA
counterexamples and both backend states remain the fidelity evidence.
