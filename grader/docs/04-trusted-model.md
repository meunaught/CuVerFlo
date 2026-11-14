# The trusted GPU model (`gpu_model`) and the trusted computing base

**Source.** `gpu_model/src/lib.rs`. This document defines the model API and trust obligations; [implementation status](eval/readiness.md) lists outstanding validation and review gates. The release version must pass the external review in §8 before `TCB.toml` is frozen at 1.0.

## 1. Design principle

**What is verified.** Verus checks the kernel body **for one arbitrary thread**. That thread holds linear capabilities issued according to a **plan**:
- a per-block barrier plan;
- a grid-wide output-ownership plan.

The plan's global properties (race freedom, frame, initialisation, bounds, output disjointness) are **preconditions** of the rules that issue capabilities, so every kernel must prove them. The plan is fixed per launch and must not depend on the thread (lint L3). Barriers must sit at block-uniform points (lint L4).

**The soundness argument.** It follows the barrier-interval reasoning of GPUVerify and the permission hand-off of VerCors (§3). The executable parts of the model are the only device-level trusted code: memory accessors, `sync_threads` and float operations.

## 2. API (core)

Sanitizer replay uses the hash-bound PTX from the parent GPU validation run.
The child rejects a changed module or a path outside `build/`; its hash must
also match the module loaded by the CUDA runner.

`kbv toolchain sanitizer` installs the complete NVIDIA Compute Sanitizer archive
under `.tools/`, checking the versioned asset's SHA-256 from `kbv.toml` before
extracting it. This retains the injection libraries required by the executable.
Construction checks prefer that installation over `PATH`; an explicit
`KBV_COMPUTE_SANITIZER` still takes precedence. Unsupported platforms can use a
complete CUDA Toolkit installation. The existing banner, completion and zero
error-summary requirements apply to every selected executable. Set
`KBV_COMPUTE_SANITIZER` explicitly when running native evaluation workers.

`u64_to_f32(n)` denotes Rust's unsigned integer-to-binary32 conversion.
The trusted executable binding `f_from_u64(n)` performs that conversion and
returns exactly the specified value. Shape-derived divisors use this binding
so their executable casts are linked to the specification. It adds no
arithmetic or accuracy axiom; its implementation is part of the compiler and
hardware binding trusted alongside the floating-point operations.

Integer output uses `GlobalOutI64`, `OutTokI64` and `start_i64`. They retain the
same allocation, index, bounds and write-once requirements as float output;
`body_post_i64` and `launch_post_i64` state exact int64 equality.

`ffma(a,b,c)` denotes one correctly rounded binary32 fused multiply-add.
`f_fma` binds it to host `mul_add` and explicit `fma.rn.f32`; it is distinct
from separately rounded multiplication followed by addition. Its NaN rule is
trusted and its `feq` congruence is verified. The PTX scanner permits this one
modeled fused instruction while rejecting other types, rounding modes, FTZ and
saturation. Independent libm, host and GPU tests cover cancellation, overflow,
signed zero, subnormals and nonfinites.

`attention_scale(n)` binds
`f32(1 / sqrt(f64(n)))`, with nearest-even binary64 square root and division
before the final conversion. Model regressions exercise the contracts;
`tests/gpu/test_numeric_bindings.py` compares host/device fused arithmetic, zero signs,
nonfinites, scale rounding and int64 stores above 2^53.

| Item | Kind | Contract (summary) |
|---|---|---|
| `BlockPlan { nthreads, ncells, nphases, w, r, v }` | ghost data | `w(p,t,c)` / `r(p,t,c)`: thread t writes / reads shared cell c in phase p. `v(p,c)`: the cell's value at the start of phase p |
| `GridPlan { nblocks, nthreads, nout, own }` | ghost data | `own(b,t,o)`: thread t of block b writes output cell o |
| `block_plan_valid` | spec | Bounds, race freedom (w/w and w/r between distinct threads, per phase), frame (unwritten cells keep their value), reads-defined (every read cell was written in an earlier phase) |
| `grid_plan_valid` | spec | Output cells in range; no two (block, thread) pairs own the same cell |
| `Launch` | tracked, **no constructor** | `bid`, `tid`, `sid` (shared allocation), `oid` (output allocation), `bplan`, `gplan`. Created only by the entry glue: one per thread, passed into the kernel body |
| `start(l: Launch)` | trusted proof rule | Requires both plans valid. Consumes `l`. Returns `Phase(p=0)`, the phase-0 cell tokens and the output tokens |
| `Phase` | tracked, linear | `p`, `tid`, `sid`, `plan` |
| `Tok` | tracked | `sid`, `idx`, `phase`, `writable`, `defined`, `val` |
| `OutTok` | tracked | `oid`, `idx`, `written`, `val` (write-once) |
| `Shared::read / write` | exec, trusted device body | Require: bounds; token allocation = this allocation; token phase = current phase; `defined` (read) or `writable` (write). Write sets `val` and `defined` |
| `GlobalIn::read` | exec, trusted device body | Requires `i < len`. Returns `view[i]`. Read-only input; no aliasing (host obligation) |
| `GlobalOut::write` | exec, trusted device body | Requires the matching `OutTok`, unwritten. Records `val` |
| `sync_threads(ph, toks)` | exec, trusted device body (`bar.sync 0`) | Requires a valid plan, `p+1 < nphases`, and each planned write of this thread `defined` with `val ≈feq v(p+1,c)`. Consumes `ph` and all tokens. Returns `Phase(p+1)` and the next phase's tokens (`defined ⇔ written_before`, `val ≈ v`) |
| `fadd`, `fsub`, `fmul`, `fdiv`, `fneg`, `fsqrt`, `fexp`, `flog`, `flog1p`, `fexpm1`, `ftanh`, `ferf` + `axiom_nan_propagates` + `lemma_feq_congruence` | spec + trusted axiom + verified lemma | 03-semantics §3.1, §3.4 |
| `kfloat::ieee::ops`: `add_leaf` … `div_leaf`, `lt_leaf`, `le_leaf`, `gt_leaf`, `ge_leaf`, `eq_leaf` | broadcast axioms on Rust's plain f32 operators, in force in every crate importing `gpu_model` | 03-semantics §3.1 |
| `kfloat::approx::rounding`: `add_round`, `sub_round`, `mul_round`, `lt_real` … `ge_real` | broadcast axioms, opt-in | 03-semantics §3.1 |
| `f_neg`, `f_feq`, `f_bits`, `f_from_bits`, `f_pos_zero`, `f_sqrt` (`sqrt.rn.f32`), `f_exp`, `f_log`, `f_log1p`, `f_expm1`, `f_tanh`, `f_erf` (bound to `pinned.rs`) | exec, trusted bindings | 03-semantics §3.1, §3.4 |
| `grid_plan_covers` (via `has_owner`) | spec | Every output cell `o < nout` has an owner; required by `start` |
| `no_shared(n)` + `lemma_no_shared_valid` | spec + verified lemma | The one-phase, no-cell plan of kernels without shared memory |
| `body_post(g, b, t, m, f)` / `body_post_bits(g, b, t, m, fb)` | spec | Per-thread output contract: every owned cell written with `≈feq f(o)` / with bits `fb(o)` |
| `launch_post(y, n, f)` / `launch_post_bits(y, n, fb)` | spec | Launch-level postcondition granted by the grid-composition rule (§4.1) |

**Kernel-body template** (checked by lint L2/L3). The body receives `Tracked<Launch>` with these requires-clauses:
- `l.tid() == tid`, `l.bid() == bid`, `l.sid() == s.id()`, `l.oid() == out.id()`;
- `l.bplan() == PLAN(uniform args, bid)`;
- `l.gplan() == GRID(uniform args)`.

It must ensure:
- `ph_final.p() + 1 == nphases`;
- per owned output cell, `written ∧ val ≈feq F(o)`.

## 3. Soundness argument (to appear in the paper appendix; mechanisation is future work)

**Setting.** One launch of N threads per block and G blocks, under the PTX memory model restricted to the following, with the entry glue's runtime checks passing:
- non-atomic `ld`/`st` to global and shared memory;
- `bar.sync 0` (CTA-scope barrier with the memory ordering PTX specifies for it);
- no warp-level operations.

**Hypotheses.**
- (H1) The body is verified for every `tid < N` and `bid < G`, under the template precondition.
- (H2) Lints L1–L4 pass.
- (H3) The host passes non-aliasing input and output buffers of the stated lengths.
- (H4) The float-binding table (03-semantics §3.1) holds on the device.

**Claim.**
- (a) Every execution is free of data races on shared and output memory, and free of barrier divergence.
- (b) Every thread terminates, and every block completes its barriers.
- (c) At kernel completion, each output cell o owned by (b, t) holds a value v with `v ≈feq F(o)`.

**Sketch.**
1. **Phase structure.** L4 plus the linear `Phase` capability mean every thread executes the same sequence of barrier instructions. Phase p of every thread is well defined.
2. **Interval independence.** In phase p, a thread accesses a shared cell only while holding its phase-p token. Tokens come only from `start` or `sync_threads`, according to the plan. `block_plan_valid` gives w/w and w/r disjointness between distinct threads. So accesses within a phase commute, and the phase is equivalent to the sequential composition of the threads' phase-p segments (the GPUVerify barrier-interval argument; DRF-SC for this fragment).
3. **Value invariant, by induction on p.** At the start of phase p, every cell c with `written_before(p,c)` holds `v(p,c)` (modulo NaN).
   - Base case: there are no such cells at p = 0.
   - Step: at the barrier ending phase p, a cell written in p has a unique writer (race freedom). That writer's `sync_threads` precondition forces its last write to be `≈ v(p+1,c)`. A cell not written keeps its value, and `frame` gives `v(p+1,c) = v(p,c)`.
   - Reads in phase p+1 therefore observe the planned values, which the token contracts state.
4. **Outputs.** `grid_plan_valid` makes output cells single-writer across the grid. The final `OutTok` states the written value. Blocks share no other mutable state, so blocks compose in any order.
5. **Termination.** Every loop carries `decreases`. With step 1 there is no barrier deadlock.

**Where the argument is weakest (to be addressed by the external review).**
- The PTX barrier memory-ordering assumption.
- The generic-address shared loads and stores (`cvta.shared`).
- Correctness of lint L4.
- The absence of a mechanised proof.

## 4. Extensions required before the release freeze

1. **Grid-composition rule (implemented).** TRUSTED rule: if every thread's `*_body` ensures `body_post(g, bid, tid, outs, f)` (or `body_post_bits`), `start` accepted `g` (valid and covering `[0, nout)`), and the host passes an output buffer of `nout` cells that aliases no input, then after the launch the output view `y` satisfies `launch_post(y, nout, f)` (or `launch_post_bits`). Each entry then *proves* `launch_meets_spec: pre(x) ∧ launch_post(y, nout, f) ⇒ post(x, y)`; lint L5 checks that this contract link exists. Coverage is enforced by `start` (neg11).
2. **Multi-launch composition (implemented as a proof pattern).** Launches run in order on one stream; the output buffer of launch i is passed read-only to launch j > i (the harness adapter does this). A pipeline's `launch_meets_spec` takes one output view per launch and requires `launch_post` for each, with launch j's output function defined over launch i's view; the lemma then derives the task postcondition. No additional trusted rule is needed beyond §4.1 applied per launch.
3. **Multi-dimensional grids and blocks (implemented in the glue).** The entry glue linearises 3-D block and thread indices before calling the body; plans are indexed by the linear ids. Lint L2 checks the glue shape.
4. **Tiled global reads into shared memory (no new rule; regression cases).** A load from `GlobalIn` into this thread's planned cells, a barrier, and reads of other threads' cells are covered by the existing tokens: positive case `pos02_tiled_reads` verifies, the tiled-GEMM regression fixture loads 16 x 16 tiles this way, and `neg13_tile_read_before_barrier` (a thread reads another thread's tile cell in the phase that loads it) is rejected at `plan.race-free`.
5. **Output tokens across phases (regression case).** Output tokens are phase-independent and write-once: `neg12_output_rewrite_later_phase` (write in phase 0, barrier, write again in phase 1) is rejected at `out.write-once`.
6. **Phase skeleton (prototype implemented; decision in 01 §4, D2).** `lib/kbv_skeleton` holds two pieces:
   - **The trait:** `BlockKernel { type Local; spec fn wf, plan, sid, inv; fn nphases(&self) -> u32; fn phase(&self, p, tid, local, ph, toks, out_toks) -> Local }`. Phase `p` must leave the planned values in the cells it writes.
   - **The driver:** the verified generic `run_block` runs phases `0 .. nphases`, with one `sync_threads` between consecutive phases, and discharges each barrier's precondition from the phase contract once.

   Properties:
   - `nphases` has no `tid`, so the phase count is block-uniform.
   - A kernel written this way contains no barrier of its own. `templates/kernels/block_reduce_skel.rs` demonstrates the driver; GPU regression tests cover it and the direct block-reduction template.

   Lint L4 treats `run_block(` as a barrier call and rejects thread-varying calls of the driver (lint self-test).

   **Barrier-site uniformity (D2).** Cooperative block-reduction and tiled-GEMM regression fixtures use the skeleton. The driver is verified library code outside the TCB; lint L4 checks uniform barrier sites.
   - Making `sync_threads` private and moving `run_block` into `gpu_model` would still need L4. PTX `bar.sync` is `.aligned`, so all threads must reach the *same* barrier instruction. Two calls of the driver in the arms of a thread-varying branch give every thread the right phase count but different barrier sites, and nothing in the model's contracts distinguishes the two sites.
   - It would also enlarge the TCB by the driver.

## 5. Trusted computing base (per-release manifest `TCB.toml`, all hashed)

1. Verus + Z3, at pinned versions.
2. rustc (the Verus-pinned toolchain) + LLVM NVPTX backend; the NVIDIA driver PTX JIT; GPU hardware.
3. `gpu_model` (source hash), including its trusted rules, device bodies and float bindings.
4. The erased `vstd` device build, including the one-line patch (hash).
5. The software transcendental library (hash) and its documented accuracy.
6. Lint `kernel_lint` (hash) and its rules:
   - **L1** — task files must not contain `assume`, `admit`, `assume_new`, `external_body`, `external`, `uninterp`, `assume_specification`, `axiom`, `unsafe`, `cfg`, `extern crate`, or unapproved `#[verifier::…]` attributes;
   - **L2** — glue shape;
   - **L3** — plan uniformity;
   - **L4** — barrier and early-exit uniformity;
   - **L5** — the entry contract link (`body_post` in the body, `launch_meets_spec` lemma);
   - **L6** — spec purity (spec crates contain only spec/proof functions).
10. The host link toolchain on Windows (`[host] windows_link_toolchain` in `kbv.toml`): its MinGW linker and import libraries link the verified reference libraries.
7. The entry glue of each kernel (copied from the template in `templates/kernels/`; lint L2 checks its shape).
8. The host driver glue: buffer allocation, launch configuration and copies. It is small and shared.
   The evaluation GPU worker permits at most 256 characters and 128 syntax nodes in arithmetic allocation/launch expressions, including two-axis pooling dimensions. Only integer addition, subtraction, multiplication, positive floor division and binary min/max are allowed. Integer magnitude, allocation, grid and block limits are checked separately and remain mandatory.
   The harness's PTX policy scanner enforces plain nearest-even basic f32/f64 arithmetic and rejects unsupported modifiers/approximations. It inspects code after excluding comments and strings; regression fixtures are in `tests/harness/test_eval_ptx.py`. SPECDIFF's verdict attribution also belongs to the hashed harness: incomplete, inconsistent or supporting-code errors yield UNKNOWN for all relations/controls rather than success (`tests/harness/test_eval_specdiff_integrity.py`). Neither scanner testing nor comparison fault injection proves compiler or solver correctness.
9. The KernelBench harness (unmodified) and PyTorch, for G0/V1 only.

The selected Verus release owns its source pin as well as its binary asset pin.
Source downloads and cached `vstd`/`builtin` trees are checked against that
selected tree hash. The compiler's `native_sm` is pinned independently of a
requested GPU target; `KBV_SM` and explicit target overrides cannot silently
change which target flag is omitted. Incompatible overrides fail in rustc.

The repository device gate verifies and exports the shared model and libraries
once, then supplies those fresh dependencies to every entry build. Each build
still verifies its specification, reference, kernel and full-domain caller
before compilation and PTX scanning. Standalone builds verify the dependencies
themselves; no persisted proof cache substitutes for those checks. Acceptance
also reuses the dependencies it just verified for its subsequent device rebuild;
the proof-verdict comparison and rebuilt PTX hash comparison both remain required.

Non-isolated regeneration and evidence reproduction also share the dependencies
verified within that invocation. Before each reuse they check model/library source files, pins,
verifier entrypoint and exported `.vir`/`.rlib` bytes. A change or missing export
fails the stage. The session starts empty, is discarded on exit (including
exceptions), and never imports a saved proof result from another process. Every
entry and every program mutant still runs through Verus. Isolated child stages
verify their dependencies independently.

Reproduction reruns every current passing stage claim, including passing claims
on unfinished entries. A missing, stale or nonpassing stage cannot support an
accepted entry. Resource-park records and incomplete drafts retain their explicit
nonpassing status; reproduction reports that no passing claim exists, while
`kbv check` still verifies all available entry code. Interrupted reproduction
restores the original evidence bytes before reporting failure.

SPECDIFF preserves dependency import order in its comparison crate. The
specification stage requires an EQUIVALENT self-comparison; an unelaborable,
unknown or vacuous self-comparison fails even when numerical cases pass.

## 6. Regression suite (`tests/model/`; must stay green on every model change)

The positive cases (the block-reduce template, tiled reads, integer-to-float conversion, exact int64 output, attention scale and fused arithmetic bindings) must verify, **and** each of the following must be *rejected at the intended check*. The expected rejection location is recorded, so a rejection for the wrong reason is itself a failure.

Required negative cases. Each is listed in `tests/model/expectations.toml` with the model check that must reject it:

| Id | Invalid client | Must be rejected by |
|---|---|---|
| neg01 | Read a cell never written, as a chosen value | `start`: plan validity (reads-defined) |
| neg02 | Use one allocation's token on another allocation | `Shared::read`: allocation identity |
| neg03 | Consume one launch capability twice | Rust move checking (linear `Launch`) |
| neg04 | Two threads write one cell in the same phase | `start`: race freedom |
| neg05 | Access out of bounds | `start`: plan bounds |
| neg06 | Keep a read token across a barrier and use it | `Shared::read`: phase stamp |
| neg07 | Write a cell held read-only | `Shared::write`: writable |
| neg08 | Reach a barrier without writing a planned cell | `sync_threads`: planned-write obligation |
| neg09 | Barrier after the last phase | `sync_threads`: phase bound |
| neg10 | Write an output cell twice | `GlobalOut::write`: write-once |
| neg11 | Output ownership that does not cover every output cell | `start`: grid coverage |
| neg12 | Write an output cell, pass a barrier, write it again | `GlobalOut::write`: write-once |
| neg13 | Read another thread's tile cell in the phase that loads it | `start`: race freedom (w/r) |
| neg14 | Write an int64 output cell twice | `GlobalOutI64::write`: write-once |
| neg15 | Use an int64 output token on another allocation | `GlobalOutI64::write`: allocation identity |


**Lint cases** (`tests/lint/`), each expected to FAIL the lint:
- a barrier under a thread-varying branch;
- an early exit before a barrier;
- a trust escape;
- a thread-dependent plan;
- a barrier inside a helper function called under a thread-varying branch;
- an entry kernel without the contract link (L5), or whose body lacks `body_post`;
- an executable function or outside code in a spec crate (L6);
- code outside the host FFI module in a reference crate (L2).

## 7. Versioning and revocation

The trusted harness requires one independent semantics review, then constructor-owned corrections and machine-gated acceptance (docs/06 §2.1). Every surviving program mutant fails validation; constructor explanations cannot waive machine checks. Review records establish scrutiny of the draft, not approval of later corrections.

- Any change to a TCB item bumps `TCB.toml`.
- Accepted entries whose manifests reference the old hash become `QUARANTINED`. They are re-accepted only by re-running verification, lint and evidence.

## 8. External review (a release gate)

**Who.** One reviewer with GPU-verification expertise (GPUVerify, VerCors, Faial or Kuiper background).

**Materials.** The reviewer gets §2–§6, the model source and the regression suite. They are asked to break the model: write a client that verifies and lint-passes yet violates C1–C5.

**Outcome.** Every accepted break becomes a regression case and a model fix.

## Harness source boundaries

The trusted evaluator preparer archives the exact pinned KernelBench Git
commit and replays only the recorded discrete-input dtype correction (07 V1).
Source and patch hashes bind each result. Runtime module reuse must retain the
same prepared file, bytes and protocol; pre-imported or changed evaluators are
rejected.

Submission assembly permits fixed type aliases, structs, trait declarations
and implementation wrappers only when they match the supplied scaffold.
Every function body comes from the submitted source. After function extraction,
unparsed executable material is rejected, rather than copied as fixed material.
Braced contract expressions are parsed through to the actual executable body.
Scaffolds erase answer bodies while retaining approved domain helpers.

Resource parks record an allocation lower bound and block acceptance. They
cannot confer a claim or suppress other unfinished acceptance requirements.

V2 uses `cuda-fp32-backend-states-v4`: original nondeterministic cuDNN
cases plus deterministic counterparts, benchmarking disabled, matmul TF32
disabled, and an explicit cuDNN TF32 permission per case.
All four settings are restored on every exit. Isolated stages apply the same
scope. V1 records and retains its original defaults. Complete permitted
convolution graphs and their verified task predicates are checked as described
in 03 and 07; kernel tests and mutations retain the selected kernel predicate.
The bounded list of alternatives must have unique nonempty names and is
compared over the entire output with matching shapes and dtypes. A mismatch,
failed task witness, incomplete child record or abnormal child exit fails the
stage. A provisional cleanup record cannot become passing evidence after a
crash. The independent regressions cover these boundaries.

`fround_tf32` is a TCB binding to the pure Rust integer-bit function
`tf32_rna_pinned`, shared by host and device. It preserves sign, infinity and
NaN, and rounds finite significands to 10 stored fraction bits with ties away
from zero. Its NaN fact is the only new arithmetic axiom; congruence follows
modulo NaN payload. It introduces no tensor-core execution, flush-to-zero
arithmetic or error allowance. Its float64 diagnostic uses independent CUDA
exponent/significand operations and is tested at format boundaries.

`harness/kbv/managed_allocator.rs` is trusted host allocation code. It supplies
bounded CUDA managed storage to framework validation through a scoped PyTorch
memory pool; it supplies no device arithmetic. The callback ABI is the pinned
PyTorch allocator ABI. Allocations attach globally and require concurrent
managed access. Pool destruction synchronizes device work before freeing
backing pages, while the callback library is still loaded. The pinned cuBLAS
workspace cache is released after execution so it cannot retain a destroyed
pool. Callback failures or
remaining backing allocations fail the stage. Allocator/library/runtime hashes
and peak backing storage are recorded after cleanup. This does not change the
GPU model's arithmetic, kernel sources, launch contract, framework operators or
comparison rules. There is no performance claim for host-backed validation.
The existing input/output ownership obligations still apply: host code does
not access or mutate managed backing pages while CUDA work is running.

The additional `fflush` TCB binding uses exponent/sign bits to return signed
zero for a subnormal input and the unchanged input otherwise. Its NaN
preservation axiom is checked against that implementation by regression tests;
it does not assert a universal cuDNN denormal policy. The FTZ add/multiply
wrappers are verified compositions with existing rounded operations. The
whole-output FTZ-add task alternative uses gradual products and exists to keep
default-backend counterexamples in fidelity validation. Kernels continue to
meet their selected exact postconditions; the PTX policy still prohibits
`.ftz` instructions. The flush implementation itself uses ordinary bit
operations and introduces no handwritten device instruction.

The flushed-add rule matches the numerical rule specified for global
`atom.add.f32` in the [CUDA 13.0 PTX ISA](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom):
round to nearest-even, with subnormal add inputs and results replaced by signed
zero. This identifies a documented CUDA arithmetic rule, not cuDNN's selected
algorithm. The actual cuDNN path has not been established; the retained CUDA
counterexamples and both backend states remain the fidelity evidence.

The float64 diagnostic executes every declared V2b suite independently of the
float32 tolerance policy. Missing optional V2b suites are explicitly recorded;
a missing required suite or an unrelated adapter error cannot become a pass.
Each case evaluates the host twin before the CUDA oracle so temporary host
reduction buffers do not overlap that case's cached CUDA allocations. The
input case, both arithmetic programs and the comparison remain unchanged.

The float64 runner consumes a private queue of cases, releasing original
float32 arrays after exact promotion and releasing each promoted case after
comparison. It does not mutate adapter-owned suites or omit cases; metadata
and integer/bool inputs are preserved by the existing conversion.

## Native evaluation workers

Evaluation reuses the construction Verus runner, contracts, device builder, PTX
scanner and executable CPU oracle. Candidates are reconstructed in temporary
workspaces to preserve the accepted entries. No model-written oracle is used.
The caller resolves the pinned Verus installation and passes that same location
to the temporary worker.
GPU execution follows the proof/build/PTX checks and runs all four sanitizers.
Formal comparison rebuilds the shared libraries; the grader re-exports the
reference specification against those artifacts before checking the kernel.
Host reference calls use the verified Rust C signature for argument count and
scalar types, including boolean values and explicit float bit carriers. Every
Order argument comes from the independent final postcondition: fixed inner
orders retain their shape dependence, and the selected outer order remains
bound to the submitted final theorem. A mismatched native signature is rejected
before calling the reference.
The bounded predicate interpreter preserves conditional grouping and records
unspecified conversions as unresolved outcomes.
Specification reconstruction and SPECDIFF compare parameter names and type
tokens; whitespace around tuple and generic punctuation does not change a
signature. Different identifiers and scalar types remain distinct.
