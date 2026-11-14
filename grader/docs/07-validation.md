# Validation: what establishes each claim

## 1. Evidence map

| Claim | Established by | Not established by |
|---|---|---|
| G1 (C1–C6) | Verus against `gpu_model` (hash-matched) + lint L1–L4 PASS + executable-domain checks | Tests or sanitizer (those only corroborate) |
| G2 / G2E | Verus postcondition + library Theorem 2 + `feq`/bit-defined semantics | Agreement with PyTorch |
| Spec fidelity | V1 + V2 + V3 + one independent semantics review and constructor corrections (§2; docs/06 §2.1); stated as *empirically validated* | Any single check alone; agreement between agents (a review's findings are checked against evidence; an approval is never evidence by itself) |
| G0 | V1 | — |
| Executed = verified | Same sources and pinned toolchain; PTX hash; lint L2 on the glue; PTX scan | Hash of the source file alone |
| Pipeline integrity | Infrastructure fault injection (§4) | Trusting logs |

## 2. Spec validation in three separate checks

### V1 — original-workload compatibility (the task as KernelBench defines it)
- **Setup:**
  - the pinned KernelBench `eval_kernel_against_ref` path, prepared from immutable Git objects by the harness;
  - `torch.allclose(ref_output, kernel_output, atol = rtol = 1e-4)`, argument order preserved;
  - fp32, original shapes, CUDA;
  - ≥ 5 seeds (KernelBench's default is 1; the count is recorded);
  - weights and state from the snapshot.
- **Hardware:** a CUDA GPU with enough device storage, or supported CUDA managed memory with enough host RAM for every original allocation. Large tasks remain resource constrained; #45 alone has a 16 GiB input.
- **Also recorded:** `torch.backends.cudnn.allow_tf32` / `cuda.matmul.allow_tf32` as they were during the run, and KernelBench's result with its metadata, evaluator source hash, upstream commit and correction patch hash.
- **Separate semantic gate:** `kbv spec-check` runs V2 against CUDA PyTorch. V1 runs only the original-workload comparison; it does not repeat V2. Acceptance requires both current records.
- **How to run:** `kbv v1 --all` on a CUDA machine; the procedure is [runbooks/v1-cuda.md](runbooks/v1-cuda.md).
- **What it shows:** agreement with the runtime PyTorch reference on KernelBench's own distribution. It does *not* validate branches that U[0,1) never reaches (08-coverage lists about 13 such tasks).

The pinned `[validation]` configuration uses CUDA managed backing storage for
framework allocations in V1 and V2. The host-only Rust allocator is built with
the pinned compiler and linked to the CUDA runtime already loaded by pinned
PyTorch. PyTorch's scoped `MemPool` directs storage allocations to
`cudaMallocManaged`; all tensor operations, original forwards and full output
comparisons still run on CUDA. Shapes, seeds, dtypes, tolerances, reduction
graphs and backend flags are unchanged. CUDA may page storage through host RAM.
These runs make no performance claim.

Each stage records the allocator mode, source/compiler/runtime/library hashes,
CUDA capabilities, device capacity, initial available host memory, configured
backing limit and host reserve, peak backing bytes and cleanup status. The
44 GiB backing limit and 4 GiB initial host reserve are pinned in `kbv.toml`;
insufficient resources block execution. The reserve is a startup check, not a
limit on other processes or framework host allocations. Allocation and cleanup
errors cannot produce a passing stage. Managed storage requires Linux and
concurrent managed access. Resource parks stay explicit: a device-only VRAM
assessment does not establish impossibility with host-backed storage.

The versioned evaluator protocol `kernelbench-discrete-dtypes-v1` applies
`toolchain/patches/kernelbench-discrete-input-dtypes.patch` to a fresh source
archive under `build/`. The only source replacement preserves integer, boolean
and complex tensor dtypes instead of converting them to the requested floating
precision. Floating tensors still undergo the original conversion. This fixes,
for example, integer class labels rejected by cross entropy after the old
conversion. Original task files, shapes, values, seeds, comparison argument
order and tolerances are unchanged. The harness checks that the evaluator's
bytes differ only at this one line, imports that prepared file normally, and
records its hash. It never patches an imported function in memory. A dirty
upstream checkout is neither executed nor overwritten. Fetch the exact source
objects with `kbv toolchain kernelbench`.

### V2 — semantic diagnostics (the spec's meaning vs PyTorch's operator)

The versioned math protocol `cuda-fp32-backend-states-v4` retains cuDNN
`deterministic=False` in baseline cases and adds `deterministic=True`
counterparts, with `benchmark=False` and CUDA matmul TF32 false for V2.
The baseline disables cuDNN TF32; per-case permission counterparts also exercise
TF32-allowed convolution. Evidence records all four settings. A finally scope
restores the caller's settings, including after an exception. V1 retains the
original backend defaults, workload and tolerance.

A G2 convolution may declare a separate exact `task_post` relation consisting
of complete permitted arithmetic graphs. The kernel is proved against its
selected `post`, which must imply that relation. V2 compares the complete
framework output against a declared executable graph and requires the verified
`task_post_check` to hold. It rejects mixtures across elements. This is an
explicit expansion of the task relation; it does not establish PyTorch bit
equality or a proved error bound. Kernel GPU and program mutation checks remain
against the single selected postcondition. All existing cases and tolerances
are retained. G2E entries cannot use arithmetic alternatives.

- **V2a, exact-arithmetic probes in fp32.** Inputs are small integers (or dyadic rationals) scaled so that every intermediate sum and product is exactly representable (e.g. |x| ≤ 2^10, reduction length ≤ 2^12). Floating-point operations are then exact in *every* order, so:
  - PyTorch fp32 on CUDA, `ref_exec` (f32) and the GPU kernel must agree **bitwise**;
  - this tests axes, layouts, padding, dilation, groups, strides, keepdim, output_padding and divisors *in the original dtype*, with no f64 conversion;
  - it applies to linear tasks (matmul, conv, sums, avg-pool when divisors are powers of two, scans, losses built from +, × and exact divisions);
  - for comparison tasks (max/argmax/relu/pool-max) every input is exact.
- **V2b, tolerance diagnostics** for nonlinear or transcendental tasks, whose spec uses pinned transcendentals (03 §3.4) that differ from PyTorch's in the last bits.
  - **Implemented (float32):** `ref_exec` (f32) against PyTorch float32 (CUDA) on the adapter's `v2b` cases. The tolerance is the adapter's `V2B_TOL = (rtol, atol)`, frozen with the adapter and justified in `semantics.md` (measured deviation plus margin). Evidence records it.
  - **V2b-f64:** the *float64 twin* of `ref_exec` against an independent CUDA float64 oracle, on the `v2a`, `v2c`, `v2b` and `stress` cases converted exactly to float64. Ordinarily the original module is converted with `.double()` before loading its weights; integer and bool tensors keep their dtype. For SDPA, the oracle explicitly composes CUDA matmul, ordinary softmax and matmul from the declared formula. Default float64 SDPA uses safe-softmax and changes all-minus-infinity rows; using it would test a different exceptional rule. The fp32 fidelity gate always executes the verbatim original forward. All diagnostic cases and tolerances are retained, and the oracle is recorded. Declared `v2b` cases run in the float64 diagnostic even when the arithmetic-only entry has no `V2B_TOL`. An adapter that raises `KeyError("v2b")` and declares no float32 tolerance records that optional suite as not applicable; other adapter errors are not suppressed. Within each float64 case, the host reference finishes before the CUDA oracle starts, so its temporary input copies and reduction buffers are released before the CUDA pool retains the oracle allocations. Both computations still receive the identical promoted case. The runner consumes a private queue without mutating adapter-owned suites, releases original float32 storage after exact promotion, and releases each promoted case after comparison. Metadata and integer/bool inputs are preserved.
    - The twin (`harness/kbv/v2b64.py`) is the same program text with every `f32` replaced by `f64`, in `ref_exec`, the spec crate and the verified libraries it uses. It links against a float64 shim of `gpu_model`'s bindings instead of `gpu_model`. The shim uses IEEE float64 `+ - * /` and `sqrt`, and every pinned transcendental has a float64 version: ports of fdlibm's double-precision `e_exp.c`, `e_log.c`, `s_log1p.c`, `s_expm1.c`, `s_tanh.c` and `s_erf.c`. `tests/harness/test_v2b64.py` checks them against mpmath on 10,000 sampled points each (below 1 ulp, tanh below 2.5 ulp; tested, not proved) and on their special values. Ghost code is erased, as in the float32 host build. **Nothing is proved about the twin**: it tests the spec's formula and structure beyond float32 rounding.
    - The tolerance is the adapter's `V2B64_TOL = (rtol, atol)`: `(1e-9, 0.0)` by default, or a larger per-task value justified in `semantics.md` §7. A G2E entry declares `V2B64_NA = "reason"` instead: its every V2 probe is bitwise at float32, and a reference that manipulates bit patterns has no textual twin. An adapter that declares neither fails spec-check.
    - A new pinned binding needs its float64 version in the shim (a TCB change). Until it has one, the twin of a reference that calls it does not build, and spec-check records V2b-f64 as FAIL, not skipped.
  - **Special values:** NaN, ±inf and ±0 outputs must match *categorically* (NaN-ness, sign of zero, inf sign).
- **V2c, rule confirmations.** Explicit single-point checks of every rule marked *to confirm in V2* in `semantics.md`, e.g.:
  - relu(−0.0);
  - `max` with NaN;
  - argmax ties and NaN;
  - the signed-zero accumulator for `sum([-0.0])`;
  - BatchNorm running-statistic update formula;
  - `kl_div` `batchmean`.
- **What V2 shows:** the spec agrees with PyTorch on the chosen probes. It is not a proof of equivalence, and it is reported as such.

### V3 — formal relations
- `ref_exec` (f32, declared order) is proved to realise the spec. This shows the spec is satisfiable, and is the reason V2 tests the spec rather than an unrelated program.
- **Non-vacuity.** A concrete precondition witness is checked by Verus (e.g. shapes (2, 3, 2) with a concrete tensor).
- **Output-mutant kill rate.** Postcondition checks (executable form of `post`, derived from `ref_exec` + `OrderLib` membership) must reject systematic output mutants: off-by-one index, wrong axis, dropped term, wrong accumulator, wrong NaN rule. This measures spec strength. Under G2 a mutant equal to the reference modulo NaN sign/payload is not a wrong output and is not counted. G2E requires every mutant rejected; G2 reports the kill rate (a mutant can coincide with another valid order).
- **SPECDIFF** (`kbv specdiff OLD NEW`, `harness/kbv/specdiff.py`; the design follows the SPECDIFF tool of VeriContest). It compares a changed spec with its predecessor on four obligations over the same parameters, with *g* the old spec and *c* the new one:
  - A1 `pre_old ⟹ pre_new`: the new spec accepts every old input.
  - A2 `pre_new ⟹ pre_old`: ... and no other.
  - B1 `pre_old ∧ post_new ⟹ post_old`: the new spec admits no wrong answer.
  - B2 `pre_old ∧ post_old ⟹ post_new`: ... and rejects no right answer.

  **Verdicts.** "Not weaker" is A1 ∧ B1; all four is EQUIVALENT. Controls detect vacuity: a contradictory old precondition, or a new postcondition that admits no output, gives VACUOUS.

  **The invariant.** No verdict is derived from a failed proof. An obligation is PROVED only when Verus verifies it; everything else is UNKNOWN, and SPECDIFF never refutes.

  Errors must be attributable to individual comparison obligations, and the summary must account for all six obligations/controls. An error in supporting code, missing/ambiguous diagnostics, inconsistent error counts or abnormal exit makes every relation and vacuity control UNKNOWN. UNKNOWN controls do not establish satisfiability. Regression fault injection covers these cases in `tests/harness/test_eval_specdiff_integrity.py`.

  **How it runs.**
  - Both specs are placed in one generated crate.
  - A spec function whose text is identical on both sides, with identical callees, is delegated from the old spec to the new one, so unchanged definitions need no induction.
  - `kbv spec-check` records a self-check: the spec compared with itself must come out EQUIVALENT, otherwise SPECDIFF cannot express that spec.
  - For a frozen entry whose `spec.rs` changed, spec-check also records the comparison with the frozen version, recovered from git by its hash.
  - `kbv freeze --change-request` refuses a changed spec that is not proved not weaker, unless the human approver adds `Weaker-accepted:` (docs/06 §3).

## 3. Kernel-level validation

The sanitizer children load the same PTX that passed the parent's verification,
device build, PTX scan and output checks. They check its hash before loading and
against the loaded module. They do not rebuild or re-prove the kernel for each
sanitizer tool; changing the module makes the run fail.

| Check | Detail |
|---|---|
| GPU bitwise vs `ref_exec` | Stress domain; declared order; compare modulo NaN (`feq`), otherwise bitwise. The verified executable postcondition (`post_check`, in the declared order) must also hold on the GPU outputs themselves. Exhaustive over all 2^32 inputs for unary elementwise tasks |
| PTX scan | f32/f64 `add`, `sub`, `mul`, `div`, `sqrt` and `rcp` require plain `.rn`; alternate/omitted rounding and saturation fail. The explicit `f_fma` binding permits plain `fma.rn.f32` with one rounding; `mad`, other FMA types/modifiers, `.ftz`, `.approx`, `div.full`, unresolved external functions. Comments/string literals are ignored. Barriers: the PTX must contain `bar.sync` exactly when the source has a barrier site (`sync_threads`, or the phase skeleton's `run_block`); the number of static `bar.sync` sites is recorded, not matched against the phase structure, since a loop runs one site many times. Barrier uniformity is lint L4's job (docs/01 D2) |
| `compute-sanitizer` | Run by `kbv test` (`harness/kbv/sanitizer.py`): memcheck, racecheck (`--racecheck-report all`), synccheck and initcheck, each on the stress cases with at most 2^16 input elements, in a child process (`kbv _sanitize-run`) under `compute-sanitizer --error-exitcode 99`. A tool passes only if the sanitizer's banner and error summary are in the output with zero errors, the child printed its completion sentinel, and the exit status is 0. Any report fails `gpu_test`. Without the sanitizer (`$KBV_COMPUTE_SANITIZER`, the pinned `.tools/` installation, `PATH`, `$CUDA_HOME`) the record is INFRA-BLOCKED, and `accept` lists it as open. "No report" is labelled corroboration, not proof |
| Program mutants (per entry, generated) | Wrong index; skipped tail; removed or moved barrier; racy plan; wrong accumulator init; swapped operands; wrong grid geometry (implemented operators: `MUTATION_OPERATORS` in `harness/kbv/stages.py`, applied in executable function bodies inside `verus!`, including generic helpers and trait implementations; specification/proof functions, comments, strings, ghost blocks, invariants and lines mixing executable code with proof assertions are excluded conservatively. An empty mutation set, or a set containing no rejected compilable mutant, fails rather than certifying vacuous coverage. Barrier and plan mutants: `drop-barrier` passes the phase and tokens on without `sync_threads`; `drop-last-phase` runs a phase-skeleton kernel one phase, and so one barrier, short; `racy-plan` adds a write of shared cell 0 by thread 1 to every phase of the block plan a `*_body` requires, for kernels with shared memory). Expected: rejected by Verus or the lint. Every survivor fails mutation validation. Investigate a possible model/lint defect or establish equivalence with machine evidence; a prose explanation cannot waive it |
| Held-out mutants | `kbv heldout` (`harness/kbv/heldout.py`): a broader, randomised operator set, at random positions, single and two-point: integer-literal shift, comparison flip, operand swap, float-operation change, index shift, `+`/`-` flip. The per-entry seed is SHA-256 of the repository secret `KBV_HELDOUT_SEED` and the entry identity. The `else` arm of the division guard (`if d > 0 { … } else { … }`, dead because the guard is proved) is not mutated. The secret exists only in the release workflow (`.github/workflows/release.yml`, on `v*` tags or by hand), never in the repository or the agents' environment. Results are uploaded as a workflow artifact, never committed. A survivor blocks the release until it is triaged |

## 4. Pipeline integrity (infrastructure fault injection, run in CI on the harness itself)

Each fault below must be *detected*: it must produce a non-ACCEPTED status whose reason names the fault. The suite is `tests/harness/test_faults.py`, part of the harness unit tests in every `kbv check` and in CI. Faults that change files are injected into a temporary copy of the tracked files; the others replace one harness function for one call.

| Fault | How the harness detects it | Test |
|---|---|---|
| Verus not invoked | A crate with no "N verified" result fails `verify` | `test_verus_not_invoked` |
| Verus invoked on the wrong file | `verify.json` records the SHA-256 of the crate root Verus was given; it must equal the source's | `test_verus_invoked_on_the_wrong_file` |
| A `--crate-type` mismatch that skips functions | Verus's count must reach a lower bound: the executable and proof functions with a body inside `verus!` (`verus.min_verified`) | `test_crate_type_mismatch_that_skips_functions`; `test_min_verified_never_exceeds_a_recorded_count` |
| Stale model hash | `accept`: the TCB hashes must match `TCB.toml` | `test_stale_model_hash` |
| Stale spec hash | Evidence records the hashes of its sources; `accept` lists stale evidence | `test_stale_spec_hash` |
| Fabricated `verify.json` | `accept` re-runs Verus and compares its verdicts with `verify.json` | `test_fabricated_verify_json` |
| A zero-launch GPU run | The GPU runner counts launches; a non-empty output without a launch fails. Device buffers are allocated filled with `0xFF` bytes (NaN), so an output the kernel never writes cannot match by accident | `test_zero_launch_gpu_run` |
| A GPU run on the wrong PTX | `gpu_test` records the SHA-256 of the PTX actually loaded; it must be the PTX just built. `accept` rebuilds the PTX and compares it with the hash `gpu_test` ran | `test_gpu_run_on_the_wrong_ptx` |
| The sanitizer not attached | A sanitizer run passes only with the sanitizer's own banner and error summary in its output; the child's sentinel alone is a FAIL | `tests/harness/test_sanitizer.py` |
| A KernelBench exception treated as a pass | `v1_verdict`: only a compiled, correct result with no error in its metadata passes; `None` and exceptions fail | `test_kernelbench_exception_is_never_a_pass` |
| A modified tolerance | Unfrozen: the adapter is a source of `spec_check`, whose evidence becomes stale. Frozen: `accept` reports frozen files changed without a change request | `test_modified_tolerance` |

## 5. Statistics and reporting

`kbv rederive` reruns current passing proof, specification and mutation records;
`--proof-only` omits CUDA specification comparisons for CI. Passing records on
unfinished entries are included. Stale records fail reproduction. An accepted
entry must have passing records for every reproduced stage; a draft with a
missing or nonpassing record is explicitly reported as having no passing claim
to reproduce. This does not confer acceptance or bypass the repository-wide
verification of available code. Original evidence is restored even when a stage
raises an error.

- **Unit of analysis:** the task, grouped by family. The 35 convolutions are *not* 35 independent methods; results are reported per family and per task.
- **Pass rates:** reported with Wilson intervals at task level. Repeated LLM runs (≥ 3 seeds per condition) are summarised as pass@k with bootstrap CIs over tasks.
- **Failures:** every failure is kept in the denominator. Timeouts and budget exhaustion are reported as censored outcomes, not as failures of correctness.
