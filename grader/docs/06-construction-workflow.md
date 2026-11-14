# Construction workflow: the IDE skill and the harness

The construction path is: Agent 1 writes `semantics.md`; Agent 2 reviews it once;
Agent 1 fixes valid findings, constructs the artifacts, and runs the checks below.
There is no second semantics review and no final AI review. The imported
`provenance/reference.py` remains byte-identical to KernelBench; the generated
artifacts are `spec/spec.rs`, `spec/ref_exec.rs`, `kernel/kernel.rs` and
`adapter.py`.

| Relationship | Check | Meaning of a pass |
|---|---|---|
| PyTorch reference → specification | `kbv spec-check <id>` | PyTorch agrees with the executable reference on semantic probes; Verus proves the executable reference satisfies the specification |
| PyTorch reference → GPU kernel | `kbv v1 <id>` | The kernel passes the original CUDA workloads and CUDA semantic probes |
| Specification → GPU kernel | `kbv verify-entry <id>`, then `kbv test <id>` | Verus proves the kernel's specification and safety obligations; the GPU tests check the compiled kernel against the executable reference and its postcondition |

PyTorch comparisons are empirical validation, not formal proofs of the PyTorch
implementation. The harness saves each command's result, source hashes and
diagnostics under `evidence/`. These files are check reports, not another
construction or review stage. Research-release checks and measured-trial
bookkeeping are described separately below.

During development, `kbv contract capture <id>` replaces an unfrozen scaffold
after an artifact change. A frozen scaffold remains protected by the release
change procedure.

## 1. Division of labour

| Actor | Responsibilities |
|---|---|
| **Skills** (`.claude/skills/`: `prepare-kb-verus-entry`, `construct-kb-verus-entry`, `review-kb-verus-entry`) | Tell the constructor the task, the stage it is in, the files it may edit, how to diagnose each failure class, and when to stop; tell the reviewer what to check and how to report |
| **Harness** (`kbv` command, Python scripts, no services) | Owns every verdict. It runs tools, recomputes hashes, enforces edit permissions (by diffing against frozen hashes), writes the evidence files and the manifest, and assigns statuses |

**Rule:** agents never write files under `evidence/` or `reviews/`, nor `manifest.toml` or `FROZEN.sha256`. An agent's final message is a report, not a verdict.

## 2. Harness commands

| Command | Does |
|---|---|
| `kbv import <id>` | S0. Copies the source byte-for-byte from the pinned commit (checked against the git blob hash in `toolchain/kernelbench-level1.tsv`), writes `PROVENANCE.toml` and a manifest at stage S1, rebuilds the ledger |
| `kbv kb-index` | Regenerates `toolchain/kernelbench-level1.tsv` (the 100-task denominator) for the pinned commit |
| `kbv sem-check <id> [--draft]` | S1 gate. The `semantics.md` template is complete (no TODO) and independently reviewed; the constructor fixes valid findings (§2.1). Advances to S2. `--draft` checks the structure only and does not advance |
| `kbv review request <id> --by WHO` | Requests the entry's single semantics review after a clean `sem-check --draft` (§2.1) |
| `kbv review record <id> --report FILE` | Validates the reviewer's JSON report against the requested draft and records it; exit 0 only for `approved` (§2.1) |
| `kbv verify-entry <id>` | Verify the spec, CPU reference, canonical kernel and generated full-domain caller/contract; lint L1-L6 and fixed scaffold checks; write `evidence/verify.json` |
| `kbv spec-check <id>` | S2. V2 against pinned CUDA PyTorch on the GPU worker (v2a exact probes, v2c rule confirmations, existing numerical tolerances); V3 (the verified reference output satisfies the verified `post_check`; output mutants are rejected) → `evidence/spec_check.json` |
| `kbv freeze <id>` | Requires a completed semantics gate and a current, passing spec-check; writes `spec/FROZEN.sha256`; advances to S3. A later change to a frozen file needs a change request (§3) |
| `kbv test <id> [--exhaustive]` | S3/S5. Device build from the verified sources, PTX scan, GPU vs verified reference on the stress suite (bitwise for G2E, modulo NaN for G2); `--exhaustive` adds all 2^32 inputs for unary kernels; then `compute-sanitizer` on the small stress cases (INFRA-BLOCKED without it; docs/07 §3) → `evidence/gpu_test.json` |
| `kbv mutate <id>` | S5. Program mutants of the `*_body` code; each must be killed by Verus or the lint; every survivor fails the stage → `evidence/mutation.json` |
| `kbv v1 <id>` / `kbv v1 --all` | S5. Original workload with the unmodified KernelBench harness (needs CUDA PyTorch, a large enough GPU and the pinned KernelBench package; otherwise records `INFRA-BLOCKED`) → `evidence/v1_original.json`. CUDA semantic probes run once in spec-check. The procedure: [runbooks/v1-cuda.md](runbooks/v1-cuda.md) |
| `kbv accept <id>` | Checks the semantics gate, freeze, TCB and every evidence file (present, current, passing), re-runs Verus and rebuilds the PTX to check that `verify.json` and `gpu_test.json` reproduce (docs/07 §4), and sets the status; lists every open item in the manifest and records who reviewed (`[review]`; ledger column `review_semantics`) |
| `kbv ledger` | Rebuilds `ledger.csv` from the manifests |
| `kbv regenerate` | Runs verify-entry, spec-check, test (exhaustive where the adapter allows), mutate, v1 and accept for every entry. Stage errors are recorded as FAIL and later entries still run; failures or unmet non-hardware gates give a non-zero exit (needed after a TCB change: all evidence records the `TCB.toml` hash) |
| `kbv trial start\|end\|report` | Open or close a construction trial on an entry, or summarise all trials (attempts, time, tokens, human minutes, interventions); see §3 |
| `kbv heldout [--id N]` | Held-out program mutants with the secret seed `KBV_HELDOUT_SEED` (release job only; refuses without it); results in `build/heldout/`, not committed (docs/07 §3) |
| `kbv g0a [--fetch]` | Gate G0a: the candidate toolchain `[verus.candidate]` (`KBV_TOOLCHAIN=candidate`, outputs in `build/candidate/`) through device and host libraries, model regression, verification, the device build with the PTX scan, and the GPU tests on an sm_80+ GPU; writes `build/candidate/g0a.json`, never evidence, and never changes the pin. `--fetch` downloads the candidate Verus (SHA-256 checked) |
| `kbv rederive` | Re-runs verify-entry, CUDA spec-check and mutate and compares committed verdicts. `--proof-only` reproduces verify/mutate for CI without a GPU; CUDA semantic reproduction runs on the GPU worker. |
| `kbv status <id>` | Stage, status, claims, evidence freshness, freeze state, review state and open findings, open items and the files the agent may edit |
| `kbv build`, `kbv verify`, `kbv lint` | Device build / verification / lint of templates (and of given files) |

Every evidence file records tool versions and the hashes of its sources and of `TCB.toml`. `kbv check`
fails on stale evidence and on frozen files that changed without a change request.

### 2.1 Single semantics review

Before construction, an independent agent in a fresh session or a human reviews the task interpretation once. The constructor requests it with `kbv review request <id> --by WHO`; the harness captures `semantics.md` and pinned provenance in `reviews/semantics.json`. The reviewer records a report with `kbv review record <id> --report FILE`.

The report names the reviewer (`kind = agent` or `human`), verdict (`approved`, `changes-requested`, `blocked`), every semantics criterion, findings and supporting attachments. The harness rejects self-review, incomplete reports and files changed during review. The report and attachments remain unchanged after recording. An independent reviewer may instead sign section 10 of `semantics.md` with kind, name, date, minutes and decision. An AI always records `Kind: agent`; it never signs in a human's name.

Agent 1 must fix every valid finding before construction. Do not ignore a finding, weaken a requirement, narrow the domain or relax a tolerance to avoid fixing it. A disputed or unresolved finding requires an owner decision: stop and report evidence. There is no response document, repair record, rereview or final entry review.

`sem-check` checks structure and review completion, preserves provenance identity and rejects a changes-requested draft with no semantics edits. It cannot establish that each prose correction is right. The constructor owns that responsibility. The original verdict stays visible; completion does not mean that the reviewer approved subsequent corrections. A blocked review does not pass the gate.

After corrections, run `kbv sem-check`, then construct and validate the entry. Spec-check and the existing freeze bind the corrected semantics; subsequent edits invalidate evidence and the snapshot. Acceptance checks the completed semantics review, frozen interface, TCB and current passing evidence, including reproduction. V1/V2 validate agreement with PyTorch empirically; proofs establish obligations against the specification and trusted model.

## 3. Stages, edit permissions and stop conditions

| Stage | Agent may edit | Harness gate | Failure status → next action |
|---|---|---|---|
| S0 import | nothing | `kbv import` | `INFRA-BLOCKED` |
| S1 semantics | `semantics.md` | `kbv sem-check --draft`, semantics review (§2.1), `kbv sem-check` | `BLOCKED-SEMANTICS` → answer the findings or open questions |
| S2 spec/interface | `spec/spec.rs`, `spec/ref_exec.rs`, `adapter.py`, `task.toml`, audit corpora and the fixed kernel interface scaffold (signatures/domain/imports/glue) | `kbv spec-check`, scaffold capture and interface preparation | `SPEC-NONCONFORMANT` → fix the spec or go back to S1 |
| S2→S3 | Generated artifacts remain editable during development | Scaffold capture and contract checks | Repair the responsible artifact |
| S3 kernel | `kernel/kernel.rs` (single canonical GPU source) | `kbv verify-entry` (lint), `kbv test` | `KERNEL-FAILS-TESTS` → fix the kernel |
| S4 proof | `kernel/*.rs` (ghost/proof code only) | `kbv verify-entry` (Verus) | Unverified: diagnose (§5) or stop at budget |
| S5 evidence | nothing | `kbv test --exhaustive`, `kbv mutate`, `kbv v1`, `kbv accept` | `INFRA-BLOCKED` (e.g. no CUDA PyTorch or no large GPU) |

Generate the artifacts and capture their public interface with `kbv contract capture`. Construction and repair do not require a prior freeze. After the three contract relationships pass, prepare the task metadata and designated audit corpora and freeze the stable release/evaluation snapshot. Frozen public domains, signatures and glue remain protected. `kbv eval prepare` supplies draft mappings only for the six development pilots; other families require explicit mappings and independent controls. Capture and preparation are recorded construction actions and do not approve the interface. The constructor validates these files; capture establishes stability, not task fidelity. Adding them to an already frozen entry requires the normal human change request.

**Construction trials.** A measured construction run of one entry is a *trial* (`harness/kbv/trials.py`). The operator opens it with `kbv trial start <id> --trial T --model M --agent A` and closes it with `kbv trial end <id> --tokens N --human-minutes M --interventions K --notes "..."`. While it is open:
- every stage command on the entry (`sem-check`, `spec-check`, `verify-entry`, `test`, `mutate`, `v1`, `freeze`, `accept`, `review request`, `review record`), and every `kbv lint`, `kbv verify` or `kbv build` on the entry's files, appends an attempt to `attempts/<T>.jsonl`: the stage, its result, the hash of the files that stage lets the constructor edit (the candidate), a digest of the diagnostic (from stdout, stderr and any error), and the time. Checks run outside `kbv` are not recorded, and the skill forbids them in a trial;
- `kbv contract` and `kbv eval prepare` also record attempts and enforce their stage budgets; freeze attempts bind task metadata, the contract and both named corpora when present;
- the harness checks the budgets below *before* each stage command; a refused stage exits 3 and is logged as `budget-exhausted` (the constructor stops and reports).

`kbv trial report [--json]` summarises every trial: attempts per stage, wall time, and the costs recorded at the end. Only the harness writes `attempts/`.

**Budgets** (defaults; changed only by updating this document and `kbv.toml`; the first two are enforced by the harness in a trial):
- ≤ 12 repair attempts per stage;
- stop after 3 attempts with an unchanged (candidate hash, diagnostic) pair;
- Verus `rlimit` ≤ 50 per function and ≤ 20 min per kernel;
- ≤ 4 h agent wall time per entry.

Recalibrate construction budgets prospectively on reserved development tasks and harder families ([research evaluation](09-evaluation.md)). Evaluation trajectory budgets are separate.

**Change request (spec after freeze).**
1. The agent writes a change request: the reason, a counterexample and the proposed diff.
2. The agent re-runs `kbv spec-check`. It records SPECDIFF of the new `spec.rs` against the frozen one (docs/07 §2, V3).
3. A human reviewer compares the old and new spec and signs the request with `Reason:`, `Approved-by:` and `Date:` lines.
4. `kbv freeze <id> --change-request FILE` records the change in `FROZEN.sha256` (`history`), with the SPECDIFF verdict.
   - If SPECDIFF did not prove the new spec **not weaker** (A1 ∧ B1), freeze refuses unless the approver adds `Weaker-accepted: <reason>`. A weakening is therefore always a named human decision.

All dependent evidence becomes stale automatically through the source hashes.

## 4. Human involvement (measured)

- **Reviews.** A human may perform the single semantics review (`kind = human`) or sign section 10 (checklist 05-entry-format §5, target ≤ 20 min per entry). For the study, a human second review covers a 20 % stratified sample of the agent-reviewed entries; disagreements are logged.
- **Change-request approval.**
- **Model and lint review.** External, once (04 §8).
- **Nothing else.** Humans do *not* write kernels or proofs in the measured runs. Where they do (e.g. seeding family lemma libraries), it is logged as *seed effort* and reported separately.

## 5. Diagnosis table (in the skill)

| Symptom | Likely cause | Allowed repair | Forbidden shortcut |
|---|---|---|---|
| V2a mismatch (exact-integer probe) | Wrong axis, layout, padding, keepdim or default | Fix `spec.rs`/`ref_exec.rs` (S2) or `semantics.md` (S1) | Changing the suite |
| V2b special-value mismatch | Wrong NaN, ±0 or tie rule | Fix the spec's special-value clause | Excluding special values from the domain without a recorded decision |
| V2b tolerance exceeded only at the original reduction length | Accumulation error in the declared order | Measure admissible alternatives, then declare and prove the selected order; follow the frozen-change procedure if applicable | Relaxing the tolerance; dropping the case |
| GPU bitwise mismatch vs `ref_exec` | Kernel bug, or the kernel uses a different order than declared | Fix the kernel, or declare the order it actually uses (must be in `OrderLib`) | Adding an order to `OrderLib` from inside a task |
| `start` precondition fails | Plan invalid: race, bounds, undefined read, output overlap | Fix the plan or the algorithm | Weakening the plan by removing reads or writes the code performs (the tokens will fail) |
| `sync_threads` precondition fails | A planned write is missing or has the wrong value | Fix the code or the value plan | — |
| Lint L4 | Barrier or early exit under thread-varying control | Restructure so all threads reach the barrier; move the branch inside a phase | — |
| Lint L1 | A trust escape | Remove it | Any `assume`/`admit`/`external_body` in a task file |
| Proof timeout | Nonlinear index arithmetic | Add lemmas; split functions; use family lemma libraries | Raising `rlimit` above the budget |
| V1 failure but bitwise pass | Tolerance vs reference (e.g. K = 524288), TF32 in the reference, or spec semantics differing from the runtime reference | Investigate; record a `REFERENCE-NUMERICS` note; **do not change the tolerance** | Relaxing `atol`/`rtol` |

## 6. Family lemma libraries (shared, verified, versioned; not trusted)

| Library | Contents |
|---|---|
| `idx` | Row-major index linearisation and bounds (u64); div/mod decomposition; grid-stride ownership disjointness and coverage (crate `lib/kbv_idx`: `thread_per_output`, `idx3`, `lemma_idx2_bounds`, `lemma_split2`/`lemma_join2`, `lemma_split3`/`lemma_join3`) |
| `orders` | `OrderLib` (`Linear`, `Tree`, `TwoLevel`, `Blocked`, `Chunked`) + Theorem 2, the declared-order relation `in_order` and its decision `check_in_order`, allocation-free reducers for every order (crate `lib/kbv_orders`) |
| `conv` | Output-size formulas; the gather form of standard, strided, dilated, grouped and transposed conv (scatter-to-gather lemma: `o = i·s − p + k·d` ⇔ `(o + p − k·d) mod s == 0 ∧ i = (o + p − k·d)/s`) (crate `lib/kbv_conv`: `taps`, `lemma_tap_iff`, `convt_out_len`, `convt1d_ok`/`check_convt1d`) |
| `pool` | Window bounds; −inf padding semantics; `count_include_pad` divisors (crate `lib/kbv_pool`: `out_dim`, `lemma_window_offset`, `pool2d_ok`/`check_pool2d`) |
| `plans` | Standard plans with their validity lemmas proved once (crate `lib/kbv_plans`): the strided-tree block reduce `tree_plan(k, leaf)` generic in its leaves (`lemma_tree_plan_valid`; `lemma_tree_plan_value`: the published value is `tree` of the leaves; `lemma_twolevel_plan_value`: with the `TwoLevel` partials as leaves it is `reduce(TwoLevel { k }, terms)`), the grid `one_per_block`, and the tiled GEMM stages `gemm_plan` / `tile_grid` (load tile q in phase 2q, compute in 2q+1; `lemma_gemm_plan_valid`, `lemma_gemm_reads`, `lemma_tile_grid`). The block-reduce templates use them |

Each library is the crate `lib/kbv_<name>/src/lib.rs`, listed in `kbv.toml` `[libs] order` (dependency order; a client must `use` a library's dependencies before the library itself, e.g. `use kbv_orders::*;` before `use kbv_plans::*;`, or Verus 0.2026.05.05 reports `can't find crate`), verified by `kbv check`, linted like kernels, and linked into every entry crate on host and device. Evidence records the hashes of its sources, so a library change marks dependent evidence stale. Libraries are seeded by humans (recorded as seed effort) and extended by agents; every addition is verified code.

## 7. The skill files

Three skills in `.claude/skills/`, written for Claude Code / Codex-style IDE agents; they reference only `kbv` commands and repository paths. `AGENTS.md` §4 routes every agent to them.

| Skill | Actor | Covers |
|---|---|---|
| [prepare-kb-verus-entry](../.claude/skills/prepare-kb-verus-entry/SKILL.md) | Constructor | S0–S1: import, `semantics.md`, the semantics review request, answering its findings |
| [construct-kb-verus-entry](../.claude/skills/construct-kb-verus-entry/SKILL.md) | Constructor | S2–S5 after the semantics review and corrections, machine validation and `accept` |
| [review-kb-verus-entry](../.claude/skills/review-kb-verus-entry/SKILL.md) | Reviewer, in a fresh session | Semantics checklist, findings, report, `kbv review record` |

The owner hands off between constructor and reviewer (for example Claude Code and Codex) by starting the next session with the skill and the task id; `kbv status` shows what is open.

## Resource assessments and evidence regeneration

`kbv park <id> --required-bytes N --available-bytes N --reason TEXT` records a
strict original-workload memory lower bound above the named worker's assessed
capacity. The reason identifies the allocation mode; a device-only VRAM bound
does not rule out validation with CUDA managed storage and sufficient host RAM.
It sets an explicit resource park, clears claims and preserves unfinished
requirements. An entry with unfinished checks stays `IN-PROGRESS`; the resource
record itself is `INFRA-BLOCKED`. Parking is not evidence that its code would
pass. `kbv unpark <id> --reason TEXT` clears the park and leaves every normal
acceptance requirement in place. An active park always blocks acceptance.

After a TCB change, `kbv regenerate` refreshes resource assessments without
executing their known-impossible workloads, and runs all evidence stages for
other constructed entries. A changed original source requires reassessment.
When parking after a source or TCB change, stale check records become explicit
`SKIP` records with the entire prior record retained as historical data. They
state that the check was not rerun and confer no claim. Unparking requires new
passing checks. Existing source files in a draft still undergo lint and proof;
device building reports missing reference/kernel sources as an unfinished draft.
An accepted entry with missing build sources fails the repository check.
For separate worker and review machines, `kbv regenerate --checks-only` runs
the evidence stages without accepting entries. Transfer the generated records
unchanged, then run `kbv accept <id>` where the immutable reviews and frozen
snapshots are available. This mode does not waive any acceptance gate; failures
still fail regeneration. Review documents and credentials need not leave their
original machine.
Add `--isolated-stages` to run each check in a fresh process, releasing CUDA
allocations and allocator caches between checks. It preserves the exact check
commands and original workloads. A failed child cannot reuse a prior passing
record; a missing, stale or inconsistent result becomes a failed check.
