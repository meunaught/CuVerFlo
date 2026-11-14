# AGENTS.md — the contract for anyone (human or AI) changing this repository

CuVerFlo is a public research artifact. Every change must keep its guarantees *true*. This file is the binding contract. `CLAUDE.md` imports it; other agents must read it before editing anything. The design it protects is in [`docs/`](docs/README.md).

## 1. What this repository is

A benchmark of KernelBench Level-1 tasks. Each task becomes an entry containing:
- the verbatim PyTorch program;
- a validated Verus specification;
- a **single-source** Rust GPU kernel, which Verus verifies against a small trusted GPU model (`gpu_model/`) and which is compiled from the *same files* to PTX;
- evidence produced by the harness (`kbv`).

What an entry may claim is defined in [docs/02-requirements-and-claims.md](docs/02-requirements-and-claims.md).

## 2. Non-negotiable rules

Each rule is checked by `kbv check` or by review. Violating one is a defect even if CI is green.

1. **Claim vocabulary.** Describe results only with the levels G0, G1, G2, G2E and G3 from docs/02 §4. Never call anything "verified", "correct" or "proved" unless `kbv` recorded it (status `ACCEPTED` or a passing check). Never claim bit-equality with PyTorch, a proved tolerance against PyTorch, or performance.
2. **Executed = verified.** Device code is built only by `kbv build`, from the verified sources, with the toolchain pinned in `kbv.toml`. Never hand-write or hand-edit PTX. Never put device logic in the entry glue beyond what lint L2 allows (see the template in `templates/kernels/`). Never add `#[cfg]`-dependent code inside `verus!`.
3. **The trusted base is closed.** The files listed in `TCB.toml` form the trusted computing base (TCB): `gpu_model/`, `lint/`, `harness/kbv/`, `toolchain/patches/`, and the test suites `tests/model/`, `tests/lint/`, `tests/gpu/` and `tests/harness/` (weakening a test weakens the TCB). Change them only in a dedicated *TCB change* (§5). Never change them in the same commit as entry work, and never to make an entry pass.
4. **No trust escapes in task code.** Entry and library code must not contain `assume`, `admit`, `Tracked::assume_new`, `external_body`, `external`, `uninterp`, `axiom`, `assume_specification`, `unsafe`, `cfg`/`cfg_attr`, `extern crate`, or `#[verifier::…]` attributes other than those the lint allows. Lint L1 enforces this.

   Do not use Verus's `--no-cheating` as the gate: it also rejects the trusted items of the imported model.
5. **Frozen specs stay frozen.** After `kbv freeze`, an entry's `spec/`, test suites and tolerances change only through a change request (docs/06 §3):
   - a SPECDIFF comparison showing the new spec is not weaker;
   - human approval;
   - re-running every dependent check.

   Never relax a tolerance, delete or skip a test, or narrow a precondition to make something pass.
6. **Evidence is generated, never written.** Only `kbv` writes `entries/*/evidence/`, `entries/*/attempts/`, `entries/*/reviews/`, `manifest.toml`, `FROZEN.sha256` and `ledger.csv`.
   - The semantics review records who reviewed. An agent reviews as `kind = agent` under its own name, never as a human or on a human's behalf.
   - Never fabricate, edit, round or paraphrase results.
   - Report a skipped or failed check as skipped or failed.
   - A proof failure is not a counterexample.
   - A passing test is not a proof.
7. **Faithful semantics.** A spec states what the PyTorch operator computes, with its defaults, parameters and state (docs/03).
   - Preconditions come only from the task's own inputs or documented semantics.
   - Never reinterpret a task to make it easier.
   - Never replace floating point with integers.
8. **Every task stays in the ledger.** An unfinished task keeps an explicit status (docs/02 §5). Never delete or hide a task to improve numbers.
9. **Reproducible from a clean clone.**
   - No absolute or machine-specific paths.
   - All versions are pinned in `kbv.toml`.
   - Tools are fetched by `kbv toolchain fetch` into `.tools/`.
   - All build outputs go under `build/`.
   - Never commit build outputs, downloaded toolchains or secrets.
10. **Docs match code.** A change to behaviour described in `docs/` updates that document in the same commit. Current decisions live in [docs/01-overview.md](docs/01-overview.md) §4. Update them there, and do not keep a history of superseded decisions in `docs/`: git is the history.

## 3. Quality gate: run before every commit

```bash
pip install -e ".[test]"  # once; installs `kbv`, pytest and NumPy
python -m kbv check       # everything below that the machine can run (`kbv check` is equivalent)
```

`kbv check` runs the following:
- the harness unit tests;
- the lint self-tests;
- the TCB hash check;
- the model regression suite: every positive case verifies, and every negative case is rejected *at its labelled check*;
- verification of every library and entry;
- the device build and PTX scan, when the Rust toolchain is present;
- the GPU tests (`tests/gpu/`), when a CUDA GPU is present.

It prints what it skipped and why, and exits non-zero on any failure. Check that exit status itself: never judge the gate from a piped or truncated log (`kbv check | tail` hides failures). CI (`.github/workflows/ci.yml`) runs the same checks on Linux with `--require-all`, so any skip other than the GPU step fails. CI has no GPU. Anyone changing a kernel, the model or the GPU runner must also run `python -m kbv check --require-gpu` on a GPU machine and state the GPU in the commit body. **Never commit with a failing check, and never disable a check to get green.**

## 4. How to do common work

| Task | How |
|---|---|
| Start an entry, or write or repair its semantics | Follow [.claude/skills/prepare-kb-verus-entry/SKILL.md](.claude/skills/prepare-kb-verus-entry/SKILL.md): import, `semantics.md`, then request the semantics review |
| Continue an entry after its semantics are reviewed and corrected | Follow [.claude/skills/construct-kb-verus-entry/SKILL.md](.claude/skills/construct-kb-verus-entry/SKILL.md) stage by stage. It lists the files you may edit at each stage, and ends with machine-gated acceptance |
| Review an entry (the single semantics review) | Follow [.claude/skills/review-kb-verus-entry/SKILL.md](.claude/skills/review-kb-verus-entry/SKILL.md) in a fresh session. Never review an entry you built, and record the review as `kind = agent` under your own name (docs/06 §2.1) |
| Add shared lemmas (`lib/`) | Verified code only; no trust escapes; add a use in a test or entry; `kbv check` |
| Change the TCB | §5 |
| Upgrade Verus or Rust | Change `kbv.toml` only; run `kbv check` and the GPU tests; re-accept entries (the TCB version changes) |
| Fix a doc | Keep it consistent with the code and the other docs; no history in docs |

## 5. TCB change procedure

1. State the reason in the commit body: the bug found, or the feature required, with the failing case.
2. Add a regression case that fails before the change and behaves as intended after it:
   - a new invalid client, rejected at a labelled check; or
   - a new positive case.
3. Update `TCB.toml` (`kbv tcb-update`), plus [docs/04-trusted-model.md](docs/04-trusted-model.md) if the API or rules changed.
4. Evidence records the hash of `TCB.toml`, so every entry's evidence is now stale: run `kbv regenerate` on a GPU machine and commit the regenerated evidence (subject `entry(all): regenerate evidence after TCB change`) right after the TCB commit. Push both together; `kbv check` fails in between. Accepted entries are re-accepted by the same command, or become `IN-PROGRESS`/`INFRA-BLOCKED` with the reason listed.
5. A TCB change is its own commit. The subject is prefixed `tcb:`.

## 6. Commits

- **One concern per commit.** The subject is imperative and at most 72 characters.
- **The body** says what changed and which checks were run.
- **Push** directly to `main` only with `kbv check` green.
- **Prefixes:** `tcb:` for TCB changes, `entry(L1-NNN):` for entry work, `docs:`, `harness:`, `lib:`, `ci:`.

## 7. When stuck

- Stop and report. Do not work around a trusted component, a frozen spec or a failing check.
- Write down what failed, what you tried, and what decision is needed.
- If a trusted component looks wrong, report it as a possible TCB defect. Include a minimal client that shows the problem.
