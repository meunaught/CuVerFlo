# Entry format and evaluation interface

## 1. One directory and one GPU kernel per task

```text
entries/L1-NNN-name/
  provenance/reference.py        verbatim pinned KernelBench program
  provenance/PROVENANCE.toml     source commit/path/hashes/license
  semantics.md                   independently reviewed task interpretation
  spec/spec.rs                   pre/post and implementation-independent helpers
  spec/ref_exec.rs               verified CPU oracle and executable postcondition
  spec/FROZEN.sha256             harness-owned freeze and change-request history
  kernel/kernel.rs               single source verified and compiled to PTX
  kernel/contract.json           fixed public domain, signatures, imports/glue
  task.toml                      public ABI/state/domain/order/interface
  eval-hidden.json               private independent specification/GPU witnesses
  eval-smoke.json                designated public smoke witnesses
  adapter.py                     frozen construction suites, state and oracle handling
  reviews/semantics.json          single independent semantics report
  reviews/semantics/              supporting review probes and outputs
  evidence/verify.json           spec/ref/kernel/generated-caller checks and lint
  evidence/spec_check.json       V2, V3 and specification comparison
  evidence/gpu_test.json         GPU/PTX/source hashes, stress, sanitizer, exhaustive
  evidence/mutation.json         mutant outcomes; every surviving program mutant fails
  evidence/v1_original.json      original workload and CUDA semantic checks
  manifest.toml                  harness-owned status/stage/G-claims/open items
```

Only `kernel/kernel.rs` is an active GPU reference. Alternative `kernel_*.*` files are rejected. The CPU oracle remains independent of the kernel. Shared-memory regression programs live under `tests/gpu/concurrency/`, covered by TCB hashes.

Every evidence stage binds relevant sources, libraries and TCB hashes. Kernel-dependent evidence also binds the public scaffold. The semantics report records the reviewed draft; constructor corrections need no rereview. Spec-check binds the corrected semantics. A freeze includes the semantics, spec, reference, adapter and, when present, task metadata, scaffold and both audit corpora. Introducing these fields to a frozen pilot requires the normal named-human change request. No existing freeze is silently rewritten.

Only kbv writes manifests, evidence, freezes, reviews and construction trials. Evaluation reads those files and writes its own packs, snapshots, logs, PTX and results under `build/eval/`.

## 2. Manifest

The manifest has `[task]`, `[status]`, `[review]` and, on acceptance, `[tcb]` sections. Status uses [02](02-requirements-and-claims.md). Claims contain recorded G-levels only.

An unfinished task stays in the all-100 ledger with every unmet requirement listed. A missing, failing, stale or infrastructure-blocked requirement prevents ACCEPTED. Capture, compilation, test agreement and review are distinct events.

## 3. Reference examples

L1-047 fixes axis 1 and keepdim on row-major `[d0,d1,d2]`. The task relation takes an order parameter; its current kernel uses a thread-per-output Linear loop. The cooperative block-reduce program is a concurrency regression, checked against the CPU oracle in its own TwoLevel order.

L1-019 states exact output bits: negative nonzero non-NaN inputs become positive zero; other inputs retain their bits, including negative zero and NaN payloads. Its current kernel assigns one element to each launched thread and requires the grid to cover the input. It has no grid-stride loop. The original workload requires adequate GPU memory. An exhaustive encoding sweep is empirical evidence; record actual hardware, chunking and duration rather than promising runtime.

These descriptions do not assign claims to unaccepted keys. Entry evidence and status determine publishable guarantees.

## 4. task.toml schema 1

Required fields are `schema`, `task_id`, `[interface]`, `[abi]`, `[state]`, `[orders]`, `[checks]` and `[audit]`.

`interface.conditions` lists all seven conditions. State explicitly describes parameters/buffers and stateless tasks. ABI records the PTX entrypoint, ordered arguments, scalars, input/output names, dtype/size expressions, fixed block/grid and shared-memory bytes. Size expressions admit only bounded integer arithmetic and two-argument min/max. Required checks are contract, proof, build, PTX, GPU and sanitizer. Audit paths name public and private corpora inside the entry.

`kbv eval prepare N` creates draft pilot metadata/witnesses after replaying reference proofs and checking CPU-oracle/predicate correspondence. It does not review, freeze or accept an entry. Other families need an explicit mapping and independent controls. See [API](eval/api.md), [predicate fragment](eval/predicate-fragment.md) and [protocol](eval/protocol.md).

## 5. Semantics review

Review defaults, dtypes, shapes/layouts, task-derived preconditions, parameters/state, special values/ties, numeric orders, original/proved/executable/stress domains and oracle blind spots. Record actual reviewer kind and identity through `kbv review`. Constructors must fix valid findings; their corrections are not independently approved. Acceptance remains machine-gated.
