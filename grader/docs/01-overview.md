# Overview

## 1. Goal

Build CuVerFlo: a corpus and reproducible harness for evaluating LLM generation of specifications, Rust GPU implementations and proofs for all 100 KernelBench Level-1 tasks.

The target is one reference GPU kernel per task, with a reviewed specification, independent executable oracle and harness-generated evidence. Corpus construction and model evaluation are separate workflows. All generation stages belong to one paper.

## 2. Research question and scope

Measure what models can establish about tensor semantics and GPU implementations under a documented programming interface, explicit f32 contracts and a fixed resource budget. Report independent specification fidelity, kernel obligations, execution outcomes and unresolved checks.

Framework dependencies are part of the task definition. Fixed ownership/launch scaffolds constrain the capability being measured. The project does not claim unrestricted parallel algorithm discovery, performance, or a proved tolerance relative to PyTorch.

Compare the artifact's scope, guarantees and assumptions with primary sources listed in [research evaluation](09-evaluation.md).

## 3. Entry and implementation status

An entry contains the original program/provenance, semantics record, frozen specification, executable reference, GPU implementation and evidence. Claim definitions remain in [02](02-requirements-and-claims.md).

Entry acceptance is recorded in `ledger.csv` and the generated manifests. Evaluation runs generated Rust files through the construction harness in temporary workspaces. See [implementation status](eval/readiness.md) for remaining coverage limitations.

## 4. Current decisions

These decisions govern new work. Implement behavior changes with the associated documentation, TCB procedure and generated evidence; do not use a design decision to bypass existing acceptance gates.

| ID | Decision | Details |
|---|---|---|
| D1 | **Single source, pinned backend.** Device builds use the checked source files and pinned rustc nvptx target through kbv build. No additional backend in this paper. | [04](04-trusted-model.md), toolchain/ |
| D2 | **Concurrency protection stays.** Keep capability/phase rules, plan validity obligations and L3/L4 barrier-site/plan uniformity checks. Retain shared-memory regression coverage. Removing second benchmark kernels does not remove the trusted model's tests. | [04](04-trusted-model.md), plan P2 |
| D3 | **Explicit numerics.** Preserve feq, declared admissible orders and arithmetic precision, explicit output conversions, bit-exact selection semantics and the pinned transcendental policy. Native basic operators use Verus's spec operators through the trusted kfloat receipt axioms; frozen references may retain the verified compatibility wrappers. Other bindings and residual assumptions remain explicit. No proved PyTorch tolerance. | [03](03-semantics.md), plan P1 |
| D4 | **Construction and validation.** CUDA PyTorch at the pinned version/build is the empirical fidelity target. All GPU execution runs on the GPU worker; the independent CPU executable reference replays the declared graph, not PyTorch CPU dispatch. Generate the artifacts from corrected semantics and check the three reference/spec/kernel relationships. Freeze stable artifacts for release and evaluation. V1 uses the pinned evaluator with the recorded, generic discrete-input dtype correction (07 V1); no workload or tolerance changes. Framework validation uses pinned, bounded CUDA managed storage when host backing is needed, with allocator evidence and no performance claim (07 V1). V2 retains the original nondeterministic CUDA backend state and also exercises deterministic counterparts and documented exact whole-output convolution task relations; selected kernel postconditions remain exact and imply those task relations. Original V1 defaults and tolerances remain required. Preserve V1/V2/V3, one independent semantics review with constructor-owned corrections, and the required stratified human second-review sample. Agent reviews identify the agent and cannot stand in for human approval. | [06](06-construction-workflow.md), [07](07-validation.md) |
| D5 | **Faithful domain/state.** The declared task domain contains the original workload and includes documented parameters/state. Executable limits are explicit; stress results are extension evidence. | [03](03-semantics.md) |
| D6 | **Controlled construction.** The harness owns verdicts and generated records. Frozen changes follow the existing change-request/comparison/human-approval process. | [06](06-construction-workflow.md), AGENTS.md |
| D7 | **Related-work comparisons.** Compare actual guarantees, scope and assumptions using primary sources. | [09](09-evaluation.md) |
| D8 | **Toolchain pin.** Keep the version in kbv.toml until a candidate passes the compatibility, device and GPU gates. An available newer version is not itself a reason to upgrade. | kbv.toml, plan P1 |
| D9 | **One study.** Specification, implementation and proof generation use the same corpus and evaluation protocol. | plan P10 |
| D10 | **One reference GPU kernel per task.** The canonical layout is `kernel/kernel.rs`; the harness rejects additional active kernels. Cooperative programs under `tests/gpu/concurrency/` are regression fixtures. The CPU oracle remains independent. | plan P2 |
| D11 | **Required study scope.** Seven conditions: PyTorch to spec.rs, kernel.rs, or end-to-end; semantics to the same three outputs; supplied spec to kernel + proof. No separate proof-only or sequential-generation experiment. | plan sections 3-4 |
| D12 | **Independent submission grading.** Models never author their scoring oracle. Export only allowed context; reconstruct/verify submissions in separate native workspaces using the pinned construction toolchain. Report formal fidelity, empirical fidelity and UNKNOWN separately. | plan P3-P5 |
| D13 | **Investment gates and splits.** Close six pilots, then twelve declared development tasks before bulk construction. Keep all 100 ledger rows and disclose achieved/eligible coverage. Freeze the protocol before final test runs. | plan P6-P8 |
| D14 | **`kfloat` port set.** Port the 30 tasks of the structural subset to Rust's plain f32 operators on the `kfloat` branch. Every task stays in the ledger. | [08](08-coverage.md) §3 |

## 5. Open engineering questions

- Reliable f32 specification-predicate execution and formal-comparison coverage.
- Contract/name-resolution integrity for outside submissions.
- Toolchain/numerical-model compatibility and adequate original-workload GPU access.
- Review effort and feasibility across all task families.
- Reproducible budgets and contamination controls.
- Whether measured results support a substantive contribution beyond a language port.

The [implementation plan](llm-eval-grader-plan.md) assigns exit criteria and dependencies to this work.
