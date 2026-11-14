# Requirements, scope and claims

These requirements are binding for implementation. Changing one needs a recorded decision in [01-overview.md](01-overview.md) §4.

## 1. The product

**CuVerFlo** is a benchmark and its construction method. Each entry covers one KernelBench Level 1 task, pinned at commit `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, and contains:

1. the original PyTorch program, byte-identical, with provenance;
2. a reviewed semantics record;
3. a frozen Verus task specification plus a verified executable reference;
4. a **single-source** Rust GPU kernel, verified by Verus against the frozen trusted model `gpu_model` and compiled from the same file to PTX by the Verus toolchain's rustc;
5. harness-generated evidence;
6. a manifest stating what is proved, tested and trusted.

Around the dataset there are four more deliverables:
- the construction skill and harness;
- the trusted model with its regression suite and soundness argument;
- seven LLM evaluation conditions covering specification, kernel/proof and end-to-end generation ([submission API](eval/api.md));
- an empirical study.

## 2. Requirements

`M` = mandatory for a release entry; `D` = desirable.

| ID | P | Requirement | Acceptance evidence |
|---|---|---|---|
| R1 | M | Original source verbatim; commit, path, SHA-256 and licence pinned | `PROVENANCE.toml`; the harness re-hashes it |
| R2 | M | All 100 L1 IDs appear in the ledger, each with exactly one status | `ledger.csv`; no silent drops |
| R3 | M | Semantics = the pinned CUDA PyTorch **operator** over a declared *proved domain* that contains the *original workload*; original dtype (fp32; integer labels and bool masks where the task has them); module parameters and state included | `semantics.md` reviewed; V1 + V2 checks (07-validation) |
| R4 | M | Executed = verified: device code is compiled from the verified files with the pinned toolchain; the gap is only the listed TCB | `build.lock`; PTX hash; lint L2 on glue |
| R5 | M | Functional correctness proved at the declared numeric level (G2 or G2E, 03-semantics §3) | Verus log; the spec hash is unchanged since freeze |
| R6 | M | Concurrency properties C1–C6 (03-semantics §5) proved or lint-established, whichever applies | Verus log + lint PASS |
| R7 | M | Executable domain explicit: index width, allocation sizes, grid and block limits, shared-memory size | Kernel preconditions + glue runtime checks |
| R8 | M | No task-local trust: none of the forbidden constructs listed in 04-trusted-model §5 | Lint L1 PASS; model hash matches the frozen one |
| R9 | M | Spec validated by V1 (original workload), V2 (semantic diagnostics) and V3 (formal relations), and reviewed with a checklist by one reviewer independent of the constructor (another agent in a fresh session, or a human; the record states which), once before construction; the constructor fixes valid findings without rereview | `evidence/*.json`; `reviews/` |
| R10 | M | Anti-weakening: validated specs, suites, tolerances and harness are frozen for release and evaluation; subsequent changes need a change request, a SPECDIFF not-weaker check and human approval | Change log; SPECDIFF output |
| R11 | M | Every attempt kept (patches, diagnostics, cost, human minutes) | `attempts/` |
| R12 | M | Clean replay from the released artifact on a second machine (proof replay on CPU; GPU replay on an sm_80+ worker) | Replay log |
| R13 | M | Headline claims use only the vocabulary of §4 | Paper check |
| R14 | M | One active reference GPU implementation per task; no separate kernel tiers. The CPU oracle and model regression fixtures remain. The repository contains only the active architecture; Git retains prior versions | Canonical entry layout; harness rejects alternative kernels and records acceptance state |
| R15 | D | G3 numeric error bounds for sum/dot families, under trusted standard-model axioms | Separate claim field |
| R16 | D | Second GPU architecture replay | Replay log |

## 3. Scope

**In scope:**
- fp32 forward computation, including task-defined integer selection outputs and explicitly stated internal precision, with module state when the task has it (#33 running statistics);
- symbolic shapes with an explicit executable domain;
- one GPU;
- deterministic launch sequences.

**Out of scope for v1:**
- backward/autograd;
- atomics;
- warp shuffles and votes;
- tensor cores / `mma`;
- asynchronous copies;
- cross-block cooperation within one launch;
- streams other than one ordered stream;
- fp16/bf16;
- Levels 2 and 3;
- performance claims (performance is *reported*, never *claimed*).

A kernel that needs an out-of-scope feature gets status `UNSUPPORTED(feature)`. The feature is never erased.

## 4. Claim vocabulary (the only words a release or the paper may use)

| Level | Name | Exact meaning |
|---|---|---|
| G0 | **Tested** | The kernel passes the pinned KernelBench evaluator with the recorded discrete-input dtype correction (docs/07 V1) (`allclose(ref, cand, atol = rtol = 1e-4)`, argument order preserved) at the original shape on a named GPU, for ≥ 5 seeds. It also passes V2 |
| G1 | **Safe** | C1–C6 hold for every input in the executable domain, relative to the TCB |
| G2 | **Order-exact** | Every output equals (modulo NaN sign/payload) the task's declared arithmetic graph, at its stated IEEE round-to-nearest precision and with explicit conversions. Each reduction node uses a uniform named admissible order from the verified order library. Every library order equals the reduction's reference formula in every commutative monoid or semiring (algebraic correctness) |
| G2E | **Bit-exact** | For comparison/selection families (ReLU, HardTanh, max/min, pooling-max, argmax/argmin, masks), every output equals the spec *bitwise*, NaN payloads included where the operation only moves bits |
| G3 | **Bounded** (optional) | \|out − exact real result\| ≤ stated bound, for finite inputs without overflow, under trusted per-operation rounding axioms |

**Not claimed, anywhere:**
- bit-equality with PyTorch;
- a proved tolerance relative to PyTorch (that would need a reference error bound too);
- accuracy of transcendental functions beyond the documented property of the pinned implementation;
- performance.

The headline summary for an entry reads, for example: *"G1+G2, validated (V1–V3), trusted base = TCB v1.0"*.

## 5. Entry statuses

| Status | Meaning |
|---|---|
| `NOT-STARTED` | In the ledger, not yet imported |
| `IN-PROGRESS` (+ stage S1–S5) | Imported; the manifest records the current stage |
| `ACCEPTED(G1+G2 \| G1+G2E [+G3])` | Released entry |
| `TESTED-ONLY` | G0 only |
| `SAFE-ONLY` | G1 without G2 |
| `BLOCKED-SEMANTICS` | Semantics not yet agreed |
| `SPEC-NONCONFORMANT` | The spec fails V2 |
| `UNSUPPORTED(feature)` | Needs an out-of-scope feature |
| `BUDGET-EXHAUSTED` | Stopped at the attempt budget |
| `INFRA-BLOCKED` | Blocked by infrastructure |
| `QUARANTINED` | A dependency changed after acceptance |

## 6. Human roles

- **Semantics reviewer (optional):** a human may perform the semantics review or sign section 10 (docs/06 §2.1). For the study, a human second review covers a 20 % sample of the agent-reviewed entries.
- **Model reviewer:** external, once, before model freeze.
- **Change-request approver.**

All human minutes are logged.
