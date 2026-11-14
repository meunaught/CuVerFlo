# Research evaluation and paper scope

The [implementation plan](llm-eval-grader-plan.md) defines the study conditions, development split, resource gates and analysis requirements.

## 1. Contribution

Evaluate specification, implementation and proof generation for tensor/GPU programs under explicit numerical contracts and a controlled Rust/Verus environment. The corpus, independent specification grader, GPU checker and protocol form one artifact.

The corpus contains one reference GPU kernel per task. Specification, implementation and proof generation are evaluated in the same study.

The candidate contributions are:
- a reproducible task/environment definition with transparent assistance and trust assumptions;
- independent evaluation of specification fidelity, implementation obligations and execution evidence;
- an empirical study of model capability, failure modes and cost, supported by accepted answer keys.

Construction and model-evaluation results are reported separately.

## 2. Research questions

| RQ | Question | Evidence |
|---|---|---|
| RQ1 | What coverage is achieved, with which guarantees and construction/review effort? | All 100 ledger rows, accepted counts, G-levels and family breakdown |
| RQ2 | How faithfully do models specify task domains and output relations? | E1-S/E2-S and E1-E/E2-E formal relations, four empirical audit buckets, witnesses and UNKNOWN |
| RQ3 | How well do models produce kernels/proofs from each input and output condition? | E1-K/E2-K/E1-E/E2-E/E3; component outcomes from the same submissions |
| RQ4 | How do supplied task descriptions and context affect outcomes? | Matched E1/E2 output modes and E3; optional A0/A1 context ablation; explicit scaffold/helper disclosure |
| RQ5 | What does each checker establish or miss? | Independently witnessed faults, valid alternatives, unresolved outcomes, grader anomalies |
| RQ6 | What does successful generation cost? | Independent trajectories, token/tool/verifier/GPU time, infrastructure retries and monetary cost |

Aggregate track differences alone are not causal attribution. Failed proof search is not a counterexample. Mutation proof rejection alone does not establish a faulty executable.

## 3. Required protocol

Use seven conditions over the final eligible untouched set: E1-S/E1-K/E1-E from PyTorch, E2-S/E2-K/E2-E from semantics, and E3 from a supplied specification to kernel + proof. S means spec.rs only, K means kernel.rs without a separate generated spec.rs, and E means end-to-end spec.rs + kernel.rs + proof. These suffixes are output modes, not optional artifacts chosen by the model. No standalone proof-only or sequential-generation experiment is required. The plan defines inputs, grading, split, repetitions, budgets and investment gates.

For E1-E/E2-E, report formally related joint success separately from empirically spec-validated joint success. Score E1-S/E2-S on specification fidelity and E1-K/E2-K/E3 on kernel/proof outcomes; unrequested artifacts are not applicable, not failures. Preserve UNKNOWN and infrastructure outcomes. Use task-micro/family-macro summaries and uncertainty reflecting repeated runs and related tasks.

No model writes adapter/oracle files. Interfaces and launch scaffolds are fixed and documented. Model-visible dependencies are allowlisted; public source availability remains a contamination limitation.

## 4. Related work and threats

Compare task scope, numerical guarantees, execution correspondence, assistance and checker evidence using primary sources:

- [KuiperBench](https://mtzguido.github.io/pubs/kuiperbench.pdf) and [Kuiper](https://mtzguido.github.io/pubs/kuiper-pldi26.pdf)
- [ProofWright](https://arxiv.org/abs/2511.12294)
- [VeriContest](https://arxiv.org/abs/2605.08553)
- [Verus-SpecGym](https://arxiv.org/abs/2605.26457)
- [Vero](https://arxiv.org/abs/2608.13522)
- [KernelBench-Verified](https://arxiv.org/abs/2607.16241)
- [Measuring the Checker](https://arxiv.org/abs/2609.22220)

Check source versions before manuscript claims. Success rates from different task sets, interfaces or guarantees are not directly comparable.

Required limitations include trusted model/compiler/hardware assumptions, incomplete spec equivalence, finite empirical auditing, public tasks, correlated families, scaffold constraints, computational helpers, GPU availability and reviewer dependence.

## 5. Reproducibility

Generate paper tables from frozen records with versioned scripts. Link each table to its source records, record exact eligible denominators, and provide CPU/GPU replay instructions with measured resource costs. Release source, TCB, packs and data checksums in a versioned archive. Independently reproduce representative results before release.
