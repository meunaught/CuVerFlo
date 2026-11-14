# Research roadmap

The [implementation plan](llm-eval-grader-plan.md#5-phases-and-exit-gates) defines phase deliverables and exit criteria. The [implementation status](eval/readiness.md) lists current capabilities and blockers.

## Dependencies

1. Audit task feasibility, numeric trust and contract integrity (P0-P1).
2. Validate the single-kernel layout and evaluation packs (P2-P3).
3. Validate specification grading and the six pilot keys (P4-P5).
4. Run the reserved twelve-task development study and freeze the protocol (P6).
5. Complete the corpus and final eligible-task study (P7-P8).
6. Reproduce analysis, release the artifact and complete the manuscript (P9-P10).

Benchmark authoring and grader development can run concurrently. Accepted entries require construction evidence and one independent semantics review; scored model runs additionally require the validated grader and frozen protocol.

## Resources

Measure workload memory before reserving GPUs. Estimate construction/review effort and experiment cost from the development study. Keep review queues, GPU availability, inference cost and grader cost separate.

Toolchain upgrades use `kbv g0a` and the change procedure in [AGENTS.md](../AGENTS.md). A newer release does not justify moving the pin before compatibility and GPU checks pass.
