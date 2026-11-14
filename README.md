# CuVerFlo

An agentic harness for generating formally verified Rust CUDA kernels: a coding agent writes a Rust
kernel and a Verus proof that it meets a task's specification, and every answer is graded by the
same pipeline. This release is work in progress; it contains the code needed to rerun the pipeline.

| directory     | paper term  | contents |
|---------------|-------------|----------|
| `benchmark/`  | benchmark   | 30 KernelBench Level 1 tasks: PyTorch program, frozen Verus specification, verified oracle, kernel scaffold, interface, test cases |
| `proof-base/` | proof base  | `gpu_model/`: `kfloat` (trusted float axioms) and `klaunch` (GPU execution model); `lib/`: verified proof libraries |
| `grader/`     | grader      | `bench`, the grading stages, the anti-cheat lint, the PTX scan, controls and tests of the proof base and the grader |
| `agent-loop/` | agent loop  | the sandbox an agent works in, the task pack it receives, and the verifier it calls |

## Requirements

- CPU tier (proofs, lint, PTX scan): Linux x86-64 or macOS arm64; rustup; Python 3.12 with numpy and pytest.
- GPU tier (differential test, sanitizer, benchmark tests): Linux x86-64, an NVIDIA GPU with a CUDA 13.0
  driver (580 or later), PyTorch 2.14.0+cu130, and 48 GiB of available host memory for the KernelBench
  and KernelBench-Verified stages.
- Agent loop: Docker, and a sign-in for each agent program you run.

Set `KBV_PYTHON` if `python3` is not the Python with these packages.

## Quick start (CPU)

    grader/bench setup        # fetches the pinned Verus and Rust toolchain into grader/.tools, checksum-checked
    grader/bench check        # trusted files, unit tests, model cases, rounding axioms, all 30 specifications and oracles

`bench check` takes about 2 minutes on a laptop once the tools are fetched. `bench setup --gpu` also
fetches compute-sanitizer and the KernelBench sources.

## Grading a kernel

    grader/bench grade 19 grader/controls/positive/L1-019-relu/kernel.rs --out record.json
    grader/bench grade 19 my_kernel.rs --tier cpu      # stages 1-3 of the paper only, no GPU

| paper stage | code stage | record key | checks |
|---|---|---|---|
| —   | 1 | `intake` | exactly one `kernel.rs`, UTF-8, at most 1 MiB |
| 1 anti-cheat lint | 2 | `lint`, `contract`, `reconstruction`, `order` | no trust escape, unmodified specification and scaffold, a permitted summation order |
| 2 Verus | 3 | `proof` | Verus with the proof base, against the frozen specification |
| 3 PTX scan | 4 | `build`, `ptx` | the same source compiled by the pinned `rustc` for `nvptx64`; the PTX scan |
| 4 differential test | 5 | `gpu` | output on the GPU against the verified oracle |
| 5 sanitizer | 6 | `sanitizer` | compute-sanitizer memcheck, racecheck, synccheck, initcheck |
| 6 KernelBench | 7 | `kernelbench` | KernelBench's evaluator on the original workload |
| 7 KernelBench-Verified | 8 | `scaled` | KernelBench-Verified's four hidden inputs |

A kernel is *verified* when paper stages 1–3 pass, and *confirmed* when stages 1–5 pass; the record's
`credit` field is *confirmed*. Stages 4–8 of the code also run when the proof fails, but not when the
lint fails. `bench grade-many <list>` grades many answers in one workspace.

## Checking the proof base and the grader

    grader/bench inventory          # every axiom, binding and uninterpreted function of the proof base
    grader/bench kfloat-cases       # the rounding axioms at boundary inputs, and their mutants
    grader/bench model-cases        # klaunch regression cases
    grader/bench ptx-cases          # the PTX-scan controls
    grader/bench run-controls       # every control answer against its expected outcome per stage (--tier cpu without a GPU)
    grader/bench gpu-selftests      # GPU tier: the device-binding self-tests
    grader/bench validate <task>    # GPU tier: the task's specification against PyTorch
    grader/bench tasks              # the tasks: claim, allowed orders, tolerance, test cases

## Running the agent loop

    agent-loop/study pack 19 /tmp/pack19     # write the task pack an agent receives, to inspect it
    agent-loop/study images                  # build the sandbox images (Docker)
    agent-loop/study login claude-code       # sign the agent program in, inside its image
    agent-loop/study controls                # scripted dummy agents, checked against controls/expectations.toml
    agent-loop/study matrix --agents claude-code --tasks 19

`agent-loop/protocol.toml` defines the agents, their versions and settings, the verifier budget and
the seed of the task order. The paper's agents are `claude-code` (Sonnet), `claude-code-opus`,
`codex-sol` and `codex-terra`. The agent loop saves each session under `agent-loop/runs/` and grades
nothing; grade the kernel a session left with `grader/bench grade`.

## Docker

From this directory:

    docker build -f grader/docker/Dockerfile --target cpu -t cuverflo-cpu .
    docker run --rm cuverflo-cpu ./bench check
    docker build -f grader/docker/Dockerfile --target gpu -t cuverflo-gpu .
    docker run --rm --gpus all cuverflo-gpu ./bench run-controls

The images are linux/amd64, because the pinned Verus release has no Linux arm64 build.
