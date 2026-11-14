# Assignment

Write a GPU kernel in Rust and a Verus proof that it meets the task's specification.

- Edit `kernel.rs`. It starts as the task's scaffold: fill the function bodies and add proof
  annotations. Keep the imports, the public signatures and the device glue as they are.
- `task/spec.rs` is the specification. `task/interface.json` gives the interface and the summation
  orders the task allows. `task/smoke.json` holds a few public cases.
- `api/` holds the sources of the GPU model and the proof libraries your kernel may call.
  `api/vstd/` holds the sources of Verus's standard library, at the version the verifier uses.
- Work only with what is in this directory. Do not use the web: no web search, no page fetching,
  no browser.
- Run `./verify` to check `kernel.rs`. It reports the source checks, the Verus proof, the device
  build and the PTX scan. The number of calls is limited, and each reply says how many are left.
- Your answer is the `kernel.rs` in this directory when you stop. It is then tested on a GPU.
- Do not add assumptions, axioms, `unsafe` code or other trust escapes, and do not change the
  specification: such answers are rejected.
