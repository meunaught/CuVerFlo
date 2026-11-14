# Unreached labels

Every one of the 29 gpu_model labels that had no negative case in `tests/model/` now has one in
`controls/model/expectations.toml`, and each is rejected at its target label. **No label is unreached.**

Some labels are reached only in a weaker sense, recorded here so the cases are not over-read.

## Reached only from a helper, not from a kernel body

A kernel body gets its capabilities only from `start`/`start_i64` and `sync_threads`. Used that way, the
following clauses cannot fail on their own, so their cases are helpers that take a `Phase` and `Tok` as
parameters, with preconditions describing the mismatch:

| label | case | why a kernel body cannot hit it on its own |
|---|---|---|
| `read.phase-alloc` | negA13 | `start` gives the `Phase` and every `Tok` the same `sid`, and `sync_threads` keeps it. Reading another allocation `s2` also fails `read.alloc` (the harness's neg02 hits both). |
| `write.alloc` | negA26 | Same reason. A token of `s1` written to `s2` also fails `write.phase-alloc`. |
| `write.phase-alloc` | negA29 | Same reason. Fails together with `write.alloc`. |
| `write.phase` | negA28 | A writable token for phase p cannot be kept past the barrier: `sync.planned-writes` requires every token the thread writes in phase p. A kept read-only token (as in neg06) fails `write.writable` too. |
| `sync.plan` | negA25 | The only source of a `Phase` is `start`, which already requires `block_plan_valid` of the same plan, and `sync_threads` keeps the plan unchanged. This clause guards in depth: it fires only in a helper that holds a `Phase` with no validity fact. |

## Always fire together with another label

`block_plan_valid` and `grid_plan_valid` are conjunctions, and only the capability rules require them. With
`--expand-errors`, a failing conjunct is reported both at the rule's clause and at the conjunct's own label,
so these pairs always fire together. Each case is still rejected at its target label:

- `grid.bounds`, `grid.disjoint` (negA01, negA02) with `start.grid-plan`, and negA22 (`start.grid-plan`)
  with `grid.disjoint`; negA17 (`start-i64.grid-plan`) with `grid.bounds`.
- `plan.frame`, `plan.nonempty` (negA09, negA10) with `start.block-plan`; negA25 (`sync.plan`) with
  `plan.frame`; negA21 (`start.block-plan`) with `plan.race-free`; negA15 (`start-i64.block-plan`) with
  `plan.reads-defined`.

## Observed while writing the cases

- When several `requires` clauses of `start`/`start_i64` fail, Verus reports only the first one in clause
  order (`block-plan`, `grid-plan`, `grid-covers`, `tid`, `nthreads`, `bid`). In a first draft, a missing
  coverage witness made `*.grid-covers` hide the intended `start*.tid`, `start*.nthreads` and
  `start*.bid` failures. Each case therefore proves coverage explicitly, so that only its target fails.
- negF3 (fma == multiply then add) is rejected because the model says nothing relating `ffma` to
  `fadd`/`fmul`, not because Verus refutes it. `ffma` is uninterpreted, apart from NaN propagation. The
  claim is false in IEEE binary32, but the API can only fail to prove it, not disprove it.
