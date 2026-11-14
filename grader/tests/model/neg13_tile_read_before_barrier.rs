//! Model regression, negative case neg13: Read another thread's tile cell in the phase that loads it (no barrier
//! between the global->shared load and the use). Must be REJECTED; the expected rejecting check is recorded in
//! tests/model/expectations.toml (a write and a read of one cell by different threads in one phase is a race).
use vstd::prelude::*;
use gpu_model::*;
verus! {

// Two threads: phase 0 thread t loads x[t] into s[t] AND reads s[1 - t] (the tile is not complete yet).
pub open spec fn pl(x: Seq<f32>) -> BlockPlan { BlockPlan { nthreads: 2, ncells: 2, nphases: 1,
  w: |p: nat, t: int, c: int| p == 0 && c == t, r: |p: nat, t: int, c: int| p == 0 && c == 1 - t,
  v: |p: nat, c: int| x[c] } }
pub fn client(tid: u32, x: &GlobalIn, s: &Shared, Tracked(l): Tracked<Launch>)
  requires tid < 2, x.view().len() == 2, s.len_spec() == 2,
           l.tid() == tid, l.sid() == s.id(), l.bplan() == pl(x.view()),
           grid_plan_valid(l.gplan()), grid_plan_covers(l.gplan()), l.gplan().nthreads == 2, 0 <= l.bid() < l.gplan().nblocks,
{ let tracked (ph, m, om) = start(l); }                          // must be rejected: the plan has a w/r race
}
