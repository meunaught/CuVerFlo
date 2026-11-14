//! Model regression, negative case neg04: Plan in which two threads write the same cell in one phase.
//! Must be REJECTED; the expected rejecting check is recorded in tests/model/expectations.toml.
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 2, ncells: 1, nphases: 1,
  w: |p: nat, t: int, c: int| c == 0, r: |p: nat, t: int, c: int| false, v: |p: nat, c: int| 0.0f32 } }
pub fn client(Tracked(l): Tracked<Launch>)
  requires l.bplan() == pl(), 0 <= l.tid() < 2, grid_plan_valid(l.gplan()), grid_plan_covers(l.gplan()), l.gplan().nthreads == 2, 0 <= l.bid() < l.gplan().nblocks,
{ let tracked a = start(l); }

}
