//! Model regression, negative case neg09: Call a barrier after the last phase of the plan.
//! Must be REJECTED; the expected rejecting check is recorded in tests/model/expectations.toml.
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 1, ncells: 1, nphases: 1,
  w: |p: nat, t: int, c: int| false, r: |p: nat, t: int, c: int| false, v: |p: nat, c: int| 1.0f32 } }
pub fn client(Tracked(l): Tracked<Launch>)
  requires l.bplan() == pl(), l.tid() == 0, grid_plan_valid(l.gplan()), grid_plan_covers(l.gplan()), l.gplan().nthreads == 1, 0 <= l.bid() < l.gplan().nblocks,
{ let tracked (ph, m, om) = start(l);
  let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m)); }

}
