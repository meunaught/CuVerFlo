// Start an int64-output kernel body with a block plan that reads shared cell 0 before any thread writes it.
// Must be REJECTED at the clause labelled `start-i64.block-plan` (start_i64).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 1, ncells: 1, nphases: 1,
  w: |p: nat, t: int, c: int| false, r: |p: nat, t: int, c: int| c == 0, v: |p: nat, c: int| 0.0f32 } }
pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 1, nout: 1, own: |b: int, t: int, o: int| o == 0 } }
pub fn client(s: &Shared, Tracked(l): Tracked<Launch>)
  requires l.bplan() == pl(), l.gplan() == gp(), l.tid() == 0, l.bid() == 0, l.sid() == s.id(), s.len_spec() == 1,
{ proof { let g = gp(); // every output cell has an owner (witness for grid_plan_covers)
    assert forall|o: int| 0 <= o < g.nout implies #[trigger] has_owner(g, o) by { assert((g.own)(0, 0, o)); } }
  let tracked (ph, m, om) = start_i64(l); }
}
