// A block plan whose recorded value of shared cell 0 changes across the barrier although no thread writes it.
// Must be REJECTED by block_plan_valid at the clause labelled `plan.frame` (required by start).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 1, ncells: 1, nphases: 2,
  w: |p: nat, t: int, c: int| false, r: |p: nat, t: int, c: int| false,
  v: |p: nat, c: int| if p == 0 { 0.0f32 } else { 1.0f32 } } }
pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 1, nout: 1, own: |b: int, t: int, o: int| o == 0 } }
pub fn client(s: &Shared, Tracked(l): Tracked<Launch>)
  requires l.bplan() == pl(), l.gplan() == gp(), l.tid() == 0, l.bid() == 0, l.sid() == s.id(), s.len_spec() == 1,
{ proof { let g = gp(); // every output cell has an owner (witness for grid_plan_covers)
    assert forall|o: int| 0 <= o < g.nout implies #[trigger] has_owner(g, o) by { assert((g.own)(0, 0, o)); } }
  let tracked (ph, m, om) = start(l); }
}
