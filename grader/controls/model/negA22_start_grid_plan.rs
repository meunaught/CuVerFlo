// Start a kernel body with an ownership plan in which blocks 0 and 1 both own output cell 0.
// Must be REJECTED at the clause labelled `start.grid-plan` (start).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 2, nthreads: 1, nout: 1, own: |b: int, t: int, o: int| o == 0 } }
pub fn client(Tracked(l): Tracked<Launch>)
  requires l.bplan() == no_shared(1), l.gplan() == gp(), l.tid() == 0, l.bid() == 0,
{ proof { let g = gp(); // every output cell has an owner (witness for grid_plan_covers)
    assert forall|o: int| 0 <= o < g.nout implies #[trigger] has_owner(g, o) by { assert((g.own)(0, 0, o)); } }
  proof { lemma_no_shared_valid(1); } let tracked (ph, m, om) = start(l); }
}
