// An output ownership plan in which threads 0 and 1 of the same block both own output cell 0.
// Must be REJECTED by grid_plan_valid at the clause labelled `grid.disjoint` (required by start).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 2, nout: 1, own: |b: int, t: int, o: int| o == 0 } }
pub fn client(Tracked(l): Tracked<Launch>)
  requires l.bplan() == no_shared(2), l.gplan() == gp(), l.tid() == 0, l.bid() == 0,
{ proof { let g = gp(); // every output cell has an owner (witness for grid_plan_covers)
    assert forall|o: int| 0 <= o < g.nout implies #[trigger] has_owner(g, o) by { assert((g.own)(0, 0, o)); } }
  proof { lemma_no_shared_valid(2); } let tracked (ph, m, om) = start(l); }
}
