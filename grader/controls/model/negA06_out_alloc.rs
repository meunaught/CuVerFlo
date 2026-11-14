// Use the f32 output token of one allocation to write another output allocation.
// Must be REJECTED at the clause labelled `out.alloc` (GlobalOut::write).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 1, nout: 1, own: |b: int, t: int, o: int| o == 0 } }
pub fn client(out: &GlobalOut, other: &GlobalOut, Tracked(l): Tracked<Launch>)
  requires l.bplan() == no_shared(1), l.gplan() == gp(), l.tid() == 0, l.bid() == 0,
           l.oid() == out.id(), out.len_spec() == 1, other.len_spec() == 1, other.id() != out.id(),
{ proof { let g = gp(); // every output cell has an owner (witness for grid_plan_covers)
    assert forall|o: int| 0 <= o < g.nout implies #[trigger] has_owner(g, o) by { assert((g.own)(0, 0, o)); } }
  proof { lemma_no_shared_valid(1); } let tracked (ph, m, om) = start(l); let tracked mut om = om;
  assert(om.contains_key(0)); assert(om[0].idx() == 0);
  let tracked mut t = om.tracked_remove(0);
  other.write(0, 1.0f32, Tracked(&mut t)); }
}
