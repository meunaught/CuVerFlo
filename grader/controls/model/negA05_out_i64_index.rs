// Write int64 output cell 0 with the token for output cell 1 (both cells exist and are owned).
// Must be REJECTED at the clause labelled `out-i64.index` (GlobalOutI64::write).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 1, nout: 2, own: |b: int, t: int, o: int| o == 0 || o == 1 } }
pub fn client(out: &GlobalOutI64, Tracked(l): Tracked<Launch>)
  requires l.bplan() == no_shared(1), l.gplan() == gp(), l.tid() == 0, l.bid() == 0,
           l.oid() == out.id(), out.len_spec() == 2,
{ proof { let g = gp(); // every output cell has an owner (witness for grid_plan_covers)
    assert forall|o: int| 0 <= o < g.nout implies #[trigger] has_owner(g, o) by { assert((g.own)(0, 0, o)); } }
  proof { lemma_no_shared_valid(1); } let tracked (ph, m, om) = start_i64(l); let tracked mut om = om;
  assert(om.contains_key(1)); assert(om[1].idx() == 1);
  let tracked mut t = om.tracked_remove(1);
  out.write(0, 1i64, Tracked(&mut t)); }
}
