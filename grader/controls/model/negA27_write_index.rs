// Write shared cell 0 with the writable token for cell 1 (the thread may write both cells this phase).
// Must be REJECTED at the clause labelled `write.index` (Shared::write).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 1, ncells: 2, nphases: 1,
  w: |p: nat, t: int, c: int| c == 0 || c == 1, r: |p: nat, t: int, c: int| false, v: |p: nat, c: int| 0.0f32 } }
pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 1, nout: 1, own: |b: int, t: int, o: int| o == 0 } }
pub fn client(s: &Shared, Tracked(l): Tracked<Launch>)
  requires l.bplan() == pl(), l.gplan() == gp(), l.tid() == 0, l.bid() == 0, l.sid() == s.id(), s.len_spec() == 2,
{ proof { let g = gp(); // every output cell has an owner (witness for grid_plan_covers)
    assert forall|o: int| 0 <= o < g.nout implies #[trigger] has_owner(g, o) by { assert((g.own)(0, 0, o)); } }
  let tracked (ph, m, om) = start(l); let tracked mut m = m;
  assert((pl().w)(0, 0, 1)); assert(m.contains_key(1)); assert(m[1].idx() == 1);
  let tracked mut t = m.tracked_remove(1);
  s.write(0, 1.0f32, Tracked(&ph), Tracked(&mut t)); }
}
