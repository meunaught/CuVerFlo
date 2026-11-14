//! Model regression, positive case pos04: Store an index above binary64's exact integer range.
//! An integer output stores the exact index under its write-once capability.
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 1, nout: 1, own: |b: int, t: int, o: int| o == 0 } }
pub fn client(out: &GlobalOutI64, Tracked(l): Tracked<Launch>)
  requires block_plan_valid(l.bplan()), l.bplan().nthreads == 1, l.gplan() == gp(), l.tid() == 0, l.bid() == 0,
           l.oid() == out.id(), out.len_spec() == 1,
{ assert forall|o: int| 0 <= o < gp().nout implies has_owner(gp(), o) by { assert((gp().own)(0, 0, o)); }
  let tracked (ph, m, om) = start_i64(l); let tracked mut om = om;
  assert(om.contains_key(0)); assert(om[0].idx() == 0);
  let tracked mut t = om.tracked_remove(0);
  out.write(0, 9007199254740993i64, Tracked(&mut t));
  assert(t.val()==9007199254740993i64); }

}
