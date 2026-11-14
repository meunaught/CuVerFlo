//! Model regression, negative case neg15: Use an int64 token for another allocation.
//! Must be REJECTED; the expected rejecting check is recorded in tests/model/expectations.toml.
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 1, nout: 1, own: |b: int, t: int, o: int| o == 0 } }
pub fn client(out: &GlobalOutI64, other: &GlobalOutI64, Tracked(l): Tracked<Launch>)
  requires block_plan_valid(l.bplan()), l.bplan().nthreads == 1, l.gplan() == gp(), l.tid() == 0, l.bid() == 0,
           l.oid() == out.id(), out.len_spec() == 1, other.len_spec()==1, other.id()!=out.id(),
{ let tracked (ph, m, om) = start_i64(l); let tracked mut om = om;
  assert(om.contains_key(0)); assert(om[0].idx() == 0);
  let tracked mut t = om.tracked_remove(0);
  other.write(0,1i64,Tracked(&mut t)); }

}
