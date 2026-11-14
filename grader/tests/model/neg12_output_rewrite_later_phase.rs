//! Model regression, negative case neg12: Write an output cell in phase 0, then write it again after a barrier.
//! Must be REJECTED; the expected rejecting check is recorded in tests/model/expectations.toml
//! (docs/04-trusted-model.md §4.5: output tokens are write-once across phases).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 1, ncells: 0, nphases: 2,
  w: |p: nat, t: int, c: int| false, r: |p: nat, t: int, c: int| false, v: |p: nat, c: int| 0.0f32 } }
pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 1, nout: 1, own: |b: int, t: int, o: int| o == 0 } }
pub fn client(out: &GlobalOut, Tracked(l): Tracked<Launch>)
  requires l.bplan() == pl(), l.gplan() == gp(), l.tid() == 0, l.bid() == 0, l.oid() == out.id(), out.len_spec() == 1,
{ proof { assert((gp().own)(0, 0, 0)); }
  let tracked (ph, m, om) = start(l); let tracked mut om = om;
  assert(om.contains_key(0)); assert(om[0].idx() == 0);
  let tracked mut t = om.tracked_remove(0);
  out.write(0, 1.0f32, Tracked(&mut t));                           // phase 0
  let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m));
  out.write(0, 2.0f32, Tracked(&mut t));                           // phase 1: must be rejected (write-once)
}
}
