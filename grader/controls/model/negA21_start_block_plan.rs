// Start a kernel body with a block plan in which threads 0 and 1 both write shared cell 0 in the same phase.
// Must be REJECTED at the clause labelled `start.block-plan` (start).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 2, ncells: 1, nphases: 1,
  w: |p: nat, t: int, c: int| c == 0, r: |p: nat, t: int, c: int| false, v: |p: nat, c: int| 0.0f32 } }
pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 2, nout: 0, own: |b: int, t: int, o: int| false } }
pub fn client(s: &Shared, Tracked(l): Tracked<Launch>)
  requires l.bplan() == pl(), l.gplan() == gp(), l.tid() == 0, l.bid() == 0, l.sid() == s.id(), s.len_spec() == 1,
{ let tracked (ph, m, om) = start(l); }
}
