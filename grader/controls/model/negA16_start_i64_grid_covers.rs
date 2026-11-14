// Start an int64-output kernel body with an ownership plan that leaves output cell 1 unowned.
// Must be REJECTED at the clause labelled `start-i64.grid-covers` (start_i64).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 1, nout: 2, own: |b: int, t: int, o: int| o == 0 } }
pub fn client(Tracked(l): Tracked<Launch>)
  requires l.bplan() == no_shared(1), l.gplan() == gp(), l.tid() == 0, l.bid() == 0,
{ proof { lemma_no_shared_valid(1); } let tracked (ph, m, om) = start_i64(l); }
}
