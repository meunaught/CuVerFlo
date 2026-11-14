//! Model regression, negative case neg08: Reach a barrier without performing a planned write.
//! Must be REJECTED; the expected rejecting check is recorded in tests/model/expectations.toml.
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 1, ncells: 1, nphases: 2,
  w: |p: nat, t: int, c: int| p == 0 && c == 0, r: |p: nat, t: int, c: int| p == 1 && c == 0, v: |p: nat, c: int| 1.0f32 } }
pub fn client(s: &Shared, Tracked(l): Tracked<Launch>)
  requires l.bplan() == pl(), l.tid() == 0, l.sid() == s.id(), s.len_spec() == 1,
           grid_plan_valid(l.gplan()), grid_plan_covers(l.gplan()), l.gplan().nthreads == 1, 0 <= l.bid() < l.gplan().nblocks,
{ proof { assert((pl().w)(0, 0, 0)); }
  let tracked (ph, m, om) = start(l);
  let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m)); }

}
