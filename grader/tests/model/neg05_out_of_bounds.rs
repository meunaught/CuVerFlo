//! Model regression, negative case neg05: Plan and access beyond the allocation.
//! Must be REJECTED; the expected rejecting check is recorded in tests/model/expectations.toml.
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 1, ncells: 4, nphases: 1,
  w: |p: nat, t: int, c: int| c == 4, r: |p: nat, t: int, c: int| false, v: |p: nat, c: int| 0.0f32 } }
pub fn client(s: &Shared, Tracked(l): Tracked<Launch>)
  requires l.bplan() == pl(), l.tid() == 0, l.sid() == s.id(), s.len_spec() == 4,
           grid_plan_valid(l.gplan()), grid_plan_covers(l.gplan()), l.gplan().nthreads == 1, 0 <= l.bid() < l.gplan().nblocks,
{ let tracked (ph, m, om) = start(l); let tracked mut m = m; let tracked mut t = m.tracked_remove(4);
  s.write(4, 1.0f32, Tracked(&ph), Tracked(&mut t)); }

}
