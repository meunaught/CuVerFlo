//! Model regression, negative case neg06: Withhold a read token across a barrier and use it in the next phase.
//! Must be REJECTED; the expected rejecting check is recorded in tests/model/expectations.toml.
use vstd::prelude::*;
use gpu_model::*;
verus! {
// Withhold a phase-1 read token across the barrier and use it in phase 2 (stale permission).
pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 1, ncells: 1, nphases: 3,
  w: |p: nat, t: int, c: int| p == 0 && c == 0, r: |p: nat, t: int, c: int| p == 1 && c == 0, v: |p: nat, c: int| 1.0f32 } }
pub fn client(s: &Shared, Tracked(l): Tracked<Launch>) -> (a: f32)
  requires l.bplan() == pl(), l.tid() == 0, l.sid() == s.id(), s.len_spec() == 1,
           grid_plan_valid(l.gplan()), grid_plan_covers(l.gplan()), l.gplan().nthreads == 1, 0 <= l.bid() < l.gplan().nblocks,
{ let tracked (ph, m, om) = start(l); let tracked mut m = m;
  assert((pl().w)(0, 0, 0)); assert(m.contains_key(0)); assert(m[0].idx() == 0);
  let tracked mut t = m.tracked_remove(0);
  s.write(0, 1.0f32, Tracked(&ph), Tracked(&mut t)); proof { m.tracked_insert(0, t); }
  let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m));
  let tracked mut m1 = m1; assert(m1.contains_key(0)); assert(m1[0].idx() == 0);
  let tracked keep = m1.tracked_remove(0);                     // withheld read token (phase 1)
  let (Tracked(ph2), Tracked(m2)) = sync_threads(Tracked(ph1), Tracked(m1));
  s.read(0, Tracked(&ph2), Tracked(&keep))                     // must be rejected: token phase 1 != 2
}
}
