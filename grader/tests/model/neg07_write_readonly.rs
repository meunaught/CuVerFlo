//! Model regression, negative case neg07: Write a cell the thread holds only a read token for.
//! Must be REJECTED; the expected rejecting check is recorded in tests/model/expectations.toml.
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 2, ncells: 2, nphases: 2,
  w: |p: nat, t: int, c: int| p == 0 && c == t, r: |p: nat, t: int, c: int| p == 1 && c == 1 - t, v: |p: nat, c: int| 0.0f32 } }
pub fn client(s: &Shared, Tracked(l): Tracked<Launch>)
  requires l.bplan() == pl(), l.tid() == 0, l.sid() == s.id(), s.len_spec() == 2,
           grid_plan_valid(l.gplan()), grid_plan_covers(l.gplan()), l.gplan().nthreads == 2, 0 <= l.bid() < l.gplan().nblocks,
{ proof { assert((pl().w)(0, 0, 0)); assert((pl().w)(0, 1, 1)); }
  let tracked (ph, m, om) = start(l); let tracked mut m = m;
  assert(m.contains_key(0)); assert(m[0].idx() == 0);
  let tracked mut t = m.tracked_remove(0);
  s.write(0, 0.0f32, Tracked(&ph), Tracked(&mut t)); proof { m.tracked_insert(0, t); }
  let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m));
  let tracked mut m1 = m1; assert(m1.contains_key(1)); let tracked mut u = m1.tracked_remove(1);
  s.write(1, 5.0f32, Tracked(&ph1), Tracked(&mut u)); }

}
