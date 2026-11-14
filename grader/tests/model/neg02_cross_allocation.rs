//! Model regression, negative case neg02: Use a token of one shared allocation to read another allocation.
//! Must be REJECTED; the expected rejecting check is recorded in tests/model/expectations.toml.
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 1, ncells: 1, nphases: 1,
  w: |p: nat, t: int, c: int| c == 0, r: |p: nat, t: int, c: int| false, v: |p: nat, c: int| 0.0f32 } }
pub fn client(s1: &Shared, s2: &Shared, val: f32, Tracked(l): Tracked<Launch>) -> (a: f32)
  requires l.bplan() == pl(), l.tid() == 0, l.sid() == s1.id(), s1.len_spec() == 1, s2.len_spec() == 1,
           grid_plan_valid(l.gplan()), grid_plan_covers(l.gplan()), l.gplan().nthreads == 1, 0 <= l.bid() < l.gplan().nblocks,
  ensures a == val,
{ let tracked (ph, m, om) = start(l); let tracked mut m = m;
  assert(m.contains_key(0)); assert(m[0].idx() == 0);
  let tracked mut t = m.tracked_remove(0);
  s1.write(0, val, Tracked(&ph), Tracked(&mut t)); s2.read(0, Tracked(&ph), Tracked(&t)) }

}
