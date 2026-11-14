//! Model regression, negative case neg01: Read a shared cell that no thread ever wrote, claiming a chosen value.
//! Must be REJECTED; the expected rejecting check is recorded in tests/model/expectations.toml.
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl(e: f32) -> BlockPlan { BlockPlan { nthreads: 1, ncells: 1, nphases: 2,
  w: |p: nat, t: int, c: int| false, r: |p: nat, t: int, c: int| p == 1 && c == 0, v: |p: nat, c: int| e } }
pub fn client(s: &Shared, e: f32, Tracked(l): Tracked<Launch>) -> (a: f32)
  requires l.bplan() == pl(e), l.tid() == 0, l.sid() == s.id(), s.len_spec() == 1, grid_plan_valid(l.gplan()), grid_plan_covers(l.gplan()),
           l.gplan().nthreads == 1, 0 <= l.bid() < l.gplan().nblocks,
  ensures a == e,
{ let tracked (ph, m, om) = start(l);
  let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m));
  let tracked mut m1 = m1; let tracked t = m1.tracked_remove(0); s.read(0, Tracked(&ph1), Tracked(&t)) }

}
