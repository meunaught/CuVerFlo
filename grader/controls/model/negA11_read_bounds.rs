// The block plan declares two shared cells, but the allocation has one; thread 0 reads cell 1 after the
// barrier (thread 1 wrote it, so the token is valid and defined). Must be REJECTED at `read.bounds` (Shared::read).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 2, ncells: 2, nphases: 2,
  w: |p: nat, t: int, c: int| p == 0 && t == 1 && c == 1, r: |p: nat, t: int, c: int| p == 1 && t == 0 && c == 1,
  v: |p: nat, c: int| 0.0f32 } }
pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 2, nout: 0, own: |b: int, t: int, o: int| false } }
pub fn client(s: &Shared, Tracked(l): Tracked<Launch>) -> (a: f32)
  requires l.bplan() == pl(), l.gplan() == gp(), l.tid() == 0, l.bid() == 0, l.sid() == s.id(), s.len_spec() == 1,
{ assert((pl().w)(0, 1, 1));
  let tracked (ph, m, om) = start(l);
  let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m));
  let tracked mut m1 = m1;
  assert((pl().r)(1, 0, 1)); assert((pl().w)(0, 1, 1)); assert(m1.contains_key(1)); assert(m1[1].idx() == 1);
  let tracked t = m1.tracked_remove(1);
  s.read(1, Tracked(&ph1), Tracked(&t)) }
}
