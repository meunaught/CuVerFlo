//! Model regression, positive case pos02: a tiled load from global into shared memory, then a read of another
//! thread's cell after the barrier (docs/04-trusted-model.md §4.4: tiled global->shared reads need no new rule).
//! Must VERIFY.
use vstd::prelude::*;
use gpu_model::*;
verus! {

// Two threads: phase 0 thread t loads x[t] into s[t]; phase 1 thread t reads s[1 - t] and writes out[t].
pub open spec fn pl(x: Seq<f32>) -> BlockPlan { BlockPlan { nthreads: 2, ncells: 2, nphases: 2,
  w: |p: nat, t: int, c: int| p == 0 && c == t, r: |p: nat, t: int, c: int| p == 1 && c == 1 - t,
  v: |p: nat, c: int| x[c] } }
pub open spec fn gp() -> GridPlan { GridPlan { nblocks: 1, nthreads: 2, nout: 2, own: |b: int, t: int, o: int| o == t } }

pub fn client(tid: u32, x: &GlobalIn, s: &Shared, out: &GlobalOut, Tracked(l): Tracked<Launch>) -> (r: f32)
  requires tid < 2, x.view().len() == 2, s.len_spec() == 2, out.len_spec() == 2,
           l.tid() == tid, l.bid() == 0, l.sid() == s.id(), l.oid() == out.id(),
           l.bplan() == pl(x.view()), l.gplan() == gp(),
  ensures feq(r, x.view()[1 - tid]),
{ let ghost xv = x.view();
  proof {
    let p = pl(xv);
    assert forall|q: nat, t: int, c: int| q < p.nphases && 0 <= t < p.nthreads && #[trigger] (p.r)(q, t, c)
      implies written_before(p, q, c) by { assert((p.w)(0, c, c)); }
    let g = gp();
    assert forall|o: int| 0 <= o < g.nout implies #[trigger] has_owner(g, o) by { assert((g.own)(0, o, o)); }
  }
  let tracked (ph, m, om) = start(l); let tracked mut m = m; let tracked mut om = om;
  // phase 0: s[tid] = x[tid]
  let v = x.read(tid as u64);
  assert((pl(xv).w)(0, tid as int, tid as int)); assert(m.contains_key(tid as int)); assert(m[tid as int].idx() == tid as int);
  let tracked mut t = m.tracked_remove(tid as int);
  s.write(tid, v, Tracked(&ph), Tracked(&mut t)); proof { m.tracked_insert(tid as int, t); }
  let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m));
  // phase 1: read the other thread's cell, publish it
  let tracked mut m1 = m1;
  let o = 1 - tid;
  assert((pl(xv).r)(1, tid as int, o as int)); assert(m1.contains_key(o as int)); assert(m1[o as int].idx() == o as int);
  assert((pl(xv).w)(0, o as int, o as int));
  let tracked t1 = m1.tracked_remove(o as int);
  let w = s.read(o, Tracked(&ph1), Tracked(&t1));
  assert(om.contains_key(tid as int)); assert(om[tid as int].idx() == tid as int);
  let tracked mut ot = om.tracked_remove(tid as int);
  out.write(tid as u64, w, Tracked(&mut ot));
  w
}
}
