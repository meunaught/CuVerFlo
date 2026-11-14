// A helper calls the barrier with a phase capability whose block plan is invalid (cell 0's recorded value
// changes across the barrier though nobody writes it). Must be REJECTED at `sync.plan` (sync_threads).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub open spec fn pl() -> BlockPlan { BlockPlan { nthreads: 1, ncells: 1, nphases: 2,
  w: |p: nat, t: int, c: int| false, r: |p: nat, t: int, c: int| false,
  v: |p: nat, c: int| if p == 0 { 0.0f32 } else { 1.0f32 } } }
pub fn client(Tracked(ph): Tracked<Phase>, Tracked(m): Tracked<Map<int, Tok>>)
  requires ph.plan() == pl(), ph.p() == 0, ph.tid() == 0, phase_toks(pl(), ph.sid(), 0, 0, m),
{ let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m)); }
}
