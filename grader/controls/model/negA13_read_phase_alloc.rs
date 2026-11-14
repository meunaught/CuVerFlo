// A helper reads with a valid token of this allocation but a phase capability of a different shared allocation.
// Must be REJECTED at the clause labelled `read.phase-alloc` (Shared::read).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub fn client(s: &Shared, i: u32, Tracked(ph): Tracked<&Phase>, Tracked(t): Tracked<&Tok>) -> (a: f32)
  requires i < s.len_spec(), t.sid() == s.id(), t.phase() == ph.p(), t.idx() == i as int, t.defined(),
           ph.sid() != s.id(),
{ s.read(i, Tracked(ph), Tracked(t)) }
}
