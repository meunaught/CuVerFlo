// A helper writes with a valid writable token of this allocation but a phase capability of a different allocation.
// Must be REJECTED at the clause labelled `write.phase-alloc` (Shared::write).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub fn client(s: &Shared, i: u32, v: f32, Tracked(ph): Tracked<&Phase>, Tracked(t): Tracked<&mut Tok>)
  requires i < s.len_spec(), old(t).sid() == s.id(), ph.sid() != s.id(), old(t).phase() == ph.p(),
           old(t).idx() == i as int, old(t).writable(),
{ s.write(i, v, Tracked(ph), Tracked(t)); }
}
