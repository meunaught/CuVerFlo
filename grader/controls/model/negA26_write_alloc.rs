// A helper writes with a writable token of a different shared allocation (the phase capability is this one's).
// Must be REJECTED at the clause labelled `write.alloc` (Shared::write).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub fn client(s: &Shared, i: u32, v: f32, Tracked(ph): Tracked<&Phase>, Tracked(t): Tracked<&mut Tok>)
  requires i < s.len_spec(), old(t).sid() != s.id(), ph.sid() == s.id(), old(t).phase() == ph.p(),
           old(t).idx() == i as int, old(t).writable(),
{ s.write(i, v, Tracked(ph), Tracked(t)); }
}
