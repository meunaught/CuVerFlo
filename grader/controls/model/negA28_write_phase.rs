// A helper writes with a writable token issued for the previous phase (stale permission, right cell and allocation).
// Must be REJECTED at the clause labelled `write.phase` (Shared::write).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub fn client(s: &Shared, i: u32, v: f32, Tracked(ph): Tracked<&Phase>, Tracked(t): Tracked<&mut Tok>)
  requires i < s.len_spec(), old(t).sid() == s.id(), ph.sid() == s.id(), old(t).phase() + 1 == ph.p(),
           old(t).idx() == i as int, old(t).writable(),
{ s.write(i, v, Tracked(ph), Tracked(t)); }
}
