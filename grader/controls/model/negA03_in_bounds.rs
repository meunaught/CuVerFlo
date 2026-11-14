// Read element 1 of a one-element global input.
// Must be REJECTED at the clause labelled `in.bounds` (GlobalIn::read).
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub fn client(x: &GlobalIn) -> (a: f32)
  requires x.view().len() == 1,
{ x.read(1) }
}
