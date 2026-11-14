//! The constructor scalar uses the same precise binary64 sqrt/div binding on both targets.
use gpu_model::*;
use vstd::prelude::*;
verus! {
pub fn client(n:u64)->(r:f32) ensures r==attention_scale(n), { f_attention_scale(n) }
}
