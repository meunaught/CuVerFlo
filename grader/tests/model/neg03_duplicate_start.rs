//! Model regression, negative case neg03: Consume one Launch capability twice to mint duplicate tokens.
//! Must be REJECTED; the expected rejecting check is recorded in tests/model/expectations.toml.
use vstd::prelude::*;
use gpu_model::*;
verus! {

pub fn client(Tracked(l): Tracked<Launch>)
  requires block_plan_valid(l.bplan()), grid_plan_valid(l.gplan()), grid_plan_covers(l.gplan()), 0 <= l.tid() < l.bplan().nthreads,
           l.bplan().nthreads == l.gplan().nthreads, 0 <= l.bid() < l.gplan().nblocks,
{ let tracked a = start(l); let tracked b = start(l); }

}
