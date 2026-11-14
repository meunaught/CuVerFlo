//! Barrier plans and their validity conditions (docs/04-trusted-model.md §2). TRUSTED definitions.
use vstd::prelude::*;

verus! {

/// Per-block plan. Phases 0..nphases-1; a barrier separates phase p and p+1.
pub struct BlockPlan {
    pub nthreads: nat,
    pub ncells: nat,
    pub nphases: nat,
    /// w(p, t, c): thread t writes shared cell c in phase p
    pub w: spec_fn(nat, int, int) -> bool,
    /// r(p, t, c): thread t reads shared cell c in phase p
    pub r: spec_fn(nat, int, int) -> bool,
    /// v(p, c): value of cell c at the START of phase p (meaningful when written_before(p, c))
    pub v: spec_fn(nat, int) -> f32,
}

/// Grid-wide output ownership; must not depend on the executing block or thread (lint L3).
pub struct GridPlan {
    pub nblocks: nat,
    pub nthreads: nat,
    pub nout: nat,
    /// own(b, t, o): thread t of block b writes output cell o
    pub own: spec_fn(int, int, int) -> bool,
}

pub open spec fn written_before(pl: BlockPlan, p: nat, c: int) -> bool {
    exists|q: nat, t: int| q < p && 0 <= t < pl.nthreads && #[trigger] (pl.w)(q, t, c)
}

pub open spec fn plan_bounds(pl: BlockPlan) -> bool {
    forall|p: nat, t: int, c: int|
        p < pl.nphases && 0 <= t < pl.nthreads && (#[trigger] (pl.w)(p, t, c) || #[trigger] (pl.r)(p, t, c))
        ==> 0 <= c < pl.ncells  // @check: plan.bounds
}

pub open spec fn plan_race_free(pl: BlockPlan) -> bool {
    forall|p: nat, t: int, u: int, c: int|
        p < pl.nphases && 0 <= t < pl.nthreads && 0 <= u < pl.nthreads && t != u
        ==> !(#[trigger] (pl.w)(p, t, c) && (#[trigger] (pl.w)(p, u, c) || #[trigger] (pl.r)(p, u, c)))  // @check: plan.race-free
}

pub open spec fn plan_frame(pl: BlockPlan) -> bool {
    forall|p: nat, c: int|
        p + 1 < pl.nphases && (forall|t: int| 0 <= t < pl.nthreads ==> !#[trigger] (pl.w)(p, t, c))
        ==> #[trigger] (pl.v)(p + 1, c) == (pl.v)(p, c)  // @check: plan.frame
}

pub open spec fn plan_reads_defined(pl: BlockPlan) -> bool {
    forall|p: nat, t: int, c: int|
        p < pl.nphases && 0 <= t < pl.nthreads && #[trigger] (pl.r)(p, t, c)
        ==> written_before(pl, p, c)  // @check: plan.reads-defined
}

pub open spec fn block_plan_valid(pl: BlockPlan) -> bool {
    &&& pl.nthreads >= 1 && pl.nphases >= 1  // @check: plan.nonempty
    &&& plan_bounds(pl)  // @check: plan.bounds
    &&& plan_race_free(pl)  // @check: plan.race-free
    &&& plan_frame(pl)  // @check: plan.frame
    &&& plan_reads_defined(pl)  // @check: plan.reads-defined
}

pub open spec fn grid_plan_valid(g: GridPlan) -> bool {
    &&& forall|b: int, t: int, o: int|  // @check: grid.bounds
        0 <= b < g.nblocks && 0 <= t < g.nthreads && #[trigger] (g.own)(b, t, o)
        ==> 0 <= o < g.nout  // @check: grid.bounds
    &&& forall|b: int, t: int, b2: int, t2: int, o: int|  // @check: grid.disjoint
        0 <= b < g.nblocks && 0 <= t < g.nthreads && 0 <= b2 < g.nblocks && 0 <= t2 < g.nthreads
        && (b != b2 || t != t2)
        ==> !(#[trigger] (g.own)(b, t, o) && #[trigger] (g.own)(b2, t2, o))  // @check: grid.disjoint
}

pub open spec fn has_owner(g: GridPlan, o: int) -> bool {
    exists|b: int, t: int| 0 <= b < g.nblocks && 0 <= t < g.nthreads && #[trigger] (g.own)(b, t, o)
}

/// Every output cell has an owner (needed by the grid-composition rule, docs/04 §4.1).
pub open spec fn grid_plan_covers(g: GridPlan) -> bool {
    forall|o: int| 0 <= o < g.nout ==> #[trigger] has_owner(g, o)  // @check: grid.covers
}

/// The block plan of a kernel that uses no shared memory (Tier A): one phase, no cells.
pub open spec fn no_shared(nthreads: nat) -> BlockPlan {
    BlockPlan {
        nthreads,
        ncells: 0,
        nphases: 1,
        w: |p: nat, t: int, c: int| false,
        r: |p: nat, t: int, c: int| false,
        v: |p: nat, c: int| arbitrary(),
    }
}

/// Verified: `no_shared` is a valid plan.
pub proof fn lemma_no_shared_valid(nthreads: nat)
    requires
        nthreads >= 1,
    ensures
        block_plan_valid(no_shared(nthreads)),
{
}

} // verus!
