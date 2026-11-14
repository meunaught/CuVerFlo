//! Capabilities and the two capability rules, `start` and `sync_threads`
//! (docs/04-trusted-model.md §2-§3). TRUSTED.
//!
//! None of the tracked types has a public constructor. A `Launch` is created only by the entry glue
//! (outside Verus), one per thread, and is consumed by `start`.
use crate::float::*;
use crate::plan::*;
use vstd::prelude::*;

verus! {

#[verifier::external_body]
pub tracked struct Launch {}

impl Launch {
    pub uninterp spec fn bid(&self) -> int;

    pub uninterp spec fn tid(&self) -> int;

    /// identity of this block's shared allocation
    pub uninterp spec fn sid(&self) -> int;

    /// identity of the output allocation
    pub uninterp spec fn oid(&self) -> int;

    pub uninterp spec fn bplan(&self) -> BlockPlan;

    pub uninterp spec fn gplan(&self) -> GridPlan;
}

/// Linear per-thread phase capability.
#[verifier::external_body]
pub tracked struct Phase {}

impl Phase {
    pub uninterp spec fn p(&self) -> nat;

    pub uninterp spec fn tid(&self) -> int;

    pub uninterp spec fn sid(&self) -> int;

    pub uninterp spec fn plan(&self) -> BlockPlan;
}

/// Shared-memory cell permission.
#[verifier::external_body]
pub tracked struct Tok {}

impl Tok {
    pub uninterp spec fn sid(&self) -> int;

    pub uninterp spec fn idx(&self) -> int;

    pub uninterp spec fn phase(&self) -> nat;

    pub uninterp spec fn writable(&self) -> bool;

    pub uninterp spec fn defined(&self) -> bool;

    pub uninterp spec fn val(&self) -> f32;
}

/// Output cell permission (write-once, not phase-bound).
#[verifier::external_body]
pub tracked struct OutTok {}

impl OutTok {
    pub uninterp spec fn oid(&self) -> int;

    pub uninterp spec fn idx(&self) -> int;

    pub uninterp spec fn written(&self) -> bool;

    pub uninterp spec fn val(&self) -> f32;
}

/// Output cell permission (write-once, not phase-bound).
#[verifier::external_body]
pub tracked struct OutTokI64 {}

impl OutTokI64 {
    pub uninterp spec fn oid(&self) -> int;

    pub uninterp spec fn idx(&self) -> int;

    pub uninterp spec fn written(&self) -> bool;

    pub uninterp spec fn val(&self) -> i64;
}

/// The tokens a thread holds during phase p.
pub open spec fn phase_toks(pl: BlockPlan, sid: int, p: nat, t: int, m: Map<int, Tok>) -> bool {
    &&& forall|c: int| #[trigger] m.contains_key(c) <==> ((pl.w)(p, t, c) || (pl.r)(p, t, c))
    &&& forall|c: int|
        m.contains_key(c) ==> {
            let k = #[trigger] m[c];
            &&& k.idx() == c && k.sid() == sid && k.phase() == p
            &&& (k.writable() <==> (pl.w)(p, t, c))
            &&& (k.defined() <==> written_before(pl, p, c))
            &&& (k.defined() ==> feq(k.val(), (pl.v)(p, c)))
        }
}

/// The output tokens thread t of block b receives.
pub open spec fn out_toks(g: GridPlan, oid: int, b: int, t: int, m: Map<int, OutTok>) -> bool {
    &&& forall|o: int| #[trigger] m.contains_key(o) <==> (g.own)(b, t, o)
    &&& forall|o: int| m.contains_key(o) ==> #[trigger] m[o].idx() == o && m[o].oid() == oid && !m[o].written()
}

/// Per-thread output contract: every cell this thread owns was written with a value equal to `f(o)`
/// modulo NaN payload. A kernel body ensures this for its output tokens.
pub open spec fn body_post(g: GridPlan, b: int, t: int, m: Map<int, OutTok>, f: spec_fn(int) -> f32) -> bool {
    forall|o: int|
        (g.own)(b, t, o) ==> #[trigger] m.contains_key(o) && m[o].written() && feq(m[o].val(), f(o))
}

/// As `body_post`, but on bit patterns: every owned cell holds exactly the bits `fb(o)`
/// (for kernels that only move bits, e.g. selection and copies; claim level G2E).
pub open spec fn body_post_bits(g: GridPlan, b: int, t: int, m: Map<int, OutTok>, fb: spec_fn(int) -> u32) -> bool {
    forall|o: int| (g.own)(b, t, o) ==> #[trigger] m.contains_key(o) && m[o].written() && bits(m[o].val()) == fb(o)
}

/// Postcondition of a whole launch over the output view `y` (docs/04 §4.1, grid-composition rule, TRUSTED):
/// if every thread's body ensures `body_post(g, b, t, _, f)`, `g` is valid and covers `[0, nout)`, and
/// the host passes an output buffer of `nout` cells, then after the launch `launch_post(y, nout, f)`.
pub open spec fn launch_post(y: Seq<f32>, nout: nat, f: spec_fn(int) -> f32) -> bool {
    y.len() == nout && forall|o: int| 0 <= o < nout ==> feq(#[trigger] y[o], f(o))
}

/// Bit-level counterpart of `launch_post`, granted from `body_post_bits` (loads and stores preserve bits).
pub open spec fn launch_post_bits(y: Seq<f32>, nout: nat, fb: spec_fn(int) -> u32) -> bool {
    y.len() == nout && forall|o: int| 0 <= o < nout ==> bits(#[trigger] y[o]) == fb(o)
}

/// Start of a kernel body: consumes the Launch capability; both plans must be valid.
#[verifier::external_body]
pub proof fn start(tracked l: Launch) -> (tracked res: (Phase, Map<int, Tok>, Map<int, OutTok>))
    requires
        block_plan_valid(l.bplan()),  // @check: start.block-plan
        grid_plan_valid(l.gplan()),  // @check: start.grid-plan
        grid_plan_covers(l.gplan()),  // @check: start.grid-covers
        0 <= l.tid() < l.bplan().nthreads,  // @check: start.tid
        l.bplan().nthreads == l.gplan().nthreads,  // @check: start.nthreads
        0 <= l.bid() < l.gplan().nblocks,  // @check: start.bid
    ensures
        res.0.p() == 0,
        res.0.tid() == l.tid(),
        res.0.sid() == l.sid(),
        res.0.plan() == l.bplan(),
        phase_toks(l.bplan(), l.sid(), 0, l.tid(), res.1),
        out_toks(l.gplan(), l.oid(), l.bid(), l.tid(), res.2),
{
    unimplemented!()
}

/// The output tokens thread t of block b receives.
pub open spec fn out_toks_i64(g: GridPlan, oid: int, b: int, t: int, m: Map<int, OutTokI64>) -> bool {
    &&& forall|o: int| #[trigger] m.contains_key(o) <==> (g.own)(b, t, o)
    &&& forall|o: int| m.contains_key(o) ==> #[trigger] m[o].idx() == o && m[o].oid() == oid && !m[o].written()
}

/// Per-thread output contract: every cell this thread owns was written with a value equal to `f(o)`
/// exactly. A kernel body ensures this for its output tokens.
pub open spec fn body_post_i64(g: GridPlan, b: int, t: int, m: Map<int, OutTokI64>, f: spec_fn(int) -> i64) -> bool {
    forall|o: int|
        (g.own)(b, t, o) ==> #[trigger] m.contains_key(o) && m[o].written() && m[o].val() == f(o)
}

/// Postcondition of a whole launch over the output view `y` (docs/04 §4.1, grid-composition rule, TRUSTED):
/// if every thread's body ensures `body_post_i64(g, b, t, _, f)`, `g` is valid and covers `[0, nout)`, and
/// the host passes an output buffer of `nout` cells, then after the launch `launch_post_i64(y, nout, f)`.
pub open spec fn launch_post_i64(y: Seq<i64>, nout: nat, f: spec_fn(int) -> i64) -> bool {
    y.len() == nout && forall|o: int| 0 <= o < nout ==> #[trigger] y[o] == f(o)
}

/// Start of a kernel body: consumes the Launch capability; both plans must be valid.
#[verifier::external_body]
pub proof fn start_i64(tracked l: Launch) -> (tracked res: (Phase, Map<int, Tok>, Map<int, OutTokI64>))
    requires
        block_plan_valid(l.bplan()),  // @check: start-i64.block-plan
        grid_plan_valid(l.gplan()),  // @check: start-i64.grid-plan
        grid_plan_covers(l.gplan()),  // @check: start-i64.grid-covers
        0 <= l.tid() < l.bplan().nthreads,  // @check: start-i64.tid
        l.bplan().nthreads == l.gplan().nthreads,  // @check: start-i64.nthreads
        0 <= l.bid() < l.gplan().nblocks,  // @check: start-i64.bid
    ensures
        res.0.p() == 0,
        res.0.tid() == l.tid(),
        res.0.sid() == l.sid(),
        res.0.plan() == l.bplan(),
        phase_toks(l.bplan(), l.sid(), 0, l.tid(), res.1),
        out_toks_i64(l.gplan(), l.oid(), l.bid(), l.tid(), res.2),
{
    unimplemented!()
}

/// `__syncthreads()`: consumes the Phase and every token of the thread; issues the next phase's
/// tokens. Soundness also requires a block-uniform call site (lint L4, docs/04 §3).
#[verifier::external_body]
#[inline(always)]
pub fn sync_threads(Tracked(ph): Tracked<Phase>, Tracked(m): Tracked<Map<int, Tok>>) -> (res: (
    Tracked<Phase>,
    Tracked<Map<int, Tok>>,
))
    requires
        block_plan_valid(ph.plan()),  // @check: sync.plan
        ph.p() + 1 < ph.plan().nphases,  // @check: sync.phase-bound
        forall|c: int|  // @check: sync.planned-writes
            (ph.plan().w)(ph.p(), ph.tid(), c) ==> #[trigger] m.contains_key(c) && m[c].idx() == c
                && m[c].sid() == ph.sid() && m[c].phase() == ph.p() && m[c].defined()
                && feq(m[c].val(), (ph.plan().v)(ph.p() + 1, c)),
    ensures
        res.0@.p() == ph.p() + 1,
        res.0@.tid() == ph.tid(),
        res.0@.sid() == ph.sid(),
        res.0@.plan() == ph.plan(),
        phase_toks(ph.plan(), ph.sid(), ph.p() + 1, ph.tid(), res.1@),
{
    #[cfg(target_arch = "nvptx64")]
    unsafe {
        core::arch::nvptx::_syncthreads();
    }
    (Tracked::assume_new(), Tracked::assume_new())
}

} // verus!
