//! `kbv_skeleton` — the phase skeleton (docs/04-trusted-model.md §4.6). Verified code; not trusted.
//!
//! A block kernel is written as its phases (`BlockKernel::phase`); the generic driver `run_block` runs phases
//! `0 .. nphases` and places a barrier between consecutive ones. `run_block` is the only barrier site, and its
//! control depends only on the phase counter and `nphases`, which the kernel computes without the thread id
//! (the trait gives `nphases` no `tid`). So barrier uniformity (C4b) holds by construction *inside* the driver.
//! Its call sites still need lint L4: two `run_block` calls in the arms of a thread-varying branch give every
//! thread the right phase count at different barrier sites (docs/01 D2), so L4 checks every `run_block` call.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use vstd::prelude::*;

verus! {

/// What `sync_threads` requires at the end of the phase `ph`: every cell the thread writes in this phase holds
/// its planned value for the next phase.
pub open spec fn phase_done(ph: Phase, m: Map<int, Tok>) -> bool {
    forall|c: int| (ph.plan().w)(ph.p(), ph.tid(), c) ==> #[trigger] m.contains_key(c) && m[c].idx() == c
        && m[c].sid() == ph.sid() && m[c].phase() == ph.p() && m[c].defined()
        && feq(m[c].val(), (ph.plan().v)(ph.p() + 1, c))
}

/// A block kernel, given by its phases. `plan` is the block plan (uniform across the block); `inv` is the
/// kernel's per-thread invariant between phases (over its local state and its output tokens).
pub trait BlockKernel: Sized {
    type Local;

    /// Well-formedness of the uniform arguments (the kernel's preconditions on them).
    spec fn wf(&self) -> bool;

    spec fn plan(&self) -> BlockPlan;

    /// The shared allocation the phases use.
    spec fn sid(&self) -> int;

    spec fn inv(&self, p: nat, tid: int, local: Self::Local, om: Map<int, OutTok>) -> bool;

    /// The number of phases (no thread id: block-uniform).
    fn nphases(&self) -> (n: u32)
        requires
            self.wf(),
        ensures
            n as nat == self.plan().nphases,
            n >= 1,
    ;

    /// Phase `p` of thread `tid`: uses its phase tokens, may use its output tokens, and must leave the
    /// planned values in the cells it writes (unless it is the last phase).
    fn phase(&self, p: u32, tid: u32, local: Self::Local, Tracked(ph): Tracked<&Phase>,
             Tracked(m): Tracked<&mut Map<int, Tok>>, Tracked(om): Tracked<&mut Map<int, OutTok>>) -> (r: Self::Local)
        requires
            self.wf(),
            (p as nat) < self.plan().nphases,
            ph.p() == p as nat,
            ph.tid() == tid as int,
            ph.plan() == self.plan(),
            ph.sid() == self.sid(),
            phase_toks(self.plan(), ph.sid(), p as nat, tid as int, *old(m)),
            self.inv(p as nat, tid as int, local, *old(om)),
        ensures
            (p as nat) + 1 < self.plan().nphases ==> phase_done(*ph, *final(m)),
            self.inv((p + 1) as nat, tid as int, r, *final(om)),
    ;
}

/// Runs every phase of `k` for thread `tid`, with one barrier between consecutive phases.
pub fn run_block<K: BlockKernel>(k: &K, tid: u32, local: K::Local, Tracked(ph): Tracked<Phase>,
                                 Tracked(m): Tracked<Map<int, Tok>>, Tracked(om): Tracked<Map<int, OutTok>>)
    -> (res: (K::Local, Tracked<Phase>, Tracked<Map<int, OutTok>>))
    requires
        k.wf(),
        block_plan_valid(k.plan()),
        ph.p() == 0,
        ph.tid() == tid as int,
        ph.plan() == k.plan(),
        ph.sid() == k.sid(),
        phase_toks(k.plan(), ph.sid(), 0, tid as int, m),
        k.inv(0, tid as int, local, om),
    ensures
        res.1@.p() + 1 == k.plan().nphases,
        k.inv(k.plan().nphases, tid as int, res.0, res.2@),
{
    let n = k.nphases();
    let tracked mut ph = ph;
    let tracked mut m = m;
    let tracked mut om = om;
    let mut local = local;
    let mut p: u32 = 0;
    while p < n
        invariant
            n as nat == k.plan().nphases,
            n >= 1,
            p <= n,
            k.wf(),
            block_plan_valid(k.plan()),
            p < n ==> ph.p() == p as nat,
            p == n ==> ph.p() + 1 == n as nat,
            ph.tid() == tid as int,
            ph.plan() == k.plan(),
            ph.sid() == k.sid(),
            p < n ==> phase_toks(k.plan(), ph.sid(), p as nat, tid as int, m),
            k.inv(p as nat, tid as int, local, om),
        decreases n - p,
    {
        local = k.phase(p, tid, local, Tracked(&ph), Tracked(&mut m), Tracked(&mut om));
        if p + 1 < n {
            let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m));
            proof {
                ph = ph1;
                m = m1;
            }
        }
        p = p + 1;
    }
    (local, Tracked(ph), Tracked(om))
}

} // verus!
