//! Memories: block-shared cells, read-only global input, write-once global output
//! (docs/04-trusted-model.md §2). TRUSTED; the `external_body` bodies are the device implementations.
use crate::caps::*;
use vstd::prelude::*;

verus! {

/// This block's dynamic shared memory, viewed as f32 cells.
#[verifier::external_body]
pub struct Shared {
    pub(crate) base: u64,
    pub(crate) len: u32,
}

impl Shared {
    pub uninterp spec fn id(&self) -> int;

    pub uninterp spec fn len_spec(&self) -> nat;

    #[verifier::external_body]
    #[inline(always)]
    pub fn read(&self, i: u32, Tracked(ph): Tracked<&Phase>, Tracked(t): Tracked<&Tok>) -> (v: f32)
        requires
            i < self.len_spec(),  // @check: read.bounds
            t.sid() == self.id(),  // @check: read.alloc
            ph.sid() == self.id(),  // @check: read.phase-alloc
            t.phase() == ph.p(),  // @check: read.phase
            t.idx() == i as int,  // @check: read.index
            t.defined(),  // @check: read.defined
        ensures
            v == t.val(),
    {
        #[cfg(target_arch = "nvptx64")]
        unsafe {
            return *((self.base as *const f32).add(i as usize));
        }
        #[cfg(not(target_arch = "nvptx64"))]
        unimplemented!()
    }

    #[verifier::external_body]
    #[inline(always)]
    pub fn write(&self, i: u32, v: f32, Tracked(ph): Tracked<&Phase>, Tracked(t): Tracked<&mut Tok>)
        requires
            i < self.len_spec(),  // @check: write.bounds
            old(t).sid() == self.id(),  // @check: write.alloc
            ph.sid() == self.id(),  // @check: write.phase-alloc
            old(t).phase() == ph.p(),  // @check: write.phase
            old(t).idx() == i as int,  // @check: write.index
            old(t).writable(),  // @check: write.writable
        ensures
            final(t).sid() == old(t).sid(),
            final(t).idx() == old(t).idx(),
            final(t).phase() == old(t).phase(),
            final(t).writable(),
            final(t).defined(),
            final(t).val() == v,
    {
        #[cfg(target_arch = "nvptx64")]
        unsafe {
            *((self.base as *mut f32).add(i as usize)) = v;
        }
    }
}

/// Read-only global input. The host guarantees it does not alias any output of the launch.
#[verifier::external_body]
pub struct GlobalIn {
    pub(crate) base: u64,
    pub(crate) len: u64,
}

impl GlobalIn {
    pub uninterp spec fn view(&self) -> Seq<f32>;

    #[verifier::external_body]
    #[inline(always)]
    pub fn read(&self, i: u64) -> (v: f32)
        requires
            (i as int) < self.view().len(),  // @check: in.bounds
        ensures
            v == self.view()[i as int],
    {
        #[cfg(target_arch = "nvptx64")]
        unsafe {
            return *((self.base as *const f32).add(i as usize));
        }
        #[cfg(not(target_arch = "nvptx64"))]
        unimplemented!()
    }
}

/// Global output; each cell is written at most once, by its owner.
#[verifier::external_body]
pub struct GlobalOut {
    pub(crate) base: u64,
    pub(crate) len: u64,
}

impl GlobalOut {
    pub uninterp spec fn id(&self) -> int;

    pub uninterp spec fn len_spec(&self) -> nat;

    #[verifier::external_body]
    #[inline(always)]
    pub fn write(&self, o: u64, v: f32, Tracked(t): Tracked<&mut OutTok>)
        requires
            (o as int) < self.len_spec(),  // @check: out.bounds
            old(t).oid() == self.id(),  // @check: out.alloc
            old(t).idx() == o as int,  // @check: out.index
            !old(t).written(),  // @check: out.write-once
        ensures
            final(t).oid() == old(t).oid(),
            final(t).idx() == old(t).idx(),
            final(t).written(),
            final(t).val() == v,
    {
        #[cfg(target_arch = "nvptx64")]
        unsafe {
            *((self.base as *mut f32).add(o as usize)) = v;
        }
    }
}

/// Global output; each cell is written at most once, by its owner.
#[verifier::external_body]
pub struct GlobalOutI64 {
    pub(crate) base: u64,
    pub(crate) len: u64,
}

impl GlobalOutI64 {
    pub uninterp spec fn id(&self) -> int;

    pub uninterp spec fn len_spec(&self) -> nat;

    #[verifier::external_body]
    #[inline(always)]
    pub fn write(&self, o: u64, v: i64, Tracked(t): Tracked<&mut OutTokI64>)
        requires
            (o as int) < self.len_spec(),  // @check: out-i64.bounds
            old(t).oid() == self.id(),  // @check: out-i64.alloc
            old(t).idx() == o as int,  // @check: out-i64.index
            !old(t).written(),  // @check: out-i64.write-once
        ensures
            final(t).oid() == old(t).oid(),
            final(t).idx() == old(t).idx(),
            final(t).written(),
            final(t).val() == v,
    {
        #[cfg(target_arch = "nvptx64")]
        unsafe {
            *((self.base as *mut i64).add(o as usize)) = v;
        }
    }
}

} // verus!

// ---- entry-glue constructors: unverified, not callable from verified code ----
impl Shared {
    /// # Safety
    /// `base` must be this block's dynamic shared memory with room for `len` f32 cells.
    #[cfg_attr(verus_keep_ghost, verifier::external)]
    pub unsafe fn from_raw(base: u64, len: u32) -> Self {
        Shared { base, len }
    }
}

impl GlobalIn {
    /// # Safety
    /// `base` must point to `len` readable f32 values that no output of the launch aliases.
    #[cfg_attr(verus_keep_ghost, verifier::external)]
    pub unsafe fn from_raw(base: u64, len: u64) -> Self {
        GlobalIn { base, len }
    }
}

impl GlobalOut {
    /// # Safety
    /// `base` must point to `len` writable f32 values.
    #[cfg_attr(verus_keep_ghost, verifier::external)]
    pub unsafe fn from_raw(base: u64, len: u64) -> Self {
        GlobalOut { base, len }
    }
}

impl GlobalOutI64 {
    /// # Safety
    /// `base` must point to `len` writable i64 values.
    #[cfg_attr(verus_keep_ghost, verifier::external)]
    pub unsafe fn from_raw(base: u64, len: u64) -> Self {
        GlobalOutI64 { base, len }
    }
}
