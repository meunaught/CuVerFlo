//! `gpu_model` — TRUSTED model of block-synchronous GPU execution for CuVerFlo.
//!
//! One source, compiled twice:
//! * by Verus (host view), which checks kernels against the contracts below;
//! * by rustc for `nvptx64-nvidia-cuda` (device view), where the `external_body` exec functions are
//!   the real device implementations (shared/global loads and stores, `bar.sync`, float operations).
//!
//! Every item here is part of the trusted computing base (TCB.toml); changes follow AGENTS.md §5.
//! Design, rules and soundness argument: docs/04-trusted-model.md. Float semantics:
//! docs/03-semantics.md. Contract clauses carry `// @check: <label>` markers; the regression suite
//! (tests/model/) asserts that each invalid client is rejected by the clause with the expected label.
#![cfg_attr(target_arch = "nvptx64", no_std, feature(stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]

pub mod caps;
pub mod float;
pub mod kfloat;
pub mod mem;
pub mod pinned;
pub mod plan;

pub use caps::*;
pub use float::*;
pub use mem::*;
pub use pinned::*;
pub use plan::*;
