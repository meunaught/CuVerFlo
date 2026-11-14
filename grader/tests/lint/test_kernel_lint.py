"""Self-tests for the trusted kernel lint (lint/kernel_lint.py).

Mutants are derived from the Tier-B template at test time, so they track the template. Each mutant must
be rejected by the named rule; the unmodified template must pass. Several of these mutants VERIFY under
Verus, which is exactly why the lint is part of the trusted base (docs/04-trusted-model.md §5).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("kernel_lint", ROOT / "lint" / "kernel_lint.py")
kernel_lint = importlib.util.module_from_spec(_spec)
sys.modules["kernel_lint"] = kernel_lint
_spec.loader.exec_module(kernel_lint)

TEMPLATE = (ROOT / "templates" / "kernels" / "block_reduce.rs").read_text(encoding="utf-8")
LOOP_BARRIER = """        let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m));
        proof { ph = ph1; m = m1; }
        if p < k"""


def rules(src: str) -> set[str]:
    return {v.rule for v in kernel_lint.lint_source(src)}


def mutate(old: str, new: str) -> str:
    assert TEMPLATE.count(old) == 1, f"mutation anchor not unique/absent: {old[:60]!r}"
    return TEMPLATE.replace(old, new)


def test_template_passes():
    assert kernel_lint.lint_source(TEMPLATE) == []


MUTANTS = {
    # divergent barrier sites with equal counts (Verus accepts this one)
    "barrier_in_tid_branch": (LOOP_BARRIER, """        if tid % 2 == 0 {
            let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m));
            proof { ph = ph1; m = m1; }
        } else {
            let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m));
            proof { ph = ph1; m = m1; }
        }
        if p < k""", "L4"),
    # barrier under a condition on a value derived from tid
    "barrier_under_derived_value": (LOOP_BARRIER, """        let lane = tid + 0;
        if lane < 1024 {
            let (Tracked(ph1), Tracked(m1)) = sync_threads(Tracked(ph), Tracked(m));
            proof { ph = ph1; m = m1; }
        }
        if p < k""", "L4"),
    # early exit for some threads before the barriers (Verus rejects it too)
    "early_return": ("    let mut p: u32 = 1;\n", "    if tid >= 512 { return (Tracked(ph), Tracked(om)); }\n    let mut p: u32 = 1;\n", "L4"),
    # unchecked assumption (Verus accepts it)
    "assume": ("    let tracked (mut ph, mut m, mut om) = start(l);",
               "    proof { assume(pow2(kk) <= 1024); }\n    let tracked (mut ph, mut m, mut om) = start(l);", "L1"),
    # forged capability inside verified code
    "axiom_item": ("verus! {", "verus! {\npub broadcast axiom fn cheat(a: f32) ensures false;", "L1"),
    "assume_new_in_body": ("    let tracked (mut ph, mut m, mut om) = start(l);",
                           "    let forged: Tracked<Launch> = Tracked::assume_new();\n    let tracked (mut ph, mut m, mut om) = start(l);", "L1"),
    # thread-dependent plan (Verus accepts it)
    "tid_dependent_plan": ("l.bplan() == bplan(k as nat, bid as int, x.view()),",
                           "l.bplan() == bplan(k as nat, bid as int + (tid as int) * 0, x.view()),", "L3"),
    # a second, unchecked device function in the glue
    "extra_glue_function": ("    #[panic_handler]", "    fn helper() {}\n\n    #[panic_handler]", "L2"),
    # a second forged capability in the glue
    "glue_double_assume_new": ("Tracked::assume_new());", "Tracked::assume_new()); let _x: Tracked<Launch> = Tracked::assume_new();", "L2"),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_rejected_by_rule(name):
    old, new, rule = MUTANTS[name]
    assert rule in rules(mutate(old, new)), f"{name} must be rejected by {rule}"


HELPER = """use vstd::prelude::*;
use gpu_model::*;
verus! {
fn step(Tracked(ph): Tracked<Phase>, Tracked(m): Tracked<Map<int, Tok>>) -> (r: (Tracked<Phase>, Tracked<Map<int, Tok>>))
    requires false
{ sync_threads(Tracked(ph), Tracked(m)) }
fn wrapper(Tracked(ph): Tracked<Phase>, Tracked(m): Tracked<Map<int, Tok>>) -> (r: (Tracked<Phase>, Tracked<Map<int, Tok>>))
    requires false
{ step(Tracked(ph), Tracked(m)) }
pub fn body(tid: u32, Tracked(ph): Tracked<Phase>, Tracked(m): Tracked<Map<int, Tok>>)
    requires false
{
    if tid < 16 { let _ = CALL(Tracked(ph), Tracked(m)); }
}
}
"""


@pytest.mark.parametrize("callee", ["step", "wrapper"])
def test_barrier_in_helper_under_tid_branch(callee):
    assert "L4" in rules(HELPER.replace("CALL", callee))


def test_method_named_tid_is_not_thread_varying():
    src = TEMPLATE  # uses `l.tid() == tid` and `ph.tid()` in contracts
    assert "L3" not in rules(src)


def test_comments_and_strings_are_ignored():
    src = mutate("    let mut p: u32 = 1;\n", "    // assume(false); unsafe { }\n    let mut p: u32 = 1;\n")
    assert rules(src) == set()


# ---- entry crates (kinds: spec, ref, entry-kernel); fixtures are copies of a known-good entry ----
FIX = Path(__file__).resolve().parent
SPEC = (FIX / "fixture_spec.rs").read_text(encoding="utf-8")
REF = (FIX / "fixture_ref_exec.rs").read_text(encoding="utf-8")
KERN = (FIX / "fixture_entry_kernel.rs").read_text(encoding="utf-8")


def rules_k(src: str, kind: str) -> set[str]:
    return {v.rule for v in kernel_lint.lint_source(src, kind)}


def test_entry_files_pass():
    assert rules_k(SPEC, "spec") == set()
    assert rules_k(REF, "ref") == set()
    assert rules_k(KERN, "entry-kernel") == set()


def test_kind_is_inferred_from_path():
    assert kernel_lint.kind_of("entries/L1-019-relu/spec/spec.rs") == "spec"
    assert kernel_lint.kind_of("entries/L1-019-relu/spec/ref_exec.rs") == "ref"
    assert kernel_lint.kind_of("entries/L1-019-relu/kernel/kernel.rs") == "entry-kernel"
    assert kernel_lint.kind_of("templates/kernels/block_reduce.rs") == "kernel"


def test_spec_with_executable_function_is_rejected():
    src = SPEC.replace("pub open spec fn pre(", "pub fn helper(x: u32) -> u32 { x }\n\npub open spec fn pre(")
    assert "L6" in rules_k(src, "spec")


def test_spec_with_code_outside_verus_is_rejected():
    assert "L6" in rules_k(SPEC + "\nfn outside() {}\n", "spec")


def test_ref_with_extra_function_outside_ffi_is_rejected():
    assert "L2" in rules_k(REF + "\nfn outside() {}\n", "ref")


def test_entry_kernel_without_contract_lemma_is_rejected():
    src = KERN.replace("pub proof fn launch_meets_spec(", "pub proof fn some_lemma(")
    assert "L5" in rules_k(src, "entry-kernel")


def test_entry_kernel_body_without_body_post_is_rejected():
    src = KERN.replace("body_post_bits(kgrid(", "true || body_post_bits(kgrid(").replace("true || body_post_bits", "true_post_bits")
    assert "L5" in rules_k(src, "entry-kernel")


def test_contract_lemma_must_mention_launch_post():
    src = KERN.replace("launch_post_bits(y, x.len(), kout(x)),", "true,")
    assert "L5" in rules_k(src, "entry-kernel")


SKELETON = (ROOT / "templates" / "kernels" / "block_reduce_skel.rs").read_text(encoding="utf-8")
SKEL_CALL = "    let (_, ph, om) = run_block(&kern, tid, (), Tracked(ph), Tracked(m), Tracked(om));\n"


def test_skeleton_template_passes():
    assert kernel_lint.lint_source(SKELETON) == []


def test_skeleton_driver_under_thread_varying_control_is_rejected():
    """Verus cannot see that run_block (another crate) contains barriers; L4 treats it as a barrier call."""
    assert SKELETON.count(SKEL_CALL) == 1
    bad = SKELETON.replace(SKEL_CALL, "    if tid < 4 {\n    " + SKEL_CALL.replace("let (_, ph, om) = ", "let _ = ") + "    }\n")
    assert "L4" in rules(bad)


def test_alternative_kernel_paths_are_not_entry_layout():
    """Only kernel.rs is an entry kernel; the harness rejects alternative paths."""
    assert kernel_lint.kind_of("entries/L1-047-x/kernel/kernel.rs") == "entry-kernel"
    assert kernel_lint.kind_of("entries/L1-047-x/kernel/kernel_tierb.rs") == "kernel"
    assert kernel_lint.kind_of("entries/L1-047-x/kernel/helper.rs") == "kernel"
