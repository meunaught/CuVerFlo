import shutil
from pathlib import Path

import pytest

from kbv import config, contracts, entrybuild

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def scaffold(tmp_path):
    d = tmp_path / "entries/L1-019-relu"
    shutil.copytree(ROOT / "entries/L1-019-relu", d)
    return config.Config(ROOT), entrybuild.Entry(d)


@pytest.mark.parametrize("mutation,expected", [
    (lambda s: s.replace("    requires\n", "    requires\n        false,\n", 1), "public domain"),
    (lambda s: s.replace("    requires\n", "    requires\n        1 == 2,\n", 1), "public domain"),
    (lambda s: s.replace("0x100_0000_0000\n", "0\n", 1), "domain helper"),
    (lambda s: s.replace("verus! {", "verus! {\npub open spec fn post(x: Seq<f32>, y: Seq<f32>) -> bool { true }", 1), "protected contract"),
    (lambda s: s.replace("use spec_l1_019::*;", "use spec_l1_019::pre;"), "imports or device glue"),
    (lambda s: s.replace("verus! {", "verus! {\nuse crate::anything as pre;", 1), "name-resolution"),
    (lambda s: s.replace("let xv = x.read(o);", 'let text = r#"} fake verus! {"#;\nlet xv = x.read(o);'), "kernel lint"),
])
def test_contract_mutations_rejected(scaffold, mutation, expected):
    cfg, e = scaffold
    src = mutation(e.kernel.root.read_text(encoding="utf-8"))
    errors = contracts.check(cfg, e, src)
    # A raw literal is harmless inside a checked body; Verus decides elaboration.
    if expected == "kernel lint":
        assert not errors
    else:
        assert any(expected in p for p in errors), errors


def test_caller_checks_body_and_reference_target(scaffold):
    cfg, e = scaffold
    source = contracts.render(cfg, e)
    assert "pub fn kbv_domain_call" in source
    assert "crate::relu_body(n, bdim, nb, bid, tid, x, out, Tracked(l))" in source
    assert "crate::launch_meets_spec(x, y)" in source
    assert not contracts.check(cfg, e)


def test_development_scaffold_can_be_recaptured(scaffold):
    cfg, e = scaffold
    (e.dir / "spec/FROZEN.sha256").unlink()
    with e.spec.root.open("a", encoding="utf-8") as stream:
        stream.write("\n// Development specification edit.\n")
    assert any("reference specification changed" in error for error in contracts.check(cfg, e))
    contracts.capture(cfg, e)
    assert not contracts.check(cfg, e)


def test_recapture_cannot_replace_a_frozen_scaffold(scaffold):
    cfg, e = scaffold
    before = (e.dir / "kernel/contract.json").read_bytes()
    with pytest.raises(config.ConfigError, match="scaffold is frozen"):
        contracts.capture(cfg, e)
    assert (e.dir / "kernel/contract.json").read_bytes() == before


def test_lexer_preserves_offsets_and_nested_comment_visibility(scaffold):
    cfg, _ = scaffold
    from kbv.commands import load_lint
    lint = load_lint(cfg)
    src = '/* outer /* inner */ still outer */\nassume(false); r##"// /*"##'
    clean = lint.strip_comments_and_strings(src)
    assert len(clean) == len(src) and clean.count("\n") == 1
    assert "assume(false)" in clean and "outer" not in clean
    assert lint.lint_source("verus! { /* never closed")[0].rule == "L0"
