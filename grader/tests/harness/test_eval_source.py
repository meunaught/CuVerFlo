from pathlib import Path
import pytest
from kbv.config import Config, ConfigError
from kbv import entrybuild, eval_source, contracts

ROOT = Path(__file__).resolve().parents[2]
CFG = Config(ROOT)
E = next(e for e in entrybuild.entries(CFG) if e.id == 19)


def test_gold_modules_reconstruct_without_reference_fallback():
    for e in entrybuild.entries(CFG):
        if not e.has_code(): continue
        s = e.spec.root.read_text()
        assembled = eval_source.assemble_spec(CFG, s, s)
        assert "pub open spec fn post" in assembled
        if not (e.dir / "kernel/contract.json").is_file() and not (e.dir / "spec/FROZEN.sha256").is_file():
            # An unfinished draft is not an answer key. Missing contracts must
            # be rejected, while frozen keys always exercise reconstruction.
            with pytest.raises(ConfigError, match="missing public kernel scaffold"):
                eval_source.assemble_kernel(CFG, e, e.kernel.root.read_text() if e.kernel.root.is_file() else '')
            continue
        assert not contracts.check(CFG, e, eval_source.assemble_kernel(CFG, e, e.kernel.root.read_text()))
        scaffold = eval_source.kernel_scaffold(CFG, e)
        assert "candidate body" in scaffold
        assert "out.write(" not in scaffold
        assert "assert forall" not in scaffold


def test_spec_signature_ignores_type_layout_but_preserves_tokens():
    e = next(e for e in entrybuild.entries(CFG) if e.id == 43)
    source = e.spec.root.read_text()
    formatted = source.replace("u64,u64", "u64, u64").replace("Seq<f32>", "Seq < f32 >")
    assert formatted != source
    assert eval_source.assemble_spec(CFG, source, formatted)
    for changed in (formatted.replace("u64, u64", "u32, u64"),
                    formatted.replace("Seq < f32 >", "Seqf32")):
        with pytest.raises(ConfigError, match="signature changed"):
            eval_source.assemble_spec(CFG, source, changed)


@pytest.mark.parametrize("payload", [
    "use bad::*;", "mod injected {}", "macro_rules! fake { () => {} }",
    "pub fn cpu() { }", "#[verifier::external_body] pub proof fn escape() {}",
    "pub open spec fn bits(x: f32) -> u32 { 0u32 }",
    'include!("/pack/runtime/entries/hidden/spec/spec.rs");',
])
def test_spec_adversarial_items_rejected(payload):
    source = E.spec.root.read_text().replace("verus! {", "verus! {\n" + payload)
    with pytest.raises(ConfigError): eval_source.assemble_spec(CFG, E.spec.root.read_text(), source)


def test_seven_condition_file_sets(tmp_path):
    for condition, (_, names) in eval_source.CONDITIONS.items():
        p = tmp_path / condition; p.mkdir()
        for name in names: (p / name).write_text("candidate")
        eval_source.check_files(p, condition)
        (p / "forged.json").write_text("{\"verified\":true}")
        with pytest.raises(ConfigError): eval_source.check_files(p, condition)


def test_duplicate_nested_and_comment_tricks_rejected():
    source = E.spec.root.read_text()
    for extra in ("pub open spec fn pre(x: Seq<f32>) -> bool { false }",
                  "/* outer /* inner */ still outer */ mod injected {}", "pub proof fn nest() { fn host() {} }"):
        with pytest.raises((ConfigError, ValueError)):
            eval_source.assemble_spec(CFG, source, source.replace("verus! {", "verus! {" + extra))
