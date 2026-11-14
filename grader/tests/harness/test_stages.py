"""Stage logic and CUDA fidelity regressions; CUDA cases run on the GPU worker."""
from __future__ import annotations

from pathlib import Path

import pytest

from kbv import config, stages as S

np = pytest.importorskip("numpy")
from kbv import adapters as A  # noqa: E402  (needs numpy)

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)

KERNEL = """verus! {
pub fn demo_body(n: u64, x: &GlobalIn, out: &GlobalOut) -> (r: u32)
    requires n < 10,
    ensures body_post(g, 0, 0, m, f),
{
    let v = x.read(o);
    let w = if f_lt(v, z) { z } else { v };
    proof { assert(true); }
    out.write(o, w, Tracked(&mut tok));
    0
}
pub proof fn other(x: u32) { let y = x.read(o); }
}
"""


def test_mutants_only_touch_body_code():
    muts = S.generate_mutants(KERNEL)
    names = sorted(n for n, _, _ in muts)
    assert names == sorted(["index-plus-one", "cmp-lt-to-le", "swap-select", "drop-write"])
    for _, line, text in muts:
        assert text.splitlines()[line - 1] != KERNEL.splitlines()[line - 1]
        assert "fn other" in text  # functions other than *_body are never mutated


def test_prose_equivalence_cannot_waive_a_surviving_mutant(tmp_path, monkeypatch):
    """A constructor explanation is not machine evidence of equivalence."""
    from kbv import commands, entrybuild
    d = tmp_path / "L1-999-example"
    (d / "kernel").mkdir(parents=True)
    (d / "kernel/kernel.rs").write_text(KERNEL, encoding="utf-8")
    (d / "mutants.toml").write_text(
        '[[equivalent]]\noperator="swap-select"\nline=1\nreason="trust me"\n', encoding="utf-8")
    e = entrybuild.Entry(d)
    monkeypatch.setattr(commands, "load_lint", lambda cfg: object())
    monkeypatch.setattr(S.V, "build_base", lambda *a, **k: [])
    monkeypatch.setattr(S.V, "run", lambda *a: None)
    monkeypatch.setattr(S, "generate_mutants", lambda src: [("swap-select", 1, src)])
    monkeypatch.setattr(S, "judge_mutant", lambda *a: "SURVIVED")
    records = []
    monkeypatch.setattr(S, "write_evidence", lambda cfg, e, stage, result, details: records.append((result, details)))
    assert S.mutate(config.Config(tmp_path), e, log=lambda *_: None) == S.FAIL
    assert records[0][1]["survivors"] == ["swap-select@1"]


def test_regenerate_records_stage_errors_and_keeps_later_entries(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from kbv.config import ConfigError
    items = [SimpleNamespace(dir=tmp_path / f"L1-{i:03d}-example", has_code=lambda: True) for i in (1, 2)]
    monkeypatch.setattr(S.EB, "entries", lambda cfg: items)
    def bad(cfg, e, **kwargs):
        raise ConfigError("device contract did not verify")
    monkeypatch.setattr(S, "gpu_test", bad)
    for name in ("spec_check", "run_verify", "mutate", "v1"):
        monkeypatch.setattr(S, name, lambda *a, **k: S.PASS)
    monkeypatch.setattr(A, "load_adapter", lambda d: SimpleNamespace(EXHAUSTIVE_UNARY=False))
    records, accepted = [], []
    monkeypatch.setattr(S, "write_evidence", lambda cfg, e, stage, result, details: records.append((e.dir, stage, result, details)))
    def accept(cfg, e, **kwargs):
        accepted.append(e.dir)
        return "IN-PROGRESS"
    monkeypatch.setattr(S, "accept", accept)
    assert not S.regenerate(CFG, log=lambda *_: None)
    assert accepted == [e.dir for e in items]
    assert [(r[1], r[2]) for r in records] == [("gpu_test", S.FAIL)] * 2
    assert all("device contract" in r[3]["reason"] for r in records)


def test_frozen_semantics_edits_invalidate_the_snapshot(tmp_path):
    import json
    from kbv import entrybuild
    d = tmp_path / "L1-999-example"
    (d / "spec").mkdir(parents=True)
    for name in S.FROZEN_FILES:
        (d / name).write_text("original", encoding="utf-8")
    e = entrybuild.Entry(d)
    (d / "spec/FROZEN.sha256").write_text(json.dumps({"files": S.frozen_hashes(e)}))
    assert S.frozen_ok(e)[0]
    (d / "semantics.md").write_text("different task interpretation", encoding="utf-8")
    assert not S.frozen_ok(e)[0]
    assert "semantics.md" in S.depends("spec_check")


def test_reduction_mutants():
    src = """verus! {
pub fn red_body(n: u64, x: &GlobalIn) -> (r: f32)
    ensures body_post(g, 0, 0, m, f),
{
    let mut acc: f32 = 0.0f32;
    let mut k: u64 = 0;
    while k < n
    {
        acc = f_add(acc, x.read((b * n + k) * d + j));
        k = k + 1;
    }
    acc
}
}
"""
    muts = {n: text for n, _, text in S.generate_mutants(src)}
    assert set(muts) == {"acc-init-neg-zero", "loop-skip-last", "add-to-sub", "index-plus-one",
                         "plain-add-to-sub", "plain-add-to-sub#2", "plain-mul-to-add", "plain-mul-to-add#2"}
    assert "= -0.0f32" in muts["acc-init-neg-zero"]
    assert "while k + 1 < n" in muts["loop-skip-last"]
    assert ".read((b * n + k) * d + j + 1)" in muts["index-plus-one"]


def test_mutants_skip_ghost_code_and_cover_every_occurrence():
    src = """verus! {
pub fn mm_body(n: u64, a: &GlobalIn, b: &GlobalIn) -> (r: f32)
    ensures body_post(g, 0, 0, m, f),
{
    let mut k: u64 = 0;
    while k < n
        invariant
            k <= n,
            forall|q: int| 0 <= q < k ==> x.read(q) == y,
        decreases n - k,
    {
        let p = f_mul(a.read(i * n + k), b.read(k * n + j));
        proof {
            if q < n { lemma_x(q); }
        }
        k = k + 1;
    }
    assert forall|q: int| p(q) implies r(q) by {
        if q < n { assert(q == o); }
    }
    0.0f32
}
}
"""
    muts = S.generate_mutants(src)
    names = sorted(n for n, _, _ in muts)
    assert names == sorted(["loop-skip-last", "mul-to-add", "index-plus-one", "index-plus-one#2",
                            "plain-add-to-sub", "plain-add-to-sub", "plain-add-to-sub#2",
                            "plain-mul-to-add", "plain-mul-to-add#2"])
    texts = {n: t for n, _, t in muts}
    assert "b.read(k * n + j + 1)" in texts["index-plus-one#2"] and "a.read(i * n + k)" in texts["index-plus-one#2"]


def test_mutants_nested_index_and_ge():
    src = """verus! {
pub fn pool_body(n: u64, x: &GlobalIn) -> (r: f32)
    ensures body_post_bits(g, 0, 0, m, f),
{
    if ru >= p && ru - p < h {
        let v = x.read((c * h + (ru - p)) * w + (cu - p));
    }
    0.0f32
}
}
"""
    texts = {n: t for n, _, t in S.generate_mutants(src)}
    assert set(texts) == {"rel-ge-to-gt", "rel-lt-to-le", "index-plus-one", "plain-add-to-sub", "plain-add-to-sub#2",
                          "plain-sub-to-add", "plain-sub-to-add#2", "plain-mul-to-add", "plain-mul-to-add#2"}
    assert "if ru > p && ru - p < h" in texts["rel-ge-to-gt"]
    assert ".read((c * h + (ru - p)) * w + (cu - p) + 1)" in texts["index-plus-one"]


def test_mutants_of_plain_operators():
    src = """verus! {
pub fn plain_body(n: u64, x: f32, y: f32) -> (r: f32)
    ensures body_post(g, 0, 0, m, f),
{
    let ghost g = x + y;
    let p = x * y;
    let q = p - y;
    let d = q / y;
    let s = d + y;
    let c = s < y;
    let e = s <= y;
    let tile: Map<int, f32> = m; // x + y
    s
}
}
"""
    texts = {n: t for n, _, t in S.generate_mutants(src)}
    assert set(texts) == {"plain-mul-to-add", "plain-sub-to-add", "plain-div-to-mul", "plain-add-to-sub",
                          "let-lt-to-le", "let-le-to-lt"}
    assert "let p = x + y;" in texts["plain-mul-to-add"]
    assert "let q = p + y;" in texts["plain-sub-to-add"]
    assert "let d = q * y;" in texts["plain-div-to-mul"]
    assert "let s = d - y;" in texts["plain-add-to-sub"]
    assert "let c = s <= y;" in texts["let-lt-to-le"]
    assert "let e = s < y;" in texts["let-le-to-lt"]
    assert all("let ghost g = x + y;" in t and "// x + y" in t for t in texts.values())


def test_compare_kinds():
    a = np.array([0.0, np.nan], dtype=np.float32)
    b = np.array([0.0, -np.nan], dtype=np.float32)
    assert A.compare("feq", [a], [b])[0]            # NaN payload/sign ignored
    assert not A.compare("bits", [a], [b])[0]       # ... but not bitwise
    assert not A.compare("bits", [np.array([-0.0], dtype=np.float32)], [np.array([0.0], dtype=np.float32)])[0]
    assert not A.compare("feq", [a], [a[:1]])[0]    # shape mismatch


def test_generic_output_mutants_all_differ():
    y = np.array([1.0, 2.0, 3.0, -4.0], dtype=np.float32)
    muts = A.generic_output_mutants([y])
    assert len(muts) >= 4
    assert all(not A.bits_equal(m[0], y).all() for _, m in muts)


def test_evidence_depends_on_tcb():
    for stage in S.DEPENDS:
        assert "TCB.toml" in S.source_hashes(CFG, _FakeEntry(), stage)


def test_evidence_depends_on_verified_libs():
    libs = CFG.data.get("libs", {}).get("order", [])
    assert libs, "kbv.toml [libs] order is empty"
    for stage in S.DEPENDS:
        h = S.source_hashes(CFG, _FakeEntry(), stage)
        assert all(any(k.startswith(f"lib/{n}/src/") for k in h) for n in libs)


class _FakeEntry:
    dir = ROOT / "entries" / "L1-019-relu"


def test_model_new_source_compiles(tmp_path):
    class E:
        dir = tmp_path
    src = S.model_new_source(E(), tmp_path / "k.ptx", None)
    compile(src, "modelnew", "exec")
    assert "class ModelNew" in src and "run_torch_cuda" in src


def test_run_torch_loads_case_state(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA fidelity runs on the GPU worker")
    (tmp_path / "provenance").mkdir()
    (tmp_path / "provenance" / "reference.py").write_text(
        "import torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.lin = nn.Linear(2, 1, bias=False)\n"
        "    def forward(self, x):\n"
        "        return self.lin(x)\n", encoding="utf-8")
    case = A.Case("c", [np.array([[1.0, 1.0]], np.float32)], state={"lin.weight": np.array([[2.0, 3.0]], np.float32)})
    (y,) = A.run_torch(tmp_path, case)
    assert y.tolist() == [[5.0]]
    with pytest.raises(RuntimeError):  # strict: a missing or misnamed parameter is an error
        A.run_torch(tmp_path, A.Case("c", case.inputs, state={"weight": np.zeros((1, 2), np.float32)}))


def test_fidelity_requires_cuda_without_cpu_fallback(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no usable GPU"):
        A.run_torch(tmp_path, A.Case("c", [np.zeros((1,), np.float32)]))


def test_attention_float64_diagnostic_keeps_the_declared_exceptional_rule():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA formula diagnostic runs on the GPU worker")
    from kbv import entrybuild as EB
    e = next(e for e in EB.entries(CFG) if e.id == 97)
    ad = A.load_adapter(e.dir)
    case = next(c for c in ad.cases("v2c") if c.name == "all-minus-inf-scores")
    assert np.isnan(A.run_torch(e.dir, case)[0]).all()
    double = A.to_dtype(case, np.float64)
    assert np.isnan(A.run_torch64_formula(97, e.dir, double)[0]).all()
    assert np.equal(A.run_torch(e.dir, double)[0], 0).all()


def test_tolerance_compare_is_categorical_on_specials():
    f = lambda *v: np.array(v, dtype=np.float32)
    assert A.compare("tol", [f(1.0, 0.0, np.inf)], [f(1.0 + 1e-7, 0.0, np.inf)], (1e-6, 0.0))[0]
    assert not A.compare("tol", [f(1.0)], [f(1.001)], (1e-6, 0.0))[0]
    assert not A.compare("tol", [f(-0.0)], [f(0.0)], (1e-3, 1e-3))[0]       # zero sign must match
    assert not A.compare("tol", [f(np.inf)], [f(-np.inf)], (1e-3, 1e-3))[0]  # infinity sign must match
    assert not A.compare("tol", [f(np.nan)], [f(1.0)], (1e-3, 1e-3))[0]      # NaN only matches NaN
    assert A.compare("tol", [f(np.nan)], [f(-np.nan)], (0.0, 0.0))[0]


def test_order_codes_round_trip():
    for text in ("Linear", "Tree(256)", "TwoLevel(256)", "Blocked(16, Linear, Linear)",
                 "Chunked(64, TwoLevel(256), Tree(64))"):
        code = A.order_code(text)
        assert code.dtype == np.uint64 and code.shape == (6,)
        assert A.order_str(code) == text
    assert A.order_code("TwoLevel(256)").tolist() == [2, 8, 0, 0, 0, 0]
    assert A.order_code("Blocked(16, Linear, TwoLevel(4))").tolist() == [3, 16, 0, 0, 2, 2]


@pytest.mark.parametrize("bad", ["Tree(3)", "TwoLevel(0)", "Blocked(0, Linear, Linear)", "Blocked(4, Linear)",
                                 "Blocked(4, Blocked(2, Linear, Linear), Linear)", "Pairwise", "linear"])
def test_order_codes_reject_malformed(bad):
    with pytest.raises(ValueError):
        A.order_code(bad)



@pytest.mark.parametrize("name", ["kernel_tierb.rs", "kernel_Big.rs", "kernel_main.rs", "kernel_a-b.rs", "kernel_other.py"])
def test_unexpected_alternative_kernel_is_rejected(tmp_path, name):
    from kbv import entrybuild as EB
    from kbv.config import ConfigError
    d = tmp_path / "L1-047-demo"
    (d / "kernel").mkdir(parents=True)
    (d / "kernel" / "kernel.rs").write_text("// canonical")
    (d / "kernel" / name).write_text("// alternate")
    with pytest.raises(ConfigError, match="alternative kernels"):
        EB.Entry(d).kernel


def test_canonical_evidence_identity(tmp_path):
    from kbv import entrybuild as EB
    e = EB.Entry(tmp_path / "L1-047-demo")
    assert e.kernel.name == "kernel_l1_047"
    assert S.evidence_file(e, "mutation").as_posix().endswith("evidence/mutation.json")
    assert S.stages_of(e) == ["spec_check", "verify", "gpu_test", "mutation", "v1_original"]
    assert S.depends("gpu_test") == S.DEPENDS["gpu_test"] + ["kernel/contract.json"]


def test_barrier_and_plan_mutants():
    """drop-barrier (direct sync_threads), drop-last-phase (phase skeleton) and racy-plan (docs/07 §3)."""
    direct = (ROOT / "templates" / "kernels" / "block_reduce.rs").read_text(encoding="utf-8")
    muts = {n.split("#")[0]: t for n, _, t in S.generate_mutants(direct)}
    assert "sync_threads(" not in muts["drop-barrier"].split("= (Tracked(ph), Tracked(m));")[0].rsplit("\n", 1)[-1]
    assert "(racy_pl.w)(racy_p, racy_t, racy_c) || (racy_t == 1 && racy_c == 0)" in muts["racy-plan"]
    skel = (ROOT / "templates" / "kernels" / "block_reduce_skel.rs").read_text(encoding="utf-8")
    lines = {n: (l, t) for n, l, t in S.generate_mutants(skel)}
    l, t = lines["drop-last-phase"]
    assert t.splitlines()[l - 1].strip() == "(self.k + 2) - 1"
    # Tier A kernels (no shared memory) get no racy-plan mutant
    tier_a = (ROOT / "entries" / "L1-047-sum-reduction-over-a-dimension" / "kernel" / "kernel.rs").read_text(encoding="utf-8")
    assert not any(n == "racy-plan" for n, _, _ in S.generate_mutants(tier_a))


def test_index_mutant_changes_only_the_first_read_argument():
    src = """verus! {
pub fn k_body(n: u64) -> (r: u32)
    ensures body_post(g, 0, 0, m, f),
{
    let a = s.read(tid + st, Tracked(ph), Tracked(&tb));
    0
}
}
"""
    (text,) = [t for n, _, t in S.generate_mutants(src) if n == "index-plus-one"]
    assert "s.read(tid + st + 1, Tracked(ph), Tracked(&tb))" in text



def test_drop_last_phase_skips_ghost_code():
    src = """verus! {
impl BlockKernel for K {
    fn nphases(&self) -> (r: u32) {
        proof {
            lemma_x(self.n);
        }
        (2 * self.g) as u32
    }
}
}
"""
    muts = [(l, t.splitlines()[l - 1].strip()) for n, l, t in S.generate_mutants(src) if n == "drop-last-phase"]
    assert muts == [(7, "((2 * self.g) as u32) - 1")]


@pytest.mark.parametrize("proof_only", [False, True])
def test_rederive_has_explicit_proof_only_mode(tmp_path, monkeypatch, proof_only):
    import json
    from types import SimpleNamespace
    e=SimpleNamespace(dir=tmp_path,has_code=lambda:True)
    (tmp_path/'manifest.toml').write_text('[status]\nvalue="ACCEPTED"\nclaims=["G0","G1","G2"]\n')
    monkeypatch.setattr(S.EB,"entries",lambda cfg:[e])
    monkeypatch.setattr(S,"stale",lambda *a:False)
    folder=tmp_path/"evidence"
    folder.mkdir()
    original={}
    for stage in ("verify","spec_check","mutation"):
        data={"stage":stage,"result":S.PASS,"details":{}}
        original[stage]=json.dumps(data).encode()
        (folder/f"{stage}.json").write_bytes(original[stage])
    calls=[]
    def record(stage):
        def run(cfg,entry,log):
            calls.append(stage)
            (folder/f"{stage}.json").write_text(json.dumps({"stage":stage,"result":S.PASS,"details":{}})+"\n")
            return S.PASS
        return run
    monkeypatch.setattr(S,"run_verify",record("verify"))
    monkeypatch.setattr(S,"spec_check",record("spec_check"))
    monkeypatch.setattr(S,"mutate",record("mutation"))
    assert S.rederive(config.Config(tmp_path),proof_only=proof_only,log=lambda *_:None)
    assert calls==(["verify","mutation"] if proof_only else ["spec_check","verify","mutation"])
    assert all((folder/f"{stage}.json").read_bytes()==data for stage,data in original.items())
