"""Held-out mutant generator (harness/kbv/heldout.py): reproducible from its seed, different across seeds and
kernels, confined to executable kernel code, and refused without the secret."""
from __future__ import annotations

from pathlib import Path

from kbv import heldout as H

ROOT = Path(__file__).resolve().parents[2]
SRC = (ROOT / "entries" / "L1-047-sum-reduction-over-a-dimension" / "kernel" / "kernel.rs").read_text(encoding="utf-8")


def test_reproducible_and_seed_dependent():
    a = H.generate(SRC, 1234)
    assert a and a == H.generate(SRC, 1234)
    assert [m["text"] for m in a] != [m["text"] for m in H.generate(SRC, 99)]
    assert all(m["text"] != SRC for m in a)
    assert len({m["text"] for m in a}) == len(a)


def test_seeds_depend_on_secret_entry_and_version():
    s = H.kernel_seed("secret", "L1-047")
    assert s != H.kernel_seed("secret2", "L1-047")
    assert s != H.kernel_seed("secret", "L1-001")
    import hashlib
    assert s != int(hashlib.sha256(b"secret\0L1-047\0main").hexdigest()[:16], 16)


def test_only_executable_kernel_lines_change():
    body_lines = set()
    from kbv.stages import _body_line_ranges, _ghost_line_ranges
    ghost = _ghost_line_ranges(SRC)
    for r in _body_line_ranges(SRC):
        body_lines |= {i for i in r if not any(i in g for g in ghost)}
    for m in H.generate(SRC, 7, count=30):
        assert set(m["lines"]) <= body_lines


def test_code_changes_never_comments_or_generics():
    src = (ROOT / "tests/gpu/concurrency/001.rs").read_text(encoding="utf-8")
    for text in (SRC, src):
        for m in H.generate(text, 11, count=40):
            for a, b in zip(text.split("\n"), m["text"].split("\n")):
                if a != b:
                    assert a.split("//")[0] != b.split("//")[0], (a, b)  # the change is in code, not a comment
                    assert "<=int" not in b and "<=f32" not in b, b      # generic brackets are not comparisons


def test_dead_arm_of_the_division_guard_is_not_mutated():
    src = (ROOT / "tests/gpu/concurrency/047.rs").read_text(encoding="utf-8")
    guard = next(i for i, ln in enumerate(src.split("\n"), 1) if "} else { (0, 0) }" in ln)
    for m in H.generate(src, 3, count=60):
        if guard in m["lines"]:
            line = m["text"].split("\n")[guard - 1]
            assert line.endswith("} else { (0, 0) };"), line


def test_refused_without_the_secret(monkeypatch):
    monkeypatch.delenv(H.SEED_ENV, raising=False)
    assert H.secret_from_env() is None
