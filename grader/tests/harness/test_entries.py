"""Unit tests for entry import, provenance and the ledger (no network)."""
from __future__ import annotations

from pathlib import Path

from kbv import config, entries

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)


def test_index_is_the_full_level1_denominator():
    rows = entries.listing(CFG)
    ids = [int(r["id"]) for r in rows]
    assert sorted(ids) == list(range(1, 101))
    assert all(r["name"].startswith(f"{r['id']}_") and r["name"].endswith(".py") for r in rows)
    assert all(len(r["sha"]) == 40 for r in rows)


def test_git_blob_sha_matches_git():
    # `printf 'hello\n' | git hash-object --stdin`
    assert entries.git_blob_sha(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_slug():
    assert entries.slug("47_Sum_reduction_over_a_dimension.py") == "sum-reduction-over-a-dimension"
    assert entries.slug("1_Square_matrix_multiplication_.py") == "square-matrix-multiplication"


def test_imported_references_are_byte_identical():
    for d in sorted((ROOT / "entries").glob("L1-*")):
        data = (d / "provenance" / "reference.py").read_bytes()
        tid = int(d.name.split("-")[1])
        meta = entries.task_file(CFG, tid)
        assert entries.git_blob_sha(data) == meta["sha"], d.name


def test_provenance_and_statuses_are_valid():
    assert entries.check_provenance(CFG) == []
