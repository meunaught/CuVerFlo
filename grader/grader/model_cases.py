"""Run a model regression file: positives must verify; negatives must be rejected where they say.

    bench model-cases [FILE ...] [--tools DIR]

Default files: tests/model/expectations.toml (the harness's suite, unedited) and
controls/model/expectations.toml (cases written for this artifact). Same format as the harness's:
  [[positive]] file = "..."                       must verify with 0 errors
  [[negative]] file = "..."; expect = "<label>"   must be rejected, with a diagnostic on a gpu_model clause
                                                  labelled `// @check: <label>` (or a list of labels;
                                                  "rust:E0382" is that rustc error)
One addition for false floating-point claims, which no model clause guards: expect = "client-assertion"
means the case must be rejected with a failed assertion or postcondition in the case's own file.
Labels are matched with the harness's own functions (kbv.model.labels, kbv.model.labels_hit).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader import workspace as W

W.import_harness()
from kbv.config import Config  # noqa: E402
from kbv import model, verus as V  # noqa: E402

DEFAULT = ["tests/model/expectations.toml", "controls/model/expectations.toml"]


def run_file(cfg: Config, rel: str, base, table, log) -> list[tuple[str, bool, str]]:
    spec = tomllib.loads((cfg.root / rel).read_text(encoding="utf-8"))
    declared = set(table.values())
    out = []
    for case in spec.get("positive", []):
        f = case["file"]
        r = V.run(cfg, V.Crate(Path(f).stem, cfg.root / f, "kernel"), base)
        out.append((f, r.ok, f"positive: {r.verified} verified, {r.errors} errors"))
    for case in spec.get("negative", []):
        f = case["file"]
        want = case["expect"] if isinstance(case["expect"], list) else [case["expect"]]
        missing = [w for w in want if w != "client-assertion" and not w.startswith("rust:") and w not in declared]
        if missing:
            out.append((f, False, f"expected label(s) {missing} do not exist in gpu_model"))
            continue
        r = V.run(cfg, V.Crate(Path(f).stem, cfg.root / f, "kernel"), base, extra=["--expand-errors"])
        hit = model.labels_hit(cfg, r, table)
        own = {d.message for d in r.diagnostics
               if any(Path(loc).name == Path(f).name for loc, _ in d.locations)
               and ("assertion failed" in d.message or "postcondition not satisfied" in d.message)}
        if own:
            hit.add("client-assertion")
        rejected = not r.ok
        passed = rejected and any(w in hit for w in want)
        why = f"rejected by {sorted(hit) or 'unlabelled checks'}" if rejected else "ACCEPTED (must be rejected)"
        out.append((f, passed, why + ("" if passed else f"; expected {want}")))
    for f, ok, detail in out:
        log(f"  {'PASS' if ok else 'FAIL'}  {f}: {detail}")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench model-cases")
    p.add_argument("files", nargs="*", default=DEFAULT)
    p.add_argument("--tools")
    a = p.parse_args(argv)
    scratch = Path(tempfile.mkdtemp(prefix="kbv-model-"))
    try:
        W.build(None, scratch / "repo", W.tools_dir(a.tools), extra=("controls", "tests"))
        cfg = Config(scratch / "repo")
        base = V.build_base(cfg, log=lambda m: print(m))
        table = model.labels(cfg)
        results = []
        for rel in a.files:
            print(rel)
            results += run_file(cfg, rel, base, table, print)
        bad = [r for r in results if not r[1]]
        print(f"\n{len(results) - len(bad)} of {len(results)} model cases behave as labelled")
        return 1 if bad else 0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
