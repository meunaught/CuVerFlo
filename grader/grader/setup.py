"""Fetch the pinned tools into the tool directory, with the harness's own checksum-checked fetchers.

    bench setup [--gpu] [--tools DIR]

  cpu (always)   the pinned Verus release and its vstd/builtin sources (kbv.toml [verus], SHA-256 checked),
                 and the Rust toolchain that release was built with, plus the nvptx64 target (via rustup)
  --gpu          also the pinned compute-sanitizer (kbv.toml [sanitizer], SHA-256 checked) and the pinned
                 KernelBench sources (kbv.toml [kernelbench], fetched by commit), and reports the PyTorch
                 build this Python sees against kbv.toml [pytorch] (and whether a GPU is visible)
The tool directory is --tools, $KBV_TOOLS or ./.tools (created if missing). Nothing else is written.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader import workspace as W

W.import_harness()
from kbv.config import Config, ConfigError  # noqa: E402
from kbv import toolchain as T  # noqa: E402


def rust(cfg: Config, verus: T.Verus) -> bool:
    tc, target = verus.rust_toolchain, cfg.device_target
    ok, why = T.rust_available(tc, target)
    if not ok and shutil.which("rustup"):
        print(f"installing Rust {tc} with target {target}", flush=True)
        subprocess.run(["rustup", "toolchain", "install", tc, "--profile", "minimal", "--target", target], check=False)
        ok, why = T.rust_available(tc, target)
    print(f"[{'PASS' if ok else 'FAIL'}] Rust {tc} + {target}: {why}", flush=True)
    return ok


def torch_report(cfg: Config) -> bool:
    want = f"{cfg.data['pytorch']['version']}+{cfg.data['pytorch']['cuda']}"
    try:
        import torch
    except ImportError:
        print(f"[FAIL] PyTorch: not importable (kbv.toml pins {want})", flush=True)
        return False
    ok = torch.__version__ == want  # a missing GPU (e.g. while building an image) is reported, not failed
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA device visible now"
    print(f"[{'PASS' if ok else 'FAIL'}] PyTorch {torch.__version__} (pinned {want}), {gpu}", flush=True)
    return ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench setup")
    p.add_argument("--gpu", action="store_true", help="also fetch the GPU-tier tools")
    p.add_argument("--tools")
    a = p.parse_args(argv)
    tools = Path(a.tools or os.environ.get("KBV_TOOLS") or W.ARTIFACT / ".tools").resolve()
    tools.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="kbv-setup-"))
    ok = True
    try:
        W.build(None, scratch / "repo", tools)  # .tools in the workspace links to `tools`
        cfg = Config(scratch / "repo")
        try:
            v = T.fetch_verus(cfg, log=lambda m: print(m, flush=True))
            print(f"[PASS] Verus {v.version}", flush=True)
            ok &= rust(cfg, v)
            if a.gpu:
                T.fetch_sanitizer(cfg, log=lambda m: print(m, flush=True))
                print("[PASS] compute-sanitizer", flush=True)
                from kbv.kernelbench_runtime import fetch
                fetch(cfg)
                print(f"[PASS] KernelBench {cfg.kernelbench_commit}", flush=True)
                ok &= torch_report(cfg)
        except ConfigError as e:
            print(f"[FAIL] {e}", flush=True)
            ok = False
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    print(f"\nsetup {'complete' if ok else 'INCOMPLETE'}: tools in {tools}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
