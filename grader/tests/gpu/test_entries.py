"""GPU tests for the canonical kernel of every entry with code: the kernel must match its verified reference on
the entry's stress suite (bitwise for G2E, modulo NaN in the declared order for G2), and the verified
postcondition must hold on its outputs. Skipped without a GPU, device toolchain or host libraries.
Evidence for acceptance comes from `kbv test`; this test keeps `kbv check --require-gpu` honest.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import pytest

from kbv import config, cuda, device, entrybuild as EB
from kbv.toolchain import host_available

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)
ENTRIES = [e for e in EB.entries(CFG) if e.has_code() and e.kernel.root.is_file() and (e.dir / "adapter.py").is_file()]

reasons = [w for ok, w in (cuda.available(), device.available(CFG), host_available(CFG)) if not ok]
pytestmark = pytest.mark.skipif(bool(reasons), reason="; ".join(reasons))


@pytest.fixture(scope="session")
def verified_base():
    # Fresh for this test process. Every entry still undergoes all four proof
    # checks in build_device; no result is recovered from a persisted cache.
    from kbv import verus as V
    return V.build_base(CFG)


@pytest.mark.parametrize("entry", ENTRIES, ids=[e.dir.name for e in ENTRIES])
def test_kernel_matches_reference(entry, verified_base):
    np = pytest.importorskip("numpy")
    from kbv import adapters as A
    ad = A.load_adapter(entry.dir)
    rep = EB.build_device(CFG, entry, base=verified_base)
    assert rep.ok, rep.violations
    lib = ctypes.CDLL(str(EB.build_host_ref(CFG, entry)))
    kind = "bits" if ad.CLAIM == "G2E" else "feq"
    with cuda.Gpu() as g:
        fn = g.function(g.load_ptx(rep.ptx), ad.KERNEL)
        for c in ad.cases("stress"):
            out = ad.run_gpu(g, fn, c)
            ok, msg = A.compare(kind, out, ad.run_ref(lib, c))
            assert ok, f"{c.name}: {msg}"
            assert ad.post_check(lib, c, out), f"{c.name}: the verified postcondition fails on the GPU output"


@pytest.mark.parametrize("task", [1, 47])
def test_concurrency_regression_program(task, verified_base):
    """Preserve both retired programs' device and oracle coverage outside the corpus."""
    import importlib.util
    from kbv import adapters as A, verus as V
    entry = next(e for e in ENTRIES if e.id == task)
    source = ROOT / "tests/gpu/concurrency" / f"{task:03d}.rs"
    fixture = ROOT / "tests/gpu/concurrency" / f"{task:03d}.py"
    module = importlib.util.spec_from_file_location(f"concurrency_{task}", fixture)
    launch = importlib.util.module_from_spec(module)
    module.loader.exec_module(launch)
    base = verified_base
    assert V.run(CFG, entry.spec, base).ok
    assert V.run(CFG, V.Crate(f"regression_{task}", source, "kernel"), base + [entry.spec]).ok
    libs = device.build_libs(CFG, CFG.default_sm)
    spec_lib = device.build_lib(CFG, entry.spec.root, entry.spec.name, CFG.default_sm, libs)
    rep = device.build_kernel(CFG, source, f"regression_{task}", extra=[(entry.spec.name, spec_lib)])
    assert rep.ok, rep.violations
    ad = A.load_adapter(entry.dir)
    lib = ctypes.CDLL(str(EB.build_host_ref(CFG, entry)))
    with cuda.Gpu() as g:
        fn = g.function(g.load_ptx(rep.ptx), launch.KERNEL)
        for case in ad.cases("stress"):
            result = launch.run_gpu(g, fn, case)
            ok, msg = A.compare("feq", result, ad.run_ref(lib, case, launch.ORDER))
            assert ok, f"{case.name}: {msg}"
            assert ad.post_check(lib, case, result, launch.ORDER)
