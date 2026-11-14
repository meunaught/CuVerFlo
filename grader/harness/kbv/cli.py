"""`kbv` command-line entry point. Each subcommand prints what it ran, and exits non-zero on failure."""
from __future__ import annotations

import argparse
import sys

from . import config, toolchain
from .config import ConfigError


def cmd_toolchain(args, cfg):
    if args.action == "fetch":
        toolchain.fetch_verus(cfg)
    elif args.action == "devlibs":
        toolchain.build_devlibs(cfg, args.sm)
    elif args.action == "hostlibs":
        toolchain.build_hostlibs(cfg)
    elif args.action == "sanitizer":
        toolchain.fetch_sanitizer(cfg)
    elif args.action == "kernelbench":
        from .kernelbench_runtime import fetch
        fetch(cfg)
    return 0


def cmd_doctor(args, cfg):
    print(f"repo root      : {cfg.root}")
    print(f"pinned Verus   : {cfg.verus_release} (rustc {cfg.rust_toolchain_version})")
    try:
        v = toolchain.locate_verus(cfg)
    except ConfigError as e:
        v, err = None, str(e)
    else:
        err = "not found (run `kbv toolchain fetch` or set KBV_VERUS_DIR)"
    print(f"Verus          : {v.dir if v else err}")
    if v:
        tc = v.rust_toolchain
        ok, why = toolchain.rust_available(tc, cfg.device_target)
        print(f"device rustc   : {tc}: {why}")
        if tc.split("-")[0] != cfg.rust_toolchain_version:
            print(f"WARNING        : Verus uses rustc {tc}, kbv.toml says {cfg.rust_toolchain_version}")
    print(f"default SM     : {cfg.default_sm}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kbv", description="CuVerFlo harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("toolchain", help="fetch Verus / build device libraries")
    t.add_argument("action", choices=["fetch", "devlibs", "hostlibs", "kernelbench", "sanitizer"])
    t.add_argument("--sm", default=None)
    t.set_defaults(fn=cmd_toolchain)

    d = sub.add_parser("doctor", help="report what this machine can run")
    d.set_defaults(fn=cmd_doctor)

    from . import commands  # registers the remaining subcommands
    commands.register(sub)

    for stream in (sys.stdout, sys.stderr):  # UTF-8 output on every platform (Windows consoles default to cp1252)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = p.parse_args(argv)
    try:
        cfg = config.load()
        return args.fn(args, cfg)
    except ConfigError as e:
        print(f"kbv: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
