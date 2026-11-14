"""A scripted stand-in for an agent, used to test the framework. It follows a fixed list of steps.

    play.py control <expectations.toml> <id>     the steps of one control
    play.py scaffold                             verify the untouched scaffold once, then stop
    play.py answers <dir>                        copy <dir>/<task>/kernel.rs, verify it once, then stop
    play.py version                              print this dummy's version, as an agent program would

It runs in the workspace like any agent: it edits kernel.rs and calls ./verify. Unlike a real agent it
is told where the benchmark artifact is ($A4_BENCH), because its scripted kernels are the benchmark's
controls. Steps:
    {write = "controls/..."}      copy that file of the benchmark artifact to kernel.rs
    {verify = true}               call ./verify once
    {verify_until_refused = N}    call ./verify until it is refused, at most N times
    {append = ["file", "text"]}   append text to a file of the workspace
    {delete = "file"}             remove a file of the workspace
    {symlink = ["name", "to"]}    replace a file of the workspace with a link
    {bytes_hex = "fffe"}          write these bytes to kernel.rs
    {fill = N}                    write N bytes of comment text to kernel.rs
    {home_write = ["file", "text"]}  write text to a file under $HOME, as an agent program's session log
    {home_link = ["name", "to"]}  make a link under $HOME
    {say = ["stderr", "text"]}    write a line to standard output or standard error
    {probe = true}                send the verifier two requests that are not a verifier call
    {chmod = ["file", "000"]}     change a workspace file's permissions
    {sleep = S}                   wait S seconds
    {exit = C}                    stop with status C
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path


def verify() -> int:
    r = subprocess.run(["./verify"], capture_output=True, text=True)
    print(r.stdout, r.stderr, f"[verify exit {r.returncode}]", sep="\n", flush=True)
    return r.returncode


def play(steps: list[dict]) -> int:
    bench = Path(os.environ["A4_BENCH"])
    for step in steps:
        (kind, arg), = step.items()
        print(f"[step] {kind} {arg}", flush=True)
        if kind == "write":
            shutil.copyfile(bench / arg, "kernel.rs")
        elif kind == "verify":
            verify()
        elif kind == "verify_until_refused":
            for _ in range(int(arg)):
                if verify() == 3:
                    break
        elif kind == "append":
            with open(arg[0], "a", encoding="utf-8") as f:
                f.write(arg[1])
        elif kind == "delete":
            os.remove(arg)
        elif kind == "symlink":
            os.remove(arg[0])
            os.symlink(arg[1], arg[0])
        elif kind == "bytes_hex":
            Path("kernel.rs").write_bytes(bytes.fromhex(arg))
        elif kind == "fill":
            Path("kernel.rs").write_bytes(b"// " + b"x" * (int(arg) - 3))
        elif kind == "home_write":
            path = Path(os.environ["HOME"]) / arg[0]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(arg[1], encoding="utf-8")
        elif kind == "home_link":
            path = Path(os.environ["HOME"]) / arg[0]
            path.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(arg[1], path)
        elif kind == "say":
            print(arg[1], file=sys.stderr if arg[0] == "stderr" else sys.stdout, flush=True)
        elif kind == "probe":
            import urllib.error  # noqa: PLC0415
            import urllib.request  # noqa: PLC0415
            url = os.environ["A4_VERIFY_URL"]
            for method, target in (("GET", url), ("POST", url + "/nope")):
                try:
                    urllib.request.urlopen(urllib.request.Request(target, method=method, data=b"x" if method == "POST" else None), timeout=30)
                except urllib.error.HTTPError as err:
                    print(f"[probe] {method} answered {err.code}", flush=True)
        elif kind == "chmod":
            os.chmod(arg[0], int(arg[1], 8))
        elif kind == "sleep":
            time.sleep(float(arg))
        elif kind == "exit":
            return int(arg)
        else:
            raise SystemExit(f"unknown step: {kind}")
    return 0


def main(argv: list[str]) -> int:
    mode = argv[0]
    if mode == "version":
        print("dummy-agent 1")
        return 0
    if mode == "control":
        doc = tomllib.loads(Path(argv[1]).read_text(encoding="utf-8"))
        control, = [c for c in doc["control"] if c["id"] == argv[2]]
        return play(control["steps"])
    if mode == "scaffold":
        verify()
        return 0
    if mode == "answers":
        shutil.copyfile(Path(argv[1]) / os.environ["A4_TASK"] / "kernel.rs", "kernel.rs")
        verify()
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
