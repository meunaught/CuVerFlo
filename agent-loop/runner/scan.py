"""Look through saved records for what would say whose they are.

    study scan [DIR]

Lists the files under DIR (default: runs/) that hold an e-mail address, a home-directory path of this
machine's user, or this machine's name. It prints file names and what kind of thing was found, never
the thing itself. Run it after an agent's first run and before records are shared: a file it lists
needs a `transcript_mask` in the protocol, or must be left out.
"""
from __future__ import annotations

import argparse
import getpass
import re
import socket
import sys
from pathlib import Path

from .common import A4


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="study scan", description=__doc__.split("\n\n")[0])
    p.add_argument("dir", nargs="?", type=Path, default=A4 / "runs")
    a = p.parse_args(argv)
    user, host = getpass.getuser(), socket.gethostname().split(".")[0]
    kinds = {"an e-mail address": re.compile(rb"[A-Za-z0-9._%+-]{3,}@(?!anthropic\.com|openai\.com|google\.com|example\.)[A-Za-z0-9-]{2,}(\.[A-Za-z0-9-]+)*\.[a-z]{2,}\b"),
             "this user's home directory": re.compile(rb"/(Users|home)/" + re.escape(user).encode() + rb"\b"),
             "this machine's name": re.compile(re.escape(host).encode()) if len(host) > 3 else None}
    found = 0
    for f in sorted(x for x in a.dir.rglob("*") if x.is_file()):
        data = f.read_bytes()
        hits = [name for name, rx in kinds.items() if rx is not None and rx.search(data)]
        if hits:
            found += 1
            print(f"{f.relative_to(a.dir)}: {', '.join(hits)}")
    print(f"{found} file(s) that name an account, a user or a machine under {a.dir}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
