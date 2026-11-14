"""Open an agent's image for its owner to sign in, or check that a sign-in is there.

    study login <agent>            start the agent program's sign-in in its image, in this terminal
    study login <agent> --check    ask the agent program whether it is signed in
    study login <agent> --shell    a shell in the image instead, to look around

The sign-in is the owner's to enter: nothing here reads, prints or copies what is typed. It is kept in
logins/<agent>/home/, which is this container's home directory, and stays on this machine: logins/ is
never part of a run's records and is not tracked. Each run copies only the files that the agent's
`login_files` names into its own new home directory.

Unlike a run, this container reaches the network freely, because signing in needs the vendor's
sign-in pages.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import sandbox as SB
from .common import A4, load_protocol
from .run import LOGINS


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="study login", description=__doc__.split("\n\n")[0])
    p.add_argument("agent")
    p.add_argument("--check", action="store_true")
    p.add_argument("--shell", action="store_true")
    p.add_argument("--protocol", type=Path, default=A4 / "protocol.toml")
    a = p.parse_args(argv)
    protocol, _ = load_protocol(a.protocol)
    spec = protocol.get("agents", {}).get(a.agent)
    if not spec or spec.get("kind") != "container":
        raise SystemExit(f"not an agent that runs in the sandbox: {a.agent}")
    home = LOGINS / spec.get("login", a.agent) / "home"
    home.mkdir(parents=True, exist_ok=True)
    for d in (LOGINS, home.parent, home):
        d.chmod(0o700)
    cmd = ["bash"] if a.shell else spec["login_check"] if a.check else spec["login_command"]
    env = [x for k, v in spec.get("env", {}).items() for x in ("-e", f"{k}={v}")]
    args = ["docker", "run", "--rm", "--init", "--user", SB.USER, "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "-v", f"{home}:{SB.HOME}", "-e", f"HOME={SB.HOME}", "-w", SB.HOME, *env,
            *([] if a.check else ["-it"]), spec["image"], *cmd]
    os.execvp("docker", args)


if __name__ == "__main__":
    sys.exit(main())
