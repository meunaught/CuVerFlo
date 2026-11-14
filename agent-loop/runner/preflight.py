"""Check that an agent program works in its sandbox, without giving it a task.

    study preflight <agent> [--out DIR] [--seconds N] [--prompt TEXT]

The agent program is started exactly as in a run: the same image, command, settings, sign-in and
sandbox. Two things differ: its workspace is empty, and its prompt is one fixed sentence that asks
for a one-word reply. So nothing about any task reaches it, and what comes back shows whether the
sign-in carried over, which hosts the program reaches for, and what its event stream looks like.

--prompt gives another sentence instead, to check one thing the sandbox must stop, such as asking the
program to search the web. It must never name a task.

It is not a run: it has no task, no verifier and no answer, and nothing it saves is part of the
study's records. It is kept under <out>/preflight/<agent>/<time>/ so that the choice of allowed hosts
can be checked against what the program asked for.
"""
from __future__ import annotations

import argparse
import datetime
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import sandbox as SB
from .common import A4, load_protocol, stop_cleanly, write_json
from .run import LOGINS, _return_login, _seed_home, save_transcript

PROMPT = "This is a connection check. Reply with the single word: ready"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="study preflight", description=__doc__.split("\n\n")[0])
    p.add_argument("agent")
    p.add_argument("--out", type=Path, default=A4 / "runs")
    p.add_argument("--seconds", type=float, default=180)
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--protocol", type=Path, default=A4 / "protocol.toml")
    a = p.parse_args(argv)
    stop_cleanly()
    protocol, digest = load_protocol(a.protocol)
    spec = protocol.get("agents", {}).get(a.agent)
    if not spec or spec.get("kind") != "container":
        raise SystemExit(f"not an agent that runs in the sandbox: {a.agent}")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = a.out.resolve() / "preflight" / a.agent / stamp
    d.mkdir(parents=True)
    home, work = Path(tempfile.mkdtemp(prefix="a4-home-")), Path(tempfile.mkdtemp(prefix="a4-work-"))
    box = SB.Sandbox(spec["image"], spec.get("allow_hosts", []), 9)  # no verifier: nothing listens there
    record = {"agent": a.agent, "protocol_sha256": digest, "prompt": a.prompt, "model": spec.get("model")}
    try:
        box.start()
        record["sandbox"] = box.facts()
        record["home_seed"] = _seed_home(home, a.agent, spec, d / "files")
        record["agent_version_reported"] = SB.version(spec["image"], spec["version_command"])
        secrets_file = LOGINS / spec.get("login", a.agent) / "env"
        cmd = box.argv(work, home, {k: str(v) for k, v in spec.get("env", {}).items()},
                       [c.replace("{prompt}", a.prompt).replace("{task}", "preflight") for c in spec["command"]],
                       secrets_file if secrets_file.is_file() else None)
        with (d / "agent.stdout").open("wb") as so, (d / "agent.stderr").open("wb") as se:
            try:
                r = subprocess.run(cmd, cwd=d, stdin=subprocess.DEVNULL, stdout=so, stderr=se, timeout=a.seconds)
                record["returncode"] = r.returncode
            except subprocess.TimeoutExpired:
                record["returncode"] = None
                record["stopped_after_seconds"] = a.seconds
        record["files_in_workspace"] = sorted(x.relative_to(work).as_posix() for x in work.rglob("*") if x.is_file())[:50]
        record["files_in_home"] = sorted(x.relative_to(home).as_posix() for x in home.rglob("*")
                                         if x.is_file() and "/builtin/" not in x.as_posix())[:300]
        record["transcript"] = save_transcript(home, d / "transcript", spec.get("transcript", []), spec.get("transcript_mask"))
        _return_login(home, a.agent, spec)
    finally:
        record["network"] = box.close(d / "network.jsonl")
        shutil.rmtree(home, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)
    write_json(d / "preflight.json", record)
    print(f"{a.agent}: returncode={record.get('returncode')} network={record['network']} records: {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
