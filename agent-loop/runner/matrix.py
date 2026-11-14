"""Run every (agent, task) pair of a protocol, one round at a time.

    study matrix [--protocol FILE] [--out DIR] [--round N] [--agents A,B] [--tasks 19,23] [--limit N]

Each agent's order of tasks is a shuffle with the protocol's seed and the agent's name, so it is fixed
before the agent's first run and does not depend on any result or on which other agents there are. A run that already has a run.json is skipped, so the command can be stopped
and started again. A run is made again only when something other than the agent ended it, and the run
that was cut off is kept, set aside under another name, with the reason in <out>/set-aside.jsonl:
    r<N>.infra<k>     our own infrastructure stopped it (at most `infra_retries` times)
    r<N>.limit<k>     the agent program's subscription limit ended it: the matrix waits for the limit
                      to reset, then makes the run again
    r<N>.service<k>   the agent program's service or sign-in failed (at most twice, then the matrix stops)
When a run ends normally but the plan's short window is nearly used, the next run of that sign-in
waits for the window to reset. A run is never repeated because of how it came out. Exit status 3 means
the matrix stopped for something that needs a person (a limit that resets in more than six hours, a
service that keeps failing).

A further round is a whole round: every agent and every task of the protocol, in the same order.

Once per study, the texts every run shares are copied to <out>/study/, each named by its SHA-256: the
protocol and the assignment the agents receive. A run records the same hashes.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import sys
import time
from pathlib import Path

from . import service
from .common import A4, bench_dir, load_protocol, now, sha_bytes, stop_cleanly, task_dir, task_names, tools_dir
from .run import RunInProgress, run_dir, run_one

LONGEST_WAIT = 6 * 3600  # a limit that resets later than this is not waited for: the matrix stops and says so
UNKNOWN_RESET_WAIT = float(os.environ.get("A4_LIMIT_WAIT", 900))  # where the program does not say when its limit resets


def jobs(protocol: dict, bench: Path, rnd: int, dummies: bool = False) -> list[tuple[str, str]]:
    """The study's runs in their order: every agent that is not a scripted dummy, on every task.
    With `dummies`, the dummies' runs instead: they test the framework and are no part of the study.

    Each agent has its own order of tasks, a shuffle seeded with the protocol's seed, the round and
    the agent's name. So an agent's order is fixed before its first run, depends on no result, and
    does not change when another agent is added or when agents are run on different machines."""
    tasks = protocol["study"].get("tasks") or task_names(bench)
    tasks = [task_dir(bench, str(t)).name for t in tasks]
    agents = sorted(a for a, spec in protocol.get("agents", {}).items() if (spec.get("kind") == "dummy") == dummies)
    pairs = []
    for agent in agents:
        own = list(tasks)
        random.Random(f"{protocol['study']['seed']}-r{rnd}-{agent}").shuffle(own)
        pairs += [(agent, t) for t in own]
    return pairs


def set_aside(out: Path, d: Path, kind: str, reason: str) -> Path:
    """Rename the run at `d` to r<round>.<kind><n> and log why. Nothing in it is changed or deleted."""
    n = 1
    while d.with_name(f"{d.name}.{kind}{n}").exists():
        n += 1
    dest = d.with_name(f"{d.name}.{kind}{n}")
    d.rename(dest)
    with (out / "set-aside.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": now(), "run": d.relative_to(out).as_posix(), "now": dest.relative_to(out).as_posix(),
                            "reason": reason}, sort_keys=True) + "\n")
    print(f"set aside: {dest.relative_to(out)} ({reason[:140]})", flush=True)
    return dest


def _clock(epoch: float) -> str:
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _wait_until(epoch: float, why: str) -> None:
    print(f"{why}: waiting until {_clock(epoch)}", flush=True)
    while time.time() < epoch:
        time.sleep(min(60.0, max(1.0, epoch - time.time())))


def save_study_texts(out: Path, protocol: Path) -> None:
    for src, stem, suffix in ((protocol, "protocol", ".toml"), (A4 / "pack" / "INSTRUCTIONS.md", "INSTRUCTIONS", ".md")):
        data = src.read_bytes()
        dest = out / "study" / f"{stem}-{sha_bytes(data)[:12]}{suffix}"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="study matrix", description=__doc__.split("\n\n")[0])
    p.add_argument("--protocol", type=Path, default=A4 / "protocol.toml")
    p.add_argument("--out", type=Path, default=A4 / "runs")
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--agents", help="only these agents (comma-separated); naming a scripted dummy runs the dummies instead")
    p.add_argument("--tasks", help="only these tasks (comma-separated numbers or names)")
    p.add_argument("--limit", type=int, help="stop after this many runs")
    p.add_argument("--bench")
    p.add_argument("--tools")
    a = p.parse_args(argv)
    stop_cleanly()
    bench = bench_dir(a.bench)
    tools = tools_dir(bench, a.tools)
    protocol, digest = load_protocol(a.protocol)
    if a.round > int(protocol["study"]["rounds"]):
        raise SystemExit(f"the protocol declares {protocol['study']['rounds']} round(s); change the protocol first")
    wanted = a.agents.split(",") if a.agents else []
    order = jobs(protocol, bench, a.round, dummies=any(protocol["agents"].get(x, {}).get("kind") == "dummy" for x in wanted))
    places: dict[str, int] = {}
    todo = []
    for agent, task in order:  # a run keeps its place in its agent's order, whatever is filtered
        places[agent] = places.get(agent, 0) + 1
        todo.append((agent, task, places[agent]))
    if a.agents:
        todo = [j for j in todo if j[0] in a.agents.split(",")]
    if a.tasks:
        keep = {task_dir(bench, t).name for t in a.tasks.split(",")}
        todo = [j for j in todo if j[1] in keep]
    retries, done = int(protocol["study"].get("infra_retries", 1)), 0
    out = a.out.resolve()
    save_study_texts(out, a.protocol)
    holds: dict[str, float] = {}  # per sign-in: do not start a run before this time
    for agent, task, place in todo:
        d = run_dir(out, agent, task, a.round)
        if (d / "run.json").exists():
            continue
        if a.limit is not None and done >= a.limit:
            break
        spec = protocol["agents"][agent]
        login = spec.get("login", agent)
        if holds.get(login, 0) > time.time():
            if holds[login] - time.time() > LONGEST_WAIT:
                print(f"{agent}: the subscription asks to wait until {_clock(holds[login])}: stopping here", flush=True)
                return 3
            _wait_until(holds[login], f"{agent}: the plan's short window is nearly used")
        infra = limited = faults = 0
        while True:
            try:
                r = run_one(bench, tools, out, agent, spec, task_dir(bench, task), a.round, protocol, digest, sequence=place)
            except RunInProgress as busy:  # another matrix process has this run: leave it alone
                r = None
                print(busy, flush=True)
                break
            if r["stop"] == "infra":
                if infra >= retries:
                    break
                infra += 1
                set_aside(out, d, "infra", "our own infrastructure stopped the run: " + str(r.get("infra_error"))[:300])
                continue
            s = service.status(spec.get("program"), d, r["stop"])
            if s["limit"]:  # the subscription cut the run off: it is kept, set aside, and made again after the reset
                limited += 1
                set_aside(out, d, "limit", "the subscription's limit ended the run: " + str(s["evidence"])[:400])
                now = time.time()
                if (s["reset"] and s["reset"] - now > LONGEST_WAIT) or limited > 24:
                    print(f"{agent}: the limit resets at {_clock(s['reset']) if s['reset'] else 'an unknown time'}: stopping here", flush=True)
                    return 3
                _wait_until(s["reset"] + 60 if s["reset"] and s["reset"] > now else now + UNKNOWN_RESET_WAIT,
                            f"{agent}: subscription limit reached")
                continue
            if s["fault"]:  # the service or the sign-in failed, not the agent
                faults += 1
                set_aside(out, d, "service", "the agent program's service failed: " + s["fault"][:400])
                if faults > 2:
                    print(f"{agent}: the service failed three times on {task}: stopping here ({s['fault'][:160]})", flush=True)
                    return 3
                _wait_until(time.time() + 120, f"{agent}: service failure")
                continue
            if s["wait_until"]:
                holds[login] = s["wait_until"] + 60
            break
        if r is None:
            continue
        done += 1
        print(f"{agent} {task} r{a.round}: stop={r['stop']} calls={r.get('calls')} refused={r.get('refused')} "
              f"final={'yes' if r.get('final', {}).get('present') else 'no'}", flush=True)
    print(f"{done} run(s) made; {len(todo) - done} already recorded or left")
    return 0


if __name__ == "__main__":
    sys.exit(main())
