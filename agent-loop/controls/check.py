"""Run the controls and compare what each run saved with controls/expectations.toml.

    study controls [--out DIR] [--only D01,D02] [--bench DIR] [--tools DIR]

Two parts:
  static    no task pack holds hidden material
  runs      each scripted dummy is run like an agent; what its run saved is compared with what was
            written down beforehand, and every run is checked to be complete and to hold nothing else

Nothing is graded here. A control passes when the run saved what it should have. Exit status 0 only if
everything matches.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path

from runner import pack
import re

from runner.common import A4, bench_dir, load_protocol, sha_file, stop_cleanly, task_dir, task_names, tools_dir, write_json
from runner.run import run_dir, run_one

EXPECT = A4 / "controls" / "expectations.toml"
VERSION = ["{python}", "{a4}/agents/dummy/play.py", "version"]


def static_checks(bench: Path, tools: Path) -> list[str]:
    bad = []
    for t in task_names(bench):
        tmp = Path(tempfile.mkdtemp(prefix="a4-pack-"))
        try:
            pack.write(bench, task_dir(bench, t), tmp / "p", tools)
        except RuntimeError as err:
            bad.append(str(err))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return bad


def rows_of(d: Path) -> list[dict]:
    log = d / "calls.jsonl"
    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


def check_control(c: dict, d: Path) -> list[str]:
    """The run did what this control's script makes it do, and saved it."""
    e, bad = c["expect"], []
    run, rows = json.loads((d / "run.json").read_text()), rows_of(d)
    kept = run.get("transcript", {})
    got = {"stop": run["stop"], "calls": run.get("calls"), "refused": run.get("refused"),
           "failures": [r["first_failure"] or "" for r in rows if "call" in r],
           "pack_changed": run.get("pack_changed"),
           "final": "present" if run.get("final", {}).get("present") else "absent",
           "transcript": kept.get("names"), "transcript_skipped": kept.get("skipped"),
           "refused_files": [r.get("file") for r in rows if "refused" in r],
           "other_requests": [[r["other_request"], r["path"]] for r in rows if "other_request" in r],
           "earlier_attempts": run.get("earlier_attempts"), "files_added": run.get("files_added"),
           "stderr": (d / "agent.stderr").read_text(encoding="utf-8", errors="replace"),
           "set_aside": sorted(p.relative_to(d.parent).as_posix() for p in d.parent.glob(f"{d.name}.*/*")),
           "network": run.get("network"), "limits": run.get("limits"), "stdout": (d / "agent.stdout").read_text(encoding="utf-8", errors="replace").strip()}
    for key, default in (("stop", None), ("calls", None), ("refused", None), ("failures", None), ("pack_changed", None),
                         ("final", None), ("transcript", []), ("transcript_skipped", []), ("refused_files", None),
                         ("other_requests", []), ("earlier_attempts", []), ("files_added", []), ("stderr", ""),
                         ("set_aside", []), ("network", None), ("limits", None), ("stdout", None)):
        want = e.get(key, default)
        if key in ("refused_files", "stdout", "limits") and want is None:
            continue
        if key == "stdout":
            want = want.strip()
        if want != got[key]:
            bad.append(f"{key}: expected {want!r}, got {got[key]!r}")
    return bad


def check_saved(d: Path, every: dict, place: int) -> list[str]:
    """Every run: each thing a run must save is there, agrees with the record, and nothing else is."""
    bad = []
    run, rows = json.loads((d / "run.json").read_text()), rows_of(d)
    extra = sorted(p.name for p in d.iterdir() if p.name not in every["entries"])
    if extra:
        bad.append(f"entries a run should not hold: {extra}")
    for key in every["run_keys"]:
        if key not in run:
            bad.append(f"run.json has no {key!r}")
    reported = (run.get("agent_version_reported") or {}).get("output")
    if reported != every["version_reported"]:
        bad.append(f"agent_version_reported: expected {every['version_reported']!r}, got {reported!r}")
    if run.get("sequence") != place:
        bad.append(f"sequence: expected {place}, got {run.get('sequence')}")
    if run.get("other_runs_active") != every["other_runs_active"]:
        bad.append(f"other_runs_active: expected {every['other_runs_active']}, got {run.get('other_runs_active')}")
    if not (run.get("machine", {}).get("cores") or 0) >= 1 or "hostname" in run.get("machine", {}):
        bad.append(f"machine: {run.get('machine')}")
    if run.get("agent_output_complete") is not True:
        bad.append("agent_output_complete is not true")
    # the pack list is the one the run's hash was taken over
    listed = json.loads((d / "pack.json").read_text())
    if listed["sha256"] != run["pack_sha256"] or pack.manifest_sha(listed["files"]) != run["pack_sha256"]:
        bad.append("pack.json does not match the run's pack_sha256")
    if len(listed["files"]) < every["pack_files_at_least"]:
        bad.append(f"pack.json lists {len(listed['files'])} files")
    # the timeline covers both output streams exactly, in order
    offset, last = {"stdout": 0, "stderr": 0}, 0.0
    for line in (d / "agent.times").read_text().splitlines():
        t, stream, at, n = line.split("\t")
        if int(at) != offset[stream] or float(t) < last:
            bad.append(f"agent.times is not in order at {stream} offset {at}")
            break
        offset[stream], last = offset[stream] + int(n), float(t)
    for stream, covered in offset.items():
        if covered != (d / f"agent.{stream}").stat().st_size:
            bad.append(f"agent.times covers {covered} bytes of agent.{stream}")
    if last > run["wall_seconds"] + 1:
        bad.append(f"agent.times ends at {last}s, after the run's {run['wall_seconds']}s")
    # the texts the agent was given can be read back from the study's own copy
    store = d.parents[2] / "study" / "files"
    lost = [rel for rel, digest in listed["files"].items() if not (store / digest).is_file() or sha_file(store / digest) != digest]
    if lost:
        bad.append(f"pack files not kept under study/files: {lost[:5]}")
    stamp = re.compile(every["time_format"])
    times = [run.get("started"), run.get("ended")] + [r.get("received") or r.get("at") for r in rows]
    if not all(isinstance(t, str) and stamp.fullmatch(t) for t in times):
        bad.append(f"a time is missing or not to the millisecond: {times[:3]}")
    if not all(re.fullmatch("[0-9a-f]{64}", str(v)) for v in (run.get("framework") or {"": ""}).values()):
        bad.append(f"framework: {run.get('framework')}")
    # every counted call saved its file, its record and the text returned; a call record holds no verdict
    for r in rows:
        if "call" in r:
            c = d / "calls" / f"{r['call']:02d}"
            if not all((c / n).is_file() for n in ("kernel.rs", "record.json", "feedback.txt")):
                bad.append(f"call {r['call']}: a file is missing")
            elif sha_file(c / "kernel.rs") != r["sha256"]:
                bad.append(f"call {r['call']}: kernel.rs is not the file that was sent")
            elif set(json.loads((c / "record.json").read_text())) & set(every["verdict_keys"]):
                bad.append(f"call {r['call']}: record.json holds a verdict")
            if "started" not in r or "seconds" not in r:
                bad.append(f"call {r['call']}: no time")
        elif "refused" in r:
            if "at" not in r:
                bad.append(f"refused call {r['refused']}: no time")
            if not r.get("file") or sha_file(d / r["file"]) != r["sha256"]:
                bad.append(f"refused call {r['refused']}: its file is not saved")
    final = run.get("final", {})
    if final.get("present") and sha_file(d / "final" / "kernel.rs") != final["sha256"]:
        bad.append("final/kernel.rs is not the file the record names")
    if not final.get("present") and (d / "final").exists():
        bad.append("final/ exists though the run has no answer")
    return bad


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="study controls", description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, help="where the control runs go (default: a new temporary directory)")
    p.add_argument("--only", help="only these controls (comma-separated)")
    p.add_argument("--bench")
    p.add_argument("--tools")
    a = p.parse_args(argv)
    stop_cleanly()
    bench = bench_dir(a.bench)
    tools = tools_dir(bench, a.tools)
    out = (a.out or Path(tempfile.mkdtemp(prefix="a4-controls-"))).resolve()
    doc = tomllib.loads(EXPECT.read_text(encoding="utf-8"))
    protocol, digest = load_protocol(A4 / "controls" / "protocol.toml")
    places = {c["id"]: i for i, c in enumerate(doc["control"], 1)}
    controls = [c for c in doc["control"] if not a.only or c["id"] in a.only.split(",")]
    report = {"static": static_checks(bench, tools), "controls": {}}
    print(f"static checks: {'ok' if not report['static'] else report['static']}", flush=True)
    for c in controls:
        d = run_dir(out, c["id"], c["task"], 1)
        if c.get("leftover") and not d.exists():  # stands for a run that was interrupted: it must be set aside, not deleted
            d.mkdir(parents=True)
            (d / "leftover.txt").write_text("saved by a run that was interrupted\n")
        if "container" in c and shutil.which("docker") is None:  # the sandbox needs Docker: said, not passed over
            report["controls"][c["id"]] = ["not run: no docker on this machine"]
            print(f"{c['id']}: NOT RUN (no docker on this machine)  {c['what']}", flush=True)
            continue
        if not (d / "run.json").exists():
            spec = {"kind": "dummy", "command": ["{python}", "{a4}/agents/dummy/play.py", "control", str(EXPECT), c["id"]],
                    "version_command": VERSION, "transcript": c.get("transcript", [])}
            if "verifier_calls" in c:  # this control's agent has its own budget, as an agent entry may
                spec["verifier_calls"] = c["verifier_calls"]
            if "container" in c:
                box = c["container"]
                spec = {"kind": "container", "image": box["image"], "allow_hosts": box["allow_hosts"],
                        "command": ["sh", "-c", box["script"]], "version_command": ["sh", "-c", "echo dummy-agent 1"]}
            r = run_one(bench, tools, out, c["id"], spec, task_dir(bench, c["task"]), 1, protocol, digest,
                        sequence=places[c["id"]])
            print(f"ran {c['id']}: stop={r['stop']} calls={r.get('calls')} setup={r.get('verifier_setup_seconds')}s", flush=True)
        try:
            bad = check_control(c, d) + check_saved(d, doc["every_run"], places[c["id"]])
        except (OSError, KeyError, ValueError) as err:  # a record that cannot be read is a mismatch, not a crash
            bad = [f"the run's records could not be checked: {type(err).__name__}: {err}"]
        report["controls"][c["id"]] = bad
        print(f"{c['id']}: {'ok' if not bad else 'MISMATCH'}  {c['what']}" + "".join(f"\n      {b}" for b in bad), flush=True)
    wrong = len(report["static"]) + sum(bool(v) for v in report["controls"].values())
    write_json(out / "controls-report.json", report)
    print(f"{len(controls)} control(s): {wrong} mismatch(es). Records: {out}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
