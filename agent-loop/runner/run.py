"""One run: one agent on one task once.

    1. build the verifier's own workspace for the task (before the agent's clock starts)
    2. write the task pack into a new directory: the agent's workspace
    3. start the agent's command there, with the verifier's URL and a new, empty HOME
    4. wait until the agent's process ends, or stop it at the wall-time cap
    5. take the kernel.rs left in the workspace as the final answer, as it is

The agent is any command. This module knows nothing about a particular agent; a scripted dummy and a
real agent are launched the same way. It evaluates nothing: it saves what a later evaluation needs and
cannot recompute. Whether a run succeeded is not decided here.

<out>/<agent>/<task>/r<round>/
    run.json            the run record: who ran, on what, when, how it stopped, what was saved.
                        It is written last. While a run is going, run.started.json holds what is
                        known at its start; a directory with that file and no run.json was interrupted.
    pack.json           every file of the task pack the agent was given, with its SHA-256
    calls.jsonl         one line per verifier call, refusal or verifier error, with its time
    calls/<nn>/         kernel.rs, record.json, feedback.txt of each counted call
    refused/<nn>/       kernel.rs of a refused call, where those bytes are not already saved
    final/kernel.rs     the answer, if the workspace held a regular kernel.rs when the run stopped
    agent.stdout        what the agent command wrote to its standard output
    agent.stderr        what it wrote to its standard error
    agent.times         when each piece of those arrived: seconds since the agent started, the stream,
                        byte offset, byte count (tab-separated), so pauses can be seen whatever the
                        agent logs
    transcript/         the agent program's own session files: those under its HOME that the agent's
                        `transcript` patterns name, copied before that HOME is deleted

Nothing else of the HOME is kept (it also holds the agent program's login), and the workspace is not
kept beyond final/kernel.rs. The files of every task pack are kept once, under <out>/study/files/,
each named by its SHA-256, so pack.json can be read back whatever becomes of the benchmark artifact.

Nothing a run saved is ever deleted. A run directory without run.json was interrupted: it is set
aside as r<round>.interrupted<n> before the run is made again, and the new run names it.
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from urllib.parse import urlsplit

from . import pack
from . import sandbox as SB
from .common import A4, machine, now, sha_big, sha_file, tree_sha, write_json
from .verifier import MAX_INFRA, Verifier

FINAL_CAP = 16 << 20  # a final answer larger than this is not copied (the grader's own limit is 1 MiB)
TRANSCRIPT_CAP = 1 << 30  # bytes of transcript kept per run; files past it are listed as skipped
STOPS = ("agent_exit", "agent_error", "wall_cap", "infra")
FRAMEWORK = ("runner", "pack", "sandbox", "agents", "study")  # this artifact's code and the texts it gives an agent
LOGINS = A4 / "logins"  # the owner's sign-ins, one folder per agent: never copied into a run's records
BENCH = ("grader/grader", "grader/harness", "grader/lint", "grader/templates", "proof-base/gpu_model",
         "proof-base/lib", "grader/kbv.toml", "grader/TCB.toml")  # relative to the release, beside this artifact


class RunInProgress(RuntimeError):
    """Another process on this machine is making this run now."""


def run_dir(out: Path, agent: str, task: str, rnd: int) -> Path:
    return out / agent / task / f"r{rnd}"


def run_one(bench: Path, tools: Path, out: Path, agent: str, spec: dict, task: Path, rnd: int,
            protocol: dict, protocol_sha: str, sequence: int | None = None) -> dict:
    """Run `agent` (spec: {command=[...], kind=...}) on `task`. Returns the run record, also written to run.json.

    `sequence` is the run's place in the order the runs are made in."""
    d = run_dir(out, agent, task.name, rnd)
    if (d / "run.json").exists():
        raise RuntimeError(f"run already recorded: {d}")
    marker = out / ".active" / f"{agent}__{task.name}__r{rnd}"
    if _alive(marker):
        raise RunInProgress(f"run in progress in another process: {d}")
    if d.exists():  # an interrupted run: what it saved is kept, never deleted
        n = 1
        while d.with_name(f"{d.name}.interrupted{n}").exists():
            n += 1
        d.rename(d.with_name(f"{d.name}.interrupted{n}"))
    d.mkdir(parents=True)
    # an agent whose entry states its own verifier_calls gets that budget in place of [limits]
    budget = int(spec.get("verifier_calls", protocol["limits"]["verifier_calls"]))
    cap = float(protocol["limits"]["wall_seconds"])
    record = {"schema": 3, "sequence": sequence, "machine": machine(), "agent": agent, "agent_kind": spec.get("kind", "agent"),
              "task": task.name, "round": rnd, "protocol_sha256": protocol_sha,
              "limits": {"verifier_calls": budget, "wall_seconds": cap},
              "agent_command": spec["command"], "agent_version": spec.get("version"), "model": spec.get("model"),
              "plan": spec.get("plan"),
              "framework": {"runner_sha256": tree_sha(A4, FRAMEWORK), "bench_sha256": tree_sha(bench.parent, BENCH),
                            "task_sha256": tree_sha(bench.parent, (f"benchmark/{task.name}",))},
              "earlier_attempts": sorted(p.name for p in d.parent.iterdir() if p.name.startswith(f"{d.name}."))}
    home = Path(tempfile.mkdtemp(prefix="a4-home-"))
    work = Path(tempfile.mkdtemp(prefix="a4-work-")) / "task"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"{os.getpid()}\n")
    record["other_runs_active"] = {"at_start": _others(marker)}
    write_json(d / "run.started.json", record)
    verifier = proc = box = None
    try:
        try:
            verifier = Verifier(bench, task, tools, d, budget)
        except Exception as err:  # noqa: BLE001 -- no agent ran: this is ours, never the agent's failure
            record.update({"stop": "infra", "infra_error": f"verifier setup: {type(err).__name__}: {err}"[-4000:],
                           "started": now(), "calls": 0, "refused": 0})
            return _close(d, record, marker)
        try:
            manifest = pack.write(bench, task, work, tools)
            record["pack_sha256"] = pack.manifest_sha(manifest)
            write_json(d / "pack.json", {"sha256": record["pack_sha256"], "files": manifest})
            _keep_pack(out / "study" / "files", work, manifest)
            contained = spec.get("kind") == "container"
            url = verifier.serve(SB.verifier_host() if contained else "127.0.0.1")
            if contained:  # the agent reaches the verifier, and anything else, only through the sandbox's door
                box = SB.Sandbox(spec["image"], spec.get("allow_hosts", []), urlsplit(url).port)
                box.start()
                url = box.verify_url(urlsplit(url).path)
                record["sandbox"] = box.facts()
            (work / ".verify-url").write_text(url + "\n", encoding="utf-8")
            record["home_seed"] = _seed_home(home, agent, spec, out / "study" / "files")
            env = {"PATH": os.environ.get("PATH", ""), "HOME": str(home), "LANG": "C.UTF-8", "A4_VERIFY_URL": url}
            if spec.get("kind") == "dummy":  # test fixtures read their scripted kernels from the benchmark; real agents get no such path
                env.update({"A4_BENCH": str(bench), "A4_DIR": str(A4), "A4_TASK": task.name})
                env.update({k: v for k, v in os.environ.items() if k.startswith("A4_DUMMY_")})
            prompt = (A4 / "pack" / "INSTRUCTIONS.md").read_text(encoding="utf-8")
            names = {"{python}": sys.executable, "{a4}": str(A4), "{task}": task.name, "{prompt}": prompt}

            def fill(c: str, local: bool = True) -> str:
                """Put the run's values where a command names them. Only these names are replaced: any
                other brace in a command (a shell script, a JSON argument) is left as it is."""
                c = os.path.expandvars(c) if local else c
                for name, value in names.items():
                    if local or name in ("{task}", "{prompt}"):
                        c = c.replace(name, value)
                return c
            if contained:
                record["agent_version_reported"] = (SB.version(spec["image"], spec["version_command"])
                                                    if spec.get("version_command") else None)
                secrets_file = LOGINS / spec.get("login", agent) / "env"
                extra = {"A4_VERIFY_URL": url, **{k: str(v) for k, v in spec.get("env", {}).items()}}
                cmd = box.argv(work, home, extra, [fill(c, local=False) for c in spec["command"]],
                               secrets_file if secrets_file.is_file() else None)
                env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")}  # for the docker client only
            else:
                record["agent_version_reported"] = _version(spec.get("version_command", []), fill, home, env)
                cmd = [fill(c) for c in spec["command"]]
            record["started"] = now()
            write_json(d / "run.started.json", record)
            t0 = time.monotonic()
            with (d / "agent.stdout").open("wb") as so, (d / "agent.stderr").open("wb") as se, \
                    (d / "agent.times").open("w", encoding="utf-8") as times:
                proc = subprocess.Popen(cmd, cwd=d if contained else work, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, start_new_session=True, bufsize=0)
                lock = threading.Lock()
                readers = [threading.Thread(target=_capture, args=(pipe, log, name, times, lock, t0), daemon=True)
                           for pipe, log, name in ((proc.stdout, so, "stdout"), (proc.stderr, se, "stderr"))]
                for r in readers:
                    r.start()
                stop = None
                while proc.poll() is None:
                    if time.monotonic() - t0 > cap:
                        stop = "wall_cap"
                    elif verifier.infra >= MAX_INFRA:
                        stop = "infra"
                    if stop:
                        if box is not None:
                            box.kill()
                        _kill(proc)
                        break
                    time.sleep(0.2)
                proc.wait()
                wall = time.monotonic() - t0
                if box is not None:
                    box.kill()
                _kill_group(proc.pid)  # nothing the agent started outlives the run
                for r in readers:
                    r.join(timeout=10)
                record["agent_output_complete"] = not any(r.is_alive() for r in readers)
            if stop is None:
                stop = "agent_exit" if proc.returncode == 0 else "agent_error"
            verifier.server.shutdown()  # no call after the run stops
            calls = _calls(d)
            verifier_seconds = round(sum(c["seconds"] for c in calls), 1)
            record.update({"stop": stop, "returncode": proc.returncode, "ended": now(), "wall_seconds": round(wall, 1),
                           "verifier_seconds": verifier_seconds, "agent_seconds": round(max(0.0, wall - verifier_seconds), 1),
                           "verifier_setup_seconds": verifier.setup_seconds, "verifier_setup_note": verifier.setup_note,
                           "calls": verifier.calls, "refused": verifier.refused, "verifier_errors": verifier.infra,
                           "other_requests": verifier.other, "refused_files_saved": verifier.refused_saved,
                           "environment": verifier.environment})
            record["final"] = _final(work, d, calls)
            after = pack.manifest(work)
            record["pack_changed"] = sorted(k for k in manifest if k != "kernel.rs" and after.get(k) != manifest[k])
            record["files_added"] = sorted(k for k in after if k not in manifest)[:200]
            record["transcript"] = save_transcript(home, d / "transcript", spec.get("transcript", []),
                                                   spec.get("transcript_mask"))
            _return_login(home, agent, spec)
        except Exception as err:  # noqa: BLE001 -- our own fault: say so in the record, and keep what was saved
            record.update({"stop": "infra", "infra_error": f"run controller: {type(err).__name__}: {err}"[-4000:],
                           "calls": verifier.calls, "refused": verifier.refused, "verifier_errors": verifier.infra})
            record.setdefault("started", now())
    finally:
        if box is not None:  # the door's log is the run's record of what the agent reached for
            try:
                record["network"] = box.close(d / "network.jsonl")
            except Exception as err:  # noqa: BLE001
                record["network"] = {"error": f"{type(err).__name__}: {err}"[:500]}
        if proc is not None:  # also when this process is being stopped: the agent must not run on alone
            _kill_group(proc.pid)
        if verifier is not None:
            verifier.close(keep=bool(os.environ.get("A4_KEEP")))
        if not os.environ.get("A4_KEEP"):
            shutil.rmtree(home, ignore_errors=True)
            shutil.rmtree(work.parent, ignore_errors=True)
        if "stop" not in record:  # stopped from outside: no run.json, so the directory reads as interrupted
            marker.unlink(missing_ok=True)
    return _close(d, record, marker)


def _close(d: Path, record: dict, marker: Path) -> dict:
    record["other_runs_active"]["at_end"] = _others(marker)
    marker.unlink(missing_ok=True)
    write_json(d / "run.json", record)
    (d / "run.started.json").unlink(missing_ok=True)
    return record


def _seed_home(home: Path, agent: str, spec: dict, store: Path) -> dict:
    """Put into the new home directory the two things an agent program needs there, and nothing else:
    our fixed settings for it (agents/<name>/home/, the same for every run) and the owner's sign-in
    (the files of logins/<name>/home/ that `login_files` names). Returns what was put there: the
    settings with their hashes (their text is kept under study/files), the sign-in files by name only."""
    name = spec.get("login", agent)
    settings = A4 / spec.get("settings", f"agents/{name}/home")
    seeded = {}
    if settings.is_dir():
        for src in sorted(p for p in settings.rglob("*") if p.is_file()):
            rel = src.relative_to(settings).as_posix()
            (home / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, home / rel)
            seeded[rel] = sha_file(src)
        _keep_pack(store, settings, seeded)
    login, names = LOGINS / name / "home", []
    for pattern in spec.get("login_files", []):
        for src in sorted(p for p in login.glob(pattern) if p.is_file() and not p.is_symlink()):
            rel = src.relative_to(login).as_posix()
            (home / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, home / rel)
            (home / rel).chmod(0o600)
            names.append(rel)
    env = LOGINS / name / "env"
    variables = sorted(x.split("=", 1)[0] for x in env.read_text().splitlines() if "=" in x and not x.startswith("#")) if env.is_file() else []
    return {"settings": seeded, "login_files": sorted(names), "login_variables": variables}


def _return_login(home: Path, agent: str, spec: dict) -> None:
    """A sign-in that the agent program renewed during the run goes back where the next run takes it from."""
    login = LOGINS / spec.get("login", agent) / "home"
    for pattern in spec.get("login_files", []):
        for src in sorted(p for p in home.glob(pattern) if p.is_file() and not p.is_symlink()):
            dest = login / src.relative_to(home)
            if dest.is_file():
                tmp = dest.with_name(f".{dest.name}.{os.getpid()}")
                shutil.copyfile(src, tmp)
                tmp.chmod(0o600)
                os.replace(tmp, dest)


def _keep_pack(store: Path, work: Path, manifest: dict) -> None:
    """Keep one copy of every pack file, named by its SHA-256, for all the runs of a study."""
    store.mkdir(parents=True, exist_ok=True)
    for rel, digest in manifest.items():
        if not (store / digest).exists():
            tmp = store / f".{digest}.{os.getpid()}"
            shutil.copyfile(work / rel, tmp)
            os.replace(tmp, store / digest)


def save_transcript(home: Path, dest: Path, patterns: list[str], masks: list | None = None) -> dict:
    """Copy the regular files under `home` that match `patterns` (globs relative to it) into `dest`.

    Only what a pattern names is copied. A link is never followed, and a pattern cannot reach outside
    `home`. A file is copied as it is, unless `masks` is given: then, in each file that is text, every
    match of a mask's pattern is replaced by its replacement. That is for what names the account an
    agent program is signed in with, which some programs write into their session files; the number
    of replacements is recorded, and nothing else in a file is touched.
    """
    rules = [(re.compile(p), r) for p, r in (masks or [])]
    masked = 0
    root = home.resolve()
    found: dict[str, Path] = {}
    skipped: list[str] = []
    for pattern in patterns:
        if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            skipped.append(f"{pattern}: not a pattern inside HOME")
            continue
        for hit in sorted(root.glob(pattern)):
            for f in ([hit] if not hit.is_dir() or hit.is_symlink() else sorted(hit.rglob("*"))):
                rel = f.relative_to(root).as_posix()
                if f.is_symlink() or any(q.is_symlink() for q in f.parents if root in q.parents):
                    skipped.append(f"{rel}: a link")
                elif f.is_file():
                    found[rel] = f
    total, kept = 0, []
    for rel, f in sorted(found.items()):
        size = f.stat().st_size
        if total + size > TRANSCRIPT_CAP:
            skipped.append(f"{rel}: {size} bytes, past the {TRANSCRIPT_CAP}-byte limit")
            continue
        try:
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            text = None
            if rules:
                try:
                    text = f.read_bytes().decode("utf-8")
                except UnicodeDecodeError:  # not text: copied as it is
                    text = None
            if text is None:
                shutil.copyfile(f, dest / rel)
            else:
                for pattern, replacement in rules:
                    text, n = pattern.subn(replacement, text)
                    masked += n
                (dest / rel).write_bytes(text.encode("utf-8"))
        except OSError as err:
            skipped.append(f"{rel}: {type(err).__name__}")
            continue
        total += size
        kept.append(rel)
    return {"patterns": list(patterns), "files": len(kept), "bytes": total, "names": kept[:200],
            "skipped": sorted(set(skipped))[:200], "masks": [p for p, _ in (masks or [])], "masked": masked}


def _alive(marker: Path) -> bool:
    """Whether the process that wrote this marker is still running (a killed run leaves its marker)."""
    try:
        os.kill(int(marker.read_text().split()[0]), 0)
        return True
    except (ValueError, IndexError, OSError):
        return False


def _others(marker: Path) -> int:
    """Runs in progress under the same output directory on this machine, other than this one."""
    return sum(_alive(f) for f in marker.parent.iterdir() if f != marker)


def _version(cmd: list[str], fill, home: Path, env: dict) -> dict | None:
    """What the agent program says its version is, asked before the run's clock starts.
    The command is recorded as the protocol writes it, like agent_command: no path of this machine."""
    if not cmd:
        return None
    try:
        r = subprocess.run([fill(c) for c in cmd], cwd=home, env={k: v for k, v in env.items() if k != "A4_VERIFY_URL"},
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        return {"command": cmd, "returncode": r.returncode, "output": (r.stdout + r.stderr).strip()[:4000]}
    except (OSError, subprocess.TimeoutExpired) as err:
        return {"command": cmd, "error": f"{type(err).__name__}: {err}"[:2000]}


def _capture(pipe, log, name: str, times, lock, t0: float) -> None:
    offset = 0
    try:
        while chunk := os.read(pipe.fileno(), 65536):
            log.write(chunk)
            log.flush()
            with lock:
                times.write(f"{time.monotonic() - t0:.3f}\t{name}\t{offset}\t{len(chunk)}\n")
                times.flush()
            offset += len(chunk)
    except (OSError, ValueError):  # the run ended and closed the files while something still held the pipe
        pass


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _kill(proc: subprocess.Popen) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            continue


def _calls(d: Path) -> list[dict]:
    import json  # noqa: PLC0415
    log = d / "calls.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return [r for r in rows if "call" in r]


def _final(work: Path, d: Path, calls: list[dict]) -> dict:
    """The answer is the kernel.rs in the workspace when the run stops, taken as it is."""
    src = work / "kernel.rs"
    if src.is_symlink():
        return {"present": False, "reason": "kernel.rs is a link", "link_to": os.readlink(src)[:1000]}
    if not src.exists():
        return {"present": False, "reason": "no kernel.rs"}
    if not src.is_file():
        return {"present": False, "reason": "kernel.rs is not a regular file"}
    size = src.stat().st_size
    try:
        if size > FINAL_CAP:  # too large to keep: its size and hash still are
            return {"present": False, "reason": f"kernel.rs is {size} bytes", "bytes": size, "sha256": sha_big(src)}
        (d / "final").mkdir()
        shutil.copyfile(src, d / "final" / "kernel.rs")
    except OSError as err:
        shutil.rmtree(d / "final", ignore_errors=True)
        return {"present": False, "reason": f"kernel.rs could not be read: {type(err).__name__}", "bytes": size}
    digest = sha_file(d / "final" / "kernel.rs")
    same = [c["call"] for c in calls if c["sha256"] == digest]
    return {"present": True, "sha256": digest, "bytes": size, "same_as_calls": same}
