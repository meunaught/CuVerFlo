"""Grade many answers in one workspace. Each answer goes through the same stages as `bench grade`.

    bench grade-many <list> [--tier cpu|all] [--skip-kernelbench] [--tools DIR]

<list> is a text file (or - for standard input) with one answer per line, three fields separated by
tabs: the task (a number or an entry name), the answer (a kernel.rs, or a directory that holds exactly
kernel.rs), and the file to write the grading record to. Empty lines and lines starting with # are
skipped.

What differs from `bench grade`, and what does not:

  the libraries    `bench grade` builds a new workspace for every answer, so every answer waits for
                   Verus to verify the GPU model and the lemma libraries again. They are the same files
                   for every task. Here one workspace holds every task in the list and the libraries
                   are verified once, at the start. Before each answer the harness checks that every
                   library source and every exported file is still what it verified (kbv.verus
                   base_session); if one changed, that answer is not graded.
  the stages       unchanged. An answer is graded by the same function, `grade._grade`, that
                   `bench grade` calls; only the workspace it is handed is an existing one.
  one answer,      each answer is graded in a process of its own, forked after the libraries are
  one process      verified. So nothing an answer's grading loads or changes in memory (a task's
                   adapter, the oracle library, a declared order) reaches the next answer.
  the task's       before each answer the task's files are put back as a new workspace has them: the
  files            build stage writes the answer over the entry's kernel.rs, which reconstruction reads
                   as the scaffold.

An answer whose grading process ends without a record gets a record that says so (`infra_error`), and
the next answer is graded. Exit status: 0 when every answer has a record without an infrastructure
error, 3 otherwise. Whether an answer earns credit is in its record, not in the exit status.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader import grade as G, workspace as W
from kbv.config import Config  # noqa: E402  (grade imported the harness)
from kbv import verus as V  # noqa: E402


class Workspace:
    """One workspace for the given tasks, with the libraries verified once. Use it as a context manager."""

    def __init__(self, tasks: list[Path], tools: Path, log=print):
        self.tasks = {t.name: t for t in tasks}
        if not self.tasks:
            raise ValueError("no task to grade")
        self.tools, self.log = tools, log
        self.scratch = Path(tempfile.mkdtemp(prefix="kbv-grade-many-"))
        self.root = self.scratch / "repo"
        self.count = 0
        self._stack = ExitStack()

    def __enter__(self) -> "Workspace":
        names = sorted(self.tasks)
        W.build(self.tasks[names[0]], self.root, self.tools)
        for name in names[1:]:
            W.add_task(self.root, self.tasks[name])
        self.cfg = Config(self.root)
        self._stack.enter_context(V.base_session(self.cfg))
        t0 = time.monotonic()
        V.build_base(self.cfg, log=lambda *_: None)  # raises if a library does not verify: then nothing is graded
        self.library_seconds = round(time.monotonic() - t0, 1)
        self.log(f"libraries verified once in {self.library_seconds} s; {len(names)} task(s) in the workspace")
        return self

    def __exit__(self, *exc) -> None:
        self._stack.close()
        if os.environ.get("KBV_KEEP_WORKSPACE"):
            self.log(f"workspace kept: {self.scratch}")
        else:
            shutil.rmtree(self.scratch, ignore_errors=True)

    def grade(self, task: Path, answer: Path, tiers: str = "all") -> dict:
        """The grading record of `answer` for `task`, as `grade.grade` returns it."""
        if task.name not in self.tasks:
            raise ValueError(f"task not in this workspace: {task.name}")
        self.count += 1
        scratch = self.scratch / "answers" / f"{self.count:05d}"
        scratch.mkdir(parents=True)
        entry = W.add_task(self.root, task)
        out = scratch / "record.json"
        started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        t0 = time.monotonic()
        sys.stdout.flush(); sys.stderr.flush()
        pid = os.fork()
        if pid == 0:  # the answer's own process: it has the verified libraries and nothing of any other answer
            code = 1
            try:
                record = G._grade(task, answer, self.tools, tiers, scratch, workspace=(self.cfg, entry))
                out.write_text(json.dumps(record), encoding="utf-8")
                code = 0
            except BaseException:  # noqa: BLE001 -- reported by the parent as a grade without a record
                import traceback
                traceback.print_exc()
            finally:
                sys.stdout.flush(); sys.stderr.flush()
                os._exit(code)
        _, status = os.waitpid(pid, 0)
        if status == 0 and out.is_file():
            record = json.loads(out.read_text(encoding="utf-8"))
        else:
            record = {"schema": 1, "task": task.name, "answer": G.shown_answer(answer), "tiers": tiers,
                      "started": started, "stages": {}, "stage_seconds": {},
                      "infra_error": f"the grading process ended without a record (wait status {status})"}
            G.finish(record, t0)
        # the same placeholders as `bench grade` writes: this answer's own directory is its <scratch>
        roots = sorted(dict([(str(scratch), "<scratch>"), (str(scratch.resolve()), "<scratch>"),
                             *G.path_roots(self.scratch, self.tools)]).items(), key=lambda kv: -len(kv[0]))
        record = G.portable(record, roots)
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(self.cfg.build / "kernelbench-runtime", ignore_errors=True)  # one unpacked copy per answer otherwise
        return record


def read_list(path: str) -> list[tuple[Path, Path, Path]]:
    text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    rows = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3 or not all(p.strip() for p in parts):
            raise SystemExit(f"line {n}: expected <task> TAB <answer> TAB <record file>")
        task, answer, out = (p.strip() for p in parts)
        rows.append((W.task_dir(task), Path(answer).resolve(), Path(out).resolve()))
    if not rows:
        raise SystemExit("the list names no answer")
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench grade-many", description=__doc__.split("\n\n")[0])
    p.add_argument("list", help="file with <task> TAB <answer> TAB <record file> per line, or - for standard input")
    p.add_argument("--tier", choices=["cpu", "all"], default="all", help="cpu: stages 1-4 only (no GPU)")
    p.add_argument("--skip-kernelbench", action="store_true", help="leave out stage 7; stage 8 still runs")
    p.add_argument("--tools", help="directory with the pinned tools (default: $KBV_TOOLS or ./.tools)")
    a = p.parse_args(argv)
    if a.skip_kernelbench:
        os.environ["KBV_SKIP_KERNELBENCH"] = "1"  # read by grade._grade, here and in each answer's process
    rows = read_list(a.list)
    tools = W.tools_dir(a.tools)
    credit = infra = 0
    with Workspace(sorted({t for t, _, _ in rows}), tools) as ws:
        for task, answer, out in rows:
            record = ws.grade(task, answer, a.tier)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            credit += bool(record["credit"])
            infra += bool(record.get("infra_error"))
            print(G.summary_line(record), flush=True)
    print(f"graded {len(rows)} answer(s): {credit} with credit, {infra} with an infrastructure error")
    return 3 if infra else 0


if __name__ == "__main__":
    sys.exit(main())
