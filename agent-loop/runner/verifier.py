"""The verifier an agent calls during a run: stages 1 to 4 of the benchmark grader, counted and saved.

It runs outside the agent's workspace, on its own copy of the task, so nothing the agent edits (the
specification, the model, the client script) changes what is checked. The agent reaches it only through
an HTTP endpoint: it sends the bytes of kernel.rs and gets the feedback text back.

The stage functions are the benchmark grader's own (`grader/grade.py`: intake, gates, proof, build).
`bench grade` builds a fresh workspace for every answer, which takes about a minute; this verifier
builds the workspace once per run and reuses it. Two things keep that equal to a fresh grade:
  * the build stage overwrites the workspace's kernel.rs, which reconstruction reads as the scaffold,
    so the scaffold is restored before and after every call;
  * every file received is saved, so a later evaluation can grade it again with plain `bench grade`
    and compare.

This is the feedback of the experiment, not an evaluation of the run: what is saved is what the
verifier computed in order to answer the agent, and nothing here decides whether a run succeeded.

Per call it saves, under <run>/calls/<nn>/: kernel.rs (the bytes received), record.json (the stage
records for stages 1 to 4) and feedback.txt (the text returned). A call past the budget is refused and
counted; the file it carried is saved too, under <run>/refused/<nn>/ unless the same bytes are
already saved in this run. A call on which the verifier itself fails is not counted against the budget.
"""
from __future__ import annotations

import json
import secrets
import shutil
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import feedback
from .common import CPU_STAGES, GPU_STAGES, PASSING, first_cpu_failure, flat, load_bench, now, sha_bytes, write_json

BODY_CAP = (1 << 20) + 1  # one byte past the grader's size limit: enough to fail intake, no more
MAX_INFRA = 3
REFUSED_FILES = 100  # files of refused calls kept per run; later ones are logged by hash only
OTHER_REQUESTS = 1000  # requests that are not a verifier call, logged per run


class Verifier:
    def __init__(self, bench: Path, task: Path, tools: Path, run_dir: Path, budget: int):
        self.G, self.W = load_bench(bench)
        from kbv.config import Config, ConfigError  # noqa: PLC0415
        from kbv import device, entrybuild as EB, verus as V  # noqa: PLC0415
        from kbv.toolchain import build_devlibs  # noqa: PLC0415
        self.ConfigError = ConfigError
        self.task, self.run_dir, self.budget = task, run_dir, budget
        self.calls = self.refused = self.infra = 0
        self.saved: dict[str, str] = {}  # sha256 of every file saved in this run -> its path under the run directory
        self.refused_saved = self.other = 0
        self.lock = threading.Lock()
        self.log = run_dir / "calls.jsonl"
        t0 = time.monotonic()
        self.scratch = Path(tempfile.mkdtemp(prefix="a4-verifier-"))
        entry = self.W.build(task, self.scratch / "repo", tools)
        self.cfg, self.e = Config(self.scratch / "repo"), EB.Entry(entry)
        self.scaffold = (task / "kernel.scaffold.rs").read_bytes()
        self.base = V.build_base(self.cfg, log=lambda *_: None)
        if not V.run(self.cfg, self.e.spec, self.base).ok:
            raise ConfigError("the task's frozen specification failed to verify")
        self.setup_note = None
        try:  # the device libraries are the same for every call: build them before the agent's clock starts
            build_devlibs(self.cfg, log=lambda *_: None)
            device.build_libs(self.cfg, self.cfg.default_sm)
        except ConfigError as err:
            self.setup_note = f"device libraries not prebuilt: {err}"[-2000:]
        self.roots = self.G.path_roots(self.scratch, tools)
        self.environment = self.G.portable(self.G.environment(self.cfg), self.roots)
        self.setup_seconds = round(time.monotonic() - t0, 1)

    # ---------------- one call ----------------

    def call(self, data: bytes, sent: int | None = None) -> tuple[int, str]:
        """Check one kernel.rs. Returns (HTTP status, feedback text): 200 accepted, 422 not accepted,
        429 budget used, 503 the verifier failed. `sent` is the size the caller declared; only the
        first BODY_CAP bytes are read and saved."""
        received = now()
        sent = len(data) if sent is None else sent
        with self.lock:
            if self.calls >= self.budget or self.infra >= MAX_INFRA:
                self.refused += 1
                digest = sha_bytes(data)
                if digest not in self.saved and self.refused_saved < REFUSED_FILES:
                    self.refused_saved += 1
                    self._save(digest, f"refused/{self.refused:02d}/kernel.rs", data)
                self._log({"refused": self.refused, "at": received, "sha256": digest, "bytes": len(data),
                           "sent_bytes": sent, "file": self.saved.get(digest)})
                return 429, feedback.refused(self.budget)
            n = self.calls + 1
            record, extra = self._check(n, data)
            if record.get("infra_error"):
                self.infra += 1
                d = self.run_dir / "infra" / f"{self.infra:02d}"
                d.mkdir(parents=True)
                (d / "kernel.rs").write_bytes(data)
                write_json(d / "record.json", record)
                self._log({"infra": self.infra, "at": received, "sha256": sha_bytes(data), "bytes": len(data)})
                return 503, feedback.not_counted(record["infra_error"])
            self.calls = n
            text = feedback.render(record, self.budget)
            d = self.run_dir / "calls" / f"{n:02d}"
            self._save(sha_bytes(data), f"calls/{n:02d}/kernel.rs", data)
            write_json(d / "record.json", record)
            (d / "feedback.txt").write_text(text, encoding="utf-8")
            failure = first_cpu_failure(record)
            self._log({"call": n, "received": received, "started": record["started"], "seconds": record["seconds"],
                       "sha256": sha_bytes(data), "bytes": len(data), "sent_bytes": sent, "accepted": failure is None,
                       "first_failure": failure, "outcomes": flat(record), **extra})
            return (200 if failure is None else 422), text

    def _check(self, n: int, data: bytes) -> tuple[dict, dict]:
        G, cfg, e = self.G, self.cfg, self.e
        t0 = time.monotonic()
        record = {"schema": 1, "task": self.task.name, "call": n, "tiers": "cpu", "started": now(), "stages": {}}
        S, extra = record["stages"], {}
        try:
            e.kernel.root.write_bytes(self.scaffold)
            sub = self.scratch / "sub" / f"{n:02d}-{self.infra}"
            sub.mkdir(parents=True)
            (sub / "kernel.rs").write_bytes(data)
            S["intake"] = G.intake(sub)
            source = None
            if S["intake"]["outcome"] == "PASS":
                try:
                    source = data.decode("utf-8")
                except UnicodeDecodeError:
                    S["intake"] = {"outcome": "FAIL", "detail": "kernel.rs is not UTF-8 text"}
            if source is not None:
                S["gates"], kernel, _ = G.gates(cfg, e, source)
                if kernel is not None:
                    # reconstruction blanks comments in place; feedback line numbers are the agent's own only if no line moves
                    extra["reconstruction_keeps_lines"] = len(kernel.splitlines()) == len(source.splitlines())
                    S["proof"] = G.proof(cfg, e, kernel, self.base)
                    S["build"], S["ptx"], _, _ = G.build(cfg, e, kernel)
                    extra["verified"], extra["errors"] = S["proof"].get("verified"), S["proof"].get("errors")
                    extra["ptx_sha256"] = S["ptx"].get("sha256")
                    if S["build"]["outcome"] == "INFRA_BLOCKED":
                        record["infra_error"] = "device build blocked: " + S["build"].get("detail", "")[-2000:]
        except (self.ConfigError, RuntimeError, OSError) as err:
            record["infra_error"] = f"{type(err).__name__}: {err}"[-6000:]
        finally:
            e.kernel.root.write_bytes(self.scaffold)
        for k in GPU_STAGES:
            S[k] = G.skip("the verifier's feedback covers stages 1 to 4")
        G.finish(record, t0)
        for verdict in ("credit", "quarantine"):  # the grader's verdicts on a whole answer; a call has none
            record.pop(verdict, None)
        return G.portable(record, self.roots), extra

    def _save(self, digest: str, rel: str, data: bytes) -> None:
        path = self.run_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.saved.setdefault(digest, rel)

    def _log(self, row: dict) -> None:
        with self.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    # ---------------- the endpoint ----------------

    def serve(self, host: str = "127.0.0.1") -> str:
        """Start the HTTP endpoint on a free port of `host` and return its URL (it carries a per-run token)."""
        token, verifier = secrets.token_urlsafe(16), self

        class Handler(BaseHTTPRequestHandler):
            def other(self):
                """A request that is not a verifier call: answered 404 and logged, with the token left out."""
                if verifier.other < OTHER_REQUESTS:
                    verifier.other += 1
                    verifier._log({"other_request": self.command, "path": self.path.replace(token, "<token>")[:500], "at": now()})
                self.send_error(404)

            do_GET = do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = other  # noqa: N815

            def do_POST(self):  # noqa: N802
                if self.path != f"/{token}/verify":
                    self.other()
                    return
                length = int(self.headers.get("Content-Length") or 0)
                data = self.rfile.read(min(length, BODY_CAP))
                left = min(length - len(data), 64 << 20)  # read what is not kept, so the sender gets its answer
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 16))
                    if not chunk:
                        break
                    left -= len(chunk)
                try:
                    status, text = verifier.call(data, length)
                except Exception as err:  # noqa: BLE001 -- a bug here must not look like the agent's failure
                    status, text = 503, feedback.not_counted(f"{type(err).__name__}: {err}")
                    verifier.infra += 1
                    row = {"infra": verifier.infra, "at": now(), "sha256": sha_bytes(data), "bytes": len(data),
                           "unhandled": f"{type(err).__name__}: {err}"[:2000]}
                    try:  # the file is kept even when the verifier itself broke on it
                        target = verifier.run_dir / "infra" / f"{verifier.infra:02d}" / "kernel.rs"
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(data)
                    except OSError as failed:
                        row["file_not_saved"] = str(failed)[:500]
                    verifier._log(row)
                body = text.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer((host, 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://{host}:{self.server.server_address[1]}/{token}/verify"

    def close(self, keep: bool = False) -> None:
        if getattr(self, "server", None):
            self.server.shutdown()
            self.server.server_close()
        if not keep:
            shutil.rmtree(self.scratch, ignore_errors=True)


__all__ = ["Verifier", "CPU_STAGES", "PASSING"]
