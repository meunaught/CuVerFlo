"""The container an agent runs in, the same for every agent.

    agent container     the agent program, as a non-root user, on a network with no route anywhere.
                        It sees /work (the task pack), its home directory, and its own image. Nothing
                        else of this machine is mounted: not the benchmark artifact, not other runs.
    door container      sandbox/proxy.py, the only other machine on that network. It passes on HTTPS
                        to the agent program's own model hosts, and verifier calls. It logs every
                        request, passed or refused.

One of each per run, removed when the run stops. What differs between agents is the image (the agent
program and its version) and the list of hosts its model service needs; everything else here is fixed.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .common import A4

DOOR_IMAGE = "python:3.12-slim"
DOOR_PORT = 8080
LIMITS = {"cpus": "4", "memory": "8g", "pids": "2048", "tmp": "2g"}
USER = "1000:1000"
HOME = "/home/agent"
WORK = "/work"


def docker(*args: str, check: bool = True, timeout: float = 120) -> str:
    r = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args[:3])}: {r.stderr.strip()[-600:]}")
    return r.stdout.strip()


def verifier_host() -> str:
    """The address the verifier listens on so that the sandbox's door can reach it.

    Docker on macOS and Windows carries `host.docker.internal` to services on this machine's loopback
    address, so the verifier stays there. Docker on Linux does not: there the door reaches this machine
    at the default bridge's gateway address, so the verifier listens on that address instead (it is
    reachable from containers on this machine only, and every request needs the run's token)."""
    if not sys.platform.startswith("linux"):
        return "127.0.0.1"
    gateway = docker("network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}", check=False)
    return gateway or "172.17.0.1"


def image_id(image: str) -> str | None:
    out = docker("image", "inspect", "--format", "{{.Id}}", image, check=False)
    return out or None


class Sandbox:
    def __init__(self, image: str, allow: list[str], verifier_port: int):
        self.id = uuid.uuid4().hex[:12]
        self.image, self.allow, self.verifier_port = image, list(allow), verifier_port
        self.net, self.door, self.agent = f"a4-net-{self.id}", f"a4-door-{self.id}", f"a4-agent-{self.id}"
        self.started = False

    def start(self) -> None:
        if image_id(self.image) is None:
            raise RuntimeError(f"image not built: {self.image} (run ./study images)")
        docker("network", "create", "--internal", self.net)
        self.started = True
        docker("run", "-d", "--name", self.door, "--cap-drop", "ALL", "--read-only",
               "--add-host", "host.docker.internal:host-gateway",
               "-e", f"A4_ALLOW={','.join(self.allow)}", "-e", f"A4_VERIFIER=host.docker.internal:{self.verifier_port}",
               "-e", f"A4_PROXY_PORT={DOOR_PORT}", "-v", f"{A4 / 'sandbox' / 'proxy.py'}:/proxy.py:ro",
               DOOR_IMAGE, "python", "-u", "/proxy.py")
        docker("network", "connect", "--alias", "door", self.net, self.door)
        for _ in range(100):  # the door says so when it is listening
            if '"kind": "start"' in docker("logs", self.door, check=False):
                return
            time.sleep(0.1)
        raise RuntimeError("the sandbox's door did not start: " + docker("logs", self.door, check=False)[-400:])

    def verify_url(self, path: str) -> str:
        """The verifier's address as the agent's container sees it."""
        return f"http://door:{DOOR_PORT}{path}"

    def env(self) -> dict:
        door = f"http://door:{DOOR_PORT}"
        return {"HOME": HOME, "LANG": "C.UTF-8", "HTTPS_PROXY": door, "HTTP_PROXY": door, "https_proxy": door,
                "http_proxy": door, "NO_PROXY": "door", "no_proxy": "door"}

    def argv(self, work: Path, home: Path, env: dict, cmd: list[str], env_file: Path | None = None) -> list[str]:
        args = ["docker", "run", "--rm", "--init", "--name", self.agent, "--network", self.net, "--user", USER,
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only",
                "--tmpfs", f"/tmp:rw,exec,nosuid,size={LIMITS['tmp']}",
                "--cpus", LIMITS["cpus"], "--memory", LIMITS["memory"], "--pids-limit", LIMITS["pids"],
                "-v", f"{work}:{WORK}", "-v", f"{home}:{HOME}", "-w", WORK]
        for k, v in {**self.env(), **env}.items():
            args += ["-e", f"{k}={v}"]
        if env_file is not None:
            args += ["--env-file", str(env_file)]
        return [*args, self.image, *cmd]

    def kill(self) -> None:
        docker("kill", self.agent, check=False)

    def facts(self) -> dict:
        return {"image": self.image, "image_id": image_id(self.image), "door_image": DOOR_IMAGE,
                "door_image_id": image_id(DOOR_IMAGE), "allow_hosts": self.allow, "limits": LIMITS, "user": USER,
                "root_filesystem": "read-only", "network": "internal, through the door only",
                "docker": docker("version", "--format", "{{.Server.Version}} {{.Server.Os}}/{{.Server.Arch}}", check=False)}

    def close(self, log: Path) -> dict:
        """Save the door's log as `log` and remove everything this run started. Returns counts."""
        counts = {"passed": 0, "refused": 0, "verifier": 0}
        if not self.started:
            return counts
        self.kill()
        time.sleep(0.5)  # the door writes a connection's closing line once the agent's end is gone
        lines = docker("logs", self.door, check=False).splitlines()
        rows = []
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                row = {"kind": "door-output", "text": line[:500]}
            rows.append(row)
            if row.get("kind") == "verifier":
                counts["verifier"] += 1
            elif row.get("kind") in ("connect", "http") and row.get("phase") != "close":  # one per connection
                counts["passed" if row.get("allowed") else "refused"] += 1
        log.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        docker("rm", "-f", self.agent, check=False)
        docker("rm", "-f", self.door, check=False)
        docker("network", "rm", self.net, check=False)
        return counts


def version(image: str, cmd: list[str]) -> dict:
    """What the agent program in `image` says its version is; no network, no mounts."""
    try:
        r = subprocess.run(["docker", "run", "--rm", "--network", "none", "--user", USER, "--read-only",
                            "--tmpfs", "/tmp", "--tmpfs", f"{HOME}:uid=1000,gid=1000", "-e", f"HOME={HOME}", image, *cmd],
                           capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL)
        return {"command": cmd, "returncode": r.returncode, "output": (r.stdout + r.stderr).strip()[:4000]}
    except (OSError, subprocess.TimeoutExpired) as err:
        return {"command": cmd, "error": f"{type(err).__name__}: {err}"[:2000]}
