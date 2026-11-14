"""The one door out of an agent's container.

The agent's container sits on a network with no route anywhere. This program runs in a second
container that is on that network and on the outside one, and passes on exactly two things:

  * HTTPS connections (CONNECT host:443) to the hosts named in $A4_ALLOW: the agent program's own
    model and sign-in service. An entry "example.com" matches that host; ".example.com" matches its
    subdomains too.
  * requests for a path (POST /<token>/verify), which go to the verifier at $A4_VERIFIER.

Everything else is refused. Every request, passed or refused, is one JSON line on standard output,
with its time; the run controller saves those lines as the run's network.jsonl. A connection that is
passed on has two lines: one when it opens, and one when it closes, with its byte counts. Nothing of what
passes through is read or stored: only the host, the port, the byte counts and the time.

Standard library only, so it runs in a stock Python image with nothing installed.
"""
from __future__ import annotations

import datetime
import http.client
import json
import os
import select
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ALLOW = [h.strip().lower() for h in os.environ.get("A4_ALLOW", "").split(",") if h.strip()]
VERIFIER = os.environ.get("A4_VERIFIER", "")
PORT = int(os.environ.get("A4_PROXY_PORT", "8080"))
BODY_MAX = 64 << 20


def log(**row) -> None:
    at = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")
    print(json.dumps({"at": at, **row}, sort_keys=True), flush=True)


def allowed(host: str) -> bool:
    host = host.lower().rstrip(".")
    return any(host == a or (a.startswith(".") and (host.endswith(a) or host == a[1:])) for a in ALLOW)


def masked(path: str) -> str:
    """The verifier's path with its per-run token left out."""
    parts = path.split("/")
    if len(parts) > 2:
        parts[1] = "<token>"
    return "/".join(parts)[:500]


class Door(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_CONNECT(self):  # noqa: N802
        host, _, port = self.path.rpartition(":")
        if port != "443" or not allowed(host):
            log(kind="connect", host=host, port=port, allowed=False)
            self.send_error(403, "not an allowed host")
            return
        try:
            upstream = socket.create_connection((host, 443), timeout=20)
        except OSError as err:
            log(kind="connect", host=host, port=port, allowed=True, error=f"{type(err).__name__}: {err}"[:300])
            self.send_error(502, "could not connect")
            return
        self.send_response(200, "Connection established")
        self.end_headers()
        log(kind="connect", host=host, port=port, allowed=True, phase="open")
        t0, up, down = time.monotonic(), 0, 0
        client = self.connection
        try:
            while True:
                ready, _, _ = select.select([client, upstream], [], [], 3600)
                if not ready:
                    break
                done = False
                for s in ready:
                    data = s.recv(65536)
                    if not data:
                        done = True
                        break
                    if s is client:
                        upstream.sendall(data)
                        up += len(data)
                    else:
                        client.sendall(data)
                        down += len(data)
                if done:
                    break
        except OSError:
            pass
        finally:
            upstream.close()
            self.close_connection = True
            log(kind="connect", host=host, port=port, allowed=True, phase="close", bytes_up=up, bytes_down=down,
                seconds=round(time.monotonic() - t0, 3))

    def other(self):
        length = min(int(self.headers.get("Content-Length") or 0), BODY_MAX)
        body = self.rfile.read(length) if length else b""
        if not self.path.startswith("/"):  # a plain-HTTP request for some host: never passed on
            log(kind="http", method=self.command, url=self.path[:300], allowed=False)
            self.send_error(403, "not an allowed host")
            return
        host, _, port = VERIFIER.partition(":")
        try:
            conn = http.client.HTTPConnection(host, int(port), timeout=7200)
            conn.request(self.command, self.path, body=body,
                         headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(body))})
            reply = conn.getresponse()
            data, status = reply.read(), reply.status
            conn.close()
        except (OSError, http.client.HTTPException, ValueError) as err:
            log(kind="verifier", method=self.command, path=masked(self.path), error=f"{type(err).__name__}: {err}"[:300])
            self.send_error(502, "the verifier could not be reached")
            return
        log(kind="verifier", method=self.command, path=masked(self.path), status=status, bytes_up=len(body), bytes_down=len(data))
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_PATCH = do_OPTIONS = other  # noqa: N815

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Door)
    server.daemon_threads = True
    log(kind="start", allow=ALLOW, verifier=bool(VERIFIER), port=PORT)
    server.serve_forever()
