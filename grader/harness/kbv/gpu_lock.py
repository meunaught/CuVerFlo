"""OS-owned exclusive GPU lease, released on crash; shared across checkouts."""
import os
from pathlib import Path
import time
from contextlib import contextmanager

from .config import ConfigError


@contextmanager
def acquire(path=None, seconds=600):
    # Worker operators can supply one shared lock path. Default is outside the
    # per-agent checkout, so independent workspaces on the same host serialize.
    import tempfile
    path = Path(path or os.environ.get("KBV_GPU_LOCK", str(Path(tempfile.gettempdir()) / "kbv-gpu.lock")))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if path.stat().st_size == 0: handle.write(b"0"); handle.flush()
        start = time.monotonic()
        while True:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (BlockingIOError, OSError):
                if time.monotonic() - start >= seconds: raise ConfigError("GPU lease timeout; another validation run holds the device")
                time.sleep(0.1)
        try: yield
        finally:
            handle.seek(0)
            if os.name == "nt": msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
