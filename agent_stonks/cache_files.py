"""File identities and coordination for caches shared by worker processes."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

try:
    import fcntl
except ImportError:  # Windows
    import msvcrt

_locks = [RLock() for _ in range(64)]


def version(path: Path) -> tuple:
    """Detect in-place writes, atomic replacement, removal and installation."""
    try:
        stat = path.stat()
    except OSError:
        return str(path), None
    return str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@contextmanager
def locked(path: Path):
    """Hold a stable sibling lock while reading, merging and replacing a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locks[hash(path) % len(_locks)], path.with_name(path.name + ".lock").open("a+b") as lock:
        if os.name == "nt":
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield  # Closing the descriptor releases the lock, even on failure.


def publish_json(path: Path, payload: dict) -> None:
    # Encode these small snapshots in one pass. Streaming individual tokens
    # through the temporary file wrapper costs thousands of Python calls.
    encoded = json.dumps(payload, separators=(",", ":"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as out:
        tmp = Path(out.name)
        try:
            out.write(encoded)
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
