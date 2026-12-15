"""Is the internet there? For the sidebar's connection line and for the
starts that wait for it (`ui._wait_for_connection`).

2026-12-15: the connection dropped from 07:04 to 07:53 PT. The streams and the
running agent rode it out, but every start in that window failed: ▶ Start
aborted on the history load, and ▶ Start Agent died in the Agent tab on a
traceback from Alpaca's account check -- `socket.gaierror` under
`requests.ConnectionError`. Nothing on screen said the connection was the
problem, or that anything would happen once it came back.

Two parts:

- `is_connection_error(exc)`: was this failure the network rather than an
  answer? Walks the exception's chain, since requests wraps urllib3 wraps the
  socket error, and yfinance's curl reports DNS and connect timeouts in text.
- `status()`: online or not, since when, from a probe -- a TCP connect to
  Alpaca's hosts, no TLS, no request -- run on a short-lived background
  thread whenever the last reading is old (`ONLINE_PROBE_SEC`, or
  `OFFLINE_PROBE_SEC` while down). Nothing polls when nobody asks, and no
  thread outlives its probe, so a module reload (any saved app file) leaves no
  orphaned watcher behind. `note_failure(exc)` asks for a probe now.
"""
from __future__ import annotations

import logging
import socket
import threading
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Where the app's data and orders go: one of them answering is "online".
PROBE_HOSTS: tuple[tuple[str, int], ...] = (
    ("data.alpaca.markets", 443),
    ("api.alpaca.markets", 443),
)
PROBE_TIMEOUT_SEC = 4.0
# How old a reading may get before `status()` asks for a new one: seldom while
# the connection is there, often while waiting for it to come back.
ONLINE_PROBE_SEC = 30.0
OFFLINE_PROBE_SEC = 5.0


@dataclass(frozen=True)
class Status:
    online: bool
    # When the current state began (wall clock, time.time()).
    since: float
    # Why the last probe failed; "" while online.
    error: str = ""
    # The last outage that ended: (started, ended), wall clock. None if none.
    last_outage: "tuple[float, float] | None" = None


_lock = threading.Lock()
_status = Status(online=True, since=time.time())
_probed_at = 0.0
_probing = False
# Set when the probe under way (or the last one) has recorded its answer.
_probe_done = threading.Event()
_probe_done.set()


# --- telling a dropped connection from an answer ---------------------------

# Words in exception text that mean the network, not the service, failed:
# getaddrinfo's, urllib3's and curl's (yfinance) phrasings.
_CONNECTION_PHRASES = (
    "nodename nor servname",
    "name or service not known",
    "temporary failure in name resolution",
    "failed to resolve",
    "could not resolve host",
    "resolving timed out",
    "connection timed out",
    "connect timeout",
    "network is unreachable",
    "no route to host",
    "connection refused",
    "connection reset",
    "connection aborted",
    "max retries exceeded",
    "curl: (6)",
    "curl: (7)",
    "curl: (28)",
)


def _connection_types() -> tuple[type, ...]:
    types: list[type] = [ConnectionError, TimeoutError, socket.gaierror, socket.timeout]
    try:
        import requests

        types += [requests.ConnectionError, requests.Timeout]
    except ImportError:  # pragma: no cover - requests is a dependency
        pass
    try:
        import urllib3.exceptions as u3

        types += [u3.NewConnectionError, u3.NameResolutionError, u3.ConnectTimeoutError,
                  u3.MaxRetryError, u3.ProtocolError]
    except (ImportError, AttributeError):  # pragma: no cover
        pass
    return tuple(types)


def is_connection_error(exc: "BaseException | None") -> bool:
    """True when `exc`, or anything in its chain, is the network failing --
    no DNS, no route, a connect or read timeout, a dropped socket -- rather
    than a service's answer (a rejected order, bad credentials, a 404)."""
    types = _connection_types()
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, types):
            return True
        text = str(exc).lower()
        if any(phrase in text for phrase in _CONNECTION_PHRASES):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def describe(exc: BaseException) -> str:
    """A short reason for the sidebar: the host when it is in the text."""
    text = str(exc)
    for marker in ("Failed to resolve '", "host='"):
        start = text.find(marker)
        if start >= 0:
            host = text[start + len(marker):].split("'", 1)[0]
            return f"{host} unreachable"
    return f"{type(exc).__name__}"


# --- the probe ---------------------------------------------------------------

def _probe() -> "tuple[bool, str]":
    """One TCP connect to each host in turn; (online, why not)."""
    error = ""
    for host, port in PROBE_HOSTS:
        try:
            with socket.create_connection((host, port), timeout=PROBE_TIMEOUT_SEC):
                return True, ""
        except OSError as exc:
            error = f"{host}: {exc}"
    return False, error


def _record(online: bool, error: str) -> Status:
    global _status, _probed_at
    now = time.time()
    with _lock:
        _probed_at = time.monotonic()
        previous = _status
        if online == previous.online:
            _status = Status(online, previous.since, error, previous.last_outage)
        elif online:
            _status = Status(True, now, "", (previous.since, now))
            logger.info(
                "Connection back after %.0f s without it", now - previous.since
            )
        else:
            _status = Status(False, now, error, previous.last_outage)
            logger.warning("Connection lost: %s", error)
        return _status


def probe_now() -> Status:
    """Probe on this thread and record the answer. Blocks up to
    PROBE_TIMEOUT_SEC per host."""
    return _record(*_probe())


def _probe_in_background() -> threading.Event:
    """Start a probe unless one is under way; the event is set once it has
    recorded its answer."""
    global _probing, _probe_done
    with _lock:
        if _probing:
            return _probe_done
        _probing = True
        done = _probe_done = threading.Event()

    def run() -> None:
        global _probing
        try:
            probe_now()
        except Exception:  # never let the probe die unremarked
            logger.exception("connectivity probe failed")
        finally:
            with _lock:
                _probing = False
            done.set()

    threading.Thread(target=run, daemon=True, name="connectivity-probe").start()
    return done


def check(timeout: float = PROBE_TIMEOUT_SEC + 1.0) -> Status:
    """A fresh reading, for a caller about to depend on the connection: the
    last one if it is younger than OFFLINE_PROBE_SEC, else a new probe waited
    for up to `timeout`. A probe that has not answered by then counts as no
    connection -- a resolver that hangs is as good as none, and every request
    would hang on it too (2026-12-15: a stream start spent 4.5 minutes timing
    out fetch after fetch) -- though only the probe's own answer is recorded."""
    with _lock:
        current, age = _status, time.monotonic() - _probed_at
    if age < OFFLINE_PROBE_SEC:
        return current
    if _probe_in_background().wait(timeout):
        with _lock:
            return _status
    return Status(
        online=False,
        since=current.since if not current.online else time.time(),
        error=f"no answer from {PROBE_HOSTS[0][0]} within {timeout:.0f} s",
        last_outage=current.last_outage,
    )


def status() -> Status:
    """The last reading, never blocking. Asks for a new one in the background
    when it is older than ONLINE_PROBE_SEC (OFFLINE_PROBE_SEC while down)."""
    with _lock:
        current, age = _status, time.monotonic() - _probed_at
    if age >= (ONLINE_PROBE_SEC if current.online else OFFLINE_PROBE_SEC):
        _probe_in_background()
    return current


def note_failure(exc: "BaseException | None") -> bool:
    """A call just failed: if it was the network, probe now (in the
    background) rather than at the next scheduled reading. True when it was."""
    if not is_connection_error(exc):
        return False
    _probe_in_background()
    return True


def _reset_for_tests(online: bool = True) -> None:
    global _status, _probed_at, _probing, _probe_done
    with _lock:
        _status = Status(online=online, since=time.time())
        _probed_at = time.monotonic()
        _probing = False
        _probe_done = threading.Event()
        _probe_done.set()
