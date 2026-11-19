"""Work the page starts but does not wait for.

A Streamlit session runs one script at a time, on one thread. Whatever that
thread is waiting on -- a Yahoo chain, an Alpaca read that times out after ten
seconds, a model loading -- every click, tab and refresh of that page waits
behind it, and a network wait cannot even be interrupted by the next click.
So what may be slow runs here, and the page draws the last answer it has.

`BackgroundJobs.submit` runs one job per key at a time. Asking again for what
is already running joins it; asking for something else while a job runs queues
the newest request only, since an older one would be stale by the time it ran.
`Job.done.wait(seconds)` lets the page use an answer that comes quickly -- the
usual case, when the slow part is already cached -- and move on when it doesn't.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Hashable

from . import clock

logger = logging.getLogger(__name__)


@dataclass
class Job:
    token: Any  # What was asked for; compared with ==, so need not be hashable.
    work: Callable[[], Any]
    done: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: "Exception | None" = None
    finished_at: float = 0.0
    seq: int = 0  # Order of finishing within its BackgroundJobs; 0 until then.


class BackgroundJobs:
    def __init__(self, name: str) -> None:
        self.name = name
        self._lock = threading.Lock()
        self._running: dict[Hashable, Job] = {}
        self._queued: dict[Hashable, Job] = {}
        self._last: dict[Hashable, Job] = {}
        self._seq = 0

    def submit(
        self, key: Hashable, token: Any, work: Callable[[], Any], retry_after: float = 0.0
    ) -> Job:
        """The job answering `token` for `key`: the one under way or queued, a
        failure of the same `token` younger than `retry_after` seconds, or a
        new one. Runs under the calling thread's clock (see `clock.inherit`)."""
        with self._lock:
            for job in (self._running.get(key), self._queued.get(key)):
                if job is not None and job.token == token:
                    return job
            last = self._last.get(key)
            if (
                last is not None
                and last.error is not None
                and last.token == token
                and time.monotonic() - last.finished_at < retry_after
            ):
                return last
            job = Job(token, clock.inherit(work))
            if key in self._running:
                self._queued[key] = job
                return job
            self._running[key] = job
        threading.Thread(
            target=self._run, args=(key, job), name=f"{self.name}-{key}", daemon=True
        ).start()
        return job

    def _run(self, key: Hashable, job: "Job | None") -> None:
        while job is not None:
            try:
                job.result = job.work()
            except Exception as exc:  # noqa: BLE001 -- the page reads it off the job
                logger.debug("%s job %s failed", self.name, key, exc_info=True)
                job.error = exc
            finished = job
            with self._lock:
                self._seq += 1
                finished.seq = self._seq
                finished.finished_at = time.monotonic()
                self._last[key] = finished
                job = self._queued.pop(key, None)
                if job is None:
                    del self._running[key]
                else:
                    self._running[key] = job
            finished.done.set()

    def latest(self, key: Hashable) -> "Job | None":
        """The last job of `key` to finish, or None before the first has."""
        with self._lock:
            return self._last.get(key)

    def seq(self) -> int:
        """Grows each time any job finishes: how a page tells it has news."""
        with self._lock:
            return self._seq
