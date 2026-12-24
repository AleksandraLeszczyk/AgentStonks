"""Disposable Orchestra rankings and compact tuning jobs shared across restarts."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import NamedTuple

from agent_stonks import cache_files

logger = logging.getLogger(__name__)

# Bump when job decoding, matching, ranking rules or the stored format change.
VERSION = 1


class JobSummary(NamedTuple):
    stamp: str
    pair: tuple[str, str] | None
    base: str | None
    record: dict | None


def path(directory: Path) -> Path:
    # The top-level *.json files are all treated as tuning jobs.
    return directory / ".cache" / "orchestra.json"


def fingerprint(value) -> str:
    data = json.dumps(value, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def read(directory: Path, stamp: tuple) -> tuple[dict[Path, JobSummary], dict | None]:
    """A changed store can still reuse individual jobs after revalidation."""
    try:
        data = json.loads(path(directory).read_text(encoding="utf-8"))
        checksum = data.pop("checksum")
        if data["version"] != VERSION or checksum != fingerprint(data):
            return {}, None
        jobs = {
            directory / name: JobSummary(key, tuple(pair) if pair else None, base, record)
            for name, (key, pair, base, record) in data["jobs"].items()
        }
        profits = data["profits"] if data["stamp"] == fingerprint(stamp) else None
        return jobs, profits
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}, None


def save(directory: Path, stamp: tuple, jobs: dict[Path, JobSummary], profits: dict) -> None:
    """Publish one complete snapshot. A read-only cache must never block a race."""
    if not directory.is_dir():
        return
    try:
        data = {
            "version": VERSION,
            "stamp": fingerprint(stamp),
            "jobs": {p.name: entry for p, entry in jobs.items()},
            "profits": profits,
        }
        data["checksum"] = fingerprint(data)
        cache_files.publish_json(path(directory), data)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("Could not save the Orchestra ranking cache: %s", exc)
