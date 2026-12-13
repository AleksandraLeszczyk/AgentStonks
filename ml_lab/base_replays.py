"""Replays of the pairs' current configurations that no tuning job made.

Insights reads each pair off replays of its current configuration (the
base "Set as current configuration" stores, `agent_stonks.base_configs`). A
tuning job usually holds them, a square of its grid -- until a setting no job
swept is changed in the stored bases: a rule switched on in all of them
(2026-12-07, the negative-gamma rule) left 18 of 20 pairs with no replay at
all, and the summary read them off their jobs' *starting* configurations
instead, which ranked MU's HighLow + GoodMoments first at +708 a session when
its current configuration made nothing.

So what is missing is replayed here, one configuration at a time rather than a
grid: `pending` is what each current configuration still lacks, `start` runs
it in a process of its own, and `cells` is what the summary then reads, beside
the jobs' own. A pair's replays are kept in one file with the configuration
they are of, and answer for that one only: set another base and they are not
read any more, and the next run replaces them.

Every replay here trades the special days the configuration sits out, as a new
tuning job's does: the summary counts those flat and shows what they made.

A forecast that could not be made because Alpaca refused the request (429) is
a session with no trade, which reads as one that made nothing. So this runs
few workers, and a replay with such a session is run again before it is kept.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from typing import Callable

from . import tuning

# Alpaca answers 200 requests a minute, shared with the live app: six workers
# on HighLow's forecasts ran into it (2026-12-12), two did not.
WORKERS = 2
# How often a replay with a session it could not forecast is tried again, and
# how long Alpaca's minute is let run out first.
RETRIES = 2
RETRY_WAIT_SECONDS = 60.0
STARTING_CASH = 100_000.0
# Wall-clock seconds a replay takes of a run, for the estimate: 177 took 11
# minutes (2026-12-12).
SECONDS_PER_REPLAY = 3.5


def _folder() -> Path:
    """A folder of its own: `tuning.list_jobs` reads every .json beside the jobs."""
    return tuning.TUNING_DIR / "bases"


def path(model_key: str, ticker: str) -> Path:
    return _folder() / f"{model_key}_{ticker.upper()}.json"


def _status_path() -> Path:
    return _folder() / "run" / "status.json"


def log_path() -> Path:
    return _folder() / "run" / "run.log"


def _read(file: Path) -> dict:
    try:
        found = json.loads(file.read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _as_replayed(config) -> dict:
    """`config` as it is replayed, a record: every special day traded."""
    return json.loads(json.dumps(asdict(replace(config, skip_events=())), default=str))


def _is_of(record: dict, config) -> bool:
    """Whether the kept replays are `config`'s. Compared decoded, not as
    records: a setting added since has no key in the kept one, and decodes to
    what its absence meant, as it does in the stored base (`make_config`)."""
    try:
        kept = tuning.make_config(record["config"], {})
    except (KeyError, TypeError, ValueError):
        return False
    return kept == replace(config, skip_events=())


def datasets(config) -> "list[dict]":
    """The datasets `config` was replayed on here -- name, days, feed and the
    `cell` -- none while the kept ones are another configuration's."""
    record = _read(path(config.model_key, config.ticker))
    if not _is_of(record, config):
        return []
    return [
        {"name": name, **found} for name, found in (record.get("datasets") or {}).items()
        if tuning.is_scored(found.get("cell"))
    ]


def _keep(config, cash: float, dataset: dict, cell: dict) -> None:
    """Keep one replay, in place of any of another configuration."""
    file = path(config.model_key, config.ticker)
    record = _read(file)
    if not _is_of(record, config):
        record = {"config": _as_replayed(config), "datasets": {}}
    record["starting_cash"] = cash
    record["datasets"][dataset["name"]] = {
        "days": list(dataset["days"]), "feed": dataset["feed"],
        "replayed_at": tuning._now_iso(), "cell": cell,
    }
    file.parent.mkdir(parents=True, exist_ok=True)
    tuning._replace(file, record)


def pending(series: list, stored: list, bases: dict) -> "list[dict]":
    """What each current configuration (`bases`, `ml_summary.stored_bases`)
    has no replay of: `{"config", "starting_cash", "datasets"}` per pair with
    any, by instrument then model. `series` is `ml_summary.base_series`' answer
    and `stored` SimLab's datasets (`simlab.data.Dataset`).

    A dataset is missing when one of its sessions has no answer, or only one
    saying the forecast could not be made -- unless it was replayed here, where
    that was tried again and is as good as it gets."""
    found = {(s.model_key, s.ticker): s for s in series}
    out = []
    for key, (config, _set_at) in sorted(bases.items(), key=lambda b: (b[0][1], b[0][0])):
        has = found.get(key)
        tried = {d for kept in datasets(config) for d in kept["cell"].get("daily") or ()}
        missing = [
            {"name": d.name, "days": [str(day) for day in d.days], "feed": d.feed}
            for d in stored
            if config.ticker.upper() in {str(s).upper() for s in d.symbols or ()}
            and any(
                has is None or day not in has.daily
                or (day in has.no_forecast and day not in tried)
                for day in map(str, d.days)
            )
        ]
        if missing:
            out.append({
                "config": config, "datasets": missing,
                "starting_cash": (has.starting_cash if has else 0.0) or STARTING_CASH,
            })
    return out


def estimate_seconds(replays: int) -> float:
    return SECONDS_PER_REPLAY * replays


# --- the run ------------------------------------------------------------------


def status() -> "dict | None":
    """The latest run: `status`, `done` of `total` replays, `error` -- a dead
    process marked failed -- or None before the first."""
    found = _read(_status_path())
    if not found:
        return None
    if found.get("status") == tuning.RUNNING and found.get("pid") and not tuning._pid_alive(found["pid"]):
        found.update(status=tuning.FAILED, error="the process died", finished_at=tuning._now_iso())
        _write_status(found)
    return found


def active() -> bool:
    return (status() or {}).get("status") == tuning.RUNNING


def _write_status(record: dict) -> None:
    file = _status_path()
    file.parent.mkdir(parents=True, exist_ok=True)
    tuning._replace(file, record)


def _spawn() -> int:
    """Start the detached process; its pid."""
    log_path().parent.mkdir(parents=True, exist_ok=True)
    with open(log_path(), "ab") as log:
        return subprocess.Popen(
            [sys.executable, "-m", "ml_lab.base_replays"],
            cwd=tuning._PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        ).pid


def start(total: int) -> bool:
    """Replay what is pending in a detached process; False if one runs already.
    `total` is how many replays that is, for the progress until it has counted
    them itself."""
    if active():
        return False
    pid = _spawn()
    _write_status({"status": tuning.RUNNING, "pid": pid, "done": 0, "total": total,
                   "error": None, "started_at": tuning._now_iso(), "finished_at": None})
    return True


def _replays(tasks: "list[tuple]", workers: int):
    """(task, its cell) as each lands; a task is (config, cash, dataset)."""
    if workers <= 1:
        for task in tasks:
            config, cash, dataset = task
            yield task, tuning.evaluate(dataset, _as_replayed(config), {}, cash)
        return
    # Spawned, not forked, as a tuning job's workers are (`tuning._run_tasks`).
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = {
            pool.submit(tuning.evaluate, dataset, _as_replayed(config), {}, cash):
                (config, cash, dataset)
            for config, cash, dataset in tasks
        }
        for future in as_completed(futures):
            yield futures[future], future.result()


def run(
    plan: "list[dict]", workers: int = WORKERS, progress: "Callable[[str], None]" = print,
    sleep: "Callable[[float], None]" = time.sleep,
) -> "list[str]":
    """Replay `plan` (`pending`), keeping each replay as it lands; returns what
    could not be replayed, a line each.

    A replay with a session it could not forecast is run again, alone, after
    Alpaca's minute is up, and kept as it is only once that has not helped."""
    from simlab import data as sim_data

    tasks = [(p["config"], p["starting_cash"], d) for p in plan for d in p["datasets"]]
    record = {**(status() or {}), "status": tuning.RUNNING, "pid": os.getpid(), "done": 0,
              "total": len(tasks), "error": None, "finished_at": None}
    _write_status(record)
    # As a tuning job does first: a session stored before it was over ends
    # every replay of it early.
    for p in plan:
        for d in p["datasets"]:
            sim_data.repair_for_replay(
                [p["config"].ticker], [date.fromisoformat(day) for day in d["days"]], d["feed"],
                progress=progress,
            )
    failed = []
    for attempt in range(RETRIES + 1):
        last = attempt == RETRIES
        again = []
        for task, cell in _replays(tasks, workers if attempt == 0 else 1):
            config, cash, dataset = task
            name = f"{config.ticker} {config.model_key} {dataset['name']}"
            unforecast = cell.get("no_forecast_days") or []
            if not last and (unforecast or not tuning.is_scored(cell)):
                again.append(task)
                progress(f"{name}: to be tried again ({cell.get('error') or unforecast})")
                continue
            if tuning.is_scored(cell):
                _keep(config, cash, dataset, cell)
                progress(f"{name}: ${cell['profit']:+,.2f}")
            else:
                failed.append(f"{name}: {cell.get('invalid') or cell.get('error')}")
                progress(failed[-1])
            record["done"] += 1
            _write_status(record)
        if not again:
            break
        tasks = again
        sleep(RETRY_WAIT_SECONDS)
    record.update(
        status=tuning.FAILED if failed else tuning.FINISHED,
        error="; ".join(failed) or None, finished_at=tuning._now_iso(),
    )
    _write_status(record)
    return failed


def main() -> None:
    from simlab import data as sim_data
    from . import ml_summary
    from simlab import runner  # noqa: F401 -- loads .env: the forecasts read Alpaca

    try:
        bases = ml_summary.stored_bases()
        series = ml_summary.base_series(tuning.list_jobs(), bases)
        run(pending(series, sim_data.list_datasets(), bases),
            progress=lambda line: print(line, flush=True))
    except Exception as exc:
        _write_status({**(status() or {}), "status": tuning.FAILED, "error": str(exc),
                       "finished_at": tuning._now_iso()})
        raise


if __name__ == "__main__":
    main()
