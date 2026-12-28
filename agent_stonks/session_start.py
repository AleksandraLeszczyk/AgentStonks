"""Start at session start: the live stream started 5 minutes before the next
09:30 ET open, and an agent started meanwhile 2 minutes before it.

The sidebar's "⏰ Start at session start" (between ▶ Start and ⏹ Stop) puts the
stream's start on a *plan* kept on the AppState. While the plan holds the
stream, ▶ Start Agent does not start one there and then -- it would have to
start the stream itself -- but adds the agent to the plan, to start at 09:28.

- **On a thread of the app, not of the page.** The wait is overnight more often
  than not, and a tab nobody looks at is throttled, frozen or closed by the
  browser: a page's own timer would start the stream when somebody next looked.
  The thread only watches the clock; `ui.run_session_start` does the starting,
  with what ▶ Start and ▶ Start Agent run. It is looked up at that moment, so a
  code save in between (Streamlit then drops every app module) does not start
  the run on the old code.
- **Plain data.** For the same reason a plan holds no object of an app class: a
  rule agent's configuration is kept as the dict `run_spec` keeps.
- **The stream first.** The agent waits for a stream that has not come up yet,
  past its own time if it has to. A start that fails is tried again every
  RETRY_SEC until the session closes; one the setup refuses is not.
- **Late rather than never.** A Mac that slept through 09:25 starts both when it
  wakes, unless the session is over by then: then nothing is started, and the
  sidebar says so.
- **Through a restart.** The plan is on disk too, without its API keys
  (``data/session_start.json``), and the first page after a restart puts it back
  (`ui._rearm_session_start`). Never beside one still waiting in this process:
  that one's thread is looked for by name, which no module reload resets.

The open is the next NYSE one, holidays left out -- unlike `market_hours`,
which takes every weekday for a session.
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import clock, market_hours
from .market_hours import MARKET_CLOSE, MARKET_TZ

logger = logging.getLogger(__name__)

PLAN_PATH = Path(__file__).resolve().parent.parent / "data" / "session_start.json"
_VERSION = 1

# How long before the open each is started.
LEAD = {"stream": timedelta(minutes=5), "agent": timedelta(minutes=2)}
PARTS = ("stream", "agent")
# A start that failed is tried again this long after.
RETRY_SEC = 30.0
# How often the thread looks at the clock. The wall clock, not one long sleep:
# a sleeping Mac stops the time a thread sleeps by.
TICK_SEC = 1.0
_THREAD_NAME = "session-start"

# Arming and the end of the thread must not cross, or a plan armed just as the
# thread ends would have nobody watching it.
_thread_lock = threading.Lock()


# --- when ---------------------------------------------------------------------


def next_open(now: "datetime | None" = None) -> datetime:
    """The next NYSE open after `now`, in UTC."""
    from .option_positioning import NYSE_HOLIDAYS

    opens = market_hours.next_market_open(now)
    while opens.astimezone(MARKET_TZ).date().isoformat() in NYSE_HOLIDAYS:
        opens = market_hours.next_market_open(opens)
    return opens


def start_at(plan: dict, part: str) -> datetime:
    """When `plan` starts its "stream" or its "agent", in UTC."""
    return plan["open"] - LEAD[part]


def session_over(plan: dict, now: "datetime | None" = None) -> bool:
    closes = datetime.combine(
        plan["open"].astimezone(MARKET_TZ).date(), MARKET_CLOSE, tzinfo=MARKET_TZ
    )
    return (now or clock.now()) >= closes


def when(at: datetime, now: "datetime | None" = None) -> str:
    """'09:25 ET', with the day in front when that is not today (ET)."""
    et = at.astimezone(MARKET_TZ)
    today = (now or clock.now()).astimezone(MARKET_TZ).date()
    day = "" if et.date() == today else f"{et:%a} {et.day} {et:%b} "
    return f"{day}{et:%H:%M} ET"


# --- the plan -------------------------------------------------------------------


def plan_of(state) -> "dict | None":
    return state.__dict__.get("session_start")


def _waits(plan: "dict | None") -> bool:
    return bool(plan) and any(plan[part] is not None for part in PARTS)


def waiting(state, part: "str | None" = None) -> bool:
    """Whether `state` still has the stream, the agent or (by default) either
    to start at a session's start."""
    plan = plan_of(state)
    return bool(plan) and plan[part] is not None if part else _waits(plan)


def holds_agent(state, now: "datetime | None" = None) -> bool:
    """Whether ▶ Start Agent waits for the plan's time rather than starting
    now: the stream is to be started at the session's start, or was and the
    agent's own time has not come. Not once ▶ Start or ⏹ Stop took over."""
    plan = plan_of(state)
    if not plan:
        return False
    if state.__dict__.get("session_start_busy") == "agent":
        # The plan's agent is being started this moment: a second start beside
        # it would be two agents on one ledger. The thread takes them in turn.
        return True
    if not plan["holds_agent"]:
        return False
    return plan["stream"] is not None or (now or clock.now()) < start_at(plan, "agent")


def arm_stream(state, stream: dict, keys: dict, session_id: str = "") -> dict:
    """Plan the stream's start for the next open: `stream` is what it is started
    with (symbols, feed, timeframe, data_source, history_feed), `keys` the
    credentials, kept in memory only. An agent already waiting stays on, for the
    same open as the stream."""
    agent = (plan_of(state) or {}).get("agent")
    return _arm(state, {
        "open": next_open(), "asked": clock.now(), "holds_agent": True,
        "stream": dict(stream), "agent": agent, "connection": dict(stream),
        "keys": dict(keys), "session": session_id,
        "retry_at": 0.0, "error": "",
    })


def arm_agent(state, agent: dict) -> dict:
    """Add the agent to the plan `holds_agent` found. `agent` is a `run_spec`
    and `continue_today`. A stream still to be started covers its symbols."""
    plan = plan_of(state)
    stream = plan["stream"]
    if stream is not None and not set(agent["symbols"]) <= set(stream["symbols"]):
        # The sidebar's symbols changed since: ▶ Start Agent streams those.
        stream = {**stream, "symbols": list(agent["symbols"])}
    return _arm(state, {**plan, "stream": stream, "agent": dict(agent), "asked": clock.now()})


def _arm(state, plan: dict) -> dict:
    with _thread_lock:
        state.__dict__["session_start"] = plan
        state.__dict__["session_start_note"] = ""
        if _own_thread(state) is None:
            _launch(state)
    save(state)
    return plan


def cancel(state, *parts: str) -> "list[str]":
    """Take `parts` (default: all) off `state`'s plan and return those that were
    on it. A start under way finds itself cancelled when it is done (`finish`).

    Taking the stream off is also what lets ▶ Start Agent start at once again."""
    state.__dict__["session_start_note"] = ""
    plan = plan_of(state)
    if not plan:
        return []
    parts = parts or PARTS
    cancelled = [part for part in parts if plan[part] is not None]
    for part in parts:
        plan[part] = None
    if "stream" in parts:
        plan["holds_agent"] = False
    if cancelled:
        save(state)
    return cancelled


def due(state, now: "datetime | None" = None) -> "str | None":
    """Which part to start now, if any: the stream, then the agent -- which
    needs it, and so waits for it past its own time."""
    plan = plan_of(state)
    if not _waits(plan) or time.time() < plan["retry_at"]:
        return None
    part = "stream" if plan["stream"] is not None else "agent"
    return part if (now or clock.now()) >= start_at(plan, part) else None


def finish(state, part: str, spec: dict, error: str = "") -> bool:
    """Record how starting `part` from `spec` went: done, or to be tried again
    because of `error`. False when `part` was cancelled, or planned anew,
    while it was being started -- its outcome is no longer the plan's."""
    plan = plan_of(state)
    if not plan or plan[part] is not spec:
        return False
    if error:
        plan["error"], plan["retry_at"] = error, time.time() + RETRY_SEC
        return True
    plan[part] = None
    plan["error"], plan["retry_at"] = "", 0.0
    changed(state)
    save(state)
    return True


def give_up(state, note: str) -> None:
    """Drop the whole plan and leave `note` in the sidebar in its place."""
    cancel(state)
    state.__dict__["session_start_note"] = note
    changed(state)


def note_of(state) -> str:
    return state.__dict__.get("session_start_note") or ""


def changed(state) -> None:
    """Count one more thing that happened off the page, for it to redraw."""
    state.__dict__["session_start_events"] = events(state) + 1


def events(state) -> int:
    return state.__dict__.get("session_start_events", 0)


# --- the thread -------------------------------------------------------------------


def _threads() -> "list[tuple[threading.Thread, object]]":
    """Every live thread watching a plan in this process, with its state.

    By name, not from a registry in this module: a code save makes a new module
    and an empty registry, while the threads go on."""
    return [
        (thread, thread._args[0])
        for thread in threading.enumerate()
        if thread.name == _THREAD_NAME and getattr(thread, "_args", None)
    ]


def _launch(state) -> None:
    threading.Thread(target=_watch, args=(state,), daemon=True, name=_THREAD_NAME).start()


def _own_thread(state) -> "threading.Thread | None":
    return next((t for t, watched in _threads() if watched is state), None)


def _watch(state) -> None:
    while True:
        with _thread_lock:
            if not waiting(state):
                # Renamed, so that a plan armed from here on starts its own.
                threading.current_thread().name = f"{_THREAD_NAME}-done"
                return
        try:
            _tick(state)
        except Exception as exc:
            logger.exception("The start at the session's start failed")
            plan = plan_of(state)
            if plan:
                plan["error"] = f"{type(exc).__name__}: {exc}"
                plan["retry_at"] = time.time() + RETRY_SEC
        time.sleep(TICK_SEC)


def _tick(state) -> None:
    plan = plan_of(state)
    if _waits(plan) and session_over(plan):
        what = " and ".join(f"the {part}" for part in PARTS if plan[part] is not None)
        opened = plan["open"].astimezone(MARKET_TZ)
        logger.warning("The session of %s is over: %s not started", plan["open"], what)
        give_up(state, (
            f"The session of {opened:%a} {opened.day} {opened:%b} closed and {what} "
            f"never started"
            + (f": {plan['error']}" if plan["error"] else " — the app was not running, or "
               "the computer asleep, until after the close")
            + "."
        ))
        return
    part = due(state)
    if part is None:
        return
    state.__dict__["session_start_busy"] = part
    try:
        importlib.import_module("agent_stonks.ui").run_session_start(state, part)
    finally:
        state.__dict__["session_start_busy"] = None


def orphaned(is_active) -> "object | None":
    """A state whose plan still waits while no page shows it: `is_active` says
    its session's browser is gone. For a page that `stream`'s registry could
    not hand it to, a code save having emptied that."""
    for _, state in _threads():
        plan = plan_of(state)
        if _waits(plan) and not is_active(plan["session"]):
            return state
    return None


def shown_by(state, session_id: str) -> None:
    """Note the page `state` is on now, for `orphaned`."""
    plan = plan_of(state)
    if plan:
        plan["session"] = session_id


# --- on disk ------------------------------------------------------------------------


def save(state) -> None:
    """Write what `state`'s plan still has to start, or remove the file once
    that is nothing. A plan that cannot be written still runs."""
    plan = plan_of(state)
    try:
        if not _waits(plan):
            PLAN_PATH.unlink(missing_ok=True)
            return
        record = {
            "version": _VERSION,
            "open": plan["open"].isoformat(), "asked": plan["asked"].isoformat(),
            **{k: plan[k] for k in ("holds_agent", "stream", "agent", "connection")},
        }
        PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = PLAN_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, PLAN_PATH)
    except OSError as exc:
        logger.warning("Could not save the start at session start: %s", exc)


def saved() -> "dict | None":
    """The plan a process that went down left behind, or None: none on disk, or
    one that still waits in this process."""
    if not PLAN_PATH.exists() or _threads():
        return None
    try:
        record = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        if record.get("version") != _VERSION:
            return None
        return {
            **record,
            "open": clock.parse_iso_strict(record["open"]),
            "asked": clock.parse_iso_strict(record["asked"]),
        }
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        logger.warning("Could not read the start at session start: %s", exc)
        return None


def forget_saved() -> None:
    PLAN_PATH.unlink(missing_ok=True)


def rearm(state, record: dict, keys: dict, session_id: str = "") -> None:
    """Go on with a plan `saved` found, on the page that opened first."""
    _arm(state, {
        **{k: record[k] for k in ("open", "asked", "holds_agent", "stream", "agent", "connection")},
        "keys": dict(keys), "session": session_id, "retry_at": 0.0, "error": "",
    })
