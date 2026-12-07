"""
US equity regular-session clock (09:30-16:00 ET, Monday-Friday).

Exchange holidays are not modeled: on a holiday the helpers treat the day as a
normal weekday, so a premarket window armed for it simply produces tactics that
cannot fill until the next real session -- acceptable for a paper-trading
sandbox, and it avoids shipping (and maintaining) a holiday calendar.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Iterable
from zoneinfo import ZoneInfo

from . import clock

MARKET_TZ = ZoneInfo("America/New_York")
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)

# The trading day the app works in: from the pre-market at 04:00 ET to the end
# of after-hours at 20:00 ET. Since 2026-12-06 the exchanges also trade
# overnight, 21:00-04:00 ET (23/5), and the consolidated tape carries those
# minutes: Alpaca's SIP bars have them from Sunday 21:00 ET on (IEX does not
# trade overnight). The app leaves them out, for two reasons:
#
# - SimLab stores 04:00-20:00 ET a day and every model was trained on windows
#   inside it, so a live buffer holding overnight bars reads a tape no replay
#   ever sees;
# - grouped by calendar date, an overnight bar joins the wrong day. Trades from
#   21:00 to midnight belong to the next day's session, and Sunday night's make
#   Sunday look like a session of its own.
#
# So the live buffer never takes a bar outside this window
# (`bar_history.fetch_live_bars` and both live sockets), and readers that group
# bars into sessions ask `trading_day_of` rather than a bar's calendar date.
TRADING_DAY_START = time(4, 0)
TRADING_DAY_END = time(20, 0)


def _as_utc(ts: object) -> "datetime | None":
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    return clock.parse_iso(ts) if ts else None


def trading_day_of(ts: object) -> "date | None":
    """The ET date of the trading day a bar starting at `ts` belongs to, or None
    when `ts` is overnight (20:00-04:00 ET) or not a timestamp.

    `ts` is a datetime or an RFC-3339 string such as Alpaca's bar `t` (naive
    means UTC, as everywhere in `clock`). Only the clock is checked, not the
    weekday: no weekend bar falls inside the window.
    """
    utc = _as_utc(ts)
    if utc is None:
        return None
    et = utc.astimezone(MARKET_TZ)
    return et.date() if TRADING_DAY_START <= et.time() < TRADING_DAY_END else None


def in_trading_day(ts: object) -> bool:
    """Whether a bar starting at `ts` lies in a 04:00-20:00 ET trading day."""
    return trading_day_of(ts) is not None


def trading_day_bars(bars: "Iterable[dict]") -> "list[dict]":
    """`bars` without the ones outside the trading day: overnight bars, and bars
    with no usable `t`. For intraday bars only; a daily bar is stamped at
    midnight ET and would be dropped."""
    return [bar for bar in bars if in_trading_day(bar.get("t"))]


def _as_market_time(now: "datetime | None") -> datetime:
    return (now or clock.now()).astimezone(MARKET_TZ)


def is_market_open(now: "datetime | None" = None) -> bool:
    """Whether the regular US equity session is in progress."""
    et = _as_market_time(now)
    return et.weekday() < 5 and MARKET_OPEN <= et.time() < MARKET_CLOSE


def session_phase(now: "datetime | None" = None) -> str:
    """Where `now` sits relative to the regular session:

        "open"        the bell has rung and the session is running
        "premarket"   a weekday before 09:30 ET
        "after_hours" a weekday after 16:00 ET
        "weekend"     Saturday or Sunday

    Used to decide what a briefing is actually *about*. Before the open (or on a
    day with no session left) the honest subject is the session that has not
    started yet; once the tape is running, it is the session in progress, and a
    briefing that still talks about "the open" is describing something that
    already happened.
    """
    et = _as_market_time(now)
    if et.weekday() >= 5:
        return "weekend"
    if et.time() < MARKET_OPEN:
        return "premarket"
    if et.time() >= MARKET_CLOSE:
        return "after_hours"
    return "open"


def next_market_open(now: "datetime | None" = None) -> datetime:
    """The next regular-session open strictly after `now`, in UTC.

    Mid-session (or after the close) this is the NEXT session's open -- the
    opening bell already rung today is never returned.
    """
    et = _as_market_time(now)
    candidate = et.replace(
        hour=MARKET_OPEN.hour, minute=MARKET_OPEN.minute, second=0, microsecond=0
    )
    if et.time() >= MARKET_OPEN:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return candidate.astimezone(timezone.utc)


def session_open(now: "datetime | None" = None) -> "datetime | None":
    """Open time (UTC) of the session currently in progress, or None when the
    market is closed."""
    if not is_market_open(now):
        return None
    et = _as_market_time(now)
    return et.replace(
        hour=MARKET_OPEN.hour, minute=MARKET_OPEN.minute, second=0, microsecond=0
    ).astimezone(timezone.utc)


def last_session_open(now: "datetime | None" = None) -> datetime:
    """The latest regular-session open at or before `now`, in UTC: today's
    09:30 ET from the bell on, else the last weekday's -- the session in
    progress, or after the close and before the next bell, the one that ran
    last. Holidays are not known here, as nowhere else in this module."""
    et = _as_market_time(now)
    candidate = et.replace(
        hour=MARKET_OPEN.hour, minute=MARKET_OPEN.minute, second=0, microsecond=0
    )
    if et.time() < MARKET_OPEN:
        candidate -= timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate -= timedelta(days=1)
    return candidate.astimezone(timezone.utc)


def seconds_until_next_open(now: "datetime | None" = None) -> float:
    """Seconds from `now` to the next regular-session open (always > 0)."""
    base = (now or clock.now()).astimezone(timezone.utc)
    return max(0.0, (next_market_open(now) - base).total_seconds())


def seconds_to_close(now: "datetime | None" = None) -> "float | None":
    """Seconds from `now` to today's regular-session close, or None when the
    market is closed."""
    if not is_market_open(now):
        return None
    et = _as_market_time(now)
    close = et.replace(
        hour=MARKET_CLOSE.hour, minute=MARKET_CLOSE.minute, second=0, microsecond=0
    )
    return (close - et).total_seconds()
