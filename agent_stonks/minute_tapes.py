"""SIP and IEX minute tapes of the regular session: a history cache and today's.

On the basic Alpaca plan SIP runs 15 minutes late. At the close of bar t a
trader has SIP up to bar t-15 and **IEX for the last 15 minutes**, and the
per-minute models read exactly that: `live_tapes` fetches today's two tapes cut
at those lines, and `raw_history` keeps every finished session's whole, so a
replay can cut them at the same lines minute by minute.

Read by GoodMoments (`goodmoments_model`, `goodmoments_context`), GoodMoments3,
the HighLow_1h / HighLow_4h window forecasts (`highlow_window_model`) and the
SPY circuit breaker (`market_fall`). Written for Fast&Furious (2026-10-13) and
moved here, unchanged, when that model was removed on 2026-12-20; the cache
moved with it from `data/fastfurious/`.

History is read strictly before the session being forecast, from the session
date the caller names rather than the wall clock, so a SimLab replay reads what
a live run on that day would have had.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import market_hours
from .model_store import RTH_END, RTH_START
from .option_positioning import NYSE_HOLIDAYS

L = SIP_DELAY = 15    # SIP is 15 minutes late; the last 15 bars come from IEX

# SIP and IEX minute bars of the regular session, one parquet file per symbol
# and feed, and the calendar days they cover beside them.
HISTORY_DIR = Path(__file__).resolve().parent.parent / "data" / "minute_tapes"
CACHE_LAYOUT = 1
FEEDS = ("sip", "iex")
BAR_COLUMNS = ["open", "high", "low", "close", "volume", "vwap"]


def nyse_sessions(dates) -> pd.DatetimeIndex:
    """Weekdays that are not NYSE holidays (half days included), among `dates`."""
    days = pd.DatetimeIndex(dates)
    holidays = pd.DatetimeIndex(pd.to_datetime(list(NYSE_HOLIDAYS)))
    return days[(days.dayofweek < 5) & ~days.isin(holidays)]


# --- the minute history: SIP and IEX, regular session ---------------------------------------

_history_lock = threading.Lock()


def _tape_path(symbol: str, feed: str) -> Path:
    return HISTORY_DIR / f"{symbol.upper()}_{feed}.parquet"


def _index_path(symbol: str) -> Path:
    return HISTORY_DIR / f"{symbol.upper()}_tape.json"


def empty_bars() -> pd.DataFrame:
    return pd.DataFrame(
        columns=BAR_COLUMNS, index=pd.DatetimeIndex([], tz=market_hours.MARKET_TZ, name="ts"), dtype=float
    )


def bars_frame(bars: "list[dict]") -> pd.DataFrame:
    """Alpaca `{"t","o","h","l","c","v","vw"}` bars -> an exchange-local frame
    of the regular session, sorted, de-duplicated."""
    if not bars:
        return empty_bars()
    idx = pd.to_datetime([b["t"] for b in bars], utc=True, format="ISO8601").tz_convert(
        market_hours.MARKET_TZ
    )
    df = pd.DataFrame(
        {
            "open": [float(b["o"]) for b in bars],
            "high": [float(b["h"]) for b in bars],
            "low": [float(b["l"]) for b in bars],
            "close": [float(b["c"]) for b in bars],
            "volume": [float(b.get("v") or 0.0) for b in bars],
            "vwap": [float(b.get("vw", b["c"])) for b in bars],
        },
        index=pd.DatetimeIndex(idx, name="ts"),
    )
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.between_time(RTH_START, RTH_END)


def credentials(key: "str | None", secret: "str | None") -> "tuple[str, str]":
    """The caller's Alpaca keys, else the environment's (SimLab has no sidebar)."""
    key = key or os.getenv("ALPACA_API_KEY", "")
    secret = secret or os.getenv("ALPACA_SECRET", "")
    if not (key and secret):
        raise ValueError(
            "the forecast needs Alpaca SIP and IEX minute bars and no Alpaca "
            "credentials are available (sidebar connection, or ALPACA_API_KEY / "
            "ALPACA_SECRET in the environment)."
        )
    return key, secret


def _fetch(symbol: str, start: datetime, end: datetime, key: str, secret: str, feed: str) -> pd.DataFrame:
    """One feed's regular-session minute bars for [start, end], split-adjusted."""
    from .rest import fetch_bars_range

    return bars_frame(fetch_bars_range(symbol, "1Min", start, end, key, secret,
                                       feed=feed, adjustment="split"))


def _fetch_stretch(symbol: str, first: date, before: date, key: str, secret: str) -> "dict[str, pd.DataFrame]":
    """Both feeds for the calendar days in [first, before)."""
    from .datalog import log_fetch

    tz = market_hours.MARKET_TZ
    start = datetime.combine(first, datetime.min.time(), tzinfo=tz)
    end = datetime.combine(before, datetime.min.time(), tzinfo=tz)
    out = {feed: _fetch(symbol, start, end, key, secret, feed) for feed in FEEDS}
    log_fetch(
        "minute bars (SIP + IEX tape history)",
        "Alpaca REST (SIP + IEX, regular session, split-adjusted)",
        symbol=symbol,
        detail=f"{len(out['sip'])} SIP + {len(out['iex'])} IEX bars from {first} to {before}",
    )
    return out


def _read_tapes(symbol: str) -> "tuple[dict, dict[str, pd.DataFrame]]":
    """The symbol's cached coverage and bars, or empty ones when unreadable or
    in another layout."""
    try:
        index = json.loads(_index_path(symbol).read_text())
    except (OSError, ValueError):
        index = {}
    if index.get("layout") != CACHE_LAYOUT or not index.get("from") or not index.get("through"):
        return {}, {feed: empty_bars() for feed in FEEDS}
    bars = {}
    for feed in FEEDS:
        try:
            bars[feed] = pd.read_parquet(_tape_path(symbol, feed))
        except Exception:  # noqa: BLE001 -- a broken file is an empty cache
            return {}, {feed: empty_bars() for feed in FEEDS}
    return index, bars


def _write_tapes(symbol: str, index: dict, bars: "dict[str, pd.DataFrame]") -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    for feed in FEEDS:
        path = _tape_path(symbol, feed)
        tmp = path.with_suffix(".tmp")
        bars[feed].to_parquet(tmp)
        tmp.replace(path)
    path = _index_path(symbol)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"layout": CACHE_LAYOUT, **index}))
    tmp.replace(path)


def _session_close(bars: pd.DataFrame, day: str) -> "float | None":
    on = bars[bars.index.strftime("%Y-%m-%d") == day]
    return float(on["close"].iloc[-1]) if len(on) else None


def _join(old: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    both = pd.concat([old, fresh]).sort_index()
    return both[~both.index.duplicated(keep="last")]


def raw_history(symbol: str, first: date, before: date,
                key: "str | None" = None, secret: "str | None" = None) -> "dict[str, pd.DataFrame]":
    """Both feeds' regular-session bars for the calendar days in [first, before).

    `highlow2_model.history_inputs`' scheme: the cache remembers which calendar
    days it has looked at, and only the days outside that stretch are fetched --
    so a live session fetches one day each morning and a replay inside the
    stretch fetches nothing. Unlike that one's, the stretch only ever grows,
    and grows contiguously (a request past either end fetches the gap too):
    a forecast asks for a session's history and then for the session itself,
    one day past it, and a cache that restarted on every request that did not
    overlap it would fetch the whole history again for every replayed day.
    Each extension re-reads the cached session at its seam: if that completed
    session's SIP close has moved, a split has rescaled the tape, and the cache
    is rebuilt from the request rather than mixed.
    """
    symbol = symbol.upper()
    last_wanted = before - timedelta(days=1)
    with _history_lock:
        index, bars = _read_tapes(symbol)
        lo = date.fromisoformat(index["from"]) if index.get("from") else None
        hi = date.fromisoformat(index["through"]) if index.get("through") else None
        if lo is None or hi is None or not len(bars["sip"]):
            lo = hi = None
        if lo is None or lo > first or hi < last_wanted:
            key, secret = credentials(key, secret)

            def fetch(a: date, b: date) -> "dict[str, pd.DataFrame]":
                return _fetch_stretch(symbol, a, b, key, secret)

            def merge(fresh: dict, seam: str) -> bool:
                was, now = _session_close(bars["sip"], seam), _session_close(fresh["sip"], seam)
                if was is not None and now is not None and abs(now / was - 1.0) > 1e-6:
                    return False
                for feed in FEEDS:
                    bars[feed] = _join(bars[feed], fresh[feed])
                return True

            ok = True
            if lo is None:
                bars = fetch(first, before)
                lo, hi = first, last_wanted
            else:
                if lo > first:
                    seam = bars["sip"].index.min().strftime("%Y-%m-%d")
                    ok = merge(fetch(first, date.fromisoformat(seam) + timedelta(days=1)), seam)
                    lo = first
                if ok and hi < last_wanted:
                    seam = bars["sip"].index.max().strftime("%Y-%m-%d")
                    ok = merge(fetch(date.fromisoformat(seam), before), seam)
                    hi = last_wanted
            if not ok:
                bars = fetch(first, before)
                lo, hi = first, last_wanted
            _write_tapes(symbol, {"from": lo.isoformat(), "through": hi.isoformat()}, bars)
    window = {}
    for feed in FEEDS:
        b = bars[feed]
        stamp = b.index.tz_convert(market_hours.MARKET_TZ).normalize().tz_localize(None)
        window[feed] = b[(stamp >= pd.Timestamp(first)) & (stamp < pd.Timestamp(before))]
    return window


# --- this session's tape -----------------------------------------------------------


def today_et() -> date:
    return datetime.now(market_hours.MARKET_TZ).date()


def bar_time(day: date, minute: int) -> datetime:
    """The exchange-local timestamp of bar `minute` (0 = 09:30) on `day`."""
    return datetime(day.year, day.month, day.day, 9, 30, tzinfo=market_hours.MARKET_TZ) + timedelta(
        minutes=int(minute)
    )


# Live, IEX's bar t is asked for the moment the caller's bar t has closed, and
# Alpaca can publish it a moment later (`highlow2_model.fetch_morning`'s retry).
_LIVE_RETRIES = 2
_LIVE_RETRY_SEC = 1.5
_LIVE_FRESH_SEC = 45


def live_tapes(symbol: str, day: date, through: int,
               key: "str | None" = None, secret: "str | None" = None,
               retries: int = None) -> "tuple[pd.DataFrame, pd.DataFrame, bool]":
    """Today's SIP bars through `through - 15` and IEX bars through `through`,
    straight from Alpaca, and whether IEX's bar `through` was in (False for a
    fetch made before it was published -- forecast from, not memoised).

    The SIP window ends 15 bars back, the line the basic plan's delay draws:
    a request reaching into the trailing 15 minutes is refused. `retries`
    (default `_LIVE_RETRIES`) is how often a missing IEX bar is asked for
    again, `_LIVE_RETRY_SEC` apart; a chart passes 0 rather than wait."""
    retries = _LIVE_RETRIES if retries is None else int(retries)
    key, secret = credentials(key, secret)
    start = bar_time(day, 0)
    sip = empty_bars()
    if through - L >= 0:
        sip = _fetch(symbol, start, bar_time(day, through - L), key, secret, "sip")
    target = bar_time(day, through)
    for attempt in range(retries + 1):
        iex = _fetch(symbol, start, target, key, secret, "iex")
        settled = bool(len(iex)) and iex.index[-1] >= target
        fresh = datetime.now(timezone.utc) < target + timedelta(minutes=1, seconds=_LIVE_FRESH_SEC)
        if settled or not fresh or attempt == retries:
            break
        time.sleep(_LIVE_RETRY_SEC)
    return sip, iex, settled or not fresh
