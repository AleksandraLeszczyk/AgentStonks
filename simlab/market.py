"""Time-windowed views over a stored dataset.

`SimMarket` owns the raw stored series for one simulation (minute bars, daily
bars, news, market indicators) and answers every "as of simulated time t"
question the engine and the patched fetchers need. All methods are pure reads
over in-memory lists -- the simulation never touches the network.

Time convention: a minute bar stamped T covers [T, T+60) -- true of both
sources the store holds, Alpaca and yfinance. It is *completed* -- and
therefore visible to the agent -- once t >= T + 60. The engine steps the clock
to exactly those completion moments.

The `live` feed (`simlab.data.LIVE_FEED`) is the live app's view of the tape
rather than one tape: at t, a bar that ended at least SETTLED_BAR_AGE_MIN
minutes before t is SIP's, and a younger one IEX's -- as the live buffer swaps
its young single-venue candles for settled SIP bars on every backfill
(`bar_history.fetch_live_bars`). Each series keeps the two tapes side by side:
`minute_bars` is the settled one (SIP, IEX where SIP has no bar -- the live
buffer keeps a young bar nothing replaces) and `recent_bars` the young one
(IEX, SIP for a regular-session minute IEX has no bar in -- live fills those
holes from yfinance, the consolidated tape). The newest bar, the price and
every read of the bar buffer are the young tape's; whole-day reads (the day's
running volume and range, the volume tools, charts) stay on the settled one.
"""
from __future__ import annotations

from bisect import bisect_right
from functools import lru_cache
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from agent_stonks import cache_files, clock, minute_momentum
from agent_stonks.config import SETTLED_BAR_AGE_MIN
from agent_stonks.market_hours import MARKET_CLOSE, MARKET_OPEN, MARKET_TZ

from . import data

BAR_SEC = 60.0
SETTLE_AFTER = timedelta(minutes=SETTLED_BAR_AGE_MIN)


def parse_ts(raw: object) -> Optional[datetime]:
    return clock.parse_iso(raw)


def _parsed(bars: "list[dict]") -> "tuple[list[dict], list[datetime]]":
    """The bars that carry a timestamp, and those timestamps."""
    kept: "list[dict]" = []
    stamps: "list[datetime]" = []
    for bar in bars:
        ts = parse_ts(bar.get("t"))
        if ts is not None:
            kept.append(bar)
            stamps.append(ts)
    return kept, stamps


def _in_regular_session(ts: datetime) -> bool:
    local = ts.astimezone(MARKET_TZ).time()
    return MARKET_OPEN <= local < MARKET_CLOSE


def _merged(
    primary: "list[dict]", fallback: "list[dict]", regular_only: bool = False
) -> "tuple[list[dict], list[datetime]]":
    """`primary`'s bars, plus `fallback`'s for the minutes `primary` has none
    in (only regular-session ones when `regular_only`), in time order."""
    by_ts: "dict[datetime, dict]" = {}
    for bar, ts in zip(*_parsed(fallback)):
        if not regular_only or _in_regular_session(ts):
            by_ts[ts] = bar
    bars, stamps = _parsed(primary)
    by_ts.update(zip(stamps, bars))
    stamps = sorted(by_ts)
    return [by_ts[ts] for ts in stamps], stamps


class _SymbolSeries:
    """One symbol's stored series for the simulated day range, pre-parsed."""

    def __init__(self, symbol: str, days: list[date], feed: str = data.DEFAULT_FEED) -> None:
        self.symbol = symbol
        self.feed = feed
        tapes = [
            [bar for day in days for bar in data.load_day_bars(symbol, day, tape)]
            for tape in data.minute_tapes(feed)
        ]
        # The young tape and how old a bar must be to leave it: None, and no
        # young tape at all, on a single-tape feed.
        self.settle_after: Optional[timedelta] = None
        self.recent_bars: list[dict] = []
        self.recent_ts: list[datetime] = []
        if len(tapes) == 2:
            settled, recent = tapes
            self.minute_bars, self.minute_ts = _merged(settled, recent)
            self.recent_bars, self.recent_ts = _merged(recent, settled, regular_only=True)
            self.settle_after = SETTLE_AFTER
        else:
            self.minute_bars, self.minute_ts = _parsed(tapes[0])

        self.daily_bars: list[dict] = data.load_daily_bars(symbol, feed)
        self.news: list[dict] = []
        for day in days:
            self.news.extend(data.load_news(symbol, day))
        self.news.sort(key=lambda a: str(a.get("created_at") or ""))
        self.news_ts: list[Optional[datetime]] = [parse_ts(a.get("created_at")) for a in self.news]

        # Per exchange-local day, built once: the bar times and the running
        # open/high/low/close/volume of that day's tape. Every "as of t" read of
        # today's partial daily bar or volume is then one bisection, where it
        # used to be a scan of the whole stored tape on every simulated minute
        # -- which made a replay quadratic in its bars and a tuning grid of them
        # impractical. Accumulated in tape order, so the sums are the same
        # floats the scans produced.
        self.day_index: "dict[date, dict]" = {}
        for bar, ts in zip(self.minute_bars, self.minute_ts):
            day = ts.astimezone(MARKET_TZ).date()
            entry = self.day_index.get(day)
            high, low = float(bar["h"]), float(bar["l"])
            volume = float(bar.get("v") or 0.0)
            if entry is None:
                entry = self.day_index[day] = {
                    "ts": [], "open": float(bar["o"]), "high": [], "low": [],
                    "close": [], "volume": [],
                }
            else:
                high = max(entry["high"][-1], high)
                low = min(entry["low"][-1], low)
                volume = entry["volume"][-1] + volume
            entry["ts"].append(ts)
            entry["high"].append(high)
            entry["low"].append(low)
            entry["close"].append(float(bar["c"]))
            entry["volume"].append(volume)
        self._prior_daily: "dict[str, list[dict]]" = {}

    def completed_in_day(self, day: date, t: datetime) -> "tuple[dict | None, int]":
        """That day's index entry and how many of its bars are completed by `t`."""
        entry = self.day_index.get(day)
        if entry is None:
            return None, 0
        return entry, bisect_right(entry["ts"], t - timedelta(seconds=BAR_SEC))

    def view(self, t: datetime) -> "tuple[int, int, int]":
        """Where the bar buffer at `t` is cut, as `(i, j0, j1)`: it is
        `minute_bars[:i] + recent_bars[j0:j1]`, the settled bars and then the
        young ones -- every bar completed by `t`, from the tape its age calls for.
        """
        end = t - timedelta(seconds=BAR_SEC)
        if self.settle_after is None:
            return bisect_right(self.minute_ts, end), 0, 0
        cut = end - self.settle_after
        return (
            bisect_right(self.minute_ts, cut),
            bisect_right(self.recent_ts, cut),
            bisect_right(self.recent_ts, end),
        )

    def prior_daily(self, today: str) -> "list[dict]":
        """Stored daily bars dated strictly before `today` (ISO), cached per date.

        Callers get the cached list itself and must copy before mutating.
        """
        cached = self._prior_daily.get(today)
        if cached is None:
            cached = [b for b in self.daily_bars if str(b.get("t", ""))[:10] < today]
            self._prior_daily[today] = cached
        return cached


@lru_cache(maxsize=256)
def _prior_momentum(symbol: str, day: date, feed: str, versions: tuple) -> float | None:
    """Share the scalar across cells in a worker, never a mutable market."""
    bars = [bar for prior in minute_momentum.prior_week_days(day)
            for bar in data.load_day_bars(symbol, prior, feed)]
    result = minute_momentum.compute(bars, day.isoformat())
    return result["abs_mean_minute_momentum"] if result is not None else None


class SimMarket:
    """Dataset-backed market data for one simulation run.

    `feed` names which tape to read, and is not cosmetic: the same day on
    `yfinance`, on `iex` and on `sip` is a different set of bars, so it belongs
    to the identity of a run rather than to how the data happened to be
    fetched. See the `simlab.data` module docstring.
    """

    def __init__(
        self, symbols: list[str], days: list[date], feed: str = data.DEFAULT_FEED
    ) -> None:
        self.symbols = [s.upper() for s in symbols]
        self.days = sorted(days)
        self.feed = feed
        self.series: dict[str, _SymbolSeries] = {
            sym: _SymbolSeries(sym, self.days, feed) for sym in self.symbols
        }
        self.indicators = data.load_market_indicators()
        # `abs_mean_minute_momentum` per (symbol, ET day): a stored week never
        # changes during a replay, and every simulated minute asks for it.
        self._minute_move: "dict[tuple[str, date], float | None]" = {}

    # --- timeline ---------------------------------------------------------

    def step_times(self, day: date) -> list[datetime]:
        """Every bar-completion moment (T + 60s) across all symbols on `day`,
        deduplicated and ordered -- the engine's discrete timeline."""
        out: set[datetime] = set()
        for series in self.series.values():
            for ts in series.minute_ts:
                if ts.astimezone(MARKET_TZ).date() == day:
                    out.add(ts + timedelta(seconds=BAR_SEC))
        return sorted(out)

    def session_open(self, day: date) -> datetime:
        return datetime.combine(day, MARKET_OPEN, tzinfo=MARKET_TZ).astimezone(timezone.utc)

    def session_close(self, day: date) -> datetime:
        return datetime.combine(day, MARKET_CLOSE, tzinfo=MARKET_TZ).astimezone(timezone.utc)

    # --- per-symbol views at time t --------------------------------------

    def abs_mean_minute_momentum(self, symbol: str, t: datetime) -> "float | None":
        """Last week's mean absolute one-minute move, as of the session `t` is in.

        The live value, measured the live way (`minute_momentum.compute`) from
        the stored sessions of the week before -- whatever the store holds on
        this run's feed, dataset or not. None when it holds none of them, which
        the trader reads as "cannot tell" rather than as a number.
        """
        day = t.astimezone(MARKET_TZ).date()
        key = (symbol.upper(), day)
        if key not in self._minute_move:
            versions = tuple(cache_files.version(data.stored_bars_path(key[0], prior, self.feed))
                             for prior in minute_momentum.prior_week_days(day))
            self._minute_move[key] = _prior_momentum(key[0], day, self.feed, versions)
        return self._minute_move[key]

    def _series(self, symbol: str) -> "_SymbolSeries | None":
        """One symbol's stored series, or None when the dataset has no such
        symbol.

        Every per-symbol read below goes through this and returns its *empty*
        answer for an unknown symbol, rather than raising `KeyError`. That is
        not leniency, it is the contract `simlab.patches` claims to honour: the
        live fetches these stand in for return `[]`/`None` when a symbol cannot
        be had, so a caller asking for one it did not get should see the same
        thing in a replay as it would live -- and then refuse for its own
        reasons, in its own words.

        The failure this prevents is specific and was observed rather than
        imagined. Any model reading a *second* symbol for context -- a market
        index like SPY for a relative-strength or beta feature is the obvious
        case -- resolves it through the patched daily fetch, and on a dataset
        recorded for one stock that used to raise a bare ``'SPY'`` out of the
        middle of the day loop. It did not refuse the session; it ended the
        whole simulation, with "partial results below". Standing the session
        down with a sentence naming what was missing is the intended behaviour
        of every such model, and it only works if the read comes back empty.

        A symbol the run actually *trades* is checked long before this, when the
        experiment is queued (`app.missing_rule_symbols`), so nothing is
        silently swallowed here: that error is louder, earlier, and names the
        dataset to re-download.
        """
        return self.series.get(str(symbol).upper())

    def completed_bars(self, symbol: str, t: datetime) -> list[dict]:
        """Minute bars completed by `t`, oldest first (the SymbolState buffer),
        each from the tape its age at `t` calls for (`_SymbolSeries.view`)."""
        series = self._series(symbol)
        if series is None:
            return []
        i, j0, j1 = series.view(t)
        return series.minute_bars[:i] + series.recent_bars[j0:j1]

    def price_at(self, symbol: str, t: datetime) -> Optional[float]:
        """Close of the last bar completed by `t` -- the simulated tape price."""
        series = self._series(symbol)
        if series is None:
            return None
        i, j0, j1 = series.view(t)
        if j1 > j0:
            bar = series.recent_bars[j1 - 1]
        elif i:
            bar = series.minute_bars[i - 1]
        else:
            return None
        try:
            return float(bar["c"])
        except (KeyError, TypeError, ValueError):
            return None

    def fill_price(self, symbol: str, t: datetime) -> Optional[float]:
        """The price an order placed at `t` trades at: the close of the settled
        tape's bar completed by `t`.

        Not `price_at`, which is what the agent *sees*. On the `live` feed that
        is the young IEX bar -- one venue, a few cents off the market -- while
        an order fills against the whole market, which SIP is; SIP's bar for
        the minute that just ended is in the dataset even though the agent is
        not shown it for another 15 minutes. On a single-tape feed the two are
        the same number.
        """
        series = self._series(symbol)
        if series is None:
            return None
        i = bisect_right(series.minute_ts, t - timedelta(seconds=BAR_SEC))
        if not i:
            return None
        try:
            return float(series.minute_bars[i - 1]["c"])
        except (KeyError, TypeError, ValueError):
            return None

    def daily_bars_at(self, symbol: str, t: datetime) -> list[dict]:
        """Daily bars visible at `t`: completed days strictly before t's
        trading date, plus today's partial bar rebuilt from the minute tape --
        mirroring what the live REST daily fetch shows mid-session.

        Read off the series' per-day index (`_SymbolSeries.day_index`) rather
        than rebuilt by scanning the tape, which this used to do on every
        simulated minute. `tests/test_tuning.py` pins it against that scan.
        """
        today = t.astimezone(MARKET_TZ).date()
        series = self._series(symbol)
        if series is None:
            return []
        out = list(series.prior_daily(today.isoformat()))
        entry, done = series.completed_in_day(today, t)
        if done:
            out.append(
                {
                    "t": f"{today.isoformat()}T05:00:00Z",
                    "o": entry["open"],
                    "h": entry["high"][done - 1],
                    "l": entry["low"][done - 1],
                    "c": entry["close"][done - 1],
                    "v": entry["volume"][done - 1],
                }
            )
        return out

    def day_volume(self, symbol: str, t: datetime) -> float:
        """Volume of `t`'s trading day in the bars completed by `t`."""
        series = self._series(symbol)
        if series is None:
            return 0.0
        entry, done = series.completed_in_day(t.astimezone(MARKET_TZ).date(), t)
        return entry["volume"][done - 1] if done else 0.0

    def completed_daily_bars(self, symbol: str, t: datetime) -> list[dict]:
        """Stored daily bars for days that finished strictly before t's date.

        `daily_bars_at` is the mid-session view -- completed days plus today
        rebuilt from the minute tape -- and is what the live REST daily fetch
        shows. This is the stricter one: no partial row at all, matching
        `historical.fetch_daily_ohlc_bars`, whose contract is that a caller can
        never reach today's outcome through a row it cannot tell apart.
        """
        today = t.astimezone(MARKET_TZ).date().isoformat()
        series = self._series(symbol)
        if series is None:
            return []
        return list(series.prior_daily(today))

    def session_open_price(self, symbol: str, t: datetime) -> Optional[float]:
        """Today's official opening print from the stored daily bar, or None.

        This is the one field of the simulated day's *stored* daily bar that
        may be read during that day, and it is worth being precise about why
        it is not look-ahead: the open is fixed by the 9:30 auction and never
        changes afterwards, so a bar stored after the close carries the same
        number a live fetch would have returned at 9:31. Nothing else from that
        row is exposed -- `completed_daily_bars` excludes it entirely, and the
        high, low and close are the day's outcome.

        Returns None before the open, so a caller cannot read tomorrow's
        auction out of a pre-market cycle.
        """
        today = t.astimezone(MARKET_TZ).date()
        if t.astimezone(MARKET_TZ).time() < MARKET_OPEN:
            return None
        series = self._series(symbol)
        if series is None:
            return None
        for bar in series.daily_bars:
            if str(bar.get("t", ""))[:10] == today.isoformat():
                try:
                    return float(bar["o"])
                except (KeyError, TypeError, ValueError):
                    return None
        return None

    def prev_close(self, symbol: str, t: datetime) -> Optional[float]:
        today = t.astimezone(MARKET_TZ).date().isoformat()
        series = self._series(symbol)
        if series is None:
            return None
        prior = series.prior_daily(today)
        if not prior:
            return None
        try:
            return float(prior[-1]["c"])
        except (KeyError, TypeError, ValueError):
            return None

    def news_at(self, symbol: str, t: datetime) -> list[dict]:
        """Articles published by `t`, newest first (the SymbolState news list)."""
        series = self._series(symbol)
        if series is None:
            return []
        out = [
            article
            for article, ts in zip(series.news, series.news_ts)
            if ts is not None and ts <= t
        ]
        return list(reversed(out))

    def fresh_news(self, symbol: str, after: datetime, until: datetime) -> list[dict]:
        """Articles published in (after, until] -- the wake-the-agent interrupt."""
        series = self._series(symbol)
        if series is None:
            return []
        return [
            article
            for article, ts in zip(series.news, series.news_ts)
            if ts is not None and after < ts <= until
        ]

    # --- market indicators ------------------------------------------------

    def indicator_closes(self, name: str, t: datetime) -> list[tuple[str, float]]:
        """(date, close) pairs for SPY/VIX/VIX3M up to and including t's date."""
        today = t.astimezone(timezone.utc).date().isoformat()
        return [
            (row["date"], float(row["close"]))
            for row in self.indicators.get(name, [])
            if row["date"] <= today
        ]

    def bars_window(self, symbol: str, start: datetime, end: datetime) -> list[dict]:
        """Bars with start <= T < end (the patched fetch_bars_window)."""
        series = self._series(symbol)
        if series is None:
            return []
        return [
            bar
            for bar, ts in zip(series.minute_bars, series.minute_ts)
            if start <= ts < end
        ]
