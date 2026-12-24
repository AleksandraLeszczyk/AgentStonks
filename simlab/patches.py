"""The simulation context: reroute every live-fetch call site to the dataset.

`simulation_context(market)` is the single place that knows which parts of
``agent_stonks`` would otherwise touch the network (or the wall clock) during
an agent cycle, and swaps each one for a dataset-backed equivalent for the
duration of a simulation:

- ``clock``                       -> pinned by the engine per step (cleared here on exit)
- ``agent.fetch_bars_window``     -> stored minute bars (opening-range recovery)
- ``agent.fetch_corporate_actions`` -> none scheduled (not part of the dataset)
- ``historical.fetch_market_indicators`` -> stored SPY/VIX/VIX3M closes,
  clipped to the simulated date (also covers ``tactics.fetch_vix_level`` and
  the ``vix`` tactic condition, which read through the same function)
- ``historical.fetch_analyst_targets`` -> an honest "not available in
  simulation" note (no point-in-time history of targets is stored; a note
  keeps the agent reasoning on real data instead of on today's targets
  leaking into the past)
- ``historical.fetch_intraday_volume_bars`` / ``fetch_intraday_bars`` /
  ``fetch_intraday_bars_for_date`` / ``fetch_daily_volume_bars`` (the volume
  tools' and the opening window's consolidated-tape reads)
  -> stored minute/daily bars clipped to the simulated clock. Live these hit
  yfinance for *wall-clock today*, which inside a simulation is a different
  day entirely; and a dated fetch of the simulated day would return bars from
  hours in the simulated future. Both leaks corrupted every stored
  volume_detective run before this patch existed.
- ``historical.fetch_daily_ohlc_bars`` / ``fetch_session_open`` (the long
  daily history and today's opening print a per-session model needs) ->
  stored daily bars for days that finished before the simulated one, plus
  the simulated day's own auction open, which is fixed at 9:30 and therefore
  point-in-time honest
- ``event_days.fetch_earnings_stamps`` / ``briefing_verdict`` (the days-off
  check) -> the earnings dates SimLab keeps (``session_context.earnings_dates``,
  the Orchestra selection's copy), and only the briefing verdicts the live app
  recorded before 09:35 on the replayed day -- what a run that morning could
  have read; the calendar itself is a file and needs no patch
- ``gamma_history.refresh_chain`` (Apple Trader's negative-gamma rule keeps
  today's options chain fresh) -> nothing: there is no chain of a past day,
  so the rule reads only the net gamma the live app kept for each bar
- ``momentum_regime.minute_frame`` (not a fetch: a faster route to the same
  answer) -> today's frame sliced out of one frame per replayed day, instead
  of rebuilt from the bar buffer on every cycle. Same rows; it is what makes a
  tuning grid of rule replays affordable

Deliberately *not* patched: ``highlow_model.history_frame``. The HighLow
forecast reads Alpaca SIP minute history strictly before the session date it is
handed -- the simulated day, never the wall clock -- so a replay already gets
the history a live run on that day would have had, from the model's own disk
cache (``data/highlow/``). Nothing about the dataset could supply it anyway:
it needs ~150 sessions of minute bars and a dataset stores a handful. It reads
with ALPACA_API_KEY / ALPACA_SECRET, since the engine's own keys are
placeholders (``DayRangeTrader._plan_session`` withholds them in a replay).
The same goes for ``highlow2_model.history_inputs`` and ``fetch_morning``: the
HighLow2 forecast reads SIP and IEX minute history and that morning's
pre-market and IEX opening, all cut at the session date it is handed, from its
own cache (``data/highlow2/``) or Alpaca with the environment's keys.
And for ``option_positioning``: the option tables (``positioning_rows`` -- the
SIP session closes, the contract list, the daily option bars and ^IRX) are all
cut at the previous close of the session date they are handed, never the wall
clock, and cached under ``data/option_positioning/``. A positioning row is only
ever built for a close that is over on the real clock.
And for the models that forecast at every bar (``goodmoments_model``,
``next2h_model``): a replayed session's own SIP and IEX minute bars are
read whole from the shared cache (``minute_tapes``, ``data/minute_tapes/``) or
Alpaca and cut, minute by minute, at SIP 15 bars back and IEX through the bar
-- the live view of that minute -- so a replay of any dataset forecasts from
the tape the model was fitted on, not the dataset's. Only a session that is
today on the real clock is fetched live. Last night's option table comes from
the shared option cache, cut at the previous close, and Yahoo's analyst table
is filtered to the notes stamped before each bar's close.

``market_fall`` (Apple Trader's SPY circuit breaker) is not
patched either: a past session is read whole from the same tape cache and cut
at the bar it is asked about, SIP 15 bars back and IEX through the bar.

Keeping every patch point in this one module means a new live fetch added to
the app fails loudly here (the setattr asserts the attribute exists) instead
of silently leaking real-time data into simulated sessions.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Iterator

import numpy as np
import pandas as pd

from agent_stonks import agent as agent_mod
from agent_stonks import clock, event_days, gamma_history, historical, momentum_regime
from agent_stonks.market_hours import MARKET_TZ

from .market import BAR_SEC, SimMarket


def _series(pairs: list[tuple[str, float]]) -> pd.Series:
    if not pairs:
        return pd.Series(dtype=float)
    dates, closes = zip(*pairs)
    return pd.Series(closes, index=pd.to_datetime(dates))


def patch_table(market: SimMarket, original=getattr) -> "list[tuple[object, str, object]]":
    """Every (module, attribute, replacement) `simulation_context` swaps in.

    Also read by the live app's replay of a past session
    (`agent_stonks.replay`), which routes the same call sites to the same
    replacements -- but only for the threads it binds, since the live session
    beside it must keep the real fetches. `original(module, name)` gives the
    real function behind an attribute, for the one replacement that falls back
    to it; the replay passes its own, because by then the attribute holds its
    dispatcher.
    """
    def fake_bars_window(symbol, timeframe, start, end, key, secret, feed="iex", limit=200):
        return market.bars_window(str(symbol).upper(), start, end)

    def fake_corporate_actions(symbol, key, secret, days_ahead=14):
        return []

    def fake_market_indicators(days: int = 365, ttl_sec: int = 300) -> dict:
        now = clock.now()
        return {
            name: _series(market.indicator_closes(name, now))
            for name in ("spy", "vix", "vix3m")
        }

    def fake_analyst_targets(symbol, current_price=None):
        return {
            "note": (
                "analyst price targets are not available in simulation "
                "(no point-in-time history stored) -- weigh the technical read instead"
            )
        }

    def _bars_for_day(symbol: str, day, now: datetime) -> list[dict]:
        """Stored minute bars for one ET `day`, completed by `now` -- a full
        day for a past session, clipped mid-day for the simulated one."""
        series = market.series.get(str(symbol).upper())
        if series is None:
            return []
        return [
            bar
            for bar, ts in zip(series.minute_bars, series.minute_ts)
            if ts.astimezone(MARKET_TZ).date() == day
            and ts + timedelta(seconds=BAR_SEC) <= now
        ]

    def fake_intraday_volume_bars(symbol, interval="1m", ttl_sec=0):
        now = clock.now()
        return _bars_for_day(symbol, now.astimezone(MARKET_TZ).date(), now)

    def fake_intraday_bars_for_date(symbol, date, interval="1m"):
        # Same contract as the live fetch: bad format raises ValueError, a day
        # with no stored bars returns [] (the tool turns that into its honest
        # "no intraday bars for <day>" note).
        try:
            day = datetime.strptime(date, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError(f"date must be 'YYYY-MM-DD', got {date!r}") from exc
        return _bars_for_day(symbol, day, clock.now())

    def fake_market_beta(symbol, days=180, ttl_sec=0):
        now = clock.now()
        since = (now.astimezone(MARKET_TZ).date() - timedelta(days=days)).isoformat()

        def closes(ticker):
            return _series([(str(row["t"])[:10], float(row["c"]))
                            for row in market.completed_daily_bars(ticker, now)
                            if str(row["t"])[:10] >= since and row.get("c") is not None])

        return historical.market_beta(closes(symbol), closes(historical.SPY_SYMBOL), days)

    def fake_daily_volume_bars(symbol, days=90, ttl_sec=0):
        # Live shape: {"t": "YYYY-MM-DD", "v": volume}, today's partial row
        # included (downstream ADV helpers exclude today themselves).
        return [
            {"t": str(bar.get("t", ""))[:10], "v": float(bar.get("v") or 0.0)}
            for bar in market.daily_bars_at(str(symbol).upper(), clock.now())
        ]

    def fake_daily_ohlc_bars(symbol, days=420, ttl_sec=0):
        # Completed days only, matching the live fetch's contract -- so a model
        # reading a year of daily history sees the same shape either way, and
        # today's outcome is not sitting in the last row waiting to be used.
        return [
            {"t": str(bar.get("t", ""))[:10], "o": float(bar["o"]), "h": float(bar["h"]),
             "l": float(bar["l"]), "c": float(bar["c"]), "v": float(bar.get("v") or 0.0)}
            for bar in market.completed_daily_bars(str(symbol).upper(), clock.now())
        ]

    def fake_session_open(symbol, ttl_sec=0):
        return market.session_open_price(str(symbol).upper(), clock.now())

    # Not a fetch: a faster route to the same frame. The rule agents rebuild
    # today's minute frame from the bar buffer on every cycle, a DataFrame of up
    # to 1,200 dicts once per simulated minute -- a quarter of a replay's time.
    # The replay holds the whole tape already, so each day is framed once and
    # sliced to the bars completed by the pinned clock, which is exactly what
    # the engine's buffer holds (a stored day is ~960 bars, under SIM_MAX_BARS).
    # Pinned row for row against the original by `tests/test_tuning.py`.
    # On a tiered (`live`) feed the frame is the settled day's prefix up to the
    # settle cut followed by the young tape's rows after it, the same split the
    # engine's buffer has (`SimMarket.completed_bars`); `bar_of_day` is then
    # renumbered, since it counts the rows of the session the frame holds.
    original_minute_frame = original(momentum_regime, "minute_frame")
    day_frames: "dict[str, tuple[dict, dict]]" = {}
    aligned = {}

    def _by_day(bars):
        full = momentum_regime.frame_from_bars(bars)
        return {day: frame for day, frame in full.groupby(full.index.date)} if len(full) else {}

    def fast_minute_frame(sym_state):
        symbol = str(getattr(sym_state, "symbol", "") or "").upper()
        series = market.series.get(symbol)
        if series is None:
            return original_minute_frame(sym_state)
        frames = day_frames.get(symbol)
        if frames is None:
            frames = (_by_day(series.minute_bars), _by_day(series.recent_bars))
            day_frames[symbol] = frames
        now = clock.now()
        day = now.astimezone(MARKET_TZ).date()
        frame = frames[0].get(day)
        if frame is None:
            return original_minute_frame(sym_state)
        cutoff = pd.Timestamp(now - timedelta(seconds=BAR_SEC))
        if series.settle_after is None:
            return frame.iloc[: frame.index.searchsorted(cutoff, side="right")].copy()
        cut = cutoff - series.settle_after
        split = frame.index.searchsorted(cut, side="right")
        recent = frames[1].get(day)
        # With identical timestamps the settled prefix never needs a concat
        # or renumbering. Update only rows that aged out of the young window.
        if recent is not None and frame.index.equals(recent.index):
            slot = symbol, day
            if slot not in aligned or split < aligned[slot][0]:
                # Both feeds have the same session metadata. Keep private
                # arrays so switching a row to SIP never revises a prior read.
                young = {c: recent[c].array.copy() for c in recent}
                settled = {c: frame[c].array for c in ("open", "high", "low", "close", "volume")}
                aligned[slot] = 0, young, settled
            previous, current, settled = aligned[slot]
            if split > previous:
                for col, values in settled.items():
                    current[col][previous:split] = values[previous:split]
                aligned[slot] = split, current, settled
            end = frame.index.searchsorted(cutoff, side="right")
            return pd.DataFrame({c: values[:end] for c, values in current.items()},
                                index=frame.index[:end], copy=True)
        head = frame.iloc[:split]
        if recent is None:
            return head.copy()
        tail = recent.iloc[
            recent.index.searchsorted(cut, side="right"): recent.index.searchsorted(cutoff, side="right")
        ]
        if not len(tail):
            return head.copy()
        out = pd.concat([head, tail])
        out["bar_of_day"] = np.arange(len(out), dtype=head["bar_of_day"].dtype)
        return out

    def kept_earnings_stamps(ticker, day):
        from .session_context import earnings_dates

        return earnings_dates(ticker)

    def verdict_before_the_open(symbol, day):
        return event_days.recorded_verdict(symbol, day, before_cutoff=True)

    def no_chain_refresh(sym_state):
        return None

    patches = [
        (momentum_regime, "minute_frame", fast_minute_frame),
        (event_days, "fetch_earnings_stamps", kept_earnings_stamps),
        (event_days, "briefing_verdict", verdict_before_the_open),
        (gamma_history, "refresh_chain", no_chain_refresh),
        (agent_mod, "fetch_bars_window", fake_bars_window),
        (agent_mod, "fetch_corporate_actions", fake_corporate_actions),
        (historical, "fetch_market_beta", fake_market_beta),
        (historical, "fetch_market_indicators", fake_market_indicators),
        (historical, "fetch_analyst_targets", fake_analyst_targets),
        (historical, "fetch_intraday_volume_bars", fake_intraday_volume_bars),
        (historical, "fetch_intraday_bars", fake_intraday_volume_bars),
        (historical, "fetch_intraday_bars_for_date", fake_intraday_bars_for_date),
        (historical, "fetch_daily_volume_bars", fake_daily_volume_bars),
        (historical, "fetch_daily_ohlc_bars", fake_daily_ohlc_bars),
        (historical, "fetch_session_open", fake_session_open),
    ]
    return patches


@contextmanager
def simulation_context(market: SimMarket) -> Iterator[None]:
    patches = patch_table(market)
    saved = []
    for module, name, replacement in patches:
        saved.append((module, name, getattr(module, name)))  # raises if renamed upstream
        setattr(module, name, replacement)
    try:
        yield
    finally:
        for module, name, original in saved:
            setattr(module, name, original)
        clock.clear()
