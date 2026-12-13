"""Where the day's high and low will land, called at 9:35 (HighLow).

The same question TimeToChange3's day-range model answered (removed from the
app 2026-10-25), asked of a much larger dataset and anchored differently.
FinNotebooks' `HighLow_5m` project writes it as `highlow15m_<TICKER>.*` in `Code/Models`:

    up   = log(high  / close5) / adr14     how far above the 9:35 price the high lands
    down = log(close5 / low)   / adr14     how far below it the low lands

    pred_high = max(close5 * exp(up   * adr14), high5)
    pred_low  = min(close5 * exp(-down * adr14), low5)

`close5`, `high5`, `low5` come from the first five 1-minute bars; `adr14` is the
mean `log(high/low)` of the previous 14 sessions. The blend is picked per ticker
on validation and the bundle records it: AAPL ships 0.5 LightGBM + 0.5
N-BEATS, INTC N-HiTS alone, MU 0.25 LightGBM + 0.5 N-BEATS + 0.25 N-HiTS, NVDA
0.5 LightGBM + 0.5 N-HiTS, TMO 0.25 LightGBM + 0.25 N-BEATS + 0.5 N-HiTS, AMD
0.5 LightGBM + 0.25 N-BEATS + 0.25 N-HiTS, AMGN N-BEATS alone, MCD 0.25
N-BEATS + 0.75 N-HiTS; every other
candidate is in the bundle at weight 0 and is not loaded. (BE, AVGO, QCOM, ORCL
and META had bundles too until 2026-10-25; the mirror machinery they brought
in -- the theme peers, the trade counts -- is still read by the ones left.) On the 129-session
test window AAPL scores 0.0050 mean absolute log error per extreme ($1.37)
against TimeToChange3's 0.0077, INTC 0.0150 ($1.22) against 0.0216.

Each notebook may build custom feature groups beside the base 48 and keep
whichever earn their place on validation. Mirrored here (`GROUP_COLS`): the
"theme" peers (below; TMO, AMGN, AMD, MCD), the five NVDA reads (further below) --
market, regime, premarket, afterhours, opening_shape -- and the
microstructure (last; AMGN). Not mirrored: calendar (only weight-0 linear medians
read it so far). `_build_bundle` refuses a bundle whose weighted candidates
read a column outside the mirror rather than predicting off a missing one.

Half days: the notebook drops an explicit list of NYSE 13:00 closes (a bar
count misses some -- INTC's 28 Nov 2025 passed it). That list ends in 2025, so
`session_report` uses the rule that generates it (`newsimpact_model.early_close`).

Apple Trader uses it *only* for the forecast. Everything downstream -- the two
resting levels, the breach update, the managed exit, the circuit breaker -- is
`apple_trader.DayRangeTrader`, reading `pred_high`/`pred_low` from here (or
from `highlow2_model`). `forecast_session` returns the same keys as that one
for exactly that reason.

The mirror contract
-------------------
The `--- features` and `--- models` blocks are verbatim copies of
`highlow/features.py` and the inference half of `highlow/models.py`. The saved
model is a function of those exact column definitions; if `highlow` changes,
retrain **and** update this module. `tests/test_highlow_model.py` re-forecasts
the notebook's own panel rows from the bundle and pins the result.

The pickle is stamped `highlow.models`, so `_register_unpickle_alias` installs
a stub pointing at the mirrors below (the real package wins if importable).

What the live path has to supply
--------------------------------
This model's daily bars are **rolled up from 1-minute SIP bars**, not taken
from a daily feed: the day's high and low are the minute extremes, the close is
the 15:59 bar's close, volume is regular-hours only, `rv` is realised
volatility from 1-minute log returns, and half days are dropped outright. The
longest window (126-day momentum and volatility) needs 127 prior sessions of
that, and `or_volume_z` needs the opening five minutes' volume of 28 of them.
No daily feed can supply `rv` or the opening volumes, and yfinance serves about
30 days of minute bars, so the history comes from Alpaca SIP, split-adjusted --
the tape the notebook fitted on -- and there is no fallback.

That is ~140 sessions of minute bars, so the per-session rollups are cached on
disk (`HISTORY_DIR`) and only missing sessions are fetched. Completed sessions
never change, except that a split rewrites all of them: every incremental fetch
re-reads the cached session at its seam and rebuilds the cache if it moved.

History is always read strictly *before* the session being forecast, from the
session date the caller names rather than from the wall clock, so a SimLab
replay reads the same honest history a live run on that day would have.

Today's open is the first minute bar's, not the official auction print:
this model's daily frame is rolled up from minute bars, so that is the open it
was fitted on.

Minute volume is on the consolidated scale here too: `or_volume_rel` and
`or_volume_z` read today's opening five minutes against SIP history, so an IEX
opening window biases both. `day_range.volume_scale_warning` applies as is,
except to a bundle fitted on IEX openings (below), which is on IEX's scale.

IEX openings (MU)
-----------------
A bundle whose sidecar says `"opening_feed": "iex"` (MU, saved 2026-09-30) was
fitted with everything about *this morning* read from IEX, because SIP is 15
minutes behind on the notebook's Alpaca plan and IEX is the only tape there is
at 9:35: the opening summary, the `close5` anchor, the `high5`/`low5` clip, and
the 28-session `or_volume_z` history of opening volumes. The daily rollups (and
so every other feature and the targets) stay on SIP. For such a bundle:

* the history cache holds SIP rollups joined to *IEX* opening summaries (the
  cache records which, and is rebuilt if asked for the other), IEX bars trimmed
  to the sessions SIP kept with no bar count of their own -- IEX is thin, and
  the notebook keeps a window of three or four bars, or one missing 09:30;
* a session IEX printed nothing in during the window (MU 2025-03-10) keeps its
  SIP rollup but has no opening row, so it drops out of the panel as it does in
  the notebook's inner join;
* `forecast_session` fetches today's IEX window itself, whatever tape the
  caller's bars are on, so a SIP replay forecasts from IEX exactly as live does.

Today's *open* (`gap_adr`, `open_vs_avg_adr`) is still the caller's first bar,
as for every bundle: the notebook read it from SIP. A replay on a SIP dataset is
therefore the notebook exactly; live at 9:35 the only 09:30 bar is IEX's, a
median 6 bp (p90 22 bp) off SIP's on MU, about 0.01-0.05 ADR on those two features.

Theme peers
-----------
A bundle may read a "theme": its peers' opening five minutes, each in the
peer's own ADR (`lead_or_ret_adr` for the lead peer, falling back to the mean
over all of them on a morning the lead did not print, beside the group's
dispersion, range and beta columns). BE's bundle (2026-09-30, removed
2026-10-25) brought it in; TMO, AMGN and AMD read it now. So the group is
mirrored (`theme_from`, verbatim but for reading cached opening summaries) and
every peer is fed to it. Each peer is read as the notebook's `load_peers`
reads it: SIP rollups cleaned at the peer's own bar count, openings off the
bundle's own opening feed (`peer_feed` -- SIP for every bundle shipped today;
`load_peers`' IEX default was BE's), cached like any other symbol, plus
today's window fetched at 9:35. `theme_gap` reads the peer's open today, which
is the window's first bar here and may be a different tape's in the notebook;
it inherits the same seam `gap_adr` has.

A peer whose session today turns out incomplete would have no row in the
notebook, so its `lead_or_ret_adr` would fall back. At 9:35 nobody knows that
yet, so the mirror counts it. The mirror tests hand the peers the windows the
notebook kept, so they pin the code and not this seam.

A thin name's sidecar may keep sessions from fewer than 385 bars
(`min_bars_per_session`; BE's said 370). The own history is cleaned at that
threshold, and the cache records the threshold it was cleaned at. A notebook
can also set one its sidecar does not record -- AVGO keeps sessions from 320
bars (its pre-split tape lost odd-lot minutes), which matters still because it
is one of AMD's peers: `NOTEBOOK_MIN_BARS` supplies it.

SPY, the pre-market and the evening (NVDA)
------------------------------------------
NVDA's bundle (saved 2026-10-04) reads nine custom columns, through both
LightGBM and N-HiTS: the previous evening's after-hours (all four of
`afterhours`, 16:01-19:59 on SIP -- the 16:00 bar is the closing auction),
`pm_gap_extend` (the open against the last SIP pre-market print to 09:19),
`mkt_or_ret_adr` and `mkt_or_range_adr` (SPY's opening five minutes in SPY's
ADR), `or_high_first` and `rv_ratio_7_63`. Each group is mirrored whole,
verbatim but for reading cached summaries (`market_from`, `premarket_from`,
`afterhours_from`, beside `regime_features` and `opening_shape_features`).
What the live path supplies:

* the own history cache carries each kept session's pre-market and evening
  summaries (`_EXTENDED_COLS`), off the same SIP request -- Alpaca's minute
  bars include the extended hours. Like the notebook's trimmed files, a half
  day has none, so the session after it reads the evening before that (an
  evening older than five days is a feed hole and is left empty). A cache
  written without them is rebuilt when a bundle asks (`extended`);
* SPY's history, cached like any symbol (SIP rollups and openings, 385 bars);
* at 9:35, today's SIP pre-market to the 09:19 bar (`fetch_premarket`, which
  waits out the last seconds of SIP's delay) and SPY's opening window.

SPY's window is SIP's in a replay, as in the notebook, but live at 9:35 SIP
has not released it (it does at 9:50), so it is IEX's (`market_window_feed`).
Over the 15 sessions of 14 Sep - 2 Oct 2026 that moved the forecast a mean
0.001 ADR on the high and 0.003 on the low, at most 0.019. NVDA's own opening is
the caller's bars, as for every SIP bundle (`apple_trader.fetch_opening_window`
prefers a consolidated tape and logs the IEX caveat when it cannot get one):
the same 15 sessions on IEX bars moved the predicted high a mean -0.08 ADR.

The mirror matches the notebook to ~4e-7 $ on all 644 sessions it can forecast
(from March 2024), and the live Alpaca path reproduces 2026-08-27, 09-14,
09-21 and 10-02. A cold fetch of NVDA and SPY took 39 s.

Trade counts and a late first print
-----------------------------------
The "microstructure" group (brought in by QCOM's, ORCL's and META's bundles of
2026-10-13, since removed; AMGN reads its `or_trades_rel` now): the opening
five minutes' VWAP against the 9:35 price (`or_vwap_pos`), the first bar's
share of the window's volume, its trade count and average trade size each
against their own 20 sessions, and how much of the overnight gap was given
back (`gap_fill`). Alpaca's bars carry the trade count and VWAP (`n`, `vw`),
so the history cache keeps them per session (`_MICRO_SUMMARY`, rebuilt on a
cache written before them: `micro`). The caller's bars do not -- neither the
bar buffer nor yfinance has them -- so `forecast_session` fetches the ticker's
own window for them, on SIP once SIP has released it (every replay, as in the
notebook) and on IEX before that (live at 9:35: `market_window_feed`). A
window without them is refused rather than read as zero.

A notebook may also keep a session whose first SIP bar printed a minute or two
late (`max_first_minute`, not in the sidecar: `NOTEBOOK_MAX_FIRST_MINUTE`) --
quiet days of 2023-24 where the opening auction printed in the 09:31 bar,
outside any live history window, but part of the mirror check.

Thin peers (AMGN)
-----------------
AMGN's bundle (saved 2026-10-19, N-BEATS alone) is NVDA's recipe outside
tech, with the two groups above: SPY's opening range, the pre-market, the
previous evening, the opening's trade count and its theme on SIP -- GILD (the
lead), REGN and VRTX. Nothing
new to mirror but the session thresholds. Before the round-lot reform of
November 2025 a quiet minute of a $250-1,200 stock often printed no bar, so
AMGN's notebook keeps its own sessions from 310 bars and each peer's from just
under that peer's thinnest regular session: GILD 370, REGN 130 (a median 304
bars a session, 169 of 2026's 189 under 385), VRTX 240. None is in the sidecar
(`NOTEBOOK_MIN_BARS`); a peer's history is cleaned at its own entry
(`peer_kept`), as `load_peers` reads each peer's own cleaned tape. At 385,
REGN's history would lose most of its sessions and its 14-day ADR with them.

Restaurant peers and a broken session (MCD)
-------------------------------------------
MCD's bundle (saved 2026-11-06, 0.25 N-BEATS + 0.75 N-HiTS) is the same
recipe on NYSE, of which the blend kept the theme on SIP peers YUM (the lead),
QSR and CMG and the opening's VWAP (`or_vwap_pos`). Nothing new to mirror but
the notebook's settings, none in the sidecar: MCD keeps sessions from 360
bars, YUM from 300, QSR 315, CMG 85 (pre-split, a median 150-200 bars a
session), and the peers' first bars may print as late as 09:36, 09:31 and
09:38 (`NOTEBOOK_MIN_BARS`, `NOTEBOOK_MAX_FIRST_MINUTE`). And one session is
dropped outright: on 24 January 2023 NYSE's opening auctions failed and the
exchange later broke the trades, but SIP's minute bars still hold them
(`NOTEBOOK_BROKEN_DATES`; the notebook's `Settings.broken_dates`). Like the
thresholds, the cache records the list and is rebuilt when it changes.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import threading
import time
import types
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# The OpenMP trap. This bundle holds LightGBM and a torch network in one
# process, and both wheels bundle their own OpenMP runtime; this environment has
# no system `libomp`. Loading a LightGBM model in a process that imported torch
# first segfaults with no traceback, so LightGBM is imported first -- and both
# honour OMP_NUM_THREADS, which is capped before either is loaded.
os.environ.setdefault("OMP_NUM_THREADS", "1")

try:  # pragma: no cover - depends on which optional extras are installed
    importlib.import_module("lightgbm")
except ImportError:
    pass

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

# The import order above protects LightGBM and *arms the opposite trap*: with
# both OpenMP runtimes loaded and LightGBM's first, the next torch op that goes
# parallel takes the process down instead -- `MaxPool1d` on a (1, 8, 32)
# tensor is enough, which every N-HiTS block does. That one cannot be fixed by
# import order, because another module may already have imported both, so the
# cap is applied at runtime. Process-global, deliberately: it is a property of
# this environment, not of this model. Any module that runs torch in a
# LightGBM process needs the same.
torch.set_num_threads(1)

from . import market_hours, model_store  # noqa: E402
from .model_store import ModelStore  # noqa: E402
from .newsimpact_model import early_close  # noqa: E402

MODEL_PATH_ENV = "APPLE_HIGHLOW_MODEL"
DEFAULT_TICKER = model_store.DEFAULT_TICKER
# Which symbols have a bundle: `apple_models.HIGHLOW_TICKERS`.

# How much of the open the forecast may look at (`config.OPENING_MINUTES`).
OPENING_MINUTES = 5
# Which tape the opening window is read from (`Settings.opening_feed`); a
# sidecar without the key predates it and read SIP.
OPENING_FEED_SIP = "sip"
OPENING_FEED_IEX = "iex"
# The feed an IEX-opening bundle's theme peers are read on
# (`highlow.data.load_peers`' default; BE's, removed 2026-10-25). The
# SIP-opening notebooks -- every bundle shipped today -- ask for `feed="sip"`:
# `peer_feed`.
PEER_OPENING_FEED = OPENING_FEED_IEX
SESSION_MINUTES = 390
# A full session has 390 bars. Anything under this is a half day or a feed gap
# (`config.MIN_BARS_PER_SESSION`), and the notebook drops those sessions. A
# thin name's sidecar can lower it (`min_bars_per_session`).
MIN_BARS_PER_SESSION = 385
# Thresholds a notebook set (`config._TICKERS[...]["min_bars"]`) but its
# sidecar does not record. AVGO's pre-split tape (to July 2024) lost odd-lot
# minutes -- 184 sessions of 329-384 bars, each running 9:30 to the close --
# so its notebook keeps sessions from 320 bars; AMGN's (until the round-lot
# reform of November 2025) from 310. The sidecar wins when it has one.
# A theme peer is read at its own entry, as `load_peers` reads the peer's tape
# cleaned at the peer's settings: AMGN's GILD, REGN and VRTX each sit under the
# peer's thinnest regular session (REGN printed a median 304 bars a session);
# TMO (260, 571 of 933 sessions under 385 before the round-lot reform) and its
# DHR, A and WAT likewise (WAT a median 230-270 bars a session before 2026).
# AMD's peer AVGO keeps its 320 too: at 385 its 14-day ADR in 2023-24 moves
# AMD's `theme_range` and the forecast with it (up to $0.18, 2024-05-31).
# MCD (360; 56 quiet sessions under 385) and its restaurant peers: YUM (300, 662
# of 933 sessions under 385), QSR (315) and CMG (85: a median 150-200 bars a
# session at $1,350-3,460 before its 50-for-1 split of June 2024).
NOTEBOOK_MIN_BARS: "dict[str, int]" = {
    "AVGO": 320, "AMGN": 310, "GILD": 370, "REGN": 130, "VRTX": 240,
    "TMO": 260, "DHR": 340, "A": 270, "WAT": 100,
    "MCD": 360, "YUM": 300, "QSR": 315, "CMG": 85,
}
# The same for the first bar (`config._TICKERS[...]["max_first_minute"]`): on
# two quiet TMO sessions of 2023 the opening auction printed in the 09:31 bar
# and SIP has no 09:30 bar, so its notebook keeps a session whose first bar is
# a minute late (ORCL's, removed 2026-10-25, kept two). Its
# NYSE peers' auctions print later still -- DHR's up to 09:36, A's 09:35, WAT's
# 09:37 -- and those sessions are kept too: with no bar in the opening window
# the peer has no opening summary that day and the theme group reads the
# others (`theme_from`). MCD's NYSE peers likewise: YUM's up to 09:36, QSR's
# 09:31, pre-split CMG's 09:38. Everywhere else the first bar must be 09:30's.
NOTEBOOK_MAX_FIRST_MINUTE: "dict[str, int]" = {
    "TMO": 1, "DHR": 6, "A": 5, "WAT": 7, "YUM": 6, "QSR": 1, "CMG": 8,
}
# Sessions whose tape still holds prints the exchange later broke, dropped like
# a half day (`config._TICKERS[...]["broken_dates"]`, not in the sidecar). 24
# January 2023, NYSE's failed opening auctions: MCD's 09:30 bar printed
# $236.77-268.80 and the stock halted to 09:40; the official low is $261.22.
# Kept, that bar would sit in the ADR and the 126-day high and low of the
# first months' rows.
NOTEBOOK_BROKEN_DATES: "dict[str, tuple[str, ...]]" = {"MCD": ("2023-01-24",)}

# Prior sessions the feature row needs: 126-day momentum and volatility read
# `mid.shift(126)` of a series that is itself shifted a day.
MIN_PRIOR_SESSIONS = 127
# Asked for, in calendar days: comfortably more than MIN_PRIOR_SESSIONS once
# weekends, holidays and dropped half days are taken out.
HISTORY_CALENDAR_DAYS = 220

# Per-session rollups of the SIP history, one JSON file per symbol. Under the
# repo's `data/`, beside SimLab's store.
HISTORY_DIR = Path(__file__).resolve().parent.parent / "data" / "highlow"


# --- features (mirrors highlow.features) ------------------------------------

SHORT_WINDOWS = (7, 14, 28)
LONG_WINDOWS = (63, 126)
TARGETS = ["up", "down"]
EPS = 1e-12


def _pos_in_range(value, low, high):
    """Where `value` sits inside [low, high]; 0.5 for an empty range."""
    span = high - low
    return ((value - low) / span.where(span > EPS)).fillna(0.5)


def daily_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Everything known about the past by the open of day t."""
    o, h, l, c, v, rv = (daily[k] for k in ["open", "high", "low", "close", "volume", "rv"])
    mid = (o + c) / 2  # the day's average price, from open and close
    ret = np.log(mid / mid.shift(1))
    rng = np.log(h / l)
    logv = np.log(v)

    f = pd.DataFrame(index=daily.index)
    f["prev_avg"] = mid.shift(1)

    # --- yesterday -------------------------------------------------------
    f["prev_range"] = rng.shift(1)
    f["prev_rv"] = rv.shift(1)
    f["prev_body"] = np.log(c / o).shift(1)
    f["prev_ret"] = ret.shift(1)
    f["prev_close_pos"] = _pos_in_range(c, l, h).shift(1)
    f["prev_up"] = np.log(h / o).shift(1)
    f["prev_down"] = np.log(o / l).shift(1)
    f["prev_volume_z"] = ((logv - logv.rolling(28).mean()) / logv.rolling(28).std()).shift(1)

    # --- 7 / 14 / 28-day windows -----------------------------------------
    for w in SHORT_WINDOWS:
        f[f"avg{w}_dist"] = np.log(mid / mid.rolling(w).mean()).shift(1)  # price vs its average
        f[f"vol{w}"] = ret.rolling(w).std().shift(1)                      # close-to-close volatility
        f[f"adr{w}"] = rng.rolling(w).mean().shift(1)                     # average daily range
        f[f"rv{w}"] = rv.rolling(w).mean().shift(1)                       # intraday volatility
        f[f"up{w}"] = np.log(h / o).rolling(w).mean().shift(1)
        f[f"down{w}"] = np.log(o / l).rolling(w).mean().shift(1)

    # --- long-term momentum ----------------------------------------------
    f["mom28"] = np.log(mid / mid.shift(28)).shift(1)
    for w in LONG_WINDOWS:
        f[f"mom{w}"] = np.log(mid / mid.shift(w)).shift(1)
        f[f"vol{w}"] = ret.rolling(w).std().shift(1)
    f["dist_high126"] = np.log(mid / h.rolling(126, min_periods=60).max()).shift(1)
    f["dist_low126"] = np.log(mid / l.rolling(126, min_periods=60).min()).shift(1)

    # --- today at 9:30 ---------------------------------------------------
    f["gap"] = np.log(o / c.shift(1))
    f["open_vs_avg"] = np.log(o / f["prev_avg"])
    f["dow"] = daily.index.dayofweek

    # TTC3's baseline: the 14-day average of each extreme against the previous mid
    f["high_off14"] = np.log(h / mid.shift(1)).rolling(14).mean().shift(1)
    f["low_off14"] = np.log(l / mid.shift(1)).rolling(14).mean().shift(1)

    # dollar ADR for the trading rule and the volume yardstick; not model inputs
    f["adr14_usd"] = (h - l).rolling(14).mean().shift(1)
    f["advol14"] = v.rolling(14).mean().shift(1)
    return f


def opening_features(minute: pd.DataFrame, n_minutes: int = OPENING_MINUTES) -> pd.DataFrame:
    """The first `n_minutes` bars of each session, summarised."""
    first = minute[minute["minute"] < n_minutes]
    g = first.groupby("date")
    bar_ret = np.log(first["close"] / first["open"])

    f = pd.DataFrame({
        "open5": g["open"].first(), "high5": g["high"].max(), "low5": g["low"].min(),
        "close5": g["close"].last(), "volume5": g["volume"].sum(),
    })
    f["or_up"] = np.log(f["high5"] / f["open5"])
    f["or_down"] = np.log(f["open5"] / f["low5"])
    f["or_ret"] = np.log(f["close5"] / f["open5"])
    f["or_range"] = np.log(f["high5"] / f["low5"])
    f["or_close_pos"] = _pos_in_range(f["close5"], f["low5"], f["high5"])
    # a one-bar window has no bar-to-bar variation rather than an unknown amount
    f["or_bar_std"] = bar_ret.groupby(first["date"]).std().fillna(0.0)
    f["or_up_bars"] = (bar_ret > 0).groupby(first["date"]).mean()
    return f


_SCALE_BY_ADR = [
    "or_up", "or_down", "or_ret", "or_range", "or_bar_std", "gap", "open_vs_avg",
    "prev_range", "prev_rv", "prev_up", "prev_down", "prev_body", "prev_ret",
    "adr7", "adr28", "rv7", "rv14", "rv28", "vol7", "vol14", "vol28",
    "up7", "down7", "up14", "down14", "up28", "down28",
]


def panel_from(daily: pd.DataFrame, opening: pd.DataFrame, n_minutes: int = OPENING_MINUTES,
               peers: "tuple[dict, dict] | None" = None,
               market: "tuple[pd.DataFrame, pd.DataFrame] | None" = None,
               premarket: "pd.DataFrame | None" = None,
               afterhours: "pd.DataFrame | None" = None,
               shape_minute: "pd.DataFrame | None" = None,
               regime: bool = False,
               micro: "pd.DataFrame | None" = None) -> pd.DataFrame:
    """`highlow.features.build_panel` from its two inputs' summaries.

    The notebook's `build_panel(minute, daily)` is `daily_features(daily)`
    joined to `opening_features(minute)` and then this body, verbatim, except
    that the target columns are not computed and nothing is dropped: at 9:35
    today's row has no targets, and the caller checks the feature row itself.
    Split at the join because the live path caches per-session opening
    summaries rather than re-reading months of minute bars.

    Each custom group is joined as `build_panel` joins it, in its order, when
    its input is given:

    * `market` -- `(market opening summaries, market daily bars)`;
    * `peers` -- `({ticker: opening summaries}, {ticker: daily bars})`, "theme";
    * `premarket` -- per-session pre-market summaries (`premarket_summary`);
    * `afterhours` -- per-evening after-hours summaries (`evening_summary`);
    * `shape_minute` -- the opening-feed minute bars, "opening_shape";
    * `regime` -- reads the daily bars alone;
    * `micro` -- per-session opening trade summaries (`microstructure_summary`),
      "microstructure".

    Calendar is not mirrored.
    """
    f = daily_features(daily).join(opening, how="inner")

    for col in _SCALE_BY_ADR:
        f[f"{col}_adr"] = f[col] / f["adr14"]
    f["or_range_vs_rv"] = f["or_range"] / f["rv14"]
    lv5 = np.log(f["volume5"])
    # how busy the open was against a typical 5 minutes of the last 14 days
    f["or_volume_rel"] = lv5 - np.log(f["advol14"] * n_minutes / SESSION_MINUTES)
    f["or_volume_z"] = (lv5 - lv5.rolling(28).mean().shift(1)) / lv5.rolling(28).std().shift(1)
    f["adr_trend"] = np.log(f["adr7"] / f["adr28"])  # range expanding or drying up
    f["vol_trend"] = np.log(f["vol7"] / f["vol28"])

    # Not in the notebook: one column at a time leaves pandas a frame of
    # ~100 blocks, and every custom group's assignment then warns about it.
    # The copy consolidates them and changes no value.
    f = f.copy()
    if market is not None:
        f = f.join(market_from(market[0], market[1], daily))
        f["rel_vol"] = np.log(f["adr14"] / f["mkt_adr14"])
        # the part of the gap and the opening move the market does not explain
        f["idio_or_ret_adr"] = (f["or_ret"] - f["beta63"] * f["mkt_or_ret"]) / f["adr14"]
        f["idio_gap_adr"] = (f["gap"] - f["beta63"] * f["mkt_gap"]) / f["adr14"]
    if peers is not None:
        f = f.join(theme_from(peers[0], peers[1], daily))
        f["own_vs_theme"] = f["or_ret"] / f["adr14"] - f["theme_or_ret"]
    if premarket is not None:
        f = f.join(premarket_from(premarket, daily))
        f["pm_range_adr"] = (np.log(f["pm_high"] / f["pm_low"]) / f["adr14"]).fillna(0.0)
        f["pm_ret_adr"] = (np.log(f["pm_last"] / f["pm_prev_close"]) / f["adr14"]).fillna(0.0)
        # where the 9:30 open sits inside the pre-market range, and how far past it the open went
        f["pm_open_pos"] = _pos_in_range(f["open5"], f["pm_low"], f["pm_high"])
        f["pm_gap_extend"] = (np.log(f["open5"] / f["pm_last"]) / f["adr14"]).fillna(0.0)
        f["pm_volume_rel"] = f["pm_volume_rel"].fillna(f["pm_volume_rel"].min())
    if afterhours is not None:
        f = f.join(afterhours_from(afterhours, daily))
        f["ah_range_adr"] = (np.log(f["ah_high"] / f["ah_low"]) / f["adr14"]).fillna(0.0)
        f["ah_ret_adr"] = (np.log(f["ah_last"] / f["ah_prev_close"]) / f["adr14"]).fillna(0.0)
        # the part of this morning's gap that came after the evening: the night and the pre-market
        f["ah_rest_of_gap_adr"] = (np.log(f["open5"] / f["ah_last"]) / f["adr14"]).fillna(f["gap_adr"])
        f["ah_volume_rel"] = f["ah_volume_rel"].fillna(f["ah_volume_rel"].min())
    if shape_minute is not None:
        f = f.join(opening_shape_features(shape_minute, n_minutes))
        f["or_last_ret_adr"] = f["or_last_ret"] / f["adr14"]
    if regime:
        f = f.join(regime_features(daily))
    if micro is not None:
        f = f.join(microstructure_from(micro, daily))
        f["or_vwap_pos"] = np.log(f["close5"] / f["vwap5"]) / f["adr14"]
        # share of the overnight gap given back by 9:35; only for gaps worth the name
        filled = (f["open5"] - f["close5"]) / (f["open5"] - f["prev_close"])
        f["gap_fill"] = filled.where(f["gap"].abs() > 0.1 * f["adr14"], 0.0).clip(-2, 2)
    return f


FEATURE_COLS: "list[str]" = [
    # the first five minutes
    "or_up_adr", "or_down_adr", "or_ret_adr", "or_range_adr", "or_bar_std_adr",
    "or_close_pos", "or_up_bars", "or_range_vs_rv", "or_volume_rel", "or_volume_z",
    # the open against yesterday
    "gap_adr", "open_vs_avg_adr",
    # yesterday
    "prev_range_adr", "prev_rv_adr", "prev_up_adr", "prev_down_adr", "prev_body_adr",
    "prev_ret_adr", "prev_close_pos", "prev_volume_z",
    # 7/14/28-day averages and volatility
    "avg7_dist", "avg14_dist", "avg28_dist",
    "adr7_adr", "adr28_adr", "rv7_adr", "rv14_adr", "rv28_adr",
    "vol7_adr", "vol14_adr", "vol28_adr",
    "up7_adr", "down7_adr", "up14_adr", "down14_adr", "up28_adr", "down28_adr",
    "adr_trend", "vol_trend",
    # the volatility level itself, and long-term momentum
    "adr14", "vol63", "vol126", "mom28", "mom63", "mom126", "dist_high126", "dist_low126",
    "dow",
]


# --- the "theme" group (mirrors highlow.features.theme_features) -------------

THEME_COLS: "list[str]" = [
    "theme_or_ret", "theme_gap", "theme_range", "theme_dispersion", "lead_or_ret_adr",
    "beta_theme63", "own_vs_theme",
]


def theme_from(peer_openings: "dict[str, pd.DataFrame]", peer_dailies: "dict[str, pd.DataFrame]",
               own_daily: pd.DataFrame) -> pd.DataFrame:
    """`highlow.features.theme_features`, verbatim, except that each peer's
    opening arrives already summarised (`opening_features`' columns, one row per
    session, NaN where the feed printed nothing) rather than as minute bars --
    the same split as `panel_from`. Peers in the notebook's order: the first is
    the lead."""
    f = pd.DataFrame(index=own_daily.index)
    rets, gaps, ranges = [], [], []
    peer_returns = []
    for i, (name, po) in enumerate(peer_openings.items()):
        pd_daily = peer_dailies[name]
        pf = daily_features(pd_daily)
        ret = (po["or_ret"] / pf["adr14"]).reindex(f.index)
        rets.append(ret)
        gaps.append((pf["gap"] / pf["adr14"]).reindex(f.index))
        ranges.append((po["or_range"] / pf["adr14"]).reindex(f.index))
        peer_returns.append(np.log(pd_daily["close"]).diff())
        if i == 0:  # the closest peer keeps its own column
            f["lead_or_ret_adr"] = ret

    f["theme_or_ret"] = pd.concat(rets, axis=1).mean(axis=1)
    f["theme_gap"] = pd.concat(gaps, axis=1).mean(axis=1)
    f["theme_range"] = pd.concat(ranges, axis=1).mean(axis=1)
    # all peers moving the same way is a theme day; disagreement is stock-specific news
    f["theme_dispersion"] = pd.concat(rets, axis=1).std(axis=1).fillna(0.0)
    # a peer that did not print this morning falls back to the rest of the group
    f["lead_or_ret_adr"] = f["lead_or_ret_adr"].fillna(f["theme_or_ret"])

    # sort=True is what the notebook's pandas does unasked (and 3.x warns about)
    theme_ret = pd.concat(peer_returns, axis=1, sort=True).mean(axis=1)
    both = own_daily.index.intersection(theme_ret.dropna().index)
    r_own = np.log(own_daily.loc[both, "close"]).diff()
    r_theme = theme_ret.loc[both]
    f["beta_theme63"] = (r_own.rolling(63).cov(r_theme) / r_theme.rolling(63).var()).shift(1).reindex(f.index)
    return f


# --- the other custom groups NVDA reads (mirror highlow.features) -------------

MARKET_COLS: "list[str]" = [
    "mkt_or_ret_adr", "mkt_or_range_adr", "mkt_gap_adr", "mkt_adr_trend",
    "rel_vol", "beta63", "corr63", "idio_or_ret_adr", "idio_gap_adr",
]
REGIME_COLS: "list[str]" = ["adr_pct126", "range_cv28", "big_days20", "rv_ratio_7_63", "mom5_adr"]
PREMARKET_COLS: "list[str]" = ["pm_range_adr", "pm_ret_adr", "pm_volume_rel", "pm_open_pos", "pm_gap_extend"]
AFTERHOURS_COLS: "list[str]" = ["ah_range_adr", "ah_ret_adr", "ah_volume_rel", "ah_rest_of_gap_adr"]
OPENING_SHAPE_COLS: "list[str]" = ["or_drive", "or_high_first", "or_last_ret_adr", "or_bars_frac"]
MICROSTRUCTURE_COLS: "list[str]" = ["or_vwap_pos", "or_first_bar_share", "or_trades_rel", "or_size_rel", "gap_fill"]

# Every custom group this module can build (`highlow.features.EXTRA_COLS`'
# names). Calendar is not here (read only by weight-0 linear medians so far):
# `_build_bundle` refuses a bundle whose weighted candidates read it.
GROUP_COLS: "dict[str, list[str]]" = {
    "market": MARKET_COLS,
    "theme": THEME_COLS,
    "premarket": PREMARKET_COLS,
    "afterhours": AFTERHOURS_COLS,
    "opening_shape": OPENING_SHAPE_COLS,
    "regime": REGIME_COLS,
    "microstructure": MICROSTRUCTURE_COLS,
}

# The extended-hours windows the notebook downloads (`config.PREMARKET_WINDOW`,
# `config.POSTMARKET_WINDOW`), both ends inclusive. The pre-market stops at the
# 09:19 bar because SIP runs 15 minutes behind on the notebook's plan: at 9:35
# that is as far as the consolidated tape has got.
PREMARKET_WINDOW = ("04:00", "09:19")
POSTMARKET_WINDOW = ("16:00", "19:59")


def market_from(m_opening: pd.DataFrame, m_daily: pd.DataFrame, own_daily: pd.DataFrame) -> pd.DataFrame:
    """`highlow.features.market_features`, verbatim, except that the market's
    opening arrives summarised (`opening_features`' columns, one row per
    session) rather than as minute bars -- the same split as `theme_from`."""
    md = daily_features(m_daily)
    mo = m_opening
    f = pd.DataFrame(index=own_daily.index)
    f["mkt_or_ret_adr"] = (mo["or_ret"] / md["adr14"]).reindex(f.index)
    f["mkt_or_range_adr"] = (mo["or_range"] / md["adr14"]).reindex(f.index)
    f["mkt_gap_adr"] = (md["gap"] / md["adr14"]).reindex(f.index)
    f["mkt_adr_trend"] = np.log(md["adr7"] / md["adr28"]).reindex(f.index)
    f["mkt_adr14"] = md["adr14"].reindex(f.index)
    f["mkt_or_ret"] = mo["or_ret"].reindex(f.index)
    f["mkt_gap"] = md["gap"].reindex(f.index)

    # on the sessions both have, so one missing market day can't blank 63 rows
    both = own_daily.index.intersection(m_daily.index)
    r_own = np.log(own_daily.loc[both, "close"]).diff()
    r_mkt = np.log(m_daily.loc[both, "close"]).diff()
    f["beta63"] = (r_own.rolling(63).cov(r_mkt) / r_mkt.rolling(63).var()).shift(1).reindex(f.index)
    f["corr63"] = r_own.rolling(63).corr(r_mkt).shift(1).reindex(f.index)
    return f


def regime_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Where today's volatility sits in its own history, and how erratic it has been."""
    o, h, l, c, rv = (daily[k] for k in ["open", "high", "low", "close", "rv"])
    rng = np.log(h / l)
    mid = (o + c) / 2
    adr14 = rng.rolling(14).mean().shift(1)

    f = pd.DataFrame(index=daily.index)
    # 0 = calmest two weeks of the last six months, 1 = wildest
    f["adr_pct126"] = adr14.rolling(126, min_periods=60).rank(pct=True)
    f["range_cv28"] = (rng.rolling(28).std() / rng.rolling(28).mean()).shift(1)
    # share of the last 20 sessions whose range was more than twice the norm
    big = (rng > 2 * rng.rolling(28).mean().shift(1)).astype(float)
    f["big_days20"] = big.rolling(20).mean().shift(1)
    f["rv_ratio_7_63"] = np.log(rv.rolling(7).mean() / rv.rolling(63).mean()).shift(1)
    f["mom5_adr"] = np.log(mid / mid.shift(5)).shift(1) / adr14
    return f


_PREMARKET_SUMMARY = ["pm_high", "pm_low", "pm_last", "pm_volume", "pm_bars"]
_EVENING_SUMMARY = ["ah_high", "ah_low", "ah_last", "ah_volume"]


def premarket_summary(pre_minute: pd.DataFrame) -> pd.DataFrame:
    """The per-session half of `highlow.features.premarket_features`, verbatim:
    one row per date that printed in the pre-market window."""
    g = pre_minute.groupby("date")
    return pd.DataFrame({
        "pm_high": g["high"].max(), "pm_low": g["low"].min(), "pm_last": g["close"].last(),
        "pm_volume": g["volume"].sum(), "pm_bars": g["close"].size(),
    })


def premarket_from(summary: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """The rest of `premarket_features`, verbatim, from cached summaries (a
    session that printed nothing before the open is NaN, as after the
    notebook's reindex)."""
    f = summary[_PREMARKET_SUMMARY].reindex(daily.index)
    logv = np.log(f["pm_volume"].replace(0, np.nan))
    f["pm_volume_rel"] = logv - logv.rolling(20, min_periods=5).mean().shift(1)
    f["pm_prev_close"] = daily["close"].shift(1)
    f["pm_present"] = f["pm_bars"].notna().astype(float)
    return f


def evening_summary(post_minute: pd.DataFrame) -> pd.DataFrame:
    """The per-evening half of `highlow.features.afterhours_features`, verbatim.

    The 16:00 bar is left out: it carries the closing auction -- for NVDA a
    median 72% of the 16:00-19:59 volume -- which is the session's business,
    not the evening's.
    """
    t = post_minute.index
    post_minute = post_minute[(t.hour > 16) | (t.minute > 0)]
    g = post_minute.groupby("date")
    return pd.DataFrame({
        "ah_high": g["high"].max(), "ah_low": g["low"].min(), "ah_last": g["close"].last(),
        "ah_volume": g["volume"].sum(),
    }).sort_index()


def afterhours_from(evenings: pd.DataFrame, daily: pd.DataFrame, max_age_days: int = 5) -> pd.DataFrame:
    """The rest of `afterhours_features`, verbatim: session t reads the last
    evening strictly before it, and an evening older than `max_age_days` is a
    hole in the feed, left empty.

    `evenings` are cached per-session summaries, so a session whose evening
    printed nothing after 16:00 is a NaN row here; it is dropped first, as the
    notebook's groupby never makes one.
    """
    ev = evenings.loc[evenings["ah_last"].notna(), _EVENING_SUMMARY].sort_index()
    if ev.empty:  # nothing to read: every session's evening is unknown
        return pd.DataFrame(np.nan, index=daily.index,
                            columns=["ah_high", "ah_low", "ah_last", "ah_volume_rel", "ah_prev_close"])
    logv = np.log(ev["ah_volume"].replace(0, np.nan))
    # each evening against the 20 before it; the row for session t then reads evening t-1
    ev["ah_volume_rel"] = logv - logv.rolling(20, min_periods=5).mean().shift(1)

    pos = ev.index.searchsorted(daily.index, side="left") - 1
    f = ev.iloc[np.clip(pos, 0, None)].set_axis(daily.index)
    age = np.asarray((daily.index - ev.index[np.clip(pos, 0, None)]).days)
    f.loc[(pos < 0) | (age > max_age_days)] = np.nan
    f["ah_prev_close"] = daily["close"].shift(1)
    return f.drop(columns="ah_volume")


_MICRO_SUMMARY = ["ms_volume", "ms_trades", "ms_vwap", "ms_opener"]


def microstructure_summary(opening_minute: pd.DataFrame, n_minutes: int = OPENING_MINUTES) -> pd.DataFrame:
    """The per-session half of `highlow.features.microstructure_features`,
    verbatim but for NaN rather than zero where the bars carry no trade counts
    or VWAP (yfinance's, a test's): the opening's volume, trade count, VWAP and
    first printed bar's volume, one row per session."""
    first = opening_minute[opening_minute["minute"] < n_minutes]
    first = first.assign(**{c: np.nan for c in TRADE_COLS if c not in first})
    g = first.groupby("date")
    vol5 = g["volume"].sum()
    return pd.DataFrame({
        "ms_volume": vol5,
        "ms_trades": g["trades"].sum(min_count=1),
        "ms_vwap": (first["vwap"] * first["volume"]).groupby(first["date"]).sum(min_count=1) / vol5,
        # "first printed" rather than "9:30", because a thin feed can miss the 9:30 minute
        "ms_opener": first.sort_values("minute").groupby("date").first()["volume"],
    })


def microstructure_from(summary: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """The rest of `microstructure_features`, verbatim, from cached summaries
    (`microstructure_summary`'s rows, one per session the opening feed printed in)."""
    vol5, trades5 = summary["ms_volume"], summary["ms_trades"]
    f = pd.DataFrame(index=vol5.index)
    f["vwap5"] = summary["ms_vwap"]
    # the first bar carries the opening auction; a big share means a heavy cross
    f["or_first_bar_share"] = summary["ms_opener"] / vol5
    log_trades = np.log(trades5)
    f["or_trades_rel"] = log_trades - log_trades.rolling(20).mean().shift(1)
    # average trade size against its own recent norm - block flow versus retail
    size = np.log(vol5 / trades5)
    f["or_size_rel"] = size - size.rolling(20).mean().shift(1)
    f["prev_close"] = daily["close"].shift(1).reindex(f.index)
    return f


def opening_shape_features(opening_minute: pd.DataFrame, n_minutes: int = OPENING_MINUTES) -> pd.DataFrame:
    """Did the first five minutes trend or chop? For a momentum name the shape matters."""
    first = opening_minute[opening_minute["minute"] < n_minutes]
    g = first.groupby("date")
    net = g["close"].last() - g["open"].first()
    path = (first["close"] - first["open"]).abs().groupby(first["date"]).sum()

    f = pd.DataFrame(index=net.index)
    # +1 a straight run up, -1 a straight run down, 0 pure chop. A window that never
    # moved (one bar, or every bar flat) has no direction rather than an unknown one.
    f["or_drive"] = (net / path.where(path > EPS)).fillna(0.0)
    high_at = first.loc[first.groupby("date")["high"].idxmax(), ["date", "minute"]].set_index("date")["minute"]
    low_at = first.loc[first.groupby("date")["low"].idxmin(), ["date", "minute"]].set_index("date")["minute"]
    f["or_high_first"] = (high_at < low_at).astype(float)
    f["or_last_ret"] = (g["close"].last() / g["open"].last() - 1)
    # how much of the window the feed actually printed: 1.0 when all five minutes traded
    f["or_bars_frac"] = g["close"].size() / n_minutes
    return f


def to_prices(pred: np.ndarray, frame: pd.DataFrame) -> pd.DataFrame:
    """Turn (up, down) predictions back into dollar highs and lows, clipped to
    contain the opening range."""
    pred = np.asarray(pred)
    scale = frame["adr14"].to_numpy()
    close5 = frame["close5"].to_numpy()
    high = np.maximum(close5 * np.exp(pred[:, 0] * scale), frame["high5"].to_numpy())
    low = np.minimum(close5 * np.exp(-pred[:, 1] * scale), frame["low5"].to_numpy())
    return pd.DataFrame({"pred_high": high, "pred_low": low}, index=frame.index)


# --- minute bars -> daily rollup (mirrors highlow.data) -----------------------

OHLCV = ["open", "high", "low", "close", "volume"]


def add_session_columns(minute: pd.DataFrame) -> pd.DataFrame:
    out = minute.copy()
    ts = out.index
    out["date"] = ts.normalize().tz_localize(None)
    out["minute"] = (ts.hour * 60 + ts.minute - (9 * 60 + 30)).astype("int16")
    return out


def sane_bars(minute: pd.DataFrame) -> pd.Series:
    """Bars with positive prices and an OHLC that makes sense."""
    px = minute[["open", "high", "low", "close"]]
    return (
        (px > 0).all(axis=1)
        & (minute["high"] >= minute["low"])
        & (minute["high"] >= px[["open", "close"]].max(axis=1) - 1e-9)
        & (minute["low"] <= px[["open", "close"]].min(axis=1) + 1e-9)
    )


def session_report(minute: pd.DataFrame, min_bars: int = MIN_BARS_PER_SESSION,
                   max_first_minute: int = 0, broken_dates=()) -> pd.DataFrame:
    """One row per session: bar count, first and last minute, and whether it is kept."""
    rep = minute.groupby("date").agg(
        n_bars=("close", "size"), first_minute=("minute", "min"),
        last_minute=("minute", "max"), volume=("volume", "sum"),
    )
    # The notebook lists NYSE's 13:00 closes (`config.EARLY_CLOSE_DATES`) because
    # a bar count alone misses some: SIP can print after a 13:00 close, and
    # INTC's 28 Nov 2025 passed the count. The list stops at 2025, so the rule
    # that generates it -- identical on every date it covers -- stands in here.
    rep["half_day"] = early_close(pd.DatetimeIndex(rep.index))
    rep["short"] = rep["n_bars"] < min_bars
    rep["no_open_bar"] = rep["first_minute"] > max_first_minute
    rep["early_end"] = rep["last_minute"] < SESSION_MINUTES - 5
    rep["broken"] = rep.index.isin(pd.to_datetime(list(broken_dates)))
    rep["kept"] = ~(rep["half_day"] | rep["short"] | rep["no_open_bar"] | rep["early_end"] | rep["broken"])
    return rep


# The bar columns beyond OHLCV the notebook keeps through cleaning (Alpaca's
# `n` and `vw`); the microstructure group reads them.
TRADE_COLS = ["trades", "vwap"]


def clean_minute(raw: pd.DataFrame, min_bars: int = MIN_BARS_PER_SESSION,
                 max_first_minute: int = 0, broken_dates=()) -> "tuple[pd.DataFrame, pd.DataFrame]":
    """Drop broken bars and incomplete sessions (half days, feed gaps, broken dates)."""
    minute = raw[sane_bars(raw)]
    extra = [c for c in TRADE_COLS if c in minute]
    minute = add_session_columns(minute[OHLCV + extra])
    minute["volume"] = minute["volume"].astype("int64")
    rep = session_report(minute, min_bars, max_first_minute, broken_dates)
    kept = rep.index[rep["kept"]]
    return minute[minute["date"].isin(kept)], rep


def daily_bars(minute: pd.DataFrame) -> pd.DataFrame:
    """Roll clean minute bars up to one row per session, with realised volatility."""
    g = minute.groupby("date")
    daily = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(),
    })
    r = np.log(minute["close"]).groupby(minute["date"]).diff()
    daily["rv"] = np.sqrt((r**2).groupby(minute["date"]).sum())
    daily.index.name = "date"
    return daily


def minute_frame_from_bars(bars: "list[dict]") -> pd.DataFrame:
    """Alpaca `{"t","o","h","l","c","v"}` bars -> the notebook's raw minute frame:
    regular hours (09:30-15:59 ET), exchange-local index, lower-case OHLCV."""
    return all_hours_frame_from_bars(bars).between_time(model_store.RTH_START, model_store.RTH_END)


def all_hours_frame_from_bars(bars: "list[dict]") -> pd.DataFrame:
    """`minute_frame_from_bars` without the cut to regular hours: Alpaca's
    minute bars carry the pre-market and the evening too. `trades` and `vwap`
    are Alpaca's `n` and `vw`, NaN on a bar without them (yfinance's, a test's)."""
    if not bars:
        return pd.DataFrame(columns=OHLCV + TRADE_COLS,
                            index=pd.DatetimeIndex([], tz=market_hours.MARKET_TZ))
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
            "trades": [float(b["n"]) if b.get("n") is not None else np.nan for b in bars],
            "vwap": [float(b["vw"]) if b.get("vw") is not None else np.nan for b in bars],
        },
        index=idx,
    )
    return df[~df.index.duplicated(keep="first")].sort_index()


# The per-session summary the live path caches: `daily_bars`' row plus
# `opening_features`' row, which is everything `panel_from` reads about a past
# session -- and, from the same fetch, that session's pre-market and evening
# summaries (`_EXTENDED_COLS`, NaN where the window printed nothing).
_ROLLUP_COLS = ["open", "high", "low", "close", "volume", "rv"]
_OPENING_COLS = [
    "open5", "high5", "low5", "close5", "volume5",
    "or_up", "or_down", "or_ret", "or_range", "or_close_pos", "or_bar_std", "or_up_bars",
]
_EXTENDED_COLS = _PREMARKET_SUMMARY + _EVENING_SUMMARY


def opening_minute_frame(raw: pd.DataFrame, keep_dates) -> pd.DataFrame:
    """Another tape's minute bars -- a thin feed's opening, the pre-market, the
    evening -- as the notebook reads them: sane bars on the sessions the SIP
    tape kept, and no bar count of their own (notebook 1's `trim`)."""
    frame = add_session_columns(raw[sane_bars(raw)][OHLCV + [c for c in TRADE_COLS if c in raw]])
    return frame[frame["date"].isin(keep_dates)]


def extended_summaries(all_hours: pd.DataFrame, keep_dates) -> pd.DataFrame:
    """Each kept session's pre-market (04:00-09:19) and evening (16:01-19:59)
    summaries from an all-hours tape, as the notebook's trimmed `minute_pre` /
    `minute_post` files summarise: half days and dropped sessions have none,
    a session with no bars in a window is NaN there."""
    out = pd.DataFrame(index=pd.DatetimeIndex(keep_dates, name="date"), columns=_EXTENDED_COLS, dtype=float)
    if all_hours.empty:
        return out
    pre = opening_minute_frame(all_hours.between_time(*PREMARKET_WINDOW), keep_dates)
    post = opening_minute_frame(all_hours.between_time(*POSTMARKET_WINDOW), keep_dates)
    found = premarket_summary(pre).join(evening_summary(post), how="outer")
    return found.reindex(index=out.index, columns=_EXTENDED_COLS).astype(float)


def session_rollups(
    raw: pd.DataFrame, opening_raw: "pd.DataFrame | None" = None,
    min_bars: int = MIN_BARS_PER_SESSION, all_hours: "pd.DataFrame | None" = None,
    max_first_minute: int = 0, broken_dates=(),
) -> "tuple[pd.DataFrame, list[pd.Timestamp]]":
    """Raw regular-hours minute bars -> `(rollups, dropped_dates)`.

    `rollups` has one row per kept session with `_ROLLUP_COLS`, the opening
    summary and the opening's trade summary (`_MICRO_SUMMARY`, NaN where the
    bars carry no trade counts); `dropped_dates` are the sessions `clean_minute`
    refused (half days, feed gaps, an opening print after `max_first_minute`,
    `broken_dates`), remembered so the cache knows it has already looked at them.
    Every step groups by date, so rolling up in chunks gives the same rows as
    rolling up the whole history at once.

    `opening_raw` is another feed's bars for the same stretch (an IEX-opening
    bundle's): the opening summaries are then read from it, and a kept session it
    printed nothing in has NaN there rather than no row. The same holds on SIP:
    a session kept with its first bar after the window (TMO's peers' late NYSE
    auctions: DHR to 09:36, WAT to 09:37) has NaN opening columns, not no row --
    the notebook reads a peer's daily candles (`daily.parquet`) apart from its
    openings, so the session still sets the peer's next gap, its ADR and its
    beta. The panel drops it as the notebook's inner join does (`forecast_from`
    reads openings where `open5` is set).

    `all_hours` is the same SIP stretch with its extended hours: given, each
    row also carries `extended_summaries`.
    """
    cols = (_ROLLUP_COLS + _OPENING_COLS + _MICRO_SUMMARY
            + (_EXTENDED_COLS if all_hours is not None else []))
    if raw.empty:
        return pd.DataFrame(columns=cols), []
    minute, rep = clean_minute(raw, min_bars, max_first_minute, broken_dates)
    dropped = list(rep.index[~rep["kept"]])
    if minute.empty:
        return pd.DataFrame(columns=cols), dropped
    daily = daily_bars(minute)
    if opening_raw is None:
        opening = opening_features(minute)[_OPENING_COLS].join(microstructure_summary(minute))
        rollups = daily.join(opening, how="left")
    else:
        thin = opening_minute_frame(opening_raw, daily.index)
        opening = (
            opening_features(thin)[_OPENING_COLS].join(microstructure_summary(thin))
            if len(thin) else pd.DataFrame(columns=_OPENING_COLS + _MICRO_SUMMARY, dtype=float)
        )
        rollups = daily.join(opening, how="left")
    if all_hours is not None:
        rollups = rollups.join(extended_summaries(all_hours, daily.index))
    return rollups[cols], dropped


# --- models (mirrors the inference half of highlow.models) --------------------

SEED = 7
LOOKBACK = 32

SEQ_CHANNELS = [
    "ch_ret", "ch_range", "ch_rv", "ch_gap", "ch_body",
    "ch_up", "ch_down", "ch_close_pos", "ch_volume_z",
]
# Channels in log-price units. Divided by the forecast day's adr14.
_PRICE_CHANNELS = ["ch_ret", "ch_range", "ch_rv", "ch_gap", "ch_body", "ch_up", "ch_down"]


def channel_frame(daily: pd.DataFrame) -> pd.DataFrame:
    """Per-day channels. Each one is known once that day has closed."""
    o, h, l, c, v, rv = (daily[k] for k in ["open", "high", "low", "close", "volume", "rv"])
    mid = (o + c) / 2
    logv = np.log(v)
    ch = pd.DataFrame(index=daily.index)
    ch["ch_ret"] = np.log(mid / mid.shift(1))
    ch["ch_range"] = np.log(h / l)
    ch["ch_rv"] = rv
    ch["ch_gap"] = np.log(o / c.shift(1))
    ch["ch_body"] = np.log(c / o)
    ch["ch_up"] = np.log(h / o)
    ch["ch_down"] = np.log(o / l)
    ch["ch_close_pos"] = _pos_in_range(c, l, h)
    ch["ch_volume_z"] = (logv - logv.rolling(28).mean()) / logv.rolling(28).std()
    return ch[SEQ_CHANNELS]


def make_sequences(ch: pd.DataFrame, panel: pd.DataFrame, lookback: int = LOOKBACK) -> np.ndarray:
    """(n, lookback, channels) windows ending the day *before* each panel row."""
    pos = {d: i for i, d in enumerate(ch.index)}
    values = ch.to_numpy(dtype="float32")
    scaled = np.array([c in _PRICE_CHANNELS for c in ch.columns])
    scale = panel["adr14"].to_numpy(dtype="float32")

    out = np.empty((len(panel), lookback, values.shape[1]), dtype="float32")
    for k, d in enumerate(panel.index):
        i = pos[d]
        if i < lookback:
            raise ValueError(f"{d.date()} has only {i} prior sessions, need {lookback}")
        window = values[i - lookback : i].copy()  # strictly the past
        window[:, scaled] /= scale[k]
        out[k] = window
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _mlp(sizes: "list[int]", dropout: float = 0.0) -> nn.Sequential:
    layers: "list[nn.Module]" = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class NBeatsBlock(nn.Module):
    """Shared trunk; one head explains the input (backcast), one forecasts."""

    def __init__(self, input_dim: int, hidden: int, horizon: int, theta_dim: int = 16,
                 n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.trunk = _mlp([input_dim] + [hidden] * n_layers, dropout)
        self.to_backcast = nn.Sequential(nn.Linear(hidden, theta_dim), nn.Linear(theta_dim, input_dim))
        self.to_forecast = nn.Sequential(nn.Linear(hidden, theta_dim), nn.Linear(theta_dim, horizon))

    def forward(self, x):
        h = self.trunk(x)
        return self.to_backcast(h), self.to_forecast(h)


class NHitsBlock(nn.Module):
    """Max-pool the lookback, learn on the coarse view, interpolate the backcast back."""

    def __init__(self, lookback: int, n_channels: int, hidden: int, pool: int, horizon: int,
                 n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lookback, self.n_channels = lookback, n_channels
        self.pool = nn.MaxPool1d(pool, stride=pool, ceil_mode=True)
        pooled_dim = int(np.ceil(lookback / pool)) * n_channels
        self.trunk = _mlp([pooled_dim] + [hidden] * n_layers, dropout)
        self.to_backcast = nn.Linear(hidden, pooled_dim)
        self.to_forecast = nn.Linear(hidden, horizon)

    def forward(self, x):
        b = x.shape[0]
        seq = x.view(b, self.lookback, self.n_channels).transpose(1, 2)
        h = self.trunk(self.pool(seq).flatten(1))
        coarse = self.to_backcast(h).view(b, self.n_channels, -1)
        backcast = nn.functional.interpolate(coarse, size=self.lookback, mode="linear", align_corners=False)
        return backcast.transpose(1, 2).reshape(b, -1), self.to_forecast(h)


class SeqNet(nn.Module):
    """Residual block stack over the lookback, plus an MLP over the tabular features."""

    def __init__(self, kind: str, lookback: int, n_channels: int, n_exo: int, horizon: int = 2,
                 hidden: int = 64, n_blocks: int = 3, dropout: float = 0.1):
        super().__init__()
        self.kind, self.lookback, self.n_channels, self.n_exo = kind, lookback, n_channels, n_exo
        if kind == "nbeats":
            blocks = [NBeatsBlock(lookback * n_channels, hidden, horizon, dropout=dropout) for _ in range(n_blocks)]
        elif kind == "nhits":
            pools = [8, 4, 1, 1, 1][:n_blocks]
            blocks = [NHitsBlock(lookback, n_channels, hidden, p, horizon, dropout=dropout) for p in pools]
        else:
            raise ValueError(f"unknown kind {kind!r}")
        self.blocks = nn.ModuleList(blocks)
        self.exo = _mlp([n_exo, hidden, hidden], dropout)
        self.exo_head = nn.Linear(hidden, horizon)

    def forward(self, seq, exo):
        residual, forecast = seq.flatten(1), 0.0
        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast
            forecast = forecast + block_forecast
        return forecast + self.exo_head(self.exo(exo))


class SeqRegressor:
    """Inference half of the notebook's SeqRegressor: scalers plus a SeqNet."""

    def __init__(self, kind: str, lookback: int = LOOKBACK, hidden: int = 32, n_blocks: int = 3,
                 dropout: float = 0.1, lr: float = 1e-4, weight_decay: float = 1e-2,
                 max_epochs: int = 500, patience: int = 60, batch_size: int = 64, seed: int = SEED):
        self.params = dict(kind=kind, lookback=lookback, hidden=hidden, n_blocks=n_blocks,
                           dropout=dropout, lr=lr, weight_decay=weight_decay, max_epochs=max_epochs,
                           patience=patience, batch_size=batch_size, seed=seed)
        self.net: "SeqNet | None" = None

    def _tensors(self, seq, exo):
        seq = (np.asarray(seq, "float32") - self.seq_mean) / self.seq_std
        exo = (np.asarray(exo, "float32") - self.exo_mean) / self.exo_std
        return torch.tensor(seq, dtype=torch.float32), torch.tensor(exo, dtype=torch.float32)

    def predict(self, seq, exo) -> np.ndarray:
        xs, xe = self._tensors(seq, exo)
        with torch.no_grad():
            out = self.net(xs, xe).numpy()
        return out * self.y_std + self.y_mean


class LGBMExcursion:
    """One LightGBM per target (unpickled; the notebook fitted it)."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([self.models[t].predict(X[self.feature_cols]) for t in TARGETS])


class LinearMedian:
    """Median regression per target (unpickled; weight 0 in the shipped blend)."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([self.models[t].predict(X[self.feature_cols]) for t in TARGETS])


class HighLowModel:
    """A weighted blend of candidates, from panel rows to dollar highs and lows."""

    def __init__(self, models: dict, weights: dict, lookback: int, feature_cols: "list[str]",
                 metadata: "dict | None" = None):
        self.models = models
        self.weights = weights
        self.lookback = lookback
        self.feature_cols = feature_cols
        self.metadata = metadata or {}

    def predict_excursions(self, panel: pd.DataFrame, seq: "np.ndarray | None" = None) -> np.ndarray:
        total, wsum = 0.0, 0.0
        for name, model in self.models.items():
            w = self.weights.get(name, 0.0)
            if w == 0:
                continue
            if isinstance(model, SeqRegressor):
                p = model.predict(seq, panel[self.feature_cols].to_numpy())
            else:
                p = model.predict(panel)
            total, wsum = total + w * p, wsum + w
        return total / wsum

    def predict_prices(self, panel: pd.DataFrame, seq: "np.ndarray | None" = None) -> pd.DataFrame:
        return to_prices(self.predict_excursions(panel, seq), panel)


# --- the saved bundle --------------------------------------------------------

def _register_unpickle_alias() -> None:
    """Make `highlow.models.{LGBMExcursion,LinearMedian}` resolvable for joblib.

    The real package would pull matplotlib and requests in through its
    `__init__`, so a stub module pointing at the mirrors above stands in --
    unless the real package is genuinely importable, in which case it wins.
    """
    if "highlow.models" in sys.modules:
        return
    try:
        __import__("highlow.models")
        return
    except Exception:
        sys.modules.pop("highlow", None)
    package = types.ModuleType("highlow")
    package.__path__ = []
    module = types.ModuleType("highlow.models")
    module.LGBMExcursion = LGBMExcursion
    module.LinearMedian = LinearMedian
    module.SeqRegressor = SeqRegressor
    module.SeqNet = SeqNet
    package.models = module
    sys.modules["highlow"] = package
    sys.modules["highlow.models"] = module


_STORE = ModelStore(
    env_key=MODEL_PATH_ENV,
    filename="highlow15m_{ticker}.joblib",
    build=lambda path: _build_bundle(path),
)

model_path = _STORE.path
metadata_path = _STORE.metadata_path


def checkpoint_path(kind: str, path: "Path | None" = None) -> Path:
    """Where one sequence model's weights sit, beside the joblib."""
    return _STORE.sidecar_path(f"_{kind}.pt", path)


def _restore_seq(path: Path) -> SeqRegressor:
    saved = torch.load(path, weights_only=False)
    p = saved["params"]
    reg = SeqRegressor(**p)
    reg.net = SeqNet(p["kind"], p["lookback"], saved["n_channels"], saved["n_exo"], 2,
                     p["hidden"], p["n_blocks"], p["dropout"])
    reg.net.load_state_dict(saved["state_dict"])
    reg.net.eval()
    for k in ("seq_mean", "seq_std", "exo_mean", "exo_std", "y_mean", "y_std"):
        setattr(reg, k, saved[k])
    return reg


def _build_bundle(path: Path) -> "dict | None":
    """One ticker's saved model plus its metadata, or None when it cannot be
    assembled.

    Only the candidates the blend actually weights are required: a missing
    N-HiTS checkpoint is harmless at weight 0, a missing N-BEATS one is not.
    Refuses rather than degrades when a weighted voter is missing or its
    weights will not load onto these definitions (a drifted mirror).
    """
    try:
        import joblib
    except ImportError:
        return None
    _register_unpickle_alias()
    try:
        # The pickle holds the linear median (weight 0, dropped below), whose
        # scikit-learn pipeline warns about the notebook's older version. It is
        # never called, so the warning describes nothing this app runs.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            blob = joblib.load(path)
    except (OSError, ValueError, KeyError, ModuleNotFoundError, AttributeError, ImportError):
        return None
    if not isinstance(blob, dict) or {"models", "weights", "lookback", "feature_cols"} - set(blob):
        return None

    weights = {k: float(w) for k, w in blob["weights"].items()}
    models = {k: m for k, m in dict(blob["models"]).items() if weights.get(k, 0.0) > 0}
    try:
        for kind, w in weights.items():
            if w > 0 and kind not in models:
                models[kind] = _restore_seq(checkpoint_path(kind, path))
    except (OSError, KeyError, RuntimeError, ValueError, AttributeError):
        return None
    if not models:
        return None

    meta_file = metadata_path(path)
    try:
        metadata = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    except (OSError, ValueError):
        metadata = {}
    peers = tuple(str(t).upper() for t in (metadata.get("peers") or ()))
    ticker = str(metadata.get("ticker") or "").upper() or None
    settings = history_settings(ticker, metadata)
    feed = settings["opening_feed"]

    # The base features are mirrored, and the custom groups in `GROUP_COLS`.
    # A weighted candidate reading anything else (the calendar group) would
    # hit columns this module never builds, so the bundle is refused here
    # rather than failing -- or worse, predicting -- at 9:35. So is one whose
    # groups lack the inputs the sidecar has to name.
    read = set(blob["feature_cols"])
    for m in models.values():
        read |= set(getattr(m, "feature_cols", None) or ())
    groups = tuple(g for g, cols in GROUP_COLS.items() if read & set(cols))
    if read - set(FEATURE_COLS) - {c for g in groups for c in GROUP_COLS[g]}:
        return None
    if "theme" in groups and not peers:
        return None
    market_proxy = str(metadata.get("market_proxy") or "").upper() or None
    if "market" in groups and not market_proxy:
        return None
    if "theme" not in groups:
        peers = ()  # built for the notebook's search, read by nothing shipped

    model = HighLowModel(
        models=models, weights=weights, lookback=int(blob["lookback"]),
        feature_cols=list(blob["feature_cols"]), metadata=metadata,
    )
    return {
        "kind": "highlow",
        "model": model,
        "metadata": metadata,
        "daily_models": list(models),
        "opening_minutes": int(metadata.get("opening_minutes") or OPENING_MINUTES),
        **settings,
        "peers": peers,
        # An IEX-opening notebook reads its peers' openings on IEX (`load_peers`'
        # default), a SIP-opening one on SIP: the bundle's own opening feed.
        "peer_feed": PEER_OPENING_FEED if feed != OPENING_FEED_SIP else OPENING_FEED_SIP,
        "groups": groups,
        "market_proxy": market_proxy if "market" in groups else None,
        "reads": sorted(read),
        "lookback": model.lookback,
        "trained_at": metadata.get("created"),
        "path": str(path),
        "ticker": ticker,
    }


load_bundle = _STORE.load
reset_bundle_cache = _STORE.reset


def history_settings(ticker: "str | None", metadata: "dict | None" = None) -> dict:
    """How one ticker's own SIP history is kept: which feed its openings are
    read from, the thresholds its sessions are cleaned at and the sessions
    dropped outright -- the sidecar's, else the notebook's
    (`NOTEBOOK_MIN_BARS`, `NOTEBOOK_MAX_FIRST_MINUTE`, `NOTEBOOK_BROKEN_DATES`).

    `metadata` is the sidecar's contents; without it the sidecar is read from
    disk, so a caller sharing this ticker's cache (MedianMove's
    `medianmove_model`) keeps it as HighLow does without loading the model --
    a cache asked for under other settings is rebuilt, and two readers that
    disagree would rebuild it in turn.
    """
    symbol = (ticker or "").upper()
    if metadata is None:
        try:
            metadata = json.loads(metadata_path(model_path(symbol or None)).read_text())
        except (OSError, ValueError):
            metadata = {}
    return {
        "opening_feed": str(metadata.get("opening_feed") or OPENING_FEED_SIP).lower(),
        "min_bars": int(metadata.get("min_bars_per_session")
                        or NOTEBOOK_MIN_BARS.get(symbol, MIN_BARS_PER_SESSION)),
        "max_first_minute": int(metadata.get("max_first_minute")
                                or NOTEBOOK_MAX_FIRST_MINUTE.get(symbol, 0)),
        "broken_dates": tuple(metadata.get("broken_dates")
                              or NOTEBOOK_BROKEN_DATES.get(symbol, ())),
    }


def opening_minutes(bundle: "dict | None" = None) -> int:
    try:
        return int((bundle or {})["opening_minutes"])
    except (KeyError, TypeError, ValueError):
        return OPENING_MINUTES


def opening_feed(bundle: "dict | None" = None) -> str:
    """The tape the bundle read this morning from: "sip", or "iex" (MU)."""
    return str((bundle or {}).get("opening_feed") or OPENING_FEED_SIP)


def min_bars(bundle: "dict | None" = None) -> int:
    """The bar count a session needs to be kept: 385, or the sidecar's."""
    try:
        return int((bundle or {})["min_bars"])
    except (KeyError, TypeError, ValueError):
        return MIN_BARS_PER_SESSION


def max_first_minute(bundle: "dict | None" = None) -> int:
    """How late a kept session's first bar may print, in minutes after 09:30:
    0, or the notebook's (TMO 1)."""
    try:
        return int((bundle or {})["max_first_minute"])
    except (KeyError, TypeError, ValueError):
        return 0


def broken_dates(bundle: "dict | None" = None) -> "tuple[str, ...]":
    """Sessions the notebook drops like a half day (MCD's 2023-01-24); () for most."""
    return tuple((bundle or {}).get("broken_dates") or ())


def peers(bundle: "dict | None" = None) -> "tuple[str, ...]":
    """The theme peers the shipped blend reads, lead first; () for most bundles."""
    return tuple((bundle or {}).get("peers") or ())


def peer_feed(bundle: "dict | None" = None) -> str:
    """The tape the theme peers' openings are read from: IEX or SIP, the bundle's own."""
    return str((bundle or {}).get("peer_feed") or PEER_OPENING_FEED)


def peer_kept(peer: str) -> dict:
    """`history_frame`'s thresholds for a theme peer: the peer's own notebook
    settings (385 bars and a 09:30 first bar unless `NOTEBOOK_MIN_BARS` or
    `NOTEBOOK_MAX_FIRST_MINUTE` names it -- AMGN's REGN keeps 130)."""
    peer = peer.upper()
    return {"min_bars": NOTEBOOK_MIN_BARS.get(peer, MIN_BARS_PER_SESSION),
            "max_first_minute": NOTEBOOK_MAX_FIRST_MINUTE.get(peer, 0),
            "broken_dates": NOTEBOOK_BROKEN_DATES.get(peer, ())}


def reads_microstructure(bundle: "dict | None" = None) -> bool:
    """Whether the blend reads the opening's trade counts and VWAP (AMGN)."""
    return "microstructure" in groups(bundle)


def groups(bundle: "dict | None" = None) -> "tuple[str, ...]":
    """The custom feature groups the shipped blend reads (`GROUP_COLS` keys)."""
    return tuple((bundle or {}).get("groups") or ())


def market_proxy(bundle: "dict | None" = None) -> "str | None":
    """The index the "market" group reads (SPY), or None when nothing shipped reads it."""
    return (bundle or {}).get("market_proxy") or None


def reads_extended_hours(bundle: "dict | None" = None) -> bool:
    """Whether the blend reads the pre-market or the previous evening (NVDA)."""
    return bool({"premarket", "afterhours"} & set(groups(bundle)))


# --- the SIP history, cached per session -------------------------------------

_history_lock = threading.Lock()


def history_path(symbol: str) -> Path:
    return HISTORY_DIR / f"{symbol.upper()}_sip_sessions.json"


def _read_cache(
    symbol: str, opening_feed: str = OPENING_FEED_SIP, min_bars: int = MIN_BARS_PER_SESSION,
    extended: bool = False, micro: bool = False, max_first_minute: int = 0,
    broken_dates=(),
) -> dict:
    """The symbol's cache, or an empty one if it holds another feed's openings
    or sessions cleaned at another bar count, first-bar limit or list of broken
    dates (a file written before those keys existed holds SIP's, at 385 and
    09:30, none dropped) -- or, when `extended` or `micro` is asked for, if any
    of its sessions lacks the extended-hours summaries (every file written
    before 2026-10-04) or the opening's trade summary (before 2026-10-13)."""
    broken = sorted(broken_dates)
    try:
        payload = json.loads(history_path(symbol).read_text())
    except (OSError, ValueError):
        return _empty_cache(opening_feed, min_bars, max_first_minute, broken)
    if (payload.get("opening_feed", OPENING_FEED_SIP) != opening_feed
            or int(payload.get("min_bars", MIN_BARS_PER_SESSION)) != min_bars
            or int(payload.get("max_first_minute", 0)) != max_first_minute
            or sorted(payload.get("broken_dates", [])) != broken
            or (extended and not payload.get("extended", False))
            or (micro and not payload.get("micro", False))):
        return _empty_cache(opening_feed, min_bars, max_first_minute, broken)
    payload.setdefault("sessions", {})
    payload.setdefault("dropped", [])
    payload["opening_feed"] = opening_feed
    payload["min_bars"] = min_bars
    payload["max_first_minute"] = max_first_minute
    payload["broken_dates"] = broken
    return payload


def _write_cache(symbol: str, payload: dict) -> None:
    path = history_path(symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def _credentials(key: "str | None", secret: "str | None") -> "tuple[str, str]":
    """The caller's Alpaca keys, else the environment's (SimLab has no sidebar)."""
    key = key or os.getenv("ALPACA_API_KEY", "")
    secret = secret or os.getenv("ALPACA_SECRET", "")
    if not (key and secret):
        raise ValueError(
            "the HighLow forecast needs Alpaca SIP minute history and no Alpaca "
            "credentials are available (sidebar connection, or ALPACA_API_KEY / "
            "ALPACA_SECRET in the environment)."
        )
    return key, secret


def _fetch_rollups(
    symbol: str, first: date, before: date, key: str, secret: str,
    opening_feed: str = OPENING_FEED_SIP, min_bars: int = MIN_BARS_PER_SESSION,
    max_first_minute: int = 0, broken_dates=(),
):
    """Rollups for the sessions in [first, before), straight from Alpaca SIP --
    with the opening summaries from `opening_feed` when that is not SIP, and
    the extended-hours summaries off the same SIP bars."""
    from .datalog import log_fetch
    from .rest import fetch_bars_range

    tz = market_hours.MARKET_TZ
    start = datetime.combine(first, datetime.min.time(), tzinfo=tz)
    end = datetime.combine(before, datetime.min.time(), tzinfo=tz)
    bars = fetch_bars_range(symbol, "1Min", start, end, key, secret, feed="sip", adjustment="split")
    opening_raw = None
    if opening_feed != OPENING_FEED_SIP:
        opening_raw = minute_frame_from_bars(fetch_bars_range(
            symbol, "1Min", start, end, key, secret, feed=opening_feed, adjustment="split",
        ))
    all_hours = all_hours_frame_from_bars(bars)
    rth = all_hours.between_time(model_store.RTH_START, model_store.RTH_END)
    rollups, dropped = session_rollups(rth, opening_raw, min_bars, all_hours, max_first_minute,
                                       broken_dates)
    log_fetch(
        "minute bars (HighLow history)",
        "Alpaca REST (SIP, split-adjusted)" if opening_raw is None
        else f"Alpaca REST (SIP + {opening_feed.upper()} openings, split-adjusted)",
        symbol=symbol, detail=f"{len(bars)} bars, {len(rollups)} sessions from {first}",
    )
    return rollups, dropped


def _rows(frame: pd.DataFrame) -> dict:
    return {
        d.strftime("%Y-%m-%d"): {c: float(frame.at[d, c]) for c in frame.columns}
        for d in frame.index
    }


def _empty_cache(opening_feed: str = OPENING_FEED_SIP, min_bars: int = MIN_BARS_PER_SESSION,
                 max_first_minute: int = 0, broken_dates=()) -> dict:
    # `extended` / `micro`: every session carries `_EXTENDED_COLS` /
    # `_MICRO_SUMMARY`. True until a fetch without them is merged in.
    return {"sessions": {}, "dropped": [], "from": None, "through": None,
            "opening_feed": opening_feed, "min_bars": min_bars,
            "max_first_minute": max_first_minute, "broken_dates": sorted(broken_dates),
            "extended": True, "micro": True}


def _merge(cache: dict, rollups: pd.DataFrame, dropped, seam: "str | None") -> bool:
    """Fold a fetch into the cache. False (and nothing merged) if the session
    both hold -- `seam` -- disagrees, which means a split rescaled the tape."""
    fresh = _rows(rollups)
    sessions = cache["sessions"]
    if seam and seam in sessions and seam in fresh:
        if abs(fresh[seam]["close"] / sessions[seam]["close"] - 1.0) > 1e-6:
            return False
    sessions.update(fresh)
    if fresh and not set(_EXTENDED_COLS) <= set(rollups.columns):
        cache["extended"] = False
    if fresh and not set(_MICRO_SUMMARY) <= set(rollups.columns):
        cache["micro"] = False
    cache["dropped"] = sorted(
        set(cache["dropped"]) | {pd.Timestamp(d).strftime("%Y-%m-%d") for d in dropped}
    )
    return True


def history_frame(
    symbol: str,
    before,
    key: "str | None" = None,
    secret: "str | None" = None,
    opening_feed: str = OPENING_FEED_SIP,
    min_bars: int = MIN_BARS_PER_SESSION,
    extended: bool = False,
    micro: bool = False,
    max_first_minute: int = 0,
    broken_dates=(),
) -> pd.DataFrame:
    """Per-session rollups of the SIP tape for the sessions strictly before
    `before`, oldest first: `_ROLLUP_COLS` plus the opening summary, read from
    `opening_feed` (NaN on a session that feed printed nothing in), sessions
    kept at `min_bars` and `max_first_minute` and `broken_dates` dropped --
    with `extended`, each session's pre-market and evening summaries
    (`_EXTENDED_COLS`), and with `micro` its opening's trade summary
    (`_MICRO_SUMMARY`), rebuilding a cache written without them.

    The cache remembers which calendar days it has looked at (`from` ..
    `through`), and only the days outside that stretch are fetched -- so a live
    session fetches one day each morning and a replay of any day inside the
    stretch fetches nothing. Each extension re-reads the cached session at its
    seam: if that completed session's close has moved, a split has rescaled
    the tape, and the cache is dropped and rebuilt rather than mixed.
    """
    symbol = symbol.upper()
    before = pd.Timestamp(before).date()
    first_wanted = before - timedelta(days=HISTORY_CALENDAR_DAYS)
    last_wanted = before - timedelta(days=1)
    with _history_lock:
        cache = _read_cache(symbol, opening_feed, min_bars, extended, micro, max_first_minute,
                            broken_dates)
        lo = date.fromisoformat(cache["from"]) if cache.get("from") else None
        hi = date.fromisoformat(cache["through"]) if cache.get("through") else None
        if lo is None or hi is None or not cache["sessions"]:
            cache = _empty_cache(opening_feed, min_bars, max_first_minute, broken_dates)
            lo, hi = None, None

        if lo is None or lo > first_wanted or hi < last_wanted:
            key, secret = _credentials(key, secret)

            def fetch(first: date, upto: date):
                return _fetch_rollups(symbol, first, upto, key, secret, opening_feed, min_bars,
                                      max_first_minute=max_first_minute, broken_dates=broken_dates)

            ok = True
            if lo is None or hi < first_wanted or lo > last_wanted:
                # Nothing usable overlaps: fetch the whole window.
                cache = _empty_cache(opening_feed, min_bars, max_first_minute, broken_dates)
                _merge(cache, *fetch(first_wanted, before), None)
                lo, hi = first_wanted, last_wanted
            else:
                if lo > first_wanted:
                    seam = min(cache["sessions"])
                    upto = date.fromisoformat(seam) + timedelta(days=1)
                    ok = _merge(cache, *fetch(first_wanted, upto), seam)
                    lo = first_wanted
                if ok and hi < last_wanted:
                    seam = max(cache["sessions"])
                    ok = _merge(cache, *fetch(date.fromisoformat(seam), before), seam)
                    hi = last_wanted
            if not ok:
                cache = _empty_cache(opening_feed, min_bars, max_first_minute, broken_dates)
                _merge(cache, *fetch(first_wanted, before), None)
                lo, hi = first_wanted, last_wanted
            cache["from"], cache["through"] = lo.isoformat(), hi.isoformat()
            _write_cache(symbol, cache)

    cols = (_ROLLUP_COLS + _OPENING_COLS + (_MICRO_SUMMARY if micro else [])
            + (_EXTENDED_COLS if extended else []))
    lo_s, hi_s = first_wanted.isoformat(), before.isoformat()
    rows = {d: v for d, v in cache["sessions"].items() if lo_s <= d < hi_s}
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="date"))
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index), name="date")
    return frame.sort_index().reindex(columns=cols)


# --- one session's forecast --------------------------------------------------

_forecast_cache: "dict[tuple, dict]" = {}
_FORECAST_CACHE_MAX = 512

# Live, the window is fetched the moment the caller's 09:34 bar has closed, and
# Alpaca can publish that minute a moment later: re-asked this many times, this
# far apart, while the window is this fresh. Never in a replay (the window is
# long past on the real clock).
_WINDOW_RETRIES = 3
_WINDOW_RETRY_SEC = 2.0
_WINDOW_FRESH_SEC = 90


def _market_indexed(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` with its index in exchange-local time (naive read as local)."""
    out = frame.copy()
    idx = pd.DatetimeIndex(out.index)
    out.index = (
        idx.tz_localize(market_hours.MARKET_TZ) if idx.tz is None
        else idx.tz_convert(market_hours.MARKET_TZ)
    )
    return out


def fetch_opening_window(
    symbol: str, session_date, want: int, feed: str,
    key: "str | None" = None, secret: "str | None" = None,
) -> pd.DataFrame:
    """The session's first `want` minutes on `feed`, straight from Alpaca, in
    the notebook's raw minute shape. Possibly short: a thin feed misses minutes."""
    from .rest import fetch_bars_range

    key, secret = _credentials(key, secret)
    day = pd.Timestamp(session_date).date()
    start = datetime(day.year, day.month, day.day, 9, 30, tzinfo=market_hours.MARKET_TZ)
    end = start + timedelta(minutes=want)
    for attempt in range(_WINDOW_RETRIES):
        bars = fetch_bars_range(symbol, "1Min", start, end, key, secret, feed=feed, adjustment="split")
        frame = minute_frame_from_bars(bars)
        complete = len(frame) and frame.index[-1] >= end - timedelta(minutes=1)
        fresh = datetime.now(timezone.utc) < end + timedelta(seconds=_WINDOW_FRESH_SEC)
        if complete or not fresh or attempt == _WINDOW_RETRIES - 1:
            return frame
        time.sleep(_WINDOW_RETRY_SEC)
    return frame


def _with_today(
    history: pd.DataFrame, window: "pd.DataFrame | None", day: pd.Timestamp, want: int,
) -> "tuple[pd.DataFrame, pd.DataFrame]":
    """Another symbol's `(openings, dailies)` -- a theme peer's, the market
    proxy's -- from its cached history and today's opening window.

    Today's row is what 9:35 knows: the window's opening summary, and a daily
    row rolled up from the window, whose only column the features read is the
    open (every other statistic is shifted a day). A symbol whose window holds
    nothing gets no row today.
    """
    history = history[history.index < day]
    today_open = today_daily = None
    if window is not None and len(window):
        thin = opening_minute_frame(_market_indexed(window[OHLCV]), [day])
        thin = thin[thin["minute"] < want]
        if len(thin):
            today_open = opening_features(thin, want)[_OPENING_COLS]
            today_daily = daily_bars(thin)[_ROLLUP_COLS]
    openings = pd.concat(
        [history.loc[history["open5"].notna(), _OPENING_COLS]]
        + ([today_open] if today_open is not None else [])
    )
    dailies = pd.concat([history[_ROLLUP_COLS]] + ([today_daily] if today_daily is not None else []))
    return openings, dailies


def _peer_inputs(
    peer_data: "dict[str, tuple[pd.DataFrame, pd.DataFrame | None]]", day: pd.Timestamp, want: int,
) -> "tuple[dict, dict]":
    """`theme_from`'s `(openings, dailies)` from each peer's cached history and
    today's window, in the peers' order. A peer whose window holds nothing gets
    no row today, and so falls back as in the notebook."""
    openings, dailies = {}, {}
    for name, (history, window) in peer_data.items():
        openings[name], dailies[name] = _with_today(history, window, day, want)
    return openings, dailies


# On a basic Alpaca plan SIP refuses the trailing 15 minutes (the reason the
# notebook's pre-market stops at 09:19). A window that recent is read from IEX.
_SIP_DELAY = timedelta(minutes=15, seconds=3)


def market_window_feed(session_date, want: int, now: "datetime | None" = None) -> str:
    """The tape today's market-proxy window is read from: SIP, as the notebook
    read it, once SIP has released it -- every replay -- and IEX before that,
    which live at 9:35 is always (SIP has it from 9:50)."""
    day = pd.Timestamp(session_date).date()
    end = datetime(day.year, day.month, day.day, 9, 30, tzinfo=market_hours.MARKET_TZ) + timedelta(minutes=want)
    now = now or datetime.now(timezone.utc)
    return OPENING_FEED_SIP if now >= end + _SIP_DELAY else OPENING_FEED_IEX


def fetch_premarket(symbol: str, session_date, key: "str | None" = None,
                    secret: "str | None" = None) -> pd.DataFrame:
    """Today's SIP bars from 04:00 to the 09:19 bar, straight from Alpaca, all
    hours kept (`forecast_from` cuts them). Asked in the first seconds after
    9:35 it waits out the rest of SIP's delay, as HighLow2's morning does."""
    from .highlow2_model import _fetch_sip_premarket  # noqa: PLC0415 -- LightGBM only, no torch

    key, secret = _credentials(key, secret)
    day = pd.Timestamp(session_date).date()
    tz = market_hours.MARKET_TZ
    start = datetime(day.year, day.month, day.day, 4, 0, tzinfo=tz)
    end = datetime(day.year, day.month, day.day, 9, 20, tzinfo=tz)
    return _fetch_sip_premarket(symbol, start, end, key, secret)


def forecast_from(
    bundle: dict,
    history: pd.DataFrame,
    opening_bars: pd.DataFrame,
    session_date,
    opening_window: "pd.DataFrame | None" = None,
    peer_data: "dict[str, tuple[pd.DataFrame, pd.DataFrame | None]] | None" = None,
    market_data: "tuple[pd.DataFrame, pd.DataFrame | None] | None" = None,
    premarket_bars: "pd.DataFrame | None" = None,
    micro_window: "pd.DataFrame | None" = None,
) -> dict:
    """The day's predicted high and low from a history of session rollups
    (`history_frame`) and today's first five minute bars.

    `opening_window` is today's window on the bundle's opening feed when that
    is not SIP (`opening_feed`): the opening summary, anchor and clip are read
    from it, and `opening_bars` then supplies only today's open. It may be
    short -- the notebook keeps a window IEX printed three bars in -- but not
    empty.

    `peer_data` is `{peer: (history, today's window)}` for a bundle that
    reads the theme group (`peers`; TMO, AMGN, AMD): each peer's `history_frame`
    on `peer_feed`, and its window as `fetch_opening_window` returns it (None
    or empty when the feed printed nothing).

    For a bundle that reads the other custom groups (`groups`, NVDA):
    `market_data` is the market proxy's `(history_frame, today's window)`;
    `premarket_bars` today's SIP bars before the open (any hours: they are cut
    to 04:00-09:19 here); and the pre-market and evening history comes from
    `history`'s extended-hours columns (`history_frame(..., extended=True)`).

    For one reading the microstructure group (AMGN), `micro_window`
    is today's opening window with Alpaca's trade counts and VWAP (`trades`,
    `vwap`) on SIP's tape, and the history's trade summaries come from
    `history_frame(..., micro=True)`. A non-SIP-opening bundle reads them off
    `opening_window` instead, as the notebook reads them off its opening feed.

    Returns the keys every day-range model's `forecast_session` returns --
    `{"pred_high", "pred_low", "prev_avg", "adr14_abs", "or_high", "or_low"}`
    in dollars -- so `apple_trader.DayRangeTrader` runs on it unchanged.
    Raises ValueError when the inputs cannot support a forecast.
    """
    want = opening_minutes(bundle)
    if len(opening_bars) < want:
        raise ValueError(
            f"the forecast is built on the first {want} minutes and only "
            f"{len(opening_bars)} bars have closed."
        )
    day = pd.Timestamp(session_date).normalize()
    if day.tzinfo is not None:
        day = day.tz_localize(None)
    history = history[history.index < day]
    if len(history) < MIN_PRIOR_SESSIONS:
        raise ValueError(
            f"only {len(history)} complete SIP sessions of history before {day.date()}; "
            f"the HighLow forecast needs {MIN_PRIOR_SESSIONS} for its 126-day windows."
        )

    # Today, as the notebook's minute frame would hold it at 9:35: the first
    # `want` bars and nothing else. `daily_features` reads only today's open
    # from the daily row (every other statistic is shifted a day), so the
    # partial row cannot leak the session's outcome.
    minute = add_session_columns(_market_indexed(opening_bars.iloc[:want][OHLCV]))
    if int(minute["minute"].iloc[0]) > max_first_minute(bundle):
        raise ValueError("the opening window does not start at 09:30.")
    minute = minute[minute["date"] == day]
    if len(minute) < want:
        raise ValueError(f"the opening window is not {day.date()}'s first {want} minutes.")
    today_daily = daily_bars(minute)
    feed = opening_feed(bundle)
    if feed == OPENING_FEED_SIP:
        opening_minute = minute
    else:
        thin = pd.DataFrame(columns=OHLCV) if opening_window is None else opening_window[OHLCV]
        thin = opening_minute_frame(_market_indexed(thin), [day]) if len(thin) else thin
        if not len(thin) or not (thin["minute"] < want).any():
            raise ValueError(
                f"{feed.upper()} printed nothing in {day.date()}'s first {want} minutes, and "
                f"this model reads the open from {feed.upper()} only; the notebook drops "
                "such a session."
            )
        opening_minute = thin
    today_opening = opening_features(opening_minute, want)[_OPENING_COLS]

    read = set(groups(bundle))
    theme = None
    if peers(bundle):
        missing_peers = [t for t in peers(bundle) if t not in (peer_data or {})]
        if missing_peers:
            raise ValueError(f"this model reads its theme peers and {', '.join(missing_peers)} "
                             "was not supplied.")
        theme = _peer_inputs({t: peer_data[t] for t in peers(bundle)}, day, want)
    market = None
    if "market" in read:
        if market_data is None:
            raise ValueError(f"this model reads {market_proxy(bundle)}'s opening and it was not supplied.")
        market = _with_today(market_data[0], market_data[1], day, want)
    if {"premarket", "afterhours"} & read and not set(_EXTENDED_COLS) <= set(history.columns):
        raise ValueError("this model reads the pre-market and the previous evening, and the "
                         "history carries no extended-hours summaries.")
    premarket = None
    if "premarket" in read:
        if premarket_bars is None:
            raise ValueError("this model reads this morning's pre-market and it was not supplied.")
        pre = _market_indexed(premarket_bars[OHLCV])
        pre = opening_minute_frame(pre.between_time(*PREMARKET_WINDOW), [day]) if len(pre) else pre
        premarket = pd.concat(
            [history[_PREMARKET_SUMMARY]] + ([premarket_summary(pre)] if len(pre) else [])
        )
    afterhours = history[_EVENING_SUMMARY] if "afterhours" in read else None
    micro = None
    if "microstructure" in read:
        if not set(_MICRO_SUMMARY) <= set(history.columns):
            raise ValueError("this model reads the opening's trade counts and VWAP, and the "
                             "history carries no trade summaries.")
        # The notebook reads them off its opening feed: SIP's window, fetched
        # with Alpaca's `n` and `vw`, or a thin-opening bundle's own window.
        source = micro_window if feed == OPENING_FEED_SIP else opening_window
        today_micro = []
        if source is not None and len(source):
            bars = opening_minute_frame(_market_indexed(source), [day])
            bars = bars[bars["minute"] < want]
            if len(bars):
                today_micro = [microstructure_summary(bars, want)]
        micro = pd.concat([history.loc[history["open5"].notna(), _MICRO_SUMMARY]] + today_micro)

    daily = pd.concat([history[_ROLLUP_COLS], today_daily[_ROLLUP_COLS]])
    # A past session the opening feed printed nothing in keeps its daily row but
    # leaves the panel, as the notebook's inner join leaves it out.
    opening = pd.concat([history.loc[history["open5"].notna(), _OPENING_COLS], today_opening])
    panel = panel_from(
        daily, opening, want, theme, market=market, premarket=premarket, afterhours=afterhours,
        shape_minute=opening_minute if "opening_shape" in read else None, regime="regime" in read,
        micro=micro,
    )
    row = panel.loc[[day]]

    model = bundle["model"]
    cols = bundle.get("reads") or model.feature_cols
    missing = [c for c in cols if not np.isfinite(float(row[c].iloc[0]))]
    if missing:
        raise ValueError(
            "the feature row is incomplete "
            f"({', '.join(missing[:4])}{'…' if len(missing) > 4 else ''}); "
            + _incomplete_because(set(missing), bundle)
            + "."
        )
    seq = make_sequences(channel_frame(daily), row, model.lookback)
    pred = model.predict_prices(row, seq).iloc[0]
    return {
        "pred_high": float(pred["pred_high"]),
        "pred_low": float(pred["pred_low"]),
        "prev_avg": float(row["prev_avg"].iloc[0]),
        "adr14_abs": float(row["adr14_usd"].iloc[0]),
        "or_high": float(row["high5"].iloc[0]),
        "or_low": float(row["low5"].iloc[0]),
    }


def _incomplete_because(missing: set, bundle: dict) -> str:
    """Why a feature row has holes, for the refusal."""
    if missing <= set(THEME_COLS):
        return (f"none of the theme peers ({', '.join(peers(bundle))}) has an "
                f"{peer_feed(bundle).upper()} opening and 14 sessions of history this morning")
    if missing <= set(MICROSTRUCTURE_COLS):
        return ("this morning's trade counts and VWAP could not be read, or the SIP history "
                "of them is shorter than 20 sessions")
    if missing <= set(MARKET_COLS):
        return (f"{market_proxy(bundle)} has no opening this morning or too little SIP history "
                "beside this ticker's")
    return "the SIP history is too short or has gaps"


def _own_history(bundle: dict, ticker: str, before, key: "str | None", secret: "str | None"):
    """The ticker's own `history_frame`, with whatever the bundle reads of it."""
    return history_frame(ticker, before, key, secret, opening_feed(bundle), min_bars(bundle),
                         extended=reads_extended_hours(bundle), micro=reads_microstructure(bundle),
                         max_first_minute=max_first_minute(bundle), broken_dates=broken_dates(bundle))


def warm_history(
    bundle: dict, ticker: str, before, key: "str | None" = None, secret: "str | None" = None,
) -> None:
    """Stretch the history caches `forecast_session` reads -- the ticker's,
    each theme peer's and the market proxy's -- over the sessions before `before`."""
    _own_history(bundle, ticker, before, key, secret)
    for peer in peers(bundle):
        history_frame(peer, before, key, secret, peer_feed(bundle), **peer_kept(peer))
    if market_proxy(bundle):
        history_frame(market_proxy(bundle), before, key, secret, OPENING_FEED_SIP)


def forecast_session(
    bundle: dict,
    ticker: str,
    opening_bars: pd.DataFrame,
    session_date,
    key: "str | None" = None,
    secret: "str | None" = None,
) -> dict:
    """`forecast_from` with the history fetched (and cached) for `ticker`.

    Memoised on the inputs: an ML Lab tuning grid replays the same session under
    dozens of configurations, and the forecast depends on none of them.

    A bundle that reads the open from IEX (`opening_feed`) is handed today's
    IEX window fetched here, whatever tape `opening_bars` is on, so a replay of
    a SIP dataset forecasts from what a live run would have seen at 9:35. So is
    a bundle that reads theme peers, for each peer, beside its history.

    A bundle reading the market group (NVDA) gets the proxy's history and
    today's window -- on SIP when SIP has released it, so every replay reads
    the notebook's tape, and on IEX live at 9:35 (`market_window_feed`). So do
    SIP theme peers, and the trade counts and VWAP of the ticker's own
    window for a bundle reading the microstructure group (AMGN):
    the caller's bars carry neither. One reading the pre-market gets today's
    SIP bars to 09:19.
    """
    want = opening_minutes(bundle)
    feed = opening_feed(bundle)
    window = opening_bars.iloc[:want]
    memo = (
        bundle.get("path"), str(ticker).upper(), pd.Timestamp(session_date).date(), feed,
        tuple(map(str, window.index)),
        tuple(np.round(window[OHLCV].to_numpy(dtype=float), 6).ravel()),
    )
    cached = _forecast_cache.get(memo)
    if cached is not None:
        return dict(cached)
    history = _own_history(bundle, ticker, session_date, key, secret)
    thin = None
    if feed != OPENING_FEED_SIP:
        thin = fetch_opening_window(ticker, session_date, want, feed, key, secret)
    released = market_window_feed(session_date, want)
    peer_data = None
    if peers(bundle):
        on = peer_feed(bundle)
        peer_data = {
            peer: (
                history_frame(peer, session_date, key, secret, on, **peer_kept(peer)),
                fetch_opening_window(peer, session_date, want,
                                     on if on != OPENING_FEED_SIP else released, key, secret),
            )
            for peer in peers(bundle)
        }
    market_data = None
    proxy = market_proxy(bundle)
    if proxy:
        market_data = (
            history_frame(proxy, session_date, key, secret, OPENING_FEED_SIP),
            fetch_opening_window(proxy, session_date, want, released, key, secret),
        )
    premarket_bars = None
    if "premarket" in groups(bundle):
        premarket_bars = fetch_premarket(ticker, session_date, key, secret)
    micro_window = None
    if reads_microstructure(bundle) and feed == OPENING_FEED_SIP:
        micro_window = fetch_opening_window(ticker, session_date, want, released, key, secret)
    out = forecast_from(bundle, history, opening_bars, session_date, thin, peer_data,
                        market_data=market_data, premarket_bars=premarket_bars,
                        micro_window=micro_window)
    if len(_forecast_cache) >= _FORECAST_CACHE_MAX:
        _forecast_cache.clear()
    _forecast_cache[memo] = dict(out)
    return out
