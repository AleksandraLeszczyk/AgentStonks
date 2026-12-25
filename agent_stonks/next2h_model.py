"""A stock's highest and lowest price over the next two hours, at every minute 09:35-14:00
(Next2h: AMD, MU, GOOG and AAPL, each with its own models).

FinNotebooks' `Next2h` project fits two independent models of one question, asked at the
close of every bar m from 09:34 (m = 4) to 13:59 (m = 269), so every window ends by 16:00:

    ADR = mean log(high / low) over the previous 14 sessions
    up  = log(max high of bars m+1 .. m+120 / close[m]) / ADR        the high model
    dn  = log(close[m] / min low of bars m+1 .. m+120) / ADR         the low model

Both forecasts have one shape, `k * vol_clock * clip(trees(features), 1e-3)`: the *volatility
clock* -- the variance usually still to come over the next 120 minutes at this time of day, scaled
by today's pace (the session's, the last hour's and yesterday's realised volatility against their
norms) -- times what the trees add. Each stock's notebooks chose per side on validation: AMD's
high is LightGBM on nine features and its low the clock times a constant; MU's is the mirror
image, its high the clock alone and its low XGBoost on eight features; GOOG's as MU's, its low
XGBoost on thirteen; AAPL's as MU's, its low LightGBM fitted on the whole pool of 87 features, of
which its 22 trees split on eight. Every feature these models split on is computed here
(`FEATURE_COLS`, plus the peer's correlation `corr_<peer>` and gap `<peer>_gap`, `peer_cols`); a
feature a booster takes but never splits on is passed as missing (`splits_on`), which leaves its
forecast as it is -- the export checks that on every row of the notebook's panel.

Notebook 5's rule trades the two side by side: long when the forecast room up `U = up * ADR` is at
least `rr` times the room down `D = dn * ADR`, a take at `close * exp(kappa * U)`, a stop at
`close * exp(-lam * D)`, out after 120 minutes (`apple_trader.Next2hTrader`).

The pack
--------
The notebooks pickle their own model class, which this app does not install, so
`Next2h/scripts/export_app_model.py` writes `Code/Models/next2h_<TICKER>.json`: per
side the features, `k`, the number of trees and the trees -- a LightGBM booster as its model
string, an XGBoost one as its trees' arrays, walked here in NumPy (`walk_xgb`, so the app needs
no XGBoost) -- the long-only rule the app runs and its test results; the clock's FOMC table
(below); and a `check` block of test rows and the rule's test trades, which
`tests/test_next2h_model.py` and the trader's parity test reproduce. The export refuses to
write a pack whose trees do not reproduce the notebook's own forecasts.

The panel stores every feature as float32 and the trees were fitted on those values, so the
forecast here reads the features cast to float32 too: a value computed in float64 that sits a hair
from a split would otherwise fall on the other side of it.

The volatility clock on FOMC days
---------------------------------
On an FOMC day the expected variance of each minute is scaled by the mean, over the FOMC sessions
before it, of realised over expected variance at that minute (smoothed over 5 minutes, clipped to
0.5-10; none until three such sessions exist). The pack carries those rows for every FOMC session
in the notebook's data; the sessions after it (`fomc_dates`, the calendar plus
the statements announced since) are measured here from the SIP history, once each, and cached.

The live tape
-------------
As GoodMoments reads it (`goodmoments_model`): at the close of bar t, SIP through bar t-15 and IEX
for the last 15 bars, IEX's volume put on SIP's scale by the trailing 20-session SIP/IEX ratio.
The session so far -- the low, the volume, the realised variance -- is the joined tape, and the
price is IEX's last close; a context symbol's (SMH) the same way on its own tapes. The
pre-market's high and low (`pm_range`) and its volume (`pm_vol_rel`, IEX's x the same ratio) are
SIP's through bar t-15 and IEX's after it, so they are SIP's alone from 09:45. A replay cuts a
finished session the same way; with the seam at 0 (`session_features(..., seam=0)`) every
feature is the notebook's own.

The mirror contract
-------------------
The `--- features` block copies the parts of `next2h/features.py` the shipped models read, per
session rather than per panel: daily statistics and same-minute norms from the sessions before the
day (norms over the 20 *rows* before it, a half day or a broken session counting as a row with no
value, as the notebook's grid does), the session statistics from the day's tape. If `next2h`
changes, re-export the pack **and** update this module.

What the live path has to supply
--------------------------------
* ~130 calendar days of SIP and IEX minute bars before the session (shared with
  GoodMoments: `minute_tapes.raw_history`): 22 sessions for the daily statistics and the
  norms (61 where the 60-session move or range regime is read: MU, AAPL), and every option
  contract's 120-day window for the option row.
* Last night's option row (the call wall within 15% of spot, dealer gamma on a price grid, the
  30-day implied volatility), as GoodMoments builds and caches it (`goodmoments_model.positioning`).
* Yahoo's analyst actions (`goodmoments_model.analysts`): the count of the last 7 days.
* This morning's SIP and IEX pre-market bars, 04:00-09:29 -- and, for the pre-market volume
  against its norm (MU), SIP's pre-market of the 20 sessions before (cached once each).
* The peer's SIP history (LRCX for MU: the 20-session correlation of daily returns; GOOGL for
  GOOG: its ADR and last close, against which its opening gap is read on its own live tape) and
  the market's and sector ETF's (QQQ, SMH: the move today in units of the usual variance, on
  their own live tapes).
* This session's SIP bars through t-15 and IEX bars through t.

On the joined tape a session's open is IEX's first bar until SIP's covers it (bar 15), then SIP's,
so the peer's gap -- a constant of the day in the notebook -- can move once at 09:45 by IEX's
opening print against SIP's. The gamma flip -- the zero crossing of dealer gamma nearest the
spot -- is read off last night's gamma grid (`gamma_flip`), as GoodMoments' `options.positioning`
finds it.
"""

from __future__ import annotations

import importlib
import json
import os
import threading

from . import cache_files
import time
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")

try:  # pragma: no cover - depends on which optional extras are installed
    importlib.import_module("lightgbm")
except ImportError:
    pass

from . import market_hours  # noqa: E402
from .model_store import ModelStore  # noqa: E402

MODEL_PATH_ENV = "APPLE_NEXT2H_MODEL"
# The first symbol the notebook fitted, and the default pack (`apple_models.NEXT2H_TICKERS`).
DEFAULT_TICKER = "AMD"
TZ = "America/New_York"
PACK_LAYOUT = 1

# --- the question (next2h.config) ---------------------------------------------------

SESSION_MINUTES = 390
HORIZON = 120                       # bars m+1 .. m+120
FIRST_DECISION = 4                  # the 09:34 bar's close
LAST_DECISION = SESSION_MINUTES - 1 - HORIZON   # 269: the 13:59 bar's close, the window ends at 16:00
ADR_WINDOW = 14
NORM_SESSIONS = 20                  # rows behind the same-minute norms
NORM_SMOOTH = 5                     # the expected variance, averaged over neighbouring minutes
PACE_CLIP = (0.5, 3.0)
FOMC_MIN_PRIOR = 3                  # FOMC sessions before the clock is scaled on one
FOMC_RATIO_CLIP = (0.5, 10.0)
PM_START = 4 * 60                   # the pre-market, 04:00 .. 09:29 (clock minutes)
MARKET_OPEN_MIN = 9 * 60 + 30

# --- the live tape and the history ---------------------------------------------------

L = SIP_DELAY = 15
# Sessions before the day the features read: the 20-session norm of yesterday's volatility,
# shifted twice, reaches 21 back; the ADR 14, the norms 20 -- and the 60-day momentum (MU,
# AAPL) 61, the 60-session range the ADR regime divides by (AAPL) 60.
MIN_PRIOR_SESSIONS = 22
MOM_60D_SESSIONS = 61
LONG_WINDOW_COLS = {"mom_60d", "adr_regime"}
# Asked for, in calendar days: the sessions above and the option contracts' 120-day windows
# (the option row's strike band), as GoodMoments asks -- one cache serves both.
HISTORY_CALENDAR_DAYS = 130
# An FOMC session after the notebook's data is measured from this much history before it.
FOMC_REACH_DAYS = 45

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "next2h"
CACHE_LAYOUT = 2                    # 2: the pre-market bars carry their volume

# --- what the shipped models read --------------------------------------------------------

# The stock's own (AMD's high reads nine of them, MU's low six, GOOG's low ten, AAPL's low eight),
# then the market's and the sector's move today; the peer's correlation and gap (`peer_cols`) are
# the pack's own peer's.
FEATURE_COLS = [
    "vol_clock", "n_actions_7d", "rv_sess", "rel_vol", "d_call_wall_s", "gex_1m", "d_low", "y_rv",
    "pm_range", "sig_fwd", "mom_1d", "mom_60d", "iv_adr", "pm_vol_rel",
    "rv_1h", "range_sofar", "d_y_open", "d_gamma_flip", "gex_15m", "pc_volume",
    "qqq_mom_today", "smh_mom_today",
    "adr_regime", "y_range", "d_sma_c28",
]
# The daily statistic (`daily_row`) behind each feature that is one, checked before a session.
DAILY_KEYS = {"mom_1d": "mom_1d", "mom_60d": "mom_60d", "adr_regime": "adr_regime",
              "y_range": "y_range", "d_sma_c28": "sma_c28"}
CONTEXT_COLS = {"qqq_mom_today": "QQQ", "smh_mom_today": "SMH"}
OPTION_COLS = {"d_call_wall_s", "gex_1m", "iv_adr", "d_gamma_flip", "gex_15m", "pc_volume"}
ANALYST_COLS = {"n_actions_7d"}
PREMARKET_COLS = {"pm_range", "pm_vol_rel"}


def peer_col(peer: "str | None") -> "str | None":
    """The peer's correlation column (`build_grid`'s `corr_<peer>`)."""
    return f"corr_{peer.lower()}" if peer else None


def peer_gap_col(peer: "str | None") -> "str | None":
    """The peer's opening-gap column (`build_grid`'s `<peer>_gap`)."""
    return f"{peer.lower()}_gap" if peer else None


def peer_cols(peer: "str | None") -> "list[str]":
    """The peer features mirrored here: its correlation and its gap."""
    return [peer_col(peer), peer_gap_col(peer)] if peer else []


def mirrored(peer: "str | None" = None) -> "list[str]":
    """Every feature a pack with this peer may read."""
    return FEATURE_COLS + peer_cols(peer)


# --- the saved pack -------------------------------------------------------------------------

_STORE = ModelStore(
    env_key=MODEL_PATH_ENV,
    filename="next2h_{ticker}.json",
    build=lambda path: _build_bundle(path),
    default_ticker=DEFAULT_TICKER,
)

model_path = _STORE.path


def _xgb_model(spec: dict) -> "dict | None":
    """An exported XGBoost booster's arrays, ready to walk, or None when malformed."""
    try:
        trees = []
        for t in spec["trees"]:
            left = np.asarray(t["left_children"], dtype=np.int64)
            right = np.asarray(t["right_children"], dtype=np.int64)
            feat = np.asarray(t["split_indices"], dtype=np.int64)
            # Written as float32 values, read back to the same float32 (shortest round trip).
            cond = np.asarray(t["split_conditions"], dtype=np.float64).astype(np.float32)
            dleft = np.asarray(t["default_left"], dtype=bool)
            if not (len(left) == len(right) == len(feat) == len(cond) == len(dleft) > 0):
                return None
            trees.append((left, right, feat, cond, dleft))
        return {"base": np.float32(spec["base_score"]), "trees": trees,
                "features": list(spec.get("feature_names") or [])}
    except (KeyError, TypeError, ValueError):
        return None


def walk_xgb(model: dict, X) -> np.ndarray:
    """XGBoost's prediction, from the exported trees: on float32 features, a row goes left when
    its value is below the split (a missing one to the default side), and the leaves are added in
    tree order onto the base score, in float32 -- the export checks this reproduces XGBoost's own
    predictions bit for bit on every row of the notebook's panel."""
    X = np.asarray(X, dtype=np.float32)
    out = np.full(len(X), model["base"], dtype=np.float32)
    rows = np.arange(len(X))
    for left, right, feat, cond, dleft in model["trees"]:
        node = np.zeros(len(X), dtype=np.int64)
        while True:
            inner = left[node] != -1
            if not inner.any():
                break
            nd = node[inner]
            x = X[rows[inner], feat[nd]]
            go_left = np.where(np.isnan(x), dleft[nd], x < cond[nd])
            node[inner] = np.where(go_left, left[nd], right[nd])
        out = out + cond[node]
    return out


def splits_on(side: dict) -> "list[str]":
    """The features a side's trees split on, in its features' order: a LightGBM booster's with a
    split in its first `n_trees` trees, an XGBoost export's named by an inner node; none for the
    clock alone. A feature the trees never split on cannot move a forecast."""
    feats = side["features"]
    if side.get("library") == "lgb":
        counts = side["booster"].feature_importance("split", iteration=side["n_trees"])
        return [f for f, n in zip(feats, counts) if n > 0]
    if side.get("library") == "xgb":
        used = {int(i) for left, _, feat, _, _ in side["xgb"]["trees"] for i in feat[left != -1]}
        return [f for i, f in enumerate(feats) if i in used]
    return []


def _side(spec: dict, allowed: "list[str] | None" = None) -> "dict | None":
    """One side of the pack as the forecast reads it, or None when its trees split on a feature
    this module does not compute, or do not load (LightGBM not installed, a broken export) or name
    other features, or the pack's own `splits_on` (written by the export) disagrees."""
    feats = list(spec.get("features") or [])
    if spec.get("scale") != "vol_clock":
        return None
    library = spec.get("library") or ("lgb" if spec.get("booster") else None)
    booster = xgb = None
    if feats:
        if library == "lgb":
            try:
                import lightgbm as lgb

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    booster = lgb.Booster(model_str=spec["booster"])
            except Exception:  # noqa: BLE001 -- no LightGBM or a broken string: an unavailable model
                return None
            if list(booster.feature_name()) != feats:
                return None
        elif library == "xgb":
            xgb = _xgb_model(spec.get("xgb") or {})
            if xgb is None or xgb["features"] != feats:
                return None
        else:
            return None
    side = {
        "features": feats,
        "k": float(spec["k"]),
        "g_floor": float(spec.get("g_floor", 1e-3)),
        "library": library if feats else None,
        "n_trees": int(spec.get("n_trees") or 0),
        "booster": booster,
        "xgb": xgb,
        "meta": dict(spec.get("meta") or {}),
    }
    side["splits_on"] = splits_on(side)
    if set(side["splits_on"]) - set(allowed or FEATURE_COLS):
        return None
    if "splits_on" in spec and list(spec["splits_on"]) != side["splits_on"]:
        return None
    return side


def _build_bundle(path: Path) -> "dict | None":
    """The pack as a bundle, or None when it cannot be assembled: a missing file, a LightGBM side
    without LightGBM installed, a pack of another layout or question, a side reading a feature not
    mirrored here."""
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    if raw.get("kind") != "next2h" or raw.get("layout") != PACK_LAYOUT:
        return None
    if (raw.get("horizon"), raw.get("first_decision"), raw.get("last_decision")) != (
        HORIZON, FIRST_DECISION, LAST_DECISION
    ):
        return None
    peer = str(raw.get("peer") or "").upper() or None
    allowed = mirrored(peer)
    high, low = _side(raw.get("high") or {}, allowed), _side(raw.get("low") or {}, allowed)
    if high is None or low is None:
        return None
    read = set(high["splits_on"]) | set(low["splits_on"]) | {"vol_clock"}
    fomc = raw.get("fomc") or {}
    window = (high["meta"].get("trained_on") or [None, None])[-1]
    peer_read = [c for c in peer_cols(peer) if c in read]
    return {
        "kind": "next2h",
        "high": high,
        "low": low,
        "reads": [c for c in allowed if c in read],
        "rules": dict(raw.get("rules") or {}),
        "test": dict(raw.get("test") or {}),
        "fomc_days": pd.DatetimeIndex(pd.to_datetime(fomc.get("days") or [])).as_unit("ns"),
        "fomc_rows": np.array(
            [[np.nan if x is None else float(x) for x in row] for row in fomc.get("ratio") or []],
            dtype=float,
        ).reshape(-1, SESSION_MINUTES),
        "fomc_through": pd.Timestamp(fomc.get("data_end") or "1970-01-01"),
        "check": raw.get("check") or {},
        "reads_options": bool(read & OPTION_COLS),
        "option_keys": ("call_wall",) if "d_call_wall_s" in read else (),
        "reads_analysts": bool(read & ANALYST_COLS),
        "reads_premarket": bool(read & PREMARKET_COLS),
        "reads_pm_volume": "pm_vol_rel" in read,
        "peer": peer if peer_read else None,
        "reads_peer_corr": peer_col(peer) in peer_read,
        "reads_peer_gap": peer_gap_col(peer) in peer_read,
        "context": tuple(sym for col, sym in CONTEXT_COLS.items() if col in read),
        "min_prior": MOM_60D_SESSIONS if read & LONG_WINDOW_COLS else MIN_PRIOR_SESSIONS,
        "trained_at": f"through {window}" if window else None,
        "created": raw.get("created"),
        "path": str(path),
        "ticker": str(raw.get("ticker") or "").upper() or None,
    }


load_bundle = _STORE.load
reset_bundle_cache = _STORE.reset


def unavailable_reason(ticker: str = DEFAULT_TICKER) -> str:
    """Why the pack cannot be had, in terms a user can act on."""
    path = model_path(ticker)
    if not path.exists():
        return (
            f"No Next2h pack at {path}. Write it with "
            "FinNotebooks/Next2h/scripts/export_app_model.py (NEXT2H_TICKER for another stock)."
        )
    return (
        f"The Next2h pack at {path} could not be read, is of another layout, or reads a "
        "feature this app does not compute (or its trees are LightGBM's and LightGBM is not "
        "installed)."
    )


def _gm():
    from . import goodmoments_model

    return goodmoments_model


def _tapes():
    from . import minute_tapes

    return minute_tapes


# --- features (mirrors next2h.features) -----------------------------------------------


def _past_sum(cum: np.ndarray, k: int) -> np.ndarray:
    """From a running sum along minutes: the sum over the last k bars (from the open when
    fewer) -- `features._past_sum` on one session."""
    out = cum.copy()
    out[k:] = cum[k:] - cum[:-k]
    return out


def _r2_row(tape) -> np.ndarray:
    """A session's squared 1-minute returns, the first from the open (`_intraday`'s r)."""
    c, o = tape.close, tape.open
    return np.log(c / np.concatenate([o[:1], c[:-1]])) ** 2


def norm_rows(minutes: pd.DataFrame, report: pd.DataFrame, before: pd.Timestamp,
              rows: int = NORM_SESSIONS) -> "tuple[np.ndarray, np.ndarray, int]":
    """The squared returns and running volumes of the `rows` sessions before `before`, one row
    each, NaN for a session the notebook does not keep (a half day, a broken one): what the
    same-minute norms average. Also how many of them are kept."""
    days = [d for d in report.index if d < before][-rows:]
    r2 = np.full((len(days), SESSION_MINUTES), np.nan)
    cum_vol = np.full((len(days), SESSION_MINUTES), np.nan)
    n_kept = 0
    for i, day in enumerate(days):
        if not bool(report.at[day, "kept"]):
            continue
        tape = _gm()._tape_of(minutes, day)
        r2[i] = _r2_row(tape)
        cum_vol[i] = np.nancumsum(tape.volume)
        n_kept += 1
    return r2, cum_vol, n_kept


def _rolling_last(stack: np.ndarray) -> np.ndarray:
    """`_minute_norm`'s row for the session after `stack`'s: the mean of the same minute over its
    rows, NaN with fewer than half of NORM_SESSIONS values (`rolling(20, min_periods=10)`)."""
    wide = pd.DataFrame(np.vstack([stack, np.full(SESSION_MINUTES, np.nan)]))
    return wide.rolling(NORM_SESSIONS, min_periods=NORM_SESSIONS // 2).mean().shift(1).iloc[-1].to_numpy(float)


def minute_norms(minutes: pd.DataFrame, report: pd.DataFrame, day: pd.Timestamp) -> "dict[str, np.ndarray]":
    """The day's same-minute norms: `ev`, each minute's expected squared return (the mean over
    the 20 rows before the day, averaged over 5 neighbouring minutes), and `cum_vol`, the running
    volume's (not smoothed)."""
    r2, cum_vol, _ = norm_rows(minutes, report, day)
    ev = _rolling_last(r2)
    ev = pd.Series(ev).rolling(NORM_SMOOTH, center=True, min_periods=1).mean().to_numpy(float)
    return {"ev": ev, "cum_vol": _rolling_last(cum_vol)}


def _with_day(daily: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """The candles before `day` and an empty row for it, as the notebook's grid holds them."""
    return pd.concat([daily[daily.index < day], pd.DataFrame(index=pd.DatetimeIndex([day], name="date"))])


def daily_row(daily: pd.DataFrame, day: pd.Timestamp) -> "dict[str, float]":
    """What the features read of the sessions before `day` (`build_grid`'s daily columns): the
    ADR, yesterday's realised volatility over its 20-session norm, the 20-session mean dollar
    volume gamma is scaled by, yesterday's and the last 60 sessions' moves (in ADRs, the 60-day
    one over sqrt(60)), yesterday's open, the ADR over the 60-session mean range (`adr_regime`),
    yesterday's range in ADRs (`y_range`) and the 28-session mean close (`d_sma_c28`'s
    reference). `daily` is every session's candle, half days included."""
    d = _with_day(daily, day)
    lr = np.log(d["high"] / d["low"])
    adr = lr.rolling(ADR_WINDOW).mean().shift(1)
    y_rv = d["rv"].shift(1) / d["rv"].rolling(NORM_SESSIONS).mean().shift(2)
    adv = (d["volume"] * d["vwap"]).rolling(NORM_SESSIONS).mean().shift(1)
    dc = d["close"]
    mom_1d = np.log(dc.shift(1) / dc.shift(2)) / adr
    mom_60d = np.log(dc.shift(1) / dc.shift(61)) / (adr * np.sqrt(60))
    adr_regime = adr / lr.rolling(60).mean().shift(1)
    y_range = lr.shift(1) / adr
    sma_c28 = dc.rolling(28).mean().shift(1)
    return {"adr": float(adr.iloc[-1]), "y_rv": float(y_rv.iloc[-1]), "adv_dollar": float(adv.iloc[-1]),
            "mom_1d": float(mom_1d.iloc[-1]), "mom_60d": float(mom_60d.iloc[-1]),
            "y_open": float(d["open"].shift(1).iloc[-1]),
            "adr_regime": float(adr_regime.iloc[-1]), "y_range": float(y_range.iloc[-1]),
            "sma_c28": float(sma_c28.iloc[-1])}


def peer_corr(daily: pd.DataFrame, peer_daily: pd.DataFrame, day: pd.Timestamp) -> float:
    """The 20-session correlation of the stock's and the peer's daily log returns, as of the
    close before `day` (`build_grid`'s `corr_<peer>`: the peer's candles on the stock's sessions)."""
    d = _with_day(daily, day)
    peer_close = peer_daily["close"].reindex(d.index)
    corr = np.log(d["close"]).diff().rolling(NORM_SESSIONS).corr(np.log(peer_close).diff()).shift(1)
    return float(corr.iloc[-1])


def peer_row(daily: pd.DataFrame, peer_daily: pd.DataFrame, day: pd.Timestamp) -> "dict[str, float]":
    """What the peer's gap reads of the sessions before `day`: the peer's own ADR and its last
    close, from its candles on the stock's sessions (`build_grid`'s `p_daily`, reindexed onto
    them, so a session the peer missed is a missing row)."""
    d = _with_day(daily, day)
    p = peer_daily.reindex(d.index)
    adr = np.log(p["high"] / p["low"]).rolling(ADR_WINDOW).mean().shift(1)
    return {"adr": float(adr.iloc[-1]), "y_close": float(p["close"].shift(1).iloc[-1])}


def peer_gap(s_open: np.ndarray, prow: dict) -> np.ndarray:
    """The peer's opening gap in its own ADRs (`build_grid`'s `<peer>_gap`), per minute as its
    open is known at the bar's close (`goodmoments_model.session_stats`' `s_open`)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(np.asarray(s_open, dtype=float) / prow["y_close"]) / prow["adr"]


def gamma_flip(position: dict) -> float:
    """The price where last night's dealer gamma changes sign nearest the spot, linear between
    the two grid points around the crossing, NaN when it never does (GoodMoments'
    `options.positioning`'s `gamma_flip`, read off the row's `gex` grid)."""
    gex = np.asarray(position["gex"], dtype=float)
    grid = _gm().GEX_GRID
    cross = np.where(np.diff(np.sign(gex)) != 0)[0]
    if not len(cross):
        return float("nan")
    i = cross[np.argmin(np.abs(grid[cross]))]
    x = grid[i] - gex[i] * (grid[i + 1] - grid[i]) / (gex[i + 1] - gex[i])
    return float(position["spot"] * np.exp(x))


def pm_volume_norm(volumes: "list[float]") -> float:
    """The pre-market volume's norm: the mean of the 20 sessions' before the day, NaN with fewer
    than 10 of them (`rolling(20, min_periods=10).mean().shift(1)`). `volumes` are the sessions'
    SIP pre-market volumes, oldest first, NaN for one with no pre-market bars."""
    last = np.asarray(volumes, dtype=float)[-NORM_SESSIONS:]
    frame = pd.Series(np.append(last, np.nan))
    return float(frame.rolling(NORM_SESSIONS, min_periods=NORM_SESSIONS // 2).mean().shift(1).iloc[-1])


def premarket_volume(sip: pd.DataFrame, iex: "pd.DataFrame | None", k: float, seam: int = L) -> np.ndarray:
    """Per bar t of the session, the pre-market's volume as known at its close: SIP's bars through
    bar t - seam, IEX's after them times k (IEX's volume on SIP's scale); seam 0 is SIP's whole."""
    t = np.arange(SESSION_MINUTES)
    out = np.full(SESSION_MINUTES, np.nan)

    def total(frame, keep):
        if frame is None or not len(frame):
            return 0.0, False
        part = frame[keep(frame["bar"].to_numpy())]
        return float(part["volume"].sum()), bool(len(part))

    for cut in sorted(set(np.minimum(t - seam, -1))):
        s_vol, s_any = total(sip, lambda b: b <= cut)
        i_vol, i_any = total(iex, lambda b: (b > cut) & (b <= -1)) if cut < -1 else (0.0, False)
        at = np.minimum(t - seam, -1) == cut
        if s_any or i_any:
            out[at] = s_vol + (i_vol * k if i_any else 0.0)
    return out


def context_mom_today(stats: dict, ev: np.ndarray) -> np.ndarray:
    """A context symbol's move since its open in units of the variance its minutes usually carry
    so far (`_intraday`'s `mom_today`), from its session stats (`goodmoments_model.session_stats`)
    and its same-minute expected variance over the stock's kept sessions."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(stats["c"] / stats["s_open"]) / np.sqrt(np.cumsum(ev))


def fomc_row(minutes: pd.DataFrame, report: pd.DataFrame, day: pd.Timestamp) -> "np.ndarray | None":
    """One kept FOMC session's realised over expected variance per minute (`build_grid`'s
    `ratio` row), or None for a session the notebook does not keep."""
    if day not in report.index or not bool(report.at[day, "kept"]):
        return None
    ev = minute_norms(minutes, report, day)["ev"]
    return _r2_row(_gm()._tape_of(minutes, day)) / ev


def fomc_ratio(rows: np.ndarray) -> "np.ndarray | None":
    """The scaling of an FOMC day's expected variance per minute, from the rows of the FOMC
    sessions before it: their mean (an expanding mean skips missing values), smoothed over 5
    minutes, clipped to 0.5-10, 1 where there is none. None -- no scaling -- with fewer than
    three sessions behind it."""
    rows = np.asarray(rows, dtype=float).reshape(-1, SESSION_MINUTES)
    if not len(rows) or int(np.isfinite(rows).sum(axis=0).max()) < FOMC_MIN_PRIOR:
        return None
    frame = pd.DataFrame(rows)
    mean = frame.expanding(min_periods=1).mean().iloc[-1]
    smooth = mean.rolling(NORM_SMOOTH, center=True, min_periods=1).mean()
    return smooth.clip(*FOMC_RATIO_CLIP).fillna(1.0).to_numpy(float)


def premarket_extremes(sip: pd.DataFrame, iex: "pd.DataFrame | None", seam: int = L
                       ) -> "tuple[np.ndarray, np.ndarray]":
    """Per bar t of the session, the pre-market's high and low as known at its close: SIP's bars
    through bar t - seam, IEX's after them (bar -1 is 09:29). `sip` and `iex` carry `bar` (minutes
    from 09:30, negative before it), `high` and `low`; seam 0 is SIP's whole pre-market."""
    t = np.arange(SESSION_MINUTES)
    hi, lo = np.full(SESSION_MINUTES, np.nan), np.full(SESSION_MINUTES, np.nan)

    def extremes(frame, keep):
        if frame is None or not len(frame):
            return np.nan, np.nan
        part = frame[keep(frame["bar"].to_numpy())]
        if not len(part):
            return np.nan, np.nan
        return float(part["high"].max()), float(part["low"].min())

    for cut in sorted(set(np.minimum(t - seam, -1))):
        s_hi, s_lo = extremes(sip, lambda b: b <= cut)
        i_hi, i_lo = extremes(iex, lambda b: (b > cut) & (b <= -1)) if cut < -1 else (np.nan, np.nan)
        at = np.minimum(t - seam, -1) == cut
        hi[at] = np.fmax(s_hi, i_hi)
        lo[at] = np.fmin(s_lo, i_lo)
    return hi, lo


def bar_close_times(day: pd.Timestamp, minutes: np.ndarray) -> pd.Series:
    """Each bar's close, exchange-local."""
    return _gm().bar_close_times(day, minutes)


def session_features(
    sip,
    iex,
    day: pd.Timestamp,
    drow: dict,
    norms: "dict[str, np.ndarray]",
    ratio: "np.ndarray | None",
    position: "dict | None",
    events: "pd.DataFrame | None",
    pm: "tuple[np.ndarray, np.ndarray] | None",
    k: float = float("nan"),
    seam: int = L,
    extra: "dict | None" = None,
) -> pd.DataFrame:
    """Every minute's features of one session, 390 rows in float64 (`model_input` casts them as
    the panel stores them).

    `sip` and `iex` are `goodmoments_model.Tape`s, `drow` the day's `daily_row`, `norms` its
    `minute_norms`, `ratio` today's FOMC scaling (None on any other day), `position` last night's
    option row (None: the option columns NaN), `events` the analyst table (None: NaN) and `pm`
    the pre-market's `premarket_extremes` (None: NaN). `extra` are columns made from other
    tapes, per minute or for the day -- `pm_vol_rel`, `corr_<peer>`, `<peer>_gap`,
    `qqq_mom_today`, `smh_mom_today` -- written as given."""
    n = SESSION_MINUTES
    minute = np.arange(n)
    adr = float(drow["adr"])
    s = _gm().session_stats(sip, iex, k, 1.0, seam)
    c = s["c"]
    ev = norms["ev"]

    f = pd.DataFrame(index=pd.Index(minute, name="minute"))
    f["price"] = c
    f["adr"] = adr
    with np.errstate(invalid="ignore", divide="ignore"):
        cum_ev = np.cumsum(ev)
        f["rv_sess"] = np.sqrt(s["cum_var"] / cum_ev)
        f["rv_1h"] = np.sqrt(s["var_60"] / _past_sum(cum_ev, 60))
        cum_fwd = np.cumsum(ev * ratio) if ratio is not None else cum_ev
        exp_fwd = np.full(n, np.nan)
        exp_fwd[: n - HORIZON] = cum_fwd[HORIZON:] - cum_fwd[: n - HORIZON]
        f["sig_fwd"] = np.sqrt(exp_fwd) / adr
        f["y_rv"] = float(drow["y_rv"])
        pace = np.clip(np.cbrt(f["rv_sess"] * f["rv_1h"] * f["y_rv"]), *PACE_CLIP)
        f["vol_clock"] = f["sig_fwd"] * pace
        f["d_low"] = np.log(c / s["lo"]) / adr
        f["range_sofar"] = np.log(s["hi"] / s["lo"]) / adr
        f["d_y_open"] = np.log(c / float(drow.get("y_open", np.nan))) / adr
        f["rel_vol"] = s["cum_vol"] / norms["cum_vol"]
        f["mom_1d"] = float(drow.get("mom_1d", np.nan))
        f["mom_60d"] = float(drow.get("mom_60d", np.nan))
        f["adr_regime"] = float(drow.get("adr_regime", np.nan))
        f["y_range"] = float(drow.get("y_range", np.nan))
        f["d_sma_c28"] = np.log(c / float(drow.get("sma_c28", np.nan))) / adr

        if position is not None:
            f["d_call_wall"] = np.log(c / float(position.get("call_wall", np.nan))) / adr
            grid = np.asarray(position["gex"], dtype=float)
            gex_grid = _gm().GEX_GRID
            g0, dg = gex_grid[0], gex_grid[1] - gex_grid[0]
            x = np.clip((np.log(c / position["spot"]) - g0) / dg, 0, len(gex_grid) - 1 - 1e-9)
            i = np.nan_to_num(np.floor(x)).astype(int)
            gex = (grid[i] * (1 - (x - i)) + grid[i + 1] * (x - i)) / float(drow["adv_dollar"])
            f["gex_1m"] = gex
            # the mean of the last 15 bars' (from the open when fewer), `build_grid`'s nancumsum
            f["gex_15m"] = _past_sum(np.nancumsum(gex), 15) / np.minimum(minute + 1, 15)
            f["d_gamma_flip"] = np.log(c / gamma_flip(position)) / adr
            f["pc_volume"] = np.log(float(position.get("pc_volume", np.nan)))
            f["iv_adr"] = float(position.get("iv_30d", np.nan)) / np.sqrt(252) / adr
        else:
            f["d_call_wall"] = f["gex_1m"] = f["gex_15m"] = f["d_gamma_flip"] = np.nan
            f["pc_volume"] = f["iv_adr"] = np.nan
        f["d_call_wall_s"] = f["d_call_wall"] / f["vol_clock"]

        if events is not None and len(events):
            f["n_actions_7d"] = _gm().analyst_counts(bar_close_times(day, minute), events)["n_actions_7d"]
        else:
            f["n_actions_7d"] = np.nan
        if pm is not None:
            f["pm_range"] = np.log(pm[0] / pm[1]) / adr
        else:
            f["pm_range"] = np.nan
        for col, value in (extra or {}).items():
            f[col] = value
    return f.replace([np.inf, -np.inf], np.nan)


def model_input(frame: pd.DataFrame, cols: "list[str] | None" = None) -> pd.DataFrame:
    """The features as the notebook's panel stores them, and its trees were fitted on: float32.
    `cols` are the ones wanted (default: every mirrored one `frame` has, a peer's included)."""
    if cols is None:
        cols = [c for c in frame.columns
                if c in FEATURE_COLS or str(c).startswith("corr_") or str(c).endswith("_gap")]
    return frame[list(cols)].astype("float32")


def _tree_input(side: dict, X: pd.DataFrame) -> pd.DataFrame:
    """The booster's columns in its order: the features its trees split on from `X`, every other
    one missing (a whole-pool model's 79 unread features: AAPL's low)."""
    used = set(side.get("splits_on", side["features"]))
    return pd.DataFrame(
        {c: X[c].to_numpy() if c in used else np.full(len(X), np.nan, dtype=np.float32)
         for c in side["features"]},
        index=X.index,
    ).astype("float32")


def predict_side(side: dict, X: pd.DataFrame) -> np.ndarray:
    """One side's forecast in ADRs: `k * vol_clock * clip(trees, floor)` on float32 features --
    `VolClockModel.predict`'s arithmetic, operand for operand (XGBoost's trees answer in float32,
    and so then does the product, as in the notebook)."""
    g = np.ones(len(X))
    if side.get("library") == "lgb":
        g = side["booster"].predict(_tree_input(side, X), num_iteration=side["n_trees"])
    elif side.get("library") == "xgb":
        g = walk_xgb(side["xgb"], _tree_input(side, X).to_numpy())
    return side["k"] * X["vol_clock"].to_numpy() * np.clip(g, side["g_floor"], None)


def forecast_frame(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Both forecasts of the rows of `frame`: `up` and `dn` in ADRs, `U` and `D` the room up and
    down in log price (`trading.room`: times the ADR as the panel stores it), the forecast high
    and low in dollars from the bar's price, and the ratio the rule reads."""
    reads = bundle.get("reads") or ["vol_clock", *bundle["high"]["splits_on"], *bundle["low"]["splits_on"]]
    X = model_input(frame, list(dict.fromkeys(["vol_clock", *reads])))
    out = pd.DataFrame(index=frame.index)
    out["price"] = frame["price"]
    adr32 = frame["adr"].astype("float32").to_numpy()
    out["adr"] = adr32.astype(float)
    out["vol_clock"] = X["vol_clock"].astype(float)
    out["up"] = predict_side(bundle["high"], X)
    out["dn"] = predict_side(bundle["low"], X)
    out["U"] = out["up"].to_numpy() * adr32
    out["D"] = out["dn"].to_numpy() * adr32
    out["pred_high"] = out["price"] * np.exp(out["U"])
    out["pred_low"] = out["price"] * np.exp(-out["D"])
    with np.errstate(invalid="ignore", divide="ignore"):
        out["ratio"] = out["U"] / out["D"]
    return out


# --- the pre-market tape ------------------------------------------------------------------------



def _premarket_path(symbol: str) -> Path:
    return CACHE_DIR / f"{symbol.upper()}_premarket.json"


def _read_json(path: Path) -> "dict | None":
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write_json(path: Path, payload: dict) -> None:
    cache_files.publish_json(path, payload)


def _bar_time(day: date, bar: int) -> datetime:
    """The exchange-local timestamp of bar `bar` (0 = 09:30, negative before) on `day`."""
    return datetime(day.year, day.month, day.day, 9, 30, tzinfo=market_hours.MARKET_TZ) + timedelta(
        minutes=int(bar)
    )


PM_COLS = ["bar", "high", "low", "volume"]


def _pm_frame(bars: "list[dict]", day: date) -> pd.DataFrame:
    """Alpaca bars -> the pre-market's `bar`, `high`, `low`, `volume` (04:00 .. 09:29 of `day`)."""
    if not bars:
        return pd.DataFrame(columns=PM_COLS)
    stamps = pd.to_datetime([b["t"] for b in bars], utc=True, format="ISO8601").tz_convert(TZ)
    clock_min = stamps.hour * 60 + stamps.minute
    frame = pd.DataFrame({
        "bar": np.asarray(clock_min - MARKET_OPEN_MIN, dtype=int),
        "high": [float(b["h"]) for b in bars],
        "low": [float(b["l"]) for b in bars],
        "volume": [float(b.get("v") or 0.0) for b in bars],
    })
    keep = (stamps.date == day) & (clock_min >= PM_START) & (clock_min < MARKET_OPEN_MIN)
    return frame[np.asarray(keep)].drop_duplicates("bar", keep="last").sort_values("bar").reset_index(drop=True)


def _fetch_premarket(symbol: str, day: date, sip_through: int, key: str, secret: str
                     ) -> "tuple[pd.DataFrame, pd.DataFrame]":
    """SIP's pre-market bars through bar `sip_through` and IEX's whole, straight from Alpaca."""
    from .rest import fetch_bars_range

    start = _bar_time(day, PM_START - MARKET_OPEN_MIN)
    sip = _pm_frame(fetch_bars_range(symbol, "1Min", start, _bar_time(day, sip_through), key, secret,
                                     feed="sip", adjustment="split"), day) if sip_through >= PM_START - MARKET_OPEN_MIN else None
    iex = _pm_frame(fetch_bars_range(symbol, "1Min", start, _bar_time(day, -1), key, secret,
                                     feed="iex", adjustment="split"), day)
    return (sip if sip is not None else pd.DataFrame(columns=PM_COLS)), iex


def premarket_bars(symbol: str, day: pd.Timestamp, through: int, key: "str | None", secret: "str | None",
                   live: bool) -> "tuple[pd.DataFrame, pd.DataFrame, bool]":
    """Today's or a past session's pre-market bars, SIP and IEX, and whether SIP's are complete.
    A past session's are read once and cached; live, SIP's reach bar `through - 15` (the
    basic plan's delay), so they are fetched again until they reach 09:29."""
    symbol = symbol.upper()
    iso = f"{pd.Timestamp(day):%Y-%m-%d}"
    if live:
        key, secret = _tapes().credentials(key, secret)
        sip_through = min(int(through) - L, -1)
        sip, iex = _fetch_premarket(symbol, pd.Timestamp(day).date(), sip_through, key, secret)
        return sip, iex, sip_through >= -1

    path = _premarket_path(symbol)
    with cache_files.locked(path):
        cache = _read_json(path) or {}
        if cache.get("layout") != CACHE_LAYOUT:
            cache = {"layout": CACHE_LAYOUT, "days": {}}
        found = cache["days"].get(iso)
        if found is not None:
            return (pd.DataFrame(found["sip"], columns=PM_COLS),
                    pd.DataFrame(found["iex"], columns=PM_COLS), True)
        key, secret = _tapes().credentials(key, secret)
        sip, iex = _fetch_premarket(symbol, pd.Timestamp(day).date(), -1, key, secret)
        cache["days"][iso] = {"sip": sip.to_numpy().tolist(), "iex": iex.to_numpy().tolist()}
        _write_json(path, cache)
        return sip, iex, True



# --- the FOMC sessions after the notebook's data ----------------------------------------------

_fomc_lock = threading.Lock()


# The FOMC statements the shock calendar (`event_days.CALENDAR_PATH`, the notebook's copy) does not
# list yet: it ends with the notebook's traded week. The Fed's published 2026 schedule; the calendar
# file is left alone because tuning fingerprints it.
FOMC_AFTER_CALENDAR = ("2026-10-28", "2026-12-09")


def fomc_dates() -> pd.DatetimeIndex:
    """The FOMC statement days: the calendar's `fomc` rows known before the open (the notebook's)
    plus `FOMC_AFTER_CALENDAR`."""
    from .event_days import CALENDAR_PATH

    try:
        cal = pd.read_csv(CALENDAR_PATH, parse_dates=["date"])
        cal["known_before_open"] = cal["known_before_open"].astype(str).str.lower().eq("true")
        rows = cal[cal["scope"].isin(["ALL"]) & cal["category"].isin(["fomc"]) & cal["known_before_open"]]
        listed = list(rows["date"].dt.strftime("%Y-%m-%d"))
    except (OSError, ValueError, KeyError):
        listed = []
    days = sorted(set(listed) | set(FOMC_AFTER_CALENDAR))
    return pd.DatetimeIndex(pd.to_datetime(days), name="date").as_unit("ns")


def _fomc_path(symbol: str) -> Path:
    return CACHE_DIR / f"{symbol.upper()}_fomc.json"


def fomc_rows_before(bundle: dict, symbol: str, day: pd.Timestamp, key: "str | None",
                     secret: "str | None") -> np.ndarray:
    """The ratio rows of every kept FOMC session before `day`: the pack's, through the notebook's
    data, then each later one measured from the SIP history once and cached."""
    days = bundle["fomc_days"]
    rows = [r for d, r in zip(days, bundle["fomc_rows"]) if d < day]
    later = [d for d in fomc_dates() if bundle["fomc_through"] < d < day]
    if later:
        symbol = symbol.upper()
        with _fomc_lock, cache_files.locked(_fomc_path(symbol)):
            cache = _read_json(_fomc_path(symbol)) or {}
            if cache.get("layout") != CACHE_LAYOUT:
                cache = {"layout": CACHE_LAYOUT, "rows": {}}
            missing = [d for d in later if f"{d:%Y-%m-%d}" not in cache["rows"]]
            for d in missing:
                raw = _tapes().raw_history(symbol, (d - pd.Timedelta(days=FOMC_REACH_DAYS)).date(),
                                        (d + pd.Timedelta(days=1)).date(), key, secret)
                minutes, report = _gm().clean_sessions(raw["sip"])
                row = fomc_row(minutes, report, pd.Timestamp(d).as_unit("ns"))
                cache["rows"][f"{d:%Y-%m-%d}"] = (
                    None if row is None else [None if not np.isfinite(x) else float(x) for x in row]
                )
            if missing:
                _write_json(_fomc_path(symbol), cache)
        for d in later:
            row = cache["rows"].get(f"{d:%Y-%m-%d}")
            if row is not None:
                rows.append(np.array([np.nan if x is None else x for x in row], dtype=float))
    return np.array(rows, dtype=float).reshape(-1, SESSION_MINUTES)


# --- one session's forecasts ------------------------------------------------------------------


@dataclass
class _Day:
    """What a session's forecasts read from before it, built once per session."""

    day: pd.Timestamp
    prev: pd.Timestamp
    daily: pd.DataFrame
    drow: dict
    norms: dict
    ratio: "np.ndarray | None"
    k: float
    position: "dict | None" = None
    position_problem: str = ""
    position_tried: float = 0.0
    premarket: "tuple | None" = None
    premarket_complete: bool = False
    pm_norm: float = float("nan")
    corr: float = float("nan")
    peer_day: "dict | None" = None      # the peer's ADR and last close (`peer_row`), for its gap
    peer_k: float = float("nan")
    context: "dict[str, dict]" = field(default_factory=dict)
    notes: "list[str]" = field(default_factory=list)


_day_lock = threading.Lock()
_days: "dict[tuple, _Day]" = {}
_DAYS_MAX = 32
_forecast_memo: "dict[tuple, pd.DataFrame]" = {}
_FORECAST_MEMO_MAX = 256
_POSITIONING_RETRY_SEC = 300.0


def _normal_day(session_date) -> pd.Timestamp:
    day = pd.Timestamp(session_date).normalize()
    if day.tzinfo is not None:
        day = day.tz_localize(None)
    return day.as_unit("ns")


def _today_et() -> date:
    return datetime.now(market_hours.MARKET_TZ).date()


def is_half_day(session_date) -> bool:
    return _gm().is_half_day(session_date)


def is_session(session_date) -> bool:
    return _gm().is_session(session_date)


def _session_day(bundle: dict, symbol: str, day: pd.Timestamp, key: "str | None",
                 secret: "str | None") -> _Day:
    memo = (bundle.get("_version", bundle.get("path")), symbol, day)
    with _day_lock:
        found = _days.get(memo)
    if found is not None:
        return found
    before = day.date()
    raw = _tapes().raw_history(symbol, before - timedelta(days=HISTORY_CALENDAR_DAYS), before, key, secret)
    minutes, report, daily = _gm().history_frames(raw["sip"])
    min_prior = int(bundle.get("min_prior") or MIN_PRIOR_SESSIONS)
    if len(daily) < min_prior:
        raise ValueError(
            f"only {len(daily)} SIP sessions of history before {day.date()}; the Next2h "
            f"forecast needs {min_prior}."
        )
    drow = daily_row(daily, day)
    norms = minute_norms(minutes, report, day)
    reads = set(bundle.get("reads") or ())
    wanted = ["adr", "y_rv", "adv_dollar"] + [key for col, key in DAILY_KEYS.items() if col in reads]
    missing = [c for c in wanted if not np.isfinite(drow[c])]
    if missing or not np.isfinite(norms["ev"]).all() or not np.isfinite(norms["cum_vol"]).all():
        raise ValueError(
            f"the history before {day.date()} has gaps ({', '.join(missing) or 'same-minute norms'})."
        )
    ratio = None
    if day in fomc_dates():
        ratio = fomc_ratio(fomc_rows_before(bundle, symbol, day, key, secret))
    built = _Day(day=day, prev=daily.index.max(), daily=daily, drow=drow, norms=norms, ratio=ratio,
                 k=_gm().iex_scale(raw["sip"], raw["iex"], report, day))
    if bundle.get("peer"):
        peer = bundle["peer"]
        peer_raw = _tapes().raw_history(peer, before - timedelta(days=HISTORY_CALENDAR_DAYS), before, key, secret)
        peer_minutes, _ = _gm().clean_sessions(peer_raw["sip"], min_bars=0)
        peer_daily = _gm().daily_candles(peer_minutes)
        if bundle.get("reads_peer_corr", True):
            built.corr = peer_corr(daily, peer_daily, day)
            if not np.isfinite(built.corr):
                raise ValueError(f"{peer}'s history before {day.date()} has gaps: no 20-session correlation.")
        if bundle.get("reads_peer_gap"):
            built.peer_day = peer_row(daily, peer_daily, day)
            if not all(np.isfinite(list(built.peer_day.values()))):
                raise ValueError(f"{peer}'s history before {day.date()} has gaps: no ADR or last close.")
            built.peer_k = _gm().iex_scale(peer_raw["sip"], peer_raw["iex"], report, day)
    for sym in bundle.get("context") or ():
        ctx_raw = _tapes().raw_history(sym, before - timedelta(days=HISTORY_CALENDAR_DAYS), before, key, secret)
        ctx_minutes, _ = _gm().clean_sessions(ctx_raw["sip"], min_bars=0)
        ev = minute_norms(ctx_minutes, report, day)["ev"]
        if not np.isfinite(ev).all():
            raise ValueError(f"{sym}'s history before {day.date()} has gaps (same-minute norms).")
        built.context[sym] = {"ev": ev, "k": _gm().iex_scale(ctx_raw["sip"], ctx_raw["iex"], report, day)}
    if bundle.get("reads_pm_volume"):
        prior = list(daily.index[daily.index < day][-NORM_SESSIONS:])
        built.pm_norm = pm_volume_norm(premarket_history(symbol, prior, key, secret))
        if not np.isfinite(built.pm_norm):
            raise ValueError(f"fewer than 10 of the 20 sessions before {day.date()} have a pre-market.")
    with _day_lock:
        if len(_days) >= _DAYS_MAX:
            _days.clear()
        _days.setdefault(memo, built)
        return _days[memo]


def _positioning(ctx: _Day, bundle: dict, symbol: str, key, secret) -> None:
    """Last night's option row, from GoodMoments' cache or built there; a failure is tried again
    after five minutes, not every bar."""
    if ctx.position is not None:
        return
    if ctx.position_problem and time.monotonic() - ctx.position_tried < _POSITIONING_RETRY_SEC:
        return
    try:
        ctx.position = _gm().positioning(symbol, ctx.prev, ctx.day, ctx.daily,
                                         pd.DatetimeIndex(ctx.daily.index), key, secret,
                                         needs=tuple(bundle.get("option_keys", ("call_wall",))))
        ctx.position_problem = ""
    except Exception as exc:  # noqa: BLE001 -- reported with the forecast that needed it
        ctx.position_problem = str(exc)
        ctx.position_tried = time.monotonic()


def _premarket(ctx: _Day, symbol: str, through: int, live: bool, key, secret) -> "tuple[pd.DataFrame, pd.DataFrame]":
    if ctx.premarket is None or not ctx.premarket_complete:
        sip, iex, complete = premarket_bars(symbol, ctx.day, through, key, secret, live)
        ctx.premarket, ctx.premarket_complete = (sip, iex), complete
    return ctx.premarket


def premarket_history(symbol: str, days: "list[pd.Timestamp]", key, secret) -> "list[float]":
    """SIP's pre-market volume on each of `days` (past sessions: fetched once each, then read
    from the cache), NaN for a day with no pre-market bars."""
    from concurrent.futures import ThreadPoolExecutor

    def one(day):
        sip, _, _ = premarket_bars(symbol, day, LAST_DECISION, key, secret, live=False)
        return float(sip["volume"].sum()) if len(sip) else float("nan")

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(one, days))


def session_forecasts(
    bundle: dict,
    ticker: str,
    session_date,
    through: "int | None" = None,
    key: "str | None" = None,
    secret: "str | None" = None,
    wait: bool = True,
) -> pd.DataFrame:
    """Every decision minute's forecasts of the session through bar `through` (all of 09:34-13:59
    when None or past it), one row per minute (`forecast_frame`'s columns).

    A finished session is read whole from the history cache and memoised, so a SimLab grid
    replaying it pays once; today's is fetched live, SIP through `through - 15` and IEX through
    `through` -- waiting a few seconds for an IEX bar not yet published unless `wait` is off (a
    chart). Raises ValueError when the session cannot be forecast (a half day, too little history,
    no option table or analyst table)."""
    symbol = str(ticker).upper()
    day = _normal_day(session_date)
    if is_half_day(day):
        raise ValueError(
            f"{day.date()} closes at 13:00, and the notebook models full sessions only: there is no "
            "Next2h forecast for it."
        )
    last = LAST_DECISION if through is None else min(int(through), LAST_DECISION)
    if last < FIRST_DECISION:
        raise ValueError("the first forecast is made at the 09:34 bar's close.")
    live = day.date() >= _today_et()
    memo = (bundle.get("_version", bundle.get("path")), symbol, day, last if live else None)
    found = _forecast_memo.get(memo)
    if found is not None:
        return found[found.index <= last].copy()

    ctx = _session_day(bundle, symbol, day, key, secret)
    position = None
    if bundle.get("reads_options", True):
        _positioning(ctx, bundle, symbol, key, secret)
        if ctx.position is None:
            raise ValueError(f"no option positioning for the {ctx.prev.date()} close: {ctx.position_problem}")
        position = ctx.position
    events = None
    if bundle.get("reads_analysts", True):
        as_of = pd.Timestamp(day).tz_localize(TZ) + pd.Timedelta(hours=16)
        events = _gm().analysts(symbol, as_of, live)
    pm = None
    extra: dict = {}
    if bundle.get("reads_premarket", True):
        sip_pm, iex_pm = _premarket(ctx, symbol, last, live, key, secret)
        pm = premarket_extremes(sip_pm, iex_pm, L)
        if bundle.get("reads_pm_volume"):
            extra["pm_vol_rel"] = premarket_volume(sip_pm, iex_pm, ctx.k, L) / ctx.pm_norm
    if bundle.get("peer"):
        peer = bundle["peer"]
        if bundle.get("reads_peer_corr", True):
            extra[peer_col(peer)] = ctx.corr
        if bundle.get("reads_peer_gap"):
            stats = _context_stats(peer, {"k": ctx.peer_k}, day, last, live, key, secret)
            extra[peer_gap_col(peer)] = peer_gap(stats["s_open"], ctx.peer_day)
    for sym, inputs in ctx.context.items():
        extra[f"{sym.lower()}_mom_today"] = context_mom_today(
            _context_stats(sym, inputs, day, last, live, key, secret), inputs["ev"])

    settled = True
    if live:
        raw_sip, raw_iex, settled = _tapes().live_tapes(symbol, day.date(), last, key, secret,
                                                     retries=None if wait else 0)
    else:
        raw = _tapes().raw_history(symbol, day.date(), day.date() + timedelta(days=1), key, secret)
        raw_sip, raw_iex = raw["sip"], raw["iex"]
        if len(raw_sip) < _gm().MIN_SESSION_BARS:
            raise ValueError(
                f"SIP printed {len(raw_sip)} regular-session bars on {day.date()}: not a session the "
                "notebook keeps, so there is no forecast for it."
            )
    iex = _gm().session_tape(raw_iex)
    if iex is None:
        raise ValueError(f"IEX has printed nothing for {symbol} on {day.date()} yet.")
    sip = _gm().session_tape(raw_sip) or iex
    frame = session_features(sip, iex, day, ctx.drow, ctx.norms, ctx.ratio, position, events, pm, ctx.k, L,
                             extra)
    upto = last if live else LAST_DECISION
    if live:
        # The grid is filled past IEX's last print; nothing after it is a bar.
        stamps = raw_iex.index.tz_convert(TZ)
        upto = min(upto, int((stamps.hour * 60 + stamps.minute).max()) - (9 * 60 + 30))
    frame = frame.loc[FIRST_DECISION:upto].dropna(subset=["price", "vol_clock"])
    out = forecast_frame(bundle, frame)
    if settled and (not live or ctx.premarket_complete or not bundle.get("reads_premarket", True)):
        if len(_forecast_memo) >= _FORECAST_MEMO_MAX:
            _forecast_memo.clear()
        _forecast_memo[memo] = out
    return out[out.index <= last].copy()


def _context_stats(sym: str, inputs: dict, day: pd.Timestamp, last: int, live: bool, key, secret) -> dict:
    """A context symbol's session so far, on the tape the stock's is read on: live, SIP through
    bar `last` - 15 and IEX through `last` (not waiting for a bar IEX has not printed); a replay,
    the whole day from the shared cache, cut at the same seam."""
    if live:
        raw_sip, raw_iex, _ = _tapes().live_tapes(sym, day.date(), last, key, secret, retries=0)
    else:
        raw = _tapes().raw_history(sym, day.date(), day.date() + timedelta(days=1), key, secret)
        raw_sip, raw_iex = raw["sip"], raw["iex"]
    iex = _gm().session_tape(raw_iex)
    if iex is None:
        raise ValueError(f"IEX has printed nothing for {sym} on {day.date()} yet.")
    sip = _gm().session_tape(raw_sip) or iex
    return _gm().session_stats(sip, iex, inputs["k"], 1.0, L)


def forecast_at(bundle: dict, ticker: str, session_date, minute: int,
                key: "str | None" = None, secret: "str | None" = None) -> dict:
    """The forecast at the close of bar `minute`: `minute`, `price`, `adr`, `vol_clock`, `up`,
    `dn`, `U`, `D`, `pred_high`, `pred_low`, `ratio`. Raises ValueError when there is none
    (outside 09:34-13:59, before IEX has printed the bar, a session that cannot be forecast)."""
    minute = int(minute)
    if not FIRST_DECISION <= minute <= LAST_DECISION:
        raise ValueError("forecasts are made from the 09:34 bar's close to the 13:59 bar's.")
    fc = session_forecasts(bundle, ticker, session_date, minute, key, secret)
    if minute not in fc.index:
        raise ValueError(f"no forecast at bar {minute}: IEX has not printed it yet.")
    row = fc.loc[minute]
    return {"minute": minute, **{c: float(row[c]) for c in fc.columns}}


def session_adr(bundle: dict, ticker: str, session_date,
                key: "str | None" = None, secret: "str | None" = None) -> float:
    """Today's ADR -- the mean log(high / low) of the 14 sessions before it -- that both
    forecasts are counted in. Raises ValueError when the history cannot give one."""
    ctx = _session_day(bundle, str(ticker).upper(), _normal_day(session_date), key, secret)
    return float(ctx.drow["adr"])


def is_fomc_scaled(bundle: dict, ticker: str, session_date,
                   key: "str | None" = None, secret: "str | None" = None) -> bool:
    """Whether today's volatility clock carries the FOMC scaling."""
    ctx = _session_day(bundle, str(ticker).upper(), _normal_day(session_date), key, secret)
    return ctx.ratio is not None


def warm(bundle: dict, ticker: str, session_date,
         key: "str | None" = None, secret: "str | None" = None) -> None:
    """Fill what the session's first forecast reads, ahead of it: the minute history (the
    peer's and the market's and sector ETF's too, and the past pre-markets, where the pack reads
    them), last night's option table and the analyst table."""
    symbol = str(ticker).upper()
    day = _normal_day(session_date)
    ctx = _session_day(bundle, symbol, day, key, secret)
    if bundle.get("reads_options", True):
        _positioning(ctx, bundle, symbol, key, secret)
    if bundle.get("reads_analysts", True):
        _gm().analysts(symbol, pd.Timestamp(day).tz_localize(TZ) + pd.Timedelta(hours=16),
                       day.date() >= _today_et())


def reset_caches() -> None:
    """Forget every memoised session (tests; a re-exported pack)."""
    with _day_lock:
        _days.clear()
    _forecast_memo.clear()
