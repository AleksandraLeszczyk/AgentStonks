"""GoodMoments5's MU barrier probability from completed regular-session bars.

The fit uses only the clock and volatility families in mu/features.py. The
previous 60 sessions' variance profile needs a separate, lagged dollar ADR
for every session. Today's OHLC comes from the caller's closed minute frame,
so a replay sees the same feed and publication cutoff as its other rules.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd

from . import config, market_hours, minute_tapes
from .model_store import ModelStore
from .newsimpact_model import early_close

KIND = "goodmoments5"
MODEL_PATH_ENV = "APPLE_GOODMOMENTS5_MODEL"
HISTORY_DAYS = 130
MIN_PRIOR = 75
MOVE = 0.15
OHLC = ["open", "high", "low", "close"]
FEATURES = [
    "minutes_left", "progress", "log_time", "rv_relative", "rv_60", "rv_15",
    "relative_bar_range", "range_so_far", "usual_remaining", "log_reach",
    "noise_barrier", "range_speed",
]


RULE = {"buy": config.APPLE_TRADER_GM5_ENTER, "sell": config.APPLE_TRADER_GM5_EXIT,
        "stop": config.APPLE_TRADER_GM5_STOP_K}


def read_pack(path: Path) -> dict | None:
    """Read model cards without importing an optional learner."""
    try:
        pack = json.loads(path.read_text())
        meta, policy = pack["metadata"], pack["policy"]
        if ((pack["kind"], pack["layout"], pack["ticker"]) != (KIND, 1, "MU")
                or meta["symbol"] != "MU" or meta["winner"] != "volatility_tree"
                or meta["features"] != FEATURES or meta["adr_days"] != 14
                or meta["barrier_adr"] != MOVE or policy["take_profit_adr"] != MOVE
                or policy["lag"] != 2 or policy["rule"] != RULE
                or not isinstance(pack["trees"], str) or not pack["trees"].startswith("tree\n")
                or "\nobjective=binary sigmoid:1\n" not in pack["trees"]
                or "\nfeature_names=" + " ".join(FEATURES) + "\n" not in pack["trees"]
                or "end of trees" not in pack["trees"]):
            return None
        scores = meta["test_metrics"]
        start, end = meta["test_window"]
        if (not isinstance(scores, dict) or not isinstance(meta["test_window"], list)
                or not date.fromisoformat(meta["fit_through"]) < date.fromisoformat(start) <= date.fromisoformat(end)
                or not isinstance(meta["test_sessions"], int) or meta["test_sessions"] <= 0
                or not all(type(scores[k]) in (int, float) and np.isfinite(scores[k])
                           for k in ("log_loss", "auc", "brier"))):
            return None
        return {**pack, "path": str(path), "features": FEATURES}
    except (OSError, KeyError, ValueError, TypeError):
        return None


def _build_bundle(path: Path) -> dict | None:
    pack = read_pack(path)
    if pack is None:
        return None
    try:
        import lightgbm as lgb
    except (ImportError, OSError):
        return None
    try:
        model = lgb.Booster(model_str=pack.pop("trees"))
        if model.feature_name() != FEATURES or model.num_model_per_iteration() != 1:
            return None
    except (ValueError, lgb.basic.LightGBMError):
        return None
    return {**pack, "model": model}


_STORE = ModelStore(MODEL_PATH_ENV, "goodmoments5_{ticker}.json",
                    _build_bundle, default_ticker="MU")
model_path = _STORE.path


def load_bundle(ticker: str = "MU") -> dict | None:
    return _STORE.load(ticker) if ticker.upper() == "MU" else None


def unavailable_reason(ticker: str = "MU") -> str:
    path = model_path(ticker)
    why = "Missing" if not path.is_file() else "Incompatible or unreadable"
    return (f"{why} GoodMoments5 pack at {path}. Check LightGBM and export the MU fit "
            "with scripts/export_goodmoments5.py.")


@dataclass(frozen=True)
class Session:
    day: pd.Timestamp
    length: int
    adr: float
    variance: np.ndarray


def _local(index) -> pd.DatetimeIndex:
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None or not index.is_unique
            or not index.is_monotonic_increasing or not index.equals(index.floor("min"))):
        raise ValueError("GoodMoments5 needs ordered, unique, timezone-aware minute bars.")
    return index.tz_convert(market_hours.MARKET_TZ).tz_localize(None)


def _prices(bars: pd.DataFrame) -> tuple[np.ndarray, ...]:
    op, high, low, close = (bars[c].to_numpy(dtype=float) for c in OHLC)
    if (not np.isfinite([op, high, low, close]).all() or np.any(low <= 0)
            or np.any(low > np.minimum(op, close)) or np.any(high < np.maximum(op, close))):
        raise ValueError("Invalid OHLC prices for GoodMoments5.")
    return op, high, low, close


def prepare(history: pd.DataFrame, session_date) -> Session:
    """Freeze the lagged profile before today's first bar. Never fill missing minutes."""
    day = pd.Timestamp(session_date).tz_localize(None).normalize()
    length = 210 if early_close([day])[0] else 390
    index = _local(history.index)
    dates = index.normalize()
    minutes = index.hour * 60 + index.minute - 570
    keep = (dates < day) & (minutes >= 0) & (minutes < np.where(early_close(dates), 210, 390))
    prior = dates[keep].unique()
    if len(prior) < MIN_PRIOR:
        raise ValueError(f"GoodMoments5 needs {MIN_PRIOR} prior MU sessions, found {len(prior)}.")
    keep &= dates >= prior[-MIN_PRIOR]
    x, dates = history.loc[keep, OHLC], dates[keep]
    _prices(x)
    by_day = x.groupby(dates)
    ranges = by_day.high.max() - by_day.low.min()
    adr = ranges.rolling(14).mean()
    delta = x.close - by_day.close.shift().fillna(by_day.open.transform("first"))
    r2 = (delta / adr.shift().reindex(dates).to_numpy()) ** 2
    grid = r2.clip(upper=0.25**2).set_axis(pd.MultiIndex.from_arrays([dates, minutes[keep]]))
    profile = grid.unstack().tail(60).reindex(columns=range(length))
    variance = profile.mean().where(profile.count() >= 25).to_numpy()
    today_adr = float(adr.iloc[-1])
    if (not np.isfinite(today_adr) or today_adr <= 0 or not np.isfinite(variance).all()
            or (variance <= 0).any()):
        raise ValueError("Incomplete MU history for GoodMoments5's ADR or minute variance.")
    return Session(day, length, today_adr, variance)


_sessions: dict[tuple, Session] = {}
_lock = Lock()


def session_inputs(session_date, key=None, secret=None) -> Session:
    """Reuse the daily profile across charts and tuning runs until its SIP data changes."""
    day = pd.Timestamp(session_date).date()
    start = day - timedelta(days=HISTORY_DAYS)
    stamp = day, minute_tapes.history_version("MU", start, day, ("sip",))
    with _lock:
        if stamp in _sessions:
            return _sessions[stamp]
    history = minute_tapes.raw_history("MU", start, day, key, secret)["sip"]
    context = prepare(history, day)
    # A first read can extend the tape, changing its version. Cache only
    # after a stable read so a revision cannot reuse a stale profile.
    if (not stamp[1] or stamp[1] == (None,)
            or stamp[1] != minute_tapes.history_version("MU", start, day, ("sip",))):
        return context
    with _lock:
        if len(_sessions) >= 512:
            _sessions.clear()
        _sessions[stamp] = context
    return context


def _features(ctx: Session, bars: pd.DataFrame) -> np.ndarray:
    index = _local(bars.index)
    if not len(index) or index[0].normalize() != ctx.day or index[-1].normalize() != ctx.day:
        raise ValueError("GoodMoments5 needs bars from the requested MU session.")
    minutes = (index.hour * 60 + index.minute - 570).to_numpy()
    op, high, low, close = _prices(bars)
    if minutes[0] < 0 or minutes[-1] >= ctx.length or np.any(np.diff(minutes) <= 0):
        raise ValueError("Invalid regular-session minute bars for GoodMoments5.")
    left = ctx.length - minutes - 1
    # Sum over elapsed clock minutes, including through a gap in the tape.
    def recent(cumulative, n):
        first = np.searchsorted(minutes, minutes - n, side="right")
        return cumulative - np.r_[0.0, cumulative][first]

    variance = ctx.variance[minutes]
    elapsed = variance.cumsum()
    total = ctx.variance.cumsum()
    remaining = np.sqrt(np.maximum(total[-1] - total[minutes], 0))
    realized = np.cumsum((np.diff(close, prepend=op[0]) / ctx.adr) ** 2)
    pace = np.sqrt((realized + 0.01) / (elapsed + 0.01))
    hour = np.sqrt((recent(realized, 60) + 0.005) / (recent(elapsed, 60) + 0.005))
    quarter = (recent(realized, 15) + 0.002) / (recent(elapsed, 15) + 0.002)
    expected = remaining * np.sqrt(pace * hour)
    span = (np.maximum.accumulate(high) - np.minimum.accumulate(low)) / ctx.adr
    return np.column_stack((
        left, (minutes + 1) / ctx.length, np.log1p(left), np.log(pace), np.log(hour),
        0.5 * np.log(quarter), (high - low) / ctx.adr / np.sqrt(variance), span,
        remaining, np.log1p(expected / MOVE), MOVE / (MOVE + expected), span / np.sqrt(elapsed + 0.005),
    )).astype(np.float32)


def _predict(bundle: dict, features: np.ndarray) -> np.ndarray:
    p = bundle["model"].predict(features, num_threads=1)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid GoodMoments5 probabilities.")
    # No strictly later high is possible at the scheduled closing minute.
    return np.where(features[:, 0] == 0, 0.0, p)


def forecast_from(bundle: dict, ctx: Session, bars: pd.DataFrame) -> pd.DataFrame:
    """Chart and drift batch path. Each forecast uses just its own prefix."""
    return pd.DataFrame({
        "probability": _predict(bundle, _features(ctx, bars)),
        "adr": ctx.adr, "barrier": bars.close + MOVE * ctx.adr,
    }, index=bars.index)


def forecast_at(bundle: dict, ctx: Session, bars: pd.DataFrame) -> dict:
    """Trade only the newest closed bar, preserving any revisions to earlier bars."""
    p = _predict(bundle, _features(ctx, bars)[-1:])
    return {"probability": float(p[0]), "adr": ctx.adr,
            "barrier": float(bars.close.iloc[-1]) + MOVE * ctx.adr}
