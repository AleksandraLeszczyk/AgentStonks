"""HighLow3's 09:35 AAPL day range, from FinNotebooks/HighLow3.

The saved median regression scales the upside by the expected log range.
The ridge forecasts log1p of the downside in basis points. Both start at
the 09:34 close and must cover the five bars already seen. Apple Trader
takes the resulting prices and its own dollar ADR, with its usual rules.

Only scripts/export_highlow3.py needs the notebook's Python classes. This
module mirrors the selected inputs in highlow/features.py and uses the
exported StandardScaler and linear coefficients directly. The notebook
requires complete features, five exact opening bars on both symbols and
a date strictly after the fit. The shared minute tape cache supplies past
SIP bars and QQQ's opening. Like HighLow, we use IEX for the market proxy
until the opening is available on delayed SIP.
"""
from __future__ import annotations

import json
import threading
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import clock, market_hours, minute_tapes, model_inputs
from .day_range import opening_minutes as opening_minutes
from .model_store import ModelStore
from .newsimpact_model import early_close

KIND = "highlow3"
MODEL_PATH_ENV = "APPLE_HIGHLOW3_MODEL"
OPENING_MINUTES = 5
HISTORY_DAYS = 220  # ~150 sessions, including the span-14 exponential mean's warmup
MIN_PRIOR = 127     # predict_opening requires 128 sessions including today
BP = 10_000
OHLC = ["open", "high", "low", "close"]
COLUMNS = {
    "high": [
        "expected_range", "low_ewm", "prior_rv", "qqq_range", "range_5m",
        "qqq_prior_rv", "to_high_5m", "to_oc_mean_28", "qqq_rv5", "absolute_gap",
        "to_oc_mean_14", "efficiency",
    ],
    "low": ["low_lag", "low_week", "low_month", "low_ewm"],
}


def read_pack(path: Path) -> dict | None:
    """Validate the small JSON export for both the catalogue and the trader."""
    try:
        pack = json.loads(path.read_text())
        if (pack["kind"], pack["layout"], pack["ticker"], pack["opening_minutes"]) != (
            KIND, 1, "AAPL", OPENING_MINUTES
        ):
            return None
        meta = pack["metadata"]
        through = date.fromisoformat(meta["data"]["fit_through"])
        if not isinstance(meta["created"], str) or not isinstance(meta.get("versions", {}), dict):
            return None
        window = meta.get("test_window", [])
        if not isinstance(window, list) or not all(isinstance(day, str) for day in window):
            return None
        scores = meta.get("test_metrics", {})
        if not isinstance(scores, dict) or not all(
            type(x) in (int, float) and np.isfinite(x) for x in scores.values()
        ):
            return None
        for side, recipe in (("high", "scaled_median"), ("low", "autoregression")):
            head = pack[side]
            if head["name"] != recipe or head["columns"] != COLUMNS[side]:
                return None
            for field in ("mean", "scale", "coef"):
                values = np.asarray(head[field], dtype=float)
                if values.shape != (len(head["columns"]),) or not np.isfinite(values).all():
                    return None
                head[field] = values
            head["intercept"] = float(head["intercept"])
            if (head["scale"] <= 0).any() or not np.isfinite(head["intercept"]):
                return None
        return {
            **pack, "path": str(path), "through": through, "trained_at": meta["created"],
            "opening_feed": "sip", "reads_volume": False,
            "daily_models": ["Scaled median (high)", "Ridge (low)"],
        }
    except (OSError, KeyError, ValueError, TypeError, OverflowError):
        return None


_STORE = ModelStore(MODEL_PATH_ENV, "highlow3_{ticker}.json", read_pack)
model_path = _STORE.path
_forecasts: dict[tuple, dict] = {}
_lock = threading.Lock()


def load_bundle(ticker: str = "AAPL") -> dict | None:
    return _STORE.load(ticker) if (ticker or "AAPL").upper() == "AAPL" else None


def reset_bundle_cache() -> None:
    _STORE.reset()
    with _lock:
        _forecasts.clear()


def unavailable_reason(ticker: str = "AAPL") -> str:
    path = model_path(ticker)
    reason = "Missing" if not path.is_file() else "Unreadable or incompatible"
    return f"{reason} HighLow3 pack at {path}. Export the AAPL fit with scripts/export_highlow3.py."


def opening_feed(bundle: dict) -> str:
    return bundle["opening_feed"]


def _local(index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    return idx if idx.tz is None else idx.tz_convert(market_hours.MARKET_TZ).tz_localize(None)


def _opening(bars: pd.DataFrame, day: pd.Timestamp, symbol: str) -> pd.DataFrame:
    start = day + pd.Timedelta(hours=9, minutes=30)
    end = start + pd.Timedelta(minutes=OPENING_MINUTES)
    index = _local(bars.index)
    mask = (index >= start) & (index < end)
    expected = pd.date_range(start, periods=OPENING_MINUTES, freq="min")
    if mask.sum() != OPENING_MINUTES or not (index[mask] == expected).all():
        raise ValueError(f"HighLow3 needs all five {symbol} bars from 09:30 through 09:34 ET.")
    frame = bars.loc[mask, OHLC].astype(float)
    if (not np.isfinite(frame.to_numpy()).all() or (frame <= 0).any().any()
            or not frame.open.between(frame.low, frame.high).all()
            or not frame.close.between(frame.low, frame.high).all()):
        raise ValueError(f"Invalid {symbol} opening prices for HighLow3.")
    return frame


def daily(bars: pd.DataFrame) -> pd.DataFrame:
    """SIP minute bars to regular-session rows, including 13:00 closes.
    Keep gaps later in a session. A gap in the opening invalidates its anchor."""
    idx = _local(bars.index)
    dates = idx.normalize()
    minute = idx.hour * 60 + idx.minute - 570
    keep = (minute >= 0) & (minute < np.where(early_close(dates), 210, 390))
    frame = bars.loc[keep, OHLC]
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError("HighLow3 needs ordered, unique minute history.")
    days = dates[keep]
    rows = frame.groupby(days).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last")
    )
    change = np.log(frame.close).groupby(days).diff().fillna(np.log(frame.close / frame.open))
    rows["rv"] = BP * np.sqrt(change.pow(2).groupby(days).sum())
    first = minute[keep] < OPENING_MINUTES
    opening = frame.close[first].groupby(days[first])
    rows["anchor"] = opening.last().where(opening.size() == OPENING_MINUTES)
    return rows


def _log_bp(x, y):
    return BP * np.log(x / y)


def _predict(head: dict, features: dict) -> float:
    values = np.array([features[col] for col in head["columns"]])
    if not np.isfinite(values).all():
        raise ValueError("Incomplete AAPL or QQQ history for HighLow3.")
    z = (values - head["mean"]) / head["scale"]
    return float(z @ head["coef"] + head["intercept"])


def _check_day(bundle: dict, session_date) -> pd.Timestamp:
    day = pd.Timestamp(session_date).tz_localize(None).normalize()
    if day.date() <= bundle["through"]:
        raise ValueError(f"HighLow3 only scores sessions after its training period ({bundle['through']}).")
    return day


def forecast_from(bundle: dict, history: pd.DataFrame, opening_bars: pd.DataFrame,
                  session_date, qqq_history: pd.DataFrame, qqq_opening: pd.DataFrame) -> dict:
    """Score one opening from two daily() histories and the two minute windows."""
    day = _check_day(bundle, session_date)
    a = _opening(opening_bars, day, "AAPL")
    q = _opening(qqq_opening, day, "QQQ")
    past = history[history.index < day]
    if past.empty or not past.index.is_monotonic_increasing or not past.index.is_unique:
        raise ValueError(f"HighLow3 needs at least {MIN_PRIOR} ordered AAPL sessions before today.")
    # Reindex to trading days so a missing session cannot shift yesterday's
    # inputs backward or silently shorten the rolling windows.
    dates = minute_tapes.nyse_sessions(pd.date_range(past.index[0], day, inclusive="left"))
    past = past.reindex(dates)
    if past.close.count() < MIN_PRIOR:
        raise ValueError(f"HighLow3 needs at least {MIN_PRIOR} completed AAPL sessions before today.")
    qrv = qqq_history.rv.reindex(dates[-5:])
    recent = past.tail(14)
    if past.tail(28)[OHLC].isna().any().any() or qrv.isna().any():
        raise ValueError("Missing recent AAPL or QQQ session for HighLow3.")
    adr = _log_bp(recent.high, recent.low).mean()
    if not np.isfinite(adr) or adr <= 0:
        raise ValueError("HighLow3 needs a positive 14-session range.")
    length = 210 if early_close(pd.DatetimeIndex([day]))[0] else 390
    p, high, low = a.close.iloc[-1], a.high.max(), a.low.min()
    range5 = _log_bp(high, low)
    oc = (past.open + past.close) / 2
    # Yesterday's completed low relative to *its own* 09:34 close.
    downside = -_log_bp(past.low, past.anchor)
    features = {
        "expected_range": adr * np.sqrt((length - 5) / 385),
        "prior_rv": past.rv.iloc[-1],
        "range_5m": range5,
        "to_high_5m": _log_bp(p, high),
        "absolute_gap": abs(_log_bp(a.open.iloc[0], past.close.iloc[-1])),
        "efficiency": _log_bp(p, a.open.iloc[0]) / max(range5, 0.01),
        "to_oc_mean_14": _log_bp(p, oc.tail(14).mean()) / adr,
        "to_oc_mean_28": _log_bp(p, oc.tail(28).mean()) / adr,
        "qqq_range": _log_bp(q.high.max(), q.low.min()),
        "qqq_prior_rv": qrv.iloc[-1],
        "qqq_rv5": qrv.mean(),
        "low_lag": downside.iloc[-1],
        "low_week": downside.rolling(5, min_periods=4).mean().iloc[-1],
        "low_month": downside.rolling(21, min_periods=18).median().iloc[-1],
        "low_ewm": downside.ewm(span=14, adjust=False).mean().iloc[-1],
    }
    up = _predict(bundle["high"], features) * features["expected_range"]
    down = np.expm1(_predict(bundle["low"], features))
    pred_high, pred_low = p * np.exp(up / BP), p * np.exp(-down / BP)
    if not np.isfinite([up, down, pred_high, pred_low]).all() or pred_low <= 0:
        raise ValueError("Invalid HighLow3 prediction.")
    return {
        "pred_high": float(max(high, pred_high)), "pred_low": float(min(low, pred_low)),
        "or_high": float(high), "or_low": float(low),
        "adr14_abs": float((recent.high - recent.low).mean()), "prev_avg": float(oc.iloc[-1]),
    }


def _tapes(ticker: str, day: date, key, secret) -> tuple[pd.DataFrame, pd.DataFrame]:
    history = minute_tapes.raw_history(ticker, day - timedelta(days=HISTORY_DAYS), day, key, secret)
    # Only the five previous QQQ volatilities and this morning's range enter.
    # The history cache holds whole finished sessions, never a partial live one.
    end = day + timedelta(days=1) if day < minute_tapes.today_et() else day
    qqq = minute_tapes.raw_history("QQQ", day - timedelta(days=14), end, key, secret)
    return history["sip"], qqq["sip"]


def warm_history(bundle: dict, ticker: str, before, key=None, secret=None) -> None:
    _tapes(ticker, pd.Timestamp(before).date(), key, secret)


def forecast_session(bundle: dict, ticker: str, opening_bars: pd.DataFrame,
                     session_date, key=None, secret=None) -> dict:
    """One forecast per opening, shared by a tuning grid's replays and the chart."""
    if ticker.upper() != bundle["ticker"]:
        raise ValueError(f"HighLow3 is fitted on {bundle['ticker']} only.")
    day = _check_day(bundle, session_date)
    # A live chart can contain a partially formed 09:34 bar.
    if clock.now() < minute_tapes.bar_time(day.date(), OPENING_MINUTES):
        raise ValueError("HighLow3 needs the 09:34 bar to close at 09:35 ET.")
    opening = _opening(opening_bars, day, ticker)
    feed = minute_tapes.market_window_feed(day, OPENING_MINUTES)
    memo = (bundle.get("_version", bundle["path"]), day, feed, tuple(opening.to_numpy().ravel()))
    stamp = model_inputs.tape_version(KIND, ticker.upper(), [day])
    with _lock:
        cached = _forecasts.get((memo, stamp))
    if cached is not None:
        return dict(cached)
    aapl, qqq = _tapes(ticker, day.date(), key, secret)
    stamp = model_inputs.tape_version(KIND, ticker.upper(), [day])
    if day.date() < minute_tapes.today_et():
        q_open = qqq
    else:
        q_open = minute_tapes.live_opening("QQQ", day.date(), OPENING_MINUTES, feed, key, secret)
    result = forecast_from(
        bundle, daily(aapl), opening, day, daily(qqq[_local(qqq.index) < day]), q_open,
    )
    with _lock:
        if len(_forecasts) >= 512:
            _forecasts.clear()
        _forecasts[memo, stamp] = dict(result)
    return result
