"""PerfectPair's AMD-MU divergence model: the arithmetic Pear Trader trades on.

The research is `Code/PerfectPair` (notebooks 03 and 05). Its exporter,
`PerfectPair/scripts/export_app_model.py`, writes `Code/Models/pearpair_AMD_MU.json`:
the fit (beta of each stock on the other, the percentiles of the interval score),
the chosen rule, the 2026 test's trades and a `check` block that
`tests/test_pear_model.py` reproduces to 1e-12. Change one side and re-export.

What is computed here, for one T-minute interval j of a session (T = 15):

* **move** -- ln(close_j / close_{j-1}), each stock's close-to-close return inside
  the session (interval 0 has none: no overnight gap is used);
* **typical move** (`slot_scale`) -- that stock's mean |move| in the same
  interval slot over the previous 20 sessions (at least 5), then averaged with
  its two neighbouring slots. It never reads the day it scales, so the intraday
  U-shape of volatility is taken out without look-ahead;
* **C** (`comovement`) -- with a, b the two moves in typical-move units,
  C = 2ab / (a^2 + b^2 + 1): about +1 when the two moved together, -1 when
  they moved apart, near 0 when either barely moved;
* **C since the divergence** (`window_score`) -- the same formula over each
  stock's cumulative move from the close before the divergence interval s to
  the close of interval j, divided by its typical size sqrt(sum of the per-slot
  typical moves squared), so the inputs stay in typical-move units.

The history behind the typical move is the consolidated tape the model was
fitted on: Alpaca SIP 1-minute bars of the sessions strictly before the day
being traded, rebuilt into 15-minute bars exactly as the research did
(`interval_bars`) and cached per symbol under `data/pear_trader/`. Sessions
with fewer than 250 regular-session minute bars (half days, broken tapes) are
left out, as the research left them out. The day being traded is never
fetched, so a SimLab replay reads the same history a live run that morning
would have read.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import market_hours
from .model_store import ModelStore

logger = logging.getLogger(__name__)

MODEL_PATH_ENV = "PEAR_MODEL"

# The one pair the research exported, as (a, b): a is the first stock of every
# pair frame there, and the betas are named after that order.
PAIR = ("AMD", "MU")

# Where the history cache lives, and the stretch of calendar it covers per
# request: 20 sessions with a margin for holidays and dropped half days.
HISTORY_DIR = Path(__file__).resolve().parent.parent / "data" / "pear_trader"
HISTORY_CALENDAR_DAYS = 45
CACHE_LAYOUT = 1

_REQUIRED = ("pair", "minutes", "session_minutes", "kappa", "scale", "fit", "rule")


def _build(path: Path) -> "dict | None":
    """The exported pack, or None when the file is missing or not this shape."""
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or any(k not in raw for k in _REQUIRED):
        return None
    fit = raw["fit"]
    if not {"beta_ab", "beta_ba", "score_percentiles"} <= set(fit):
        return None
    if raw["session_minutes"] % raw["minutes"]:
        return None
    return raw


_STORE = ModelStore(
    env_key=MODEL_PATH_ENV,
    filename="pearpair_AMD_MU.json",
    build=_build,
)

model_path = _STORE.path
load = _STORE.load
reset_cache = _STORE.reset


def unavailable_reason() -> str:
    return (
        f"the PerfectPair model is not installed: {model_path()} is missing or unreadable "
        "(run PerfectPair/scripts/export_app_model.py, or point PEAR_MODEL at the file)."
    )


def intervals(pack: dict) -> int:
    """How many T-minute intervals a full session has (26 at 15 minutes)."""
    return int(pack["session_minutes"]) // int(pack["minutes"])


def percentile(pack: dict, pct: float) -> float:
    """The fit period's `pct`-th percentile of C. Only the percentiles the pack
    carries can be asked for: the scores themselves are not exported."""
    table = pack["fit"]["score_percentiles"]
    key = f"{float(pct):g}"
    if key not in table:
        raise KeyError(
            f"the model carries the fit-period percentiles {', '.join(sorted(table, key=float))} "
            f"of C, not {key}"
        )
    return float(table[key])


def percentiles(pack: dict) -> "list[float]":
    return sorted(float(k) for k in pack["fit"]["score_percentiles"])


# --- the score -----------------------------------------------------------------


def comovement(a, b, kappa: float = 1.0):
    """C = 2ab / (a^2 + b^2 + kappa), for scalars or arrays."""
    return 2 * a * b / (a * a + b * b + kappa)


def interval_bars(frame: pd.DataFrame, minutes: int, session_minutes: int) -> "tuple[np.ndarray, np.ndarray]":
    """One session's T-minute closes and volumes from its 1-minute bars.

    `frame` is a `momentum_regime` minute frame of one session (`close`,
    `volume`, `minutes_from_open`). The research put every session on a full
    390-minute grid first -- a minute with no trade is a flat bar at the last
    price with no volume, and a session's first missing minutes take its first
    price -- and then took each interval's last close and summed volume. Done
    the same way here, so a missing minute moves nothing. Minutes after the
    newest bar are carried at its close: on a session still trading, only the
    intervals already over mean anything.
    """
    n = session_minutes // minutes
    close = np.full(session_minutes, np.nan)
    volume = np.zeros(session_minutes)
    if len(frame):
        m = np.rint(frame["minutes_from_open"].to_numpy(float)).astype(int)
        ok = (m >= 0) & (m < session_minutes)
        close[m[ok]] = frame["close"].to_numpy(float)[ok]
        volume[m[ok]] = frame["volume"].to_numpy(float)[ok]
    valid = ~np.isnan(close)
    if valid.any():
        last = np.maximum.accumulate(np.where(valid, np.arange(session_minutes), 0))
        filled = close[last]
        first = int(np.argmax(valid))
        filled[:first] = close[first]
        close = filled
    return close[minutes - 1::minutes].copy(), volume.reshape(n, minutes).sum(axis=1)


def interval_returns(close, volume) -> np.ndarray:
    """ln(close_j / close_{j-1}) inside one session; NaN for interval 0 and for
    an interval nothing traded in (the research's no-trade rule)."""
    close = np.asarray(close, float)
    volume = np.asarray(volume, float)
    out = np.full(len(close), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1:] = np.log(close[1:] / close[:-1])
    out[~np.isfinite(out)] = np.nan
    out[~(volume > 0)] = np.nan
    return out


def slot_scale(history_returns: "list[np.ndarray]", lookback: int, min_sessions: int,
               smooth: int) -> np.ndarray:
    """Each slot's typical |move| from the sessions before the one it scales.

    `history_returns` are those sessions' interval returns, oldest first; the
    last `lookback` are read. A slot needs `min_sessions` of them that traded,
    else it is NaN. The result is then averaged over `smooth` neighbouring slots
    (centred, whichever of them exist), as the research smoothed it.
    """
    if not history_returns:
        return np.full(0, np.nan)
    window = np.abs(np.vstack(history_returns[-lookback:]))
    counts = np.sum(~np.isnan(window), axis=0)
    with np.errstate(invalid="ignore"):
        sums = np.nansum(window, axis=0)
        raw = np.where(counts >= min_sessions, sums / np.maximum(counts, 1), np.nan)
    half = smooth // 2
    out = np.full(len(raw), np.nan)
    for j in range(len(raw)):
        part = raw[max(0, j - half): j + half + 1]
        part = part[~np.isnan(part)]
        if len(part):
            out[j] = part.mean()
    return out


def interval_scores(ret_a, ret_b, scale_a, scale_b, kappa: float) -> np.ndarray:
    """C of every interval: each move in its own stock's typical-move units."""
    return comovement(np.asarray(ret_a) / np.asarray(scale_a),
                      np.asarray(ret_b) / np.asarray(scale_b), kappa)


def window_score(close_a, close_b, scale_a, scale_b, s: int, j: int, kappa: float) -> float:
    """C since the divergence: from the close before interval `s` to the close of
    interval `j` (> s), each stock's cumulative move over its typical size for
    that many intervals. NaN when a scale in the stretch is unknown -- never
    "back to normal"."""
    if s < 1 or j <= s:
        return float("nan")
    size_a = math.sqrt(float(np.sum(np.square(np.asarray(scale_a[s:j + 1], float)))))
    size_b = math.sqrt(float(np.sum(np.square(np.asarray(scale_b[s:j + 1], float)))))
    with np.errstate(divide="ignore", invalid="ignore"):
        a = math.log(close_a[j] / close_a[s - 1]) / size_a
        b = math.log(close_b[j] / close_b[s - 1]) / size_b
    value = comovement(a, b, kappa)
    return float(value) if math.isfinite(value) else float("nan")


def laggard(pack: dict, a: float, b: float) -> "tuple[int, float]":
    """Which stock is lower than the other implies, and by how much.

    (0, gap) to buy the first stock of the pair, (1, gap) the second, where
    gap = beta * other - self in typical-move units; a trade needs gap > 0.
    """
    fit = pack["fit"]
    if a < b:
        return 0, float(fit["beta_ab"] * b - a)
    return 1, float(fit["beta_ba"] * a - b)


# --- the history ----------------------------------------------------------------

_history_lock = threading.Lock()


def _credentials(key: "str | None", secret: "str | None") -> "tuple[str, str]":
    """The caller's Alpaca keys, else the environment's (SimLab has no sidebar)."""
    key = key or os.getenv("ALPACA_API_KEY", "")
    secret = secret or os.getenv("ALPACA_SECRET", "")
    if not (key and secret):
        raise ValueError(
            "Pear Trader's typical moves need Alpaca SIP minute history and no Alpaca "
            "credentials are available (sidebar connection, or ALPACA_API_KEY / "
            "ALPACA_SECRET in the environment)."
        )
    return key, secret


def _cache_path(symbol: str, minutes: int) -> Path:
    return HISTORY_DIR / f"{symbol.upper()}_{minutes}m.json"


def _read_cache(symbol: str, minutes: int) -> dict:
    try:
        cache = json.loads(_cache_path(symbol, minutes).read_text())
    except (OSError, ValueError):
        return {}
    return cache if cache.get("layout") == CACHE_LAYOUT else {}


def _write_cache(symbol: str, minutes: int, cache: dict) -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(symbol, minutes)
    # Per process: SimLab replays days in parallel worker processes.
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(cache))
    tmp.replace(path)


def sessions_from_bars(bars: "list[dict]", minutes: int, session_minutes: int,
                       min_bars: int) -> "tuple[dict, list[str]]":
    """{date: {"close", "volume", "bars"}} of every full session in `bars`, and
    the dates left out for having fewer than `min_bars` regular-session bars."""
    from .momentum_regime import frame_from_bars

    frame = frame_from_bars(bars)
    kept, short = {}, []
    if not len(frame):
        return kept, short
    for day, session in frame.groupby(frame.index.date):
        stamp = day.isoformat()
        if len(session) < min_bars:
            short.append(stamp)
            continue
        close, volume = interval_bars(session, minutes, session_minutes)
        kept[stamp] = {
            "close": [float(x) for x in close],
            "volume": [float(x) for x in volume],
            "bars": int(len(session)),
        }
    return kept, short


def _fetch(symbol: str, first: date, before: date, key: str, secret: str, pack: dict):
    from .datalog import log_fetch
    from .rest import fetch_bars_range

    tz = market_hours.MARKET_TZ
    start = datetime.combine(first, datetime.min.time(), tzinfo=tz)
    end = datetime.combine(before, datetime.min.time(), tzinfo=tz)
    bars = fetch_bars_range(symbol, "1Min", start, end, key, secret, feed="sip", adjustment="split")
    kept, short = sessions_from_bars(
        bars, int(pack["minutes"]), int(pack["session_minutes"]),
        int(pack["scale"]["min_bars_per_session"]),
    )
    log_fetch(
        "minute bars (Pear Trader history)", "Alpaca REST (SIP, split-adjusted)",
        symbol=symbol, detail=f"{len(bars)} bars, {len(kept)} sessions from {first}",
    )
    return kept, short


def history(symbol: str, before, pack: dict, key: "str | None" = None,
            secret: "str | None" = None) -> "list[tuple[str, np.ndarray, np.ndarray]]":
    """(date, closes, volumes) of the full sessions strictly before `before`,
    oldest first, over the last `HISTORY_CALENDAR_DAYS` calendar days.

    The cache remembers which calendar days it has looked at (`from` ..
    `through`), and only days outside that stretch are fetched: a live session
    fetches the previous day each morning, and replaying any day inside the
    stretch fetches nothing.
    """
    symbol = symbol.upper()
    minutes = int(pack["minutes"])
    before = pd.Timestamp(before).date()
    want_from = before - timedelta(days=HISTORY_CALENDAR_DAYS)
    want_to = before - timedelta(days=1)
    with _history_lock:
        cache = _read_cache(symbol, minutes)
        lo = date.fromisoformat(cache["from"]) if cache.get("from") else None
        hi = date.fromisoformat(cache["through"]) if cache.get("through") else None
        if lo is None or hi is None or lo > want_from or hi < want_to:
            key, secret = _credentials(key, secret)
            sessions = dict(cache.get("sessions") or {})
            short = set(cache.get("short") or [])
            if lo is None or hi is None or hi < want_from - timedelta(days=1) or lo > want_to + timedelta(days=1):
                # Nothing usable overlaps: the window alone.
                sessions, short = {}, set()
                ranges = [(want_from, before)]
                lo, hi = want_from, want_to
            else:
                ranges = []
                if lo > want_from:
                    ranges.append((want_from, lo))
                if hi < want_to:
                    ranges.append((hi + timedelta(days=1), before))
                lo, hi = min(lo, want_from), max(hi, want_to)
            for first, upto in ranges:
                kept, dropped = _fetch(symbol, first, upto, key, secret, pack)
                sessions.update(kept)
                short.update(dropped)
            cache = {
                "layout": CACHE_LAYOUT, "symbol": symbol, "minutes": minutes,
                "from": lo.isoformat(), "through": hi.isoformat(),
                "sessions": sessions, "short": sorted(short),
            }
            _write_cache(symbol, minutes, cache)
    lo_s, hi_s = want_from.isoformat(), before.isoformat()
    return [
        (d, np.asarray(row["close"], float), np.asarray(row["volume"], float))
        for d, row in sorted((cache.get("sessions") or {}).items())
        if lo_s <= d < hi_s
    ]


def session_scale(pack: dict, symbol: str, day, key: "str | None" = None,
                  secret: "str | None" = None) -> "tuple[np.ndarray, int]":
    """`symbol`'s typical move per slot for session `day`, and how many earlier
    sessions it was read from."""
    rows = history(symbol, day, pack, key, secret)
    spec = pack["scale"]
    rets = [interval_returns(close, volume) for _, close, volume in rows]
    used = min(len(rets), int(spec["lookback_sessions"]))
    if used < int(spec["min_sessions"]):
        return np.full(intervals(pack), np.nan), used
    scale = slot_scale(rets, int(spec["lookback_sessions"]), int(spec["min_sessions"]),
                       int(spec["smooth_bars"]))
    return scale, used
