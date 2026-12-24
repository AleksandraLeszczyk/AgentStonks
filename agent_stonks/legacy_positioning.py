"""HighLow_3m positioning rows retained for historical notebook parity only."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from . import option_positioning as shared


# --- positioning rows, one per previous close -------------------------------------------

POSITIONING_LAYOUT = 1
_ROW_FIELDS = [
    "spot", "call_wall", "put_wall", "call_wall_7d", "put_wall_7d", "call_gamma_wall",
    "put_gamma_wall", "net_gex", "gross_gex", "gex_ratio", "gamma_flip", "iv_1d", "iv_30d",
    "call_volume", "put_volume", "call_oi", "put_oi", "next_is_opex",
]


def _positioning_path(symbol: str) -> Path:
    return shared.HISTORY_DIR / f"{symbol.upper()}_positioning.json"


def _calibration(symbol: str) -> dict:
    settings = shared.NOTEBOOK_OPTIONS.get(symbol.upper())
    if settings is None:
        raise ValueError(
            f"no notebook option settings for {symbol} (`option_positioning.NOTEBOOK_OPTIONS`): "
            "its dividend yield and open-interest calibration are what the notebook priced with."
        )
    return settings


def _signature(settings: dict) -> dict:
    return {k: (str(v) if isinstance(v, float) and math.isinf(v) else v) for k, v in settings.items()}


def positioning_from(contracts: pd.DataFrame, bars: pd.DataFrame, closes: pd.Series,
                     irx: pd.Series, settings: dict) -> "tuple[pd.DataFrame, pd.DataFrame]":
    """`options.build`'s steps 3-6 on bars already in hand: the positioning
    table and the gamma profile, one row (or grid) per close in `closes`.

    `closes` must reach back over every contract's window -- a row for day d is
    exact once every contract alive on d has its bars from 120 days before its
    expiry -- and end at the last close wanted: nothing after it is read.
    """
    bars = shared.load_bars(bars, closes.index)
    if not len(bars):
        raise ValueError("Alpaca returned no option bars for the window.")
    rates = shared.risk_free(irx, closes.index)
    panel = shared.contract_days(contracts, bars, closes, settings["dividend_yield"], rates)
    smiles = shared.fit_smiles(panel)
    panel = shared.add_fitted_iv(panel, smiles)
    panel["oi"] = shared.scaled_oi(panel, settings)
    return shared.positioning_tables(panel, smiles, closes, settings.get("options_start"))


def _row_payload(table: pd.DataFrame, profile: pd.DataFrame, day: pd.Timestamp) -> dict:
    row = {c: float(table.at[day, c]) for c in _ROW_FIELDS}
    grid = profile[profile["date"] == day].set_index("m")
    row["profile_net"] = [float(v) for v in grid["net_gex"].reindex(shared.GEX_GRID).to_numpy()]
    row["profile_gross"] = [float(v) for v in grid["gross_gex"].reindex(shared.GEX_GRID).to_numpy()]
    return row


def positioning_frames(rows: "dict[str, dict]") -> "tuple[pd.DataFrame, pd.DataFrame]":
    """Cached rows -> the notebook's two tables: positioning (one row per
    close) and the long gamma profile `features._gex_at` pivots."""
    if not rows:
        return (pd.DataFrame(columns=_ROW_FIELDS, index=pd.DatetimeIndex([], name="date")),
                pd.DataFrame(columns=["date", "m", "net_gex", "gross_gex"]))
    dates = sorted(rows)
    index = shared._dates(dates)
    table = pd.DataFrame([{c: rows[d][c] for c in _ROW_FIELDS} for d in dates], index=index)
    long = []
    for d, stamp in zip(dates, index):
        net, gross = rows[d].get("profile_net"), rows[d].get("profile_gross")
        if not net:
            continue
        long.append(pd.DataFrame({"date": stamp, "m": shared.GEX_GRID, "net_gex": net, "gross_gex": gross}))
    profile = pd.concat(long, ignore_index=True) if long else pd.DataFrame(
        columns=["date", "m", "net_gex", "gross_gex"])
    profile = profile.dropna(subset=["net_gex"])
    return table, profile


def positioning_rows(
    symbol: str,
    days,
    key: "str | None" = None,
    secret: "str | None" = None,
) -> "dict[str, dict]":
    """The option positioning row of each close in `days` (session dates), from
    the cache or built.

    A row for day d reads the contracts expiring within 120 days of d, each
    over its last 120 days up to d, d's SIP close and the T-bill yield on d --
    nothing later, so a built row is kept for good. It is only built for a day
    before today (Alpaca's daily option bars of a session still trading are not
    its close) and only kept once ^IRX has a close dated d or later (before
    that, d's rate may be a stale one carried forward). Building one row builds
    every close in between too, at no extra fetch.
    """
    symbol = symbol.upper()
    settings = _calibration(symbol)
    wanted = sorted({pd.Timestamp(d).normalize() for d in days})
    if not wanted:
        return {}
    today = pd.Timestamp(shared._today_et())
    if wanted[-1] >= today:
        raise ValueError(
            f"the option tables of {wanted[-1].date()} are not final until that session is over."
        )
    with shared._options_lock:
        cache = shared._read_json(_positioning_path(symbol)) or {}
        if cache.get("layout") != POSITIONING_LAYOUT or cache.get("settings") != _signature(settings):
            cache = {"layout": POSITIONING_LAYOUT, "settings": _signature(settings), "rows": {}}
        rows = cache["rows"]
        missing = [d for d in wanted if f"{d:%Y-%m-%d}" not in rows]
        out = {}
        for lo, hi in _spans(missing):
            built = _build_rows(symbol, lo, hi, settings, key, secret)
            for iso, (row, final) in built.items():
                if final:
                    rows[iso] = row
            out.update({iso: row for iso, (row, _) in built.items()})
        if missing:
            shared._write_json(_positioning_path(symbol), cache)
        out.update({iso: rows[iso] for iso in rows})
    return {f"{d:%Y-%m-%d}": out[f"{d:%Y-%m-%d}"] for d in wanted if f"{d:%Y-%m-%d}" in out}


# Closes further apart than this are built separately: one build reads the
# session closes around both ends, and a span much wider than they reach
# would leave a hole in the closes between them.
_SPAN_GAP_DAYS = 60


def _spans(days: "list[pd.Timestamp]") -> "list[tuple[pd.Timestamp, pd.Timestamp]]":
    """Sorted days -> (first, last) runs no wider apart inside than _SPAN_GAP_DAYS."""
    spans: "list[list[pd.Timestamp]]" = []
    for day in days:
        if spans and (day - spans[-1][1]).days <= _SPAN_GAP_DAYS:
            spans[-1][1] = day
        else:
            spans.append([day, day])
    return [(a, b) for a, b in spans]


def _build_rows(symbol: str, lo: pd.Timestamp, hi: pd.Timestamp, settings: dict,
                key: "str | None", secret: "str | None") -> "dict[str, tuple[dict, bool]]":
    """Every close in [lo, hi] -> (row, whether it may be kept)."""
    key, secret = shared._credentials(key, secret)
    closes = shared.sip_closes(symbol, hi + pd.Timedelta(1, "D"), key, secret)
    reach = lo - pd.Timedelta(shared.OPTION_MAX_DTE + 5, "D")
    if not len(closes) or closes.index.min() > reach:
        older = shared.sip_closes(symbol, lo, key, secret)
        closes = pd.concat([older, closes])
        closes = closes[~closes.index.duplicated(keep="last")].sort_index()
    closes = closes[closes.index <= hi]
    days = closes.index[(closes.index >= lo) & (closes.index <= hi)]
    if not len(days):
        return {}

    index = shared._options_index(symbol)
    contracts = shared._contracts(symbol, index, lo, hi + pd.Timedelta(shared.OPTION_MAX_DTE, "D"), hi, key, secret)
    if not len(contracts):
        raise ValueError(f"Alpaca lists no {symbol} option contracts expiring after {lo.date()}.")
    bars = shared._ensure_option_bars(symbol, index, contracts, closes, hi, key, secret)
    irx = shared.treasury_yield(closes.index.min(), hi)
    if not len(irx):
        raise ValueError("no 13-week T-bill yield (Yahoo ^IRX) to price the options with.")
    table, profile = positioning_from(contracts, bars, closes, irx, settings)
    last_rate = irx.index.max()
    return {
        f"{d:%Y-%m-%d}": (_row_payload(table, profile, d), last_rate >= d)
        for d in days
    }
