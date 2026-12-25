"""Every trained model in this app, described from its own saved file.

The ML models here are each loaded by their own module, each for their own
consumer -- `apple_models` feeds the traders, `profile_model` feeds the price
profile, `model_overlays` feeds both charts. What none of them offer is an
answer to "what is actually installed, fitted on what, and how well does it
score?", which is the question the ML Models tab asks. This module is that
answer, and it is deliberately a *reader* rather than another model: everything
below comes out of the bundles and sidecars on disk, so a retrain changes the
tab without anyone editing it.

Read the file, not the model
----------------------------
A spec is assembled without importing PyTorch or LightGBM. That is the whole
design constraint, and it is not fussiness: `apple_models` goes out of its way
to keep a 200 MB dependency off the default start-up path, and a tab that lists
model names would undo that if it had to instantiate them to do it. So:

* a saved model is read from its **JSON sidecar**, which carries the metrics,
  the settings and the feature list. Its `model_path` helper lives in a module
  that imports torch or LightGBM at module scope, so the path is mirrored here
  instead -- see `_saved_path`.
* `open_profile` is a gzipped JSON pack, so its metadata is readable with the
  standard library alone even though scoring it needs LightGBM.

Availability is answered the same cheap way: `importlib.util.find_spec` for the
dependency plus `Path.exists` for the file. A model reported ready here has
still only been *found*, not loaded -- for a torch-backed bundle that is a
weaker claim than it sounds.
The tab says so.

The mirror contract, again
--------------------------
`_saved_path` reproduces the `MODEL_DIR` / `<ENV>_<TICKER>` / `<ENV>` lookup
that each model module implements for itself. It is a copy, kept because the
alternative imports torch, and it carries the obligation every mirror does: `tests/test_model_catalogue.py`
pins every mirrored path against the real `model_path` it stands in for, so a
renamed file or a new env override fails a test rather than showing a user a
path nothing reads.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path

from . import apple_models, intraday_vol_model, model_store

# The shared store beside the AgentStonks checkout, where every model family
# resolves its files from (see `model_store.ModelStore`).
MODEL_DIR = model_store.MODEL_DIR

OPEN_PROFILE_KEY = "open_profile"
# Not an `apple_models` key: it drives no agent, only the chart overlays.
INTRADAY_VOL_KEY = "intraday_vol"


@dataclass(frozen=True)
class ModelFile:
    """One file a model is assembled from, and whether it is there."""

    role: str
    path: Path

    @property
    def exists(self) -> bool:
        return self.path.exists()

    @property
    def size_mb(self) -> "float | None":
        try:
            return self.path.stat().st_size / 1e6
        except OSError:
            return None


@dataclass(frozen=True)
class ModelSpec:
    """What one trained model is, for one instrument.

    A spec is per (model, ticker) rather than per model: each symbol's bundle
    is fitted and measured on that symbol's own days, so one row per model
    would have to pick one of them to be true about.
    """

    key: str
    label: str
    # The instrument, short enough for a table cell: a symbol, or "any" for the
    # one pack fitted to transfer. What it was fitted on, when that is a
    # different thing, goes in `ticker_note`.
    ticker: str
    # The project the model came out of, which is where its notebooks are.
    project: str
    # The picker line -- what the model is, not how well it scores. The four
    # registry models take `AppleModel.summary` verbatim, so a model reads the
    # same here as it does where it is chosen.
    summary: str
    # What it predicts, at length, and the target in symbols where there is
    # one worth writing down.
    predicts: str
    target: str
    # Which tape the model saw, when that is not simply `ticker`. Only the
    # LevelsML pack has one: it was fitted across a small universe and
    # deliberately without ticker dummies, so the symbol it runs on and the
    # symbols it learned from are genuinely two different facts.
    ticker_note: str
    # The estimator, as specifically as the saved file says it.
    algorithm: str
    # The same thing in two or three words, for a table cell. Set explicitly
    # rather than clipped off `algorithm`: the saved files describe themselves
    # at wildly different lengths -- "Ridge" against a whole blend-plus-
    # correction sentence -- and truncating the long ones lands mid-phrase.
    family: str
    # What reads it: an Apple Trader strategy, a chart overlay, or both.
    consumers: "tuple[str, ...]"
    # The input side: named features, plus the window they are taken over.
    features: "tuple[str, ...]"
    inputs: str
    # Metric name -> value, in the order they should be read. Values stay
    # numeric where they are numeric so the UI can format them.
    metrics: "dict[str, object]" = field(default_factory=dict)
    # The metric worth putting in a summary row, as (name, formatted value).
    headline: "tuple[str, str] | None" = None
    files: "tuple[ModelFile, ...]" = ()
    trained_at: str = ""
    # Which sessions were held out, when the file says.
    data_note: str = ""
    # Library versions the file was written with, when it records them.
    versions: "dict[str, str]" = field(default_factory=dict)
    # The decision cut-off, for the models that have one.
    threshold: "float | None" = None
    requires: str = ""
    available: bool = False
    unavailable_reason: str = ""
    # The honest limitation -- what the headline number does not say.
    caveat: str = ""

    @property
    def n_features(self) -> int:
        return len(self.features)

    @property
    def primary_path(self) -> "Path | None":
        return self.files[0].path if self.files else None


# --- reading the files ------------------------------------------------------

def _saved_path(env_prefix: str, pattern: str, ticker: str, default: "str | None" = None) -> Path:
    """Where one ticker's file lives, mirroring the model modules' own lookup.

    `<ENV>_<TICKER>` relocates one ticker's file; the bare `<ENV>` names a
    single file and so can only answer for the default ticker -- the app's,
    or `default` for a model whose store has its own (Next2h's AMD).
    Pinned against the real `model_path` functions by
    `tests/test_model_catalogue.py`.
    """
    default = (default or apple_models.DEFAULT_TICKER).upper()
    symbol = (ticker or default).upper()
    override = os.environ.get(f"{env_prefix}_{symbol}")
    if not override and symbol == default:
        override = os.environ.get(env_prefix)
    return Path(override or MODEL_DIR / pattern.format(ticker=symbol))


def _read_json(path: Path) -> dict:
    """A sidecar's contents, or `{}` when it is missing or malformed.

    Missing metadata makes a model *less described*, never unavailable: the
    estimator is in the bundle beside it and the trader would still run.
    """
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _read_gzip_json(path: Path) -> dict:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _installed(*modules: str) -> "list[str]":
    """Which of the named importable modules are missing (no import happens)."""
    missing = []
    for name in modules:
        try:
            if find_spec(name) is None:
                missing.append(name)
        except (ImportError, ValueError):
            missing.append(name)
    return missing


def _availability(files: "tuple[ModelFile, ...]", *modules: str) -> "tuple[bool, str]":
    """Whether a spec's files and dependencies are all present, and what is not.

    Deliberately not a load: `find_spec` and `exists` cost nothing, and the
    point of the tab is to be openable without pulling torch into the process.
    """
    missing_files = [f for f in files if not f.exists]
    missing_deps = _installed(*modules)
    if not missing_files and not missing_deps:
        return True, ""
    parts = []
    if missing_files:
        parts.append(
            "missing " + ", ".join(f"{f.role} ({f.path.name})" for f in missing_files)
        )
    if missing_deps:
        parts.append("not installed: " + ", ".join(missing_deps))
    return False, "; ".join(parts)


def format_metric(value: "object | None") -> str:
    """One metric as a string, with the precision its magnitude deserves.

    The numbers on this page span six orders of magnitude -- an AUC of 0.84, a
    day-range MAE of 0.0077 log units, an EMD of 76.7 bps, a Wilcoxon p of 2e-05
    -- so a single format string makes at least one of them unreadable.
    """
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:  # NaN: a metric the training run did not compute
        return "—"
    if number == int(number) and abs(number) < 1e6:
        return f"{int(number):,}"
    magnitude = abs(number)
    if magnitude >= 10:
        return f"{number:,.2f}"
    if magnitude >= 0.01:
        return f"{number:.3f}"
    if magnitude >= 1e-4:
        return f"{number:.5f}"
    return f"{number:.2e}"


# Where `highlow_model` caches its per-session SIP rollups. Mirrored rather
# than imported for the same reason as `_saved_path`: that module imports
# torch. Pinned against `highlow_model.history_path` by the tests.
HIGHLOW_HISTORY_DIR = Path(__file__).resolve().parent.parent / "data" / "highlow"


def _highlow_sessions(ticker: str) -> dict:
    """The cached `{date: {high, low, ...}}` rollups for one ticker, or `{}`."""
    path = HIGHLOW_HISTORY_DIR / f"{ticker.upper()}_sip_sessions.json"
    return (_read_json(path).get("sessions") or {}) if path.exists() else {}


def _window_adr(sessions: dict, start: str, end: str) -> "tuple[float, int]":
    """The mean `adr14` -- mean `log(high / low)` of the previous 14 sessions --
    over the cached sessions dated `start..end`, and how many that is.
    (0.0, 0) when the cache holds none."""
    ranges: "list[tuple[str, float]]" = []
    for day in sorted(sessions):
        try:
            high, low = float(sessions[day]["high"]), float(sessions[day]["low"])
            ranges.append((day, math.log(high / low)))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
    adrs = [
        sum(r for _, r in ranges[i - 14:i]) / 14
        for i in range(14, len(ranges))
        if start <= ranges[i][0] <= end
    ]
    return (sum(adrs) / len(adrs) if adrs else 0.0), len(adrs)


def highlow_error_pct_adr(
    meta: dict, sessions: "dict | None" = None, ticker: str = ""
) -> "tuple[float, int] | None":
    """A HighLow bundle's test-window MAE as a percentage of its ADR, and how
    many sessions that ADR was averaged over -- or None.

    The sidecar grades the model in log units -- a *fraction of the day's
    reference price* -- and records no ADR at all, so the denominator comes
    from the SIP rollups the model itself reads (`data/highlow`). It is the
    model's own `adr14` -- the mean `log(high / low)` of the previous 14
    sessions -- averaged over the test-window sessions the cache holds. Also
    a fraction of the price, so the price cancels and the answer means the
    same thing on a $300 stock and a $25 one -- and it is the unit the rules
    downstream are written in, where the levels and the stop are multiples of
    the range (`apple_trader`).

    An estimate: the sidecar has only the window's mean error, so this is
    mean error over mean ADR rather than the mean of the per-session ratios,
    and the cache may not reach back to the start of the window (it is
    fetched for trading, not for grading). None when there is nothing in the
    window to measure -- a percentage of an assumed range would be worse than
    the raw error.
    """
    test = meta.get("test_metrics") or {}
    window = (meta.get("splits") or {}).get("test") or []
    try:
        mae = float(test["mae_mean"])
        start, end = str(window[0]), str(window[-1])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if sessions is None:
        sessions = _highlow_sessions(ticker or str(meta.get("ticker") or ""))
    adr, n_sessions = _window_adr(sessions, start, end)
    if mae != mae or not adr > 0:
        return None
    return 100.0 * mae / adr, n_sessions


# --- one builder per model --------------------------------------------------

def _open_profile_spec() -> ModelSpec:
    path = Path(
        os.environ.get("OPEN_PROFILE_MODEL") or MODEL_DIR / "open_profile_lgbm.json.gz"
    )
    files = (ModelFile("pack", path),)
    available, reason = _availability(files, "lightgbm")
    pack = _read_gzip_json(path) if path.exists() else {}
    meta = pack.get("metadata") or {}
    levels = pack.get("p_levels") or []
    walk_forward = meta.get("walk_forward_emd_bps") or {}
    metrics: "dict[str, object]" = {
        f"walk-forward EMD (bps) · {name}": value for name, value in walk_forward.items()
    }
    if meta.get("wilcoxon_p_live_vs_atr_climatology") is not None:
        metrics["Wilcoxon p vs ATR climatology"] = meta[
            "wilcoxon_p_live_vs_atr_climatology"
        ]
    if meta.get("n_rows") is not None:
        metrics["training rows"] = meta["n_rows"]
    return ModelSpec(
        key=OPEN_PROFILE_KEY,
        label="Open price profile (LevelsML)",
        summary=(
            "A density model rather than a point forecast: one LightGBM booster per "
            "quantile of the day's volume-weighted price profile, fitted across a "
            "small universe deliberately without ticker dummies so it transfers. The "
            "only model here that is not tied to one symbol, and the only one whose "
            "consumer is a chart rather than a trader."
        ),
        # The only model here fitted across a universe rather than on one
        # symbol -- deliberately without ticker dummies, so it transfers.
        ticker="any",
        ticker_note=(
            "fitted on " + ", ".join(meta.get("universe") or [])
            if meta.get("universe")
            else "fitted to transfer across symbols"
        ),
        project="LevelsML (notebook 11 workflow), mirrors `levelsml/features.py`",
        predicts=(
            "**Where today's volume will trade** — one LightGBM booster per "
            f"volume-quantile of the day's price profile ({len(levels)} of them: "
            f"{', '.join(f'p{p}' for p in levels)}). The predicted quantile function "
            "is turned into a smooth density with a monotone cubic (PCHIP) CDF."
        ),
        target=str(pack.get("target") or "session volume quantiles, bps vs the 9:30 open"),
        algorithm=str(pack.get("model") or "LightGBM, per-quantile L1 (EMD)"),
        family=f"LightGBM quantile boosters (×{len(levels) or 11})",
        consumers=("Live chart — price distribution curve", "Chart overlay — profile range"),
        features=tuple(pack.get("features") or ()),
        inputs=(
            f"≥{21} completed daily bars (the 20-day rolling features) plus today's "
            "9:30 opening print"
        ),
        metrics=metrics,
        headline=(
            "walk-forward EMD (bps)",
            format_metric(walk_forward.get("lgbm live-features")),
        ),
        files=files,
        trained_at=str(meta.get("trained_at") or ""),
        data_note=(
            f"{meta.get('n_rows', '?')} sessions over "
            f"{' → '.join(meta.get('date_range') or ['?', '?'])}, across "
            f"{', '.join(meta.get('universe') or [])}"
            if meta
            else ""
        ),
        versions=(
            {"lightgbm": str(meta["lightgbm_version"])}
            if meta.get("lightgbm_version")
            else {}
        ),
        threshold=None,
        requires="LightGBM",
        available=available,
        unavailable_reason=reason,
        caveat=(
            "76.7 bps walk-forward EMD against 77.8 for an ATR climatology and 84.1 "
            "for a point mass at the open — a small edge over climatology (Wilcoxon "
            "p ≈ 2e-05), not a large one. The full-feature variant scores 75.4; this "
            "pack uses the subset available live."
        ),
    )


def _intraday_vol_spec(ticker: str) -> ModelSpec:
    """IntradayVolatility's export: a time-of-day curve plus a day-range HAR.

    Read straight from the model module's path -- `intraday_vol_model` is pure
    JSON and numpy, so unlike the day-range bundle there is no torch import to
    mirror around.
    """
    path = intraday_vol_model.model_path(ticker)
    files = (ModelFile("model", path),)
    available, reason = _availability(files)
    raw = _read_json(path) if path.exists() else {}
    shape = raw.get("shape") or {}
    day_range = raw.get("day_range") or {}
    params = shape.get("params") or {}
    pooled = day_range.get("walk_forward_pooled") or {}

    metrics: "dict[str, object]" = {}
    if shape.get("profile_r2") is not None:
        metrics["time-of-day profile R²"] = shape["profile_r2"]
    for name, field_ in (
        ("day range walk-forward R² (log)", "r2"),
        ("22-day mean walk-forward R²", "r2_mean22"),
        ("skill vs 22-day mean (MSE)", "skill_vs_mean22"),
    ):
        if pooled.get(field_) is not None:
            metrics[name] = pooled[field_]
    if day_range.get("r2_in_sample") is not None:
        metrics["day range in-sample R²"] = day_range["r2_in_sample"]
    for year, row in (day_range.get("walk_forward") or {}).items():
        metrics[f"walk-forward R² · {year}"] = (row or {}).get("r2")

    def _sample(block: dict) -> str:
        return " → ".join(block.get("sample") or ["?", "?"])

    return ModelSpec(
        key=INTRADAY_VOL_KEY,
        label="Intraday volatility (IntradayVolatility)",
        summary=(
            "How volatile each minute of the session usually is — a five-parameter "
            "power-law curve, widest at the open, flat through midday, with a short "
            "ramp into the close — plus a daily-bar forecast of how wide the whole day "
            "will be. Drawn on the charts as a time-of-day price envelope, on its own "
            "or stretched to the day-range model's high and low."
        ),
        ticker=ticker,
        ticker_note="",
        project="IntradayVolatility, exported by `scripts/export_app_model.py`",
        predicts=(
            "**The shape of volatility through the session** — relative volatility at "
            "each minute, fitted to the 5-minute diurnal variance factor — and **the "
            "day's log high-low range**, from yesterday's, the week's and the month's "
            "ranges plus today's gap. Everything is known at the open and fixed for "
            "the day."
        ),
        target="√s(t) = a + b(1+t)^−α + c·e^−(390−t)/κ  ·  log ln(H/L)",
        algorithm=(
            f"power decay + close ramp (α {params.get('alpha', float('nan')):.2f}, "
            f"κ {params.get('kappa', float('nan')):.1f} min) by least squares; "
            "log-HAR on daily ranges by OLS"
        ),
        family="Power-law profile + HAR",
        consumers=(
            "Chart overlay — predicted intraday range",
            "Chart overlay — intraday range × day range",
        ),
        features=tuple((day_range.get("features") or {}).keys()),
        inputs="22 completed daily bars plus today's opening print",
        metrics=metrics,
        headline=("day range walk-forward R²", format_metric(pooled.get("r2"))),
        files=files,
        trained_at=str(raw.get("created") or ""),
        data_note=(
            f"Profile fitted on {shape.get('sessions', '?')} sessions, {_sample(shape)}; "
            f"day-range HAR on {day_range.get('sessions', '?')} sessions, "
            f"{_sample(day_range)}, walk-forward over "
            f"{', '.join(day_range.get('walk_forward') or {}) or '?'}"
            if raw
            else ""
        ),
        versions={},
        threshold=None,
        requires="nothing beyond numpy",
        available=available,
        unavailable_reason=reason,
        caveat=(
            f"The time-of-day shape is the strong half (profile R² "
            f"{format_metric(shape.get('profile_r2'))}, and notebook 03 found it stable "
            "across years). The day-range forecast is the weak half: refitted on daily "
            "bars because the app keeps no minute history, it explains "
            f"{format_metric(pooled.get('r2'))} of a test year's variance in log range "
            f"and removes {format_metric(pooled.get('skill_vs_mean22'))} of a 22-day "
            "mean's error — so for the band's width, prefer the day-range model's high "
            "and low. Nothing here updates during the session."
        ),
    )


# The network checkpoints a HighLow bundle may ship beside its joblib.
_HIGHLOW_NETS = {"nbeats": "N-BEATS", "nhits": "N-HiTS"}


def _highlow_group_inputs(meta: dict) -> "list[str]":
    """What a HighLow bundle's custom feature groups read beyond its own SIP
    history, one clause per group its nets read (`custom_features_kept`).
    Column prefixes stand in for `highlow_model.GROUP_COLS`, which needs torch."""
    kept = set(meta.get("custom_features_kept") or ())
    sip_opening = str(meta.get("opening_feed") or "sip").lower() == "sip"
    out = []
    if meta.get("peers") and kept & {"lead_or_ret_adr", "theme_or_ret", "theme_gap", "theme_range",
                                     "theme_dispersion", "beta_theme63", "own_vs_theme"}:
        # An IEX-opening notebook reads its peers on IEX, a SIP-opening one on SIP
        out.append(f"; the same first minutes of its theme peers {', '.join(meta['peers'])} "
                   f"(from {'SIP' if sip_opening else 'IEX'}), with their SIP history")
    if any(c.startswith("mkt_") or c in {"rel_vol", "beta63", "corr63", "idio_or_ret_adr", "idio_gap_adr"}
           for c in kept):
        out.append(f"; {meta.get('market_proxy') or 'SPY'}'s first minutes and SIP history")
    if any(c.startswith("pm_") for c in kept):
        out.append("; this morning's SIP pre-market to 09:19")
    if any(c.startswith("ah_") for c in kept):
        out.append("; the previous evening's after-hours")
    if kept & {"or_vwap_pos", "or_first_bar_share", "or_trades_rel", "or_size_rel", "gap_fill"}:
        out.append("; the first minutes' trade counts and VWAP")
    return out


def _hybrid_consumers(key: str, ticker: str) -> "tuple[str, ...]":
    """The hybrids on `ticker` that `key` is half of, as consumer lines: a
    hybrid has no card of its own (`specs`), so its parts' cards name it."""
    out = []
    for hybrid in apple_models.MODELS.values():
        if not hybrid.covers(ticker) or key not in (hybrid.signal_of, hybrid.levels_of):
            continue
        voter = apple_models.get(hybrid.levels_of).label.replace(" model", "")
        out.append(
            f"Apple Trader — {hybrid.label} (its buy level votes on GoodMoments' buys after 9:35)"
            if key == hybrid.levels_of
            else f"Apple Trader — {hybrid.label} (GoodMoments' rules, {voter} voting on buys "
            "after 9:35)"
        )
    return tuple(out)


def _highlow_spec(ticker: str) -> ModelSpec:
    path = _saved_path("APPLE_HIGHLOW_MODEL", "highlow15m_{ticker}.joblib", ticker)
    meta = _read_json(path.with_suffix(".json"))
    # Only the networks the blend weights have to be on disk (INTC ships
    # N-HiTS alone); a sidecar without weights predates the choice: N-BEATS.
    shipped = [k for k, w in (meta.get("weights") or {"nbeats": 1}).items() if w and k in _HIGHLOW_NETS]
    files = (
        ModelFile("bundle", path),
        *(ModelFile(f"{_HIGHLOW_NETS[k]} weights", path.with_name(f"{path.stem}_{k}.pt")) for k in shipped),
        ModelFile("metadata", path.with_suffix(".json")),
    )
    available, reason = _availability(files, "torch", "lightgbm", "sklearn", "joblib")
    test = meta.get("test_metrics") or {}
    metrics = {k: v for k, v in test.items()}
    if meta.get("walk_forward_mae_mean") is not None:
        metrics["walk-forward MAE"] = meta["walk_forward_mae_mean"]
    # Sidecars from 2026-10-03 on (NVDA's and later) carry the notebook's own score in
    # ADR units, per session; older ones only the log MAE, put over the cached ADR.
    exact = test.get("mae_adr_mean")
    measured = None if exact is not None else highlow_error_pct_adr(meta, ticker=ticker)
    error_pct = float(exact) if exact is not None else measured[0] if measured else None
    if error_pct is not None:
        # First: it is the headline.
        metrics = {"MAE (% of ADR)": error_pct, **metrics}
    weights = {k: w for k, w in (meta.get("weights") or {}).items() if w}
    data = meta.get("data") or {}
    model = apple_models.get(apple_models.HIGHLOW_KEY)
    return ModelSpec(
        key=apple_models.HIGHLOW_KEY,
        label=model.label,
        summary=model.summary,
        ticker=ticker,
        ticker_note="",
        project="HighLow_5m, mirrors `highlow`",
        predicts=(
            "Where the **whole session's** high and low will land, called once at "
            "9:35 and measured from the 9:35 price in 14-day average ranges. It "
            "forecasts the *width* of the day well and its centre only roughly."
        ),
        target="up = log(high / close5) / adr14, down = log(close5 / low) / adr14",
        algorithm=(
            "Weighted blend "
            + " + ".join(f"{w:g} {k}" for k, w in weights.items())
            + ", L1 loss, clipped to contain the observed 5-minute range"
        ),
        family="LightGBM + N-BEATS blend",
        consumers=(
            ("Apple Trader — day-range strategy",)
            + _hybrid_consumers(apple_models.HIGHLOW_KEY, ticker)
            + ("Chart overlay — predicted day range (HighLow)",)
        ),
        features=tuple(list(meta.get("features") or []) + list(meta.get("sequence_channels") or [])),
        inputs=(
            f"~127 sessions of SIP minute bars rolled up to daily (a "
            f"{meta.get('lookback', 32)}-day sequence inside it) + the first "
            f"{meta.get('opening_minutes', 5)} minutes of today"
            + (
                f", read from {str(meta['opening_feed']).upper()}"
                if str(meta.get("opening_feed") or "sip").lower() != "sip" else ""
            )
            + "".join(_highlow_group_inputs(meta))
        ),
        metrics=metrics,
        headline=(
            ("MAE (% of ADR)", f"{error_pct:.1f}%")
            if error_pct is not None
            # No SIP history cached yet (it is fetched on the first forecast):
            # the dollar error, then the raw one, rather than an assumed range.
            else ("MAE ($ per extreme)", f"${float(test['mae_usd_mean']):,.2f}")
            if test.get("mae_usd_mean") is not None
            else ("MAE (log units)", format_metric(test.get("mae_mean")))
        ),
        files=files,
        trained_at=str(meta.get("created") or ""),
        data_note=(
            f"Fitted through {data.get('fit_through', '?')} on {data.get('sessions', '?')} "
            f"sessions · held out {' – '.join(meta.get('held_out_week') or []) or '?'}"
            if meta
            else ""
        ),
        versions={},
        threshold=None,
        requires=model.requires,
        available=available,
        unavailable_reason=reason,
        caveat=(
            (
                f"Misses each extreme by about {error_pct:.0f}% of a typical day's "
                f"range — the ADR averaged over the {measured[1]} test-window sessions "
                "in the local SIP cache, so an estimate. "
                if measured
                else f"Misses each extreme by {error_pct:.0f}% of that day's 14-day range "
                "on average (the notebook's own score). "
                if error_pct is not None
                else ""
            )
            + f"MAE {format_metric(test.get('mae_mean'))} log units on the "
            f"{', '.join((meta.get('splits') or {}).get('test') or []) or 'test'} window"
            + (
                ", against TimeToChange3's published "
                f"{format_metric(meta.get('ttc3_published_test_mae_mean'))}"
                if meta.get("ttc3_published_test_mae_mean") is not None
                else ""
            )
            + ". The shipped trading distances are ML Lab Tuning picks on a few weeks of "
            "tape (`config.APPLE_TRADER_TUNED_LEVELS`), scored in sample."
        ),
    )


def _highlow2_spec(ticker: str) -> ModelSpec:
    path = _saved_path("APPLE_HIGHLOW2_MODEL", "highlow2_5m_{ticker}.joblib", ticker)
    files = (
        ModelFile("bundle", path),
        ModelFile("metadata", path.with_suffix(".json")),
    )
    available, reason = _availability(files, "lightgbm", "joblib")
    meta = _read_json(path.with_suffix(".json"))
    # The notebook's sidecar carries no score; the copy in Code/Models has the
    # notebook's own `models.score` of its test window added (`test_metrics_note`).
    test = meta.get("test_metrics") or {}
    metrics = {k: v for k, v in test.items()}
    error_pct = test.get("mae_adr_mean")
    if error_pct is not None:
        # First, as on the other day-range rows: it is the headline. Exact here
        # rather than estimated -- the notebook divides each session's dollar
        # miss by that session's own 14-day range.
        metrics = {"MAE (% of ADR)": error_pct, **metrics}
    for window, change in (meta.get("walk_forward_vs_highlow5m") or {}).items():
        metrics[f"walk-forward vs HighLow_5m · {window}"] = change
    # A ticker HighLow_5m never had a model for (GOOG) is compared with that
    # notebook's recipe refitted on this one's data instead.
    for window, change in (meta.get("walk_forward_vs_highlow5m_recipe_on_this_data") or {}).items():
        metrics[f"walk-forward vs HighLow_5m's recipe · {window}"] = change
    # A bundle with a rest-of-session head hands the trader that head's
    # forecast, so its `test_metrics` are the rest head's, against the extremes
    # after 9:35; the day head's sit beside them.
    rest = bool(meta.get("rest_head"))
    day_pct = (meta.get("test_metrics_day") or {}).get("mae_adr_mean")
    for k, v in (meta.get("test_metrics_day") or {}).items():
        metrics[f"day head · {k}"] = v
    for window, change in ((meta.get("rest_head") or {}).get("walk_forward_vs_day_head_as_rest") or {}).items():
        metrics[f"rest head vs day head read as the rest · {window}"] = change
    weights = {k: w for k, w in (meta.get("weights") or {}).items() if w}
    data = meta.get("data") or {}
    rows = meta.get("training_rows") or {}
    test_window = " – ".join(meta.get("test_window") or []) or "?"
    model = apple_models.get(apple_models.HIGHLOW2_KEY)
    return ModelSpec(
        key=apple_models.HIGHLOW2_KEY,
        label=model.label,
        summary=model.summary,
        ticker=ticker,
        ticker_note=(
            f"Trained on {ticker} with {', '.join(meta['training_pool'])} pooled in, each in its "
            "own 14-day-range units"
            if meta.get("training_pool") else ""
        ),
        project="HighLow2_5m, mirrors `highlow2`",
        predicts=(
            (
                "Where the high and low **after 9:35** will land — from the 9:35 bar to the "
                "close, what a 9:35 order can still reach — and, from a second head, the "
                "whole session's. Apple Trader's levels hang off the first pair. "
                if rest else "Where the **whole session's** high and low will land. "
            )
            + "Called once at 9:35 from IEX's first five minutes, the pre-market and the "
            "SIP daily history, measured from the 9:35 price in 14-day average ranges. "
            "Fitted with shock days left out, so it forecasts an ordinary day's width — on "
            "the day after earnings it has nothing to say about the news."
        ),
        target=(
            "rest_up = log(rest_high / close5) / adr14, rest_down = log(close5 / rest_low) / adr14 "
            "(rest = 9:35 bar to the close); day head: up = log(high / close5) / adr14, "
            "down = log(close5 / low) / adr14"
            if rest else "up = log(high / close5) / adr14, down = log(close5 / low) / adr14"
        ),
        algorithm=(
            f"LightGBM, L1 loss, averaged over {len(weights) or '?'} seeds "
            f"({', '.join(str(s) for s in meta.get('seeds') or []) or '?'}), "
            + (
                "one pair per head; the rest head kept on the right side of the 9:35 price "
                "and inside the day forecast, the day head clipped to contain the observed "
                "5-minute range"
                if rest else "clipped to contain the observed 5-minute range"
            )
        ),
        family="LightGBM (3 seeds)",
        consumers=(
            ("Apple Trader — day-range strategy",)
            + _hybrid_consumers(apple_models.HIGHLOW2_KEY, ticker)
            + ("Chart overlay — predicted range after 9:35 (HighLow2)" if rest
               else "Chart overlay — predicted day range (HighLow2)",)
        ),
        features=tuple(meta.get("features") or []),
        inputs=(
            "~127 sessions of SIP minute bars rolled up to daily, the IEX openings of the "
            "last 28, and the pre-market of the last 20; today's first 5 minutes from IEX, "
            "SIP's pre-market to 09:19, IEX's 09:20–09:29 and last evening's after-hours"
        ),
        metrics=metrics,
        headline=(
            ("MAE (% of ADR)", f"{float(error_pct):.1f}%")
            if error_pct is not None
            else ("MAE (log units)", format_metric(test.get("mae_mean")))
        ),
        files=files,
        trained_at=str(meta.get("created") or ""),
        data_note=(
            f"Fitted through {data.get('fit_through', '?')} on {sum(rows.values()) or '?'} sessions "
            f"({rows.get(ticker, '?')} {ticker}) from {data.get('first_row', '?')}, shock days "
            f"out · tested {test_window} · traded {' – '.join(meta.get('traded_week') or []) or '?'}"
            if meta
            else ""
        ),
        versions={},
        threshold=None,
        requires=model.requires,
        available=available,
        unavailable_reason=reason,
        caveat=(
            (
                f"Misses each extreme by about {float(error_pct):.0f}% of a typical day's range "
                f"on its {test.get('n', '?')}-session test window ({test_window}). "
                if error_pct is not None
                else ""
            )
            + (
                "That is the rest of the session's forecast against the extremes after 9:35, "
                "a harder question than the day's (the opening's extremes are not given to "
                "it), so it does not compare with the day-range rows"
                + (
                    f"; the day head misses by {float(day_pct):.0f}%. "
                    if day_pct is not None else ". "
                )
                + "The notebook found the rest head no better than reading the day forecast as "
                "the rest, and ships it because a rest-of-session forecast was asked for. "
                if rest else ""
            )
            + "Level with HighLow_5m over the notebook's walk-forward and slightly ahead — "
            "its README calls it parity with a small edge, not a clear win. The shipped "
            "trading distances were never swept on this forecast."
        ),
    )


# Each GoodMoments notebook's verdict on its model and on the rules it chose
# (FinNotebooks/GoodMoments/README.md), shown as the card's caveat.
_GOODMOMENTS_CAVEATS = {
    "AAPL": (
        "A thin edge that holds out of sample: test AUC 0.685 against 0.672 for the clock "
        "alone, 0.585 within the same half hour — most of what can be known is the time of "
        "day and the volatility. Traded on its edge over the time-and-volatility twin it "
        "made +$496 on the 199 test sessions at $10,000 a trade, beating two thirds of "
        "placebos; holding AAPL made almost four times as much."
    ),
    "AMD": (
        "Adds next to nothing to time and volatility: test AUC 0.712 against 0.710. Traded "
        "on its edge (AAPL's rules, a 0.5 ADR stop) it made +$1,342 on the 199 test sessions, "
        "beating 56% of placebos; holding AMD made +$6,465."
    ),
    "NVDA": (
        "Its 12 own features help a little (test log loss 0.6131, 0.6146 without them), but "
        "time and volatility alone forecast better out of sample (0.6082; AUC 0.713 against "
        "0.706). Traded on its edge (enter +0.10, take and stop 0.2 ADR) it lost $341 on the "
        "199 test sessions — 94 takes against 93 stops, a coin toss, negative at any cost "
        "above about 0.2 bps a side."
    ),
    "MU": (
        "A second look, not a clean test: MU's own features were designed after the first "
        "pass's 2026 test had been seen. It beats time and volatility (test log loss 0.6072 "
        "against 0.6127) and ties the unfitted last-hour random walk (0.6077). Traded on its "
        "edge (enter +0.08, out under −0.02, stop 0.3, take 0.2 ADR) it lost $505 on the 199 "
        "test sessions, beating 28% of placebos; the first pass's model had made +$1,874."
    ),
}
# What NVDA's and MU's own features read beyond the shared inputs.
_GOODMOMENTS_OWN_INPUTS = {
    "NVDA": (
        "; the same tapes of QQQ, SMH, AMD, AVGO, TSM and MU (their session so far, NVDA's "
        "60-session beta and 20-session strength against SMH), SIP's trade counts (the "
        "15-minute trade size, read 15 minutes back), Yahoo's earnings dates (sessions to and "
        "since a report) and the nearest expiry's pin and the call volume from the option bars"
    ),
    "MU": "; SMH's tapes, for the volatility clock read off its session so far",
}


def _goodmoments_spec(ticker: str) -> ModelSpec:
    path = _saved_path("APPLE_GOODMOMENTS_MODEL", "goodmoments_{ticker}.joblib", ticker)
    twin = path.with_name(f"{path.stem}_timevol.joblib")
    files = (
        ModelFile("bundle", path),
        ModelFile("metadata", path.with_suffix(".json")),
        ModelFile("time-and-volatility twin", twin),
    )
    available, reason = _availability(files, "lightgbm", "scipy", "joblib")
    meta = _read_json(path.with_suffix(".json"))
    scores = meta.get("test_scores") or {}
    metrics: "dict[str, object]" = {f"test · {name}": value for name, value in scores.items()}
    params = meta.get("params") or {}
    window = meta.get("fit_window") or []
    model = apple_models.get(apple_models.GOODMOMENTS_KEY)
    return ModelSpec(
        key=apple_models.GOODMOMENTS_KEY,
        label=model.label,
        summary=model.summary,
        ticker=ticker,
        ticker_note="",
        project="GoodMoments, mirrors `goodmoments`",
        predicts=(
            "At the close of every bar of the regular session, the **probability that a later "
            "bar of the same session trades at least 0.2 ADR above this bar's close** (ADR: the "
            "mean log high-to-low range of the previous 14 sessions). Beside it, the same trees "
            "on the clock and today's volatility alone; the trader buys on the difference."
        ),
        target=str(meta.get("target") or "y = 1 if max(high[t+1 .. close]) >= close[t] * exp(0.2 ADR)"),
        algorithm=(
            f"LightGBM, binary log loss, {params.get('num_leaves', '?')} leaves, "
            f"{meta.get('n_trees', '?')} trees, leaves of at least "
            f"{params.get('min_child_samples', '?')} rows, learning rate "
            f"{params.get('learning_rate', '?')}; the time-and-volatility twin is the same recipe "
            "on `frac_left` and `p_reach`"
        ),
        family="LightGBM classifier + time/vol twin",
        consumers=(
            ("Apple Trader — probability strategy (GoodMoments rules)",)
            + _hybrid_consumers(apple_models.GOODMOMENTS_KEY, ticker)
            + ("Chart overlay — GoodMoments edge and buy signals",)
        ),
        features=tuple(meta.get("features") or []),
        inputs=(
            "Today's session as the basic plan shows it at each bar's close — SIP to 15 minutes "
            "back, IEX since (IEX volume scaled to SIP's) — plus ~130 days of SIP minute bars "
            "(yesterday's candle, the 7- to 60-session averages and momentum, the 14-day range, "
            "three volume-profile POCs, same-minute volume and variance norms over 20 sessions); "
            "last night's option positioning (put/call volume, 30-day implied vol, dealer gamma "
            "re-read at the live price), from Alpaca's daily option bars; Yahoo's analyst price "
            "targets stamped before the bar" + _GOODMOMENTS_OWN_INPUTS.get(ticker, "")
        ),
        metrics=metrics,
        headline=(
            ("AUC within 30 min, test", f"{float(scores['auc_30min']):.3f}")
            if scores.get("auc_30min") is not None else None
        ),
        files=files,
        trained_at=str(window[-1]) if window else "",
        data_note=(
            f"Fitted {' – '.join(window)} · tested walk-forward 1 Jan – 16 Oct 2026 "
            + ("(199 sessions, 77,411 bars)" if ticker == "AAPL" else "(199 sessions)")
            if window else ""
        ),
        versions={},
        threshold=None,
        requires=model.requires,
        available=available,
        unavailable_reason=reason,
        caveat=_GOODMOMENTS_CAVEATS.get(ticker, ""),
    )


_NEXT2H_CAVEATS = {
    "AMD": (
        "The forecasts beat the volatility clock alone by only 1-1.4% on the 2026 test (each "
        "misses by about 59 bps): most of what can be known about the next two hours is the "
        "time of day and how volatile today has been. The rules' test — 68 trades, +$1,049 "
        "at $10,000 a trade, Sharpe 1.52 — beat 90% of placebo runs (p ≈ 0.10): suggestive, "
        "not conclusive. Only 48% of the 180 rule sets made money on validation, and holding "
        "AMD over the same hours made +$2,164."
    ),
    "MU": (
        "The forecasts beat the per-minute median of past targets clearly (high −4.8%, low "
        "−3.6% on the 2026 test) but the low model's trees are no better than the clock alone "
        "there. MU's forecasts almost never show more room up than down, so the notebook's "
        "headline rule sold short into a stock that nearly tripled (−$5,009). The long-only rule "
        "run here was added after that result had been seen: 420 test trades, +$884 at $10,000 "
        "a trade (Sharpe 0.31), beating 79% of placebos (p ≈ 0.21) — no edge beyond luck after "
        "3 bps a side, and far behind holding MU (+$3,803). Only 24% of its rule sets made "
        "money on validation."
    ),
    "GOOG": (
        "The high forecast beats the per-minute median of past targets (−3.8% on the 2026 "
        "test) but it is the clock alone; the low model chosen on validation is 1.3% worse "
        "than the plain clock on the test. GOOG's forecasts rarely show more room up than "
        "down, so the notebook's headline rule sold short into a rising stock (−$716). The "
        "long-only rule run here was declared before the test: 318 trades, +$304 at $10,000 a "
        "trade (Sharpe 0.32), beating 87% of placebos (p ≈ 0.13), yet 97% of its rule sets "
        "lost on validation, it turns negative at 3 bps a side, and it was positive in only 1 "
        "of 5 random seeds. Holding GOOG made +$1,356. No edge."
    ),
    "AAPL": (
        "The forecasts beat the per-minute median of past targets (−2.5% high, −2.6% low on "
        "the 2026 test), but the high is the clock alone and the low only 0.3% better than "
        "it. GOOG was tried as AAPL's peer and none of its features reaches either model. "
        "AAPL's forecasts hardly ever show more room up than down (the ratio tops out at "
        "1.015 on the test), so the long-only rule run here, declared before the test at "
        "1.047, made no test trade, and none of its 45 rule sets made money on validation. "
        "The notebook's headline rule sold short on 5 test sessions of high implied "
        "volatility (+$404); holding AAPL made +$2,256. No long edge: lower the entry only "
        "as an experiment."
    ),
}


def _next2h_spec(ticker: str) -> ModelSpec:
    """Next2h: one JSON pack carrying both sides, the rules and the check rows."""
    path = _saved_path("APPLE_NEXT2H_MODEL", "next2h_{ticker}.json", ticker, default="AMD")
    files = (ModelFile("pack", path),)
    pack = _read_json(path)
    high, low = pack.get("high") or {}, pack.get("low") or {}

    def library(side: dict) -> "str | None":
        return side.get("library") or ("lgb" if side.get("booster") else None) if side.get("features") else None

    libs = {library(high), library(low)} - {None}
    available, reason = _availability(files, *(["lightgbm"] if "lgb" in libs else []), "scipy")
    hmeta, lmeta = high.get("meta") or {}, low.get("meta") or {}
    rules, test = pack.get("rules") or {}, pack.get("test") or {}
    metrics: "dict[str, object]" = {}
    for side, meta in (("high", hmeta), ("low", lmeta)):
        for window in ("validation", "test"):
            for name, value in (meta.get(window) or {}).items():
                if isinstance(value, (int, float)):
                    metrics[f"{side} · {window} · {name}"] = value
    for name in ("trades", "win rate", "net bps / trade", "P&L", "Sharpe", "max drawdown", "stopped"):
        if test.get(name) is not None:
            metrics[f"rules · test · {name}"] = test[name]
    trained = hmeta.get("trained_on") or []
    model = apple_models.get(apple_models.NEXT2H_KEY)
    test_high = (hmeta.get("test") or {}).get("MAE (bps)")

    def described(side: dict, meta: dict) -> str:
        k = f"k = {float(side.get('k') or float('nan')):.4f}"
        lib, params = library(side), meta.get("params") or {}
        feats, used = side.get("features") or [], side.get("splits_on")
        on = (f"{len(feats)} features (its trees split on {len(used)}: {', '.join(used)})"
              if used is not None and len(used) < len(feats) else f"{len(feats)} features")
        if lib == "lgb":
            return (f"LightGBM, {str(meta.get('objective', '?')).upper()} loss, on "
                    f"{on}, {params.get('num_leaves', '?')} leaves, "
                    f"{side.get('n_trees', '?')} trees, leaves of at least "
                    f"{params.get('min_child_samples', '?')} rows, learning rate "
                    f"{params.get('learning_rate', '?')}, {k}")
        if lib == "xgb":
            return (f"XGBoost, {str(meta.get('objective', '?')).upper()} loss, on "
                    f"{on}, depth {params.get('max_depth', '?')}, "
                    f"{side.get('n_trees', '?')} trees, child weight at least "
                    f"{params.get('min_child_weight', '?')}, learning rate "
                    f"{params.get('learning_rate', '?')}, {k}")
        return f"the clock alone, {k} (no tree model beat it on validation)"

    lib_names = {"lgb": "LightGBM", "xgb": "XGBoost"}
    with_trees = [(name, lib_names[library(side)]) for name, side in (("high", high), ("low", low))
                  if library(side) in lib_names]
    headline_rule = (rules.get("headline") or {})
    return ModelSpec(
        key=apple_models.NEXT2H_KEY,
        label=model.label,
        summary=model.summary,
        ticker=ticker,
        project="Next2h, mirrors `next2h`",
        predicts=(
            "At the close of every bar from 09:34 to 13:59, **how far the price reaches up and "
            "down over the next two hours**: the highest high and the lowest low of the next 120 "
            "bars, as log distances from the bar's close in ADRs (the mean log high-to-low range "
            "of the previous 14 sessions). The trader buys when the room up is enough more than "
            "the room down."
        ),
        target=(
            f"up = {(pack.get('question') or {}).get('up', 'log(max high[m+1..m+120] / close[m]) / ADR')}; "
            f"dn = {(pack.get('question') or {}).get('dn', 'log(close[m] / min low[m+1..m+120]) / ADR')}"
        ),
        algorithm=(
            f"Both: k × the volatility clock × what a model adds. High: {described(high, hmeta)}. "
            f"Low: {described(low, lmeta)}."
        ),
        family="Volatility clock" + "".join(f" + {lib} ({name})" for name, lib in with_trees),
        consumers=(
            "Apple Trader — room strategy (Next2h rules)",
            "Chart overlay — Next2h 2-hour high and low, buy signals",
        ),
        # what the trees split on (a whole-pool model takes 87 and reads 8: AAPL's low)
        features=tuple(dict.fromkeys([*(high.get("splits_on", high.get("features")) or []),
                                      *(low.get("splits_on", low.get("features")) or [])])),
        inputs=(
            "Today's session as the basic plan shows it at each bar's close — SIP to 15 minutes "
            "back, IEX since (IEX volume scaled to SIP's) — and this morning's pre-market the same "
            "way; ~130 days of SIP minute bars (the 14-day range, yesterday's volatility, the "
            "same-minute variance and volume norms over 20 sessions, past FOMC afternoons' "
            "scaling); last night's option positioning (the call wall, dealer gamma re-read at "
            "the live price), from Alpaca's daily option bars; Yahoo's analyst actions of the "
            "past week"
        ),
        metrics=metrics,
        headline=("high MAE, test", f"{float(test_high):.1f} bps") if test_high is not None else None,
        ticker_note=(
            f"Rule: long when the room up ≥ {rules.get('rr', '?')} × the room down, take "
            f"{rules.get('kappa', '?')} × the room up, stop {rules.get('lam', '?')} × the room down "
            f"({rules.get('sides', '?')}). Its notebook's headline pick was rr {headline_rule.get('rr')}, "
            f"take {headline_rule.get('kappa')}, stop {headline_rule.get('lam')} on "
            f"{headline_rule.get('sides')} sides: {headline_rule.get('note', '')}."
            if headline_rule else ""
        ),
        files=files,
        trained_at=str(trained[-1]) if trained else "",
        data_note=(
            f"Fitted {' – '.join(trained)} · rules chosen on {rules.get('chosen_on', '?')} · "
            f"tested {test.get('from', '?')} – {test.get('through', '?')} "
            f"({test.get('sessions', '?')} sessions)"
            if trained else ""
        ),
        versions={},
        threshold=None,
        requires=model.requires,
        available=available,
        unavailable_reason=reason,
        caveat=_NEXT2H_CAVEATS.get(ticker.upper(), (
            "Most of what can be known about the next two hours is the time of day and how "
            "volatile today has been: the models beat the volatility clock alone by little."
        )),
    )


def _goodmoments5_spec(ticker: str) -> ModelSpec:
    from . import goodmoments5_model as gm5

    model = apple_models.get(apple_models.GOODMOMENTS5_KEY)
    path = gm5.model_path(ticker)
    pack = gm5.read_pack(path) if model.covers(ticker) else None
    meta = (pack or {}).get("metadata", {})
    scores = meta.get("test_metrics", {})
    available = pack is not None and not _installed("lightgbm")
    return ModelSpec(
        key=model.key, label=model.label, ticker=ticker, ticker_note="", project="GoodMoments5",
        summary=model.summary, predicts="Probability that a strictly later MU high reaches the barrier.",
        target="max(high after this minute through the close) ≥ close + 0.15 × ADR14",
        algorithm="LightGBM binary classifier on the clock and realized volatility.",
        family="LightGBM", features=tuple(gm5.FEATURES),
        consumers=("Apple Trader and Orchestra", "Chart overlay — GoodMoments5 probability"),
        inputs=(
            "Completed MU minutes and 75 prior SIP sessions. Each minute's usual variance "
            "comes from the previous 60 sessions, normalized by each day's prior 14-day range."
        ),
        metrics=scores, headline=("Test log loss", format_metric(scores.get("log_loss"))),
        files=(ModelFile("pack", path),), requires=model.requires, available=available,
        unavailable_reason="" if available else apple_models.unavailable_reason(model.key, ticker),
        data_note=(
            f"Fitted through {meta['fit_through']} · tested {' – '.join(meta['test_window'])} "
            f"({meta['test_sessions']} sessions)" if meta else ""
        ),
        caveat=(
            "The notebook used consolidated bars. Recent live bars can come from IEX. "
            "The application trades at broker fills and retains its own risk controls."
        ),
    )


def _highlow3_spec(ticker: str) -> ModelSpec:
    from . import highlow3_model

    model = apple_models.get(apple_models.HIGHLOW3_KEY)
    path = highlow3_model.model_path(ticker)
    files = (ModelFile("pack", path),)
    pack = highlow3_model.read_pack(path) if model.covers(ticker) else None
    available = pack is not None
    reason = "" if available else apple_models.unavailable_reason(model.key, ticker)
    pack = pack or {}
    meta = pack.get("metadata") or {}
    data = meta.get("data") or {}
    window = " – ".join(meta.get("test_window") or [])
    test = meta.get("test_metrics") or {}
    features = tuple(dict.fromkeys(
        name for side in ("high", "low") for name in (pack.get(side) or {}).get("columns", [])
    ))
    return ModelSpec(
        key=model.key, label=model.label, summary=model.summary, ticker=ticker, ticker_note="",
        project="HighLow3",
        predicts=(
            "The full regular session's high and low as log distances in basis points "
            "from the 09:34 close. Each estimate must include the extreme already seen."
        ),
        target="up = 10,000 × log(high / close5), down = 10,000 × log(close5 / low)",
        algorithm=(
            "Median regression for upside divided by the 14-session mean log range, "
            "adjusted for time remaining. Autoregressive ridge for log(1 + downside)."
        ),
        family="Median regression + ridge",
        consumers=("Apple Trader — day-range strategy", "Chart overlay — predicted day range (HighLow3)"),
        features=features,
        inputs=(
            "The first five AAPL and QQQ bars and prior SIP sessions, including short days. "
            "QQQ uses IEX while SIP is delayed. The low uses past declines from each day's "
            "09:34 close over one, five and 21 sessions and a 14-span exponential mean."
        ),
        metrics=test,
        headline=("MAE (USD)", format_metric(test.get("mae_usd_mean"))),
        files=files, trained_at=meta.get("created", ""), versions=meta.get("versions", {}),
        data_note=(
            f"Fitted on {data.get('sessions', '?')} sessions through {data.get('fit_through', '?')} "
            f"· tested {window} ({meta.get('test_sessions', '?')} sessions)" if meta else ""
        ),
        requires=model.requires, available=available, unavailable_reason=reason,
        caveat=(
            "The two point estimates enclosed both actual extremes on only 16.4% of test "
            "sessions. The notebook's separate paper trading policy lost 9.71% after costs. "
            "Apple Trader uses its own entries and exits."
        ),
    )


def _highlow_chain_spec(ticker: str) -> ModelSpec:
    """HighLow Chain: HighLow2's card is its own; this one describes the two
    window models it hands the forecast to and how the three are strung."""
    day = _saved_path("APPLE_HIGHLOW2_MODEL", "highlow2_5m_{ticker}.joblib", ticker)
    one = _saved_path("APPLE_HIGHLOW_1H_MODEL", "highlow_1h_{ticker}.joblib", ticker)
    four = _saved_path("APPLE_HIGHLOW_4H_MODEL", "highlow_4h_{ticker}.joblib", ticker)
    files = (
        ModelFile("HighLow2 bundle", day),
        ModelFile("HighLow_1h bundle", one),
        ModelFile("HighLow_1h metadata", one.with_suffix(".json")),
        ModelFile("HighLow_4h bundle", four),
        ModelFile("HighLow_4h metadata", four.with_suffix(".json")),
    )
    available, reason = _availability(files, "lightgbm", "joblib")
    metas = {"1h": _read_json(one.with_suffix(".json")), "4h": _read_json(four.with_suffix(".json"))}
    metrics: "dict[str, object]" = {}
    for head, meta in metas.items():
        for name, value in (meta.get("walk_forward") or {}).items():
            metrics[f"{head} · {name}"] = value
    holdout = {
        head: (meta.get("walk_forward") or {}).get(f"2026 to 4 Sep (holdout) | HighLow_{head}")
        for head, meta in metas.items()
    }
    features = tuple(dict.fromkeys(
        f for meta in metas.values() for f in ((meta.get("recipe") or {}).get("features") or [])
    ))
    model = apple_models.get(apple_models.HIGHLOW_CHAIN_KEY)
    return ModelSpec(
        key=apple_models.HIGHLOW_CHAIN_KEY,
        label=model.label,
        summary=model.summary,
        ticker=ticker,
        ticker_note=(
            f"Each window model trained on {ticker} with "
            f"{', '.join((metas['1h'].get('recipe') or {}).get('pool') or []) or 'five mega-caps'} "
            "pooled in at half weight"
        ),
        project="HighLow2_5m + HighLow_1h + HighLow_4h, mirrors `highlow2`, `highlow1h`, `highlow4h`",
        predicts=(
            "Where the high and low will land, asked three times over: at 9:35 of the **whole "
            "session** (HighLow2), and every five minutes of **what is left of a window** — from "
            "10:30 to 13:25 of the bars until 13:30 (HighLow_1h), from 13:30 to 15:55 of the "
            "bars until the close (HighLow_4h). Each window forecast replaces the last in Apple "
            "Trader's day range, and the levels are rebuilt from it."
        ),
        target=(
            "up = log(win_high / price) / scale, down = log(price / win_low) / scale, "
            "scale = adr14 × √(minutes left / 390), price = the last print a basic plan sees "
            "(SIP to 15 minutes back, IEX since); the 4h model's trees correct the median past "
            "excursion at this minute"
        ),
        algorithm=(
            "LightGBM, L1 loss weighted by the scale (the metric itself), three seeds averaged: "
            "depth-2 trees on 28 features (1h), depth-3 on 50 (4h); HighLow2's day forecast "
            "before 10:30"
        ),
        family="LightGBM chain (3 models)",
        consumers=(
            "Apple Trader — day-range strategy",
            "Chart overlay — predicted range (HighLow Chain)",
        ),
        features=features,
        inputs=(
            "Per decision, today's tape as a basic plan sees it (SIP to 15 minutes back, IEX "
            "since; the SIP pre-market for the 1h model's two-hour momentum before 11:31), the "
            "SIP daily rollups of ~127 sessions, the minute tape of the last 60 (the median past "
            "excursion at this minute, the 14-session volatility curve); for the 4h model, last "
            "night's HighLow2_5m option table and on an FOMC day every FOMC afternoon since 2024"
        ),
        metrics=metrics,
        headline=(
            ("Holdout MAE 1h / 4h (log)", f"{holdout['1h']:.5f} / {holdout['4h']:.5f}")
            if holdout["1h"] is not None and holdout["4h"] is not None else None
        ),
        files=files,
        trained_at=str(metas["4h"].get("fit_through") or ""),
        data_note=(
            f"Both fitted through {metas['1h'].get('fit_through', '?')} "
            f"({metas['1h'].get('training_sessions', '?')} / {metas['4h'].get('training_sessions', '?')} "
            "sessions) · chosen on 2025 · held out 1 Jan – 4 Sep 2026 · tested 7–18 Sep 2026"
        ),
        versions={},
        threshold=None,
        requires=model.requires,
        available=available,
        unavailable_reason=reason,
        caveat=(
            "Each window model beats HighLow2 read for its window by about three quarters, and "
            "the model-free median excursion by under 3%. The chain itself was never measured "
            "as one, its three parts were fitted and scored apart, and both window notebooks' "
            "own trading rules failed their holdouts. Its levels are the shared defaults until "
            "an ML Lab Tuning pick is made for it."
        ),
    )


def _medianmove_spec(ticker: str) -> ModelSpec:
    """MedianMove: nothing saved, so the card is the rule and the history it reads."""
    rule = ModelFile("rule (nothing fitted)", Path(__file__).resolve().parent / "medianmove_model.py")
    files = (
        rule,
        ModelFile(
            "SIP history, shared with HighLow (fetched on first use)",
            HIGHLOW_HISTORY_DIR / f"{ticker.upper()}_sip_sessions.json",
        ),
    )
    # Only the rule has to be there: a missing history is fetched at 9:35.
    available, reason = _availability((rule,), "torch")
    if not available:
        reason = f"{reason} (HighLow's module, whose history it reads, imports it)"
    model = apple_models.get(apple_models.MEDIANMOVE_KEY)
    return ModelSpec(
        key=apple_models.MEDIANMOVE_KEY,
        label=model.label,
        summary=model.summary,
        ticker=ticker,
        ticker_note="",
        project="none (the HighLow_1h / HighLow_4h notebooks' no-model forecast, asked at 9:35)",
        predicts=(
            "Where the **whole session's** high and low will land, said once at 9:35 with no "
            "model: the 9:35 price plus the median of how far the last 60 sessions' highs "
            "landed above their own 9:35 prices (and lows below), each in that session's "
            "14-day average range, scaled by today's. The forecast every HighLow notebook "
            "scores and trades its model against, so a replay of the two side by side is "
            "the notebooks' comparison."
        ),
        target=(
            "pred_high = max(close5 · exp(median₆₀(up) · adr14), high5), "
            "pred_low = min(close5 · exp(−median₆₀(down) · adr14), low5); "
            "up = log(high / close5) / adr14, down = log(close5 / low) / adr14 per past session"
        ),
        algorithm=(
            "No fitted model: per-side median of HighLow's targets over the previous 60 "
            "sessions (at least 20), decoded and clipped to the opening range as HighLow "
            "decodes its predictions"
        ),
        family="Rule (median, no model)",
        consumers=(
            "Apple Trader — day-range strategy",
            "Chart overlay — predicted day range (MedianMove)",
        ),
        features=("up", "down", "adr14", "close5", "high5", "low5"),
        inputs=(
            "HighLow's cached SIP session rollups (`data/highlow/`): each of the last 74 "
            "sessions' high, low and 9:35 price, for 60 excursions and their 14-day ranges; "
            "today's first five minutes from the caller's tape (MU: IEX, as HighLow)"
        ),
        metrics={},
        headline=None,
        files=files,
        trained_at="",
        data_note="Nothing fitted: re-read every morning from the 60 sessions before it",
        versions={},
        threshold=None,
        requires=model.requires,
        available=available,
        unavailable_reason=reason,
        caveat=(
            "A baseline, not a forecast anyone claims is good: it knows the price and the "
            "typical width of recent days, and nothing about today. HighLow_1h's and "
            "HighLow_4h's models beat it by under 3% on their holdouts; at 9:35 the HighLow_5m "
            "and HighLow2_5m notebooks scored a 14-day *mean* excursion instead, and it was "
            "never measured at 9:35 in this form. Its levels are the shared defaults until a "
            "ML Lab Tuning pick is made for it."
        ),
    )


_BUILDERS = {
    apple_models.HIGHLOW_KEY: _highlow_spec,
    apple_models.HIGHLOW2_KEY: _highlow2_spec,
    apple_models.HIGHLOW3_KEY: _highlow3_spec,
    apple_models.HIGHLOW_CHAIN_KEY: _highlow_chain_spec,
    apple_models.MEDIANMOVE_KEY: _medianmove_spec,
    apple_models.GOODMOMENTS_KEY: _goodmoments_spec,
    apple_models.NEXT2H_KEY: _next2h_spec,
    apple_models.GOODMOMENTS5_KEY: _goodmoments5_spec,
    INTRADAY_VOL_KEY: _intraday_vol_spec,
}


# --- the catalogue ----------------------------------------------------------

def spec(key: str, ticker: "str | None" = None) -> "ModelSpec | None":
    """One model's spec for one instrument, read from its saved file."""
    if key == OPEN_PROFILE_KEY:
        return _open_profile_spec()
    builder = _BUILDERS.get(key)
    if builder is None:
        return None
    return builder((ticker or apple_models.DEFAULT_TICKER).upper())


def specs() -> "list[ModelSpec]":
    """Every (model, instrument) pair this app can read, in registry order.

    The per-ticker models come first, one spec each, because that is the unit a
    model actually exists in -- then the one pack that was fitted to transfer.
    """
    out: "list[ModelSpec]" = []
    for key, model in apple_models.MODELS.items():
        if model.levels_of is not None:
            # A hybrid has no file of its own: its two models' cards are its
            # description, and each names it among its consumers.
            continue
        for ticker in model.tickers:
            found = spec(key, ticker)
            if found is not None:
                out.append(found)
    for ticker in intraday_vol_model.TICKERS:
        out.append(_intraday_vol_spec(ticker))
    out.append(_open_profile_spec())
    return out


def specs_by_model() -> "dict[str, list[ModelSpec]]":
    """The same specs grouped by model key, which is how the tab lays them out."""
    grouped: "dict[str, list[ModelSpec]]" = {}
    for found in specs():
        grouped.setdefault(found.key, []).append(found)
    return grouped
