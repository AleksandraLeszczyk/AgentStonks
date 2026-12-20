"""The models Apple Trader can run on, behind one interface.

*Which* saved model the agent trades on is a choice, and this module is where
that choice lives, so the trader, the loop, SimLab and the UI ask for "the model
named X" and never branch on which one they got. Today there are four saved
models, the first two of which share a rule set, and two hybrids of two of
them:

`highlow`            HighLow_5m's forecast of where the *whole session's* high
                     and low will land, once, from the first five minutes,
                     anchored on the 9:35 price and fitted on every session
                     since 2023. The levels rest under the predicted high
                     (`apple_trader.DayRangeTrader`); its bundle carries
                     `kind="highlow"` and the forecast comes from
                     `highlow_model`.
`highlow2`           HighLow2_5m's forecast of the same two numbers under
                     stricter rules: this morning read entirely from IEX, the
                     pre-market as an input, shock days out of training, five
                     mega-caps pooled in. Level with HighLow on its test window,
                     slightly ahead. Its bundle carries `kind="highlow2"` and
                     the forecast comes from `highlow2_model`. A bundle with
                     a rest-of-session head (INTC's had one; none ships now)
                     hands the trader the high and low *after* 9:35 instead,
                     marked as starting after the opening window, so the
                     trader measures breaches on the bars after it.
`fastfurious`        Fast&Furious's forecast of a different kind of number:
                     the average momentum of the next 30 minutes, made at the
                     close of every minute from 09:31 to 15:30, with a forecast
                     of the next two hours' high and low beside it. It drives
                     its own rule set (`STRATEGY_MOMENTUM`): buy when the
                     forecast is in the top 10% of the last 20 sessions', a
                     stop under the forecast low, out 30 minutes after the
                     last signal. Its bundle carries `kind="fastfurious"` and
                     the forecasts come from `fastfurious_model`.
`goodmoments`        GoodMoments' forecast of another kind of number again: at
                     the close of every minute, the probability that a later
                     bar of the session trades 0.2 ADR above this one's close,
                     beside the same trees' probability on the clock and
                     today's volatility alone. It drives its own rule set
                     (`STRATEGY_PROBABILITY`): buy when the model's *edge*
                     over that baseline is 2 points or more, a take-profit at
                     +0.2 ADR, a stop at -0.75 ADR, otherwise held to the
                     close (each ticker's notebook picked its own entry, exit
                     and stop: `apple_trader.gm_rules_for`). Its bundle carries
                     `kind="goodmoments"` and the forecasts come from
                     `goodmoments_model` (NVDA's and MU's own features from
                     `goodmoments_context`).
`goodmoments3`       GoodMoments3 (2026-12-18, AMD and MU): two forecasts at the
                     close of every bar from 09:34 to 13:59 -- the highest high
                     and the lowest low of the next two hours -- each the
                     volatility clock (the variance usually still to come,
                     scaled by today's pace) times what a model adds. It drives
                     its own rule set (`STRATEGY_ROOM`): buy when the room up is
                     at least `gm3_rr` times the room down (AMD 1.1, MU 0.933),
                     a take at 0.75 (MU 1) of the room up, a stop at 3 times the
                     room down, out after the two hours (`apple_trader.gm_rules_for`).
                     Its bundle carries `kind="goodmoments3"` and the forecasts
                     come from `goodmoments3_model`.
`highlow_chain`      HighLow Chain (2026-11-04): HighLow2's forecast at 9:35,
                     then re-made every five minutes by the model whose hour it
                     is -- HighLow_1h from 10:30 (the high and low from now to
                     13:30) and HighLow_4h from 13:30 (from now to the close).
                     The day-range rules, unchanged, hang off whichever is the
                     latest. Its bundle carries `kind="highlow_chain"` and the
                     forecasts come from `highlow_chain_model`.
`medianmove`         MedianMove (2026-11-04): HighLow's question with no model
                     in it -- the 9:35 price plus the median of HighLow's own
                     targets over the last 60 sessions, the "no model" every
                     HighLow notebook measures and trades its model against.
                     The day-range rules, unchanged; nothing is fitted, so its
                     "bundle" is the rule's settings (`kind="medianmove"`) and
                     the forecast comes from `medianmove_model`, off HighLow's
                     SIP history. A pair with no base of its own trades its
                     HighLow model's (`AppleModel.rules_of`).
`highlow2_goodmoments`
                     A hybrid of the two (2026-10-21): GoodMoments' rules,
                     the edge alone buying in the opening window, and from
                     09:35 a buy also needing the bar's close at or under
                     HighLow2's buy level (`AppleModel.levels_of`). Its
                     bundle is GoodMoments' with HighLow2's under
                     `HIGHLOW2_KEY`; `apple_trader.HighLow2GoodMomentsTrader`
                     trades it.
`highlow_goodmoments`
                     The same hybrid on HighLow (2026-11-05: AMD, then AAPL,
                     NVDA and MU): from 09:35
                     a GoodMoments buy also needs the close at or under
                     HighLow's buy level. Its bundle is GoodMoments' with
                     HighLow's under `HIGHLOW_KEY`;
                     `apple_trader.HighLowGoodMomentsTrader` trades it.

Every model that used to sit beside them has been removed -- most recently
TimeToChange3's day-range forecast (`dayrange`, 2026-10-25), whose arithmetic
for moving a range intraday lives on in `day_range` because the HighLow models
share it. A stored SimLab record naming a removed model is refused rather than
replayed on another one (`apple_trader.model_ticker_error`).

Which symbols a model exists for
--------------------------------
A model is fitted on one ticker and the notebooks make no claim that any of
them transfers, so "which model" and "which instrument" are one question rather
than two. `AppleModel.tickers` is the answer, and it is deliberately a property
of the model rather than of the app.

Everything downstream reads `keys_for(ticker)` instead of `MODELS`, which is
what makes an instrument with no model at all a supported choice rather than a
broken one: a rule set written on the tape, the momentum regime, the position
and the clock needs no model. Adding a ticker to a model here (plus its bundle
in `Code/Models`) is the whole change needed to offer it.

`AppleModel.strategy` names which rule set a model drives, and
`apple_trader.build_trader` turns it into a state machine: the two range
models drive the day-range rules (two resting levels), Fast&Furious the
momentum rules (a per-minute signal), GoodMoments the probability rules (a
per-minute edge, a take and a stop in ADRs) and GoodMoments3 the room rules (a
per-minute forecast of the next two hours' high and low, bought when there is
more room up than down). A caller written for one of them
-- Orchestra, the day-range levels on the chart, a tuning axis -- asks
`strategy(key)` rather than assuming.

Every model is optional: a missing file or a missing dependency makes it
*unavailable*, reported as such, rather than an agent that silently never
trades.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import APPLE_TRADER_MODEL


# The rule sets a model can drive.
STRATEGY_DAYRANGE = "dayrange"
STRATEGY_MOMENTUM = "momentum"
STRATEGY_PROBABILITY = "probability"
STRATEGY_ROOM = "room"

# The symbol everything here defaults to, and what a config or a stored record
# arriving without one means.
DEFAULT_TICKER = "AAPL"

# Which symbols HighLow_5m has saved a bundle for (`highlow15m_<TICKER>.*`).
# AAPL (saved 2026-09-15), INTC (2026-09-21), MU (2026-09-30, its opening
# read from IEX -- see `highlow_model`), NVDA (2026-10-04, reads SPY, the
# pre-market, the previous evening, the opening's shape and the volatility
# regime), AMGN (2026-10-19, NVDA's recipe outside tech: SPY, the pre-market,
# the previous evening, the opening's trade counts and its biotech peers GILD,
# REGN and VRTX, sessions kept from 310 bars), TMO (2026-10-20,
# the same recipe, of which the blend kept only its life-science tools peers
# DHR, A and WAT; sessions kept from 260 bars, the peers' with first bars as
# late as 09:37), and AMD (2026-10-21, the same recipe: SPY, the previous
# evening, the opening's shape, the volatility regime and its chip peers NVDA,
# INTC and AVGO -- AVGO's history cleaned at AVGO's own 320 bars), and MCD
# (2026-11-06, the same recipe, of which the blend kept its restaurant peers
# YUM, QSR and CMG and the opening's VWAP; sessions kept from 360 bars, the
# peers' with first bars as late as 09:38, 24 January 2023 dropped). BE, AVGO,
# QCOM, ORCL and META had bundles of their own until 2026-10-25, when they were
# removed at the user's request.
# Adding one is this tuple plus its files in `Code/Models` -- and a check that
# the bundle's shipped candidates read only the base features and the custom
# groups `highlow_model` mirrors (`GROUP_COLS`; `_build_bundle` refuses
# anything else).
HIGHLOW_TICKERS = (DEFAULT_TICKER, "INTC", "MU", "NVDA", "AMGN", "TMO", "AMD", "MCD")

# Which symbols HighLow2_5m is wired up for (`highlow2_5m_<TICKER>.*`): AAPL
# (saved 2026-10-04) and GOOG (Alphabet's class C line, 2026-10-26: AAPL's
# recipe unchanged, AAPL, MSFT, AMZN, META and NVDA pooled in; the notebook
# built and tried features of GOOG's own -- GOOGL's tape, the peers' openings,
# implied vol -- and shipped none). INTC's bundle (2026-10-06, with a
# rest-of-session head: the high and low from 9:35 to the close, which
# `highlow2_model.forecast_from` hands the trader in place of the day's) was
# wired up until 2026-10-20 and removed at the user's request; its files went
# on 2026-10-25. The notebook has processed GOOGL, MSFT, AMZN, META, NVDA, AMD,
# MU, AVGO and QCOM as training pools, but fitted no model of their own.
# Adding one is this tuple plus its two files in `Code/Models` --
# `_build_bundle` refuses a bundle whose shipped blend (either head) reads
# anything but the base and pre-market groups.
HIGHLOW2_TICKERS = (DEFAULT_TICKER, "GOOG")

# Which symbols Fast&Furious has saved a bundle for (`fastfurious_<TICKER>.*`):
# AAPL (fitted through 2026-09-04; the app reads the amended re-run,
# `fastfurious_AAPL_amended`, saved 2026-10-21 -- `fastfurious_model.BUNDLE_NAMES`).
# GOOGL, MSFT, AMZN, META were processed as a training pool and made the model
# worse; NVDA has a bundle (2026-10-14) that is not wired up. Adding one is
# this tuple plus its two files in `Code/Models`, and -- since the option
# tables are read -- the ticker's entry in `option_positioning.NOTEBOOK_OPTIONS`.
FASTFURIOUS_TICKERS = (DEFAULT_TICKER,)

# Which symbols GoodMoments has saved a bundle for (`goodmoments_<TICKER>.*`,
# plus the `_timevol` twin its rules read the edge against): AAPL (fitted
# through 2026-10-16, saved 2026-10-19; the twin written 2026-10-20 by
# `GoodMoments/scripts/export_timevol.py`) and AMD (same window and recipe,
# saved 2026-10-21 with its twin; 23 features of its own choosing, nine of
# them not AAPL's, and a 0.5 ADR stop -- `config.APPLE_TRADER_GM_STOP_K_BY_TICKER`),
# NVDA (saved 2026-10-22: 38 features, 12 of its own -- QQQ, SMH and four
# peers, the earnings clock, the nearest expiry's pin, call volume, trade size)
# and MU (saved 2026-10-26 by its second pass: the clock and two volatility
# clocks of its own, one read off SMH), both wired 2026-10-26, each with its
# notebook 4's rules (`config.APPLE_TRADER_GM_RULES_BY_TICKER`).
# Adding one is this tuple plus its four files in `Code/Models` -- and a check
# that every feature it reads is in `goodmoments_model.FEATURE_COLS` or the
# ticker's own in `goodmoments_context.OWN_FEATURES` (`_build_bundle` refuses
# one that is not).
GOODMOMENTS_TICKERS = (DEFAULT_TICKER, "AMD", "NVDA", "MU")

# Which symbols GoodMoments3 has a pack for (`goodmoments3_<TICKER>.json`, written
# by `GoodMoments3/scripts/export_app_model.py` from the notebooks' two saved
# models): AMD and MU (each fitted through 2025-12-31, scored on 1 Jan - 16 Oct
# 2026, saved 2026-12-18). Adding one is this tuple plus its pack in
# `Code/Models` -- and a check that both sides read only
# `goodmoments3_model.mirrored(peer)` (`_build_bundle` refuses one that does not).
GOODMOMENTS3_TICKERS = ("AMD", "MU")

# HighLow2 + GoodMoments: wherever both are fitted.
HIGHLOW2_GOODMOMENTS_TICKERS = tuple(t for t in GOODMOMENTS_TICKERS if t in HIGHLOW2_TICKERS)

# HighLow + GoodMoments: wherever both are fitted -- AMD first (2026-11-05),
# then AAPL, NVDA and MU the same day.
HIGHLOW_GOODMOMENTS_TICKERS = tuple(t for t in GOODMOMENTS_TICKERS if t in HIGHLOW_TICKERS)

# Which symbols HighLow Chain is wired up for: where HighLow2 and both window
# models (`highlow_1h_<TICKER>.*`, saved 2026-11-02, and `highlow_4h_<TICKER>.*`,
# 2026-11-04) are fitted -- AAPL only. Adding one is this tuple plus the two
# window bundles in `Code/Models` -- `highlow_window_model._build_bundle`
# refuses a bundle reading a feature it does not compute -- and, as the 4h
# model reads the option table, the ticker's entry in
# `highlow2_options.NOTEBOOK_OPTIONS`.
HIGHLOW_CHAIN_TICKERS = (DEFAULT_TICKER,)

# Which symbols MedianMove is offered on: every one a HighLow model trades, so
# each has its no-model baseline. It is fitted on nothing and would run on any
# symbol with ~150 sessions of SIP history; adding one is this tuple, and a
# HighLow model on the symbol for its rules (`_medianmove_rules_of`).
MEDIANMOVE_TICKERS = tuple(dict.fromkeys(HIGHLOW_TICKERS + HIGHLOW2_TICKERS + HIGHLOW_CHAIN_TICKERS))


@dataclass(frozen=True)
class AppleModel:
    """One model Apple Trader can be pointed at."""

    key: str
    label: str
    # One line for a picker: what the model is, not how well it scores.
    summary: str
    # What has to be installed for `load` to be able to return anything.
    requires: str
    # Which rule set this model drives -- `apple_trader.build_trader` turns it
    # into a state machine.
    strategy: str
    # The symbols this model was fitted on. A model is not available for
    # anything else -- see the module docstring -- and `load`/`path` are only
    # ever called with one of these.
    tickers: "tuple[str, ...]"
    # Registry data, not the entry point: everything loads through
    # `load(key, ticker)` below, so there is one seam for tests to replace and
    # one place a caller can reach a model from.
    load: Callable[[str], "dict | None"]
    path: Callable[[str], Path]
    # Why `load` returned None, for a model whose answer is more specific than
    # "no file at <path>". A model built on two saved files has two ways to be
    # unavailable and the reader has to be told which one, so this overrides
    # `unavailable_reason`'s default sentence when it is set.
    unavailable: "Callable[[str], str] | None" = None
    # For a hybrid of two models: `signal_of` is the model whose per-minute
    # signal and exits it trades (its rule set is that model's), `levels_of`
    # the day-range model whose buy level its entries also have to be under
    # once that model's opening window has closed. A hybrid with no base
    # configuration of its own starts from both (`apple_trader.default_config`),
    # and its bundle is the signal model's with the levels model's under
    # `levels_of`'s key. None for every model that is its own forecast.
    signal_of: "str | None" = None
    levels_of: "str | None" = None
    # For a model tuned on nothing of its own: per symbol, the model whose
    # rules a pair with no base configuration of its own trades -- its base,
    # else its shipped tuning (`apple_trader.base_record`, `_tuned`) -- so the
    # two differ only in the forecast. None for every model with rules of its
    # own.
    rules_of: "Callable[[str], str] | None" = None

    def covers(self, ticker: "str | None") -> bool:
        return (ticker or DEFAULT_TICKER).upper() in self.tickers


def _load_highlow(ticker: str = DEFAULT_TICKER) -> "dict | None":
    """The HighLow bundle for one ticker, or None if torch/LightGBM are not
    installed.

    Imported here rather than at module scope: the module pulls LightGBM in
    ahead of torch on purpose, and doing that at `import apple_models` time
    would impose a 200 MB dependency, and the ordering, on every process that
    only wanted to list the model names.
    """
    try:
        from . import highlow_model
    except ImportError:
        return None
    return highlow_model.load_bundle(ticker)


def _highlow_path(ticker: str = DEFAULT_TICKER) -> Path:
    try:
        from . import highlow_model
    except ImportError:
        return Path(f"highlow15m_{(ticker or DEFAULT_TICKER).upper()}.joblib")
    return highlow_model.model_path(ticker)


def _load_highlow2(ticker: str = DEFAULT_TICKER) -> "dict | None":
    """The HighLow2 bundle for one ticker, imported late: LightGBM only, no
    torch, but still not something listing the model names should load."""
    try:
        from . import highlow2_model
    except ImportError:
        return None
    return highlow2_model.load_bundle(ticker)


def _highlow2_path(ticker: str = DEFAULT_TICKER) -> Path:
    try:
        from . import highlow2_model
    except ImportError:
        return Path(f"highlow2_5m_{(ticker or DEFAULT_TICKER).upper()}.joblib")
    return highlow2_model.model_path(ticker)


def _load_fastfurious(ticker: str = DEFAULT_TICKER) -> "dict | None":
    """The Fast&Furious bundle for one ticker, imported late (LightGBM)."""
    try:
        from . import fastfurious_model
    except ImportError:
        return None
    return fastfurious_model.load_bundle(ticker)


def _fastfurious_path(ticker: str = DEFAULT_TICKER) -> Path:
    try:
        from . import fastfurious_model
    except ImportError:
        return Path(f"fastfurious_{(ticker or DEFAULT_TICKER).upper()}.joblib")
    return fastfurious_model.model_path(ticker)


def _load_goodmoments(ticker: str = DEFAULT_TICKER) -> "dict | None":
    """The GoodMoments bundle for one ticker (the saved model and its
    time-and-volatility twin), imported late (LightGBM, SciPy)."""
    try:
        from . import goodmoments_model
    except ImportError:
        return None
    return goodmoments_model.load_bundle(ticker)


def _goodmoments_path(ticker: str = DEFAULT_TICKER) -> Path:
    try:
        from . import goodmoments_model
    except ImportError:
        return Path(f"goodmoments_{(ticker or DEFAULT_TICKER).upper()}.joblib")
    return goodmoments_model.model_path(ticker)


def _goodmoments_unavailable(ticker: str = DEFAULT_TICKER) -> str:
    """Which of the two files is missing -- the twin has its own fix."""
    try:
        from . import goodmoments_model
    except ImportError:
        return "GoodMoments needs LightGBM, SciPy and joblib, which are not installed."
    return goodmoments_model.unavailable_reason(ticker)


def _load_goodmoments3(ticker: str = DEFAULT_TICKER) -> "dict | None":
    """The GoodMoments3 pack for one ticker, imported late (LightGBM)."""
    try:
        from . import goodmoments3_model
    except ImportError:
        return None
    return goodmoments3_model.load_bundle(ticker)


def _goodmoments3_path(ticker: str = DEFAULT_TICKER) -> Path:
    try:
        from . import goodmoments3_model
    except ImportError:
        return Path(f"goodmoments3_{(ticker or DEFAULT_TICKER).upper()}.json")
    return goodmoments3_model.model_path(ticker)


def _goodmoments3_unavailable(ticker: str = DEFAULT_TICKER) -> str:
    try:
        from . import goodmoments3_model
    except ImportError:
        return "GoodMoments3 needs LightGBM and SciPy, which are not installed."
    return goodmoments3_model.unavailable_reason(ticker)


def _load_highlow_chain(ticker: str = DEFAULT_TICKER) -> "dict | None":
    """HighLow2's bundle and the two window models', imported late (LightGBM)."""
    try:
        from . import highlow_chain_model
    except ImportError:
        return None
    return highlow_chain_model.load_bundle(ticker)


def _highlow_chain_path(ticker: str = DEFAULT_TICKER) -> Path:
    """The 4h model's file: the newest of the three, and the one a missing
    window bundle most likely is. `chain_paths` lists all three."""
    try:
        from . import highlow_window_model
    except ImportError:
        return Path(f"highlow_4h_{(ticker or DEFAULT_TICKER).upper()}.joblib")
    return highlow_window_model.model_path(ticker, "4h")


def _highlow_chain_unavailable(ticker: str = DEFAULT_TICKER) -> str:
    """Which of the three models is missing, by name."""
    try:
        from . import highlow_chain_model
    except ImportError:
        return "HighLow Chain needs LightGBM and joblib, which are not installed."
    return highlow_chain_model.unavailable_reason(ticker)


def _load_medianmove(ticker: str = DEFAULT_TICKER) -> "dict | None":
    """MedianMove's settings for one ticker -- there is no saved model --
    imported late: the history it reads is `highlow_model`'s (torch)."""
    try:
        from . import medianmove_model
    except ImportError:
        return None
    return medianmove_model.load_bundle(ticker)


def _medianmove_path(ticker: str = DEFAULT_TICKER) -> Path:
    """The rule's own source file, which is what a replay of it was made from."""
    return Path(__file__).resolve().parent / "medianmove_model.py"


def _medianmove_unavailable(ticker: str = DEFAULT_TICKER) -> str:
    return (
        "MedianMove fits nothing, but reads the SIP history HighLow keeps, and HighLow's "
        "module (PyTorch, LightGBM, joblib) cannot be imported."
    )


def _medianmove_rules_of(ticker: str = DEFAULT_TICKER) -> str:
    """The HighLow model whose rules MedianMove trades on this symbol: HighLow
    where it is fitted, else HighLow2 (GOOG)."""
    return HIGHLOW_KEY if (ticker or DEFAULT_TICKER).upper() in HIGHLOW_TICKERS else HIGHLOW2_KEY


def _load_highlow2_goodmoments(ticker: str = DEFAULT_TICKER) -> "dict | None":
    """GoodMoments' bundle with HighLow2's beside it under `HIGHLOW2_KEY`, or
    None when either cannot be assembled. GoodMoments' own keys are left as
    they are -- its forecasts, caches and provenance read them -- so the
    hybrid shares GoodMoments' memoised sessions."""
    goodmoments = _load_goodmoments(ticker)
    highlow2 = _load_highlow2(ticker)
    if goodmoments is None or highlow2 is None:
        return None
    return {**goodmoments, HIGHLOW2_KEY: highlow2}


def _highlow2_goodmoments_unavailable(ticker: str = DEFAULT_TICKER) -> str:
    """Which half of the hybrid is missing, in that model's own words."""
    missing = [
        unavailable_reason(key, ticker)
        for key, load_part in ((GOODMOMENTS_KEY, _load_goodmoments), (HIGHLOW2_KEY, _load_highlow2))
        if load_part(ticker) is None
    ]
    return " ".join(missing) or "Both halves loaded; try again."


def _load_highlow_goodmoments(ticker: str = DEFAULT_TICKER) -> "dict | None":
    """GoodMoments' bundle with HighLow's beside it under `HIGHLOW_KEY`, as
    `_load_highlow2_goodmoments` assembles HighLow2's."""
    goodmoments = _load_goodmoments(ticker)
    highlow = _load_highlow(ticker)
    if goodmoments is None or highlow is None:
        return None
    return {**goodmoments, HIGHLOW_KEY: highlow}


def _highlow_goodmoments_unavailable(ticker: str = DEFAULT_TICKER) -> str:
    """Which half of the hybrid is missing, in that model's own words."""
    missing = [
        unavailable_reason(key, ticker)
        for key, load_part in ((GOODMOMENTS_KEY, _load_goodmoments), (HIGHLOW_KEY, _load_highlow))
        if load_part(ticker) is None
    ]
    return " ".join(missing) or "Both halves loaded; try again."


HIGHLOW_KEY = "highlow"
HIGHLOW2_KEY = "highlow2"
FASTFURIOUS_KEY = "fastfurious"
GOODMOMENTS_KEY = "goodmoments"
GOODMOMENTS3_KEY = "goodmoments3"
HIGHLOW_CHAIN_KEY = "highlow_chain"
MEDIANMOVE_KEY = "medianmove"
HIGHLOW2_GOODMOMENTS_KEY = "highlow2_goodmoments"
HIGHLOW_GOODMOMENTS_KEY = "highlow_goodmoments"

MODELS: "dict[str, AppleModel]" = {
    HIGHLOW_KEY: AppleModel(
        key=HIGHLOW_KEY,
        label="HighLow model",
        summary=(
            "FinNotebooks' HighLow_5m forecast of where the session's high and low "
            "will land, made once at 9:35 -- measured from the 9:35 price in units "
            "of the 14-day average range, by a blend picked per ticker on validation "
            "(AAPL: LightGBM + N-BEATS; INTC: N-HiTS alone; MU: LightGBM + N-BEATS + "
            "N-HiTS; NVDA: LightGBM + N-HiTS; TMO and AMD: LightGBM + N-BEATS + "
            "N-HiTS; AMGN: N-BEATS alone; MCD: N-BEATS + N-HiTS), fitted on every "
            "session since 2023 with its "
            "first five minutes (MU's read from IEX, the only tape there is at 9:35 on "
            "a basic plan; NVDA's with SPY's opening, the pre-market to 9:19 and the "
            "previous evening's after-hours; AMGN's with SPY, the pre-market, the "
            "previous evening, the opening's trade counts and its biotech peers GILD, "
            "REGN and VRTX; TMO's with its life-science tools peers DHR, A and WAT; "
            "AMD's with SPY, the previous evening and its chip peers NVDA, INTC and "
            "AVGO; MCD's with the opening's VWAP and its restaurant peers YUM, QSR and "
            "CMG). On the 129-session test window its error is 35% below "
            "TimeToChange3's on AAPL ($1.37 per extreme against $2.11) and 31% below on "
            "INTC; MU has no TimeToChange3 bundle and beats that approach retrained on "
            "it by 25%, AMGN by 34%, TMO by 42% (AMD's and MCD's notebooks ran no such "
            "comparison). "
            "Only the forecast changes: the "
            "levels, exits and breach rules are the day-range strategy's, hung off "
            "this predicted high and predicted range."
        ),
        requires=(
            "PyTorch, LightGBM, scikit-learn and joblib, the weighted network "
            "checkpoints, and Alpaca credentials for ~150 sessions of SIP minute history "
            "(plus IEX openings on MU, on NVDA, AMGN and AMD SPY's history, on AMGN "
            "GILD, REGN and VRTX, on TMO DHR, A and WAT, on AMD NVDA, INTC and AVGO, "
            "on MCD YUM, QSR and CMG, and on NVDA and AMGN this morning's SIP "
            "pre-market)"
        ),
        strategy=STRATEGY_DAYRANGE,
        tickers=HIGHLOW_TICKERS,
        load=_load_highlow,
        path=_highlow_path,
    ),
    HIGHLOW2_KEY: AppleModel(
        key=HIGHLOW2_KEY,
        label="HighLow2 model",
        summary=(
            "FinNotebooks' HighLow2_5m forecast of where the session's high and low "
            "will land, made once at 9:35 and measured like HighLow's -- from the 9:35 "
            "price in 14-day average ranges -- under stricter rules: everything about "
            "this morning (the first five minutes, the open, the opening volume) read "
            "from IEX, the only live tape at 9:35 on a basic plan; the pre-market as an "
            "input (SIP to 09:19, IEX to 09:29, last evening's after-hours); shock days "
            "(the day after earnings, jobs reports, geopolitical shocks) left out of "
            "training; and five similar mega-caps pooled in as training rows. LightGBM "
            "alone, three seeds. On AAPL's 9-session test window it misses each extreme by "
            "$1.17 (15.8% of the 14-day range), level with HighLow and slightly ahead; on "
            "GOOG's, by $1.17 too (19.7%), level with HighLow's recipe run on GOOG. "
            "Only the forecast changes: the levels, exits and breach rules are the "
            "day-range strategy's."
        ),
        requires=(
            "LightGBM and joblib, and Alpaca credentials for ~150 sessions of SIP and IEX "
            "minute history, extended hours included"
        ),
        strategy=STRATEGY_DAYRANGE,
        tickers=HIGHLOW2_TICKERS,
        load=_load_highlow2,
        path=_highlow2_path,
    ),
    HIGHLOW_CHAIN_KEY: AppleModel(
        key=HIGHLOW_CHAIN_KEY,
        label="HighLow Chain",
        summary=(
            "Three FinNotebooks forecasts of where the high and low will land, each used for "
            "the stretch of the day it was fitted on: HighLow2_5m's of the whole session at "
            "9:35; from 10:30, HighLow_1h's of the high and low from now to 13:30, made again "
            "every five minutes; from 13:30, HighLow_4h's from now to the close, every five "
            "minutes. The window models read the session as a basic plan shows it (SIP to 15 "
            "minutes back, IEX since) -- today's volatility against the same minutes of recent "
            "sessions, the range so far, momentum, the median past excursion at this minute, "
            "and for the afternoon last night's option walls and implied moves and past FOMC "
            "afternoons. On their 2026 holdouts each beats HighLow2 read for its window by "
            "three quarters ($0.63 against $2.41 per extreme at 1h, $0.63 against $2.49 at 4h) "
            "and the model-free median excursion by under 3%. Only the forecast changes: the "
            "levels, exits and breach rules are the day-range strategy's, hung off the latest "
            "forecast. Never measured as a chain, and its levels are untuned."
        ),
        requires=(
            "LightGBM and joblib, HighLow2's bundle and both window models', Alpaca credentials "
            "for ~150 sessions of SIP and IEX minute history (extended hours for HighLow2) and "
            "today's live bars, the shared option cache (the contract list and daily option "
            "bars, Yahoo's ^IRX) and, on an FOMC day, the SIP tape of every FOMC session since "
            "2024"
        ),
        strategy=STRATEGY_DAYRANGE,
        tickers=HIGHLOW_CHAIN_TICKERS,
        load=_load_highlow_chain,
        path=_highlow_chain_path,
        unavailable=_highlow_chain_unavailable,
    ),
    MEDIANMOVE_KEY: AppleModel(
        key=MEDIANMOVE_KEY,
        label="MedianMove",
        summary=(
            "No model: the baseline the HighLow notebooks measure and trade their models "
            "against. At 9:35, the session's high and low are the 9:35 price plus the median "
            "move of the last 60 sessions -- how far each session's high landed above its own "
            "9:35 price and its low below, in that session's 14-day average range -- scaled by "
            "today's 14-day range and clipped to contain the first five minutes, as HighLow "
            "decodes its forecast. HighLow's question with the model taken out, so replaying "
            "the two side by side measures what the model adds. Only the forecast changes: it "
            "trades the day-range strategy as HighLow is set up on the instrument (HighLow2 on "
            "GOOG) -- its base configuration, the levels, exits, breach rule and days off -- "
            "until an ML Lab Tuning pick is set for MedianMove itself."
        ),
        requires=(
            "nothing fitted -- HighLow's module (PyTorch, LightGBM, joblib), whose SIP history "
            "it reads, and Alpaca credentials for ~150 sessions of SIP minute history (on MU, "
            "IEX openings too)"
        ),
        strategy=STRATEGY_DAYRANGE,
        tickers=MEDIANMOVE_TICKERS,
        load=_load_medianmove,
        path=_medianmove_path,
        unavailable=_medianmove_unavailable,
        rules_of=_medianmove_rules_of,
    ),
    FASTFURIOUS_KEY: AppleModel(
        key=FASTFURIOUS_KEY,
        label="Fast&Furious model",
        summary=(
            "FinNotebooks' Fast&Furious forecast of the average momentum of the next 30 "
            "minutes, made at the close of every minute from 09:31 to 15:30 -- not a range "
            "made once in the morning. AAPL runs the amended re-run of its feature selection "
            "(since 21 Oct 2026): last night's option table measured from the live price "
            "(call and put walls, dealer gamma there and at the close, the 1-day and 30-day "
            "implied vol, the put/call volume), the analysts' consensus target and the days "
            "since the last up- or downgrade, and today's session as a live trader on a "
            "basic plan sees it (SIP to 15 minutes ago, IEX since): the gap, the opening "
            "range, realised volatility and volume against their norms, the time of day and "
            "this minute's recent history. LightGBM, Huber loss, three seeds; a second "
            "LightGBM pair forecasts the next two hours' high and low for the stop. Its "
            "ranking edge is small and did not hold -- a rank correlation of 0.047 with the "
            "next half hour on April-December 2025, where its features were chosen, -0.002 "
            "on 2026 and +0.02 on its 24-session test month. It drives its own rules: buy "
            "when the forecast is in the top 10% of the last 20 sessions', a stop 2 × the "
            "forecast 2-hour drop under the fill, out 30 minutes after the last signal. The "
            "notebook's verdict on the re-run: it rescues nothing -- on 2026 it beat fewer "
            "than half of its placebos, and holding AAPL made more."
        ),
        requires=(
            "LightGBM, SciPy and joblib, Alpaca credentials for ~200 days of SIP and IEX "
            "minute bars and today's live ones, last night's option tables (the contract "
            "list, ~4 months of daily option bars and Yahoo's ^IRX), and Yahoo's analyst "
            "notes (yfinance)"
        ),
        strategy=STRATEGY_MOMENTUM,
        tickers=FASTFURIOUS_TICKERS,
        load=_load_fastfurious,
        path=_fastfurious_path,
    ),
    GOODMOMENTS_KEY: AppleModel(
        key=GOODMOMENTS_KEY,
        label="GoodMoments model",
        summary=(
            "FinNotebooks' GoodMoments forecast, made at the close of every minute: the "
            "probability that a later bar of the session trades at least 0.2 ADR above this "
            "bar's close. LightGBM on 27 features -- the clock and the variance still to come, "
            "where the price sits against today's high, low, VWAP and open, yesterday's candle, "
            "the 7- to 28-day averages and three volume-profile POCs, the session's order flow "
            "(signed-volume and close-location proxies), last night's put/call volume, implied "
            "move and dealer gamma, and the analysts' mean price target. On its 2026 test it "
            "ranks rises at an AUC of 0.685 (0.585 within the same half hour), ahead of every "
            "baseline, by a little. The same trees on the clock and today's volatility alone "
            "give a second probability, and the rules trade the difference -- the edge: buy when "
            "the model sees a rise 2 points likelier than time and volatility do, take +0.2 ADR, "
            "stop -0.75 ADR, otherwise hold to the close (notebook 4's design 2; its first "
            "design, on the probability itself, lost out of sample). The notebook's verdict on "
            "those rules: +$496 on 199 test sessions at $10,000 a trade, inside the placebo "
            "spread and below holding AAPL -- no edge that luck does not also produce. AMD's "
            "model picks its own 23 features (adding the call wall, the hour's momentum and "
            "signed flow, the session's relative volume and the volatility regime) and ranks "
            "at an AUC of 0.712 -- 0.710 on time and volatility alone, so it adds next to "
            "nothing to them; its rules are AAPL's with a 0.5 ADR stop, +$1,342 on the same "
            "199 sessions (beating 56% of placebos), against +$6,465 for holding AMD. NVDA's "
            "reads 38 features, 12 its own (QQQ's session and NVDA's volume against it, SMH "
            "and four chip peers, the sessions to and since earnings, the nearest expiry's pin, "
            "last night's call volume, the 15-minute trade size): AUC 0.706, against 0.713 for "
            "time and volatility alone; its rules (enter at +0.10, take and stop 0.2 ADR) lost "
            "$341 on the test, a coin toss of takes and stops. MU's, from its second pass, reads "
            "the clock and two volatility clocks of its own -- the random walk's volatility read "
            "off MU's last hour, or off SMH's session -- and ties the unfitted random walk "
            "(test AUC 0.718); its rules (enter at +0.08, out under -0.02, stop 0.3, take 0.2 "
            "ADR) lost $505 on the test, beating 28% of placebos."
        ),
        requires=(
            "LightGBM, SciPy and joblib, the saved model and its time-and-volatility twin, "
            "Alpaca credentials for ~130 days of SIP and IEX minute bars and today's live ones, "
            "the shared option cache (the contract list and daily option bars) and Yahoo's "
            "analyst price targets; for NVDA, the same tapes of QQQ, SMH, AMD, AVGO, TSM and "
            "MU, SIP's trade counts and Yahoo's earnings dates; for MU, SMH's tapes"
        ),
        strategy=STRATEGY_PROBABILITY,
        tickers=GOODMOMENTS_TICKERS,
        load=_load_goodmoments,
        path=_goodmoments_path,
        unavailable=_goodmoments_unavailable,
    ),
    HIGHLOW2_GOODMOMENTS_KEY: AppleModel(
        key=HIGHLOW2_GOODMOMENTS_KEY,
        label="HighLow2 + GoodMoments",
        summary=(
            "GoodMoments' rules with HighLow2 as a second vote on every buy after the opening "
            "window. In the session's first five minutes -- the bars HighLow2's forecast is made "
            "from, before it exists -- a buy is GoodMoments' alone: its edge over the "
            "time-and-volatility model at the entry threshold. From the 09:35 bar on a buy needs "
            "both: the edge, and the bar's close at or under the buy level HighLow2's day-range "
            "rules would rest under its predicted high, moved with that forecast whenever the "
            "session trades outside it. Every exit is GoodMoments': the take and the stop in "
            "ADRs from the fill, the pause after a stop, the optional sale on a fading edge, the "
            "closing flatten. Never measured as a pair: each model's own record is in its card."
        ),
        requires=(
            "everything GoodMoments needs (LightGBM, SciPy, both its saved files, ~130 days of "
            "Alpaca SIP and IEX minute bars, the option cache, Yahoo's analyst targets) and "
            "everything HighLow2 needs (its bundle, ~150 sessions of SIP and IEX history with "
            "extended hours)"
        ),
        strategy=STRATEGY_PROBABILITY,
        tickers=HIGHLOW2_GOODMOMENTS_TICKERS,
        load=_load_highlow2_goodmoments,
        path=_goodmoments_path,
        unavailable=_highlow2_goodmoments_unavailable,
        signal_of=GOODMOMENTS_KEY,
        levels_of=HIGHLOW2_KEY,
    ),
    HIGHLOW_GOODMOMENTS_KEY: AppleModel(
        key=HIGHLOW_GOODMOMENTS_KEY,
        label="HighLow + GoodMoments",
        summary=(
            "GoodMoments' rules with HighLow as a second vote on every buy after the opening "
            "window -- HighLow2 + GoodMoments' design on HighLow. In the session's first five "
            "minutes, the bars HighLow's forecast is made from, a buy is GoodMoments' alone: "
            "its edge over the time-and-volatility model at the entry threshold. From the 09:35 "
            "bar on a buy needs both: the edge, and the bar's close at or under the buy level "
            "HighLow's day-range rules would rest under its predicted high, moved with that "
            "forecast whenever the session trades outside it. Every exit is GoodMoments': the "
            "take and the stop in ADRs from the fill, the pause after a stop, the optional sale "
            "on a fading edge, the closing flatten. Never measured as a pair: each model's own "
            "record is in its card."
        ),
        requires=(
            "everything GoodMoments needs (LightGBM, SciPy, both its saved files, ~130 days of "
            "Alpaca SIP and IEX minute bars, the option cache, Yahoo's analyst targets) and "
            "everything HighLow needs (PyTorch, its bundle, ~220 days of SIP minute history for "
            "the ticker and, where its HighLow reads them, SPY, its peers and the pre-market; "
            "MU's opening from IEX)"
        ),
        strategy=STRATEGY_PROBABILITY,
        tickers=HIGHLOW_GOODMOMENTS_TICKERS,
        load=_load_highlow_goodmoments,
        path=_goodmoments_path,
        unavailable=_highlow_goodmoments_unavailable,
        signal_of=GOODMOMENTS_KEY,
        levels_of=HIGHLOW_KEY,
    ),
    # Last, so the models before it keep their places -- and ML Lab its
    # colours, which go by position (`ml_lab.app._ml_model_color`).
    GOODMOMENTS3_KEY: AppleModel(
        key=GOODMOMENTS3_KEY,
        label="GoodMoments3 model",
        summary=(
            "FinNotebooks' GoodMoments3 forecasts, made at the close of every minute from 09:34 to "
            "13:59 so each window ends by the close: how far the stock will reach up (the highest "
            "high) and down (the lowest low) over the next two hours, in units of the 14-session "
            "average range. Both start from the volatility clock -- the variance usually still to "
            "come over those two hours at this time of day, scaled by today's pace (the "
            "session's, the last hour's and yesterday's volatility against their norms; on an "
            "FOMC day by how past FOMC afternoons moved) -- which on its own cuts the error of "
            "the per-minute median by 3.4-4.6%. Each stock has its own models, chosen on "
            "validation. AMD: the high adds LightGBM on eight more features (the session's "
            "volatility and volume, the distance to the low and to last night's call wall, dealer "
            "gamma, yesterday's volatility, the pre-market's range, the week's analyst actions), "
            "the low is the clock alone; each misses by about 59 bps on the 2026 test. MU: the "
            "mirror image -- the high is the clock alone, the low adds XGBoost on seven more "
            "(implied volatility, the 60-day and yesterday's moves, pre-market volume, the "
            "correlation with LRCX, SMH's move today, the volatility still to come); each misses "
            "by 71-76 bps. It drives its own rules: buy when the room up is at least a set "
            "multiple of the room down, a take at a share of the room up, a stop at a multiple of "
            "the room down, otherwise out after the two hours. AMD (1.1, 0.75, 3): 68 test "
            "trades, +$1,049 at $10,000 a trade (Sharpe 1.52) against +$2,164 holding AMD. MU "
            "(0.933, 1, 3 -- long only, picked after its headline rule's test, which sold short): "
            "420 trades, +$884 (Sharpe 0.31) against +$3,803 holding MU, no edge beyond luck."
        ),
        requires=(
            "The exported pack (goodmoments3_<TICKER>.json; LightGBM for AMD's, SciPy for both), "
            "Alpaca credentials for ~130 days of SIP and IEX minute bars (MU: LRCX's and SMH's "
            "too), today's live ones and this morning's pre-market (MU: the 20 sessions' before), "
            "the shared option cache (the contract list and daily option bars) and, for AMD, "
            "Yahoo's analyst actions"
        ),
        strategy=STRATEGY_ROOM,
        tickers=GOODMOMENTS3_TICKERS,
        load=_load_goodmoments3,
        path=_goodmoments3_path,
        unavailable=_goodmoments3_unavailable,
    ),
}

DEFAULT_MODEL = APPLE_TRADER_MODEL if APPLE_TRADER_MODEL in MODELS else HIGHLOW_KEY


def keys() -> "list[str]":
    """Every model key, in the order a picker should offer them."""
    return list(MODELS)


def keys_for(ticker: "str | None") -> "list[str]":
    """The model keys that exist for one symbol, in picker order.

    Empty for a symbol nothing was fitted on, which is a supported answer: the
    rules written on the tape, the momentum regime, the position and the clock
    need no model at all.
    """
    return [key for key, model in MODELS.items() if model.covers(ticker)]


def tickers() -> "list[str]":
    """Every symbol some model covers, with the default first.

    What a picker offers as the *known* instruments. It is not a whitelist --
    anything that is streamed can be traded on model-free rules -- so callers
    that offer a free-text choice should union this with what they have.
    """
    seen: "list[str]" = []
    for model in MODELS.values():
        for symbol in model.tickers:
            if symbol not in seen:
                seen.append(symbol)
    return sorted(seen, key=lambda s: (s != DEFAULT_TICKER, s))


def covers(key: "str | None", ticker: "str | None") -> bool:
    """Whether the named model exists for this symbol at all."""
    return get(key).covers(ticker)


def get(key: "str | None") -> AppleModel:
    """The named model, falling back to the default for an unknown key.

    Unknown keys reach here from experiment records written before a model
    existed or after one was removed; the Results page should still render
    rather than crash. Anything about to *run* a config checks membership in
    `MODELS` first (`apple_trader.model_ticker_error`), so the fallback never
    turns a removed model into a different one.
    """
    return MODELS.get(key or DEFAULT_MODEL) or MODELS[DEFAULT_MODEL]


def load(key: "str | None", ticker: "str | None" = None) -> "dict | None":
    """The named model's bundle for one symbol, or None when it cannot be
    assembled.

    A symbol the model was never fitted on is refused here rather than in each
    loader, so "no such model for this ticker" and "the file is missing" are one
    answer to the caller and `unavailable_reason` can tell them apart.
    """
    symbol = (ticker or DEFAULT_TICKER).upper()
    model = get(key)
    if not model.covers(symbol):
        return None
    return model.load(symbol)


def unavailable_reason(key: "str | None", ticker: "str | None" = None) -> str:
    """Why `load` returned None, in the terms a user can act on."""
    symbol = (ticker or DEFAULT_TICKER).upper()
    model = get(key)
    if not model.covers(symbol):
        return (
            f"There is no {model.label} model for {symbol} — it was fitted on "
            f"{', '.join(model.tickers)} only, and nothing claims it transfers."
        )
    if model.unavailable is not None:
        return model.unavailable(symbol)
    return (
        f"No {model.label} model at {model.path(symbol)} "
        f"(or {model.requires} are not installed)."
    )


def strategy(key: "str | None") -> str:
    """Which rule set the named model drives."""
    return get(key).strategy


def bundle_files(key: "str | None", ticker: "str | None" = None) -> "list[Path]":
    """Every saved file the named model's forecast reads for one symbol -- its
    bundle with the sidecars sharing its stem, for HighLow Chain all three
    models' and for a hybrid its levels model's too -- for a caller that
    fingerprints them (ML Lab's tuning)."""
    symbol = (ticker or DEFAULT_TICKER).upper()
    model = get(key)
    stems = [model.path(symbol)]
    if model.levels_of is not None:
        stems.append(get(model.levels_of).path(symbol))
    if model.key == HIGHLOW_CHAIN_KEY:
        try:
            from . import highlow_chain_model

            stems = highlow_chain_model.paths(symbol)
        except ImportError:
            pass
    out: "list[Path]" = []
    for stem in stems:
        out.extend(sorted(stem.parent.glob(f"{stem.stem}*")))
    return out


def levels_of(key: "str | None") -> "str | None":
    """The day-range model whose buy level the named hybrid's entries also
    need (`AppleModel.levels_of`), or None for a model that is its own
    forecast."""
    return get(key).levels_of


def signal_of(key: "str | None") -> "str | None":
    """The model whose signal and exits the named hybrid trades
    (`AppleModel.signal_of`), or None for a model that is its own forecast."""
    return get(key).signal_of


def rules_of(key: "str | None", ticker: "str | None" = None) -> "str | None":
    """The model whose rules the named one trades on this symbol until it has
    a base of its own (`AppleModel.rules_of`), or None for a model with rules
    of its own."""
    model = get(key)
    return model.rules_of((ticker or DEFAULT_TICKER).upper()) if model.rules_of else None


def keys_for_strategy(ticker: "str | None", rule_set: str) -> "list[str]":
    """`keys_for(ticker)` narrowed to the models that drive one rule set --
    what a caller written for one of them offers (Orchestra races day-range
    pairs only)."""
    return [key for key in keys_for(ticker) if MODELS[key].strategy == rule_set]
