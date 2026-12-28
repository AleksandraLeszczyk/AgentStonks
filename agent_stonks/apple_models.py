"""The models Apple Trader can run on, behind one interface.

*Which* saved model the agent trades on is a choice, and this module is where
that choice lives, so the trader, the loop, SimLab and the UI ask for "the model
named X" and never branch on which one they got.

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
`highlow3`           HighLow3's 09:35 AAPL forecast of the whole session:
                     scaled median regression for the high, autoregressive
                     ridge for the low. Reads AAPL and QQQ and drives the
                     same day-range rules. Its bundle carries `kind="highlow3"`
                     and the forecast comes from `highlow3_model`.
`goodmoments`        GoodMoments' forecast of another kind of number: at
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
`goodmoments5`       MU's probability of reaching the close plus 0.15 dollar
                     ADR on a later bar. Its one-entry barrier rules use the
                     probability directly, with a full minute of routing lag.
`next2h`             Next2h (2026-12-18, AMD and MU; AAPL 2026-12-20): two forecasts at the
                     close of every bar from 09:34 to 13:59 -- the highest high
                     and the lowest low of the next two hours -- each the
                     volatility clock (the variance usually still to come,
                     scaled by today's pace) times what a model adds. It drives
                     its own rule set (`STRATEGY_ROOM`): buy when the room up is
                     at least `next2h_rr` times the room down (AMD 1.1, MU 0.933,
                     AAPL 1.047), a take at 0.75 (MU, AAPL 1) of the room up, a
                     stop at 3 times the room down, out after the two hours
                     (`apple_trader.gm_rules_for`).
                     Its bundle carries `kind="next2h"` and the forecasts
                     come from `next2h_model`.
`medianmove`         MedianMove (2026-11-04): HighLow's question with no model
                     in it -- the 9:35 price plus the median of HighLow's own
                     targets over the last 60 sessions, the "no model" every
                     HighLow notebook measures and trades its model against.
                     The day-range rules, unchanged; nothing is fitted, so its
                     "bundle" is the rule's settings (`kind="medianmove"`) and
                     the forecast comes from `medianmove_model`, off HighLow's
                     SIP history. A pair with no base of its own trades its
                     HighLow model's (`AppleModel.rules_of`).
`highlow_goodmoments`
                     A hybrid of HighLow and GoodMoments (2026-11-05; on
                     AAPL and NVDA): GoodMoments' rules, the edge
                     alone buying in the opening window, and from 09:35 a
                     buy also needing the bar's close at or under HighLow's
                     buy level (`AppleModel.levels_of`). Its bundle is
                     GoodMoments' with HighLow's under `HIGHLOW_KEY`;
                     `apple_trader.HighLowGoodMomentsTrader` trades it.
`hilo_next`          HiLo Next (2026-12-25; AAPL, AMD and MU): the other kind
                     of hybrid -- HighLow's day-range setup with its momentum
                     confirmation replaced by Next2h's entry. The levels, the
                     stop, the takes and every breaker are HighLow's; a buy at
                     the buy level also needs Next2h's room up to be at least
                     `next2h_rr` times the room down at that bar's close
                     (`AppleModel.gate_of`) -- or, with `next2h_only`, is made
                     on that alone, at market, with no buy level. Its bundle is HighLow's with
                     Next2h's under `NEXT2H_KEY`, and `DayRangeTrader` trades
                     it, reading the gate where the momentum table was.

Every model that used to sit beside them has been removed -- most recently
Fast&Furious (`fastfurious`, 2026-12-20, the only model with momentum rules;
its shared SIP + IEX tape cache lives on in `minute_tapes`), the HighLow2 +
GoodMoments hybrid (`highlow2_goodmoments`, 2026-12-20) and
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
`apple_trader.build_trader` turns it into a state machine: the range
models drive the day-range rules (two resting levels), GoodMoments the
probability rules (a per-minute edge), GoodMoments5 the barrier rules
(one entry on an absolute probability) and Next2h the room rules (a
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
from importlib import import_module
from pathlib import Path
from typing import Callable

from .config import APPLE_TRADER_MODEL


# The rule sets a model can drive.
STRATEGY_DAYRANGE = "dayrange"
STRATEGY_PROBABILITY = "probability"
STRATEGY_ROOM = "room"
STRATEGY_BARRIER = "barrier"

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
# (saved 2026-10-04). GOOG's bundle was wired up from 2026-10-26 until GOOG's
# models were removed on 2026-12-25 (report `goog-models` in SimLab's Custom
# analysis tab). INTC's bundle (2026-10-06, with a
# rest-of-session head: the high and low from 9:35 to the close, which
# `highlow2_model.forecast_from` hands the trader in place of the day's) was
# wired up until 2026-10-20 and removed at the user's request; its files went
# on 2026-10-25. The notebook has processed GOOGL, MSFT, AMZN, META, NVDA, AMD,
# MU, AVGO and QCOM as training pools, but fitted no model of their own.
# Adding one is this tuple plus its two files in `Code/Models` --
# `_build_bundle` refuses a bundle whose shipped blend (either head) reads
# anything but the base and pre-market groups.
HIGHLOW2_TICKERS = (DEFAULT_TICKER,)

# HighLow3 (2026-12-22), fitted through 2025-12-31. QQQ is an input only.
HIGHLOW3_TICKERS = (DEFAULT_TICKER,)
GOODMOMENTS5_TICKERS = ("MU",)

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

# Which symbols Next2h has a pack for (`next2h_<TICKER>.json`, written
# by `Next2h/scripts/export_app_model.py` from the notebooks' two saved
# models): AMD and MU (each fitted through 2025-12-31, scored on 1 Jan - 16 Oct
# 2026, saved 2026-12-18) and AAPL (fitted through 2025-12-31, scored on 2 Jan -
# 25 Sep 2026, saved 2026-12-20). GOOG had one too, from 2026-12-20 until
# 2026-12-25. Adding one is this tuple plus its pack in `Code/Models` -- and a check that both sides split only on
# `next2h_model.mirrored(peer)` (`_build_bundle` refuses one that does not).
NEXT2H_TICKERS = ("AMD", "MU", "AAPL")

# HighLow + GoodMoments: both models have to be fitted on the symbol. AMD and MU
# have both and had the hybrid from 2026-11-05 until it was removed from them on
# 2026-12-25 (reports `highlow-goodmoments-amd` and `-mu` in SimLab's Custom
# analysis tab).
HIGHLOW_GOODMOMENTS_TICKERS = (DEFAULT_TICKER, "NVDA")

# HiLo Next: HighLow for the levels and Next2h for the entry, so both have to be
# fitted on the symbol.
HILO_NEXT_TICKERS = (DEFAULT_TICKER, "AMD", "MU")

# Which symbols MedianMove is offered on: every one HighLow trades (HighLow2's
# and HighLow3's are among them), so each has its no-model baseline. It is
# fitted on nothing and would run on any symbol with ~150 sessions of SIP
# history, but takes its rules from HighLow (`_medianmove_rules_of`).
MEDIANMOVE_TICKERS = HIGHLOW_TICKERS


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
    # For a day-range model whose buys another model has to allow: that model.
    # Its reading at the bar's close stands where the momentum confirmation
    # stood (`apple_trader.DayRangeTrader._refuse_entry`), and its bundle rides
    # along under its key. Not `levels_of`, which hangs a buy level on another
    # rule set: here the rules are this model's own and only the permission to
    # buy is the other's. None for every model that asks nobody.
    gate_of: "str | None" = None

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


def _load_highlow3(ticker: str = DEFAULT_TICKER) -> "dict | None":
    from . import highlow3_model

    return highlow3_model.load_bundle(ticker)


def _highlow3_path(ticker: str = DEFAULT_TICKER) -> Path:
    from . import highlow3_model

    return highlow3_model.model_path(ticker)


def _highlow3_unavailable(ticker: str = DEFAULT_TICKER) -> str:
    from . import highlow3_model

    return highlow3_model.unavailable_reason(ticker)


def _load_goodmoments5(ticker: str) -> dict | None:
    from . import goodmoments5_model

    return goodmoments5_model.load_bundle(ticker)


def _goodmoments5_path(ticker: str) -> Path:
    from . import goodmoments5_model

    return goodmoments5_model.model_path(ticker)


def _goodmoments5_unavailable(ticker: str) -> str:
    from . import goodmoments5_model

    return goodmoments5_model.unavailable_reason(ticker)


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


def _load_next2h(ticker: str = DEFAULT_TICKER) -> "dict | None":
    """The Next2h pack for one ticker, imported late (LightGBM)."""
    try:
        from . import next2h_model
    except ImportError:
        return None
    return next2h_model.load_bundle(ticker)


def _next2h_path(ticker: str = DEFAULT_TICKER) -> Path:
    try:
        from . import next2h_model
    except ImportError:
        return Path(f"next2h_{(ticker or DEFAULT_TICKER).upper()}.json")
    return next2h_model.model_path(ticker)


def _next2h_unavailable(ticker: str = DEFAULT_TICKER) -> str:
    try:
        from . import next2h_model
    except ImportError:
        return "Next2h needs LightGBM and SciPy, which are not installed."
    return next2h_model.unavailable_reason(ticker)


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
    """The model whose rules MedianMove trades on this symbol: HighLow, which
    is fitted on every one it is offered on."""
    return HIGHLOW_KEY


def _load_highlow_goodmoments(ticker: str = DEFAULT_TICKER) -> "dict | None":
    """GoodMoments' bundle with HighLow's beside it under `HIGHLOW_KEY`, or
    None when either cannot be assembled. GoodMoments' own keys are left as
    they are -- its forecasts, caches and provenance read them -- so the
    hybrid shares GoodMoments' memoised sessions."""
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


def _load_hilo_next(ticker: str = DEFAULT_TICKER) -> "dict | None":
    """HighLow's bundle with Next2h's beside it under `NEXT2H_KEY`, or None
    when either cannot be assembled. HighLow's own keys are left as they are,
    `kind` among them, so the day-range forecast reads it as HighLow's."""
    highlow = _load_highlow(ticker)
    next2h = _load_next2h(ticker)
    if highlow is None or next2h is None:
        return None
    return {**highlow, NEXT2H_KEY: next2h}


def _hilo_next_unavailable(ticker: str = DEFAULT_TICKER) -> str:
    """Which half is missing, in that model's own words."""
    missing = [
        unavailable_reason(key, ticker)
        for key, load_part in ((HIGHLOW_KEY, _load_highlow), (NEXT2H_KEY, _load_next2h))
        if load_part(ticker) is None
    ]
    return " ".join(missing) or "Both halves loaded; try again."


def _hilo_next_rules_of(ticker: str = DEFAULT_TICKER) -> str:
    """The model whose rules HiLo Next trades on this symbol: HighLow, whose
    setup it is."""
    return HIGHLOW_KEY


HIGHLOW_KEY = "highlow"
HIGHLOW2_KEY = "highlow2"
HIGHLOW3_KEY = "highlow3"
GOODMOMENTS_KEY = "goodmoments"
NEXT2H_KEY = "next2h"
GOODMOMENTS5_KEY = "goodmoments5"
MEDIANMOVE_KEY = "medianmove"
HIGHLOW_GOODMOMENTS_KEY = "highlow_goodmoments"
HILO_NEXT_KEY = "hilo_next"

# Each module exposes opening_minutes, opening_feed, warm_history and
# forecast_session. Listing models must not import LightGBM or PyTorch.
RANGE_MODULES = {
    HIGHLOW_KEY: "highlow_model",
    HIGHLOW2_KEY: "highlow2_model",
    HIGHLOW3_KEY: "highlow3_model",
    MEDIANMOVE_KEY: "medianmove_model",
    HILO_NEXT_KEY: "highlow_model",
}


def range_module(key: str):
    return import_module(f".{RANGE_MODULES[key]}", __package__)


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
            "$1.17 (15.8% of the 14-day range), level with HighLow and slightly ahead. "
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
            "trades the day-range strategy as HighLow is set up on the instrument -- its base "
            "configuration, the levels, exits, breach rule and days off -- "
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
    HIGHLOW_GOODMOMENTS_KEY: AppleModel(
        key=HIGHLOW_GOODMOMENTS_KEY,
        label="HighLow + GoodMoments",
        summary=(
            "GoodMoments' rules with HighLow as a second vote on every buy after the opening "
            "window. In the session's first five "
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
            "the ticker and, where its HighLow reads them, SPY, its peers and the pre-market)"
        ),
        strategy=STRATEGY_PROBABILITY,
        tickers=HIGHLOW_GOODMOMENTS_TICKERS,
        load=_load_highlow_goodmoments,
        path=_goodmoments_path,
        unavailable=_highlow_goodmoments_unavailable,
        signal_of=GOODMOMENTS_KEY,
        levels_of=HIGHLOW_KEY,
    ),
    # Append new models so the models before them keep their places and ML Lab its
    # colours, which go by position (`ml_lab.app._ml_model_color`).
    NEXT2H_KEY: AppleModel(
        key=NEXT2H_KEY,
        label="Next2h model",
        summary=(
            "FinNotebooks' Next2h forecasts, made at the close of every minute from 09:34 to "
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
            "by 71-76 bps. AAPL: as "
            "MU, the high the clock alone, the low LightGBM fitted on every feature but splitting "
            "on eight (implied volatility, the ADR against its 60-session level, yesterday's range "
            "and volatility, the session's volatility and volume, the 60-day move, the distance to "
            "the 28-session average close); each misses by 28-29 bps, the low 0.3% better than "
            "the clock alone. "
            "It drives "
            "its own rules: buy when the room up is at least a set "
            "multiple of the room down, a take at a share of the room up, a stop at a multiple of "
            "the room down, otherwise out after the two hours. AMD (1.1, 0.75, 3): 68 test "
            "trades, +$1,049 at $10,000 a trade (Sharpe 1.52) against +$2,164 holding AMD. MU "
            "(0.933, 1, 3 -- long only, picked after its headline rule's test, which sold short): "
            "420 trades, +$884 (Sharpe 0.31) against +$3,803 holding MU, no edge beyond luck. "
            "AAPL (1.047, 1, 3 -- long only, declared before the test; "
            "its headline rule sold short on every trade): no test trade at all, since the "
            "refitted models' ratio never passes 1.015, and none of its 45 long rule sets made "
            "money on validation; holding AAPL made +$2,256."
        ),
        requires=(
            "The exported pack (next2h_<TICKER>.json; LightGBM for AMD's, SciPy for all), "
            "Alpaca credentials for ~130 days of SIP and IEX minute bars (MU: LRCX's and SMH's "
            "too), today's live ones and this morning's "
            "pre-market (MU: the 20 sessions' before; AAPL none), "
            "the shared option cache (the contract list and daily option bars) and, for AMD, "
            "Yahoo's analyst actions"
        ),
        strategy=STRATEGY_ROOM,
        tickers=NEXT2H_TICKERS,
        load=_load_next2h,
        path=_next2h_path,
        unavailable=_next2h_unavailable,
    ),
    HIGHLOW3_KEY: AppleModel(
        key=HIGHLOW3_KEY,
        label="HighLow3 model",
        summary=(
            "HighLow3 forecasts AAPL's full session at 09:35 ET. The high uses median "
            "regression on the AAPL and QQQ openings, prior volatility and the expected "
            "range. The low uses ridge regression on past declines from the 09:34 close. "
            "Both estimates include the opening range. Over 244 held-out sessions the "
            "mean absolute errors were $1.54 for the high and $1.42 for the low. "
            "Neither improvement over the rolling median was conclusive. Apple Trader "
            "uses its standard day-range rules with untuned starting levels."
        ),
        requires=(
            "The highlow3_AAPL.json export and Alpaca minute bars for AAPL and QQQ "
            "(credentials needed outside the minute tape cache)"
        ),
        strategy=STRATEGY_DAYRANGE,
        tickers=HIGHLOW3_TICKERS,
        load=_load_highlow3,
        path=_highlow3_path,
        unavailable=_highlow3_unavailable,
    ),
    GOODMOMENTS5_KEY: AppleModel(
        key=GOODMOMENTS5_KEY,
        label="GoodMoments5 model",
        summary=(
            "GoodMoments5 estimates the probability that a later MU high reaches the "
            "current close plus 0.15 ADR before the bell. ADR is the mean dollar range "
            "of the previous 14 sessions. The first probability of at least 78% signals "
            "one long for the day. A probability of 74% or less signals an exit. "
            "Orders based on probability wait one full minute after the bar closes. "
            "The original trading rule lost money in both held-out periods."
        ),
        requires="LightGBM, the goodmoments5_MU.json export and 75 prior MU sessions of SIP minute bars",
        strategy=STRATEGY_BARRIER,
        tickers=GOODMOMENTS5_TICKERS,
        load=_load_goodmoments5,
        path=_goodmoments5_path,
        unavailable=_goodmoments5_unavailable,
    ),
    HILO_NEXT_KEY: AppleModel(
        key=HILO_NEXT_KEY,
        label="HiLo Next",
        summary=(
            "HighLow's day-range setup with its momentum confirmation replaced by Next2h's "
            "entry. HighLow forecasts the session's high and low once, at 9:35, and the buy and "
            "sell levels, the stop, the takes, the circuit breakers and the breach rules are the "
            "day-range strategy's, hung off that forecast. When a bar reaches the buy level, the "
            "buy goes in only if Next2h's forecast at that bar's close -- how far the price "
            "reaches up and down over the next two hours -- has the room up at least a set "
            "multiple of the room down; an add lower down asks the same again. Next2h forecasts "
            "from 09:34 to 13:59, so nothing is bought after that; a position already held keeps "
            "HighLow's exits to the close. Until an ML Lab Tuning pick is set for HiLo Next "
            "itself, it trades HighLow's setup on the instrument with Next2h's entry on it."
        ),
        requires=(
            "everything HighLow needs (PyTorch, its bundle, ~220 days of SIP minute history for "
            "the ticker and, where its HighLow reads them, SPY, its peers and the pre-market) and "
            "everything Next2h needs (its exported pack, ~130 days of Alpaca SIP and IEX minute "
            "bars, the option cache; for AMD Yahoo's analyst actions, for MU LRCX's and SMH's "
            "bars)"
        ),
        strategy=STRATEGY_DAYRANGE,
        tickers=HILO_NEXT_TICKERS,
        load=_load_hilo_next,
        path=_highlow_path,
        unavailable=_hilo_next_unavailable,
        rules_of=_hilo_next_rules_of,
        gate_of=NEXT2H_KEY,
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
    bundle with the sidecars sharing its stem, and for a hybrid its levels or
    its gate model's too -- for a caller that fingerprints them (ML Lab's
    tuning)."""
    symbol = (ticker or DEFAULT_TICKER).upper()
    model = get(key)
    stems = [model.path(symbol)]
    stems.extend(
        get(other).path(symbol) for other in (model.levels_of, model.gate_of) if other is not None
    )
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


def gate_of(key: "str | None") -> "str | None":
    """The model whose forecast has to allow the named one's buys
    (`AppleModel.gate_of`), or None for a model that asks nobody."""
    return get(key).gate_of


def keys_for_strategy(ticker: "str | None", rule_set: str) -> "list[str]":
    """`keys_for(ticker)` narrowed to the models that drive one rule set."""
    return [key for key in keys_for(ticker) if MODELS[key].strategy == rule_set]
