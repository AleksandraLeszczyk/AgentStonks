"""The Streamlit form Apple Trader is configured in, for every app.

One module rather than one per app: the live dashboard, SimLab and ML Lab all
offer this agent, and two copies of a form drift the first time a range is widened or
a knob is added.
They had already been forked once -- `ui.py` and `simlab/app.py` each carried
their own copy of these functions -- and the copies still agreed on every
range, step and format, which is exactly the state in which merging them is
cheap.

Structure here, wording from the caller
---------------------------------------
What is shared is the *shape* of the form: which knobs exist, what they are
allowed to be, how the widget keys are built, and the config that comes out.
Drift there is a bug -- a range ML Lab will sweep and the live app will refuse.

What is not shared is the prose, because the two audiences differ and the
difference is deliberate. the labs' help text says which knob is worth sweeping
and how a setting lands in Results; the dashboard's says what the setting will
do to a run that is about to start with real money's worth of paper behind it.
Flattening those into one voice would lose something both apps were written to
say, so each passes its own `FormCopy` and this module never invents a sentence
of its own -- beyond the few that are numbers worked out from the form itself.

Nothing is written into the panel
---------------------------------
Every explanation lives behind a `?`: on a widget's own help, or on the small
section headings that group the knobs. The panel itself is only the controls,
plus a warning where a combination is legal but almost certainly not what was
meant. Prose written into the page between the widgets made the form hard to
scan; in a tooltip it is there for whoever asks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING

import streamlit as st

from . import apple_models, base_configs, event_days, intraday_vol_model, market_fall
from .apple_trader import (
    DOWN_GAMMA_LABEL, NEXT2H_ONLY_LABEL, SPY_DROP_LABEL, SPY_FALL_LABEL, AppleTraderConfig,
    base_record, confirmation_for, dayrange_levels, default_config, gate_entry_for,
    gate_only_for, min_win_for, shipped_config, stop_for,
)

if TYPE_CHECKING:
    from .candidates import SelectionRules
    from .orchestra import OrchestraConfig
from .config import (
    APPLE_TRADER_GM_STOP_RAISE,
    APPLE_TRADER_MIN_WIN_K,
    APPLE_TRADER_NO_BUY_SPY_FALL_K,
    APPLE_TRADER_SELL_ON_SPY_DROP_K,
    BREACH_CONDITIONAL,
    BREACH_EXTENDS,
    BREACH_LABELS,
    BREACH_OFF,
    BREACH_OFFERED,
    LEVEL_UNITS,
    LEVEL_UNIT_LABELS,
    TAKE_EITHER,
    TAKE_MOMENTUM,
    UNIT_ADR,
    UNIT_PRED_RANGE,
)


@dataclass(frozen=True)
class FormCopy:
    """One app's half of the form: its widget-key namespace and its wording.

    `help` and `sections` are keyed by name rather than being separate
    attributes so that adding a knob needs no change here -- a missing key
    renders a knob (or a heading) with no `?`, which is a thin form rather than
    a crash.
    """

    #: Namespaces every widget key, so both apps can render this in one
    #: process (and SimLab can render several setups) without colliding.
    prefix: str
    #: Appended to an instrument the app cannot currently run -- "not streamed"
    #: live, "not in the datasets" in SimLab.
    unavailable_suffix: str
    instrument_help: str
    model_help: str
    #: The `?` on each section heading: "dayrange" (the levels),
    #: "dayrange_breach", "dayrange_exits", "dayrange_breaker", "dayrange_skip".
    sections: "dict[str, str]" = field(default_factory=dict)
    #: Help text per knob, and per model as `model_<key>` -- the latter is
    #: appended to the model picker's own help for the model selected.
    help: "dict[str, str]" = field(default_factory=dict)
    #: Appended to every key past the model picker: the pair's base
    #: configuration's digest (`base_configs.key_suffix`), set by `params`.
    suffix: str = ""
    #: False drops the days-off knob and sits no session out (`skip_param`):
    #: ML Lab's Tuning replays every session and leaves special days out on
    #: the job's results instead.
    days_off: bool = True

    def key(self, name: str) -> str:
        return f"{self.prefix}_{name}{self.suffix}"


def params(
    symbols: "list[str] | None",
    copy: FormCopy,
    seed: "AppleTraderConfig | None" = None,
    template: "AppleTraderConfig | None" = None,
) -> AppleTraderConfig:
    """Apple Trader's instrument and tunables, as one config.

    The instrument comes first because it decides which models exist, and the
    model then decides which rules apply.

    `seed` is a running agent's configuration. The buy and sell distances open
    on its numbers rather than the instrument's shipped pair whenever the two
    widgets are drawn fresh -- which Streamlit does after they have been off
    screen for a run. A running agent adopts what these two widgets hold
    (`DayRangeTrader._adopt_form_levels`), so re-seeding them from the shipped
    pair would quietly move its orders.

    Everything past the model opens on the pair's base configuration when
    ML Lab has set one (`default_config`), and keeps what the form has no knob
    for -- a level source, the fill rule -- from it too. Every key past the
    model carries the base's digest, so a new base re-seeds the whole form.

    `template` is a whole configuration to open on instead -- ML Lab's Tuning
    form filled from a past job: the instrument and the model open on its
    pair, and while that pair is picked, everything past the model opens on
    it in place of the base. Only widgets drawn fresh open on it, so the
    caller gives them keys of their own (`copy.prefix`).
    """
    start = template if template is not None else AppleTraderConfig()
    # The instrument and the model in one row (the user's ask, 2026-11-14).
    instrument_col, model_col = st.columns(2, vertical_alignment="bottom")
    ticker = instrument_row(start, symbols, copy, instrument_col)
    keys = apple_models.keys_for(ticker)
    default_key = start.model_key if start.model_key in keys else keys[0]
    # Scoped to the instrument: the models on offer change with it, and a
    # widget holding one that is no longer an option would be a stale
    # selection rather than a choice.
    model_widget = f"{copy.prefix}_model_{ticker}"
    shown = st.session_state.get(model_widget, default_key)
    model_key = str(
        model_col.selectbox(
            "Model",
            keys,
            index=keys.index(default_key),
            format_func=model_label,
            key=model_widget,
            help=model_help(shown if shown in keys else default_key, copy, ticker),
        )
    )
    bundle = apple_models.load(model_key, ticker)
    if bundle is None:
        st.error(apple_models.unavailable_reason(model_key, ticker))
    defaults = default_config(ticker, model_key)
    if template is not None and (template.model_key, template.ticker.upper()) == (model_key, ticker):
        defaults = template
    copy = replace(copy, suffix=pair_suffix(model_key, ticker))
    if apple_models.strategy(model_key) == apple_models.STRATEGY_PROBABILITY:
        return probability_params(defaults, model_key, ticker, copy)
    if apple_models.strategy(model_key) == apple_models.STRATEGY_ROOM:
        return room_params(defaults, model_key, ticker, copy)
    if apple_models.strategy(model_key) == apple_models.STRATEGY_BARRIER:
        return barrier_params(defaults, copy)
    return dayrange_params(defaults, model_key, ticker, copy, seed)


def pair_suffix(model_key: str, ticker: str) -> str:
    """The digest of the base a pair's form opens on (`base_record`), for its
    widget keys -- for a hybrid with none of its own, its two models' (
    `default_config` opens it on theirs), so the size and the days off its
    signal model's base set are not overridden by whatever another model's
    form left in the same widgets. Empty with no base."""
    _, based_on = base_record(model_key, ticker)
    if based_on:
        return base_configs.key_suffix(based_on, ticker)
    if apple_models.levels_of(model_key) is not None:
        return "".join(
            base_configs.key_suffix(part, ticker)
            for part in (apple_models.signal_of(model_key), apple_models.levels_of(model_key))
        )
    return ""


def gate_suffix(model_key: str, ticker: str) -> str:
    """The digest of the base Next2h's entry opens on, for a day-range pair it
    allows the buys of (HiLo Next) that has no base of its own: Next2h's on the
    symbol (`gate_entry_for`), which `pair_suffix` -- the digest of HighLow's,
    where the rest of the pair opens -- does not carry. On the entry's own key
    alone, so a new Next2h base re-seeds that box and nothing else."""
    gate = apple_models.gate_of(model_key)
    if gate is None or base_configs.entry(model_key, ticker):
        return ""
    return base_configs.key_suffix(gate, ticker)


def gate_param(
    defaults: AppleTraderConfig, model_key: str, ticker: str, copy: FormCopy, column,
) -> float:
    """Next2h's entry on the day-range form (HiLo Next), where the momentum
    confirmation period is on the others: how many times the room down the room
    up has to be before a bar at the buy level is bought. Keyed by model and
    instrument, as on Next2h's own form."""
    return float(column.number_input(
        "Next2h entry: room up at least (× the room down)",
        min_value=0.5, max_value=3.0, value=float(defaults.next2h_rr), step=0.01, format="%.3f",
        key=copy.key(f"next2h_rr_{model_key}_{ticker}{gate_suffix(model_key, ticker)}"),
        help=copy.help.get("gate_next2h_rr"),
    ))


def gate_only_param(
    defaults: AppleTraderConfig, model_key: str, ticker: str, copy: FormCopy,
) -> bool:
    """Whether HiLo Next buys on that entry alone, skipping the buy level
    (`AppleTraderConfig.next2h_only`, 2026-12-25). The buy distance above stays:
    the stop is still a share of the gain it makes with the sell."""
    return bool(st.checkbox(
        NEXT2H_ONLY_LABEL,
        value=bool(defaults.next2h_only),
        key=copy.key(f"next2h_only_{model_key}_{ticker}"),
        help=copy.help.get("gate_next2h_only"),
    ))


def probability_params(
    defaults: AppleTraderConfig, model_key: str, ticker: str, copy: FormCopy,
) -> AppleTraderConfig:
    """GoodMoments' rules: the edge a buy needs, the take and the stop in ADRs,
    the take's optional fall with the intraday volatility curve, the optional
    momentum confirmation of the buy and the take, the optional sale on a
    fading edge -- notebook 4's pick by default -- and the circuit breakers:
    the raise of the edge a buy needs after every stop, and SPY's.

    Keyed by model and instrument, since an edge and a take picked on one
    symbol's forecasts say nothing about another's, and read once, at
    ▶ Start. The size is the day-range form's own widget, so one number is the
    position size whichever model is picked.
    """
    section("Signal", copy.sections.get("probability"))
    col_a, col_b = st.columns(2)
    enter = col_a.number_input(
        "Entry: edge at least",
        min_value=-0.20, max_value=0.30, value=float(defaults.gm_enter), step=0.01, format="%.3f",
        key=copy.key(f"gm_enter_{model_key}_{ticker}"),
        help=copy.help.get("gm_enter"),
    )
    position_pct = col_b.number_input(
        "Position size (% of cash)",
        min_value=1.0, max_value=100.0, value=defaults.position_pct, step=5.0,
        key=copy.key("dayrange_size"),
        help=copy.help.get("position_pct"),
    )
    take_k = col_a.number_input(
        "Take-profit (ADR over the fill, 0 = off)",
        min_value=0.0, max_value=2.0, value=float(defaults.gm_take_k), step=0.05, format="%.2f",
        key=copy.key(f"gm_take_k_{model_key}_{ticker}"),
        help=copy.help.get("gm_take_k"),
    )
    stop_k = col_b.number_input(
        "Stop (ADR under the fill, 0 = off)",
        min_value=0.0, max_value=3.0, value=float(defaults.gm_stop_k), step=0.05, format="%.2f",
        key=copy.key(f"gm_stop_k_{model_key}_{ticker}"),
        help=copy.help.get("gm_stop_k"),
    )
    # Only with a fitted curve for the symbol (`intraday_vol_model.TICKERS`).
    has_curve = intraday_vol_model.load(ticker) is not None
    adaptive_on = col_a.checkbox(
        "Take follows intraday volatility",
        value=defaults.gm_take_min_k is not None and has_curve,
        disabled=not has_curve,
        key=copy.key(f"gm_take_adaptive_{model_key}_{ticker}"),
        help=(copy.help.get("gm_take_min_k") or "") + (
            "" if has_curve else f"\n\nNo intraday volatility curve for {ticker}."
        ),
    )
    take_min_value = col_b.number_input(
        "…down to, at the quietest minute (ADR)",
        min_value=0.0, max_value=2.0,
        value=float(defaults.gm_take_min_k if defaults.gm_take_min_k is not None else 0.1),
        step=0.05, format="%.2f", disabled=not adaptive_on,
        key=copy.key(f"gm_take_min_k_{model_key}_{ticker}"),
        help=copy.help.get("gm_take_min_k"),
    )
    gm_take_min_k = float(take_min_value) if adaptive_on and float(take_k) > 0 else None
    if gm_take_min_k is not None and gm_take_min_k > float(take_k):
        st.warning(
            f"The take at the quietest minute ({gm_take_min_k:.2f} ADR) has to be at most the "
            f"take-profit above ({float(take_k):.2f}), its value at the most volatile minute: "
            "the take is flat until it is."
        )
        gm_take_min_k = None
    exit_on = col_a.checkbox(
        "Sell when the edge fades",
        value=defaults.gm_exit is not None,
        key=copy.key(f"gm_exit_on_{model_key}_{ticker}"),
        help=copy.help.get("gm_exit"),
    )
    exit_value = col_b.number_input(
        "…under this edge",
        min_value=-0.30, max_value=0.30,
        value=float(defaults.gm_exit if defaults.gm_exit is not None else 0.0),
        step=0.01, format="%.3f", disabled=not exit_on,
        key=copy.key(f"gm_exit_{model_key}_{ticker}"),
        help=copy.help.get("gm_exit"),
    )
    gm_exit = float(exit_value) if exit_on else None
    # Both sides of HighLow's behaviour table: the entry and the take.
    confirm_bars = col_a.number_input(
        "Momentum confirmation period (bars, 0 = off)",
        min_value=0, max_value=60, value=int(defaults.gm_confirm_bars), step=1,
        key=copy.key(f"gm_confirm_bars_{model_key}_{ticker}"),
        help=copy.help.get("gm_confirm_bars"),
    )
    time_limit = time_limit_param(defaults, copy, col_b)
    spy_drop = spy_drop_param(defaults, copy)
    if gm_exit is not None and gm_exit >= float(enter):
        st.warning(
            f"The exit ({gm_exit:+.3f}) has to sit below the entry ({float(enter):+.3f}), or every "
            "buy would be sold on the next bar: the sale on a fading edge is off until it does."
        )
        gm_exit = None
    gm_stop_raise = stop_raise_param(defaults, model_key, ticker, copy)
    spy_fall = spy_fall_param(defaults, copy)
    levels = (
        hybrid_levels_params(defaults, model_key, ticker, copy)
        if apple_models.levels_of(model_key) is not None else {}
    )
    skip_events = skip_param(defaults, copy)
    down_gamma = down_gamma_param(defaults, copy)
    return replace(
        defaults,
        model_key=model_key,
        ticker=ticker,
        position_pct=float(position_pct),
        gm_enter=float(enter),
        gm_exit=gm_exit,
        gm_take_k=float(take_k),
        gm_take_min_k=gm_take_min_k,
        gm_stop_k=float(stop_k),
        gm_confirm_bars=int(confirm_bars),
        gm_stop_raise=gm_stop_raise,
        time_limit_minutes=time_limit,
        sell_on_spy_drop_k=spy_drop,
        skip_events=skip_events,
        no_buy_down_negative_gamma=down_gamma,
        no_buy_spy_fall_k=spy_fall,
        **levels,
    )


def barrier_inputs(defaults: AppleTraderConfig, copy: FormCopy) -> dict:
    """The same four policy settings in Apple Trader and Orchestra."""
    left, right = st.columns(2)
    suffix = f"{defaults.model_key}_{defaults.ticker}"
    enter = left.number_input(
        "Entry probability ≥", min_value=0.01, max_value=1.0, value=defaults.gm5_enter,
        step=0.01, format="%.3f", key=copy.key(f"gm5_enter_{suffix}"),
        help="A value of 0.78 means 78%. Only one long can open per session.",
    )
    # Keep the exit strictly below the entry when the entry is lowered.
    upper = round(enter - 0.001, 6)
    exit_p = right.number_input(
        "Exit probability ≤", min_value=0.0, max_value=upper, value=min(defaults.gm5_exit, upper),
        step=0.01, format="%.3f", key=copy.key(f"gm5_exit_{suffix}"),
        help="Only forecasts from the entry minute onward can trigger this exit.",
    )
    take = left.number_input(
        "Take-profit (ADR over fill)", min_value=0.005, max_value=2.0, value=defaults.gm5_take_k,
        step=0.005, format="%.3f", key=copy.key(f"gm5_take_k_{suffix}"),
    )
    stop = right.number_input(
        "Stop (ADR under fill)", min_value=0.005, max_value=3.0, value=defaults.gm5_stop_k,
        step=0.005, format="%.3f", key=copy.key(f"gm5_stop_k_{suffix}"),
    )
    return {"gm5_enter": enter, "gm5_exit": exit_p, "gm5_take_k": take, "gm5_stop_k": stop}


def barrier_params(defaults: AppleTraderConfig, copy: FormCopy) -> AppleTraderConfig:
    section("Barrier probability", apple_models.get(defaults.model_key).summary)
    numbers = barrier_inputs(defaults, copy)
    size = st.number_input(
        "Position size (% of cash)", min_value=1.0, max_value=100.0, value=defaults.position_pct,
        step=5.0, key=copy.key("dayrange_size"), help=copy.help.get("position_pct"),
    )
    drop = spy_drop_param(defaults, copy)
    section("Circuit breaker", copy.sections.get("spy_breaker"))
    return replace(
        defaults, **numbers, position_pct=size, sell_on_spy_drop_k=drop,
        no_buy_spy_fall_k=spy_fall_param(defaults, copy), skip_events=skip_param(defaults, copy),
        no_buy_down_negative_gamma=down_gamma_param(defaults, copy),
    )


def room_params(
    defaults: AppleTraderConfig, model_key: str, ticker: str, copy: FormCopy,
) -> AppleTraderConfig:
    """Next2h's rules: how much more room up than down a buy needs, the take
    and the stop as multiples of the two forecasts, the clock -- notebook 5's pick
    by default -- and the circuit breakers every rule set shares (SPY's, the
    falling negative-gamma day, the days off).

    Keyed by model and instrument like GoodMoments', and read once, at ▶ Start.
    The size is the day-range form's own widget, so one number is the position
    size whichever model is picked.
    """
    section("Signal", copy.sections.get("room"))
    col_a, col_b = st.columns(2)
    rr = col_a.number_input(
        "Entry: room up at least (× the room down)",
        min_value=0.5, max_value=3.0, value=float(defaults.next2h_rr), step=0.01, format="%.3f",
        key=copy.key(f"next2h_rr_{model_key}_{ticker}"),
        help=copy.help.get("next2h_rr"),
    )
    position_pct = col_b.number_input(
        "Position size (% of cash)",
        min_value=1.0, max_value=100.0, value=defaults.position_pct, step=5.0,
        key=copy.key("dayrange_size"),
        help=copy.help.get("position_pct"),
    )
    take_k = col_a.number_input(
        "Take-profit (× the room up, 0 = off)",
        min_value=0.0, max_value=2.0, value=float(defaults.next2h_take_k), step=0.05, format="%.2f",
        key=copy.key(f"next2h_take_k_{model_key}_{ticker}"),
        help=copy.help.get("next2h_take_k"),
    )
    stop_k = col_b.number_input(
        "Stop (× the room down, 0 = off)",
        min_value=0.0, max_value=6.0, value=float(defaults.next2h_stop_k), step=0.25, format="%.2f",
        key=copy.key(f"next2h_stop_k_{model_key}_{ticker}"),
        help=copy.help.get("next2h_stop_k"),
    )
    hold = col_a.number_input(
        "Out after (min from the decision)",
        min_value=1, max_value=390, value=int(defaults.next2h_hold_minutes), step=5,
        key=copy.key(f"next2h_hold_minutes_{model_key}_{ticker}"),
        help=copy.help.get("next2h_hold_minutes"),
    )
    adr_stop_k = col_b.number_input(
        "Stop loss (ADR under the fill, 0 = off)",
        min_value=0.0, max_value=3.0, value=float(defaults.next2h_adr_stop_k), step=0.05, format="%.2f",
        key=copy.key(f"next2h_adr_stop_k_{model_key}_{ticker}"),
        help=copy.help.get("next2h_adr_stop_k"),
    )
    spy_drop = spy_drop_param(defaults, copy)
    section("Circuit breaker", copy.sections.get("spy_breaker"))
    spy_fall = spy_fall_param(defaults, copy)
    skip_events = skip_param(defaults, copy)
    down_gamma = down_gamma_param(defaults, copy)
    return replace(
        defaults,
        model_key=model_key,
        ticker=ticker,
        position_pct=float(position_pct),
        next2h_rr=float(rr),
        next2h_take_k=float(take_k),
        next2h_stop_k=float(stop_k),
        next2h_adr_stop_k=float(adr_stop_k),
        next2h_hold_minutes=int(hold),
        sell_on_spy_drop_k=spy_drop,
        skip_events=skip_events,
        no_buy_down_negative_gamma=down_gamma,
        no_buy_spy_fall_k=spy_fall,
    )


def stop_raise_param(
    defaults: AppleTraderConfig, model_key: str, ticker: str, copy: FormCopy,
) -> float:
    """GoodMoments' circuit breaker: how much each stop raises the edge a buy
    needs for the rest of the session. Switched off by its box rather than by
    a 0, like the day-range breaker, so the step stays on screen, greyed out."""
    section("Circuit breaker", copy.sections.get("probability_breaker"))
    col_a, col_b = st.columns(2)
    raise_on = col_a.checkbox(
        "Raise the entry after a stop",
        value=defaults.gm_stop_raise > 0,
        key=copy.key(f"gm_stop_raise_on_{model_key}_{ticker}"),
        help=copy.help.get("gm_stop_raise"),
    )
    step = col_b.number_input(
        "…by this much per stop (edge)",
        min_value=0.005, max_value=0.30,
        value=float(defaults.gm_stop_raise or APPLE_TRADER_GM_STOP_RAISE),
        step=0.01, format="%.3f", disabled=not raise_on,
        key=copy.key(f"gm_stop_raise_{model_key}_{ticker}"),
        help=copy.help.get("gm_stop_raise"),
    )
    if raise_on and not defaults.gm_stop_k:
        col_a.caption("The stop is off, so nothing will raise it.")
    return float(step) if raise_on else 0.0


def hybrid_levels_params(
    defaults: AppleTraderConfig, model_key: str, ticker: str, copy: FormCopy,
) -> dict:
    """A hybrid's second vote: the buy level its levels model would rest, which
    a buy after the opening window has to close at or under -- its distance
    under the predicted high and what a breach does to it. The unit, the kept
    width and the containment come from the levels model's configuration
    (`apple_trader.default_config`); the sell is 0, since nothing sells there."""
    parent = apple_models.get(apple_models.levels_of(model_key)).label.replace(" model", "")
    section(f"{parent} buy level", (copy.sections.get("hybrid_levels") or "").format(model=parent))
    unit_label = UNIT_FORM_LABELS[defaults.level_unit]
    buy_k = st.number_input(
        f"Buy at or under (× {unit_label} below {parent}'s predicted high)",
        min_value=0.05, max_value=3.0, value=float(defaults.buy_k), step=0.05, format="%.2f",
        key=copy.key(f"buy_k_{model_key}_{ticker}"),
        help=(copy.help.get("hybrid_buy_k") or "").format(
            ticker=ticker, buy_k=f"{float(defaults.buy_k):g}", model=parent,
        ) or None,
    )
    breach_update = breach_param(defaults, copy, scope=ticker)
    return {
        "buy_k": float(buy_k), "sell_k": 0.0,
        "breach_update": breach_update,
        **held_params(defaults, breach_update, copy),
        **extension_params(defaults, breach_update, copy),
    }


def instrument_row(
    defaults: AppleTraderConfig, symbols: "list[str] | None", copy: FormCopy,
    column=None,
) -> str:
    """The symbol this run trades, out of the ones a model exists for.

    Not a free-text field: the model *is* the strategy, so the list is exactly
    `apple_models.tickers()`. `column` is where it is drawn -- beside the
    model since 2026-11-14 -- the page by default.
    """
    options = apple_models.tickers()
    available = {str(s).strip().upper() for s in (symbols or [])}
    current = st.session_state.get(copy.key("ticker")) or defaults.ticker
    ticker = str(
        (column or st).selectbox(
            "Instrument",
            options,
            index=options.index(current) if current in options else 0,
            format_func=(
                lambda t: t if not available or t in available
                else f"{t} ({copy.unavailable_suffix})"
            ),
            key=copy.key("ticker"),
            help=instrument_help(options, copy),
        )
    )
    return ticker


def instrument_help(options: "list[str]", copy: FormCopy) -> str:
    """The instrument picker's `?`, ending with which models each symbol has."""
    fitted = "\n".join(
        f"- **{t}**: "
        + ", ".join(apple_models.get(k).label for k in apple_models.keys_for(t))
        for t in options
    )
    return f"{copy.instrument_help}\n\n**Models fitted per instrument**\n\n{fitted}"


def model_help(key: str, copy: FormCopy, ticker: str = "") -> str:
    """The model picker's `?`: what picking a model means, then the one picked.

    The registry's summary says what the model is; the app's own note, keyed by
    model rather than by strategy, says what it does to a run here -- the two
    day-range models share a rule set and differ only in what the levels are
    measured below, which is exactly what a reader choosing between them needs.
    The help is built before the widget renders, so it describes the selection
    the widget is holding: the one on screen. Last, whether the pair opens on
    a base configuration (`base_help`).
    """
    model = apple_models.get(key)
    parts = [copy.model_help, f"**{model.label}**", model.summary]
    note = copy.help.get(f"model_{key}")
    if note:
        parts.append(note)
    if ticker:
        parts.append(base_help(key, ticker))
    return "\n\n".join(p for p in parts if p)


def base_help(model_key: str, ticker: str) -> str:
    """Where the form's starting values come from when the pair has a base
    configuration (`base_configs`): when it was set, from what, and every field
    in which it differs from the shipped defaults -- the ones without a knob
    here included, since nothing else on the form shows them. Empty without one.
    A model with no rules of its own and no base (MedianMove) names the base of
    the model whose rules it trades, which it opens on (`base_record`).
    """
    _, based_on = base_record(model_key, ticker)
    found = base_configs.entry(based_on, ticker) if based_on else None
    if not found:
        return ""
    changed = config_changes(
        default_config(ticker, model_key), shipped_config(ticker, model_key), "shipped"
    )
    source = found.get("source") or {}
    origin = f" from tuning job `{source['job_id']}`" if source.get("job_id") else ""
    whose = (
        "" if based_on == model_key
        else f" — {apple_models.get(based_on).label}'s, whose rules this model trades until "
        "it has a base of its own"
    )
    lines = [
        f"**Base configuration{whose}.** Set {str(found.get('set_at', ''))[:10]}{origin}: "
        "this form opens on it rather than on the shipped defaults."
    ]
    lines.append(
        "It differs from them in " + "; ".join(changed) + "." if changed
        else "It is the same as the shipped defaults."
    )
    gate = apple_models.gate_of(model_key)
    if based_on != model_key and gate is not None:
        name = apple_models.get(gate).label.replace(" model", "")
        lines.append(
            f"The {name} entry opens on {name}'s own current configuration on {ticker}."
            if base_configs.entry(gate, ticker) else
            f"The {name} entry opens on {name}'s shipped rule for {ticker}."
        )
    return "\n\n".join(lines)


def config_changes(new: AppleTraderConfig, old: AppleTraderConfig, word: str) -> "list[str]":
    """Every field in which `new` differs from `old`, as "`field` new (word old)".

    Each side read as the form opens on it (`as_form_writes`), since that is
    what a run started from either would trade: a base set before 2026-10-27
    carries "momentum" and an unread zone length the form writes as "either"
    and 0, which is no difference at all.
    """
    new, old = as_form_writes(new), as_form_writes(old)
    return [
        f"`{f.name}` {_field_text(getattr(new, f.name))} "
        f"({word} {_field_text(getattr(old, f.name))})"
        for f in fields(AppleTraderConfig)
        if f.name not in ("model_key", "ticker")
        and getattr(new, f.name) != getattr(old, f.name)
    ]


def as_form_writes(config: AppleTraderConfig) -> AppleTraderConfig:
    """`config` as `exit_params` writes it back: both takes under "either",
    a zone "momentum" never read at 0, and no stand-down after a take under the
    buy level -- and, from `dayrange_params` since 2026-11-14, no ladder."""
    zone = int(config.zone_min_bars) if config.take_trigger != TAKE_MOMENTUM else 0
    try:
        return replace(
            config, take_trigger=TAKE_EITHER, zone_min_bars=zone,
            take_under_buy_stands_down=False, scale_in=False,
        )
    except ValueError:
        # A legacy momentum take beside a zone: no form writes it, so as it is.
        return config


def _field_text(value) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (tuple, list)):
        return "+".join(str(v) for v in value) or "none"
    return str(value)


def model_label(key: str) -> str:
    """One picker entry: the model's name."""
    return apple_models.get(key).label


def dayrange_params(
    defaults: AppleTraderConfig, model_key: str, ticker: str, copy: FormCopy,
    seed: "AppleTraderConfig | None" = None,
) -> AppleTraderConfig:
    """The day-range rules: a resting buy below the predicted high under
    **Enter**, and the sell at the top of the **Exits** (`sell_params`) --
    the layout since 2026-11-14 (the user's ask), when the section was still
    "Levels" and held both distances, the sell-above-the-fill box and the
    ladder ("Buy again lower while cash allows", no box since: written off).

    Both distances start from the model and instrument's own tuned pair, and
    the widget keys carry both so that switching either re-seeds them with
    that pair rather than carrying the last one's numbers across. So does the
    stop, which was tuned with them.
    """
    section("Enter", copy.sections.get("dayrange"))
    default_buy, default_sell = float(defaults.buy_k), float(defaults.sell_k)
    default_gain = float(defaults.sell_gain_k) or round(default_buy - default_sell, 2)
    levels = dict(
        ticker=ticker, buy_k=f"{default_buy:g}", sell_k=f"{default_sell:g}",
        sell_gain_k=f"{default_gain:g}",
    )
    # Before the buy distance, because it decides what it is counted in and
    # a label that named the wrong unit would be worse than no label at all.
    # The unit beside the confirmation period (the user's ask, 2026-11-14),
    # bottom-aligned as their labels wrap differently.
    unit_col, confirm_col = st.columns(2, vertical_alignment="bottom")
    level_unit = level_unit_param(defaults, copy, unit_col)
    unit_label = UNIT_FORM_LABELS[level_unit]
    start_buy, start_sell = default_buy, default_sell
    start_gain, start_unit = float(defaults.sell_gain_k), defaults.sell_unit
    same_pair = (
        seed is not None
        and (seed.ticker or "").upper() == ticker
        and seed.model_key == model_key
    )
    if same_pair and seed.level_unit == level_unit:
        start_buy, start_sell = float(seed.buy_k), float(seed.sell_k)
        # By name: a run started before a code save carries the class as it was.
        start_gain = float(getattr(seed, "sell_gain_k", 0.0))
        start_unit = getattr(seed, "sell_gain_unit", "") or seed.level_unit
    # A share of the gap between the levels, so it does not depend on the unit.
    stop_seed = float(seed.stop_gain_fraction) if same_pair else None
    col_a, col_b = st.columns(2, vertical_alignment="bottom")
    buy_k = col_a.number_input(
        f"Buy distance (× {unit_label} below H)",
        min_value=0.05, max_value=3.0, value=start_buy, step=0.05, format="%.2f",
        key=copy.key(f"buy_k_{model_key}_{ticker}"),
        help=copy.help.get("buy_k", "").format(**levels),
    )
    gated = apple_models.gate_of(model_key) is not None
    sizing = position_params(
        defaults, unit_label, copy, col_b, confirm_col, confirmation=not gated, ladder=False,
    )
    if gated:
        sizing["momentum_confirmation_bars"] = 0
        sizing["next2h_rr"] = gate_param(defaults, model_key, ticker, copy, confirm_col)
        sizing["next2h_only"] = gate_only_param(defaults, model_key, ticker, copy)

    def sell():
        return sell_params(
            model_key, ticker, copy, level_unit, float(buy_k),
            start_sell, start_gain, start_unit, default_gain, levels,
        )

    rules = rule_params(
        defaults, float(buy_k) - start_sell, unit_label, copy,
        take_on=bool(sizing["momentum_confirmation_bars"]),
        stop_scope=f"{model_key}_{ticker}", stop_seed=stop_seed, breach_scope=ticker,
        sell=sell,
    )
    sell_gain_k = float(rules["sell_gain_k"])
    gain = sell_gain_k or float(buy_k) - float(rules["sell_k"])
    # The breaker is in the levels' unit; a gain counted in another cannot be
    # set beside it. Nor can the gap between the levels when buys skip the buy
    # level: a target exit then pays whatever the fill leaves to the sell.
    same_unit = (
        rules["sell_gain_unit"] in ("", level_unit) if sell_gain_k
        else not sizing.get("next2h_only")
    )
    min_win_k, until_revised = min_win_param(
        ticker, gain if same_unit else None, unit_label, copy, float(defaults.min_win_k),
        config=defaults, rules=rules,
    )
    rules["no_buy_spy_fall_k"] = spy_fall_param(defaults, copy)
    return replace(
        defaults,
        model_key=model_key,
        ticker=ticker,
        buy_k=float(buy_k),
        level_unit=level_unit,
        min_win_k=min_win_k,
        breaker_until_revised=until_revised,
        **sizing,
        **rules,
    )


#: The sell under the predicted high, in `sell_params`' list; the other two
#: entries are the unit of the sell above the fill (`sell_gain_unit`).
SELL_BELOW_H = "below_h"
SELL_MODES = (SELL_BELOW_H, UNIT_PRED_RANGE, UNIT_ADR)


def sell_mode_label(mode: str, level_unit: str) -> str:
    """One entry of the sell list: "Sell (× Predicted Range below H)" -- in
    the levels' own unit, the one the buy is counted in -- or "Sell (× ADR
    above the fill)"."""
    if mode == SELL_BELOW_H:
        return f"Sell (× {UNIT_FORM_LABELS[level_unit]} below H)"
    return f"Sell (× {UNIT_FORM_LABELS[mode]} above the fill)"


def sell_params(
    model_key: str, ticker: str, copy: FormCopy, level_unit: str, buy_k: float,
    start_sell: float, start_gain: float, start_unit: str, default_gain: float,
    levels: dict,
) -> "tuple[dict, float, str]":
    """The sell, first of the Exits: a list of where it rests -- under the
    predicted high, or above the fill in the predicted range or in ADRs -- and
    the one distance (2026-11-14, in place of two distances and a box).

    Returns the config fields (`sell_k`, `sell_gain_k`, `sell_gain_unit`),
    what a target exit pays in its own unit, and that unit's label -- which
    the stop's `?` reads.

    Each choice's distance has a widget of its own, keyed by the choice, so
    switching opens on that choice's number: the sell under H on the pair's
    (or the running agent's) `sell_k`, the sell above the fill on its
    `sell_gain_k` in that unit, else on the gap between the two levels. The
    sell under H is kept while another is picked (the config wants a valid
    pair), from the widget's last value or the start.
    """
    # The list and its distance in one row (the user's ask, 2026-11-14), the
    # list wider: its entries are long, the distance is a short number.
    col_a, col_b = st.columns([3, 2], vertical_alignment="bottom")
    start_mode = start_unit if start_gain > 0 else SELL_BELOW_H
    mode = col_a.selectbox(
        "Sell level",
        SELL_MODES,
        index=SELL_MODES.index(start_mode),
        format_func=lambda m: sell_mode_label(m, level_unit),
        key=copy.key(f"sell_mode_{model_key}_{ticker}"),
        help=copy.help.get("sell_mode", "").format(**levels) or None,
    )
    sell_key = copy.key(f"sell_k_{model_key}_{ticker}")
    if mode == SELL_BELOW_H:
        distance = col_b.number_input(
            "Sell distance",
            min_value=0.0, max_value=3.0, value=start_sell, step=0.05, format="%.2f",
            key=sell_key,
            help=copy.help.get("sell_k", "").format(**levels) or None,
        )
        sell_k = repaired_sell(buy_k, float(distance))
        fields = {"sell_k": sell_k, "sell_gain_k": 0.0, "sell_gain_unit": ""}
        return fields, buy_k - sell_k, UNIT_FORM_LABELS[level_unit]
    opens_on = start_gain if start_gain > 0 and start_unit == mode else default_gain
    distance = float(col_b.number_input(
        "Sell distance",
        min_value=0.05, max_value=3.0, value=min(3.0, max(0.05, opens_on)),
        step=0.05, format="%.2f",
        key=copy.key(f"sell_gain_k_{mode}_{model_key}_{ticker}"),
        help=copy.help.get("sell_gain_k", "").format(**levels) or None,
    ))
    # Not read above the fill, so not repaired either: the config keeps it
    # valid itself.
    sell_k = float(st.session_state.get(sell_key, start_sell))
    fields = {"sell_k": sell_k, "sell_gain_k": distance, "sell_gain_unit": mode}
    return fields, distance, UNIT_FORM_LABELS[mode]


def position_params(
    defaults: AppleTraderConfig, unit_label: str, copy: FormCopy, col_a, col_b,
    confirmation: bool = True, ladder: bool = True,
) -> dict:
    """How much is bought and when a buy waits for momentum: the size, the
    ladder and the confirmation period. Shared by every instrument (and every
    racer), so none of it is keyed by ticker. `col_a` takes the size and
    `col_b` the period.
    Without `confirmation` the period is left out: Orchestra sets one per pair
    (`orchestra_params`), and HiLo Next has Next2h's entry there (`gate_param`). Without `ladder` there is no "Buy again lower" box
    and the ladder is written off, its step kept as the defaults had it --
    Apple Trader's form since 2026-11-14 (the user's ask); Orchestra keeps it."""
    position_pct = col_a.number_input(
        "Position size (% of cash)",
        min_value=1.0, max_value=100.0, value=defaults.position_pct, step=5.0,
        key=copy.key("dayrange_size"),
        help=copy.help.get("position_pct"),
    )
    if ladder:
        # Disabled rather than hidden at 100%: the setting is still what the run
        # would do with spare cash, there just is none -- and the config ignores it
        # there too (`can_scale_in`), so the two cannot disagree.
        scale_in = st.checkbox(
            "Buy again lower while cash allows",
            value=defaults.scale_in,
            key=copy.key("dayrange_scale_in"),
            disabled=float(position_pct) >= 100,
            help=copy.help.get("scale_in"),
        )
        buy_step_k = st.number_input(
            f"Next buy step (× {unit_label} lower per buy, 0 = half-way to the bottom)",
            min_value=0.0, max_value=1.0, value=float(defaults.buy_step_k), step=0.05,
            format="%.2f",
            key=copy.key("dayrange_buy_step_k"),
            disabled=not scale_in or float(position_pct) >= 100,
            help=copy.help.get("buy_step_k"),
        )
    else:
        scale_in, buy_step_k = False, defaults.buy_step_k
    sizing = {
        "position_pct": float(position_pct),
        "scale_in": bool(scale_in),
        "buy_step_k": float(buy_step_k),
    }
    if confirmation:
        # One look-back for both sides of the behaviour table: the buy at the
        # buy level, and the sells at and short of the sell level (the Exits
        # below).
        sizing["momentum_confirmation_bars"] = int(col_b.number_input(
            "Momentum confirmation period (bars)",
            min_value=0, max_value=60, value=int(defaults.momentum_confirmation_bars), step=1,
            key=copy.key("momentum_confirmation_bars"),
            help=copy.help.get("momentum_confirmation_bars"),
        ))
    return sizing


def repaired_sell(buy_k: float, sell_k: float, label: str = "") -> float:
    """`sell_k`, or a repair of it when it is not under `buy_k`.

    A pair the wrong way round is not a strategy -- it would sell at a price
    below the one it bought at, on every bar. The config refuses it outright,
    which here would take the whole page down mid-render, so the pair is
    repaired and the repair is stated rather than applied quietly."""
    if sell_k < buy_k:
        return sell_k
    repaired = round(max(0.0, buy_k - 0.05), 2)
    st.error(
        f"{label + ': ' if label else ''}The sell distance must be smaller than the buy "
        f"distance — using {repaired:g} until the buy distance is raised.",
        icon=":material/error:",
    )
    return repaired


def rule_params(
    defaults: AppleTraderConfig, gain: float, unit_label: str,
    copy: FormCopy, take_on: bool, stop_scope: str = "",
    stop_seed: "float | None" = None, breach_scope: str = "", stop: bool = True,
    sell=None,
) -> dict:
    """The forecast-breach rules and the managed exit: shared by every
    instrument, but for the stop -- see `exit_params` for `stop_scope`,
    `stop_seed` and `stop` -- and the breach policy (`breach_param`,
    `breach_scope`).
    `gain` -- what a target exit pays, in level units (`target_gain_k`) --
    only feeds the stop's `?`, which says what the stop fraction comes to
    against it -- unless `sell` draws the sell at the top of the Exits
    (`exit_params`), which then says what the gain is."""
    breach_update = breach_param(defaults, copy, scope=breach_scope)
    held = held_params(defaults, breach_update, copy)
    extension = extension_params(defaults, breach_update, copy)
    contain_range, breach_exit = containment_params(defaults, breach_update, copy)
    rearm = rearm_param(defaults, copy)
    exits = exit_params(
        defaults, gain, unit_label, copy, take_on=take_on,
        stop_scope=stop_scope, stop_seed=stop_seed, stop=stop, sell=sell,
    )
    skip_events = skip_param(defaults, copy)
    return {
        "breach_update": breach_update,
        **held,
        **extension,
        "contain_range": contain_range,
        "breach_exit": breach_exit,
        "breach_rearm": rearm,
        **exits,
        "skip_events": skip_events,
        "no_buy_down_negative_gamma": down_gamma_param(defaults, copy),
    }


def skip_param(defaults: AppleTraderConfig, copy: FormCopy) -> "tuple[str, ...]":
    """The sessions the run sits out (`event_days`): no forecast and no order
    on the day after earnings, a CPI or jobs release, or a shock. None, and
    nothing drawn, without `copy.days_off`."""
    if not copy.days_off:
        return ()
    section("Days off", copy.sections.get("dayrange_skip"))
    picked = st.multiselect(
        "Sit out these sessions",
        list(event_days.CATEGORIES),
        default=list(defaults.skip_events),
        format_func=lambda c: event_days.LABELS[c],
        key=copy.key("skip_events"),
        help=copy.help.get("skip_events"),
    )
    return tuple(picked)


def down_gamma_param(defaults: AppleTraderConfig, copy: FormCopy) -> bool:
    """No buy on a falling, negative-gamma day (`no_buy_down_negative_gamma`):
    under the days off, as the other "not today" rule, and like them one box
    for every rule set that reads it -- in Orchestra for every pair. With no
    days off drawn it has a heading of its own, not the section above's."""
    if not copy.days_off:
        section("Market", copy.sections.get("down_gamma"))
    return bool(st.checkbox(
        DOWN_GAMMA_LABEL,
        value=bool(defaults.no_buy_down_negative_gamma),
        key=copy.key("no_buy_down_negative_gamma"),
        help=copy.help.get("no_buy_down_negative_gamma"),
    ))


def spy_fall_param(defaults: AppleTraderConfig, copy: FormCopy) -> float:
    """The SPY circuit breaker (`no_buy_spy_fall_k`), last in the Circuit
    breaker section (the user's ask, 2026-12-03; it sat under the days off
    while it refused buys bar by bar): a box and how far SPY has to fall, in
    its usual moves. One setting for every pair of an Orchestra, so not keyed
    by ticker.

    Switched off by its box rather than by a 0, like the other breakers, so
    the number stays on screen, greyed out. Its keys are new with the breaker
    (`spy_breaker_on`, `spy_breaker_k`): a form left on the per-bar rule's
    number -- the last setup keeps it -- opens on the pair's own value, else
    the breaker's default, rather than on that."""
    k = float(defaults.no_buy_spy_fall_k)
    # The box level with the number's field rather than with its label.
    col_a, col_b = st.columns(2, vertical_alignment="bottom")
    on = col_a.checkbox(
        SPY_FALL_LABEL,
        value=k > 0,
        key=copy.key("spy_breaker_on"),
        help=copy.help.get("no_buy_spy_fall_k"),
    )
    limit = col_b.number_input(
        "…by more than (× its usual move)",
        min_value=0.5, max_value=20.0, value=k or APPLE_TRADER_NO_BUY_SPY_FALL_K,
        step=0.5, format="%g", disabled=not on,
        key=copy.key("spy_breaker_k"),
        help=copy.help.get("no_buy_spy_fall_k"),
    )
    return float(limit) if on else 0.0


def spy_drop_param(defaults: AppleTraderConfig, copy: FormCopy) -> float:
    """The rapid SPY drop exit (`sell_on_spy_drop_k`), last in the Exits
    (the user's ask, 2026-12-03): a box and how far SPY has to fall over 10
    minutes, in its usual 10-minute moves. One setting for every pair of an
    Orchestra, so not keyed by ticker. Off by its box, the number greyed out,
    as the SPY circuit breaker is."""
    k = float(defaults.sell_on_spy_drop_k)
    col_a, col_b = st.columns(2, vertical_alignment="bottom")
    on = col_a.checkbox(
        SPY_DROP_LABEL,
        value=k > 0,
        key=copy.key("spy_drop_on"),
        help=copy.help.get("sell_on_spy_drop_k"),
    )
    limit = col_b.number_input(
        f"…on a fall over (× its usual {market_fall.DROP_MINUTES}-min move)",
        min_value=2.0, max_value=50.0, value=k or APPLE_TRADER_SELL_ON_SPY_DROP_K,
        step=1.0, format="%g", disabled=not on,
        key=copy.key("spy_drop_k"),
        help=copy.help.get("sell_on_spy_drop_k"),
    )
    return float(limit) if on else 0.0


def min_win_param(
    ticker: str, gain: "float | None", unit_label: str, copy: FormCopy,
    default: "float | None" = None,
    config: "AppleTraderConfig | None" = None, rules: "dict | None" = None,
) -> "tuple[float, bool]":
    """The session circuit breaker, and the one thing worth checking it against
    -- with what it holds the entries for (`breaker_until_param`, from
    `config` and `rules`), whose box sits beside its own since 2026-11-14
    (the user's ask). Returns `min_win_k` and `breaker_until_revised`.

    The most a target exit can net is `gain` level units a share
    (`target_gain_k`: `buy_k - sell_k`, or the sell above the fill), so a
    threshold at or above that stands the session down after *every* completed
    trade however well it went. That is a legitimate setting -- one trade a day
    unless it runs past the target -- but it is not what "stop after a bad
    trade" sounds like, so the two are compared here rather than left for a
    Results row to explain. Stated, not repaired: unlike an inverted buy/sell
    pair this configuration works, it just means something else.

    Keyed by ticker, like the levels and for the same reason: the default is per
    instrument because it only means something against that symbol's own pair,
    so switching symbol must re-seed it rather than carry the last one across.
    `default` is the pair's own (its base configuration's), else the symbol's.

    Switched off by its box, not by a 0: the threshold stays on screen, greyed
    out, so ticking the box again comes back to a number rather than to 0
    (`breaker_opens_on` reads an old 0 as the box off).
    """
    section("Circuit breaker", copy.sections.get("dayrange_breaker"))
    weak_col, until_col = st.columns(2)
    default = min_win_for(ticker) if default is None else float(default)
    min_win_k = min_win_inputs(
        copy, unit_label, default, min_win_for(ticker), scope=f"_{ticker}", ticker=ticker,
        box_column=weak_col,
    )
    # None: the gain is counted in another unit (a sell in ADRs above the
    # fill beside levels in the predicted range), so there is no comparing.
    if gain is not None and min_win_k and min_win_k >= gain:
        st.warning(
            f"At or above the {gain:.2f} a target exit pays, every trade stands "
            f"the session down — one trade a day. Set it below {gain:.2f} to stop "
            "only after weak trades.",
            icon=":material/warning:",
        )
    until = breaker_until_param(config or AppleTraderConfig(), copy, rules or {}, until_col)
    return min_win_k, until


def min_win_inputs(
    copy: FormCopy, unit_label: str, default: float, fallback: float,
    scope: str = "", ticker: str = "", box_column=None,
) -> float:
    """The weak-trade breaker's box and threshold, as the `min_win_k` they
    set: 0 while the box is unticked. `scope` ends both widget keys -- a
    single run's are per ticker, Orchestra's one setting has none. `fallback`
    is what the threshold opens on in place of a 0 (`breaker_opens_on`).
    `ticker` fills the threshold's `?`. `box_column` takes the box (the
    threshold stays full width, under it), beside `breaker_until_param`'s."""
    number_key = copy.key(f"min_win_k{scope}")
    on = (box_column or st).checkbox(
        "Stand down after a weak trade",
        value=breaker_opens_on(number_key, default, fallback),
        key=copy.key(f"min_win_on{scope}"),
        help=copy.help.get("min_win_on"),
    )
    min_win_k = st.number_input(
        f"Stand down after a trade under (× {unit_label} a share)",
        min_value=0.01, max_value=3.0, value=default or fallback,
        step=0.05, format="%.2f",
        key=number_key, disabled=not on,
        help=copy.help.get("min_win_k", "").format(
            ticker=ticker, min_win_k=f"{default:g}", unit=unit_label
        ),
    )
    return float(min_win_k) if on else 0.0


def breaker_until_param(
    defaults: AppleTraderConfig, copy: FormCopy, rules: dict, column=None,
) -> bool:
    """What a circuit breaker -- a weak trade, or a take at or under the buy
    level -- holds the entries for: the rest of the session, or only until
    the session trades through a predicted boundary and the forecast is
    revised (`breaker_until_revised`). One rule for every instrument, and for
    every racer, so not keyed by ticker. `rules` is the breach rules the form
    holds: with the forecast held all day nothing revises it, which the
    caption says. `column` takes the box and the caption -- beside the
    weak-trade box since 2026-11-14."""
    place = column or st
    until = place.checkbox(
        "Only until the forecast is revised (the session trades outside it)",
        value=bool(defaults.breaker_until_revised),
        key=copy.key("breaker_until_revised"),
        help=copy.help.get("breaker_until_revised"),
    )
    if until and rules.get("breach_update") == BREACH_OFF and not rules.get("contain_range"):
        place.caption(
            "With the 9:35 forecast held all day and nothing containing it, it is never "
            "revised: a breaker still holds for the rest of the session."
        )
    return bool(until)


def breaker_opens_on(number_key: str, default: float, fallback: float) -> bool:
    """Whether a circuit breaker's box opens ticked, read before its threshold.

    A 0 in the threshold -- kept from before the box existed, or a base saved
    with the breaker off -- meant "off": the box opens unticked and the field
    is moved to `fallback` (the symbol's own default), since 0 is no longer a
    threshold it takes.
    """
    kept = st.session_state.get(number_key)
    if kept is not None and not kept:
        st.session_state[number_key] = fallback
    return bool(default if kept is None else kept)


# What the two number inputs call the unit in their own labels. Shorter than
# `LEVEL_UNIT_LABELS`, which has room to explain itself in a dropdown and none
# to sit inside "Buy distance (× ... below H)".
UNIT_FORM_LABELS = {
    UNIT_ADR: "ADR",
    UNIT_PRED_RANGE: "Predicted Range",
}


def level_unit_param(defaults: AppleTraderConfig, copy: FormCopy, column=None) -> str:
    """What one k is worth: the ADR, or the model's own predicted range.

    Not keyed by ticker, unlike the levels and the reference: it is a statement
    about how the strategy is parameterised rather than about a symbol, and it
    is available for every instrument -- both numbers come from the day-range
    forecast every run already loads.

    The warning fires on the combination rather than on either setting, because
    neither is wrong on its own: a moving reference is the point of the breach
    policies, and a forecast-derived unit is the point of this one. Together
    they mean the gap between the two levels grows over a breaching session,
    which is a real change to what a position is playing for and is not
    something the swept pairs were chosen under.
    """
    # In a `column` (half a sidebar, beside the confirmation period since
    # 2026-11-14) the short names: the long ones do not fit, and its `?` says
    # what each is.
    labels = LEVEL_UNIT_LABELS if column is None else UNIT_FORM_LABELS
    choice = str(
        (column or st).selectbox(
            "Distances counted in",
            LEVEL_UNITS,
            index=(
                LEVEL_UNITS.index(defaults.level_unit)
                if defaults.level_unit in LEVEL_UNITS
                else 0
            ),
            format_func=lambda key: labels[key],
            key=copy.key("level_unit"),
            help=copy.help.get("level_unit"),
        )
    )
    return choice


def breach_param(defaults: AppleTraderConfig, copy: FormCopy, scope: str = "") -> str:
    """What happens when the session trades outside the forecast.

    Its default can be per instrument (`apple_trader.breach_for`; from
    2026-10-25 to 10-26 "shift" on the thinly traded names, Brownian on the
    rest, and "shift" on all since), so a single run's form passes the ticker
    as `scope` and switching symbol re-seeds it. Only where the key has
    no base digest on it, though: a base is one pair's, so its digest already
    makes the key the pair's own -- and keeps what the remembered setup holds
    under it. Orchestra's pairs share one policy and pass no scope.
    """
    section("Forecast breach", copy.sections.get("dayrange_breach"))
    # The rules offered, plus the one this form was seeded with if it is an
    # earlier rule no longer offered, so reopening on it does not change it.
    options = list(BREACH_OFFERED)
    if defaults.breach_update not in options:
        options.append(defaults.breach_update)
    choice = st.selectbox(
        "If the session trades outside the forecast",
        options,
        index=options.index(defaults.breach_update),
        format_func=lambda key: BREACH_LABELS[key],
        key=copy.key("breach_update" if copy.suffix or not scope else f"breach_update_{scope}"),
        help=copy.help.get("breach_update"),
    )
    return str(choice)


def held_params(
    defaults: AppleTraderConfig, breach_update: str, copy: FormCopy
) -> dict:
    """When the conditional Brownian extension calls a breach held: how many
    bars in a row, each how far past the level it broke. Only under that
    policy, the one that reads them -- otherwise nothing, and the config keeps
    the numbers it had. Not keyed by ticker, like the containment rules below:
    a rule about the tape, not a swept number."""
    if breach_update != BREACH_CONDITIONAL:
        return {}
    col_a, col_b = st.columns(2)
    bars = col_a.number_input(
        "Breach holds for (bars)",
        min_value=1, max_value=30, value=int(defaults.breach_hold_bars), step=1,
        key=copy.key("breach_hold_bars"),
        help=copy.help.get("breach_hold_bars"),
    )
    margin = col_b.number_input(
        "…each past it by (× ADR)",
        min_value=0.0, max_value=1.0, value=float(defaults.breach_hold_k), step=0.01,
        format="%.2f",
        key=copy.key("breach_hold_k"),
        help=copy.help.get("breach_hold_k"),
    )
    return {"breach_hold_bars": int(bars), "breach_hold_k": float(margin)}


def extension_params(
    defaults: AppleTraderConfig, breach_update: str, copy: FormCopy
) -> dict:
    """How far the Brownian extension goes past the extreme and whether it
    shrinks with the time left (2026-12-03). Only under the policies that
    extend -- otherwise nothing, and the config keeps the values it had. Not
    keyed by ticker, like the hold rule above: a rule about the tape."""
    if breach_update not in BREACH_EXTENDS:
        return {}
    col_a, col_b = st.columns(2)
    reach_k = col_a.number_input(
        "Extension (× Brownian reach)",
        min_value=0.0, max_value=3.0, value=float(defaults.breach_reach_k), step=0.05,
        format="%.2f",
        key=copy.key("breach_reach_k"),
        help=copy.help.get("breach_reach_k"),
    )
    decay = col_b.checkbox(
        "Shrink it as the session runs down",
        value=bool(defaults.breach_decay),
        disabled=not reach_k,
        key=copy.key("breach_decay"),
        help=copy.help.get("breach_decay"),
    )
    return {"breach_reach_k": float(reach_k), "breach_decay": bool(decay)}


def rearm_param(defaults: AppleTraderConfig, copy: FormCopy) -> bool:
    """Whether a buy level a forecast update moved onto the price waits for a
    bar above it before it buys (2026-12-03). Drawn under every policy, since
    containment moves the range under "hold" too; it reads nothing where the
    range never moves."""
    return bool(
        st.checkbox(
            "A buy level the update moved onto the price waits for a dip",
            value=bool(defaults.breach_rearm),
            key=copy.key("breach_rearm"),
            help=copy.help.get("breach_rearm"),
        )
    )


def containment_params(
    defaults: AppleTraderConfig, breach_update: str, copy: FormCopy
) -> "tuple[bool, bool]":
    """The two rules about data the session has already printed.

    Rendered under the breach policy because both are about the same thing from
    the other side: that one says how far the forecast may *lead* the tape, and
    these say that it may not argue with it, and that a bet the tape has settled
    is banked rather than re-forecast.

    Neither is keyed by ticker: they are rules rather than swept numbers.
    """
    col_a, col_b = st.columns(2)
    contain_range = bool(
        col_a.checkbox(
            "Forecast must contain the session so far",
            value=defaults.contain_range,
            key=copy.key("contain_range"),
            help=copy.help.get("contain_range"),
        )
    )
    breach_exit = bool(
        col_b.checkbox(
            "A breach of the predicted high sells",
            value=defaults.breach_exit,
            key=copy.key("breach_exit"),
            help=copy.help.get("breach_exit"),
        )
    )
    # How containment and the breach policy overlap is said in the
    # `contain_range` help of each app rather than under the boxes.
    return contain_range, breach_exit


def exit_params(
    defaults: AppleTraderConfig,
    gain: float,
    unit_label: str,
    copy: FormCopy,
    take_on: bool = True,
    stop_scope: str = "",
    stop_seed: "float | None" = None,
    stop: bool = True,
    sell=None,
) -> dict:
    """The managed exit as four exits under the one "Exits" heading, each
    switched off by a 0 in its first box -- as the config fields they set.

    `sell` (Apple Trader's single-pair form, since 2026-11-14) draws the sell
    level above them (`sell_params`) and returns its fields, the gain and the
    gain's unit label, which replace `gain` and `unit_label`.

    Each box carries its exit's name ("Stop loss: below the fill …") rather
    than sitting under a small heading of its own: two levels, not three (the
    user's ask, 2026-11-14).

    - **Stop loss** -- a share of the predicted gain under the fill.
    - **Momentum fade** -- the take: its share of the position, sold once the
      behaviour table's take row reads (over the momentum confirmation period
      set beside the levels, with no knob of its own here), and the wait
      after the last fill. `take_on` is whether that period is on.
    - **Sell at forming zone** -- a stall zone forming after the last fill,
      its length and band. It sells the momentum fade's share after its
      wait (the user's choice, 2026-10-27), so a share of 0 turns it off too.
    - **Time limit** -- `time_limit_param`.

    Both takes are on at once, whichever fires first (`take_trigger`
    "either", written whatever the defaults carried). The share of 0 and the
    zone length of 0 are the two off switches; a knob whose exit is off is
    greyed out rather than hidden, so switching it back on finds it where it
    was. The runner threshold (`hold_min_gain_k`) has no knob since then and
    keeps the defaults' value, and a take under the buy level no longer ends
    the day's buying -- the circuit breaker is there for that.

    Not keyed by ticker, unlike the levels: none of these was swept per
    instrument, so there is no per-symbol default for a switch to re-seed.

    The stop is the exception since 2026-10-04, when it was tuned per model and
    instrument with the levels: `defaults.stop_gain_fraction` is then the
    pair's own, `stop_scope` (model and ticker) goes into its widget key so a
    switch re-seeds it, and `stop_seed` is a running agent's stop for the same
    pair, which it opens on instead -- as the levels do. Without `stop` it is
    left out: Orchestra sets one per pair, beside its levels (since
    2026-10-26; its pairs shared one before).

    The stop is the one that takes the levels' gain as an argument, because it
    is written as a share of what they are playing for rather than as a
    distance of its own. The number on screen therefore means a different stop on every
    instrument, and what it comes to in level units is said in its `?` rather than
    left to be worked out -- the whole point of the reparameterisation is that
    the *fraction* travels between symbols and the distance does not.
    """
    section("Exits", copy.sections.get("dayrange_exits"))
    sold = {}
    if sell is not None:
        sold, gain, unit_label = sell()
    stopped = {}
    if stop:
        col_a, _ = st.columns(2)
        stop_key = copy.key(
            f"stop_gain_fraction_{stop_scope}" if stop_scope else "stop_gain_fraction"
        )
        start_stop = defaults.stop_gain_fraction if stop_seed is None else stop_seed
        shown = float(st.session_state.get(stop_key, start_stop))
        stopped["stop_gain_fraction"] = float(col_a.number_input(
            "Stop loss: below the fill (× the predicted gain)",
            min_value=0.0, max_value=3.0, value=start_stop, step=0.05,
            format="%.2f",
            key=stop_key,
            help="\n\n".join(p for p in (
                copy.help.get("stop_gain_fraction", "").format(
                    stop_gain_fraction=f"{defaults.stop_gain_fraction:g}"
                ),
                stop_note(shown, float(gain), unit_label),
            ) if p),
        ))
        stop_warning(col_a, stopped["stop_gain_fraction"])

    # The zone's length decides whether the wait above it means anything, so
    # it is read before it renders, as the stop's `?` reads the stop. Under
    # "momentum" the length was never read, so it opens at 0, the zone off.
    zone_key = copy.key("zone_length")
    zone_seed = int(defaults.zone_min_bars) if defaults.take_trigger != TAKE_MOMENTUM else 0
    zone_shown = int(st.session_state.get(zone_key, zone_seed))

    # Bottom-aligned: with the exit's name in every label, the two labels of a
    # row wrap to different heights in a narrow sidebar.
    col_a, col_b = st.columns(2, vertical_alignment="bottom")
    take_pct = col_a.number_input(
        "Momentum fade: take (% of shares)",
        min_value=0.0, max_value=100.0, value=defaults.take_fraction * 100, step=5.0,
        key=copy.key("take_pct"),
        help=copy.help.get("take_fraction", "").format(
            hold_min_gain_k=f"{defaults.hold_min_gain_k:g}", unit=unit_label
        ) or None,
    )
    selling = float(take_pct) > 0
    zone_on = selling and zone_shown > 0
    take_after_minutes = col_b.number_input(
        "Momentum fade: take only after (min)",
        min_value=0, max_value=390, value=int(defaults.take_after_minutes), step=1,
        key=copy.key("take_after_minutes"),
        help=copy.help.get("take_after_minutes"),
        disabled=not (selling and (take_on or zone_on)),
    )

    col_a, col_b = st.columns(2, vertical_alignment="bottom")
    zone_min_bars = col_a.number_input(
        "Sell at forming zone: length (bars)",
        min_value=0, max_value=120, value=zone_seed, step=1,
        key=zone_key,
        help=copy.help.get("zone_min_bars"),
        disabled=not selling,
    )
    zone_width = col_b.number_input(
        "Sell at forming zone: band (× minute move)",
        min_value=0.5, max_value=10.0, value=float(defaults.zone_width), step=0.5,
        format="%.1f",
        key=copy.key("zone_width"),
        help=copy.help.get("zone_width"),
        disabled=not zone_on,
    )
    if zone_min_bars == 1:
        # Under the row, not in its column: the row is bottom-aligned.
        st.warning(
            "A zone is at least 2 bars long — 1 reads as 0, the zone off.",
            icon=":material/warning:",
        )
    col_a, _ = st.columns(2)
    time_limit = time_limit_param(defaults, copy, col_a)
    spy_drop = spy_drop_param(defaults, copy)
    return {
        **sold,
        **stopped,
        "time_limit_minutes": time_limit,
        "sell_on_spy_drop_k": spy_drop,
        "take_trigger": TAKE_EITHER,
        "zone_min_bars": int(zone_min_bars) if zone_min_bars >= 2 else 0,
        "zone_width": float(zone_width),
        "take_fraction": float(take_pct) / 100.0,
        "take_after_minutes": int(take_after_minutes),
        "take_under_buy_stands_down": False,
    }


def time_limit_param(defaults: AppleTraderConfig, copy: FormCopy, column) -> int:
    """The time limit (`time_limit_minutes`): minutes after the first buy from
    which a position that has not reached its sell level -- or GoodMoments'
    take -- is sold on the first bar above its fill. 0 is off. One box for
    every rule set that reads it, and in Orchestra for every pair. Named
    "Time limit: …" wherever it sits, as the day-range exits name theirs."""
    return int(column.number_input(
        "Time limit: sell in profit after (min, 0 = off)",
        min_value=0, max_value=390, value=int(defaults.time_limit_minutes), step=5,
        key=copy.key("time_limit_minutes"),
        help=copy.help.get("time_limit_minutes"),
    ))


def stop_note(stop_gain_fraction: float, gain: float, unit_label: str) -> str:
    """What the stop fraction comes to against these levels, in their unit --
    `gain` being what a target exit pays (`target_gain_k`).

    A fraction of the predicted gain is the right thing to *set* and the wrong
    thing to compare against the other exit knobs, which are all level-unit distances
    -- so the conversion is in the stop's `?` rather than in the reader's head.
    The help is built before the widget renders, so it reads the value the
    widget is holding: the one on screen.

    The dollar signs are escaped for the same reason `tuning.METRICS` has none:
    this is Streamlit markdown, where a bare "$" opens a LaTeX formula and the
    text between two of them silently disappears.
    """
    if not stop_gain_fraction:
        return (
            "**At the current setting:** no stop — a position leaves at the sell level, "
            "on a momentum take, or at the closing flatten."
        )
    return (
        f"**At the current levels:** {stop_gain_fraction:g} × the {gain:.2f} × "
        f"{unit_label} a target exit pays = **{stop_gain_fraction * gain:.3f} × {unit_label}** "
        "under the fill, "
        f"risking \\${stop_gain_fraction:.2f} for every \\$1.00 a target exit pays."
    )


def stop_warning(column, stop_gain_fraction: float) -> None:
    """Flag a stop wider than the predicted gain: legal, rarely what is meant.

    Written into `column` rather than into the page, or it would render under
    *both* columns of the exit grid instead of under the box it is about.
    """
    if stop_gain_fraction > 1:
        column.warning(
            "The stop is wider than the predicted gain — it risks more than a target "
            "exit can pay.",
            icon=":material/warning:",
        )


def section(title: str, help: "str | None") -> None:
    """A small heading for a group of knobs, with the group's explanation on its `?`."""
    st.markdown(f"**{title}**", help=help or None)


# --- Orchestra: Apple Trader's rules over several pairs (agent_stonks.orchestra) --


def orchestra_params(
    symbols: "list[str] | None",
    copy: FormCopy,
    seed: "OrchestraConfig | None" = None,
    briefing_choices: "list[tuple[str, str]] | None" = None,
) -> "OrchestraConfig | None":
    """Orchestra's setup: race or split, which (ticker, model) pairs, each
    pair's own numbers -- under a split, its share of the budget too -- and the
    rules they all share. None while no pair is picked.

    The day-range pairs are one table (buy, sell, stop, momentum confirmation -- on
    a HiLo Next pair Next2h's entry, in a column of its own) and
    the rules under it -- the circuit breaker too, one for every pair -- are
    theirs; the GoodMoments pairs are another (`signal_pair_params`), and keep
    the rest of their own configuration. The size and the days off are every
    pair's; with no day-range pair they are all that is drawn below the tables.

    Its own agent with its own settings: `copy` carries Orchestra's widget-key
    prefix, so nothing here is shared with Apple Trader's form. Every per-pair
    widget is keyed by model and ticker, since two pairs can share a ticker.

    `seed` is a running Orchestra's configuration, for the same reason as
    `params`' -- a running racer adopts what its two widgets hold, so they
    reopen on its numbers rather than the pair's shipped ones. Its stop and
    momentum confirmation reopen on the running racer's too, though only
    ▶ Start takes a change to them.

    `briefing_choices` are the (provider, model) pairs whose briefings SimLab
    has cached, for a replay to read; None live, where the app's own briefing
    is the one read.
    """
    from .orchestra import (
        MODE_LABELS, MODE_SPLIT,
        build_orchestra_config, default_pairs, all_pairs, is_barrier, is_gated, is_room, is_signal,
        pairs_widget,
        rank_pairs, racer_key, racer_label, ranking_error, tuning_profits,
    )

    available = {str(s).strip().upper() for s in (symbols or [])}

    def label(key: str) -> str:
        ticker = key.partition(":")[0]
        text = racer_label(key)
        return text if not available or ticker in available else f"{text} ({copy.unavailable_suffix})"

    mode = st.radio(
        "Mode",
        list(MODE_LABELS),
        format_func=MODE_LABELS.get,
        key=copy.key("mode"),
        help=copy.help.get("mode"),
    )
    split = mode == MODE_SPLIT
    # The chips carry the plain label: Streamlit keeps a chip's text from when
    # it was picked, so a "(not streamed)" there would outlive the fix. The
    # rows below say it instead. A default set from ML Lab's Insights
    # changes the key (`pairs_widget`) and so re-seeds the picker -- on the
    # running Orchestra's pairs while one runs, which then keeps its racers.
    offered = all_pairs()
    pairs = st.multiselect(
        "Pairs",
        offered,
        default=(
            [k for k in (racer_key(r) for r in seed.racers) if k in offered]
            if seed is not None else default_pairs()
        ),
        format_func=racer_label,
        key=copy.key(pairs_widget()),
        help=copy.help.get("pairs"),
    )
    if not pairs:
        st.info("Pick at least one (ticker, model) pair.", icon=":material/info:")
        return None
    # A race offers buys the most profitable pair first; a split has nobody
    # to offer them to before anybody else.
    profits = None if split else tuning_profits()
    if not split and ranking_error():
        st.warning(ranking_error())
    if profits is not None and len(pairs) > 1:
        # Escaped: two dollar amounts on one line are otherwise read as LaTeX.
        st.caption(profit_order_caption(pairs, profits, rank_pairs, racer_label).replace("$", "\\$"))
    # The 09:34 pick narrows a race; a split trades every pair it is given.
    selection = None if split else selection_params(copy, briefing_choices)

    defaults = AppleTraderConfig()
    # The day-range pairs rest levels under a forecast; the GoodMoments pairs
    # read an edge every bar, the Next2h pairs their room up and down --
    # each kind gets its own table, with its own columns.
    ranged = [key for key in pairs if not is_signal(key)]
    signals = [key for key in pairs if is_signal(key) and not is_room(key) and not is_barrier(key)]
    barriers = [key for key in pairs if is_barrier(key)]
    rooms = [key for key in pairs if is_room(key)]
    # An even split, rounded down to a tenth so it never adds up past 100.
    even = math.floor(1000.0 / len(pairs)) / 10.0
    levels: dict = {}
    budget_pct: dict = {}
    level_unit = defaults.level_unit
    unit_label = UNIT_FORM_LABELS[level_unit]
    if ranged:
        section("Levels", copy.sections.get("pairs"))
        level_unit = level_unit_param(defaults, copy)
        unit_label = UNIT_FORM_LABELS[level_unit]
    running = {racer_key(r): r for r in (seed.racers if seed is not None else [])}
    seeded = {key: r for key, r in running.items() if r.level_unit == level_unit}
    gated = [key for key in ranged if is_gated(key)]
    # The confirmation column goes when every pair has Next2h's entry instead.
    confirming = len(gated) < len(ranged)
    widths = [1.9, 1, 1, 1] + [1] * (int(confirming) + 2 * int(bool(gated)) + int(split))
    if ranged:
        head = st.columns(widths)
        head[0].caption("Pair")
        head[1].caption("Buy", help=f"× {unit_label} below the pair's predicted high H.")
        head[2].caption("Sell", help=f"× {unit_label} below the pair's predicted high H.")
        head[3].caption("Stop", help=copy.help.get("pair_stop_gain_fraction"))
        if confirming:
            head[4].caption("Confirm", help=copy.help.get("pair_confirmation_bars"))
        if gated:
            head[4 + confirming].caption("Next2h", help=copy.help.get("pair_gate_next2h_rr"))
            head[5 + confirming].caption("Skip level", help=copy.help.get("pair_gate_next2h_only"))
        if split:
            head[-1].caption("Budget %", help=copy.help.get("pair_budget_pct"))
    for key in ranged:
        ticker, _, model_key = key.partition(":")
        # The pair's base configuration's numbers (`dayrange_levels` reads it
        # first), and its digest on the row's keys so a new base re-seeds them
        # -- MedianMove's HighLow model's, which it opens on (`pair_suffix`).
        default_buy, default_sell = dayrange_levels(ticker, model_key)
        suffix = pair_suffix(model_key, ticker)
        start_buy, start_sell = default_buy, default_sell
        if key in seeded:
            start_buy, start_sell = float(seeded[key].buy_k), float(seeded[key].sell_k)
        # The pair's own stop and period -- ML Lab's tuning picks both per
        # pair -- or a running racer's, which the row reopens on like its
        # distances. The stop is a share of the gap between the levels, so
        # whatever the unit.
        start_stop = stop_for(ticker, model_key)
        start_confirm = confirmation_for(ticker, model_key)
        start_entry = gate_entry_for(ticker, model_key) if key in gated else None
        start_only = key in gated and gate_only_for(ticker, model_key)
        if key in running:
            start_stop = float(running[key].stop_gain_fraction)
            start_confirm = int(running[key].momentum_confirmation_bars)
            if key in gated:
                start_entry = float(running[key].next2h_rr)
                # By name: a run started before a code save is the class as it was.
                start_only = bool(getattr(running[key], "next2h_only", False))
        row = st.columns(widths, vertical_alignment="center")
        row[0].markdown(label(key))
        buy_k = row[1].number_input(
            f"{key} buy", min_value=0.05, max_value=3.0, value=start_buy, step=0.05,
            format="%.2f", key=copy.key(f"buy_k_{model_key}_{ticker}{suffix}"),
            label_visibility="collapsed",
        )
        sell_k = row[2].number_input(
            f"{key} sell", min_value=0.0, max_value=3.0, value=start_sell, step=0.05,
            format="%.2f", key=copy.key(f"sell_k_{model_key}_{ticker}{suffix}"),
            label_visibility="collapsed",
        )
        stop = row[3].number_input(
            f"{key} stop", min_value=0.0, max_value=3.0, value=start_stop, step=0.05,
            format="%.2f", key=copy.key(f"stop_gain_fraction_{model_key}_{ticker}{suffix}"),
            label_visibility="collapsed",
        )
        # Whichever decides the pair's buys at its level: the momentum
        # confirmation, or on HiLo Next Next2h's entry.
        if key in gated:
            decides = {"next2h_rr": float(row[4 + confirming].number_input(
                f"{key} Next2h entry", min_value=0.5, max_value=3.0, value=start_entry, step=0.01,
                format="%.3f",
                key=copy.key(
                    f"next2h_rr_{model_key}_{ticker}{suffix}{gate_suffix(model_key, ticker)}"
                ),
                label_visibility="collapsed",
            )), "next2h_only": bool(row[5 + confirming].checkbox(
                f"{key} skip the buy level", value=start_only,
                key=copy.key(f"next2h_only_{model_key}_{ticker}{suffix}"),
                label_visibility="collapsed",
            ))}
        else:
            decides = {"momentum_confirmation_bars": int(row[4].number_input(
                f"{key} confirmation", min_value=0, max_value=60, value=start_confirm, step=1,
                key=copy.key(f"momentum_confirmation_bars_{model_key}_{ticker}{suffix}"),
                label_visibility="collapsed",
            ))}
        if split:
            budget_pct[key] = float(row[-1].number_input(
                f"{key} budget %", min_value=0.5, max_value=100.0, value=even, step=5.0,
                format="%.1f", key=copy.key(f"budget_pct_{model_key}_{ticker}"),
                label_visibility="collapsed",
            ))
        sell_k = repaired_sell(float(buy_k), float(sell_k), racer_label(key))
        levels[key] = {
            "buy_k": float(buy_k), "sell_k": sell_k, "stop_gain_fraction": float(stop),
            **decides,
        }
    wide = [racer_label(key) for key in ranged if levels[key]["stop_gain_fraction"] > 1]
    if wide:
        st.warning(
            f"{', '.join(wide)}: the stop is wider than the predicted gain — it risks more "
            "than a target exit can pay.",
            icon=":material/warning:",
        )
    if signals:
        levels.update(signal_pair_params(signals, copy, label, split, even, budget_pct))
    if rooms:
        levels.update(room_pair_params(rooms, copy, label, split, even, budget_pct))
    for key in barriers:
        ticker, _, model_key = key.partition(":")
        section(label(key), apple_models.get(model_key).summary)
        pair_copy = replace(copy, suffix=pair_suffix(model_key, ticker))
        levels[key] = barrier_inputs(default_config(ticker, model_key), pair_copy)
        if split:
            budget_pct[key] = st.number_input(
                f"{label(key)} budget %", min_value=0.5, max_value=100.0, value=even, step=5.0,
                format="%.1f", key=copy.key(f"budget_pct_{model_key}_{ticker}"),
                help=copy.help.get("pair_budget_pct"),
            )
    if split:
        total = sum(budget_pct.values())
        if total <= 100.0 + 1e-6:
            st.caption(
                f"The pairs share {total:g}% of the budget"
                + (f"; {100.0 - total:g}% stays in cash." if total < 100.0 - 1e-6 else ".")
            )

    col_a, col_b = st.columns(2)
    min_win_k = defaults.min_win_k
    if ranged:
        sizing = position_params(defaults, unit_label, copy, col_a, col_b, confirmation=False)
        first = levels[ranged[0]]
        rules = rule_params(
            defaults, first["buy_k"] - first["sell_k"], unit_label, copy,
            take_on=any(levels[key].get("momentum_confirmation_bars") for key in ranged),
            stop=False,
        )
        section("Circuit breaker", copy.sections.get("dayrange_breaker"))
        # The two boxes side by side, as on Apple Trader's form.
        weak_col, until_col = st.columns(2)
        # One threshold for every pair (the user's call, 2026-10-26; it was
        # set per pair, beside the levels), opening on the shipped one rather
        # than on any one pair's base.
        min_win_k = min_win_inputs(
            copy, unit_label, APPLE_TRADER_MIN_WIN_K, APPLE_TRADER_MIN_WIN_K,
            box_column=weak_col,
        )
        weak = [
            racer_label(key) for key in ranged
            if min_win_k and min_win_k >= levels[key]["buy_k"] - levels[key]["sell_k"]
            # Without a buy level the gap between the two is not what a trade pays.
            and not levels[key].get("next2h_only")
        ]
        if weak:
            st.warning(
                f"{', '.join(weak)}: the levels are no further apart than this, so every "
                f"trade stands {'that pair' if len(weak) == 1 else 'those pairs'} down — "
                "one trade a day.",
                icon=":material/warning:",
            )
        until_revised = breaker_until_param(defaults, copy, rules, until_col)
        rules["no_buy_spy_fall_k"] = spy_fall_param(defaults, copy)
    else:
        # GoodMoments and Next2h pairs alone: what every pair shares is
        # the size, the time limit, the rapid SPY drop exit, the days off, the
        # negative-gamma rule and the SPY circuit breaker
        # (`orchestra.SHARED_BY_ALL`); the rest is each pair's own. The time
        # limit only while a GoodMoments pair is picked: Next2h has its
        # own clock and reads none.
        sizing = {
            "position_pct": float(col_a.number_input(
                "Position size (% of cash)",
                min_value=1.0, max_value=100.0, value=defaults.position_pct, step=5.0,
                key=copy.key("dayrange_size"),
                help=copy.help.get("position_pct"),
            )),
            "time_limit_minutes": (
                time_limit_param(defaults, copy, col_b) if signals
                else defaults.time_limit_minutes
            ),
            "sell_on_spy_drop_k": spy_drop_param(defaults, copy),
        }
        rules = {
            "skip_events": skip_param(defaults, copy),
            "no_buy_down_negative_gamma": down_gamma_param(defaults, copy),
        }
        section("Circuit breaker", copy.sections.get("spy_breaker"))
        rules["no_buy_spy_fall_k"] = spy_fall_param(defaults, copy)
        until_revised = defaults.breaker_until_revised
    base = replace(
        defaults, level_unit=level_unit, min_win_k=min_win_k,
        breaker_until_revised=until_revised, **sizing, **rules,
    )
    try:
        return build_orchestra_config(
            list(pairs), base, levels, selection=selection,
            mode=mode, budget_pct=budget_pct if split else None, profits=profits,
        )
    except ValueError as exc:
        st.error(str(exc), icon=":material/error:")
        return None


def profit_order_caption(pairs: "list[str]", profits: "dict[str, float]", rank, label) -> str:
    """The order a race offers its buys in, for under the pair picker: each
    pair's tuning profit a session, the most profitable first (`rank`), and
    the pairs without one after them."""
    ranked = rank(list(pairs), profits)
    known = [key for key in ranked if key in profits]
    unknown = [label(key) for key in ranked if key not in profits]
    if not known:
        return (
            "No pair has a tuning profit a session in ML Lab yet, so buys on the same bar "
            "go in the order the pairs were picked."
        )
    text = (
        "Buys on the same bar go to the most profitable pair first — its average profit "
        "a session in ML Lab's tuning: "
        + " · ".join(f"{label(key)} ${profits[key]:,.2f}" for key in known)
    )
    if unknown:
        text += ". Then, never tuned: " + ", ".join(unknown)
    return text + "."


def signal_pair_params(
    keys: "list[str]", copy: FormCopy, label, split: bool, even: float, budget_pct: dict,
) -> "dict[str, dict]":
    """Orchestra's GoodMoments pairs, one row each: the numbers Orchestra sets
    on them (`orchestra.pair_fields`) -- the edge a buy needs, the take and the
    stop in ADRs, the momentum confirmation period, and on a hybrid its levels
    model's buy distance -- each
    opening on the pair's own configuration (`default_config`: its base, else
    the shipped defaults). Everything else a GoodMoments pair trades on is that
    configuration's. Under a split, the pair's share of the budget, written
    into `budget_pct`. `label` names a pair's row.

    Returns `{racer key: {field: value}}` for `build_orchestra_config`. Keyed
    by model and ticker, with the pair's base digest, so a new base re-seeds
    its row as it does the levels'."""
    hybrids = [key for key in keys if apple_models.levels_of(key.partition(":")[2])]
    section("Signal", copy.sections.get("signal_pairs"))
    widths = [1.9, 1, 1, 1, 1] + ([1] if hybrids else []) + ([1] if split else [])
    head = st.columns(widths)
    head[0].caption("Pair")
    head[1].caption("Entry", help=copy.help.get("pair_gm_enter"))
    head[2].caption("Take", help=copy.help.get("pair_gm_take_k"))
    head[3].caption("Stop", help=copy.help.get("pair_gm_stop_k"))
    head[4].caption("Confirm", help=copy.help.get("pair_gm_confirm_bars"))
    if hybrids:
        # Named after the model that votes, unless the hybrids picked have two.
        parents = {apple_models.levels_of(key.partition(":")[2]) for key in hybrids}
        head[5].caption(
            f"{apple_models.get(parents.pop()).label.replace(' model', '')} buy"
            if len(parents) == 1 else "Buy level",
            help=copy.help.get("pair_hybrid_buy_k"),
        )
    if split:
        head[-1].caption("Budget %", help=copy.help.get("pair_budget_pct"))
    numbers: "dict[str, dict]" = {}
    for key in keys:
        ticker, _, model_key = key.partition(":")
        pair = default_config(ticker, model_key)
        suffix = pair_suffix(model_key, ticker)
        row = st.columns(widths, vertical_alignment="center")
        row[0].markdown(label(key))
        given = {
            "gm_enter": row[1].number_input(
                f"{key} entry", min_value=-0.20, max_value=0.30, value=float(pair.gm_enter),
                step=0.01, format="%.3f", key=copy.key(f"gm_enter_{model_key}_{ticker}{suffix}"),
                label_visibility="collapsed",
            ),
            "gm_take_k": row[2].number_input(
                f"{key} take", min_value=0.0, max_value=2.0, value=float(pair.gm_take_k),
                step=0.05, format="%.2f", key=copy.key(f"gm_take_k_{model_key}_{ticker}{suffix}"),
                label_visibility="collapsed",
            ),
            "gm_stop_k": row[3].number_input(
                f"{key} stop", min_value=0.0, max_value=3.0, value=float(pair.gm_stop_k),
                step=0.05, format="%.2f", key=copy.key(f"gm_stop_k_{model_key}_{ticker}{suffix}"),
                label_visibility="collapsed",
            ),
            "gm_confirm_bars": row[4].number_input(
                f"{key} confirmation", min_value=0, max_value=60, value=int(pair.gm_confirm_bars),
                step=1, key=copy.key(f"gm_confirm_bars_{model_key}_{ticker}{suffix}"),
                label_visibility="collapsed",
            ),
        }
        if key in hybrids:
            given["buy_k"] = row[5].number_input(
                f"{key} buy", min_value=0.05, max_value=3.0, value=float(pair.buy_k),
                step=0.05, format="%.2f", key=copy.key(f"buy_k_{model_key}_{ticker}{suffix}"),
                label_visibility="collapsed",
            )
        if split:
            budget_pct[key] = float(row[-1].number_input(
                f"{key} budget %", min_value=0.5, max_value=100.0, value=even, step=5.0,
                format="%.1f", key=copy.key(f"budget_pct_{model_key}_{ticker}"),
                label_visibility="collapsed",
            ))
        numbers[key] = {
            name: int(value) if name == "gm_confirm_bars" else float(value)
            for name, value in given.items()
        }
    return numbers


def room_pair_params(
    keys: "list[str]", copy: FormCopy, label, split: bool, even: float, budget_pct: dict,
) -> "dict[str, dict]":
    """Orchestra's Next2h pairs, one row each: the numbers Orchestra sets
    on them (`orchestra.ROOM_PAIR_FIELDS`) -- how much more room up than down a
    buy needs, the take and the stop as multiples of the two, the stop loss in ADRs, the clock --
    each opening on the pair's own configuration (`default_config`: its base,
    else the shipped rule for its stock), with the same limits as Apple
    Trader's form (`room_params`). Everything else a Next2h pair trades
    on is that configuration's. Under a split, the pair's share of the budget,
    written into `budget_pct`. `label` names a pair's row.

    Returns `{racer key: {field: value}}` for `build_orchestra_config`. Keyed
    by model and ticker, with the pair's base digest, so a new base re-seeds
    its row as it does the levels'."""
    section("Room", copy.sections.get("room_pairs"))
    widths = [1.9, 1, 1, 1, 1, 1] + ([1] if split else [])
    head = st.columns(widths)
    head[0].caption("Pair")
    head[1].caption("Entry", help=copy.help.get("pair_next2h_rr"))
    head[2].caption("Take", help=copy.help.get("pair_next2h_take_k"))
    head[3].caption("Stop", help=copy.help.get("pair_next2h_stop_k"))
    head[4].caption("Stop loss", help=copy.help.get("pair_next2h_adr_stop_k"))
    head[5].caption("Out after", help=copy.help.get("pair_next2h_hold_minutes"))
    if split:
        head[-1].caption("Budget %", help=copy.help.get("pair_budget_pct"))
    numbers: "dict[str, dict]" = {}
    for key in keys:
        ticker, _, model_key = key.partition(":")
        pair = default_config(ticker, model_key)
        suffix = pair_suffix(model_key, ticker)
        row = st.columns(widths, vertical_alignment="center")
        row[0].markdown(label(key))
        given = {
            "next2h_rr": row[1].number_input(
                f"{key} entry", min_value=0.5, max_value=3.0, value=float(pair.next2h_rr),
                step=0.01, format="%.3f", key=copy.key(f"next2h_rr_{model_key}_{ticker}{suffix}"),
                label_visibility="collapsed",
            ),
            "next2h_take_k": row[2].number_input(
                f"{key} take", min_value=0.0, max_value=2.0, value=float(pair.next2h_take_k),
                step=0.05, format="%.2f", key=copy.key(f"next2h_take_k_{model_key}_{ticker}{suffix}"),
                label_visibility="collapsed",
            ),
            "next2h_stop_k": row[3].number_input(
                f"{key} stop", min_value=0.0, max_value=6.0, value=float(pair.next2h_stop_k),
                step=0.25, format="%.2f", key=copy.key(f"next2h_stop_k_{model_key}_{ticker}{suffix}"),
                label_visibility="collapsed",
            ),
            "next2h_adr_stop_k": row[4].number_input(
                f"{key} stop loss", min_value=0.0, max_value=3.0, value=float(pair.next2h_adr_stop_k),
                step=0.05, format="%.2f",
                key=copy.key(f"next2h_adr_stop_k_{model_key}_{ticker}{suffix}"),
                label_visibility="collapsed",
            ),
            "next2h_hold_minutes": row[5].number_input(
                f"{key} out after", min_value=1, max_value=390, value=int(pair.next2h_hold_minutes),
                step=5, key=copy.key(f"next2h_hold_minutes_{model_key}_{ticker}{suffix}"),
                label_visibility="collapsed",
            ),
        }
        if split:
            budget_pct[key] = float(row[-1].number_input(
                f"{key} budget %", min_value=0.5, max_value=100.0, value=even, step=5.0,
                format="%.1f", key=copy.key(f"budget_pct_{model_key}_{ticker}"),
                label_visibility="collapsed",
            ))
        numbers[key] = {
            name: int(value) if name == "next2h_hold_minutes" else float(value)
            for name, value in given.items()
        }
    return numbers


def selection_params(
    copy: FormCopy, briefing_choices: "list[tuple[str, str]] | None" = None,
) -> "SelectionRules | None":
    """How Orchestra picks the day's candidates at 09:34, or None to race every
    pair all day. Disabled rather than hidden while off, so switching it back
    on finds the numbers where they were."""
    from .candidates import BEARISH_HIGH, BEARISH_LABELS, BEARISH_RULES, SelectionRules

    defaults = SelectionRules()
    section("Candidates at 09:34", copy.sections.get("selection"))
    on = st.checkbox(
        "Pick the day's candidates at 09:34",
        value=False,
        key=copy.key("select_on"),
        help=copy.help.get("select_on"),
    )
    col_a, col_b = st.columns(2)
    max_pairs = col_a.number_input(
        "Keep at most (pairs; 0 = every eligible one)",
        min_value=0, max_value=20, value=defaults.max_pairs, step=1,
        key=copy.key("select_max_pairs"), disabled=not on,
        help=copy.help.get("select_max_pairs"),
    )
    max_gap_adr = col_b.number_input(
        "Leave out an open beyond (× ADR from the close; 0 = no limit)",
        min_value=0.0, max_value=5.0, value=float(defaults.max_gap_adr), step=0.25,
        format="%.2f", key=copy.key("select_max_gap_adr"), disabled=not on,
        help=copy.help.get("select_max_gap_adr"),
    )
    exclude_bearish = col_a.selectbox(
        "Leave out on a bearish briefing",
        list(BEARISH_RULES),
        index=list(BEARISH_RULES).index(BEARISH_HIGH),
        format_func=lambda key: BEARISH_LABELS[key],
        key=copy.key("select_bearish"), disabled=not on,
        help=copy.help.get("select_bearish"),
    )
    exclude_earnings = col_b.checkbox(
        "Leave out a symbol reporting earnings",
        value=defaults.exclude_earnings,
        key=copy.key("select_earnings"), disabled=not on,
        help=copy.help.get("select_earnings"),
    )
    provider = model = ""
    if briefing_choices is not None:
        if briefing_choices:
            provider, model = st.selectbox(
                "Briefings replayed",
                briefing_choices,
                format_func=lambda pm: f"{pm[0]} / {pm[1]}",
                key=copy.key("select_briefings"), disabled=not on,
                help=copy.help.get("select_briefings"),
            )
        elif on:
            st.caption(
                ":material/info: No briefings are cached yet, so the bearish rule has "
                "nothing to read."
            )
    if not on:
        return None
    return SelectionRules(
        max_pairs=int(max_pairs),
        exclude_earnings=bool(exclude_earnings),
        exclude_bearish=str(exclude_bearish),
        max_gap_adr=float(max_gap_adr),
        briefing_provider=provider,
        briefing_model=model,
    )
