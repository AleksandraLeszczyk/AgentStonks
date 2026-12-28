"""SimLab Streamlit UI: agents / insights / custom analysis / datasets /
simulate / results.

Run with ``streamlit run sim_main.py``. Kept separate from the live dashboard
(``main.py``) -- this app never opens a stream or touches the live tape; it
only reads the local dataset store and replays agents against it. The models
those agents read are tuned and watched in ML Lab (``ml_lab.app``), which
shares the datasets; what both apps draw is in ``shared_ui``.
"""
from __future__ import annotations

import json
import math
import os
import textwrap
import uuid
from dataclasses import asdict
from datetime import date, datetime, time, timedelta, timezone
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agent_stonks import apple_models, apple_trader_ui, candle_patterns, clock, model_catalogue, model_overlays
from agent_stonks import observability as obs
from agent_stonks.agent import (
    AGENT_PERSONALITIES,
    PERSONALITY_TOOLS,
    _dispatch_tool,
    selectable_personalities,
)
from agent_stonks.agent_notes import agent_note, agent_note_style
from agent_stonks.apple_trader import APPLE_TRADER_KEY, RULE_PROVIDER, AppleTraderConfig
from agent_stonks.charts import (
    add_candle_patterns,
    add_model_overlays,
    add_session_markers,
    build_symbol_pnl_chart,
    overlay_x_max,
    session_rangebreaks,
)
from agent_stonks.config import PALETTE
from agent_stonks.llm import DEFAULT_AGENT_MODELS, ENV_KEYS, PROVIDERS, models_for
from agent_stonks.market_hours import MARKET_TZ, is_market_open
from agent_stonks.orchestra import MODE_RACE as ORCHESTRA_MODE_RACE
from agent_stonks.orchestra import ORCHESTRA_KEY
from agent_stonks.orchestra import default_pairs as default_orchestra_pairs
from agent_stonks.orchestra import pairs_widget as orchestra_pairs_widget
from agent_stonks import pear_model, pear_trader_ui
from agent_stonks.pear_trader import PAIR as PEAR_PAIR
from agent_stonks.pear_trader import PEAR_TRADER_KEY
from agent_stonks.performance import compute_symbol_curves
from agent_stonks.state import agent_log_text, collapse_held_statuses
from ml_lab import tuning as sim_tuning

from . import analyses as sim_analyses
from . import data as sim_data
from . import experiments as sim_experiments
from . import prompts as sim_prompts
from . import results as sim_results
from . import session_context as sim_session
from .engine import SimulationConfig, SimulationEngine
from .market import SimMarket
from .patches import simulation_context
from .rule_agents import RULE_AGENTS, rule_agent
from .shared_ui import (
    APPLE_TRADER_COPY,
    chart_layout,
    draw_tab,
    forget_kept,
    refresh_tab_keep,
    render_apple_params,
    render_datasets_tab,
    repair_incomplete_store,
    stored_runs,
)

AVATAR_DIR = Path(__file__).resolve().parent.parent / "data" / "avatars"

# submit_decision / set_tactics mutate the ledger and need a full cycle around
# them -- the hand-tester exposes only the read/analysis tools.
_UNTESTABLE_TOOLS = {"submit_decision", "set_tactics", "stand_down"}

def _testable_agents() -> list[str]:
    """Every agent SimLab can replay, in picker order: the LLM personalities
    first, the rule-based ones last."""
    return [*selectable_personalities(), *RULE_AGENTS]


def _agent_label(key: "str | None") -> str:
    """Rule agents have no entry in AGENT_PERSONALITIES, so their label comes
    from the registry instead."""
    if key in RULE_AGENTS:
        return RULE_AGENTS[key].label
    return AGENT_PERSONALITIES.get(key or "", {}).get("label", key or "?")


def _agent_avatar(key: str) -> Path:
    if key in RULE_AGENTS:
        return AVATAR_DIR / RULE_AGENTS[key].avatar
    return AVATAR_DIR / AGENT_PERSONALITIES.get(key, {}).get("avatar", "")


def _env_key(provider: str) -> str:
    return os.getenv(ENV_KEYS.get(provider, ""), "")


# ---------------------------------------------------------------------------
# Tab — agents
# ---------------------------------------------------------------------------

def _render_tool_tester(personality: str) -> None:
    st.markdown("##### Try a tool by hand")
    datasets = sim_data.list_datasets()
    if not datasets:
        st.info("Download a dataset first (Datasets tab) to test tools against stored data.")
        return

    ds_names = [d.name for d in datasets]
    col_ds, col_sym, col_day = st.columns(3)
    ds = sim_data.get_dataset(col_ds.selectbox("Dataset", ds_names, key="tt_ds"))
    symbol = col_sym.selectbox("Symbol", ds.symbols, key="tt_sym")
    day = date.fromisoformat(col_day.selectbox("Day", ds.days or [ds.start], key="tt_day"))
    probe_time = st.slider(
        "Moment (ET)",
        min_value=time(4, 30),
        max_value=time(20, 0),
        value=time(10, 30),
        step=timedelta(minutes=5),
        key="tt_time",
    )
    at = datetime.combine(day, probe_time, tzinfo=MARKET_TZ).astimezone(timezone.utc)

    tools = [
        t["function"] for t in PERSONALITY_TOOLS[personality]
        if t["function"]["name"] not in _UNTESTABLE_TOOLS
    ]
    tool = st.selectbox(
        "Tool", tools, format_func=lambda t: t["name"], key="tt_tool"
    )
    with st.expander("What this tool does"):
        st.write(tool["description"])

    args: dict = {}
    props = (tool.get("parameters") or {}).get("properties", {})
    extra = {k: v for k, v in props.items() if k != "symbol"}
    if extra:
        cols = st.columns(min(3, len(extra)))
        for i, (name, spec) in enumerate(extra.items()):
            raw = cols[i % len(cols)].text_input(
                name, key=f"tt_arg_{tool['name']}_{name}",
                help=spec.get("description", ""), placeholder="default",
            )
            if raw.strip():
                try:
                    args[name] = json.loads(raw)
                except json.JSONDecodeError:
                    args[name] = raw
    args["symbol"] = symbol

    if st.button("Run tool", icon=":material/play_arrow:", type="primary", key="tt_run"):
        market = SimMarket(ds.symbols, [day], ds.feed)
        config = SimulationConfig(
            personality=personality, provider="openai", model="-", api_key="",
            symbols=ds.symbols, days=[day], feed=ds.feed,
        )
        engine = SimulationEngine(market, config)
        with simulation_context(market):
            engine.seed_until(at)
            clock.set_simulated(at)
            result = _dispatch_tool(tool["name"], args, engine.app, engine.tracker)
        st.caption(f"`{tool['name']}` at {at.astimezone(MARKET_TZ).strftime('%Y-%m-%d %H:%M ET')}")
        st.json(result)


def _render_rule_agent(personality: str) -> None:
    """A rule agent's "prompt": its rules, and whatever they depend on.

    There is nothing to edit here the way a system prompt is edited -- the
    thresholds are per-simulation settings, picked in the Simulate tab -- so
    this is a read-only description of what the loop does.
    """
    st.subheader(_agent_label(personality))
    agent_note(
        ":material/function: Rule-based — no LLM, no prompt, no tools. The same tape "
        "always produces the same trades."
    )
    if personality == PEAR_TRADER_KEY:
        pack = pear_model.load()
        st.markdown(
            "PerfectPair's **AMD–MU divergence** rule. At every 15-minute close it scores how "
            "far the two stocks moved together — each move in its own typical-move units "
            "(its mean move in that slot over the previous 20 sessions), C = 2ab/(a²+b²+1). "
            "When C is under the fit period's 10th percentile it buys the stock that is lower "
            "than the other implies, and sells it once C **since the divergence** is back at "
            "the median (the gap has healed), after 3 hours, or at the closing flatten. One "
            "position at a time; no buy after 15:45."
        )
        if pack is None:
            st.error(pear_model.unavailable_reason())
        else:
            test = (pack.get("results") or {}).get("test") or {}
            st.caption(
                f"Model fitted {pack['fit']['from']} – {pack['fit']['through']} "
                f"({pack['fit']['sessions']} sessions, SIP). "
                + (
                    f"Test {test['from']} – {test['through']}: {test['mean_bps']:+.1f} bps a "
                    f"trade over {int(test['trades'])} trades after 1 bp a side, "
                    f"t = {test['t_stat']:.2f}."
                    if test.get("mean_bps") is not None else ""
                )
            )
        agent_note(
            ":material/database: A dataset must carry both AMD and MU. The typical moves are "
            "read from Alpaca SIP minute history of the sessions before each replayed day "
            "(ALPACA_API_KEY / ALPACA_SECRET), cached under data/pear_trader/."
        )
        return
    if personality == ORCHESTRA_KEY:
        st.markdown(
            "Apple Trader's rules on several **(ticker, model) pairs** at once, from one "
            "cash balance. Every pair forecasts its own session at 9:35 and rests its own "
            "levels. In a **race** the first whose buy fills buys its position size of the "
            "cash, and any other on another symbol whose buy fills while it holds buys the "
            "same share of what is left, if a share fits — buys on one bar go to the most "
            "profitable pair in tuning first (runs stored before 28 Oct 2026, whose "
            "signatures lack `hold=several`, let only the first to fill trade until it "
            "sold). A stop-out stands only that pair down for the rest of that session "
            "(runs stored before 27 Oct 2026, whose signatures lack `stop_out=pair`, stood "
            "every pair down). In "
            "a **split** every pair trades at once on its own share of the session's "
            "budget, and a stop-out stands only that pair down. Each pair's own rules are Apple "
            "Trader's, unchanged — Orchestra with one pair (at 100% in a split) replays "
            "exactly as Apple Trader."
        )
        agent_note(
            ":material/database: A dataset must carry every pair's symbol, and the "
            "oracle ceiling is the best round trip on any of them."
        )
        return
    _render_apple_rules()


def _render_apple_rules() -> None:
    """What Apple Trader does, plus the provenance of the bundles it needs."""
    st.markdown(
        "A fixed loop over one symbol's minute bars with no LLM anywhere in it. Which "
        "rules it runs is decided by which saved model it is pointed at, and which "
        "**instrument** it can be pointed at is decided by the same choice — both are "
        "picked per simulation in the **Simulate** tab. It is never scored by the LLM "
        "judge — it states no reasoning of its own to judge, so profit, profit "
        "efficiency and the oracle ceiling are the whole verdict."
    )
    agent_note(
        ":material/model_training: Every rule here is a saved model's output, so the "
        "instrument is only as free as the models are — "
        + "; ".join(
            f"**{symbol}**: "
            + ", ".join(apple_models.get(k).label for k in apple_models.keys_for(symbol))
            for symbol in apple_models.tickers()
        )
        + ". Each model was fitted per ticker."
    )

    st.markdown("##### The day-range rules")
    st.markdown(
        "One question, asked once. At **9:35** the model forecasts where the session's "
        "high **H** and low will land, from the history up to yesterday plus the first "
        "five minutes, and the rest of the day is two levels derived from it "
        "(TimeToChange3 notebook 05), with **A** the trailing 14-day average daily range "
        "in dollars:\n"
        "- **Buy** when a bar's low reaches `H − buy × A`, well under where the day is "
        "expected to top out.\n"
        "- **Sell** when a bar's high reaches `H − sell × A`, just under it. Then it can "
        "buy again, as often as the day allows.\n"
        "- Anything still open is flattened before the close.\n"
        "- A **managed exit** sits on top, every distance measured from the fill: a "
        "**stop** when a bar's low falls `stop × A` under it (after which the session takes "
        "no new entry); a **take** of part of the position, in profit (at a loss too "
        "since 2026-10-06), "
        "once the momentum over the last `N` bars has been positive since the entry and "
        "turns balanced or negative; and the rest "
        "kept as a **runner** only if the sell level is still `hold × A` above the fill, "
        "sold if the price comes back to the fill. It is not in the notebook's numbers, "
        "and a stored run from before it existed replays with it off.\n"
        "- **Two things end a session's buying**, not one: the stop above, and a trade "
        "that closes for no more than `min win × A` a share — measured over the whole "
        "position, so a momentum take and the runner it left are judged together. The "
        "reasoning is that a round trip which barely paid is evidence the setup was not "
        "there today. Note that the most a target exit can net is `(buy − sell) × A`, so a "
        "threshold at or above that stands the session down after every completed trade.\n"
        "- **H** can move. The model runs once and cannot be re-run, but a session "
        "that trades *through* the predicted high has falsified it, so an **intraday "
        "update** moves the breached side — to the extreme so far, or past it by the "
        "excursion a driftless walk with ADR-implied volatility would still be expected to "
        "make — and both levels are rebuilt from it, including under an open position. "
        "Only outward, never back towards the price. Off gives the notebook's fixed "
        "levels, which is what a record written before the setting existed replays as.\n\n"
        "It is a mean-reversion bet, and deliberately so — what the model forecasts well "
        "is the *width* of the day, not its direction. On a day that never dips to the buy "
        "level it does nothing at all."
    )
    agent_note(
        ":material/compare_arrows: **Against the notebook**, one difference matters and it "
        "runs against the strategy: the notebook rests limit orders and fills a touch *at* "
        "the level, while this ledger sends its order only after the bar that touched it "
        "has closed. That order is a limit at the buy level, so it never pays more than "
        "the level — but a bar that dipped to the level and recovered buys nothing here, "
        "where the notebook bought. (Runs recorded before 2026-09-30 used a market order "
        "and bought such a bar near its close, above the level.) Read the two side by "
        "side with that in mind."
    )

    st.markdown("##### Models")
    for model in (apple_models.get(key) for key in apple_models.keys()):
        with st.expander(model.label, expanded=model.key == AppleTraderConfig().model_key):
            st.markdown(model.summary)
            st.caption(
                ":material/candlestick_chart: Fitted on " + ", ".join(model.tickers) + "."
            )
            agent_note(
                "One bundle per symbol, each fitted, selected and measured on that symbol's "
                "own days."
                if len(model.tickers) > 1
                else "Nothing claims it transfers, so it is the only instrument this model can "
                     "be run on."
            )
            # One provenance block per symbol: the numbers below are that
            # bundle's own, and quoting AAPL's for a GOOGL run would be a
            # different model's held-out error under the right heading.
            for symbol in model.tickers:
                if len(model.tickers) > 1:
                    st.markdown(f"**{symbol}**")
                bundle = apple_models.load(model.key, symbol)
                if bundle is None:
                    st.error(
                        f"{apple_models.unavailable_reason(model.key, symbol)} Simulations "
                        f"naming this model on {symbol} will fail until it is available."
                    )
                    continue
                if bundle.get("kind") == apple_models.GOODMOMENTS5_KEY:
                    meta = bundle["metadata"]
                    scores = meta["test_metrics"]
                    cols = st.columns(4)
                    cols[0].metric("Fitted through", meta["fit_through"])
                    cols[1].metric("Test AUC", f"{scores['auc']:.3f}")
                    cols[2].metric("Brier score", f"{scores['brier']:.4f}")
                    cols[3].metric("Test log loss", f"{scores['log_loss']:.4f}")
                    agent_note(
                        f"Tested on {meta['test_sessions']} sessions from {' to '.join(meta['test_window'])}. "
                        "The notebook used consolidated bars and standing stops and targets. "
                        "SimLab scores the selected tape and sends orders after bar close."
                    )
                    st.json({"features": bundle["features"], "notebook_policy": bundle["policy"]},
                            expanded=False)
                elif bundle.get("kind") == "goodmoments":
                    _render_goodmoments_bundle(bundle)
                    # A hybrid's levels model rides along under its key.
                    if model.levels_of and bundle.get(model.levels_of):
                        st.markdown(f"*{apple_models.get(model.levels_of).label}*")
                        _render_range_bundle(bundle[model.levels_of])
                elif bundle.get("kind") == apple_models.NEXT2H_KEY:
                    _render_next2h_bundle(symbol)
                else:
                    # HiLo Next is two models: HighLow's levels, and the one
                    # that allows the buys at them, riding along under its key.
                    gate = model.gate_of if bundle.get(model.gate_of) else None
                    if gate:
                        levels = apple_models.get(model.rules_of(symbol)).label
                        st.markdown(f"*{levels} — the levels*")
                    _render_range_bundle(bundle)
                    if gate:
                        st.markdown(f"*{apple_models.get(gate).label} — the entry*")
                        _render_next2h_bundle(symbol)


def _render_goodmoments_bundle(bundle: dict) -> None:
    """GoodMoments' provenance: classification scores on its test window -- it
    forecasts a probability, not a price."""
    metadata = bundle.get("metadata") or {}
    scores = metadata.get("test_scores") or {}
    cols = st.columns(4)
    cols[0].metric("Fitted through", str((metadata.get("fit_window") or ["?"])[-1]))
    cols[1].metric("Test AUC", f"{scores.get('auc', float('nan')):.3f}")
    cols[2].metric("AUC within 30 min", f"{scores.get('auc_30min', float('nan')):.3f}")
    cols[3].metric("Test log loss", f"{scores.get('logloss', float('nan')):.4f}")
    agent_note(
        "Walk-forward on 1 Jan – 16 Oct 2026 (199 sessions). AUC within 30 min is the mean AUC "
        "inside each half hour: the skill beyond the time of day. The rules trade the edge over "
        "the time-and-volatility twin (`" + Path(str(bundle.get("path", ""))).stem + "_timevol`), "
        f"which reads {', '.join(bundle.get('timevol_features') or [])}."
    )
    st.json({"test_scores": scores, "features": bundle.get("features"),
             "params": metadata.get("params")}, expanded=False)


def _render_next2h_bundle(symbol: str) -> None:
    """Next2h's provenance: how far its two-hour high and low missed on its
    test window, as the ML Models tab's card has it (`model_catalogue`) -- its
    file carries its scores its own way, not as a day-range bundle does."""
    spec = model_catalogue.spec(apple_models.NEXT2H_KEY, symbol)
    scores = spec.metrics if spec else {}
    cols = st.columns(3)
    cols[0].metric("Fitted through", (spec.trained_at if spec else "") or "?")
    for col, side in zip(cols[1:], ("high", "low")):
        miss = scores.get(f"{side} · test · MAE (bps)")
        col.metric(f"Test error, {side}", "—" if miss is None else f"{miss:.1f} bps")
    agent_note(
        "The error is the mean absolute miss on the high and the low of the two hours after "
        "each decision minute, over the notebook's test window, in basis points of the price."
    )


def _render_range_bundle(bundle: dict) -> None:
    """A day-range bundle's provenance, in its own units.

    The error is dollars of misprediction on a price, not an AUC on a label,
    and there is no threshold at all.
    """
    metadata = bundle.get("metadata") or {}
    test = metadata.get("test_metrics") or {}
    data = metadata.get("data") or {}
    cols = st.columns(4)
    cols[0].metric("Models", " + ".join(bundle.get("daily_models") or []))
    cols[1].metric("Built from", f"first {bundle.get('opening_minutes', 5)} min")
    cols[2].metric("Held-out error", f"${test.get('mae_usd_mean', float('nan')):.2f}")
    cols[3].metric("Fitted through", str(data.get("fit_through", "?")))
    st.caption(f"Saved {bundle.get('trained_at', '?')}.")
    agent_note(
        "The error is the mean absolute miss on the day's high and low over the notebook's "
        "test window."
    )
    st.json(
        {"test_metrics": test, "weights": metadata.get("weights")},
        expanded=False,
    )


def render_agents_tab() -> None:
    keys = _testable_agents()
    personality = st.session_state.get("agents_selected", keys[0])
    if personality not in keys:
        personality = keys[0]
    cols = st.columns(len(keys))
    for col, key in zip(cols, keys):
        with col, st.container(border=True):
            avatar = _agent_avatar(key)
            if avatar.exists():
                st.image(str(avatar), width=72)
            st.caption(_agent_label(key))
            if st.button(
                "Selected" if key == personality else "Open",
                key=f"agent_pick_{key}",
                type="primary" if key == personality else "secondary",
            ):
                st.session_state["agents_selected"] = key
                st.rerun()

    if not sim_prompts.has_prompt(personality):
        _render_rule_agent(personality)
        return

    meta = AGENT_PERSONALITIES[personality]
    st.subheader(meta["label"])
    overridden = sim_prompts.has_override(personality)
    if overridden:
        st.caption(
            ":material/edit: Using a **modified** prompt (simulations launched here use it; "
            "the live app keeps the built-in)."
        )
    else:
        st.caption(":material/lock: Using the built-in prompt.")

    prompt_text = st.text_area(
        "System prompt",
        value=sim_prompts.get_prompt(personality),
        height=420,
        key=f"prompt_editor_{personality}",
    )
    with st.container(horizontal=True):
        if st.button("Save prompt", icon=":material/save:", type="primary"):
            sim_prompts.save_override(personality, prompt_text)
            st.rerun()
        if overridden and st.button("Reset to built-in", icon=":material/restart_alt:"):
            sim_prompts.reset_override(personality)
            st.rerun()

    st.divider()
    st.markdown(f"##### Tools ({len(PERSONALITY_TOOLS[personality])})")
    agent_note(
        "The exact tool set this agent gets in a cycle. In simulation each tool reads "
        "the stored tape as of the simulated moment."
    )
    _render_tool_tester(personality)


# ---------------------------------------------------------------------------
# Tab — simulate
# ---------------------------------------------------------------------------

def _equity_chart(equity: list[dict], starting_cash: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[p["ts"] for p in equity],
            y=[p["value"] for p in equity],
            mode="lines",
            name="portfolio value",
            line=dict(color=PALETTE["accent"], width=2),
        )
    )
    fig.add_hline(y=starting_cash, line_dash="dot", line_color=PALETTE["muted"])
    return chart_layout(fig, height=300)


def _usd(value: float, decimals: int = 2) -> str:
    """A signed dollar amount: +$1,234.50, −$80.00."""
    return f"{'−' if value < 0 else '+'}${abs(value):,.{decimals}f}"


def _instrument_curves(record: dict, market: "SimMarket | None") -> dict:
    """The run's profit and loss split by instrument, minute by minute
    (`performance.compute_symbol_curves`, which the live Portfolio tab draws).

    Each regular-session close counts from the moment its bar completed, as in
    the engine, so the instruments add up to the portfolio value chart's line.
    """
    decisions = record.get("decisions") or []
    # A fill counts once a price comes at or after it, so each brings its own:
    # a run whose tape is gone, or short of a day, still shows every trade. The
    # bar completed at that minute, later in the list, has the last word.
    bars: "dict[str, list[dict]]" = {}
    for d in decisions:
        if d.get("status") == "filled" and d.get("action") in ("buy", "sell"):
            bars.setdefault(d.get("symbol"), []).append({"t": d["ts"], "c": d["price"]})
    for symbol, marks in bars.items():
        series = market.series.get(symbol) if market is not None else None
        if series is not None:
            marks.extend(
                {"t": (ts + timedelta(minutes=1)).isoformat(), "c": bar["c"]}
                for bar, ts in zip(series.minute_bars, series.minute_ts)
                if bar.get("c") is not None and is_market_open(ts)
            )
    return compute_symbol_curves(
        bars, decisions, record.get("starting_cash") or 0.0,
        datetime(2000, 1, 1, tzinfo=timezone.utc),  # the whole run
    )


def _instrument_pnl_chart(curves: dict) -> go.Figure:
    """Each instrument's profit and loss through the run, on the price charts'
    axis: the nights between sessions removed, each day's open marked."""
    fig = build_symbol_pnl_chart(curves, "")
    fig.update_layout(title_text="<b>Profit/loss per instrument</b>")
    # The builder is the live chart's, whose hover has one day to tell.
    for trace in fig.data:
        if trace.hovertemplate:
            trace.hovertemplate = trace.hovertemplate.replace("%{x|%H:%M}", "%{x|%a %d %b %H:%M}")
    # The bars' starts as well as their ends: a session is marked at its bell.
    stamps = [pd.Timestamp(p["ts"]) for p in curves["points"]]
    minutes = {t for stamp in stamps for t in (stamp - timedelta(minutes=1), stamp)}
    axis = [{"t": t.isoformat()} for t in sorted(minutes)]
    fig.update_xaxes(rangebreaks=session_rangebreaks(axis))
    fig.update_yaxes(tickprefix="", tickformat="$,.0f")  # −$1,000, not $−1000
    # One rule through every panel, rather than one a panel: plotly re-reads
    # all the shapes for each one added, which took most of a second.
    marks = go.Figure()
    add_session_markers(marks, axis)
    if fig.layout.annotations:
        # Panels (their titles are annotations): the days go above the first
        # one, clear of its line. A single plot has its legend up there.
        marks.update_annotations(yanchor="bottom")
    fig.update_layout(
        shapes=[
            *fig.layout.shapes,
            *(rule.update(yref="paper", y0=0, y1=1) for rule in marks.layout.shapes),
        ],
        annotations=[*fig.layout.annotations, *marks.layout.annotations],
    )
    return fig


def _bin_width(values: list[float], bins: int = 16) -> float:
    """A round histogram bar width that splits `values`, zero included, into
    at most about `bins` bars."""
    span = max(*values, 0.0) - min(*values, 0.0)
    if span <= 0:
        return 1.0
    raw = span / bins
    unit = 10.0 ** math.floor(math.log10(raw))
    return next(step * unit for step in (1, 2, 2.5, 5, 10) if step * unit >= raw * (1 - 1e-9))


def _pnl_histogram(trades: list[dict]) -> go.Figure:
    """How many sells made or lost how much. Zero is always an edge between
    two bars, so no bar mixes gains with losses."""
    values = [t["pnl"] for t in trades]
    width = _bin_width(values)
    counts = pd.Series([math.floor(v / width) for v in values]).value_counts().sort_index()
    fig = go.Figure()
    for name, color, side in (
        ("Loss", PALETTE["down"], counts[counts.index < 0]),
        ("Gain", PALETTE["up"], counts[counts.index >= 0]),
    ):
        if side.empty:
            continue
        fig.add_trace(go.Bar(
            x=[(i + 0.5) * width for i in side.index],
            y=side.tolist(),
            width=width * 0.94,
            name=name,
            marker_color=color,
            customdata=[
                (_usd(i * width, 0), _usd((i + 1) * width, 0)) for i in side.index
            ],
            hovertemplate="%{customdata[0]} to %{customdata[1]}<br>"
                          "Sells: %{y}<extra></extra>",
        ))
    fig = chart_layout(fig, height=360)
    fig.update_layout(
        title=dict(text="<b>Sells by profit/loss</b>", font=dict(size=16), x=0.02),
        margin=dict(t=50), barmode="overlay", barcornerradius=4,
        legend=dict(orientation="h", y=1.1, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(tickformat="$,.0f", zeroline=True, zerolinecolor=PALETTE["muted"])
    fig.update_yaxes(title_text="Sells", rangemode="tozero", tickformat="d")
    if counts.max() < 5:
        fig.update_yaxes(dtick=1)
    return fig


def _exit_box_chart(trades: list[dict]) -> go.Figure:
    """Profit and loss of the sells behind each exit reason, best median on
    top. Every sell is a dot too: a box over three of them is hardly a box."""
    frame = pd.DataFrame(trades)
    medians = frame.groupby("exit")["pnl"].median().sort_values(kind="stable")
    fig = go.Figure()
    for reason in medians.index:  # bottom to top
        rows = frame[frame["exit"] == reason]
        fig.add_trace(go.Box(
            x=rows["pnl"],
            name=f"{reason} ({len(rows)})",
            orientation="h",
            boxpoints="all", jitter=0.5, pointpos=0,
            line=dict(color=PALETTE["accent"], width=1.5),
            fillcolor="rgba(96, 165, 250, 0.15)",
            marker=dict(color=PALETTE["accent"], size=7, opacity=0.75,
                        line=dict(color=PALETTE["panel"], width=1)),
            customdata=[
                (
                    escape(str(t.pair)), f"{pd.Timestamp(t.ts):%a %d %b %H:%M}", _usd(t.pnl),
                    f"{t.pnl_pct:+.2f}%" if pd.notna(t.pnl_pct) else "—",
                    f"{t.shares:,.4f}".rstrip("0").rstrip("."),
                    f"${t.avg_cost:,.2f} → ${t.price:,.2f}",
                )
                for t in rows.itertuples()
            ],
            hovertemplate="<b>%{customdata[0]}</b> %{customdata[1]}<br>"
                          "%{customdata[2]} (%{customdata[3]})<br>"
                          "%{customdata[4]} sh, %{customdata[5]}<extra></extra>",
        ))
    fig = chart_layout(fig, height=max(360, 90 + 46 * len(medians)))
    fig.update_layout(
        title=dict(text="<b>Profit/loss by exit reason</b>", font=dict(size=16), x=0.02),
        margin=dict(t=50), showlegend=False,
    )
    fig.update_xaxes(tickformat="$,.0f", zeroline=True, zerolinecolor=PALETTE["muted"])
    fig.update_yaxes(automargin=True, showgrid=False)
    return fig


def _render_orchestra_pnl(record: dict, market: "SimMarket | None") -> None:
    """Which of an Orchestra run's instruments made its result and when, how
    its sells are spread, and what each exit reason brought in."""
    curves = _instrument_curves(record, market)
    if not curves["fills"]:
        st.caption(":material/info: Nothing was traded, so there is no profit/loss to split.")
        return
    st.plotly_chart(_instrument_pnl_chart(curves))
    final = curves["points"][-1]["pnl"]
    line = " · ".join(
        f"{symbol} {_usd(pnl)}" for symbol, pnl in sorted(final.items(), key=lambda kv: -kv[1])
    )
    idle = [
        s for s in (record.get("config_summary") or {}).get("symbols") or [] if s not in final
    ]
    if idle:
        line += f" · not traded: {', '.join(idle)}"
    st.caption(line.replace("$", "\\$"))

    trades = sim_results.closed_trades(record)
    if not trades:
        st.caption(":material/info: Nothing was sold, so there are no closed trades to chart.")
        return
    left, right = st.columns(2)
    left.plotly_chart(_pnl_histogram(trades))
    right.plotly_chart(_exit_box_chart(trades))
    values = pd.Series([t["pnl"] for t in trades])
    gains = int((values >= 0).sum())
    st.caption(
        f"{len(values)} sells: {gains} gained, {len(values) - gains} lost · "
        f"average {_usd(values.mean())} · median {_usd(values.median())}".replace("$", "\\$")
    )
    agent_note(
        "One sell is one trade in the histogram and the box plot: what it brought in over the "
        "average cost of the shares it sold, the fees of both sides included. A position sold "
        "in two pieces (a momentum take, then its runner) counts twice, once under each "
        "exit reason. The exit reason is the rule the trader logged with the sale. Shares "
        "still held when the run ended are only in the profit/loss per instrument."
    )


# The hover card's shape. Wide enough that a sentence is not shredded, short
# enough that the label does not cover the candles it explains.
_HOVER_WIDTH = 64
_HOVER_MAX_LINES = 12


def _decision_hover(decision: dict) -> str:
    """One fill's hover card: what was traded, and why.

    The "why" is the reason the trader wrote at decision time, which already
    names the condition that fired -- a trailing stop names the give-back it
    passed, an Apple Trader fill names the level it reached. None of that was reachable from the chart before; it was in the
    Decisions table, several scrolls from the marker that raised the question.

    `results.decision_trigger` supplies the headline above it, so the kind of
    event is legible before the sentence is read. An unrecognised reason simply
    has no headline -- the prose is what matters and it is always shown.
    """
    action = str(decision.get("action") or "").upper()
    quantity = decision.get("filled_quantity") or decision.get("requested_quantity") or 0
    # Fills are fractional and the fraction is not noise -- it is what the
    # position-sizing rule chose -- so the trailing zeros go and nothing else.
    quantity_text = f"{float(quantity):,.4f}".rstrip("0").rstrip(".") or "0"
    price = decision.get("price")
    price_text = f"${float(price):,.2f}" if price is not None else "—"
    # The axis is in the frame the stored timestamps are in, so the hover reads
    # the same clock as the candle under it.
    stamp = str(decision.get("ts") or "").replace("T", " ")[:16]

    lines = [
        f"<b>{escape(action)}</b> {escape(quantity_text)} sh @ {escape(price_text)}",
        f"<span style='font-size:11px'>{escape(stamp)}</span>",
    ]
    trigger = sim_results.decision_trigger(decision)
    if trigger:
        lines.append(f"<b>{escape(trigger)}</b>")
    reason = str(decision.get("reasoning") or "").strip()
    if reason:
        # Wrapped rather than left to the browser: plotly sizes a hover label
        # to its longest line, and a 400-character reason on one line produces
        # a tooltip wider than the chart.
        wrapped = textwrap.wrap(reason, width=_HOVER_WIDTH)
        # An LLM agent can write a dozen paragraphs of justification, and a
        # tooltip taller than the plot covers the tape it is explaining. The
        # rule agents never come close to this; when it does bite, the
        # Decisions table below the chart still holds the whole thing.
        if len(wrapped) > _HOVER_MAX_LINES:
            wrapped = wrapped[:_HOVER_MAX_LINES] + ["… (full reason in Decisions below)"]
        lines.append("<br>".join(escape(line) for line in wrapped))
    else:
        lines.append("<i>No reason recorded.</i>")
    return "<br>".join(lines)


def _regular_session_bars(bars: list[dict]) -> list[dict]:
    """The bars stamped 09:30-15:59 ET on a weekday -- the session the
    engine trades in (`market_hours.is_market_open`, as `_run_rule_day` asks
    it). Pre-market, after-hours and overnight bars are dropped."""
    out = []
    for bar in bars:
        ts = clock.parse_iso(bar.get("t"))
        if ts is not None and is_market_open(ts):
            out.append(bar)
    return out


def _price_chart(
    symbol: str,
    bars: list[dict],
    decisions: list[dict],
    overlays: "list[dict] | None" = None,
    patterns: "list[dict] | None" = None,
) -> go.Figure:
    """The replayed day(s)' candles, the fills, and what the models predicted.

    `patterns` are `candle_patterns.compute` items (fair value gaps), drawn by
    the live chart's renderer too.

    `overlays` are `model_overlays.compute` items, drawn by the same renderer
    the live chart uses. There is no price-profile column here, so the
    predicted levels are drawn once instead of mirrored -- everything else is
    identical, which is the point of the items being data rather than plotly
    calls.

    Only the regular session is drawn (`_regular_session_bars`): the agents
    trade 09:30-16:00, and the pre-, post- and overnight tape the store keeps
    was never traded on. A run usually covers several days, so the time from
    one day's close to the next day's open is removed from the axis rather
    than drawn as blank space (`charts.session_rangebreaks`), and each day's
    open is put back as a dated rule (`charts.add_session_markers`).
    """
    bars = _regular_session_bars(bars)
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=[b["t"] for b in bars],
            open=[b["o"] for b in bars],
            high=[b["h"] for b in bars],
            low=[b["l"] for b in bars],
            close=[b["c"] for b in bars],
            name=symbol,
            increasing_line_color=PALETTE["up"],
            decreasing_line_color=PALETTE["down"],
        )
    )
    for action, color, symbol_marker in (("buy", PALETTE["up"], "triangle-up"), ("sell", PALETTE["down"], "triangle-down")):
        fills = [
            d for d in decisions
            if d.get("symbol") == symbol and d.get("action") == action and d.get("status") == "filled"
        ]
        if fills:
            fig.add_trace(
                go.Scatter(
                    x=[d["ts"] for d in fills],
                    y=[d["price"] for d in fills],
                    mode="markers",
                    name=action,
                    marker=dict(color=color, size=13, symbol=symbol_marker,
                                line=dict(width=1, color=PALETTE["text"])),
                    hovertext=[_decision_hover(d) for d in fills],
                    # `<extra></extra>` drops plotly's trace-name box, which
                    # would repeat "buy" beside a card that already says it.
                    hovertemplate="%{hovertext}<extra></extra>",
                    hoverlabel=dict(
                        align="left",
                        bgcolor=PALETTE["panel"],
                        bordercolor=color,
                        font=dict(color=PALETTE["text"], size=12),
                    ),
                )
            )
    if bars:
        add_session_markers(fig, bars)
        x0, x1 = pd.Timestamp(bars[0]["t"]), pd.Timestamp(bars[-1]["t"])
        # Pinned to the session bars, so a fill outside the regular session
        # (the pre-market agent can fill before the bell) cannot stretch the
        # axis back over the hours this chart leaves out. It is still in the
        # Decisions table.
        fig.update_xaxes(
            rangebreaks=session_rangebreaks(bars),
            range=[x0, overlay_x_max(overlays, x1)],
        )
    if overlays and bars:
        add_model_overlays(overlays, fig, x0, x1, row=None, col=None)
    if patterns and bars:
        add_candle_patterns(
            patterns, fig, pd.Timestamp(bars[0]["t"]), pd.Timestamp(bars[-1]["t"]),
            row=None, col=None,
        )
    fig.update_layout(xaxis_rangeslider_visible=False)
    return chart_layout(fig, height=420)



@st.cache_data(show_spinner=False)
def _overlay_day(
    _market: "SimMarket",
    feed: str,
    symbol: str,
    day: date,
    selected: tuple,
    trader_config: tuple = (),
) -> dict:
    """One replayed day's overlay items, computed once per tape and selection.

    Now that the run's own model is pre-selected, this runs on merely *opening*
    a run rather than on asking for it, and it runs again on every rerun the
    page does -- a filter change, a tab, the delete button. Forecasting five
    sessions through the day-range bundle each time would make Results feel
    broken, and the answer cannot move: a stored day's bars and a trained
    model are both fixed. Same reasoning as `model_overlays.live_overlays`'
    per-bar cache, a different lifetime.

    The key is the tape (feed + symbol + day) plus `trader_config`, and that
    second half is the exception that proves the first: every *model* overlay is
    about the session and not about who traded it, so two runs over one tape get
    one answer -- but `trader_levels` draws an agent's resting orders, which are
    exactly a property of the run. It arrives as a flat tuple of
    `(field, value)` pairs rather than the dataclass because this is
    `st.cache_data` and a key has to hash.
    """
    t = _market.session_open(day) + timedelta(minutes=1)
    return model_overlays.compute(
        list(selected),
        symbol,
        _market.series[symbol].minute_bars,
        daily_bars=_market.completed_daily_bars(symbol, t),
        session_date=day,
        open_price=_market.session_open_price(symbol, t),
        trader_config=_apple_config_from(trader_config),
    )


def _apple_config_from(pairs: tuple) -> "AppleTraderConfig | None":
    """Rebuild the configuration `_apple_config_key` flattened, or None.

    The pairs came from an already-decoded config, so this is the plain
    constructor -- the record's own reading (legacy fields, removed ones) was
    done on the way in, where it belongs.
    """
    if not pairs:
        return None
    try:
        return AppleTraderConfig(**dict(pairs))
    except Exception:
        return None


def _apple_config_key(record: dict, symbol: str) -> tuple:
    """The stored run's Apple Trader configuration, as a hashable cache key.

    Decoded through `rule_agents` rather than read field by field: a record
    predates fields that exist now and carries fields that no longer do, and
    `from_record` is the one place that knows what each absence meant. Reading
    `rule_config["ticker"]` directly would also miss the oldest records, which
    describe an AAPL run by not naming a symbol at all.

    Empty for every other agent, for a configuration that no longer decodes, and
    for a symbol tab this run did not trade -- drawing one run's levels over
    another symbol's candles would be a caption that reads right over a picture
    that is wrong. The overlay then falls back to the shipped configuration,
    which is what it does everywhere else it is not told otherwise.
    """
    summary = record.get("config_summary") or {}
    personality = summary.get("personality")
    if personality not in (APPLE_TRADER_KEY, ORCHESTRA_KEY):
        return ()
    try:
        config = rule_agent(personality).from_record(summary.get("rule_config") or {})
    except Exception:
        return ()
    if personality == ORCHESTRA_KEY:
        # Orchestra trades several symbols, two pairs possibly on one: this
        # symbol's tab draws the first racer on it, as the live chart does.
        config = next(
            (r for r in config.racers if r.ticker == (symbol or "").upper()), None
        )
        if config is None:
            return ()
    if config.ticker != (symbol or "").upper():
        return ()
    return tuple(sorted(asdict(config).items()))


def _run_overlay_controls(
    record: dict, market: "SimMarket", symbol: str, days: "list[date]"
) -> dict:
    """Pick which model predictions to draw over a replayed day, and compute them.

    **The run's own model is pre-selected.** Reading a result means asking
    whether the model was right, and that question is one chart away only if
    the chart already shows what the model said -- so a run driven by the
    day-range forecast opens with that forecast over its candles
    (`simlab.results.ml_models` -> `model_overlays.for_models`). This is the
    one place in the page that reads the run's configuration to decide what to
    draw; everything below still just draws what is selected.

    The picker stays, and stays available on *every* run, including the ones no
    model drove: "what would the day-range model have said about this LLM
    agent's tape" is the other question worth asking here, and an empty default
    is the honest starting point when nothing in the run can answer it.

    Each day is scored on its own, from the state of the world at its 9:31 --
    completed daily bars strictly before it (`SimMarket.completed_daily_bars`)
    and the stored opening print -- which is the same point-in-time view the
    agent had. A replay chart that showed a forecast built on the day's own
    outcome would be worse than no forecast at all.
    """
    available = model_overlays.keys_for(symbol)
    if not available:
        return {"items": [], "notes": []}

    # What the run itself loaded, in the terms the overlay catalogue uses. A
    # symbol tab the run's model was never fitted on drops out here rather than
    # being offered as a default the picker has no option for.
    ran = model_overlays.for_models(sim_results.ml_models(record) or [], symbol)

    run_id = record.get("run_id") or "run"
    selected = st.multiselect(
        "Model predictions",
        available,
        default=ran["keys"],
        format_func=model_overlays.label,
        key=f"sim_overlays_{run_id}_{symbol}",
        help="What the trained models predicted for this session, drawn over "
        "the replayed tape: predicted ranges as horizontal lines, time-of-day "
        "ranges as a shaded envelope that follows the session's volatility, "
        "time-spanning predictions as a shaded background. The model this run traded on is selected for you; add or "
        "remove any of the others.",
    )
    notes: list[str] = []
    for key in ran["unmatched"]:
        # Named off the registry rather than through `apple_models.get`, which
        # answers an unknown key with the default model -- and a record can
        # name a model that has since been renamed or retired. Saying the key
        # back is honest; calling a retired model "Persistence classifier" is
        # not.
        model = apple_models.MODELS.get(key)
        notes.append(
            f"This run traded on {model.label if model else key}, and no overlay "
            "draws what it predicts — so the chart shows the tape it traded, not "
            "its forecasts."
        )
    if not selected:
        return {"items": [], "notes": notes}

    items: list[dict] = []
    for day in days:
        result = _overlay_day(
            market, market.feed, symbol, day, tuple(selected),
            _apple_config_key(record, symbol),
        )
        items.extend(result["items"])
        for note in result["notes"]:
            entry = f"{day}: {note}" if len(days) > 1 else note
            if entry not in notes:
                notes.append(entry)
    # `_price_chart` has no momentum panel to put a forecast line on.
    for key in dict.fromkeys(i["key"] for i in items if i.get("kind") == "series"):
        notes.append(
            f"{model_overlays.label(key)}: the forecast line is drawn on the live chart's "
            "momentum panel, which this replay chart does not have — only its signals show here."
        )
    return {"items": items, "notes": notes}


def _run_pattern_controls(
    record: dict, market: SimMarket, symbol: str, days: "list[date]", bars: "list[dict]",
) -> "list[dict]":
    """Pick which candle patterns to draw over a replayed tape, and find them.

    Nothing is pre-selected: unlike a model overlay, no run traded on a
    pattern. Each replayed day is read on its own (`candle_patterns.compute`).

    The stall reads momentum over the run's Apple Trader confirmation period
    (`DEFAULT_STALL_BARS` for any other run, or one with it off) and each
    day's typical minute move as the run's trader saw it
    (`SimMarket.abs_mean_minute_momentum`, last week on the run's feed); stall
    zones size their band by the same move.
    """
    run_id = record.get("run_id") or "run"
    c1, c2, c3 = st.columns([2, 1.2, 0.8], vertical_alignment="bottom")
    with c1:
        selected = st.multiselect(
            "Candle patterns",
            candle_patterns.keys(),
            format_func=candle_patterns.label,
            key=f"sim_patterns_{run_id}_{symbol}",
            help="Shapes read off the replayed candles themselves. A fair value "
            "gap is three candles where candle 1's wick and candle 3's wick "
            "don't overlap: boxed from candle 1, green up / red down, faded once "
            "price trades through it. A volume-node stall is price running into "
            "a price where a lot of volume already traded that day and its "
            "average momentum falling to about zero: orange ▼ under resistance, "
            "blue ▲ on support, a dashed line at the node until price closes "
            "through it. A stall zone is a stretch where price sat in a narrow "
            "band, boxed, with a line at the price that traded the most volume "
            "inside it: orange when price left below (resistance), blue when it "
            "left above (support). Regular session only.",
        )
    settings: dict = {}
    if candle_patterns.FVG_KEY in selected:
        with c2:
            settings["min_size"] = st.slider(
                "Min FVG size (× avg bar range)",
                min_value=0.0, max_value=2.0, step=0.25,
                value=candle_patterns.DEFAULT_FVG_MIN_SIZE,
                key=f"sim_fvg_min_{run_id}_{symbol}",
                help="Drops gaps narrower than this many times the average high-low "
                "range of the 14 bars before them; 0 draws every one.",
            )
        with c3:
            settings["hide_filled"] = st.checkbox(
                "Hide filled", key=f"sim_fvg_hide_{run_id}_{symbol}",
                help="Only draw gaps price had not traded through by the end of the day.",
            )
    if candle_patterns.STALL_KEY in selected:
        config = _apple_config_from(_apple_config_key(record, symbol))
        look_back = int(getattr(config, "momentum_confirmation_bars", 0) or 0)
        settings["stall_bars"] = look_back or candle_patterns.DEFAULT_STALL_BARS
        s1, s2 = st.columns(2, vertical_alignment="bottom")
        with s1:
            settings["stall_approach"] = st.slider(
                "Stall approach (× minute move)",
                min_value=0.25, max_value=2.0, step=0.25,
                value=candle_patterns.DEFAULT_STALL_APPROACH,
                key=f"sim_stall_approach_{run_id}_{symbol}",
                help="How fast price must have been moving into the node: its "
                "average momentum over the look-back before the stall, in typical "
                "minute moves (the week before each day's mean |1-minute move|).",
            )
        with s2:
            settings["stall_min_volume"] = st.slider(
                "Min stall volume (× before)",
                min_value=0.0, max_value=2.0, step=0.25,
                value=candle_patterns.DEFAULT_STALL_MIN_VOLUME,
                key=f"sim_stall_volume_{run_id}_{symbol}",
                help="Only mark a stall whose bars average at least this many times "
                "the volume of the 30 bars before the move; 0 turns the check off.",
            )
        st.caption(
            f":material/info: Stall look-back {settings['stall_bars']} bars "
            + ("(the run's momentum confirmation period)." if look_back
               else "(the run reads no N-bar momentum).")
        )
    if candle_patterns.ZONE_KEY in selected:
        # A run that sold at forming zones opens on its own zone, so the grey
        # boxes are the ones its takes read.
        config = _apple_config_from(_apple_config_key(record, symbol))
        traded = config is not None and config.zone_take_on
        start_bars = (
            min(max(config.zone_min_bars, 5), 60) if traded
            else candle_patterns.DEFAULT_ZONE_MIN_BARS
        )
        start_width = (
            min(max(config.zone_width, 1.0), 8.0) if traded
            else candle_patterns.DEFAULT_ZONE_WIDTH
        )
        z1, z2 = st.columns(2, vertical_alignment="bottom")
        with z1:
            settings["zone_min_bars"] = st.slider(
                "Min zone length (bars)",
                min_value=5, max_value=60, step=5,
                value=start_bars,
                key=f"sim_zone_bars_{run_id}_{symbol}",
                help="The fewest bars a stretch must stay in its band to count as a zone.",
            )
        with z2:
            settings["zone_width"] = st.slider(
                "Max zone band (× minute move)",
                min_value=1.0, max_value=8.0, step=0.5,
                value=start_width,
                key=f"sim_zone_width_{run_id}_{symbol}",
                help="How far apart a zone's closes may be, in typical minute moves "
                "(the week before each day's mean |1-minute move|).",
            )
        if traded:
            st.caption(
                f":material/info: Opened on the run's own zone ({config.zone_min_bars} bars × "
                f"{config.zone_width:g}): its takes sold where a grey box had formed after "
                "the last buy."
            )
    if candle_patterns.STALL_KEY in selected or candle_patterns.ZONE_KEY in selected:
        settings["minute_move"] = {
            day: market.abs_mean_minute_momentum(
                symbol, datetime.combine(day, time(9, 30), tzinfo=MARKET_TZ)
            )
            for day in days
        }
    return candle_patterns.compute(selected, bars, **settings)


def _render_judge_report(judge_report: dict) -> None:
    st.markdown("##### :material/gavel: LLM judge")
    if judge_report.get("judge_model"):
        st.caption(f":material/robot_2: Judged by {judge_report['judge_model']}")
    cols = st.columns(3)
    cols[0].metric("Overall score", f"{judge_report.get('overall_score', '—')}/10")
    cols[1].metric("Strategy adherence", f"{judge_report.get('strategy_adherence', '—')}/10")
    avg = judge_report.get("avg_entry_score")
    cols[2].metric("Avg entry score", f"{avg}/10" if avg is not None else "—")
    if judge_report.get("summary"):
        st.write(judge_report["summary"])
    for item in judge_report.get("top_improvements") or []:
        st.markdown(f"- {item}")
    if judge_report.get("error"):
        st.warning(f"Overall judgment failed: {judge_report['error']}")
    for entry in judge_report.get("entries", []):
        header = f"{entry.get('ts', '')[:16]} · {entry.get('symbol')} @ {entry.get('price')}"
        score = entry.get("score")
        label = f"{header} — {score}/10 ({entry.get('verdict', '?')})" if score is not None else header
        with st.expander(label):
            if entry.get("error"):
                st.warning(entry["error"])
                continue
            st.markdown(f"**Reasoning quality:** {entry.get('reasoning_quality')}")
            st.markdown(f"**What went well:** {entry.get('what_went_well')}")
            st.markdown(f"**To improve:** {entry.get('what_to_improve')}")


def _render_run(record: dict) -> None:
    summary = record.get("summary") or {}
    config = record.get("config_summary") or {}
    if record.get("error"):
        st.error(f"Simulation ended with an error (partial results below): {record['error']}")

    cols = st.columns(6)
    profit = summary.get("profit", 0.0)
    cols[0].metric("Final value", f"${summary.get('final_value', 0):,.0f}",
                   delta=f"{summary.get('return_pct', 0):+.2f}%")
    cols[1].metric("Profit", f"${profit:,.2f}")
    cols[2].metric("Oracle ceiling", f"{summary.get('oracle_ceiling_pct', 0):.2f}%",
                   help="Best single round trip an oracle could have made on this tape.")
    eff = summary.get("profit_efficiency")
    cols[3].metric("Profit efficiency", f"{eff:.1%}" if eff is not None else "—",
                   help="Session return ÷ oracle ceiling.")
    cols[4].metric("Trades filled", summary.get("trades_filled", 0))
    rule_based = bool(config.get("rule_based"))
    cols[5].metric(
        "Bars scored" if rule_based else "LLM cycles",
        summary.get("cycles_run", record.get("cycles_run", 0)),
    )
    if rule_based:
        st.caption(
            f":material/function: Rule-based run — {_agent_label(config.get('personality'))}, "
            f"no LLM and no judge. Rules: `{config.get('model')}`"
        )
    # The tape is part of what produced these numbers: identical rules on
    # `yfinance`, `iex` and `sip` are different bars and can be different
    # trades. A record from before the feed was tracked ran on `iex`.
    feed = config.get("feed") or sim_data.LEGACY_FEED
    st.caption(f":material/database: Tape: `{feed}`")

    equity = record.get("equity") or []
    if equity:
        st.plotly_chart(_equity_chart(equity, record.get("starting_cash", 0.0)))

    symbols = config.get("symbols") or []
    days = [date.fromisoformat(d) for d in config.get("days") or []]
    decisions = record.get("decisions") or []
    market = None
    if symbols and days:
        try:
            market = SimMarket(symbols, days, feed)
        except Exception as exc:
            st.caption(f"Price charts unavailable ({exc}).")
    if config.get("personality") == ORCHESTRA_KEY:
        _render_orchestra_pnl(record, market)
    if market is not None:
        try:
            tabs = st.tabs(symbols)
            for tab, sym in zip(tabs, symbols):
                with tab:
                    bars = market.series[sym].minute_bars
                    if bars:
                        overlays = _run_overlay_controls(record, market, sym, days)
                        patterns = _run_pattern_controls(record, market, sym, days, bars)
                        st.plotly_chart(
                            _price_chart(sym, bars, decisions, overlays["items"], patterns)
                        )
                        for note in overlays["notes"]:
                            st.caption(f":material/info: {note}")
                    else:
                        st.info("No stored bars for this symbol/day.")
        except Exception as exc:
            st.caption(f"Price charts unavailable ({exc}).")

    if record.get("judge"):
        _render_judge_report(record["judge"])

    with st.expander(f"Decisions ({len(decisions)})"):
        st.dataframe(
            [
                {k: d.get(k) for k in ("ts", "symbol", "action", "status", "price",
                                       "filled_quantity", "cash_after", "reasoning")}
                for d in decisions
            ],
            height=300,
        )
    log = collapse_held_statuses(record.get("agent_log") or [])
    with st.expander(f"Agent log ({len(log)} entries)"):
        for entry in log[-400:]:
            ts = str(entry.get("ts", ""))[11:19]
            kind = entry.get("type", "")
            text = agent_log_text(entry) or entry.get("reasoning") or entry.get("name") or ""
            st.markdown(f"`{ts}` **{kind}** {text}")


# The pipeline: queued experiments, a parallelism limit, and worker processes.
# One process = one simulation (module-global sim clock), so parallel runs are
# separate `python -m simlab.runner` subprocesses scheduled by
# `sim_experiments.tick()`. The Simulate tab shows the queue
# (`_render_pipeline`); the tick runs above the tabs (`_tick_pipeline`), so it
# keeps going whichever tab is open.

MAX_PARALLEL_KEY = "pipeline_max_parallel"
# The parallelism limit, kept apart from its widget's own state: the widget
# lives in the Simulate tab, and Streamlit forgets a widget's value on a run
# that does not draw it -- every run with another tab open -- while the tick
# reads the limit on all of them.
_MAX_PARALLEL_VALUE = "pipeline_max_parallel_value"


def _max_parallel() -> int:
    return int(st.session_state.get(_MAX_PARALLEL_VALUE, 2))


def _keep_max_parallel() -> None:
    st.session_state[_MAX_PARALLEL_VALUE] = int(st.session_state[MAX_PARALLEL_KEY])

_STATUS_MARKUP = {
    sim_experiments.WAITING: ":orange[:material/hourglass_top: waiting]",
    sim_experiments.RUNNING: ":blue[:material/sync: running]",
    sim_experiments.FINISHED: ":green[:material/check_circle: finished]",
    sim_experiments.FAILED: ":red[:material/error: failed]",
}


def _experiment_label(exp: dict) -> str:
    config = exp.get("config") or {}
    personality = config.get("personality") or "?"
    agent = _agent_label(personality)
    return (
        f"**{agent}** · {config.get('provider')}/{config.get('model')} · "
        f"{exp.get('dataset')} · {len(config.get('days') or [])} day(s)"
    )


def _past_experiment_rows(past: list[dict]) -> list[dict]:
    rows = []
    for exp in past:
        config = exp.get("config") or {}
        result = exp.get("result_summary") or {}
        personality = config.get("personality") or "?"
        rows.append({
            "queued": (exp.get("created_at") or "")[:16].replace("T", " "),
            "agent": _agent_label(personality),
            "model": f"{config.get('provider')}/{config.get('model')}",
            "dataset": exp.get("dataset"),
            "days": len(config.get("days") or []),
            "status": exp.get("status"),
            "return_pct": result.get("return_pct"),
            "profit_efficiency": result.get("profit_efficiency"),
            "judge": result.get("judge_overall"),
            "run_id": exp.get("run_id"),
            "error": exp.get("error"),
        })
    return rows


def _render_pipeline_body() -> None:
    col_head, col_workers = st.columns([4, 1], vertical_alignment="bottom")
    col_head.markdown("##### :material/stacks: Experiment pipeline")
    col_workers.number_input(
        "Parallel workers", min_value=1, max_value=8, value=_max_parallel(),
        key=MAX_PARALLEL_KEY, on_change=_keep_max_parallel,
        help="Experiments beyond this limit wait in the queue. Each experiment "
             "runs in its own worker process.",
    )
    exps = sim_experiments.list_experiments()
    active = [e for e in exps if e["status"] in sim_experiments.ACTIVE_STATUSES]

    counts = {
        status: sum(1 for e in exps if e["status"] == status)
        for status in (sim_experiments.WAITING, sim_experiments.RUNNING,
                       sim_experiments.FINISHED, sim_experiments.FAILED)
    }
    cols = st.columns(4)
    cols[0].metric("Waiting", counts[sim_experiments.WAITING])
    cols[1].metric("Running", counts[sim_experiments.RUNNING])
    cols[2].metric("Finished", counts[sim_experiments.FINISHED])
    cols[3].metric("Failed", counts[sim_experiments.FAILED])

    for exp in active:
        with st.container(border=True, horizontal=True, vertical_alignment="center"):
            st.markdown(_experiment_label(exp))
            st.markdown(_STATUS_MARKUP[exp["status"]])
            if exp["status"] == sim_experiments.RUNNING:
                line = sim_experiments.last_log_line(exp["experiment_id"])
                if line:
                    st.caption(line)
                if st.button(
                    "Stop", key=f"exp_stop_{exp['experiment_id']}",
                    icon=":material/stop_circle:",
                    help="Kill the worker now. The cycles run so far are lost — "
                         "no run record is saved.",
                ):
                    sim_experiments.stop(exp["experiment_id"])
                    st.toast("Experiment stopped", icon=":material/stop_circle:")
                    st.rerun()
            elif st.button(
                "Remove", key=f"exp_rm_{exp['experiment_id']}", icon=":material/close:"
            ):
                sim_experiments.delete_experiment(exp["experiment_id"])
                st.rerun()

    past = [e for e in exps
            if e["status"] in (sim_experiments.FINISHED, sim_experiments.FAILED)]
    if past:
        with st.expander(f"Past experiments ({len(past)})"):
            st.dataframe(
                pd.DataFrame(_past_experiment_rows(past)),
                hide_index=True,
                column_config={
                    "queued": "Queued (UTC)",
                    "agent": "Agent",
                    "model": "Model",
                    "dataset": "Dataset",
                    "days": "Days",
                    "status": "Status",
                    "return_pct": st.column_config.NumberColumn("Return", format="%+.2f%%"),
                    "profit_efficiency": st.column_config.NumberColumn(
                        "Profit eff.", format="percent"),
                    "judge": st.column_config.NumberColumn("Judge", format="%.1f"),
                    "run_id": "Run",
                    "error": "Error",
                },
            )
            if st.button("Clear history", icon=":material/delete_sweep:",
                         help="Drops the experiment records; stored runs are kept."):
                sim_experiments.clear_finished()
                st.rerun()


def _render_pipeline() -> None:
    """The queue, in the Simulate tab. While experiments are active it
    refreshes itself; once idle it renders statically until the next full
    rerun. It shows the scheduler's work, and `_tick_pipeline` does it."""
    auto_refresh = sim_experiments.has_active()
    st.fragment(run_every=2.5 if auto_refresh else None)(_render_pipeline_body)()


def _tick_pipeline_body(auto_refresh: bool) -> None:
    sim_experiments.tick(_max_parallel())
    if auto_refresh and not sim_experiments.has_active():
        st.rerun()  # pipeline just drained -- refresh the whole app once


def _tick_pipeline() -> None:
    """The scheduler's tick, above the tabs and drawing nothing: the tabs only
    run while open (`build_ui`), and a tick that ran only with Simulate open
    would stall a batch the moment anyone went to read a result. Every 2.5 s
    while experiments are active, once a full rerun otherwise."""
    auto_refresh = sim_experiments.has_active()
    st.fragment(run_every=2.5 if auto_refresh else None)(
        lambda: _tick_pipeline_body(auto_refresh)
    )()


def _prior_run_line(record: dict, selected_days: list[str]) -> str:
    summary = record.get("summary") or {}
    judge = record.get("judge") or {}
    run_days = (record.get("config_summary") or {}).get("days") or []
    parts = [
        f"`{record['run_id']}`",
        ", ".join(run_days) or "—",
        f"{summary.get('return_pct', 0):+.2f}%",
    ]
    eff = summary.get("profit_efficiency")
    if eff is not None:
        parts.append(f"eff {eff:.1%}")
    if judge.get("overall_score") is not None:
        parts.append(f"judge {judge['overall_score']}/10")
    line = " · ".join(parts)
    if selected_days and set(run_days) == set(selected_days):
        line += " — :orange[**same trading day(s)**]"
    return line


def _combo_label(combo: tuple[str, str, str, str]) -> str:
    personality, provider, model, dataset = combo
    return (
        f"**{_agent_label(personality)}** · "
        f"{provider}/{model} · {dataset}"
    )


def _render_already_tested(
    combos: list[tuple[str, str, str, str]], days_by_dataset: dict[str, list[str]]
) -> set[tuple[str, str, str, str]]:
    """Flag agent/model/dataset combinations that are already queued or have
    already been tested cleanly, so the same experiment isn't paid for twice.
    Runs whose cycles hit LLM errors don't count as tested -- those are exactly
    the ones worth running again. Returns the cleanly tested combinations."""
    pending: dict[tuple[str, str, str, str], list[dict]] = {}
    for exp in sim_experiments.list_experiments():
        if exp["status"] not in sim_experiments.ACTIVE_STATUSES:
            continue
        config = exp.get("config") or {}
        key = (config.get("personality"), config.get("provider"),
               config.get("model"), exp.get("dataset"))
        pending.setdefault(key, []).append(exp)

    runs = stored_runs()
    queued_lines, tested, tested_lines, degraded_lines = [], set(), [], []
    for combo in combos:
        personality, provider, model, dataset = combo
        if combo in pending:
            statuses = ", ".join(sorted({e["status"] for e in pending[combo]}))
            queued_lines.append(
                f"- {_combo_label(combo)} — {len(pending[combo])} experiment(s): {statuses}"
            )
        prior = sim_results.find_prior_runs(runs, personality, provider, model, dataset)
        clean, degraded = prior["clean"], prior["degraded"]
        if clean:
            tested.add(combo)
            days = days_by_dataset.get(dataset) or []
            runs_text = "\n".join(
                f"    - {_prior_run_line(r, days)}" for r in clean[:5]
            )
            more = f"\n    - …and {len(clean) - 5} more" if len(clean) > 5 else ""
            tested_lines.append(
                f"- {_combo_label(combo)} — {len(clean)} clean run(s)\n{runs_text}{more}"
            )
        elif degraded:
            errors = sum(sim_results.cycle_error_count(r) for r in degraded)
            degraded_lines.append(
                f"- {_combo_label(combo)} — run {len(degraded)} time(s) before, but "
                f"{errors} cycle(s) failed (LLM errors)"
            )

    if queued_lines:
        st.warning(
            f":material/schedule: {len(queued_lines)} combination(s) already in the "
            "pipeline:\n" + "\n".join(queued_lines)
        )
    if tested_lines:
        st.warning(
            f":material/history: {len(tested_lines)} combination(s) have **already been "
            "tested** cleanly — results are in the Results tab. Re-run only if you "
            "changed the prompt or the settings below.\n" + "\n".join(tested_lines)
        )
    if degraded_lines:
        st.info(
            ":material/error_outline: These combinations ran before but hit LLM errors, "
            "so they aren't a clean test:\n" + "\n".join(degraded_lines)
        )
    return tested


def _configured_rule_tickers(personalities: list[str]) -> dict[str, list[str]]:
    """The symbol each selected rule agent's setups currently trade.

    Read out of `st.session_state` rather than from the rendered setups,
    because the dataset scope is drawn *above* them and needs the answer first.
    That is safe here in a way it would not be in a plain script: Streamlit
    reruns the whole page on every widget change, and a widget's stored value
    is already the new one by the time the rerun starts -- so this is the
    current selection, not the previous one. `_render_agent_setups` leans on
    the same property for the signature it shows on a collapsed setup.

    A slot whose instrument widget has never rendered has no stored value; the
    agent's `default_ticker` is what that widget will come up with, so it is
    what this reports.
    """
    tickers: dict[str, list[str]] = {}
    for personality in personalities:
        agent = RULE_AGENTS.get(personality)
        if agent is None:
            continue
        found = []
        for slot in _rule_slots(personality):
            if personality == PEAR_TRADER_KEY:
                # The model's pair, whatever the setup's other settings.
                symbols = list(PEAR_PAIR)
            elif personality == ORCHESTRA_KEY:
                pairs = st.session_state.get(
                    f"sim_rule_{personality}_{slot}_{orchestra_pairs_widget()}"
                )
                symbols = [
                    str(p).partition(":")[0].upper()
                    for p in (default_orchestra_pairs() if pairs is None else pairs)
                ]
            else:
                stored = st.session_state.get(f"sim_rule_{personality}_{slot}_ticker")
                symbols = [str(stored or agent.default_ticker).strip().upper()]
            for symbol in symbols:
                if symbol and symbol not in found:
                    found.append(symbol)
        tickers[personality] = found
    return tickers


def _render_dataset_scope(
    datasets: list, rule_tickers: dict[str, list[str]], has_llm: bool
) -> dict[str, dict]:
    """Per-dataset trading days and symbols -- each selected dataset carries its
    own, since days and symbols differ from dataset to dataset.

    The symbols are chosen for the user rather than by them, because which
    instruments a batch trades is already decided elsewhere on this page:

    * a **rule agent** names its own instrument in its setup and is
      single-symbol by design, so its runs are queued with exactly that symbol
      and there is nothing here to pick. Ticking a symbol never made one of
      those runs trade it, and forgetting to tick the right one made the run
      fail in the engine -- which is the manual step this replaces.
    * an **LLM agent** is handed the whole basket and decides for itself, so
      *which* basket is a real experimental choice and stays editable. It
      defaults to everything the dataset carries.

    With no LLM agent selected the multiselect disappears and the derived
    symbols are shown instead, so the page still says what will be traded.
    """
    traded = sorted({t for tickers in rule_tickers.values() for t in tickers})
    scope: dict[str, dict] = {}
    for ds in datasets:
        with st.container(border=True):
            st.markdown(f"**{ds.name}** — {ds.start} → {ds.end} · tape `{ds.feed}`")
            col_days, col_symbols = st.columns(2)
            day_options = ds.days or []
            days = col_days.multiselect(
                "Trading day(s)", day_options, default=day_options[:1],
                key=f"sim_days_{ds.name}",
            )
            if has_llm:
                symbols = col_symbols.multiselect(
                    "Symbols (LLM basket)", ds.symbols, default=ds.symbols,
                    key=f"sim_syms_{ds.name}",
                    help="The basket handed to the LLM agents, which trade across all "
                         "of it. Rule agents ignore this — each is queued with the one "
                         "symbol its setup names.",
                )
            else:
                # Nothing reads a basket here, so there is no widget to get
                # wrong. What the rule setups name is the whole answer.
                symbols = [s for s in ds.symbols if s in traded]
                with col_symbols:
                    st.markdown("**Symbols**")
                    if symbols:
                        st.markdown(
                            " ".join(f"`{s}`" for s in symbols)
                            + f"<span style='color:{PALETTE['muted']}'> — selected "
                            "automatically from the agent setups below.</span>",
                            unsafe_allow_html=True,
                        )
                    elif not traded:
                        # No agent picked yet. Saying the setups are wrong
                        # would be describing a mistake nobody has made.
                        st.caption(
                            ":material/info: Chosen from the agent setups below — "
                            "pick an agent to fill this in."
                        )
                    else:
                        st.caption(
                            ":material/warning: This dataset carries "
                            f"{', '.join(ds.symbols) or 'nothing'}, none of which "
                            f"the selected setups trade ({', '.join(traded)})."
                        )
            scope[ds.name] = {"days": days, "symbols": symbols}
    return scope


def _render_model_picker() -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Models to test, across providers: returns [(provider, model), …] and the
    API key per selected provider."""
    providers = st.pills(
        "Providers", list(PROVIDERS), selection_mode="multi",
        default=[PROVIDERS[0]], key="sim_providers",
    ) or []
    model_choices: list[tuple[str, str]] = []
    api_keys: dict[str, str] = {}
    for provider in providers:
        with st.container(border=True):
            col_models, col_key = st.columns([2, 1])
            picked = col_models.multiselect(
                f"{provider} models",
                models_for(provider, default=DEFAULT_AGENT_MODELS[provider]),
                default=[DEFAULT_AGENT_MODELS[provider]],
                key=f"sim_models_{provider}",
            )
            api_keys[provider] = col_key.text_input(
                f"{provider} API key", value=_env_key(provider), type="password",
                key=f"sim_key_{provider}",
            )
            model_choices += [(provider, model) for model in picked]
    return model_choices, api_keys


def _rule_combinations(
    rule_setups: dict, dataset_names: list[str]
) -> "tuple[list[tuple], dict[tuple, object]]":
    """(combinations, combination -> the settings that produced it).

    A rule agent has no model dimension, so its own settings stand in for one:
    each setup is queued against each dataset as its own experiment, and lands
    in Results as its own configuration. That is what makes a threshold sweep
    or a two-instrument comparison one batch rather than several trips through
    this tab.

    The combination is keyed on the agent's **signature**, which is what makes
    two setups that sign the same collapse into one experiment rather than
    running the same thing twice. Signature rather than settings on purpose:
    the signature is the identity the whole pipeline uses -- it is the run
    record's `model` field, what `_render_already_tested` matches on and what
    Results groups by -- so two setups sharing one would produce two runs shown
    as a single row whatever this did. Not every field is in it (neither
    agent's carries the closing flatten), so setups can differ on screen and
    still be one configuration; `_render_agent_setups` says so when they do.
    """
    combos: list[tuple] = []
    by_combo: dict[tuple, object] = {}
    for name in dataset_names:
        for personality, configs in rule_setups.items():
            agent = rule_agent(personality)
            for config in configs:
                combo = (personality, RULE_PROVIDER, agent.signature(config), name)
                if combo not in by_combo:
                    combos.append(combo)
                by_combo[combo] = config
    return combos, by_combo


def _experiment_symbols(
    personality: str, rule_settings, basket: list[str]
) -> list[str]:
    """The symbols one queued experiment actually needs.

    A rule agent is single-symbol by design -- its setup names the instrument
    and the engine refuses to build it against any other -- so the run needs
    that symbol and nothing else. Handing it the rest of the basket loaded bars
    no rule would ever read, and made the symbol boxes a manual step whose only
    possible outcomes were "the same run" and "a run that fails in the engine".

    An LLM agent is the opposite: it is told what it is holding and picks
    across it, so the basket *is* the configuration and stays the user's.

    One consequence beyond the tab, worth knowing before comparing numbers:
    `results.summarize_run` takes the oracle ceiling as the *best* round trip
    over every symbol in the market, so a rule run against a seven-symbol
    basket was divided by whichever of the seven moved most -- a ceiling it
    could not have reached, since it only ever traded one of them. Its
    `profit_efficiency` is now measured against its own instrument, which is
    the honest denominator and **not comparable with rule runs stored before
    this change**. Nothing rewrites those records; they are what they were.
    """
    if personality in RULE_AGENTS:
        return rule_agent(personality).symbols(rule_settings)
    return list(basket)


def _rule_agents_missing_ticker(
    rule_setups: dict, datasets_by_name: dict, selected_names: list[str]
) -> list[tuple[str, str, list[str]]]:
    """(agent, symbol, datasets that do not carry it) for every setup that
    cannot be replayed.

    A dataset without the symbol is not a strategy result, it is a run that
    cannot trade, so it is worth catching before the experiments are queued.
    Grouped by *symbol* rather than by agent, because one agent can now be
    queued several times over different instruments and only some of them may
    be missing.

    Checked against what a dataset **carries**, not against what is ticked on
    the page. A rule run is queued with its own symbol whatever the basket
    selection says, so the only thing that can defeat it is the dataset not
    holding those bars -- and that is a download to redo, not a box to tick.
    """
    missing: list[tuple[str, str, list[str]]] = []
    for personality, configs in rule_setups.items():
        agent = rule_agent(personality)
        traded = [t for config in configs for t in agent.symbols(config)]
        for ticker in dict.fromkeys(traded):
            names = [
                name for name in selected_names
                if ticker not in (datasets_by_name[name].symbols or [])
            ]
            if names:
                missing.append((personality, ticker, names))
    return missing


# Which rule-agent setups the Simulate tab is currently holding, per agent:
# ``{personality: [slot_id, ...]}``. A slot is an opaque id that owns one set of
# widget keys, so removing the second of three setups leaves the other two's
# inputs exactly where they were -- which indexing by position would not.
_RULE_SLOTS_KEY = "sim_rule_slots"


def _rule_slots(personality: str) -> list[str]:
    """This agent's setup slots, creating the first one on demand."""
    slots = st.session_state.setdefault(_RULE_SLOTS_KEY, {})
    if not slots.get(personality):
        slots[personality] = [uuid.uuid4().hex[:8]]
    return slots[personality]


def _add_rule_slot(personality: str) -> None:
    _rule_slots(personality).append(uuid.uuid4().hex[:8])


def _drop_rule_slot(personality: str, slot: str) -> None:
    slots = _rule_slots(personality)
    if len(slots) > 1 and slot in slots:
        slots.remove(slot)


def _render_rule_params(
    personalities: list[str], symbols: list[str]
) -> dict[str, list]:
    """Every rule-agent setup this batch will queue, per agent.

    A *list* per agent rather than one configuration, because a rule agent's
    settings are what an LLM agent's model is: the thing under test. One prompt
    applies to every model in the grid, but a rule set does not apply to
    anything -- it *is* the entry -- so sweeping a threshold or comparing two
    instruments should be one batch rather than three trips through this tab.
    Each configuration queues its own experiment per dataset, and lands in
    Results as its own row, since the signature is a function of the settings.

    Flattened across setups on the way out: a setup is one configuration until
    it is swept (`_render_apple_sweep`) and a grid of them after, and nothing
    downstream needs to know which setup a configuration came from.

    `symbols` is every symbol the selected datasets carry, offered to the
    instrument pickers.
    """
    renderers = {
        APPLE_TRADER_KEY: _render_apple_setup,
        ORCHESTRA_KEY: _render_orchestra_setup,
        PEAR_TRADER_KEY: _render_pear_setup,
    }
    return {
        key: _render_agent_setups(key, symbols, renderers[key])
        for key in personalities
        if key in renderers
    }


def _setup_title(signatures: "list[str]") -> str:
    """What a collapsed setup is called: its signature, or how many it stands for.

    A setup is one configuration until it is swept, and then it is a grid --
    and a grid's title cannot be a signature, because it has several. The count
    is the useful thing at that point: which cell is which is a question for
    Results, where each one is its own row.
    """
    if len(signatures) == 1:
        return signatures[0]
    return f"{len(signatures)} configurations"


def _setup_signatures(signatures: "list[str]", show: int = 3) -> str:
    """The signatures under an open setup, truncated -- a 40-cell grid's worth
    of them would bury the controls that produced it."""
    if not signatures:
        return "No configuration — this setup queues nothing."
    shown = " · ".join(f"`{s}`" for s in signatures[:show])
    rest = len(signatures) - show
    return shown + (f" · …and {rest} more" if rest > 0 else "")


def _render_agent_setups(personality: str, symbols: list[str], renderer) -> list:
    """One agent's setups: an editor each, plus add and remove.

    `renderer` hands back a *list* of configurations per setup -- one for a
    plain setup, one per cell for a swept one -- and they are flattened here,
    because a configuration is the unit everything downstream queues, signs and
    groups by.

    The newest setup is the one left open and the older ones collapse to their
    **signature** -- the same string Results groups runs by, so a glance at the
    collapsed titles answers the only question that matters here, which is
    whether these are actually different configurations. A swept setup has no
    single signature, so it collapses to its count instead (`_setup_title`). The
    title shown is the one built on the previous rerun (an expander's label is
    fixed before its body runs); every widget change reruns the page, so it
    trails an edit by nothing a user can perceive.
    """
    slots = _rule_slots(personality)
    agent = rule_agent(personality)
    label = _agent_label(personality)
    st.markdown(f"**{label}** — {len(slots)} setup(s)")
    configs = []
    for index, slot in enumerate(slots):
        prefix = f"sim_rule_{personality}_{slot}"
        title = f"Setup {index + 1}"
        remembered = st.session_state.get(f"{prefix}__signature")
        if remembered and index != len(slots) - 1:
            title += f" — {remembered}"
        with st.expander(title, expanded=index == len(slots) - 1):
            setup = renderer(symbols, prefix)
            configs.extend(setup)
            signatures = [agent.signature(config) for config in setup]
            st.session_state[f"{prefix}__signature"] = _setup_title(signatures)
            with st.container(horizontal=True, vertical_alignment="center"):
                st.button(
                    "Remove this setup", icon=":material/delete:",
                    key=f"{prefix}_remove", disabled=len(slots) == 1,
                    on_click=_drop_rule_slot, args=(personality, slot),
                    help=None if len(slots) > 1
                    else "The last setup cannot be removed — deselect the agent instead.",
                )
                st.caption(_setup_signatures(signatures))
    st.button(
        f"Add another {label} setup", icon=":material/add:",
        key=f"sim_rule_add_{personality}", on_click=_add_rule_slot, args=(personality,),
        help="Queues a second configuration of the same agent over the same "
             "datasets — a threshold sweep, two instruments, or one rule switched "
             "on and off, run side by side and compared in Results.",
    )
    duplicates = len(configs) - len({agent.signature(config) for config in configs})
    if duplicates:
        # Deliberately about the *signature* rather than about the settings:
        # not every field is in it (the closing flatten is not, on either
        # agent), so two setups can differ visibly here and still be one
        # configuration everywhere downstream.
        st.caption(
            f":material/info: {duplicates} setup(s) sign the same as another and will "
            "be queued once. Results identifies a configuration by its signature, so "
            "two runs of one would be a single row — to test them apart, change "
            "something the signature carries (it is shown under each setup)."
        )
    return configs


def _sweep_axes(base: AppleTraderConfig, prefix: str) -> "list[dict]":
    """The axes the user has asked this setup to vary, as `tuning.grid` takes them.

    One control per selected field, and which control depends on what the field
    is. A number gets from/to/step -- the same three boxes ML Lab's Tuning uses,
    so a range means the same thing in both places and `tuning.axis_values`
    decides what it expands to. A rule gets a multiselect of its options, since
    there is no range to walk: "hold the forecast, or move to the extreme" is a
    set, not an interval.

    Each axis says how many values it came to and what the setup above it holds,
    because the single most useful thing to know while building a grid is
    whether the configuration you started from is still in it.
    """
    names = st.multiselect(
        "Vary these settings",
        sim_tuning.axes_for(base.model_key, sim_tuning.SWEEPABLE),
        default=[],
        format_func=sim_tuning.sweep_label,
        # Per rule set (and window): each offers different settings.
        key=f"{prefix}_sweep_axes_{sim_tuning.axes_family(base.model_key)}",
        help="Each one selected multiplies the setup out: every combination of the "
             "values below is queued as its own experiment and lands in Results as "
             "its own configuration. Leave empty to queue this setup as it stands.",
    )
    axes: list[dict] = []
    for name in names:
        choice = sim_tuning.CHOICES.get(name)
        if choice is not None:
            values = st.multiselect(
                choice.label, list(choice.pickable), default=list(choice.pickable),
                format_func=lambda key, c=choice: c.labels.get(key, key),
                key=f"{prefix}_sweep_{name}",
            )
        else:
            values = _sweep_range(name, prefix)
        if not values:
            st.caption(
                f":material/info: {sim_tuning.sweep_label(name)} has no values selected, "
                "so it is not varied."
            )
            continue
        axes.append({"name": name, "values": values})
        st.caption(
            f"{len(values)} value(s): "
            + ", ".join(sim_tuning.value_label(name, v) for v in values)
            + f" — this setup has {sim_tuning.value_label(name, getattr(base, name))}."
        )
    return axes


def _sweep_range(name: str, prefix: str) -> list:
    """One numeric axis's values from a from/to/step row, or [] if it is invalid.

    The reason it can be invalid at all -- rather than clamped into something
    that runs -- is that a backwards range is a typo and a silently corrected
    typo queues the wrong grid. `tuning.axis_values` raises and the message it
    raises with is the one shown.
    """
    tunable = sim_tuning.TUNABLES[name]
    cast = int if tunable.integer else float
    start0, stop0, step0 = tunable.default_range
    bounds = dict(
        min_value=cast(tunable.minimum), max_value=cast(tunable.maximum),
        step=cast(tunable.step), format=tunable.fmt,
    )
    col_from, col_to, col_step = st.columns(3)
    start = col_from.number_input(
        f"{tunable.label}: from", value=cast(start0),
        key=f"{prefix}_sweep_{name}_from", **bounds
    )
    stop = col_to.number_input(
        "to", value=cast(stop0), key=f"{prefix}_sweep_{name}_to", **bounds
    )
    step = col_step.number_input(
        "step", min_value=cast(tunable.step), max_value=cast(tunable.maximum),
        value=cast(step0), step=cast(tunable.step), format=tunable.fmt,
        key=f"{prefix}_sweep_{name}_step",
    )
    try:
        return sim_tuning.axis_values(name, start, stop, step)
    except ValueError as exc:
        st.error(f":material/error: {exc}")
        return []


def _render_apple_sweep(
    base: AppleTraderConfig, prefix: str
) -> "list[AppleTraderConfig]":
    """One Apple Trader setup expanded over the settings it is asked to vary.

    The setup form above supplies the configuration every combination starts
    from; this crosses it with the axes and hands back one config per cell, each
    of which the tab queues as its own experiment against every selected
    dataset. With nothing varied it is the base configuration alone, which is
    what a setup was before this existed.

    Three things a grid does that a single setup cannot, all reported rather
    than absorbed: a cell can be refused outright (`AppleTraderConfig` says
    why), several cells can collapse into one configuration because the run
    signature does not separate them, and the whole thing can be far larger
    than anyone meant. `tuning.expand` decides the first two; the size guard is
    here because it is a statement about the queue rather than about the grid,
    and it is measured on the grid rather than on what survives it -- a refusal
    has to be cheaper than the thing it refuses.
    """
    axes = _sweep_axes(base, prefix)
    if not axes:
        return [base]

    # Counted before it is built: the guard exists to stop a grid nobody meant,
    # and building one to measure it is the thing being guarded against.
    cells = sim_tuning.cell_count(axes)
    if cells > sim_tuning.MAX_SWEEP_CONFIGS:
        st.error(
            f":material/error: {cells} combinations is over the "
            f"{sim_tuning.MAX_SWEEP_CONFIGS} a single setup may queue — each one is its "
            "own worker process, its own run record and its own row in Results, not a "
            "cell in a heatmap. **This setup is queued as the base configuration alone** "
            "until the grid is narrowed; drop an axis or widen a step. To sweep a "
            "numeric pair this finely, use ML Lab's Tuning tab."
        )
        return [base]

    configs, refused = sim_tuning.expand(base, axes)
    for overrides, reason in refused[:3]:
        st.caption(
            ":material/block: not a strategy, so it is not queued — "
            + ", ".join(
                f"{sim_tuning.sweep_label(n)} {sim_tuning.value_label(n, v)}"
                for n, v in overrides.items()
            )
            + f": {reason}"
        )
    if len(refused) > 3:
        st.caption(f":material/block: …and {len(refused) - 3} more refused combination(s).")

    collapsed = cells - len(configs) - len(refused)
    if collapsed > 0:
        # The same fact `_render_agent_setups` reports across setups: Results
        # identifies a configuration by its signature, and a field switched off
        # by another (a take fraction with the momentum take at 0) is not in it.
        st.caption(
            f":material/merge: {collapsed} combination(s) sign the same as another and "
            "are queued once — a setting the signature does not carry was varied while "
            "something else had switched it off."
        )
    st.caption(
        f":material/grid_view: **{' × '.join(str(len(a['values'])) for a in axes)} = "
        f"{cells} combination(s)** → {len(configs)} configuration(s), each queued "
        "against every selected dataset."
    )
    return configs


def _render_apple_setup(
    symbols: list[str], prefix: str
) -> "list[AppleTraderConfig]":
    """One Apple Trader entry in the Simulate tab: a base configuration and the
    grid it is swept over.

    Split from `render_apple_params` because ML Lab's Tuning tab renders that same
    form as the base of its own grid and must keep getting one configuration
    back; a sweep inside a sweep is not a thing.
    """
    return _render_apple_sweep(render_apple_params(symbols, prefix), prefix)


def _render_pear_setup(symbols: list[str], prefix: str) -> list:
    """One Pear Trader setup in the Simulate tab: the live form's settings.
    Not swept: a few setups side by side are the comparison worth making on
    three numbers."""
    missing = [t for t in PEAR_PAIR if t not in symbols]
    if missing:
        st.caption(
            f":material/warning: Pear Trader trades {' and '.join(PEAR_PAIR)}; the selected "
            f"datasets carry no {', '.join(missing)}."
        )
    config = pear_trader_ui.params(f"{prefix}_")
    return [] if config is None else [config]


def _render_orchestra_setup(symbols: list[str], prefix: str) -> list:
    """One Orchestra setup in the Simulate tab: its pairs, each pair's own
    numbers and the rules they share -- the live form's, under SimLab's copy.
    Not swept: an Orchestra is compared against its pairs' Apple Trader runs and
    other Orchestras as whole configurations, each its own setup."""
    fields = dict(APPLE_TRADER_COPY)
    fields["help"] = {
        **fields.get("help", {}),
        "pairs": (
            "Orchestra watches (ticker, model) pairs. Day-range pairs "
            "rest levels under their 9:35 forecast, GoodMoments pairs "
            "(GoodMoments and the hybrid on it) buy on their edge, Next2h pairs on "
            "their two-hour room up against room down. A HiLo Next pair is a day-range pair "
            "whose buys also need Next2h's entry. Every pair's symbol "
            "must be in the datasets. The order is the tie-break when two buys fill on one "
            "bar. Each Orchestra setup is one row in Results; compare it with Apple Trader "
            "setups on the same pairs."
        ),
        "mode": (
            "**Race** — the first pair whose buy fills takes the whole cash and trades "
            "alone until it is flat. **Split** — every pair trades at once on its own "
            "share of the budget (Budget %); the budget is the ledger's worth at each "
            "session's first bar, so it compounds day to day. A split of one pair at "
            "100% replays exactly as Apple Trader."
        ),
        "pair_stop_gain_fraction": (
            "Per pair: the stop as a share of the pair's predicted gain (`buy − sell`) under "
            "the fill (0 = off), starting from the stop tuned with its levels. Pairs that "
            "differ sign it on each pair (`/stop0.5G`) rather than once with the shared rules."
        ),
        "pair_confirmation_bars": (
            "Per pair: the momentum confirmation period in bars (0 = off, and the momentum "
            "take with it), starting from the pair's base configuration. Pairs that differ "
            "sign it on each pair (`/conf3b`) rather than once with the shared rules."
        ),
        "pair_gate_next2h_rr": (
            "Per HiLo Next pair, in place of the momentum confirmation: the room up Next2h has to "
            "forecast before a buy at the level, as a multiple of the room down. Starts from the "
            "pair's current configuration, else Next2h's on the symbol. Signed on each pair "
            "(`/rr0.9`)."
        ),
        "pair_gate_next2h_only": (
            "Per HiLo Next pair: no buy level — it buys at market on any bar where Next2h's entry "
            "passes and the price is under its sell level. The buy distance then only sizes its "
            "stop. Signed on the pair (`/rr0.9/anyprice`)."
        ),
        "pair_gm_confirm_bars": (
            "Per pair: GoodMoments' momentum confirmation in bars (0 = off) — the buy waits "
            "for momentum, and a reached take is held while it is positive."
        ),
        "min_win_k": (
            "One circuit breaker for every day-range pair: after a trade closes for no more "
            "than this many × {unit} a share, that pair buys nothing else that session; the "
            "others keep trading. At or over a pair's `buy − sell`, every trade stands that "
            "pair down. Signed on each pair as `/mw`."
        ),
        "min_win_on": (
            "Unticked, the pairs are replayed with no circuit breaker: the levels re-arm "
            "after every trade."
        ),
        "pair_budget_pct": (
            "Split only: this pair's share of each session's budget, in percent. "
            "Together at most 100; the rest stays in cash. Position size is then a "
            "share of the pair's own cash."
        ),
        "pair_gm_enter": (
            "Per pair: the edge a buy needs (the model's probability of a +0.2 ADR rise "
            "minus the time-and-volatility model's). The tuning axis worth sweeping first."
        ),
        "pair_gm_take_k": (
            "Per pair: the take in ADRs over the fill (0 = off). With a pair whose own "
            "configuration has the take follow the volatility curve, this is the take at the "
            "most volatile minute; its quietest-minute take is kept, or cut to this."
        ),
        "pair_gm_stop_k": (
            "Per pair: the stop in ADRs under the fill (0 = off). It pauses that pair's buys "
            "for 15 bars; it never stops the replay's other pairs."
        ),
        "pair_hybrid_buy_k": (
            "The hybrid only (HighLow + GoodMoments): after the "
            "opening window a buy also needs the close at or under the voting model's buy "
            "level, this × its unit under the predicted high."
        ),
        "pair_next2h_rr": (
            "Per pair: the room up a buy needs as a multiple of the room down. Starts from "
            "the pair's base, else its stock's shipped rule. The tuning axis worth sweeping "
            "first."
        ),
        "pair_next2h_take_k": (
            "Per pair: the take as a share of the room up over the decision bar's close "
            "(0 = off)."
        ),
        "pair_next2h_stop_k": (
            "Per pair: the stop in rooms down under the decision bar's close (0 = off). It "
            "sells only once the buy condition is off, and stands nothing down."
        ),
        "pair_next2h_adr_stop_k": (
            "Per pair: the stop loss in ADRs under the fill (0 = off). It sells even while the "
            "bar would still buy, and the pair then buys nothing for 15 bars. Signed `sl=0.5A`."
        ),
        "pair_next2h_hold_minutes": (
            "Per pair: sold this many minutes after the decision if neither the take nor the "
            "stop came."
        ),
    }
    fields["sections"] = {
        **fields.get("sections", {}),
        "signal_pairs": (
            "The GoodMoments pairs: each replays on its own configuration (its base, else "
            "the shipped defaults) with the entry, take, stop and momentum confirmation set "
            "here — and on a hybrid its voting model's buy distance. The position size, the time limit, "
            "the days off and the negative-gamma rule are Orchestra's. A race of one GoodMoments pair replays exactly as Apple Trader on it."
        ),
        "room_pairs": (
            "The Next2h pairs: each replays on its own configuration (its base, else "
            "its stock's shipped rule) with the entry ratio, take, stop and clock set here. "
            "The position size, the days off, the negative-gamma rule and the SPY breakers are "
            "Orchestra's; the time limit is not read. A race of one Next2h pair replays "
            "exactly as Apple Trader on it."
        ),
        "selection": (
            "Replays Orchestra's 09:34 pick of the day's candidates from what the "
            "morning knew: each symbol's **cached** pre-market briefing (written as of "
            "09:25 that day), its earnings calendar and its opening gap. A replay never "
            "writes a briefing — an LLM's answer is not reproducible — so a day without "
            "one is picked without its bias. Brief the missing days below first."
        ),
    }
    race = apple_trader_ui.orchestra_params(
        symbols, apple_trader_ui.FormCopy(prefix=prefix, **fields),
        # The default first, cached or not, so a setup names the briefings it
        # will read once they are written; then whatever else is cached.
        briefing_choices=[sim_session.DEFAULT_BRIEFING] + [
            pm for pm in sim_session.cached_briefing_models() if pm != sim_session.DEFAULT_BRIEFING
        ],
    )
    if race is not None and race.selection is not None:
        _render_briefing_coverage(race, prefix)
    return [race] if race is not None else []


def _selected_days() -> "dict[str, list[str]]":
    """{feed: [day, ...]} over the datasets and days the Simulate tab has picked."""
    days: "dict[str, list[str]]" = {}
    for name in st.session_state.get("sim_datasets") or []:
        ds = sim_data.get_dataset(name)
        if ds is None:
            continue
        for day in st.session_state.get(f"sim_days_{name}") or (ds.days or [])[:1]:
            bucket = days.setdefault(ds.feed, [])
            if str(day) not in bucket:
                bucket.append(str(day))
    return days


def _render_briefing_coverage(race, prefix: str) -> None:
    """How many of the briefings this setup's replays will read are cached, and
    a button to write the missing ones -- an LLM call per symbol and day, made
    only when asked for."""
    selection = race.selection
    provider, model = selection.briefing_provider, selection.briefing_model
    if not (provider and model):
        return
    days_by_feed = _selected_days()
    days = sorted({d for ds in days_by_feed.values() for d in ds})
    if not days:
        return
    cached, missing = sim_session.briefing_coverage(race.tickers, days, provider, model)
    total = cached + len(missing)
    if not missing:
        st.caption(
            f":material/check_circle: All {total} briefings these replays read are cached "
            f"({provider} / {model})."
        )
        return
    st.caption(
        f":material/info: {cached} of {total} briefings these replays read are cached "
        f"({provider} / {model}); the other {len(missing)} days are picked without a "
        "bias: " + ", ".join(f"{sym} {day}" for sym, day in missing[:8])
        + (" …" if len(missing) > 8 else "")
    )
    api_key = _env_key(provider)
    if st.button(
        f"Brief the {len(missing)} missing session(s) with {provider} / {model}",
        key=f"{prefix}_brief_missing",
        disabled=not api_key,
        help=(
            "One LLM call per symbol and day, as of 09:25 that day, cached and read by "
            "every replay from then on."
            if api_key else f"{ENV_KEYS.get(provider, provider)} is not set."
        ),
    ):
        errors: "dict[str, str]" = {}
        with st.spinner(f"Briefing {len(missing)} session(s)…"):
            for symbol in sorted({sym for sym, _ in missing}):
                want = {
                    feed: [d for d in ds if (symbol, d) in set(missing)]
                    for feed, ds in days_by_feed.items()
                }
                _, failed = sim_session.session_biases(
                    symbol, {f: d for f, d in want.items() if d}, provider, model, api_key,
                    os.getenv("ALPACA_API_KEY", ""), os.getenv("ALPACA_SECRET", ""),
                )
                errors.update({f"{symbol} {day}": err for day, err in failed.items()})
        if errors:
            st.warning("Not briefed: " + "; ".join(f"{k}: {v}" for k, v in errors.items()))
        st.rerun()


def render_simulate_tab() -> None:
    _render_pipeline()
    st.divider()
    datasets = sim_data.list_datasets()
    if not datasets:
        st.info("Download a dataset first (Datasets tab).")
        return

    agent_note(
        "Pick several agents, models, and datasets — every combination is queued as "
        "its own experiment. A rule-based agent has no model to vary, so its "
        "**setups** take that place: add it as many times as you have "
        "configurations to compare, and each one is queued against every dataset. "
        "Apple Trader can also **vary settings inside one setup** — pick the levels, "
        "the exits or the forecast rules to sweep and the setup multiplies out into "
        "one experiment per combination."
    )
    names = [d.name for d in datasets]
    selected_names = st.multiselect(
        "Datasets", names, default=names[:1], key="sim_datasets"
    )
    by_name = {d.name: d for d in datasets}
    # The agent selection is read before it is drawn: the dataset scope below
    # derives its symbols from what the agents trade, and it is rendered first.
    # Streamlit hands a widget's stored value back already updated at the top of
    # the rerun a change causes, so this is the current selection.
    chosen = st.session_state.get("sim_agents")
    prior = list(chosen) if chosen is not None else _testable_agents()[:1]
    rule_tickers = _configured_rule_tickers(
        [p for p in prior if not sim_prompts.has_prompt(p)]
    )
    dataset_scope = _render_dataset_scope(
        [by_name[name] for name in selected_names],
        rule_tickers,
        has_llm=any(sim_prompts.has_prompt(p) for p in prior),
    )
    personalities = st.multiselect(
        "Agents", _testable_agents(),
        default=_testable_agents()[:1],
        format_func=_agent_label,
        key="sim_agents",
    )
    llm_personalities = [p for p in personalities if sim_prompts.has_prompt(p)]
    rule_personalities = [p for p in personalities if not sim_prompts.has_prompt(p)]
    # Every symbol the selected datasets *carry*, not what is ticked: this only
    # annotates the instrument pickers, and a rule agent's own symbol is no
    # longer gated by a tick, so narrowing it to the selection would mark
    # perfectly replayable instruments as unavailable.
    dataset_symbols = sorted(
        {symbol for name in selected_names for symbol in (by_name[name].symbols or [])}
    )
    rule_setups = _render_rule_params(rule_personalities, dataset_symbols)
    # The model picker only sizes the LLM grid: a rule agent runs the same
    # way whatever is selected there, so it is queued once per dataset instead.
    model_choices, api_keys = (
        _render_model_picker() if llm_personalities else ([], {})
    )

    with st.expander("Simulation settings"):
        col_cash, col_max = st.columns(2)
        starting_cash = col_cash.number_input(
            "Starting cash", value=100_000.0, step=10_000.0, key="sim_starting_cash")
        max_cycles = col_max.number_input(
            "Max LLM cycles per day", value=40, min_value=1, max_value=200,
            key="sim_max_cycles",
            help="There is no cycle timer: as live, the agent runs again only when an "
                 "alert, a tactic, news or its own check-in (wake_in_minutes) wakes it. "
                 "This caps how many such wakes one simulated day may spend on the LLM.",
        )
        run_judge = st.checkbox(
            "Judge the run with an LLM after the simulation", value=True, key="sim_run_judge",
            help="Grades every entry on the information available at entry time, plus an "
                 "overall strategy-adherence review.",
        )
        if run_judge and rule_personalities:
            agent_note(
                ":material/gavel: "
                + ", ".join(_agent_label(p) for p in rule_personalities)
                + (" are" if len(rule_personalities) > 1 else " is")
                + " never judged — they state no reasoning of their own, so profit, "
                "profit efficiency and the oracle ceiling are the whole scorecard."
            )
        # Judging with the agent's own model is per-combination; a single
        # explicit judge is shared by every experiment in the grid.
        judge_override = run_judge and bool(llm_personalities) and st.checkbox(
            "Judge with a different LLM than the agent", value=False, key="sim_judge_override",
            help="By default each agent's own provider/model grades its run. Pick a "
                 "separate judge to avoid an agent marking its own homework.",
        )
        judge_provider = judge_model = judge_api_key = None
        if judge_override:
            col_jprov, col_jmodel, col_jkey = st.columns(3)
            judge_provider = col_jprov.selectbox(
                "Judge provider", list(PROVIDERS), key="sim_judge_provider")
            # Per provider, as before they had keys: another provider's
            # models and key open on its own defaults.
            judge_model = col_jmodel.selectbox(
                "Judge model",
                models_for(judge_provider, default=DEFAULT_AGENT_MODELS[judge_provider]),
                key=f"sim_judge_model_{judge_provider}",
            )
            judge_api_key = col_jkey.text_input(
                "Judge API key", value=_env_key(judge_provider), type="password",
                key=f"sim_judge_key_{judge_provider}",
            )

    # One combination per (agent, model, dataset) for the LLM agents; a rule
    # agent has no model dimension, so its own rule set stands in for one.
    rule_combos, rule_by_combo = _rule_combinations(rule_setups, selected_names)
    combos = [
        (personality, provider, model, name)
        for name in selected_names
        for personality in llm_personalities
        for provider, model in model_choices
    ] + rule_combos
    days_by_dataset = {name: scope["days"] for name, scope in dataset_scope.items()}
    tested = _render_already_tested(combos, days_by_dataset)
    skip_tested = bool(tested) and st.checkbox(
        f"Skip the {len(tested)} combination(s) already tested cleanly", value=True,
        key="sim_skip_tested",
        help="Uncheck to run them again anyway — e.g. after editing a prompt.",
    )

    overridden = [p for p in personalities if sim_prompts.has_override(p)]
    if overridden:
        labels = ", ".join(_agent_label(p) for p in overridden)
        st.caption(f":material/edit: Runs with a **modified** prompt (Agents tab): {labels}.")
    missing_ticker = _rule_agents_missing_ticker(rule_setups, by_name, selected_names)
    for personality, ticker, names_missing in missing_ticker:
        st.error(
            f":material/error: {_agent_label(personality)} has a setup trading "
            f"{ticker}, which is not in: {', '.join(names_missing)}. Download that "
            "symbol into the dataset, or point the setup at another instrument."
        )
    st.caption(
        ":material/monitoring: Langfuse export: "
        + ("enabled — cycles are traced and run scores registered." if obs.is_enabled()
           else "disabled (set LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY to enable).")
    )

    to_queue = [c for c in combos if not (skip_tested and c in tested)]
    with st.container(horizontal=True, vertical_alignment="center"):
        run = st.button(
            f"Run {len(to_queue)} experiment(s)", icon=":material/play_arrow:",
            type="primary", disabled=not to_queue,
            help="Adds every combination to the pipeline; each starts as soon "
                 "as a worker slot is free.",
        )
        if combos:
            parts = []
            if llm_personalities:
                parts.append(
                    f"{len(llm_personalities)} LLM agent(s) × {len(model_choices)} model(s)"
                )
            if rule_personalities:
                # Configurations rather than setups: one Apple Trader setup with
                # a sweep on it is several, and the multiplication below only
                # adds up if this is what it counts.
                configured = sum(len(rule_setups.get(p, [])) for p in rule_personalities)
                parts.append(
                    f"{configured} rule-based configuration(s) "
                    f"over {len(rule_personalities)} agent(s)"
                )
            st.caption(
                f"({' + '.join(parts)}) × {len(selected_names)} dataset(s) = "
                f"{len(combos)} combination(s)"
                + (f", {len(combos) - len(to_queue)} skipped" if skip_tested else "")
            )
        elif personalities and not llm_personalities:
            st.caption("Pick at least one dataset.")
        else:
            st.caption("Pick at least one dataset, agent, and model.")

    if run:
        # Symbols only have to be non-empty where something reads them: an LLM
        # run is handed the basket, a rule run brings its own symbol and
        # `missing_ticker` above is what catches a dataset that cannot serve it.
        empty = [
            name for name in selected_names
            if not dataset_scope[name]["days"]
            or (llm_personalities and not dataset_scope[name]["symbols"])
        ]
        missing_keys = sorted({provider for provider, _ in model_choices
                               if not api_keys.get(provider)})
        if empty:
            st.error(
                (
                    "Pick at least one trading day and one symbol for: "
                    if llm_personalities
                    else "Pick at least one trading day for: "
                )
                + ", ".join(empty)
            )
        elif missing_ticker:
            personality, ticker, names_missing = missing_ticker[0]
            st.error(
                f"{', '.join(names_missing)} does not carry {ticker}. Download it "
                f"into the dataset, or change the {_agent_label(personality)} setup "
                "that trades it."
            )
        elif missing_keys:
            st.error(f"An API key is required for: {', '.join(missing_keys)}.")
        elif run_judge and judge_override and not judge_api_key:
            st.error(f"An API key for the judge provider ({judge_provider}) is required.")
        else:
            for personality, provider, model, name in to_queue:
                scope = dataset_scope[name]
                rule_based = personality in rule_personalities
                rule_settings = (
                    rule_by_combo[(personality, provider, model, name)]
                    if rule_based else None
                )
                sim_experiments.submit(name, {
                    "personality": personality,
                    "provider": provider,
                    "model": model,
                    "api_key": "" if rule_based else api_keys[provider],
                    "symbols": _experiment_symbols(
                        personality, rule_settings, scope["symbols"]
                    ),
                    "days": scope["days"],
                    "starting_cash": float(starting_cash),
                    "max_cycles_per_day": int(max_cycles),
                    "feed": by_name[name].feed,
                    "system_prompt_override": sim_prompts.get_override(personality),
                    "rule_config": (
                        rule_agent(personality).to_record(rule_settings)
                        if rule_based else None
                    ),
                    # A rule agent is never judged: no reasoning of its own to
                    # grade, so the profit metrics are the whole scorecard.
                    "run_judge": bool(run_judge) and not rule_based,
                    "judge_provider": judge_provider or provider,
                    "judge_model": judge_model or model,
                    "judge_api_key": judge_api_key or api_keys.get(provider, ""),
                })
            sim_experiments.tick(_max_parallel())
            st.toast(f"{len(to_queue)} experiment(s) queued",
                     icon=":material/rocket_launch:")
            st.rerun()


# ---------------------------------------------------------------------------
# Tabs — insights (aggregates) and results (one run at a time)
# ---------------------------------------------------------------------------

# Agent first and by default: it is the thing under test. "Model" covers both
# the LLM behind a personality and the rule set behind the rule-based agent --
# both are what varies while agent and dataset are held fixed. "Instrument" is
# the symbol a run traded, which is a dimension in its own right here: the same
# rule set over AAPL and over INTC is two configurations, and whether a result
# is the strategy or the tape is exactly what comparing them answers.
# "LLM / rules" is what used to be called "Model". It was renamed when "ML
# model" arrived beside it: the old name covered the LLM behind a personality
# *and* the rule set behind a rule agent, which is a different axis entirely
# from which saved artifact out of `Code/Models` produced the decisions, and
# two adjacent buttons both reading "Model" would have made the page unusable.
_BREAKDOWN_DIMENSIONS = {
    "Agent": "agent", "LLM / rules": "model", "Dataset": "dataset",
    "Instrument": "instrument", "ML model": "ml_model",
}


def _ml_model_label(key: str) -> str:
    """One ML-model breakdown row, named for a reader rather than for the store.

    Three shapes, because `results.ml_model_key` produces three: a provider for
    an LLM run, an `apple_models` key for a rule run, and the sentinel for a
    rule run that names none. Model names come from the registry, so renaming a
    model there moves the row label with it.

    The names are shortened to what identifies the model -- the breakdown table
    does not wrap.
    """
    if key.startswith(sim_results.LLM_MODEL_PREFIX):
        return f"{key[len(sim_results.LLM_MODEL_PREFIX):]} (LLM)"
    if not key or key == sim_results.UNKNOWN_INSTRUMENT:
        return key or sim_results.UNKNOWN_INSTRUMENT
    # Membership, not `apple_models.get`: that deliberately falls back to the
    # default model for an unknown key so a stored run still replays, which
    # here would print a real model's name over a key that is not one. A key
    # this does not recognise is shown as itself.
    model = apple_models.MODELS.get(key)
    if model is None:
        return key
    label = model.label
    for cut in (" (", " →"):
        label = label.split(cut)[0]
    return label.strip() or key

# Ranking metrics for the top-runs cards, mapped to their `summary` keys.
# "Return" rather than "Best return": which end of the ranking is shown is a
# separate control now, and a label claiming "best" while the worst three are
# on screen would be the one thing on the card that lies.
_TOP_RUN_METRICS = {"Return": "return_pct", "Profit efficiency": "profit_efficiency"}
# Which end of that ranking the cards show.
_TOP_RUN_BEST = "Best"
_TOP_RUN_WORST = "Worst"


# The breakdown table is hand-rolled HTML rather than st.dataframe: only a real
# `title` attribute gives the best-return cell a hover tooltip naming the run
# behind it (st.column_config's `help` only tooltips the column header).
_BREAKDOWN_CSS = f"""
<style>
table.simlab-breakdown {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
table.simlab-breakdown th, table.simlab-breakdown td {{
    padding: 0.4rem 0.6rem; text-align: right; white-space: nowrap;
    border-bottom: 1px solid rgba(128, 128, 128, 0.25);
}}
table.simlab-breakdown th {{ font-weight: 600; opacity: 0.75; }}
table.simlab-breakdown th:first-child, table.simlab-breakdown td:first-child {{ text-align: left; }}
table.simlab-breakdown th[title] {{ cursor: help; text-decoration: underline dotted; }}
table.simlab-breakdown .best {{ cursor: help; text-decoration: underline dotted; }}
table.simlab-breakdown .up {{ color: {PALETTE["up"]}; }}
table.simlab-breakdown .down {{ color: {PALETTE["down"]}; }}
table.simlab-breakdown .none {{ opacity: 0.45; }}
</style>
"""


def _best_run_tooltip(best: "dict | None") -> str:
    """Which model / agent / dataset produced a group's best return."""
    if not best:
        return ""
    provider, model = best.get("provider"), best.get("model")
    lines = [
        f"Model: {'/'.join(p for p in (provider, model) if p) or '?'}",
        "Agent: " + _agent_label(best.get("personality")),
        f"Dataset: {best.get('dataset') or '(no dataset)'}",
        # Named here for the same reason the other three are: in a breakdown
        # along any one dimension the rest are invisible, and which symbol
        # produced a number is not a detail on this page.
        f"Instrument: {best.get('instrument') or '?'}",
        "ML model: " + _ml_model_label(best.get("ml_model") or ""),
    ]
    if best.get("run_id"):
        lines.append(f"Run: {best['run_id']}")
    return "\n".join(lines)


def _render_breakdown_table(rows: list[dict], dim_label: str) -> None:
    headers = [
        (dim_label, ""),
        ("Runs", ""),
        ("Avg return", ""),
        ("Best return", "Best single run in this group — hover the value for its "
                        "model, agent, and dataset."),
        ("Avg profit efficiency",
         "Session return ÷ oracle best-round-trip ceiling, averaged over runs."),
        ("Avg judge score", "LLM judge overall score (0–10), averaged over judged runs."),
    ]
    head = "".join(
        f'<th title="{escape(help_text, quote=True)}">{escape(label)}</th>'
        if help_text else f"<th>{escape(label)}</th>"
        for label, help_text in headers
    )
    missing = '<span class="none">—</span>'

    def _pct(value: "float | None") -> str:
        if value is None:
            return missing
        return f'<span class="{"up" if value >= 0 else "down"}">{value:+.2f}%</span>'

    body = []
    for row in rows:
        best = _pct(row["best_return_pct"])
        tooltip = _best_run_tooltip(row.get("best_run"))
        if tooltip and row["best_return_pct"] is not None:
            # &#10; keeps the tooltip multi-line without a raw newline inside the
            # attribute, which markdown would treat as a block break.
            title = escape(tooltip, quote=True).replace("\n", "&#10;")
            best = f'<span class="best" title="{title}">{best}</span>'
        efficiency = row["avg_profit_efficiency"]
        score = row["avg_judge_score"]
        body.append(
            "<tr>"
            f"<td>{escape(str(row['group']))}</td>"
            f"<td>{row['runs']}</td>"
            f"<td>{_pct(row['avg_return_pct'])}</td>"
            f"<td>{best}</td>"
            f"<td>{f'{efficiency:.1%}' if efficiency is not None else missing}</td>"
            f"<td>{f'{score:.1f}' if score is not None else missing}</td>"
            "</tr>"
        )
    st.markdown(
        _BREAKDOWN_CSS
        + f'<table class="simlab-breakdown"><thead><tr>{head}</tr></thead>'
        + f"<tbody>{''.join(body)}</tbody></table>",
        unsafe_allow_html=True,
    )
    agent_note("Hover a best return to see the run behind it.")


def _breakdown_bar(labels: list[str], values: list[float], title: str, color: str,
                   tickformat: "str | None" = None) -> go.Figure:
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=color))
    fig = chart_layout(fig, height=320)
    fig.update_layout(title=title, showlegend=False)
    if tickformat:
        fig.update_yaxes(tickformat=tickformat)
    return fig


# The filters, in the order they are laid out, each as
# (filter_options key / filter_runs keyword, label, placeholder, label maker).
#
# The five match the five breakdown dimensions one for one, and deliberately
# use the same names: a filter and the table row it narrows to should not be
# called different things. "LLM / rules" is what the filter used to call
# "Models" -- renamed for the same reason the breakdown control was, since
# "Models" sitting next to "ML model" reads as the same axis twice and is not.
#
# There is no strategy filter: a strategy is not a stored dimension of a run.
# Which one an Apple Trader run used *is* the model it names, so the ML model
# filter already selects it, and adding a control that only restates another
# would give the page a knob that never narrows anything on its own.
_RUN_FILTERS: "tuple[tuple[str, str, str, object], ...]" = (
    ("datasets", "Datasets", "All datasets", None),
    ("agents", "Agents", "All agents", _agent_label),
    ("instruments", "Instruments", "All instruments", None),
    ("ml_models", "ML models", "All ML models", _ml_model_label),
    # No shortening here, unlike the top-run cards: a rule agent's whole rule
    # set is its model string, and two sets can agree for a hundred characters
    # before they differ. An abbreviated option list would offer the reader two
    # identical-looking choices that are not the same runs.
    ("models", "LLM / rules", "All models", None),
)


def _render_run_filters(runs: list[dict], key_prefix: str) -> list[dict]:
    """Dataset / agent / instrument / ML model / LLM filters over the stored
    runs. Selecting nothing in a filter leaves that dimension unrestricted, so
    the default view is all runs, and the dimensions combine with AND.
    Everything below (breakdown, charts, run picker) works off the result.
    Insights and Results each render their own copy -- hence the key prefix --
    so filtering one tab doesn't silently reshape the other.

    Options are the values actually present in the stored runs, so a filter
    never offers a choice that would empty the page on its own. They are stored
    keys rendered through the breakdown's own labellers, which is what lets a
    renamed agent or model move an option without stranding a stored run.
    """
    options = sim_results.filter_options(runs)
    selections: dict[str, list[str]] = {}
    # Three then two rather than one row of five: a multiselect a fifth of the
    # page wide truncates its own chips.
    columns = list(st.columns(3)) + list(st.columns(2))
    for column, (dimension, label, placeholder, label_of) in zip(columns, _RUN_FILTERS):
        selections[dimension] = column.multiselect(
            label, options[dimension], key=f"{key_prefix}_filter_{dimension}",
            placeholder=placeholder,
            **({"format_func": label_of} if label_of else {}),
        )
    filtered = sim_results.filter_runs(runs, **selections)
    if any(selections.values()):
        st.caption(f"Showing {len(filtered)} of {len(runs)} runs.")
    return filtered


def _short_model(key: str, limit: int = 46) -> str:
    """Rule agents encode their entire rule set in the model string, which would
    otherwise stretch one card far past the others. The full string is still in
    the breakdown table and on the run itself."""
    return key if len(key) <= limit else key[: limit - 1].rstrip() + "…"


def _open_run_in_results(run_id: str) -> None:
    """Point the Results tab at `run_id` and switch to it.

    A callback rather than a branch after the button, for two reasons that both
    come down to *when* it runs. The active tab lives in the tab widget's own
    session-state key, and Streamlit refuses a write to a widget's key once that
    widget has been instantiated -- which, by the time a card inside a tab is
    drawn, it has. `on_click` runs before the script re-executes, while the key
    is still writable.

    The filters are cleared for the same reason they exist: Results keeps its
    own set, separate from Insights', so a run Insights can see may be one
    Results has filtered out -- and its picker would then quietly open a
    different run. Clearing them is the reading of "open this run" that cannot
    be wrong.
    """
    st.session_state["last_run_id"] = run_id
    for dimension, *_ in _RUN_FILTERS:
        st.session_state[f"results_filter_{dimension}"] = []
    st.session_state[TAB_STATE_KEY] = TAB_RESULTS


def _render_top_runs(runs: list[dict]) -> None:
    """The three best -- or worst -- single runs under the filters, on whichever
    metric is picked.

    Return and profit efficiency disagree often (a big return on an easy tape
    can be a worse trade than a small one on a flat tape), so both are always
    shown and only the ranking changes. The worst end is worth the same glance
    as the best: a configuration that loses reliably is as much a finding as one
    that wins, and it is the end nobody scrolls a table to find.

    Each card opens its run in the Results tab, which is where the equity curve,
    the decision ledger and the judge's report are -- a card is a pointer, not a
    destination.
    """
    direction = st.segmented_control(
        "Show", [_TOP_RUN_BEST, _TOP_RUN_WORST], default=_TOP_RUN_BEST,
        key="summary_top_direction",
    ) or _TOP_RUN_BEST
    worst = direction == _TOP_RUN_WORST
    st.markdown(f"##### {'Worst' if worst else 'Top'} runs")
    metric_label = st.segmented_control(
        # Keyed apart from the control this replaces, whose stored value is a
        # label ("Best return") that is no longer one of the options.
        "Rank by", list(_TOP_RUN_METRICS), default="Return",
        key="summary_top_metric_v2",
    ) or "Return"
    metric = _TOP_RUN_METRICS[metric_label]
    top = sim_results.top_runs(runs, by=metric, limit=3, worst=worst)
    if not top:
        st.caption(f"No runs scored on {metric_label.lower()} yet.")
        return
    for rank, (column, row) in enumerate(zip(st.columns(len(top)), top), start=1):
        efficiency = row["profit_efficiency"]
        return_pct = row["return_pct"]
        headline = (
            f"{return_pct:+.2f}%" if metric == "return_pct"
            else f"{efficiency:.1%}"
        )
        if metric == "return_pct":
            secondary = (
                f"Profit efficiency {efficiency:.1%}" if efficiency is not None
                else "Profit efficiency —"
            )
        else:
            secondary = (
                f"Return {return_pct:+.2f}%" if return_pct is not None
                else "Return —"
            )
        with column.container(border=True):
            st.metric(f"#{rank} · {_agent_label(row['personality'])}", headline)
            st.caption(
                f"{secondary}  \n{_short_model(row['model'])} · {row['dataset']}"
                f"  \n`{row['run_id']}`"
            )
            st.button(
                "Open in Results", icon=":material/open_in_new:",
                key=f"summary_open_{row['run_id']}", width="stretch",
                on_click=_open_run_in_results, args=(row["run_id"],),
                help="Switches to the Results tab on this run, clearing the "
                     "filters there so it is reachable.",
            )


@st.dialog("Delete all runs?")
def _confirm_delete_all_runs(total: int) -> None:
    """Wiping the store is irreversible and the filters make it easy to forget
    how much is actually in there, so the count is spelled out before it goes."""
    st.markdown(
        f"This permanently deletes **all {total} stored run"
        f"{'' if total == 1 else 's'}**, including any hidden by the current "
        "filters. Scores already exported to Langfuse are kept."
    )
    with st.container(horizontal=True):
        if st.button("Delete them", type="primary", icon=":material/delete_forever:"):
            removed = sim_results.delete_all_runs()
            # Insights' filters are on a hidden tab, remembered for its
            # reopening (`draw_tab`): forget them there too.
            forget_kept(["last_run_id"] + [
                f"{prefix}_filter_{dimension}"
                for prefix in ("results", "summary")
                for dimension, *_ in _RUN_FILTERS
            ])
            st.toast(f"Deleted {removed} run{'' if removed == 1 else 's'}",
                     icon=":material/delete_sweep:")
            st.rerun()
        if st.button("Cancel", icon=":material/close:"):
            st.rerun()


def render_insights_tab() -> None:
    all_runs = stored_runs()
    if not all_runs:
        st.info("No stored runs yet — queue an experiment in the Simulate tab.")
        return

    runs = _render_run_filters(all_runs, "summary")
    if not runs:
        st.info("No runs match the current filters.")
        return

    _render_top_runs(runs)

    st.divider()
    st.markdown("##### Breakdown")
    dim_label = st.segmented_control(
        "Break down by", list(_BREAKDOWN_DIMENSIONS), default="Agent",
        # Keyed apart from the pre-"ML model" control: that one stored the
        # chosen *label*, and "Model" is no longer one of the options.
        key="results_breakdown_dim_v2",
    ) or "Agent"
    dimension = _BREAKDOWN_DIMENSIONS[dim_label]
    rows = sim_results.breakdown(runs, dimension)
    # Both of these group on a stable key and render a human label, so a
    # renamed agent or model moves the row without rewriting stored runs.
    relabel = {"agent": _agent_label, "ml_model": _ml_model_label}.get(dimension)
    if relabel:
        for row in rows:
            row["group"] = relabel(row["group"])
    if dimension == "ml_model":
        agent_note(
            ":material/info: What the run's decisions actually came out of. Apple "
            "Trader names one model and that model *is* its strategy. An LLM agent loads no saved model at all, so those "
            "runs are grouped by **provider** — the rows are comparable as "
            "*approaches*, not as one model against another."
        )
    _render_breakdown_table(rows, dim_label)
    col_eff, col_score = st.columns(2)
    eff_rows = [r for r in rows if r["avg_profit_efficiency"] is not None]
    if eff_rows:
        col_eff.plotly_chart(_breakdown_bar(
            [r["group"] for r in eff_rows],
            [r["avg_profit_efficiency"] for r in eff_rows],
            "Avg profit efficiency", PALETTE["accent"], tickformat=".0%",
        ))
    score_rows = [r for r in rows if r["avg_judge_score"] is not None]
    if score_rows:
        col_score.plotly_chart(_breakdown_bar(
            [r["group"] for r in score_rows],
            [r["avg_judge_score"] for r in score_rows],
            "Avg judge score (0–10)", PALETTE["up"],
        ))


def render_results_tab() -> None:
    all_runs = stored_runs()
    if not all_runs:
        st.info("No stored runs yet — queue an experiment in the Simulate tab.")
        return

    runs = _render_run_filters(all_runs, "results")
    if not runs:
        st.info("No runs match the current filters.")
        return

    # Id, rate, agent and dataset only: a rule run's model is its whole rule
    # signature, which buried the rest of the name. The run itself shows it.
    def _run_name(record: dict) -> str:
        per_session = sim_results.return_per_session(record)
        rate = "—" if per_session is None else f"{per_session:+.2f}%"
        key = sim_results.agent_key(record)
        # "Orchestra", not "Orchestra (rule-based, no LLM)".
        agent = _agent_label(key).split(" (")[0]
        rule_config = (record.get("config_summary") or {}).get("rule_config") or {}
        if key == ORCHESTRA_KEY:
            # A record made before the split existed is a race.
            agent += f" {rule_config.get('mode') or ORCHESTRA_MODE_RACE}"
        elif key == APPLE_TRADER_KEY:
            agent += f" {sim_results.instrument_key(record)}"
        return f"{record['run_id']} · {rate} a session · {agent} · {sim_results.dataset_key(record)}"

    labels = {r["run_id"]: _run_name(r) for r in runs}
    default_id = st.session_state.get("last_run_id", runs[0]["run_id"])
    ids = list(labels)
    selected = st.selectbox(
        "Run", ids,
        index=ids.index(default_id) if default_id in ids else 0,
        format_func=lambda rid: labels[rid],
    )
    # The tab is not drawn while hidden (`draw_tab`), and an unkeyed picker
    # cannot be put back: the plain key it seeds from carries the choice.
    st.session_state["last_run_id"] = selected
    record = next(r for r in runs if r["run_id"] == selected)
    _render_run(record)
    with st.container(horizontal=True):
        if st.button("Delete this run", icon=":material/delete:"):
            sim_results.delete_run(selected)
            st.session_state.pop("last_run_id", None)
            st.rerun()
        if st.button(
            "Delete all runs", icon=":material/delete_sweep:",
            help="Clears the whole run store, not just the filtered runs.",
        ):
            _confirm_delete_all_runs(len(all_runs))


# ---------------------------------------------------------------------------
# Tab — custom analysis
# ---------------------------------------------------------------------------

# The analysis clicked, by id: a plain key rather than a widget's, so it
# outlives the tab being shut (an undrawn widget loses its state).
ANALYSIS_CHOSEN_KEY = "analysis_chosen"


def _choose_analysis(analysis_id: str) -> None:
    st.session_state[ANALYSIS_CHOSEN_KEY] = analysis_id


def render_analyses_tab() -> None:
    agent_note(
        "One-off studies that a tuning grid alone does not answer, each run once by its "
        "builder in `simlab/analyses/` and saved with what it found. Nothing is replayed "
        "here: click an analysis to read its summary, figures and tables."
    )
    listing = sim_analyses.list_analyses()
    if not listing:
        st.info("No custom analysis has been saved yet.", icon=":material/science:")
        return
    chosen = st.session_state.get(ANALYSIS_CHOSEN_KEY)
    if chosen not in {a["id"] for a in listing}:
        chosen = None
    pick, shown = st.columns([1, 3], gap="large")
    with pick:
        st.markdown("##### :material/list: Analyses")
        for entry in listing:
            with st.container(border=True):
                st.button(
                    entry["name"], key=f"analysis_pick_{entry['id']}", width="stretch",
                    type="primary" if entry["id"] == chosen else "secondary",
                    on_click=_choose_analysis, args=(entry["id"],),
                )
                saved = _analysis_saved(entry.get("created_at"))
                st.caption(" · ".join(x for x in (entry.get("about"), saved) if x))
    with shown:
        if chosen is None:
            st.info("Click an analysis to see its results.", icon=":material/arrow_back:")
            return
        record = sim_analyses.get(chosen)
        if record is None:
            st.error("This analysis no longer reads — its file was removed or damaged.")
            return
        _render_analysis(record)


def _analysis_saved(created_at) -> str:
    try:
        stamp = datetime.fromisoformat(str(created_at)).astimezone(MARKET_TZ)
    except ValueError:
        return ""
    return f"saved {stamp:%d %b %Y, %H:%M} ET"


def _render_analysis(record: dict) -> None:
    st.subheader(record["name"])
    meta = " · ".join(
        x for x in (record.get("about"), _analysis_saved(record.get("created_at"))) if x
    )
    if meta:
        st.caption(meta)
    if record.get("summary"):
        with st.container(border=True):
            st.markdown(record["summary"])
    for i, block in enumerate(record.get("blocks") or []):
        if block.get("title"):
            st.markdown(f"##### {block['title']}")
        kind = block.get("kind")
        if kind == sim_analyses.FIGURE:
            st.plotly_chart(go.Figure(block["figure"]), key=f"analysis_{record['id']}_{i}")
        elif kind == sim_analyses.TABLE:
            frame = pd.DataFrame(block.get("rows") or [], columns=block.get("columns") or [])
            formats = {
                name: fmt for name, fmt in (block.get("formats") or {}).items()
                if name in frame.columns
            }
            # A formatted column is a number column: an empty cell reads as
            # blank rather than "None".
            for name in formats:
                frame[name] = pd.to_numeric(frame[name], errors="coerce")
            st.dataframe(
                frame, hide_index=True,
                column_config={
                    name: st.column_config.NumberColumn(name, format=fmt)
                    for name, fmt in formats.items()
                },
            )
        elif kind == sim_analyses.TEXT:
            st.markdown(block.get("text", ""))
        else:
            st.warning(f"Block {i + 1} is a {kind!r}, which this tab cannot draw.")
        if block.get("caption"):
            st.caption(block["caption"])


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------

# The tab bar, as labels rather than as a literal list at the call site: the
# active tab is session state (`TAB_STATE_KEY`), and the value stored there is
# a label, so anything that switches tabs has to name the exact string.
#
# The order is the user's (2026-12-13, when the models' tabs moved to ML Lab):
# what can be replayed, what every run came to, the one-off studies saved from
# replays, then the datasets, the runs to start and each run's result.
TAB_AGENTS = ":material/smart_toy: Agents"
TAB_INSIGHTS = ":material/leaderboard: Insights"
TAB_ANALYSES = ":material/science: Custom analysis"
TAB_DATASETS = ":material/database: Datasets"
TAB_SIMULATE = ":material/play_circle: Simulate"
TAB_RESULTS = ":material/insights: Results"
SIMLAB_TABS = [
    TAB_AGENTS, TAB_INSIGHTS, TAB_ANALYSES, TAB_DATASETS, TAB_SIMULATE, TAB_RESULTS,
]
TAB_STATE_KEY = "simlab_tab"


def build_ui() -> None:
    st.set_page_config(page_title="AgentStonks SimLab", page_icon="🧪", layout="wide")
    agent_note_style()
    st.title("SimLab — strategy testing")
    agent_note(
        "Replay the trading agents against stored historical sessions: same prompts, same "
        "tools, same execution path as live — hours of tape in minutes of simulation. The "
        "models are tuned and checked for drift in **ML Lab** (`streamlit run ml_main.py`), "
        "on the same datasets."
    )
    # Orchestra's pair table reads the tuning store (`orchestra.tuning_profits`)
    # whenever a job has written to it: parse each job once per version of its
    # file (`tuning.keep_parsed_records`). Only this process, never a worker's.
    sim_tuning.keep_parsed_records()
    repair_incomplete_store()
    # The experiment queue is shown in the Simulate tab, but its scheduler
    # ticks here, above the tabs: `on_change="rerun"` below makes the tabs lazy,
    # and a tick that only ran while Simulate is open would stall a batch the
    # moment anyone went to read a result. Experiments run whatever is on screen.
    _tick_pipeline()
    refresh_tab_keep()
    tab_agents, tab_insights, tab_analyses, tab_datasets, tab_sim, tab_results = st.tabs(
        SIMLAB_TABS, key=TAB_STATE_KEY,
        # Two things at once, and both are wanted. The active tab becomes
        # readable and *writable* through `st.session_state[TAB_STATE_KEY]`,
        # which is how an Insights card opens its run in Results
        # (`_open_run_in_results`) -- without it the write is accepted and the
        # frontend ignores it. And each tab's `.open` says whether it is shown,
        # which `draw_tab` reads to skip the hidden ones: a `with tab:` body
        # runs whatever is open, so the gate is what keeps SimLab from parsing
        # every stored run on each click.
        on_change="rerun",
    )
    draw_tab(TAB_AGENTS, tab_agents, render_agents_tab)
    draw_tab(TAB_INSIGHTS, tab_insights, render_insights_tab)
    draw_tab(TAB_ANALYSES, tab_analyses, render_analyses_tab)
    draw_tab(TAB_DATASETS, tab_datasets, render_datasets_tab)
    draw_tab(TAB_SIMULATE, tab_sim, render_simulate_tab)
    draw_tab(TAB_RESULTS, tab_results, render_results_tab)
