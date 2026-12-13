"""SimLab Streamlit UI: agents / datasets / simulate / summary / results.

Run with ``streamlit run sim_main.py``. Kept separate from the live dashboard
(``main.py``) -- this app never opens a stream or touches the live tape; it
only reads the local dataset store and replays agents against it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
import textwrap
import threading
import uuid
from collections.abc import Callable, Mapping
from datetime import date, datetime, time, timedelta, timezone
from html import escape
from itertools import combinations
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from agent_stonks import (
    apple_models,
    base_configs,
    candle_patterns,
    clock,
    event_days,
    minute_momentum,
    model_overlays,
    orchestra_defaults,
)
from agent_stonks import observability as obs
from agent_stonks.agent import (
    AGENT_PERSONALITIES,
    PERSONALITY_TOOLS,
    _dispatch_tool,
    selectable_personalities,
)
from agent_stonks.apple_trader import (
    APPLE_TRADER_KEY,
    RULE_PROVIDER,
    AppleTraderConfig,
    base_error,
    base_record,
    default_config,
)
from agent_stonks import apple_trader_ui
from agent_stonks.state import agent_log_text, collapse_held_statuses
from agent_stonks.orchestra import ORCHESTRA_KEY, racer_label
from agent_stonks.orchestra import MODE_RACE as ORCHESTRA_MODE_RACE
from agent_stonks.orchestra import all_pairs as orchestra_all_pairs
from agent_stonks.orchestra import default_pairs as default_orchestra_pairs
from agent_stonks.orchestra import pairs_widget as orchestra_pairs_widget
from agent_stonks.charts import (
    _rgba,
    add_candle_patterns,
    add_model_overlays,
    add_session_markers,
    overlay_x_max,
    session_rangebreaks,
)
from agent_stonks.config import MODEL_OVERLAY_COLORS, PALETTE, TAKE_ZONE
from agent_stonks.model_catalogue_ui import model_catalogue_panel
from agent_stonks.llm import DEFAULT_AGENT_MODELS, ENV_KEYS, PROVIDERS, models_for
from agent_stonks.market_hours import MARKET_TZ, is_market_open

from . import analyses as sim_analyses
from . import base_replays
from . import data as sim_data
from . import drift as sim_drift
from . import experiments as sim_experiments
from . import job_descriptions
from . import ml_summary
from . import prompts as sim_prompts
from . import results as sim_results
from . import session_context as sim_session
from . import special_days as sim_special
from . import tuning as sim_tuning
from .engine import SimulationConfig, SimulationEngine
from .market import SimMarket
from .patches import simulation_context
from dataclasses import asdict

from .rule_agents import RULE_AGENTS, rule_agent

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


@st.cache_data(show_spinner=False)
def _load_runs(signature: tuple) -> list[dict]:
    # `signature` is unused on purpose: it is the cache key, so the store is
    # re-read exactly when a run file is added, changed, or deleted. It must
    # not be underscore-prefixed -- Streamlit excludes those from the key.
    return sim_results.list_runs()


def _runs() -> list[dict]:
    """Stored run records, re-read only when the run store actually changes.
    Full records carry decisions and agent logs, so parsing every one of them
    on every rerun adds up."""
    return _load_runs(sim_results.store_signature())


def _chart_layout(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=40, r=20, t=30, b=30),
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["panel"],
        font=dict(color=PALETTE["text"]),
        xaxis=dict(gridcolor=PALETTE["grid"]),
        yaxis=dict(gridcolor=PALETTE["grid"]),
        showlegend=True,
    )
    return fig


# ---------------------------------------------------------------------------
# Tab 1 — agents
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
    st.caption(
        ":material/function: Rule-based — no LLM, no prompt, no tools. The same tape "
        "always produces the same trades."
    )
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
        st.caption(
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
    st.caption(
        ":material/model_training: Every rule here is a saved model's output, so the "
        "instrument is only as free as the models are — "
        + "; ".join(
            f"**{symbol}**: "
            + ", ".join(apple_models.get(k).label for k in apple_models.keys_for(symbol))
            for symbol in apple_models.tickers()
        )
        + ". Each model was fitted per ticker."
    )

    st.markdown("##### The day-range rules — HighLow, HighLow2")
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
    st.caption(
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
                ":material/candlestick_chart: Fitted on "
                + ", ".join(model.tickers)
                + (
                    " — one bundle per symbol, each fitted, selected and measured on "
                    "that symbol's own days."
                    if len(model.tickers) > 1
                    else ". Nothing claims it transfers, so it is the only instrument "
                         "this model can be run on."
                )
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
                if bundle.get("kind") == "fastfurious":
                    _render_fastfurious_bundle(bundle)
                elif bundle.get("kind") == "goodmoments":
                    _render_goodmoments_bundle(bundle)
                    # A hybrid's levels model rides along under its key.
                    if model.levels_of and bundle.get(model.levels_of):
                        st.markdown(f"*{apple_models.get(model.levels_of).label}*")
                        _render_range_bundle(bundle[model.levels_of])
                else:
                    _render_range_bundle(bundle)


def _render_fastfurious_bundle(bundle: dict) -> None:
    """Fast&Furious's provenance: a ranking score per walk-forward year, no
    dollar error -- it forecasts momentum, not a price."""
    metadata = bundle.get("metadata") or {}
    scores = metadata.get("walk_forward_scores") or {}
    cols = st.columns(4)
    cols[0].metric("Fitted through", str(metadata.get("fit_end", "?")))
    cols[1].metric("IC 2025", f"{(scores.get('2025') or {}).get('ic', float('nan')):.3f}")
    cols[2].metric("IC 2026", f"{(scores.get('2026') or {}).get('ic', float('nan')):.3f}")
    cols[3].metric("Sign right 2026", f"{(scores.get('2026') or {}).get('hit', float('nan')):.1%}")
    st.caption(
        "IC is the rank correlation between the forecast and the next 30 minutes' return over "
        "every minute of a year, from monthly walk-forward refits; on the 24-session test "
        "month (8 Sep – 9 Oct 2026) it was -0.03 for the original recipe and +0.02 for the "
        "amended re-run (`fastfurious_AAPL_amended`, chosen on April – December 2025)."
    )
    st.json({"walk_forward_scores": scores, "momentum_features": metadata.get("momentum_features"),
             "range_features": metadata.get("range_features")}, expanded=False)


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
    st.caption(
        "Walk-forward on 1 Jan – 16 Oct 2026 (199 sessions). AUC within 30 min is the mean AUC "
        "inside each half hour: the skill beyond the time of day. The rules trade the edge over "
        "the time-and-volatility twin (`" + Path(str(bundle.get("path", ""))).stem + "_timevol`), "
        f"which reads {', '.join(bundle.get('timevol_features') or [])}."
    )
    st.json({"test_scores": scores, "features": bundle.get("features"),
             "params": metadata.get("params")}, expanded=False)


def _render_range_bundle(bundle: dict) -> None:
    """A day-range bundle's provenance (HighLow, HighLow2), in its own units.

    The error is dollars of misprediction on a price, not an AUC on a label,
    and there is no threshold at all.
    """
    metadata = bundle.get("metadata") or {}
    test = metadata.get("test_metrics") or {}
    data = metadata.get("data") or {}
    cols = st.columns(4)
    cols[0].metric("Blend", " + ".join(bundle.get("daily_models") or []))
    cols[1].metric("Built from", f"first {bundle.get('opening_minutes', 5)} min")
    cols[2].metric("Held-out error", f"${test.get('mae_usd_mean', float('nan')):.2f}")
    cols[3].metric("Fitted through", str(data.get("fit_through", "?")))
    st.caption(
        f"Saved {bundle.get('trained_at', '?')}. The error is the mean absolute miss on "
        "the day's high and low over the notebook's test window."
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
    st.caption(
        "The exact tool set this agent gets in a cycle. In simulation each tool reads "
        "the stored tape as of the simulated moment."
    )
    _render_tool_tester(personality)


# ---------------------------------------------------------------------------
# Tab 2 — datasets
# ---------------------------------------------------------------------------

def _incomplete_note(item: "sim_data.IncompleteFile") -> str:
    """What happens next to a stored day that is short of its session."""
    if datetime.now(timezone.utc) < sim_data.session_final_at(item.day):
        return "re-downloaded once the session is over (16:30 ET)"
    if item.fixable:
        return "re-download pending (retried automatically)"
    return "no longer downloadable on this feed"


def _queue_add_symbols(name: str) -> None:
    """A row's "Add symbol" submit: hand the symbols to this run's download
    (above the list) and close the popover, which would otherwise sit open
    over the download's progress."""
    raw = st.session_state.get(f"add_sym_{name}", "")
    symbols = [s.strip().upper() for s in raw.split(",") if s.strip()]
    if symbols:
        st.session_state["ds_add_symbols"] = (name, symbols)
        st.session_state[f"add_sym_{name}"] = ""
        st.session_state[f"add_sym_pop_{name}"] = False


def render_datasets_tab() -> None:
    st.caption(
        "Datasets are named bundles of symbols + a date range + a **feed**. Minute bars "
        "(04:00–20:00 ET), daily history, news, and SPY/VIX context are stored locally, "
        "deduplicated per (feed, symbol, day) — overlapping datasets never re-download a day."
    )
    st.info(
        ":material/info: **The feed is part of the data, not a download setting.** "
        "`live` (the default) replays what the live app sees: bars that ended 15 or more "
        "minutes ago are SIP (the consolidated tape), the newest 15 are IEX — one venue, "
        "roughly 4% of the volume, standing in for the live app's single-venue Finnhub "
        "candles, which cannot be downloaded after the fact. Its daily history is "
        "yfinance's, where the live models read theirs. `yfinance` and `sip` are the "
        "consolidated tape for every bar, `iex` the one venue for every bar; any agent "
        "whose rules are thresholds over the bars can trade a different day on each tape. "
        "The same day on two feeds is stored twice, on purpose."
    )
    st.warning(
        f":material/schedule: **yfinance reaches back {sim_data.YF_MINUTE_WINDOW_DAYS} days.** "
        "Yahoo serves 1-minute history for the last "
        f"{sim_data.YF_MINUTE_WINDOW_DAYS} days only, so a yfinance dataset cannot start "
        f"before **{date.today() - timedelta(days=sim_data.YF_MINUTE_WINDOW_DAYS)}** — "
        "earlier days download empty. Use `live` or `sip` (Alpaca) for an older window. "
        "yfinance bars also carry no per-bar VWAP."
    )
    # Not an st.form: a form sends nothing until it is submitted, so a half-
    # filled one would come back empty after a look at another tab (hidden
    # tabs are not drawn, `_draw_tab`). Its keyed fields are kept instead, and
    # a rerun of this tab is cheap.
    with st.container(border=True):
        name = st.text_input(
            "Dataset name", placeholder="e.g. nvda-earnings-week", key="ds_form_name")
        symbols_raw = st.text_input(
            "Symbols (comma-separated)", placeholder="NVDA, AAPL", key="ds_form_symbols")
        col_start, col_end, col_feed = st.columns(3)
        start = col_start.date_input(
            "Start", value=date.today() - timedelta(days=7), key="ds_form_start")
        end = col_end.date_input(
            "End",
            value=sim_data.last_final_day(datetime.now(timezone.utc), sim_data.session_final_at),
            key="ds_form_end",
            help=(
                "Today can be included from 16:30 ET, once its regular session has settled. "
                "Its after-hours minutes (to 20:00 ET) are downloaded automatically after "
                "20:30 ET, which makes the runs that read the day stale once."
            ),
        )
        # Read from the environment only, never drawn: a password field still
        # sends its value to the browser.
        api_key = os.getenv("ALPACA_API_KEY", "")
        api_secret = os.getenv("ALPACA_SECRET", "")
        feed = col_feed.selectbox(
            "Feed",
            list(sim_data.FEEDS),
            key="ds_form_feed",
            help=(
                "Alpaca credentials come from `ALPACA_API_KEY` / `ALPACA_SECRET` in the "
                f"environment ({'set' if api_key and api_secret else '**not set**'}). They are "
                "required for the `live`, `iex` and `sip` feeds. On `yfinance` they are optional "
                "and fetch news only — without them the dataset has no news."
            ),
        )
        submitted = st.button(
            "Download dataset", icon=":material/download:", type="primary",
            key="ds_form_download",
        )

    if submitted:
        symbols = [s.strip().upper() for s in symbols_raw.split(",") if s.strip()]
        if not name.strip() or not symbols:
            st.error("A dataset needs a name and at least one symbol.")
        elif feed != "yfinance" and not (api_key and api_secret):
            st.error(
                f"Alpaca credentials are required for the `{feed}` feed. Set "
                "`ALPACA_API_KEY` and `ALPACA_SECRET` in `.env` and restart SimLab."
            )
        else:
            with st.status(f"Downloading '{name}'…", expanded=True) as status:
                try:
                    ds = sim_data.create_dataset(
                        name.strip(), symbols, start, end, api_key, api_secret, feed,
                        progress=st.write,
                    )
                    status.update(
                        label=f"Dataset '{ds.name}' ready — {len(ds.days)} trading day(s)",
                        state="complete",
                    )
                except Exception as exc:
                    status.update(label=f"Download failed: {exc}", state="error")

    # A row's "Add symbol" form, submitted on the run before: downloaded here,
    # where the form above shows its download, so the list below is current.
    adding = st.session_state.pop("ds_add_symbols", None)
    if adding:
        ds_name, new_symbols = adding
        with st.status(f"Adding {', '.join(new_symbols)} to '{ds_name}'…", expanded=True) as status:
            try:
                ds = sim_data.add_symbols(ds_name, new_symbols, api_key, api_secret, progress=st.write)
                status.update(
                    label=f"Dataset '{ds.name}' now carries {', '.join(ds.symbols)} — "
                    f"{len(ds.days)} trading day(s)",
                    state="complete",
                )
            except Exception as exc:
                status.update(label=f"Adding to '{ds_name}' failed: {exc}", state="error")

    datasets = sim_data.list_datasets()
    st.divider()
    if not datasets:
        st.info("No datasets yet.")
        return
    size_mb = sim_data.store_size_bytes() / 1e6
    st.markdown(f"##### Stored datasets — shared store {size_mb:.1f} MB")
    # What the automatic repair (`_repair_incomplete_store`) could not fix yet:
    # a day still trading, or one Yahoo no longer serves. A day whose session
    # is whole is not one of them -- only its after-hours tape is to come.
    incomplete = [
        f for f in sim_data.incomplete_files() if f.kind == "bars" and not f.session_whole
    ]
    for ds in datasets:
        with st.container(border=True, horizontal=True, vertical_alignment="center"):
            st.markdown(
                f"**{ds.name}** — {', '.join(ds.symbols)} · {ds.start} → {ds.end} "
                f"· {len(ds.days)} trading day(s) · `{ds.feed}`"
            )
            with st.popover(
                "Add symbol", icon=":material/add:", key=f"add_sym_pop_{ds.name}",
                on_change="rerun",
            ):
                with st.form(f"add_sym_form_{ds.name}", border=False):
                    st.text_input(
                        "Symbols (comma-separated)", placeholder="MSFT, AMD",
                        key=f"add_sym_{ds.name}",
                    )
                    st.caption(
                        f"Downloaded over {ds.start} → {ds.end} on `{ds.feed}`, only what the "
                        "store is missing. The symbols already in the dataset are left alone."
                    )
                    st.form_submit_button(
                        "Download and add", icon=":material/download:", type="primary",
                        on_click=_queue_add_symbols, args=(ds.name,),
                    )
            if st.button("Delete", key=f"del_ds_{ds.name}", icon=":material/delete:"):
                sim_data.delete_dataset(ds.name)
                st.rerun()
        lo, hi = ds.date_range()
        reach = set(sim_data.weekdays(lo, hi)) | set(minute_momentum.prior_week_days(lo))
        partial = [
            f for f in incomplete
            if f.feed in sim_data.minute_tapes(ds.feed) and f.symbol in ds.symbols and f.day in reach
        ]
        if partial:
            groups: "dict[tuple[str, str], list[date]]" = {}
            for item in partial:
                groups.setdefault((item.symbol, _incomplete_note(item)), []).append(item.day)
            week_before = sum(1 for item in partial if item.day < lo)
            st.caption(
                f":material/warning: {len(partial)} stored day(s) are not whole"
                + (f" ({week_before} in the week before the first session, read only for "
                   "`abs_mean_minute_momentum`)" if week_before else "")
                + " — "
                + "; ".join(
                    f"{symbol} {days[0]}"
                    + (f" → {days[-1]} ({len(days)} days)" if len(days) > 1 else "")
                    + f": {note}"
                    for (symbol, note), days in groups.items()
                ),
                help="\n\n".join(f"{item.symbol} {item.day}: {item.reason}" for item in partial),
            )


# ---------------------------------------------------------------------------
# Tab 3 — simulate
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
    return _chart_layout(fig, height=300)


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
    return _chart_layout(fig, height=420)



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
    if symbols and days:
        try:
            market = SimMarket(symbols, days, feed)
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

    runs = _runs()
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
            if personality == ORCHESTRA_KEY:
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


# SimLab's half of the Apple Trader form (see `agent_stonks.apple_trader_ui`).
# Its wording is about what is worth sweeping and how a setting lands in
# Results; the dashboard's is about the run that is about to start.
_APPLE_TRADER_COPY_FIELDS = dict(
    unavailable_suffix="not in the datasets",
    instrument_help=(
        "The one symbol the run trades.\n\n"
        "- Only symbols a saved model covers are listed — the models are the strategy "
        "here, so the instrument and the model constrain each other.\n"
        "- The same rules over two symbols are two configurations in Results, never "
        "one averaged row."
    ),
    model_help=(
        "Which saved model the run trades on, and with it which rules. Only the "
        "models fitted on the instrument above are listed."
    ),
    sections={
        "dayrange": (
            "Two knobs, and they are the whole strategy.\n\n"
            "- At 9:35 the model forecasts where today's high **H** will land.\n"
            "- The buy rests `buy × unit` below it; the sell, first of the Exits, "
            "`sell × unit` below it or a distance above the fill.\n"
            "- Each distinct pair is its own configuration in Results — sweeping them is "
            "the intended use.\n"
            "- The defaults are each model and instrument's Tuning-tab pick: in sample, "
            "on a few weeks of days.\n\n"
            "No entry mode and no probability — neither means anything to a forecast of "
            "the day's range, and the signature leaves them out so a day-range result is "
            "never filed beside a momentum one."
        ),
        "dayrange_breach": (
            "What a session that trades outside the forecast does to it.\n\n"
            "- Each choice is its own configuration in Results.\n"
            "- Queue the same levels three times and let the datasets say whether either "
            "update is worth anything — neither has ever been swept."
        ),
        "dayrange_exits": (
            "Five exits. The first four are measured from the fill and switched off by a 0 "
            "in their first box.\n\n"
            "- **Stop loss** — a share of what the trade is playing for.\n"
            "- **Momentum fade** — a share of the position, after a wait.\n"
            "- **Sell at forming zone** — the same share after the same wait, on a stall "
            "zone; both takes on means whichever fires first.\n"
            "- **Time limit** — everything, on the first bar in profit once the position "
            "is that old.\n"
            "- **Rapid SPY drop** — everything, at market, on a fast SPY fall; then no "
            "buy for the rest of the session (its box).\n"
            "- Each switched-on knob is in the signature, so sweeping one queues its own "
            "configuration. With all off a run files beside the records made before the "
            "exit existed, which replay that way."
        ),
        "dayrange_skip": (
            "Sessions the replay does not trade: no forecast, no order. In the signature as "
            "`skip=...`; a record from before the rule replays with none.\n\n"
            "The box under them holds back buys within a session instead: while the day is "
            "down and net gamma is negative."
        ),
        "dayrange_breaker": (
            "When to stop for the day.\n\n"
            "- The weak-trade threshold is its own axis on the Tuning tab, and worth one: it "
            "changes how many trades a session takes at all — the number most of the other "
            "knobs only nudge.\n"
            "- SPY's breaker ends the day's buying on a market fall, `breaker=spy<-3xusual`."
        ),
        "momentum": (
            "Fast&Furious's rules: a forecast of the next 30 minutes' momentum at every bar, "
            "bought when it is extreme.\n\n"
            "- **Entry threshold** — the quantile of |forecast| over the last 20 sessions "
            "it has to reach; **hold** — how long after the last buy signal; **stop** — in "
            "forecast 2-hour drops under the fill; **sell signal** — close a long on a "
            "forecast at or under minus the threshold.\n"
            "- In the signature as `q=0.95,stop=1.5dn,hold=30m,sellexit`; the day-range "
            "fields are not, since nothing reads them under this model.\n"
            "- The defaults are notebook 06's pick on 2025, long side only. Its long trades "
            "made +$116 on 2026 to 4 September and +$191 on the test month at $10,000 a "
            "trade — inside what luck alone makes, by the notebook's placebo."
        ),
        "probability": (
            "GoodMoments' rules: at every bar the chance of a +0.2 ADR rise before the close, "
            "against the same trees' chance on the clock and volatility alone — bought when "
            "the difference (the edge) is large enough.\n\n"
            "- **Entry** — the edge a buy needs; **take** / **stop** — in ADRs over and under "
            "the fill; **take follows intraday volatility** — the take from the take-profit at "
            "the session's most volatile minute down to a second number at its quietest, moved "
            "every bar (off in the notebook's pick); **momentum confirmation** — HighLow's "
            "behaviour table over N bars: no buy on negative momentum, a reached take held "
            "while momentum is positive (0 = off, the notebook's pick); **sell when the edge "
            "fades** — off in the notebook's pick; **circuit breaker** — each stop raises the "
            "entry for the rest of the session (not in the notebook).\n"
            "- In the signature as `enter=+0.02,exit=off,take=0.2A,stop=0.75A`, a take that "
            "follows volatility as `take=0.4..0.1A@vol`, the breaker as `raise=0.05/stop`, the "
            "confirmation as `confirm=3b`; a record from before the breaker replays without "
            "it; the "
            "day-range fields are not, since nothing reads them under this model.\n"
            "- The defaults are notebook 4's design 2, chosen on July–December 2025: +$496 on "
            "199 test sessions at $10,000 a trade, inside the placebo spread."
        ),
        "probability_breaker": (
            "Each stop raises the edge a buy needs for the rest of the session, on top of "
            "the 15-minute pause. In the signature as `raise=0.05/stop` while it is on; a "
            "Tuning axis of its own.\n\n"
            "- SPY's breaker ends the day's buying on a market fall, `breaker=spy<-3xusual`."
        ),
        "gm_stop_raise": (
            "How much each stop raises the entry, for the rest of the session: the entry plus "
            "this × the day's stops. 0.05 by default, picked off the stored runs rather than "
            "swept — sweep it here. Unticked, a stop only pauses entries for 15 minutes."
        ),
        "hybrid_levels": (
            "The second vote: from 09:35 a GoodMoments buy also needs the bar to close at or "
            "under {model}'s buy level, this far under its predicted high, moved through a "
            "breach under the rule below. It only votes — every exit is GoodMoments'.\n\n"
            "- In the signature as `buy<=H-0.6R` (plus `breach=…`, `keep_width`) after "
            "GoodMoments' own tokens."
        ),
    },
    help={
        "hybrid_buy_k": (
            "{model}'s buy distance on {ticker}, **{buy_k}** unless the hybrid has a base of "
            "its own: a GoodMoments buy after 09:35 needs the close at or under it.\n\n"
            "- A grid axis on the Tuning tab (`buy_k`), beside GoodMoments' entry."
        ),
        "model_highlow2_goodmoments": (
            "GoodMoments' rules, with HighLow2 voting on every buy after the opening window: "
            "09:30–09:34 the edge alone buys, from 09:35 the bar also has to close at or under "
            "HighLow2's buy level. Every exit is GoodMoments'.\n\n"
            "- Reads both models' inputs (see each one's note): GoodMoments' from Alpaca at "
            "every minute, HighLow2's at 09:35 from the IEX opening and pre-market.\n"
            "- With no base configuration of its own it starts from GoodMoments' pair (its "
            "base, if set) and HighLow2's buy distance."
        ),
        "model_highlow_goodmoments": (
            "HighLow2 + GoodMoments' design with HighLow voting: 09:30–09:34 the edge alone "
            "buys, from 09:35 the bar also has to close at or under HighLow's buy level. Every "
            "exit is GoodMoments'.\n\n"
            "- Reads both models' inputs (see each one's note): GoodMoments' from Alpaca at "
            "every minute, HighLow's at 09:35 from ~220 days of the ticker's SIP history (with "
            "SPY's, its peers' and the pre-market where its HighLow reads them; MU's opening from "
            "IEX), cached under `data/highlow/`, and the dataset's opening.\n"
            "- With no base configuration of its own it starts from GoodMoments' pair (its "
            "base, if set) and HighLow's buy distance, unit and breach rule."
        ),
        "model_fastfurious": (
            "Its own rules, not the day-range levels: a buy when the 30-minute momentum "
            "forecast is in the top 10% of the last 20 sessions', out 30 minutes after the "
            "last signal or at a stop sized by its 2-hour range forecast (and on a sell "
            "signal, if switched on).\n\n"
            "- Reads every input from Alpaca, whatever the dataset's tape: ~200 days of SIP "
            "and IEX minute bars before each replayed day and the day's own, cut at each "
            "minute to SIP 15 minutes back and IEX since (ALPACA_API_KEY / ALPACA_SECRET), "
            "cached under `data/fastfurious/`; the option tables are the shared ones "
            "(`data/option_positioning/`, the 21 nights before each day); Yahoo's analyst "
            "notes, filtered to those stamped before each minute. A cold first replay "
            "fetches for a few minutes.\n"
            "- AAPL runs the amended re-run (`fastfurious_AAPL_amended`, since 21 Oct 2026); "
            "a result stored before then was traded on the original recipe's forecasts.\n"
            "- The trades are the dataset's tape and fills, the forecast the model's own "
            "tape: on a yfinance dataset a stop is checked on yfinance's lows.\n"
            "- A stop does not end the session: the next buy waits until the forecast has "
            "left the buy zone, as in the notebook."
        ),
        "model_goodmoments": (
            "Its own rules, not the day-range levels: a buy when the model's probability of a "
            "+0.2 ADR rise before the close is at least 2 points over the time-and-volatility "
            "model's, a take at +0.2 ADR, a stop at −0.75 ADR, otherwise held to the close "
            "(AAPL's notebook pick; AMD's stop is 0.5, NVDA's rules enter at +0.10 with take "
            "and stop 0.2, MU's enter at +0.08, sell under −0.02, stop 0.3).\n\n"
            "- Reads every input from Alpaca, whatever the dataset's tape: ~130 days of SIP and "
            "IEX minute bars before each replayed day and the day's own, cut at each minute to "
            "SIP 15 minutes back and IEX since (ALPACA_API_KEY / ALPACA_SECRET), cached under "
            "`data/fastfurious/` (shared with Fast&Furious); last night's option table from "
            "the shared option cache, priced the notebook's way (`data/goodmoments/`); "
            "Yahoo's analyst price targets as stamped before each bar.\n"
            "- NVDA's also reads the same tapes of QQQ, SMH, AMD, AVGO, TSM and MU, SIP's trade "
            "counts (`data/goodmoments/trades/`) and the earnings dates SimLab keeps; MU's "
            "reads SMH's tapes.\n"
            "- The trades are the dataset's tape and fills, the forecast the model's own tape: "
            "on a yfinance dataset the take and the stop are checked on yfinance's bars.\n"
            "- A stop does not end the session: entries pause 15 minutes, as in the notebook."
        ),
        "model_highlow": (
            "The day-range rules on HighLow's predicted high and range. The shipped "
            "distances are Tuning-tab picks, in sample, so sweep them again there once "
            "more weeks are stored.\n\n"
            "- Reads Alpaca SIP minute history *before* each replayed day (ALPACA_API_KEY "
            "/ ALPACA_SECRET), cached under `data/highlow/` — the first replay fetches it."
        ),
        "skip_events": (
            "What a replay can know of each, as of that morning:\n\n"
            "- **Day after earnings** — Yahoo's earnings dates, kept under "
            "`data/simlab/session_context/` like the Orchestra selection's.\n"
            "- **CPI**, **jobs report** — the calendar (`agent_stonks/calendars/shock_days.csv`).\n"
            "- **Market / geopolitical shock** — the calendar's hand-marked rows (to 25 Sep "
            "2026, only those known before the open), then the shock flags the live app's "
            "pre-market briefings recorded before 09:35. A day after the calendar that the "
            "live app never briefed counts as an ordinary day."
        ),
        "model_highlow2": (
            "The day-range rules on HighLow2's predicted high and range. AAPL's distances "
            "are a weak Tuning pick (2026-10-04); GOOG's were never swept, so sweep them on "
            "the Tuning tab.\n\n"
            "- Reads every input from Alpaca, whatever the dataset's tape: SIP and IEX "
            "minute history before each replayed day, and that morning's IEX opening and "
            "pre-market (ALPACA_API_KEY / ALPACA_SECRET), cached under `data/highlow2/` — "
            "the first replay fetches it.\n"
            "- Fitted without shock days, so a replay through earnings scores a forecast "
            "of an ordinary day."
        ),
        "model_highlow_chain": (
            "The day-range rules on HighLow2's 9:35 forecast, made again every five minutes "
            "from 10:30 by HighLow_1h (the high and low to 13:30) and from 13:30 by HighLow_4h "
            "(to the close); the levels are rebuilt from each. Never tuned: it starts from the "
            "shared defaults, so sweep it on the Tuning tab.\n\n"
            "- Reads every input from Alpaca, whatever the dataset's tape: HighLow2's history "
            "and morning (`data/highlow2/`), the SIP and IEX minute tape before and of each "
            "replayed day, cut at each decision as a basic plan would see it "
            "(`data/fastfurious/`), last night's option table (`data/option_positioning/`) and, "
            "on an FOMC day, every FOMC session since 2024 (`data/highlow_window/`) — "
            "ALPACA_API_KEY / ALPACA_SECRET; the first replay fetches what is missing.\n"
            "- No window forecasts on a 13:00 half day: HighLow2's stands all session."
        ),
        "model_medianmove": (
            "The day-range rules on no model: the 9:35 price plus the median move of the last "
            "60 sessions, in 14-day ranges — the baseline the HighLow notebooks trade their "
            "models against. Replay or tune it on the same days as a HighLow model to see "
            "what the model adds. Never tuned: it starts from the shared defaults.\n\n"
            "- Reads Alpaca SIP minute history *before* each replayed day (ALPACA_API_KEY / "
            "ALPACA_SECRET) from HighLow's cache under `data/highlow/`; today's price and "
            "opening range are the dataset's first five bars (on MU, that morning's IEX "
            "window, as HighLow reads it)."
        ),
        "buy_k": (
            "Starts at **{buy_k}** on {ticker}, for this model.\n\n"
            "- The pick of this model and instrument's Tuning-tab job: the best total "
            "profit of a buy × sell grid summed over two or three weeks of tape.\n"
            "- A pair never tuned (the intraday-volatility model) starts from notebook 05's "
            "per-ticker sweep instead.\n"
            "- In-sample, and swept under the exit rules of the day each job ran (2026-09-23 "
            "for the day-range forecast on AAPL and GOOGL, 2026-10-04 — with the stop — for "
            "the rest) — "
            "`config.APPLE_TRADER_TUNED_LEVELS` records each pick's weeks and caveats."
        ),
        "sell_k": (
            "Where the exit rests below the same predicted high.\n\n"
            "- **{sell_k}** on {ticker} for this model, from the same tuning job.\n"
            "- The smaller of the two numbers, since it is the higher price.\n"
            "- A day that never reaches it is held to the closing flatten."
        ),
        "sell_mode": (
            "Where the sell rests; the box beside it says how far.\n\n"
            "- **Below H** — `sell × unit` under the predicted high, in the buy's unit "
            "(`sell=H-0.15R`).\n"
            "- **Above the fill** — a fixed distance above the fill (the average cost "
            "after an add), in the predicted range (`sell=E+0.5R`) or in ADRs "
            "(`sell=E+0.5A`), whichever the buy is counted in.\n"
            "- The stop's share of the predicted gain becomes a share of this distance, "
            "in its unit.\n"
            "- Sweep it on the Tuning tab as \"Sell above the fill\", in the unit picked "
            "here: its 0 is the sell under H, so one axis compares the two."
        ),
        "sell_gain_k": (
            "How far above the fill the sell rests, in the unit the list names.\n\n"
            "- Opens on **{sell_gain_k}**, the gap between {ticker}'s two levels: in "
            "the buy's unit, the same target for a fill at the buy level.\n"
            "- Under the predicted range, the unit at the first fill.\n"
            "- Drawn this far above the buy level before a fill."
        ),
        "level_unit": (
            "The yardstick `buy` and `sell` are counted in (a sell above the fill can "
            "name its own).\n\n"
            "- **ADR** — this symbol's trailing 14-day average daily range.\n"
            "- **Predicted range** — `predicted high − predicted low` from the forecast itself.\n"
            "- Sweep it as a pair with the two distances: a k is a different number of "
            "dollars under each, so stored pairs are not comparable across it.\n"
            "- In the signature either way (`A` or `R` on every k).\n"
            "- Everything read against `buy − sell` — the stop, the runner threshold, the "
            "circuit breaker — follows it.\n\n"
            "The shipped distances were swept in ADRs."
        ),
        "breach_update": (
            "Whether the predicted high is held all session or moved when the tape trades "
            "through it — both levels are rebuilt from it each time it moves.\n\n"
            "- **Hold the 9:35 forecast** — it stands all day. What the levels were swept "
            "under, and what every record from before this setting replays as.\n"
            "- **Move to the extreme so far** — the breached side moves to the session's "
            "own extreme and the other side follows by the same amount (never past what "
            "the session printed), so the range keeps its width. Expect more trading "
            "days than holding: the buy level chases the high up. Signs `breach=shift`; "
            "a record signed `breach=extreme` moved only the breached side and replays "
            "that.\n"
            "- **Brownian extension** — past the extreme by ADR × √(session left) ÷ 2. "
            "Wider than the extreme early in the day, converging on it by the close.\n"
            "- **Conditional Brownian extension** — the extreme so far on every breach, "
            "and the Brownian reach on top only once the breach has held: 2 bars in a "
            "row, each at least 0.05 ADR past the level it broke (both set below it). "
            "Signs `breach=conditional,held=0.05A/2b`.\n"
            "- **Hybrid Brownian extension** — the Brownian extension, but the whole range "
            "moves only as far as it still holds the session's high and low: past the "
            "extreme by the reach, capped at the unit's width less the session's range so "
            "far. Once the session spans the width it is the extreme so far. Signs "
            "`breach=hybrid`.\n\n"
            "Each extension can be scaled (`reach=`) and made to shrink with the time "
            "left (`decay`), both set below it.\n\n"
            "The moving policies keep the range at the unit's width — the 9:35 predicted "
            "range, or the ADR — and widen it only to hold what the session has printed "
            "(`keep_width` in the signature). A record without it replays as run: *shift* "
            "keeping the width it last had, *Brownian* moving the breached side only.\n\n"
            "In the signature unless held, so each queues as its own configuration — "
            "the only way to find out what it is worth, since the levels were swept with "
            "the forecast fixed.\n\n"
            "The default is the extreme so far, on every instrument — unless the pair's "
            "base configuration says otherwise."
        ),
        "breach_hold_bars": (
            "Under the conditional extension: how many bars in a row a breach has to "
            "keep trading past the level it broke before it is extended. The breaching "
            "bar counts. In the signature as the `/2b` of `held=`."
        ),
        "breach_hold_k": (
            "Under the conditional extension: how far past the broken level each of "
            "those bars has to trade, in ADRs. In the signature as the `0.05A` of "
            "`held=`. Not swept."
        ),
        "breach_reach_k": (
            "Under the extensions: the share of ADR × √(session left) ÷ 2 added past "
            "the extreme. 1 is the walk's expected further run (reached about a third of "
            "the time on stored SIP bars), 0 is the extreme so far. In the signature as "
            "`reach=0.5` unless 1; a tuning axis."
        ),
        "breach_decay": (
            "Under the extensions: whether an extended side comes in, bar by bar, to "
            "the session's extreme plus the reach left at that bar, instead of staying at "
            "the reach left at the breach. In only, never inside the extreme. In the "
            "signature as `decay`; a tuning axis."
        ),
        "breach_rearm": (
            "Whether a buy level a forecast update moved onto the price (the bar's low at "
            "or under the new level, above the old one) waits for a bar wholly above it "
            "before it buys. In the signature as `rearm`; a tuning axis."
        ),
        "contain_range": (
            "Whether the forecast is always widened to hold what the session has printed "
            "— the forecast's 9:35 clip, kept true all day.\n\n"
            "- In the signature as `contain` when on.\n"
            "- Pair it with the breach policy rather than sweeping it alone: with it on, "
            "*hold* moves a breached side to the extreme too, so it only differs from "
            "*move to the extreme* by that policy moving the other side with it."
        ),
        "breach_exit": (
            "Whether a bar through the predicted high closes an open position instead of "
            "moving the forecast.\n\n"
            "- In the signature as `breach_exit` when on.\n"
            "- Under *hold* and *move to the extreme* the sell level is reached on the same "
            "bar anyway, "
            "so this only changes *Brownian* ledgers — banking a settled bet versus riding "
            "on against a target that moved out of the bar's way."
        ),
        "stop_gain_fraction": (
            "Starts at **{stop_gain_fraction}**: the stop tuned with this model and "
            "instrument's levels, or the shared default for a pair never tuned. A share "
            "of the **predicted gain** "
            "(`buy − sell`, what a target exit pays), not a distance of its own.\n\n"
            "- 0.5 risks \\$0.50 for every \\$1.00 the trade plays for, on every "
            "instrument. In ADRs it would not travel: 0.20 ADR was a third of AAPL's "
            "target and a third of GOOGL's — different bets.\n"
            "- Swept against `buy − sell` it is a grid over reward and risk:reward, not "
            "over two distances that happen to interact.\n"
            "- Signs as `stop=E-0.5G`; a record from before carries `stop=E-0.2A` and "
            "replays in its own units.\n"
            "- 0 switches the stop off."
        ),
        "momentum_confirmation_bars": (
            "One look-back, in bars, over which both the buy and the sells read the "
            "momentum behaviour table.\n\n"
            "- **Momentum** — the average move per bar over the period, "
            "`(close − close N bars ago) / N`. **Change** — the average bar-to-bar "
            "change of the 1-bar momentum, `(m1 − m1 N bars ago) / N`.\n"
            "- Each is **neutral** while its size is under 0.1 × the ticker's mean "
            "absolute one-minute move over last week (`abs_mean_minute_momentum`), "
            "else positive or negative.\n"
            "- **Buy** at the buy level only on positive momentum, or neutral momentum "
            "whose change is not negative (flat, or about to rise).\n"
            "- **At or above the sell level**, sell unless momentum is still positive "
            "— then hold on while the price keeps rising. The breach exit likewise.\n"
            "- **Below the sell level**, in profit or at a loss (`+loss`; in profit "
            "only before 2026-10-06): sell the *Momentum fade: take* share while "
            "momentum is negative and its change neutral or negative (still dropping, "
            "or dropping faster).\n"
            "- Never gates the stop loss, the runner's breakeven or the closing "
            "flatten.\n"
            "- Until it can be read (the first N + 2 bars, or before last week's "
            "mean move is known) nothing is bought or sold at the levels.\n"
            "- Signs as `confirm=5b` with the take as `take=70%@conf`; a record from "
            "before it replays with it off, under the take it carries (`@neg15b/5b`, "
            "`@fade15b`, `@mom-1`) and any `nofall=` gate.\n"
            "- SimLab measures last week's mean move from the 5 stored sessions "
            "before each replayed day.\n"
            "- Sweepable; 0 switches it off, and with it the momentum fade exit — the "
            "forming-zone exit needs no momentum read and stays on."
        ),
        "zone_min_bars": (
            "The forming-zone exit: the last *length* bars all closed inside a band of "
            "*band* × the day's typical minute move wide (the week before's mean "
            "|1-minute move|), and the zone reached that length after the last buy. "
            "Sells the momentum fade's share, after its wait.\n\n"
            "- The same zone Results' **Stall-zone levels** pattern boxes grey; 20 is its "
            "default (about 4 zones a session on the stored days).\n"
            "- Beside the momentum fade it signs as `take=70%@conf|zone20b/3u`, alone as "
            "`take=70%@zone20b/3u` — whichever fires first sells.\n"
            "- **0** switches it off (the default), and signs as no zone at all. A record "
            "from 2026-10-19 to 10-26 that chose *Sell at forming zone* replays the zone "
            "in place of the momentum fade.\n"
            "- Sweepable from 0."
        ),
        "zone_width": (
            "The forming-zone exit's band, in typical minute moves. 3 is the chart's "
            "default. In the signature only while the zone is on; sweepable."
        ),
        "position_pct": (
            "The share of available cash each entry spends. In the signature as `size=`."
        ),
        "take_fraction": (
            "The share the momentum fade sells — and the forming-zone exit too.\n\n"
            "- The rest rides on as a runner, unless the sell level is under "
            "{hold_min_gain_k} × {unit} above the fill (`runner>=` in the signature, no "
            "longer on the form), when everything is sold.\n"
            "- **0** switches both takes off, and signs as no take.\n"
            "- Whole shares, rounded down, and at least one."
        ),
        "time_limit_minutes": (
            "Minutes after the first buy from which a position that has not reached the "
            "sell level (on GoodMoments, the take) is sold on the first bar that closes above "
            "the fill; under it the position is held for that bar, the stop or the flatten. "
            "An add does not restart the clock.\n\n"
            "- In the signature as `time=30m@profit`; a record from before it replays "
            "without one.\n"
            "- 0 switches it off."
        ),
        "no_buy_down_negative_gamma": (
            "No buy while the bar's close is under the session's open and net gamma at that "
            "close is negative too.\n\n"
            "- Net gamma is what the live app kept for that bar (`data/net_gamma/`, written "
            "while its net gamma panel was drawn or this rule traded live). There is no "
            "options-chain history to price a past day with, so a day it never kept — most "
            "of them — replays as if the rule were off.\n"
            "- In the signature as `nobuy=day<0&gamma<0`; a record from before it replays "
            "without it."
        ),
        "no_buy_spy_fall_k": (
            "Circuit breaker: no new buy for the rest of the session once SPY is down from its "
            "open by more than this many times its usual move for that minute — the median "
            "size of the move from the open over the 20 sessions before. Read at every bar "
            "from 09:35; a position held keeps its exits.\n\n"
            "- A replay reads SPY as the live app would have at that bar: SIP 15 minutes back, "
            "IEX up to the bar (Alpaca, cached under `data/fastfurious/`).\n"
            "- In the signature as `breaker=spy<-3xusual`; a record from before it replays "
            "without it. From 2026-11-18 to 12-03 it only refused buys bar by bar and signed "
            "`nobuy=spy<-3xusual`; no stored run used that.\n"
            "- Unticked, it is off."
        ),
        "sell_on_spy_drop_k": (
            "Exit: sells what is held at market once SPY falls more than this many times its "
            "usual 10-minute move within 10 minutes — the median size of the 10-minute change "
            "at that minute over the 20 sessions before — and stands the session down. Read "
            "at every bar from 09:35 while something is held; flat, it does nothing.\n\n"
            "- A replay reads SPY as the live app would have at that bar: SIP 15 minutes back, "
            "IEX up to the bar (Alpaca, cached under `data/fastfurious/`).\n"
            "- In the signature as `spydrop=10x/10m`; a record from before it replays "
            "without it.\n"
            "- Unticked, it is off."
        ),
        "take_after_minutes": (
            "The take fires only once this many minutes of bars have passed "
            "since the last buy; a buy lower down starts the wait again.\n\n"
            "- In the signature as `take=70%@conf>=15m` while the take is on; a record "
            "from before it replays at 0 (from the first bar).\n"
            "- A record from 2026-09-29 to 10-02 replays the gain gate it was run "
            "under instead, `>=0.2G`: no take until 0.2 of the predicted gain is banked.\n"
            "- 0 takes from the first bar after the buy."
        ),
        "scale_in": (
            "Adds to an open position on the way down while the cash left can pay for "
            "a share: each next buy rests *Next buy step* units lower than the last "
            "— placed only while it is above the stop, which sits under the last "
            "actual fill, and filled only under the last fill. Selling the whole "
            "position resets it to the buy distance.\n\n"
            "- Needs a position size under 100%.\n"
            "- In the signature as `adds=+0.1A` (the step) while it can change a "
            "trade; `adds=half` is the step of 0."
        ),
        "buy_step_k": (
            "How many units lower each buy moves the next one; the whole ladder goes "
            "back to the buy distance once the position is sold out.\n\n"
            "- **0** — half-way to the bottom of the range (reference − 1 unit), the "
            "rule every run before 2026-10-01 replays."
        ),
        "min_win_k": (
            "The session circuit breaker: after a trade closes for no more than this many "
            "× {unit} a share, the run buys nothing else that day.\n\n"
            "- {ticker} starts at **{min_win_k}** — per instrument, since it is only "
            "readable against that symbol's own `buy − sell`.\n"
            "- Judged over the whole position: a momentum take and its runner count as "
            "one trade.\n"
            "- At or over `buy − sell`, every completed trade stands the session down — a "
            "different experiment (one trade a day).\n"
            "- In the signature while it is on, and sweepable."
        ),
        "min_win_on": (
            "Unticked, the run is replayed with no circuit breaker: the levels re-arm after "
            "every trade, and only a stop stands the session down."
        ),
        "breaker_until_revised": (
            "Ticked, a circuit breaker (a weak trade, or on a record from 2026-10-22 to "
            "10-26 a take at or under the buy level) "
            "holds the entries only until the session trades through a predicted boundary "
            "and the forecast is revised, rather than for the rest of the day. In the "
            "signature as `until_revised` while a breaker is on; a record from before it "
            "replays with it off. Never the stop's stand-down."
        ),
    },
)


def _sweep_axes(base: AppleTraderConfig, prefix: str) -> "list[dict]":
    """The axes the user has asked this setup to vary, as `tuning.grid` takes them.

    One control per selected field, and which control depends on what the field
    is. A number gets from/to/step -- the same three boxes the Tuning tab uses,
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
            "numeric pair this finely, use the Tuning tab."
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

    Split from `_render_apple_params` because the Tuning tab renders that same
    form as the base of its own grid and must keep getting one configuration
    back; a sweep inside a sweep is not a thing.
    """
    return _render_apple_sweep(_render_apple_params(symbols, prefix), prefix)


def _render_apple_params(
    symbols: list[str], prefix: str, template: "AppleTraderConfig | None" = None,
    days_off: bool = True,
) -> AppleTraderConfig:
    """One Apple Trader setup: its instrument and rules.

    `symbols` is what the selected datasets carry, used only to mark the
    instruments that can actually be replayed -- the list itself comes from
    what the models were fitted on, since without a model this agent has no
    rules at all. Whether the datasets carry the chosen one is checked before
    anything is queued (see `_rule_agents_missing_ticker`).

    The prefix is per setup, not per app: SimLab renders several of these on
    one page and their widgets must not collide. `template` is a configuration
    the form opens on in place of the pair's current one (`apple_trader_ui.params`).
    Without `days_off` the form has no days-off knob and sits no session out.
    """
    return apple_trader_ui.params(
        symbols,
        apple_trader_ui.FormCopy(prefix=prefix, days_off=days_off, **_APPLE_TRADER_COPY_FIELDS),
        template=template,
    )


_apple_model_label = apple_trader_ui.model_label


def _render_orchestra_setup(symbols: list[str], prefix: str) -> list:
    """One Orchestra setup in the Simulate tab: its pairs, each pair's own
    numbers and the rules they share -- the live form's, under SimLab's copy.
    Not swept: an Orchestra is compared against its pairs' Apple Trader runs and
    other Orchestras as whole configurations, each its own setup."""
    fields = dict(_APPLE_TRADER_COPY_FIELDS)
    fields["help"] = {
        **fields.get("help", {}),
        "pairs": (
            "The (ticker, model) pairs Orchestra watches: day-range pairs (HighLow, "
            "HighLow2) rest levels under their 9:35 forecast, GoodMoments pairs "
            "(GoodMoments and the two hybrids on it) buy on their edge. Every pair's symbol "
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
            "The hybrids only (HighLow2 + GoodMoments, HighLow + GoodMoments): after the "
            "opening window a buy also needs the close at or under the voting model's buy "
            "level, this × its unit under the predicted high."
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

    st.caption(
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
            st.caption(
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
# Tabs 4 & 5 — summary (aggregates) and results (one run at a time)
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
    st.caption("Hover a best return to see the run behind it.")


def _breakdown_bar(labels: list[str], values: list[float], title: str, color: str,
                   tickformat: "str | None" = None) -> go.Figure:
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=color))
    fig = _chart_layout(fig, height=320)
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
    Summary and Results each render their own copy -- hence the key prefix --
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
    own set, separate from Summary's, so a run Summary can see may be one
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
            # Summary's filters are on a hidden tab, remembered for its
            # reopening (`_draw_tab`): forget them there too.
            _forget_kept(["last_run_id"] + [
                f"{prefix}_filter_{dimension}"
                for prefix in ("results", "summary")
                for dimension, *_ in _RUN_FILTERS
            ])
            st.toast(f"Deleted {removed} run{'' if removed == 1 else 's'}",
                     icon=":material/delete_sweep:")
            st.rerun()
        if st.button("Cancel", icon=":material/close:"):
            st.rerun()


def render_summary_tab() -> None:
    all_runs = _runs()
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
        st.caption(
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
    all_runs = _runs()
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
    # The tab is not drawn while hidden (`_draw_tab`), and an unkeyed picker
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
# Tab — drift
# ---------------------------------------------------------------------------

_DRIFT_GROUP_LABELS = {sim_drift.DAY: "Day", sim_drift.WEEK: "Week"}
# One colour per instrument, assigned from the chosen list rather than per
# chart, so a symbol keeps its colour all the way down the tab and the eye can
# follow it from one model's chart into the next.
_DRIFT_SERIES_COLORS = (
    PALETTE["accent"], PALETTE["orange"], PALETTE["up"],
    "#c084fc", "#f472b6", "#facc15",
)
# What one press of Update covered: the tape, the instruments, and the stored
# bars behind them. Any of the three changing would make the numbers on screen
# stale, and recomputing them means loading PyTorch and LightGBM -- so the tab
# asks for the button again rather than doing that on a rerun nobody asked for.
_DRIFT_SCOPE_KEY = "drift_scope"
_DRIFT_UPDATED_KEY = "drift_updated_at"
# Above this many sessions in one series, the dots go and the line stays --
# `intraday_vol` is scored on the whole daily history, which is years of it.
_DRIFT_MARKER_LIMIT = 60


@st.cache_data(show_spinner=False)
def _drift_result(model_key: str, ticker: str, feed: str, signature: tuple) -> dict:
    """One model's per-session metrics on one instrument's stored tape.

    Keyed on the stored bars and the saved model file (`drift.signature`), so a
    new download or a retrain recomputes and nothing else does -- which is what
    makes Update cheap the second time: the pairs where neither has moved come
    straight back out. Scoring loads the model, PyTorch for the day-range
    bundle, which is why the tab computes on request rather than whenever
    SimLab reruns.
    """
    return sim_drift.MODELS[model_key].evaluate(ticker, feed)


def _drift_color(ticker: str, tickers: "list[str]") -> str:
    index = tickers.index(ticker) if ticker in tickers else 0
    return _DRIFT_SERIES_COLORS[index % len(_DRIFT_SERIES_COLORS)]


def _drift_scope(feed: str, symbols: "list[str]") -> tuple:
    """Everything an update would be computed from, as one comparable value.

    The saved model files are in it as well as the stored bars, so retraining a
    bundle marks the tab stale on its own -- the case the old single-model view
    needed an explicit "Recompute" button for.
    """
    return (feed, tuple(symbols), tuple(
        sim_drift.signature(model_key, ticker, feed)
        for model_key, ticker in sim_drift.pairs(feed, symbols)
    ))


def _drift_update(feed: str, symbols: "list[str]") -> None:
    """Score every model on every chosen instrument, with the progress visible.

    Every pair goes through `_drift_result`, so this is one cache fill rather
    than a separate code path -- a pair already scored on unchanged bars costs
    a dictionary lookup, and only the new work shows on the bar.
    """
    todo = sim_drift.pairs(feed, symbols)
    progress = st.progress(0.0, text="Scoring…")
    for done, (model_key, ticker) in enumerate(todo):
        model = sim_drift.MODELS[model_key]
        progress.progress(done / len(todo), text=f"{model.label} · {ticker}")
        _drift_result(model_key, ticker, feed, sim_drift.signature(model_key, ticker, feed))
    progress.empty()
    st.session_state[_DRIFT_SCOPE_KEY] = _drift_scope(feed, symbols)
    st.session_state[_DRIFT_UPDATED_KEY] = datetime.now().strftime("%H:%M:%S")


def _drift_scoreboard(feed: str, symbols: "list[str]") -> "list[dict]":
    """Every (model, instrument) pair, with its rows, its cutoffs and its notes.

    Read out of the cache Update filled, so this runs on every rerun of the tab
    without rescoring anything.
    """
    board = []
    for model_key, ticker in sim_drift.pairs(feed, symbols):
        model = sim_drift.MODELS[model_key]
        result = _drift_result(
            model_key, ticker, feed, sim_drift.signature(model_key, ticker, feed)
        )
        training = model.training(ticker)
        board.append({
            "model": model,
            "ticker": ticker,
            "rows": result.get("rows") or [],
            "notes": result.get("notes") or [],
            "cutoffs": training.get("cutoffs") or [],
            "references": training.get("references") or [],
        })
    return board


def _drift_signed(metric, value: "float | None") -> str:
    """A change in a metric's own units, always with its sign."""
    return "—" if value is None else metric.fmt.replace("%", "%+", 1) % value


def _drift_verdict(metric, test) -> str:
    """One test as a sentence: whether it moved, which way, and by how much.

    "Worse" rather than "up" wherever the metric has a good direction, because
    up is bad for an error and good for a correlation and nobody should have to
    remember which column they are in. A bias has no good direction -- only
    zero is -- so it only ever *changed*.
    """
    if test.p is None:
        return f"Not tested — {test.note}"
    if not test.significant:
        return f"No significant change (p {test.p:.2f})"
    worse = sim_drift.worsened(metric, test.statistic)
    headline = {True: "Worse", False: "Better", None: "Changed"}[worse]
    moved = "rising" if test.statistic > 0 else "falling"
    effect = (
        f", {_drift_signed(metric, test.effect)} {test.effect_label}"
        if test.effect is not None else ""
    )
    return f"{headline} — {moved}{effect} (p {test.p:.3f})"


def _drift_row(entry: dict, metric) -> dict:
    """One (model, instrument) pair as a table row, for one metric.

    The two means share a cell as `inside → after`, which is the comparison
    anyone reads them for and costs one column instead of three; where a store
    sits entirely on one side of a cutoff -- which two of the three models do --
    the empty half says so at a glance.
    """
    assessment = sim_drift.assess(entry["rows"], metric, entry["cutoffs"])
    inside, after = assessment["parts"]["inside"], assessment["parts"]["after"]

    def mean(part: dict) -> str:
        return metric.fmt % part["mean"] if part["n"] else "—"

    return {
        # Without the project in brackets: the section below says which model
        # this is at length, and here it costs the column its readable width.
        "Model": entry["model"].label.split(" (")[0],
        "Instrument": entry["ticker"],
        "Metric": metric.name,
        "Sessions": assessment["n"],
        "In training → after": f"{mean(inside)} → {mean(after)}",
        "Trend over time": _drift_verdict(metric, assessment["trend"]),
        "Across the cutoff": _drift_verdict(metric, assessment["split"]),
    }


def _drift_table(rows: "list[dict]", drop: "tuple[str, ...]" = ()) -> None:
    """The scoreboard, with the two verdict columns given the room to be read.

    Widths set rather than left to the grid: the verdicts are sentences and the
    numbers are four characters, and the browser's guess gives them equal thirds
    and truncates the only two columns anyone opened the tab for.
    """
    text = st.column_config.TextColumn
    st.dataframe(
        pd.DataFrame([{k: v for k, v in r.items() if k not in drop} for r in rows]),
        hide_index=True, width="stretch", column_config={
            "Model": text("Model", width="medium"),
            "Instrument": text("Instrument", width="small"),
            "Metric": text("Metric", width="medium"),
            "Sessions": st.column_config.NumberColumn("Sessions", width="small"),
            "In training → after": text(
                "In training → after", width="medium",
                help="The metric's mean on the sessions the model saw in training and on "
                     "the ones after its last cutoff. One side empty means the whole "
                     "store falls on the other.",
            ),
            "Trend over time": text(
                "Trend over time", width="large",
                help="Mann–Kendall on the per-session values: is the metric going "
                     "anywhere over the whole scored stretch?",
            ),
            "Across the cutoff": text(
                "Across the cutoff", width="large",
                help="Mann–Whitney U on the sessions after the model's last training "
                     "cutoff against the ones inside it: is it worse where it is blind?",
            ),
        },
    )


def render_drift_tab() -> None:
    st.caption(
        "How every saved model's accuracy moves over time on the sessions SimLab has "
        "stored, session by session or week by week, against the dates its training data "
        "ended. Each session is scored the way a live run would have seen it — daily "
        "history strictly before the day, that day's opening print and minutes — and "
        "compared with what the day actually did. A model is only really being tested to "
        "the right of its last cutoff."
    )

    col_feed, col_symbols, col_group = st.columns([1, 3, 1], vertical_alignment="bottom")
    feed = col_feed.selectbox(
        "Tape", list(sim_data.FEEDS), key="drift_feed",
        help="Which stored bars to score on. The same day on two tapes is two sets of bars.",
    )
    stored = sim_drift.stored_symbols(feed)
    if not stored:
        st.info(
            f"Nothing stored on the `{feed}` tape. Download a dataset in the Datasets tab."
        )
        return
    symbols = col_symbols.multiselect(
        "Instruments", stored, default=sim_drift.default_symbols(feed),
        key=f"drift_symbols_{feed}",
        help="Every model is scored on every instrument it exists for. The default is the "
             "symbols a per-instrument model was actually fitted for; the open-profile "
             "pack transfers, so it can be scored on any of them.",
    )
    by = col_group.segmented_control(
        "Group by", list(_DRIFT_GROUP_LABELS), format_func=_DRIFT_GROUP_LABELS.get,
        default=sim_drift.DAY, key="drift_group",
    ) or sim_drift.DAY
    if not symbols:
        st.info("Choose at least one instrument.")
        return

    todo = sim_drift.pairs(feed, symbols)
    scope = _drift_scope(feed, symbols)
    current = st.session_state.get(_DRIFT_SCOPE_KEY) == scope
    col_button, col_status = st.columns([1, 4], vertical_alignment="bottom")
    if col_button.button(
        "Update", type="primary" if not current else "secondary",
        icon=":material/refresh:", key="drift_update", width="stretch",
        help="Score every model on every chosen instrument. Pairs whose stored bars have "
             "not changed and whose model file has not been retrained come back out of "
             "the cache.",
    ):
        _drift_update(feed, symbols)
        st.rerun()
    if not current:
        col_status.caption(
            f":material/info: {len(todo)} model–instrument pair"
            f"{'s' if len(todo) != 1 else ''} to score across {len(sim_drift.MODELS)} models"
            + (
                " — the stored bars or a model file have changed since the last update."
                if st.session_state.get(_DRIFT_SCOPE_KEY) is not None
                else ". Scoring loads the models, so it runs when asked."
            )
        )
        return
    col_status.caption(
        f":material/check_circle: Updated at {st.session_state.get(_DRIFT_UPDATED_KEY, '—')} · "
        f"{len(todo)} model–instrument pair{'s' if len(todo) != 1 else ''} · cached until the "
        "stored bars or a model file change"
    )

    board = _drift_scoreboard(feed, symbols)
    st.markdown("#### Overview")
    st.caption(
        "Each model by the one number the ML Models tab grades it on, measured again on "
        "the stored sessions. Two rank tests on the per-session values ask whether it has "
        "actually moved: a Mann–Kendall trend over the whole stretch, and a Mann–Whitney U "
        "either side of the model's last training cutoff. Significant means p < "
        f"{sim_drift.ALPHA:g}. The metrics are **not comparable across rows** — a MAE as "
        "a share of ADR and an EMD in bps answer different questions."
    )
    scored = [
        _drift_row(entry, entry["model"].headline_metric)
        for entry in board if entry["rows"]
    ]
    if scored:
        _drift_table(scored)
    else:
        st.warning(
            f"Nothing on the `{feed}` tape could be scored. Each model says why in its "
            "section below — usually a missing model file or a missing dependency."
        )

    for model_key, model in sim_drift.MODELS.items():
        entries = [e for e in board if e["model"].key == model_key]
        st.markdown(f"#### {model.label}")
        st.caption(model.summary)
        st.caption(f":material/neurology: On the ML Models tab — {model.catalogue_metric}")
        if not entries:
            # Headed and explained rather than dropped: a model quietly missing
            # from the tab reads as a model that has nothing wrong with it.
            st.info(
                f"None of the chosen instruments has a {model.label} model"
                + (f" — it exists for {', '.join(model.tickers)}." if model.tickers else ".")
            )
            continue
        metrics = {m.key: m for m in model.metrics}
        metric = metrics[st.selectbox(
            "Metric", list(metrics), format_func=lambda k: metrics[k].label,
            key=f"drift_metric_{model_key}",
        )]
        if metric.help:
            st.caption(metric.help)
        charted = [e for e in entries if any(r.get(metric.key) is not None for r in e["rows"])]
        if not charted:
            st.warning(
                f"No stored session on `{feed}` could be scored for this metric."
                + ("".join(f" {n}" for e in entries for n in e["notes"]))
            )
            continue
        st.plotly_chart(
            _drift_chart(charted, metric, by, symbols),
            key=f"drift_chart_{model_key}_{metric.key}_{by}_{feed}",
        )
        _drift_references(charted, metric)
        if metric.key != model.headline:
            _drift_table([_drift_row(e, metric) for e in charted], drop=("Model",))
        with st.expander(f"{model.label} — session detail"):
            _drift_detail(charted, metric, by)


def _drift_references(entries: "list[dict]", metric) -> None:
    """What the model's own evaluation said, in the metric's units.

    The chart draws these as dotted lines and the line cannot carry the
    sentence explaining what window the number came off, which is the part that
    decides whether it is a fair thing to be measured against.
    """
    # Grouped on the label and the sentence, not on the value: each ticker's
    # day-range bundle was graded on its own test window, so three references
    # differ only in their number and repeating the sentence three times is how
    # a useful caption becomes an unread one.
    seen: "dict[tuple, list]" = {}
    for entry in entries:
        for ref in (r for r in entry["references"] if r.metric == metric.key):
            seen.setdefault((ref.label, ref.note), []).append((entry["ticker"], ref.value))
    if not seen:
        return
    parts = []
    for (label, note), found in seen.items():
        shared = len({value for _, value in found}) == 1 and len(found) == len(entries)
        values = (
            metric.fmt % found[0][1] if shared
            else ", ".join(f"{ticker} {metric.fmt % value}" for ticker, value in found)
        )
        parts.append(f"**{label}** {values}" + (f" — {note}" if note else ""))
    st.caption(":material/flag: " + " · ".join(parts))


def _drift_detail(entries: "list[dict]", metric, by: str) -> None:
    """Per-instrument: what was scored, what could not be, and the period means."""
    for entry in entries:
        st.markdown(f"**{entry['ticker']}**")
        for note in entry["notes"]:
            st.caption(f":material/info: {note}")
        if entry["cutoffs"]:
            st.caption(" · ".join(
                f"**{c.label}** {c.date}" + (f" — {c.note}" if c.note else "")
                for c in sorted(entry["cutoffs"], key=lambda c: c.date)
            ))
        groups = sim_drift.aggregate(entry["rows"], metric.key, by)
        number = st.column_config.NumberColumn
        st.dataframe(
            pd.DataFrame([{
                "period": g["label"],
                "sessions": g["n"],
                "mean": g["mean"],
                "min": g["min"],
                "max": g["max"],
                "data": (
                    "in training" if sim_drift.in_training(g["end"], entry["cutoffs"])
                    else "after cutoff"
                ),
            } for g in groups]),
            hide_index=True, width="stretch", column_config={
                "period": _DRIFT_GROUP_LABELS[by],
                "sessions": "Sessions",
                "mean": number(f"Mean {metric.unit}".strip(), format=metric.fmt),
                "min": number("Min", format=metric.fmt),
                "max": number("Max", format=metric.fmt),
                "data": "Data",
            },
        )


def _drift_chart(entries: "list[dict]", metric, by: str, tickers: "list[str]") -> go.Figure:
    """One model's metric over time, one instrument per colour.

    A chart per model rather than one for everything: within a model the
    instruments share units and are worth reading against each other, and across
    models they are a MAE as a share of ADR and an EMD in bps on the same axis,
    which would be a chart that lies.

    Two things the single-instrument version did not have to think about.
    Instruments that stopped learning on the same day -- which is every one of
    them for the two models fitted on a shared window -- get *one* cutoff line
    naming them all, because three dashed lines on the same date and three
    labels in the same place read as neither. And the training stretch is shaded
    only when there is one instrument on the chart, since overlapping
    rectangles shade nothing in particular.
    """
    fig = go.Figure()
    single = len(entries) == 1
    dates: "list[str]" = []
    # Both collected rather than drawn in the loop, and both keyed on the thing
    # itself: the open-profile pack is one model graded once, so three
    # instruments carry the same two reference numbers and the same cutoff, and
    # drawing them per instrument means six lines where there are two facts.
    marks: "dict[str, dict]" = {}          # cutoff date -> instruments, label
    refs: "dict[tuple, dict]" = {}         # (label, value) -> instruments
    for entry in entries:
        ticker, colour = entry["ticker"], _drift_color(entry["ticker"], tickers)
        rows = sorted(
            (r for r in entry["rows"] if r.get(metric.key) is not None),
            key=lambda r: r["date"],
        )
        own = [r["date"] for r in rows]
        dates += own
        weekly = by == sim_drift.WEEK
        # Three years of daily bars with a dot on every one of them is a
        # hairball, and the dots carry nothing the line does not.
        crowded = len(own) > _DRIFT_MARKER_LIMIT
        fig.add_trace(go.Scatter(
            x=own, y=[r[metric.key] for r in rows],
            mode="markers" if weekly else ("lines" if crowded else "lines+markers"),
            name=f"{ticker} · session" if weekly else ticker, legendgroup=ticker,
            opacity=0.3 if weekly else (0.75 if crowded else 1.0),
            marker=dict(size=4 if crowded else 6, color=colour),
            line=dict(color=colour, width=1.0 if crowded else 1.5),
            hovertemplate=(
                f"<b>{ticker}</b> %{{x|%a %d %b %Y}}<br>{metric.label}: "
                f"%{{y:{metric.hover}}}<extra></extra>"
            ),
        ))
        if weekly:
            groups = sim_drift.aggregate(rows, metric.key, by)
            fig.add_trace(go.Scatter(
                x=[g["start"] for g in groups], y=[g["mean"] for g in groups],
                mode="lines+markers", name=f"{ticker} · weekly mean", legendgroup=ticker,
                marker=dict(size=8, color=colour), line=dict(color=colour, width=2.5),
                customdata=[[g["label"], g["n"]] for g in groups],
                hovertemplate=(
                    f"<b>{ticker}</b> %{{customdata[0]}}<br>{metric.label}: "
                    f"%{{y:{metric.hover}}}<br>%{{customdata[1]}} sessions<extra></extra>"
                ),
            ))
        for ref in (r for r in entry["references"] if r.metric == metric.key):
            key = (ref.label, round(ref.value, 9))
            refs.setdefault(key, {"value": ref.value, "label": ref.label, "tickers": []})
            refs[key]["tickers"].append(ticker)
        cutoffs = sorted(entry["cutoffs"], key=lambda c: c.date)
        if single and cutoffs and own:
            fig.add_shape(
                type="rect", xref="x", yref="paper", y0=0, y1=1, line_width=0,
                x0=min([*own, cutoffs[0].date]), x1=cutoffs[-1].date,
                fillcolor="rgba(148,163,184,0.10)", layer="below",
            )
        for cutoff in (cutoffs if single else cutoffs[-1:]):
            mark = marks.setdefault(cutoff.date, {"tickers": [], "label": cutoff.label})
            mark["tickers"].append(ticker)
    first = min(dates)
    for i, (day, mark) in enumerate(sorted(marks.items())):
        named = mark["tickers"]
        colour = (
            _drift_color(named[0], tickers) if not single and len(named) == 1
            else PALETTE["down"]
        )
        fig.add_shape(
            type="line", xref="x", yref="paper", x0=day, x1=day, y0=0, y1=1,
            line=dict(color=colour, dash="dash", width=1.5),
        )
        fig.add_annotation(
            xref="x", yref="paper", x=day, y=1.0 - 0.07 * i, showarrow=False,
            # A cutoff before the first scored session sits on the left edge,
            # where a right-anchored label runs off the chart. Hang it off the
            # inside of its line instead.
            xanchor="left" if day <= first else "right",
            yanchor="top", font=dict(color=colour, size=11),
            text=(
                f" {mark['label']} {day} " if single
                else f" {', '.join(named)} trained through {day} "
            ),
        )
    for i, ref in enumerate(sorted(refs.values(), key=lambda r: r["value"])):
        named = ref["tickers"]
        shared = single or len(named) == len(entries)
        colour = (
            PALETTE["muted"] if len(named) > 1 and not single
            else _drift_color(named[0], tickers)
        )
        fig.add_hline(y=ref["value"], line=dict(color=colour, dash="dot", width=1.5))
        fig.add_annotation(
            # Staggered leftwards rather than all at x=1: two references within
            # a rounding error of each other land on the same pixel otherwise,
            # and a model graded against a baseline always has two.
            xref="paper", x=1.0 - 0.15 * i, y=ref["value"], showarrow=False,
            xanchor="right", yanchor="bottom", font=dict(color=colour, size=11),
            text=(ref["label"] if shared else f"{', '.join(named)} · {ref['label']}")
                 + " " + metric.fmt % ref["value"],
        )
    # Fitted to what is drawn: autorange pads a date axis by weeks, which put an
    # empty month in front of the first cutoff.
    pad = timedelta(days=3)
    fig.update_xaxes(
        type="date", rangebreaks=[dict(bounds=["sat", "mon"])],
        range=[
            (date.fromisoformat(min([*dates, *marks])) - pad).isoformat(),
            (date.fromisoformat(max(dates)) + pad).isoformat(),
        ],
    )
    fig.update_yaxes(title=f"{metric.label} {metric.unit}".strip())
    fig.update_layout(title=(
        f"{entries[0]['ticker']} · " if single else ""
    ) + f"{metric.label} by {_DRIFT_GROUP_LABELS[by].lower()}")
    return _chart_layout(fig, height=440)


# ---------------------------------------------------------------------------
# Tab — tuning
# ---------------------------------------------------------------------------

_TUNE_PREFIX = "tune"
# The New tuning job form filled from a past job ("Fill new job form" on its
# results): {"count", "job_id", "label", "spec"}, spec None once "Start from
# the current configuration" is clicked. Every widget key of the form ends with
# the count (`_tuning_form_suffix`), so each fill draws fresh widgets, which
# open on the job's values -- widgets already drawn would keep what they hold.
_TUNE_FORM_FROM = "tune_form_from"


def _tuning_form_suffix() -> str:
    found = st.session_state.get(_TUNE_FORM_FROM)
    return f"_from{found['count']}" if found else ""


def _tuning_fill_form(job_id: str, label: str, spec: "dict | None") -> None:
    """on_click of "Fill new job form" (and, with no spec, of "Start from the
    current configuration"): the form opens on `spec` on this run."""
    count = int((st.session_state.get(_TUNE_FORM_FROM) or {}).get("count", 0)) + 1
    st.session_state[_TUNE_FORM_FROM] = {
        "count": count, "job_id": job_id, "label": label, "spec": spec,
    }
    if spec is not None:
        st.toast(
            "The New tuning job form at the top of the tab is filled from this job.",
            icon=":material/edit_note:",
        )


def _tuning_fill_refusal(spec: dict) -> "str | None":
    """Why the form cannot open on a job's configuration, or None if it can:
    the same configurations "Set as current configuration" refuses -- a rule
    kept only so old records replay has no knob, and the form would carry it
    into the new job unseen."""
    try:
        return base_error(sim_tuning.make_config(spec["base"], {}))
    except (KeyError, TypeError, ValueError) as exc:
        return f"Its configuration does not decode ({exc})."


def _tuning_fill_spec(spec: dict) -> dict:
    """What "Fill new job form" fills: the job as submitted, a merged one over
    its newest ranges (`tuning.merge_jobs`) -- the union of its ranges is
    mostly combinations none of its jobs swept, and the form would sweep them."""
    if not spec.get("grids"):
        return spec
    return {**{k: v for k, v in spec.items() if k != "grids"}, "axes": spec["grids"][-1]}


def _tuning_ranges_text(axes: list[dict]) -> str:
    """One grid's ranges, "Buy 0.30–0.85 × Sell 0.05–0.45"."""
    parts = []
    for axis in axes:
        ticks = [sim_tuning.axis_tick(axis["name"], v) for v in axis["values"]]
        shown = (
            "/".join(ticks) if axis["name"] in sim_tuning.CHOICES or len(ticks) < 3
            else f"{ticks[0]}–{ticks[-1]}"
        )
        parts.append(f"{_tuning_param_label(axis['name'])} {shown}")
    return " × ".join(parts)


def _tuning_merged_note(job: dict) -> str:
    """A merged job's caption: what it was merged from, and why some squares
    are blank (`tuning.merge_jobs`)."""
    spec = job["spec"]
    ranges = "; ".join(_tuning_ranges_text(g) for g in spec.get("grids") or [spec["axes"]])
    others = ", ".join(f"`{m['job_id']}`" for m in job["merged"])
    return (
        f":material/merge: Merged with {others} — the same configuration, datasets and "
        f"cash over other ranges: {ranges}. A combination of values from different "
        "ranges was never swept, so its square is blank; an added dataset is swept over "
        "these ranges only. Where they overlap, the oldest job's replays are kept."
    )


def _tuning_filled_range(name: str, values: "list | None") -> tuple:
    """A past job's values of one numeric axis as from/to/step, inside what the
    boxes take; the axis's default range without them."""
    tunable = sim_tuning.TUNABLES[name]
    if not values:
        return tunable.default_range
    ordered = sorted(values)
    step = round(ordered[1] - ordered[0], 6) if len(ordered) > 1 else tunable.default_range[2]

    def inside(value: float) -> float:
        return min(max(value, tunable.minimum), tunable.maximum)

    return inside(ordered[0]), inside(ordered[-1]), min(max(step, tunable.step), tunable.maximum)


def _tuning_param_label(name: str) -> str:
    """An axis's name without its unit, for tables, titles and captions."""
    return sim_tuning.axis_title(name)


def _tuning_value(name: str, value) -> str:
    """One value on an axis: a formatted number, or a rule under its own name."""
    return sim_tuning.value_label(name, value)


def _tuning_values_text(values: "dict | None") -> str:
    """One cell's settings, for the selection's caption and chart title.

    In the chart's tick form rather than the form's: both of the places this
    appears sit next to a heatmap axis or a `config_signature`, and a cell that
    the grid calls `brownian` and the table calls "Brownian extension,
    volatility implied by ADR" reads as two different things.
    """
    if not values:
        return "—"
    return ", ".join(
        f"{_tuning_param_label(n)} {sim_tuning.axis_tick(n, v)}" for n, v in values.items()
    )


def _tuning_metric_text(metric: str, value) -> str:
    if value is None:
        return ""
    if metric in ("profit", "per_session", "worst_day"):
        return f"{value:+,.0f}"
    if metric == "return_pct":
        return f"{value:+.2f}%"
    return f"{value:g}"


# Settings a derived grid can differ by that are not numbers, in the short
# form `config_signature` writes them as — `breach=brownian`, `contain` —
# since that is what they are called everywhere else in this app.
_SHORT_FIELD_LABELS = {
    "breach_update": "breach",
    "breach_hold_bars": "held bars",
    "breach_hold_k": "held past",
    "breach_reach_k": "reach",
    "breach_decay": "decay",
    "breach_rearm": "rearm",
    "level_unit": "unit",
    "contain_range": "contain",
    "breach_exit": "breach exit",
    "take_trigger": "take on",
}


def _field_text(name: str, value) -> str:
    """One configuration field as `label value`, compactly enough for a label."""
    if name in sim_tuning.TUNABLES:
        return f"{_tuning_param_label(name)} {_tuning_value(name, value)}"
    return f"{_SHORT_FIELD_LABELS.get(name, name)} {value}"


def _derived_discriminators(jobs: list[dict]) -> dict[str, str]:
    """For each derived grid, the shared settings that tell it from its look-alikes.

    Several grids over the same instrument, axes and dataset are common and
    read identically otherwise — the run store holds one momentum sweep per
    breach policy, say. What separates them is a setting none of them sweeps,
    so it appears nowhere else in the label; this diffs the base configurations
    within each look-alike group and names only the fields that actually move.

    The base configurations are diffed rather than their signatures because a
    signature omits a setting that is switched off, and "off" is exactly the
    variant that would otherwise have nothing to show.
    """
    groups: dict[tuple, list[dict]] = {}
    for job in jobs:
        if not sim_tuning.is_derived(job):
            continue
        spec = job["spec"]
        key = (
            spec["base"]["ticker"],
            tuple(a["name"] for a in spec["axes"]),
            tuple(sim_tuning.dataset_names(spec)),
        )
        groups.setdefault(key, []).append(job)
    text: dict[str, str] = {}
    for group in groups.values():
        if len(group) < 2:
            continue
        axes = {a["name"] for a in group[0]["spec"]["axes"]}
        moving = [
            name
            for name in group[0]["spec"]["base"]
            if name not in axes
            and len({json.dumps(j["spec"]["base"].get(name), default=str) for j in group}) > 1
        ]
        for job in group:
            text[job["job_id"]] = ", ".join(
                _field_text(name, job["spec"]["base"].get(name)) for name in moving
            )
    return text


def _tuning_headline_parts(job: dict, markdown: bool) -> list[str]:
    """The numbers in a job's name: what the options table under it opens on
    (`tuning.headline`) -- the special sessions its switches leave out sat out,
    the same best-profit and best-Sharpe combinations, which need not be one.
    It follows those switches, as it does every dataset swept. Not the
    breach-day ones: no configuration can trade only those sessions, so a
    profit over them is a way to read the job and not what it made."""
    read = sim_tuning.headline(job, _tuning_days_out(job))
    cell = read["profit"]
    if cell is None:
        return []
    rate = sim_tuning.win_rate(cell)
    daily = sim_tuning.daily_profit(cell)
    ratio = sim_tuning.sharpe(read["sharpe"])
    # Escaped in markdown, where a bare "$" opens a formula.
    dollar = "\\$" if markdown else "$"
    parts = [
        f"win {rate:.0f}%" if rate is not None else "win —",
        f"{'−' if daily < 0 else '+'}{dollar}{abs(daily):,.2f}/day",
        "best Sharpe " + (
            "—" if ratio is None else f"{'−' if ratio < 0 else ''}{abs(ratio):.2f}"
        ),
    ]
    # A grid no job swept says how much of it is filled after its ranges.
    if read["swept"] < read["combos"] and not sim_tuning.is_derived(job):
        parts.append(f"only {read['swept']:,} of {read['combos']:,} combinations swept")
    return parts


def _markdown_text(text: str) -> str:
    """Text somebody else wrote, as it reads: nothing in it is markdown."""
    return re.sub(r"([\\`*_{}\[\]()#~$:<>|])", r"\\\1", text)


def _tuning_about(job: dict, described: "dict[str, str]") -> str:
    """What a job is about, in its name: what it does differently from the
    first job of its pair where the pair has several (`described`,
    `job_descriptions.descriptions`) -- those mostly sweep the same parameters,
    and read as one job by them -- else the parameters it sweeps."""
    return described.get(job["job_id"]) or " × ".join(
        _tuning_param_label(a["name"]) for a in job["spec"]["axes"]
    )


def _tuning_job_order(job: dict) -> tuple:
    """Jobs by instrument and model, a pair's in the order they started -- so
    the first is the one the others are described against."""
    base = job["spec"]["base"]
    return (
        base["ticker"].casefold(), _apple_model_label(base.get("model_key", "")).casefold(),
        sim_tuning.is_derived(job), job.get("created_at") or "",
    )


def _tuning_job_label(
    job: dict, markdown: bool = True, detail: str = "",
    described: "dict[str, str] | None" = None,
) -> str:
    """One job as a line: the instrument, the win rate and the profit a session
    of its best-profit combination and the best Sharpe ratio any combination
    has (`_tuning_headline_parts`), the model in its colour, what the job is
    about (`_tuning_about`) and when it started."""
    spec = job["spec"]
    about = _tuning_about(job, described or {})
    ticker = spec["base"]["ticker"]
    # The model is part of what a grid is about -- the same levels mean
    # different prices under the day-range and the high/low forecast -- and the
    # picker otherwise shows two jobs of one ticker as the same line.
    model = _apple_model_label(spec["base"].get("model_key", ""))
    if markdown:
        ticker, about = f"**{ticker}**", _markdown_text(about)
        color = _ml_model_text_color(spec["base"].get("model_key", ""))
        model = f':color[{model}]{{foreground="{color}"}}'
    head = " · ".join([ticker, *_tuning_headline_parts(job, markdown), model, about])
    started = (job.get("created_at") or "")[:16].replace("T", " ")
    # No dataset names: a job's datasets change as they are added and dropped,
    # and the results below list them anyway.
    if sim_tuning.is_derived(job):
        filled = len(job["cells"].get(sim_tuning.dataset_names(spec)[0]) or ())
        total = len(sim_tuning.grid(spec["axes"]))
        route = f"{filled}/{total} cells from stored runs"
        return " · ".join(
            part for part in (head, route, detail, f"newest run {started} UTC") if part
        )
    return f"{head} · {started} UTC"


def render_tuning_tab() -> None:
    st.caption(
        "Sweep a grid of Apple Trader's parameters over one or more datasets — a heatmap "
        "per dataset, then their sum — and see where the current configuration sits and "
        "which combinations made the most, the steadiest and the most often. Every cell "
        "is a full replay through the same engine and trader as "
        "Simulate — market fills, the managed exit, the flatten — so a cell's number is "
        "what a Simulate run of that configuration would show. A square shows its profit "
        "a session, every session counted, traded or not, and under it (±) the standard "
        "deviation of its sessions' profits. A finished job takes a "
        "new dataset (a new week, say) with the same settings, and datasets can be "
        "dropped again — or added to every job at once under **Sweep missing datasets**."
    )
    _render_tuning_jobs()
    submitted = sim_tuning.list_jobs()
    # Jobs that are one grid in several ranges, finished before a worker
    # merged its own as it finished (`tuning.merge_jobs`; nothing while a job
    # or a sweep runs).
    merges = sim_tuning.merge_jobs(submitted)
    for merge in merges:
        st.toast(
            f"Merged {', '.join(merge['merged'])} into {merge['into']}: the same "
            "configuration over other ranges.",
            icon=":material/merge:",
        )
    if merges:
        submitted = sim_tuning.list_jobs()
    if job_descriptions.write_missing(submitted):
        st.fragment(run_every=1.0)(_await_job_descriptions)()
    # Keyed by the fill, so a fill opens the form even if it was collapsed.
    with st.expander(
        "New tuning job", icon=":material/tune:",
        expanded=not submitted or _TUNE_FORM_FROM in st.session_state,
        key=f"tune_new_job{_tuning_form_suffix()}",
    ):
        _render_tuning_form()
    # Drawn only while open: costing the plan scores every job's grid against
    # the run store, a couple of seconds over twenty jobs.
    sweep = st.expander(
        "Sweep missing datasets", icon=":material/playlist_add:",
        key="tune_sweep_missing", on_change="rerun",
    )
    with sweep:
        if sweep.open:
            _render_tuning_sweep(submitted)
    # Derived grids are offered beside the submitted jobs rather than in their
    # own section: they answer the same question in the same shape, and the
    # useful comparison is between a grid somebody swept and a grid the store
    # already held -- which is hard to make across two lists.
    jobs = submitted + _derived_jobs(sim_results.store_signature())
    if jobs:
        st.divider()
        _render_tuning_results(jobs)


def _await_job_descriptions() -> None:
    """Draws the tab again once the lines a job is named by are written."""
    if not job_descriptions.writing():
        st.rerun()


@st.cache_data(show_spinner=False)
def _derived_jobs(signature: tuple) -> list[dict]:
    # `signature` is the cache key and is deliberately unused -- see `_load_runs`.
    # Cached because assembling these scores every run that lands on a grid, and
    # the tab re-renders on every widget touch.
    return sim_tuning.derived_jobs(_load_runs(signature))


def _render_tuning_jobs() -> None:
    # Refreshes itself while a job or a sweep runs, like the experiment
    # pipeline, and renders statically once nothing is running. A sweep counts
    # on its own: between two of its jobs nothing else is running.
    running = sorted(
        j["job_id"] for j in sim_tuning.list_jobs() if j["status"] == sim_tuning.RUNNING
    )
    auto_refresh = bool(running) or sim_tuning.sweep_active(sim_tuning.get_sweep())
    # A full run draws the results below from the store as it is now, so only
    # the card's own reruns need to spot a job that finished. The tab is not
    # drawn while hidden (`_draw_tab`): ids left from when it was last open
    # would read as a finish and draw the whole tab twice on reopening.
    st.session_state["tune_running_ids"] = running
    st.fragment(run_every=3.0 if auto_refresh else None)(
        lambda: _render_tuning_jobs_body(auto_refresh)
    )()


def _render_tuning_jobs_body(auto_refresh: bool) -> None:
    jobs = sim_tuning.list_jobs()
    active = [j for j in jobs if j["status"] == sim_tuning.RUNNING]
    queue = sim_tuning.get_sweep()
    sweeping = sim_tuning.sweep_active(queue)
    running = sorted(j["job_id"] for j in active)
    before = st.session_state.get("tune_running_ids")
    st.session_state["tune_running_ids"] = running
    if auto_refresh and not active and not sweeping:
        st.rerun()  # the last job just finished -- redraw its results below
    if before is not None and set(before) - set(running):
        st.rerun()  # one of several, or one of a sweep's, finished -- likewise
    if not active and not sweeping:
        return
    st.markdown("##### :material/grid_on: Running")
    described = job_descriptions.descriptions(jobs)
    if sweeping:
        _render_tuning_sweep_card(
            queue, {j["job_id"]: _tuning_short_label(j, described) for j in jobs}, active,
        )
    current = sim_tuning.sweep_current(queue)
    for job in sorted(active, key=_tuning_job_order):
        with st.container(border=True):
            st.markdown(_tuning_job_label(job, described=described))
            done = int(job["progress"]["done"])
            total = max(int(job["progress"]["total"]), 1)
            reused = int(job["progress"].get("reused") or 0)
            st.progress(
                min(done / total, 1.0),
                text=f"{done} of {total} replays"
                + (f" ({reused} reused from stored runs)" if reused else ""),
            )
            with st.container(horizontal=True, vertical_alignment="center"):
                line = sim_tuning.last_log_line(job["job_id"])
                if line:
                    st.caption(line)
                if st.button(
                    "Stop", key=f"tune_stop_{job['job_id']}", icon=":material/stop_circle:",
                    help="Kill the worker and its pool. The cells finished so far are kept."
                    + (" The sweep then moves on to its next job."
                       if job["job_id"] == current else ""),
                ):
                    sim_tuning.stop(job["job_id"])
                    st.toast("Tuning job stopped", icon=":material/stop_circle:")
                    st.rerun()


_TUNE_SWEEP_STATUS = {
    sim_tuning.SWEEP_WAITING: "Waiting",
    sim_tuning.RUNNING: "Sweeping",
    sim_tuning.FINISHED: "Done",
    sim_tuning.SWEEP_SKIPPED: "Skipped",
    sim_tuning.FAILED: "Did not finish",
}


def _tuning_duration(seconds: float, short: bool = False) -> str:
    """A rough duration: "roughly 6 min", "roughly 2 h 05 min" (`short`: "6 min")."""
    minutes = max(seconds, 0.0) / 60.0
    if minutes < 1:
        return "<1 min" if short else "under a minute"
    if minutes < 90:
        text = f"{minutes:.0f} min"
    else:
        hours, rest = divmod(round(minutes), 60)
        text = f"{hours} h {rest:02d} min"
    return text if short else f"roughly {text}"


def _tuning_short_label(job: dict, described: "dict[str, str] | None" = None) -> str:
    """Ticker, model and start time, and what sets the job apart from the
    others of its pair where it is `described`: a job in a table (a full label
    is cut off before its start time, and two grids of one model then read the
    same)."""
    spec = job["spec"]
    model = _apple_model_label(spec["base"].get("model_key", ""))
    started = (job.get("created_at") or "")[:16].replace("T", " ")
    about = (described or {}).get(job["job_id"])
    return " · ".join(p for p in (spec["base"]["ticker"], model, about, started) if p)


def _tuning_sweep_rows(queue: dict, labels: dict[str, str]) -> list[dict]:
    return [
        {
            "Status": _TUNE_SWEEP_STATUS.get(item["status"], item["status"]),
            "Job": labels.get(item["job_id"], f"{item['job_id']} (deleted)"),
            "Datasets": ", ".join(d["name"] for d in item["datasets"]),
            "Note": item.get("detail") or "",
        }
        for item in queue["items"]
    ]


def _render_tuning_sweep_card(queue: dict, labels: dict[str, str], active: list[dict]) -> None:
    """The running sweep, in the Running list: how far, which job now, Stop."""
    items = queue["items"]
    left = (sim_tuning.SWEEP_WAITING, sim_tuning.RUNNING)
    done = sum(1 for item in items if item["status"] not in left)
    current = next((item for item in items if item["status"] == sim_tuning.RUNNING), None)
    started = (queue.get("created_at") or "")[:16].replace("T", " ")
    with st.container(border=True):
        st.markdown(
            f"**Sweeping missing datasets** · {len(items)} job{'s' if len(items) != 1 else ''}, "
            f"one at a time · started {started} UTC"
        )
        st.progress(min(done / max(len(items), 1), 1.0), text=f"{done} of {len(items)} jobs done")
        with st.container(horizontal=True, vertical_alignment="center"):
            if current is not None:
                names = ", ".join(d["name"] for d in current["datasets"])
                st.caption(f"Now {labels.get(current['job_id'], current['job_id'])} — {names}")
            elif active:
                st.caption("Waiting for the running tuning job to finish before the next one.")
            else:
                st.caption("Starting the next job…")
            if st.button(
                "Stop the sweep", key="tune_sweep_stop", icon=":material/stop_circle:",
                help="Stops the job it is sweeping now — its finished cells are kept, and "
                "**Sweep missing** on its results replays the rest — and starts no more. "
                "Jobs it has not reached are left as they were, so their datasets are still "
                "missing.",
            ):
                sim_tuning.stop_sweep()
                st.toast("Sweep stopped", icon=":material/stop_circle:")
                st.rerun()
        with st.expander(f"Sweep queue ({len(items)} jobs)", icon=":material/list:"):
            st.dataframe(_tuning_sweep_rows(queue, labels), hide_index=True)


def _tuning_sweep_summary(queue: dict, labels: dict[str, str]) -> str:
    """The last sweep: when, how its jobs ended, and which did not finish --
    those have their datasets now, so this section no longer offers them."""
    started = (queue.get("created_at") or "")[:16].replace("T", " ")
    counts: dict[str, int] = {}
    for item in queue["items"]:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    parts = [
        f"{counts[status]} {word}"
        for status, word in (
            (sim_tuning.FINISHED, "swept"),
            (sim_tuning.SWEEP_SKIPPED, "skipped"),
            (sim_tuning.FAILED, "did not finish"),
            (sim_tuning.SWEEP_WAITING, "not reached"),
        )
        if counts.get(status)
    ]
    ended = "stopped" if queue.get("error") == sim_tuning.STOPPED_ERROR else (
        f"failed ({queue['error']})" if queue.get("error") else "finished"
    )
    unfinished = [
        f"{labels.get(i['job_id'], i['job_id'])} ({i.get('detail') or 'did not finish'})"
        for i in queue["items"] if i["status"] == sim_tuning.FAILED
    ]
    return (
        f"Last sweep, started {started} UTC, {ended}: " + " · ".join(parts) + "."
        + (f" Not finished: {'; '.join(unfinished)} — **Sweep missing** on its results "
           "replays the rest." if unfinished else "")
    )


@st.cache_data(show_spinner=False, max_entries=256)
def _tuning_sweep_cost(key: str, datasets_json: str, signature: tuple, _job: dict) -> dict:
    """`tuning.sweep_cost` plus the row's note, for one job of the sweep table.

    `key` stands in for `_job`, which the cache leaves out of its key (hashing
    a record's cells costs more than the work): it is the job's spec, status
    and progress, so it moves whenever the answer can. `signature` is the run
    store's -- the cache key, deliberately unused, as in `_load_runs`.
    """
    datasets = json.loads(datasets_json)
    prior = sim_tuning.prior_cells(_job["spec"], _runs(), datasets)
    return {
        **sim_tuning.sweep_cost(_job, datasets, prior),
        "note": _tuning_sweep_note(_job, datasets),
    }


def _tuning_sweep_note(job: dict, datasets: list[dict]) -> str:
    """What to know before sweeping `datasets` into this job, or ""."""
    spec = job["spec"]
    notes = []
    if job["status"] == sim_tuning.RUNNING:
        notes.append("running now — swept once it finishes")
    else:
        holes = sim_tuning.missing_replays(job)
        if holes:
            notes.append(f"also replays the {holes:,} it lacks already")
    for added in datasets:
        for have in spec["datasets"]:
            shared = sim_tuning.overlapping_days(added["days"], have["days"])
            if shared:
                notes.append(
                    f"{added['name']} shares {len(shared)} session"
                    f"{'s' if len(shared) != 1 else ''} with {have['name']} (counted twice)"
                )
    feeds = sorted({d["feed"] for d in spec["datasets"]})
    for added in datasets:
        if feeds and added["feed"] not in feeds:
            notes.append(
                f"{added['name']} reads the {added['feed']} tape, the job {', '.join(feeds)}"
            )
    return "; ".join(notes)


def _render_tuning_sweep(jobs: list[dict]) -> None:
    """Add the datasets stored jobs lack to all of them at once, then sweep them.

    Each job takes the chosen datasets that carry its ticker and that it does
    not have, swept with its own configuration, grid and cash -- what "Add and
    sweep" does for one job. The jobs run one after another (`tuning.run_sweep`).
    """
    st.caption(
        "Adds datasets the tuning jobs don't have yet to every job that can take them — "
        "a dataset goes to the jobs whose ticker it carries — and sweeps each with its own "
        "configuration, grid and cash, as **Add and sweep** on a job's results does. "
        "The jobs run one at a time, each on its own workers."
    )
    queue = sim_tuning.get_sweep()
    described = job_descriptions.descriptions(jobs)
    if sim_tuning.sweep_active(queue):
        st.info(
            "A sweep is running — its progress is under **Running** at the top of the tab.",
            icon=":material/hourglass_top:",
        )
        return
    if queue is not None and queue.get("items"):
        st.caption(_tuning_sweep_summary(
            queue, {j["job_id"]: _tuning_short_label(j, described) for j in jobs},
        ))
    # In the results picker's order.
    stored = sorted((j for j in jobs if not sim_tuning.is_derived(j)), key=_tuning_job_order)
    by_name = {d.name: d for d in sim_data.list_datasets()}
    specs = {name: _tuning_dataset_spec(d) for name, d in by_name.items()}
    lacking = {
        d["name"] for item in sim_tuning.sweep_plan(stored, list(specs.values()))
        for d in item["datasets"]
    }
    if not lacking:
        st.caption("Every tuning job has every stored dataset that carries its ticker.")
        return
    # Newest first, the newest picked: the weekly case is one new week.
    options = sorted(lacking, key=lambda n: (str(by_name[n].end), n), reverse=True)
    chosen = st.multiselect(
        "Datasets", options, default=options[:1],
        format_func=lambda n: _tuning_describe_dataset(by_name[n]),
        # A new set of options draws a fresh widget, back on the newest.
        key="tune_sweep_datasets_" + hashlib.sha1("|".join(options).encode()).hexdigest()[:8],
        help="Every stored dataset at least one job lacks. A job takes those of them that "
        "carry its ticker.",
    )
    if not chosen:
        st.caption("Pick a dataset to sweep.")
        return
    plan = sim_tuning.sweep_plan(stored, [specs[n] for n in chosen])
    by_id = {j["job_id"]: j for j in stored}
    signature = sim_results.store_signature()
    costs = {}
    for item in plan:
        job = by_id[item["job_id"]]
        key = json.dumps(
            [job["job_id"], job["status"], job.get("progress"), job["spec"]],
            sort_keys=True, default=str,
        )
        costs[item["job_id"]] = _tuning_sweep_cost(
            key, json.dumps(item["datasets"], sort_keys=True), signature, job,
        )
    frame = pd.DataFrame(
        [
            {
                "job_id": item["job_id"],
                "Sweep": True,
                "Job": _tuning_short_label(by_id[item["job_id"]]),
                "About": _tuning_about(by_id[item["job_id"]], described),
                "Adds": ", ".join(d["name"] for d in item["datasets"]),
                "Replays": costs[item["job_id"]]["replays"],
                "Time": _tuning_duration(costs[item["job_id"]]["seconds"], short=True),
                "Note": costs[item["job_id"]]["note"],
            }
            for item in plan
        ]
    ).set_index("job_id")
    digest = hashlib.sha1(
        json.dumps([[i["job_id"], [d["name"] for d in i["datasets"]]] for i in plan]).encode()
    ).hexdigest()[:8]
    edited = st.data_editor(
        frame, key=f"tune_sweep_jobs_{digest}", hide_index=True,
        disabled=[c for c in frame.columns if c != "Sweep"],
        column_config={
            "Sweep": st.column_config.CheckboxColumn(
                "Sweep", help="Untick a job to leave it out of this sweep.", width="small",
            ),
            "Job": st.column_config.TextColumn(
                "Job", help="Ticker, model and when it started (UTC).",
            ),
            "About": st.column_config.TextColumn(
                "About", help="The parameters it tunes; where the pair has several jobs, what "
                "this one does differently from the first.",
            ),
            "Adds": st.column_config.TextColumn("Adds"),
            "Replays": st.column_config.NumberColumn(
                "Replays", format="%d",
                help="Its grid plus the baseline on every added dataset, less what the run "
                "store already answers; a stopped job's own holes too.",
            ),
            "Time": st.column_config.TextColumn("Time", help="A rough guide, not a promise."),
            "Note": st.column_config.TextColumn("Note"),
        },
    )
    picked = [item for item in plan if bool(edited["Sweep"].get(item["job_id"]))]
    replays = sum(costs[i["job_id"]]["replays"] for i in picked)
    reused = sum(costs[i["job_id"]]["reused"] for i in picked)
    seconds = sum(costs[i["job_id"]]["seconds"] for i in picked)
    waiting = any(j["status"] == sim_tuning.RUNNING for j in stored)
    if picked:
        st.caption(
            f"{replays:,} replays over {len(picked)} job{'s' if len(picked) != 1 else ''}"
            + (f", {reused:,} more already in the run store" if reused else "")
            + f" · {_tuning_duration(seconds)}, one job after another."
            + (" It starts once the tuning job running now finishes." if waiting else "")
        )
    if st.button(
        f"Sweep {len(picked)} job{'s' if len(picked) != 1 else ''}",
        icon=":material/play_arrow:", type="primary", key="tune_sweep_go",
        disabled=not picked,
    ):
        try:
            sim_tuning.start_sweep(picked)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.toast(
                f"Sweeping {', '.join(chosen)} over {len(picked)} job"
                f"{'s' if len(picked) != 1 else ''}",
                icon=":material/playlist_add:",
            )
            st.rerun()


def _tuning_dataset_spec(dataset) -> dict:
    return {
        "name": dataset.name,
        "days": list(dataset.days),
        "feed": dataset.feed,
        "symbols": [str(s).upper() for s in (dataset.symbols or [])],
    }


def _tuning_describe_dataset(dataset) -> str:
    """One dataset for a picker: name, size, span and tape."""
    return (
        f"{dataset.name} · {len(dataset.days)} sessions · {dataset.start} → {dataset.end} "
        f"· {dataset.feed}"
    )


def _render_tuning_overlaps(datasets: "list[dict]") -> None:
    """Warn about datasets that would be summed over the same sessions or tapes.

    A session two datasets share is replayed on both and so counted twice in
    the sum -- it weighs double in the best options. Mixed tapes are allowed but said
    out loud: fills differ between them, so part of any difference between
    two heatmaps is the tape.
    """
    for first, second in combinations(datasets, 2):
        shared = sim_tuning.overlapping_days(first["days"], second["days"])
        if shared:
            st.warning(
                f"`{first['name']}` and `{second['name']}` share {len(shared)} session"
                f"{'s' if len(shared) != 1 else ''} ({', '.join(shared[:5])}"
                f"{'…' if len(shared) > 5 else ''}). The sum counts those twice, so they "
                "weigh double in the best options."
            )
    feeds = sorted({d["feed"] for d in datasets})
    if len(feeds) > 1:
        st.info(
            f"These datasets read different tapes ({', '.join(feeds)}). Fills differ "
            "between tapes, so part of any difference between their heatmaps is the tape."
        )


def _tuning_range(
    name: str, suffix: str = "", filled: "list | None" = None
) -> "tuple[list, str]":
    """One numeric axis from a from/to/step row: (values, "") or ([], why not).

    The Simulate tab's sweep asks the same three boxes (`_sweep_range`) and
    both hand the answer to `tuning.axis_values`, so a range means the same
    thing in both places. The problem comes back rather than being shown here
    because the Tuning tab reports one problem at a time, above the button it
    disables -- a red box under each bad row and a live button is the arrangement
    that gets a broken grid queued. `filled` is a past job's values of the
    axis, which the row opens on (`_tuning_filled_range`).
    """
    tunable = sim_tuning.TUNABLES[name]
    cast = int if tunable.integer else float
    start0, stop0, step0 = _tuning_filled_range(name, filled)
    bounds = dict(
        min_value=cast(tunable.minimum), max_value=cast(tunable.maximum),
        step=cast(tunable.step), format=tunable.fmt,
    )
    col_from, col_to, col_step = st.columns(3)
    start = col_from.number_input(
        f"{tunable.label}: from", value=cast(start0), key=f"tune_{name}_from{suffix}", **bounds
    )
    stop = col_to.number_input("to", value=cast(stop0), key=f"tune_{name}_to{suffix}", **bounds)
    step = col_step.number_input(
        "step", min_value=cast(tunable.step), max_value=cast(tunable.maximum),
        value=cast(step0), step=cast(tunable.step), format=tunable.fmt,
        key=f"tune_{name}_step{suffix}",
    )
    try:
        return sim_tuning.axis_values(name, start, stop, step), ""
    except ValueError as exc:
        return [], str(exc)


def _render_tuning_form() -> None:
    datasets = sim_data.list_datasets()
    if not datasets:
        st.info("Download a dataset first (Datasets tab).")
        return
    symbols = sorted({str(s).upper() for d in datasets for s in (d.symbols or [])})
    # A past job's settings ("Fill new job form" on its results), which every
    # widget below opens on; keys end with `suffix` so they are drawn fresh.
    suffix = _tuning_form_suffix()
    filled = (st.session_state.get(_TUNE_FORM_FROM) or {}).get("spec") or {}
    template = None
    if filled:
        try:
            template = sim_tuning.make_config(filled["base"], {})
        except (TypeError, ValueError):
            pass  # refused by the button already (`_tuning_fill_refusal`)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(
                f":material/edit_note: Filled from {st.session_state[_TUNE_FORM_FROM]['label']}"
                " — its configuration, the parameters it swept and their ranges, its "
                "datasets and run settings. Change what you want to compare and run it as "
                "a new job."
            )
            st.button(
                "Start from the current configuration", icon=":material/restart_alt:",
                key="tune_form_reset", on_click=_tuning_fill_form, args=("", "", None),
            )

    st.markdown("**Configuration**")
    st.caption(
        "Every parameter the grid does not sweep comes from here. It opens on the pair's "
        "current configuration"
        + (", filled from the job above while its pair is picked." if filled else ".")
        + " Every session is replayed, special days included: a job's results leave "
        "earnings, CPI, jobs-report and shock sessions out, kind by kind."
    )
    # No days off (since 2026-11-06, the user's): a job replays every session
    # and its special-days switches sit kinds out afterwards.
    base = _render_apple_params(symbols, _TUNE_PREFIX + suffix, template, days_off=False)

    st.markdown("**Parameters to tune**")
    offered = sim_tuning.axes_for(
        base.model_key, [a for a in sim_tuning.AXES if a not in sim_tuning.LEGACY_AXES]
    )
    filled_axes = {a["name"]: a["values"] for a in filled.get("axes", ())}
    names = st.multiselect(
        "Tune",
        offered,
        default=(
            [n for n in filled_axes if n in offered][:sim_tuning.MAX_AXES]
            or list(sim_tuning.default_axes(base.model_key))
        ),
        max_selections=sim_tuning.MAX_AXES,
        # Per rule set (and window): each offers different parameters.
        format_func=sim_tuning.sweep_label,
        key=f"tune_axes_{sim_tuning.axes_family(base.model_key)}{suffix}",
        help="One parameter draws a bar chart, two a heatmap — the first one is its rows. "
             "A third, a fourth and a fifth are each shown over that heatmap one value at "
             "a time, "
             "or collapsed: each square at its best value of that parameter, or averaged "
             "over all of them. "
             "A number is swept over a range; a rule is swept over the options you tick, "
             "so a grid can put the levels under each forecast policy side by side.",
    )
    axes: list[dict] = []
    problems: list[str] = []
    for name in names:
        choice = sim_tuning.CHOICES.get(name)
        if choice is not None:
            values = st.multiselect(
                choice.label, list(choice.pickable),
                default=(
                    [v for v in filled_axes.get(name, ()) if v in choice.pickable]
                    or list(choice.pickable)
                ),
                format_func=lambda key, c=choice: c.labels.get(key, key),
                key=f"tune_{name}_options{suffix}",
                help="Each ticked option is a row (or a column) of the grid: the same "
                     "sweep replayed under that rule.",
            )
            if not values:
                problems.append(f"{choice.label}: no values to try.")
                continue
        else:
            values, problem = _tuning_range(name, suffix, filled_axes.get(name))
            if problem:
                problems.append(problem)
                continue
        axes.append({"name": name, "values": values})
        st.caption(
            f"{len(values)} values: {', '.join(_tuning_value(name, v) for v in values)} — "
            f"the configuration above has {_tuning_value(name, getattr(base, name))}."
        )

    st.markdown("**Datasets**")
    carrying = [
        d for d in datasets
        if base.ticker in {str(s).upper() for s in (d.symbols or [])}
    ]
    if not carrying:
        st.warning(f"No stored dataset carries {base.ticker}. Download one in the Datasets tab.")
        return
    # Oldest first, the order the results show them in.
    stored = {d.name: d for d in carrying}
    by_name = {
        d["name"]: stored[d["name"]]
        for d in sim_tuning.chronological([_tuning_dataset_spec(d) for d in carrying])
    }
    newest = max(carrying, key=lambda d: str(d.end)).name
    # A filled job's datasets on its own instrument only: another's are not its.
    filled_names = (
        [d["name"] for d in filled.get("datasets", ())]
        if template is not None and template.ticker.upper() == base.ticker else []
    )
    gone = [n for n in filled_names if n not in by_name]
    if gone:
        st.caption(
            f":material/info: Not stored any more, so left out: {', '.join(f'`{n}`' for n in gone)}."
        )
    chosen = st.multiselect(
        "Sweep on", list(by_name),
        default=[n for n in filled_names if n in by_name] or [newest],
        format_func=lambda n: _tuning_describe_dataset(by_name[n]),
        key=f"tune_datasets_{base.ticker}{suffix}",
        help="The grid is swept on every dataset picked here, each drawn as its own "
        "heatmap, and the best options are read off their sum. A finished job takes more datasets "
        "later with the same settings.",
    )
    picked = [by_name[name] for name in chosen]
    _render_tuning_overlaps([_tuning_dataset_spec(d) for d in picked])

    st.markdown("**Best options**")
    st.caption(
        "Read off the sum of every dataset's heatmap: the combinations with the best "
        "total profit, Sharpe ratio and win rate."
    )
    # No minimum share of days traded since 2026-11-14 (the user's ask; it
    # was a "Must trade on at least" slider): a new job stores 0, and an older
    # one keeps the share it was saved with (`bests`).
    col_cash, _ = st.columns(2)
    starting_cash = col_cash.number_input(
        "Starting cash", value=float(filled.get("starting_cash") or 100_000.0), step=10_000.0,
        key=f"tune_cash{suffix}",
        help="Each dataset is replayed from this cash, so a cell's summed return is its "
        "total profit as a share of it.",
    )
    col_reuse, col_workers = st.columns([3, 1], vertical_alignment="bottom")
    reuse_runs = col_reuse.checkbox(
        "Reuse stored runs", value=bool(filled.get("reuse_runs", True)),
        key=f"tune_reuse_runs{suffix}",
        help="A cell is the same replay a Simulate run of that configuration is, so a "
        "matching run already in the store answers it — same rules, same sessions, same "
        "tape, same starting cash. Those cells fill in below before anything is queued "
        "and the job only replays the rest.",
    )
    cpus = os.cpu_count() or 2
    workers = col_workers.number_input(
        "Parallel workers", min_value=1, max_value=max(1, cpus),
        value=min(max(1, cpus), max(1, int(filled.get("workers") or min(4, max(1, cpus - 1))))),
        key=f"tune_workers{suffix}",
        help="Replays run in separate processes, each loading the day-range model once.",
    )

    spec = {
        "base": rule_agent(APPLE_TRADER_KEY).to_record(base),
        "axes": axes,
        "datasets": [_tuning_dataset_spec(d) for d in picked],
        "starting_cash": float(starting_cash),
        "min_traded_share": 0.0,
        "reuse_runs": bool(reuse_runs),
        "workers": int(workers),
    }
    problem = problems[0] if problems else sim_tuning.validate(spec)
    if problem:
        st.error(problem)
    else:
        cells = sim_tuning.grid(axes)
        refused = 0
        for overrides in cells:
            try:
                sim_tuning.make_config(spec["base"], overrides)
            except (TypeError, ValueError):
                refused += 1
        runs = _runs()
        prior = sim_tuning.prior_cells(spec, runs)
        reused = sum(len(found) for found in prior.values())
        minutes = sim_tuning.estimated_seconds(spec, prior) / 60.0
        duration = "under a minute" if minutes < 1 else f"roughly {minutes:.0f} min"
        st.caption(
            f"{len(cells)} combinations"
            + (f" ({refused} refused by the configuration, left blank)" if refused else "")
            + f" × {len(picked)} dataset{'s' if len(picked) != 1 else ''}"
            + f" · {sim_tuning.total_replays(spec)} replays"
            + (f", {reused} of them already in the run store" if reused else "")
            + f" · {duration} with {workers} worker{'s' if workers != 1 else ''}."
        )
        _render_tuning_prior(spec, axes, prior, runs)
    if st.button(
        "Run tuning", type="primary", icon=":material/play_arrow:",
        disabled=bool(problem), key="tune_run",
    ):
        record = sim_tuning.submit(spec, runs=_runs())
        st.session_state["tune_selected_job"] = record["job_id"]
        st.toast("Tuning job started", icon=":material/tune:")
        st.rerun()


def _tuning_current_place(spec: dict, axes: list[dict]) -> "dict | None":
    """Where the pair's current configuration sits on the grid -- what a new
    run of it starts from now (`apple_trader.default_config`): the one set
    from a tuning job, else the shipped defaults. None if it cannot be read.

    `{"overrides": its values of the swept parameters, "off": [(name, value)]
    of those the grid does not have, "differ": [settings, as the form names
    them, it has otherwise than the grid's combination at its values]}`.

    A combination is the job's configuration with the swept values on top,
    so the current one *is* a combination only if nothing differs, the
    days-off rule as the job is read included (`_render_tuning_special_days`).
    Compared setting by setting as the form shows them
    (`tuning.compare_settings`) rather than as stored records: a field the
    model never reads -- a GoodMoments setting on a HighLow pair, say --
    changes the record and not one trade.
    """
    try:
        own = sim_tuning.make_config(spec["base"], {})
        current = default_config(own.ticker, own.model_key)
        found = {a["name"]: getattr(current, a["name"]) for a in axes}
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    off = [(a["name"], found[a["name"]]) for a in axes if found[a["name"]] not in a["values"]]
    if off:
        return {"overrides": found, "off": off, "differ": []}
    members = sim_tuning.grid_members(spec)
    if members is not None and sim_tuning.overrides_key(found) not in members:
        # Every value is on an axis, but from ranges of different merged jobs.
        return {"overrides": found, "off": [], "between": True, "differ": []}
    try:
        on_grid = sim_tuning.make_config(spec["base"], found)
    except (TypeError, ValueError):
        return None
    differ = [r["setting"] for r in sim_tuning.compare_settings(current, on_grid) if r["changed"]]
    return {"overrides": found, "off": [], "differ": differ}


def _tuning_current_marks(spec: dict, axes: list[dict]) -> dict:
    """The current configuration's mark, {label: its place on the grid}
    (`_tuning_current_place`), or nothing if one of its values is not on the
    grid. "Current configuration*" when it differs in a setting the grid
    does not sweep: the frame marks its values, the squares stay the job's."""
    place = _tuning_current_place(spec, axes)
    if place is None or place["off"] or place.get("between"):
        return {}
    label = "Current configuration" + ("*" if place["differ"] else "")
    return {label: place["overrides"]}


def _tuning_current_note(place: "dict | None") -> str:
    """The heatmaps caption's sentence on the current configuration when it is
    not simply a square of the grid (`_tuning_current_place`), else ""."""
    if place is None:
        return ""
    if place["off"]:
        values = " and ".join(
            f"{_tuning_param_label(name)} {sim_tuning.axis_tick(name, value)}"
            for name, value in place["off"]
        )
        return (
            f" The current configuration is not on this grid: its {values} is not among "
            "the values swept."
        )
    if place.get("between"):
        return (
            " The current configuration is not on this grid: its values come from the "
            "ranges of different merged jobs, a combination none of them swept."
        )
    if not place["differ"]:
        return ""
    return (
        " \\* The current configuration differs from this job in "
        + ", ".join(d.lower() for d in place["differ"])
        + ": its frame marks its values, but the squares are this job's configuration "
        "there."
        + (
            " Special days above set which sessions the grid counts."
            if "Sit out these sessions" in place["differ"] else ""
        )
    )


# A best combination's mark, by what it is best at (`tuning.bests`).
_TUNING_BEST_LABELS = {
    "profit": "Best profit",
    "sharpe": "Best Sharpe",
    "win_rate": "Best win rate",
}


def _tuning_result_marks(job: dict, chosen: "dict | None") -> dict:
    """What a job's heatmaps outline, {label: configuration}: the current
    configuration (`_tuning_current_marks`), the combinations with the best
    total profit, Sharpe ratio and win rate over every dataset
    (`tuning.bests`), and the square or option selected. Nothing is chosen for
    the user (since 2026-10-27, the user's: no pick): the bests are options
    side by side, and the configuration block and the session-by-session
    chart show only what was selected."""
    spec = job["spec"]
    marks = _tuning_current_marks(spec, spec["axes"])
    for name, cell in sim_tuning.bests(job).items():
        if cell is not None:
            marks[_TUNING_BEST_LABELS[name]] = cell["overrides"]
    if chosen is not None:
        marks["Selected"] = chosen
    return marks


def _render_tuning_prior(
    spec: dict, axes: list[dict], prior: dict, runs: list[dict]
) -> None:
    """What the run store already says about this grid, before anything is queued.

    A tuning cell and a Simulate run of the same configuration are the same
    replay, so a grid is rarely a blank sheet: anything swept from the Simulate
    tab, or left behind by an earlier tuning job, already answers part of it.
    Drawing that first does two things — it says what the job is actually going
    to cost, and it often answers the question before the job is queued at all.

    Only the cells with a stored run are filled; the rest of the surface is left
    transparent, which is the honest picture — an empty square here means "not
    tried", never "tried and flat". One heatmap per dataset that has any.
    """
    base = spec["base"]
    ticker, model = base["ticker"], base.get("model_key", "")
    pair = f"{ticker} on {_apple_model_label(model)}"
    stored = sim_tuning.runs_for_pair(runs, ticker, model)
    stale = sum(1 for record in stored if sim_tuning.run_is_stale(record))
    aged = (
        f" {stale} stored {pair} run{'s were' if stale != 1 else ' was'} saved before the "
        "data it read was last refreshed — a different daily history means a different "
        "forecast, so those have to be replayed rather than reused."
        if stale else ""
    )
    base_key = sim_tuning.overrides_key({})
    swept = {
        name: [cell for key, cell in found.items() if key != base_key]
        for name, found in prior.items()
    }
    swept = {name: cells for name, cells in swept.items() if cells}
    if not swept:
        if not stored:
            why = f"nothing has traded {pair} yet"
        else:
            why = (
                f"none of the {len(stored)} stored {pair} run"
                f"{'s' if len(stored) != 1 else ''} answers a cell of it — a run has to "
                "share every setting the grid does not sweep, plus the sessions, the "
                "tape and the starting cash."
                + aged
            )
        st.caption(f":material/history: No stored run covers this grid ({why})")
        return
    total = len(sim_tuning.grid(axes)) * len(prior)
    st.markdown(
        f"**Already run** — {sum(len(c) for c in swept.values())} of {total} "
        "combinations over the datasets picked"
    )
    marks = _tuning_current_marks(spec, axes)
    view = _tuning_view_picker(
        axes, marks, key="tune_prior_view",
        current=(_tuning_current_place(spec, axes) or {}).get("overrides"),
    )
    _render_tuning_charts([
        (
            f"tune_prior_heat_{index}",
            _tuning_view_heatmap(cells, axes, marks, f"From stored runs · {name}", view),
        )
        for index, (name, cells) in enumerate(swept.items())
    ])
    st.caption(
        f"Stored {pair} runs matching this configuration in everything the grid "
        "does not sweep, and still current — same sessions, same tape, same starting "
        "cash, and nothing they read has changed since. Blank squares are combinations "
        "nobody has replayed, and they are what the job would run." + aged
    )


def _render_tuning_charts(
    charts: "list[tuple[str, go.Figure]]", job_id: "str | None" = None
) -> None:
    """Heatmaps two to a row; a lone one gets the whole width.

    With a `job_id`, a click on a square shows that configuration in the job's
    results (`_tuning_on_click`).
    """
    def draw(target, key: str, fig: go.Figure) -> None:
        if job_id is None:
            target.plotly_chart(fig, key=key)
            return
        target.plotly_chart(
            fig, key=key, selection_mode="points",
            on_select=lambda: _tuning_on_click(job_id, key),
        )

    if len(charts) == 1:
        draw(st, *charts[0])
        return
    for start in range(0, len(charts), 2):
        for column, (key, fig) in zip(st.columns(2), charts[start:start + 2]):
            draw(column, key, fig)


def _tuning_chosen_key(job_id: str) -> str:
    return f"tune_chosen_{job_id}"


def _tuning_on_click(job_id: str, chart_key: str) -> None:
    """Remember the configuration of the square just clicked, for the results.

    The configuration rides in the clicked point's customdata
    (`_tuning_heatmap`'s `config_of`). It is kept under its own key rather than
    read off the chart: the chart's selection is lost whenever its figure
    changes, and the figure changes on the very next run -- it outlines the
    square that was clicked. A click on a square with nothing to show (blank,
    refused) or a double-click, which clears the chart's selection, keeps
    whatever was shown before.
    """
    state = st.session_state.get(chart_key) or {}
    for point in (state.get("selection") or {}).get("points") or ():
        custom = point.get("customdata")
        if isinstance(custom, (list, tuple)) and len(custom) > 3 and custom[3]:
            st.session_state[_tuning_chosen_key(job_id)] = json.loads(custom[3])
            return


def _tuning_on_option(job_id: str, table_key: str, options: "list[dict]") -> None:
    """Remember the configuration of the options-table row just clicked
    (`_tuning_option_rows`, in the order `options` lists them). A click that
    clears the row keeps whatever was selected before."""
    state = st.session_state.get(table_key) or {}
    for row in (state.get("selection") or {}).get("rows") or ():
        if 0 <= row < len(options):
            st.session_state[_tuning_chosen_key(job_id)] = options[row]
            return


def _tuning_chosen(job: dict) -> "dict | None":
    """The configuration selected -- a square clicked on one of the job's
    heatmaps, or a row of its options table -- or None while nothing is. A
    configuration no longer on the job's grid is forgotten."""
    chosen = st.session_state.get(_tuning_chosen_key(job["job_id"]))
    if not chosen:
        return None
    key = sim_tuning.overrides_key(chosen)
    if key not in {sim_tuning.overrides_key(o) for o in sim_tuning.combos(job["spec"])}:
        return None
    # In the job's order of parameters, whichever two the heatmap it was
    # clicked on had first (`_tuning_axes_picker`).
    order = [axis["name"] for axis in job["spec"]["axes"]]
    return {name: chosen[name] for name in sorted(chosen, key=order.index)}


def _tuning_shown_cell(job: dict, name: str, chosen: "dict | None") -> "dict | None":
    """The selected configuration's cell on one dataset; None with nothing selected."""
    if chosen is None:
        return None
    return sim_tuning.cell_at(job, name, chosen)


# The bests a grid's heatmap collapses a parameter past its second to.
_SLICE_BEST_LABELS = {
    sim_tuning.SLICE_SHARPE: "Best Sharpe",
    sim_tuning.SLICE_PROFIT: "Best profit",
    sim_tuning.SLICE_WIN_RATE: "Best win rate",
}
# The switch entry that holds a parameter at the current configuration's value
# (`_tuning_view_picker`), which hands it on as that value.
_SLICE_CURRENT = "current"
# What the switch offers beside the parameter's values, as it names them.
_SLICE_LABELS = {
    **_SLICE_BEST_LABELS,
    _SLICE_CURRENT: "Current pick",
    sim_tuning.SLICE_MEAN: "Average",
}


def _slice_best_phrase(view: str) -> str:
    """A best view inside a sentence: "best Sharpe"."""
    label = _SLICE_BEST_LABELS[view]
    return label[0].lower() + label[1:]


# The clicked configuration's mark: a hue the heatmaps' red-yellow-green scale
# never uses, so it shows on any square.
_TUNING_SELECTED_COLOR = "#e040fb"


def _tuning_on_axis(key: str, widget: str, slot: int, pair: "list[str]") -> None:
    """A heatmap side's switch just moved (`_tuning_axes_picker`): put the
    parameter picked on that side, and one already on the other side swaps
    over to take its place."""
    picked = st.session_state.get(widget)
    if picked is None or picked == pair[slot]:
        return
    new = list(pair)
    if picked == new[1 - slot]:
        new[1 - slot] = new[slot]
    new[slot] = picked
    st.session_state[key] = new


def _tuning_axes_picker(axes: list[dict], key: str) -> list[dict]:
    """`axes` with the two parameters picked for the heatmap's rows and
    columns first (`tuning.heatmap_axes`), any two of the grid's -- the first
    two until something else is picked (2026-12-04, the user's). The rest
    then get `_tuning_view_picker`'s switches. Drawn only on a grid of three
    or more: with two, both are on the heatmap already.

    The pair lives under `key`, a plain key the script owns, and each side's
    widget key carries the pair: a pick that swaps the sides moves both
    switches, and fresh widgets open on the new pair rather than taking a
    Session State write over the value they were drawn with.
    """
    if len(axes) < 3:
        return list(axes)
    shown = sim_tuning.heatmap_axes(axes, st.session_state.get(key))
    pair = [shown[0]["name"], shown[1]["name"]]
    names = [axis["name"] for axis in axes]
    for slot, side in enumerate(("Heatmap rows", "Heatmap columns")):
        widget = f"{key}_{slot}_" + "_".join(pair)
        st.segmented_control(
            side, names, default=pair[slot], required=True,
            format_func=_tuning_param_label, key=widget,
            on_change=_tuning_on_axis, args=(key, widget, slot, pair),
            help="Which two of the swept parameters the heatmap is drawn over; the "
            "others get a switch each below. Picking the one already on the other "
            "side swaps rows and columns.",
        )
    return shown


def _tuning_view_picker(
    axes: list[dict], marks: dict, key: str, current: "dict | None" = None
) -> list:
    """Which view of each parameter past the first two the heatmaps show, one
    switch each; empty with fewer axes. The first two are the heatmap's, in
    whatever order they were put (`_tuning_axes_picker`).

    An index into an axis's values draws the grid at that value; `SLICE_BESTS`
    and `SLICE_MEAN` collapse the axis (`tuning.slice_cells`). "Current pick"
    (2026-12-12, the user's) comes back as the index of the value the pair's
    current configuration has, and follows it when another is set; `current`
    is that configuration's values of the swept parameters, and a switch whose
    parameter was not swept at its own does not offer it. Each starts on
    the slice the first of `marks` sits on -- the current configuration, else
    the best profit, on a job's results -- so the heatmap opens on an outline.

    The key carries the axis, so a form whose third parameter changes does not
    hand a new axis an index into the old one's values.
    """
    views = []
    on_heatmap = " and ".join(_tuning_param_label(axis["name"]) for axis in axes[:2])
    for axis in axes[2:]:
        name, values = axis["name"], axis["values"]
        param = _tuning_param_label(name)
        default = next(
            (values.index(o[name]) for o in marks.values() if o and o.get(name) in values), 0
        )
        options = [*range(len(values)), *_SLICE_LABELS]
        own = (current or {}).get(name)
        if own in values:
            current_help = (
                f"**Current pick** holds {param} at the pair's current configuration's value, "
                f"{sim_tuning.axis_tick(name, own)}."
            )
        else:
            options.remove(_SLICE_CURRENT)
            current_help = (
                "There is no **Current pick** here: the pair's current configuration has "
                f"{param} {sim_tuning.axis_tick(name, own)}, which was not swept."
                if own is not None else ""
            )
        widget = f"{key}_{name}_{len(values)}"
        if st.session_state.get(widget, default) not in options:
            # On Current pick when a configuration off this axis became current.
            del st.session_state[widget]
        view = st.segmented_control(
            param, options, default=default, required=True,
            format_func=lambda o, name=name, values=values: (
                _SLICE_LABELS.get(o) or sim_tuning.axis_tick(name, values[o])
            ),
            key=widget,
            help=f"The heatmaps show {on_heatmap}, each square its profit a session. A value "
            f"of {param} draws the grid at that value. **Best Sharpe**, **Best profit** and "
            f"**Best win rate** draw each square at whichever {param} has the highest Sharpe "
            "ratio, profit or win rate in that square, so two squares can be at different "
            "values — the hover names each one's. A square with no Sharpe ratio or win rate "
            f"at any value (no trades, say) goes by profit. {current_help} **Average** draws "
            f"each square's profit a session and its std averaged over every {param} the "
            "configuration accepts."
            + (
                " With one switch on a best and another on Average, the average comes first: "
                "each square is at the value whose average over the Average parameters is "
                "best. Switches on different bests are settled from the last to the first: "
                "the last one's best at each value of the one before it, then the best of "
                "those."
                if len(axes) > 3 else ""
            ),
        )
        view = default if view is None else view
        views.append(values.index(own) if view == _SLICE_CURRENT else view)
    return views


def _tuning_view_heatmap(
    cells: list[dict], axes: list[dict], marks: dict, title: str, view,
    clickable: bool = False, members: "set[str] | None" = None,
) -> go.Figure:
    """`_tuning_heatmap` for a grid of any size, every axis past the second
    drawn as `view` says (`tuning.slice_views`) -- a merged job's collapsed
    over each square's own combinations (`members`, `tuning.grid_members`).

    Every mark is outlined wherever it sits on the first two axes, whatever
    the view (since 2026-10-28, the user's: the best Sharpe ratio and win
    rate mostly sit at another value of the third parameter than the one the
    heatmaps open on, and went unseen). On a slice, a mark held at another
    value of an axis says which in its legend label, "Best Sharpe (Stop loss
    0.30)": its square's number is the slice's, not its own.

    `clickable` lets a click name the square's configuration: the values the
    axes are held at, and on a best view the values it won at. A square with an
    axis on Average is several configurations, so it names none.
    """
    cells = sim_tuning.with_session_stats(cells)
    if len(axes) < 3:
        config_of = (lambda cell: cell["overrides"]) if clickable else None
        return _tuning_heatmap(cells, axes, marks, title, config_of=config_of)
    views = sim_tuning.slice_views(view, axes)
    held: dict = {}
    titles = [title]
    for axis, v in zip(axes[2:], views):
        name, param = axis["name"], _tuning_param_label(axis["name"])
        if v in sim_tuning.SLICE_BESTS:
            titles.append(f"{param} at {_slice_best_phrase(v)}")
        elif v == sim_tuning.SLICE_MEAN:
            titles.append(f"average over {param}")
        else:
            held[name] = axis["values"][int(v)]
            titles.append(f"{param} {sim_tuning.axis_tick(name, held[name])}")
    shown = {}
    for label, o in marks.items():
        o = o or {}
        if any(name not in o for name in held):
            continue
        away = [
            f"{_tuning_param_label(name)} {sim_tuning.axis_tick(name, o[name])}"
            for name, value in held.items() if o[name] != value
        ]
        shown[f"{label} ({', '.join(away)})" if away else label] = o
    metric_label, config_of = None, None
    if sim_tuning.SLICE_MEAN in views:
        metric_label = f"Average {sim_tuning.METRICS[_TUNING_HEAT_METRIC].lower()}"
    elif clickable:
        config_of = lambda cell: {  # noqa: E731
            **cell["overrides"], **held, **(cell.get("best_of") or {}).get("values", {}),
        }
    return _tuning_heatmap(
        sim_tuning.slice_cells(cells, axes, views, _TUNING_HEAT_METRIC, members), axes[:2], shown,
        " · ".join(titles), metric_label=metric_label, config_of=config_of,
    )


def _tuning_square_text(metric: str, cell: dict) -> str:
    """A scored square's label: its `metric`, and under it the session spread
    (`tuning.session_std`) when it has one."""
    text = _tuning_metric_text(metric, cell[metric])
    std = sim_tuning.session_std(cell)
    return text if std is None else f"{text}<br>±{std:,.0f}"


def _tuning_hover_data(cell: "dict | None", metric: str = "per_session") -> list:
    """[`metric` and the session spread, the total and a line on days and
    datasets, a line on the parameters past the second] for one cell's hover.

    The third line is empty except on a collapsed view (`tuning.slice_cells`):
    which values of the collapsed parameters a square's best is at and what
    it is the best by, and what its average is over.

    Formatted here rather than in the hovertemplate: plotly ignores a format
    spec on a heatmap's nested `customdata`.
    """
    if not sim_tuning.is_scored(cell):
        return ["", "", ""]
    best_of, mean_of = cell.get("best_of"), cell.get("mean_of")
    if mean_of:
        note = f"{cell['days_traded']:g}/{cell['days']} days traded on average"
    else:
        note = f"{cell['days_traded']}/{cell['days']} days traded"
    if "datasets" in cell:
        note += f" · in profit on {cell['datasets_up']}/{cell['datasets']} datasets"
    further = []
    if best_of:
        won, at = best_of["values"], {}
        for name, value in won.items():
            at.setdefault(best_of["by"][name], []).append(
                f"{_tuning_param_label(name)} {sim_tuning.axis_tick(name, value)}"
            )
        line = " · ".join(
            _slice_best_phrase(view)
            # The one number a square and its hover do not show otherwise.
            + (f" ({sim_tuning.win_rate(cell):.0f}%)" if view == sim_tuning.SLICE_WIN_RATE else "")
            + f" at {', '.join(params)}"
            for view, params in at.items()
        )
        further.append(
            line[0].upper() + line[1:]
            + f" (of {best_of['count']} {'values' if len(won) == 1 else 'combinations'})"
        )
    if mean_of:
        over = " × ".join(_tuning_param_label(name) for name in mean_of["names"])
        line = (
            f"Average of {mean_of['count']} {over} "
            f"{'values' if len(mean_of['names']) == 1 else 'combinations'}: "
            f"{_tuning_metric_text(metric, mean_of['low'])} to "
            f"{_tuning_metric_text(metric, mean_of['high'])}"
        )
        if mean_of["of"] > mean_of["count"]:
            line += f" ({mean_of['of'] - mean_of['count']} refused or errored, left out)"
        further.append(line)
    third = "<br>".join(further)
    std, sharpe = sim_tuning.session_std(cell), sim_tuning.sharpe(cell)
    value = (
        _tuning_metric_text(metric, cell[metric])
        + (f" · std {std:,.0f}" if std is not None else "")
        + (f" · Sharpe {sharpe:+.2f}" if sharpe is not None else "")
    )
    total = f"Total {cell['profit']:+,.0f} · return {cell['return_pct']:+.2f}%"
    return [value, f"{total}<br>{note}", third]


# What the heatmaps are coloured by: the total over the number of sessions, so
# a grid of one week and the sum of five read in the same units.
_TUNING_HEAT_METRIC = "per_session"

# How each mark is drawn, by its label: (colour, dash, symbol, size). A
# heatmap frames its square in the colour and dash; a one-parameter grid's bar
# carries the open symbol, at its size, at its top. Colours off the heatmaps'
# red-yellow-green scale, and a dash or a shape as well, because marks share a
# square often -- the best profit and the best Sharpe ratio most of all. The
# current configuration keeps the pink the job's base used to have, the best
# profit the blue the pick used to have.
_TUNING_MARK_STYLES = {
    "Current configuration": ("#ffabab", "solid", "square-open", 22),
    "Best profit": ("#0068c9", "solid", "square-open", 16),
    "Best Sharpe": ("#7c4dff", "dash", "diamond-open", 20),
    "Best win rate": ("#00e5ff", "dot", "circle-open", 13),
    "Selected": (_TUNING_SELECTED_COLOR, "solid", "square-open", 10),
}

# A heatmap frame's half width and height, in squares, and how much further in
# each frame sharing a square sits. Taller steps than wide: squares are wider
# than they are tall.
_TUNING_FRAME_HALF = 0.47
_TUNING_FRAME_STEP = (0.07, 0.13)
# What every frame is drawn over, so a pale one still shows on a pale square:
# the page's own background.
_TUNING_FRAME_UNDERLAY = PALETTE["bg"]


def _tuning_mark_style(label: str) -> tuple:
    """A mark's (colour, dash, symbol, size): "Best Sharpe (Stop loss 0.30)",
    a mark on another slice (`_tuning_view_heatmap`), is drawn as its mark."""
    return next(
        (style for name, style in _TUNING_MARK_STYLES.items() if label.startswith(name)),
        (PALETTE["text"], "solid", "square-open", 16),
    )


def _tuning_heatmap(
    cells: list[dict], axes: list[dict], marks: dict, title: str,
    metric: str = _TUNING_HEAT_METRIC,
    metric_label: "str | None" = None,
    config_of: "Callable[[dict], dict] | None" = None,
) -> go.Figure:
    """The grid coloured by `metric`; `marks` outlines named cells (the current
    settings, the bests, the square clicked), each as `_tuning_mark_style`
    draws its label.

    Cells come with their session stats (`tuning.with_session_stats`): each
    square is labelled with its profit a session and, under it, the standard
    deviation of its sessions' profits -- a bar's is its error bar. The hover
    adds the total and the return: the total is what the best profit is
    ranked on, the return is what it means against the cash.
    A grid of three or four axes comes here already sliced to its first two
    (`_tuning_view_heatmap`), and the hover then says what was done with the
    others.

    With `config_of`, a square can be clicked: each scored one carries its
    configuration (`config_of(cell)`, as JSON) as a fourth customdata entry,
    which `_tuning_on_click` reads. Plotly selects points of scatter-like
    traces only, never a heatmap's squares, so a clickable heatmap gets an
    invisible marker at each square's centre, and the hover moves onto those
    markers. With no limit on the hover distance the nearest centre answers,
    and on a grid that is the square under the cursor.
    """
    by_key = {sim_tuning.overrides_key(c["overrides"]): c for c in cells}

    def cell_at(overrides: dict) -> "dict | None":
        return by_key.get(sim_tuning.overrides_key(overrides))

    def custom_of(cell: "dict | None") -> list:
        data = _tuning_hover_data(cell, metric)
        if config_of is not None and sim_tuning.is_scored(cell):
            data.append(json.dumps(config_of(cell)))
        return data

    metric_label = metric_label or sim_tuning.METRICS[metric]
    collapsed = any(c.get("best_of") or c.get("mean_of") for c in cells)
    hover_tail = (
        f"{metric_label}: %{{customdata[0]}}<br>%{{customdata[1]}}"
        + ("<br>%{customdata[2]}" if collapsed else "") + "<extra></extra>"
    )
    # A click selects a point in plotly, which dims every other point of every
    # selectable trace until the next run redraws the chart; the outlines and
    # bars keep their look.
    undimmed = dict(marker=dict(opacity=1))
    fig = go.Figure()
    if len(axes) == 1:
        axis = axes[0]
        xs = [sim_tuning.axis_tick(axis["name"], v) for v in axis["values"]]
        found = [cell_at({axis["name"]: value}) for value in axis["values"]]
        ys = [cell[metric] if sim_tuning.is_scored(cell) else None for cell in found]
        stds = [sim_tuning.session_std(cell) for cell in found]
        fig.add_trace(go.Bar(
            x=xs, y=ys, name=metric_label,
            marker_color=[PALETTE["up"] if (y or 0) >= 0 else PALETTE["down"] for y in ys],
            text=[_tuning_metric_text(metric, y) for y in ys], textposition="inside",
            error_y=dict(
                type="data", array=[s or 0 for s in stds], visible=any(stds),
                color=PALETTE["muted"], thickness=1.5,
            ),
            customdata=[custom_of(cell) for cell in found], unselected=undimmed,
            hovertemplate=f"{_tuning_param_label(axis['name'])} %{{x}}<br>" + hover_tail,
        ))
        for label, overrides in marks.items():
            value = (overrides or {}).get(axis["name"])
            if value in axis["values"]:
                y = ys[axis["values"].index(value)]
                color, _, symbol, size = _tuning_mark_style(label)
                fig.add_trace(go.Scatter(
                    x=[sim_tuning.axis_tick(axis["name"], value)], y=[y or 0], mode="markers",
                    name=label, hoverinfo="skip", unselected=undimmed,
                    marker=dict(symbol=symbol, size=size, color=color, line=dict(
                        width=2, color=color)),
                ))
        fig.update_xaxes(title=_tuning_param_label(axis["name"]), type="category")
        fig.update_yaxes(title=metric_label)
    else:
        row_axis, col_axis = axes
        xs = [sim_tuning.axis_tick(col_axis["name"], v) for v in col_axis["values"]]
        ys = [sim_tuning.axis_tick(row_axis["name"], v) for v in row_axis["values"]]
        position = (
            f"{_tuning_param_label(row_axis['name'])} %{{y}}<br>"
            f"{_tuning_param_label(col_axis['name'])} %{{x}}<br>"
        )
        z, text, custom = [], [], []
        # The clickable overlay's markers, one per square, flat.
        point_x, point_y, point_text, point_custom, point_hover = [], [], [], [], []
        for row_value, y in zip(row_axis["values"], ys):
            z_row, text_row, custom_row = [], [], []
            for col_value, x in zip(col_axis["values"], xs):
                cell = cell_at({row_axis["name"]: row_value, col_axis["name"]: col_value})
                if sim_tuning.is_scored(cell):
                    z_row.append(cell[metric])
                    text_row.append(_tuning_square_text(metric, cell))
                    hover = hover_tail
                else:
                    z_row.append(None)
                    text_row.append("×" if cell and "invalid" in cell else "")
                    hover = (
                        "Not replayed yet" if cell is None
                        else "Refused by the configuration" if "invalid" in cell
                        else "The replay ended with an error"
                    ) + "<extra></extra>"
                custom_row.append(custom_of(cell))
                point_x.append(x)
                point_y.append(y)
                point_text.append(text_row[-1])
                point_custom.append(custom_row[-1])
                point_hover.append(position + hover)
            z.append(z_row)
            text.append(text_row)
            custom.append(custom_row)
        centred = metric in ("profit", "per_session", "return_pct", "worst_day")
        fig.add_trace(go.Heatmap(
            z=z, x=xs, y=ys, text=text, texttemplate="%{text}", colorscale="RdYlGn",
            zmid=0 if centred else None, hoverongaps=False, customdata=custom,
            colorbar=dict(title=metric_label),
            hovertemplate=position + hover_tail,
            hoverinfo="skip" if config_of is not None else None,
        ))
        if config_of is not None:
            fig.add_trace(go.Scatter(
                x=point_x, y=point_y, mode="markers", name="", showlegend=False,
                marker=dict(size=1, opacity=0), unselected=dict(marker=dict(opacity=0)),
                text=point_text, customdata=point_custom, hovertemplate=point_hover,
            ))
            fig.update_layout(hoverdistance=-1, dragmode="zoom")
        # A mark is a frame on its square's own border -- the square's size
        # whatever the grid's, and clear of its numbers -- in the order `marks`
        # lists them, each frame on a square already framed a step further in.
        # A category axis places a shape by the category's index. Every frame
        # first gets a solid dark underlay a little wider than itself, then
        # every frame its colour on top: the pale ones (the current
        # configuration's pink, the win rate's cyan) were lost on the scale's
        # pale yellows and greens. The legend entry is an empty line trace in
        # the frame's colour and dash.
        framed: dict = {}
        frames = []
        for label, overrides in marks.items():
            overrides = overrides or {}
            row_value, col_value = overrides.get(row_axis["name"]), overrides.get(col_axis["name"])
            if row_value in row_axis["values"] and col_value in col_axis["values"]:
                at = (col_axis["values"].index(col_value), row_axis["values"].index(row_value))
                level = framed[at] = framed.get(at, -1) + 1
                half_x = _TUNING_FRAME_HALF - _TUNING_FRAME_STEP[0] * level
                half_y = _TUNING_FRAME_HALF - _TUNING_FRAME_STEP[1] * level
                box = dict(
                    type="rect", xref="x", yref="y",
                    x0=at[0] - half_x, x1=at[0] + half_x, y0=at[1] - half_y, y1=at[1] + half_y,
                )
                frames.append((label, box))
        for _, box in frames:
            fig.add_shape(**box, line=dict(color=_TUNING_FRAME_UNDERLAY, width=5))
        for label, box in frames:
            color, dash, _, _ = _tuning_mark_style(label)
            fig.add_shape(**box, line=dict(color=color, width=3, dash=dash))
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="lines", name=label, hoverinfo="skip",
                line=dict(color=color, width=3, dash=dash),
            ))
        # The whole grid, in grid order, even while cells are still missing --
        # a category axis otherwise shows only the values something was drawn at.
        fig.update_xaxes(
            title=_tuning_param_label(col_axis["name"]), type="category",
            categoryorder="array", categoryarray=xs,
        )
        fig.update_yaxes(
            title=_tuning_param_label(row_axis["name"]), type="category",
            categoryorder="array", categoryarray=ys,
        )
    fig.update_layout(title=title, legend=dict(orientation="h", y=-0.25))
    return _chart_layout(fig, height=440)


def _tuning_options(job: dict, chosen: "dict | None") -> "list[tuple[list[str], dict]]":
    """The configurations worth a look, as (roles, configuration), in the
    heatmaps' legend order (`_tuning_result_marks`): the current
    configuration, the best profit, Sharpe ratio and win rate, and the one
    selected. A configuration playing several roles is one option."""
    options: dict = {}
    for label, overrides in _tuning_result_marks(job, chosen).items():
        key = sim_tuning.overrides_key(overrides)
        options.setdefault(key, ([], overrides))[0].append(label)
    return list(options.values())


def _tuning_option_rows(
    job: dict, chosen: "dict | None" = None
) -> "tuple[list[dict], list[dict]]":
    """The options table, a row per option (`_tuning_options`), and each
    row's configuration in the same order.

    A row is the option's swept values, then over every session of every
    dataset (`tuning.summed_cell`) its profit and return a session, Sharpe
    ratio, win rate, days and worst day, then its profit a session on each
    dataset, oldest first. A session's rather than a total (since 2026-10-27,
    the user's: datasets of different lengths were not comparable as totals),
    every session counted, traded or not -- the heatmaps' *Profit a session*
    (`tuning.daily_profit`). A combination not yet replayed on every dataset
    has no sum, so its numbers are blank.
    """
    spec = job["spec"]
    names = sim_tuning.dataset_names(spec, by_date=True)
    rows, configs = [], []
    for roles, overrides in _tuning_options(job, chosen):
        total = sim_tuning.summed_cell(job, overrides)
        scored = sim_tuning.is_scored(total) and bool(total.get("days"))
        row = {"option": " · ".join(roles)}
        row.update({
            _tuning_param_label(a["name"]): overrides.get(a["name"]) for a in spec["axes"]
        })
        row.update(
            profit=sim_tuning.daily_profit(total) if scored else None,
            return_pct=total["return_pct"] / total["days"] if scored else None,
            sharpe=sim_tuning.sharpe(total) if scored else None,
            win_rate=sim_tuning.win_rate(total) if scored else None,
            wins=(
                f"{total['wins']} of {total['round_trips']}"
                if scored and total.get("round_trips") is not None else "—"
            ),
            days=(
                f"{total['days_up']} up · {total['days_traded']} traded / {total['days']}"
                if scored else "—"
            ),
            worst_day=total["worst_day"] if scored else None,
        )
        if len(names) > 1:
            row["datasets_up"] = (
                f"{total['datasets_up']} of {total['datasets']}" if scored else "—"
            )
        for index, name in enumerate(names):
            part = sim_tuning.cell_at(job, name, overrides)
            row[f"ds_{index}"] = (
                sim_tuning.daily_profit(part)
                if sim_tuning.is_scored(part) and part.get("days") else None
            )
        rows.append(row)
        configs.append(overrides)
    return rows, configs


# What a setting the selected configuration changes is tinted in: its outline
# colour on the heatmaps, faint enough to read through in either theme.
_TUNING_CHANGED_TINT = "background-color: rgba(224, 64, 251, 0.25)"


def _tuning_current_origin(model_key: str, ticker: str) -> str:
    """Where a pair's current configuration comes from
    (`apple_trader.default_config`), in words: when it was set and from which
    job -- for MedianMove with none of its own, its HighLow model's
    (`base_record`) -- or the shipped defaults."""
    _, based_on = base_record(model_key, ticker)
    current = base_configs.entry(based_on, ticker) if based_on else None
    if current is None:
        return "the shipped defaults"
    source = current.get("source") or {}
    origin = f" from job `{source['job_id']}`" if source.get("job_id") else ""
    whose = "" if based_on == model_key else f"{_apple_model_label(based_on)}'s current configuration, "
    return f"{whose}the one set {str(current.get('set_at', ''))[:10]}{origin}"


def _render_tuning_config_compare(job: dict, chosen: dict) -> None:
    """The pair's current configuration -- what a new run of it starts from
    now (`apple_trader.default_config`): the one set here, else the shipped
    defaults -- and the selected one side by side in words, setting by
    setting (`tuning.compare_settings`), what the selected one changes
    tinted, folded away above a caption naming what changed; then both
    signatures, folded away too -- the form Results and the Simulate tab name
    runs by."""
    spec = job["spec"]
    try:
        other = sim_tuning.make_config(spec["base"], chosen)
    except (TypeError, ValueError):
        return
    model_key, ticker = other.model_key, other.ticker
    current = default_config(ticker, model_key)
    rows = sim_tuning.compare_settings(current, other)
    # The section once per group, as the form heads it, not on every row.
    for row, before in zip(rows, [None, *rows]):
        row["group"] = row["section"] if before is None or before["section"] != row["section"] else ""
    frame = pd.DataFrame({
        "": [r["group"] for r in rows],
        "Setting": [r["setting"] for r in rows],
        "Current": [r["base"] if r["base"] is not None else "—" for r in rows],
        "Selected": [r["other"] if r["other"] is not None else "—" for r in rows],
    })
    # Folded away like the signatures under it: the caption below says what
    # changed, and the whole table is wanted only to read a setting in full.
    with st.expander("Configuration: current vs selected"):
        # A static table rather than a dataframe: it wraps a long value instead
        # of cutting it off, and a comparison is read whole, never sorted or
        # scrolled.
        st.table(
            frame.style.apply(
                lambda r: [_TUNING_CHANGED_TINT if rows[r.name]["changed"] else ""] * len(r),
                axis=1,
            ),
            hide_index=True,
        )
    changed = [r["setting"].lower() for r in rows if r["changed"]]
    st.caption(
        f"The current configuration is {_tuning_current_origin(model_key, ticker)}. "
        + (
            f"The selected one changes {len(changed)} setting"
            f"{'' if len(changed) == 1 else 's'} of it, tinted: {', '.join(changed)}."
            if changed else "The selected one is the current configuration."
        )
        + " Set these in an Apple Trader setup on the Simulate tab to replay it with its "
        "full ledger, charts and decisions."
    )
    # Folded away: the table above says the same in words, and the signatures
    # are only wanted to find a run in Results or the Simulate tab.
    signature = rule_agent(APPLE_TRADER_KEY).signature
    with st.expander("Current and selected as signatures"):
        col_current, col_other = st.columns(2)
        with col_current:
            st.caption("Current")
            st.code(signature(current), language=None, wrap_lines=True)
        with col_other:
            st.caption("Selected")
            st.code(signature(other), language=None, wrap_lines=True)


def _render_tuning_set_base(job: dict, chosen: dict) -> None:
    """"Set as current configuration": the selected configuration becomes what
    every new run of its (model, ticker) pair starts from, in the live app's
    Apple Trader and Orchestra forms and in SimLab's Simulate and Tuning forms
    -- stored as the pair's base (`base_configs`). Beside it, what that would
    change, and the way back to the shipped defaults.

    The whole configuration is kept, not only the swept values: the selected
    combination was measured under every other setting of the job too.
    """
    job_id = job["job_id"]
    try:
        config = sim_tuning.make_config(job["spec"]["base"], chosen)
    except (TypeError, ValueError):
        return
    record = rule_agent(APPLE_TRADER_KEY).to_record(config)
    model_key, ticker = config.model_key, config.ticker
    pair = f"{_apple_model_label(model_key)} on {ticker}"
    current = base_configs.entry(model_key, ticker)
    is_current = current is not None and (
        base_configs.digest(current["config"]) == base_configs.digest(record)
    )
    refusal = (
        "The job is still running." if job["status"] == sim_tuning.RUNNING
        else base_error(config)
    )
    with st.container(horizontal=True, vertical_alignment="center"):
        set_clicked = st.button(
            "Set as current configuration", icon=":material/push_pin:",
            key=f"tune_set_base_{job_id}", disabled=is_current or bool(refusal),
            help=f"Make the selected configuration what every new run of {pair} starts "
            "from: the live app's Apple Trader and Orchestra forms and SimLab's Simulate "
            "and Tuning forms open on it, open pages included. The whole configuration is "
            "kept, not only the values swept here, its days-off rule included — with any "
            "kind of special day unticked above. Nothing already running or already "
            "stored changes.",
        )
        clear_clicked = current is not None and st.button(
            "Restore shipped defaults", icon=":material/restart_alt:",
            key=f"tune_clear_base_{job_id}",
            help=f"New runs of {pair} start from "
            + (
                f"{_apple_model_label(parent)}'s configuration on {ticker} again."
                if (parent := apple_models.rules_of(model_key, ticker))
                else "the defaults the code ships again."
            ),
        )
    starts = _tuning_current_origin(model_key, ticker)
    if is_current:
        st.caption(
            f":material/check_circle: The selected configuration is {pair}'s current "
            f"configuration (set {str(current.get('set_at', ''))[:10]}): new runs of the "
            "pair start from it."
        )
    elif refusal:
        st.caption(
            ":material/block: The selected configuration cannot be made current. "
            f"{refusal} New runs of {pair} start from {starts}."
        )
    else:
        changes = apple_trader_ui.config_changes(config, default_config(ticker, model_key), "now")
        st.caption(
            f"New runs of {pair} start from {starts}. "
            + (
                f"Setting the selected configuration changes {'; '.join(changes)}."
                if changes else "The selected configuration starts from the same one."
            )
        )
    if set_clicked:
        base_configs.set_base(record, source={
            "job_id": job_id, "overrides": chosen, "label": "selected",
            # The special sessions switched off on the job's results, which
            # the record's days-off rule (`skip_events`) now sits out.
            "left_out_days": list(job.get("excluded_days") or ()),
        })
        st.toast(f"{pair} now starts from the selected configuration.", icon=":material/push_pin:")
        st.rerun()
    if clear_clicked:
        base_configs.clear(model_key, ticker)
        st.toast(
            f"{pair} starts from {_tuning_current_origin(model_key, ticker)} again.",
            icon=":material/restart_alt:",
        )
        st.rerun()


def _tuning_usd(value: float, cents: bool = False) -> str:
    """A signed dollar amount for markdown: `+$134`, `−$517` (`+$82.40` with cents).

    The `$` is escaped because Streamlit's markdown reads a pair of bare dollar
    signs as a formula and typesets everything between them.
    """
    return f"{'+' if value >= 0 else '−'}\\${abs(value):,.{2 if cents else 0}f}"


_TUNING_WIN_RATE_HELP = (
    "Share of round trips that made money, fees included. A round trip runs from the "
    "buy that opens a flat book to the sell that flattens it, however many rungs and "
    "partial takes it had. Blank for a cell replayed before round trips were counted."
)
_TUNING_SHARPE_HELP = (
    f"Annualized Sharpe ratio: profit a session ÷ its std × √{sim_tuning.TRADING_DAYS}, every "
    "session counted, traded or not, the risk-free rate taken as zero. On one week's five "
    "sessions it is a rough read; the sum's is over every session of every dataset."
)


def _tuning_cell_rows(job: dict) -> list[dict]:
    """Every summed combination, the most total profit first, with each
    dataset's share."""
    names = sim_tuning.dataset_names(job["spec"], by_date=True)
    per_dataset = [
        {sim_tuning.overrides_key(c["overrides"]): c for c in job["cells"].get(name) or ()}
        for name in names
    ]
    rows = []
    for cell in sim_tuning.summed_cells(job):
        if not sim_tuning.is_scored(cell):
            continue
        key = sim_tuning.overrides_key(cell["overrides"])
        row = {
            _tuning_param_label(name): value for name, value in cell["overrides"].items()
        }
        row.update(
            profit=cell["profit"], return_pct=cell["return_pct"],
            sharpe=sim_tuning.sharpe(cell), trades=cell["trades"],
            win_rate=sim_tuning.win_rate(cell),
            days_up=cell["days_up"], days_traded=cell["days_traded"],
            worst_day=cell["worst_day"],
        )
        for index, found in enumerate(per_dataset):
            part = found.get(key)
            row[f"ds_{index}"] = part["profit"] if sim_tuning.is_scored(part) else None
        row["source"] = (
            f"{cell['reused']} of {cell['datasets']} from stored runs" if cell["reused"]
            else "swept"
        )
        rows.append(row)
    rows.sort(key=lambda r: r["profit"], reverse=True)
    return rows


def _tuning_session_bars(symbol: str, feed: str, days: list[str]) -> dict[str, dict]:
    """Each session's stored daily bar (o, h, l, c), keyed by ET date.

    Daily bars are stamped at midnight exchange time in UTC (04:00Z or 05:00Z),
    so the session a bar belongs to is its date in ET, not in UTC. A day with no
    stored daily bar is left out rather than drawn as an empty candle.
    """
    wanted = set(days)
    bars = {}
    for bar in sim_data.load_daily_bars(symbol, feed):
        day = pd.Timestamp(bar["t"]).tz_convert(MARKET_TZ).date().isoformat()
        if day in wanted:
            bars[day] = {k: bar[k] for k in ("o", "h", "l", "c")}
    return bars


_BIAS_MARK = {
    "bullish": ("▲", PALETTE["up"]),
    "neutral": ("→", PALETTE["muted"]),
    "bearish": ("▼", PALETTE["down"]),
}


def _tuning_color(index: int) -> str:
    """One dataset's colour, in the order the job shows them (oldest first)."""
    return _DRIFT_SERIES_COLORS[index % len(_DRIFT_SERIES_COLORS)]


def _tuning_shown_days(job: dict, chosen: "dict | None" = None) -> dict[str, list[str]]:
    """{feed: sessions the selected configuration (`chosen`) was scored on}
    across every dataset of the job; empty with nothing selected."""
    by_feed: dict[str, list[str]] = {}
    for dataset in job["spec"]["datasets"]:
        cell = _tuning_shown_cell(job, dataset["name"], chosen)
        if sim_tuning.is_scored(cell):
            by_feed.setdefault(dataset["feed"], []).extend(cell["daily"])
    return by_feed


def _tuning_session_context(job: dict, chosen: "dict | None" = None) -> dict:
    """The VIX open and the pre-market bias of every session the selected
    configuration (`chosen`) was scored on.

    The biases are only read from the briefings already cached
    (`session_context`), from the provider/model that covers the most of these
    sessions; the Tuning tab never writes one -- a briefing is an LLM call. A
    session without a cached briefing shows "no bias".
    """
    symbol = job["spec"]["base"]["ticker"]
    days = sorted({d for ds in _tuning_shown_days(job, chosen).values() for d in ds})
    # On a tie, the briefings this tab used to write: the env's provider.
    briefer = sim_session.briefing_provider()
    source, biases = sim_session.cached_biases(
        symbol, days, prefer=briefer[:2] if briefer else None
    )
    return {
        "vix": sim_session.vix_opens(days),
        "biases": biases,
        "provider": f"{source[0]} · {source[1]}" if source else None,
        "missing": [d for d in days if d not in biases],
    }


@st.cache_data(show_spinner="Forecasting each session's day range…")
def _tuning_forecast(symbol: str, model_key: str, feed: str, day: str, signature: tuple) -> dict:
    """One session's morning forecast of its high and low, as the replay made it.

    The stored tape's opening minutes `_overlay_day` hands the overlays, so the
    range is the one every cell's levels hung off at 09:35, whatever the
    configuration did with it afterwards. `signature`
    (`drift.signature`) is the half of the key that moves when the store or
    the model does; a day with no forecast is cached with its reason, as
    `_overlay_day` caches its notes.
    """
    session = date.fromisoformat(day)
    market = SimMarket([symbol], [session], feed)
    result = model_overlays.session_forecast(
        model_key, symbol, market.series[symbol].minute_bars, session_date=session,
    )
    forecast = result["forecast"]
    bars = market.series[symbol].minute_bars
    return {
        "high": float(forecast["pred_high"]) if forecast else None,
        "low": float(forecast["pred_low"]) if forecast else None,
        "made_at": f"{pd.Timestamp(result['made_at']):%H:%M}" if forecast else None,
        "problem": result["problem"],
        "overlay": result["overlay"],
        # When the tape first went outside it, for the breach-day switches.
        "breach": sim_special.forecast_breach(
            bars, forecast["pred_high"], forecast["pred_low"], result["made_at"],
        ) if forecast else None,
    }


def _tuning_forecasts(job: dict, chosen: "dict | None" = None) -> dict:
    """{"days": {day: forecast}, "overlay", "notes"} for every session the
    selected configuration (`chosen`) was scored on, from the model that
    configuration trades on."""
    spec = job["spec"]
    symbol = spec["base"]["ticker"]
    shown = chosen or {}
    # The model whose forecast the levels hang off, which is also whose saved
    # file the cache key reads.
    model_key = model_overlays.trader_model(
        sim_tuning.make_config(spec["base"], shown), symbol
    )
    out = {"days": {}, "overlay": None, "notes": []}
    missing: dict[str, str] = {}
    for feed, days in _tuning_shown_days(job, chosen).items():
        signature = sim_drift.signature(model_key, symbol, feed)
        for day in days:
            found = _tuning_forecast(symbol, model_key, feed, day, signature)
            out["overlay"] = found["overlay"]
            if found["high"] is None:
                missing[day] = found["problem"]
            else:
                out["days"][day] = found
    if missing:
        first = min(missing)
        out["notes"].append(
            f"No predicted range for {len(missing)} session(s) — {first}: {missing[first]}"
        )
    return out


def _tuning_day_label(day: str, context: dict) -> str:
    lines = [day]
    record = context["biases"].get(day)
    if record:
        icon, color = _BIAS_MARK.get(record["bias"], ("?", PALETTE["muted"]))
        lines.append(f"<span style='color:{color}'>{icon} {record['bias']}</span>")
    else:
        lines.append(f"<span style='color:{PALETTE['muted']}'>no bias</span>")
    vix = context["vix"].get(day)
    lines.append(f"VIX {vix:.1f}" if vix is not None else "VIX –")
    return "<br>".join(lines)


def _tuning_day_hover(day: str, context: dict) -> str:
    record = context["biases"].get(day)
    vix = context["vix"].get(day)
    bias = f"{record['bias']} ({record['confidence']} confidence)" if record else "no briefing"
    return f"pre-market: {bias}<br>VIX open: " + (f"{vix:.2f}" if vix is not None else "–")


def _tuning_forecast_hover(forecast: dict, bar: "dict | None") -> str:
    lines = [
        f"predicted {forecast['low']:.2f} – {forecast['high']:.2f} "
        f"(forecast at {forecast['made_at']})"
    ]
    if bar is not None:
        lines.append(f"actual {bar['l']:.2f} – {bar['h']:.2f}")
        lines.append(
            f"actual − predicted: high {bar['h'] - forecast['high']:+.2f}, "
            f"low {bar['l'] - forecast['low']:+.2f}"
        )
    return "<br>".join(lines)


def _tuning_move_hover(bar: dict) -> str:
    """A session's open → close and high − low, in dollars and against its open."""
    move, span = bar["c"] - bar["o"], bar["h"] - bar["l"]
    return (
        f"open {bar['o']:.2f} → close {bar['c']:.2f}: {move:+.2f} ({move / bar['o']:+.2%})"
        f"<br>high {bar['h']:.2f} − low {bar['l']:.2f}: {span:.2f} "
        f"({span / bar['o']:.2%} of the open)"
    )


def _tuning_daily_chart(
    job: dict,
    context: "dict | None" = None,
    chosen: "dict | None" = None,
    forecasts: "dict | None" = None,
) -> go.Figure:
    """The selected configuration's (`chosen`'s) profit per session over the
    daily candles, and under them each session's open → close and high − low;
    the market panels alone with nothing selected. `forecasts`
    (`_tuning_forecasts`) boxes each session's predicted high and low behind
    its candle."""
    spec = job["spec"]
    symbol = spec["base"]["ticker"]
    context = context or {"vix": {}, "biases": {}}
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        row_heights=[0.34, 0.34, 0.16, 0.16],
    )
    bars: dict[str, dict] = {}
    for index, dataset in enumerate(sim_tuning.chronological(spec["datasets"])):
        cell = _tuning_shown_cell(job, dataset["name"], chosen)
        if not sim_tuning.is_scored(cell):
            continue
        days = list(cell["daily"])
        found = _tuning_session_bars(symbol, dataset["feed"], days)
        bars.update(found)
        # The day's move and range ride along, so one hover on a profit
        # reads it against what the market did.
        fig.add_trace(go.Bar(
            x=days, y=[cell["daily"][d] for d in days],
            name=f"Selected on {dataset['name']}", marker_color=_tuning_color(index),
            hovertext=[
                _tuning_day_hover(d, context)
                + (f"<br>{_tuning_move_hover(found[d])}" if d in found else "")
                for d in days
            ],
        ), row=1, col=1)
    predicted = (forecasts or {}).get("days") or {}
    if predicted:
        # A box from the predicted low to the predicted high, behind the candle:
        # a wick through its lid or floor is the session trading outside the
        # forecast. Added before the candles so they draw over it.
        overlay = forecasts["overlay"]
        color = MODEL_OVERLAY_COLORS[overlay]
        days = sorted(predicted)
        fig.add_trace(go.Bar(
            x=days,
            base=[predicted[d]["low"] for d in days],
            y=[predicted[d]["high"] - predicted[d]["low"] for d in days],
            width=0.7,
            name=model_overlays.label(overlay),
            marker=dict(color=_rgba(color, 0.18), line=dict(color=color, width=1.5)),
            customdata=[_tuning_forecast_hover(predicted[d], bars.get(d)) for d in days],
            hovertemplate="%{customdata}<extra></extra>",
        ), row=2, col=1)
    if bars:
        days = sorted(bars)
        fig.add_trace(go.Candlestick(
            x=days,
            open=[bars[d]["o"] for d in days],
            high=[bars[d]["h"] for d in days],
            low=[bars[d]["l"] for d in days],
            close=[bars[d]["c"] for d in days],
            name=f"{symbol} daily",
            increasing_line_color=PALETTE["up"],
            decreasing_line_color=PALETTE["down"],
        ), row=2, col=1)
        # The candle's body and its whole length as bars of their own, read
        # off a zero line rather than off the price.
        moves = [bars[d]["c"] - bars[d]["o"] for d in days]
        hover = [_tuning_move_hover(bars[d]) for d in days]
        fig.add_trace(go.Bar(
            x=days, y=moves, name="Open → close", showlegend=False,
            marker_color=[PALETTE["up"] if m >= 0 else PALETTE["down"] for m in moves],
            customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        ), row=3, col=1)
        fig.add_trace(go.Bar(
            x=days, y=[bars[d]["h"] - bars[d]["l"] for d in days], name="High − low",
            showlegend=False, marker_color=PALETTE["muted"],
            customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        ), row=4, col=1)
    fig.update_xaxes(
        type="category", categoryorder="category ascending", gridcolor=PALETTE["grid"],
        rangeslider_visible=False,
    )
    # Each session's label carries what the morning looked like: the pre-market
    # briefing's call and the VIX's opening print. Set on the bottom axis only,
    # the one a shared x shows.
    shown_days = _tuning_shown_days(job, chosen).values()
    all_days = sorted({d for ds in shown_days for d in ds} | set(bars))
    fig.update_xaxes(
        tickvals=all_days, ticktext=[_tuning_day_label(d, context) for d in all_days],
        row=4, col=1,
    )
    fig.update_yaxes(title="Profit ($)", row=1, col=1)
    fig.update_yaxes(title=f"{symbol} ($)", row=2, col=1)
    fig.update_yaxes(title="Open→close", row=3, col=1)
    fig.update_yaxes(title="High−low", rangemode="tozero", row=4, col=1)
    fig.update_yaxes(gridcolor=PALETTE["grid"])
    fig.update_yaxes(zeroline=True, zerolinecolor=PALETTE["muted"], row=3, col=1)
    # The configuration as a subtitle: on the title's line it ran under the
    # chart's toolbar.
    fig.update_layout(
        title=dict(text="Session by session") if chosen is None else dict(
            text="Selected — session by session",
            subtitle=dict(text=_tuning_values_text(chosen)),
        ),
        barmode="group",
    )
    _chart_layout(fig, height=760)
    fig.update_layout(margin=dict(t=70, b=80))
    return fig


def _tuning_session_spread(job: dict, chosen: dict) -> "list[tuple[str, float, bool]]":
    """(day, profit, traded) for every session the selected configuration
    (`chosen`) was scored on, dataset by dataset: a session two datasets share
    is in it once for each, as the sum's profit a session and Sharpe ratio
    count it."""
    out = []
    for dataset in sim_tuning.chronological(job["spec"]["datasets"]):
        cell = _tuning_shown_cell(job, dataset["name"], chosen)
        if not sim_tuning.is_scored(cell):
            continue
        traded = sim_tuning.traded_sessions(cell)
        out.extend(
            (day, float(profit), day in traded) for day, profit in sorted(cell["daily"].items())
        )
    return out


def _tuning_bin_width(span: float, count: int) -> float:
    """The round bin width -- 1, 2, 2.5 or 5 × a power of ten dollars --
    nearest to 2√`count` bins (8 to 30) over `span` dollars."""
    target = min(max(round(2 * math.sqrt(count)), 8), 30)
    raw = max(span / target, 0.01)
    power = 10 ** math.floor(math.log10(raw))
    return min((m * power for m in (1, 2, 2.5, 5, 10)), key=lambda w: abs(math.log(w / raw)))


def _tuning_profit_histogram(job: dict, chosen: dict) -> "go.Figure | None":
    """How the selected configuration's (`chosen`'s) session profits spread:
    sessions that bought, binned by their profit with $0 on a bin edge, red
    under it and green over it; the sessions without a trade as a grey bar of
    their own at $0, between the two; the mean and median of every session.
    None with no session scored."""
    spread = _tuning_session_spread(job, chosen)
    if not spread:
        return None
    profits = [profit for _, profit, _ in spread]
    idle = [day for day, _, traded in spread if not traded]
    width = _tuning_bin_width(
        max(0.0, *profits) - min(0.0, *profits), max(len(spread) - len(idle), 1)
    )
    cents = width != round(width)
    usd = lambda v: f"{'+' if v >= 0 else '−'}${abs(v):,.{2 if cents else 0}f}"  # noqa: E731

    def listed(days: "list[str]") -> str:
        """Up to eight of `days`, four to a hover line."""
        lines = [", ".join(days[i:i + 4]) for i in range(0, min(len(days), 8), 4)]
        return "<br>".join(lines) + (f"<br>and {len(days) - 8} more" if len(days) > 8 else "")

    # Rounded before the floor: 0.3 / 0.1 is 2.999… and would land a bin low.
    bins: dict[int, list[str]] = {}
    for day, profit, traded in spread:
        if traded:
            bins.setdefault(math.floor(round(profit / width, 9)), []).append(day)
    fig = go.Figure()
    for name, color, keys in (
        ("Losing sessions", PALETTE["down"], [k for k in sorted(bins) if k < 0]),
        ("Winning sessions", PALETTE["up"], [k for k in sorted(bins) if k >= 0]),
    ):
        if not keys:
            continue
        # Bars narrower than their bin leave a gap at every edge; the one at
        # $0 holds the no-trade bar, so nothing overlaps.
        fig.add_trace(go.Bar(
            x=[(k + 0.5) * width for k in keys], y=[len(bins[k]) for k in keys],
            width=0.7 * width, name=name, marker_color=color,
            customdata=[[f"{usd(k * width)} to {usd((k + 1) * width)}", listed(bins[k])]
                        for k in keys],
            hovertemplate="%{customdata[0]}<br>%{y} session(s):<br>%{customdata[1]}"
            "<extra></extra>",
        ))
    if idle:
        fig.add_trace(go.Bar(
            x=[0.0], y=[len(idle)], width=0.24 * width, name="No trade",
            marker_color=PALETTE["muted"], customdata=[[listed(idle)]],
            hovertemplate="No trade<br>%{y} session(s):<br>%{customdata[0]}<extra></extra>",
        ))
    top = max([len(days) for days in bins.values()] + [len(idle)])
    for name, value, color, dash in (
        ("Mean", statistics.fmean(profits), PALETTE["accent"], "solid"),
        ("Median", statistics.median(profits), PALETTE["orange"], "dash"),
    ):
        fig.add_trace(go.Scatter(
            x=[value, value], y=[0, top * 1.08], mode="lines", name=f"{name} {usd(value)}",
            line=dict(color=color, width=2, dash=dash),
            hovertemplate=f"{name} of every session: {usd(value)}<extra></extra>",
        ))
    fig.add_vline(x=0, line=dict(color=PALETTE["muted"], width=1), layer="below")
    fig.update_layout(
        title=dict(
            text="Selected — profit per session",
            subtitle=dict(text=_tuning_values_text(chosen)),
        ),
        barmode="overlay",
    )
    _chart_layout(fig, height=360)
    fig.update_layout(margin=dict(t=70))
    # Plotly.js 3.6 drops a format with a sign in it ("+$,.0f") as a bad one.
    fig.update_xaxes(title="Profit in the session ($)", tickformat="$,.2~f", zeroline=False)
    fig.update_yaxes(
        title="Sessions", rangemode="tozero", tickformat=",d", dtick=1 if top <= 10 else None,
    )
    return fig


def _tuning_spread_caption(job: dict, chosen: dict) -> str:
    """Under the histogram: the session counts it is drawn from, the best and
    the worst, and how they were counted."""
    spread = _tuning_session_spread(job, chosen)
    profits = [profit for _, profit, _ in spread]
    traded = [profit for _, profit, done in spread if done]
    up = sum(1 for p in traded if p > 0.005)
    down = sum(1 for p in traded if p < -0.005)
    idle = len(spread) - len(traded)
    return (
        f"{len(spread)} sessions: {up} up, {down} down"
        + (f", {idle} without a trade" if idle else "")
        + f" · best {_tuning_usd(max(profits), cents=True)}, "
        f"worst {_tuning_usd(min(profits), cents=True)}. Fees included; every session "
        "counted, traded or not, and one that two datasets share once for each — as the "
        "profit a session and the Sharpe ratio count them."
    )


def _render_tuning_session_context(
    job: dict, context: dict, chosen: "dict | None" = None
) -> None:
    """Under the chart: where the labels come from, and each morning's briefing,
    beside the selected configuration's (`chosen`'s) profit that day."""
    if not context["biases"]:
        st.caption(
            ":material/info: No cached pre-market briefing for these sessions, so they "
            "carry no bias. The Tuning tab only reads briefings, it never writes them."
        )
        return
    if context["missing"]:
        st.caption(
            f":material/info: {len(context['missing'])} session(s) have no cached "
            f"{context['provider']} briefing and show no bias — the Tuning tab only reads "
            "briefings, it never writes them."
        )
    profit = {}
    for name in sim_tuning.dataset_names(job["spec"]):
        cell = _tuning_shown_cell(job, name, chosen)
        if sim_tuning.is_scored(cell):
            profit.update(cell["daily"])
    rows = [
        {
            "day": day,
            "bias": record["bias"],
            "confidence": record["confidence"],
            "vix_open": context["vix"].get(day),
            "profit": profit.get(day),
            "summary": record["summary"],
        }
        for day, record in sorted(context["biases"].items())
    ]
    with st.expander(
        f"Pre-market briefings ({context['provider']})", icon=":material/wb_twilight:"
    ):
        st.caption(
            "Written as of 09:25 ET each session from what was known then — the daily "
            "closes and SPY/VIX/VIX3M closes before that day, the week's news up to "
            "09:25, and the earnings schedule; no fundamentals, analyst targets or "
            "alternative data, which have no point-in-time history. Read from the cache "
            "(`data/simlab/session_context/briefings/`), never written here: the first "
            "answer cached for a session is the one kept. VIX open is ^VIX's opening "
            "print that day."
        )
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            "day": "Session",
            "bias": "Bias",
            "confidence": "Confidence",
            "vix_open": st.column_config.NumberColumn("VIX open", format="%.2f"),
            "profit": st.column_config.NumberColumn(
                "Selected profit ($)", format="%+.2f"
            ),
            "summary": st.column_config.TextColumn("Summary", width="large"),
        })


def _tuning_special_key(job_id: str, kind: str) -> str:
    """The widget key of one kind of special session's switch on one job."""
    return f"tune_special_{job_id}_{kind}"


def _tuning_special_spec(spec: dict) -> str:
    """What a job's special sessions depend on, as the two caches' key."""
    return json.dumps(
        {"base": {"ticker": spec["base"]["ticker"]}, "datasets": spec["datasets"]},
        sort_keys=True,
    )


@st.cache_data(ttl=600, show_spinner=False)
def _tuning_special_sessions(spec_json: str) -> "list[dict]":
    """`special_days.special_days` for one job. Cached ten minutes: a calendar
    row or a briefing verdict added meanwhile shows by then."""
    return sim_special.special_days(json.loads(spec_json))


@st.cache_data(ttl=600, show_spinner=False)
def _tuning_special_rows(spec_json: str) -> "tuple[list[dict], dict]":
    """(`_tuning_special_sessions`, each earnings row's result) for one job:
    the results may be fetched, so only the job shown asks for them.

    The CPI and jobs-report lookups are not in here -- they are read on every
    run, so a lookup shows the moment it is kept.
    """
    spec = json.loads(spec_json)
    rows = _tuning_special_sessions(spec_json)
    reports = [r["report"] for r in rows if r.get("report")]
    earnings = sim_special.earnings_results(spec["base"]["ticker"], reports) if reports else {}
    return rows, earnings


def _tuning_current_skips(spec: dict) -> "set[str]":
    """The kinds of special session the pair's current configuration sits out."""
    try:
        own = sim_tuning.make_config(spec["base"], {})
        return set(default_config(own.ticker, own.model_key).skip_events or ())
    except (TypeError, ValueError):
        return set()


def _tuning_left_out(job: dict, rows: "list[dict]") -> "list[str]":
    """The kinds of special session (of `rows`) a job is read without: those
    switched off, or while its switches have not been drawn -- every job but
    the one shown -- the ones its current configuration sits out, which is how
    they start. A kind the job itself sat out has no replay to leave out."""
    sat_out = set(job["spec"]["base"].get("skip_events") or ())
    current_skips = _tuning_current_skips(job["spec"])
    found = {r["category"] for r in rows}
    return [
        k for k in event_days.CATEGORIES
        if k in found and k not in sat_out
        and not st.session_state.get(
            _tuning_special_key(job["job_id"], k), k not in current_skips
        )
    ]


def _tuning_days_out(job: dict) -> "set[str]":
    """The sessions `_render_tuning_special_days` reads a job without."""
    rows = _tuning_special_sessions(_tuning_special_spec(job["spec"]))
    left_out = _tuning_left_out(job, rows)
    return {r["day"] for r in rows if r["category"] in left_out}


def _render_tuning_special_days(job: dict) -> dict:
    """The job's special sessions -- earnings, CPI, jobs reports, shocks -- and
    one switch per kind; returns the job as the rest of its results read it.

    Each session shows what was expected, what came and the surprise
    (`special_days.outcome_cells`), and what each option of the table under
    it (`_tuning_options`) -- the current configuration, the bests and the
    one selected -- made on it as replayed, so the sessions read with nothing
    selected too. A kind switched off is left out of everything under it:
    the job comes back as if every configuration had sat those sessions out
    (`tuning.without_days`) -- profits, heatmaps and best options -- with the
    kind in the job's days-off rule, so the selected configuration, and the
    one "Set as current configuration" keeps, sits them out too.

    A kind the job's configuration already sat out has no replay to measure,
    so its switch is off and cannot be turned on. A kind none of the job's
    sessions is has nothing to measure either, and no switch: the job reads
    as the pair's current configuration has it, so a job replayed with no
    days off -- every new one since 2026-11-06 -- does not drop it from the
    configuration "Set as current configuration" keeps.
    """
    spec = job["spec"]
    rows, earnings = _tuning_special_rows(_tuning_special_spec(spec))
    job_id = job["job_id"]
    kinds = [k for k in event_days.CATEGORIES if any(r["category"] == k for r in rows)]
    sat_out = set(spec["base"].get("skip_events") or ())
    measured = [k for k in kinds if k not in sat_out]
    # The switches are drawn below the numbers they change, so their state is
    # read first: last run's, or for a kind never switched, as the pair's
    # current configuration trades -- off for a kind it sits out (since
    # 2026-10-28, the user's: a square made current with a kind switched off
    # came back ticked, so the current configuration was not on the grid).
    current_skips = _tuning_current_skips(spec)
    unmet = [k for k in event_days.CATEGORIES if k in current_skips and k not in kinds]
    if not rows:
        return sim_tuning.without_days(job, (), unmet)
    for kind in measured:
        st.session_state.setdefault(_tuning_special_key(job_id, kind), kind not in current_skips)
    left_out = _tuning_left_out(job, rows)
    days_out = {r["day"] for r in rows if r["category"] in left_out}
    read = sim_tuning.without_days(job, days_out, [*left_out, *unmet])
    # A column per option rather than the selected one's alone (since
    # 2026-11-07, the user's: nothing is selected for them, so the column
    # read None until a square was clicked). The options are the read job's,
    # as the table under this one lists them; what each made is the stored
    # job's, so a session left out still shows what it made as replayed.
    options = _tuning_options(read, _tuning_chosen(read))

    def made(overrides: dict, row: dict) -> "float | None":
        # The first dataset that has the session scored: one not swept yet
        # leaves the session to the next that shares it.
        for name in row["datasets"]:
            cell = sim_tuning.cell_at(job, name, overrides)
            if sim_tuning.is_scored(cell) and row["day"] not in (cell.get("sat_out_days") or ()):
                found = (cell.get("daily") or {}).get(row["day"])
                if found is not None:
                    return found
        return None

    table, impact = [], {}
    for row in rows:
        day, kind = row["day"], row["category"]
        mine = {f"option_{i}": made(overrides, row) for i, (_, overrides) in enumerate(options)}
        status = (
            "never traded" if kind in sat_out
            else "left out" if day in days_out else "counted"
        )
        release = sim_special.release_outcome(kind, day) if kind in sim_special.RELEASES else None
        table.append({
            "day": day, "datasets": ", ".join(row["datasets"]),
            "kind": event_days.LABELS[kind], "event": row["what"],
            **sim_special.outcome_cells(row, earnings),
            "source": ((release or {}).get("sources") or [None])[0],
            **mine, "status": status,
        })
        if kind in measured:
            for column, profit in mine.items():
                by_kind = impact.setdefault(column, {})
                by_kind[kind] = by_kind.get(kind, 0.0) + (profit or 0.0)

    sessions = len({r["day"] for r in rows})
    with st.expander(
        f"Special days — {sessions} session{'s' if sessions != 1 else ''} with earnings, "
        "a CPI or jobs release, or a shock",
        icon=":material/event:", expanded=bool(measured),
    ):
        st.caption(
            "The sessions a days-off rule acts on, found as a replay finds them. Untick a "
            "kind to read everything below — profits, heatmaps and best options — as if "
            "every configuration had sat those sessions out: each one's profit taken out, "
            "the session kept as one that did not trade. The selected configuration then "
            "sits that kind out too, and **Set as current configuration** keeps it so. A "
            "kind the current configuration sits out starts unticked, so the grid opens "
            "as it trades."
        )
        with st.container(horizontal=True):
            for kind in kinds:
                count = len({r["day"] for r in rows if r["category"] == kind})
                label = f"{event_days.LABELS[kind]} ({count})"
                if kind in sat_out:
                    st.checkbox(
                        label, value=False, disabled=True,
                        key=f"tune_special_sat_{job_id}_{kind}",
                        help="This job's configuration sat these sessions out, so it "
                        "never traded them and there is nothing to put back.",
                    )
                else:
                    st.checkbox(
                        label, key=_tuning_special_key(job_id, kind),
                        help="Ticked: counted like any other session. Unticked: every "
                        "configuration below sits these sessions out, and so does the "
                        "selected one.",
                    )
        labels = {f"option_{i}": " · ".join(roles) for i, (roles, _) in enumerate(options)}
        money = st.column_config.NumberColumn
        st.dataframe(
            pd.DataFrame(table), hide_index=True, placeholder="—",
            # What the session made first; where it came from last.
            column_order=[
                "day", "kind", *labels, "status", "measure", "expected", "actual",
                "surprise", "more", "event", "datasets", "source",
            ],
            column_config={
                "day": "Session", "datasets": "Dataset", "kind": "Kind", "event": "Event",
                "measure": "Measure", "expected": "Expected", "actual": "Actual",
                "surprise": "Surprise",
                "more": st.column_config.TextColumn(
                    "Also", help="The release's other figures: actual vs expected (surprise)."
                ),
                "source": st.column_config.LinkColumn(
                    "Source", display_text="page",
                    help="The first page the lookup read, for a CPI or jobs release.",
                ),
                **{
                    column: money(
                        f"{label} ($)", format="%+.2f",
                        help="What this option — a row of the table below — made on the "
                        "session as replayed, a session left out too. — where it never "
                        "traded the session or has not replayed it yet.",
                    )
                    for column, label in labels.items()
                },
                "status": "Counted",
            },
        )
        if impact:
            st.caption(
                "As replayed, these sessions made — "
                + "; ".join(
                    f"{labels[column]}: "
                    + ", ".join(
                        f"{event_days.LABELS[kind]} {_tuning_usd(profit)}"
                        for kind, profit in by_kind.items()
                    )
                    for column, by_kind in impact.items()
                )
                + ". Taking a session out leaves the days after it as replayed: sitting it "
                "out would have sized them from slightly different cash."
            )
        never = [event_days.LABELS[k] for k in kinds if k in sat_out]
        if never:
            st.caption(
                f":material/info: This job's configuration sat out {', '.join(never)} "
                "sessions, so it never traded them. A new job replays every session, so "
                "its results measure them."
            )
        if unmet:
            st.caption(
                ":material/info: No session here is a "
                f"{', '.join(event_days.LABELS[k] for k in unmet)}: the job reads as "
                "the current configuration has it, sitting them out."
            )
        errors_key = f"tune_special_errors_{job_id}"
        for error in st.session_state.get(errors_key, ()):
            st.warning(error)
        missing = sim_special.missing_releases(rows)
        if missing and st.button(
            f"Look up expected and actual figures for {len(missing)} "
            f"release{'s' if len(missing) != 1 else ''}",
            icon=":material/travel_explore:", key=f"tune_special_lookup_{job_id}",
            help=f"Claude ({sim_special.LOOKUP_MODEL}) searches the web for each CPI or "
            "jobs report's consensus and actual figures — about half a minute and \\$0.20 "
            "a release. Each answer is kept, with the pages it came from, and serves "
            "every job.",
        ):
            errors = []
            with st.status("Looking releases up…") as status:
                for kind, day in missing:
                    status.update(label=f"Looking up the {event_days.LABELS[kind]} of {day}…")
                    try:
                        sim_special.lookup_release(kind, day)
                    except Exception as exc:  # noqa: BLE001 -- one failure, not the tab
                        errors.append(f"{event_days.LABELS[kind]} of {day}: {exc}")
            st.session_state[errors_key] = errors
            st.rerun()
    if left_out:
        st.caption(
            f":material/event_busy: Leaving out {len(days_out)} special "
            f"session{'s' if len(days_out) != 1 else ''} "
            f"({', '.join(event_days.LABELS[k] for k in left_out)}): everything below "
            "reads the job as if every configuration had sat "
            f"{'it' if len(days_out) == 1 else 'them'} out."
        )
    return read


def _tuning_breach_key(job_id: str, kind: str) -> str:
    """Where one breach-day switch on one job keeps whether it is ticked.

    Not the checkbox's own key: the checkbox lives inside a lazy expander and
    is not drawn while that is shut, and Streamlit drops a widget's state on
    the first run that does not draw it -- an unticked kind would come back
    ticked as soon as the box was closed, though the reading below goes on
    leaving it out. Nor seeded into a widget key: a value put there on a run
    before the widget exists is not sent to the browser when it is first
    drawn (Streamlit 1.59), which then shows -- and on its next report sends
    back -- its own unticked default. The checkbox is `<this>_box`, drawn from
    this value and writing it back on change (`_keep_tuning_breach_switch`)."""
    return f"tune_breach_{job_id}_{kind}"


def _keep_tuning_breach_switch(key: str) -> None:
    st.session_state[key] = bool(st.session_state[f"{key}_box"])


def _tuning_breach_rows(job: dict) -> "list[dict] | None":
    """One row per session of the job: what the tape did to its morning
    forecast (`special_days.forecast_breach`), or None for a model that makes
    no range forecast -- Fast&Furious, GoodMoments -- where nothing can be
    breached. A hybrid's is its levels model's, which its buy level hangs off.
    Each session's forecast is `_tuning_forecast`'s, cached as the session
    chart caches it."""
    spec = job["spec"]
    symbol = spec["base"]["ticker"]
    try:
        config = sim_tuning.make_config(spec["base"], {})
    except (TypeError, ValueError):
        return None
    model_key = model_overlays.trader_model(config, symbol)
    levels = apple_models.levels_of(model_key) or model_key
    if apple_models.strategy(levels) != apple_models.STRATEGY_DAYRANGE:
        return None
    found: dict[str, dict] = {}
    for dataset in spec["datasets"]:
        signature = sim_drift.signature(model_key, symbol, dataset["feed"])
        for day in sorted(dataset["days"]):
            row = found.get(day)
            if row is not None:
                row["datasets"].append(dataset["name"])
                continue
            forecast = _tuning_forecast(symbol, model_key, dataset["feed"], day, signature)
            found[day] = {
                "day": day, "datasets": [dataset["name"]], "forecast": forecast,
                "breach": forecast.get("breach"),
            }
    return [found[day] for day in sorted(found)]


def _tuning_breach_words(breach: "dict | None") -> str:
    """What the tape did to the forecast, for the table: "↑ 10:15", "↓ 11:02",
    both, "none", or "no forecast"."""
    if not breach:
        return "no forecast"
    sides = [
        f"{mark} {breach[side]}" for side, mark in (("high", "↑"), ("low", "↓"))
        if breach.get(side)
    ]
    return " · ".join(sides) if sides else "none"


def _render_tuning_breach_days(job: dict) -> dict:
    """The job's sessions split by whether the tape traded outside the morning
    forecast, one switch per kind (2026-12-03, the user's request: "include /
    exclude breach and non-breach days from analysis -- similar to special
    days"); returns the job as the rest of its results read it.

    A breach rule -- the extension, how far it goes, whether it shrinks, the
    re-arm -- acts only on a session that went outside the 9:35 range, so its
    worth is read best over those sessions alone. Unlike a special day no
    configuration can sit one out (the breach is known only at the bar that
    makes it), so a kind switched off leaves the reading, not the
    configuration: those sessions are dropped from every profit, session
    count, Sharpe ratio and best option below (`tuning.without_days` with
    `drop`), and **Set as current configuration** keeps the configuration as
    it is. A session with no forecast is neither kind: it is read only while
    both are.

    Every session's forecast has to be made once to know, so the table is
    worked out only while its expander is open -- or while a switch is off,
    which the reading below needs.
    """
    job_id = job["job_id"]
    for kind in sim_special.BREACH_KINDS:
        st.session_state.setdefault(_tuning_breach_key(job_id, kind), True)
    left_out = [
        k for k in sim_special.BREACH_KINDS if not st.session_state[_tuning_breach_key(job_id, k)]
    ]
    box = st.expander(
        "Breach days — sessions that traded outside the morning forecast",
        icon=":material/swap_vert:", key=f"tune_breach_open_{job_id}", on_change="rerun",
    )
    if not box.open and not left_out:
        return job
    rows = _tuning_breach_rows(job)
    if rows is None:
        with box:
            st.caption(
                "This model makes no morning forecast of the day's range, so no session "
                "can trade outside one."
            )
        return job
    kinds = {r["day"]: (r["breach"] or {}).get("kind") for r in rows}
    dropped = (
        set() if not left_out
        else {day for day, kind in kinds.items() if kind is None or kind in left_out}
    )
    read = sim_tuning.without_days(job, dropped, drop=True) if dropped else job
    if box.open:
        with box:
            _render_tuning_breach_table(job, read, rows, dropped)
    if left_out:
        kept = len(rows) - len(dropped)
        st.caption(
            f":material/filter_alt: Reading {kept} of {len(rows)} session"
            f"{'s' if len(rows) != 1 else ''} — "
            + ", ".join(
                sim_special.BREACH_LABELS[k] for k in sim_special.BREACH_KINDS if k not in left_out
            ).lower()
            + " only: everything below — profit and return a session, Sharpe, win rate, "
            "worst day, heatmaps and best options — is over those sessions alone."
            if kept else
            ":material/filter_alt: Both kinds of breach day are switched off, so no "
            "session is left to read."
        )
    return read


def _render_tuning_breach_table(job: dict, read: dict, rows: "list[dict]", dropped: set) -> None:
    """The breach-day switches and the session table under them."""
    job_id = job["job_id"]
    counts = {
        k: sum(1 for r in rows if (r["breach"] or {}).get("kind") == k)
        for k in sim_special.BREACH_KINDS
    }
    st.caption(
        "Each session's 09:35 forecast against the bars after it, as the replay made it. "
        "A breach rule — the extension, its size, its shrinking, waiting for a dip after "
        "an update — only acts on a session that traded outside the forecast, so untick "
        "a kind to read everything below over the other kind alone. These sessions are "
        "dropped from the reading, not sat out: no configuration can know a breach is "
        "coming, so **Set as current configuration** keeps the configuration as it is. "
        "A session with no forecast is read only while both kinds are."
    )
    with st.container(horizontal=True):
        for kind in sim_special.BREACH_KINDS:
            key = _tuning_breach_key(job_id, kind)
            st.checkbox(
                f"{sim_special.BREACH_LABELS[kind]} ({counts[kind]})",
                value=bool(st.session_state[key]), key=f"{key}_box",
                on_change=_keep_tuning_breach_switch, args=(key,),
                help="Ticked: read like any other session. Unticked: dropped from every "
                "number below.",
            )
    options = _tuning_options(read, _tuning_chosen(read))

    def made(overrides: dict, row: dict) -> "float | None":
        for name in row["datasets"]:
            cell = sim_tuning.cell_at(job, name, overrides)
            if sim_tuning.is_scored(cell):
                found = (cell.get("daily") or {}).get(row["day"])
                if found is not None:
                    return found
        return None

    table = []
    for row in rows:
        forecast, breach = row["forecast"], row["breach"] or {}
        table.append({
            "day": row["day"],
            "breach": _tuning_breach_words(row["breach"]),
            "predicted": (
                f"{forecast['low']:,.2f} – {forecast['high']:,.2f}"
                if forecast.get("high") is not None else None
            ),
            "traded": (
                f"{breach['bottom']:,.2f} – {breach['top']:,.2f}"
                if breach.get("top") is not None else None
            ),
            **{f"option_{i}": made(o, row) for i, (_, o) in enumerate(options)},
            "status": row["day"] not in dropped,
            "datasets": ", ".join(row["datasets"]),
        })
    labels = {f"option_{i}": " · ".join(roles) for i, (roles, _) in enumerate(options)}
    money = st.column_config.NumberColumn
    st.dataframe(
        pd.DataFrame(table), hide_index=True, placeholder="—",
        column_order=["day", "breach", *labels, "status", "predicted", "traded", "datasets"],
        column_config={
            "day": "Session",
            "breach": st.column_config.TextColumn(
                "Breach", help="The first bar through the predicted high (↑) and low (↓)."
            ),
            "predicted": st.column_config.TextColumn(
                "Predicted range", help="The morning forecast the levels hung off."
            ),
            "traded": st.column_config.TextColumn(
                "Traded after it", help="The session's low – high over the bars after the "
                "forecast was made."
            ),
            **{
                column: money(
                    f"{label} ($)", format="%+.2f",
                    help="What this option — a row of the table below — made on the session "
                    "as replayed, a dropped session too.",
                )
                for column, label in labels.items()
            },
            "status": st.column_config.CheckboxColumn("Read"),
            "datasets": "Dataset",
        },
    )
    by_kind: dict[str, dict[str, float]] = {}
    for line in table:
        kind = next(
            (r["breach"] or {}).get("kind") for r in rows if r["day"] == line["day"]
        )
        if kind is None:
            continue
        for column in labels:
            by_kind.setdefault(column, {})
            by_kind[column][kind] = by_kind[column].get(kind, 0.0) + (line[column] or 0.0)
    if by_kind:
        st.caption(
            "As replayed — "
            + "; ".join(
                f"{labels[column]}: "
                + ", ".join(
                    f"{sim_special.BREACH_LABELS[k].lower()} {_tuning_usd(profit)} "
                    f"({_tuning_usd(profit / counts[k]) if counts[k] else '—'} a session)"
                    for k, profit in sorted(
                        found.items(), key=lambda kv: sim_special.BREACH_KINDS.index(kv[0])
                    )
                )
                for column, found in by_kind.items()
            )
            + "."
        )


def _render_tuning_notes(job: dict) -> None:
    for dataset in sim_tuning.chronological(job["spec"]["datasets"]):
        name = dataset["name"]
        cells = [*(job["cells"].get(name) or ()), job["baseline"].get(name)]
        errors = [c for c in cells if c and c.get("error")]
        if errors:
            st.warning(
                f"{len(errors)} replay(s) on `{name}` ended with an error — "
                f"the first: {errors[0]['error']}"
            )
        base = job["baseline"].get(name)
        missing = (base or {}).get("no_forecast_days") or []
        if missing:
            st.warning(
                f"On `{name}` the day-range model could not forecast "
                f"{len(missing)} of {base['days']} sessions ({', '.join(missing)}), so no "
                "configuration traded them. The usual cause is too little daily history "
                "before the dataset's first day."
            )
        sat_out = (base or {}).get("sat_out_days") or []
        if sat_out:
            st.caption(
                f":material/event_busy: On `{name}` every configuration sat out "
                f"{len(sat_out)} of {base['days']} sessions ({', '.join(sat_out)}) under the "
                "job's days-off rule — the day after earnings, a CPI or jobs release, or a "
                "shock."
            )
    reused = 0 if sim_tuning.is_derived(job) else sim_tuning.reused_count(job)
    if reused:
        st.caption(
            f":material/history: {reused} of this job's {job['progress']['total']} replays "
            "came out of the run store — a stored simulation of the same configuration "
            "over the same sessions, tape and starting cash — rather than being swept "
            "again. Which cells is in the table below."
        )
    refused = sum(1 for c in sim_tuning.summed_cells(job) if "invalid" in c)
    if refused:
        st.caption(
            f":material/block: {refused} combination{'s' if refused != 1 else ''} the "
            "configuration refuses — a sell distance at or above the buy distance, say — "
            "are marked × and were not replayed."
        )


def _render_derived_header(job: dict) -> None:
    """What a derived grid is, and the offer to finish it.

    Nobody submitted this one: it is the stored runs that happen to agree on
    everything except its axes, read as the grid they describe. So it comes
    with the caveats a submitted job does not have — one dataset, no minimum
    share of days traded anyone chose — and the one action worth
    offering is to turn it into a real job, which replays the holes and reuses
    every cell already on screen. Once it is a job, more datasets can be added.
    """
    spec = job["spec"]
    axes = spec["axes"]
    [name] = sim_tuning.dataset_names(spec)
    cells = sim_tuning.grid(axes)
    filled = len(job["cells"].get(name) or ())
    missing = len(cells) - filled
    st.info(
        f"**Assembled from {filled} stored run{'s' if filled != 1 else ''}**, not swept as a "
        "job. They agree on every setting except "
        + " and ".join(f"**{_tuning_param_label(a['name'])}**" for a in axes)
        + f", so they read as a grid of {' × '.join(str(len(a['values'])) for a in axes)} "
        f"over `{name}` — "
        + (
            f"{missing} of its {len(cells)} combinations nobody has run, left blank below."
            if missing else "and every combination has been run."
        ),
        icon=":material/auto_awesome_mosaic:",
    )
    st.caption(
        "Incomplete by construction: there is only the one dataset, and the best options "
        "are read with no minimum share of days traded — nobody chose any of that. Read "
        "it as what has been tried, not as a tuned answer."
    )
    if not missing:
        return
    workers = min(4, max(1, (os.cpu_count() or 2) - 1))
    spec = {**spec, "workers": workers}
    problem = sim_tuning.validate(spec)
    if problem:
        st.caption(f":material/block: This grid cannot be submitted as a job: {problem}")
        return
    # What the job would reuse is this grid's own cells -- it was assembled by
    # the same match `prior_cells` makes -- so the estimate reads them off the
    # job rather than scoring the whole store again.
    filled_cells = {
        name: {
            sim_tuning.overrides_key(c["overrides"]): c
            for c in [*job["cells"][name], job["baseline"][name]] if c
        },
    }
    minutes = sim_tuning.estimated_seconds(spec, filled_cells) / 60.0
    duration = "under a minute" if minutes < 1 else f"roughly {minutes:.0f} min"
    with st.container(horizontal=True, vertical_alignment="center"):
        if st.button(
            f"Sweep the {missing} missing combination{'s' if missing != 1 else ''}",
            icon=":material/play_arrow:", type="primary", key=f"tune_fill_{job['job_id']}",
            help="Queues a real tuning job over this grid. The cells above are reused as "
            "they are, so only the blanks are replayed.",
        ):
            record = sim_tuning.submit(spec, runs=_runs())
            st.session_state["tune_selected_job"] = record["job_id"]
            st.toast("Tuning job started", icon=":material/tune:")
            st.rerun()
        st.caption(
            f"{duration} with {workers} workers. Once it is a job, more datasets can be "
            "added to it; for a wider range, copy these settings into **New tuning job**."
        )


def _render_tuning_dataset_controls(job: dict) -> None:
    """Add a dataset to a finished job, finish a stopped one, or drop a dataset.

    The weekly chore this tab is for: a new week of tape arrives, it is swept
    with the job's own settings, and the sum and the best options are re-read
    with it.
    """
    spec = job["spec"]
    job_id = job["job_id"]
    ticker = spec["base"]["ticker"]
    names = sim_tuning.dataset_names(spec, by_date=True)
    addable = sorted(
        (
            d for d in sim_data.list_datasets()
            if ticker in {str(s).upper() for s in (d.symbols or [])} and d.name not in names
        ),
        key=lambda d: str(d.end), reverse=True,
    )
    missing = sim_tuning.missing_replays(job)
    col_add, col_actions = st.columns([3, 2], vertical_alignment="bottom")
    chosen = None
    if addable:
        by_name = {d.name: d for d in addable}
        chosen = by_name[col_add.selectbox(
            "Add a dataset", list(by_name),
            format_func=lambda n: _tuning_describe_dataset(by_name[n]),
            key=f"tune_add_{job_id}",
            help="Swept with this job's configuration, grid and cash, then summed with "
            "the others.",
        )]
    else:
        col_add.caption(f"Every stored dataset that carries {ticker} is already in this job.")
    with col_actions.container(horizontal=True, vertical_alignment="bottom"):
        if chosen is not None and st.button(
            "Add and sweep", icon=":material/add:", type="primary",
            key=f"tune_add_go_{job_id}",
        ):
            try:
                sim_tuning.add_dataset(job_id, _tuning_dataset_spec(chosen), runs=_runs())
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.toast(f"Sweeping {chosen.name}", icon=":material/tune:")
                st.rerun()
        if missing and st.button(
            f"Sweep {missing} missing", icon=":material/play_arrow:",
            key=f"tune_resume_{job_id}",
            help="Replays only what this job has no answer for yet — the rest of a stopped "
            "job, say. Stored runs are reused where they match.",
        ):
            sim_tuning.resume(job_id, runs=_runs())
            st.toast("Tuning job resumed", icon=":material/tune:")
            st.rerun()
        if len(names) > 1:
            with st.popover("Remove a dataset", icon=":material/remove:"):
                dropped = st.selectbox("Dataset", names, key=f"tune_remove_{job_id}")
                st.caption(
                    "Its cells are dropped and the sum and the best options are re-read "
                    "from the rest; nothing is replayed. Adding it back sweeps it again, except "
                    "where the run store answers a cell."
                )
                if st.button(
                    "Remove", icon=":material/delete:", key=f"tune_remove_go_{job_id}",
                ):
                    sim_tuning.remove_dataset(job_id, dropped)
                    st.toast(f"Removed {dropped}", icon=":material/remove:")
                    st.rerun()
    if chosen is not None:
        added = _tuning_dataset_spec(chosen)
        _render_tuning_overlaps(sim_tuning.chronological([*spec["datasets"], added]))
        prior = sim_tuning.prior_cells(spec, _runs(), [added])
        minutes = sim_tuning.estimated_seconds(spec, prior, [added]) / 60.0
        found = len(prior[added["name"]])
        st.caption(
            f"Adding `{chosen.name}` is {len(sim_tuning.combos(spec)) + 1} replays"
            + (f", {found} of them already in the run store" if found else "")
            + " · " + ("under a minute" if minutes < 1 else f"roughly {minutes:.0f} min")
            + f" with {spec.get('workers') or 1} worker"
            + ("s" if int(spec.get("workers") or 1) != 1 else "") + "."
        )


def _tuning_on_job(key: str) -> None:
    if st.session_state[key] is not None:
        st.session_state["tune_selected_job"] = st.session_state[key]


def _tuning_job_picker(
    jobs: list[dict], labels: "dict[str, str]", plain: "dict[str, str]", wanted: "str | None",
) -> str:
    """The job whose results are shown, picked from a list that opens under its
    name (`labels`, with `plain` the same without markdown, to filter by). A
    list of its own rather than a selectbox, whose options are plain text: here
    each model's name is in its colour, and a long name wraps."""
    ids = [j["job_id"] for j in sorted(jobs, key=_tuning_job_order)]
    shown = wanted if wanted in ids else ids[0]
    # The browser sends a pick back as the job's name, and a name changes as
    # its job is swept: one picked from names since redrawn would be nobody's.
    # The callback reads it against the names it was picked from, and a fresh
    # list -- a key of the names and the job shown -- opens on it, closed.
    key = "tune_job_" + hashlib.sha1(
        json.dumps([shown, labels], sort_keys=True).encode()
    ).hexdigest()[:10]
    st.caption(
        "Tuning job",
        help="The win rate and the profit a session are the best-profit combination's; "
        "the Sharpe ratio is the best any combination has. Both are read over every "
        "dataset swept, without the special days switched off below — the numbers the "
        "job's own table opens on. A job alone in its pair is named by the parameters it "
        "tunes; where an instrument and model have several jobs, each is named by what it "
        "does differently from the first, put into words by a language model.",
    )
    with st.popover(labels[shown], width="stretch", key=key):
        typed = st.text_input(
            "Filter the jobs", key=f"{key}_filter", label_visibility="collapsed",
            placeholder="Filter: an instrument, a model, a word", icon=":material/search:",
        )
        words = typed.casefold().split()
        listed = [i for i in ids if all(w in plain[i].casefold() for w in words)]
        if listed:
            chosen = f"{key}_{hashlib.sha1(' '.join(words).encode()).hexdigest()[:6]}"
            st.radio(
                "Tuning job", listed, index=listed.index(shown) if shown in listed else None,
                format_func=labels.get, key=chosen, label_visibility="collapsed",
                on_change=_tuning_on_job, args=(chosen,),
            )
        else:
            st.caption("No job matches.")
    return shown


def _render_tuning_results(jobs: list[dict]) -> None:
    st.markdown("##### :material/grid_on: Tuning results")
    wanted = st.session_state.get("tune_selected_job")
    if wanted and all(j["job_id"] != wanted for j in jobs):
        # Merged, as it finished, into the job whose ranges it continues.
        wanted = sim_tuning.merged_into(wanted, jobs) or wanted
    detail = _derived_discriminators(jobs)
    described = job_descriptions.descriptions(jobs)
    labels, plain = (
        {
            j["job_id"]: _tuning_job_label(
                j, markdown, detail.get(j["job_id"], ""), described,
            )
            for j in jobs
        }
        for markdown in (True, False)
    )
    job_id = _tuning_job_picker(jobs, labels, plain, wanted)
    # The job shown, whoever picked it: here, or a new run or the ML summary's
    # links, which name it in `wanted`.
    st.session_state["tune_selected_job"] = job_id
    job = next(j for j in jobs if j["job_id"] == job_id)
    spec = job["spec"]
    axes = spec["axes"]
    names = sim_tuning.dataset_names(spec, by_date=True)

    if job["status"] == sim_tuning.RUNNING:
        st.info("Still running — the heatmap fills in as each combination finishes"
                + (" on every dataset." if len(names) > 1 else "."),
                icon=":material/hourglass_top:")
    elif job["status"] == sim_tuning.FAILED:
        st.error(
            f"This job did not finish ({job.get('error')}). What was swept before it "
            "stopped is shown below; **Sweep missing** replays the rest."
        )
    elif sim_tuning.is_derived(job):
        _render_derived_header(job)
    if job.get("merged"):
        st.caption(_tuning_merged_note(job))

    # Only a job saved before the minimum went (2026-11-14) can carry one.
    share = float(spec.get("min_traded_share") or 0)
    st.caption(
        "Best options read off "
        + (f"the sum of {len(names)} datasets" if len(names) > 1 else "the grid")
        + (f", among combinations trading on at least {share:.0%} of days" if share else "")
        + f" · starting cash \\${float(spec['starting_cash']):,.0f} per dataset."
    )
    if job["status"] not in (sim_tuning.RUNNING, sim_tuning.DERIVED):
        _render_tuning_dataset_controls(job)
    # From here on the job is read without the special sessions switched off
    # there: the options, the heatmaps and the configuration.
    job = _render_tuning_special_days(job)
    # And without the sessions the breach-day switches leave out of the reading.
    job = _render_tuning_breach_days(job)

    # Nothing is chosen for the user (since 2026-10-27, the user's: no pick,
    # no comparison with the configuration the job swept from): the table
    # lists the current configuration and the best options side by side, and
    # a row or a heatmap square clicked is what the configuration block and
    # the session-by-session chart show.
    chosen = _tuning_chosen(job)
    money = st.column_config.NumberColumn
    rows, configs = _tuning_option_rows(job, chosen)
    if rows:
        # Keyed on the selection, so a new one -- clicked here or on a heatmap
        # -- draws a fresh table rather than one still ticking the row before.
        table_key = (
            f"tune_options_{job_id}_"
            + hashlib.sha1(sim_tuning.overrides_key(chosen).encode()).hexdigest()[:8]
        )
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, placeholder="—", key=table_key,
            on_select=lambda: _tuning_on_option(job_id, table_key, configs),
            selection_mode="single-row",
            column_config={
                "option": st.column_config.TextColumn(
                    "Option",
                    help="What this combination is: the current configuration — what a "
                    "new run of the pair starts from now — or the best total profit, "
                    "Sharpe ratio or win rate, or the one selected. Click a row to "
                    "select it.",
                ),
                "profit": money("Profit / session ($)", format="%+.2f"),
                "return_pct": money("Return / session", format="%+.3f%%"),
                "sharpe": money("Sharpe", format="%+.2f", help=_TUNING_SHARPE_HELP),
                "win_rate": money("Win rate", format="%.0f%%", help=_TUNING_WIN_RATE_HELP),
                "wins": st.column_config.TextColumn(
                    "Wins", help="Winning round trips of all its round trips."
                ),
                "days": "Days",
                "worst_day": money("Worst day ($)", format="%+.2f"),
                "datasets_up": st.column_config.TextColumn(
                    "In profit on", help="How many of the datasets it made money on."
                ),
                **{
                    f"ds_{index}": money(f"{name} ($ / session)", format="%+.2f")
                    for index, name in enumerate(names)
                },
            },
        )
    if chosen is not None:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f":material/ads_click: Selected: {_tuning_values_text(chosen)}.")
            st.button(
                "Clear selection", icon=":material/close:", key=f"tune_unchoose_{job_id}",
                on_click=st.session_state.pop, args=(_tuning_chosen_key(job_id), None),
            )
        _render_tuning_config_compare(job, chosen)
        _render_tuning_set_base(job, chosen)
    else:
        st.caption(
            ":material/ads_click: Click a row above or a square on a heatmap below to "
            "select a configuration: its settings against the current ones, the button "
            "that makes it current, its sessions one by one and how their profits spread."
        )

    marks = _tuning_result_marks(job, chosen)
    prefix = "From stored runs · " if sim_tuning.is_derived(job) else ""
    # The two parameters the heatmap is drawn over, any two of the grid's;
    # `shown` is the axes in that order, the heatmap's two first.
    shown = _tuning_axes_picker(axes, key=f"tune_axes_{job_id}")
    place = _tuning_current_place(job["spec"], axes)
    view = _tuning_view_picker(
        shown, marks, key=f"tune_view_{job_id}", current=(place or {}).get("overrides")
    )
    # An Average square is several configurations at once, so it cannot be one.
    clickable = sim_tuning.SLICE_MEAN not in view
    # Only the sum (since 2026-10-28, the user's: a heatmap per dataset was too
    # much to read); each dataset's own share is in the tables' per-dataset
    # columns. A job of one dataset draws that dataset, which is its sum.
    if len(names) > 1:
        heat = (
            f"tune_heat_sum_{job_id}",
            _tuning_view_heatmap(
                sim_tuning.summed_cells(job), shown, marks,
                f"Sum of all {len(names)} datasets", view, clickable=clickable,
                members=sim_tuning.grid_members(spec),
            ),
        )
    else:
        heat = (
            f"tune_heat_{job_id}_0",
            _tuning_view_heatmap(
                job["cells"].get(names[0]) or [], shown, marks, f"{prefix}{names[0]}", view,
                clickable=clickable, members=sim_tuning.grid_members(spec),
            ),
        )
    _render_tuning_charts([heat], job_id=job_id if clickable else None)
    if len(names) > 1:
        st.caption(
            "A combination is summed once every dataset has replayed it; what it made on "
            "each one is in the tables' per-dataset columns. The best options are read off "
            "this sum, so every dataset is in sample: one worth keeping is in profit on "
            "most of them, not carried by one."
        )
    params = [_tuning_param_label(a["name"]) for a in shown[2:]]
    further = ", ".join(params[:-1]) + " and " + params[-1] if len(params) > 1 else "".join(params)
    on_heatmap = " by ".join(_tuning_param_label(a["name"]) for a in shown[:2])
    if len(axes) == 3:
        st.caption(
            f"The heatmap is {on_heatmap}; the switch above picks what to "
            f"show of {further}. Every outline sits where its combination is on those "
            f"two, whatever its own value of {further}; on one value, an outline at another "
            "names it in the legend, and the square's number is this value's, not its "
            "own — the table above has its own. A collapsed square fills in "
            f"once every {further} has been replayed there, and refused combinations are "
            "left out of its average."
        )
    elif len(axes) > 3:
        st.caption(
            f"The heatmap is {on_heatmap}; the switches above pick what to "
            f"show of {further}. Every outline sits where its combination is on those "
            "two, whatever its own values there; held at one value, an outline at another "
            "names it in the legend, and the square's number is the view's, not its own — "
            "the table above has its own. With one switch on a best and another on "
            "Average, the average comes first: each square is at the value whose average "
            "over the Average parameters is best. A collapsed square fills in once "
            "every combination it needs has been replayed there, and refused combinations "
            "are left out of its average."
        )
    st.caption(
        ":material/crop_free: Outlined: the "
        "**current configuration** — what a new run of the pair starts from now — and the "
        "best **total profit**, **Sharpe ratio** and **win rate** "
        + (f"summed over all {len(names)} datasets" if len(names) > 1 else "of the grid")
        + (f", each among combinations trading on at least {share:.0%} of days" if share else "")
        + "; a win rate tie goes to the bigger profit."
        + _tuning_current_note(place)
    )
    st.caption(
        f":material/ads_click: Click a {'bar' if len(axes) == 1 else 'square'} to select "
        "that configuration for the table above and the session-by-session chart below; "
        "it is marked in magenta"
        + (
            " — on Best Sharpe, Best profit or Best win rate, at the "
            f"{further if len(axes) == 3 else 'values'} it won at. "
            "An Average square is several configurations, so it cannot be clicked."
            if len(axes) > 2 else "."
        )
    )
    _render_tuning_notes(job)

    rows = _tuning_cell_rows(job)
    if rows:
        per_dataset = {
            f"ds_{index}": money(f"{name} ($)", format="%+.2f")
            for index, name in enumerate(names)
        }
        with st.expander(f"Every combination ({len(rows)})", icon=":material/table_rows:"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
                "profit": money("Total profit ($)", format="%+.2f"),
                "return_pct": money("Total return", format="%+.2f%%"),
                "sharpe": money("Sharpe", format="%+.2f", help=_TUNING_SHARPE_HELP),
                "trades": "Trades",
                "win_rate": money("Win rate", format="%.0f%%", help=_TUNING_WIN_RATE_HELP),
                "days_up": "Days up",
                "days_traded": "Days traded",
                "worst_day": money("Worst day ($)", format="%+.2f"),
                **per_dataset,
                "source": st.column_config.TextColumn(
                    "Where from",
                    help="`swept` — replayed by this job. Otherwise how many of the "
                    "datasets' replays were taken from a stored simulation run of the same "
                    "configuration over the same sessions.",
                ),
            })

    if chosen is not None and _tuning_shown_days(job, chosen):
        context = _tuning_session_context(job, chosen)
        forecasts = _tuning_forecasts(job, chosen)
        st.plotly_chart(
            _tuning_daily_chart(job, context, chosen, forecasts), key=f"tune_daily_{job_id}"
        )
        for note in forecasts["notes"]:
            st.caption(f":material/info: {note}")
        _render_tuning_session_context(job, context, chosen)
        histogram = _tuning_profit_histogram(job, chosen)
        if histogram is not None:
            st.plotly_chart(histogram, key=f"tune_spread_{job_id}")
            st.caption(_tuning_spread_caption(job, chosen))

    with st.container(horizontal=True):
        # The job as submitted (`spec`), not as the special-days switches read it.
        refusal = _tuning_fill_refusal(spec)
        st.button(
            "Fill new job form", icon=":material/edit_note:", key=f"tune_form_from_{job_id}",
            on_click=_tuning_fill_form, args=(job_id, labels[job_id], _tuning_fill_spec(spec)),
            disabled=bool(refusal),
            help=refusal or "Fill the **New tuning job** form at the top of the tab with "
            "this job's settings — its configuration, the parameters it swept and their "
            "ranges, its datasets and run settings — to change what you want to compare. "
            "A merged job fills its newest ranges. "
            "The days off are the job's own, not the special days switched off here. "
            "Nothing runs until **Run tuning**.",
        )
        # A derived grid has no record to delete -- it is the runs themselves, and
        # they are Results' to remove.
        if job["status"] not in (sim_tuning.RUNNING, sim_tuning.DERIVED) and st.button(
            "Delete this tuning job", icon=":material/delete:", key=f"tune_delete_{job_id}"
        ):
            sim_tuning.delete_job(job_id)
            st.session_state.pop("tune_selected_job", None)
            st.rerun()


# ---------------------------------------------------------------------------
# ML summary — the models' base configurations, read off the tuning jobs
# ---------------------------------------------------------------------------

_ML_WINDOWS = {
    ml_summary.WEEK: "Last week",
    ml_summary.MONTH: "Last month",
    ml_summary.ALL: "All tuning data",
}
# One colour per model on the bar chart, by its place in the registry, so a
# model keeps its colour whatever the window or the ranking. A model added to
# the registry needs one added here, or it shares the first model's.
_ML_MODEL_COLORS = [
    "#60a5fa", "#26c6a2", "#fb923c", "#a78bfa", "#f472b6", "#facc15", "#818cf8", "#b45309",
]


def _ml_model_color(model_key: str) -> str:
    keys = list(apple_models.MODELS)
    index = keys.index(model_key) if model_key in keys else len(keys)
    return _ML_MODEL_COLORS[index % len(_ML_MODEL_COLORS)]


def _luminance(color: str) -> float:
    """A #rrggbb colour's relative luminance (WCAG), 0 black to 1 white."""
    channels = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    red, green, blue = (
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    )
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _readable(color: str, dark: bool) -> str:
    """`color`, for text: lightened on a dark page or darkened on a light one
    just until it reads (4.5:1, what WCAG asks of text). A colour picked for a
    bar can be too dark or too pale for words."""
    page = _luminance("#262730" if dark else "#f0f2f6")  # Streamlit's shaded backgrounds
    toward = 255 if dark else 0
    for step in range(21):
        mixed = "#" + "".join(
            f"{round(c + (toward - c) * step / 20):02x}"
            for c in (int(color[i:i + 2], 16) for i in (1, 3, 5))
        )
        light, deep = sorted((_luminance(mixed), page), reverse=True)
        if (light + 0.05) / (deep + 0.05) >= 4.5:
            return mixed
    return mixed


def _ml_model_text_color(model_key: str) -> str:
    """The model's colour on the ML summary's chart, for its name in text."""
    return _readable(_ml_model_color(model_key), st.context.theme.type != "light")


def _ml_model(model_key: str) -> str:
    """A model's name without the trailing "model", for tight columns."""
    return _apple_model_label(model_key).replace(" model", "")


def _ml_pair(model_key: str, ticker: str) -> str:
    """`AMD · HighLow`: an instrument and the model it trades on."""
    return f"{ticker} · {_ml_model(model_key)}"


def _ml_day(day: str) -> str:
    return date.fromisoformat(day).strftime("%a %d %b")


def _ml_sharpe_column(whose: str):
    """A table's Sharpe ratio column; `whose` opens its help ("The pair's ")."""
    return st.column_config.NumberColumn(
        "Sharpe", format="%+.2f",
        help=f"{whose}annualized Sharpe ratio over the window: profit a session ÷ its std × "
        f"√{sim_tuning.TRADING_DAYS}, every session counted, the risk-free rate taken as zero. "
        "On a few weeks of sessions it is a rough read.",
    )


def _ml_usd(value: float) -> str:
    """A signed whole-dollar amount outside markdown (a metric, a chart label)."""
    return f"{'+' if value >= 0 else '-'}${abs(value):,.0f}"


_ML_TUNING = {
    ml_summary.TUNED: "Only tuned models",
    ml_summary.ANY_TUNING: "All models",
    ml_summary.UNTUNED: "Untuned models",
}


def _ml_filters(
    series: "list[ml_summary.BaseSeries]", untuned: "list[dict]"
) -> "tuple[list[str], str, str]":
    """The instruments picked (none: every one) and what the model and the
    tuning filters are on (`ml_summary.pick_series`), off three switches under
    the window's (2026-12-12, the user's). The first two offer what the tab
    has something on: a pair a tuning job has replayed, or an untuned one."""
    tickers = sorted({s.ticker for s in series} | {p["ticker"] for p in untuned})
    listed = {s.model_key for s in series} | {p["model_key"] for p in untuned}
    models = [
        ml_summary.ALL_MODELS, ml_summary.BEST_MODEL,
        *(key for key in apple_models.MODELS if key in listed),
    ]
    labels = {ml_summary.ALL_MODELS: "All models", ml_summary.BEST_MODEL: "Best per instrument"}
    # A pick whose last job has since been deleted is no longer offered.
    key = "ml_summary_instruments"
    if not set(st.session_state.get(key) or ()) <= set(tickers):
        st.session_state[key] = [t for t in st.session_state[key] if t in tickers]
    picked = st.multiselect("Instruments", tickers, key=key, placeholder="All instruments")
    key = "ml_summary_model"
    if st.session_state.get(key, ml_summary.ALL_MODELS) not in models:
        del st.session_state[key]
    model = st.segmented_control(
        "Model", models, default=ml_summary.ALL_MODELS, required=True, key=key,
        format_func=lambda m: labels.get(m) or _ml_model(m),
        help="**Best per instrument** shows each instrument on the one model whose base "
        "configuration made the most a session there over the window, so another window can "
        "show another model. It is picked on the same sessions it is shown over, which "
        "flatters it.",
    ) or ml_summary.ALL_MODELS
    tuned = st.segmented_control(
        "Tuning", list(_ML_TUNING), format_func=_ML_TUNING.get,
        default=ml_summary.TUNED, required=True, key="ml_summary_tuning",
        help="A tuned model has a base configuration set from the Tuning tab on that "
        "instrument. An untuned one has none and is listed under *Not tuned yet*; it has "
        "numbers too only if a tuning job has replayed it.",
    ) or ml_summary.TUNED
    return picked, model, tuned


def render_ml_summary_tab() -> None:
    st.caption(
        "How each model has done lately in its base configuration, instrument by "
        "instrument, and how it did on event days — CPI and jobs reports, the day after "
        "earnings, geopolitical and market shocks — against a normal day. Each model "
        "and instrument is read off replays of exactly its base configuration, the one *Set "
        "as current configuration* stored: a tuning job's, or made from here where no job has "
        "one. The Tuning tab names a job by the *best* combination of its grid over every "
        "dataset, so the two differ where the base is another combination or the window is "
        "shorter. Special days the base sits out are flat sessions in the profits and "
        "returns, and show what they would have made in the event table. A pair with no base "
        "stored is read from the base of its job reaching the latest session."
    )
    jobs = sim_tuning.list_jobs()
    datasets = sim_data.list_datasets()
    bases = ml_summary.stored_bases()
    every = ml_summary.base_series(jobs, bases)
    untuned = ml_summary.untuned_pairs(every, jobs, datasets)
    _render_ml_replays(base_replays.pending(every, datasets, bases))
    # A base nothing has replayed yet has no numbers: it is named above.
    series = [s for s in every if s.daily]
    if not series:
        st.info(
            "No tuning job has replayed a base configuration yet — start one in the Tuning tab.",
            icon=":material/tune:",
        )
        _render_ml_untuned(untuned)
        return
    name = st.segmented_control(
        "Window", list(_ML_WINDOWS), format_func=_ML_WINDOWS.get,
        default=ml_summary.MONTH, key="ml_summary_window",
    ) or ml_summary.MONTH
    # The window is counted over every pair, so the filters never move it.
    span = ml_summary.window(series, name)
    tickers, model, tuned = _ml_filters(series, untuned)
    one_model = model not in (ml_summary.ALL_MODELS, ml_summary.BEST_MODEL)
    # Every model of the instruments picked, and of those the ones shown.
    pool = ml_summary.pick_series(series, span, tickers, tuning=tuned)
    shown = ml_summary.pick_series(pool, span, model=model)
    rows = [r for r in (ml_summary.pair_metrics(s, span) for s in shown) if r]
    # What the best of each instrument was not compared with is worth naming too.
    missing = [
        _ml_pair(s.model_key, s.ticker) for s in (shown if one_model else pool)
        if s.last_day < span[0]
    ]
    first = min(d for s in series for d in s.daily if d >= span[0])
    st.caption(
        f"Sessions {_ml_day(first)} → {_ml_day(span[1])} {span[1][:4]}, counted back from "
        "the latest session any tuning job has replayed. Every session counts, traded or "
        "not, and each pair is its own account at the job's starting cash."
        + (f" Not replayed in this window: {', '.join(missing)}." if missing else "")
        + (
            f" Showing {len(shown)} of the {len(series)} pairs replayed."
            if len(shown) < len(series) else ""
        )
    )
    untuned = [
        p for p in untuned
        if (not tickers or p["ticker"] in tickers) and (not one_model or p["model_key"] == model)
    ]
    if rows:
        _render_ml_models(rows, ml_summary.weekly(shown, span), name)
    elif tuned != ml_summary.UNTUNED:
        # Untuned pairs mostly have no replay: those are what is listed below.
        st.info(
            "No tuning job has replayed "
            + (f"{_ml_model(model)}'s base configuration" if one_model else "a base configuration")
            + (f" on {', '.join(tickers)}" if tickers else "") + " in this window."
            # The filter opens on the tuned ones, so what it hides is said here.
            + (
                f" The Tuning filter hides {len(untuned)} untuned "
                f"pair{'s' if len(untuned) != 1 else ''}."
                if tuned == ml_summary.TUNED and untuned else ""
            ),
            icon=":material/filter_alt_off:",
        )
    if tuned != ml_summary.TUNED:
        _render_ml_untuned(untuned, filtered=bool(tickers) or one_model)
    if rows:
        st.divider()
        _render_ml_events(shown, span, dated_by=series)


def _render_ml_replays(pending: "list[dict]") -> None:
    """The base configurations with sessions nothing has replayed
    (`base_replays.pending`), and the button that replays them -- or how far a
    run of them is. Nothing while every one is replayed."""
    if base_replays.active():
        st.fragment(run_every=2.0)(_await_base_replays)()
        return
    if not pending:
        return
    total = sum(len(p["datasets"]) for p in pending)
    with st.container(border=True, horizontal=True, vertical_alignment="center"):
        one = len(pending) == 1
        st.markdown(
            f":material/history: **{len(pending)} base configuration{'' if one else 's'}** "
            f"{'has' if one else 'have'} sessions not replayed yet, so "
            f"{'it is' if one else 'they are'} missing or incomplete below."
        )
        if st.button(
            "Replay " + ("it" if one else "them"), icon=":material/play_arrow:", type="primary",
            key="ml_base_replays",
            help=", ".join(
                _ml_pair(p["config"].model_key, p["config"].ticker) for p in pending
            ) + f". {total} replay{'' if total == 1 else 's'}, about "
            f"{_tuning_duration(base_replays.estimate_seconds(total))}, in the background.",
        ):
            base_replays.start(total)
            st.rerun()
    last = base_replays.status()
    if last and last.get("error"):
        st.caption(
            f":material/error: The last run did not finish: {_markdown_text(last['error'][:300])}"
        )


def _await_base_replays() -> None:
    """A run's progress, and the tab drawn again once it is over."""
    run = base_replays.status() or {}
    if run.get("status") != sim_tuning.RUNNING:
        st.rerun()
    done, total = int(run.get("done") or 0), max(int(run.get("total") or 0), 1)
    st.progress(
        min(done / total, 1.0),
        text=f"Replaying the base configurations: {done} of {total} replays. The numbers "
        "below fill in when it is done.",
    )


_ML_UNTUNED_STATUS = {
    ml_summary.NO_JOB: "No tuning job",
    ml_summary.JOB_RUNNING: "Job running, base not replayed yet",
    ml_summary.NOT_SCORED: "Jobs never scored its base",
    ml_summary.NO_BASE: "Tuned, no base set",
}


def _render_ml_untuned(pairs: "list[dict]", filtered: bool = False) -> None:
    """`filtered`: `pairs` are only those on the instruments or the model
    picked (`_ml_filters`)."""
    st.markdown("##### :material/pending_actions: Not tuned yet")
    if not pairs:
        st.caption(
            "Every pair the filters above leave has a base configuration set from tuning."
            if filtered else
            "Every model has a base configuration set from tuning on every instrument it "
            "was fitted on."
        )
        return
    st.caption(
        "Model × instrument pairs the app can trade with no base configuration set: a new "
        "run of one starts from the shipped defaults (a hybrid, from its two models' "
        "bases; MedianMove, from its HighLow model's). A pair no tuning job has replayed "
        "is missing above: "
        "start one in the Tuning tab, on a dataset that carries the instrument. A tuned "
        "one is above, read off its job's base: pick a configuration in the Tuning tab "
        "and *Set as base configuration*."
    )
    st.dataframe(pd.DataFrame([
        {
            "ticker": p["ticker"],
            "model": _apple_model_label(p["model_key"]),
            "status": _ML_UNTUNED_STATUS[p["status"]],
            "datasets": p["datasets"],
            "jobs": ", ".join(p["job_ids"]) or None,
        }
        for p in pairs
    ]), hide_index=True, placeholder="—", column_config={
        "ticker": "Instrument",
        "model": "Model",
        "status": st.column_config.TextColumn(
            "Why", width="medium",
            help="No tuning job; a job running that has not replayed the base yet; jobs "
            "that never scored the base (failed, stopped or every replay an error); or "
            "tuned, but no pick set as the base configuration.",
        ),
        "datasets": st.column_config.NumberColumn(
            "SimLab datasets",
            help="Datasets that carry the instrument. A tuning job needs one: with none, "
            "create one in the Datasets tab first.",
        ),
        "jobs": st.column_config.TextColumn("Tuning jobs", help="The pair's jobs, newest first."),
    })


def _render_ml_models(rows: "list[dict]", weekly: "list[dict]", window: str) -> None:
    models = ml_summary.model_metrics(rows)
    st.markdown("##### :material/leaderboard: Models in their base configuration")
    best_pair = max(rows, key=lambda r: r["per_session"])
    worst_pair = min(rows, key=lambda r: r["per_session"])
    up = sum(1 for r in rows if r["profit"] > 0)
    with st.container(horizontal=True):
        st.metric(
            "Best model", _apple_model_label(models[0]["model_key"]),
            f"{_ml_usd(models[0]['per_session'])} a session", border=True,
            help="Its mean profit a session over the instruments it trades.",
        )
        st.metric(
            "Best instrument", _ml_pair(best_pair["model_key"], best_pair["ticker"]),
            f"{_ml_usd(best_pair['per_session'])} a session", border=True,
        )
        st.metric(
            "Worst instrument", _ml_pair(worst_pair["model_key"], worst_pair["ticker"]),
            f"{_ml_usd(worst_pair['per_session'])} a session", border=True,
        )
        st.metric(
            "Pairs in profit", f"{up} of {len(rows)}", border=True,
            help="Model × instrument pairs whose base made money over the window.",
        )

    money = st.column_config.NumberColumn
    st.dataframe(pd.DataFrame([
        {
            "model": _apple_model_label(m["model_key"]),
            "per_session": m["per_session"],
            "session_std": m["session_std"],
            "sharpe": m["sharpe"],
            "in_profit": f"{m['in_profit']} of {m['instruments']}",
            "best": m["best"],
            "worst": m["worst"],
        }
        for m in models
    ]), hide_index=True, placeholder="—", column_config={
        "model": "Model",
        "per_session": money(
            "Profit a session ($)", format="%+.2f",
            help="The mean over its instruments of each one's profit a session: every "
            "instrument is its own account, so each counts alike.",
        ),
        "session_std": money(
            "Std a session ($)", format="%.2f",
            help="The mean over its instruments of each one's standard deviation of profit "
            "from session to session over the window.",
        ),
        "sharpe": _ml_sharpe_column("The mean over its instruments of each one's "),
        "in_profit": "Instruments in profit",
        "best": "Best instrument",
        "worst": "Worst instrument",
    })

    ordered = sorted(rows, key=lambda r: r["per_session"])
    fig = go.Figure()
    for m in models:
        group = [r for r in ordered if r["model_key"] == m["model_key"]]
        fig.add_trace(go.Bar(
            x=[r["per_session"] for r in group],
            y=[_ml_pair(r["model_key"], r["ticker"]) for r in group],
            orientation="h", name=_apple_model_label(m["model_key"]),
            marker_color=_ml_model_color(m["model_key"]),
            text=[_ml_usd(r["per_session"]) for r in group], textposition="outside",
            hovertemplate="%{y}: %{x:+,.2f} $ a session<extra></extra>",
        ))
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=[_ml_pair(r["model_key"], r["ticker"]) for r in ordered],
    )
    fig.update_layout(
        title="Profit a session, by instrument ($)", barmode="overlay",
        legend=dict(orientation="h", y=-0.15),
    )
    st.plotly_chart(_chart_layout(fig, height=max(280, 32 * len(rows) + 120)))

    _render_ml_pairs(rows, window)

    weeks = sorted({w["week"] for w in weekly})
    if len(weeks) > 1:
        pairs = [_ml_pair(r["model_key"], r["ticker"]) for r in ordered]
        cells = {(_ml_pair(w["model_key"], w["ticker"]), w["week"]): w for w in weekly}
        z = [[(cells.get((p, w)) or {}).get("per_session") for w in weeks] for p in pairs]
        # A window rarely starts on a Monday, so its first week can be a day or two.
        sessions = [[(cells.get((p, w)) or {}).get("sessions") or 0 for w in weeks] for p in pairs]
        fig = go.Figure(go.Heatmap(
            z=z, x=[f"w/c {_ml_day(w)}" for w in weeks], y=pairs, customdata=sessions,
            text=[[_ml_usd(v) if v is not None else "" for v in row] for row in z],
            texttemplate="%{text}", colorscale="RdYlGn", zmid=0, hoverongaps=False,
            colorbar=dict(title="$ a session"),
            hovertemplate="%{y}, %{x}: %{z:+,.2f} $ a session over %{customdata} "
            "sessions<extra></extra>",
        ))
        fig.update_layout(title="Week by week: profit a session ($)")
        st.plotly_chart(_chart_layout(fig, height=max(280, 32 * len(pairs) + 120)))


def _render_ml_pairs(rows: "list[dict]", window: str) -> None:
    """Every pair shown, the most profitable first: a click on its job opens
    the job in the Tuning tab, and its box is what Set Orchestra takes
    (`_render_ml_orchestra`)."""
    money = st.column_config.NumberColumn
    by_profit = sorted(rows, key=lambda r: r["per_session"], reverse=True)
    table_jobs = [r["job_ids"] for r in by_profit]
    keys = [f"{r['ticker']}:{r['model_key']}" for r in by_profit]
    current = default_orchestra_pairs()
    # The boxes open ticked on the pairs Orchestra opens on now. Keyed on the
    # pairs and that default, so other filters or a new default tick them
    # afresh rather than keeping ticks made against other rows; and on a count
    # each opened job raises, so the table comes back with no cell selected and
    # the same job can be clicked again.
    digest = hashlib.sha1(json.dumps([keys, current]).encode("utf-8")).hexdigest()[:8]
    table_key = f"ml_pairs_{st.session_state.get(_ML_PAIRS_OPENED, 0)}_{digest}"
    picked = st.dataframe(pd.DataFrame([
        {
            "ticker": r["ticker"],
            "model": _apple_model_label(r["model_key"]),
            "per_session": r["per_session"],
            "return_pct": r["return_pct"],
            "session_std": r["session_std"],
            "sharpe": r["sharpe"],
            "sessions": r["sessions"],
            "trades": r["trades_per_session"],
            "days": 100.0 * r["days_up"] / r["sessions"],
            "best_day": r["best_day"],
            "worst_day": r["worst_day"],
            "skips": ", ".join(ml_summary.event_label(c) for c in r["skip_events"]) or "—",
            "jobs": ", ".join(r["job_ids"]),
        }
        for r in by_profit
    ]), hide_index=True, placeholder="—", key=table_key,
        selection_mode=["multi-row", "single-cell"],
        selection_default={"selection": {"rows": [i for i, k in enumerate(keys) if k in current]}},
        on_select=lambda: _ml_open_job(table_key, table_jobs),
        column_config={
        "ticker": "Instrument",
        "model": "Model",
        "per_session": money("Profit a session ($)", format="%+.2f"),
        "return_pct": money("Return a session", format="%+.3f%%",
                            help="Profit a session as a share of the starting cash."),
        "session_std": money(
            "Std a session ($)", format="%.2f",
            help="The standard deviation of the profit from session to session over the "
            "window, every session counted, traded or not.",
        ),
        "sharpe": _ml_sharpe_column("The pair's "),
        "sessions": "Sessions",
        "trades": money(
            "Trades a session", format="%.1f",
            help="Buy fills a session, every rung of a ladder counted, as the Tuning tab's "
            "Trades counts them — every session counted, traded or not. A replay scored "
            "before its fills were counted session by session (before 2026-10-27) has its "
            "dataset's total shared over the sessions it traded: exact over its whole week, "
            "near it where the window starts mid-week.",
        ),
        "days": money(
            "Days up", format="%.0f%%",
            help="The share of the window's sessions that made money, every session "
            "counted: one it made no trade on, or sat out by rule, is not up.",
        ),
        "best_day": money("Best day ($)", format="%+.2f"),
        "worst_day": money("Worst day ($)", format="%+.2f"),
        "skips": st.column_config.TextColumn(
            "Base sits out",
            help="The days its base configuration makes no trade on by rule (`skip_events`): "
            "those count as flat sessions above. Where a tuning job replayed the base trading "
            "them anyway, the event table below shows what they made, marked *left out*.",
        ),
        "jobs": st.column_config.TextColumn(
            "Tuning jobs",
            help="The jobs whose replays were read, newest first — or, where no job has "
            "replayed the base itself, the one it was picked from. Click one to open its "
            "results in the Tuning tab (the newest, where there are several).",
        ),
    })
    st.caption(
        ":material/ads_click: Click a job under **Tuning jobs** to open its results in the "
        "Tuning tab. Tick the pairs Orchestra should open on and press **Set Orchestra**."
    )
    _render_ml_orchestra(keys, picked.selection.rows, window)


# How many jobs the pairs table has opened, which keys the table afresh.
_ML_PAIRS_OPENED = "ml_pairs_opened"


def _ml_open_job(table_key: str, jobs: "list[list[str]]") -> None:
    """Open the job of the pairs-table cell just clicked under Tuning jobs
    (its row's newest, `jobs` in the table's order) in the Tuning tab -- a
    callback for the reason `_open_run_in_results` is one. A click on any other
    column does nothing."""
    state = st.session_state.get(table_key) or {}
    for row, column in (state.get("selection") or {}).get("cells") or ():
        if column == "jobs" and 0 <= row < len(jobs) and jobs[row]:
            st.session_state["tune_selected_job"] = jobs[row][0]
            st.session_state[_ML_PAIRS_OPENED] = st.session_state.get(_ML_PAIRS_OPENED, 0) + 1
            st.session_state[TAB_STATE_KEY] = TAB_TUNING
            return


# What "Set Orchestra" just did, for the rerun its click causes to say so.
_ML_ORCHESTRA_DONE = "ml_orchestra_done"


def _ml_set_orchestra(pairs: "list[str]", window: str) -> None:
    """Make `pairs` Orchestra's default pairs (an on_click callback)."""
    orchestra_defaults.set_pairs(pairs, source={"from": "SimLab ML summary", "window": window})
    st.session_state[_ML_ORCHESTRA_DONE] = "set"


def _ml_restore_orchestra() -> None:
    """Back to the tuned pairs (an on_click callback)."""
    orchestra_defaults.clear()
    st.session_state[_ML_ORCHESTRA_DONE] = "restored"


def _render_ml_orchestra(keys: "list[str]", ticked: "list[int]", window: str) -> None:
    """Under the pairs table, the button that makes its ticked pairs
    Orchestra's default pairs (`orchestra_defaults`): what its pair picker
    opens on, live and here. `keys` are the table's rows as racer keys. The
    button replaces the default whole, so a pair of it the table does not show
    is named as about to go."""
    current = default_orchestra_pairs()
    chosen = [keys[i] for i in ticked if i < len(keys)]
    offered = set(orchestra_all_pairs())
    racers = [k for k in chosen if k in offered]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(
            "Set Orchestra", icon=":material/queue_music:", type="primary",
            disabled=not racers, key="ml_set_orchestra",
            on_click=_ml_set_orchestra, args=(racers, window),
            help="Makes the ticked pairs, and only those, what Orchestra's pair picker opens "
            "on — in the live app and in SimLab's Simulate setups, on their next rerun. A "
            "running Orchestra keeps its pairs until ▶ Start.",
        )
        if orchestra_defaults.pairs() is not None:
            st.button(
                "Restore the tuned pairs", icon=":material/undo:", key="ml_restore_orchestra",
                on_click=_ml_restore_orchestra,
                help="Orchestra opens on every pair SimLab's tuning has picked levels for, "
                "as it did before a default was set here.",
            )
    dropped = [k for k in current if k not in keys]
    if dropped and racers:
        st.caption(
            f":material/warning: Set Orchestra would also drop "
            f"{', '.join(racer_label(k) for k in dropped)}: not in the table above, and only "
            "the ticked pairs are kept."
        )
    left_out = [k for k in chosen if k not in offered]
    if left_out:
        st.caption(
            f":material/warning: {', '.join(racer_label(k) for k in left_out)} cannot race "
            "in Orchestra — Fast&Furious drives its own rules — so Set Orchestra leaves "
            f"{'it' if len(left_out) == 1 else 'them'} out."
        )
    done = st.session_state.pop(_ML_ORCHESTRA_DONE, None)
    stored = orchestra_defaults.load()
    names = ", ".join(racer_label(k) for k in current)
    if done == "set":
        st.success(f"Orchestra now opens on {names}.", icon=":material/check_circle:")
    elif done == "restored":
        st.success(f"Orchestra opens on the tuned pairs again: {names}.",
                   icon=":material/check_circle:")
    else:
        st.caption(
            f"Orchestra opens on {names} — "
            + (f"set here on {stored['set_at'][:10]}." if stored
               else "the tuned pairs; nothing has been set here.")
        )


def _render_ml_events(
    series: "list[ml_summary.BaseSeries]", span: "tuple[str, str]",
    dated_by: "list[ml_summary.BaseSeries]",
) -> None:
    """The event days of `series`, the pairs shown. `dated_by` is every pair:
    a shock counts for the whole market once any instrument's briefing flagged
    it, so what is a normal day must not change with the pairs shown."""
    st.markdown("##### :material/event: Event days against a normal day")
    days = [d for s in dated_by for d in s.daily]
    events = ml_summary.events_by_day(sorted({s.ticker for s in dated_by}), days)
    impact, normals = ml_summary.event_impact(series, events, span)
    if not impact:
        st.info(
            "No event day in this window — no CPI or jobs report, no report for any of the "
            "instruments, no shock the calendar or a briefing flagged.",
            icon=":material/event_available:",
        )
        return
    summaries = ml_summary.event_summaries(impact)
    lines = [_ml_event_line(g) for g in summaries]
    instruments = ml_summary.instrument_impact(impact)
    better = [i for i in instruments if i["delta"] > 0]
    worse = [i for i in reversed(instruments) if i["delta"] <= 0]

    def instrument_text(i: dict) -> str:
        return (
            f"**{i['ticker']}** {_tuning_usd(i['delta'])} a session against a normal day "
            f"({_tuning_usd(i['event_mean'])} on event days, {_tuning_usd(i['normal_mean'])} "
            f"normally; {i['better']} of {i['sessions']} better)"
        )

    if better:
        lines.append(":green[**Did better on event days:**] " + "; ".join(map(instrument_text, better)))
    if worse:
        lines.append(":red[**Did worse on event days:**] " + "; ".join(map(instrument_text, worse)))
    st.markdown("\n".join(f"- {line}" for line in lines))
    counted = [n["normal_days"] for n in normals if n["normal_days"]]
    st.caption(
        f"{len(summaries)} event day{'s' if len(summaries) != 1 else ''} in the window, each a "
        "single session per pair, set against the pair's own mean on the window's normal "
        f"days ({min(counted)}–{max(counted)} of them): what happened, not an estimate of what "
        "an event does. A normal day has no event and was traded under a forecast; a session "
        "the base sat out by its own rule is not counted either way. Events are dated after "
        "the fact — the calendar's every row, the day after a report, a shock a pre-market "
        "briefing flagged — so a shock that broke mid-session counts here although no trader "
        "could have sat it out."
        if counted else ""
    )

    columns = sorted({r["day"] for r in impact})
    pairs = sorted(
        {(r["model_key"], r["ticker"]) for r in impact}, key=lambda p: (p[1], p[0]), reverse=True
    )
    by_cell = {(r["model_key"], r["ticker"], r["day"]): r for r in impact}
    # A day's column names every event any pair had on it, an instrument's own
    # (a report) with the instrument.
    labels: "dict[str, dict[str, None]]" = {}
    for r in impact:
        labels.setdefault(r["day"], {}).update(
            dict.fromkeys(e.label + (f" ({e.scope})" if e.scope else "") for e in r["events"])
        )
    z, text = [], []
    for model_key, ticker in pairs:
        z_row, text_row = [], []
        for day in columns:
            row = by_cell.get((model_key, ticker, day))
            z_row.append(row["delta"] if row and row["delta"] is not None else None)
            text_row.append(
                "" if row is None else "sat out" if row["sat_out"]
                else "no forecast" if row["delta"] is None
                else _ml_usd(row["delta"]) + ("*" if row["left_out"] else "")
            )
        z.append(z_row)
        text.append(text_row)
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"{_ml_day(d)} · {' + '.join(labels[d])}" for d in columns],
        y=[_ml_pair(m, t) for m, t in pairs],
        text=text, texttemplate="%{text}", colorscale="RdYlGn", zmid=0, hoverongaps=False,
        colorbar=dict(title="$ vs normal"),
        hovertemplate="%{y}, %{x}: %{z:+,.2f} $ against a normal day<extra></extra>",
    ))
    fig.update_layout(title="What each event day made against a normal day ($)")
    st.plotly_chart(_chart_layout(fig, height=max(280, 32 * len(pairs) + 140)))
    if any(r["left_out"] for r in impact):
        st.caption(
            "\\* Left out by the pair's base configuration: shown from a tuning job's replay "
            "of it that traded the session, and counted as a flat session in the profits and "
            "returns above, as the base's rule makes it."
        )

    money = st.column_config.NumberColumn
    with st.expander(f"Every event session ({len(impact)})", icon=":material/table_rows:"):
        st.dataframe(pd.DataFrame([
            {
                "day": r["day"],
                "event": " + ".join(
                    e.label + (f" ({e.what})" if e.what else "") for e in r["events"]
                ),
                "ticker": r["ticker"],
                "model": _apple_model_label(r["model_key"]),
                "profit": r["profit"],
                "normal": r["normal_mean"],
                "delta": r["delta"],
                "sigma": r["sigma"],
                "note": "sat out by its base" if r["sat_out"]
                else "no forecast" if r["delta"] is None
                else "left out by its base; a replay traded it" if r["left_out"] else "",
            }
            for r in sorted(impact, key=lambda r: (r["day"], r["ticker"]), reverse=True)
        ]), hide_index=True, column_config={
            "day": "Day",
            "event": st.column_config.TextColumn("Event", width="large"),
            "ticker": "Instrument",
            "model": "Model",
            "profit": money("Profit ($)", format="%+.2f"),
            "normal": money("Normal day ($)", format="%+.2f",
                            help="The pair's mean profit on the window's normal days."),
            "delta": money("Against normal ($)", format="%+.2f"),
            "sigma": money(
                "In normal spreads", format="%+.1f",
                help="The difference in standard deviations of the pair's normal days: "
                "beyond ±1 is a session out of the ordinary for that pair.",
            ),
            "note": "Note",
        })


def _ml_event_line(group: dict) -> str:
    """One event day as an insight line: what it was, and who did better or
    worse on it than on a normal day."""
    scopes = sorted({e.scope for e in group["events"] if e.scope})
    what = " + ".join(e.label for e in group["events"])
    head = f"**{_ml_day(group['day'])} · {what}**" + (f" ({', '.join(scopes)})" if scopes else "")
    rows = group["rows"]
    skipped = group["skipped"]
    left = sum(1 for r in rows if r.get("left_out"))
    parts = []
    if left:
        parts.append(
            f"{left} left out by {'its' if left == 1 else 'their'} base, shown as replayed"
        )
    if skipped:
        sat = sum(1 for r in skipped if r["sat_out"])
        if sat:
            parts.append(f"{sat} sat it out by {'its' if sat == 1 else 'their'} base")
        if len(skipped) - sat:
            parts.append(f"{len(skipped) - sat} had no forecast")
    tail = " (" + ", ".join(parts) + ")" if parts else ""
    if not rows:
        return f"{head} — not traded{tail}."
    if len(rows) == 1:
        r = rows[0]
        return (
            f"{head} — {_ml_pair(r['model_key'], r['ticker'])} made {_tuning_usd(r['profit'])}, "
            f"\\${abs(r['delta']):,.0f} {'more' if r['delta'] >= 0 else 'less'} than on "
            f"a normal day ({_tuning_usd(r['normal_mean'])}){tail}."
        )
    best, worst = group["best"], group["worst"]
    return (
        f"{head} — {group['better']} of {len(rows)} pairs made more than on a normal day{tail}. "
        f"Best: {_ml_pair(best['model_key'], best['ticker'])} {_tuning_usd(best['delta'])} "
        f"against normal; worst: {_ml_pair(worst['model_key'], worst['ticker'])} "
        f"{_tuning_usd(worst['delta'])}."
    )


# ---------------------------------------------------------------------------
# Tab — custom analysis
# ---------------------------------------------------------------------------

# The analysis clicked, by id: a plain key rather than a widget's, so it
# outlives the tab being shut (an undrawn widget loses its state).
ANALYSIS_CHOSEN_KEY = "analysis_chosen"


def _choose_analysis(analysis_id: str) -> None:
    st.session_state[ANALYSIS_CHOSEN_KEY] = analysis_id


def render_analyses_tab() -> None:
    st.caption(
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

# The tab bar, as labels rather than as a literal list at the call site: the
# active tab is session state now (`TAB_STATE_KEY`), and the value stored there
# is a label, so anything that switches tabs has to name the exact string.
#
# Left to right they follow the order the work happens in. ML Models sits beside
# Agents rather than near Results: it describes what an agent *is* before a run,
# not what one did afterwards. Tuning follows it because it answers the same
# question one step on -- which settings that agent should run -- and Drift
# follows both, being about the models again, as they have held up rather than
# as they were saved. Then the datasets, the runs, and what the runs came to:
# Results one at a time and Summary across all of them, which is the last thing
# there is to look at. ML summary closes the models' group: what the tuning jobs'
# base replays say about each model lately, and on event days. Custom analysis
# follows it: one-off studies saved from the replays, read rather than run.
TAB_AGENTS = ":material/smart_toy: Agents"
TAB_MODELS = ":material/neurology: ML Models"
TAB_TUNING = ":material/tune: Tuning"
TAB_DRIFT = ":material/monitoring: Drift"
TAB_ML_SUMMARY = ":material/query_stats: ML summary"
TAB_ANALYSES = ":material/science: Custom analysis"
TAB_DATASETS = ":material/database: Datasets"
TAB_SIMULATE = ":material/play_circle: Simulate"
TAB_RESULTS = ":material/insights: Results"
TAB_SUMMARY = ":material/leaderboard: Summary"
SIMLAB_TABS = [
    TAB_AGENTS, TAB_MODELS, TAB_TUNING, TAB_DRIFT, TAB_ML_SUMMARY, TAB_ANALYSES,
    TAB_DATASETS, TAB_SIMULATE, TAB_RESULTS, TAB_SUMMARY,
]
TAB_STATE_KEY = "simlab_tab"

# How often the app re-downloads stored files that were fetched before their
# day was over and can now be had whole (`sim_data.repair_incomplete`). Once per
# process at start, then at most this often -- a day that finishes while the
# app is open is picked up on a later rerun (today's session after 16:30 ET,
# its after-hours tape after 20:30 ET).
_REPAIR_EVERY = timedelta(minutes=10)
_repair_lock = threading.Lock()
_last_repair: "dict[str, datetime]" = {}


def _repair_incomplete_store() -> None:
    """Re-download what the store holds only part of, before anything reads it.

    A day fetched mid-session (2026-09-09 stopped at 10:29) used to stay that
    way: a replay ran out of tape before the flatten. The scan is a stat per
    file; downloads happen only when something is both incomplete and now
    whole at the source. Never lets a failure reach the page.
    """
    now = datetime.now(timezone.utc)
    if now - _last_repair.get("at", datetime.min.replace(tzinfo=timezone.utc)) < _REPAIR_EVERY:
        return
    if not _repair_lock.acquire(blocking=False):
        return  # another session's rerun is already at it
    try:
        _last_repair["at"] = now
        pending = [f for f in sim_data.incomplete_files() if f.fixable]
        if pending:
            with st.status(
                f"Re-downloading {len(pending)} stored file(s) fetched before their day was over…",
                expanded=False,
            ) as status:
                repaired = sim_data.repair_incomplete(progress=st.write)
                status.update(
                    label=f"Re-downloaded {len(repaired)} of {len(pending)} incomplete stored file(s)",
                    state="complete" if len(repaired) == len(pending) else "error",
                )
        sim_data.reconcile_dataset_days()
    except Exception as exc:  # the store repair must never take the app down
        st.warning(f"Checking the stored data for incomplete days failed: {exc}")
    finally:
        _repair_lock.release()


# --- Hidden tabs are not drawn ---------------------------------------------
# `st.tabs(on_change="rerun")` only says which tab is open: a `with tab:` body
# still runs on every rerun unless it is gated on `tab.open`, so ungated every
# click paid for all ten tabs (Tuning and ML summary alone parse the whole
# tuning store, seconds each). Gated, a hidden tab costs nothing -- but
# Streamlit drops the state of every widget a run does not draw, and a form,
# filter or picker would reopen at its default each time. So each tab's keyed
# widgets are remembered as they were when it was last on screen and written
# back before it draws again, which is what an always-drawn tab kept by
# itself. Only what was on screen is remembered: a widget the tab itself had
# stopped drawing (a choice inside it hid the widget, or its key carries a
# model or base digest that changed) is seeded afresh as before. An unkeyed
# widget cannot be put back (its id is made from its arguments): give it a key,
# or seed it from a plain session key as the Results and Tuning pickers do.
#
# Which keys a tab drew, and which can be written back, come from Streamlit's
# internals (1.59). If they move, nothing is remembered and a tab reopens
# fresh: never an error.

_TAB_KEEP_KEY = "_simlab_tab_keep"     # {tab label: {widget key: value}}
_TAB_DRAWN_KEY = "_simlab_tabs_drawn"  # tab labels drawn on this full run

# Widget values Session State takes back. Buttons, file and chat inputs refuse
# a write (trigger / upload / chat value types); a data_editor's edits and a
# chart or dataframe selection read as mappings and are refused too.
_KEPT_VALUE_TYPES = frozenset({
    "bool_value", "int_value", "double_value", "string_value",
    "string_array_value", "double_array_value", "int_array_value",
})


def _widget_keys_drawn() -> "frozenset | None":
    """The keys of the keyed widgets drawn so far this run, None if unknown."""
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import (
            get_script_run_ctx,
        )

        return frozenset(
            get_script_run_ctx(suppress_warning=True).shared.widget_user_keys_this_run.snapshot()
        )
    except Exception:
        return None


def _kept_values(keys) -> dict:
    """The values of `keys` (widgets drawn this run) that can be written back."""
    try:
        from streamlit.runtime.state.session_state_proxy import get_session_state

        state = get_session_state()._state
        mapper, metadata = state._key_id_mapper, state._new_widget_state.widget_metadata
    except Exception:
        return {}
    out = {}
    for key in keys:
        try:
            meta = metadata.get(mapper.get_id_from_key(key))
            value = st.session_state[key]
        except Exception:
            continue
        if meta is None or meta.value_type not in _KEPT_VALUE_TYPES:
            continue
        if isinstance(value, Mapping):
            continue
        out[key] = list(value) if isinstance(value, list) else value
    return out


def _refresh_tab_keep() -> None:
    """Top of a full run: bring every remembered value up to date.

    A remembered key still in Session State holds its latest value, an edit
    made just before switching tabs included. One that is gone was dropped by
    Streamlit, because its tab was hidden on the last run -- what remembering
    is for -- or, if its tab was drawn, by the app itself (a reset): that one
    is forgotten, or the reset would be undone on the next switch.
    """
    drawn_last = set(st.session_state.get(_TAB_DRAWN_KEY) or ())
    st.session_state[_TAB_DRAWN_KEY] = []
    for label, values in (st.session_state.get(_TAB_KEEP_KEY) or {}).items():
        for key in list(values):
            if key in st.session_state:
                value = st.session_state[key]
                values[key] = list(value) if isinstance(value, list) else value
            elif label in drawn_last:
                del values[key]


def _forget_kept(keys) -> None:
    """Pop `keys` from Session State and from every tab's remembered values:
    how code resets a widget that may sit on a hidden tab."""
    keys = set(keys)
    for key in keys:
        st.session_state.pop(key, None)
    for values in (st.session_state.get(_TAB_KEEP_KEY) or {}).values():
        for key in keys & set(values):
            del values[key]


def _draw_tab(label: str, tab, render: Callable[[], None]) -> None:
    """Run `render` in `tab` only while the tab is open, its keyed widgets
    holding what they held when it was last on screen."""
    with tab:
        if tab.open is False:
            return
        st.session_state.setdefault(_TAB_DRAWN_KEY, []).append(label)
        keep = st.session_state.setdefault(_TAB_KEEP_KEY, {})
        restored = []
        for key, value in keep.get(label, {}).items():
            if key in st.session_state:
                continue  # set since (a jump from another tab): that wins
            try:
                st.session_state[key] = list(value) if isinstance(value, list) else value
                restored.append(key)
            except Exception:
                pass
        if restored:
            try:
                # Streamlit logs, once a process and with a stack trace, that a
                # widget with a default also got a Session State value: here
                # that is the point, not a mistake.
                from streamlit.elements.lib import policies

                policies._shown_default_value_warning = True
            except Exception:
                pass
        before = _widget_keys_drawn()
        try:
            render()
        except Exception:
            if not restored:
                raise
            # A value put back may no longer fit its widget (a slider whose
            # range moved since): reopen the tab fresh rather than fail.
            for key in restored:
                st.session_state.pop(key, None)
            keep.pop(label, None)
            st.rerun()
        except BaseException:
            # st.rerun / st.stop from the tab, or a click cut the run short:
            # add what was drawn so far, the rest is still in Session State.
            after = _widget_keys_drawn()
            if before is not None and after is not None:
                keep.setdefault(label, {}).update(_kept_values(after - before))
            raise
        after = _widget_keys_drawn()
        if before is None or after is None:
            keep.pop(label, None)  # what the tab drew is unknown: remember nothing
            return
        drawn = after - before
        keep[label] = _kept_values(drawn)
        for key in restored:
            if key not in drawn:  # no longer on the tab: as if never drawn
                st.session_state.pop(key, None)


def build_ui() -> None:
    st.set_page_config(page_title="AgentStonks SimLab", page_icon="🧪", layout="wide")
    st.title("SimLab — strategy testing")
    st.caption(
        "Replay the trading agents against stored historical sessions: same prompts, same "
        "tools, same execution path as live — hours of tape in minutes of simulation."
    )
    # The experiment queue is shown in the Simulate tab, but its scheduler
    # ticks here, above the tabs: `on_change="rerun"` below makes the tabs lazy,
    # and a tick that only ran while Simulate is open would stall a batch the
    # moment anyone went to read a result. Experiments run whatever is on screen.
    # Parse each tuning job once per version of its file, not on every rerun
    # (`tuning.keep_parsed_records`): only this process, never a worker's.
    sim_tuning.keep_parsed_records()
    _repair_incomplete_store()
    _tick_pipeline()
    _refresh_tab_keep()
    (
        tab_agents, tab_models, tab_tuning, tab_drift, tab_ml_summary, tab_analyses,
        tab_datasets, tab_sim, tab_results, tab_summary,
    ) = st.tabs(
        SIMLAB_TABS, key=TAB_STATE_KEY,
        # Two things at once, and both are wanted. The active tab becomes
        # readable and *writable* through `st.session_state[TAB_STATE_KEY]`,
        # which is how a Summary card opens its run in Results
        # (`_open_run_in_results`) -- without it the write is accepted and the
        # frontend ignores it. And each tab's `.open` says whether it is shown,
        # which `_draw_tab` reads to skip the hidden ones: a `with tab:` body
        # runs whatever is open, so the gate is what keeps SimLab from scoring
        # every drift model and parsing every stored run on each click.
        on_change="rerun",
    )
    _draw_tab(TAB_AGENTS, tab_agents, render_agents_tab)
    _draw_tab(TAB_MODELS, tab_models, model_catalogue_panel)
    _draw_tab(TAB_TUNING, tab_tuning, render_tuning_tab)
    _draw_tab(TAB_DRIFT, tab_drift, render_drift_tab)
    _draw_tab(TAB_ML_SUMMARY, tab_ml_summary, render_ml_summary_tab)
    _draw_tab(TAB_ANALYSES, tab_analyses, render_analyses_tab)
    _draw_tab(TAB_DATASETS, tab_datasets, render_datasets_tab)
    _draw_tab(TAB_SIMULATE, tab_sim, render_simulate_tab)
    _draw_tab(TAB_RESULTS, tab_results, render_results_tab)
    _draw_tab(TAB_SUMMARY, tab_summary, render_summary_tab)
