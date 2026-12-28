import base64
import html
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, fields, replace as dc_replace
from datetime import date, datetime, timedelta
from decimal import ROUND_DOWN, Decimal
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from . import (
    apple_models,
    candidates,
    candle_patterns,
    clock,
    connectivity,
    email_stop,
    last_setup,
    market_hours,
    model_overlays,
    notifications,
    replay,
    session_start,
    session_store,
)
from . import apple_trader_ui, tab_state
from .agent_notes import agent_note, agent_note_style
from .background import BackgroundJobs
from .model_catalogue_ui import model_catalogue_panel
from .notifications_ui import notifications_panel
from .agent import (
    AGENT_PERSONALITIES,
    DEFAULT_PERSONALITY,
    agent_loop_alive,
    launch_agent,
    selectable_personalities,
    sell_everything_and_stop,
    sell_symbol,
    stop_agent,
    stop_agent_and_wait,
)
from .apple_trader import (
    APPLE_TRADER_AVATAR,
    APPLE_TRADER_KEY,
    APPLE_TRADER_LABEL,
    AppleTraderConfig,
    ask_breaker_lift,
    ask_hand_sell,
    breaker_hold,
    breaker_key,
    breaker_lift_asked,
    end_hand_stop,
    hand_sell_asked,
    launch_apple_trader,
    record_config_field,
    stop_by_hand,
    stopped_by_hand,
    take_hand_sell,
)
from .apple_trader import DEFAULT_TICKER as APPLE_TRADER_TICKER
from .orchestra import (
    ORCHESTRA_AVATAR,
    ORCHESTRA_KEY,
    ORCHESTRA_LABEL,
    OrchestraConfig,
    launch_orchestra,
    racer_label,
)
from .pear_trader import (
    PEAR_TRADER_AVATAR,
    PEAR_TRADER_KEY,
    PEAR_TRADER_LABEL,
    PearTraderConfig,
    launch_pear_trader,
)
from .pear_trader import as_config as pear_config
from . import pear_trader_ui
from .strategist import STRATEGIST_AVATAR, STRATEGIST_KEY, STRATEGIST_LABEL, launch_strategist
from .charts import (
    build_analysis_gauges,
    build_chart,
    build_exposure_chart,
    build_gamma_chart,
    build_performance_chart,
    build_symbol_pnl_chart,
    empty_chart,
)
from .config import (
    AGENT_EQUITY_HISTORY_MAXLEN,
    AGENT_IDENTITY_POLL_SEC,
    AGENT_LOG_POLL_SEC,
    AGENT_PERFORMANCE_POLL_SEC,
    APPLE_TRADER_CYCLE_SEC,
    CHART_POLL_SEC,
    DEFAULT_DATA_SOURCE,
    DEFAULT_HISTORY_FEED,
    DEFAULT_LIVE_SOURCE,
    DEFAULT_TRADING_MODE,
    HISTORY_FEEDS,
    IBKR_CLIENT_ID_TRIES,
    LIVE_SOURCE_LABELS,
    LIVE_SOURCES,
    LIVE_TRADING_ENV_FLAG,
    TRADING_MODES,
    MAX_BARS,
    NEWS_IMPACT_COLORS,
    OPTIONS_POLL_SEC,
    OPTIONS_WALL_HISTORY_MAXLEN,
    PAPER_STARTING_CASH,
    PALETTE,
    POLL_SEC,
    PREMARKET_POLL_SEC,
    ORCHESTRA_CANDIDATES_POLL_SEC,
    SESSION_START,
    SIP_DELAY_MIN,
    TACTICS_MOMENTUM_WINDOW_MIN,
    TIMEFRAMES,
)
from .datalog import log_fetch, log_fetch_failure
from .broker import AlpacaBroker, IbkrBroker
from .decisions import DecisionTracker
from .historical import fetch_intraday_history_bars, market_indicators_nowait
from .llm import DEFAULT_AGENT_MODELS, DEFAULT_NEWS_MODELS, ENV_KEYS, PROVIDERS, models_for
from .news import YFINANCE_FEED, fetch_live_news, score_news_impacts
from .premarket import (
    DEFAULT_PREMARKET_MODELS,
    PHASE_TITLES,
    PremarketBriefing,
    launch_premarket_analysis,
)
from .options import (
    EXPIRY_WINDOWS,
    FLIP_WINDOW,
    NoExpiryInWindow,
    expiry_window,
    fetch_options_walls_data,
    fetch_options_window_data,
    gamma_flip,
    net_gamma_exposure,
)
from .performance import (
    append_live_point,
    is_unvalued,
    repair_unvalued_points,
    thin_live_points,
    compute_equity_curve,
    compute_symbol_curves,
    decision_markers,
    holdings,
    summarize,
    window_curves,
    window_points,
)
from .trading_costs import ALPACA_EQUITY_FEES, FEE_LABELS, charged_kinds, estimate_fees
from .profile_model import predicted_open_profile
from .report import build_report_html
from .rest import fetch_trades
from .state import (
    PRICE_AXIS_ALERT_FIELDS,
    AppState,
    SymbolState,
    agent_log_text,
    append_agent_log,
    collapse_held_statuses,
    format_alert,
    format_tool_kv,
    momentum_pct,
    today_daily_bar,
)
from .tactics import tactic_price_levels, tactics_summaries
from . import aggressiveness, bar_history, gamma_history, minute_momentum, newsimpact_model, prior_profile, stream_common
from .trade_sound import next_trade_cue, play_trade_sound
from .page_watchdog import WATCHDOG_BEAT_SEC, describe_reload, page_watchdog
from .quote_card import quote_card
from .session_timer import SYNC_SEC as SESSION_TIMER_SYNC_SEC, session_timer
from .agent_log_view import agent_log_view
from . import ibkr_trading
from .trading_mode import (
    ENV_KEYS as TRADING_ENV_KEYS,
    ALPACA_MODES,
    IBKR_ACCOUNT_ENV,
    IBKR_MODES,
    IBKR_PORT_ENV,
    MODE_LABELS,
    PAPER_FALLBACK_ENV,
    credentials_for,
    ibkr_connection_for,
    live_flag_for,
    live_trading_enabled,
    resolve_broker,
    VenueUnreachable,
)
from .stream_common import TF_MINUTES
from .stream import (
    adopt_orphaned_session,
    backfill_bars,
    launch_stream,
    launch_stream_news,
    reap_dead_sessions,
    register_live_session,
    stop_streams,
)
from .technical_analysis import (
    analyze_intraday,
    analyze_market,
    analyze_trend,
    get_put_call_walls_and_gamma,
)
from .volume_baseline import (
    BAND_WINDOWS,
    DEFAULT_VOLUME_BASELINE,
    VOLUME_BASELINE_WINDOWS,
    lookback_days,
    minute_volume_baseline,
    volume_band,
)


def _volume_baseline(symbol: str, bars: "list[dict]", state: AppState) -> "dict | None":
    """The volume panel's "usual volume" reference for the selected window.

    The prior sessions are fetched here rather than kept on `SymbolState`, for
    the reason the day-range overlay fetches its own history: the live buffer
    holds today only, and the baseline wants a week of *consolidated* minutes,
    which is not the tape the stream is on. `fetch_intraday_history_bars`
    caches for an hour and swallows its own failures, so the fragment's poll
    does not turn into a download per rerun, and a window that cannot be built
    draws nothing.
    """
    window = state.volume_baseline_window
    if window not in VOLUME_BASELINE_WINDOWS or window == "off":
        return None
    if window in BAND_WINDOWS:
        return _volume_band_baseline(symbol, bars, state, window)
    days = lookback_days(window)
    history = fetch_intraday_history_bars(symbol, days) if days else []
    return minute_volume_baseline(window, bars, history)


# How long a chart waits for its volume reference: its week of minute bars is a
# download the first time each day, and a parse-free read after that.
_BASELINE_WAIT_SEC = 0.3
_BASELINE_RETRY_SEC = 60.0
_baseline_jobs = BackgroundJobs("volume-baseline")


def _volume_baseline_soon(
    symbol: str, bars: "list[dict]", state: AppState
) -> "tuple[dict | None, int]":
    """`_volume_baseline` without holding the page for its download: the newest
    answer there is, and which job it came from (`_chart_news`)."""
    window = state.volume_baseline_window
    if window not in VOLUME_BASELINE_WINDOWS or window == "off":
        return None, 0
    key = _baseline_key(symbol, state)
    token = (bars[-1].get("t"), len(bars)) if bars else None
    last = _baseline_jobs.latest(key)
    if last is None or last.token != token or last.error is not None:
        _baseline_jobs.submit(
            key, token, lambda: _volume_baseline(symbol, bars, state),
            retry_after=_BASELINE_RETRY_SEC,
        ).done.wait(_BASELINE_WAIT_SEC)
        last = _baseline_jobs.latest(key)
    if last is None:
        return None, 0
    return (None if last.error is not None else last.result), last.seq


def _baseline_key(symbol: str, state: AppState) -> tuple:
    return (symbol, state.volume_baseline_window, state.timeframe)


# Which history each bar source's band is built from, best first. Finnhub has
# no minute history of its own; it streams the consolidated tape, so its bars
# are read against SIP, or yfinance's rendering of the same tape without SIP.
_BAND_HISTORY_FOR_SOURCE: dict[str, tuple[str, ...]] = {
    "yfinance": ("yfinance",),
    "sip": ("sip",),
    "iex": ("iex",),
    "finnhub": ("sip", "yfinance"),
}


def _volume_band_baseline(
    symbol: str, bars: "list[dict]", state: AppState, window: str
) -> "dict | None":
    """The mean + 1 sigma volume band, one per tape the chart's bars came off.

    Each bar carries its source (`bar["src"]`, see
    `bar_history.BAR_SOURCE_OF_FEED`), and the band behind it is built from
    that source's own last trading week: IEX is ~4% of SIP, so one band for a
    buffer mixing the two would be wrong for one of them everywhere. A bar with
    no recorded source (a buffer loaded before sources were recorded) gets no
    band.
    """
    span = stream_common.TF_MINUTES.get(state.timeframe)
    if not span or span > 60:
        return None
    sources = {b.get("src") for b in bars} & set(_BAND_HISTORY_FOR_SOURCE)
    if not sources:
        return None
    dates = _session_dates_of(bars)
    today = dates[-1] if dates else None
    if today is None:
        return None
    days = lookback_days(window)
    built: dict[str, "dict | None"] = {}

    def band_of(history_source: str) -> "dict | None":
        if history_source not in built:
            if history_source == "yfinance":
                history = fetch_intraday_history_bars(symbol, days)
            else:
                history = bar_history.fetch_week_minute_bars(
                    symbol, history_source, state.api_key, state.api_secret, days
                )
            built[history_source] = _cached_volume_band(
                symbol, history_source, history, today, span
            )
        return built[history_source]

    by_source: dict[str, dict] = {}
    for src in sorted(sources):
        for history_source in _BAND_HISTORY_FOR_SOURCE[src]:
            band = band_of(history_source)
            if band is not None:
                by_source[src] = band
                break
    if not by_source:
        return None
    return {
        "key": window,
        "label": VOLUME_BASELINE_WINDOWS[window],
        "span": span,
        "band_by_source": by_source,
    }


# Bands by (symbol, history source, ET day, span), each with a signature of the
# history it was built from. Building one parses a week of minute bars (~0.3 s
# for SIP's ~8,000), and the chart fragment reruns every few seconds over the
# same, day-cached history -- so it is rebuilt only when that history changes.
_VOLUME_BAND_CACHE: "dict[tuple[str, str, str, int], tuple[tuple, dict | None]]" = {}


def _cached_volume_band(
    symbol: str, history_source: str, history: "list[dict]", today: str, span: int
) -> "dict | None":
    signature = (
        len(history),
        history[0].get("t") if history else None,
        history[-1].get("t") if history else None,
    )
    key = (symbol, history_source, today, span)
    hit = _VOLUME_BAND_CACHE.get(key)
    if hit is not None and hit[0] == signature:
        return hit[1]
    band = volume_band(history, today, span=span)
    result = {**band, "history": history_source} if band is not None else None
    _VOLUME_BAND_CACHE[key] = (signature, result)
    return result


def _session_dates_of(bars: "list[dict]") -> "list[str]":
    """The ET session dates in `bars`, oldest first."""
    return sorted({
        pd.Timestamp(b["t"]).tz_convert(market_hours.MARKET_TZ).strftime("%Y-%m-%d")
        for b in bars
        if b.get("t")
    })


def _session_id() -> str:
    """This Streamlit session's id, or "" outside a script run."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        ctx = get_script_run_ctx()
        return ctx.session_id if ctx else ""
    except Exception:
        return ""


def _session_is_active(session_id: str) -> bool:
    try:
        from streamlit.runtime import Runtime

        return Runtime.instance().is_active_session(session_id)
    except Exception:
        # No runtime to ask: never stop a session on a guess.
        return True


# The sidebar's Dummy data switch and the replay it starts (see agent_stonks.replay).
DUMMY_DATA_KEY = "sidebar_dummy_data"
REPLAY_DAY_KEY = "sidebar_replay_day"
REPLAY_START_KEY = "sidebar_replay_start"


def _replaying() -> bool:
    """Whether this page has Dummy data on."""
    return bool(st.session_state.get(DUMMY_DATA_KEY))


def _get_state() -> AppState:
    # Any rerun, in any session, stops the streams of sessions whose browser
    # has gone for good (see stream.reap_dead_sessions).
    reap_dead_sessions(_session_is_active)
    if _replaying():
        # Dummy data: every panel shows the process's replay instead of this
        # session's live state, which carries on untouched beside it. This
        # script run reads the replayed clock from here on (agent_stonks.clock
        # thread scopes), as do the threads it starts -- the agent above all.
        state = replay.app_state()
        session = replay.session_of(state)
        if session is not None:
            session.touch()
            clock.bind(session)
        else:
            clock.unbind()
        return state
    clock.unbind()
    if "app_state" not in st.session_state:
        # A browser coming back from a dropped connection, or a reload, is a
        # new session: it takes over the state that kept running without it
        # rather than opening a stopped copy beside it.
        session_id = _session_id()
        adopted = (
            adopt_orphaned_session(session_id, _session_is_active) if session_id else None
        )
        if adopted is None and session_id:
            adopted = session_start.orphaned(_session_is_active)
            if adopted is not None:
                logging.getLogger(__name__).info(
                    "Session %s took over a start planned for the session's start, whose "
                    "browser had gone", session_id,
                )
                register_live_session(session_id, adopted)
        if adopted is not None:
            session_start.shown_by(adopted, session_id)
            if not (adopted.recovery or {}).get("pending"):
                adopted.recovery = {"kind": "reconnect", "at": time.time()}
            st.session_state["app_state"] = adopted
    if "app_state" not in st.session_state:
        fresh = AppState()
        # Today's session as it was saved before a restart (or in another tab):
        # the ledger, the log and the levels come back; the agent stays stopped
        # until ▶ Start, which continues them.
        try:
            session_store.restore(fresh)
        except Exception:
            logging.getLogger(__name__).exception("Restoring today's saved session failed")
        st.session_state["app_state"] = fresh
    state = st.session_state["app_state"]
    session_store.start_autosave(state)
    notifications.start_watch(state)
    email_stop.start_watch(state)
    # Streamlit's dev-mode autoreload reruns this script on every save but keeps
    # the same AppState instance alive in session_state. If a field was added to
    # AppState after this instance was constructed, the instance's __class__ (and
    # therefore __getattr__) still points at the pre-edit definition, so reading
    # the new field raises AttributeError instead of falling back to a default.
    # Writing straight into __dict__ sidesteps the class entirely.
    state.__dict__.setdefault("stream_change", threading.RLock())
    state.__dict__.setdefault("stream_generation", 0)
    state.__dict__.setdefault("symbols", [])
    state.__dict__.setdefault("symbol_states", {})
    return state


def _parse_symbols(text: str) -> list[str]:
    """'aapl, tsla msft' -> ['AAPL', 'TSLA', 'MSFT'] (deduped, order kept)."""
    seen: list[str] = []
    for raw in re.split(r"[,;\s]+", text or ""):
        sym = raw.strip().upper()
        if sym and sym not in seen:
            seen.append(sym)
    return seen


def _effective_symbols(state: AppState, symbols_input: str) -> list[str]:
    """Symbols the panels should render: the sidebar input, falling back to
    whatever is currently streamed."""
    return _parse_symbols(symbols_input) or list(state.symbols)


# Agents that aren't LLM personalities and so have no entry in
# AGENT_PERSONALITIES: the Strategist and the rule-based Apple Trader,
# Orchestra and Pear Trader. They still need a label and a face in the picker.
_NON_LLM_AGENTS: dict[str, tuple[str, str]] = {
    STRATEGIST_KEY: (STRATEGIST_LABEL, STRATEGIST_AVATAR),
    APPLE_TRADER_KEY: (APPLE_TRADER_LABEL, APPLE_TRADER_AVATAR),
    ORCHESTRA_KEY: (ORCHESTRA_LABEL, ORCHESTRA_AVATAR),
    PEAR_TRADER_KEY: (PEAR_TRADER_LABEL, PEAR_TRADER_AVATAR),
}

# The agents that place their own orders from a fixed loop: no LLM key needed,
# and their own parameter panel instead of provider/model.
RULE_AGENT_KEYS = (APPLE_TRADER_KEY, ORCHESTRA_KEY, PEAR_TRADER_KEY)


def _personality_label(key: str) -> str:
    """Display label for a personality key, including the non-LLM agents."""
    if key in _NON_LLM_AGENTS:
        return _NON_LLM_AGENTS[key][0]
    entry = AGENT_PERSONALITIES.get(key) or AGENT_PERSONALITIES[DEFAULT_PERSONALITY]
    return entry["label"]


AVATAR_DIR = Path(__file__).resolve().parent.parent / "data" / "avatars"


@lru_cache(maxsize=None)
def _avatar_data_uri(key: str) -> Optional[str]:
    """Base64 data URI for a personality's avatar PNG, or None if the file is missing."""
    if key in _NON_LLM_AGENTS:
        filename = _NON_LLM_AGENTS[key][1]
    else:
        entry = AGENT_PERSONALITIES.get(key) or AGENT_PERSONALITIES[DEFAULT_PERSONALITY]
        filename = entry["avatar"]
    try:
        data = (AVATAR_DIR / filename).read_bytes()
    except OSError:
        return None
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _parse_ma_periods(ma_selection: list[str]) -> list[int]:
    mapping = {"VWMA(5)": 5, "VWMA(15)": 15, "VWMA(60)": 60}
    return [mapping[s] for s in ma_selection if s in mapping]


# The panels Chart Settings can draw under the volume, top to bottom, and the
# ones drawn until chosen otherwise.
_CHART_PANELS = ("Momentum", "Momentum Δ", "Aggressiveness", "Net gamma")
_DEFAULT_CHART_PANELS = ("Momentum", "Momentum Δ", "Net gamma")


def _parse_avg_flags(ma_selection: list[str]) -> tuple[bool, bool, bool]:
    return "7d Avg" in ma_selection, "28d Avg" in ma_selection, "1y Avg" in ma_selection


def _strip_html(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", text)).strip()


_IMPACT_STYLE: dict[str, dict[str, str]] = {
    "positive": {"label": "positive impact", "dot": NEWS_IMPACT_COLORS["positive"], "bg": "#0d2b24", "border": "#1a4a3d", "text": "#26c6a2"},
    "negative": {"label": "negative impact", "dot": NEWS_IMPACT_COLORS["negative"], "bg": "#2b0d0d", "border": "#4a1a1a", "text": "#ef5350"},
    "neutral":  {"label": "neutral impact",  "dot": NEWS_IMPACT_COLORS["neutral"],  "bg": "#1e1e2e", "border": "#2a2d3a", "text": "#888888"},
    "small":    {"label": "small impact",    "dot": NEWS_IMPACT_COLORS["small"],    "bg": "#2b1a0d", "border": "#4a2d1a", "text": "#fb923c"},
    "unknown":  {"label": "unknown impact",  "dot": NEWS_IMPACT_COLORS["unknown"],  "bg": "#1a1d27", "border": "#2a2d3a", "text": "#555555"},
}


def _impact_badge(impact: str, detail: Optional[dict] = None) -> str:
    cfg = _IMPACT_STYLE.get(impact, _IMPACT_STYLE["unknown"])
    label = cfg["label"]
    title = ""
    if detail and detail.get("source") == newsimpact_model.SOURCE_MODEL:
        # Say which estimator spoke, and put its numbers -- or why it could not
        # score the article -- in the tooltip.
        if detail.get("status") != newsimpact_model.STATUS_SCORED:
            label = detail.get("short") or "unknown"
        label = f"{label} · model"
        if detail.get("provisional"):
            label += " · provisional"
        title = f' title="{html.escape(detail.get("reason", ""), quote=True)}"'
    return (
        f'<span{title} style="display:inline-flex;align-items:center;gap:5px;'
        f'padding:3px 9px;border-radius:12px;background:{cfg["bg"]};'
        f'border:1px solid {cfg["border"]};font-size:10px;font-weight:600;'
        f'color:{cfg["text"]};white-space:nowrap;letter-spacing:0.02em;">'
        f'<span style="width:6px;height:6px;border-radius:50%;'
        f'background:{cfg["dot"]};display:inline-block;flex-shrink:0;"></span>'
        f'{html.escape(label)}</span>'
    )


def _news_html(
    news: list[dict],
    symbol: str,
    impacts: Optional[dict] = None,
    details: Optional[dict] = None,
) -> str:
    if not news:
        return (
            f"<p style='color:{PALETTE['muted']};padding:12px'>"
            f"No recent news for {symbol}.</p>"
        )
    impacts = impacts or {}
    details = details or {}
    cards = []
    for item in news[:12]:
        ts = pd.to_datetime(item.get("created_at")).strftime("%b %d  %H:%M")
        src = html.escape(item.get("source", ""))
        if item.get("feed") == YFINANCE_FEED:
            src += f'<span style="color:{PALETTE["muted"]}"> via Yahoo</span>'
        headline = html.escape(_strip_html(item.get("headline", "")))
        summary = _strip_html(item.get("summary") or "")[:180].rstrip()
        summary = html.escape(summary)
        url = html.escape(item.get("url", "#"))
        news_id = str(item.get("id", ""))
        impact = impacts.get(news_id)
        badge = _impact_badge(impact or "unknown", details.get(news_id))
        cards.append(
            f"""
        <div style="background:{PALETTE['panel']}; border-radius:8px; padding:12px 14px;
                    border:1px solid {PALETTE['grid']}; display:flex; flex-direction:column;
                    gap:6px; min-width:0;">
          <div style="font-size:11px; color:{PALETTE['muted']}; display:flex; align-items:center;
                      justify-content:space-between; gap:8px; flex-wrap:wrap;">
            <span>{ts} · <span style="color:{PALETTE['accent']}">{src}</span></span>
            {badge}
          </div>
          <a href="{url}" target="_blank"
             style="color:{PALETTE['text']}; font-weight:600;
                    text-decoration:none; font-size:13px; line-height:1.4">
            {headline}
          </a>
          <div style="font-size:12px; color:{PALETTE['muted']}; line-height:1.5">
            {summary}{"…" if summary else ""}
          </div>
        </div>"""
        )
    return f"""
    <div style="font-family:Inter,sans-serif; padding:4px 0 12px;">
      <h3 style="color:{PALETTE['text']}; font-size:14px; margin:0 0 10px 0">
        📰 Latest news · <b style="color:{PALETTE['accent']}">{symbol}</b>
      </h3>
      <div style="display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr));
                  gap:10px;">
        {''.join(cards)}
      </div>
    </div>"""


build_news_html = _news_html


def _today_range(
    daily_bars: list[dict], intraday_bars: list[dict]
) -> tuple[float | None, float | None, float | None]:
    """(low, high, open) for today's session.

    Prefers today's still-forming daily bar; falls back to today's intraday bars
    (for pre-open/lagging feeds where the daily bar hasn't published yet)."""
    bar = today_daily_bar(daily_bars)
    if bar is not None:
        try:
            return float(bar["l"]), float(bar["h"]), float(bar["o"])
        except (KeyError, TypeError, ValueError):
            pass

    today = clock.now().strftime("%Y-%m-%d")
    todays = [b for b in intraday_bars if str(b.get("t", "")).startswith(today)]
    if not todays:
        return None, None, None
    try:
        low = min(float(b["l"]) for b in todays)
        high = max(float(b["h"]) for b in todays)
        open_ = float(todays[0]["o"])
    except (KeyError, TypeError, ValueError):
        return None, None, None
    return low, high, open_


def _compact_signed_dollars(value: float) -> str:
    """Compact signed dollar amount: +$1.23B, -$456.70M, +$12.30K."""
    sign = "+" if value >= 0 else "-"
    mag = abs(value)
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if mag >= div:
            return f"{sign}${mag / div:,.2f}{suffix}"
    return f"{sign}${mag:,.0f}"


def _live_net_gamma(sym_state: SymbolState, spot: float | None = None) -> float | None:
    """Total net dealer gamma ($ per 1% move) from the symbol's latest options
    chain, at `spot` when given (so the card and the chart panel's last bar
    agree), or None before a chain has arrived. Also kicks off a background
    refresh."""
    _refresh_option_chain(sym_state)
    with sym_state.lock:
        data = sym_state.options_chain
    if not data or not data.get("strikes"):
        return None
    if spot:
        at_spot = net_gamma_exposure(data, [spot])
        if at_spot is not None:
            return float(at_spot[0])
    return float(sum(data["calls_gamma_exposure"]) + sum(data["puts_gamma_exposure"]))


def _live_gamma_series(sym_state: SymbolState, bars: list[dict], timeframe: str) -> dict:
    """The chart's net gamma panel: each bar's value taken once, at its close,
    with the chain the app had then (`gamma_history`), the forming bar's at its
    current close -- or a note saying why there is none."""
    _refresh_option_chain(sym_state)
    with sym_state.lock:
        data = sym_state.options_chain
    return gamma_history.series(sym_state.symbol, timeframe, bars, data)


def _quote_html(
    price: float | None,
    prev_close: float | None,
    bid: float | None,
    bid_size: float | None,
    ask: float | None,
    ask_size: float | None,
    symbol: str,
    today_low: float | None = None,
    today_high: float | None = None,
    current_momentum: float | None = None,
    daily_momentum: float | None = None,
    net_gamma: float | None = None,
    day_lines: "set[str] | frozenset[str]" = frozenset(),
) -> str:
    """`day_lines` holds which of "day_low" / "day_high" are drawn on the price
    chart; those cards get an accent border. Both cards carry a `data-toggle`
    that `quote_card` reports when clicked."""
    if price is None and bid is None and ask is None:
        return ""
    change = price - prev_close if price is not None and prev_close else None
    pct = (change / prev_close * 100) if change is not None and prev_close else None
    if change is None:
        arrow, chg_color, delta_str = "", PALETTE["muted"], ""
    elif change >= 0:
        arrow, chg_color = "▲", "#26c6a2"
        delta_str = f"+{change:.2f} ({pct:+.2f}%)"
    else:
        arrow, chg_color = "▼", "#ef5350"
        delta_str = f"{change:.2f} ({pct:.2f}%)"

    symbol_chip = (
        f'<span style="font-size:13px;font-weight:700;color:{PALETTE["accent"]};'
        f'letter-spacing:0.04em;margin-right:10px;">{html.escape(symbol)}</span>'
    )
    price_row = ""
    if price is not None:
        price_row = (
            f'<div style="display:flex;align-items:baseline;gap:12px;margin-bottom:10px;">'
            f'{symbol_chip}'
            f'<span style="font-size:28px;font-weight:700;color:{PALETTE["text"]};'
            f'letter-spacing:-0.5px;">${price:,.4f}</span>'
            f'<span style="font-size:14px;font-weight:600;color:{chg_color};">'
            f'{arrow} {delta_str}</span>'
            f'</div>'
        )
    else:
        price_row = f'<div style="margin-bottom:6px;">{symbol_chip}</div>'

    def _side(
        label: str, p: float | None, sz: float | None, color: str,
        toggle: str | None = None,
    ) -> str:
        if p is None:
            return ""
        size_str = f'<span style="font-size:11px;color:{PALETTE["muted"]};margin-left:4px;">{sz:,.0f}</span>' if sz else ""
        border = PALETTE["grid"]
        extra = ""
        if toggle is not None:
            shown = toggle in day_lines
            if shown:
                border = PALETTE["accent"]
            verb = "Hide" if shown else "Show"
            extra = f' data-toggle="{toggle}" title="{verb} this line on the price chart"'
        cursor = "cursor:pointer;" if toggle is not None else ""
        return (
            f'<div{extra} style="display:flex;flex-direction:column;align-items:center;'
            f'background:{PALETTE["panel"]};border:1px solid {border};{cursor}'
            f'border-radius:8px;padding:8px 16px;min-width:100px;">'
            f'<span style="font-size:10px;font-weight:600;color:{PALETTE["muted"]};'
            f'letter-spacing:0.08em;text-transform:uppercase;margin-bottom:4px;">{label}</span>'
            f'<span style="font-size:18px;font-weight:700;color:{color};">${p:,.4f}</span>'
            f'{size_str}'
            f'</div>'
        )

    low_card = _side("Day Low", today_low, None, PALETTE["muted"], toggle="day_low")
    bid_card = _side("Bid", bid, bid_size, "#ef5350")
    ask_card = _side("Ask", ask, ask_size, "#26c6a2")
    high_card = _side("Day High", today_high, None, PALETTE["muted"], toggle="day_high")
    spread_row = ""
    if bid is not None and ask is not None:
        spread = ask - bid
        spread_row = (
            f'<span style="font-size:11px;color:{PALETTE["muted"]};align-self:center;">'
            f'spread {spread:.4f}</span>'
        )

    ba_row = ""
    if bid_card or ask_card or low_card or high_card:
        ba_row = (
            f'<div style="display:flex;gap:10px;align-items:stretch;">'
            f'{low_card}{bid_card}{spread_row}{ask_card}{high_card}'
            f'</div>'
        )

    def _stat_card(label: str, value: str, color: str) -> str:
        return (
            f'<div style="display:flex;flex-direction:column;align-items:center;'
            f'background:{PALETTE["panel"]};border:1px solid {PALETTE["grid"]};'
            f'border-radius:8px;padding:8px 16px;min-width:100px;">'
            f'<span style="font-size:10px;font-weight:600;color:{PALETTE["muted"]};'
            f'letter-spacing:0.08em;text-transform:uppercase;margin-bottom:4px;">{label}</span>'
            f'<span style="font-size:18px;font-weight:700;color:{color};">{value}</span>'
            f'</div>'
        )

    def _momentum_color(m: float | None) -> str:
        if m is None or abs(m) < 1e-9:
            return PALETTE["muted"]
        return "#26c6a2" if m > 0 else "#ef5350"

    cur_mom_card = (
        _stat_card("Momentum (10m)", f"{current_momentum:+.2f}%", _momentum_color(current_momentum))
        if current_momentum is not None else ""
    )
    day_mom_card = (
        _stat_card("Momentum (day)", f"{daily_momentum:+.2f}%", _momentum_color(daily_momentum))
        if daily_momentum is not None else ""
    )
    # Dollar gamma per 1% move, summed over the nearest expiry's strikes (the
    # same total behind the Options tab's "Net gamma regime").
    gamma_card = (
        _stat_card("Net Gamma (1%)", _compact_signed_dollars(net_gamma), _momentum_color(net_gamma))
        if net_gamma is not None else ""
    )

    stats_row = ""
    if cur_mom_card or day_mom_card or gamma_card:
        stats_row = (
            f'<div style="display:flex;gap:10px;align-items:stretch;margin-top:10px;">'
            f'{cur_mom_card}{day_mom_card}{gamma_card}'
            f'</div>'
        )

    return (
        f'<div style="font-family:Inter,monospace;padding:4px 0 8px;">'
        f'{price_row}{ba_row}{stats_row}'
        f'</div>'
    )


# Day Low / Day High lines on the Live price chart, switched by clicking those
# cards in the quote: {symbol: {"day_low", "day_high"} subset}.
_DAY_LINES_STATE_KEY = "live_day_lines"
_DAY_LINE_KEYS = ("day_low", "day_high")


def _day_lines_shown(symbol: str) -> "set[str]":
    return set(st.session_state.get(_DAY_LINES_STATE_KEY, {}).get(symbol, ()))


def _day_range_lines(symbol: str, daily_bars: list[dict], bars: list[dict]) -> "dict | None":
    """{"day_low": ..., "day_high": ...} for the lines switched on for
    `symbol`, from the same `_today_range` the quote card shows; None when none
    are on."""
    shown = _day_lines_shown(symbol)
    if not shown:
        return None
    low, high, _ = _today_range(daily_bars, bars)
    levels = {"day_low": low, "day_high": high}
    return {k: levels[k] for k in _DAY_LINE_KEYS if k in shown}


@st.fragment(run_every=POLL_SEC)
def _price_ticker(symbol: str) -> None:
    """`symbol`'s quote -- price, bid / ask, day range, momentum, net gamma --
    drawn right above its chart (`_live_panel`)."""
    sym_state = _get_state().sym(symbol)
    if sym_state is None:
        # Stopped and started on other symbols since the tab was laid out;
        # `_sidebar_status` lays it out again.
        return
    with sym_state.lock:
        last_price = sym_state.last_price
        prev_close = sym_state.prev_close
        bid_price = sym_state.bid_price
        bid_size = sym_state.bid_size
        ask_price = sym_state.ask_price
        ask_size = sym_state.ask_size
        bars = list(sym_state.bars)
    today_low, today_high, today_open = _today_range(sym_state.daily_bars, bars)
    current_momentum = momentum_pct(sym_state)
    daily_momentum = (
        (last_price / today_open - 1.0) * 100.0
        if last_price is not None and today_open
        else None
    )
    day_lines = _day_lines_shown(symbol)
    quote = _quote_html(
        last_price, prev_close, bid_price, bid_size, ask_price, ask_size,
        symbol,
        today_low=today_low, today_high=today_high,
        current_momentum=current_momentum, daily_momentum=daily_momentum,
        net_gamma=_live_net_gamma(sym_state, last_price),
        day_lines=day_lines,
    )
    if not quote:
        return
    clicked = quote_card(quote, key=f"live_quote_{symbol}")
    if clicked in _DAY_LINE_KEYS:
        st.session_state[_DAY_LINES_STATE_KEY] = {
            **st.session_state.get(_DAY_LINES_STATE_KEY, {}),
            symbol: day_lines ^ {clicked},
        }
        # The chart fragment only polls every CHART_POLL_SEC; rerun the
        # whole app so the line appears (or goes) straight away.
        st.rerun(scope="app")


# How far before the 09:30 open the live chart starts, unless pre-market is on.
CHART_LEAD_MIN = 5


def _chart_start(bars: list[dict], pre_market: bool) -> datetime:
    """Where the live chart's time axis starts, in UTC: CHART_LEAD_MIN before
    the open of the latest bar's ET trading day, or that day's midnight -- so
    every pre-market bar -- with `pre_market` on.

    From the bars' own date rather than the clock (or `SESSION_START`, fixed
    at import in UTC), so a chart left running overnight, or viewed in the
    evening, is still about the day its bars are from, and 09:25 is 09:25 ET
    in winter too.
    """
    last = pd.Timestamp(bars[-1]["t"])
    if last.tzinfo is None:
        last = last.tz_localize("UTC")
    day = last.tz_convert(market_hours.MARKET_TZ).normalize()
    if pre_market:
        start = day
    else:
        start = day + timedelta(
            hours=market_hours.MARKET_OPEN.hour, minutes=market_hours.MARKET_OPEN.minute,
        ) - timedelta(minutes=CHART_LEAD_MIN)
    return start.tz_convert("UTC").to_pydatetime()


# Where each symbol's `_chart_panel` keeps its own fragment id, for
# `_redraw_live_chart`: {symbol: fragment id}.
_CHART_FRAGMENT_KEY = "_live_chart_fragment_ids"


def _chart_fragment_ids() -> "dict[str, str]":
    ids = st.session_state.get(_CHART_FRAGMENT_KEY)
    return dict(ids) if isinstance(ids, dict) else {}


def _redraw_live_chart(symbols: "list[str] | None" = None) -> None:
    """Have the live chart (of `symbols`, or every symbol's) drawn again as
    soon as this run is over.

    The rules forms are fragments, so an edit reruns the form alone, and the
    chart only polls every CHART_POLL_SEC -- in a full run it is even drawn
    before the Agent tab publishes the form. Either way the buy and sell levels
    trailed an edit by up to half a minute. This asks for the chart's fragment
    the way its own poll timer does: queued behind the run in progress, not
    interrupting it. Streamlit has no public call for running another
    fragment, so this goes through its runtime; anything unexpected there
    leaves the chart to its poll.
    """
    ids = _chart_fragment_ids()
    _queue_fragments([fid for sym, fid in ids.items() if symbols is None or sym in symbols])


def _queue_fragments(fragment_ids: "list[str]") -> None:
    """Ask for these fragments to run, queued behind the run in progress."""
    if not fragment_ids:
        return
    try:
        from streamlit.runtime.scriptrunner import RerunData, get_script_run_ctx

        ctx = get_script_run_ctx()
        if ctx is None or ctx.script_requests is None:
            return
        # One chart per symbol, each its own fragment; Streamlit queues the
        # requests one after the other.
        for fragment_id in fragment_ids:
            ctx.script_requests.request_rerun(RerunData(
                query_string=ctx.query_string,
                page_script_hash=ctx.page_script_hash,
                fragment_id=fragment_id,
                cached_message_hashes=ctx.cached_message_hashes,
                context_info=ctx.context_info,
            ))
    except Exception:
        logging.getLogger(__name__).debug("Queuing a fragment's redraw failed", exc_info=True)


def _polling_alone() -> bool:
    """Whether this run is a fragment's own rerun, not a full run of the page."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        ctx = get_script_run_ctx()
        return bool(ctx and ctx.fragment_ids_this_run)
    except Exception:
        return False


def _running_fragment_id() -> "str | None":
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import ThreadState

        return ThreadState.get().fragment_id
    except Exception:
        return None


def _remember_chart_fragment(symbol: str) -> None:
    """Keep the running fragment's id as `symbol`'s chart's, for
    `_redraw_live_chart`."""
    ids = _chart_fragment_ids()
    fragment_id = _running_fragment_id()
    if fragment_id:
        ids[symbol] = fragment_id
    else:
        ids.pop(symbol, None)
    st.session_state[_CHART_FRAGMENT_KEY] = ids


def _first_with_no_bars_anywhere(state: AppState, symbol: str) -> bool:
    """Whether `symbol` is the first streamed symbol and no symbol has a bar
    yet -- where the tab's one empty chart goes."""
    states = list(state.iter_symbol_states())
    if not states or states[0].symbol != symbol:
        return False
    for sym_state in states:
        with sym_state.lock:
            if sym_state.bars:
                return False
    return True


# What each symbol's chart last drew from the background: {symbol: (overlay
# version, volume baseline job)}.
_CHART_DRAWN_KEY = "_live_chart_drawn"


def _note_chart_drawn(symbol: str, overlay_version: int, baseline_seq: int) -> None:
    drawn = dict(st.session_state.get(_CHART_DRAWN_KEY) or {})
    drawn[symbol] = (overlay_version, baseline_seq)
    st.session_state[_CHART_DRAWN_KEY] = drawn


def _chart_news(state: AppState) -> "list[str]":
    """The symbols whose chart was drawn before a background result it wants
    had arrived, so that it need not wait for its next poll."""
    due = []
    for symbol, (overlay_seen, baseline_seen) in (st.session_state.get(_CHART_DRAWN_KEY) or {}).items():
        sym_state = state.sym(symbol)
        if sym_state is None:
            continue
        baseline = _baseline_jobs.latest(_baseline_key(symbol, state))
        if model_overlays.overlay_version(sym_state) != overlay_seen or (
            baseline is not None and baseline.seq != baseline_seen
        ):
            due.append(symbol)
    return due


@st.fragment(run_every=CHART_POLL_SEC)
def _chart_panel(symbol: str) -> None:
    """`symbol`'s price chart, under its quote (`_live_panel`)."""
    _remember_chart_fragment(symbol)
    state = _get_state()
    tracker = state.decision_tracker
    sym_state = state.sym(symbol)
    if sym_state is None:
        return
    sym = sym_state.symbol
    with sym_state.lock:
        bars = list(sym_state.bars)
        # Only price-axis alerts (price/bid/ask/day high/low) can be drawn as
        # horizontal lines; volume/spread/portfolio alerts have no price level.
        price_alerts = [
            a for a in sym_state.alerts if a.get("field") in PRICE_AXIS_ALERT_FIELDS
        ]

    if not bars:
        if _first_with_no_bars_anywhere(state, sym):
            # Nothing streamed yet: one empty chart for the tab, not one each.
            st.plotly_chart(empty_chart(), width='stretch', key="live_chart_empty")
        return
    chart_start = _chart_start(bars, state.show_pre_market)
    if pd.Timestamp(bars[-1]["t"]) <= pd.Timestamp(chart_start):
        st.plotly_chart(
            empty_chart(
                f"{sym}: pre-market — the chart starts at "
                f"{pd.Timestamp(chart_start).tz_convert(market_hours.MARKET_TZ):%H:%M} ET "
                "(Chart Settings → Pre-market shows it now)"
            ),
            width='stretch', key=f"live_chart_{sym}",
        )
        return

    # Price levels at which armed tactics (standing conditional orders) execute.
    tactic_levels = tactic_price_levels(sym_state.tactics)
    decisions = tracker.trade_markers(symbol=sym) if tracker else None
    window_buy = getattr(state, "chart_window_buy", "")
    view_from = _buy_time(decisions, chart_start, window_buy) if window_buy else None

    predicted_profile = (
        predicted_open_profile(sym_state, bars)
        if state.show_predicted_profile
        else None
    )
    overlays = model_overlays.live_overlays_soon(
        sym_state, bars, state.model_overlay_keys
    )
    volume_baseline, baseline_seq = _volume_baseline_soon(sym, bars, state)
    _note_chart_drawn(sym, overlays["version"], baseline_seq)
    option_walls = _live_option_walls(sym_state, state.option_walls)
    prior_profile_levels = _live_prior_profile(sym_state, bars, state.prior_profile)
    day_range_lines = _day_range_lines(sym, sym_state.daily_bars, bars)
    net_gamma = (
        _live_gamma_series(sym_state, bars, state.timeframe)
        if state.show_net_gamma else None
    )
    # getattr: like window_minutes below.
    aggressiveness_series = (
        aggressiveness.series(
            sym, state.timeframe, bars, state.api_key, state.api_secret,
        )
        if getattr(state, "show_aggressiveness", False) else None
    )

    fig = build_chart(
        bars,
        sym_state.news,
        sym_state.trades,
        sym,
        chart_start,
        ma_periods=state.ma_periods,
        show_fib=state.show_fib,
        show_7d_avg=state.show_7d_avg,
        show_28d_avg=state.show_28d_avg,
        show_1y_avg=state.show_1y_avg,
        mixture_distribution=state.mixture_distribution,
        mixture_max_components=state.mixture_max_components,
        predicted_profile=predicted_profile,
        mixture_fit_target=state.mixture_fit_target,
        daily_bars=sym_state.daily_bars,
        vwap_style=state.vwap_style,
        show_candle_body=state.show_candle_body,
        show_percentile_body=state.show_percentile_body,
        show_whiskers=state.show_whiskers,
        decisions=decisions,
        price_alerts=price_alerts,
        tactic_levels=tactic_levels,
        news_impacts=sym_state.news_impacts,
        fill_gaps=state.fill_gaps,
        model_overlays=overlays["items"],
        candle_patterns=_live_candle_patterns(state, sym_state, bars),
        show_momentum=state.show_momentum,
        # getattr: like window_minutes below.
        show_momentum_change=getattr(state, "show_momentum_change", True),
        minute_momentum_profile=sym_state.minute_momentum_profile,
        minute_momentum_change_profile=sym_state.minute_momentum_change_profile,
        **_agent_momentum_kwargs(state, sym_state),
        volume_baseline=volume_baseline,
        option_walls=option_walls,
        day_range_lines=day_range_lines,
        net_gamma=net_gamma,
        aggressiveness=aggressiveness_series,
        prior_profile=prior_profile_levels,
        # getattr: an AppState built before this setting existed and kept
        # across a code save falls back to the old class's defaults,
        # which don't have it.
        window_minutes=getattr(state, "chart_window_min", 0),
        view_from=view_from,
    )
    st.plotly_chart(fig, width='stretch', key=f"live_chart_{sym}")
    if window_buy and view_from is None:
        st.caption(f":material/info: {sym} — no buy yet today, so the whole session is shown.")
    for note in overlays["notes"]:
        st.caption(f":material/info: {sym} — {note}")
    if not state.show_momentum:
        for key in dict.fromkeys(
            item["key"] for item in overlays["items"] if item.get("kind") == "series"
        ):
            st.caption(
                f":material/info: {sym} — {model_overlays.label(key)}: the forecast line is "
                "drawn on the momentum panel, which is hidden (Chart Settings → Panels → Momentum)."
            )


# The look-back drawn over the momentum panels when the selected agent decides
# on no momentum at all, in minutes.
FALLBACK_MOMENTUM_MIN = 5


def _agent_momentum(state, sym_state) -> "tuple[int, str]":
    """How many chart bars the selected agent reads momentum over, and why.

    * Apple Trader -- its momentum confirmation period, which both sides read
      the behaviour table over (the running agent's config while one runs,
      since that setting takes ▶ Start; else the form's). A legacy config
      without it: the take / fall look-back, `fall_bars`.
    * Orchestra -- the same, read off the pair this symbol's chart draws
      (`model_overlays.live_trader_view`); every pair shares the setting.
    * LLM personalities and the Strategist -- an armed tactic or pending alert on
      `momentum_pct` compares against the close `TACTICS_MOMENTUM_WINDOW_MIN`
      minutes back.

    The rule trader counts bars of the stream they run on, which is the
    chart's timeframe; the tactic window is in minutes, so it is converted.
    Anything else -- including an Apple Trader with the take and the fall rule
    both off -- gets `FALLBACK_MOMENTUM_MIN` minutes.
    """
    bar_min = TF_MINUTES.get(getattr(state, "timeframe", "1Min"), 1)

    def minutes_to_bars(minutes: int) -> int:
        return max(1, round(minutes / bar_min))

    personality = getattr(state, "llm_personality", None)
    if personality in (APPLE_TRADER_KEY, ORCHESTRA_KEY):
        if personality == ORCHESTRA_KEY:
            # The racer this symbol's chart draws, on its own confirmation.
            config, _ = model_overlays.live_trader_view(state, sym_state.symbol)
        else:
            running = (getattr(state, "apple_trader_levels", None) or {}) if state.agent_running else {}
            config = running.get("config") or getattr(state, "apple_trader_config", None)
        name = _personality_label(personality).split(" (")[0]
        # GoodMoments and Next2h read their own forecasts, not the tape's
        # N-bar momentum.
        day_range = getattr(config, "strategy", None) == apple_models.STRATEGY_DAYRANGE
        confirm = int(getattr(config, "momentum_confirmation_bars", 0) or 0) if day_range else 0
        if getattr(config, "strategy", None) == apple_models.STRATEGY_PROBABILITY:
            # GoodMoments' own confirmation, when it is on.
            confirm = int(getattr(config, "gm_confirm_bars", 0) or 0)
        if confirm:
            return confirm, name
        gated = apple_models.gate_of(getattr(config, "model_key", None)) is not None
        if day_range and not gated and (config.has_take or getattr(config, "max_fall_k", 0) > 0):
            return int(config.fall_bars), name
    elif _reads_momentum_pct(sym_state):
        return minutes_to_bars(TACTICS_MOMENTUM_WINDOW_MIN), "armed tactic"
    return minutes_to_bars(FALLBACK_MOMENTUM_MIN), f"{FALLBACK_MOMENTUM_MIN} min"


def _reads_momentum_pct(sym_state) -> bool:
    """Whether an armed tactic or a pending alert on this symbol waits on
    `momentum_pct`."""
    tactics = getattr(sym_state, "tactics", None)
    if tactics is not None and tactics.status == "armed":
        if any(c.field == "momentum_pct" for a in tactics.actions for c in a.conditions):
            return True
    return any(a.get("field") == "momentum_pct" for a in getattr(sym_state, "alerts", None) or [])


def _agent_momentum_kwargs(state, sym_state) -> dict:
    bars, label = _agent_momentum(state, sym_state)
    return {"agent_momentum_bars": bars, "agent_momentum_label": label}


def _buy_time(decisions: "list[dict] | None", chart_start, which: str):
    """When the chart's first ("first") or most recent ("last") filled buy
    since `chart_start` was, or None before any."""
    times = [
        t for t in (pd.to_datetime(d["ts"], utc=True) for d in decisions or []
                    if d.get("action") == "buy")
        if t > pd.Timestamp(chart_start)
    ]
    if not times:
        return None
    return min(times) if which == "first" else max(times)


def _live_chart_controls() -> None:
    state = _get_state()
    with st.expander("Chart Settings"):
        c_tf, c_window = st.columns(2)
        with c_tf:
            st.selectbox("Timeframe", TIMEFRAMES, index=0, key="live_timeframe")
        with c_window:
            window_min = st.selectbox(
                "Show",
                list(_CHART_WINDOWS),
                format_func=_CHART_WINDOWS.get,
                key="chart_window",
                help="Only the last hour or two of the chart, or the part since "
                "the agent's first or most recent buy today (from one bar "
                "before it), up to the newest bar, with the price and every "
                "panel under it rescaled to what is in view. The price profile "
                "beside it is the volume traded in the window only. VWAP, the "
                "averages, momentum and the levels are still worked out from "
                "the whole session — for them only the view narrows. Early in "
                "the day, while the session is shorter than the window, or "
                "before the first buy, it is the whole session.",
            )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Candle**")
            show_candle_body = st.checkbox("Open-Close", value=True, key="chart_candle_body")
            show_percentile_body = st.checkbox("20%-80%", value=False, key="chart_percentile_body")
            show_whiskers = st.checkbox("Whiskers", value=True, key="chart_whiskers")
            fill_gaps = st.checkbox(
                "Fill no-trade gaps",
                value=True,
                key="chart_fill_gaps",
                help="Draw flat zero-volume placeholder bars for feed minutes "
                "without any trade (common on IEX for thin symbols).",
            )
            show_vwap = st.checkbox("VWAP", value=False, key="chart_vwap")
            show_pre_market = st.checkbox(
                "Pre-market",
                value=False,
                key="chart_pre_market",
                help=f"Show the whole day from its first bar. Off, the chart starts "
                f"{CHART_LEAD_MIN} minutes before the 09:30 ET open, and every "
                "panel under it — momentum, net gamma — starts there too.",
            )
        with c2:
            st.markdown("**Overlays**")
            with _help_row(
                "Volume-weighted moving averages of the close over the last 5, "
                "15 or 60 bars.",
                icon_ratio=_HALF_WIDTH_ICON,
            ):
                vwma_selection = st.multiselect(
                    "VWMA",
                    ["VWMA(5)", "VWMA(15)", "VWMA(60)"],
                    default=[],
                    key="chart_vwma",
                    placeholder="VWMA",
                    label_visibility="collapsed",
                )
            with _help_row(
                "Flat lines at the volume-weighted average close over the last "
                "7 days, 28 days or year of daily bars.",
                icon_ratio=_HALF_WIDTH_ICON,
            ):
                avg_selection = st.multiselect(
                    "Average Lines",
                    ["7d Avg", "28d Avg", "1y Avg"],
                    default=[],
                    key="chart_avg_lines",
                    placeholder="Average lines",
                    label_visibility="collapsed",
                )
            with _help_row(
                "Levels from the options chain — the nearest expiry within 45 "
                "days, from yfinance and refreshed every minute.\n\n"
                "- **Call wall** / **Put wall** — the strikes with the most call "
                "open interest (likely resistance) and put open interest (likely "
                "support): the same walls as the Put/Call Walls tab's when it "
                "shows only that expiry.\n"
                "- **Gamma flip** — the price nearest the last trade at which "
                "net dealer gamma changes sign: where the Net gamma panel's bars "
                "change colour. The chain is re-priced at every price "
                f"within {FLIP_WINDOW:.0%} of the last trade, holding its open "
                "interest and implied volatility; no line when the sign never "
                "changes there. Not the Put/Call Walls tab's Gamma Flip, which "
                "sums each strike's gamma at today's spot from the lowest strike "
                "up and can sit on the other side of the price, or be missing.\n\n"
                "A level far outside today's range is a label in the chart's "
                "corner rather than a line, so it doesn't flatten the candles.",
                icon_ratio=_HALF_WIDTH_ICON,
            ):
                wall_selection = st.multiselect(
                    "Options levels",
                    list(_OPTION_WALL_OPTIONS),
                    default=[],
                    key="chart_option_walls",
                    placeholder="Options levels",
                    label_visibility="collapsed",
                )
            with _help_row(
                "Levels from the previous session's volume-by-price profile — "
                "yesterday's, or Friday's on a Monday — built from yfinance's "
                "1-minute bars of its regular hours, each minute's volume spread "
                "over its low-high.\n\n"
                "- **POC** (point of control) — the price that traded the most "
                "volume: the profile's tallest peak. A dash-dot line.\n"
                "- **Peaks** — the profile's other peaks: prices where volume "
                "piled up again, standing at least "
                f"{prior_profile.MIN_PROMINENCE:.0%} of the POC's height above "
                "the thinner stretch separating them from it. Dotted lines; "
                "often none or one, sometimes four.\n\n"
                "Fetched once per symbol and day. A level far outside today's "
                "range is a label in the chart's corner rather than a line.",
                icon_ratio=_HALF_WIDTH_ICON,
            ):
                prior_profile_selection = st.multiselect(
                    "Yesterday's profile",
                    list(_PRIOR_PROFILE_OPTIONS),
                    default=[],
                    key="chart_prior_profile",
                    placeholder="Yesterday's profile",
                    label_visibility="collapsed",
                )
            baseline_keys = list(VOLUME_BASELINE_WINDOWS)
            with _help_row(
                "What the volume panel compares today's bars against.\n\n"
                "- **Last trading week, mean + 1σ** (default) — a dark band behind "
                "the bars: for each bar's clock bucket, the mean + one standard "
                "deviation of its volume over the last five sessions, pooled with "
                "the buckets 5 minutes either side. Built from **the same source "
                "as the bar** — IEX bars against IEX history, SIP against SIP, "
                "yfinance against yfinance (Finnhub bars against SIP) — since IEX "
                "is only ~4% of the consolidated volume.\n"
                "- The other windows draw a dashed line at the window's mean "
                "volume per bar and a shaded backdrop at each clock minute's "
                "average, from yfinance's consolidated tape. \"This session\" "
                "has no backdrop, since its shape is the bars themselves.",
                icon_ratio=_HALF_WIDTH_ICON,
            ):
                volume_baseline_window = st.selectbox(
                    "Usual volume",
                    baseline_keys,
                    index=baseline_keys.index(DEFAULT_VOLUME_BASELINE),
                    format_func=lambda k: f"Usual volume: {VOLUME_BASELINE_WINDOWS[k]}",
                    key="chart_volume_baseline",
                    label_visibility="collapsed",
                )
            with _help_row(
                "Panels under the volume, one bar per chart bar, so they follow "
                "the timeframe (a bar a minute on 1Min, one per five minutes on "
                "5Min):\n\n"
                "- **Momentum** — the close minus the previous close, in dollars. "
                "On 1Min bars the dark band at ± is the mean + 1σ of the absolute "
                "one-minute move at that time of day over the last five sessions "
                "(±5 minutes pooled), measured once a day on ▶ Start. With the "
                "**GoodMoments** model prediction selected, the lime line is its "
                "edge, in percentage points on the right-hand axis, with its "
                "entry threshold. **GoodMoments5** shows the MU barrier probability "
                "in blue with its entry and exit thresholds.\n"
                "- **Momentum Δ** — this bar's momentum minus the previous bar's: "
                "above zero the move is speeding up (or a fall is easing), below "
                "zero it is slowing (or a fall is steepening). Its dark band is the "
                "same mean + 1σ, of the absolute Δ.\n"
                "- **Aggressiveness** — (value traded closer to the ask − value "
                "traded closer to the bid) ÷ value of every trade, from −1 "
                "(every dollar hit the bid) to +1 (every dollar lifted the "
                "offer). Each trade, price × size, is compared with the last "
                "quote before it; a trade at the midpoint counts only in the "
                "total, so the consolidated tape's many midpoint prints (dark "
                "pools) pull it towards zero. Auction crosses, late or "
                "out-of-sequence reports and average-price prints are left "
                "out. Trades and quotes come from Alpaca REST: the consolidated "
                f"tape (SIP) for minutes over {SIP_DELAY_MIN} minutes old, IEX "
                "for the ones since — paler bars, replaced by SIP as they age. "
                "The black shadow behind a SIP bar is what IEX had read for it. "
                "Regular session only. Fetched in the background only while the "
                "panel is shown — after a mid-day start a few minutes to fill "
                "the morning in, newest first — and kept per minute, across a "
                "reload or a restart too.\n"
                "- **Net gamma** — the options market's net dealer gamma, in $M "
                "per 1% move, at each bar's close. Green where dealers are long "
                "gamma — their hedging sells rallies and buys dips, damping moves "
                "— red where they are short and their hedging amplifies them. "
                "From the nearest expiry within 45 days (yfinance, refreshed "
                "every minute — the same chain as the Net Gamma card; the "
                "Put/Call Walls tab can sum several expiries). Each bar is priced "
                "once, at its close, with the chain the app had then, and keeps "
                "that value — across a reload or a restart too. Only the bar "
                "still forming moves. Bars that closed before the first chain "
                "arrived (a start mid-day) are priced with that first chain: open "
                "interest only changes overnight, so it is re-priced at their "
                "closes, holding its implied volatility. Options levels → Gamma "
                "flip draws the price where the colour changes.\n\n"
                "On both momentum panels the semitransparent blue line is the same "
                "measure averaged per bar over the look-back the selected agent "
                "decides on — Apple Trader's momentum confirmation period or an "
                "LLM agent's armed momentum tactic — and over 5 minutes when it "
                "reads no momentum. Momentum is regular session only, and each "
                "day starts fresh. Each panel adds to the chart's height; the "
                "candles keep theirs.",
                icon_ratio=_HALF_WIDTH_ICON,
            ):
                panel_selection = st.multiselect(
                    "Panels",
                    list(_CHART_PANELS),
                    default=list(_DEFAULT_CHART_PANELS),
                    key="chart_panels",
                    placeholder="Panels",
                    label_visibility="collapsed",
                )
            show_momentum = "Momentum" in panel_selection
            show_momentum_change = "Momentum Δ" in panel_selection
            show_aggressiveness = "Aggressiveness" in panel_selection
            show_net_gamma = "Net gamma" in panel_selection

        st.markdown("**Price Profile Fit**")
        with _help_row(
            "- **Gaussian / Cauchy mixture** — fits a mixture to the "
            "volume-at-price profile. Both can be drawn at once; **Components** "
            "sets how many.\n"
            "- **ML predicted profile** — where today's volume is predicted to "
            "trade (LevelsML density model: per-quantile LightGBM at the open, "
            "from daily-bar features). Needs the trained pack in ../Models and "
            "daily bars.\n"
            "- **Fibonacci levels** — retracement lines across the session's "
            "high-low range, drawn on the candles."
        ):
            profile_selection = st.multiselect(
                "Price profile fit",
                list(_PROFILE_FIT_OPTIONS),
                default=[],
                key="chart_profile_fit",
                placeholder="None",
                label_visibility="collapsed",
            )
        mixture_dists = [
            _PROFILE_FIT_OPTIONS[o] for o in profile_selection
            if _PROFILE_FIT_OPTIONS[o] in ("gaussian", "cauchy")
        ]
        show_fib = "Fibonacci levels" in profile_selection
        show_predicted = "ML predicted profile" in profile_selection
        max_components = 0
        fit_target_choice = "Live volume"
        if mixture_dists:
            max_components = st.slider(
                "Components", min_value=1, max_value=5, value=1,
                key="chart_mixture_components",
            )
            if show_predicted:
                fit_target_choice = st.selectbox(
                    "Fit to",
                    ["Live volume", "Predicted profile"],
                    index=0,
                    key="chart_mixture_fit_target",
                    help="Which profile the mixture is fitted to.",
                )

        overlay_keys = _model_overlay_controls(state)
        patterns = _candle_pattern_controls()

        backfill_clicked = st.button(
            "⟲ Backfill missing bars",
            disabled=not (state.symbols and state.api_key) or replay.is_replay(state),
            help="Re-fetch each symbol's session bars via REST and merge any that the "
            "stream missed, e.g. while it was stopped. Bars older than 15 minutes come "
            "from yfinance (regular session) or the history feed (pre/post-market); "
            "younger ones from IEX, replaced once they are 15 minutes old. The minute "
            "in progress is left to the live stream.",
        )
        if backfill_clicked:
            with st.spinner("Backfilling…"):
                notes = []
                for sym_state in state.iter_symbol_states():
                    try:
                        added, source = backfill_bars(
                            sym_state.symbol, state.api_key, state.api_secret,
                            state.history_feed_resolved or state.history_feed,
                            sym_state, state.timeframe,
                        )
                    except Exception as exc:
                        st.error(f"Backfill failed for {sym_state.symbol}: {exc}")
                    else:
                        notes.append(
                            f"{sym_state.symbol}: {added} bar(s) via {source}"
                            if added else f"{sym_state.symbol}: no missing bars"
                        )
                if notes:
                    st.caption(" · ".join(notes))

    state.ma_periods = _parse_ma_periods(vwma_selection)
    state.show_7d_avg, state.show_28d_avg, state.show_1y_avg = _parse_avg_flags(avg_selection)
    state.show_candle_body = show_candle_body
    state.show_percentile_body = show_percentile_body
    state.show_whiskers = show_whiskers
    state.show_momentum = show_momentum
    state.show_momentum_change = show_momentum_change
    state.show_aggressiveness = show_aggressiveness
    state.show_net_gamma = show_net_gamma
    state.show_pre_market = show_pre_market
    state.chart_window_min = window_min if isinstance(window_min, int) else 0
    state.chart_window_buy = window_min if isinstance(window_min, str) else ""
    state.volume_baseline_window = volume_baseline_window
    state.fill_gaps = fill_gaps
    state.vwap_style = "dot" if show_vwap else "hide"
    state.show_fib = show_fib
    state.option_walls = [_OPTION_WALL_OPTIONS[o] for o in wall_selection]
    state.prior_profile = [_PRIOR_PROFILE_OPTIONS[o] for o in prior_profile_selection]
    state.mixture_distribution = mixture_dists
    state.mixture_max_components = max_components
    state.show_predicted_profile = show_predicted
    state.mixture_fit_target = (
        "predicted"
        if show_predicted and fit_target_choice == "Predicted profile"
        else "live"
    )
    state.model_overlay_keys = overlay_keys
    state.candle_pattern_keys = patterns["keys"]
    state.fvg_min_size = patterns["fvg_min_size"]
    state.fvg_hide_filled = patterns["fvg_hide_filled"]
    state.stall_approach = patterns["stall_approach"]
    state.stall_min_volume = patterns["stall_min_volume"]
    state.zone_min_bars = patterns["zone_min_bars"]
    state.zone_width = patterns["zone_width"]



# Chart Settings → Show: minutes back from the newest bar, 0 for the whole
# session (`build_chart`'s `window_minutes`), or which of the day's buys the
# view starts at (`_buy_time`, `build_chart`'s `view_from`).
_CHART_WINDOWS = {
    0: "Whole session", 60: "Last hour", 120: "Last 2 hours",
    "first": "Since first buy", "last": "Since most recent buy",
}

# `_help_row`'s icon column inside one of Chart Settings' two half-width columns.
_HALF_WIDTH_ICON = 0.16


def _help_row(help_text: str, icon_ratio: float = 0.08):
    """A column for a label-less widget, with its help icon to its right.

    A widget whose label is collapsed loses its own help icon along with the
    label, so the icon goes in a narrow column of its own beside it. Use as
    `with _help_row("..."):` around the widget. The icon column needs ~30px or
    the icon wraps below the widget's middle, so a row inside a half-width
    column passes a larger `icon_ratio` than a full-width one.
    """
    field, icon = st.columns([1, icon_ratio], gap="small", vertical_alignment="center")
    with icon:
        # A zero-width body: anything visible wraps the icon onto a second
        # line in a column this narrow, dropping it below the widget's middle.
        st.markdown("\u200b", help=help_text)
    return field


# Options levels multiselect: option label -> key in `_live_option_walls`.
_OPTION_WALL_OPTIONS = {"Call wall": "call_wall", "Put wall": "put_wall", "Gamma flip": "gamma_flip"}

# Yesterday's profile multiselect: option label -> part of `_live_prior_profile`.
_PRIOR_PROFILE_OPTIONS = {"POC": "poc", "Peaks": "peaks"}


def _live_prior_profile(sym_state: SymbolState, bars: "list[dict]", parts: "list[str]") -> "dict | None":
    """The previous session's selected profile levels ({"poc": ..., "peaks":
    [...]}) for the symbol's chart, or None when none are selected or the
    profile hasn't been fetched yet (`prior_profile.levels` starts that)."""
    if not parts:
        return None
    levels = prior_profile.levels(
        sym_state.symbol, prior_profile.chart_day(bars), sym_state.daily_bars
    )
    if not levels:
        return None
    return {
        "poc": levels["poc"] if "poc" in parts else None,
        "peaks": levels["peaks"] if "peaks" in parts else [],
    }


# The background chain refresh lives with the net gamma it prices, so Apple
# Trader's negative-gamma rule can keep the chain fresh with no page open.
_refresh_option_chain = gamma_history.refresh_chain


def _live_option_walls(sym_state: SymbolState, keys: "list[str]") -> "dict | None":
    """The selected levels ({"call_wall": ..., "put_wall": ..., "gamma_flip":
    ...}) from the symbol's latest options chain, or None when none are
    selected or no chain has arrived yet. Also kicks off a refresh of that chain.

    The flip is `options.gamma_flip` nearest the last trade -- where the net
    gamma panel changes colour -- not the walls analysis' own `gamma_flip`."""
    if not keys:
        return None
    _refresh_option_chain(sym_state)
    with sym_state.lock:
        data = sym_state.options_chain
        last_price = sym_state.last_price
    if not data or not data.get("strikes"):
        return None
    analysis = get_put_call_walls_and_gamma(
        strikes=data["strikes"],
        calls_oi=data["calls_oi"],
        puts_oi=data["puts_oi"],
        calls_gamma_exposure=data["calls_gamma_exposure"],
        puts_gamma_exposure=data["puts_gamma_exposure"],
        spot=data["spot"],
    )
    levels = {k: analysis.get(k) for k in keys}
    if "gamma_flip" in levels:
        levels["gamma_flip"] = gamma_flip(data, near=last_price)
    return levels


# Price Profile Fit multiselect: option label -> mixture distribution, or
# "predicted" for the ML profile curve, or "fib" for the Fibonacci levels.
_PROFILE_FIT_OPTIONS = {
    "Gaussian mixture": "gaussian",
    "Cauchy mixture": "cauchy",
    "ML predicted profile": "predicted",
    "Fibonacci levels": "fib",
}


def _model_overlay_controls(state: AppState) -> "list[str]":
    """Which model predictions the price chart draws.

    Offered per the symbols being streamed rather than globally: the day-range
    model was fitted on a fixed set of tickers, and an overlay no chart here
    could show is a checkbox that does nothing. The profile model claims to
    transfer, so it is always on the list.

    The widget is driven by `key=` alone rather than by `default=`. A default
    that changes with the selection re-creates the widget on the next run and
    loses it, and the streamed symbols can change under a stored selection --
    so the session value is seeded once and then pruned to what is still on
    offer.
    """
    available: list[str] = []
    for sym in state.symbols or []:
        for key in model_overlays.keys_for(sym):
            if key not in available:
                available.append(key)
    if not available:
        available = model_overlays.keys()

    stored = [k for k in st.session_state.get("model_overlay_keys", []) if k in available]
    st.session_state["model_overlay_keys"] = stored

    st.markdown("**Model Predictions**")
    with _help_row(_model_overlay_help(available)):
        selected = st.multiselect(
            "Model predictions",
            available,
            format_func=model_overlays.name,
            key="model_overlay_keys",
            placeholder="None",
            label_visibility="collapsed",
        )
    return selected


def _model_overlay_help(keys: "list[str]") -> str:
    """The Model Predictions help: every model on offer with its catalogue
    summary, so the hover is the one place that says what each draws."""
    lines = [
        "Draws what the trained models predict for this session. Price ranges are "
        "horizontal lines, in the candles and in the profile beside them."
    ]
    for key in keys:
        overlay = model_overlays.get(key)
        if overlay:
            lines.append(f"- **{overlay.name}** — {overlay.summary}")
    return "\n".join(lines)


def _candle_pattern_controls() -> dict:
    """Which candle patterns the price chart draws, and their settings.

    Returns `{"keys", "fvg_min_size", "fvg_hide_filled", "stall_approach",
    "stall_min_volume", "zone_min_bars", "zone_width"}`. A pattern's settings
    only show once it is selected; the defaults stand otherwise.
    """
    st.markdown("**Candle Patterns**")
    with _help_row(
        "Shapes read off the tape itself — no model, no forecast.\n"
        "- **Fair Value Gap (FVG)** — three candles where candle 1's wick and "
        "candle 3's wick don't overlap. The gap between them is boxed from "
        "candle 1: green for a gap up, red for a gap down, running right until "
        "price trades through it, then faded. Hover a box's left edge for its "
        "range and when it formed and filled. Regular session only.\n"
        "- **Volume-node stall** — price ran into a price where a lot of volume "
        "had already traded today (the POC or a peak of the profile before the "
        "move), and its average momentum over the agent line's look-back fell "
        "to about zero (inside Apple Trader's neutral band). Orange ▼ where a "
        "rise stalled under resistance, blue ▲ where a fall stalled on support; "
        "the dashed line at the node runs until price closes through it. On "
        "267 stored sessions it did not reliably predict a turn: a visual cue, "
        "not a signal.\n"
        "- **Stall-zone levels** — stretches where price sat in a narrow band "
        "(every close within a few typical minute moves) for a while, boxed, with "
        "a solid line at the price that traded the most volume inside the box: "
        "that stretch's own price-profile peak. Orange when price left below it "
        "(resistance overhead), blue when it left above (support), grey while "
        "price is still inside. The line runs until price closes through it."
    ):
        selected = st.multiselect(
            "Candle patterns",
            candle_patterns.keys(),
            format_func=candle_patterns.label,
            key="candle_pattern_keys",
            placeholder="None",
            label_visibility="collapsed",
        )
    min_size = candle_patterns.DEFAULT_FVG_MIN_SIZE
    hide_filled = False
    approach = candle_patterns.DEFAULT_STALL_APPROACH
    min_volume = candle_patterns.DEFAULT_STALL_MIN_VOLUME
    zone_bars = candle_patterns.DEFAULT_ZONE_MIN_BARS
    zone_width = candle_patterns.DEFAULT_ZONE_WIDTH
    if candle_patterns.FVG_KEY in selected:
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        with c1:
            min_size = st.slider(
                "Min FVG size (× avg bar range)",
                min_value=0.0, max_value=2.0, step=0.25,
                value=candle_patterns.DEFAULT_FVG_MIN_SIZE,
                key="fvg_min_size",
                help="Drops gaps narrower than this many times the average "
                "high-low range of the 14 bars before them. 1-minute bars leave "
                "100+ tiny gaps a session, most filled within a few bars; 0 "
                "draws every one.",
            )
        with c2:
            hide_filled = st.checkbox(
                "Hide filled gaps",
                key="fvg_hide_filled",
                help="Only draw gaps price has not yet traded through.",
            )
    if candle_patterns.STALL_KEY in selected:
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        with c1:
            approach = st.slider(
                "Stall approach (× minute move)",
                min_value=0.25, max_value=2.0, step=0.25,
                value=candle_patterns.DEFAULT_STALL_APPROACH,
                key="stall_approach",
                help="How fast price must have been moving into the node: its "
                "average momentum over the look-back before the stall, in "
                "typical minute moves (last week's mean |1-minute move|). On "
                "stored sessions, with a 5-bar look-back: 1.0 marks about one "
                "stall every two sessions, 0.5 about two a session, 0.25 about "
                "five.",
            )
        with c2:
            min_volume = st.slider(
                "Min stall volume (× before)",
                min_value=0.0, max_value=2.0, step=0.25,
                value=candle_patterns.DEFAULT_STALL_MIN_VOLUME,
                key="stall_min_volume",
                help="Only mark a stall whose bars average at least this many "
                "times the volume of the 30 bars before the move: heavy "
                "trading with no progress. 0 turns the check off. On stored "
                "sessions it made a turn less likely, not more.",
            )
    if candle_patterns.ZONE_KEY in selected:
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        with c1:
            zone_bars = st.slider(
                "Min zone length (bars)",
                min_value=5, max_value=60, step=5,
                value=candle_patterns.DEFAULT_ZONE_MIN_BARS,
                key="zone_min_bars",
                help="The fewest bars a stretch must stay in its band to count "
                "as a zone. On stored sessions, with a 3× band: 15 bars give "
                "about seven zones a session, 20 about four, 30 about one.",
            )
        with c2:
            zone_width = st.slider(
                "Max zone band (× minute move)",
                min_value=1.0, max_value=8.0, step=0.5,
                value=candle_patterns.DEFAULT_ZONE_WIDTH,
                key="zone_width",
                help="How far apart a zone's closes may be, in typical minute "
                "moves (last week's mean |1-minute move|). Narrower means "
                "fewer, tighter zones.",
            )
    return {
        "keys": selected,
        "fvg_min_size": float(min_size),
        "fvg_hide_filled": bool(hide_filled),
        "stall_approach": float(approach),
        "stall_min_volume": float(min_volume),
        "zone_min_bars": int(zone_bars),
        "zone_width": float(zone_width),
    }


def _live_candle_patterns(state: AppState, sym_state, bars: "list[dict]") -> "list[dict]":
    """The selected candle patterns over one symbol's live bars. The stall
    reads momentum over the agent line's look-back and, on 1-minute bars,
    against last week's typical minute move; on coarser bars, or before that
    is measured, against the session's own. Stall zones size their band by
    the same move."""
    one_minute = TF_MINUTES.get(getattr(state, "timeframe", "1Min"), 1) == 1
    return candle_patterns.compute(
        state.candle_pattern_keys, bars,
        min_size=state.fvg_min_size, hide_filled=state.fvg_hide_filled,
        stall_bars=_agent_momentum(state, sym_state)[0],
        minute_move=sym_state.abs_mean_minute_momentum if one_minute else None,
        # getattr: an AppState kept across a code save predates these.
        stall_approach=getattr(state, "stall_approach", candle_patterns.DEFAULT_STALL_APPROACH),
        stall_min_volume=getattr(state, "stall_min_volume", candle_patterns.DEFAULT_STALL_MIN_VOLUME),
        zone_min_bars=getattr(state, "zone_min_bars", candle_patterns.DEFAULT_ZONE_MIN_BARS),
        zone_width=getattr(state, "zone_width", candle_patterns.DEFAULT_ZONE_WIDTH),
    )


def _news_model_credentials(state: AppState) -> "tuple[str, str, str]":
    """Alpaca key, secret and bar feed for the news-impact model's bar fetches."""
    return (
        state.api_key or os.getenv("ALPACA_API_KEY", ""),
        state.api_secret or os.getenv("ALPACA_SECRET", ""),
        state.history_feed_resolved or state.history_feed,
    )


def _refresh_model_impacts(state: AppState) -> None:
    """Keep model-scored symbols' badges current; drop them where the model is off.

    Runs on every news-panel poll. A refresh only starts when some article has
    no settled verdict (a new one from the stream, or one waiting for its
    bars), and it runs on a background thread: the first one of the day
    downloads weeks of minute bars.
    """
    key, secret, feed = _news_model_credentials(state)
    for sym_state in state.iter_symbol_states():
        if not sym_state.news:
            continue
        if newsimpact_model.uses_model(sym_state.symbol, state.news_impact_method):
            newsimpact_model.launch_refresh(sym_state, key, secret, feed)
        else:
            newsimpact_model.clear_model_impacts(sym_state)


def _news_analysis_controls(symbols: list[str]) -> None:
    state = _get_state()
    methods = list(newsimpact_model.IMPACT_METHODS)
    method = st.selectbox(
        "Impact estimate",
        methods,
        index=methods.index(state.news_impact_method) if state.news_impact_method in methods else 0,
        format_func=newsimpact_model.IMPACT_METHODS.get,
        key="news_impact_method_select",
        help=(
            "The news-impact model reads the price's momentum over the 15 minutes before an "
            "intraday release and estimates the momentum state over the 15 minutes after it; "
            "it does not read the article's text. Releases outside regular hours (or in the "
            "first 15 minutes) stay unknown. It is used for symbols that have their own model "
            "and scores new articles automatically; every other symbol uses the LLM."
        ),
    )
    state.news_impact_method = method
    states = [s for s in state.iter_symbol_states() if s.symbol in symbols] or list(
        state.iter_symbol_states()
    )
    model_states = [s for s in states if newsimpact_model.uses_model(s.symbol, method)]
    llm_states = [s for s in states if s not in model_states]
    if model_states:
        caption = f"Model: {', '.join(s.symbol for s in model_states)}"
        if llm_states:
            caption += f" · LLM: {', '.join(s.symbol for s in llm_states)}"
        st.caption(caption)
        for sym_state in model_states:
            if sym_state.news_impact_error:
                st.caption(f"⚠️ News-impact model for {sym_state.symbol}: {sym_state.news_impact_error}")

    provider = state.news_llm_provider
    llm_key = ""
    env_var = ENV_KEYS[provider]
    if llm_states or not states:
        provider = st.selectbox(
            "Provider",
            PROVIDERS,
            index=PROVIDERS.index(state.news_llm_provider),
            key="news_llm_provider_select",
            help=f"Model used: {', '.join(f'{p}={m}' for p, m in DEFAULT_NEWS_MODELS.items())}",
        )
        state.news_llm_provider = provider
        env_var = ENV_KEYS[provider]
        llm_key = os.getenv(env_var, "")
        if not llm_key:
            st.caption(f"⚠️ {env_var} is not set.")

    analyze_clicked = st.button("🔍 Analyze News", key="news_analyze_btn")
    if analyze_clicked:
        if not any(s.news for s in states):
            st.warning("No news loaded yet. Start the Live stream for the symbols first.")
            return
        key, secret, feed = _news_model_credentials(state)
        for sym_state in model_states:
            if sym_state.news:
                newsimpact_model.launch_refresh(sym_state, key, secret, feed, force=True)
        llm_targets = [s for s in llm_states if s.news]
        if llm_targets and not llm_key:
            st.error(f"{env_var} is not set; news analysis needs an LLM key.")
        elif llm_targets:
            with st.spinner("Scoring news impact…"):
                for sym_state in llm_targets:
                    try:
                        impacts = score_news_impacts(
                            sym_state.symbol, sym_state.news, provider, llm_key
                        )
                    except Exception as exc:
                        st.error(f"News impact scoring failed for {sym_state.symbol}: {exc}")
                        continue
                    with sym_state.lock:
                        sym_state.news_impacts = impacts
                        sym_state.news_impact_details = {}


@st.fragment(run_every=CHART_POLL_SEC)
def _news_panel(symbols: list[str]) -> None:
    state = _get_state()
    if state.news_status not in ("Idle", state.status):
        st.caption(f"News: {state.news_status}")
    _refresh_model_impacts(state)
    _news_analysis_controls(symbols)
    # The impact method and provider are drawn in this fragment, whose reruns
    # skip the full run's save.
    last_setup.remember()
    rendered = False
    for sym_state in state.iter_symbol_states():
        st.html(
            _news_html(
                sym_state.news,
                sym_state.symbol,
                sym_state.news_impacts,
                sym_state.news_impact_details,
            )
        )
        rendered = True
    if not rendered:
        st.info("Start the Live stream to load news for your symbols.")


# The symbols `_live_panel` last laid out a quote and a chart for.
_LIVE_SYMBOLS_KEY = "_live_panel_symbols"


def _live_symbols() -> "list[str]":
    return [sym_state.symbol for sym_state in _get_state().iter_symbol_states()]


def _live_panel() -> None:
    """The chart settings, then every symbol's quote right above its own
    chart. Two fragments a symbol, since the quote polls every POLL_SEC and
    the chart every CHART_POLL_SEC."""
    _live_chart_controls()
    symbols = _live_symbols()
    st.session_state[_LIVE_SYMBOLS_KEY] = symbols
    st.session_state[_CHART_FRAGMENT_KEY] = {
        sym: fid for sym, fid in _chart_fragment_ids().items() if sym in symbols
    }
    if not symbols:
        st.plotly_chart(empty_chart(), width='stretch', key="live_chart_empty")
        return
    for symbol in symbols:
        _price_ticker(symbol)
        _chart_panel(symbol)


@st.fragment(run_every=CHART_POLL_SEC)
def _technical_analysis_panel(symbols: list[str]) -> None:
    """Visualizes the three human-readable reads from `technical_analysis` for
    each symbol: the daily trend regime, intraday momentum, and (once, shared)
    the broad market environment."""
    state = _get_state()

    states = [s for s in state.iter_symbol_states() if s.symbol in symbols] or list(
        state.iter_symbol_states()
    )
    states = [s for s in states if s.bars]
    if not states:
        st.info("Start the Live stream for your symbols first so there's data to analyze.")
        return

    # The broad-market read is symbol-independent -- compute it once.
    try:
        market_series = market_indicators_nowait()
        market = (
            analyze_market(market_series.get("vix"), market_series.get("spy"), market_series.get("vix3m"))
            if market_series is not None
            else {"note": "Market indicators are still loading."}
        )
    except Exception as exc:
        market = {"note": f"market indicators unavailable: {exc}"}

    for sym_state in states:
        sym = sym_state.symbol
        with sym_state.lock:
            bars = list(sym_state.bars)
        daily_bars = sym_state.daily_bars

        st.subheader(sym)
        trend = analyze_trend(daily_bars if daily_bars else bars)
        intraday = analyze_intraday(bars)

        st.plotly_chart(
            build_analysis_gauges(trend, intraday, market),
            width='stretch',
            key=f"analysis_gauges_{sym}",
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**📈 Trend (daily)**")
            if "note" in trend:
                st.caption(trend["note"])
            else:
                st.metric(
                    "Regime",
                    f"{trend['regime'].capitalize()} ({trend['trend_strength']})",
                    f"{trend['pct_change_over_period']:+.1f}%",
                )
                st.caption(trend["summary"])
        with c2:
            st.markdown("**⚡ Intraday Momentum**")
            if "note" in intraday:
                st.caption(intraday["note"])
            else:
                st.metric("Window change", f"{intraday['pct_change_in_window']:+.2f}%", intraday["momentum_pattern"])
                st.caption(intraday["summary"])
        with c3:
            st.markdown("**🌍 Market Environment**")
            if "note" in market:
                st.caption(market["note"])
            else:
                st.metric("Risk environment", market["risk_environment"].capitalize(), f"score {market['risk_score']:+d}")
                st.caption(market["summary"])
                for insight in market.get("insights", []):
                    st.markdown(f"- {insight}")
        st.divider()


def _with_wall_snapshot(history: list[dict], call_wall: float, put_wall: float) -> list[dict]:
    """`history` with a {call_wall, put_wall} snapshot appended if it differs from the
    last one, so a trend read (rising/falling walls) reflects real shifts, not poll noise."""
    last = history[-1] if history else None
    if last is not None and last.get("call_wall") == call_wall and last.get("put_wall") == put_wall:
        return history
    snapshot = {"ts": pd.Timestamp.now(tz="UTC").isoformat(), "call_wall": call_wall, "put_wall": put_wall}
    return [*history, snapshot][-OPTIONS_WALL_HISTORY_MAXLEN:]


def _record_wall_snapshot(sym_state: SymbolState, call_wall: float, put_wall: float) -> list[dict]:
    """Add a snapshot to the agent's walls history (`_with_wall_snapshot`)."""
    with sym_state.lock:
        sym_state.options_wall_history = _with_wall_snapshot(
            list(sym_state.options_wall_history), call_wall, put_wall
        )
        return sym_state.options_wall_history


# The Put/Call Walls tab's own reads, process-wide like the chain caches: the
# last chain fetched per (symbol, expiry window), and the wall snapshots per
# (symbol, window, first, last expiry date), so a trend never spans two sets
# of expiries. Kept off SymbolState so the tab works on states built before a
# code save (see `as_config` in apple_trader). The agent and the live chart
# read only the nearest-expiry `SymbolState.options_chain`.
_walls_window_lock = threading.Lock()
_walls_window_chains: dict[tuple, dict] = {}
_walls_window_history: dict[tuple, list[dict]] = {}
# The tab's downloads, one symbol and window at a time, off the page's thread:
# a chain is a request per expiry, and Yahoo can take its time over each. The
# tab waits this long for them, then draws what it has; a failure is not asked
# again sooner than the retry.
_WALLS_WAIT_SEC = 0.5
_WALLS_RETRY_SEC = 60.0
_walls_jobs = BackgroundJobs("option-walls-tab")
# The fragment's id and the job counter it last drew, for `_walls_news`.
_WALLS_FRAGMENT_KEY = "_walls_fragment_id"
_WALLS_DRAWN_KEY = "_walls_drawn_seq"


def _walls_analysis(data: dict, history: "list[dict] | None" = None) -> dict:
    return get_put_call_walls_and_gamma(
        strikes=data["strikes"],
        calls_oi=data["calls_oi"],
        puts_oi=data["puts_oi"],
        calls_gamma_exposure=data["calls_gamma_exposure"],
        puts_gamma_exposure=data["puts_gamma_exposure"],
        spot=data["spot"],
        wall_history=history,
    )


def _walls_news() -> "list[str]":
    """The walls tab's fragment, when a download finished after it was drawn."""
    fragment_id = st.session_state.get(_WALLS_FRAGMENT_KEY)
    if fragment_id and st.session_state.get(_WALLS_DRAWN_KEY) != _walls_jobs.seq():
        return [fragment_id]
    return []


def _fetch_walls(
    sym: str, sym_state: "SymbolState | None", window: str, spot: "float | None", key: tuple
) -> None:
    """One symbol's downloads for the tab, on `_walls_jobs`' thread: the agent's
    nearest-expiry chain, then the chosen window's. A failed window raises, for
    the tab to read off the job; the last good chain stays."""
    _refresh_agent_walls(sym, sym_state, spot)
    data = fetch_options_window_data(sym, window, spot=spot)
    with _walls_window_lock:
        _walls_window_chains[key] = data


def _refresh_agent_walls(sym: str, sym_state: "SymbolState | None", spot: "float | None") -> None:
    """Keep the agent's walls read current whatever expiries the tab shows: the
    nearest-expiry chain stored on the symbol (what get_put_call_walls, the live
    chart's options levels and its net gamma panel read) and a snapshot of its
    walls for the tool's trend. A failed fetch is logged by `fetch_option_chain`
    and keeps the last chain."""
    if sym_state is None:
        return
    try:
        data = fetch_options_walls_data(sym, spot=spot)
    except Exception:
        return
    with sym_state.lock:
        sym_state.options_chain = data
    if data.get("strikes"):
        analysis = _walls_analysis(data)
        _record_wall_snapshot(sym_state, analysis["call_wall"], analysis["put_wall"])


@st.fragment(run_every=OPTIONS_POLL_SEC)
def _options_walls_panel(symbols: list[str]) -> None:
    """Independently fetches/refreshes each symbol's options chain (cached, on its
    own poll loop -- never triggered by the agent) and renders the Call Wall /
    Put Wall / gamma read of every expiry the "Expiring" choice takes in. The
    agent's get_put_call_walls tool only reads the nearest-expiry chain this (or
    the live chart) last stored on the SymbolState."""
    state = _get_state()
    if replay.is_replay(state):
        st.info(
            "🎬 Not available in a replay: the options chain has no point-in-time history, and "
            "today's chain drawn over a past session would be a made-up read. The "
            "replaying agent's walls tool says \"no data\", as in a SimLab run."
        )
        return
    if not symbols:
        st.plotly_chart(empty_chart("Enter symbols in the sidebar"), width='stretch')
        return

    window = st.radio(
        "Expiring",
        list(EXPIRY_WINDOWS),
        format_func=EXPIRY_WINDOWS.get,
        horizontal=True,
        key="walls_expiry_window",
        help=(
            "Which options the walls and gamma are read from, summed per strike: "
            "every expiry from today's (after the close, the next weekday's) up to "
            "tomorrow's (Monday's from a Friday), this Friday's, or the month's "
            "last. Each expiry's gamma is priced at its own time to expiry.\n\n"
            "The agent's walls tool, the live chart's options levels and its net "
            "gamma panel keep reading the nearest expiry."
        ),
    )
    first, last = expiry_window(window)

    st.session_state[_WALLS_FRAGMENT_KEY] = _running_fragment_id()
    jobs = {}
    for sym in symbols:
        sym_state = state.sym(sym)
        live_spot = None
        if sym_state is not None:
            with sym_state.lock:
                live_spot = sym_state.last_price
        key = (sym, window, first, last)
        jobs[sym] = _walls_jobs.submit(
            key,
            key,
            lambda sym=sym, sym_state=sym_state, spot=live_spot, key=key: _fetch_walls(
                sym, sym_state, window, spot, key
            ),
            retry_after=_WALLS_RETRY_SEC,
        )
    deadline = time.monotonic() + _WALLS_WAIT_SEC
    for job in jobs.values():
        job.done.wait(max(0.0, deadline - time.monotonic()))
    st.session_state[_WALLS_DRAWN_KEY] = _walls_jobs.seq()

    for sym in symbols:
        st.subheader(sym)
        history_key = (sym, window, first, last)
        finished = _walls_jobs.latest(history_key)
        error = finished.error if finished is not None else None
        fresh = finished is not None and error is None
        if isinstance(error, NoExpiryInWindow):
            st.info(str(error))
            st.divider()
            continue
        with _walls_window_lock:
            data = _walls_window_chains.get(history_key)
        if not data:
            if error is not None:
                st.error(f"Failed to fetch options chain for {sym}: {error}")
            else:
                st.caption(f"Loading the {sym} options chain…")
            continue
        if error is not None:
            st.warning(f"Using last successful options fetch for {sym} -- refresh failed: {error}")

        with _walls_window_lock:
            prior_history = list(_walls_window_history.get(history_key, []))
        analysis = _walls_analysis(data, prior_history)
        if fresh:
            with _walls_window_lock:
                _walls_window_history[history_key] = _with_wall_snapshot(
                    prior_history, analysis["call_wall"], analysis["put_wall"]
                )

        expiries = data.get("expiries") or [data["expiry"]]
        st.caption(
            f"{'Expiry' if len(expiries) == 1 else 'Expiries'} {', '.join(expiries)} "
            f"· fetched {data['fetched_at']}"
        )
        fig = build_gamma_chart(data, analysis, sym)
        st.plotly_chart(fig, width='stretch', key=f"gamma_chart_{sym}")

        c1, c2, c3 = st.columns(3)
        c1.metric("Call Wall (resistance)", f"${analysis['call_wall']:.2f}", analysis["call_wall_trend"] or "")
        c2.metric("Put Wall (support)", f"${analysis['put_wall']:.2f}", analysis["put_wall_trend"] or "")
        c3.metric("Net gamma regime", analysis["gamma_regime"].split(" ")[0].capitalize())

        st.caption(analysis["summary"])
        for insight in analysis["insights"]:
            st.markdown(f"- {insight}")
        st.divider()
    last_setup.remember()


def _agent_entry_author(entry: dict) -> str:
    """"Momentum Trader: " for a line its agent's run wrote, "" otherwise -- a
    line from before agents were stamped, a manual sell-all, or a personality
    that no longer exists (no guessing a name for it)."""
    key = entry.get("agent")
    if key in _NON_LLM_AGENTS or key in AGENT_PERSONALITIES:
        # The name alone: "Apple Trader", not the picker's "(rule-based, no LLM)".
        return f"{_personality_label(key).split(' (')[0]}: "
    return ""


def _agent_entry_style(entry: dict) -> tuple[str, str, str]:
    """Return (icon, accent_color, label) for an agent log entry."""
    etype = entry.get("type")
    symbol = entry.get("symbol")
    suffix = f" {symbol}" if symbol else ""
    who = _agent_entry_author(entry)
    if etype == "decision":
        action = entry.get("action")
        if action == "buy":
            return "🟢", PALETTE["up"], f"{who}BUY{suffix}"
        if action == "sell":
            return "🔴", PALETTE["down"], f"{who}SELL{suffix}"
        if action == "alert":
            return "⏰", PALETTE["accent"], "ALERT"
        return "💤", PALETTE["muted"], "SLEEP"
    if etype == "tactics_set":
        if entry.get("cancelled") is not None:
            return "🎯", PALETTE["muted"], f"TACTICS CANCELLED{suffix}"
        return "🎯", PALETTE["orange"], f"TACTICS SET{suffix}"
    if etype == "tactics_execution":
        action = entry.get("action")
        if action == "buy":
            return "🎯", PALETTE["up"], f"TACTICS → BUY{suffix}"
        if action == "sell":
            return "🎯", PALETTE["down"], f"TACTICS → SELL{suffix}"
        return "🎯", PALETTE["orange"], f"TACTICS{suffix}"
    if etype == "regime_select":
        return "🤖", PALETTE["orange"], "REGIME → STRATEGY"
    if etype == "stand_down":
        return "🛑", PALETTE["orange"], "STAND DOWN"
    if etype == "tool_call":
        return "🛠️", PALETTE["accent"], str(entry.get("name", "tool"))
    if etype == "analysis":
        return "🧠", PALETTE["text"], f"{who}analysis"
    if etype == "cycle_start":
        return "🔄", PALETTE["accent"], "cycle start"
    if etype == "news_alert":
        return "📰", PALETTE["accent"], "NEWS ALERT"
    if etype == "error":
        return "⚠️", PALETTE["down"], "error"
    return "ℹ️", PALETTE["muted"], "status"


def _kv_row_html(data: dict) -> str:
    """Render a tool call's args/result dict as compact monospace key=value
    chips instead of a raw (and often mid-token truncated) JSON blob."""
    pairs = " &nbsp;·&nbsp; ".join(
        f"<span style='color:{PALETTE['muted']}'>{html.escape(k)}</span>="
        f"<span>{html.escape(v)}</span>"
        for k, v in format_tool_kv(data)
    )
    return f"<span style='font-family:monospace;font-size:11px'>{pairs}</span>"


def _agent_entry_body(entry: dict) -> str:
    etype = entry.get("type")
    if etype == "decision":
        price = entry.get("price")
        price_str = f"${price:,.4f}" if price is not None else "—"
        qty = entry.get("quantity") or 0
        regime = html.escape(str(entry.get("regime", "unknown")))
        reasoning = html.escape(entry.get("reasoning", ""))
        extra = ""
        if entry.get("action") == "alert" and entry.get("alerts"):
            levels = " or ".join(
                f"<b>{html.escape(format_alert(a))}</b>" for a in entry["alerts"]
            )
            extra = f" · Wake when {levels}"
        wake = entry.get("wake_in_minutes")
        if isinstance(wake, int):
            extra += f" · Check in after <b>{wake} min</b>"
        checkpoints = entry.get("checkpoints") or []
        if checkpoints:
            levels = " or ".join(f"<b>{html.escape(format_alert(a))}</b>" for a in checkpoints)
            extra += f" · +1R checkpoint {levels}"
        stand_aside = entry.get("stand_aside")
        evidence_html = ""
        if isinstance(stand_aside, dict) and stand_aside.get("reason"):
            reason = html.escape(str(stand_aside["reason"]).replace("_", " "))
            extra += f" · Stand aside: <b>{reason}</b>"
            evidence = " · ".join(
                f"{k}={v}" for k, v in (stand_aside.get("evidence") or {}).items()
            )
            if evidence:
                evidence_html = (
                    f"<div style='margin-top:4px;font-family:monospace;font-size:11px;"
                    f"color:{PALETTE['muted']}'>{html.escape(evidence)}</div>"
                )
        return (
            f"<div>Regime: <b>{regime}</b> · Qty: <b>{qty:.2f}</b> · Price: <b>{price_str}</b>{extra}</div>"
            f"{evidence_html}"
            f"<div style='margin-top:4px;color:{PALETTE['muted']}'>{reasoning}</div>"
        )
    if etype == "tactics_set":
        cancelled = entry.get("cancelled")
        reasoning = html.escape(entry.get("reasoning", ""))
        if cancelled is not None:
            what = " · ".join(html.escape(t) for t in cancelled) or "none armed"
            return (
                f"<div>Cancelled: {what}</div>"
                f"<div style='margin-top:4px;color:{PALETTE['muted']}'>{reasoning}</div>"
            )
        rows = "".join(f"<div>🎯 <b>{html.escape(t)}</b></div>" for t in entry.get("tactics") or [])
        replaced = entry.get("replaced") or []
        replaced_html = (
            f"<div style='color:{PALETTE['muted']}'>replaced: {' · '.join(html.escape(t) for t in replaced)}</div>"
            if replaced
            else ""
        )
        return f"{rows}{replaced_html}<div style='margin-top:4px;color:{PALETTE['muted']}'>{reasoning}</div>"
    if etype == "tactics_execution":
        price = entry.get("price")
        price_str = f"${price:,.4f}" if price is not None else "—"
        qty = entry.get("quantity") or 0
        status = html.escape(str(entry.get("status", "")))
        tactic = html.escape(entry.get("tactic", ""))
        triggered = html.escape(entry.get("triggered_by", ""))
        error = entry.get("error")
        error_html = (
            f"<div style='color:{PALETTE['down']}'>{html.escape(str(error))}</div>" if error else ""
        )
        return (
            f"<div>Executed <b>{tactic}</b> · Status: <b>{status}</b> · Qty: <b>{qty:.2f}</b> · Price: <b>{price_str}</b></div>"
            f"{error_html}"
            f"<div style='margin-top:4px;color:{PALETTE['muted']}'>Triggered by {triggered}</div>"
        )
    if etype == "tool_call":
        args = entry.get("args") or {}
        result = entry.get("result") or {}
        parts = []
        if args:
            parts.append(f"<div style='margin-bottom:2px'>{_kv_row_html(args)}</div>")
        if "error" in result:
            parts.append(
                f"<div style='color:{PALETTE['down']}'>⚠ {html.escape(str(result['error']))}</div>"
            )
        elif set(result.keys()) <= {"note"} and result.get("note"):
            parts.append(
                f"<div style='color:{PALETTE['muted']};font-style:italic'>{html.escape(str(result['note']))}</div>"
            )
        elif result:
            parts.append(f"<div>{_kv_row_html(result)}</div>")
        return "".join(parts)
    if etype == "regime_select":
        label = html.escape(str(entry.get("label", entry.get("strategy", ""))))
        regime = html.escape(str(entry.get("regime", "unknown")))
        reasoning = html.escape(entry.get("reasoning", ""))
        return (
            f"<div>Activated <b>{label}</b> · Regime: <b>{regime}</b></div>"
            f"<div style='margin-top:4px;color:{PALETTE['muted']}'>{reasoning}</div>"
        )
    if etype == "stand_down":
        label = html.escape(_personality_label(str(entry.get("personality", ""))))
        quiet = entry.get("expected_quiet_minutes")
        quiet_str = f" · ~{quiet:g} min quiet expected" if isinstance(quiet, (int, float)) else ""
        reasoning = html.escape(entry.get("reasoning", ""))
        return (
            f"<div><b>{label}</b> relinquished control{quiet_str}</div>"
            f"<div style='margin-top:4px;color:{PALETTE['muted']}'>{reasoning}</div>"
        )
    if etype == "status":
        return _long_text_html(agent_log_text(entry))
    if etype in ("analysis", "error", "cycle_start", "news_alert"):
        return f"<div>{html.escape(entry.get('text', ''))}</div>"
    return ""


# A status line this long is laid out as a lead and bullets instead of one
# paragraph: the rule agents' armed summary and the Strategist's assignment run
# to a thousand characters each.
_LONG_STATUS_CHARS = 400
# A sentence ends at . ! or ? after a word, figure or bracket, before the next
# one's capital or figure -- not inside "0.55" or "16:09:02".
_SENTENCE_BREAK = re.compile(r"(?<=[a-z0-9%)\]][.!?])\s+(?=[A-Z0-9$▶(\[\"'])")
_NOT_A_SENTENCE_END = re.compile(r"\b(?:vs|e\.g|i\.e|approx|cf)\.$", re.IGNORECASE)


def _sentences(text: str) -> list[str]:
    parts: list[str] = []
    for piece in _SENTENCE_BREAK.split(text.strip()):
        if parts and _NOT_A_SENTENCE_END.search(parts[-1]):
            parts[-1] = f"{parts[-1]} {piece}"
        else:
            parts.append(piece)
    return parts


def _long_text_html(text: str) -> str:
    """A short line as it is; a long one as its lead in bold -- what happened,
    "Apple Trader armed on HighLow model (…)" -- over one bullet per sentence."""
    if len(text) < _LONG_STATUS_CHARS:
        return f"<div>{html.escape(text)}</div>"
    sentences = _sentences(text)
    lead, sep, rest = sentences[0].partition(": ")
    if sep and rest and len(lead) <= 160:
        sentences[0] = rest[:1].upper() + rest[1:]
    else:
        lead = ""
    if not lead and len(sentences) < 2:
        return f"<div>{html.escape(text)}</div>"
    lead_html = f"<div style='font-weight:600'>{html.escape(lead)}</div>" if lead else ""
    # Streamlit's own list style sets 16px type; the card's 12px is inherited
    # only when asked for.
    font = "font-size:inherit;line-height:inherit"
    items = "".join(
        f"<li style='margin:2px 0;{font}'>{html.escape(s)}</li>" for s in sentences
    )
    return f"{lead_html}<ul style='margin:4px 0 0;padding-left:18px;{font}'>{items}</ul>"


def _agent_log_html(log: list[dict]) -> str:
    """The log's cards, newest first. `agent_log_view` puts them in their
    scroll box."""
    if not log:
        return f"<p style='color:{PALETTE['muted']};padding:12px'>No agent activity yet.</p>"
    cards = []
    for entry in reversed(log):
        icon, color, label = _agent_entry_style(entry)
        if entry.get("racer"):
            # An Orchestra line: which (ticker, model) pair wrote it.
            label = f"{label} · {entry['racer']}"
        try:
            ts_fmt = pd.to_datetime(entry.get("ts", "")).strftime("%H:%M:%S")
        except Exception:
            ts_fmt = str(entry.get("ts", ""))
        cards.append(
            f"""
        <div style="background:{PALETTE['panel']}; border-radius:8px; padding:10px 14px;
                    border-left:3px solid {color}; border-top:1px solid {PALETTE['grid']};
                    border-right:1px solid {PALETTE['grid']}; border-bottom:1px solid {PALETTE['grid']};
                    margin-bottom:8px; font-size:12px; color:{PALETTE['text']};">
          <div style="display:flex; justify-content:space-between; color:{PALETTE['muted']}; font-size:11px; margin-bottom:4px;">
            <span>{icon} <b style="color:{color}">{html.escape(label)}</b></span>
            <span>{ts_fmt}</span>
          </div>
          {_agent_entry_body(entry)}
        </div>"""
        )
    return "".join(cards)


def _current_tactics_html(state: AppState) -> str:
    """The 'current tactics' card for the Portfolio tab: every armed conditional
    action (across all symbols) with each plan's reasoning and arming time, or
    an explicit nothing-armed note while the agent runs (idle agent renders
    nothing)."""
    armed_blocks: list[str] = []
    for sym_state in state.iter_symbol_states():
        tactics = sym_state.tactics
        armed = tactics_summaries(tactics)
        if not armed:
            continue
        try:
            since = f" · armed {pd.to_datetime(tactics.ts).strftime('%H:%M:%S')}" if tactics.ts else ""
        except Exception:
            since = ""
        items = "".join(f"<div>🎯 <b>{html.escape(t)}</b></div>" for t in armed)
        reasoning = (
            f"<div style='margin-top:4px;color:{PALETTE['muted']}'>{html.escape(tactics.reasoning)}</div>"
            if tactics.reasoning
            else ""
        )
        armed_blocks.append(
            f"<div style='margin-bottom:6px'>"
            f"<div style='color:{PALETTE['orange']};font-size:11px;margin-bottom:4px'>"
            f"{html.escape(sym_state.symbol)}{since}</div>"
            f"{items}{reasoning}</div>"
        )

    if not armed_blocks:
        if not state.agent_running:
            return ""
        return (
            f"<div style='background:{PALETTE['panel']};border:1px dashed {PALETTE['grid']};"
            "border-radius:8px;padding:8px 14px;margin-bottom:8px;font-size:12px;"
            f"color:{PALETTE['muted']}'>🎯 No tactics armed — the agent has not set "
            "buy/sell conditions on any symbol; it will act only when woken "
            "(alert, news, or timer).</div>"
        )
    return (
        f"<div style='background:{PALETTE['panel']};border:1px solid {PALETTE['orange']};"
        "border-radius:8px;padding:8px 14px;margin-bottom:8px;font-size:12px;"
        f"color:{PALETTE['text']}'>"
        f"<div style='color:{PALETTE['orange']};font-size:11px;margin-bottom:4px'>"
        f"ARMED TACTICS — execute automatically, then wake the agent</div>"
        f"{''.join(armed_blocks)}</div>"
    )


@st.fragment(run_every=AGENT_LOG_POLL_SEC)
def _trade_sound_fragment() -> None:
    """Poll the ledger and chime once per newly filled trade.

    On its own fragment because the trade happens on a background thread that
    the Streamlit script never waits for: the only way the page learns about a
    fill is by looking. Mounted independently of the visible tab.
    """
    state = _get_state()
    tracker = state.decision_tracker
    if tracker is None or state.trade_sound_volume <= 0:
        # Forget the position in the ledger while sound is off, so turning it
        # back on adopts the trades that happened meanwhile instead of firing a
        # chime for each of them.
        st.session_state.pop("trade_sound_seen", None)
        return
    cue, seen = next_trade_cue(
        tracker.snapshot()["decisions"], st.session_state.get("trade_sound_seen")
    )
    st.session_state["trade_sound_seen"] = seen
    play_trade_sound(cue, volume=state.trade_sound_volume)


@st.fragment(run_every=POLL_SEC)
def _sidebar_status() -> None:
    """The stream's, the news feed's and the agent's one-line status, under
    the sidebar's Start/Stop -- on screen whichever tab is open. Polled,
    because all three change on other threads: a socket dropping, a news poll,
    the agent's session opening, a buy, a run that ends on its own (a
    stop-out) and has to stop saying "running".

    Also the page's one watcher, so that no fragment polls just to look: the
    Live tab is laid out again when the streamed symbols are no longer the
    ones it has a quote and a chart for (a change no full run follows), and
    what finished on a background thread after it was last drawn is drawn."""
    state = _get_state()
    if _polling_alone():  # A full run has just drawn all of it.
        laid_out = st.session_state.get(_LIVE_SYMBOLS_KEY)
        if laid_out is not None and _live_symbols() != laid_out:
            st.rerun(scope="app")
        if session_start.events(state) != st.session_state.get(_SESSION_START_SEEN_KEY, 0):
            # The stream or the agent was started off the page, which has yet
            # to lay out what they bring.
            st.rerun(scope="app")
        _redraw_live_chart(_chart_news(state))
        _queue_fragments(_walls_news())
    _connection_status(state)
    _session_start_status(state)
    st.caption(f"Stream: {state.status}")
    if state.news_status not in ("Idle", state.status):
        st.caption(f"News: {state.news_status}")
    st.caption(f"Agent: {_agent_status_text(state)}")


@st.fragment(run_every=SESSION_TIMER_SYNC_SEC)
def _session_timer() -> None:
    """How far into the session it is, or how long until it opens, on top of
    the sidebar (see session_timer). The browser counts the seconds; this
    re-sends the time now and then -- the replayed clock's under Dummy data,
    which stands still until ▶ Start Agent."""
    state = _get_state()
    replayed = replay.session_of(state)
    session_timer(
        clock.now(),
        ticking=replayed is None or replayed.running,
        key="sidebar_session_timer",
    )


def _agent_status_text(state: AppState) -> str:
    """Running or idle, the venue, the symbols, and what the agent itself is
    doing."""
    if not state.agent_running and session_start.waiting(state, "agent"):
        plan = session_start.plan_of(state)
        return (
            f"⏰ starts {session_start.when(session_start.start_at(plan, 'agent'))}"
            f" · {_venue_badge(plan['agent']['trading_mode'])}"
        )
    status = "🟢 running" if state.agent_running else "⚪ idle"
    watching = (
        f" — watching {', '.join(state.symbols)}"
        if state.agent_running and state.symbols
        else ""
    )
    # Where orders go belongs in the status line rather than in a banner of its
    # own: this line is on screen whether the agent is running, idle or stopped,
    # and "is this moving real money" is not a question that stops mattering the
    # moment a run ends. Before the first Start nothing has been resolved yet,
    # so the line says that instead of naming a venue it has not chosen.
    if state.trading_mode_requested:
        venue = f" · {_venue_badge(state.trading_mode)}"
    else:
        # The sidebar's own ▶ Start is the stream's; the venue is resolved by
        # the Agent tab's.
        venue = " · no venue resolved yet — press ▶ Start Agent"
    activity = state.agent_activity if state.agent_running else None
    doing = f" · {activity[0]} {activity[1]}" if activity else ""
    return f"{status}{venue}{watching}{doing}"


@st.fragment(run_every=AGENT_IDENTITY_POLL_SEC)
def _agent_identity_panel() -> None:
    """Avatar card for the personality currently in charge. Under the
    Strategist the face shown is the strategy it activated, not the Strategist
    itself; while it is still classifying the regime, waiting for the bell or
    the briefing (or idle) its own avatar shows. Polled so the card follows the
    Strategist's strategy switches live."""
    state = _get_state()
    selected = state.llm_personality
    display_key = selected
    note = ""
    assignments: dict = {}
    if selected == STRATEGIST_KEY and state.agent_running:
        assignments = state.strategist_assignments or {}
        active = state.strategist_active_strategy
        if active:
            display_key = active
            regime = f" — {state.strategist_regime} market" if state.strategist_regime else ""
            distinct = {a.get("strategy") for a in assignments.values()}
            note = (
                # The card can only wear one face; when the Strategist is
                # running several strategies at once, say so rather than
                # letting the dominant one stand for the whole basket.
                f"🤖 most of the basket — {len(distinct)} strategies running{regime}"
                if len(distinct) > 1
                else f"🤖 picked by the Strategist{regime}"
            )
        elif state.strategist_waiting:
            note = f"🤖 The Strategist is waiting for {state.strategist_waiting}…"
        else:
            note = "🤖 The Strategist is assessing each ticker…"
    avatar = _avatar_data_uri(display_key)
    img = (
        f"<img src='{avatar}' alt='' style='width:56px;height:56px;border-radius:50%;flex:none'/>"
        if avatar
        else ""
    )
    note_html = (
        f"<div style='color:{PALETTE['muted']};font-size:0.85rem'>{html.escape(note)}</div>"
        if note
        else ""
    )
    st.html(
        f"<div style='display:flex;align-items:center;gap:14px;background:{PALETTE['panel']};"
        f"border:1px solid {PALETTE['grid']};border-radius:12px;padding:10px 16px;margin:4px 0'>"
        f"{img}"
        f"<div>"
        f"<div style='color:{PALETTE['text']};font-weight:600;font-size:1.05rem'>"
        f"{html.escape(_personality_label(display_key))}</div>"
        f"{note_html}"
        f"</div></div>"
    )
    # Per-ticker assignments, when the Strategist split the basket. One line
    # each, because "which strategy is trading my TSLA" has no answer in the
    # single-avatar card above once the strategies differ.
    if len(assignments) > 1:
        rows = " · ".join(
            f"<b style='color:{PALETTE['accent']}'>{html.escape(sym)}</b> "
            f"{html.escape(_personality_label(entry.get('strategy', '')))}"
            f"<span style='color:{PALETTE['muted']}'> ({html.escape(str(entry.get('regime') or '—'))})</span>"
            for sym, entry in sorted(assignments.items())
        )
        st.html(
            f"<div style='background:{PALETTE['panel']};border:1px solid {PALETTE['grid']};"
            f"border-radius:10px;padding:8px 16px;margin:0 0 6px;font-size:0.85rem;"
            f"color:{PALETTE['text']}'>{rows}</div>"
        )


# Which account the money figures on this page belong to. Spelled out rather
# than left as a bare "Portfolio value": paper and live are separate accounts
# with separate balances, at Alpaca and at IBKR alike, and a number that does
# not say which one it came from is a number the user has to guess about.
_ACCOUNT_SUFFIX: dict[str, str] = {
    "alpaca_paper": " (Alpaca paper)",
    "alpaca_live": " (Alpaca LIVE)",
    "ibkr_paper": " (IBKR paper)",
    "ibkr_live": " (IBKR LIVE)",
}


def _portfolio_value_label(state: AppState) -> str:
    return "Portfolio value" + _ACCOUNT_SUFFIX.get(state.trading_mode, "")


def _starting_value_label(state: AppState) -> str:
    """On a real venue this is the account's value when the run started, not a
    budget anyone chose -- calling it a budget there invites the reading that
    the app is trading some carved-out slice of the account."""
    return "Starting budget" if state.trading_mode == "local" else "Value at start"


# One badge per venue, used everywhere the app has to say where orders are
# going. Short enough to sit inside the status line, which is the only place
# guaranteed to be on screen whether the agent is running, idle or stopped.
_VENUE_BADGE: dict[str, str] = {
    "local": "💻 local simulation",
    "alpaca_paper": "📝 Alpaca paper",
    "alpaca_live": "🔴 Alpaca LIVE",
    "ibkr_paper": "📝 IBKR paper",
    "ibkr_live": "🔴 IBKR LIVE",
}


def _venue_badge(mode: str) -> str:
    return _VENUE_BADGE.get(mode, mode)


def _cash_label(state: AppState) -> str:
    suffix = _ACCOUNT_SUFFIX.get(state.trading_mode)
    # "Alpaca LIVE cash", "IBKR paper cash": the suffix without its brackets.
    return f"{suffix.strip()[1:-1]} cash" if suffix else "Paper cash"


@st.fragment(run_every=AGENT_LOG_POLL_SEC)
def _agent_log_panel() -> None:
    state = _get_state()
    # Whatever of this shows up this run, it is one element: the log below
    # keeps its place in the fragment, and an element whose place changes is
    # mounted afresh -- which would throw away the reader's scroll.
    with st.container():
        tactics_html = _current_tactics_html(state)
        if tactics_html:
            st.html(tactics_html)
        _orchestra_board(state)
        _pear_board(state)
    with state.lock:
        log = list(state.agent_log)
    agent_log_view(_agent_log_html(collapse_held_statuses(log)[-50:]), key="agent_log")


def _orchestra_board(state: AppState) -> None:
    """Where every pair of today's Orchestra stands (`AppState.orchestra`):
    its status and how far its last close is above its buy level, counted in
    its own level unit so pairs at different prices compare -- and for a
    GoodMoments pair its edge against the entry it needs, for a Next2h
    pair (and a HiLo Next one, beside its levels) its room ratio against its entry."""
    race = getattr(state, "orchestra", None) or {}
    board = race.get("board") or []
    if not board or state.llm_personality != ORCHESTRA_KEY:
        return
    split = race.get("mode") == "split"
    signals = any(row.get("kind") == "signal" for row in board)
    # A HiLo Next pair rests levels and needs the ratio too.
    rooms = any(row.get("kind") == "room" or row.get("rr") is not None for row in board)
    barriers = any(row.get("kind") == "barrier" for row in board)
    holder = race.get("holder")
    labels = race.get("labels") or {}
    holders = [labels.get(k, k) for k in race.get("holders") or []]
    profits = not split and any(row.get("profit_per_session") is not None for row in board)
    if split:
        budget = race.get("budget") or {}
        held = len(race.get("holders") or [])
        title = (
            f"🎼 Orchestra — split, {held} of {len(board)} pairs holding"
            + (f", budget ${budget['base']:,.2f}" if budget.get("base") is not None else "")
        )
    elif len(holders) > 1:
        title = f"🎼 Orchestra — holding **{'**, **'.join(holders)}**"
    else:
        title = (
            f"🎼 Orchestra — following **{labels.get(holder, holder)}**"
            if holder else "🎼 Orchestra — open, the most profitable buy to fill takes it"
        )
    if not race.get("running"):
        title += " (stopped)"
    st.markdown(title)
    st.dataframe(
        pd.DataFrame([
            {
                "Pair": row["label"],
                "Status": row["status"],
                "Above buy (units)": row["to_buy"],
                "Last": row["close"],
                "Buy": row["buy"],
                "Sell": row["sell"],
                **({"Edge": row.get("edge"), "Entry": row.get("entry")} if signals else {}),
                **({"Probability": row.get("probability"), "Entry probability": row.get("threshold")}
                   if barriers else {}),
                **({"Room ratio": row.get("ratio"), "Entry ratio": row.get("rr")} if rooms else {}),
                **({"Tuning $/session": row.get("profit_per_session")} if profits else {}),
                **(
                    {
                        "Budget %": row.get("budget_pct"),
                        "Cash": row.get("cash"),
                        "Shares": row.get("shares"),
                    }
                    if split else {}
                ),
            }
            for row in board
        ]),
        hide_index=True,
        width="stretch",
        column_config={
            "Last": st.column_config.NumberColumn(format="$%.2f"),
            "Buy": st.column_config.NumberColumn(format="$%.2f"),
            "Sell": st.column_config.NumberColumn(format="$%.2f"),
            "Budget %": st.column_config.NumberColumn(format="%g%%"),
            "Cash": st.column_config.NumberColumn(
                format="$%.2f",
                help="What the pair's share of today's budget has left to buy with.",
            ),
            "Shares": st.column_config.NumberColumn(format="%g"),
            "Tuning $/session": st.column_config.NumberColumn(
                format="$%.2f",
                help="The pair's average profit a session in ML Lab's tuning (its Insights tab, "
                "all tuning data). Buys on the same bar go to the higher one first; the "
                "rows are in that order.",
            ),
            "Above buy (units)": st.column_config.NumberColumn(
                format="%+.2f",
                help="(last close − buy level) ÷ the pair's level unit. The pair "
                "nearest 0 is the nearest to buying.",
            ),
            "Edge": st.column_config.NumberColumn(
                format="%+.3f",
                help="A GoodMoments pair's edge on its last bar: the model's probability of "
                "a +0.2 ADR rise minus the time-and-volatility model's.",
            ),
            "Entry": st.column_config.NumberColumn(
                format="%+.3f",
                help="The edge a GoodMoments pair's buy needs now — its entry, raised by its "
                "circuit breaker after a stop.",
            ),
            "Probability": st.column_config.NumberColumn(
                format="%.3f", help="GoodMoments5 probability of reaching +0.15 ADR by the close."
            ),
            "Entry probability": st.column_config.NumberColumn(format="%.3f"),
            "Room ratio": st.column_config.NumberColumn(
                format="%.3f",
                help="A Next2h or HiLo Next pair's last forecast: the room up over the next two "
                "hours ÷ the room down.",
            ),
            "Entry ratio": st.column_config.NumberColumn(
                format="%.3f",
                help="The room ratio the pair's buy needs — its Next2h entry.",
            ),
        },
    )


def _pear_board(state: AppState) -> None:
    """Pear Trader's day (`AppState.pear_trader`): the position it holds and the
    divergence it was bought on, then each 15-minute close it has read, newest
    first -- both stocks' moves in typical-move units, their C, and C since the
    divergence while it holds."""
    record = getattr(state, "pear_trader", None) or {}
    reads = record.get("reads") or []
    if state.llm_personality != PEAR_TRADER_KEY or not record.get("date"):
        return
    a, b = (record.get("pair") or ["AMD", "MU"])[:2]
    entry = record.get("entry")
    if entry:
        title = f"🍐 Pear Trader — holding **{entry['symbol']}**"
        if entry.get("window") is not None:
            title += (
                f", C since the divergence {entry['window']:+.2f} "
                f"(sells at {record.get('exit_level', 0.0):+.2f})"
            )
    else:
        title = (
            f"🍐 Pear Trader — watching {a}–{b}, buys when C is under "
            f"{record.get('entry_level', 0.0):+.2f}"
        )
    if not record.get("running"):
        title += " (stopped)"
    st.markdown(title)
    if not reads:
        return
    st.dataframe(
        pd.DataFrame([
            {
                "Interval": row.get("label"),
                a: row.get("a"),
                b: row.get("b"),
                "C": row.get("c"),
                "C since divergence": row.get("window"),
                "Action": row.get("action") or "",
            }
            for row in reversed(reads[-12:])
        ]),
        hide_index=True,
        width="stretch",
        column_config={
            a: st.column_config.NumberColumn(format="%+.2f", help=f"{a}'s move over the interval, in its own typical moves for that slot."),
            b: st.column_config.NumberColumn(format="%+.2f", help=f"{b}'s move over the interval, in its own typical moves for that slot."),
            "C": st.column_config.NumberColumn(format="%+.2f", help="2ab / (a² + b² + 1): +1 together, −1 apart."),
            "C since divergence": st.column_config.NumberColumn(
                format="%+.2f",
                help="C over each stock's whole move since the close before the divergence; "
                "at or above the exit level the gap has healed.",
            ),
        },
    )


def _portfolio_snapshot(state: AppState) -> dict:
    """The last complete broker read plus the run's separate decision history.

    Restored sessions have a simulated order broker until Start. A running
    session may also retain a pre-reload tracker with equity-only refreshes.
    In both cases keep a display-only reader separate from the order route.
    """
    tracker = state.decision_tracker
    snap = tracker.snapshot()
    mode = state.trading_mode
    if mode == "local":
        return snap
    if tracker.broker.is_simulated or not hasattr(tracker.broker, "open_orders"):
        cached = getattr(state, "_portfolio_reader", None)
        if (not cached or cached[:2] != (tracker, mode)
                or not hasattr(cached[2].broker, "open_orders")):
            if mode in ALPACA_MODES:
                creds = getattr(tracker.broker, "creds", None) or credentials_for(mode)
                broker = AlpacaBroker(creds)
            elif mode in IBKR_MODES:
                client = getattr(tracker.broker, "client", None)
                conn = client.conn if client else ibkr_connection_for(mode)
                # Leave trading client IDs free for Start and its order recovery.
                conn = dc_replace(
                    conn, readonly=True, client_id=conn.client_id + IBKR_CLIENT_ID_TRIES,
                    account=getattr(client, "account", "") or conn.account,
                )
                broker = IbkrBroker(ibkr_trading.client_for(conn))
            else:
                raise ValueError(f"Unknown portfolio venue {mode}")
            cached = state._portfolio_reader = (tracker, mode, DecisionTracker(broker=broker))
        reader = cached[2].snapshot()
        snap["venue_account"] = reader["venue_account"]
        snap["venue_stale"] = reader["venue_stale"]
    account = snap["venue_account"]
    # A failed post-fill read can leave an estimate in the trading ledger.
    # Never combine it with an earlier broker valuation on screen.
    return {
        "decisions": snap["decisions"],
        "cash": account["cash"] if account else None,
        "positions": account["positions"] if account else {},
        "position_details": account.get("position_details", {}) if account else {},
        "invested": account.get("invested") if account else None,
        "venue_value": account["equity"] if account else None,
        "order_budget": account.get("order_budget") if account and not snap["venue_stale"] else None,
        "buys_halted": snap.get("buys_halted"),
        "as_of": account["as_of"] if account else None,
        "venue_stale": snap["venue_stale"],
    }


def _record_live_equity_point(state: AppState, snap: dict | None = None) -> None:
    """Sample all three fields together. Never date a stale value as new."""
    if not state.decision_tracker:
        return
    if snap is None:
        snap = _portfolio_snapshot(state)
    if state.trading_mode != "local":
        value = snap["venue_value"]
        if value is None or snap["venue_stale"]:
            return
        now = snap["as_of"]
        state.portfolio_value = value
    else:
        value = state.mark_to_market()
        if value is None:
            return
        now = clock.now()
    point = {
        "ts": pd.Timestamp(now).isoformat(),
        "price": None,
        "cash": snap["cash"],
        "position": sum(snap["positions"].values()),
        "value": value,
    }
    with state.lock:
        if state.agent_equity_history and state.agent_equity_history[-1]["ts"] == point["ts"]:
            return
        append_live_point(
            state.agent_equity_history, point, market_hours.is_market_open
        )
        if len(state.agent_equity_history) > AGENT_EQUITY_HISTORY_MAXLEN:
            state.agent_equity_history = state.agent_equity_history[-AGENT_EQUITY_HISTORY_MAXLEN:]


def _merge_live_history(state: AppState, points: list[dict], agent_start: datetime) -> list[dict]:
    with state.lock:
        if any(is_unvalued(h) for h in state.agent_equity_history):
            # Points that valued a holding at nothing, from before the fix
            # (`is_unvalued`): repaired where they are kept, so the day's file
            # loses them at its next save too.
            state.agent_equity_history = repair_unvalued_points(state.agent_equity_history)
        history = [h for h in state.agent_equity_history if pd.Timestamp(h["ts"]) > pd.Timestamp(agent_start)]
    history = thin_live_points(history, market_hours.is_market_open)
    return sorted(points + history, key=lambda p: p["ts"])


def _bars_by_symbol(state: AppState) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = {}
    for sym_state in state.iter_symbol_states():
        with sym_state.lock:
            result[sym_state.symbol] = list(sym_state.bars)
    return result


def _portfolio_curve(state: AppState, decisions: list[dict], agent_start: datetime) -> list[dict]:
    # Replaying local fills between broker samples would invent swings on
    # every outside holding or late execution the ledger never priced.
    points = []
    if state.trading_mode == "local":
        points = compute_equity_curve(_bars_by_symbol(state), decisions, state.starting_budget, agent_start)
    return _merge_live_history(state, points, agent_start)


def _performance_metrics(state: AppState, stats: dict) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric(
        _portfolio_value_label(state),
        f"${stats['current_value']:,.2f}",
        f"{stats['return_pct']:+.2f}%",
    )
    c2.metric(
        "Fees paid",
        f"${stats['total_fees']:,.2f}",
        help="What the ledger charged. In local simulation, Alpaca's regulatory "
        "fees as each fill lands; on Alpaca, nothing -- a paper account is not "
        "charged them and a live one has them inside its cash; on IBKR, the "
        "commission IBKR reported for each fill, already out of the account's "
        "cash. Trading costs, under the holdings, estimates Alpaca's for every "
        "venue.",
    )
    c3.metric(_starting_value_label(state), f"${stats['starting_cash']:,.2f}")


@st.fragment(run_every=AGENT_PERFORMANCE_POLL_SEC)
def _agent_performance_panel(symbols: list[str]) -> None:
    state = _get_state()
    tracker = state.decision_tracker
    if not tracker:
        st.plotly_chart(empty_chart("Start the agent to track performance"), width='stretch')
        return

    snap = _portfolio_snapshot(state)
    decisions = [asdict(d) for d in snap["decisions"]]
    agent_start = state.agent_start_time or SESSION_START
    _record_live_equity_point(state, snap)
    points = _portfolio_curve(state, decisions, agent_start)
    if state.trading_mode == "local":
        _performance_metrics(state, summarize(points, decisions, state.starting_budget))

    with st.container(horizontal=True, horizontal_alignment="distribute"):
        view = st.segmented_control(
            "Chart",
            list(_PORTFOLIO_CHART_VIEWS),
            format_func=_PORTFOLIO_CHART_VIEWS.get,
            default="value",
            required=True,
            key="portfolio_chart_view",
            label_visibility="collapsed",
        )
        window = st.segmented_control(
            "Show",
            list(_PORTFOLIO_CHART_WINDOWS),
            format_func=_PORTFOLIO_CHART_WINDOWS.get,
            default="run",
            required=True,
            key="portfolio_chart_window",
            label_visibility="collapsed",
        )
    # Drawn in this fragment, whose reruns skip the full run's save.
    last_setup.remember()
    window_start = _portfolio_window_start(window)
    label = _basket_label(symbols or state.symbols)
    if view == "value":
        shown = points if window_start is None else window_points(points, window_start)
        marked_from = agent_start if window_start is None else max(
            pd.Timestamp(agent_start), pd.Timestamp(window_start)
        )
        fig = build_performance_chart(shown, decision_markers(decisions, marked_from, shown), label)
    else:
        if state.trading_mode != "local":
            st.caption("Historical estimate from recorded decisions and streamed prices. "
                       "Current broker positions are shown in the holdings table.")
        bars_by_symbol = _bars_by_symbol(state)
        curves = compute_symbol_curves(
            bars_by_symbol,
            decisions,
            state.starting_budget,
            agent_start,
            live_prices={sym: state.mark_price(sym) for sym in bars_by_symbol},
        )
        if window_start is not None:
            curves = window_curves(curves, window_start)
        build = build_symbol_pnl_chart if view == "pnl" else build_exposure_chart
        fig = build(curves, label)
    st.plotly_chart(fig, width='stretch')


# The Portfolio chart's views: the whole basket's value, then the same session
# split by instrument -- what each symbol made, and what each one held.
_PORTFOLIO_CHART_VIEWS: dict[str, str] = {
    "value": "Portfolio value",
    "pnl": "P&L by symbol",
    "exposure": "Exposure by symbol",
}

# How much of the run the Portfolio chart shows: all of it (the agent's start,
# which may be pre-market or an earlier day), from the latest 09:30 ET open,
# or the last two hours. Only the chart narrows: the figures above it and the
# holdings below stay the whole run's, and P&L still counts from the run's
# start (`window_curves`).
_PORTFOLIO_CHART_WINDOWS: dict[str, str] = {
    "run": "Whole run",
    "session": "Since session start",
    "2h": "Last 2 hours",
}


def _portfolio_window_start(window: "str | None") -> "datetime | None":
    """Where the Portfolio chart's window starts; None for the whole run."""
    now = clock.now()
    if window == "session":
        return market_hours.last_session_open(now)
    if window == "2h":
        return now - timedelta(hours=2)
    return None


def _basket_label(symbols: list[str]) -> str:
    """The basket as a chart title names it: every symbol up to four, past
    that the first three and how many more."""
    if len(symbols) <= 4:
        return ", ".join(symbols)
    return f"{', '.join(symbols[:3])} +{len(symbols) - 3}"


def _signed_dollars(value: float) -> str:
    return f"{'−' if value < 0 else '+'}${abs(value):,.2f}"


def _pnl_color(value) -> str:
    """A P&L cell's text colour: green for a gain, red for a loss."""
    if not isinstance(value, (int, float)) or pd.isna(value) or not value:
        return ""
    return f"color: {PALETTE['up'] if value > 0 else PALETTE['down']}"


def _holding_total(held: list[dict], field: str) -> float | None:
    """An empty account totals zero. An unpriced position makes the total unknown."""
    if any(row[field] is None for row in held):
        return None
    return sum(row[field] for row in held)


def _pending_orders_panel(snap: dict) -> None:
    """Show the account's working orders and the app's cash-only buy limit."""
    budget = snap["order_budget"]
    with st.container(border=True):
        count, reserved, available = st.columns(3)
        count.metric("Pending orders", len(budget["orders"]) if budget else "—")
        amount = budget["reserved"] if budget else None
        reserved.metric(
            "Reserved for buys", "—" if amount is None else f"${amount:,.2f}",
            help="Remaining shares at each buy limit plus estimated fees. Pending sales add no cash.",
        )
        spendable = budget["available"] if budget else None
        if spendable is not None:
            # Never round a fractional cent up into spendable cash.
            spendable = Decimal(0) if snap["buys_halted"] else spendable.quantize(
                Decimal("0.01"), rounding=ROUND_DOWN
            )
        available.metric(
            "Available for new buys", "—" if spendable is None else f"${spendable:,.2f}",
            help="The app's cash limit after reservations and broker restrictions. "
            "A new order must also cover its own fees. Margin cannot increase this amount.",
        )
        if budget is None:
            if not snap["venue_stale"]:
                st.warning("Could not verify pending orders and available cash. Retrying automatically.")
            return
        if budget["blocked"]:
            st.warning(f"{budget['blocked']} New buys are paused.")
        if snap["buys_halted"]:
            st.warning(f"New buys are paused. {snap['buys_halted']}")
        if budget["restricted_symbols"]:
            st.caption("Repeat buys blocked after a late fill in " + ", ".join(budget["restricted_symbols"]) + ".")

        gap = Decimal(str(snap["cash"])) - budget["cash_limit"]
        if gap > 0:
            st.caption(f"${gap:,.2f} excluded for recent fills or limits on spendable USD cash.")
        if budget["fee_hold"]:
            st.caption(f"${budget['fee_hold']:,.2f} set aside for fees on earlier fills.")
        if amount is not None and 0 <= budget["buying_power"] < budget["cash_limit"] - amount - budget["fee_hold"]:
            st.caption(f"Broker buying power limits new buys to ${budget['buying_power']:,.2f}.")
        if not budget["orders"]:
            return

        def numeric(value):
            return float(value) if value is not None else None

        st.dataframe(
            pd.DataFrame([{
                "Symbol": order.symbol or "—", "Side": order.side.title(),
                "Status": order.status, "Type": order.kind.replace("_", " ").title(),
                "Quantity": numeric(order.quantity), "Filled": numeric(order.filled),
                "Remaining": numeric(order.remaining), "Limit": numeric(order.limit),
                "Reserved": numeric(hold), "Order ID": order.order_id, "Reference": order.ref,
            } for order, hold in budget["orders"]]),
            hide_index=True, width="stretch",
            column_config={
                "Symbol": st.column_config.TextColumn(pinned=True),
                "Quantity": st.column_config.NumberColumn(format="%g"),
                "Filled": st.column_config.NumberColumn(format="%g"),
                "Remaining": st.column_config.NumberColumn(format="%g"),
                "Limit": st.column_config.NumberColumn(format="dollar"),
                "Reserved": st.column_config.NumberColumn(format="dollar"),
            },
        )


@st.fragment(run_every=AGENT_LOG_POLL_SEC)
def _holdings_panel() -> None:
    """The basket by instrument: cash and what is invested, then per symbol
    what is held, at what cost, its weight in the portfolio and its P&L, then
    every fill. On the log's poll rather than the chart's minute, so a fill
    shows here as it lands."""
    state = _get_state()
    tracker = state.decision_tracker
    if not tracker:
        return
    snap = _portfolio_snapshot(state)
    external = state.trading_mode != "local"
    if external:
        venue = _venue_badge(state.trading_mode)
        if snap["venue_value"] is None:
            if snap["venue_stale"]:
                st.warning(f"Cannot read {venue}. Account figures are unavailable. Retrying automatically.")
            else:
                st.caption(f"Reading {venue} balances and positions…")
            _breaker_controls(state)
            return
        stamp = snap["as_of"].astimezone(market_hours.MARKET_TZ).strftime("%b %d, %H:%M:%S ET")
        if snap["venue_stale"]:
            st.warning(f"Refresh failed. Showing the last confirmed {venue} balances and positions from {stamp}.")
        else:
            st.caption(f"{venue} · Account read at {stamp}")
    fills = [
        asdict(d) for d in snap["decisions"]
        if d.status == "filled" and d.action in ("buy", "sell")
    ]
    positions = {s: q for s, q in snap["positions"].items() if q}
    if external:
        value = snap["venue_value"]
        _performance_metrics(state, summarize([], fills, state.starting_budget, value))
        rows = holdings(fills, positions, {}, value, position_details=snap["position_details"])
    else:
        prices = {
            sym: state.mark_price(sym)
            for sym in set(positions) | {f["symbol"] for f in fills}
        }
        value = state.mark_to_market()
        rows = holdings(fills, positions, prices, value)
    held = [row for row in rows if row["shares"]]
    row_total = _holding_total(held, "market_value")
    invested = snap["invested"] if snap.get("invested") is not None else row_total
    open_pnl = _holding_total(held, "open_pnl")
    closed_pnl = _holding_total(rows, "closed_pnl")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        _cash_label(state),
        _signed_dollars(snap["cash"]) if snap["cash"] < 0 else f"${snap['cash']:,.2f}",
        f"{snap['cash'] / value:.0%} of value" if value else None,
        delta_color="off",
        delta_arrow="off",
    )
    c2.metric(
        "Invested",
        f"${invested:,.2f}" if invested is not None else "—",
        f"{len(positions)} position{'' if len(positions) == 1 else 's'}",
        delta_color="off",
        delta_arrow="off",
    )
    c3.metric(
        "Open P&L",
        _signed_dollars(open_pnl) if open_pnl is not None else "—",
        help="Unrealized P&L across current holdings, including positions opened before this run.",
    )
    c4.metric(
        "Closed P&L (recorded fills)" if external else "Closed P&L",
        _signed_dollars(closed_pnl) if closed_pnl is not None else "—",
        help="What the shares already sold gained or lost against their average "
        "cost, before fees.",
    )
    c5.metric("Decisions", len(snap["decisions"]))
    if external:
        if snap["cash"] < 0:
            st.caption("The broker reports a negative cash balance. Portfolio value includes the holdings.")
        if row_total is not None and abs(row_total - invested) >= 0.005:
            st.caption(
                f"Position rows differ from the account total by ${abs(row_total - invested):,.2f}. "
                "Alpaca updates positions and account balances separately."
            )
        if state.trading_mode in IBKR_MODES:
            st.caption("Holdings and open P&L cover USD stocks. Net liquidation includes the whole IBKR account.")
        if open_pnl is None or row_total is None:
            st.caption("A dash means the broker has not supplied enough data for all positions.")
        if closed_pnl is None:
            st.caption("Closed P&L is unavailable because the app has no purchase cost for some shares sold.")
        else:
            st.caption("Closed P&L, fees and trade counts cover only fills recorded by the app.")
        _pending_orders_panel(snap)

    if not rows:
        st.caption("No holdings or recorded fills." if external else "Nothing held or traded yet.")
        _breaker_controls(state)
        return
    frame = pd.DataFrame(
        [
            {
                "Symbol": r["symbol"],
                "Shares": r["shares"],
                "Avg cost": r["avg_cost"],
                "Last": r["last"],
                "Market value": r["market_value"],
                "Weight": r["weight_pct"],
                "Open P&L": r["open_pnl"],
                "Open %": r["open_pct"],
                "Closed P&L": r["closed_pnl"],
                "Fees": r["fees"],
                "Net P&L": r["net_pnl"],
                "Buys": r["buys"],
                "Sells": r["sells"],
            }
            for r in rows
        ]
    )
    st.dataframe(
        frame.style.map(_pnl_color, subset=["Open P&L", "Open %", "Closed P&L", "Net P&L"]),
        hide_index=True,
        width="stretch",
        column_config={
            "Symbol": st.column_config.TextColumn(pinned=True),
            "Shares": st.column_config.NumberColumn(format="%g"),
            "Avg cost": st.column_config.NumberColumn(
                format="$%.2f",
                help="The broker’s average entry cost." if external else "Average cost of recorded buys.",
            ),
            "Last": st.column_config.NumberColumn(format="$%.2f"),
            "Market value": st.column_config.NumberColumn(format="dollar"),
            "Weight": st.column_config.NumberColumn(
                format="%.1f%%", help="Market value as a share of the portfolio's value."
            ),
            "Open P&L": st.column_config.NumberColumn(format="dollar"),
            "Open %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Closed P&L": st.column_config.NumberColumn(format="dollar"),
            "Fees": st.column_config.NumberColumn(format="dollar"),
            "Net P&L": st.column_config.NumberColumn(
                format="dollar", help="Closed + open P&L − fees: what the symbol has made."
            ),
            "Buys": st.column_config.NumberColumn(format="%d"),
            "Sells": st.column_config.NumberColumn(format="%d"),
        },
    )
    untracked = [r for r in rows if r["untracked"]]
    if untracked:
        st.caption(
            "Held before this ledger's fills, so outside its cost and open P&L: "
            + ", ".join(f"{r['symbol']} {r['untracked']:g} sh" for r in untracked)
            + "."
        )
    _breaker_controls(state)
    costs = estimate_fees(fills)
    for fill, fee in zip(fills, costs.per_fill):
        fill["alpaca_fee"] = fee
    _fills_table(fills)
    _trading_costs_panel(state, rows, costs)


# How long a lift may wait untaken while the session is open before the row
# says why: a running trader takes it within a bar of its forecast.
_LIFT_UNTAKEN_SEC = 3 * APPLE_TRADER_CYCLE_SEC


def _breaker_pairs(state: AppState) -> "list[tuple[str, str, dict]]":
    """`(key, label, record)` for each pair the rule agent picked in the
    sidebar trades today: Orchestra's racers in its order, or Apple Trader's
    one pair. Only pairs with today's record -- a pair that has not made its
    forecast yet has nothing a breaker could have stopped."""
    today = clock.now().astimezone(market_hours.MARKET_TZ).date()

    def todays(record) -> bool:
        return bool(record) and pd.Timestamp(record.get("date")).date() == today

    if state.llm_personality == ORCHESTRA_KEY:
        race = getattr(state, "orchestra", None) or {}
        records = getattr(state, "orchestra_levels", None) or {}
        labels = race.get("labels") or {}
        return [
            (key, labels.get(key) or racer_label(key), records[key])
            for key in race.get("order") or []
            if todays(records.get(key))
        ]
    if state.llm_personality == APPLE_TRADER_KEY:
        record = getattr(state, "apple_trader_levels", None)
        if todays(record):
            key = breaker_key(record["ticker"], record_config_field(record, "model_key"))
            return [(key, racer_label(key), record)]
    return []


# An agent started before the app was last updated runs the old trader code,
# which never takes an ask from these buttons.
_OLD_AGENT = (
    "An agent started before the app was last updated cannot take it: 🔄 Refresh "
    "Agent (keeps today's ledger) restarts it on the new code, which does."
)


def _untaken(asked: dict) -> bool:
    """Whether an ask has waited longer than a running trader would take."""
    return market_hours.is_market_open() and time.time() - float(asked["at"]) > _LIFT_UNTAKEN_SEC


def _breaker_status(state: AppState, hold: "str | None", asked: "dict | None") -> str:
    """One pair's breaker line: trading, held back and why, or lifted and
    waiting for its trader to take it."""
    if hold is None:
        return ":material/check_circle: Trading — no circuit breaker holds it."
    held = hold[0].upper() + hold[1:]
    if asked is None:
        return f":material/block: {held}."
    if not state.agent_running:
        return f":material/schedule: {held} — lifted when ▶ Start Agent starts it again."
    if _untaken(asked):
        return f":material/schedule: {held} — the lift has not been taken yet. {_OLD_AGENT}"
    return f":material/schedule: {held} — lifted on its trader's next bar."


def _pair_status(
    state: AppState, hold: "str | None", lift: "dict | None", stop: "dict | None",
    sell: "dict | None", shares: float,
) -> str:
    """One pair's line: a sale by hand on its way, a stop by hand, else its
    circuit breaker (`_breaker_status`)."""
    if sell is not None:
        if not state.agent_running:
            return ":material/schedule: Sale asked — made when ▶ Start Agent starts it again."
        if _untaken(sell):
            return f":material/schedule: Selling — the sale has not been made yet. {_OLD_AGENT}"
        return f":material/schedule: Selling its {shares:g} sh at market, now."
    if stop is not None:
        if state.agent_running and not stop.get("seen") and _untaken(stop):
            return f":material/schedule: Stopped by hand — its trader has not seen it yet. {_OLD_AGENT}"
        kept = f"; the {shares:g} sh held keep their exits" if shares > 0 else ""
        return f":material/pan_tool: Stopped by hand — no new buys today{kept}."
    return _breaker_status(state, hold, lift)


def _pair_shares(state: AppState, key: str, ticker: str) -> float:
    """What pair `key` holds of its symbol: the ledger's position on a single
    run, and in a race once the pair is a holder; under a split, its account's
    shares, never more than the ledger's."""
    tracker = state.decision_tracker
    held = float(tracker.position_for(ticker)) if tracker is not None else 0.0
    if state.llm_personality != ORCHESTRA_KEY:
        return held
    race = getattr(state, "orchestra", None) or {}
    if key not in (race.get("holders") or []):
        return 0.0
    account = ((race.get("budget") or {}).get("accounts") or {}).get(key)
    return min(held, float(account.get("shares") or 0.0)) if account else held


def _sell_pair_now(state: AppState, key: str, ticker: str) -> None:
    """Sell what the ledger holds of `ticker` from here, with no agent running
    to be asked, and say how it went."""
    take_hand_sell(state, key, clock.now().astimezone(market_hours.MARKET_TZ).date())
    decision, error = sell_symbol(
        state, ticker, "Sold by hand from the Portfolio tab: the whole position at market."
    )
    # At once, as the sidebar's Sell all: the ledger has changed.
    session_store.save(state)
    if error is not None:
        st.toast(f"Not sold: {error}", icon=":material/error:")
    elif decision is None:
        st.toast(f"No {ticker} held to sell.", icon=":material/info:")
    elif decision.status == "filled":
        st.toast(
            f"Sold {decision.filled_quantity:g} {ticker} @ ${decision.price:,.2f}.",
            icon=":material/check_circle:",
        )
    else:
        st.toast(f"Not sold: {ticker} ({decision.reasoning})", icon=":material/error:")


def _breaker_controls(state: AppState) -> None:
    """Per pair the rule agent trades today, what holds it back -- a circuit
    breaker (a stand-down, a pause until the forecast is revised, a raised
    entry) or a stop by hand -- and three buttons:

    * **Trade again** lifts both. The trader lifts its breaker itself, on its
      next bar (`apple_trader.ask_breaker_lift`); a stopped agent's, when it
      is next started.
    * **Sell** sells what the pair holds, at market: its trader does, on a
      cycle the ask runs at once (`apple_trader.ask_hand_sell`); with no agent
      running, this tab does (`_sell_pair_now`).
    * **Stop trading** stops the pair buying for the rest of today; what it
      holds keeps its exits (`apple_trader.stop_by_hand`).
    """
    pairs = _breaker_pairs(state)
    if not pairs:
        return
    st.markdown("**Circuit breakers**")
    alive = agent_loop_alive(state)
    for key, label, record in pairs:
        ticker = str(record.get("ticker") or key.split(":")[0])
        hold = breaker_hold(record)
        lift = breaker_lift_asked(state, key)
        stop = stopped_by_hand(state, key)
        sell = hand_sell_asked(state, key)
        shares = _pair_shares(state, key, ticker)
        name, status, again, sell_col, stop_col = st.columns(
            [2.2, 4, 2, 1.6, 2], vertical_alignment="center"
        )
        name.markdown(label)
        status.caption(_pair_status(state, hold, lift, stop, sell, shares))
        if again.button(
            "Trade again",
            key=f"breaker_lift_{key}",
            icon=":material/play_arrow:",
            disabled=stop is None and (hold is None or lift is not None),
            width="stretch",
            help="Let this pair trade again for the rest of today: a stop by hand "
            "ends, a circuit breaker is lifted and its entries are armed again. "
            "The breaker can trip again on a later trade.",
        ):
            end_hand_stop(state, key)
            if hold is not None and lift is None:
                ask_breaker_lift(state, key)
            session_store.save(state)
            st.rerun(scope="fragment")
        if sell_col.button(
            "Sell",
            key=f"hand_sell_{key}",
            icon=":material/sell:",
            disabled=shares <= 0 or (sell is not None and alive),
            width="stretch",
            help=f"Sell every {ticker} share this pair holds, at market, now. It may "
            "buy again on its rules; Stop trading keeps it from that.",
        ):
            if alive:
                ask_hand_sell(state, key)
                st.rerun(scope="fragment")
            else:
                # Without a rerun, which would take the toast away; the next
                # refresh draws the row flat.
                _sell_pair_now(state, key, ticker)
        if stop_col.button(
            "Stop trading",
            key=f"hand_stop_{key}",
            icon=":material/pan_tool:",
            disabled=stop is not None,
            width="stretch",
            help="No new buys of this pair for the rest of today, entries and adds "
            "alike. What it holds keeps its stop, take and closing flatten; Sell "
            "sells it now. Trade again undoes it.",
        ):
            stop_by_hand(state, key)
            # At once: a crash right after must not trade it again.
            session_store.save(state)
            st.rerun(scope="fragment")


def _et_clock(ts: str) -> str:
    """A ledger timestamp (UTC, as `clock.now()` writes it) as an ET clock time."""
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert(market_hours.MARKET_TZ).strftime("%H:%M:%S")


def _fills_table(fills: list[dict]) -> None:
    """Every fill, newest first, narrowed to the symbols picked -- the log
    with one instrument's trades pulled out of the interleaving."""
    with st.expander("Fills by symbol"):
        if not fills:
            st.caption("No fills yet.")
            return
        traded = sorted({f["symbol"] for f in fills})
        picked = (
            st.pills(
                "Symbols",
                traded,
                selection_mode="multi",
                key="portfolio_fill_symbols",
                label_visibility="collapsed",
            )
            if len(traded) > 1
            else None
        )
        shown = [f for f in fills if not picked or f["symbol"] in picked]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Time (ET)": _et_clock(f["ts"]),
                        "Symbol": f["symbol"],
                        "Side": f["action"],
                        "Shares": f["filled_quantity"],
                        "Price": f["price"],
                        "Amount": f["filled_quantity"] * f["price"],
                        "Fee": f.get("fee") or 0.0,
                        "Alpaca fee (est.)": f.get("alpaca_fee") or 0.0,
                        "Why": f.get("reasoning") or "",
                    }
                    for f in reversed(shown)
                ]
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Shares": st.column_config.NumberColumn(format="%g"),
                "Price": st.column_config.NumberColumn(format="$%.2f"),
                "Amount": st.column_config.NumberColumn(format="dollar"),
                "Fee": st.column_config.NumberColumn(
                    format="dollar",
                    help="What the ledger charged for the fill -- on IBKR, the "
                    "commission IBKR reported for it.",
                ),
                "Alpaca fee (est.)": st.column_config.NumberColumn(
                    format="$%.4f",
                    help="This fill's exact SEC + CAT fees at Alpaca's rates. Alpaca "
                    "rounds each fee type's day total up to the cent, not each fill.",
                ),
                "Why": st.column_config.TextColumn(width="large"),
            },
        )


_FEE_HELP: dict[str, str] = {
    "sec": "SEC Section 31 fee: on sales only, the sale's value × the SEC's rate.",
    "taf": "FINRA Trading Activity Fee: per share sold, capped per trade.",
    "cat": "Consolidated Audit Trail fee: per share bought or sold.",
}


def _trading_costs_note(state: AppState, costs, ledger_fees: float) -> str:
    """Where the rates come from, how Alpaca rounds them, and what they mean
    for the venue this run trades on."""
    schedule = costs.schedule

    def per_share(rate: float) -> str:
        # $0.000003, not $3e-06.
        return f"${rate:.8f}".rstrip("0")

    rates = [f"SEC ${schedule.sec_rate * 1e6:,.2f} per $1M sold"]
    if schedule.taf_per_share:
        rates.append(f"TAF {per_share(schedule.taf_per_share)} a share sold")
    if schedule.cat_per_share:
        rates.append(f"CAT {per_share(schedule.cat_per_share)} a share")
    note = (
        f"Alpaca's fee schedule of {schedule.as_of}: no commission; "
        + ", ".join(rates)
        + ". Each fee type is added up per day and the day's total rounded up "
        "to the cent. Spread and slippage are not included."
    )
    if state.trading_mode == "alpaca_paper":
        return note + (
            " Alpaca paper accounts are not charged these fees: this is what a "
            "live account would have paid for the same fills."
        )
    if state.trading_mode == "alpaca_live":
        return note + (
            " Alpaca takes them from the account's cash as they accrue and posts "
            "them at the end of the day, so the ledger's own Fees stay $0."
        )
    if state.trading_mode in IBKR_MODES:
        return note + (
            " This run trades at IBKR, which charges by its own schedule: the "
            f"commission it reported for each fill is in the fills' Fee column "
            f"(${ledger_fees:,.2f} so far) and already out of the account's cash. "
            "The estimate above is what the same fills would have cost at Alpaca."
        )
    tracker = state.decision_tracker
    if tracker is None:
        return note
    if tracker.fee_schedule is not None:
        if ledger_fees > costs.total + 0.005:
            return note + (
                f" The simulation charges these fees as each fill lands; its "
                f"${ledger_fees:,.2f} includes fills charged the flat fee it used "
                "before."
            )
        return note + " The simulation charges these same fees as each fill lands: they are its Fees paid."
    per_fill = tracker.trade_cost
    if not per_fill:
        return note
    compared = (
        f", {ledger_fees / costs.total:,.0f}× the Alpaca estimate"
        if costs.total and ledger_fees > costs.total else ""
    )
    return note + (
        f" The simulation charges a flat ${per_fill:,.2f} a fill instead: "
        f"${ledger_fees:,.2f} so far{compared}."
    )


def _fees_description(state: AppState) -> str:
    """The report's line on what the fills were charged."""
    if state.trading_mode == "alpaca_paper":
        return "None: Alpaca paper accounts are not charged regulatory fees"
    if state.trading_mode == "alpaca_live":
        return "Alpaca's, taken from the account's cash"
    if state.trading_mode in IBKR_MODES:
        return "IBKR's commission as reported per fill, taken from the account's cash"
    tracker = state.decision_tracker
    if tracker is not None and tracker.fee_schedule is None:
        return f"${tracker.trade_cost:,.2f} a fill"
    return f"Alpaca's regulatory fees (fee schedule of {ALPACA_EQUITY_FEES.as_of})"


def _trading_costs_panel(state: AppState, rows: list[dict], costs) -> None:
    """What Alpaca would charge for the run's fills (`trading_costs`): the
    total and each fee type, the value traded, and the P&L once they are
    paid; then the same per symbol."""
    if not costs.fills:
        return
    kinds = charged_kinds(costs.schedule)
    net_pnl = _holding_total(rows, "net_pnl")
    ledger_fees = sum(r["fees"] or 0.0 for r in rows)

    st.markdown("**Trading costs** · Alpaca fee estimate")
    total, *fee_cols, traded, net = st.columns(3 + len(kinds))
    total.metric(
        "Fees",
        f"${costs.total:,.2f}",
        f"{costs.bps:.2f} bps of traded value" if costs.bps is not None else None,
        delta_color="off",
        delta_arrow="off",
        help="What Alpaca's pass-through fees on these fills come to, as Alpaca "
        f"posts them: each day's totals rounded up to the cent (exact: "
        f"${costs.accrued:,.4f}).",
    )
    for col, kind in zip(fee_cols, kinds):
        col.metric(FEE_LABELS[kind], f"${costs.by_kind[kind]:,.2f}", help=_FEE_HELP[kind])
    traded.metric(
        "Traded",
        f"${costs.traded_value:,.0f}",
        f"{costs.fills} fill{'' if costs.fills == 1 else 's'}",
        delta_color="off",
        delta_arrow="off",
        help=f"Buys and sells together; ${costs.sold_value:,.0f} of it sold.",
    )
    net.metric(
        "P&L after fees",
        _signed_dollars(net_pnl + ledger_fees - costs.total) if net_pnl is not None else "—",
        help="Closed + open P&L less the Alpaca fee estimate -- what the run "
        "would have made on a live Alpaca account.",
    )
    # Escaped: a caption is markdown, where two $ make LaTeX of what is between.
    agent_note(_trading_costs_note(state, costs, ledger_fees).replace("$", "\\$"))

    with st.expander("Trading costs by symbol"):
        by_symbol = {r["symbol"]: r for r in rows}
        frame = pd.DataFrame(
            [
                {
                    "Symbol": sym,
                    "Traded value": traded_value,
                    **{
                        FEE_LABELS[k]: costs.by_symbol_kind[sym][k] for k in kinds
                    },
                    "Alpaca fees": costs.by_symbol[sym],
                    "bps": costs.by_symbol[sym] / traded_value * 1e4 if traded_value else None,
                    "P&L after fees": (
                        by_symbol[sym]["net_pnl"] + by_symbol[sym]["fees"] - costs.by_symbol[sym]
                    ) if sym in by_symbol and by_symbol[sym]["net_pnl"] is not None else None,
                }
                for sym, traded_value in sorted(
                    costs.traded_by_symbol.items(), key=lambda kv: -kv[1]
                )
            ]
        )
        st.dataframe(
            frame.style.map(_pnl_color, subset=["P&L after fees"]),
            hide_index=True,
            width="stretch",
            column_config={
                "Symbol": st.column_config.TextColumn(pinned=True),
                "Traded value": st.column_config.NumberColumn(format="dollar"),
                **{
                    FEE_LABELS[k]: st.column_config.NumberColumn(format="$%.4f", help=_FEE_HELP[k])
                    for k in kinds
                },
                "Alpaca fees": st.column_config.NumberColumn(
                    format="$%.4f",
                    help="The symbol's share of each day's rounded fee totals, in "
                    "proportion to what its fills accrued -- Alpaca charges the "
                    "account, not the symbol, so the shares are fractions of a cent.",
                ),
                "bps": st.column_config.NumberColumn(
                    format="%.2f", help="Alpaca fees in basis points of the value traded."
                ),
                "P&L after fees": st.column_config.NumberColumn(
                    format="dollar", help="Closed + open P&L less the Alpaca fees."
                ),
            },
        )
        if len(costs.by_day) > 1:
            st.caption(
                "By day: "
                + " · ".join(f"{day:%b %d} ${amount:,.2f}" for day, amount in costs.by_day.items())
            )


def _report_briefing(state: AppState, syms: list[str]) -> dict:
    """The Pre-Market tab's briefing cards for the report: title, the
    generated-at note (with any symbol that failed), and one card per symbol."""
    briefings = dict(state.premarket_briefings or {})
    errors = dict(state.premarket_errors or {})
    phase = state.premarket_phase
    notes = []
    if state.premarket_generated_at is not None:
        generated_et = state.premarket_generated_at.astimezone(market_hours.MARKET_TZ)
        notes.append(f"Generated {generated_et.strftime('%Y-%m-%d %H:%M')} ET")
    notes += [f"failed for {sym}: {errors[sym]}" for sym in syms if sym in errors]
    return {
        "briefing_title": PHASE_TITLES.get(phase, "Pre-Market Briefing"),
        "briefing_note": " · ".join(notes),
        "briefing_cards": [
            _premarket_briefing_html(briefings[sym], sym, phase)
            for sym in syms
            if sym in briefings
        ],
    }


def _report_news_cards(state: AppState, syms: list[str]) -> list[str]:
    """The News tab's cards for the report, one per streamed symbol."""
    cards = []
    for sym in syms:
        sym_state = state.sym(sym)
        if sym_state is None:
            continue
        with sym_state.lock:
            news = list(sym_state.news)
            impacts = dict(sym_state.news_impacts)
            details = dict(sym_state.news_impact_details)
        cards.append(_news_html(news, sym, impacts, details))
    return cards


def _report_option_walls(state: AppState, syms: list[str]) -> list[dict]:
    """The Put/Call Walls tab's chart and read per symbol, from the nearest-expiry
    chain the tab (or the live chart's wall overlay) last stored -- not the tab's
    Expiring choice. A symbol with none yet gets one fetch through the same
    5-minute cache; one that fails is left out."""
    walls = []
    for sym in syms:
        sym_state = state.sym(sym)
        data, history, spot = None, [], None
        if sym_state is not None:
            with sym_state.lock:
                data = sym_state.options_chain
                history = list(sym_state.options_wall_history)
                spot = sym_state.last_price
        if not data:
            try:
                data = fetch_options_walls_data(sym, spot=spot)
            except Exception:
                continue
        if not data or not data.get("strikes"):
            continue
        analysis = get_put_call_walls_and_gamma(
            strikes=data["strikes"],
            calls_oi=data["calls_oi"],
            puts_oi=data["puts_oi"],
            calls_gamma_exposure=data["calls_gamma_exposure"],
            puts_gamma_exposure=data["puts_gamma_exposure"],
            spot=data["spot"],
            wall_history=history,
        )
        walls.append(
            {
                "symbol": sym,
                "fig": build_gamma_chart(data, analysis, sym),
                "expiry": data.get("expiry", ""),
                "fetched_at": data.get("fetched_at", ""),
                "analysis": analysis,
            }
        )
    return walls


def _build_agent_report_html(state: AppState, symbols: list[str]) -> str:
    syms = symbols or list(state.symbols)

    with state.lock:
        agent_log = list(state.agent_log)

    tracker = state.decision_tracker
    tracker_snap = _portfolio_snapshot(state) if tracker else None
    decisions = [asdict(d) for d in tracker_snap["decisions"]] if tracker_snap else []

    live_figs: list[tuple[str, object]] = []
    for sym in syms:
        sym_state = state.sym(sym)
        if sym_state is None:
            continue
        with sym_state.lock:
            bars = list(sym_state.bars)
            trades = list(sym_state.trades)
        if not bars:
            continue
        live_figs.append(
            (
                sym,
                build_chart(
                    bars,
                    sym_state.news,
                    trades,
                    sym,
                    _chart_start(bars, state.show_pre_market),
                    ma_periods=state.ma_periods,
                    show_fib=state.show_fib,
                    show_7d_avg=state.show_7d_avg,
                    show_28d_avg=state.show_28d_avg,
                    show_1y_avg=state.show_1y_avg,
                    mixture_distribution=state.mixture_distribution,
                    mixture_max_components=state.mixture_max_components,
                    predicted_profile=(
                        predicted_open_profile(sym_state, bars)
                        if state.show_predicted_profile
                        else None
                    ),
                    mixture_fit_target=state.mixture_fit_target,
                    daily_bars=sym_state.daily_bars,
                    vwap_style=state.vwap_style,
                    show_candle_body=state.show_candle_body,
                    show_percentile_body=state.show_percentile_body,
                    show_whiskers=state.show_whiskers,
                    decisions=tracker.trade_markers(symbol=sym) if tracker else None,
                    news_impacts=sym_state.news_impacts,
                    fill_gaps=state.fill_gaps,
                    volume_baseline=_volume_baseline(sym, bars, state),
                    model_overlays=model_overlays.live_overlays(
                        sym_state, bars, state.model_overlay_keys,
                    )["items"],
                    candle_patterns=_live_candle_patterns(state, sym_state, bars),
                    show_momentum=state.show_momentum,
                    show_momentum_change=getattr(state, "show_momentum_change", True),
                    minute_momentum_profile=sym_state.minute_momentum_profile,
                    minute_momentum_change_profile=sym_state.minute_momentum_change_profile,
                    **_agent_momentum_kwargs(state, sym_state),
                ),
            )
        )

    performance_fig = None
    performance_stats = None
    agent_start = state.agent_start_time or SESSION_START
    if tracker and (state.trading_mode == "local" or (
        tracker_snap["venue_value"] is not None and not tracker_snap["venue_stale"]
    )):
        points = _portfolio_curve(state, decisions, agent_start)
        markers = decision_markers(decisions, agent_start, points)
        performance_stats = summarize(
            points, decisions, state.starting_budget, tracker_snap.get("venue_value")
        )
        performance_fig = build_performance_chart(points, markers, ", ".join(syms))

    return build_report_html(
        symbols=syms,
        feed=state.feed,
        timeframe=state.timeframe,
        session_start=agent_start,
        starting_budget=state.starting_budget,
        trading_venue=MODE_LABELS.get(state.trading_mode, state.trading_mode),
        fees=_fees_description(state),
        llm_provider=state.llm_provider,
        llm_model=state.llm_model,
        llm_personality=_personality_label(state.llm_personality),
        agent_running=state.agent_running,
        live_figs=live_figs,
        performance_fig=performance_fig,
        performance_stats=performance_stats,
        decisions=decisions,
        agent_log=agent_log,
        news_cards=_report_news_cards(state, syms),
        option_walls=_report_option_walls(state, syms),
        **_report_briefing(state, syms),
    )


def _agent_report_section(symbols: list[str]) -> None:
    state = _get_state()
    st.divider()
    agent_note(
        "Save everything about this run — starting conditions, the briefing and news, "
        "the charts (put/call walls included), and the full decision history — to a "
        "single HTML file."
    )
    if st.button("📄 Generate Report", key="agent_generate_report"):
        with st.spinner("Building report…"):
            try:
                report_html = _build_agent_report_html(state, symbols)
            except Exception as exc:
                st.error(f"Failed to build report: {exc}")
            else:
                label = "_".join(symbols or state.symbols) or "agent"
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                st.session_state["agent_report_html"] = report_html
                st.session_state["agent_report_name"] = f"{label}_agent_report_{ts}.html"

    report_html = st.session_state.get("agent_report_html")
    if report_html:
        st.download_button(
            "💾 Save Report (.html)",
            data=report_html,
            file_name=st.session_state.get("agent_report_name", "agent_report.html"),
            mime="text/html",
            key="agent_report_download",
        )


# The dashboard's half of the Apple Trader form (see `apple_trader_ui`): the
# wording a run about to start needs, as opposed to SimLab's, which is about
# what is worth sweeping.
_APPLE_TRADER_COPY = apple_trader_ui.FormCopy(
    prefix="apple_trader",
    unavailable_suffix="not streamed",
    instrument_help=(
        "The one symbol this run trades.\n\n"
        "- Only symbols a saved model covers are listed — without a model there is "
        "no strategy to run.\n"
        "- It must also be streamed: add it to the sidebar symbols before starting."
    ),
    model_help=(
        "Which saved model the agent runs on — and, with it, which rules. Only the "
        "models fitted on the instrument above are listed."
    ),
    sections={
        "dayrange": (
            "At 9:35 the model forecasts where today's high **H** will land, and the buy "
            "rests well under it, so it fills on a dip.\n\n"
            "- **Unit** — the buy distance is counted in the trailing 14-day ADR (it "
            "scales with how wide recent sessions were) or in the forecast's own "
            "predicted range (it scales with how wide the model thinks *today* will be).\n"
            "- **Sell** — the first of the Exits below: just beneath H, or a distance "
            "above the fill."
        ),
        "dayrange_breach": (
            "**H** is a forecast, and the day can trade straight through it.\n\n"
            "- What happens then is chosen below.\n"
            "- Both levels are rebuilt from the predicted high every time it moves — "
            "live, including under a position that is already open."
        ),
        "dayrange_exits": (
            "Five ways a position gets out before the sell level. The first four are "
            "switched off by a 0 in their first box and measured from the fill.\n\n"
            "- **Stop loss** — sells everything under the fill.\n"
            "- **Momentum fade** — sells part of the position once momentum turns "
            "negative.\n"
            "- **Sell at forming zone** — sells that same part once the price stalls in "
            "a narrow band.\n"
            "- **Time limit** — sells everything on the first bar in profit once the "
            "position has been open that long.\n"
            "- **Rapid SPY drop** — sells everything at market when SPY falls fast, and "
            "buys nothing more that day (its box).\n\n"
            "Both takes can be on: whichever comes first sells, once per position. The "
            "rest is a **runner**, kept for the sell level if that is still far enough "
            "away and sold if the price comes back to the fill (one kept from a take at "
            "a loss is left to the stop). A trade also closes at the sell level or the "
            "closing flatten. None of this is in the notebook's results."
        ),
        "dayrange_skip": (
            "Sessions the agent does not trade at all: no forecast, no order. The forecast "
            "is built for an ordinary day, and on these the news sets the range — "
            "HighLow2 was fitted with most of them left out.\n\n"
            "The box under them holds back buys within any session instead: while the day "
            "is down and net gamma is negative."
        ),
        "dayrange_breaker": (
            "When to stop buying for the day. Three things end it:\n\n"
            "- **A stop** — the day has not gone the way the forecast said.\n"
            "- **A trade that barely paid** — the forecast said the day was wide enough "
            "for the dip to be worth buying, and the trade says otherwise.\n"
            "- **SPY falling** — the market is down from its open by more than a few times "
            "its usual move: buying dips while it falls buys the market's fall too.\n\n"
            "The weak-trade breaker can instead hold the entries only until the forecast is "
            "revised — see the box below. A position held when one trips keeps its exits."
        ),
        "probability": (
            "At the close of every bar the model says how likely it is that a later bar today "
            "trades **0.2 ADR above** this one's close, and the same trees say it again from the "
            "clock and today's volatility alone. The rules trade the difference, the **edge** — "
            "no levels.\n\n"
            "- **Buy** — at market when the edge is at least the entry below, until 15:30.\n"
            "- **Sell** — at the take-profit, at the stop (then no entry for 15 minutes, and "
            "a higher edge needed after it — the circuit breaker below), on a fading edge if "
            "that is switched on, or at the closing flatten.\n\n"
            "Notebook 4's chosen system. Its record at $10,000 a trade after 1 bp a side: "
            "+$1,443 on July–December 2025 (where it was chosen), +$496 on 2026 to 16 October "
            "(349 trades, 68% winners) — inside the placebo spread, and holding AAPL made almost "
            "four times as much."
        ),
        "room": (
            "At the close of every bar from **09:34 to 13:59** the model forecasts how far the "
            "price reaches **up** (the highest high) and **down** (the lowest low) over the next "
            "two hours — the room up and the room down. No levels, no probability.\n\n"
            "- **Buy** — at market while flat, when the room up is at least the entry below × "
            "the room down.\n"
            "- **Sell** — at the take (a share of the room up over the decision bar's close), at "
            "the stop (a multiple of the room down under it), when the two hours are up, or at "
            "the closing flatten.\n"
            "- **Keep** — while the bar would still buy, the take, the stop and the clock do not "
            "sell: the shares are kept and all three start again from that bar's forecast. So "
            "the stop only sells once the buy condition is off.\n"
            "- **Stop loss** — off by default: ADRs under the fill, sold there whatever the "
            "forecast says, and no new buy for 15 minutes.\n\n"
            "Notebook 5's pick, long only, chosen on July–December 2025 (48% of its 180 rule "
            "sets made money there). On 2026 to 16 October: 68 trades, 69% winners, +$1,049 at "
            "$10,000 a trade after 1 bp a side (Sharpe 1.52), beating 90% of placebos — "
            "suggestive, not conclusive; holding AMD over the same hours made +$2,164."
        ),
        "probability_breaker": (
            "What ends or tightens the day's buying.\n\n"
            "- **A stop** raises the edge a buy needs, on top of the 15-minute pause: a stop "
            "says today's reading of the edge was wrong at least once, so the next entry has "
            "to be a clearer one.\n"
            "- **SPY falling** — the market down from its open by more than a few times its "
            "usual move — ends the day's buying. A position held then keeps its exits."
        ),
        "spy_breaker": (
            "When every pair stops buying for the day: SPY down from its open by more than a "
            "few times its usual move. A position held then keeps its exits."
        ),
        "hybrid_levels": (
            "The second vote. From 09:35 a GoodMoments buy also needs the bar to close at or "
            "under the buy level {model}'s rules would rest — this far under its predicted "
            "high. Before 09:35 {model} has no forecast yet, and the edge alone buys.\n\n"
            "- It only votes: {model}'s sell, stop, take and breaker do not apply — every "
            "exit is GoodMoments'.\n"
            "- The level moves through a breach under the rule below, as a {model} run's "
            "would."
        ),
    },
    help={
        "hybrid_buy_k": (
            "How far under {model}'s predicted high the price has to be for {model} to agree "
            "with a GoodMoments buy after 09:35.\n\n"
            "- Starts at **{buy_k}**, {model}'s own buy distance on {ticker} — the level a "
            "{model} run would rest its buy at.\n"
            "- Deeper (bigger) agrees on fewer bars, at better prices; shallower lets more of "
            "GoodMoments' signals through.\n"
            "- Never swept on the hybrid: sweep it on ML Lab's Tuning tab."
        ),
        "model_highlow_goodmoments": (
            "GoodMoments' rules with HighLow as a second vote on every buy after the opening "
            "window.\n\n"
            "- **09:30–09:34**: a buy on GoodMoments' edge alone (HighLow's forecast is made "
            "from these bars).\n"
            "- **From 09:35**: a buy needs the edge *and* the bar's close at or under HighLow's "
            "buy level.\n"
            "- **Selling** is GoodMoments' throughout: take, stop (then 15 minutes without "
            "entries), the optional sale on a fading edge and momentum hold, the closing "
            "flatten.\n"
            "- With no base configuration of its own it opens on GoodMoments' settings and "
            "HighLow's buy distance, unit and breach rule. If HighLow cannot forecast the day, "
            "nothing is bought after 09:35. A restart the same day votes with the forecast the "
            "earlier run made at 9:35, not a new one."
        ),
        "model_hilo_next": (
            "HighLow's day-range rules, with Next2h deciding every buy in place of the momentum "
            "confirmation.\n\n"
            "- **Levels** — HighLow's 9:35 forecast sets the buy and the sell level, and they "
            "move through a breach as on a HighLow run.\n"
            "- **Buying** — a bar at the buy level is bought only while Next2h's forecast room "
            "up over the next two hours is at least the entry below × the room down. Next2h "
            "forecasts from 09:34 to **13:59**, so nothing is bought after that, nor on a half "
            "day, nor on a bar it has no forecast for.\n"
            "- **Selling** is HighLow's: the sell level (at once, with no wait for momentum to "
            "turn), the stop, the forming zone, the time limit, the closing flatten. The "
            "momentum fade needs the confirmation period, so it is off.\n"
            "- With no current configuration of its own it opens on HighLow's, and on Next2h's "
            "entry. It reads both models' inputs (see each one's note).\n"
            "- **AAPL**: Next2h's ratio there has not passed 1.015, so at the shipped 1.047 "
            "nothing is ever bought."
        ),
        "gate_next2h_rr": (
            "In place of the momentum confirmation period: a bar at the buy level is bought "
            "only when Next2h's forecast room up is at least this many times its room down, "
            "both over the next two hours from that bar's close.\n\n"
            "- Opens on Next2h's own current configuration on the symbol, else its shipped rule "
            "(AMD 1.1, MU 0.933, AAPL 1.047 — which AAPL's ratio has not reached).\n"
            "- Higher buys less often, on more lopsided forecasts. Never swept beside HighLow's "
            "levels: sweep it on ML Lab's Tuning tab.\n"
            "- Gates buys only; no exit reads it. Read once, at ▶ Start."
        ),
        "gate_next2h_only": (
            "Skips the buy level: whenever it is flat, the agent buys **at market** on the first "
            "bar where Next2h's entry above passes, whatever the price.\n\n"
            "- One price still counts: at or above the **sell level** it does not buy, since the "
            "next bar would sell it straight back. With the sell set above the fill there is no "
            "such limit.\n"
            "- Buys come much earlier and more often — often on the first bar after 09:35 — and "
            "again right after a sale while the entry still passes. Nothing after 13:59.\n"
            "- The **buy distance** no longer decides a buy. It only sizes the stop, a share of "
            "the gap between it and the sell.\n"
            "- Every exit, breaker and day off is as before; *A buy level the update moved onto "
            "the price waits for a dip* has nothing to read.\n"
            "- Read once, at ▶ Start."
        ),
        "model_goodmoments": (
            "A different strategy from the range models: no levels, a forecast every minute.\n\n"
            "- It reads today's session as the basic plan shows it: **SIP up to 15 minutes ago "
            "and IEX since** (IEX volume scaled to SIP's), fetched from Alpaca every minute "
            "whatever the stream's feed. The notebook read SIP to the minute, so the forecasts "
            "differ a little — most in the 15-minute relative volume.\n"
            "- It also reads last night's option table (rebuilt from the shared option "
            "cache under `data/option_positioning/`, priced the notebook's way, cached under "
            "`data/goodmoments/`) and Yahoo's analyst price targets (refreshed hourly).\n"
            "- **NVDA** also reads QQQ, SMH, AMD, AVGO, TSM and MU the same way, SIP's trade "
            "counts, Yahoo's earnings dates and the nearest expiry's pin; **MU** reads SMH. "
            "A forecast takes about 1.6 s on NVDA, 1 s elsewhere.\n"
            "- At ▶ Start it needs ~130 days of SIP and IEX minute bars (the shared minute "
            "tapes under `data/minute_tapes/`) — fetched in the background when the agent is "
            "started before the open.\n"
            "- A stop does **not** end the day: entries pause for 15 minutes, as in the "
            "notebook.\n"
            "- The edge is measured against a time-and-volatility model the notebook did not "
            "save; it was refitted with the notebook's exact recipe "
            "(`GoodMoments/scripts/export_timevol.py`)."
        ),
        "gm_enter": (
            "How much likelier than the clock and volatility alone the model has to see the "
            "+0.2 ADR rise before buying, in probability points.\n\n"
            "- **0.02** (AAPL's and AMD's notebook pick) — chosen on July–December 2025 among "
            "0.02–0.10; it buys about one and a half times a day.\n"
            "- **0.10** is NVDA's pick (the top of the grid), **0.08** MU's.\n"
            "- Higher trades less often; the notebook found the result did not hang on this "
            "corner of its grid."
        ),
        "gm_take_k": (
            "Sell when a bar reaches this far over the fill, in ADRs (today's 14-session mean "
            "range).\n\n"
            "- **0.2** is the model's own question — two thirds of the notebook's test trades "
            "ended here, most within half an hour.\n"
            "- Checked on each closed bar's high and sold at market after it, so expect a "
            "slightly worse fill than the notebook's resting order.\n"
            "- **0** switches it off.\n"
            "- With **Take follows intraday volatility** on, this is the take at the "
            "session's most volatile minute (09:30)."
        ),
        "gm_take_min_k": (
            "Let the take shrink as the session quietens: the take-profit above at the "
            "session's most volatile minute (the open), this at its quietest, and in between "
            "in proportion to IntradayVolatility's fitted time-of-day curve.\n\n"
            "- Moved every bar and measured from the fill, so a position bought at the open "
            "asks less of the price by midday. On AAPL's curve the take is ~40% of the way "
            "from this number to the take-profit at 09:45, ~16% at 10:30, ~8% at 11:30, at "
            "this number around 15:05, and ~30% back up by 15:59.\n"
            "- The curve is the same every day (fitted on 2023 – Sep 2026), so it does not "
            "know today is busier than usual; the ADR still scales both ends.\n"
            "- Off keeps one take all day (the notebook's rule)."
        ),
        "gm_stop_raise": (
            "After every stop, a buy needs this much more edge for the rest of the session — "
            "the entry plus this × today's stops. Back to the entry at the next session.\n\n"
            "- **0.05** by default: on the stored runs every stop came on an entry within "
            "0.002 of the threshold, and every re-entry after one had an edge 0.099 or more "
            "over it — so it refuses only signals as marginal as the ones that stopped out.\n"
            "- Not swept. Unticked, a stop only pauses entries for 15 minutes (the notebook's "
            "rule).\n"
            "- Does nothing with the stop off."
        ),
        "gm_confirm_bars": (
            "HighLow's momentum confirmation on GoodMoments' rules: the same behaviour table "
            "over this many bars.\n\n"
            "- **Buy** only when the edge calls for it *and* momentum allows: positive, or "
            "neutral with a change that is not negative. Negative momentum (or flat and "
            "turning down) waits.\n"
            "- **At the take**, hold on while momentum is still positive; sell on the first "
            "bar it is not — wherever the price is by then, even back under the take.\n"
            "- **Momentum** is `(close − close N bars ago) / N`, its **change** the average "
            "change of the 1-bar momentum; each is neutral inside ±0.1 × the ticker's mean "
            "one-minute move over last week.\n"
            "- Never gates the stop, the sale on a fading edge or the closing flatten.\n"
            "- Until it can be read (the first N + 2 bars, or before last week's mean move is "
            "known) it neither buys nor sells at the take.\n"
            "- **0** switches it off (the notebook's rule)."
        ),
        "gm_stop_k": (
            "Sell when a bar reaches this far under the fill, in ADRs.\n\n"
            "- **0.75** is AAPL's notebook pick (among 0.2, 0.3, 0.5 and 0.75). Tight stops "
            "(0.2–0.5) sat in the noise; from 0.75 on the result barely changed, and what the "
            "stop bought was a smaller worst drawdown.\n"
            "- **0.5** is AMD's, from the same grid — on a validation half where only one "
            "candidate in nine made money; **0.2** NVDA's (as far as its take), **0.3** MU's.\n"
            "- After a stop no new entry for 15 minutes.\n"
            "- **0** switches it off."
        ),
        "model_next2h": (
            "Its own rules, not the day-range levels: two forecasts of the next two hours — "
            "the highest high and the lowest low — at every bar from 09:34 to 13:59.\n\n"
            "- Both start from the **volatility clock**: the variance usually still to come over "
            "those two hours at this time of day (the last 20 sessions' same minutes), scaled by "
            "today's pace — the session's, the last hour's and yesterday's volatility against "
            "their norms; on an FOMC day by how past FOMC afternoons moved. Each stock has its "
            "own models: **AMD**'s high adds a small LightGBM model (option walls and gamma, the "
            "pre-market's range, the week's analyst actions…) and its low is the clock alone; "
            "**MU**'s high is the clock alone and its low adds a small XGBoost model (implied "
            "volatility, the 60-day move, pre-market volume, the correlation with LRCX, SMH's "
            "move today…); **AAPL**'s is built as MU's, its low reading implied volatility, "
            "the ADR against its 60-session level, yesterday's range, the session's volatility "
            "and volume, the 60-day move and the 28-session average close.\n"
            "- It reads today's session as the basic plan shows it: **SIP up to 15 minutes ago "
            "and IEX since**, and this morning's pre-market the same way, fetched from Alpaca "
            "every minute whatever the stream's feed. The notebook read SIP to the minute, so "
            "the forecasts differ a little.\n"
            "- It also reads last night's option table (the shared option cache) and, for AMD, "
            "Yahoo's analyst actions; MU's also reads LRCX's history, SMH's tapes "
            "and the last 20 pre-markets; AAPL's reads its own "
            "tapes and the option table only. At ▶ Start it needs "
            "~130 days of SIP and IEX minute bars "
            "(the shared minute tapes under `data/minute_tapes/`), fetched in the background "
            "when the agent is started before the open; its own cache is `data/next2h/`.\n"
            "- Not on half days: the model was fitted on full sessions."
        ),
        "next2h_rr": (
            "Buy when the forecast room up is at least this many times the room down "
            "(both as log distances from the bar's close).\n\n"
            "- **1.1** is AMD's notebook 5 pick, among 1.0–1.25 on July–December 2025.\n"
            "- **0.933** is MU's: its forecast room up is almost never above the room down "
            "(the ratio sits at 0.86–0.98), so its notebook placed the threshold on MU's own "
            "ratio — the 80th percentile — after its headline rule (which sold short) had "
            "lost on the test. 420 test trades, +$884 against +$3,803 holding MU.\n"
            "- **1.047** is AAPL's, the 75th percentile of its own ratio (median 1.02), on a "
            "long-only grid its notebook declared before the test: **no test trade** — the "
            "refitted models' ratio never passed 1.015 — and none of its 45 rule sets made money on validation. Lower it only as an "
            "experiment.\n"
            "- Higher buys less often, on more lopsided forecasts."
        ),
        "next2h_take_k": (
            "Sell when a bar trades this share of the forecast room up over the decision bar's "
            "close — the take is fixed when the buy is decided.\n\n"
            "- **0.75** is AMD's notebook pick, among 0.5, 0.75 and 1; **1** MU's and AAPL's.\n"
            "- Checked on each closed bar's high and sold at market after it, so expect a "
            "slightly worse fill than the notebook's resting order.\n"
            "- **0** switches it off."
        ),
        "next2h_stop_k": (
            "Sell when a bar trades this many forecast rooms down under the decision bar's "
            "close.\n\n"
            "- **3** is every notebook's pick, the widest of 0.5–3: it caught 3% of AMD's test "
            "trades (6% of MU's); without one AMD's test made about the same "
            "(+$1,108).\n"
            "- **0** switches it off."
        ),
        "next2h_adr_stop_k": (
            "Sell when a bar trades this many ADRs under the price you bought at — even while the "
            "buy condition is still on, which the stop beside it does not do.\n\n"
            "- The ADR is the last 14 sessions' average high-to-low range: with an ADR of 5%, "
            "**0.5** sells about 2.5% under the fill.\n"
            "- It stays where it is when the position is kept on new levels.\n"
            "- After it, no new buy for **15 minutes**; without the pause the same forecast would "
            "buy straight back.\n"
            "- Over 59 sessions to 24 December 2026 no size clearly beat none. **0.5** sold 4 "
            "times on AMD and 3 on MU, and made \\$700–800 less on each at \\$100,000; under about 0.4 "
            "it often cost more.\n"
            "- **0** switches it off."
        ),
        "next2h_hold_minutes": (
            "Sell this many minutes after the decision when neither the take nor the stop "
            "has: **120** is the window both forecasts are about. A position decided after "
            "about 13:55 meets the closing flatten first."
        ),
        "gm_exit": (
            "Also sell when the edge falls under this number.\n\n"
            "- **Off** is the notebook's pick on AAPL, AMD and NVDA: what neither the take nor "
            "the stop closes is held to the close. MU's picked **−0.02**.\n"
            "- It has to sit below the entry."
        ),
        "model_highlow": (
            "The day-range rules on HighLow's predicted high and predicted range.\n\n"
            "- It anchors on the 9:35 price, so its range is usually **narrow** and "
            "distances counted in the predicted range sit close together.\n"
            "- The shipped buy/sell distances are ML Lab Tuning picks, in sample.\n"
            "- At 9:35 it needs ~150 sessions of Alpaca SIP minute history: the first "
            "run fetches it (tens of seconds) and caches it under `data/highlow/`."
        ),
        "skip_events": (
            "Checked when the opening window closes, before the forecast.\n\n"
            "- **Day after earnings** — the first session after the symbol's report "
            "(Yahoo's earnings dates).\n"
            "- **CPI release**, **Jobs report (NFP)** — BLS days, 08:30 ET, from "
            "`agent_stonks/calendars/shock_days.csv`. BLS's dates run to December 2026; "
            "add 2027's when they are published (the log says when they run out).\n"
            "- **Market shock**, **Geopolitical shock** — flagged by the pre-market "
            "briefing for the symbol (shown in red on the Pre-Market tab). Without a "
            "briefing only the calendar can say so, and its shock rows end on 25 Sep 2026. "
            "A briefing still being written at 9:35 is waited for up to 10 minutes."
        ),
        "model_highlow2": (
            "The day-range rules, unchanged, on HighLow2's predicted high and predicted "
            "range.\n\n"
            "- It reads this morning from **IEX** — the first five minutes and the open "
            "— plus the pre-market (SIP to 09:19, IEX to 09:29) and last evening's "
            "after-hours, so the stream's feed does not change its forecast.\n"
            "- It was fitted **without shock days** (the day after earnings, jobs-report "
            "days): on those it forecasts an ordinary day's width.\n"
            "- AAPL's buy/sell distances are an ML Lab Tuning pick on two weeks (2026-10-04), "
            "and a weak one.\n"
            "- At 9:35 it needs ~150 sessions of Alpaca SIP and IEX minute history, "
            "extended hours included: the first run fetches it (tens of seconds) and "
            "caches it under `data/highlow2/`."
        ),
        "model_highlow3": (
            "Requires all five 09:30–09:34 ET bars for both AAPL and QQQ. AAPL uses "
            "the trader's opening tape. QQQ uses IEX until delayed SIP is available "
            "around 09:50, so a later chart can differ from the live forecast. "
            "Alpaca history is cached in `data/minute_tapes/`. The notebook's "
            "separate trading policy lost 9.71% after costs in its paper simulation."
        ),
        "model_medianmove": (
            "The day-range rules, unchanged, on no model at all — the baseline the HighLow "
            "models are measured against.\n\n"
            "- At 9:35 the predicted high is the 9:35 price plus the **median** move up of the "
            "last 60 sessions (each session's high over its own 9:35 price, in its 14-day "
            "range), the low that price less the median move down — scaled by today's 14-day "
            "range and widened where needed to the first five minutes' high and low.\n"
            "- Run it on the same instrument and days as a HighLow model to see what the "
            "model adds.\n"
            "- Its distances were never swept: they start from the shared defaults. Sweep "
            "them on ML Lab's Tuning tab, as the notebooks tune every baseline's rule on its "
            "own.\n"
            "- It reads HighLow's SIP history, cached under `data/highlow/` (the first run "
            "fetches it, tens of seconds) — on MU, IEX openings, as HighLow does."
        ),
        "buy_k": (
            "How far under the predicted high the entry rests.\n\n"
            "- {ticker} starts at **{buy_k}** on this model — the most profitable cell of "
            "a buy × sell grid replayed in ML Lab over two or three weeks of {ticker} tape and "
            "summed. A model never tuned on {ticker} starts from notebook 05's sweep.\n"
            "- Shallower entries fill on more days; deeper ones pay a better price on fewer.\n"
            "- It was picked on the sessions it was scored on: the best-evidenced starting "
            "point, not an edge."
        ),
        "sell_k": (
            "Where the exit rests, below the same predicted high.\n\n"
            "- {ticker} starts at **{sell_k}** on this model, from the same sweep.\n"
            "- It must be the smaller of the two numbers — the higher price.\n"
            "- A day that never reaches it is held to the closing flatten."
        ),
        "sell_mode": (
            "Where the sell rests; the box beside it says how far.\n\n"
            "- **Below H** — under the same predicted high as the buy, in the buy's unit.\n"
            "- **Above the fill** — a fixed distance above the price actually paid, so "
            "the target is the same for every trade however deep the fill. Counted in the "
            "predicted range or in ADRs, whichever the buy is counted in — in ADRs it does "
            "not depend on how wide the model calls the day.\n"
            "- Above the fill a breach of the forecast moves the buy level, not the sell.\n"
            "- The stop, a share of the predicted gain, is a share of this distance, in "
            "its unit.\n"
            "- Above the fill was never swept on {ticker}: compare it on ML Lab's Tuning "
            "tab first."
        ),
        "sell_gain_k": (
            "How far above the fill the sell rests, in the unit the list names.\n\n"
            "- It opens on **{sell_gain_k}**, the gap between {ticker}'s two levels — in "
            "the buy's unit, the same target as the sell under H for a fill at the buy "
            "level.\n"
            "- Under the predicted range the unit is the one at the first fill: a "
            "breach widening the range later does not move it.\n"
            "- Before a fill the chart draws it this far above the buy level."
        ),
        "level_unit": (
            "What one unit of the buy distance — and of the sell, unless it names its "
            "own — is worth in dollars.\n\n"
            "- **ADR** — this symbol's trailing 14-day average daily range. Fixed for "
            "the session, and no part of the model's output.\n"
            "- **Predicted range** — `predicted high − predicted low` from the same "
            "forecast, so a day the model calls wide gets wider distances. With an "
            "intraday update on it *widens* as the day breaches its forecast, spreading "
            "the levels apart; a stop stays fixed in dollars at the fill.\n\n"
            "The shipped distances were swept in ADRs — under the predicted range they "
            "are starting points only."
        ),
        "breach_update": (
            "What replaces the predicted high once the session trades through it. The "
            "model cannot be re-run intraday — its features are a fixed five-minute window.\n\n"
            "- **Hold the 9:35 forecast** — it stands whatever the tape does. The "
            "notebook's rule, and the one the distances were swept under.\n"
            "- **Move to the extreme so far** — the breached side moves to the session's "
            "own high (or low) and the other side moves with it, so the range keeps its "
            "width and follows the day. The other side never passes "
            "a price the session has already printed. It never leads the tape: one move "
            "late, but it never claims a high the day has not made.\n"
            "- **Brownian extension** — past the extreme, by what a driftless random walk "
            "with this ADR's volatility would still cover before the close: half an ADR "
            "with the whole day left, nothing at the bell. It leads the tape, and pays "
            "for that with a sell level the day may never come back up to.\n\n"
            "- **Conditional Brownian extension** — every breach moves to the extreme so "
            "far, as above; only a breach that *holds* — 2 bars in a row, each at least "
            "0.05 ADR past the level it broke (both numbers set below it) — is then "
            "extended the Brownian way. A breach the price takes back sooner just leaves "
            "the range at the extreme.\n"
            "- **Hybrid Brownian extension** — the Brownian extension, with the day's own "
            "high and low as a handle: the whole range moves towards the Brownian target "
            "only as far as it can while still holding both. On a narrow day that is the "
            "whole reach; as the day widens, less of it; once the day is as wide as the "
            "range, none — a further breach then moves to the extreme so far, and the "
            "range is the session's own.\n\n"
            "How much of the reach an extension adds, and whether it shrinks as the "
            "session runs down, are set below it.\n\n"
            "The moving policies keep the range as wide as the unit the levels are "
            "counted in — the 9:35 predicted range, or the ADR — and move the other side "
            "with the breached one. The range only widens when that would put the other "
            "side past a price the session has already traded. "
            "None of the updating policies has been swept.\n\n"
            "The default is the extreme so far, on every instrument — unless the pair's "
            "base configuration says otherwise."
        ),
        "breach_hold_bars": (
            "How many bars in a row a breach has to keep trading past the predicted level "
            "it broke before the conditional policy extends it. The first breaching bar "
            "counts, so 2 means the breach and the bar after it; 1 extends any breach "
            "deep enough on its own bar."
        ),
        "breach_hold_k": (
            "How far past the broken level — in ADRs, like the extension itself — each of "
            "those bars has to trade: its high above a broken high, its low under a "
            "broken low. The level is the one the breach broke, however far the range "
            "has since moved to the extreme. A bar still outside but by less starts the "
            "count again; a bar back inside the level ends the breach."
        ),
        "breach_reach_k": (
            "How much of the Brownian reach the extension adds past the extreme.\n\n"
            "- **1** — the whole reach: what a driftless walk is expected to add on "
            "average. Skewed — most days add less and a few much more — so a sell hung "
            "there is reached only about one breakout in three.\n"
            "- **0.5** — half of it, reached about 60% of the time.\n"
            "- **0** — no extension: the extreme so far.\n\n"
            "Measured on 399 breakouts across 9 tickers (Sep–Nov 2026)."
        ),
        "breach_decay": (
            "Without it the extension is what was left at the minute of the breach and "
            "stays there: a 10:00 breach still holds half an ADR at 15:00.\n\n"
            "With it, each bar the extended side comes in to the session's extreme plus "
            "the reach left *now*. It only comes in, never inside the extreme, and both "
            "levels come down with it — towards a sell the day can still reach, away "
            "from a buy under the price."
        ),
        "breach_rearm": (
            "A forecast update moves both levels. On a breakout bar the buy level can land "
            "at or over where that bar traded — above the breakout itself when the "
            "extension is bigger than the buy distance — and the same bar would buy at "
            "once.\n\n"
            "With this on, such a level waits: it buys only after a bar has traded wholly "
            "above it and the price has come back down to it. A bar that reached the old "
            "level anyway still buys."
        ),
        "contain_range": (
            "Keeps the forecast wide enough to hold what the session has printed.\n\n"
            "- The 9:35 forecast is already clipped to the first five minutes; this keeps "
            "that true all day.\n"
            "- If the session trades above the predicted high or below the predicted low, "
            "the forecast widens to hold it.\n"
            "- It never leads the tape — it only stops the levels being measured from a "
            "price the day has already passed.\n\n"
            "With it on, *hold the 9:35 forecast* moves a breached side to the extreme "
            "too; *move to the extreme so far* still differs by moving the other side "
            "with it."
        ),
        "breach_exit": (
            "The position is a bet that the day tops out near the predicted high.\n\n"
            "- **On** — a bar that trades clean through that high closes the position at "
            "market: the bet is settled, at a better price than the sell level.\n"
            "- **Off** — the breach moves the forecast instead. Under *Brownian "
            "extension* that carries the sell level past the bar, so the position rides "
            "on and can give the gain back.\n\n"
            "Measured against the high as it stood when the bar opened, and checked after "
            "the sell level — a breach that also reached the target logs as the target."
        ),
        "position_pct": "The share of available cash each entry spends.",
        "scale_in": (
            "Adds to an open position on the way down, while the cash left over can "
            "pay for at least one more share.\n\n"
            "- Each buy spends *Position size* of the cash that is left.\n"
            "- After every buy the next one rests **Next buy step** lower — 0.55, "
            "0.65, 0.75… at a 0.1 step — and selling the whole position puts it back "
            "at the buy distance.\n"
            "- The stop sits its usual distance under **the last actual fill**, so "
            "the next buy is placed only while it is above that stop.\n"
            "- An add fills only on a bar that closes **under the last fill**, so "
            "every buy is lower than the one before.\n"
            "- The target, the momentum take and the breakeven measure from the "
            "average cost.\n"
            "- Needs a position size under 100%."
        ),
        "buy_step_k": (
            "How much further below H each buy moves the next one, in the same units "
            "as the distances.\n\n"
            "- At 0.1 a buy distance of 0.55 becomes 0.65 after the first buy, 0.75 "
            "after the second…\n"
            "- Selling the whole position resets it to the buy distance; a partial "
            "take does not.\n"
            "- A step at or past the stop distance never adds: the stop is hit first.\n"
            "- **0** — the old rule: each buy half-way to the bottom of the range "
            "(the predicted low, or one ADR under H). 0.40 → 0.70 → 0.85…"
        ),
        "stop_gain_fraction": (
            "The stop loss: sells everything when a bar's low reaches this share of the "
            "**predicted gain** under the fill.\n\n"
            "- Predicted gain = `buy − sell`: the gap between the levels, and the most a "
            "target exit can pay.\n"
            "- 0.5 risks \\$0.50 for every \\$1.00 the trade plays for — "
            "on any instrument, at any levels.\n"
            "- Starts at **{stop_gain_fraction}**: the stop ML Lab tuned with this model "
            "and instrument's levels, or the shared default for a pair it did not.\n"
            "- After a stop the agent stops; press ▶ Start Agent to trade again.\n"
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
            "- **Below the sell level**, in profit or at a loss: sell the *Take on "
            "negative momentum* share while momentum is negative and its change neutral "
            "or negative (still dropping, or dropping faster).\n"
            "- Never gates the stop loss, the runner's breakeven or the closing "
            "flatten.\n"
            "- Until it can be read (the first N + 2 bars, or before last week's "
            "mean move is known) nothing is bought or sold at the levels.\n"
            "- 0 switches it off, and with it the momentum fade exit — the forming-zone "
            "exit needs no momentum read and stays on."
        ),
        "take_fraction": (
            "How much of the position the momentum fade sells, below the sell level, in "
            "profit or at a loss: once momentum over the *Momentum confirmation period* "
            "is negative and its change neutral or negative — the price still dropping, "
            "or dropping faster.\n\n"
            "- The forming-zone exit sells this same share.\n"
            "- The rest rides on as a runner — unless the sell level is under "
            "{hold_min_gain_k} × {unit} above the fill, when everything is sold.\n"
            "- Whole shares, rounded down, and at least one.\n"
            "- **0** switches the momentum fade off, and the forming-zone exit with it."
        ),
        "no_buy_down_negative_gamma": (
            "No buy — the first or one lower down — on a bar that closes under the session's "
            "open while net gamma at that close is negative too: the quote's **Momentum (day)** "
            "and **Net Gamma** cards both red. Dealers short gamma sell into a fall rather "
            "than buy it.\n\n"
            "- Either one positive lets the buy through; each bar is judged again.\n"
            "- Net gamma is the chart panel's value for that bar: the nearest expiry's options "
            "chain (yfinance) priced at the bar's close. Until the first chain arrives the buy "
            "is not stopped, and the log says so once.\n"
            "- Sells are never held back."
        ),
        "no_buy_spy_fall_k": (
            "Stops buying for the rest of the session once SPY is down from its open by more "
            "than this many times its **usual move** for that time of day. It catches a market "
            "that turns after the open, which the pre-market shock check cannot see.\n\n"
            "- Read at every bar's close from 09:35, whether or not a buy is in sight: a fall "
            "SPY recovers from still ends the day's buying.\n"
            "- Holds for the rest of the session, whatever **Only until the forecast is "
            "revised** says — that box is about this ticker's forecast, not the market.\n"
            "- No first buy and no buy lower down. A position already held keeps its exits; "
            "sells are never held back.\n"
            "- The usual move is the median size of SPY's move from the open at that minute "
            "over the last 20 sessions.\n"
            "- **3** trips on about a quarter of sessions, half of them by 10:00. Over the "
            "year to 2026-12-02, AAPL, AMD, NVDA and MU did 0.2–0.3 points worse from the "
            "trip to the close than from the same minutes on every day. **4** trips on about "
            "one session in seven.\n"
            "- **Trade again** on the Portfolio tab lifts it; it then trips again only on a new "
            "fall, once SPY has been back within the limit.\n"
            "- If SPY cannot be read it does not trip, and the log says so once."
        ),
        "sell_on_spy_drop_k": (
            "Sells the whole position at market when SPY falls more than this many times "
            "its **usual 10-minute move** within 10 minutes, then buys nothing more that "
            "session — as if a stop had been hit. A position held through a sudden market "
            "slide gets out instead of waiting for its own stop.\n\n"
            "- Read at every bar's close from 09:35 while something is held. With nothing "
            "held it does nothing: it is an exit, not a circuit breaker.\n"
            "- The bar's own exits come first: if the stop or the take sells on that bar, "
            "that is the sale, and the session still stands down.\n"
            "- The usual move is the median size of SPY's 10-minute change at that minute "
            "over the last 20 sessions.\n"
            "- **10** fires on about one session in eleven. Over the year to 2026-12-02, "
            "AAPL, AMD, NVDA and MU did 0.3–0.9 points worse from then to the close than "
            "from the same minutes on every day.\n"
            "- **Trade again** on the Portfolio tab lifts the stand-down; it fires again "
            "only after SPY has been back within the limit.\n"
            "- If SPY cannot be read it does not sell, and the log says so once."        ),
        "time_limit_minutes": (
            "A position still open this many minutes after the first buy — the sell level "
            "(on GoodMoments, the take) not reached — is sold on the first bar that closes "
            "above the fill, whatever the gain.\n\n"
            "- Under the fill it is held, and sold on the first bar back above it — or at "
            "the stop or the closing flatten.\n"
            "- A buy lower down (scale-in) does not restart the clock; the fill it must "
            "beat is then the average cost.\n"
            "- 0 switches it off."
        ),
        "take_after_minutes": (
            "Neither take sells until this many minutes have passed since the last "
            "buy.\n\n"
            "- Before that a negative momentum read or a zone is left alone; the stop "
            "covers the downside.\n"
            "- A buy lower down (scale-in) starts the wait again.\n"
            "- 0 takes from the first bar after the buy."
        ),
        "zone_min_bars": (
            "How many bars the price must stay inside the band before it counts as a "
            "stall, and the exit sells the momentum fade's share.\n\n"
            "- A zone counts only if it reached its length **after the last buy** — "
            "a buy into a stretch that was already flat is not sold for it.\n"
            "- The chart's **Stall-zone levels** pattern draws the same zone as a grey "
            "box; 20 is its default, about 4 zones a session, almost none before 10:00.\n"
            "- **0** switches this exit off."
        ),
        "zone_width": (
            "How far apart the zone's closes may be, in typical minute moves — the "
            "ticker's mean |one-minute move| over last week.\n\n"
            "- 3 is the chart's default. Wider finds more, longer zones."
        ),
        "min_win_k": (
            "After a trade closes for no more than this many × {unit} **per share**, nothing "
            "else is bought today.\n\n"
            "- {ticker} starts at **{min_win_k}** — per instrument, since it only means "
            "something against that symbol's own buy/sell pair.\n"
            "- Judged over the whole position: a momentum take and its runner count as "
            "one trade.\n"
            "- Catches trades that were not losses but were not worth the risk either, "
            "including a runner sold back at the fill.\n"
            "- At or above `buy − sell`, every trade stands the session down — a "
            "one-trade-a-day rule.\n"
            "- Greyed out while the box above is unticked."
        ),
        "min_win_on": (
            "Unticked, a trade that barely paid does not end the day: the levels re-arm "
            "after every trade, and only a stop stands the session down.\n\n"
            "- The threshold below is kept for when it is ticked again."
        ),
        "breaker_until_revised": (
            "What the circuit breaker — a trade that barely paid — holds the entries "
            "for.\n\n"
            "- **Unticked** — the rest of the session.\n"
            "- **Ticked** — only until the session trades through the predicted high or low "
            "and the forecast is revised (by the breach rule above, or by containment). The "
            "revised forecast is a new claim about the day, so its levels are armed again; a "
            "breaker that trips after that pauses again.\n"
            "- With the 9:35 forecast held all day and containment off nothing revises it, "
            "so ticked or not the breaker holds for the day.\n"
            "- A stop always ends the day's buying and stops the agent.\n"
            "- Not swept."
        ),
    },
)

# Orchestra's form: the same knobs (and the same wording for them) as Apple
# Trader's under its own widget-key prefix, so its settings are its own, plus
# the wording for its pairs.
_ORCHESTRA_COPY = dc_replace(
    _APPLE_TRADER_COPY,
    prefix="orchestra",
    sections={
        **_APPLE_TRADER_COPY.sections,
        "dayrange_breaker": (
            "When a pair stops buying for the day. Three things end it:\n\n"
            "- **A stop** — the day has not gone the way the pair's forecast said; that "
            "day-range pair alone, the others go on.\n"
            "- **A trade that barely paid** — the forecast said the day was wide enough "
            "for the dip to be worth buying, and the trade says otherwise; that pair alone.\n"
            "- **SPY falling** — the market is down from its open by more than a few times "
            "its usual move: every pair, GoodMoments ones too.\n\n"
            "The weak-trade breaker can instead hold the pair's entries only until its "
            "forecast is revised — see the box below. A position held when one trips keeps "
            "its exits."
        ),
        "selection": (
            "Once a session, at **09:34 ET** — four opening minutes in, one bar before "
            "the forecasts — Orchestra narrows its pairs to the day's candidates. The "
            "rest sit the day out: they are not read and never forecast.\n\n"
            "- Reads the pre-market briefing (bias, confidence) — only if one was asked "
            "for in the Pre-Market tab; without it no pair is left out as bearish — the "
            "earnings calendar, and the opening gap on the daily ADR.\n"
            "- Ranks what is left by what a target exit pays as a share of the price "
            "(`buy − sell` ADRs over the price; a GoodMoments pair's take; a Next2h "
            "pair's take × the room up its first forecast typically gave on its notebook's "
            "test sessions, since its own comes a bar after the pick), best first.\n"
            "- Nothing is read before the pick, so a GoodMoments pair — which could buy "
            "from 09:30 — trades from 09:34.\n"
            "- The Candidates tab shows the pick — provisional until 09:34, then the "
            "one Orchestra made. A restart keeps it."
        ),
        "pairs": (
            "Every pair forecasts its own **H** at 9:35 and rests its own buy and sell "
            "below it, in the same unit.\n\n"
            "- **Buy / Sell** — each pair's own distances, starting from its tuned pair.\n"
            "- **Stop** — each pair's stop loss, as a share of its predicted gain "
            "(`buy − sell`) under the fill (0 = off), starting from its tuned stop.\n"
            "- **Confirm** — each pair's momentum confirmation period, in bars (0 = off), "
            "starting from its base configuration: ML Lab's tuning picks it per pair.\n"
            "- **Budget %** (Split only) — the pair's share of the budget.\n"
            "- **Next2h** (HiLo Next only, in place of Confirm) — the room up over the next "
            "two hours a buy at the level needs, as a multiple of the room down.\n"
            "- Everything below the tables is shared by every day-range pair — the "
            "circuit breaker too; the position size, the time limit, the days off and the "
            "negative-gamma rule by every pair."
        ),
        "signal_pairs": (
            "The GoodMoments pairs — GoodMoments and HighLow + GoodMoments — read their "
            "edge at the close of every bar and buy at the market when it is at the entry.\n\n"
            "- **Entry / Take / Stop / Confirm** — each pair's own, starting from its base "
            "configuration (or the shipped defaults). Confirm is the momentum confirmation "
            "period in bars, 0 = off.\n"
            "- **HighLow buy** (the hybrid only) — after the opening window a "
            "buy also needs the close at or under the voting model's buy level, this × its unit "
            "under the predicted high.\n"
            "- **Budget %** (Split only) — the pair's share of the budget.\n"
            "- Everything else — the take's fall with volatility, the sale on a fading edge, "
            "the circuit breaker — is the pair's own configuration. "
            "The position size, the time limit, the days off and the negative-gamma rule "
            "below are Orchestra's.\n"
            "- A stop pauses only that pair's buys for 15 bars; it does not stop the agent.\n"
            "- Read once, at ▶ Start."
        ),
        "room_pairs": (
            "The Next2h pairs forecast, at the close of every bar from **09:34 to "
            "13:59**, how far the price reaches up and down over the next two hours — the "
            "room up and the room down — and buy at the market when there is enough more "
            "room up.\n\n"
            "- **Entry** — the room up a buy needs, as a multiple of the room down.\n"
            "- **Take / Stop** — the take as a share of the room up over the decision bar's "
            "close, the stop as rooms down under it (0 = off).\n"
            "- **Stop loss** — ADRs under the fill (0 = off): sold there even while the bar would "
            "still buy, and the pair buys nothing for 15 minutes after it.\n"
            "- **Out after** — sold this many minutes after the decision if neither came.\n"
            "- Each starts from the pair's base configuration, else its stock's shipped rule.\n"
            "- **Budget %** (Split only) — the pair's share of the budget.\n"
            "- The position size, the days off, the negative-gamma rule and the SPY breakers "
            "below are Orchestra's. The time limit is not: the pair's own clock is Out after.\n"
            "- While the bar would still buy, none of the three sells: the shares are kept and "
            "the take, the stop and the clock start again from it. A stop that does sell stands "
            "nothing down: the pair may buy again from the next bar.\n"
            "- Read once, at ▶ Start."
        ),
    },
    help={
        **_APPLE_TRADER_COPY.help,
        "mode": (
            "**Race** — every pair watches for its buy, and the first whose buy fills buys "
            "with the position size below. Another pair whose buy fills while it holds buys "
            "too, with the same share of the cash left — as long as a share fits in it, and "
            "only one pair per symbol. When two buys fill on the same bar, the pair with the "
            "higher average profit a session in ML Lab's tuning goes first. A stop-out stands "
            "that pair down for the day and the others race on (a GoodMoments pair's stop "
            "only pauses that pair, a Next2h pair's not even that).\n\n"
            "**Split** — every pair trades at once, each on its own share of the budget "
            "(the Budget % column). A pair sizes every buy off the cash its share has "
            "left, and holds only the shares it bought itself. The budget is what the "
            "account is worth at the first bar after the open. A stop-out stands that "
            "pair down for the day, and the others keep trading. No 09:34 candidate pick."
        ),
        "pair_budget_pct": (
            "Split only: this pair's share of the budget, in percent. Together at most "
            "100; what is left stays in cash. Position size below is then a share of "
            "the pair's own cash, not of the account's."
        ),
        "pairs": (
            "The (ticker, model) pairs Orchestra watches — AAPL on HighLow and AAPL on "
            "HighLow2 are two pairs. Day-range pairs rest levels under "
            "their 9:35 forecast; GoodMoments pairs (GoodMoments and the hybrid on it) "
            "buy on their edge; Next2h pairs on their two-hour room up against room "
            "down. HiLo Next is a day-range pair whose buys also need Next2h's entry. "
            "The defaults are the pairs ML Lab's "
            "tuning has picked levels for. In a race, buys that fill on the same bar go "
            "to the pair with the higher average profit a session in ML Lab's tuning "
            "first (listed under the picker), whatever order they are picked in. Every "
            "pair's ticker must be streamed."
        ),
        "pair_stop_gain_fraction": (
            "Per pair: sells everything when a bar's low reaches this share of the pair's "
            "predicted gain (`buy − sell`) under the fill — 0.5 risks \\$0.50 for every "
            "\\$1.00 the trade plays for. 0 switches it off for this pair. Starts from the "
            "stop ML Lab tuned with the pair's levels. A stop-out stands only this pair down "
            "for the rest of the day; the other pairs go on. A running Orchestra takes a "
            "change on ▶ Start."
        ),
        "pair_confirmation_bars": (
            "Per pair: the momentum confirmation period, in bars — the look-back over which "
            "the behaviour table gates this pair's buy at the buy level, its sale at the sell "
            "level and its momentum take. 0 switches it off for this pair, and the momentum "
            "take with it. Starts from the pair's base configuration. A running Orchestra "
            "takes a change on ▶ Start."
        ),
        "pair_gate_next2h_rr": (
            "Per HiLo Next pair, in place of the momentum confirmation: a bar at the buy level is "
            "bought only when Next2h's forecast room up is at least this many times its room "
            "down. Nothing is bought after 13:59, its last forecast. Starts from the pair's "
            "current configuration, else Next2h's on the symbol. A running Orchestra takes a "
            "change on ▶ Start."
        ),
        "pair_gate_next2h_only": (
            "Per HiLo Next pair: ticked, it has no buy level and buys at market on any bar where "
            "Next2h's entry passes and the price is under its sell level. The buy distance then "
            "only sizes its stop, and *Buy again lower* counts its step from the last fill. "
            "Starts from the pair's current configuration. A running Orchestra takes a change on "
            "▶ Start."
        ),
        "pair_gm_confirm_bars": (
            "Per pair: HighLow's momentum confirmation on GoodMoments' rules, in bars — a "
            "buy waits until momentum allows it, and a reached take is held while momentum "
            "is still positive. 0 switches it off."
        ),
        "min_win_k": (
            "After a trade closes for no more than this many × {unit} **per share**, that "
            "pair buys nothing else today; the other pairs keep trading.\n\n"
            "- One threshold for every day-range pair (a GoodMoments pair keeps its own "
            "circuit breaker).\n"
            "- Judged over the whole position: a momentum take and its runner count as "
            "one trade.\n"
            "- At or above a pair's `buy − sell`, every trade stands that pair down — a "
            "one-trade-a-day rule.\n"
            "- Greyed out while the box above is unticked."
        ),
        "min_win_on": (
            "Unticked, a trade that barely paid stands no pair down: each pair's levels "
            "re-arm after every trade.\n\n"
            "- The threshold below is kept for when it is ticked again."
        ),
        "breaker_until_revised": (
            "What the circuit breaker — a trade that barely paid — holds that pair's "
            "entries for.\n\n"
            "- **Unticked** — the rest of the session.\n"
            "- **Ticked** — only until the session trades through the pair's predicted high "
            "or low and its forecast is revised (by the breach rule above, or by "
            "containment). The revised forecast is a new claim about the day, so the pair's "
            "levels are armed again; a breaker that trips after that pauses it again.\n"
            "- With the 9:35 forecast held all day and containment off nothing revises it, "
            "so ticked or not the breaker holds for the day.\n"
            "- A stop always ends that pair's buying for the day; the other pairs go on.\n"
            "- Not swept."
        ),
        "pair_gm_enter": (
            "Per pair: the edge a buy needs — the model's probability of a +0.2 ADR rise "
            "before the close, minus the time-and-volatility model's. Higher buys less often."
        ),
        "pair_gm_take_k": (
            "Per pair: the take-profit, in ADRs over the fill. 0 switches it off. When the "
            "pair's own configuration has the take follow the intraday volatility curve, "
            "this is the take at the session's most volatile minute; it falls to the "
            "configuration's quietest-minute take, or to this if that is lower."
        ),
        "pair_gm_stop_k": (
            "Per pair: the stop, in ADRs under the fill. 0 switches it off. A stop pauses "
            "that pair's buys for 15 bars (and, with the pair's circuit breaker, raises its "
            "entry for the day); it does not stop the agent."
        ),
        "pair_hybrid_buy_k": (
            "The hybrid only (HighLow + GoodMoments): from the bar "
            "after the opening window a buy also needs the bar's close at or under the voting "
            "model's buy level — this × the pair's level unit under that model's predicted "
            "high, moved with the forecast through a breach."
        ),
        "pair_next2h_rr": (
            "Per pair: buy when the forecast room up is at least this many times the room "
            "down (both from the bar's close). Starts from the pair's base, else its stock's "
            "shipped rule — AMD 1.1, MU 0.933, AAPL 1.047 (AAPL's made no test "
            "trade). Higher buys less often."
        ),
        "pair_next2h_take_k": (
            "Per pair: sell when a bar trades this share of the forecast room up over the "
            "decision bar's close. 0 switches it off."
        ),
        "pair_next2h_stop_k": (
            "Per pair: sell when a bar trades this many forecast rooms down under the "
            "decision bar's close. 0 switches it off. It sells only once the buy "
            "condition is off, and stands nothing down: the pair may buy again from the next bar."
        ),
        "pair_next2h_adr_stop_k": (
            "Per pair: sell when a bar trades this many ADRs under the fill, even while the bar "
            "would still buy. The pair then buys nothing for 15 minutes. 0 switches it off."
        ),
        "pair_next2h_hold_minutes": (
            "Per pair: sold at the close of the bar this many minutes after the decision, "
            "if neither the take nor the stop came — 120 is the forecasts' own two hours."
        ),
        "select_on": (
            "Off, Orchestra races every pair all day. On, it picks the day's "
            "candidates once at 09:34 and only those race."
        ),
        "select_max_pairs": (
            "How many pairs race after the rules below have left out what they "
            "leave out — the best by target as a share of the price. 0 keeps every "
            "eligible pair."
        ),
        "select_max_gap_adr": (
            "Leave out a symbol whose official open is further than this many average "
            "daily ranges from yesterday's close, up or down. 0 is no limit."
        ),
        "select_bearish": (
            "The strategy only buys dips and only goes long, so a confidently bearish "
            "morning is the one most likely to walk through the buy level into the stop. "
            "A symbol whose briefing is not ready by 09:34 is not left out for it."
        ),
        "select_earnings": (
            "Leave out a symbol with an earnings report between yesterday's close and "
            "today's — a day unlike the ones the levels were tuned on."
        ),
    },
)


# Both rule forms are fragments: a knob change reruns the form alone rather
# than the whole page, every tab of which Streamlit would otherwise re-render
# (and a full rerun is what made each edit freeze the screen). What they return
# is only read by ▶ Start, whose click is a full rerun that runs these again
# and so returns the values on screen. The chart overlay reads the config from
# the state instead, so it is published from inside the fragment.
@st.fragment
def _apple_trader_params(symbols: list[str]) -> AppleTraderConfig:
    """Apple Trader's instrument and tunables, inside the dashboard's expander."""
    state = _get_state()
    levels = getattr(state, "apple_trader_levels", None) or {}
    running = levels if state.agent_running else {}
    # After a restart the form reopens on the restored run's buy and sell, so
    # the ▶ Start that continues it does not quietly move them -- unless the
    # pair was changed on screen, when last_setup has already put the last
    # values in (which a running agent had adopted anyway).
    seed = running.get("config") or (
        levels.get("config") if getattr(state, "session_restored", None) else None
    )
    with st.expander("Apple Trader rules", expanded=True):
        config = apple_trader_ui.params(symbols, _APPLE_TRADER_COPY, seed=seed)
        if running.get("config") is not None:
            st.caption(
                f"Every setting takes effect on ▶ Start: a "
                f"{apple_models.get(running['config'].model_key).label.replace(' model', '')} run "
                "reads its rules once."
                if getattr(running["config"], "strategy", None) != apple_models.STRATEGY_DAYRANGE
                else "The running agent picks up a change to the model or to the buy or "
                "sell distance at its next bar. Every other setting takes effect on "
                "▶ Start."
            )
    # Published for the chart's buy/sell overlay, which is drawn from a
    # configuration rather than from a model and should show the one on screen,
    # and for the running agent, which reads the two distances back from it.
    changed = config != getattr(state, "apple_trader_config", None)
    state.apple_trader_config = config
    if changed:
        _redraw_live_chart()
    # A knob change reruns this fragment alone, so the end of the full run
    # that would otherwise save it never comes.
    last_setup.remember()
    return config


def _running_orchestra(state: AppState) -> "OrchestraConfig | None":
    """The running Orchestra's configuration as its racers now hold it, or None."""
    race = getattr(state, "orchestra", None) or {}
    if not (state.agent_running and race.get("running")):
        return None
    records = getattr(state, "orchestra_levels", None) or {}
    racers = [
        records[key]["config"] for key in race.get("order") or []
        if (records.get(key) or {}).get("config") is not None
    ]
    try:
        return OrchestraConfig(racers) if racers else None
    except ValueError:
        return None


@st.fragment
def _orchestra_params(symbols: list[str]) -> "OrchestraConfig | None":
    """Orchestra's pairs, each pair's numbers and the rules they share, inside
    the dashboard's expander. A fragment for the same reason as Apple Trader's."""
    state = _get_state()
    seed = _running_orchestra(state)
    with st.expander("Orchestra rules", expanded=True):
        race = apple_trader_ui.orchestra_params(symbols, _ORCHESTRA_COPY, seed=seed)
        if seed is not None:
            st.caption(
                "The running Orchestra picks up a change to a day-range pair's buy or sell "
                "distance at its next bar. Every other setting — a pair's confirmation or Next2h "
                "entry, a GoodMoments pair's numbers, and adding or removing a pair — takes effect "
                "on ▶ Start."
            )
        if race is not None:
            missing = [t for t in race.tickers if t not in symbols]
            if missing:
                st.warning(
                    f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} not in "
                    "the sidebar symbols, so Orchestra cannot read "
                    f"{'its' if len(missing) == 1 else 'their'} bars.",
                    icon=":material/warning:",
                )
                if st.button(
                    f"Add {', '.join(missing)} to the symbols",
                    # Not under the "orchestra_" prefix: last_setup keeps
                    # those, and a button's value cannot be restored.
                    key="add_symbols_for_orchestra",
                    on_click=_add_sidebar_symbols,
                    args=(missing,),
                    help="Adds them to the sidebar's symbol list. ▶ Start Agent then "
                    "restarts the live stream with them in it.",
                ):
                    # This form is a fragment: only a full rerun redraws the
                    # sidebar and hands the form the longer symbol list.
                    st.rerun(scope="app")
    # Published for the chart (each racer's levels) and for the running
    # Orchestra, whose racers read their two distances back from here.
    configs = {f"{r.ticker}:{r.model_key}": r for r in race.racers} if race is not None else {}
    changed = configs != (getattr(state, "orchestra_configs", None) or {})
    state.orchestra_configs = configs
    if changed:
        _redraw_live_chart()
    # And whole, for the Candidates tab's provisional pick.
    state.orchestra_form = race
    last_setup.remember()
    return race


@st.fragment
def _pear_trader_params(symbols: list[str]) -> "PearTraderConfig | None":
    """Pear Trader's rule settings, inside the dashboard's expander. A fragment
    for the same reason as Apple Trader's: a knob change reruns the form alone."""
    state = _get_state()
    record = getattr(state, "pear_trader", None) or {}
    seed = pear_config(record["config"]) if state.agent_running and record.get("running") and record.get("config") else None
    with st.expander("Pear Trader rules", expanded=True):
        config = pear_trader_ui.params("pear_trader_", seed=seed)
        if seed is not None:
            st.caption("Every setting takes effect on ▶ Start: a running Pear Trader reads its rules once.")
        if config is not None:
            missing = [t for t in config.tickers if t not in symbols]
            if missing:
                st.warning(
                    f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} not in the "
                    "sidebar symbols, so Pear Trader cannot read "
                    f"{'its' if len(missing) == 1 else 'their'} bars.",
                    icon=":material/warning:",
                )
                if st.button(
                    f"Add {', '.join(missing)} to the symbols",
                    # Not under the "pear_trader_" prefix: last_setup keeps
                    # those, and a button's value cannot be restored.
                    key="add_symbols_for_pear_trader",
                    on_click=_add_sidebar_symbols,
                    args=(missing,),
                    help="Adds them to the sidebar's symbol list. ▶ Start Agent then "
                    "restarts the live stream with them in it.",
                ):
                    st.rerun(scope="app")
    last_setup.remember()
    return config


def _add_sidebar_symbols(symbols: "list[str]") -> None:
    """Append `symbols` to the sidebar's symbol box (an on_click callback: a
    widget's value can only be set before it renders)."""
    current = _parse_symbols(st.session_state.get("sidebar_symbols", ""))
    st.session_state["sidebar_symbols"] = ", ".join(
        current + [s for s in symbols if s not in current]
    )


def _trading_mode_choice() -> str:
    """The venue the sidebar's Order execution asks for: "local" under Dummy
    data, whatever it says (see `_execution_controls`)."""
    if _replaying():
        return "local"
    return st.session_state.get("agent_trading_mode", DEFAULT_TRADING_MODE)


def _execution_controls() -> str:
    """Where this agent run's orders go, in the sidebar. Returns the requested
    mode.

    In the sidebar rather than tucked in an expander or one tab: which account
    an automated strategy is about to trade is the single most consequential
    setting on this page, and it should be on screen whatever tab is open --
    and not possible to press ▶ Start Agent without having seen it.

    A replay (Dummy data) has one venue whatever this says: `ReplayBroker`,
    filling at the replayed price. The picker is drawn disabled so its choice
    is still there when Dummy data goes off.
    """
    if _replaying():
        st.selectbox(
            "Order execution",
            TRADING_MODES,
            index=TRADING_MODES.index(DEFAULT_TRADING_MODE),
            format_func=lambda m: MODE_LABELS.get(m, m),
            key="agent_trading_mode",
            disabled=True,
        )
        st.caption(
            "🎬 Dummy data: every order fills locally at the replayed price. No venue "
            "is used, whatever is picked above."
        )
        return "local"
    mode = st.selectbox(
        "Order execution",
        TRADING_MODES,
        index=TRADING_MODES.index(DEFAULT_TRADING_MODE),
        format_func=lambda m: MODE_LABELS.get(m, m),
        key="agent_trading_mode",
        help=(
            "**Local simulation** keeps the in-memory ledger this app has always "
            "used — nothing leaves the process.\n\n"
            "**Alpaca paper** sends real orders to your paper account: real "
            "routing, real fills, real rejections, fake money. Needs "
            "`ALPACA_PAPER_API_KEY` / `ALPACA_PAPER_SECRET`.\n\n"
            "**Alpaca LIVE** sends real orders with real money. Needs "
            f"`{LIVE_TRADING_ENV_FLAG}=true` in the environment.\n\n"
            "**IBKR paper / IBKR LIVE** send real orders to Interactive Brokers "
            "through TWS or IB Gateway, which must be running and logged in, with "
            "its API enabled. The account it is logged in to must be the kind "
            "picked (paper ids start with D), or the run falls back to local "
            "simulation. IBKR LIVE also needs "
            f"`{live_flag_for('ibkr_live')}=true` in the environment."
        ),
    )

    # Whether this venue can actually be reached is knowable right here, from
    # the environment alone, and telling the user now beats letting them press
    # ▶ Start and discover the run quietly degraded to simulation. A venue
    # that works says nothing more: the option's name and its help already
    # say where orders go.
    if mode in IBKR_MODES:
        _ibkr_controls_note(mode)
        return mode
    keyed = credentials_for(mode).configured if mode != "local" else True

    if mode == "alpaca_live":
        if not live_trading_enabled():
            st.error(
                f"Live trading is disabled. Set `{LIVE_TRADING_ENV_FLAG}=true` in your "
                "environment and restart the app to enable it. Until then this run "
                "falls back to local simulation."
            )
        elif not keyed:
            key_var, secret_var = TRADING_ENV_KEYS["alpaca_live"]
            st.error(
                f"**No live credentials.** `{key_var}` and `{secret_var}` are not set, "
                "so this run falls back to local simulation and sends nothing "
                "anywhere. Live deliberately does not borrow `ALPACA_API_KEY`: if "
                "that happened to be a live key, whether real money moved would come "
                "down to which variable was already set."
            )
    elif mode == "alpaca_paper" and not keyed:
        key_var, secret_var = TRADING_ENV_KEYS["alpaca_paper"]
        st.error(
            f"**No paper credentials.** Set `{key_var}` / `{secret_var}` (or "
            f"`{PAPER_FALLBACK_ENV[0]}` / `{PAPER_FALLBACK_ENV[1]}`, if those are "
            "your paper keys). Until then this run falls back to local simulation."
        )
    return mode


def _ibkr_controls_note(mode: str) -> None:
    """What the sidebar can tell about an IBKR venue before ▶ Start: whether
    it is armed, whether the API library is there, and where the gateway is
    looked for. Whether it is running, and logged in to the right kind of
    account, only connecting finds out (`trading_mode.resolve_broker`)."""
    if mode == "ibkr_live" and not live_trading_enabled(mode):
        st.error(
            f"Live trading is disabled. Set `{live_flag_for(mode)}=true` in your "
            "environment and restart the app to enable it. Until then this run "
            "falls back to local simulation."
        )
        return
    if not ibkr_trading.available():
        st.error(
            "**IBKR needs the `ib_async` package** (`pip install ib_async`). Until "
            "it is installed this run falls back to local simulation."
        )
        return
    try:
        conn = ibkr_connection_for(mode)
    except ValueError as exc:
        st.error(f"{exc}. Until that is fixed this run falls back to local simulation.")
        return
    account = conn.account or "its only account"
    st.caption(
        f"Connects to TWS / IB Gateway at {conn.where()} (`{IBKR_PORT_ENV[mode]}`) "
        f"as API client {conn.client_id} and trades {account} "
        f"(`{IBKR_ACCOUNT_ENV[mode]}`). It must be running and logged in to "
        + ("a live account." if conn.live else "a paper account (id DU…).")
    )


# How long ▶ Start Agent / 🔄 Refresh Agent wait for a running agent's cycle to
# finish before giving up on starting the new run (`stop_agent_and_wait`). A
# rule agent's cycle takes seconds; an LLM cycle that is mid-conversation can
# take most of a minute.
HANDOVER_WAIT_SEC = 60.0


def _start_refusal(
    syms: "list[str]",
    personality: str,
    provider: str,
    apple_config: "AppleTraderConfig | OrchestraConfig | PearTraderConfig | None",
) -> "str | None":
    """Why the setup on screen cannot start `personality`, or None when it can.
    Checked by ▶ Start Agent, and by 🔄 Refresh Agent before it stops the run
    it would replace."""
    is_rule_agent = personality in RULE_AGENT_KEYS
    is_orchestra = personality == ORCHESTRA_KEY
    # The symbols a rule agent trades: Apple Trader's one, or every pair's
    # under Orchestra. They have to be streamed, or there are no bars to read
    # and the agent would idle all session.
    rule_tickers = [APPLE_TRADER_TICKER]
    if is_orchestra and isinstance(apple_config, OrchestraConfig):
        rule_tickers = apple_config.tickers
    elif personality == PEAR_TRADER_KEY:
        rule_tickers = pear_config(apple_config).tickers
    elif personality == APPLE_TRADER_KEY and apple_config is not None:
        rule_tickers = [apple_config.ticker]
    unstreamed = [t for t in rule_tickers if t not in syms]
    env_var = ENV_KEYS[provider]
    if not syms:
        return "Enter at least one symbol in the sidebar first."
    if is_orchestra and not isinstance(apple_config, OrchestraConfig):
        return (
            "Orchestra's rules are not complete: pick at least one (ticker, model) pair, "
            "and fix what the Orchestra rules panel flags."
        )
    if personality == PEAR_TRADER_KEY and apple_config is None:
        return "Pear Trader's rules are not complete: fix what the Pear Trader rules panel flags."
    if is_rule_agent and unstreamed:
        return (
            f"{_personality_label(personality)} is configured to trade "
            f"{', '.join(rule_tickers)}; add {', '.join(unstreamed)} to the symbols in "
            "the sidebar."
        )
    if not os.getenv(env_var, "") and not is_rule_agent:
        return f"{env_var} is not set; the agent needs an LLM key to reason about decisions."
    return None


def _start_agent(
    state: AppState,
    syms: "list[str]",
    *,
    personality: str,
    provider: str,
    model: str,
    apple_config: "AppleTraderConfig | OrchestraConfig | PearTraderConfig | None",
    trading_mode_choice: str,
    starting_budget: float,
    continue_today: bool,
    alpaca_key: str = "",
    alpaca_secret: str = "",
    feed: str = "iex",
    data_source: str = DEFAULT_DATA_SOURCE,
    finnhub_token: str = "",
    history_feed: str = DEFAULT_HISTORY_FEED,
) -> bool:
    """What ▶ Start Agent does: check the setup, start the live stream when it
    is not running for `syms`, resolve the venue, open or continue today's
    ledger and launch `personality`. True when the agent was launched.

    Shared by the button and by `_resume_after_restart`, which starts again
    the run a restart interrupted from what `state.run_spec` recorded of it.

    Raises NoConnection when the history to load or the broker account to
    check cannot be reached -- before a running agent is stopped or anything
    else changes -- for the caller to wait on (`_wait_for_connection`)."""
    llm_key = os.getenv(ENV_KEYS[provider], "")
    is_apple_trader = personality == APPLE_TRADER_KEY
    is_rule_agent = personality in RULE_AGENT_KEYS
    is_orchestra = personality == ORCHESTRA_KEY
    stream_ready = False
    # Dummy data: the replay is the stream, its broker the venue, and this
    # click is what sets its clock running.
    replaying = _replaying()
    session = replay.session_of(state) if replaying else None
    refusal = _start_refusal(syms, personality, provider, apple_config)
    if refusal:
        st.error(refusal)
    elif replaying:
        # A replay not loaded yet, stopped, or for other symbols is loaded
        # here, as the live branch below starts the stream.
        stream_ready = (
            session is not None
            and not session.stop_event.is_set()
            and all(session.app.sym(s) is not None for s in syms)
        )
        if not stream_ready:
            key = alpaca_key.strip() or os.getenv("ALPACA_API_KEY", "")
            secret = alpaca_secret.strip() or os.getenv("ALPACA_SECRET", "")
            if not key or not secret:
                st.error(
                    "Alpaca API key and secret are required to download the replayed day "
                    "(sidebar Connection expander, or the ALPACA_API_KEY / ALPACA_SECRET "
                    "environment variables)."
                )
            elif _start_replay_session(syms, key, secret, history_feed):
                state = replay.app_state()
                session = replay.session_of(state)
                clock.bind(session)
                stream_ready = session is not None
    else:
        # The live stream feeds every tool the agent reads. If it isn't
        # running for these symbols yet, start it here rather than sending
        # the user back to the sidebar first.
        stream_ready = bool(state.api_key) and all(state.sym(s) is not None for s in syms)
        if not stream_ready:
            key = alpaca_key.strip() or os.getenv("ALPACA_API_KEY", "")
            secret = alpaca_secret.strip() or os.getenv("ALPACA_SECRET", "")
            if not key or not secret:
                st.error(
                    "Alpaca API key and secret are required to start the live stream "
                    "(sidebar Connection expander, or the ALPACA_API_KEY / "
                    "ALPACA_SECRET environment variables)."
                )
            else:
                timeframe = st.session_state.get("live_timeframe", TIMEFRAMES[0])
                stream_ready = _start_live_session(
                    state, syms, key, secret, feed, timeframe,
                    data_source=data_source, finnhub_token=finnhub_token,
                    history_feed=history_feed,
                )
                if not stream_ready and connectivity.is_connection_error(
                    getattr(state, "stream_start_error", None)
                ):
                    raise NoConnection(
                        f"the live stream could not load its history "
                        f"({connectivity.describe(state.stream_start_error)})"
                    )
    if stream_ready:
        # What the start found out about this run goes to the agent log, not a
        # banner: a banner is gone at the next rerun, the log keeps the run's
        # story in one place. Written once the log is set up for the run below.
        start_notes: list[dict] = []
        if not market_hours.is_market_open():
            open_et = market_hours.next_market_open().astimezone(market_hours.MARKET_TZ)
            start_notes.append({"type": "status", "text": (
                f"The trading session hasn't started yet (next open: "
                f"{open_et.strftime('%a %Y-%m-%d %H:%M')} ET). "
                + (
                    "The Apple Traders simply idle until the bell — they score "
                    "closed minute bars and there are none."
                    if is_rule_agent
                    else "The Strategist waits for the bell and makes its first "
                    "assignments at the open, from the pre-market briefing and the "
                    "live tape."
                    if personality == STRATEGIST_KEY
                    else "The agent is told the market is closed and adapts: it "
                    "studies structure and arms plans for the open instead of "
                    "trading the stale tape."
                )
            )})
        # Resolve the venue before anything starts -- and before a running
        # agent is stopped, so that an account that cannot be reached (no
        # connection) leaves the run there is trading: NoConnection, for the
        # caller to wait on. Every refusal inside resolve_broker degrades to
        # local simulation and says so, so a misconfigured or blocked account
        # can never silently become a different account than the one the
        # user picked.
        if session is not None:
            live_broker, effective_mode, broker_message = (
                replay.ReplayBroker(session),
                "local",
                "Replay — dummy data: orders fill at the replayed price and nothing "
                "leaves this app.",
            )
            trading_mode_choice = "local"
        else:
            try:
                live_broker, effective_mode, broker_message = resolve_broker(
                    trading_mode_choice
                )
            except VenueUnreachable as exc:
                connectivity.note_failure(exc.__cause__ or exc)
                raise NoConnection(str(exc)) from exc
        # A run already going (▶ Start while running, 🔄 Refresh Agent) is
        # stopped and its loop allowed to finish before the ledger it trades
        # is carried over: see `stop_agent_and_wait`.
        with st.spinner("Waiting for the running agent to finish its cycle…"):
            handed_over = stop_agent_and_wait(state, HANDOVER_WAIT_SEC)
        if not handed_over:
            st.error(
                f"The running agent was stopped, but its current cycle had not "
                f"finished after {HANDOVER_WAIT_SEC:.0f} s, so no new run was started. "
                "Press ▶ Start Agent once the log says it has stopped."
            )
            session_store.save(state)
            return False
        # Read before `trading_mode` becomes the new venue: a ledger is only
        # continued on the venue it was kept on.
        continuing = continue_today and session_store.continues(state, effective_mode)
        state.trading_mode = effective_mode
        state.trading_mode_requested = trading_mode_choice
        state.trading_status = broker_message
        # Only local simulation is logged here: a degraded venue gets its
        # warning from the persistent status block below, and a paper or live
        # venue is named by the status line's badge.
        if effective_mode == trading_mode_choice == "local":
            start_notes.append({"type": "status", "text": broker_message})

        # Today's ledger goes on (session_store): a restart or a Stop is not
        # the end of the trading day.
        prior = state.decision_tracker
        tracker = DecisionTracker(
            starting_cash=starting_budget,
            broker=live_broker,
            # A simulated fill pays Alpaca's fees (None: `trading_costs`). A
            # real venue is charged nothing here: a live account has the fees
            # inside the cash it reports, and paper is not charged them.
            trade_cost=None if effective_mode == "local" else 0.0,
        )
        if continuing:
            tracker.carry_over(prior)
        else:
            # Starting over must not destroy what the day already did. (A
            # replay's day is not on disk; its date would name a real file.)
            if session is None:
                session_store.archive()
            state.starting_budget = starting_budget
            levels = getattr(state, "apple_trader_levels", None)
            if levels:
                # The rows stay on the chart; a fresh ledger has no position
                # and no stand-down to resume.
                state.apple_trader_levels = {**levels, "memory": None}
            state.orchestra_levels = {
                key: {**record, "memory": None}
                for key, record in (getattr(state, "orchestra_levels", None) or {}).items()
            }
            if getattr(state, "orchestra", None):
                # A fresh ledger: nobody holds, and a split reads its budget
                # off it again.
                state.orchestra = {**state.orchestra, "holder": None, "holders": [], "budget": None}
            if getattr(state, "pear_trader", None):
                # Nor does Pear Trader: there is no position to continue.
                state.pear_trader = {**state.pear_trader, "entry": None}
        state.decision_tracker = tracker
        state.session_date = session_store.session_date()
        state.session_restored = None
        session_store.claim(state)
        if effective_mode != "local":
            # Open on the account's real balance and holdings rather than a
            # configured budget, and surface a position the app did not open
            # (left over from a previous run, or placed at the broker directly).
            if state.decision_tracker.sync_from_broker():
                snap = state.decision_tracker.snapshot()
                # The baseline every return percentage is measured against
                # is the account's *value*, not its cash. On an account that
                # already holds something, cash is only part of what it is
                # worth, and using it would report a return the moment the
                # agent did nothing at all. A continued day keeps the
                # baseline it opened on.
                if not continuing:
                    state.starting_budget = (
                        snap["venue_value"]
                        if snap.get("venue_value") is not None
                        else snap["cash"]
                    )
                held = {s: q for s, q in snap["positions"].items() if q}
                # A continued day says what it holds in its own line below.
                if held and not continuing:
                    start_notes.append({"type": "status", "text": (
                        "Existing positions on this account: "
                        + ", ".join(f"{s} {q:g}" for s, q in held.items())
                        + " — the agent starts from these, not from flat."
                    )})
            else:
                start_notes.append({
                    "type": "error",
                    "text": (
                        "Could not read the account balance; the ledger starts from "
                        "the configured budget and will reconcile on the first order."
                    ),
                })
        if continuing:
            snap = state.decision_tracker.snapshot()
            held = {s: q for s, q in snap["positions"].items() if q}
            append_agent_log(
                state,
                {
                    "type": "status",
                    "text": (
                        f"Continuing today's session: {len(snap['decisions'])} "
                        f"decisions so far, cash ${snap['cash']:,.2f}, "
                        + (
                            "holding " + ", ".join(f"{s} {q:g}" for s, q in held.items())
                            if held
                            else "flat"
                        )
                        + "."
                    ),
                },
            )
            if state.agent_start_time is None:
                state.agent_start_time = clock.now()
        else:
            state.agent_log = []
            state.agent_start_time = clock.now()
            state.agent_equity_history = []
            # A fresh ledger's value is its own, not the last one's.
            state.portfolio_value = None
        for note in start_notes:
            append_agent_log(state, note)
        # How this run was started, saved with the day while it runs, so a
        # restart of the app can start it again the same way.
        state.run_spec = {
            "personality": personality,
            "provider": provider,
            "model": model,
            "symbols": list(syms),
            "trading_mode": trading_mode_choice,
            "starting_budget": float(starting_budget),
            "apple_config": asdict(apple_config) if apple_config is not None else None,
        }
        if session is not None:
            # The replay starts with its agent: from here the tape plays at
            # the speed of a real session, and the agent's thread inherits
            # this run's replayed clock.
            session.run()
        if is_orchestra:
            launch_orchestra(
                state,
                state.decision_tracker,
                apple_config,
                cycle_sec=APPLE_TRADER_CYCLE_SEC,
            )
        elif personality == PEAR_TRADER_KEY:
            launch_pear_trader(
                state,
                state.decision_tracker,
                apple_config,
                cycle_sec=APPLE_TRADER_CYCLE_SEC,
            )
        elif is_apple_trader:
            launch_apple_trader(
                state,
                state.decision_tracker,
                config=apple_config or AppleTraderConfig(),
                cycle_sec=APPLE_TRADER_CYCLE_SEC,
            )
        elif personality == STRATEGIST_KEY:
            launch_strategist(
                state,
                state.decision_tracker,
                syms,
                llm_key,
                provider=provider,
                model=model or None,
            )
        else:
            launch_agent(
                state,
                state.decision_tracker,
                syms,
                llm_key,
                provider=provider,
                model=model or None,
                personality=personality,
            )
        # On disk now rather than at the next autosave: a crash in the next
        # few seconds must still find the run to start again.
        session_store.save(state)
    return stream_ready


def _refresh_agent(state: AppState, syms: "list[str]", **start) -> bool:
    """What 🔄 Refresh Agent does: start the running agent again on the
    settings on screen now -- the Order execution venue (local, paper or
    live), the personality and its model, Apple Trader's or Orchestra's rules,
    the symbols -- without selling anything. `start` is `_start_agent`'s
    keywords but `continue_today`. True when the new run started.

    It is ▶ Start Agent on a running agent, with three differences. Today's
    ledger always carries on, whatever the Continue box says: a refresh is not
    a fresh start. Settings that cannot start leave the old run trading rather
    than stopping it. And it does not walk away from a broker account with
    open positions: a different venue opens its own ledger, so whatever the
    old one holds would be left with no stop under it."""
    if not state.agent_running:
        st.info("The agent is not running — ▶ Start Agent starts it on these settings.")
        return False
    refusal = _start_refusal(
        syms, start["personality"], start["provider"], start["apple_config"]
    )
    if refusal:
        st.error(f"{refusal} The agent goes on as it was.")
        return False
    tracker = state.decision_tracker
    venue = start["trading_mode_choice"]
    if venue != state.trading_mode and tracker is not None and not tracker.broker.is_simulated:
        held = {s: q for s, q in tracker.snapshot()["positions"].items() if q}
        if held:
            st.error(
                f"Not refreshed: moving to {_venue_badge(venue)} would leave "
                + ", ".join(f"{s} {q:g}" for s, q in held.items())
                + f" on {_venue_badge(state.trading_mode)} with no agent managing it. "
                "Sell it first (Sell everything and stop), or set Order execution "
                f"back to {_venue_badge(state.trading_mode)}. The agent goes on as it was."
            )
            return False
    before, venue_before = dict(state.run_spec or {}), state.trading_mode
    if not _start_agent(state, syms, continue_today=True, **start):
        return False
    changes = _refresh_changes(before, state.run_spec or {}, venue_before, state.trading_mode)
    summary = "; ".join(changes) if changes else "the settings were the ones it was already on"
    append_agent_log(state, {"type": "status", "text": f"🔄 Agent refreshed: {summary}."})
    session_store.save(state)
    st.success(f"Agent refreshed: {summary}.")
    return True


def _refresh_changes(before: dict, after: dict, venue_before: str, venue_after: str) -> "list[str]":
    """What a refresh changed, one phrase each, from the two runs' `run_spec`s
    and the venues they actually got."""
    changes = []
    if venue_before != venue_after:
        changes.append(f"venue {_venue_badge(venue_before)} → {_venue_badge(venue_after)}")
    personality = after.get("personality", "")
    if before.get("personality") != personality:
        changes.append(
            f"agent {_personality_label(before.get('personality', ''))} → "
            f"{_personality_label(personality)}"
        )
    elif personality not in RULE_AGENT_KEYS:
        old = f"{before.get('provider')} {before.get('model') or 'default'}"
        new = f"{after.get('provider')} {after.get('model') or 'default'}"
        if old != new:
            changes.append(f"model {old} → {new}")
    if before.get("symbols") != after.get("symbols"):
        changes.append(
            f"symbols {', '.join(before.get('symbols') or [])} → "
            f"{', '.join(after.get('symbols') or [])}"
        )
    old_rules, new_rules = before.get("apple_config") or {}, after.get("apple_config") or {}
    if before.get("personality") == personality and new_rules and old_rules != new_rules:
        if "racers" in new_rules:
            changes.append("Orchestra's pairs and rules")
        else:
            changed = [k for k in new_rules if old_rules.get(k) != new_rules[k]]
            shown = [f"{k} {old_rules.get(k)} → {new_rules[k]}" for k in changed[:4]]
            if len(changed) > 4:
                shown.append(f"{len(changed) - 4} more")
            changes.append("rules " + ", ".join(shown))
    return changes


def _agent_panel(
    symbols: list[str],
    alpaca_key: str = "",
    alpaca_secret: str = "",
    feed: str = "iex",
    data_source: str = DEFAULT_DATA_SOURCE,
    finnhub_token: str = "",
    history_feed: str = DEFAULT_HISTORY_FEED,
    clicks: "tuple[bool, bool, bool, bool]" = (False, False, False, False),
    feedback=None,
    visible=True,
) -> None:
    """The Agent tab. `clicks` are the sidebar's ▶ Start Agent, ⏹ Stop Agent,
    🔄 Refresh Agent and Sell everything and stop (`_agent_buttons`) for this
    run, and `feedback` the sidebar container under them that their messages
    go to."""
    feedback = feedback if feedback is not None else nullcontext()
    state = _get_state()
    agent_note(
        "Runs an LLM research agent that reads already-fetched data for every streamed "
        "ticker and makes paper buy/sell/alert calls on a fixed interval, allocating one "
        "shared cash balance across the whole basket. Instead of trading only at the "
        "current price, the agent prefers to arm tactics -- standing conditional orders "
        "like 'buy 10 sh AAPL if price below X' or 'sell 20% of TSLA shares if price above Y' "
        "with multiple AND-ed conditions (price, volume, VIX, momentum, ...) -- that a "
        "background executor fills the instant they trigger, waking the agent to reevaluate. "
        "When it doesn't want to trade, the agent sets condition alerts on any ticker's "
        "continuously-updated values to wake up early the moment one is crossed, and it "
        "always wakes up early when fresh news breaks for any of its tickers. No real "
        "orders are ever placed. "
        "Each filled buy/sell pays the fees a live Alpaca account would: no "
        "commission, the SEC fee on sales and the CAT fee per share. "
        "The exceptions are Apple Trader, Orchestra and Pear Trader, which have no LLM at all: "
        "Apple Trader is a fixed loop over a saved day-range forecast on one "
        "instrument, and Orchestra runs those rules on several (ticker, model) pairs "
        "at once — racing them for the budget, or splitting the budget between them."
    )
    with st.expander("LLM", expanded=True):
        # The Strategist first: it picks and switches between the individual
        # strategies on its own; the rule-based agents last, since they are the
        # odd ones out (no model reasoning).
        personality_keys = [
            STRATEGIST_KEY, *selectable_personalities(), *RULE_AGENT_KEYS
        ]
        personality = st.selectbox(
            "Personality",
            personality_keys,
            index=personality_keys.index(state.llm_personality)
            if state.llm_personality in personality_keys
            else personality_keys.index(DEFAULT_PERSONALITY),
            format_func=_personality_label,
            key="agent_llm_personality",
        )
        state.llm_personality = personality
        if personality == STRATEGIST_KEY:
            agent_note(
                "🤖 The Strategist reads the day's pre-market briefing (Pre-Market tab) "
                "and the live tape, then hands each ticker to the strategy agent that "
                "fits it. That agent trades until it sees no opportunities in the near "
                "term and stands down, waking the Strategist to re-assess and switch. "
                "Before the bell it waits: the first assignments are made at the open."
            )
        if personality == APPLE_TRADER_KEY:
            agent_note(
                "🍎 Apple Trader runs no LLM. It trades the **day-range** model's rules: "
                "at 9:35 it forecasts where the whole session's high and low will land, "
                "then rests a buy well below the predicted high and a sell just under it "
                "for the rest of the day. It trades **one symbol**, picked below out of "
                "the ones the model was fitted on — every rule here is a model's output, "
                "so the instrument and the model constrain each other."
            )
        if personality == ORCHESTRA_KEY:
            agent_note(
                "🎼 Orchestra runs no LLM. It plays Apple Trader's rules on several "
                "**(ticker, model) pairs** at once — AAPL on the day-range model and AAPL "
                "on HighLow are two pairs. Each forecasts its own day at 9:35. **Race:** "
                "the first whose buy fills takes its share of the cash, the most profitable "
                "in ML Lab's tuning first on a tie, and any other on another symbol may buy "
                "with what is left. **Split:** every pair trades in parallel "
                "on its own share of the budget. Either way a stop-out stands only that "
                "pair down."
            )
        if personality == PEAR_TRADER_KEY:
            agent_note(
                "🍐 Pear Trader runs no LLM. It trades PerfectPair's AMD–MU divergence: at "
                "every 15-minute close it scores how far the two moved together, buys the "
                "laggard when they moved apart far more than usual, and sells it once the pair "
                "has healed since the divergence, after 3 hours, or before the close. It "
                "needs both AMD and MU in the sidebar."
            )
        if personality in RULE_AGENT_KEYS:
            # No LLM in the loop, so no LLM settings on screen. The stored
            # choice is left untouched for when an LLM personality is picked again.
            provider, model = state.llm_provider, state.llm_model
        else:
            provider = st.selectbox(
                "Provider", PROVIDERS, index=PROVIDERS.index(state.llm_provider), key="agent_llm_provider"
            )
            default_model = DEFAULT_AGENT_MODELS[provider]
            model_options = models_for(provider, default=default_model)
            current_model = state.llm_model if state.llm_model in model_options else default_model
            model = st.selectbox(
                "Model",
                model_options,
                index=model_options.index(current_model),
                # Key is provider-scoped so switching providers rebuilds the widget
                # instead of carrying a stale value that isn't in the new options.
                key=f"agent_llm_model_{provider}",
                help=f"Default: {default_model}",
            )
            state.llm_provider = provider
            state.llm_model = model
            env_var = ENV_KEYS[provider]
            if not os.getenv(env_var):
                st.caption(f"⚠️ {env_var} is not set.")

    # Each rule agent publishes its form for the chart; the other's is cleared,
    # so the chart never draws the levels of an agent that is not selected.
    published = (
        getattr(state, "apple_trader_config", None), getattr(state, "orchestra_configs", None)
    )
    if personality == APPLE_TRADER_KEY:
        apple_config = _apple_trader_params(symbols)
        state.orchestra_configs, state.orchestra_form = {}, None
    elif personality == ORCHESTRA_KEY:
        apple_config = _orchestra_params(symbols)
        state.apple_trader_config = None
    elif personality == PEAR_TRADER_KEY:
        apple_config = _pear_trader_params(symbols)
        state.apple_trader_config = None
        state.orchestra_configs, state.orchestra_form = {}, None
    else:
        apple_config = None
        state.apple_trader_config = None
        state.orchestra_configs, state.orchestra_form = {}, None
    if (state.apple_trader_config, state.orchestra_configs) != published:
        _redraw_live_chart()

    # The sidebar's Order execution and Continue box (`_execution_controls`,
    # `_session_checkboxes`), drawn earlier in this run.
    trading_mode_choice = _trading_mode_choice()
    continue_today = (
        bool(st.session_state.get(CONTINUE_TODAY_KEY, True))
        if _has_today_ledger(state)
        else True
    )
    if trading_mode_choice == "local":
        c1, _ = st.columns([1, 3])
        starting_budget = c1.number_input(
            "Starting budget ($)",
            min_value=0.0,
            value=PAPER_STARTING_CASH,
            step=100.0,
            key="agent_starting_budget",
            help="The cash the simulated ledger opens with.",
        )
    else:
        # Not drawn on a broker account, whose balance, holdings and value
        # come from the account itself. Still passed on: a run that falls back
        # to local simulation, or that cannot read the balance, opens on it.
        # (Undrawn, Streamlit drops the key; last_setup puts a changed value
        # back on the next full run.)
        starting_budget = float(
            st.session_state.get("agent_starting_budget", PAPER_STARTING_CASH)
        )
    # The sidebar's buttons (`_agent_buttons`), handled here, where the
    # agent's own settings are; what they report goes under them.
    start_clicked, stop_clicked, refresh_clicked, sell_all_clicked = clicks
    start_settings = dict(
        personality=personality,
        provider=provider,
        model=model,
        apple_config=apple_config,
        trading_mode_choice=trading_mode_choice,
        starting_budget=starting_budget,
        alpaca_key=alpaca_key,
        alpaca_secret=alpaca_secret,
        feed=feed,
        data_source=data_source,
        finnhub_token=finnhub_token,
        history_feed=history_feed,
    )
    if start_clicked:
        start_syms = list(symbols or state.symbols)
        start_kwargs = dict(continue_today=continue_today, **start_settings)
        waiting = _connection_waits(state).get("agent")
        _cancel_connection_wait(state, "agent", "refresh")
        with feedback:
            if session_start.holds_agent(state):
                _plan_agent_start(state, start_syms, start_kwargs)
            else:
                session_start.cancel(state, "agent")
                try:
                    _start_agent(state, start_syms, **start_kwargs)
                except NoConnection as exc:
                    _wait_for_connection(
                        state, "agent", str(exc), start_syms, start_kwargs, previous=waiting
                    )
        if _get_state() is not state:
            # ▶ Start Agent loaded a new replay (Dummy data): its state has not
            # had this page's settings drawn onto it yet, so draw it again.
            st.rerun()

    if refresh_clicked:
        refresh_syms = list(symbols or state.symbols)
        waiting = _connection_waits(state).get("agent")
        _cancel_connection_wait(state, "agent", "refresh")
        with feedback:
            try:
                _refresh_agent(state, refresh_syms, **start_settings)
            except NoConnection as exc:
                _wait_for_connection(
                    state, "refresh", str(exc), refresh_syms, start_settings,
                    previous=waiting,
                )

    if stop_clicked:
        _cancel_connection_wait(state, "agent", "refresh")
        session_start.cancel(state, "agent")
        stop_agent(state)
        # At once, not at the next autosave: a crash right after a Stop must
        # not start the stopped run again.
        session_store.save(state)

    if sell_all_clicked:
        _cancel_connection_wait(state, "agent", "refresh")
        with feedback:
            _sell_everything(state)

    restored = getattr(state, "session_restored", None)
    if (
        restored
        and not state.agent_running
        and (restored.get("decisions") or restored.get("log"))
    ):
        held = restored.get("positions") or {}
        saved = str(restored.get("saved_at") or "")
        try:
            saved = pd.Timestamp(saved).tz_convert(market_hours.MARKET_TZ).strftime("%H:%M:%S ET")
        except (ValueError, TypeError):
            pass
        st.info(
            f"Restored today's session ({restored['date']}, saved {saved}): "
            f"{restored['decisions']} decisions, {restored['fills']} fills, "
            + ("held at save time " + ", ".join(f"{s} {q:g}" for s, q in held.items())
               if held else "flat at save time")
            + ". ▶ Start Agent continues it."
        )

    # A run that did not get the venue it asked for. This is the whole reason
    # the requested mode is kept: resolve_broker degrades toward simulation on
    # every misconfiguration, and saying so once in a toast leaves the dropdown
    # reading "Alpaca LIVE" over a session that is sending nothing anywhere.
    # It stays on screen until the next Start changes the answer.
    if state.trading_mode_requested and state.trading_mode != state.trading_mode_requested:
        st.warning(
            f"**Not {_venue_badge(state.trading_mode_requested)}.** This run is on "
            f"{_venue_badge(state.trading_mode)} instead — {state.trading_status}"
        )
    if state.agent_running and state.decision_tracker is not None:
        broker = state.decision_tracker.broker
        if not broker.is_simulated and not getattr(broker, "guards_buys", False):
            st.warning(
                "This agent is still using the previous order code. Check the selected "
                "account and settings, then use Refresh Agent to enable cash-only buys."
            )
    if visible:
        _agent_identity_panel()
        _agent_report_section(symbols)


def _sell_everything(state: AppState) -> None:
    """The sidebar's Sell everything and stop: whichever agent runs (an LLM
    personality, Apple Trader, Orchestra) is stopped and the ledger's every
    position sold at market (`sell_everything_and_stop`), saved at once, and
    the outcome said.

    The button is never disabled (`_agent_buttons`), so it can be pressed
    before any run today has opened a ledger: nothing is sold then, and the
    message says why rather than "no open positions" -- a broker account's
    holdings are only known once a run has read them."""
    had_ledger = state.decision_tracker is not None
    sold, errors = sell_everything_and_stop(state)
    session_store.save(state)
    filled = [d for d in sold if d.status == "filled"]
    refused = [d for d in sold if d.status != "filled"]
    if filled:
        st.success(
            "Agent stopped and sold "
            + ", ".join(f"{d.filled_quantity:g} {d.symbol} @ ${d.price:,.2f}" for d in filled)
            + "."
        )
    if refused or errors:
        st.error(
            "Not sold: "
            + "; ".join([f"{d.symbol} ({d.reasoning})" for d in refused] + errors)
        )
    if not sold and not errors:
        st.info(
            "Agent stopped. There were no open positions to sell."
            if had_ledger
            else "Nothing to sell: no agent has run today, so there is no ledger yet. "
            "On a broker account (Alpaca or IBKR), ▶ Start Agent reads what the "
            "account holds; until then close positions at the broker."
        )


def _portfolio_panel(symbols: list[str]) -> None:
    """The Portfolio tab: the run's value and its chart (whole, or by symbol),
    then the holdings per instrument and their fills, the armed tactics and
    the agent's log."""
    if _get_state().trading_mode == "local":
        _agent_performance_panel(symbols)
        _holdings_panel()
    else:
        _holdings_panel()
        _agent_performance_panel(symbols)
    _agent_log_panel()


_BIAS_STYLE: dict[str, dict[str, str]] = {
    "bullish":  {"color": "#26c6a2", "bg": "#0d2b24", "border": "#1a4a3d", "icon": "▲"},
    "bearish":  {"color": "#ef5350", "bg": "#2b0d0d", "border": "#4a1a1a", "icon": "▼"},
    "neutral":  {"color": "#888888", "bg": "#1e1e2e", "border": "#2a2d3a", "icon": "→"},
}

_CONF_COLOR: dict[str, str] = {"high": "#26c6a2", "medium": "#fb923c", "low": "#888888"}

_IMPACT_ICON: dict[str, str] = {"positive": "↑", "negative": "↓", "neutral": "→"}


def _premarket_briefing_html(
    briefing: PremarketBriefing, symbol: str, phase: str = "premarket"
) -> str:
    # The card names the phase it was written in: a briefing generated at 11:00
    # that calls itself "Pre-Market" is claiming to be about something it isn't.
    title = PHASE_TITLES.get(phase, "Briefing")
    bias = briefing.overall_bias
    b = _BIAS_STYLE.get(bias, _BIAS_STYLE["neutral"])
    conf_color = _CONF_COLOR.get(briefing.confidence, "#888")

    # Header
    header = (
        f'<div style="background:{b["bg"]};border:1px solid {b["border"]};border-radius:10px;'
        f'padding:14px 18px;margin-bottom:12px;font-family:Inter,sans-serif;">'
        f'<div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;">'
        f'<span style="font-size:22px;font-weight:800;color:{b["color"]};letter-spacing:-0.5px;">'
        f'{b["icon"]} {bias.upper()}</span>'
        f'<span style="font-size:11px;font-weight:600;color:{conf_color};'
        f'border:1px solid {conf_color};border-radius:10px;padding:2px 8px;">'
        f'{briefing.confidence.upper()} CONFIDENCE</span>'
        f'<span style="font-size:11px;color:{PALETTE["muted"]};margin-left:auto;">{symbol}</span>'
        f'</div>'
        f'<p style="margin:0;color:{PALETTE["text"]};font-size:13px;line-height:1.6;">'
        f'{html.escape(briefing.summary)}</p>'
        f'</div>'
    )

    # Macro, after the shock flag when there is one: Apple Trader sits the
    # session out on it (`event_days`), so it is the line to read first.
    shock = getattr(briefing, "shock", "none")
    shock_label = {"geo": "Geopolitical shock day", "market": "Market shock day"}.get(shock)
    macro = (
        (
            f'<div style="background:{PALETTE["panel"]};border:1px solid #f87171;'
            f'border-radius:8px;padding:10px 14px;margin-bottom:10px;font-size:12px;'
            f'color:{PALETTE["text"]};font-family:Inter,sans-serif;">'
            f'⚡ <b>{shock_label}</b> — {html.escape(briefing.shock_reason or "flagged")}. '
            f'Apple Trader sits such sessions out by default.</div>'
        ) if shock_label else ""
    ) + (
        f'<div style="background:{PALETTE["panel"]};border:1px solid {PALETTE["grid"]};'
        f'border-radius:8px;padding:10px 14px;margin-bottom:10px;font-size:12px;'
        f'color:{PALETTE["muted"]};font-family:Inter,sans-serif;">'
        f'🌍 {html.escape(briefing.macro_context)}</div>'
    )

    # Catalysts
    catalyst_cards = []
    for c in briefing.catalysts:
        imp = c.impact
        imp_color = _IMPACT_STYLE.get(imp, _IMPACT_STYLE["unknown"])
        icon = _IMPACT_ICON.get(imp, "→")
        catalyst_cards.append(
            f'<div style="background:{imp_color["bg"]};border:1px solid {imp_color["border"]};'
            f'border-radius:8px;padding:10px 12px;font-family:Inter,sans-serif;">'
            f'<div style="display:flex;align-items:center;gap:6px;margin-bottom:4px;">'
            f'<span style="color:{imp_color["text"]};font-weight:700;font-size:12px;">{icon}</span>'
            f'<span style="color:{PALETTE["text"]};font-weight:600;font-size:12px;">'
            f'{html.escape(c.headline)}</span>'
            f'</div>'
            f'<div style="font-size:11px;color:{PALETTE["muted"]};line-height:1.4;">'
            f'{html.escape(c.relevance)}</div>'
            f'</div>'
        )
    catalysts_section = (
        f'<div style="margin-bottom:12px;">'
        f'<div style="font-size:12px;font-weight:700;color:{PALETTE["muted"]};'
        f'letter-spacing:0.06em;text-transform:uppercase;margin-bottom:6px;">Key Catalysts</div>'
        f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:8px;">'
        f"{''.join(catalyst_cards)}"
        f'</div></div>'
    ) if catalyst_cards else ""

    # Technical levels
    level_rows = ""
    for lvl in briefing.technical_levels:
        role_color = "#26c6a2" if "support" in lvl.role.lower() else "#ef5350" if "resist" in lvl.role.lower() else PALETTE["accent"]
        level_rows += (
            f'<tr>'
            f'<td style="padding:5px 10px;font-weight:700;color:{role_color};">${lvl.level:.2f}</td>'
            f'<td style="padding:5px 10px;color:{PALETTE["muted"]};text-transform:capitalize;">{html.escape(lvl.role)}</td>'
            f'<td style="padding:5px 10px;color:{PALETTE["text"]};">{html.escape(lvl.note)}</td>'
            f'</tr>'
        )
    levels_section = (
        f'<div style="margin-bottom:12px;">'
        f'<div style="font-size:12px;font-weight:700;color:{PALETTE["muted"]};'
        f'letter-spacing:0.06em;text-transform:uppercase;margin-bottom:6px;">Technical Levels</div>'
        f'<table style="width:100%;border-collapse:collapse;font-family:Inter,monospace;font-size:12px;'
        f'background:{PALETTE["panel"]};border-radius:8px;overflow:hidden;">'
        f'{level_rows}</table></div>'
    ) if level_rows else ""

    # Risk factors + watch list side by side
    def _bullet_list(items: list[str], title: str, icon: str = "⚠️") -> str:
        if not items:
            return ""
        lis = "".join(
            f'<li style="margin-bottom:4px;line-height:1.4;">{html.escape(r)}</li>'
            for r in items
        )
        return (
            f'<div style="flex:1;background:{PALETTE["panel"]};border:1px solid {PALETTE["grid"]};'
            f'border-radius:8px;padding:10px 14px;font-family:Inter,sans-serif;">'
            f'<div style="font-size:12px;font-weight:700;color:{PALETTE["muted"]};'
            f'letter-spacing:0.06em;text-transform:uppercase;margin-bottom:6px;">{icon} {title}</div>'
            f'<ul style="margin:0;padding-left:16px;font-size:12px;color:{PALETTE["text"]};">{lis}</ul>'
            f'</div>'
        )

    risks = _bullet_list(briefing.risk_factors, "Risk Factors", "⚠️")
    watch = _bullet_list(briefing.key_levels_to_watch, "Watch During Session", "👁️")
    bottom_row = (
        f'<div style="display:flex;gap:10px;margin-bottom:12px;">{risks}{watch}</div>'
        if (risks or watch) else ""
    )

    return (
        f'<div style="font-family:Inter,sans-serif;padding:4px 0 16px;">'
        f'<h3 style="color:{PALETTE["text"]};font-size:14px;margin:0 0 10px 0">'
        f'🌅 {title} · <b style="color:{PALETTE["accent"]}">{symbol}</b>'
        f'</h3>'
        f'{header}{macro}{catalysts_section}{levels_section}{bottom_row}'
        f'</div>'
    )


def premarket_llm_settings(state: AppState) -> tuple[str, str, str]:
    """The provider/key/model the briefing will run on.

    Read from the widgets the user sees in the Pre-Market tab (falling back to
    the stored provider and the env key).
    """
    provider = st.session_state.get("premarket_provider") or state.news_llm_provider
    if provider not in PROVIDERS:
        provider = state.news_llm_provider
    llm_key = os.getenv(ENV_KEYS[provider], "")
    model = st.session_state.get(f"premarket_model_{provider}") or None
    return provider, llm_key, model


def _launch_premarket(state: AppState, symbols: list[str], force: bool = False) -> None:
    """Kick off the briefing for `symbols` on a background thread -- only ever
    from the Pre-Market tab's button.

    In a replay the first request loads the replayed morning's cached briefing
    when there is one; `force` (↻ Regenerate) writes it again, from what was
    known before that open, and replaces the cached one."""
    provider, llm_key, model = premarket_llm_settings(state)
    session = replay.session_of(state)
    if session is not None:
        session.launch_briefing(provider, model, llm_key, force=force)
        return
    if replay.is_replay(state):
        return
    launch_premarket_analysis(
        state,
        symbols,
        provider=provider,
        api_key=llm_key,
        alpaca_key=state.api_key or os.getenv("ALPACA_API_KEY", ""),
        alpaca_secret=state.api_secret or os.getenv("ALPACA_SECRET", ""),
        worldnews_key=os.getenv("WORLD_NEWS_API_KEY", ""),
        # Same key the live tape uses; it also unlocks Finnhub's six
        # alternative-data feeds that the briefing folds in as structural context.
        finnhub_token=state.finnhub_token or os.getenv("FINNHUB_API_KEY", ""),
        model=model,
    )


@st.fragment(run_every=PREMARKET_POLL_SEC)
def _premarket_results(symbols: list[str], llm_key: str) -> None:
    """Render whatever the background briefing has produced so far.

    On its own re-run loop because the briefing arrives symbol by symbol from a
    thread the Streamlit script does not wait on: the tab has to be able to fill
    in while the user is looking at it. The Regenerate control lives in here
    too -- outside the fragment its disabled-while-busy state would freeze at
    whatever the last full script run saw, leaving the button greyed out long
    after the briefing had finished.
    """
    state = _get_state()
    briefings = state.premarket_briefings or {}
    errors = state.premarket_errors or {}
    pending = state.premarket_pending or []

    if symbols:
        # The only way a briefing gets written: ▶ Start does not ask for one.
        # Once there is one, the same button re-takes it -- the briefing is a
        # snapshot of one moment, and a midday read needs a fresh one.
        made = bool(briefings or errors)
        # A replay's first request can load its cached briefing without a key.
        keyless = not made and replay.session_of(state) is not None
        if st.button(
            f"{'↻ Regenerate now' if made else '▶ Generate briefing'} ({', '.join(symbols)})",
            key="premarket_regenerate",
            type="secondary" if made else "primary",
            disabled=bool(pending) or not (llm_key or keyless),
            help=(
                "Re-take the briefing against the market as it stands right now."
                if made else
                "Write the briefing now, from the market as it stands at this moment. "
                "Nothing is written until you ask."
            ),
        ):
            _launch_premarket(state, symbols, force=made)
            st.rerun(scope="fragment")
        if pending:
            st.caption("A briefing is already running…")

    if state.premarket_generated_at is not None:
        generated_et = state.premarket_generated_at.astimezone(market_hours.MARKET_TZ)
        title = PHASE_TITLES.get(state.premarket_phase, "Briefing")
        st.caption(
            f"**{title}** — generated {generated_et.strftime('%Y-%m-%d %H:%M')} ET, "
            "from the market situation at that moment. ↻ Regenerate for a fresh read."
        )
    elif pending:
        st.caption(f"⏳ {state.premarket_status}")
    elif state.premarket_status and state.premarket_status != "Idle":
        st.caption(state.premarket_status)

    for sym in pending:
        st.caption(f"⏳ Briefing {sym}…")
    for sym, briefing in briefings.items():
        st.html(_premarket_briefing_html(briefing, sym, state.premarket_phase))
    for sym, message in errors.items():
        st.warning(f"Briefing failed for {sym}: {message}")

    if not briefings and not pending and not errors:
        st.info(
            "No briefing yet — it is written only when you press ▶ Generate briefing. "
            "It reflects the market situation at that moment — before the bell it is a "
            "pre-market briefing, and mid-session it reports where the stock stands in "
            "today's range instead. Without one, the agents trade without the day's "
            "research, and Apple Trader's market/geopolitical shock days rest on the "
            "calendar alone."
        )


_CANDIDATES_WAIT_SEC = 0.5
_candidates_jobs = BackgroundJobs("orchestra-candidates")


@st.fragment(run_every=ORCHESTRA_CANDIDATES_POLL_SEC)
def _orchestra_candidates_panel() -> None:
    """Orchestra's candidates for today: the pick it made at 09:34, or -- before
    then, while Orchestra is the selected agent -- the pick as it would come
    out now, from what is known so far."""
    state = _get_state()
    today = session_store.session_date()
    race = getattr(state, "orchestra", None) or {}
    # A split run publishes no pick; one a race made earlier today is not its.
    decided = (race.get("selection") or {}) if race.get("mode") != "split" else {}
    form = getattr(state, "orchestra_form", None)
    rows: "list[dict]" = []
    if decided.get("date") == today and decided.get("rows"):
        rows = decided["rows"]
        st.markdown("**🎼 Orchestra's candidates for today** — picked at 09:34 ET")
    elif form is not None and form.split:
        st.markdown("**🎼 Orchestra's candidates for today**")
        st.caption(
            "Orchestra splits the budget in its rules, so there is no 09:34 pick: every "
            "pair trades all day on its own share — "
            + ", ".join(
                f"{racer_label(r)} {form.budget_pct.get(f'{r.ticker}:{r.model_key}', 0):g}%"
                for r in form.racers
            ) + "."
        )
        return
    elif form is not None and form.selection is None:
        st.markdown("**🎼 Orchestra's candidates for today**")
        st.caption(
            "The selection is off in Orchestra's rules, so it races every pair all day: "
            + ", ".join(racer_label(r) for r in form.racers) + "."
        )
        return
    elif form is not None:
        st.markdown("**🎼 Orchestra's candidates for today** — provisional")
        st.caption(
            "Orchestra decides once, at 09:34 ET — four opening minutes in, one bar "
            "before the forecasts. Until then this is the pick as it would come out now: "
            "the open and the first minutes are not in before 09:30, and a briefing that "
            "is still being written counts as none."
        )
        def provisional_pick() -> "list[dict]":
            today_date = date.fromisoformat(today)
            facts = [
                candidates.gather_facts(r, racer_label(r), state, today_date, candidates.LIVE_SOURCES)
                for r in form.racers
            ]
            return candidates.to_rows(candidates.select_candidates(facts, form.selection))

        # Daily bars, the open and the earnings calendar: downloads, so off the
        # page's thread. The tab's poll picks the answer up.
        asked = (today, form)
        _candidates_jobs.submit("provisional", asked, provisional_pick).done.wait(_CANDIDATES_WAIT_SEC)
        finished = _candidates_jobs.latest("provisional")
        if finished is None or finished.token != asked:
            st.caption("Working out the candidates…")
            return
        if finished.error is not None:  # a fetch that failed must not take the tab down
            st.warning(f"Could not work out the candidates: {finished.error}")
            return
        rows = finished.result
    else:
        st.info(
            "Nothing to show yet. Pick **Orchestra** as the agent in the 🤖 Agent tab to "
            "see the pick as it would come out now; the one it makes at 09:34 ET stays "
            "here for the rest of the day."
        )
        return
    st.dataframe(
        pd.DataFrame([
            {
                "Pair": row["label"],
                "Races": "✓" if row.get("selected") else "—",
                "Why": row.get("reason"),
                "Bias": (
                    f"{row['bias']} ({row.get('confidence') or '?'})" if row.get("bias")
                    else row.get("briefing_note") or "—"
                ),
                "Earnings": row.get("earnings") or ("—" if row.get("earnings_known", True) else "unknown"),
                "Gap (ADR)": row.get("gap_adr"),
                "First minutes (ADR)": row.get("move_adr"),
                "Target (% of price)": row.get("target_pct"),
                "ADR": row.get("adr"),
            }
            for row in rows
        ]),
        hide_index=True,
        width="stretch",
        # Every pair on screen at once: a pick is read as a whole.
        height=36 * (len(rows) + 1) + 3,
        column_config={
            "Gap (ADR)": st.column_config.NumberColumn(
                format="%+.2f", help="Official open minus yesterday's close, in 14-day ADRs."
            ),
            "First minutes (ADR)": st.column_config.NumberColumn(
                format="%+.2f", help="09:30 to 09:33 close, from the open, in ADRs."
            ),
            "Target (% of price)": st.column_config.NumberColumn(
                format="%.2f%%",
                help="What a target exit pays — buy − sell distance, in ADRs — as a "
                "share of the price. The ranking.",
            ),
            "ADR": st.column_config.NumberColumn(format="$%.2f"),
        },
    )


def _premarket_panel(symbols: list[str]) -> None:
    state = _get_state()

    agent_note(
        "Synthesizes recent news, historical price action, macro indicators, and fundamentals "
        "into a structured briefing per symbol. Generated only on request (the button below), "
        "and framed by the moment it runs in: a pre-market briefing before the bell, "
        "an intraday situation briefing once the session is underway."
    )

    c1, c2 = st.columns([1, 2])
    with c1:
        provider = st.selectbox(
            "Provider",
            PROVIDERS,
            index=PROVIDERS.index(state.news_llm_provider),
            key="premarket_provider",
            help=f"Model: {', '.join(f'{p}={m}' for p, m in DEFAULT_PREMARKET_MODELS.items())}",
        )
        state.news_llm_provider = provider
        env_var = ENV_KEYS[provider]
        llm_key = os.getenv(env_var, "")
        if not llm_key:
            st.caption(f"⚠️ {env_var} is not set.")
        default_model = DEFAULT_PREMARKET_MODELS.get(provider, DEFAULT_NEWS_MODELS[provider])
        premarket_models = models_for(provider, default=default_model)
        st.selectbox(
            "Model",
            premarket_models,
            index=0,
            key=f"premarket_model_{provider}",
            help=f"Default: {default_model}. Applies to the next briefing you ask for below.",
        )
    with c2:
        if not symbols:
            st.info("Enter symbols in the sidebar first.")

    _premarket_results(symbols, llm_key)


def _start_replay_session(
    syms: "list[str]", key: str, secret: str, history_feed: str = DEFAULT_HISTORY_FEED,
) -> bool:
    """What the sidebar's ▶ Start does with Dummy data on: download the
    replayed day into SimLab's store and seed the page as it stood at the start
    time (09:29 ET unless changed). The pre-market briefing waits for the
    Pre-Market tab's button, as live. The clock waits there for the Agent
    tab's ▶ Start Agent. True when the replay is ready.

    Shared by the sidebar and by ▶ Start Agent, which loads the replay itself
    when it is not loaded yet, as the live branch starts the stream."""
    day = st.session_state.get(REPLAY_DAY_KEY) or replay.previous_session()
    start = st.session_state.get(REPLAY_START_KEY) or replay.DEFAULT_START
    if st.session_state.get("live_timeframe", TIMEFRAMES[0]) != "1Min":
        st.info("A replay plays 1-minute bars; the chart's timeframe setting does not apply to it.")
    progress = st.empty()
    with st.spinner(f"Loading the replay of {day:%a %Y-%m-%d}…"):
        try:
            session = replay.prepare(
                syms, day, start, key, secret, history_feed,
                progress=lambda msg: progress.caption(msg),
            )
        except Exception as exc:
            logging.getLogger(__name__).exception("The replay could not be loaded")
            progress.empty()
            st.error(f"Could not load the replay of {day:%Y-%m-%d}: {exc}")
            return False
    progress.empty()
    clock.bind(session)
    news_provider = st.session_state.get("news_llm_provider_select") or session.app.news_llm_provider
    if news_provider in ENV_KEYS:
        session.app.news_llm_provider = news_provider
        replay.score_initial_news(session, news_provider, os.getenv(ENV_KEYS[news_provider], ""))
    return True


def _begin_refresh(state: AppState) -> int:
    with state.stream_change:
        state.stream_generation += 1
        state.stream_start_error = None
        return state.stream_generation


def _load_basket(state, generation, syms, key, secret, feed, timeframe, history_feed,
                 finnhub_token, *, reload_only=False) -> bool:
    """Fetch off the UI thread. Stage the merge before touching any live buffer."""
    what = "bars (timeframe reload)" if reload_only else "bars (initial load)"
    sym = syms[0]

    def fetch(symbol):
        history = bar_history.fetch_live_bars(
            symbol, timeframe, key, secret, resolved, limit=MAX_BARS, what=what,
        )
        if not history.bars:
            raise ValueError(f"Empty history for {symbol}")
        if reload_only:
            return history, None
        trades = fetch_trades(symbol, key, secret, feed)
        news = fetch_live_news(symbol, key, secret, os.getenv("WORLD_NEWS_API_KEY", ""))
        daily, _ = bar_history.fetch_daily(symbol, key, secret, resolved)
        return history, (list(trades), news, daily)

    try:
        resolved = bar_history.resolve_history_feed(history_feed, sym, key, secret, timeframe)
        with st.spinner(f"Loading {', '.join(syms)} at {timeframe}…"), ThreadPoolExecutor(
            max_workers=min(3, len(syms))
        ) as pool:
            pending = {symbol: pool.submit(fetch, symbol) for symbol in syms}
            results = {}
            for sym, future in pending.items():
                results[sym] = future.result()

        with state.stream_change, ExitStack() as locks:
            if generation != state.stream_generation:
                return False
            staged = {}
            for sym, (history, extra) in results.items():
                target = state.symbol_states.get(sym) or SymbolState(sym, state)
                locks.enter_context(target.lock)
                temp = SymbolState(sym, state)
                if (not reload_only and state.timeframe == timeframe
                        and state.history_feed_resolved == resolved and target.bars):
                    temp.bars.extend(target.bars)
                    temp.provisional_bar_keys = set(target.provisional_bar_keys)
                    stream_common.merge_live_bars(temp, history.bars, history.provisional, history.settled)
                else:
                    stream_common.load_live_bars(temp, history.bars, history.provisional)
                staged[sym] = target, temp, extra

            for target, temp, extra in staged.values():
                target.bars = temp.bars
                target.provisional_bar_keys = temp.provisional_bar_keys
                if extra is not None:
                    target.trades, target.news, target.daily_bars = extra
                    target.news_impacts = {}
                    target.news_impact_details = {}
            state.symbol_states = {symbol: row[0] for symbol, row in staged.items()}
            state.symbols = list(staged)
            state.timeframe, state.feed = timeframe, feed
            state.api_key, state.api_secret = key, secret
            state.history_feed, state.history_feed_resolved = history_feed, resolved
            state.finnhub_token = finnhub_token
    except Exception as exc:
        with state.stream_change:
            if generation != state.stream_generation:
                return False
            state.stream_start_error = exc
            offline = connectivity.note_failure(exc)
            log_fetch_failure(what, [("Alpaca REST", exc)], symbol=sym,
                              consequence=f"staying on {state.timeframe}")
            if offline:
                state.status = (f"📡 Waiting for the connection — could not load {sym} "
                                f"({connectivity.describe(exc)})")
            else:
                state.status = f"Failed ({sym}): {exc}"
                st.error(f"Failed to load data for {sym}: {exc}")
        return False

    for sym, (history, extra) in results.items():
        log_fetch(what, history.source, symbol=sym, detail=f"{len(history.bars)} {timeframe} bars",
                  failures=history.failures)
        if extra is not None:
            log_fetch("trades (initial load)", "Alpaca REST", symbol=sym,
                      detail=f"{len(extra[0])} trades")
    return True


def _reload_timeframe(state: AppState, timeframe: str) -> bool:
    generation = _begin_refresh(state)
    if not _load_basket(state, generation, list(state.symbols), state.api_key, state.api_secret,
                        state.feed, timeframe, state.history_feed, state.finnhub_token, reload_only=True):
        return False
    with state.stream_change:
        if generation != state.stream_generation:
            return False
        launch_stream(list(state.symbols), state.api_key, state.api_secret, state.feed, state,
                      timeframe, data_source=state.data_source, finnhub_token=state.finnhub_token,
                      history_feed=state.history_feed_resolved)
        return True


def _start_live_session(
    state: AppState,
    syms: list[str],
    key: str,
    secret: str,
    feed: str,
    timeframe: str,
    data_source: str = DEFAULT_DATA_SOURCE,
    finnhub_token: str = "",
    history_feed: str = DEFAULT_HISTORY_FEED,
) -> bool:
    """Load history for every symbol and launch the bars + news streams.

    Shared by the sidebar ▶ Start and the agent panel's ▶ Start Agent (which
    starts the stream itself when it isn't running yet). Returns True when the
    streams were launched, False when loading any symbol failed.

    History, news and daily bars come from Alpaca REST whichever live source is
    chosen (news from Yahoo Finance too); `data_source` only decides which
    WebSocket takes over from there.

    A symbol that already has bars at this timeframe and history feed (a Stop
    followed by a Start) keeps them: the fetched history is merged in, filling
    the gap the stop left, and replacing provisional bars and, once settled,
    bars from a lesser source than SIP."""
    generation = _begin_refresh(state)
    offline = connectivity.check()
    if not offline.online:
        # Known to be down: every fetch below would time out in turn and hold
        # the page for half a minute to learn the same thing.
        with state.stream_change:
            if generation == state.stream_generation:
                state.stream_start_error = ConnectionError(
                    f"no connection since {_wall_clock_et(offline.since)}"
                )
                state.status = "📡 Waiting for the connection — no connection"
        return False
    loaded = list(dict.fromkeys(sym.strip().upper() for sym in syms if sym.strip()))
    if not loaded or not _load_basket(state, generation, loaded, key, secret, feed, timeframe,
                                      history_feed, finnhub_token):
        return False
    syms = loaded
    with state.stream_change:
        if generation != state.stream_generation:
            return False
        targets = {sym: state.symbol_states[sym] for sym in loaded}
        resolved = state.history_feed_resolved
    # A symbol with its own news-impact model is scored by it, on a background
    # thread (its first run downloads weeks of minute bars, which must not hold
    # up the stream); the rest go to the LLM.
    model_syms = [
        sym for sym in loaded
        if newsimpact_model.uses_model(sym, state.news_impact_method)
    ]
    for sym in model_syms:
        if targets[sym].news:
            newsimpact_model.launch_refresh(targets[sym], key, secret, resolved, force=True)
    # Once per ET day per ticker: the first start computes it from last week's
    # minute bars and stores it, later starts read it back.
    minute_momentum.launch_refresh(targets.values())
    news_llm_provider = state.news_llm_provider
    llm_key = os.getenv(ENV_KEYS[news_llm_provider], "")
    if llm_key:
        for sym, sym_state in targets.items():
            if generation != state.stream_generation:
                return False
            if not sym_state.news or sym in model_syms:
                continue
            try:
                impacts = score_news_impacts(sym, sym_state.news, news_llm_provider, llm_key)
            except Exception as exc:
                logging.getLogger(__name__).warning("News impact scoring failed for %s: %s", sym, exc)
                continue
            with state.stream_change, sym_state.lock:
                if generation != state.stream_generation:
                    return False
                sym_state.news_impacts = impacts
    with state.stream_change:
        if generation != state.stream_generation:
            return False
        state.status = "Connecting WebSocket…"
        session_id = _session_id()
        if session_id:
            register_live_session(session_id, state)
        launch_stream(
            syms, key, secret, feed, state, timeframe,
            data_source=data_source, finnhub_token=finnhub_token,
            history_feed=state.history_feed_resolved,
        )
        launch_stream_news(
            syms, key, secret, state, worldnews_key=os.getenv("WORLD_NEWS_API_KEY", "")
        )
    # No briefing here: it is written only when asked for, by the Pre-Market
    # tab's button (`_premarket_results`).
    return True


# --- recovery after a dropped connection or a restart ---------------------------

# The sidebar's "Resume automatically after a restart" box (kept in last_setup).
AUTO_RESUME_KEY = "agent_auto_resume"
# The sidebar's "Continue today's session" box (not kept: it is about the day).
CONTINUE_TODAY_KEY = "agent_continue_today"


def _has_today_ledger(state: AppState) -> bool:
    """A ledger from earlier today -- this run's, or one restored after a
    restart -- that ▶ Start Agent can carry on."""
    return (
        state.decision_tracker is not None
        and getattr(state, "session_date", "") == session_store.session_date()
    )


def _trade_sound_control(state: AppState) -> None:
    """The fill chime's volume, in the sidebar."""
    state.trade_sound_volume = st.slider(
        "Trade sound",
        min_value=0.0,
        max_value=0.60,
        value=state.trade_sound_volume,
        step=0.05,
        key="agent_trade_sound_volume",
        help="Volume of a short chime whenever an order fills — rising for a buy, "
        "falling for a sell. 0 (the default) is off. Your browser only allows "
        "sound after you interact with the page, which starting the agent satisfies.",
    )


def _stream_buttons() -> "tuple[bool, bool, bool]":
    """▶ Start, ⏰ Start at session start and ⏹ Stop, in the sidebar: whether
    each was clicked this run. Never drawn disabled, as `_agent_buttons` says."""
    start = st.button("▶ Start", type="primary", width="stretch", key="stream_start")
    at_open = st.button(
        "⏰ Start at session start",
        width="stretch",
        key="stream_start_at_open",
        help="Starts the live stream 5 minutes before the next 09:30 ET open, on the "
        "symbols and connection on screen now. **▶ Start Agent** pressed meanwhile "
        "waits too, and starts the agent 2 minutes before the open. It happens in "
        "the app, not in this tab, which may be closed; the computer has to be "
        "awake. NYSE holidays are skipped. ⏹ Stop cancels both.",
    )
    stop = st.button("⏹ Stop", width="stretch", key="stream_stop")
    return start, at_open, stop


def _agent_buttons() -> "tuple[bool, bool, bool, bool]":
    """▶ Start Agent, ⏹ Stop Agent, 🔄 Refresh Agent and Sell everything and
    stop, in the sidebar: whether each was clicked this run. The Agent tab acts
    on them (`_agent_panel`), since starting needs the agent settings drawn there.

    None is ever drawn disabled: the sidebar is drawn before the Agent tab acts
    on ▶ Start, and nothing after a start redraws it -- the page only polls
    fragments from then on, and Apple Trader's and Orchestra's rules are edited
    in fragments too -- so a state read here is one start out of date for the
    rest of the run. Sell everything was drawn disabled while there was no
    ledger, and so stayed grey all day after the day's first ▶ Start Agent
    (2026-12-03, Orchestra). A click with nothing to act on says so instead."""
    c1, c2 = st.columns(2)
    start = c1.button("▶ Start Agent", type="primary", width="stretch", key="agent_start")
    stop = c2.button("⏹ Stop Agent", width="stretch", key="agent_stop")
    refresh = st.button(
        "🔄 Refresh Agent",
        width="stretch",
        key="agent_refresh",
        help="Starts the running agent again on the settings on screen now: the "
        "Order execution account (local, paper or live), the personality and its "
        "model, Apple Trader's or Orchestra's rules, the symbols. Nothing is sold "
        "and today's ledger carries on; a different account opens its own. Moving "
        "off a broker account (Alpaca or IBKR) that still holds positions is "
        "refused, so they are not left without the agent's stop.",
    )
    sell_all = st.button(
        "Sell everything and stop",
        width="stretch",
        key="agent_sell_all_stop",
        help="Stops the agent, then sells every open position at market. On a "
        "broker account (Alpaca or IBKR) that is everything the account holds, "
        "not only what this session bought.",
    )
    return start, stop, refresh, sell_all


def _session_checkboxes(state: AppState) -> None:
    """The day's two run settings, in the sidebar: whether ▶ Start Agent
    continues today's ledger, and whether a restart starts the run again.
    Drawn before the Agent tab and the restart check that read them."""
    if _has_today_ledger(state):
        kept = len(state.decision_tracker.decisions)
        st.checkbox(
            f"Continue today's session ({kept} decision{'s' if kept != 1 else ''} so far)",
            value=True,
            key=CONTINUE_TODAY_KEY,
            help="▶ Start Agent carries on today's ledger — cash, positions and "
            "every decision — with the agent log, the equity curve and Apple "
            "Trader's levels, an open position and a stand-down. Unticked, it "
            "opens a fresh ledger on the starting budget; today's saved session "
            "is kept beside it in data/sessions/ rather than overwritten. A "
            "different venue always starts fresh.",
        )
    st.checkbox(
        "Resume automatically after a restart",
        value=True,
        key=AUTO_RESUME_KEY,
        help="If the app goes down while the live stream or the agent is running "
        "— a crash, a hang the supervisor (run_app.py) restarted, or a restart "
        "of the server — the first page to open afterwards starts them again "
        "as they were, on the same venue, continuing today's ledger. A run "
        "that was stopped (⏹ Stop Agent, a stop-out) stays stopped. A page "
        "that only lost its connection needs none of this: it takes back the "
        "session that kept running.",
    )
# How often a resume that could not start (no network yet) is tried again.
RESUME_RETRY_SEC = 30
# How long the banner saying what was recovered stays above the tabs.
RECOVERY_BANNER_SEC = 10 * 60
# A start waiting for the connection is tried again no sooner than this after
# its last try, and only while the connection is there (`connectivity`).
CONNECTION_RETRY_SEC = 15
# How long the sidebar says the connection came back.
CONNECTION_BACK_SHOWN_SEC = 5 * 60


class NoConnection(Exception):
    """A start that could not reach what it needs -- the history to load, the
    broker account to check -- because the connection is down. Raised before
    anything was stopped or changed; the caller waits (`_wait_for_connection`)."""


# What each waiting start is called on screen, and the button that cancels it.
_WAITING_STARTS = {
    "stream": ("▶ Start", "⏹ Stop"),
    "agent": ("▶ Start Agent", "⏹ Stop Agent"),
    "refresh": ("🔄 Refresh Agent", "⏹ Stop Agent"),
}


def _wall_clock_et(ts: float) -> str:
    """A wall-clock time as the app shows times: ET, to the minute."""
    return datetime.fromtimestamp(ts, market_hours.MARKET_TZ).strftime("%H:%M ET")


def _duration_text(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} s"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d} min"


def _wait_slot(kind: str) -> str:
    """Where a waiting start is kept: a stream's apart from an agent's, so that
    ▶ Start Agent pressed while ▶ Start waits does not drop the stream's start
    (the agent's start counts a stream whose symbols are set as up)."""
    return "stream" if kind == "stream" else "agent"


def _connection_waits(state: AppState) -> "dict[str, dict]":
    """`state.connection_waits`, made on a state built before it existed: a
    running app keeps its AppState through a code save, which reloads this
    module but not that object (see `streamlit-reload-stale-classes`)."""
    waits = state.__dict__.get("connection_waits")
    if waits is None:
        waits = state.connection_waits = {}
    return waits


def _wait_for_connection(
    state: AppState,
    kind: str,
    reason: str,
    symbols: "list[str]",
    kwargs: dict,
    *,
    previous: "dict | None" = None,
    announce: bool = True,
) -> None:
    """Hold a start that found no connection, to go ahead on its own once the
    connection is back (`_retry_connection_wait`); the sidebar shows the wait
    (`_connection_status`). `kind` is "stream" (▶ Start, `kwargs` for
    `_start_live_session`), "agent" (▶ Start Agent, `_start_agent`'s) or
    "refresh" (🔄 Refresh Agent, `_refresh_agent`'s). One wait per slot
    (`_wait_slot`): a newer start replaces an older one, keeping its `since`
    when it is the same start tried again. `announce` says it under the
    button too."""
    slot = _wait_slot(kind)
    previous = previous if previous is not None else _connection_waits(state).get(slot)
    same = bool(previous) and previous.get("kind") == kind
    now = time.time()
    _connection_waits(state)[slot] = {
        "kind": kind,
        "reason": reason,
        "symbols": list(symbols),
        "kwargs": dict(kwargs),
        "since": previous["since"] if same else now,
        "attempts": previous.get("attempts", 1) + 1 if same else 1,
        "retry_at": now + CONNECTION_RETRY_SEC,
    }
    logging.getLogger(__name__).warning(
        "%s waits for the connection: %s", _WAITING_STARTS[kind][0], reason
    )
    if announce:
        what, cancel = _WAITING_STARTS[kind]
        meanwhile = (
            " The running agent goes on as it was meanwhile."
            if kind == "refresh" and state.agent_running
            else " Nothing was started or stopped."
        )
        st.warning(
            f"📡 {what} is waiting for the connection: {reason}.{meanwhile} It goes "
            f"ahead on its own once the connection is back — the sidebar shows the "
            f"wait. {cancel} cancels it."
        )


def _cancel_connection_wait(state: AppState, *kinds: str) -> None:
    waits = _connection_waits(state)
    for slot, wait in list(waits.items()):
        if wait.get("kind") in kinds:
            waits.pop(slot, None)


# Two pages on one state (a reload taking over a session) must not both take
# the same waiting start.
_WAIT_CLAIM_LOCK = threading.Lock()


def _retry_connection_wait(state: AppState) -> None:
    """Try waiting starts again -- the stream's before the agent's -- once
    each is due and the connection is there. A full run's work: starting a
    stream draws spinners and messages."""
    for slot in ("stream", "agent"):
        if not connectivity.status().online:
            return
        with _WAIT_CLAIM_LOCK:
            wait = _connection_waits(state).get(slot)
            if not wait or time.time() < wait.get("retry_at", 0):
                continue
            _connection_waits(state).pop(slot, None)
        if not _retry_one(state, wait):
            return  # still no connection: the next one would only find the same


def _retry_one(state: AppState, wait: dict) -> bool:
    """One waiting start, tried again. False when it found no connection
    again, and waits on."""
    kind, symbols, kwargs = wait["kind"], wait["symbols"], wait["kwargs"]
    try:
        if kind == "stream":
            started = _start_live_session(state, symbols, **kwargs)
            if not started and connectivity.is_connection_error(state.stream_start_error):
                raise NoConnection(
                    "could not load the history "
                    f"({connectivity.describe(state.stream_start_error)})"
                )
        elif kind == "refresh":
            started = _refresh_agent(state, symbols, **kwargs)
        else:
            started = _start_agent(state, symbols, **kwargs)
    except NoConnection as exc:
        _wait_for_connection(
            state, kind, str(exc), symbols, kwargs, previous=wait, announce=False
        )
        return False
    what = _WAITING_STARTS[kind][0]
    waited = _duration_text(time.time() - wait["since"])
    if started:
        if kind != "stream":
            append_agent_log(state, {"type": "status", "text": (
                f"📡 {what} went ahead once the connection came back "
                f"(waited {waited})."
            )})
            session_store.save(state)
        st.success(f"📡 The connection is back: {what} went ahead after {waited}.")
    return True


def _connection_status(state: AppState) -> None:
    """The sidebar's connection lines: no connection since when, or that it
    came back; and each start that waits for it. Nothing while all is well."""
    status = connectivity.status()
    now = time.time()
    if not status.online:
        st.warning(
            f"📡 **No connection** since {_wall_clock_et(status.since)} "
            f"({_duration_text(now - status.since)}) — waiting for it. The streams "
            "reconnect on their own; the portfolio keeps its last value."
        )
    elif status.last_outage and now - status.last_outage[1] < CONNECTION_BACK_SHOWN_SEC:
        started, ended = status.last_outage
        st.caption(
            f"📡 Connection back at {_wall_clock_et(ended)} after "
            f"{_duration_text(ended - started)} without it."
        )
    due = False
    for wait in list(_connection_waits(state).values()):
        what, cancel = _WAITING_STARTS[wait["kind"]]
        st.warning(
            f"⏳ {what} waits for the connection (since {_wall_clock_et(wait['since'])}): "
            f"{wait['reason']}. It goes ahead on its own once the connection is "
            f"back; {cancel} cancels it."
        )
        due = due or now >= wait.get("retry_at", 0)
    # Only a full run can start a stream or an agent: ask for one once a
    # retry is due and the connection is there.
    if due and status.online and _polling_alone():
        st.rerun(scope="app")


# --- the start at the session's start (see session_start) -----------------------

# How many off-page starts this page has drawn (`session_start.events`).
_SESSION_START_SEEN_KEY = "_session_start_seen"


def _start_keys(alpaca_key: str, alpaca_secret: str, finnhub_token: str) -> dict:
    """The credentials a planned start is made with: the sidebar's, else the
    environment's."""
    return {
        "key": alpaca_key.strip() or os.getenv("ALPACA_API_KEY", ""),
        "secret": alpaca_secret.strip() or os.getenv("ALPACA_SECRET", ""),
        "finnhub_token": finnhub_token,
    }


def _plan_stream_start(state: AppState, syms: "list[str]", keys: dict, connection: dict) -> None:
    """What ⏰ Start at session start does: plan ▶ Start, on the settings on
    screen now, for 5 minutes before the next open. What streams already goes
    on until then."""
    _cancel_connection_wait(state, "stream")
    session_id = _session_id()
    session_start.arm_stream(state, {"symbols": list(syms), **connection}, keys, session_id)
    if session_id:
        # So that a page opened after this one is gone finds the plan.
        register_live_session(session_id, state)


def _plan_agent_start(state: AppState, syms: "list[str]", start: dict) -> None:
    """What ▶ Start Agent does while the stream is to be started at the
    session's start: plan the agent for 2 minutes before the open. `start` is
    `_start_agent`'s keywords. A setup that cannot start is refused now, not at
    09:28 with nobody there."""
    config = start["apple_config"]
    refusal = _start_refusal(syms, start["personality"], start["provider"], config)
    if refusal:
        st.error(refusal)
        return
    plan = session_start.arm_agent(state, {
        "personality": start["personality"],
        "provider": start["provider"],
        "model": start["model"],
        "symbols": list(syms),
        "trading_mode": start["trading_mode_choice"],
        "starting_budget": float(start["starting_budget"]),
        "apple_config": asdict(config) if config is not None else None,
        "continue_today": bool(start["continue_today"]),
    })
    st.info(
        _planned_line(plan, "agent")
        + (" The agent running now goes on until then." if state.agent_running else "")
        + " To start it now, press ▶ Start first.",
        icon="⏰",
    )


def _agent_start_kwargs(
    state: AppState, spec: dict, connection: dict, keys: dict, *, continue_today: bool,
) -> dict:
    """`_start_agent`'s keywords from a saved `run_spec`."""
    return dict(
        personality=spec.get("personality") or DEFAULT_PERSONALITY,
        provider=spec.get("provider") or state.llm_provider,
        model=spec.get("model") or "",
        apple_config=_apple_config_from(spec.get("apple_config"), spec.get("personality")),
        trading_mode_choice=spec.get("trading_mode") or DEFAULT_TRADING_MODE,
        starting_budget=float(spec.get("starting_budget") or PAPER_STARTING_CASH),
        continue_today=continue_today,
        alpaca_key=keys["key"],
        alpaca_secret=keys["secret"],
        finnhub_token=keys["finnhub_token"],
        **{k: connection[k] for k in ("feed", "data_source", "history_feed")},
    )


def run_session_start(state: AppState, part: str) -> None:
    """Start the "stream" or the "agent" of `state`'s plan, now due.

    Runs on `session_start`'s thread, with no page: nothing drawn here is seen.
    What went wrong goes on the plan, for the sidebar, and what started into
    the agent's log."""
    plan = session_start.plan_of(state)
    spec = plan[part]
    if spec is None:
        return
    if part == "stream":
        _run_planned_stream(state, plan, spec)
    else:
        _run_planned_agent(state, plan, spec)


def _stream_start_failure(state: AppState) -> str:
    exc = state.stream_start_error
    if exc is None:
        return "another start of the stream was under way"
    return connectivity.describe(exc) if connectivity.is_connection_error(exc) else str(exc)


def _run_planned_stream(state: AppState, plan: dict, spec: dict) -> None:
    if plan["session"]:
        # Again: a code save since the plan was made has emptied the registry.
        register_live_session(plan["session"], state)
    keys = plan["keys"]
    started = _start_live_session(
        state, list(spec["symbols"]), keys["key"], keys["secret"], spec["feed"],
        spec["timeframe"], data_source=spec["data_source"],
        finnhub_token=keys["finnhub_token"], history_feed=spec["history_feed"],
    )
    session_start.finish(
        state, "stream", spec, "" if started else _stream_start_failure(state)
    )


def _run_planned_agent(state: AppState, plan: dict, spec: dict) -> None:
    label = _personality_label(spec["personality"])
    planned = session_start.when(session_start.start_at(plan, "agent"))
    start = _agent_start_kwargs(
        state, spec, plan["connection"], plan["keys"], continue_today=spec["continue_today"],
    )
    refusal = _start_refusal(
        spec["symbols"], start["personality"], start["provider"], start["apple_config"]
    )
    if refusal:
        # Asked again it would only refuse again.
        if session_start.finish(state, "agent", spec):
            session_start.give_up(state, f"{label} was not started at {planned}: {refusal}")
        return
    error = ""
    try:
        started = _start_agent(state, list(spec["symbols"]), **start)
    except NoConnection as exc:
        started, error = False, str(exc)
    if not started and not error:
        error = (
            _stream_start_failure(state) if state.stream_start_error is not None
            else "the agent running before it had not finished its cycle"
        )
    if not session_start.finish(state, "agent", spec, error):
        # ⏹ Stop Agent, or a new ▶ Start Agent, while it was being started.
        if started:
            stop_agent(state)
            append_agent_log(state, {"type": "status", "text": (
                f"⏰ {label}'s start planned for {planned} was cancelled while it was "
                "being made; the agent was stopped."
            )})
            session_store.save(state)
        return
    if started:
        now = clock.now()
        late = now - session_start.start_at(plan, "agent") > timedelta(minutes=1)
        append_agent_log(state, {"type": "status", "text": (
            f"⏰ {label} started at {session_start.when(now)}"
            + (f", later than the {planned} planned" if late else ", as planned")
            + "."
        )})
        session_store.save(state)


def _planned_line(plan: dict, part: str) -> str:
    """One planned start, as the sidebar and the button's answer say it."""
    at = session_start.start_at(plan, part)
    if part == "stream":
        what = f"The live stream ({', '.join(plan['stream']['symbols'])})"
        cancel = "⏹ Stop"
    else:
        what = _personality_label(plan["agent"]["personality"])
        cancel = "⏹ Stop Agent"
    if clock.now() < at:
        time_text = session_start.when(at)
    elif part == "agent" and plan["stream"] is not None:
        time_text = "once the stream is up"
    else:
        time_text = "now"
    venue = f" on {_venue_badge(plan['agent']['trading_mode'])}" if part == "agent" else ""
    return f"{what} starts {time_text}{venue}; {cancel} cancels it."


def _session_start_status(state: AppState) -> None:
    """The sidebar's lines on the start at the session's start: what is
    planned, why it has not happened yet, or that it did not at all."""
    plan = session_start.plan_of(state)
    if plan and session_start.waiting(state):
        st.info("\n\n".join(
            _planned_line(plan, part)
            for part in session_start.PARTS if plan[part] is not None
        ), icon="⏰")
        if plan["error"]:
            st.warning(
                f"Not started yet: {plan['error']}. Tried again every "
                f"{session_start.RETRY_SEC:.0f} s until the close.",
                icon="⏰",
            )
    note = session_start.note_of(state)
    if note:
        st.warning(note, icon="⏰")


def _rearm_session_start(state: AppState, keys: dict) -> None:
    """Go on, after a restart, with the start at the session's start that was
    planned before it -- unless "Resume automatically after a restart" is
    unticked, which drops it."""
    if _replaying():
        return
    record = session_start.saved()
    if record is None:
        return
    if not st.session_state.get(AUTO_RESUME_KEY, True):
        session_start.forget_saved()
        return
    session_id = _session_id()
    session_start.rearm(state, record, keys, session_id)
    if session_id:
        register_live_session(session_id, state)
    if not keys["key"] or not keys["secret"]:
        session_start.give_up(state, (
            "The start planned for the session's start was dropped by a restart of the "
            "app: the Alpaca API key and secret are not in the environment "
            "(ALPACA_API_KEY / ALPACA_SECRET)."
        ))


def _apple_config_from(
    raw: "dict | None", personality: "str | None" = None,
) -> "AppleTraderConfig | OrchestraConfig | PearTraderConfig | None":
    """The rule agent's configuration a run was started with, back from its
    saved `run_spec`: Apple Trader's, Orchestra's (`{"racers": [...]}`) or
    Pear Trader's."""
    if not raw:
        return None
    if personality == PEAR_TRADER_KEY:
        return pear_config(raw)
    known = {f.name for f in fields(AppleTraderConfig)}
    if "racers" in raw:
        return OrchestraConfig(
            [
                AppleTraderConfig(**{k: v for k, v in racer.items() if k in known})
                for racer in raw["racers"]
            ],
            selection=raw.get("selection"),
            mode=raw.get("mode") or "race",
            budget_pct=raw.get("budget_pct") or {},
            halt_on_stop=bool(raw.get("halt_on_stop", False)),
            one_holder=bool(raw.get("one_holder", False)),
            profit_per_session=raw.get("profit_per_session") or {},
        )
    return AppleTraderConfig(**{k: v for k, v in raw.items() if k in known})


def _run_label(run: dict) -> str:
    """'the live stream and Apple Trader' -- what `run` started, for the banner."""
    parts = []
    if run.get("stream"):
        parts.append(f"the live stream ({', '.join(run['stream'].get('symbols') or [])})")
    if run.get("agent"):
        parts.append(_personality_label(run["agent"].get("personality", "")))
    return " and ".join(parts) or "nothing"


def _resume_after_restart(
    state: AppState, alpaca_key: str, alpaca_secret: str, finnhub_token: str
) -> None:
    """Start again what the app went down in the middle of.

    The day's file says what was running when the process last saved
    (`session_store.take_resume`): the live stream, the agent, or both. The
    first session after a restart starts them as they were -- the agent on the
    same venue, continuing today's ledger, Apple Trader taking back its open
    position and stand-down -- unless the sidebar's "Resume automatically
    after a restart" is unticked. A stream that cannot start yet (whatever
    took the app down may have taken the network with it) is tried again
    every RESUME_RETRY_SEC; an agent the setup refuses is reported, not retried.
    """
    if not st.session_state.get(AUTO_RESUME_KEY, True):
        if (state.recovery or {}).get("pending"):
            state.recovery = None
        return
    pending = (state.recovery or {}).get("pending")
    if pending is not None and time.time() < (state.recovery or {}).get("retry_at", 0):
        return
    if pending is not None and not connectivity.status().online:
        # Every fetch would only time out again, holding the page meanwhile.
        return
    run = pending or session_store.take_resume(state)
    if not run:
        return
    attempts = (state.recovery or {}).get("attempts", 0) + 1 if pending else 1
    stream, agent = run.get("stream") or {}, run.get("agent")
    key = alpaca_key.strip() or os.getenv("ALPACA_API_KEY", "")
    secret = alpaca_secret.strip() or os.getenv("ALPACA_SECRET", "")
    if not key or not secret:
        state.recovery = {
            "kind": "restart", "at": time.time(), "run": run,
            "error": "the Alpaca API key and secret are not in the environment "
            "(ALPACA_API_KEY / ALPACA_SECRET), so nothing was started — enter them "
            "and press ▶ Start.",
        }
        return
    connection = {
        "feed": stream.get("feed") or "iex",
        "data_source": stream.get("data_source") or DEFAULT_DATA_SOURCE,
        "history_feed": stream.get("history_feed") or DEFAULT_HISTORY_FEED,
    }
    error = ""
    started = True
    if stream:
        try:
            started = _start_live_session(
                state, list(stream["symbols"]), key, secret, connection["feed"],
                stream.get("timeframe") or TIMEFRAMES[0],
                data_source=connection["data_source"], finnhub_token=finnhub_token,
                history_feed=connection["history_feed"],
            )
        except Exception as exc:
            logging.getLogger(__name__).exception("Resuming the live stream failed")
            started, error = False, f"{type(exc).__name__}: {exc}"
        if not started:
            state.recovery = {
                "kind": "restart", "at": time.time(), "run": run, "pending": run,
                "attempts": attempts, "retry_at": time.time() + RESUME_RETRY_SEC,
                "error": error or state.status,
            }
            # The day's run is handed out once per process, to this state: a
            # reload has to find it again (adopt_orphaned_session) to go on trying.
            session_id = _session_id()
            if session_id:
                register_live_session(session_id, state)
            return
    if agent:
        agent_syms = list(agent.get("symbols") or stream.get("symbols") or [])
        agent_kwargs = _agent_start_kwargs(
            state, agent, connection,
            {"key": key, "secret": secret, "finnhub_token": finnhub_token},
            continue_today=True,
        )
        try:
            started = _start_agent(state, agent_syms, **agent_kwargs)
        except NoConnection as exc:
            # Not a refusal: the account could not be asked. It starts once
            # the connection is back, like a ▶ Start Agent that found none.
            _wait_for_connection(
                state, "agent", str(exc), agent_syms, agent_kwargs, announce=False
            )
            state.recovery = {
                "kind": "restart", "at": time.time(), "run": run, "error": "",
                "waiting": str(exc),
            }
            return
        except Exception as exc:
            logging.getLogger(__name__).exception("Resuming the agent failed")
            started, error = False, f"{type(exc).__name__}: {exc}"
        if started:
            append_agent_log(state, {"type": "status", "text": (
                f"{_personality_label(agent.get('personality', ''))} started again "
                "automatically: the app restarted while it was running."
            )})
        else:
            error = error or "the agent's setup was refused — see the message above."
    state.recovery = {"kind": "restart", "at": time.time(), "run": run, "error": error}


@st.fragment(run_every=WATCHDOG_BEAT_SEC)
def _page_watchdog() -> None:
    """The heartbeat of the page's own watchdog (see page_watchdog), which
    reloads this tab when Streamlit's frontend has died under a healthy server.
    The first page after such a reload says why; the full run draws that in
    the recovery banner."""
    report = page_watchdog()
    if report:
        state = _get_state()
        recovery = state.recovery or {"kind": "reconnect", "at": time.time()}
        state.recovery = {**recovery, "reload": report}
        st.rerun(scope="app")


@st.fragment(run_every=RESUME_RETRY_SEC)
def _resume_retry_timer() -> None:
    """Rerun the whole app once a pending resume is due to be tried again --
    only a full run can start a stream. Drawn only while one is pending."""
    recovery = _get_state().recovery or {}
    if recovery.get("pending") and time.time() >= recovery.get("retry_at", 0):
        st.rerun(scope="app")


def _recovery_banner(state: AppState) -> None:
    """Say, above the tabs, what came back after a dropped connection or a
    restart, for RECOVERY_BANNER_SEC -- or that it has not yet."""
    recovery = state.recovery
    if not recovery:
        return
    run = recovery.get("run") or {}
    if recovery.get("pending"):
        st.warning(
            f"♻️ The app restarted while {_run_label(run)} was running. Starting it "
            f"again failed ({recovery.get('error') or 'unknown error'}); trying again "
            f"every {RESUME_RETRY_SEC} s (attempt {recovery.get('attempts', 1)}). "
            "▶ Start or ⏹ Stop takes over."
        )
        _resume_retry_timer()
        return
    if recovery.get("waiting") and _connection_waits(state).get("agent"):
        st.warning(
            f"♻️ The app restarted while {_run_label(run)} was running. "
            f"{_personality_label((run.get('agent') or {}).get('personality', ''))} "
            f"waits for the connection ({recovery['waiting']}) and starts again on "
            "its own once it is back. ⏹ Stop Agent cancels it."
        )
        return
    if time.time() - recovery.get("at", 0) > RECOVERY_BANNER_SEC:
        return
    if recovery["kind"] == "reconnect":
        running = [
            label for label, on in (
                ("the live stream", session_store.is_streaming(state)),
                (_personality_label(state.llm_personality), state.agent_running),
            ) if on
        ]
        reload = recovery.get("reload")
        what = (
            f"This page reloaded itself because {describe_reload(reload)}"
            if reload else "The connection to the app dropped and came back"
        )
        if running:
            st.info(
                f"🔌 {what}. This page took over the session that kept running "
                f"meanwhile: {' and '.join(running)} never stopped."
            )
        elif reload:
            st.info(f"🔌 {what}.")
    elif recovery.get("error"):
        st.error(
            f"♻️ The app restarted while {_run_label(run)} was running, and could not "
            f"start all of it again: {recovery['error']}"
        )
    else:
        st.success(
            f"♻️ The app restarted while {_run_label(run)} was running, and started it "
            "again" + (" — continuing today's ledger" if run.get("agent") else "")
            + ". Untick \"Resume automatically after a restart\" in the sidebar to "
            "leave it stopped next time."
        )


@st.fragment(run_every=POLL_SEC)
def _replay_banner() -> None:
    """Dummy data's one line above the tabs: which day, what time it is in
    it, and whether it is playing -- the presenter's clock."""
    state = _get_state()
    if replay.session_of(state) is None:
        st.caption(
            "🎬 **Dummy data** — ▶ Start in the sidebar loads the replayed day; "
            "▶ Start Agent below it plays it, at the speed of a real session."
        )
        return
    st.caption(state.status)


@contextmanager
def _panel_guard(label: str):
    """Keep one tab's failure from taking the whole page down.

    An exception escaping a tab used to end the script run where it was raised:
    every tab after it -- the Agent tab among them -- was left undrawn behind a
    traceback, and a dropped connection to any one data source was enough. The
    error is shown in its own tab instead and the run goes on. Streamlit's own
    rerun/stop signals are BaseExceptions and pass through."""
    try:
        yield
    except Exception as exc:
        if connectivity.note_failure(exc):
            # The network, not a bug: no traceback, and say what happens next.
            logging.getLogger(__name__).warning(
                "%s could not draw without the connection: %s: %s",
                label, type(exc).__name__, exc,
            )
            st.warning(
                f"📡 {label} needs the connection, which is down "
                f"({type(exc).__name__}: {connectivity.describe(exc)}). It is drawn "
                "again once the connection is back; the rest of the app, the stream "
                "and the agent go on."
            )
            return
        logging.getLogger(__name__).exception("%s failed to draw", label)
        st.warning(
            f"⚠️ {label} hit an error and was skipped this time ({type(exc).__name__}: "
            f"{exc}). The rest of the app, the stream and the agent are not affected; "
            "it is drawn again on the next refresh."
        )
        with st.expander("Error details"):
            st.exception(exc)


@st.fragment(run_every=AGENT_PERFORMANCE_POLL_SEC)
def _sample_hidden_portfolio() -> None:
    state = _get_state()
    tracker = state.decision_tracker
    if tracker and (state.trading_mode == "local" or not tracker.broker.is_simulated):
        _record_live_equity_point(state)


_agent_walls_jobs = BackgroundJobs("agent-walls")


@st.fragment(run_every=OPTIONS_POLL_SEC)
def _poll_hidden_walls() -> None:
    state = _get_state()
    if replay.is_replay(state):
        return
    for item in state.iter_symbol_states():
        with item.lock:
            spot = item.last_price
        _agent_walls_jobs.submit(
            item.symbol, id(item),
            lambda item=item, spot=spot: _refresh_agent_walls(item.symbol, item, spot),
        )


def _draw_panel(tab, label, render):
    with _panel_guard(f"The {label} tab"):
        tab_state.draw_tab(label, tab, render)


def build_ui() -> None:
    st.set_page_config(
        page_title="Agent Stonks",
        page_icon="📈",
        layout="wide",
    )
    agent_note_style()
    # The setup the last session left -- symbols, connection, chart settings,
    # personality, Apple Trader's rules, venue -- before any widget is drawn,
    # so a restart or a reconnect opens where it was (see last_setup).
    last_setup.restore()
    tab_state.refresh_tab_keep()
    # Sidebar actions read the timeframe even while its widget is hidden.
    if "live_timeframe" in st.session_state:
        st.session_state.live_timeframe = st.session_state.live_timeframe

    with st.sidebar:
        # The session timer, on top; filled once there is a state to read
        # the clock from.
        timer_slot = st.container()
        # What ▶ Start streams, above it.
        symbols_input = st.text_input(
            "Symbols",
            value="AAPL",
            key="sidebar_symbols",
            placeholder="AAPL, TSLA, MSFT…",
            help="One or more tickers, comma- or space-separated. All live plots, "
            "analyses, and the trading agent cover every listed symbol.",
        )
        start_clicked, at_open_clicked, stop_clicked = _stream_buttons()
        if _replaying():
            st.caption("🎬 Dummy data is on (Connection): Start loads a replay.")
        # Filled at the end of the run, after every Start/Stop below has acted,
        # so a click shows its own result rather than the state before it.
        status_slot = st.container()
        # The agent's run settings, ahead of the Agent tab that reads them.
        run_state = _get_state()
        st.session_state[_SESSION_START_SEEN_KEY] = session_start.events(run_state)
        with timer_slot:
            _session_timer()
        _execution_controls()
        _trade_sound_control(run_state)
        _session_checkboxes(run_state)
        agent_clicks = _agent_buttons()
        # What the agent buttons report, under them: filled by the Agent tab.
        agent_feedback = st.container()
        with st.expander("Connection"):
            dummy_data = st.checkbox(
                "Dummy data — replay a past session",
                key=DUMMY_DATA_KEY,
                help=(
                    "Plays a session that already happened through this app as though "
                    "it were live, one second per second — for demos.\n\n"
                    "**▶ Start** (above) downloads the day, shows the chart as it stood "
                    "at the start time and prepares the pre-market briefing (or loads "
                    "the one written for that day before). **▶ Start Agent** "
                    "sets the clock running and starts the agent, as on a "
                    "real morning.\n\n"
                    "Orders only ever fill locally at the replayed price. Your live "
                    "session is left as it is and comes back when this is switched off."
                ),
            )
            if dummy_data:
                newest = replay.last_replayable_day()
                st.date_input(
                    "Replayed day",
                    value=min(replay.previous_session(), newest),
                    max_value=newest,
                    key=REPLAY_DAY_KEY,
                    help="The previous session by default. A day's whole tape can be "
                    "downloaded from 20:30 ET.",
                )
                st.time_input(
                    "Starts at (ET)",
                    value=replay.DEFAULT_START,
                    step=60,
                    key=REPLAY_START_KEY,
                    help="Where the clock stands until ▶ Start Agent. 09:29 shows the "
                    "agent arming before the bell.",
                )
            live_source = st.selectbox(
                "Live data source",
                list(LIVE_SOURCES),
                index=list(LIVE_SOURCES).index(DEFAULT_LIVE_SOURCE),
                format_func=lambda s: LIVE_SOURCE_LABELS.get(s, s),
                key="sidebar_live_source",
                help=(
                    "Which WebSocket fills the live bar series, and — for Alpaca — which "
                    "of its feeds. **Finnhub** streams the consolidated trade tape and the "
                    "candles are built from it here, so the newest candle is the minute in "
                    "progress rather than the last one to close; it needs FINNHUB_API_KEY. "
                    "**Alpaca** streams ready-made bars off the named feed and is the only "
                    "one of the two that also streams bid/ask.\n\n"
                    "The feed travels further than the socket: the bid/ask quote poll and "
                    "the price every agent fills at read it whichever source is streaming, "
                    "so Finnhub rides on IEX quotes — the one Alpaca feed served on every "
                    "plan. Alpaca credentials are required either way, because the REST "
                    "fallback, the bar backfill and (under Finnhub) the quote poll all run "
                    "on them. Historical bars have their own setting below."
                ),
            )
            data_source, feed = LIVE_SOURCES[live_source]
            history_feed = st.selectbox(
                "History / backfill source",
                HISTORY_FEEDS,
                index=0,
                key="sidebar_history_feed",
                help=(
                    "Where REST bars come from — the initial history load, the timeframe "
                    "reload, the periodic backfill and the stream-down fallback poll, which "
                    "all fill the same buffer the live socket fills.\n\n"
                    "**IEX carries under 4% of consolidated volume** (measured on AAPL: 1.56M "
                    "vs 41.6M shares over the same 390 minutes), so IEX history next to a "
                    "consolidated live stream puts a ~26x volume step mid-series that "
                    "relative volume, the volume profile and the models' volume features all "
                    "sum across.\n\n"
                    "**auto** (recommended) uses Alpaca SIP — real-time on a paid plan, or "
                    "held back 16 minutes on a free/basic plan, which refuses only the "
                    "trailing 15 minutes. Delayed SIP is still the right backfill source: "
                    "backfill repairs *holes*, and the live stream already owns the recent "
                    "window. Failing that it uses yfinance (within 1.5% of SIP, free, ~15 min "
                    "delayed, ~7 days of minute history), and IEX only when neither answers.\n\n"
                    "Whatever is chosen here, the live buffer takes regular-session bars "
                    "older than 15 minutes from yfinance, and this source serves the rest "
                    "(pre/post-market, where yfinance reports zero volume). The last 15 "
                    "minutes come from IEX and are replaced once they settle; the minute in "
                    "progress is the live stream's. A Stop then Start keeps the buffered "
                    "bars and fills only the gap."
                ),
            )
            finnhub_token_input = st.text_input(
                "Finnhub API Key",
                type="password",
                placeholder="From env FINNHUB_API_KEY if blank",
            )
            api_key = st.text_input(
                "Alpaca API Key",
                type="password",
                placeholder="From env ALPACA_API_KEY if blank",
            )
            api_secret = st.text_input(
                "Alpaca Secret",
                type="password",
                placeholder="From env ALPACA_SECRET if blank",
            )
        # Invisible; ahead of the tabs, so nothing they draw can keep the page
        # from watching itself.
        _page_watchdog()
    finnhub_token = finnhub_token_input.strip() or os.getenv("FINNHUB_API_KEY", "")
    state = _get_state()
    with _panel_guard("Restart recovery"):
        _resume_after_restart(state, api_key, api_secret, finnhub_token)
        _rearm_session_start(state, _start_keys(api_key, api_secret, finnhub_token))
        _recovery_banner(state)
    with _panel_guard("Waiting for the connection"):
        _retry_connection_wait(state)
    if _replaying():
        _replay_banner()
    symbols = _effective_symbols(state, symbols_input)

    (
        tab_agent, tab_portfolio, tab_live, tab_news, tab_premarket, tab_candidates,
        tab_analysis, tab_walls, tab_models, tab_notifications,
    ) = st.tabs(
        [
            "🤖 Agent", "💼 Portfolio", "📡 Live", "📰 News", "🌅 Pre-Market",
            "🎼 Candidates", "🔬 Technical Analysis", "🧱 Put/Call Walls",
            "🧠 ML Models", "🔔 Notifications",
        ], key="dashboard_tab", on_change="rerun",
    )

    def draw_live():
        if replay.is_replay(state):
            st.caption(
                "🎬 Dummy data: a stored session played back at the speed of a real one."
            )
            agent_note(
                "The newest candle is the minute in progress, walked from the stored "
                "bar's open through its extremes to its close, and replaced by the "
                "stored bar when the minute ends. There is no bid/ask and no options "
                "chain to replay."
            )
        else:
            agent_note(
                "Live candles are built locally from the Finnhub trade tape by default, so the "
                "newest candle is the minute in progress. Bid/ask, the bar backfill and the "
                "stream-down fallback still come from Alpaca REST — and on a free Alpaca "
                "account the IEX feed only serves US market hours (9:30–16:00 ET). "
                "Switch sources in the sidebar's Connection expander."
            )
        _live_panel()

    with _panel_guard("Stream controls"):
        timeframe = st.session_state.get("live_timeframe", TIMEFRAMES[0])

        timeframe_changed = (
            state.symbols
            and state.api_key
            and not replay.is_replay(state)
            and timeframe != state.timeframe
            and not start_clicked
            and not stop_clicked
        )
        if timeframe_changed:
            _reload_timeframe(state, timeframe)

        if start_clicked:
            syms = _parse_symbols(symbols_input)
            key = api_key.strip() or os.getenv("ALPACA_API_KEY", "")
            secret = api_secret.strip() or os.getenv("ALPACA_SECRET", "")

            if not syms:
                st.error("Please enter at least one symbol.")
            elif not key or not secret:
                st.error("API key and secret are required.")
            elif _replaying():
                if _start_replay_session(syms, key, secret, history_feed):
                    # Every panel reads the new replay from the top.
                    st.rerun()
            else:
                stream_kwargs = dict(
                    key=key, secret=secret, feed=feed, timeframe=timeframe,
                    data_source=data_source, finnhub_token=finnhub_token,
                    history_feed=history_feed,
                )
                waiting = _connection_waits(state).get("stream")
                _cancel_connection_wait(state, "stream")
                # It is started now instead. An agent planned with it keeps its time.
                session_start.cancel(state, "stream")
                if not _start_live_session(state, syms, **stream_kwargs) and (
                    connectivity.is_connection_error(state.stream_start_error)
                ):
                    _wait_for_connection(
                        state, "stream",
                        f"could not load the history "
                        f"({connectivity.describe(state.stream_start_error)})",
                        syms, stream_kwargs, previous=waiting,
                    )

        if at_open_clicked:
            syms = _parse_symbols(symbols_input)
            keys = _start_keys(api_key, api_secret, finnhub_token)
            if _replaying():
                st.info(
                    "Dummy data is on (Connection): a replay has no session's start to "
                    "wait for — ▶ Start loads it."
                )
            elif not syms:
                st.error("Please enter at least one symbol.")
            elif not keys["key"] or not keys["secret"]:
                st.error("API key and secret are required.")
            else:
                _plan_stream_start(state, syms, keys, dict(
                    feed=feed, timeframe=timeframe, data_source=data_source,
                    history_feed=history_feed,
                ))

        if stop_clicked:
            _cancel_connection_wait(state, "stream")
            if _replaying():
                replay.stop_current("stopped")
            else:
                if "agent" in session_start.cancel(state):
                    st.info(
                        "The agent's start planned for the session's start was cancelled "
                        "with the stream's."
                    )
                stop_streams(state)
                session_store.save(state)

    if tab_live.open is False:
        for key in (_LIVE_SYMBOLS_KEY, _CHART_FRAGMENT_KEY):
            st.session_state.pop(key, None)
    if tab_walls.open is False:
        st.session_state.pop(_WALLS_FRAGMENT_KEY, None)
        _poll_hidden_walls()
    if tab_portfolio.open is False:
        _sample_hidden_portfolio()
    _trade_sound_fragment()
    _draw_panel(tab_live, "Live", draw_live)
    _draw_panel(tab_news, "News", lambda: _news_panel(symbols))
    _draw_panel(tab_premarket, "Pre-Market", lambda: _premarket_panel(symbols))
    _draw_panel(tab_analysis, "Technical Analysis", lambda: _technical_analysis_panel(symbols))
    _draw_panel(tab_walls, "Put/Call Walls", lambda: _options_walls_panel(symbols))

    # Sidebar actions and Candidates consume the agent form on every full run.
    with tab_agent, _panel_guard("The Agent tab"):
        _agent_panel(
            symbols,
            alpaca_key=api_key,
            alpaca_secret=api_secret,
            feed=feed,
            data_source=data_source,
            finnhub_token=finnhub_token,
            history_feed=history_feed,
            clicks=agent_clicks,
            feedback=agent_feedback,
            visible=tab_agent.open is not False,
        )

    _draw_panel(tab_portfolio, "Portfolio", lambda: _portfolio_panel(symbols))
    _draw_panel(tab_candidates, "Candidates", _orchestra_candidates_panel)
    _draw_panel(tab_models, "ML Models", model_catalogue_panel)
    _draw_panel(tab_notifications, "Notifications", lambda: notifications_panel(state))

    with status_slot:
        _sidebar_status()

    last_setup.remember()
