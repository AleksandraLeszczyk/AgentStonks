import contextlib
import contextvars
import json
import threading
from collections import deque
from datetime import datetime
from typing import TYPE_CHECKING, Iterable, Iterator

if TYPE_CHECKING:
    from .decisions import DecisionTracker
    from .finnhub_stream import FinnhubSubscription
    from .ws_reconnect import ReconnectingSocket

from . import clock
from .performance import is_unvalued
from .config import (
    DEFAULT_DATA_SOURCE,
    DEFAULT_HISTORY_FEED,
    MAX_BARS,
    PAPER_STARTING_CASH,
    TACTICS_MOMENTUM_WINDOW_MIN,
    VOLUME_ADV_MIN_DAYS,
    VOLUME_ADV_WINDOW,
)
from .market_hours import MARKET_OPEN, MARKET_TZ
from .volume_baseline import DEFAULT_VOLUME_BASELINE

# Continuously-updated state fields the agent can attach a condition alert to.
# Every entry is refreshed on the live price/quote stream (and the REST
# fallback), so an alert on any of them can fire between scheduled cycles. The
# value is a human description used in tool schemas and the UI. `spread`,
# `volume_ratio`, and `momentum_pct` are derived (see `alert_field_value`)
# rather than stored directly, but update just as continuously as their inputs
# (`momentum_pct` moves as each intraday bar lands). All fields except
# `portfolio_value` are per-symbol; an alert always carries the symbol whose
# stream it watches.
ALERTABLE_FIELDS: dict[str, str] = {
    "last_price": "Latest traded price",
    "bid_price": "Best (highest) bid price",
    "ask_price": "Best (lowest) ask price",
    "bid_size": "Shares offered at the best bid",
    "ask_size": "Shares offered at the best ask",
    "spread": "Ask price minus bid price (absolute, same units as price)",
    "previous_minute_high": "High of the last completed 1-minute bar",
    "previous_minute_low": "Low of the last completed 1-minute bar",
    "previous_minute_close": (
        "Close of the last completed 1-minute bar -- condition on this instead of "
        "last_price to require a full bar to CLOSE through a level, filtering the "
        "one-tick wick fakeouts that trigger a raw last_price cross"
    ),
    "previous_minute_volume_ratio": (
        "Volume of the last completed 1-minute bar divided by the average volume of "
        "the (up to 20) completed session bars before it -- 1.0 = an ordinary bar, "
        "1.5+ = the bar drew clearly more participation than the tape around it. "
        "Self-normalizing, so it still works on a quiet session where rvol_pace never "
        "gets near 1.5. Pair it with a previous_minute_close cross on an entry: the "
        "bar that CLOSES through the level must also be a volume bar"
    ),
    "day_volume": "Cumulative shares traded so far today",
    "volume_ratio": (
        "Today's cumulative volume divided by the average FULL day's volume -- climbs "
        "from ~0 toward ~1 over a normal session, so it is NOT an intraday-pace measure "
        "and makes a poor breakout-confirmation condition (use rvol_pace for that)"
    ),
    "rvol_pace": (
        "Time-of-day-adjusted relative volume: today's cumulative volume divided by "
        "what an average day has accumulated by this same minute of the session "
        "(1.0 = normal pace, 1.5+ = clearly elevated participation, 2-3+ = a real "
        "volume surge). The honest intraday participation gauge -- usable as a "
        "breakout-confirmation condition, unlike volume_ratio. Computed from the "
        "trading feed's own volume counter (analyze_volume reports this exact "
        "value as rvol_pace_armable -- arm thresholds against it)"
    ),
    "momentum_pct": (
        f"Percent price change over the last ~{TACTICS_MOMENTUM_WINDOW_MIN} minutes of "
        "intraday bars (positive = rising momentum, negative = falling) -- e.g. 'below 0' "
        "wakes you the moment a winning move stalls, well before price falls to a static stop"
    ),
    "portfolio_value": (
        "Portfolio value -- the broker account's own equity when trading a real "
        "Alpaca account, else the simulated cash + all positions marked to last price"
    ),
}

# Subset of alertable fields that live on the price axis, so a triggered/pending
# alert on them can be drawn as a horizontal line on the price chart.
PRICE_AXIS_ALERT_FIELDS: frozenset[str] = frozenset(
    {
        "last_price",
        "bid_price",
        "ask_price",
        "previous_minute_high",
        "previous_minute_low",
        "previous_minute_close",
    }
)


class SymbolState:
    """Per-ticker slice of the app state: everything the stream fills for one
    symbol (bars, trades, news, quotes) plus the per-symbol agent artifacts
    (pending condition alerts, armed tactics and their executor, options data).

    Shared, app-wide values -- API credentials, the paper ledger, the agent's
    wake plumbing -- live on the parent `AppState`; the delegation properties
    below expose them so per-symbol code (stream handlers, the tactics
    executor, agent tools) can keep reading/writing them through this object.
    """

    def __init__(self, symbol: str, app: "AppState") -> None:
        self.symbol = symbol
        self.app = app
        self.lock = threading.Lock()
        self.bars: deque[dict] = deque(maxlen=MAX_BARS)
        # Keys (`bar_history.bar_key`) of bars in `bars` that a settled
        # consolidated bar should replace: IEX backfill, and the partial live
        # minutes either side of a stop/start. Guarded by `lock`.
        self.provisional_bar_keys: set[str] = set()
        self.daily_bars: list[dict] = []
        self.trades: list[dict] = []
        self.news: list[dict] = []
        self.news_impacts: dict[str, str] = {}
        # The news-impact model's verdict per article id (see
        # agent_stonks.newsimpact_model): status, probabilities and the badge
        # tooltip. LLM-scored ids have no entry. `news_impact_scoring` guards
        # the background refresh, `news_impact_retry_at` (monotonic) backs it
        # off after a failure, whose message is `news_impact_error`.
        self.news_impact_details: dict[str, dict] = {}
        self.news_impact_scoring: bool = False
        self.news_impact_retry_at: float = 0.0
        self.news_impact_error: str | None = None
        self.status: str = "Idle"
        self.news_status: str = "Idle"
        self.last_price: float | None = None
        self.prev_close: float | None = None
        self.bid_price: float | None = None
        self.bid_size: float | None = None
        self.ask_price: float | None = None
        self.ask_size: float | None = None
        # RFC-3339 timestamp of the last quote applied to bid/ask, so consumers
        # can tell a live quote from an hours-old off-session snapshot.
        self.quote_ts: str | None = None
        self.previous_minute_high: float | None = None
        self.previous_minute_low: float | None = None
        self.previous_minute_close: float | None = None
        # The same completed bar's volume vs the session bars before it (see
        # `completed_bar_volume_ratio`); set wherever the three above are.
        self.previous_minute_volume_ratio: float | None = None
        self.day_volume: float | None = None
        # Today's completed opening range, cached once measured (see
        # technical_analysis.compute_opening_range) so the ORB read survives
        # bar-buffer eviction and mid-session restarts. Keyed by its "date".
        self.opening_range: dict | None = None
        # Mean |1-minute close change| in $ over the last trading week, measured
        # once per ET day on a streaming start (see agent_stonks.minute_momentum).
        # None until that background read lands.
        self.abs_mean_minute_momentum: float | None = None
        # The same week's |1-minute close change| per clock minute, mean + 1
        # sigma over the moves within +/-5 minutes (minutes past ET midnight ->
        # $; `minute_momentum.band`), drawn on the momentum panel.
        self.minute_momentum_profile: dict[int, float] | None = None
        # The same band for the momentum change |m1 - m1[1]|, drawn on the
        # momentum-change panel.
        self.minute_momentum_change_profile: dict[int, float] | None = None
        # Ring buffer of (monotonic_timestamp, price) for every trade tick in the
        # last ~minute. Used by last_price alerts to check any price in the window,
        # not only the single most-recent tick.
        self.recent_prices: deque = deque(maxlen=500)
        # Pending condition alerts for THIS symbol: each {symbol, field,
        # condition, value} watching a continuously-updated field (see
        # ALERTABLE_FIELDS). All symbols' alerts clear together once any fires.
        self.alerts: list[dict] = []
        # Armed conditional trade plan for this symbol (see agent_stonks.tactics)
        # and the background executor matching it against live data.
        self.tactics = None  # "Tactics | None"
        self.tactics_executor = None  # "TacticsExecutor | None"
        self.options_chain: "dict | None" = None
        self.options_wall_history: list[dict] = []
        self.options_status: str = ""
        # Today's ML-predicted price profile, cached per (day, open) by
        # profile_model.predicted_open_profile: {"key": ..., "profile": ...}.
        self.predicted_profile_cache: "dict | None" = None
        # model_overlays.compute: {"key": ..., "result": ...}. The chart
        # fragment re-runs every few seconds and scoring a session through a
        # forecasting bundle is not free, so the answer is held until a new
        # bar (or a different overlay selection) makes it stale.
        self.model_overlay_cache: "dict | None" = None

    # --- delegation to the shared AppState -------------------------------
    @property
    def api_key(self) -> str:
        return self.app.api_key

    @property
    def api_secret(self) -> str:
        return self.app.api_secret

    @property
    def feed(self) -> str:
        return self.app.feed

    @property
    def data_source(self) -> str:
        return self.app.data_source

    @property
    def timeframe(self) -> str:
        return self.app.timeframe

    @property
    def decision_tracker(self) -> "DecisionTracker | None":
        return self.app.decision_tracker

    @property
    def agent_log(self) -> list[dict]:
        return self.app.agent_log

    @property
    def agent_wake_event(self) -> threading.Event:
        return self.app.agent_wake_event

    @property
    def agent_wake_reason(self) -> "str | None":
        return self.app.agent_wake_reason

    @agent_wake_reason.setter
    def agent_wake_reason(self, value: "str | None") -> None:
        self.app.agent_wake_reason = value

    @property
    def portfolio_value(self) -> "float | None":
        return self.app.portfolio_value


_DEFAULTS: dict[str, object] = {
    "symbols": [],
    "symbol_states": {},
    "feed": "iex",
    "data_source": DEFAULT_DATA_SOURCE,
    "finnhub_token": "",
    "history_feed": DEFAULT_HISTORY_FEED,
    "history_feed_resolved": "",
    "bar_tape_override": "",
    "replay": None,
    "orchestra_configs": {},
    "orchestra_form": None,
    "orchestra_levels": {},
    "orchestra": None,
    "pear_trader": None,
    "api_key": "",
    "api_secret": "",
    "status": "Idle",
    "news_status": "Idle",
    "bars_connected": False,
    "news_connected": False,
    "ws": None,
    "ws_news": None,
    "bars_fallback_stop_event": None,
    "news_fallback_stop_event": None,
    "timeframe": "1Min",
    "ma_periods": [],
    "show_fib": False,
    "show_7d_avg": False,
    "show_28d_avg": False,
    "show_1y_avg": False,
    "mixture_distribution": [],
    "mixture_max_components": 0,
    "mixture_fit_target": "live",
    "show_predicted_profile": False,
    "option_walls": [],
    "prior_profile": [],
    "vwap_style": "hide",
    "show_candle_body": True,
    "show_percentile_body": False,
    "show_whiskers": True,
    "show_momentum": True,
    "show_momentum_change": True,
    "show_aggressiveness": False,
    "show_net_gamma": True,
    "show_pre_market": False,
    "chart_window_min": 0,
    "chart_window_buy": "",
    "volume_baseline_window": DEFAULT_VOLUME_BASELINE,
    "fill_gaps": True,
    "agent_log": [],
    "agent_running": False,
    "agent_activity": None,
    "agent_stop_event": None,
    "decision_tracker": None,
    "starting_budget": PAPER_STARTING_CASH,
    "agent_start_time": None,
    "agent_equity_history": [],
    "session_date": "",
    "session_restored": None,
    "run_spec": None,
    "recovery": None,
    "portfolio_value": None,
    "agent_wake_event": None,  # handled specially
    "agent_wake_reason": None,
    "agent_wake_at": None,
    "llm_provider": "openai",
    "llm_model": "",
    "llm_personality": "automatic",
    "strategist_active_strategy": None,
    "strategist_regime": None,
    "strategist_reason": None,
    "strategist_assignments": {},
    "strategist_waiting": None,
    "news_llm_provider": "openai",
    "news_impact_method": "auto",
    "scorecard": None,
    "premarket_briefings": {},
    "premarket_errors": {},
    "premarket_pending": [],
    "premarket_status": "Idle",
    "premarket_phase": "",
    "premarket_generated_at": None,
    "trading_mode": "local",
    "trading_mode_requested": "",
    "trading_status": "",
    "trade_sound_volume": 0.0,
}


class AppState:
    """Shared application state: the set of streamed symbols with one
    `SymbolState` each, plus everything that spans symbols -- credentials,
    the single WebSocket streams, chart settings, and the trading agent's
    ledger/wake plumbing (one agent trades the whole basket)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.symbols: list[str] = []
        self.symbol_states: dict[str, SymbolState] = {}
        self.feed: str = "iex"
        # Which live socket fills the bar series: "finnhub" (consolidated trade
        # tape, candles built locally) or "alpaca" (ready-made bars/quotes off
        # `feed`). Alpaca credentials are needed either way -- the REST
        # fallback, the bar backfill and the Finnhub quote poll all use them.
        self.data_source: str = DEFAULT_DATA_SOURCE
        self.finnhub_token: str = ""
        # Where REST bars come from: `history_feed` is the configured choice
        # ("auto" by default), `history_feed_resolved` the concrete feed the
        # session settled on. Resolved once and reused, so the initial load, the
        # backfill and the fallback poll can't fill one buffer from feeds whose
        # volumes differ by 26x (see agent_stonks.bar_history).
        self.history_feed: str = DEFAULT_HISTORY_FEED
        self.history_feed_resolved: str = ""
        # Names the tape the bar buffer is on when it is not the live wiring's
        # to derive -- SimLab replays a stored dataset and knows its feed, while
        # `data_source`/`feed` describe sockets nothing is connected to. Empty
        # live; see `bar_tape`.
        self.bar_tape_override: str = ""
        # The `replay.ReplaySession` this state belongs to when it is the live
        # app's replay of a past session (the sidebar's Dummy data), "idle" on
        # the empty page before its first Start, None for a live state. A
        # replay state never writes the live day's files (see `replay`).
        self.replay: object = None
        # The Apple Trader configuration the sidebar currently holds, so the
        # chart can draw the levels *this* setup would rest rather than a
        # plausible set (`model_overlays.TRADER_LEVELS_KEY`). None whenever
        # another personality is selected and the form is not rendered; the
        # overlay then falls back to the instrument's shipped configuration.
        # Written only by the form. The running agent holds its own copy,
        # taken at launch, and reads just the buy and sell distances back from
        # here each cycle (`DayRangeTrader._adopt_form_levels`); everything
        # else takes ▶ Start.
        self.apple_trader_config = None
        # What the running (or last) Apple Trader actually rested today, one
        # row per cycle: `{"ticker", "date", "config", "rows"}`, written by
        # `DayRangeTrader._record_levels`. The chart draws this in place of a
        # re-derived walk, so its levels are the ones the log quotes.
        self.apple_trader_levels = None
        # The same two, once per racer, when Apple Trader races several
        # (ticker, model) pairs (see agent_stonks.orchestra): the form's
        # configuration for each and what each actually rested, keyed by the
        # racer's key ("INTC:dayrange"). A race runs two traders on one symbol
        # when it races both of its models, so a symbol is not a key.
        self.orchestra_configs: dict = {}
        # The whole Orchestra setup the form holds -- pairs, rules and the 09:34
        # candidate selection -- for the Candidates tab's provisional pick.
        self.orchestra_form = None
        self.orchestra_levels: dict = {}
        # The running (or last) race as a whole: its racers in order, which one
        # holds the position, and one board row per racer -- written by the
        # coordinator every cycle, read by the Portfolio tab and the session file.
        self.orchestra: "dict | None" = None
        # Pear Trader (agent_stonks.pear_trader), written every cycle: the open
        # position and the divergence it was bought on -- what a restart
        # continues -- and today's 15-minute reads. Kept in the session file.
        self.pear_trader: "dict | None" = None
        # A circuit breaker the Portfolio tab asked to lift, per pair
        # ("MU:highlow" -> {"day", "at"}), until the pair's trader takes the
        # ask on its next bar (`apple_trader.ask_breaker_lift`).
        self.breaker_lifts: dict = {}
        # A pair the Portfolio tab asked to sell what it holds ("MU:highlow" ->
        # {"day", "at"}), until its trader takes the ask
        # (`apple_trader.ask_hand_sell`).
        self.hand_sells: dict = {}
        # A pair the Portfolio tab stopped buying for the day ("MU:highlow" ->
        # {"day", "at", "seen"}) until "Trade again" (`apple_trader.stop_by_hand`).
        # Kept in the session file.
        self.hand_stops: dict = {}
        # Set by those asks: the rule loop runs its next cycle now rather than
        # at the next bar (`rule_agent.run_loop`).
        self.trader_wake_event: threading.Event = threading.Event()
        self.api_key: str = ""
        self.api_secret: str = ""
        self.status: str = "Idle"
        self.news_status: str = "Idle"
        self.bars_connected: bool = False
        self.news_connected: bool = False
        # The live bars socket (Alpaca), or this session's subscription to the
        # shared Finnhub socket. Either way, `close()` releases it.
        self.ws: "ReconnectingSocket | FinnhubSubscription | None" = None
        self.ws_news: "ReconnectingSocket | None" = None
        self.bars_fallback_stop_event: "threading.Event | None" = None
        self.news_fallback_stop_event: "threading.Event | None" = None
        self.timeframe: str = "1Min"
        self.ma_periods: list[int] = []
        self.show_fib: bool = False
        self.show_7d_avg: bool = False
        self.show_28d_avg: bool = False
        self.show_1y_avg: bool = False
        # Mixtures fitted to the price profile: any of "gaussian", "cauchy".
        self.mixture_distribution: list[str] = []
        self.mixture_max_components: int = 0
        self.mixture_fit_target: str = "live"
        self.show_predicted_profile: bool = False
        # Options levels drawn on the candle chart: any of "call_wall",
        # "put_wall", "gamma_flip".
        self.option_walls: list[str] = []
        # The previous session's volume-profile levels drawn on the candle
        # chart: any of "poc", "peaks" (prior_profile.py).
        self.prior_profile: list[str] = []
        # Which model predictions the price chart draws (model_overlays keys).
        self.model_overlay_keys: list[str] = []
        # Which candle patterns the price chart draws (candle_patterns keys),
        # and the fair-value-gap filters: minimum size in average bar ranges,
        # and whether gaps price has already traded through are dropped.
        self.candle_pattern_keys: list[str] = []
        self.fvg_min_size: float = 0.5
        self.fvg_hide_filled: bool = False
        # The volume-node stall's approach (in typical minute moves) and its
        # minimum stall volume (x the bars before the move, 0 = off).
        self.stall_approach: float = 1.0
        self.stall_min_volume: float = 0.0
        # Stall zones: the fewest bars, and the widest close band in typical
        # minute moves.
        self.zone_min_bars: int = 20
        self.zone_width: float = 3.0
        self.vwap_style: str = "hide"
        self.show_candle_body: bool = True
        self.show_percentile_body: bool = False
        self.show_whiskers: bool = True
        # Draw the session momentum score in a panel under the price/volume.
        self.show_momentum: bool = True
        # ...and its change (momentum Δ) in one more under that.
        self.show_momentum_change: bool = True
        # Each bar's transaction aggressiveness in a panel under those
        # (`agent_stonks.aggressiveness`).
        self.show_aggressiveness: bool = False
        # Draw the options chain's net dealer gamma in a panel under momentum Δ.
        self.show_net_gamma: bool = True
        # Start the live chart at the day's first bar rather than
        # CHART_LEAD_MIN before the open (`ui._chart_start`).
        self.show_pre_market: bool = False
        # Show only this many minutes back from the newest bar on the live
        # chart, 0 for the whole session (`charts.build_chart`'s window_minutes).
        self.chart_window_min: int = 0
        # Or start it at the day's "first" or "last" filled buy, "" for neither
        # (`charts.build_chart`'s view_from).
        self.chart_window_buy: str = ""
        # Which prior window the volume panel's "usual volume" references are
        # built from -- a key of volume_baseline.VOLUME_BASELINE_WINDOWS.
        self.volume_baseline_window: str = DEFAULT_VOLUME_BASELINE
        # Draw synthetic flat bars at feed minutes without any trade, so the
        # candle/volume series has no visual holes.
        self.fill_gaps: bool = True
        self.agent_log: list[dict] = []
        self.agent_running: bool = False
        # What the running agent is doing, as `(dot, phrase)` for the status
        # line -- set by the rule agents' loop after every cycle
        # (`rule_agent.BaseTrader.activity`); None while idle, and for the LLM
        # agents, which do not report one.
        self.agent_activity: "tuple[str, str] | None" = None
        self.agent_stop_event: "threading.Event | None" = None
        self.decision_tracker: "DecisionTracker | None" = None
        self.starting_budget: float = PAPER_STARTING_CASH
        self.agent_start_time: "datetime | None" = None
        self.agent_equity_history: list[dict] = []
        # The ET trading day the ledger above belongs to, and -- when it came
        # back from disk after a restart -- a summary of what was restored
        # (see agent_stonks.session_store). ▶ Start continues a ledger that is
        # today's and on the same venue instead of opening a new one.
        self.session_date: str = ""
        self.session_restored: "dict | None" = None
        # How the running agent was started -- personality, model, symbols,
        # connection, venue, Apple Trader's config -- so a restart of the app
        # can start it again the same way (`session_store.take_resume`). Set by
        # ▶ Start Agent; saved only while `agent_running`.
        self.run_spec: "dict | None" = None
        # What brought this state back, for the banner above the tabs: a
        # browser session that took over a running one after a dropped
        # connection, or a run resumed after a restart. None otherwise.
        self.recovery: "dict | None" = None
        # Starts that found no connection and go ahead once it is back
        # (`ui._wait_for_connection`), by slot: "stream" (▶ Start) and "agent"
        # (▶ Start Agent or 🔄 Refresh Agent); kept in memory only. And why
        # the last stream start failed, for its callers to tell a dropped
        # connection from a refusal.
        self.connection_waits: "dict[str, dict]" = {}
        # The stream and the agent to start at the next session's start, what
        # the sidebar says when that came to nothing, and how many times
        # something of it happened off the page (see agent_stonks.session_start).
        self.session_start: "dict | None" = None
        self.session_start_note: str = ""
        self.session_start_events: int = 0
        self.stream_change = threading.RLock()
        self.stream_generation = 0
        self.stream_start_error: "BaseException | None" = None
        self.portfolio_value: float | None = None
        self.agent_wake_event: threading.Event = threading.Event()
        self.agent_wake_reason: str | None = None
        # When the agent asked to be woken even if nothing it armed fires (its
        # `wake_in_minutes` check-in, or the retry after a failed cycle), on
        # the app clock. None means it sleeps until an alert, a tactic or news.
        self.agent_wake_at: "datetime | None" = None
        self.llm_provider: str = "openai"
        self.llm_model: str = ""
        # The Strategist's key, which predates its name (strategist.STRATEGIST_KEY).
        self.llm_personality: str = "automatic"
        # Strategist: which strategy it has currently activated (None when idle
        # or assessing the regime), plus the regime read and reasoning behind
        # that choice. Surfaced in the UI/report.
        self.strategist_active_strategy: str | None = None
        self.strategist_regime: str | None = None
        self.strategist_reason: str | None = None
        # Per-ticker strategy assignments under the Strategist:
        # {symbol: {strategy, regime, market_regime, reasoning}}. Different
        # tickers can be in genuinely different states, so the Strategist
        # assigns each one separately; the three fields above hold the dominant
        # assignment as a summary for consumers that need a single value.
        self.strategist_assignments: dict[str, dict] = {}
        # What the Strategist is holding for before it can assess -- "the
        # opening bell" or "the pre-market briefing" -- else None.
        self.strategist_waiting: str | None = None
        self.news_llm_provider: str = "openai"
        # How news impact is estimated (newsimpact_model.IMPACT_METHODS):
        # "auto" scores a symbol with its own news-impact model when one is
        # fitted and with the LLM otherwise; "llm" uses the LLM for all.
        self.news_impact_method: str = "auto"
        # Per-session scoring collector (see agent_stonks.scoring); attached by
        # launch_agent/launch_strategist, flushed to the journal at session end.
        self.scorecard = None  # "scoring.Scorecard | None"
        # The pre-market briefing (see agent_stonks.premarket), generated on a
        # background thread when the data stream starts. It is a snapshot of one
        # moment, so `premarket_phase` and `premarket_generated_at` record which
        # moment -- a briefing written before the bell and one written at 11:00
        # are about different things. Symbols land one at a time, so the panel
        # can render the finished ones while `premarket_pending` still has names
        # in it.
        self.premarket_briefings: dict = {}
        self.premarket_errors: dict[str, str] = {}
        self.premarket_pending: list[str] = []
        self.premarket_status: str = "Idle"
        self.premarket_phase: str = ""
        self.premarket_generated_at: "datetime | None" = None
        # Where this run's orders actually go (see agent_stonks.trading_mode).
        # The *effective* mode, not what was requested: every refusal there
        # degrades to "local", and the UI reads this to say which account is
        # being traded rather than which one was asked for.
        self.trading_mode: str = "local"
        # What the user actually picked at the last Start, which is not always
        # what they got: every refusal in `trading_mode.resolve_broker` degrades
        # toward simulation. Keeping the request next to the outcome is what
        # lets the UI keep saying "you asked for live and this is not live"
        # instead of flashing it once and then quietly contradicting the
        # dropdown for the rest of the session. Empty until the first Start.
        self.trading_mode_requested: str = ""
        self.trading_status: str = ""
        # Audible cue on a fill (see agent_stonks.trade_sound); 0 is off, and
        # the default: a dashboard that makes noise without being asked is a
        # worse default than one that stays quiet, and the agent can run
        # unattended for hours.
        self.trade_sound_volume: float = 0.0

    def __getattr__(self, name: str) -> object:
        # Provide defaults for attributes missing on old cached session-state instances.
        if name not in _DEFAULTS:
            raise AttributeError(f"'AppState' object has no attribute '{name}'")
        if name == "lock":
            value: object = threading.Lock()
        elif name == "agent_wake_event":
            value = threading.Event()
        else:
            raw = _DEFAULTS[name]
            # Return a fresh copy for mutables so instances don't share state.
            value = type(raw)() if isinstance(raw, (list, dict, deque)) else raw
        object.__setattr__(self, name, value)
        return value

    # --- symbol management ------------------------------------------------
    @property
    def symbol(self) -> str:
        """Primary (first) symbol, for display fallbacks. '' when none set."""
        return self.symbols[0] if self.symbols else ""

    def set_symbols(self, symbols: Iterable[str]) -> None:
        """Replace the streamed symbol set, keeping existing SymbolStates for
        symbols that stay and creating fresh ones for new symbols."""
        ordered: list[str] = []
        for raw in symbols:
            sym = str(raw).strip().upper()
            if sym and sym not in ordered:
                ordered.append(sym)
        self.symbols = ordered
        self.symbol_states = {
            sym: self.symbol_states.get(sym) or SymbolState(sym, self) for sym in ordered
        }

    def sym(self, symbol: str) -> "SymbolState | None":
        return self.symbol_states.get(str(symbol).strip().upper())

    def iter_symbol_states(self) -> Iterator[SymbolState]:
        return iter(list(self.symbol_states.values()))

    # --- cross-symbol agent helpers ----------------------------------------
    def any_tactics(self) -> bool:
        return any(ss.tactics is not None for ss in self.iter_symbol_states())

    def iter_alerts(self) -> "list[tuple[SymbolState, dict]]":
        return [(ss, a) for ss in self.iter_symbol_states() for a in list(ss.alerts)]

    def clear_alerts(self, symbols: "Iterable[str] | None" = None) -> None:
        """Drop the alert conditions of `symbols` (default: every ticker)."""
        if symbols is None:
            states = list(self.iter_symbol_states())
        else:
            states = [ss for ss in map(self.sym, symbols) if ss is not None]
        for ss in states:
            ss.alerts = []

    def schedule_wake(self, at: datetime) -> None:
        """Wake the agent at `at` unless something wakes it sooner. Several
        requests in one round (the Strategist's strategy groups)
        keep the earliest."""
        if self.agent_wake_at is None or at < self.agent_wake_at:
            self.agent_wake_at = at

    def mark_price(self, symbol: str) -> "float | None":
        """Best available marking price for a symbol: live trade price, else the
        latest bar close, else the previous close."""
        ss = self.sym(symbol)
        if ss is None:
            return None
        with ss.lock:
            if ss.last_price is not None:
                return float(ss.last_price)
            if ss.bars:
                close = ss.bars[-1].get("c")
                if close is not None:
                    return float(close)
            return float(ss.prev_close) if ss.prev_close is not None else None

    def mark_to_market(self) -> "float | None":
        """Recompute and store the portfolio value. None while no tracker runs,
        or while nothing can value it yet.

        When the value cannot be had now -- a real account that has not
        answered (no connection, or not yet since a restart), a held symbol
        with no price -- it is the last value known (`_last_known_value`).

        On a real venue (Alpaca paper or live) this is the account's *own*
        value, read from the account the orders are going to. The local sum
        below is only used when there is no venue to ask, because against a
        real account it is not the same number: it prices positions with this
        app's streamed marks rather than the broker's, silently drops any
        holding whose symbol is not streamed (there is no price for it), and
        knows nothing about cash that moved outside the app. Showing that as
        "portfolio value" next to a broker statement saying something else is
        the bug this branch exists to prevent.
        """
        tracker = self.decision_tracker
        if tracker is None:
            return None
        snap = tracker.snapshot()
        venue_value = snap.get("venue_value")
        if venue_value is not None:
            self.portfolio_value = float(venue_value)
            return self.portfolio_value
        # A value that cannot be had now is the last one known, not a smaller
        # number. 2026-12-15: restarted during an outage, the Alpaca account
        # had not answered and MU had no price yet, so the value was the cash
        # alone -- $213.67 of $4,014 -- until the connection came back.
        previous = self._last_known_value()
        broker = getattr(tracker, "broker", None)
        if self.trading_mode != "local" or (broker is not None and not broker.is_simulated):
            # The account has not answered (yet): the local sum is a
            # different quantity (`DecisionTracker.venue_value`), not a newer one.
            self.portfolio_value = previous
            return previous
        value = float(snap["cash"])
        for symbol, position in snap["positions"].items():
            if not position:
                continue
            price = self.mark_price(symbol)
            if price is None:
                # Held but unpriced: leaving it out would value it at nothing.
                if previous is not None:
                    self.portfolio_value = previous
                return previous
            value += position * price
        self.portfolio_value = value
        return value

    def _last_known_value(self) -> "float | None":
        """The portfolio's last value: this process's, else the last point of
        the equity curve -- which a restart restores from the day's file."""
        if self.portfolio_value is not None:
            return float(self.portfolio_value)
        for point in reversed(self.agent_equity_history):
            value = point.get("value")
            if value is not None and not is_unvalued(point):
                return float(value)
        return None


def bar_tape(app: "AppState") -> str:
    """Which tape the bar buffer's volumes are on -- not which socket fills it.

    A different question from `feed` or `data_source`, and the app gets it wrong
    if it asks those instead: the Finnhub source streams the *consolidated*
    trade tape whatever `feed` happens to be set to, and `feed` defaults to
    "iex", so reading `feed` reports a single-venue tape for a buffer that is
    consolidated end to end. It matters to anything whose numbers were fitted on
    a volume scale -- the day-range forecast's `or_volume_share` above all --
    because IEX carries under 4% of consolidated volume.

    Returns "finnhub", "sip", "iex" or whatever the replay was recorded on; pair
    it with `bar_history.is_consolidated` rather than comparing to "iex" by hand.
    """
    override = str(getattr(app, "bar_tape_override", "") or "")
    if override:
        return override
    if getattr(app, "data_source", "") == "finnhub":
        return "finnhub"
    return str(getattr(app, "feed", "") or "")


# Fields merged into every agent-log entry written inside `agent_log_tag`. A
# race runs several Apple Traders in one loop, two of them possibly on the same
# symbol, and their lines say only the symbol; the tag says which racer wrote
# each one without threading a name through every log call they make.
_LOG_TAG: "contextvars.ContextVar[dict | None]" = contextvars.ContextVar(
    "agent_log_tag", default=None
)


@contextlib.contextmanager
def agent_log_tag(**fields):
    """Tag every entry `append_agent_log` writes in this block (this thread or
    task only) with `fields`. An entry's own field of the same name wins."""
    token = _LOG_TAG.set({**(_LOG_TAG.get() or {}), **fields})
    try:
        yield
    finally:
        _LOG_TAG.reset(token)


def agent_log_tagged(target, **fields):
    """`target` wrapped to run inside `agent_log_tag(**fields)`.

    For a thread's target: a new thread starts with an empty context, so a tag
    the launching thread set would never reach the agent's own log lines.
    """
    def run(*args, **kwargs):
        with agent_log_tag(**fields):
            return target(*args, **kwargs)

    return run


def trader_wake_event(state: "AppState") -> threading.Event:
    """The event that wakes the rule loop for a hand ask from the Portfolio
    tab (`AppState.trader_wake_event`), made on first use: a page's state made
    before a code save is an instance of the old class, which has none."""
    event = getattr(state, "trader_wake_event", None)
    if event is None:
        with state.lock:
            event = getattr(state, "trader_wake_event", None)
            if event is None:
                event = threading.Event()
                state.trader_wake_event = event
    return event


# Entry types whose back-to-back repeats are one line (`append_agent_log`).
# A status is said again every cycle while it is true -- "Market closed --
# Orchestra is not watching bars." once a minute all night -- and a copy a
# minute says nothing the first one did not.
_HELD_ENTRY_TYPES = frozenset({"status"})
# The field a collapsed line keeps its first saying's time in.
HELD_SINCE = "held_since"


def _same_line(a: dict, b: dict) -> bool:
    """Whether two log entries say the same thing from the same writer (its
    tag fields included): every field but when."""
    when = ("ts", HELD_SINCE)
    return {k: v for k, v in a.items() if k not in when} == {
        k: v for k, v in b.items() if k not in when
    }


def append_agent_log(state: "AppState", entry: dict) -> None:
    """Timestamp an agent-log entry and append it under the state's lock.

    Lives here rather than with any one agent because every agent writes to the
    same log -- the LLM personalities, the rule-based traders and the Strategist
    all do -- and the UI panel reads it back. It is a property of
    the state, not of whoever happens to be running.

    A status that repeats the log's newest line is not added again: that line
    takes the new time and remembers when it was first said (`HELD_SINCE`),
    which the log shows as "This status holds since …" (`agent_log_text`).
    """
    tag = _LOG_TAG.get()
    line = {"ts": clock.now().isoformat(), **(tag or {}), **entry}
    with state.lock:
        log = state.agent_log
        held = _held_line(log[-1] if log else None, line)
        if held is not None:
            log[-1] = held
        else:
            log.append(line)


def _held_line(last: "dict | None", line: dict) -> "dict | None":
    """`line` as the one line it and `last` make when it repeats `last`'s
    status: its own time, holding since `last`'s first. None when it is a line
    of its own."""
    if line.get("type") not in _HELD_ENTRY_TYPES or last is None or not _same_line(last, line):
        return None
    return {**line, HELD_SINCE: last.get(HELD_SINCE) or last.get("ts")}


def collapse_held_statuses(log: Iterable[dict]) -> list[dict]:
    """`log` with each run of back-to-back repeats of a status as one line, as
    `append_agent_log` writes them -- for lines written before it did: a day
    file from earlier, or an agent thread still running the code it was
    started with when the app's files were saved under it."""
    lines: list[dict] = []
    for entry in log:
        held = _held_line(lines[-1] if lines else None, entry)
        if held is not None:
            lines[-1] = held
        else:
            lines.append(entry)
    return lines


def agent_log_text(entry: dict) -> str:
    """A log entry's text as the log shows it: a status that has been said
    again since (`append_agent_log`) ends with when it was first said -- in
    the clock the card's own time is in, with the date when that is another
    day."""
    text = str(entry.get("text", ""))
    since = entry.get(HELD_SINCE)
    if not since:
        return text
    try:
        start = datetime.fromisoformat(str(since))
        end = datetime.fromisoformat(str(entry.get("ts", "")))
        when = start.strftime("%H:%M:%S" if start.date() == end.date() else "%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        when = str(since)
    text = text.rstrip()
    sep = " " if text.endswith((".", "!", "?")) else ". "
    return f"{text}{sep}This status holds since {when}"


def momentum_pct(state: "SymbolState", window_min: int = TACTICS_MOMENTUM_WINDOW_MIN) -> "float | None":
    """Percent change of the latest close vs the close ~`window_min` minutes ago,
    from the intraday bars. None when there isn't enough history yet."""
    with state.lock:
        bars = list(state.bars)
    if len(bars) < 2:
        return None
    latest_ts = clock.bar_dt(bars[-1])
    try:
        latest_close = float(bars[-1]["c"])
    except (KeyError, TypeError, ValueError):
        return None
    if latest_ts is None:
        return None
    baseline = None
    for bar in reversed(bars[:-1]):
        ts = clock.bar_dt(bar)
        if ts is None:
            continue
        baseline = float(bar["c"])
        if (latest_ts - ts).total_seconds() >= window_min * 60:
            break
    if baseline is None or baseline == 0:
        return None
    return (latest_close / baseline - 1.0) * 100.0


# How many completed session bars a bar's volume is measured against for
# `previous_minute_volume_ratio`, and the fewest that still make a baseline.
BAR_VOLUME_RATIO_LOOKBACK = 20
BAR_VOLUME_RATIO_MIN_BARS = 5


def completed_bar_volume_ratio(
    bars: Iterable[dict],
    bar: "dict | None",
    lookback: int = BAR_VOLUME_RATIO_LOOKBACK,
    min_bars: int = BAR_VOLUME_RATIO_MIN_BARS,
) -> "float | None":
    """`bar`'s volume divided by the mean volume of the bars before it in `bars`.

    The breakout-bar participation read behind `previous_minute_volume_ratio`.
    Unlike rvol_pace it needs no daily baseline and no intraday volume curve, so
    a quiet large-cap session -- whose cumulative pace sits below 1.0 all day --
    can still show that the one bar closing through a level was a volume bar.

    Only bars of the same ET date count, and only regular-session ones when
    `bar` is itself in the regular session: thin pre-market prints would make
    every opening bar look like a surge. `bars` is chronological; bars at or
    after `bar` (it may already be in the list, an in-progress one after it)
    are skipped. None until `min_bars` earlier bars exist, or with no volume.

    Volume is only compared within one tape. The live buffer mixes them by
    age (SIP when settled, IEX for the last 15 minutes after a Start, the
    socket's own candles since), and IEX carries ~4% of the consolidated
    volume -- so the first streamed bar after a mid-session Start, read
    against IEX bars, would look like a 25x surge and fire an entry on
    nothing. Bars with the same `src` tag are the baseline; when there are
    too few, the same family (IEX vs consolidated: SIP / Finnhub / yfinance).
    Untagged bars (SimLab's store) compare with untagged bars.
    """
    bar_t = clock.bar_dt(bar) if bar else None
    if bar_t is None:
        return None
    try:
        volume = float(bar.get("v") or 0.0)
    except (TypeError, ValueError):
        return None
    bar_et = bar_t.astimezone(MARKET_TZ)
    regular = bar_et.time() >= MARKET_OPEN
    src = bar.get("src")
    family = _volume_family(src)
    same_src: list[float] = []
    same_family: list[float] = []
    for earlier in reversed(list(bars)):
        t = clock.bar_dt(earlier)
        if t is None or t >= bar_t:
            continue
        et = t.astimezone(MARKET_TZ)
        if et.date() != bar_et.date() or (regular and et.time() < MARKET_OPEN):
            break
        try:
            v = float(earlier.get("v") or 0.0)
        except (TypeError, ValueError):
            continue
        earlier_src = earlier.get("src")
        if earlier_src == src and len(same_src) < lookback:
            same_src.append(v)
        if _volume_family(earlier_src) == family and len(same_family) < lookback:
            same_family.append(v)
        if len(same_src) >= lookback:
            break
    prior = same_src if len(same_src) >= min_bars else same_family
    if len(prior) < min_bars:
        return None
    baseline = sum(prior) / len(prior)
    return volume / baseline if baseline > 0 else None


def _volume_family(src: "str | None") -> "str | None":
    """Which volume scale a bar's tape is on: single-venue IEX, or the
    consolidated tape (SIP, and Finnhub/yfinance, which the app reads as
    consolidated -- see the volume band). None for an untagged bar."""
    if src is None:
        return None
    return "iex" if src == "iex" else "consolidated"


def alert_field_value(state: "SymbolState", field: "str | None") -> "float | None":
    """Current numeric value of a continuously-updated alertable field for one
    symbol, or None if it isn't available yet (no data, or an input is unset)."""
    if field == "portfolio_value":
        value = state.app.portfolio_value
        return float(value) if value is not None else None
    if field == "spread":
        if state.ask_price is None or state.bid_price is None:
            return None
        return state.ask_price - state.bid_price
    if field == "volume_ratio":
        ratio, _ = current_volume_ratio(state.day_volume, state.daily_bars)
        return ratio
    if field == "rvol_pace":
        return rvol_pace(state.day_volume, state.daily_bars)
    if field == "momentum_pct":
        return momentum_pct(state)
    if field not in ALERTABLE_FIELDS:
        return None
    value = getattr(state, field, None)
    return float(value) if value is not None else None


def compare(value: "float | None", condition: "str | None", target: "float | None") -> bool:
    """Whether `value` satisfies `condition` ('above' = >=, 'below' = <=) vs `target`."""
    if value is None or target is None:
        return False
    if condition == "above":
        return value >= target
    if condition == "below":
        return value <= target
    return False


_PRICE_WINDOW_SEC = 60


def alert_triggered(state: "SymbolState", alert: dict) -> bool:
    """Whether a generic condition alert's watched field currently meets its threshold.

    `alert` is shaped {"symbol": <ticker>, "field": <ALERTABLE_FIELDS key>,
    "condition": "above"|"below", "value": <threshold>} and is checked against
    the `SymbolState` it was attached to.

    For last_price, any trade price recorded within the last minute counts — not
    only the single most-recent tick. This prevents a fast wick from being missed
    when the alert check runs slightly after the price reverted.
    """
    field = alert.get("field")
    condition = alert.get("condition")
    threshold = alert.get("value")
    if field == "last_price":
        cutoff = clock.monotonic() - _PRICE_WINDOW_SEC
        return any(
            compare(price, condition, threshold)
            for ts, price in state.recent_prices
            if ts >= cutoff
        )
    value = alert_field_value(state, field)
    return compare(value, condition, threshold)


def normalize_alert(
    raw: object,
    symbols: "list[str] | None" = None,
    default_symbol: "str | None" = None,
) -> "dict | None":
    """Validate one alert spec (e.g. from the LLM) and return a clean
    {symbol, field, condition, value} dict, or None if it isn't a valid,
    watchable alert. When `symbols` is given the alert's symbol must be one of
    them; a missing symbol falls back to `default_symbol` (the sole streamed
    ticker, typically)."""
    if not isinstance(raw, dict):
        return None
    field = raw.get("field")
    condition = raw.get("condition")
    if field not in ALERTABLE_FIELDS or condition not in ("above", "below"):
        return None
    try:
        value = float(raw.get("value"))
    except (TypeError, ValueError):
        return None
    symbol = str(raw.get("symbol") or default_symbol or "").strip().upper()
    if not symbol:
        return None
    if symbols is not None and symbol not in symbols:
        return None
    return {"symbol": symbol, "field": field, "condition": condition, "value": value}


def format_alert(alert: dict) -> str:
    """One-line human-readable description of a condition alert, e.g.
    'AAPL last_price above 150' or 'TSLA day_volume above 5,000,000'."""
    field = alert.get("field", "?")
    condition = alert.get("condition", "?")
    value = alert.get("value")
    if isinstance(value, (int, float)):
        value_str = f"{value:,.0f}" if abs(value) >= 1000 else f"{value:,.4f}".rstrip("0").rstrip(".")
    else:
        value_str = str(value)
    symbol = alert.get("symbol")
    prefix = f"{symbol} " if symbol else ""
    return f"{prefix}{field} {condition} {value_str}"


def format_tool_kv(data: dict, max_items: int = 8, max_value_len: int = 48) -> list[tuple[str, str]]:
    """Flatten a tool call's args/result dict into (key, value) pairs for log
    display. Truncates each value individually rather than the whole blob, so
    long results never get cut off mid-token."""
    if not isinstance(data, dict):
        return [("", _format_tool_value(data, max_value_len))]
    items = list(data.items())
    rows = [(str(k), _format_tool_value(v, max_value_len)) for k, v in items[:max_items]]
    if len(items) > max_items:
        rows.append(("…", f"+{len(items) - max_items} more"))
    return rows


def _format_tool_value(value: object, max_len: int) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        s = "true" if value else "false"
    elif isinstance(value, float):
        s = f"{value:,.4g}"
    elif isinstance(value, (list, dict)):
        s = json.dumps(value, separators=(",", ":"))
    else:
        s = str(value)
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def _daily_bar_date(bar: dict) -> str:
    """Trading-day date (YYYY-MM-DD) of an Alpaca daily bar."""
    return str(bar.get("t", ""))[:10]


def _today_iso(today: "str | None" = None) -> str:
    return today or clock.now().strftime("%Y-%m-%d")


def completed_daily_bars(daily_bars: list[dict], today: "str | None" = None) -> list[dict]:
    """Daily bars strictly before today -- excludes today's still-forming bar."""
    cutoff = _today_iso(today)
    return [b for b in daily_bars if _daily_bar_date(b) and _daily_bar_date(b) < cutoff]


def today_daily_volume(daily_bars: list[dict], today: "str | None" = None) -> float:
    """Volume already printed on today's (partial) daily bar, or 0 if none yet.

    Used to seed today's running volume when the stream starts mid-session, so
    the alert sees the full day's accumulation rather than only bars that arrive
    after connection.
    """
    cutoff = _today_iso(today)
    for bar in reversed(daily_bars):
        if _daily_bar_date(bar) == cutoff:
            return float(bar.get("v") or 0.0)
    return 0.0


def today_daily_bar(daily_bars: list[dict], today: "str | None" = None) -> "dict | None":
    """Today's still-forming daily bar, or None if the latest daily bar isn't today's
    (e.g. pre-open/weekend, or a lagging feed that hasn't published today's bar yet).
    """
    if not daily_bars:
        return None
    bar = daily_bars[-1]
    return bar if _daily_bar_date(bar) == _today_iso(today) else None


def average_daily_volume(
    daily_bars: list[dict],
    window: int = VOLUME_ADV_WINDOW,
    min_days: int = VOLUME_ADV_MIN_DAYS,
    today: "str | None" = None,
) -> "float | None":
    """Baseline daily volume for the high-volume alert.

    Normally the mean of the last `window` completed daily volumes. When fewer
    than `min_days` completed days are available (thin history / early session),
    fall back to yesterday's single-day volume. Returns None when no completed
    day with volume is available at all.
    """
    vols = [
        float(bar.get("v") or 0.0)
        for bar in completed_daily_bars(daily_bars, today)
    ]
    vols = [v for v in vols if v > 0]
    if not vols:
        return None
    if len(vols) < min_days:
        return vols[-1]  # yesterday's volume
    recent = vols[-window:]
    return sum(recent) / len(recent)


def current_volume_ratio(
    day_volume: "float | None",
    daily_bars: list[dict],
    today: "str | None" = None,
) -> "tuple[float | None, float | None]":
    """(ratio, baseline) of today's cumulative volume vs the ADV baseline.

    `ratio` is None when there isn't enough data (no baseline, or no volume
    accumulated yet) to compute it.
    """
    baseline = average_daily_volume(daily_bars, today=today)
    if not baseline or day_volume is None:
        return None, baseline
    return day_volume / baseline, baseline


# Piecewise-linear cumulative intraday volume profile for US equities:
# (minutes since the 09:30 ET open, fraction of the full day's volume an
# average session has accumulated by then). Encodes the well-documented
# U-shape -- heavy open, quiet midday, heavy close -- so a "pace" comparison
# at 10:00 is made against what an average day has done by 10:00, not against
# the whole day's volume.
_INTRADAY_CUM_VOLUME_CURVE: list[tuple[float, float]] = [
    (0, 0.000), (5, 0.040), (15, 0.090), (30, 0.150), (60, 0.240),
    (90, 0.310), (120, 0.370), (150, 0.430), (180, 0.480), (210, 0.530),
    (240, 0.580), (270, 0.640), (300, 0.710), (330, 0.790), (360, 0.880),
    (390, 1.000),
]


def intraday_cumulative_volume_fraction(now: "datetime | None" = None) -> "float | None":
    """Fraction of an average day's volume expected by `now` (ET session clock).

    None before the 09:30 ET open (there is no meaningful intraday pace yet);
    1.0 at/after the close. Linear interpolation between the profile anchors.
    """
    et = (now or clock.now()).astimezone(MARKET_TZ)
    minutes = (et.hour * 60 + et.minute + et.second / 60.0) - (
        MARKET_OPEN.hour * 60 + MARKET_OPEN.minute
    )
    if minutes < 0:
        return None
    curve = _INTRADAY_CUM_VOLUME_CURVE
    if minutes >= curve[-1][0]:
        return 1.0
    for (m0, f0), (m1, f1) in zip(curve, curve[1:]):
        if m0 <= minutes <= m1:
            if m1 == m0:
                return f1
            return f0 + (f1 - f0) * (minutes - m0) / (m1 - m0)
    return None


def rvol_pace(
    day_volume: "float | None",
    daily_bars: list[dict],
    now: "datetime | None" = None,
    today: "str | None" = None,
) -> "float | None":
    """Time-of-day-adjusted relative volume (RVOL).

    Today's cumulative volume divided by what an average day (ADV baseline x
    the cumulative intraday profile) has accumulated by this minute of the
    session. 1.0 is a normal pace; 1.5+ is clearly elevated participation.
    None outside the session, without an ADV baseline, or with no volume yet.
    """
    if not day_volume:
        return None
    baseline = average_daily_volume(daily_bars, today=today)
    if not baseline:
        return None
    fraction = intraday_cumulative_volume_fraction(now)
    if not fraction:
        return None
    # Very early in the session the expected cumulative is tiny and the ratio
    # explodes on a handful of prints; floor the divisor at 1% of ADV.
    expected = baseline * max(fraction, 0.01)
    return day_volume / expected
