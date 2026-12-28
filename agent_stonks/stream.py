"""Alpaca's WebSocket data source, plus the REST safety nets every source shares.

Two jobs live here. The first is the Alpaca socket itself: bars, trades and
quotes arrive ready-made and go straight into `SymbolState`. The second is
source-independent and serves whichever socket is running -- the REST fallback
that keeps prices flowing while no socket is connected, the periodic backfill
that repairs holes in the bar series while one is, and the quote poll that gives
the Finnhub source a book it does not otherwise have.

`launch_stream` is the entry point for both sources; which socket it opens is
`data_source` (see `agent_stonks.finnhub_stream` for the other one). The pieces
both sockets share on the tick path live in `agent_stonks.stream_common`.
"""
import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import websocket

from .config import (
    BACKFILL_POLL_SEC,
    BARS_STREAM_URL,
    DEFAULT_DATA_SOURCE,
    DEFAULT_HISTORY_FEED,
    FALLBACK_POLL_SEC,
    NEWS_FALLBACK_POLL_SEC,
    NEWS_STREAM_URL,
    NEWS_WAKE_MAX_AGE_MIN,
    YF_NEWS_POLL_SEC,
)
from . import bar_history
from . import market_hours
from . import finnhub_stream
from . import scoring
from . import session_start
from . import stream_common
from .datalog import log_fetch, log_fetch_failure
from .news import (
    YF_NEWS_SOURCE, fetch_news_with_fallback, fetch_yfinance_news, merge_news, published_at,
)
from .rest import fetch_latest_quote, fetch_trades
from .state import AppState, SymbolState, completed_bar_volume_ratio
from .stream_common import merge_missing_bars  # noqa: F401  (re-export)
from .ws_reconnect import ReconnectingSocket

logger = logging.getLogger(__name__)

# The shared tick-path helpers used to live in this module and are still reached
# through it by callers and tests; `stream_common` is where they are defined.
_fire_due_alerts = stream_common.fire_due_alerts
_apply_quote = stream_common.apply_quote
_keepalive_sockopt = stream_common.keepalive_sockopt
_floor_ts = stream_common.floor_ts
_bar_ts_key = stream_common.bar_ts_key
_TF_MINUTES = stream_common.TF_MINUTES


# yfinance equivalents of Alpaca timeframes, for the secondary backfill source.
_YF_INTERVALS: dict[str, str] = {
    "1Min": "1m", "5Min": "5m", "15Min": "15m", "30Min": "30m", "1Hour": "60m",
}


def backfill_bars(
    symbol: str, key: str, secret: str, history_feed: str, state: SymbolState, timeframe: str
) -> tuple[int, str]:
    """Repair holes in one symbol's live bar series from a slower-but-complete source.

    The WS stream never re-delivers bars that closed while the socket was down,
    and a minute without a trade on the streamed venue produces no bar at all --
    both leave permanent gaps in state.bars. Missing timestamps are filled, and
    bars older than SETTLED_BAR_AGE_MIN are swapped for the settled
    consolidated bar; streamed bars younger than that are never overwritten.

    `history_feed` is the session's resolved REST bar source, NOT the stream's
    feed -- the two are deliberately separate. Repairing a consolidated live
    series with IEX bars would fill the holes with bars carrying under 4% of the
    volume of the ones around them, which is worse than leaving the hole: a gap
    is visible, a 26x-understated bar is not. See `agent_stonks.bar_history`.

    Each bar comes from the source its age calls for (`bar_history.fetch_live_bars`):
    settled bars from the resolved feed (SIP; yfinance only without it), the
    last SETTLED_BAR_AGE_MIN minutes from IEX as provisional bars, and never
    the minute in progress. Settled bars replace provisional ones -- IEX
    backfill and the partial minutes either side of a stop/start -- and any
    older bar from a lesser source, streamed candles included.

    Returns (bars_added_or_replaced, source_name), counting only what is in the
    buffer now -- see `merge_missing_bars` for why that can be fewer than the
    holes the fetch covered.
    """
    # fetch_live_bars logs every source it tried when it raises.
    live = bar_history.fetch_live_bars(
        symbol, timeframe, key, secret, history_feed, what="bar backfill"
    )
    added, replaced = stream_common.merge_live_bars(
        state, live.bars, live.provisional, live.settled
    )
    log_fetch(
        "bar backfill",
        live.source,
        symbol=symbol,
        detail=f"{added} missing {timeframe} bar(s) added, {replaced} replaced by settled bars",
        failures=live.failures,
    )
    return added + replaced, live.source


def _backfill_quietly(
    symbol: str, key: str, secret: str, history_feed: str, state: SymbolState, timeframe: str
) -> None:
    """backfill_bars wrapped for background use: swallow failures (already logged)."""
    try:
        backfill_bars(symbol, key, secret, history_feed, state, timeframe)
    except Exception:
        pass


def _backfill_all_quietly(
    symbols: list[str], key: str, secret: str, history_feed: str, app: AppState, timeframe: str
) -> None:
    for symbol in symbols:
        sym_state = app.sym(symbol)
        if sym_state is not None:
            _backfill_quietly(symbol, key, secret, history_feed, sym_state, timeframe)


def _bars_socket(
    symbols: list[str],
    key: str,
    secret: str,
    feed: str,
    app: AppState,
    timeframe: str = "1Min",
    history_feed: str = DEFAULT_HISTORY_FEED,
) -> ReconnectingSocket:
    """The Alpaca WebSocket that streams real-time bars/trades/quotes for every
    subscribed symbol into its SymbolState. Not yet running: the caller keeps it
    on `app.ws` and runs `run_forever()` on a thread."""
    tf_minutes = _TF_MINUTES.get(timeframe, 1)
    symbols_label = ", ".join(symbols)

    def on_open(ws: websocket.WebSocketApp) -> None:
        ws.send(json.dumps({"action": "auth", "key": key, "secret": secret}))

    def on_message(ws: websocket.WebSocketApp, raw: str) -> None:
        try:
            messages: list[dict] = json.loads(raw)
        except json.JSONDecodeError:
            return

        for msg in messages:
            t = msg.get("T")
            if t == "connected":
                app.status = "Connected – authenticating…"
                continue
            if t == "success" and msg.get("msg") == "authenticated":
                app.status = f"Authenticated – subscribing to {symbols_label} bars…"
                ws.send(
                    json.dumps(
                        {"action": "subscribe", "bars": symbols, "trades": symbols, "quotes": symbols}
                    )
                )
                continue
            if t == "subscription":
                app.status = f"✅ Streaming {symbols_label} ({feed.upper()})"
                app.bars_connected = True
                # This also fires on every reconnect. The stream only pushes
                # bars from now on -- anything that closed while the socket was
                # down is gone unless fetched again, so repair the holes now.
                threading.Thread(
                    target=_backfill_all_quietly,
                    args=(symbols, key, secret, history_feed, app, timeframe),
                    daemon=True,
                ).start()
                continue
            if t == "error":
                app.status = f"Stream error: {msg.get('msg')}"
                app.bars_connected = False
                continue

            state = app.sym(msg.get("S", ""))
            if state is None:
                continue
            symbol = state.symbol

            if t == "b":
                bar = {k: msg[k] for k in ("t", "o", "h", "l", "c", "v", "vw") if k in msg}
                # The overnight session (21:00-04:00 ET, on the tape since
                # 2026-12-06) is not part of the trading day the buffer holds.
                if not market_hours.in_trading_day(bar.get("t")):
                    continue
                # The tape it is, for readers comparing volumes (bar_history.BAR_SOURCE_OF_FEED).
                bar["src"] = "iex" if feed == "iex" else "sip"
                # First bar after a (re)connect logs at INFO; identical repeats
                # log at DEBUG (see datalog de-duplication).
                log_fetch(
                    "bars",
                    f"Alpaca WebSocket stream ({feed} feed)",
                    symbol=symbol,
                    detail=f"bar t={bar.get('t')} c={bar.get('c')}",
                )
                if tf_minutes == 1:
                    with state.lock:
                        state.bars.append(bar)
                else:
                    bucket = _floor_ts(bar["t"], tf_minutes)
                    with state.lock:
                        if state.bars and state.bars[-1]["t"] == bucket:
                            last = state.bars[-1]
                            last["h"] = max(last["h"], bar["h"])
                            last["l"] = min(last["l"], bar["l"])
                            last["c"] = bar["c"]
                            new_v = last["v"] + bar["v"]
                            if "vw" in bar and "vw" in last and new_v > 0:
                                last["vw"] = (last["vw"] * last["v"] + bar["vw"] * bar["v"]) / new_v
                            last["v"] = new_v
                        else:
                            state.bars.append({**bar, "t": bucket})
                if "v" in bar:
                    with state.lock:
                        state.day_volume = (state.day_volume or 0.0) + float(bar["v"])

                # Every bar Alpaca pushes has already closed, so it is always the
                # "last completed bar" -- publish it as such and let the
                # profit-potential tracker see its extremes.
                stream_common.record_bar_close(state, bar)

                # Generic condition alerts: a bar moves previous_minute_high/low/day_volume
                # (and the derived volume_ratio), so re-check after every bar.
                _fire_due_alerts(state)
            elif t == "t":
                trade = {k: msg[k] for k in ("i", "x", "p", "s", "t", "c") if k in msg}
                log_fetch(
                    "last price",
                    f"Alpaca WebSocket stream ({feed} feed)",
                    symbol=symbol,
                    detail=f"price={trade.get('p')}",
                )
                with state.lock:
                    state.trades.append(trade)
                    if "p" in msg:
                        state.last_price = float(msg["p"])
                        state.recent_prices.append((time.monotonic(), state.last_price))
                if "p" in msg:
                    scoring.record_price(app, symbol, msg["p"])

                # Keep portfolio value marked-to-market independently of the
                # agent loop -- it never has to fetch or compute this itself.
                if app.decision_tracker is not None:
                    app.mark_to_market()

                # A trade moves last_price and portfolio_value -- re-check alerts.
                _fire_due_alerts(state)
            elif t == "q":
                log_fetch(
                    "ask/bid price",
                    f"Alpaca WebSocket stream ({feed} feed)",
                    symbol=symbol,
                    detail=f"bid={msg.get('bp')}, ask={msg.get('ap')}",
                )
                # Single lock acquisition so readers (e.g. the UI's quote
                # snapshot) never see a torn mix of this tick's bid with the
                # previous tick's ask, or vice versa.
                with state.lock:
                    _apply_quote(state, msg)

                # A quote moves bid/ask price+size and the derived spread.
                _fire_due_alerts(state)

    # Disconnects, reconnects and their reasons are logged by the socket
    # itself, under its label (see agent_stonks.ws_reconnect).
    def on_error(ws: websocket.WebSocketApp, err: Exception) -> None:
        app.status = f"WS error: {err}"
        app.bars_connected = False

    def on_close(ws: websocket.WebSocketApp, *_: Any) -> None:
        app.bars_connected = False
        if app.status.startswith("✅"):
            app.status = "Stream closed"

    # ReconnectingSocket reconnects after any drop (ping/pong timeout, network
    # blip, server-side close). Without that, bars would silently stop, and
    # nothing else in the UI would show that the socket died. It also sets TCP
    # keepalive: the most common cause of repeated "Connection to remote host
    # was lost." drops is a NAT/proxy between here and Alpaca killing an idle
    # TCP session without a close frame. Keepalive probes let the OS notice a
    # dead socket in about 30-50 s instead of leaving it hung.
    return ReconnectingSocket(
        f"Alpaca bars stream ({feed})",
        BARS_STREAM_URL.format(feed=feed),
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close,
    )


def _poll_symbol_via_rest(
    symbol: str,
    key: str,
    secret: str,
    feed: str,
    state: SymbolState,
    timeframe: str,
    history_feed: str = DEFAULT_HISTORY_FEED,
) -> "str | None":
    """One REST fallback refresh of a single symbol's bars/price/quote.

    The bars are merged into the buffer the same way the backfill merges them,
    so what the socket streamed before it dropped stays; the minute it was
    building when it dropped is flagged provisional, since it was cut short.
    Quotes and the latest trade still come off the Alpaca `feed`, which is the
    only place either is available.

    Returns the bar source name on success, None when no bars were available."""
    try:
        live = bar_history.fetch_live_bars(
            symbol, timeframe, key, secret, history_feed, what="bars"
        )
    except Exception:
        # fetch_live_bars already logged every source it tried.
        return None
    bars, source, bar_failures = live.bars, live.source, live.failures
    if not bars:
        log_fetch(
            "bars", source, symbol=symbol, detail="0 bars returned", failures=bar_failures
        )
        return None
    log_fetch(
        "bars", source, symbol=symbol, detail=f"{len(bars)} bars", failures=bar_failures
    )
    stream_common.mark_newest_bar_provisional(state)
    stream_common.merge_live_bars(state, bars, live.provisional, live.settled)

    last_price = bars[-1].get("c")
    price_source = f"{source} (last bar close)"
    price_failures: list[tuple[str, object]] = []
    try:
        latest_trade = fetch_trades(symbol, key, secret, feed, lookback_hours=1)
        if latest_trade:
            last_price = latest_trade[-1].get("p", last_price)
            price_source = "Alpaca REST (latest trade)"
    except Exception as exc:
        # last bar's close is still a reasonable last_price
        price_failures.append(("Alpaca REST trades", exc))
    log_fetch(
        "last price",
        price_source,
        symbol=symbol,
        detail=f"price={last_price}",
        failures=price_failures,
    )

    quote = None
    try:
        quote = fetch_latest_quote(symbol, key, secret, feed)
    except Exception as exc:
        # bid/ask just won't refresh this cycle -- stays at its last known value
        log_fetch_failure(
            "ask/bid price",
            [("Alpaca REST /quotes/latest", exc)],
            symbol=symbol,
            consequence="no fallback source provides quotes; keeping last known bid/ask",
        )
    if quote:
        log_fetch(
            "ask/bid price",
            "Alpaca REST /quotes/latest",
            symbol=symbol,
            detail=f"bid={quote.get('bp')}, ask={quote.get('ap')}",
        )

    with state.lock:
        state.last_price = last_price
        if last_price is not None:
            state.recent_prices.append((time.monotonic(), float(last_price)))
        last_bar = state.bars[-1] if state.bars else {}
        state.previous_minute_high = last_bar.get("h")
        state.previous_minute_low = last_bar.get("l")
        state.previous_minute_close = last_bar.get("c")
        state.previous_minute_volume_ratio = completed_bar_volume_ratio(state.bars, last_bar)
        state.day_volume = sum(float(b.get("v") or 0.0) for b in bars)
        if quote:
            _apply_quote(state, quote)
    # Session profit-potential tracking off the freshest bar and price; older
    # bars are skipped -- replaying history would break the tracker's
    # arrival-order assumption (and may predate the session anyway).
    scoring.record_price(state.app, symbol, last_bar.get("l"))
    scoring.record_price(state.app, symbol, last_bar.get("h"))
    scoring.record_price(state.app, symbol, last_price)
    if state.app.decision_tracker is not None:
        state.app.mark_to_market()
    # Keep alerts live even when the WS is down and prices come from REST.
    _fire_due_alerts(state)
    return source


def _refresh_quotes_via_rest(
    symbols: list[str], key: str, secret: str, feed: str, app: AppState
) -> None:
    """Refresh every symbol's bid/ask from Alpaca REST.

    Only the Finnhub source needs this: its socket carries the trade tape and
    nothing else, so `bid_price`, `ask_price`, their sizes and the derived
    spread have no live source at all while it is running. Alerts and tactic
    conditions on any of those would sit on whatever the initial load left
    behind -- silently stale rather than visibly absent -- so they are polled
    here instead, at the fallback cadence. Failures are logged and skipped: a
    missed poll leaves the last known quote in place, which is exactly what the
    Alpaca path does when its quote fetch fails.
    """
    if not key or not secret:
        return
    for symbol in symbols:
        state = app.sym(symbol)
        if state is None:
            continue
        try:
            quote = fetch_latest_quote(symbol, key, secret, feed)
        except Exception as exc:
            log_fetch_failure(
                "ask/bid price",
                [("Alpaca REST /quotes/latest", exc)],
                symbol=symbol,
                consequence="the Finnhub tape carries no quotes; keeping last known bid/ask",
            )
            continue
        if not quote:
            continue
        log_fetch(
            "ask/bid price",
            "Alpaca REST /quotes/latest",
            symbol=symbol,
            detail=f"bid={quote.get('bp')}, ask={quote.get('ap')}",
        )
        with state.lock:
            _apply_quote(state, quote)
        _fire_due_alerts(state)


def _fallback_bars_loop(
    symbols: list[str],
    key: str,
    secret: str,
    feed: str,
    app: AppState,
    timeframe: str,
    stop_event: threading.Event,
    data_source: str = DEFAULT_DATA_SOURCE,
    history_feed: str = DEFAULT_HISTORY_FEED,
) -> None:
    """REST-polling fallback that keeps prices flowing for every symbol while the
    bars/trades WS isn't connected. Alpaca's per-key streaming connection limit
    doesn't apply to REST calls, so this keeps working even while `_bars_socket`
    is stuck retrying a rejected socket (e.g. another session/tab holding the one
    streaming slot Alpaca allows per key) -- and it is the safety net under the
    Finnhub socket too, since neither socket's outage affects Alpaca REST.

    Falls back further to yfinance (no API key, delayed quotes) if Alpaca's REST
    API itself is also unavailable.

    While a WS *is* connected this loop instead maintains what that socket
    doesn't deliver: a periodic backfill (every BACKFILL_POLL_SEC) that merges
    only-missing bars, repairing holes left by reconnects and by feed minutes
    without any trade, plus -- on the Finnhub source only -- a quote refresh on
    every tick, because that socket carries no book.
    """
    last_backfill = 0.0
    while not stop_event.wait(FALLBACK_POLL_SEC):
        if app.bars_connected:
            now = time.monotonic()
            if now - last_backfill >= BACKFILL_POLL_SEC:
                last_backfill = now
                _backfill_all_quietly(symbols, key, secret, history_feed, app, timeframe)
            if data_source == "finnhub":
                _refresh_quotes_via_rest(symbols, key, secret, feed, app)
            continue
        polled_sources: list[str] = []
        for symbol in symbols:
            sym_state = app.sym(symbol)
            if sym_state is None:
                continue
            source = _poll_symbol_via_rest(
                symbol, key, secret, feed, sym_state, timeframe, history_feed
            )
            if source:
                polled_sources.append(source)
        if polled_sources:
            app.status = (
                f"⚠️ Fallback: polling {', '.join(symbols)} via "
                f"{polled_sources[0]} (stream down)"
            )


def resolve_data_source(data_source: str, finnhub_token: str) -> str:
    """Which live source will actually be used, given the token situation.

    Finnhub is the default and needs a token; without one there is nothing to
    connect to, so the choice silently degrades to Alpaca rather than leaving
    the app on a socket that can only fail. Kept separate from `launch_stream`
    so the UI can say which source is running before anything is launched.
    """
    if data_source == "finnhub" and not finnhub_token:
        return "alpaca"
    return data_source if data_source in ("finnhub", "alpaca") else DEFAULT_DATA_SOURCE


def launch_stream(
    symbols: list[str],
    key: str,
    secret: str,
    feed: str,
    app: AppState,
    timeframe: str = "1Min",
    data_source: str = DEFAULT_DATA_SOURCE,
    finnhub_token: str = "",
    history_feed: str = "",
) -> None:
    """Close any existing bars/trades stream and start a new background thread
    streaming every symbol over one socket, plus a REST-polling fallback that
    activates whenever the WS stream isn't connected.

    `data_source` picks the socket: "finnhub" (the default) streams the
    consolidated trade tape and builds candles locally; "alpaca" streams
    ready-made bars, trades and quotes from the chosen `feed`. Either way the
    Alpaca credentials are still required -- the REST fallback, the backfill and
    (under Finnhub) the quote poll all run on them.

    `history_feed` is the already-resolved REST bar source; passing "" resolves
    it here (and caches it on the app) for callers that did not. It is resolved
    once rather than per fetch so the whole session's buffer keeps one set of
    volume units -- see `agent_stonks.bar_history`.
    """
    source = resolve_data_source(data_source, finnhub_token)
    app.data_source = source
    if not history_feed:
        history_feed = app.history_feed_resolved or bar_history.resolve_history_feed(
            app.history_feed, symbols[0] if symbols else "AAPL", key, secret, timeframe
        )
    app.history_feed_resolved = history_feed
    if app.ws:
        try:
            app.ws.close()
        except Exception:
            pass
        time.sleep(0.5)
    if app.bars_fallback_stop_event:
        app.bars_fallback_stop_event.set()

    app.bars_connected = False

    for state in app.iter_symbol_states():
        stream_common.reset_symbol_for_new_stream(state)

    stop_event = threading.Event()
    app.bars_fallback_stop_event = stop_event

    if source == "finnhub":
        finnhub_stream.launch(symbols, finnhub_token, app, timeframe, stop_event)
    else:
        # Assigned here, before the thread starts, so a second launch_stream
        # that follows quickly always finds this socket on app.ws to close.
        sock = _bars_socket(symbols, key, secret, feed, app, timeframe, history_feed)
        app.ws = sock
        threading.Thread(target=sock.run_forever, daemon=True).start()
    threading.Thread(
        target=_fallback_bars_loop,
        args=(symbols, key, secret, feed, app, timeframe, stop_event, source, history_feed),
        daemon=True,
    ).start()


def _news_message_states(app: AppState, msg: dict) -> list[SymbolState]:
    """SymbolStates an Alpaca news message applies to. The news stream tags
    articles with a `symbols` list (older payloads used a single `S`)."""
    tagged = msg.get("symbols")
    if not isinstance(tagged, list):
        tagged = []
    single = msg.get("S")
    if single:
        tagged = [*tagged, single]
    states = []
    for raw in tagged:
        state = app.sym(str(raw))
        if state is not None and state not in states:
            states.append(state)
    return states


def _wake_agent_for_news(app: AppState, symbol: str, article: dict, via: str = "") -> None:
    """Wake the agent early because `article` just reached `symbol`'s news."""
    text = f"Fresh news arrived for {symbol}" + (f" (via {via})." if via else ".")
    headline = article.get("headline", "")
    if headline:
        text += f" Latest: {headline}"
    app.agent_wake_reason = text
    app.agent_wake_event.set()


def _news_socket(
    symbols: list[str], key: str, secret: str, app: AppState
) -> ReconnectingSocket:
    """The Alpaca news WebSocket that streams real-time news articles into every
    matching symbol's state. Not yet running: the caller keeps it on
    `app.ws_news` and runs `run_forever()` on a thread."""
    symbols_label = ", ".join(symbols)

    def on_open(ws: websocket.WebSocketApp) -> None:
        ws.send(json.dumps({"action": "auth", "key": key, "secret": secret}))

    def on_message(ws: websocket.WebSocketApp, raw: str) -> None:
        try:
            messages: list[dict] = json.loads(raw)
        except json.JSONDecodeError:
            return

        for msg in messages:
            t = msg.get("T")
            if t == "connected":
                app.news_status = "Connected – authenticating…"
            elif t == "success" and msg.get("msg") == "authenticated":
                app.news_status = "Authenticated – subscribing to news…"
                ws.send(json.dumps({"action": "subscribe", "news": symbols}))
            elif t == "subscription":
                app.news_status = (
                    f"✅ Streaming news ({symbols_label}) · "
                    f"Yahoo Finance polled every {YF_NEWS_POLL_SEC}s"
                )
                app.news_connected = True
            elif t == "n":
                article = {
                    k: msg[k]
                    for k in ("id", "headline", "summary", "created_at", "url", "source")
                    if k in msg
                }
                for state in _news_message_states(app, msg):
                    log_fetch(
                        "news",
                        "Alpaca WebSocket news stream",
                        symbol=state.symbol,
                        detail=f"headline: {article.get('headline', '')[:80]}",
                    )
                    with state.lock:
                        state.news, added = merge_news(state.news, [article])
                    if added:
                        _wake_agent_for_news(app, state.symbol, article)
            elif t == "error":
                app.news_status = f"News stream error: {msg.get('msg')}"
                app.news_connected = False

    def on_error(ws: websocket.WebSocketApp, err: Exception) -> None:
        app.news_status = f"WS error: {err}"
        app.news_connected = False

    def on_close(ws: websocket.WebSocketApp, *_: Any) -> None:
        app.news_connected = False
        if app.news_status.startswith("✅"):
            app.news_status = "Stream closed"

    return ReconnectingSocket(
        "Alpaca news stream",
        NEWS_STREAM_URL,
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close,
    )


def _fallback_news_loop(
    symbols: list[str],
    key: str,
    secret: str,
    worldnews_key: str,
    app: AppState,
    stop_event: threading.Event,
) -> None:
    """REST-polling fallback that keeps news flowing for every symbol while the
    news WS isn't connected.

    Alpaca's per-key streaming connection limit doesn't apply to REST calls, so this
    keeps working even while `_news_socket` is stuck retrying a rejected socket.
    """
    while not stop_event.wait(NEWS_FALLBACK_POLL_SEC):
        if app.news_connected:
            continue
        for symbol in symbols:
            state = app.sym(symbol)
            if state is None:
                continue
            try:
                fresh = fetch_news_with_fallback(symbol, key, secret, worldnews_key)
            except Exception as exc:
                log_fetch_failure(
                    "news",
                    [("news fallback poll", exc)],
                    symbol=symbol,
                    consequence="retrying next poll",
                )
                continue
            with state.lock:
                state.news, new_articles = merge_news(state.news, fresh)
            if new_articles:
                app.news_status = f"⚠️ Fallback polling news for {symbol} (stream down)"
                _wake_agent_for_news(app, symbol, new_articles[0], via="fallback poll")


def _yfinance_news_loop(
    symbols: list[str], app: AppState, stop_event: threading.Event
) -> None:
    """Poll Yahoo Finance's news for every symbol, whether or not the Alpaca
    news socket is up -- Alpaca's news is Benzinga's wire only, and Yahoo has
    no socket. `merge_news` drops the stories both feeds carry.

    An added article wakes the agent only when it is under
    NEWS_WAKE_MAX_AGE_MIN old: a poll can bring in articles that are new to
    the session but hours old, e.g. the first good poll after the initial
    Yahoo fetch failed returns two days of them.
    """
    while not stop_event.wait(YF_NEWS_POLL_SEC):
        for symbol in symbols:
            state = app.sym(symbol)
            if state is None:
                continue
            try:
                fresh = fetch_yfinance_news(symbol)
            except Exception as exc:
                log_fetch_failure(
                    "news (Yahoo Finance)",
                    [(YF_NEWS_SOURCE, exc)],
                    symbol=symbol,
                    consequence="retrying next poll",
                )
                continue
            log_fetch(
                "news (Yahoo Finance)", YF_NEWS_SOURCE, symbol=symbol,
                detail=f"{len(fresh)} articles",
            )
            with state.lock:
                state.news, added = merge_news(state.news, fresh)
            cutoff = datetime.now(timezone.utc) - timedelta(minutes=NEWS_WAKE_MAX_AGE_MIN)
            recent = [a for a in added if published_at(a) >= cutoff]
            if recent:
                newest = max(recent, key=published_at)
                _wake_agent_for_news(app, symbol, newest, via="Yahoo Finance")


def launch_stream_news(
    symbols: list[str], key: str, secret: str, app: AppState, worldnews_key: str = ""
) -> None:
    """Close any existing news stream and start a new background thread covering
    every symbol, plus a REST-polling fallback that activates whenever the WS
    stream isn't connected, plus the Yahoo Finance poll that runs throughout."""
    if app.ws_news:
        try:
            app.ws_news.close()
        except Exception:
            pass
        time.sleep(0.5)
    if app.news_fallback_stop_event:
        app.news_fallback_stop_event.set()

    app.news_connected = False
    stop_event = threading.Event()
    app.news_fallback_stop_event = stop_event

    sock = _news_socket(symbols, key, secret, app)
    app.ws_news = sock
    threading.Thread(target=sock.run_forever, daemon=True).start()
    threading.Thread(
        target=_fallback_news_loop,
        args=(symbols, key, secret, worldnews_key, app, stop_event),
        daemon=True,
    ).start()
    threading.Thread(
        target=_yfinance_news_loop, args=(symbols, app, stop_event), daemon=True,
    ).start()


def stop_streams(app: AppState) -> None:
    """Stop everything `launch_stream` and `launch_stream_news` started for
    `app`: both sockets (or its Finnhub subscription), both REST fallbacks and
    the Yahoo news poll (it shares the news fallback's stop event)."""
    with app.stream_change:
        app.stream_generation += 1
        _close_streams(app)


def _close_streams(app: AppState) -> None:
    for event in (app.bars_fallback_stop_event, app.news_fallback_stop_event):
        if event:
            event.set()
    for sock in (app.ws, app.ws_news):
        if sock:
            try:
                sock.close()
            except Exception:
                pass
    app.bars_connected = False
    app.news_connected = False
    app.status = "Stopped"
    app.news_status = "Stopped"


# Every session that has started a live stream, by Streamlit session id, so a
# session whose browser went away can have its streams stopped. Their threads
# are daemons that hold the AppState, so nothing else would ever stop them.
# Before this, every page refresh left a set of sockets reconnecting forever.
_live_sessions: dict[str, AppState] = {}
_gone_since: dict[str, float] = {}
_live_sessions_lock = threading.Lock()

# Streamlit keeps a disconnected session for 2 minutes, so a tab that lost its
# connection (laptop sleep, network blip) can come back to it. Waiting longer
# than that means only a session that can never come back is stopped.
SESSION_REAP_AFTER_SEC = 5 * 60


def register_live_session(session_id: str, app: AppState) -> None:
    with _live_sessions_lock:
        _live_sessions[session_id] = app
        _gone_since.pop(session_id, None)


def reap_dead_sessions(is_active, now: float | None = None) -> list[str]:
    """Stop the streams of every registered session that `is_active(session_id)`
    has reported gone for SESSION_REAP_AFTER_SEC. Returns the reaped ids.

    A session whose agent is still running is never reaped: the agent keeps
    trading with no browser attached, and the streams are what it reads. Reaping
    them used to leave it holding a position on a tape that had stopped moving,
    with its stop never able to fire. It stays registered, so the next browser
    session adopts it (`adopt_orphaned_session`), and is reaped once its agent
    stops if no browser has come back by then. Nor is one that still has a
    start to make at the session's start (`session_start`)."""
    now = time.monotonic() if now is None else now
    reaped: list[tuple[str, AppState]] = []
    with _live_sessions_lock:
        for session_id, app in list(_live_sessions.items()):
            if is_active(session_id):
                _gone_since.pop(session_id, None)
                continue
            since = _gone_since.setdefault(session_id, now)
            if (
                now - since >= SESSION_REAP_AFTER_SEC
                and not app.agent_running
                and not session_start.waiting(app)
            ):
                reaped.append((session_id, app))
                del _live_sessions[session_id]
                del _gone_since[session_id]
    for session_id, app in reaped:
        logger.info("Stopping the streams of closed session %s", session_id)
        stop_streams(app)
    return [session_id for session_id, _ in reaped]


def adopt_orphaned_session(session_id: str, is_active) -> "AppState | None":
    """Hand `session_id` -- a browser session just opened -- the AppState of a
    session whose browser has gone, while its streams or agent still run.

    A dropped connection (a laptop sleep, a frozen background tab, a network
    change) that lasts past Streamlit's 2-minute grace, or a page reload,
    comes back as a *new* session. Before this, that session built a fresh
    AppState from the day's file -- agent shown stopped, no stream -- while the
    old one went on trading out of sight, and a second ▶ Start ran two agents
    on one day. The new session takes over the old state instead, so the page
    opens on what is actually running.

    Prefers a state whose agent is running, then one with a start planned for
    the session's start, then the most recently registered.
    Only states none of whose sessions is still connected are taken: a second
    tab opened beside a live one keeps a state of its own."""
    with _live_sessions_lock:
        by_state: dict[int, list[str]] = {}
        for sid, app in _live_sessions.items():
            by_state.setdefault(id(app), []).append(sid)
        candidates: list[tuple[str, AppState]] = []
        for sid, app in _live_sessions.items():
            if sid == session_id:
                return app
            if any(is_active(other) for other in by_state[id(app)]):
                continue
            candidates.append((sid, app))
        if not candidates:
            return None
        # Insertion order is registration order: the last one is the newest.
        running = [c for c in candidates if c[1].agent_running] or [
            c for c in candidates if session_start.waiting(c[1])
        ]
        _, app = (running or candidates)[-1]
        for sid in by_state[id(app)]:
            del _live_sessions[sid]
            _gone_since.pop(sid, None)
        _live_sessions[session_id] = app
    logger.info(
        "Session %s took over a running session whose browser had gone (agent %s)",
        session_id, "running" if app.agent_running else "stopped",
    )
    return app
