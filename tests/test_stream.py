from agent_stonks import bar_history, stream
from agent_stonks.state import AppState


def _app(*symbols: str):
    """AppState streaming `symbols` (default AAPL) plus its first SymbolState."""
    app = AppState()
    app.set_symbols(list(symbols) or ["AAPL"])
    return app, app.sym(app.symbols[0])


class _StopAfter:
    """Fake stop_event that lets the fallback loop body run `n` times, then ends it.

    Mirrors threading.Event's `.wait()` interface (the only method the loops use):
    returns False (don't stop) for the first `n` calls, True (stop) after that.
    """

    def __init__(self, n: int) -> None:
        self.n = n
        self.calls = 0

    def wait(self, timeout: float | None = None) -> bool:
        self.calls += 1
        return self.calls > self.n


def test_fallback_bars_loop_updates_state_from_rest_when_disconnected(monkeypatch):
    app, state = _app()
    app.bars_connected = False
    bars = [{"t": "2024-01-01T14:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}]

    monkeypatch.setattr(bar_history, "fetch_bars", lambda *a, **k: bars)
    monkeypatch.setattr(stream, "fetch_trades", lambda *a, **k: [{"p": 1.6}])

    stream._fallback_bars_loop(["AAPL"], "k", "s", "iex", app, "1Min", _StopAfter(1))

    assert list(state.bars) == [{**b, "src": "sip"} for b in bars]  # answered as SIP, first in auto's order
    assert state.last_price == 1.6
    assert state.previous_minute_high == 2
    assert state.previous_minute_low == 0.5
    assert state.day_volume == 100
    assert "Fallback" in app.status
    assert "Alpaca REST" in app.status


def test_fallback_bars_loop_polls_every_symbol(monkeypatch):
    app, _ = _app("AAPL", "TSLA")
    app.bars_connected = False
    bars = [{"t": "2024-01-01T14:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}]
    polled = []

    def _fetch_bars(symbol, *a, **k):
        polled.append(symbol)
        return bars

    monkeypatch.setattr(bar_history, "fetch_bars", _fetch_bars)
    monkeypatch.setattr(stream, "fetch_trades", lambda *a, **k: [{"p": 1.6}])

    stream._fallback_bars_loop(["AAPL", "TSLA"], "k", "s", "iex", app, "1Min", _StopAfter(1))

    assert polled == ["AAPL", "TSLA"]
    assert list(app.sym("AAPL").bars) == [{**b, "src": "sip"} for b in bars]
    assert list(app.sym("TSLA").bars) == [{**b, "src": "sip"} for b in bars]


def test_fallback_bars_loop_refreshes_quote_when_disconnected(monkeypatch):
    app, state = _app()
    app.bars_connected = False
    bars = [{"t": "2024-01-01T14:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}]

    monkeypatch.setattr(bar_history, "fetch_bars", lambda *a, **k: bars)
    monkeypatch.setattr(stream, "fetch_trades", lambda *a, **k: [{"p": 1.6}])
    monkeypatch.setattr(
        stream, "fetch_latest_quote", lambda *a, **k: {"bp": 1.55, "bs": 10, "ap": 1.57, "as": 20}
    )

    stream._fallback_bars_loop(["AAPL"], "k", "s", "iex", app, "1Min", _StopAfter(1))

    assert state.bid_price == 1.55
    assert state.bid_size == 10
    assert state.ask_price == 1.57
    assert state.ask_size == 20


def test_apply_quote_treats_zero_price_as_no_quote():
    """Alpaca reports a one-sided book as bp/ap = 0 -- that side must become None,
    not a 0.0 that would corrupt the spread and bid/ask alerts."""
    _, state = _app()
    state.bid_price = 1.5
    ts = "2026-07-02T14:51:59.118379395Z"
    stream._apply_quote(state, {"bp": 0, "bs": 0, "ap": 1.57, "as": 20, "t": ts})

    assert state.bid_price is None
    assert state.ask_price == 1.57
    assert state.quote_ts == ts


def test_fallback_bars_loop_keeps_last_quote_when_quote_fetch_fails(monkeypatch):
    app, state = _app()
    app.bars_connected = False
    state.bid_price = 1.5
    state.ask_price = 1.6
    bars = [{"t": "2024-01-01T14:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}]

    monkeypatch.setattr(bar_history, "fetch_bars", lambda *a, **k: bars)
    monkeypatch.setattr(stream, "fetch_trades", lambda *a, **k: [{"p": 1.6}])

    def _raise(*a, **k):
        raise RuntimeError("quotes endpoint down")

    monkeypatch.setattr(stream, "fetch_latest_quote", _raise)

    stream._fallback_bars_loop(["AAPL"], "k", "s", "iex", app, "1Min", _StopAfter(1))

    assert state.bid_price == 1.5
    assert state.ask_price == 1.6


def test_fallback_bars_loop_backfills_instead_of_polling_when_stream_connected(monkeypatch):
    """While the WS is healthy the loop must not snapshot-replace state, but it
    does run a periodic backfill that fills holes and settles old bars."""
    app, state = _app()
    app.bars_connected = True
    app.status = "✅ Streaming AAPL (IEX)"
    live_bar = {"t": "2024-01-01T14:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}
    missed_bar = {"t": "2024-01-01T14:01:00Z", "o": 1.5, "h": 1.6, "l": 1.4, "c": 1.6, "v": 50}
    state.bars.append(live_bar)
    monkeypatch.setattr(bar_history, "fetch_bars", lambda *a, **k: [dict(live_bar, c=9.9), missed_bar])

    stream._fallback_bars_loop(["AAPL"], "k", "s", "iex", app, "1Min", _StopAfter(2))

    # Hole filled; the streamed bar, long past SETTLED_BAR_AGE_MIN, is now SIP's.
    assert list(state.bars) == [{**live_bar, "c": 9.9, "src": "sip"}, {**missed_bar, "src": "sip"}]
    assert app.status == "✅ Streaming AAPL (IEX)"  # no fallback warning
    assert state.last_price is None  # snapshot-replace path did not run


def test_fallback_bars_loop_falls_back_to_yfinance_when_rest_fails(monkeypatch):
    app, state = _app()
    app.bars_connected = False
    bars = [{"t": "2024-01-01T14:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}]

    def _raise(*a, **k):
        raise RuntimeError("Alpaca down")

    monkeypatch.setattr(bar_history, "fetch_bars", _raise)
    monkeypatch.setattr(bar_history, "fetch_intraday_bars", lambda *a, **k: bars)

    stream._fallback_bars_loop(["AAPL"], "k", "s", "iex", app, "1Min", _StopAfter(1))

    assert list(state.bars) == [{**b, "src": "yfinance"} for b in bars]
    assert "yfinance" in app.status


def test_fallback_news_loop_appends_new_articles_when_disconnected(monkeypatch):
    app, state = _app()
    app.news_connected = False
    state.news = [{"id": "1", "headline": "old"}]
    fresh = [{"id": "1", "headline": "old"}, {"id": "2", "headline": "new"}]

    monkeypatch.setattr(stream, "fetch_news_with_fallback", lambda *a, **k: fresh)

    stream._fallback_news_loop(["AAPL"], "k", "s", "wn-key", app, _StopAfter(1))

    assert [a["id"] for a in state.news] == ["1", "2"]
    assert app.agent_wake_event.is_set()
    assert "Fallback" in app.news_status


def test_fallback_news_loop_skips_polling_when_stream_connected(monkeypatch):
    app, _ = _app()
    app.news_connected = True
    called = []
    monkeypatch.setattr(stream, "fetch_news_with_fallback", lambda *a, **k: called.append(1))

    stream._fallback_news_loop(["AAPL"], "k", "s", "wn-key", app, _StopAfter(2))

    assert called == []


def _minutes_ago(minutes: float) -> str:
    from datetime import datetime, timedelta, timezone
    ts = datetime.now(timezone.utc) - timedelta(minutes=minutes)
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def test_yfinance_news_loop_polls_even_while_the_alpaca_stream_is_up(monkeypatch):
    app, state = _app()
    app.news_connected = True
    state.news = [{"id": 1, "headline": "Benzinga story", "created_at": _minutes_ago(30)}]
    fresh = [
        {"id": "yf-a", "headline": "Benzinga Story", "created_at": _minutes_ago(30)},
        {"id": "yf-b", "headline": "Reuters story", "created_at": _minutes_ago(5)},
    ]
    monkeypatch.setattr(stream, "fetch_yfinance_news", lambda symbol: fresh)

    stream._yfinance_news_loop(["AAPL"], app, _StopAfter(1))

    assert [a["id"] for a in state.news] == ["yf-b", 1]  # repeat dropped, newest first
    assert app.agent_wake_event.is_set()
    assert "Yahoo Finance" in app.agent_wake_reason
    assert "Reuters story" in app.agent_wake_reason


def test_yfinance_news_loop_adds_old_articles_without_waking_the_agent(monkeypatch):
    app, state = _app()
    monkeypatch.setattr(stream, "fetch_yfinance_news", lambda symbol: [
        {"id": "yf-old", "headline": "Yesterday's story", "created_at": _minutes_ago(24 * 60)},
    ])

    stream._yfinance_news_loop(["AAPL"], app, _StopAfter(1))

    assert [a["id"] for a in state.news] == ["yf-old"]
    assert not app.agent_wake_event.is_set()


def test_yfinance_news_loop_survives_a_failed_poll(monkeypatch):
    app, state = _app("AAPL", "MSFT")
    calls = []

    def _fetch(symbol):
        calls.append(symbol)
        if symbol == "AAPL":
            raise RuntimeError("Too Many Requests")
        return [{"id": "yf-m", "headline": "MSFT story", "created_at": _minutes_ago(1)}]

    monkeypatch.setattr(stream, "fetch_yfinance_news", _fetch)

    stream._yfinance_news_loop(["AAPL", "MSFT"], app, _StopAfter(2))

    assert calls == ["AAPL", "MSFT", "AAPL", "MSFT"]
    assert state.news == []
    assert [a["id"] for a in app.sym("MSFT").news] == ["yf-m"]


def test_news_socket_drops_a_story_yahoo_already_delivered(monkeypatch):
    import json
    app, state = _app()
    state.news = [{"id": "yf-a", "headline": "Apple Pay arrives in India", "created_at": _minutes_ago(3)}]
    sock = stream._news_socket(["AAPL"], "k", "s", app)

    sock.ws.on_message(None, json.dumps([
        {"T": "n", "id": 9, "headline": "Apple Pay Arrives In India", "symbols": ["AAPL"],
         "created_at": _minutes_ago(3)},
    ]))
    assert [a["id"] for a in state.news] == ["yf-a"]
    assert not app.agent_wake_event.is_set()

    sock.ws.on_message(None, json.dumps([
        {"T": "n", "id": 10, "headline": "Something new", "symbols": ["AAPL"],
         "created_at": _minutes_ago(0)},
    ]))
    assert [a["id"] for a in state.news] == [10, "yf-a"]  # newest first, not appended
    assert app.agent_wake_event.is_set()


def test_fire_due_alerts_wakes_on_price_field():
    import time
    app, state = _app()
    state.last_price = 151.0
    state.recent_prices.append((time.monotonic(), 151.0))
    state.alerts = [{"symbol": "AAPL", "field": "last_price", "condition": "above", "value": 150.0}]

    stream._fire_due_alerts(state)

    assert state.alerts == []  # cleared once fired
    assert app.agent_wake_event.is_set()
    assert "last_price above 150" in app.agent_wake_reason


def test_fire_due_alerts_checks_other_symbols_alerts_too():
    """A tick on one symbol re-checks every symbol's pending alerts (the shared
    portfolio value, for instance, moves on any symbol's trade)."""
    app, aapl = _app("AAPL", "TSLA")
    tsla = app.sym("TSLA")
    tsla.day_volume = 6_000_000
    tsla.alerts = [{"symbol": "TSLA", "field": "day_volume", "condition": "above", "value": 5_000_000}]

    stream._fire_due_alerts(aapl)  # tick arrived on AAPL

    assert tsla.alerts == []
    assert app.agent_wake_event.is_set()
    assert "TSLA" in app.agent_wake_reason


def test_fire_due_alerts_wakes_on_non_price_field():
    """Alerts on continuously-updated, non-price fields (here cumulative day volume)
    fire too -- not just price levels."""
    app, state = _app()
    state.day_volume = 6_000_000
    state.alerts = [{"symbol": "AAPL", "field": "day_volume", "condition": "above", "value": 5_000_000}]

    stream._fire_due_alerts(state)

    assert state.alerts == []
    assert app.agent_wake_event.is_set()


def test_fire_due_alerts_does_not_wake_when_unmet():
    import time
    app, state = _app()
    state.last_price = 149.0
    state.recent_prices.append((time.monotonic(), 149.0))
    alert = {"symbol": "AAPL", "field": "last_price", "condition": "above", "value": 150.0}
    state.alerts = [alert]

    stream._fire_due_alerts(state)

    assert state.alerts == [alert]
    assert not app.agent_wake_event.is_set()


def test_fire_due_alerts_wakes_on_prior_price_in_window():
    """A last_price alert fires if any price within the last minute crossed the
    threshold, even if the current last_price has since reverted below it."""
    import time
    app, state = _app()
    now = time.monotonic()
    # Spike to 152 happened 30 s ago; current price is back at 148.
    state.recent_prices.append((now - 30, 152.0))
    state.recent_prices.append((now, 148.0))
    state.last_price = 148.0
    state.alerts = [{"symbol": "AAPL", "field": "last_price", "condition": "above", "value": 150.0}]

    stream._fire_due_alerts(state)

    assert state.alerts == []
    assert app.agent_wake_event.is_set()


def test_fire_due_alerts_ignores_stale_price_outside_window():
    """Prices older than 60 s do not satisfy a last_price alert."""
    import time
    app, state = _app()
    now = time.monotonic()
    # Spike happened 90 s ago -- outside the 60 s window.
    state.recent_prices.append((now - 90, 155.0))
    state.recent_prices.append((now, 148.0))
    state.last_price = 148.0
    alert = {"symbol": "AAPL", "field": "last_price", "condition": "above", "value": 150.0}
    state.alerts = [alert]

    stream._fire_due_alerts(state)

    assert state.alerts == [alert]
    assert not app.agent_wake_event.is_set()


def test_fallback_bars_loop_fires_volume_alert(monkeypatch):
    """A day_volume alert fires from the REST fallback path, not just the live stream."""
    app, state = _app()
    app.bars_connected = False
    state.alerts = [{"symbol": "AAPL", "field": "day_volume", "condition": "above", "value": 50.0}]
    bars = [{"t": "2024-01-01T14:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}]

    monkeypatch.setattr(bar_history, "fetch_bars", lambda *a, **k: bars)
    monkeypatch.setattr(stream, "fetch_trades", lambda *a, **k: [{"p": 1.6}])

    stream._fallback_bars_loop(["AAPL"], "k", "s", "iex", app, "1Min", _StopAfter(1))

    assert state.alerts == []
    assert app.agent_wake_event.is_set()


def _bar(ts: str, c: float = 1.0, v: float = 100.0) -> dict:
    return {"t": ts, "o": c, "h": c, "l": c, "c": c, "v": v}


class TestMergeMissingBars:
    def test_inserts_only_missing_timestamps_in_order(self):
        _, state = _app()
        state.bars.extend([_bar("2024-01-01T14:00:00Z"), _bar("2024-01-01T14:03:00Z")])

        added = stream.merge_missing_bars(
            state,
            [
                _bar("2024-01-01T14:00:00Z", c=9.9),  # collision: streamed bar wins
                _bar("2024-01-01T14:01:00Z"),
                _bar("2024-01-01T14:02:00Z"),
            ],
        )

        assert added == 2
        ts = [b["t"] for b in state.bars]
        assert ts == [
            "2024-01-01T14:00:00Z",
            "2024-01-01T14:01:00Z",
            "2024-01-01T14:02:00Z",
            "2024-01-01T14:03:00Z",
        ]
        assert state.bars[0]["c"] == 1.0  # not clobbered by the REST copy

    def test_treats_z_and_offset_timestamps_as_equal(self):
        _, state = _app()
        state.bars.append(_bar("2024-01-01T14:00:00+00:00"))
        added = stream.merge_missing_bars(state, [_bar("2024-01-01T14:00:00Z")])
        assert added == 0
        assert len(state.bars) == 1

    def test_empty_fetch_is_a_noop(self):
        _, state = _app()
        assert stream.merge_missing_bars(state, []) == 0

    def test_counts_only_the_bars_that_actually_fit_the_buffer(self):
        """The buffer is a ring of the newest MAX_BARS. A fetched bar older than
        everything in a full one is dropped again by the same truncation that
        bounds the ring -- and must not be reported as restored, because the
        chart still has a hole where it belongs."""
        from agent_stonks.config import MAX_BARS

        _, state = _app()
        # A full buffer of consecutive minutes, none of them missing.
        state.bars.extend(
            _bar(f"2024-01-01T{14 + i // 60:02d}:{i % 60:02d}:00Z")
            for i in range(MAX_BARS)
        )
        assert len(state.bars) == MAX_BARS

        older = [_bar("2024-01-01T13:58:00Z"), _bar("2024-01-01T13:59:00Z")]
        assert stream.merge_missing_bars(state, older) == 0
        assert "2024-01-01T13:58:00Z" not in [b["t"] for b in state.bars]

    def test_a_newer_bar_still_fits_a_full_buffer_by_ageing_one_out(self):
        """The ordinary case, and the one the count must not confuse with the
        above: the ring makes room at the old end and the bar really is added."""
        from agent_stonks.config import MAX_BARS

        _, state = _app()
        state.bars.extend(
            _bar(f"2024-01-01T{14 + i // 60:02d}:{i % 60:02d}:00Z")
            for i in range(MAX_BARS)
        )
        newest = state.bars[-1]["t"]

        added = stream.merge_missing_bars(state, [_bar("2024-01-02T09:30:00Z")])
        assert added == 1
        assert state.bars[-1]["t"] == "2024-01-02T09:30:00Z"
        assert len(state.bars) == MAX_BARS
        assert newest in [b["t"] for b in state.bars]


class TestBackfillBars:
    def test_uses_rest_and_reports_added_count(self, monkeypatch):
        _, state = _app()
        state.bars.append(_bar("2024-01-01T14:00:00Z"))
        monkeypatch.setattr(
            bar_history, "fetch_bars", lambda *a, **k: [_bar("2024-01-01T14:01:00Z")]
        )

        added, source = stream.backfill_bars("AAPL", "k", "s", "sip", state, "1Min")

        assert added == 1
        assert source == bar_history.SOURCE_LABELS["sip"]

    def test_falls_back_to_yfinance_when_rest_fails(self, monkeypatch):
        _, state = _app()

        def _boom(*a, **k):
            raise RuntimeError("REST down")

        monkeypatch.setattr(bar_history, "fetch_bars", _boom)
        seen = {}

        def _yf(symbol, interval="1m"):
            seen["interval"] = interval
            return [_bar("2024-01-01T14:00:00Z")]

        monkeypatch.setattr(bar_history, "fetch_intraday_bars", _yf)

        added, source = stream.backfill_bars("AAPL", "k", "s", "yfinance", state, "5Min")

        assert added == 1
        assert source == bar_history.SOURCE_LABELS["yfinance"]
        assert seen["interval"] == "5m"


def test_floor_ts_emits_alpaca_z_format():
    # Must match REST bar timestamps so buckets dedupe across sources.
    assert stream._floor_ts("2024-01-01T14:03:27.5Z", 5) == "2024-01-01T14:00:00Z"


def test_the_bars_socket_drops_overnight_bars():
    # Since 2026-12-06 the SIP streams 21:00-04:00 ET too; the buffer keeps the
    # 04:00-20:00 ET trading day only, as SimLab's tapes do.
    import json

    app = AppState()
    app.set_symbols(["AAPL"])
    state = app.sym("AAPL")
    sock = stream._bars_socket(["AAPL"], "k", "s", "sip", app)
    bar = {"T": "b", "S": "AAPL", "o": 1.0, "h": 1.0, "l": 1.0, "c": 1.0}
    sock.ws.on_message(None, json.dumps([
        {**bar, "t": "2026-12-08T00:59:00Z", "v": 200},  # Mon 19:59 ET
        {**bar, "t": "2026-12-08T02:30:00Z", "v": 500},  # Mon 21:30 ET
    ]))
    assert [b["t"] for b in state.bars] == ["2026-12-08T00:59:00Z"]
    assert state.day_volume == 200
