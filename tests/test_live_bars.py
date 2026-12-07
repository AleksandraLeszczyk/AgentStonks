"""The live buffer's tiered backfill: which source each bar comes from, and
which bars a later backfill may replace (`bar_history.fetch_live_bars`,
`stream_common.merge_live_bars`)."""
from datetime import datetime, timedelta, timezone

from agent_stonks import bar_history, finnhub_stream, stream, stream_common
from agent_stonks.state import AppState

# 14:00 ET on a Friday: regular session, so the settled window holds both
# regular-session and (much earlier) pre-market minutes.
NOW = datetime(2026, 9, 25, 18, 0, 30, tzinfo=timezone.utc)


def _bar(ts: str, v: float = 100.0, c: float = 1.0) -> dict:
    return {"t": ts, "o": c, "h": c, "l": c, "c": c, "v": v}


def _state():
    app = AppState()
    app.set_symbols(["AAPL"])
    return app.sym("AAPL")


def _key(ts: str) -> str:
    return bar_history.bar_key(ts)


def _minutes(start: str, end: str) -> "list[datetime]":
    """Every minute in [start, end)."""
    t, stop = bar_history.clock.parse_iso_strict(start), bar_history.clock.parse_iso_strict(end)
    out = []
    while t < stop:
        out.append(t)
        t += timedelta(minutes=1)
    return out


def _iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


class TestFetchLiveBars:
    def _patch(self, monkeypatch, base, yf, recent, calls=None, base_feed="sip_delayed"):
        calls = calls if calls is not None else {}

        def _history(symbol, timeframe, key, secret, feed, **kw):
            return base, bar_history.SOURCE_LABELS[base_feed], []

        def _yf(symbol, interval, start, end):
            calls["yf_start"], calls["yf_end"] = start, end
            calls["yf_calls"] = calls.get("yf_calls", 0) + 1
            return [b for b in yf if start <= bar_history.clock.parse_iso_strict(b["t"]) < end]

        def _recent(symbol, timeframe, start, end, key, secret, feed):
            calls["recent"] = (start, end, feed)
            return recent

        monkeypatch.setattr(bar_history, "fetch_history_bars", _history)
        monkeypatch.setattr(bar_history, "_yfinance_window", _yf)
        monkeypatch.setattr(bar_history, "_fetch_recent_bars", _recent)
        return calls

    def test_each_age_comes_from_its_own_source(self, monkeypatch):
        premarket = _bar("2026-09-25T12:00:00Z", v=437)       # 08:00 ET, SIP
        regular_sip = _bar("2026-09-25T17:00:00Z", v=59805)   # 13:00 ET, SIP
        young_iex = _bar("2026-09-25T17:55:00Z", v=160)       # 5 min old, IEX
        calls = self._patch(
            monkeypatch,
            base=[premarket, regular_sip],
            yf=[_bar("2026-09-25T17:00:00Z", v=59813)],
            recent=[young_iex],
        )

        live = bar_history.fetch_live_bars("AAPL", "1Min", "k", "s", "sip_delayed", now=NOW)

        by_t = {_key(b["t"]): b for b in live.bars}
        assert by_t[_key(premarket["t"])]["v"] == 437
        assert by_t[_key(regular_sip["t"])]["v"] == 59805    # SIP, not yfinance
        assert by_t[_key(young_iex["t"])]["v"] == 160
        assert live.provisional == {_key(young_iex["t"])}
        # The SIP bars are settled: they may replace a streamed candle.
        assert live.settled == {_key(premarket["t"]), _key(regular_sip["t"])}
        # Each bar records the tape it came off.
        assert by_t[_key(premarket["t"])]["src"] == "sip"
        assert by_t[_key(regular_sip["t"])]["src"] == "sip"
        assert by_t[_key(young_iex["t"])]["src"] == "iex"
        assert "src" not in young_iex  # the fetchers' own (cached) bars are untouched
        # The young window stops short of the minute in progress, on IEX.
        start, end, feed = calls["recent"]
        assert end == datetime(2026, 9, 25, 18, 0, tzinfo=timezone.utc)
        assert feed == "iex"

    def test_without_sip_yfinance_serves_the_settled_regular_session(self, monkeypatch):
        premarket_iex = _bar("2026-09-25T12:00:00Z", v=20)
        regular_iex = _bar("2026-09-25T17:00:00Z", v=2200)
        calls = self._patch(
            monkeypatch,
            base=[premarket_iex, regular_iex],
            yf=[_bar("2026-09-25T17:00:00Z", v=59813), _bar("2026-09-25T12:00:00Z", v=0)],
            recent=[],
            base_feed="iex",
        )

        live = bar_history.fetch_live_bars("AAPL", "1Min", "k", "s", "iex", now=NOW)

        by_t = {_key(b["t"]): b for b in live.bars}
        assert by_t[_key(regular_iex["t"])]["v"] == 59813
        assert by_t[_key(regular_iex["t"])]["src"] == "yfinance"
        assert by_t[_key(premarket_iex["t"])]["v"] == 20     # yfinance's 0 never used
        assert live.provisional == {_key(premarket_iex["t"])}
        assert live.settled == {_key(regular_iex["t"])}
        # One download up to the bar in progress serves both yfinance jobs.
        assert calls["yf_end"] == datetime(2026, 9, 25, 18, 0, tzinfo=timezone.utc)
        assert calls["yf_calls"] == 1

    def test_minutes_alpaca_lost_come_from_yfinance(self, monkeypatch):
        # 2026-10-15: no SIP or IEX bar at all from 12:57 to 14:10 ET. Here SIP
        # lacks 12:57-13:10 ET and IEX 13:50-13:52 ET, at 14:00:30 ET.
        sip = [
            _bar(_iso(t), v=50000)
            for t in _minutes("2026-09-25T16:00:00Z", "2026-09-25T17:46:00Z")
            if not "2026-09-25T16:57:00Z" <= _iso(t) <= "2026-09-25T17:10:00Z"
        ]
        iex = [
            _bar(_iso(t), v=1500)
            for t in _minutes("2026-09-25T17:46:00Z", "2026-09-25T18:00:00Z")
            if not "2026-09-25T17:50:00Z" <= _iso(t) <= "2026-09-25T17:52:00Z"
        ]
        yf = [_bar(_iso(t), v=7) for t in _minutes("2026-09-25T13:30:00Z", "2026-09-25T18:00:00Z")]
        calls = self._patch(monkeypatch, base=sip, yf=yf, recent=iex)

        live = bar_history.fetch_live_bars("AAPL", "1Min", "k", "s", "sip_delayed", now=NOW)

        by_t = {_key(b["t"]): b for b in live.bars}
        lost = {_key(_iso(t)) for t in _minutes("2026-09-25T16:57:00Z", "2026-09-25T17:11:00Z")}
        young_lost = {_key(_iso(t)) for t in _minutes("2026-09-25T17:50:00Z", "2026-09-25T17:53:00Z")}
        assert {k for k, b in by_t.items() if b["src"] == "yfinance"} == lost | young_lost
        assert all(by_t[k]["v"] == 7 for k in lost | young_lost)
        # Every other minute keeps its Alpaca bar.
        assert by_t[_key("2026-09-25T16:56:00Z")]["src"] == "sip"
        assert by_t[_key("2026-09-25T17:49:00Z")]["src"] == "iex"
        # Old enough: settled, so it replaces a streamed candle. The young
        # ones are provisional, so the SIP bar replaces them once it settles.
        assert lost <= live.settled
        assert young_lost <= live.provisional
        assert not young_lost & live.settled
        # Downloaded from the first hole, up to the bar in progress.
        assert calls["yf_start"] == datetime(2026, 9, 25, 16, 57, tzinfo=timezone.utc)
        assert calls["yf_end"] == datetime(2026, 9, 25, 18, 0, tzinfo=timezone.utc)
        assert "where Alpaca had no bar" in live.source

    def test_complete_alpaca_bars_never_ask_yfinance(self, monkeypatch):
        iex = [_bar(_iso(t)) for t in _minutes("2026-09-25T17:46:00Z", "2026-09-25T18:00:00Z")]
        # Pre-market minutes without a trade are not holes.
        premarket = [_bar("2026-09-25T12:00:00Z"), _bar("2026-09-25T12:07:00Z")]
        session = [_bar(_iso(t)) for t in _minutes("2026-09-25T13:30:00Z", "2026-09-25T17:46:00Z")]
        calls = self._patch(monkeypatch, base=premarket + session, yf=[], recent=iex)
        bar_history.fetch_live_bars("AAPL", "1Min", "k", "s", "sip_delayed", now=NOW)
        assert "yf_calls" not in calls

        # Nor is the morning before the oldest bar `limit` let through.
        calls = self._patch(monkeypatch, base=session[90:], yf=[], recent=iex)
        bar_history.fetch_live_bars("AAPL", "1Min", "k", "s", "sip_delayed", now=NOW)
        assert "yf_calls" not in calls

    def test_hour_bars_are_never_filled_from_yfinance(self, monkeypatch):
        # yfinance's hours start at :30, Alpaca's on the hour.
        calls = self._patch(
            monkeypatch, base=[_bar("2026-09-25T13:00:00Z")], yf=[], recent=[]
        )

        bar_history.fetch_live_bars("AAPL", "1Hour", "k", "s", "sip_delayed", now=NOW)

        assert "yf_calls" not in calls

    def test_a_bar_still_in_progress_is_not_settled(self, monkeypatch):
        # 15Min at 14:00:30 ET: the 13:30 ET bar ended 13:45, before the
        # 13:45:30 cut; the 13:45 bar started before the cut but runs to 14:00.
        done = _bar("2026-09-25T17:30:00Z", v=900000)
        running = _bar("2026-09-25T17:45:00Z", v=400000)
        self._patch(monkeypatch, base=[done, running], yf=[], recent=[])

        live = bar_history.fetch_live_bars("AAPL", "15Min", "k", "s", "sip_delayed", now=NOW)

        assert live.settled == {_key(done["t"])}

    def test_the_resolved_feed_never_supplies_young_bars(self, monkeypatch):
        young = _bar("2026-09-25T17:58:00Z", v=99999)
        self._patch(monkeypatch, base=[young], yf=[], recent=[])

        live = bar_history.fetch_live_bars("AAPL", "1Min", "k", "s", "sip_delayed", now=NOW)

        assert live.bars == []

    def test_a_realtime_sip_key_serves_the_young_window_as_settled(self, monkeypatch):
        young = _bar("2026-09-25T17:55:00Z", v=27000)
        calls = self._patch(monkeypatch, base=[], yf=[], recent=[young])

        live = bar_history.fetch_live_bars("AAPL", "1Min", "k", "s", "sip", now=NOW)

        assert calls["recent"][2] == "sip"
        assert live.provisional == set()

    def test_raises_only_when_nothing_answered(self, monkeypatch):
        def _boom(*a, **k):
            raise RuntimeError("down")

        monkeypatch.setattr(bar_history, "fetch_history_bars", _boom)
        monkeypatch.setattr(bar_history, "_yfinance_window", _boom)
        monkeypatch.setattr(bar_history, "_fetch_recent_bars", _boom)
        try:
            bar_history.fetch_live_bars("AAPL", "1Min", "k", "s", "sip_delayed", now=NOW)
        except RuntimeError:
            return
        raise AssertionError("expected RuntimeError")


    # Since 2026-12-06 the SIP carries 21:00-04:00 ET (23/5). SimLab and every
    # model work in 04:00-20:00 ET, so the buffer must not hold the rest.
    def test_overnight_bars_never_reach_the_buffer(self, monkeypatch):
        now = datetime(2026, 12, 7, 15, 0, 30, tzinfo=timezone.utc)  # Mon 10:00 ET
        overnight = [_bar(_iso(t)) for t in _minutes("2026-12-07T02:00:00Z", "2026-12-07T09:00:00Z")]
        day = [_bar(_iso(t)) for t in _minutes("2026-12-07T09:00:00Z", "2026-12-07T14:45:00Z")]
        self._patch(monkeypatch, overnight + day, yf=[], recent=[])
        live = bar_history.fetch_live_bars("AAPL", "1Min", "k", "s", "sip_delayed", now=now)
        assert [b["t"] for b in live.bars] == [b["t"] for b in day]

    def test_a_young_overnight_bar_is_dropped_too(self, monkeypatch):
        now = datetime(2026, 12, 8, 3, 0, 30, tzinfo=timezone.utc)  # Mon 22:00 ET
        after_hours = [_bar(_iso(t)) for t in _minutes("2026-12-08T00:00:00Z", "2026-12-08T01:00:00Z")]
        self._patch(monkeypatch, after_hours, yf=[], recent=[_bar("2026-12-08T02:50:00Z")])
        live = bar_history.fetch_live_bars("AAPL", "1Min", "k", "s", "sip", now=now)
        assert [b["t"] for b in live.bars] == [b["t"] for b in after_hours]

    def test_asks_past_the_overnight_so_the_buffer_still_fills(self, monkeypatch):
        # A night's worth of minutes more than the buffer holds: once they are
        # dropped, `limit` trading-day bars are left, as before 2026-12-06.
        seen = {}

        def _history(symbol, timeframe, key, secret, feed, **kw):
            seen[timeframe] = kw["limit"]
            return [], bar_history.SOURCE_LABELS["sip_delayed"], []

        monkeypatch.setattr(bar_history, "fetch_history_bars", _history)
        monkeypatch.setattr(bar_history, "_fetch_recent_bars", lambda *a, **k: [])
        for timeframe in ("1Min", "5Min", "1Day"):
            bar_history.fetch_live_bars("AAPL", timeframe, "k", "s", "sip_delayed", limit=420, now=NOW)
        assert seen == {"1Min": 420 + 480, "5Min": 420 + 96, "1Day": 420}

    def test_daily_bars_are_kept_whole(self, monkeypatch):
        # Alpaca stamps a daily bar at midnight ET, outside the trading day's clock.
        daily = [_bar("2026-12-04T05:00:00Z"), _bar("2026-12-07T05:00:00Z")]
        self._patch(monkeypatch, daily, yf=[], recent=[])
        now = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)
        live = bar_history.fetch_live_bars("AAPL", "1Day", "k", "s", "sip_delayed", now=now)
        assert [b["t"] for b in live.bars] == [b["t"] for b in daily]


class TestMergeLiveBars:
    def test_settled_bar_replaces_a_provisional_one(self):
        state = _state()
        state.bars.append(_bar("2026-09-25T17:40:00Z", v=1000))
        state.provisional_bar_keys.add(_key("2026-09-25T17:40:00Z"))

        added, replaced = stream_common.merge_live_bars(
            state, [_bar("2026-09-25T17:40:00Z", v=30000)], set()
        )

        assert (added, replaced) == (0, 1)
        assert state.bars[0]["v"] == 30000
        assert state.provisional_bar_keys == set()

    def test_young_streamed_bars_are_never_replaced(self):
        state = _state()
        state.bars.append({**_bar("2026-09-25T17:55:00Z", v=25000), "src": "finnhub"})

        added, replaced = stream_common.merge_live_bars(
            state, [{**_bar("2026-09-25T17:55:00Z", v=30000), "src": "sip"}], set()
        )

        assert (added, replaced) == (0, 0)
        assert state.bars[0]["v"] == 25000

    def test_a_settled_sip_bar_replaces_an_older_streamed_one(self):
        state = _state()
        state.bars.append({**_bar("2026-09-25T17:40:00Z", v=2500), "src": "finnhub"})
        state.bars.append(_bar("2026-09-25T17:41:00Z", v=2600))  # untagged, also replaced

        added, replaced = stream_common.merge_live_bars(
            state,
            [{**_bar("2026-09-25T17:40:00Z", v=30000), "src": "sip"},
             {**_bar("2026-09-25T17:41:00Z", v=31000), "src": "sip"}],
            set(),
            {_key("2026-09-25T17:40:00Z"), _key("2026-09-25T17:41:00Z")},
        )

        assert (added, replaced) == (0, 2)
        assert [(b["v"], b["src"]) for b in state.bars] == [(30000, "sip"), (31000, "sip")]

    def test_sip_replaces_yfinance_and_never_the_other_way(self):
        state = _state()
        state.bars.append({**_bar("2026-09-25T17:00:00Z", v=59813), "src": "yfinance"})
        state.bars.append({**_bar("2026-09-25T17:01:00Z", v=50000), "src": "sip"})
        settled = {_key("2026-09-25T17:00:00Z"), _key("2026-09-25T17:01:00Z")}

        added, replaced = stream_common.merge_live_bars(
            state,
            [{**_bar("2026-09-25T17:00:00Z", v=59805), "src": "sip"},
             {**_bar("2026-09-25T17:01:00Z", v=50500), "src": "yfinance"}],
            set(),
            settled,
        )

        assert (added, replaced) == (0, 1)
        assert [(b["v"], b["src"]) for b in state.bars] == [(59805, "sip"), (50000, "sip")]

    def test_iex_never_replaces_anything(self):
        state = _state()
        state.bars.append(_bar("2026-09-25T17:40:00Z", v=900))
        state.provisional_bar_keys.add(_key("2026-09-25T17:40:00Z"))

        added, replaced = stream_common.merge_live_bars(
            state,
            [_bar("2026-09-25T17:40:00Z", v=800)],
            {_key("2026-09-25T17:40:00Z")},
        )

        assert (added, replaced) == (0, 0)
        assert state.bars[0]["v"] == 900

    def test_iex_fills_a_gap_and_is_remembered_as_provisional(self):
        state = _state()
        state.bars.append(_bar("2026-09-25T17:40:00Z"))

        added, _ = stream_common.merge_live_bars(
            state,
            [_bar("2026-09-25T17:55:00Z", v=160)],
            {_key("2026-09-25T17:55:00Z")},
        )

        assert added == 1
        assert [b["t"] for b in state.bars] == ["2026-09-25T17:40:00Z", "2026-09-25T17:55:00Z"]
        assert state.provisional_bar_keys == {_key("2026-09-25T17:55:00Z")}


class TestStopStartEdges:
    def test_restart_flags_the_minute_the_stop_cut_short(self):
        state = _state()
        state.bars.extend([_bar("2026-09-25T17:39:00Z"), _bar("2026-09-25T17:40:00Z", v=12)])

        stream_common.reset_symbol_for_new_stream(state)

        assert state.provisional_bar_keys == {_key("2026-09-25T17:40:00Z")}

    def test_finnhubs_first_candle_is_provisional_and_later_ones_are_not(self):
        state = _state()
        builder = finnhub_stream.CandleBuilder(state, 1)

        builder.add_trade(1.0, 10, "2026-09-25T17:50:40Z")
        builder.add_trade(1.0, 10, "2026-09-25T17:51:05Z")

        assert state.provisional_bar_keys == {_key("2026-09-25T17:50:00Z")}

    def test_backfill_after_restart_settles_old_bars_and_fills_the_gap(self, monkeypatch):
        state = _state()
        streamed = {**_bar("2026-09-25T17:00:00Z", v=2000), "src": "finnhub"}
        cut_short = {**_bar("2026-09-25T17:01:00Z", v=500), "src": "finnhub"}
        young = {**_bar("2026-09-25T17:55:00Z", v=1800), "src": "finnhub"}
        state.bars.extend([streamed, cut_short, young])
        stream_common.reset_symbol_for_new_stream(state)  # flags `young`, the newest

        def _history(*a, **k):
            return (
                [_bar("2026-09-25T17:00:00Z", v=59000), _bar("2026-09-25T17:01:00Z", v=44000),
                 _bar("2026-09-25T17:02:00Z", v=53000)],
                bar_history.SOURCE_LABELS["sip_delayed"],
                [],
            )

        monkeypatch.setattr(bar_history, "fetch_history_bars", _history)
        monkeypatch.setattr(bar_history, "datetime", _FrozenDatetime)

        changed, _source = stream.backfill_bars("AAPL", "k", "s", "sip_delayed", state, "1Min")

        # 17:00 and 17:01 settled to SIP, 17:02 added; the young candle stays,
        # still provisional until IEX or SIP serves its minute.
        assert changed == 3
        assert [(b["v"], b["src"]) for b in state.bars] == [
            (59000, "sip"), (44000, "sip"), (53000, "sip"), (1800, "finnhub"),
        ]
        assert state.provisional_bar_keys == {_key("2026-09-25T17:55:00Z")}


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


class TestWeekMinuteBars:
    """`fetch_week_minute_bars`: a week of one feed's minutes, once a day."""

    def _patch(self, monkeypatch, result):
        calls = []

        def _range(symbol, timeframe, start, end, key, secret, feed):
            calls.append((symbol, feed, start, end))
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(bar_history, "fetch_bars_range", _range)
        monkeypatch.setattr(bar_history, "_week_minute_cache", {})
        return calls

    def test_fetched_once_per_feed_per_day(self, monkeypatch):
        calls = self._patch(monkeypatch, [_bar("2026-09-24T14:00:00Z")])
        for _ in range(3):
            assert len(bar_history.fetch_week_minute_bars("AAPL", "iex", "k", "s", 12, now=NOW)) == 1
        bar_history.fetch_week_minute_bars("AAPL", "sip", "k", "s", 12, now=NOW)
        assert [c[1] for c in calls] == ["iex", "sip"]
        # Ends SIP_DELAY_MIN back, which delayed SIP allows.
        assert calls[0][3] == NOW - timedelta(minutes=bar_history.SIP_DELAY_MIN)

    def test_a_refusal_is_not_retried_every_rerun(self, monkeypatch):
        calls = self._patch(monkeypatch, RuntimeError("403"))
        assert bar_history.fetch_week_minute_bars("AAPL", "sip", "k", "s", 12, now=NOW) == []
        assert bar_history.fetch_week_minute_bars("AAPL", "sip", "k", "s", 12, now=NOW) == []
        assert len(calls) == 1

    def test_no_key_no_request(self, monkeypatch):
        calls = self._patch(monkeypatch, [])
        assert bar_history.fetch_week_minute_bars("AAPL", "sip", "", "", 12, now=NOW) == []
        assert not calls
