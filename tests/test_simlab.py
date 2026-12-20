"""Tests for the SimLab simulation suite (clock, store, market, engine, scores)."""
import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from agent_stonks import minute_momentum

from agent_stonks import apple_models, apple_trader, clock, trading_costs
from agent_stonks.agent import MOMENTUM_SYSTEM_PROMPT
from agent_stonks.apple_trader import (
    APPLE_TRADER_KEY,
    RULE_PROVIDER,
    AppleTraderConfig,
    config_signature,
)
from simlab import app as sim_app
from simlab import data as sim_data
from simlab import prompts as sim_prompts
from simlab import results as sim_results
from ml_lab import tuning as sim_tuning
from simlab.engine import SimulationConfig, SimulationEngine
from simlab.judge import _entry_context, _first_exit_after, _non_trading_context
from simlab.market import SimMarket, parse_ts
from simlab.patches import simulation_context
from simlab.rule_agents import RULE_AGENTS, rule_agent

DAY = date(2026, 6, 15)  # a Monday
OPEN_UTC = datetime(2026, 6, 15, 13, 30, tzinfo=timezone.utc)  # 09:30 EDT


def _bar(ts: datetime, close: float, volume: float = 1000.0) -> dict:
    return {
        "t": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "o": close - 0.05,
        "h": close + 0.1,
        "l": close - 0.1,
        "c": close,
        "v": volume,
    }


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """Point the SimLab store at a temp dir and populate one synthetic day:
    60 minute bars ramping 100.0 -> 105.9, plus 30 prior daily bars."""
    monkeypatch.setattr(sim_data, "STORE_DIR", tmp_path / "store")
    monkeypatch.setattr(sim_data, "MANIFEST_PATH", tmp_path / "datasets.json")
    minute_bars = [
        _bar(OPEN_UTC + timedelta(minutes=i), 100.0 + 0.1 * i) for i in range(60)
    ]
    sim_data._write_gz(sim_data.bars_path("TEST", DAY), minute_bars)
    daily = [
        _bar(datetime(2026, 6, 15, tzinfo=timezone.utc) - timedelta(days=i), 99.0)
        for i in range(30, 0, -1)
    ]
    sim_data._write_gz(sim_data.daily_path("TEST"), {
        "symbol": "TEST", "start": "2026-05-16", "end": "2026-06-15", "bars": daily,
    })
    return tmp_path


class TestClock:
    def test_pin_and_clear(self):
        pinned = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)
        try:
            clock.set_simulated(pinned)
            assert clock.now() == pinned
            assert clock.monotonic() == pinned.timestamp()
            assert clock.is_simulated()
        finally:
            clock.clear()
        assert not clock.is_simulated()
        assert abs((clock.now() - datetime.now(timezone.utc)).total_seconds()) < 5

    def test_rejects_naive_datetime(self):
        with pytest.raises(ValueError):
            clock.set_simulated(datetime(2026, 6, 15, 14, 0))


class TestMarket:
    def test_a_symbol_the_dataset_does_not_carry_reads_as_empty(self, store):
        """Not `KeyError` -- the contract `simlab.patches` claims to honour.

        Every live fetch these stand in for returns `[]`/`None` when a symbol
        cannot be had, so a model reading a *second* symbol for context (a
        market index for a relative-strength or beta feature, say) must see the
        same thing in a replay as it would live, and refuse in its own words.

        Before this, such a read raised a bare ``'SPY'`` out of the middle of
        the day loop and ended the whole simulation with "partial results
        below" instead of standing the session down. A symbol the run actually
        trades is caught much earlier, when the experiment is queued
        (`app.missing_rule_symbols`), so nothing real is swallowed here.
        """
        market = SimMarket(["TEST"], [DAY])
        t = OPEN_UTC + timedelta(minutes=10)
        assert market.completed_bars("SPY", t) == []
        assert market.daily_bars_at("SPY", t) == []
        assert market.completed_daily_bars("SPY", t) == []
        assert market.bars_window("SPY", t, t + timedelta(minutes=5)) == []
        assert market.news_at("SPY", t) == []
        assert market.fresh_news("SPY", t - timedelta(minutes=5), t) == []
        assert market.price_at("SPY", t) is None
        assert market.session_open_price("SPY", t) is None
        assert market.prev_close("SPY", t) is None
        # ...and the symbol it does carry is unaffected.
        assert market.completed_bars("TEST", t)

    def test_completed_bars_respect_bar_completion(self, store):
        market = SimMarket(["TEST"], [DAY])
        # At 13:31:00 exactly bar 0 (13:30) has completed; bar 1 has not.
        t = OPEN_UTC + timedelta(minutes=1)
        bars = market.completed_bars("TEST", t)
        assert len(bars) == 1
        assert market.price_at("TEST", t) == 100.0

    def test_daily_bars_include_partial_today(self, store):
        market = SimMarket(["TEST"], [DAY])
        t = OPEN_UTC + timedelta(minutes=10)
        daily = market.daily_bars_at("TEST", t)
        assert daily[-1]["t"].startswith("2026-06-15")
        assert daily[-1]["c"] == pytest.approx(100.9)  # close of bar 9
        assert market.prev_close("TEST", t) == 99.0

    def test_step_times_cover_every_bar(self, store):
        market = SimMarket(["TEST"], [DAY])
        steps = market.step_times(DAY)
        assert len(steps) == 60
        assert steps[0] == OPEN_UTC + timedelta(minutes=1)

    def test_completed_daily_bars_stop_before_today(self, store):
        """The stricter daily view, for callers that must never be able to
        reach the simulated day's outcome. `daily_bars_at` appends a partial
        row for today; this one appends nothing."""
        market = SimMarket(["TEST"], [DAY])
        t = OPEN_UTC + timedelta(minutes=10)
        bars = market.completed_daily_bars("TEST", t)
        assert all(str(b["t"])[:10] < "2026-06-15" for b in bars)
        assert len(bars) == len(market.daily_bars_at("TEST", t)) - 1

    def test_the_session_open_is_available_and_the_rest_of_that_row_is_not(self, store):
        """The 9:30 auction print is fixed at the open, so reading it during
        the simulated day is point-in-time honest -- unlike the high, low and
        close of the same stored row, which are the day's outcome."""
        stored = sim_data._read_gz(sim_data.daily_path("TEST"))
        stored["bars"].append(_bar(datetime(2026, 6, 15, tzinfo=timezone.utc), 123.0))
        sim_data._write_gz(sim_data.daily_path("TEST"), stored)
        market = SimMarket(["TEST"], [DAY])

        opening = market.session_open_price("TEST", OPEN_UTC + timedelta(minutes=10))
        assert opening == pytest.approx(122.95)  # `_bar` sets o = close - 0.05
        assert all(
            str(b["t"])[:10] != "2026-06-15"
            for b in market.completed_daily_bars("TEST", OPEN_UTC + timedelta(minutes=10))
        )

    def test_no_session_open_before_the_bell(self, store):
        """Otherwise a pre-market cycle could read the auction that has not
        happened yet."""
        stored = sim_data._read_gz(sim_data.daily_path("TEST"))
        stored["bars"].append(_bar(datetime(2026, 6, 15, tzinfo=timezone.utc), 123.0))
        sim_data._write_gz(sim_data.daily_path("TEST"), stored)
        market = SimMarket(["TEST"], [DAY])
        assert market.session_open_price("TEST", OPEN_UTC - timedelta(minutes=5)) is None


class TestMinuteMoveInReplay:
    """`abs_mean_minute_momentum` for a replayed day: the live measure, taken
    from the stored sessions of the week before it."""

    FRIDAY = date(2026, 6, 12)

    def _store_friday(self, moves=(0.2, -0.2)):
        """A session whose minutes alternate the given moves, plus one
        pre-market bar far away that must not count."""
        open_utc = OPEN_UTC - timedelta(days=3)
        close, bars = 100.0, [_bar(open_utc - timedelta(minutes=30), 150.0)]
        for i in range(40):
            bars.append(_bar(open_utc + timedelta(minutes=i), close))
            close += moves[i % len(moves)]
        sim_data._write_gz(sim_data.bars_path("TEST", self.FRIDAY), bars)

    def test_measured_from_the_week_before(self, store):
        self._store_friday()
        market = SimMarket(["TEST"], [DAY])
        value = market.abs_mean_minute_momentum("TEST", OPEN_UTC + timedelta(minutes=30))
        assert value == pytest.approx(0.2)

    def test_unknown_without_a_stored_week(self, store):
        market = SimMarket(["TEST"], [DAY])
        assert market.abs_mean_minute_momentum("TEST", OPEN_UTC) is None

    def test_the_replayed_day_itself_never_counts(self, store):
        # DAY's own ramp moves 0.1 a minute; only Friday's 0.3 is last week.
        self._store_friday(moves=(0.3,))
        market = SimMarket(["TEST"], [DAY])
        assert market.abs_mean_minute_momentum("TEST", OPEN_UTC) == pytest.approx(0.3)

    def test_the_engine_hands_it_to_the_symbol_state(self, store):
        self._store_friday()
        market = SimMarket(["TEST"], [DAY])
        engine = SimulationEngine(market, SimulationConfig(
            personality="momentum", provider="openai", model="m", api_key="",
            symbols=["TEST"], days=[DAY],
        ))
        try:
            engine._apply_step(OPEN_UTC + timedelta(minutes=5))
        finally:
            clock.clear()
        assert engine.app.sym("TEST").abs_mean_minute_momentum == pytest.approx(0.2)

    def test_a_tuning_replay_reads_the_week_before(self, store):
        paths = sim_tuning._replay_inputs(
            AppleTraderConfig(model_key="highlow"), [DAY.isoformat()], sim_data.DEFAULT_FEED,
        )
        assert sim_data.stored_bars_path("AAPL", self.FRIDAY, sim_data.DEFAULT_FEED) in paths


def _store_live_day(day: date = DAY, minutes: int = 60, iex_gap=(20,), sip_gap=(40,)):
    """One session on both of the `live` feed's tapes: SIP at volume 1000, IEX a
    cent higher at volume 40 (one venue's share), each missing the minutes given."""
    open_utc = OPEN_UTC + timedelta(days=(day - DAY).days)
    sip = [_bar(open_utc + timedelta(minutes=i), 100.0 + 0.1 * i) for i in range(minutes) if i not in sip_gap]
    iex = [_bar(open_utc + timedelta(minutes=i), 100.01 + 0.1 * i, volume=40.0)
           for i in range(minutes) if i not in iex_gap]
    sim_data._write_gz(sim_data.bars_path("TEST", day, "sip"), sip)
    sim_data._write_gz(sim_data.bars_path("TEST", day, "iex"), iex)


class TestLiveFeed:
    """The `live` feed replays the live app's tiers: a bar that ended 15 or more
    minutes before the simulated moment is SIP's, a younger one IEX's."""

    def _tape(self, bars):
        return ["iex" if b["v"] == 40.0 else "sip" for b in bars]

    def test_the_newest_fifteen_minutes_are_iex_and_the_rest_sip(self, store):
        _store_live_day()
        market = SimMarket(["TEST"], [DAY], sim_data.LIVE_FEED)
        t = OPEN_UTC + timedelta(minutes=35)  # bars 0..34 completed
        bars = market.completed_bars("TEST", t)
        assert len(bars) == 35
        # Bars 0-19 ended by 13:50, 15+ minutes before 14:05: settled.
        assert self._tape(bars[:20]) == ["sip"] * 20
        # 20 has no IEX bar: SIP's stands in, as live fills the hole.
        assert self._tape(bars[20:]) == ["sip"] + ["iex"] * 14
        assert market.price_at("TEST", t) == pytest.approx(100.01 + 0.1 * 34)

    def test_a_bar_turns_sip_when_it_is_fifteen_minutes_old(self, store):
        _store_live_day()
        market = SimMarket(["TEST"], [DAY], sim_data.LIVE_FEED)
        # Bar 0 ended 13:31; at 13:45 it is 14 minutes old, at 13:46 fifteen.
        assert self._tape(market.completed_bars("TEST", OPEN_UTC + timedelta(minutes=15)))[0] == "iex"
        assert self._tape(market.completed_bars("TEST", OPEN_UTC + timedelta(minutes=16)))[0] == "sip"

    def test_a_minute_sip_lacks_keeps_its_iex_bar_once_settled(self, store):
        _store_live_day()
        market = SimMarket(["TEST"], [DAY], sim_data.LIVE_FEED)
        bars = market.completed_bars("TEST", OPEN_UTC + timedelta(minutes=60))
        assert len(bars) == 60
        assert self._tape(bars)[40] == "iex"

    def test_whole_day_reads_stay_on_the_settled_tape(self, store):
        """The day's running volume and range, the volume tools and the charts
        read `minute_bars`: SIP, the tape the day ends up on."""
        _store_live_day()
        market = SimMarket(["TEST"], [DAY], sim_data.LIVE_FEED)
        assert market.day_volume("TEST", OPEN_UTC + timedelta(minutes=60)) == pytest.approx(59 * 1000.0 + 40.0)
        assert sim_data.load_day_bars("TEST", DAY, sim_data.LIVE_FEED) == sim_data.load_day_bars("TEST", DAY, "sip")
        # ...and the daily history is yfinance's, as the live models read it.
        assert market.series["TEST"].daily_bars == sim_data.load_daily_bars("TEST", "yfinance")

    def test_the_engine_buffer_is_the_live_view_at_every_step(self, store):
        _store_live_day()
        market = SimMarket(["TEST"], [DAY], sim_data.LIVE_FEED)
        engine = SimulationEngine(market, SimulationConfig(
            personality="momentum", provider="openai", model="m", api_key="",
            symbols=["TEST"], days=[DAY], feed=sim_data.LIVE_FEED,
        ))
        ss = engine.app.sym("TEST")
        try:
            for t in market.step_times(DAY):
                engine._apply_step(t)
                assert list(ss.bars) == market.completed_bars("TEST", t)
                assert ss.previous_minute_close == market.price_at("TEST", t)
        finally:
            clock.clear()

    def _engine_at(self, t):
        market = SimMarket(["TEST"], [DAY], sim_data.LIVE_FEED)
        engine = SimulationEngine(market, SimulationConfig(
            personality="momentum", provider="openai", model="m", api_key="",
            symbols=["TEST"], days=[DAY], feed=sim_data.LIVE_FEED,
        ))
        for step in market.step_times(DAY):
            if step <= t:
                engine._apply_step(step)
        return market, engine

    def test_orders_fill_at_sips_price_while_the_agent_sees_iexs(self, store):
        """The agent and its models read the young IEX bar; the market an order
        meets is the whole tape, so the fill is SIP's close of that minute."""
        _store_live_day()
        t = OPEN_UTC + timedelta(minutes=35)
        try:
            market, engine = self._engine_at(t)
            assert engine.app.sym("TEST").last_price == pytest.approx(100.01 + 0.1 * 34)
            assert market.fill_price("TEST", t) == pytest.approx(100.0 + 0.1 * 34)
            decision = engine.tracker.record_trade("TEST", "buy", 10, "test", "k", "s")
        finally:
            clock.clear()
        assert decision.status == "filled"
        assert decision.price == pytest.approx(100.0 + 0.1 * 34)

    def test_a_limit_is_held_against_the_fill_price(self, store):
        """A buy limited between SIP's close and IEX's fills: the order meets
        SIP's price, which is under it, not the IEX close the agent saw."""
        _store_live_day()
        t = OPEN_UTC + timedelta(minutes=35)
        sip_close = 100.0 + 0.1 * 34
        try:
            _, engine = self._engine_at(t)
            decision = engine.tracker.record_trade(
                "TEST", "buy", 10, "test", "k", "s", limit_price=sip_close + 0.005
            )
        finally:
            clock.clear()
        assert decision.status == "filled" and not decision.limit_missed

    def test_the_equity_curve_is_valued_at_the_fill_price(self, store):
        _store_live_day()
        t = OPEN_UTC + timedelta(minutes=35)
        try:
            market, engine = self._engine_at(t)
            engine.tracker.record_trade("TEST", "buy", 10, "test", "k", "s")
            later = t + timedelta(minutes=5)
            engine._apply_step(later)
        finally:
            clock.clear()
        cash = engine.tracker.snapshot()["cash"]
        assert engine.equity[-1]["value"] == pytest.approx(cash + 10 * market.fill_price("TEST", later))
        # ...while the agent's own mark is on the prices it sees.
        assert engine.app.portfolio_value == pytest.approx(cash + 10 * market.price_at("TEST", later))

    def test_on_a_single_tape_feed_the_fill_price_is_the_tape_price(self, store):
        market = SimMarket(["TEST"], [DAY])
        for t in [OPEN_UTC, *market.step_times(DAY)]:
            assert market.fill_price("TEST", t) == market.price_at("TEST", t)

    def test_a_single_tape_feed_reads_as_before(self, store):
        market = SimMarket(["TEST"], [DAY])
        series = market.series["TEST"]
        assert series.settle_after is None and series.recent_bars == []
        t = OPEN_UTC + timedelta(minutes=30)
        assert market.completed_bars("TEST", t) == series.minute_bars[:30]

    def test_a_live_dataset_downloads_both_tapes_and_yfinance_daily(self, store, monkeypatch):
        minute_calls, daily_calls = [], []

        def fake_minute(symbol, day, key="", secret="", feed=sim_data.DEFAULT_FEED):
            minute_calls.append((day, feed))
            return _session(day, 30)

        def fake_daily(symbol, start, end, key="", secret="", feed=sim_data.DEFAULT_FEED):
            daily_calls.append(feed)
            return [_bar(OPEN_UTC, 99.0)]

        monkeypatch.setattr(sim_data, "fetch_minute_bars_day", fake_minute)
        monkeypatch.setattr(sim_data, "fetch_daily_bars_range", fake_daily)
        monkeypatch.setattr(sim_data, "fetch_news_day", lambda *a, **k: [])
        monkeypatch.setattr(
            sim_data, "fetch_market_indicator_closes",
            lambda *a, **k: {"spy": [], "vix": [], "vix3m": []},
        )
        day = date(2026, 6, 16)

        ds = sim_data.create_dataset("lv", ["NEW"], day, day, "k", "s", feed=sim_data.LIVE_FEED)

        assert ds.feed == "live" and ds.days == ["2026-06-16"]
        assert daily_calls == ["yfinance"]
        # The week before on the settled tape only (what the minute-move
        # measure reads), then the session on both tapes.
        before = minute_momentum.prior_week_days(day)
        assert minute_calls == [*((d, "sip") for d in before), (day, "sip"), (day, "iex")]
        assert sim_data.coverage(["NEW"], day, day, sim_data.LIVE_FEED) == {"2026-06-16": {"NEW": True}}

    def test_a_live_dataset_needs_alpaca_credentials(self, store, monkeypatch):
        monkeypatch.setattr(
            sim_data, "fetch_minute_bars_day",
            lambda *a, **k: pytest.fail("must not download without credentials"),
        )
        with pytest.raises(ValueError, match="Alpaca credentials"):
            sim_data.create_dataset("d", ["TEST"], DAY, DAY, feed=sim_data.LIVE_FEED)

    def test_a_live_day_is_whole_only_when_both_tapes_are(self, store):
        _store_live_day()
        for tape in ("sip", "iex"):
            _written(sim_data.bars_path("TEST", DAY, tape), datetime(2026, 6, 16, 9, 0, tzinfo=timezone.utc))
        assert sim_data.stored_day_complete("TEST", DAY, sim_data.LIVE_FEED)
        _written(sim_data.bars_path("TEST", DAY, "iex"), datetime(2026, 6, 15, 14, 29, tzinfo=timezone.utc))
        assert not sim_data.stored_day_complete("TEST", DAY, sim_data.LIVE_FEED)
        assert sim_data.incomplete_reason("TEST", DAY, sim_data.LIVE_FEED).startswith("iex: ")
        assert {f.feed for f in sim_data.incomplete_files(feed=sim_data.LIVE_FEED)} == {"iex"}

    def test_a_tuning_replay_reads_both_tapes(self, store):
        paths = sim_tuning._replay_inputs(
            AppleTraderConfig(model_key="highlow"), [DAY.isoformat()], sim_data.LIVE_FEED,
        )
        assert sim_data.bars_path("AAPL", DAY, "sip") in paths
        assert sim_data.bars_path("AAPL", DAY, "iex") in paths
        assert sim_data.daily_path("AAPL", "yfinance") in paths


# One app adding and removing datasets while the other does the same.
_ADD_DATASETS = """
import sys
from pathlib import Path

from simlab import data as sim_data

sim_data.MANIFEST_PATH = Path(sys.argv[1])
for i in range(40):
    with sim_data._manifest_locked():
        sim_data._save_manifest([*sim_data.list_datasets(), sim_data.Dataset(
            name=f"{sys.argv[2]}-{i}", symbols=["TEST"], start="2026-06-15",
            end="2026-06-15", created_at="", days=[], feed="sip")])
    sim_data.list_datasets()
"""


class TestDatasetStore:
    def test_two_apps_share_one_list_of_datasets(self, store):
        """SimLab and ML Lab write the same manifest from two processes: neither
        may drop what the other just added, or read the file half written."""
        root = Path(__file__).resolve().parents[1]
        apps = [
            subprocess.Popen(
                [sys.executable, "-c", _ADD_DATASETS, str(sim_data.MANIFEST_PATH), name],
                cwd=root, stderr=subprocess.PIPE, text=True,
            )
            for name in ("simlab", "ml_lab")
        ]
        for app in apps:
            assert app.communicate(timeout=60)[1] == "" and app.returncode == 0
        assert {d.name for d in sim_data.list_datasets()} == {
            f"{name}-{i}" for name in ("simlab", "ml_lab") for i in range(40)
        }

    def test_create_dataset_downloads_only_missing_days(self, store, monkeypatch):
        calls = []

        def fake_minute(symbol, day, key, secret, feed="iex"):
            calls.append(day)
            return [_bar(OPEN_UTC, 100.0)] if day.weekday() < 5 else []

        monkeypatch.setattr(sim_data, "fetch_minute_bars_day", fake_minute)
        monkeypatch.setattr(sim_data, "fetch_news_day", lambda *a, **k: [])
        monkeypatch.setattr(sim_data, "fetch_daily_bars_range", lambda *a, **k: [_bar(OPEN_UTC, 99.0)])
        monkeypatch.setattr(sim_data, "fetch_market_indicator_closes", lambda *a, **k: {"spy": [], "vix": [], "vix3m": []})

        ds = sim_data.create_dataset("wk", ["TEST"], date(2026, 6, 15), date(2026, 6, 17), "k", "s")
        # The week before the first session comes first (what the momentum
        # confirmation's neutral band is measured from), then the sessions:
        # 2026-06-15 already in the store (fixture) -- only 16th and 17th fetched.
        before = minute_momentum.prior_week_days(date(2026, 6, 15))
        assert calls == [*before, date(2026, 6, 16), date(2026, 6, 17)]
        assert ds.days == ["2026-06-15", "2026-06-16", "2026-06-17"]
        assert sim_data.get_dataset("wk").symbols == ["TEST"]
        sim_data.delete_dataset("wk")
        assert sim_data.get_dataset("wk") is None

    def _fetchers(self, monkeypatch, calls):
        def fake_minute(symbol, day, key, secret, feed="iex"):
            calls.append((symbol, day, feed))
            return [_bar(OPEN_UTC + timedelta(days=(day - DAY).days), 100.0)]

        monkeypatch.setattr(sim_data, "fetch_minute_bars_day", fake_minute)
        monkeypatch.setattr(sim_data, "fetch_news_day", lambda *a, **k: [])
        monkeypatch.setattr(sim_data, "fetch_daily_bars_range", lambda *a, **k: [_bar(OPEN_UTC, 99.0)])
        monkeypatch.setattr(sim_data, "fetch_market_indicator_closes", lambda *a, **k: {"spy": [], "vix": [], "vix3m": []})

    def test_add_symbols_downloads_only_the_new_symbol_on_the_datasets_feed(self, store, monkeypatch):
        calls = []
        self._fetchers(monkeypatch, calls)
        sim_data.create_dataset("wk", ["TEST"], date(2026, 6, 15), date(2026, 6, 16), "k", "s", feed="sip")
        calls.clear()

        ds = sim_data.add_symbols("wk", [" new ", "test", "NEW"], "k", "s")

        assert {sym for sym, _, _ in calls} == {"NEW"}
        assert {feed for _, _, feed in calls} == {"sip"}
        assert ds.symbols == ["TEST", "NEW"]
        assert ds.days == ["2026-06-15", "2026-06-16"]
        stored = sim_data.get_dataset("wk")
        assert (stored.symbols, stored.start, stored.end, stored.feed) == (
            ["TEST", "NEW"], "2026-06-15", "2026-06-16", "sip",
        )
        assert sim_data.load_day_bars("NEW", date(2026, 6, 16), "sip")

    def test_add_symbols_only_adds_days(self, store, monkeypatch):
        """The dataset's days are where any symbol has bars: a new symbol with
        a day the others lack adds it, one without a day never drops it."""
        calls = []
        self._fetchers(monkeypatch, calls)
        sim_data.create_dataset("wk", ["TEST"], date(2026, 6, 15), date(2026, 6, 16), "k", "s", feed="sip")
        # TEST has no session on the 16th; NEW has none on the 15th.
        sim_data._write_gz(sim_data.bars_path("TEST", date(2026, 6, 16), "sip"), [])
        sim_data._write_gz(sim_data.bars_path("NEW", date(2026, 6, 15), "sip"), [])
        sim_data.MANIFEST_PATH.write_text(json.dumps([{
            **json.loads(sim_data.MANIFEST_PATH.read_text())[0], "days": ["2026-06-15"],
        }]))

        ds = sim_data.add_symbols("wk", ["NEW"], "k", "s")

        assert ds.days == ["2026-06-15", "2026-06-16"]

    def test_add_symbols_refuses_nothing_new_and_unknown_datasets(self, store, monkeypatch):
        calls = []
        self._fetchers(monkeypatch, calls)
        sim_data.create_dataset("wk", ["TEST"], DAY, DAY, "k", "s", feed="sip")
        calls.clear()

        with pytest.raises(ValueError, match="already carries"):
            sim_data.add_symbols("wk", ["test", " "], "k", "s")
        with pytest.raises(ValueError, match="no dataset"):
            sim_data.add_symbols("nope", ["NEW"], "k", "s")
        with pytest.raises(ValueError, match="needs Alpaca credentials"):
            sim_data.add_symbols("wk", ["NEW"])
        assert calls == []
        assert sim_data.get_dataset("wk").symbols == ["TEST"]


class TestFeedIsPartOfTheData:
    """`iex` and `sip` are different bars for the same day, not two routes to
    one answer -- one venue against the consolidated tape. Keying the store on
    (symbol, day) alone made a `sip` request silently reuse `iex` bars, which
    is how a run reproduces a study's dataset but not its trades."""

    def _fetchers(self, monkeypatch, calls):
        def fake_minute(symbol, day, key, secret, feed="iex"):
            calls.append((day, feed))
            # A thin feed is a different tape, not a scaled one: different
            # closes, and here one bar fewer.
            n = 3 if feed == "iex" else 5
            open_utc = OPEN_UTC + timedelta(days=(day - DAY).days)
            return [_bar(open_utc + timedelta(minutes=i),
                         100.0 + i + (0.5 if feed == "iex" else 0.0)) for i in range(n)]

        monkeypatch.setattr(sim_data, "fetch_minute_bars_day", fake_minute)
        monkeypatch.setattr(sim_data, "fetch_news_day", lambda *a, **k: [])
        monkeypatch.setattr(
            sim_data, "fetch_daily_bars_range", lambda *a, **k: [_bar(OPEN_UTC, 99.0)]
        )
        monkeypatch.setattr(
            sim_data, "fetch_market_indicator_closes",
            lambda *a, **k: {"spy": [], "vix": [], "vix3m": []},
        )

    def test_the_two_feeds_are_stored_side_by_side(self, store, monkeypatch):
        calls = []
        self._fetchers(monkeypatch, calls)
        day = date(2026, 6, 16)

        sim_data.create_dataset("d-iex", ["TEST"], day, day, "k", "s", feed="iex")
        sim_data.create_dataset("d-sip", ["TEST"], day, day, "k", "s", feed="sip")

        # The crux: the second request downloads rather than reusing the first.
        sessions = [c for c in calls if c[0] == day]
        assert sessions == [(day, "iex"), (day, "sip")]
        assert sim_data.bars_path("TEST", day, "iex") != sim_data.bars_path("TEST", day, "sip")
        assert len(sim_data.load_day_bars("TEST", day, "iex")) == 3
        assert len(sim_data.load_day_bars("TEST", day, "sip")) == 5

    def test_coverage_answers_per_feed(self, store, monkeypatch):
        calls = []
        self._fetchers(monkeypatch, calls)
        day = date(2026, 6, 16)
        sim_data.create_dataset("d-iex", ["TEST"], day, day, "k", "s", feed="iex")

        assert sim_data.coverage(["TEST"], day, day, "iex")[day.isoformat()]["TEST"]
        assert not sim_data.coverage(["TEST"], day, day, "sip")[day.isoformat()]["TEST"]

    def test_the_dataset_records_the_tape_it_holds(self, store, monkeypatch):
        self._fetchers(monkeypatch, [])
        day = date(2026, 6, 16)
        ds = sim_data.create_dataset("d-sip", ["TEST"], day, day, "k", "s", feed="sip")
        assert ds.feed == "sip"
        assert sim_data.get_dataset("d-sip").feed == "sip"

    def test_an_unknown_feed_is_refused_before_anything_downloads(self, store, monkeypatch):
        calls = []
        self._fetchers(monkeypatch, calls)
        with pytest.raises(ValueError, match="unknown feed"):
            sim_data.create_dataset(
                "d", ["TEST"], DAY, DAY, "k", "s", feed="consolidated"
            )
        assert calls == []

    def test_days_stored_before_feeds_were_tracked_still_load_as_iex(self, store):
        """The fixture writes through the feed-scoped path, so this writes the
        pre-feed layout by hand -- that is what every day downloaded before
        this change looks like, and it must not force a re-download."""
        day = date(2026, 6, 18)
        sim_data._write_gz(
            sim_data._legacy_bars_path("TEST", day), [_bar(OPEN_UTC, 101.0)]
        )
        assert len(sim_data.load_day_bars("TEST", day, "iex")) == 1
        assert sim_data.coverage(["TEST"], day, day, "iex")[day.isoformat()]["TEST"]
        # ...and is never mistaken for the consolidated tape it is not.
        assert sim_data.load_day_bars("TEST", day, "sip") == []
        assert not sim_data.coverage(["TEST"], day, day, "sip")[day.isoformat()]["TEST"]

    def test_a_manifest_entry_without_a_feed_reads_as_iex(self, store):
        sim_data.MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        sim_data.MANIFEST_PATH.write_text(json.dumps([{
            "name": "old", "symbols": ["TEST"], "start": "2026-06-15",
            "end": "2026-06-15", "created_at": "", "days": ["2026-06-15"],
        }]))
        assert sim_data.get_dataset("old").feed == "iex"

    def test_the_simulation_reads_the_tape_its_dataset_names(self, store, monkeypatch):
        """The whole point of threading the feed through: a run on `sip` must
        see `sip` bars, not whichever tape happened to be downloaded first."""
        self._fetchers(monkeypatch, [])
        day = date(2026, 6, 16)
        for feed in ("iex", "sip"):
            sim_data.create_dataset(f"d-{feed}", ["TEST"], day, day, "k", "s", feed=feed)

        t = OPEN_UTC + timedelta(days=1, minutes=1)
        assert SimMarket(["TEST"], [day], "iex").price_at("TEST", t) == 100.5
        assert SimMarket(["TEST"], [day], "sip").price_at("TEST", t) == 100.0
        assert SimMarket(["TEST"], [day], "sip").feed == "sip"

    def test_the_run_record_states_which_tape_produced_it(self, store, monkeypatch):
        self._fetchers(monkeypatch, [])
        day = date(2026, 6, 16)
        sim_data.create_dataset("d-sip", ["TEST"], day, day, "k", "s", feed="sip")
        market = SimMarket(["TEST"], [day], "sip")
        config = SimulationConfig(
            personality=APPLE_TRADER_KEY, provider=RULE_PROVIDER, model="rules",
            api_key="", symbols=["TEST"], days=[day], feed="sip",
        )
        result = SimulationEngine(market, config).run()
        assert result.config_summary["feed"] == "sip"


class TestMinuteBarsComeFromYfinance:
    """New datasets are consolidated-tape yfinance bars, not Alpaca IEX.

    IEX is one venue (~4% of the tape); yfinance is the consolidated tape and
    the same source the live volume tools read, so a simulated volume ratio is
    like-for-like with the live one. The Alpaca feeds stay reachable for the
    datasets already downloaded on them.
    """

    def _fake_yfinance(self, monkeypatch, frame, captured=None):
        """Install a stand-in yfinance module for `_yf_frame`'s local import."""
        import sys

        def fake_download(symbol, **kwargs):
            if captured is not None:
                captured.append({"symbol": symbol, **kwargs})
            return frame

        monkeypatch.setitem(
            sys.modules, "yfinance", SimpleNamespace(download=fake_download)
        )

    def _minute_frame(self, rows):
        """rows: [(ET "HH:MM", close, volume)] -> a yfinance-shaped frame."""
        import pandas as pd

        index = pd.to_datetime(
            [f"2026-06-15 {hhmm}" for hhmm, _, _ in rows]
        ).tz_localize("America/New_York").tz_convert("UTC")
        return pd.DataFrame(
            {
                "Open": [c for _, c, _ in rows],
                "High": [c for _, c, _ in rows],
                "Low": [c for _, c, _ in rows],
                "Close": [c for _, c, _ in rows],
                "Volume": [v for _, _, v in rows],
            },
            index=index,
        )

    def test_the_default_feed_is_yfinance(self):
        assert sim_data.DEFAULT_FEED == "yfinance"
        assert "yfinance" in sim_data.FEEDS
        # ...and the pre-feed store layout is still read as the IEX it is.
        assert sim_data.LEGACY_FEED == "iex"

    def test_a_minute_day_is_fetched_from_yahoo_with_extended_hours(self, monkeypatch):
        captured = []
        self._fake_yfinance(
            monkeypatch, self._minute_frame([("09:30", 100.0, 5000.0)]), captured
        )

        bars = sim_data.fetch_minute_bars_day("TEST", DAY)

        assert len(captured) == 1
        call = captured[0]
        assert call["symbol"] == "TEST"
        assert call["interval"] == "1m"
        # prepost is the difference between the stored 04:00-20:00 window and
        # the regular session alone.
        assert call["prepost"] is True
        assert bars == [{
            "t": "2026-06-15T13:30:00Z", "o": 100.0, "h": 100.0,
            "l": 100.0, "c": 100.0, "v": 5000.0,
        }]

    def test_no_alpaca_credentials_are_needed(self, monkeypatch):
        """The signature keeps key/secret for the Alpaca feeds, but the
        default path must not require them -- the datasets tab lets them be
        blank now."""
        self._fake_yfinance(monkeypatch, self._minute_frame([("09:30", 100.0, 1.0)]))

        def no_alpaca(*a, **k):
            raise AssertionError("the yfinance feed must not call Alpaca")

        monkeypatch.setattr(sim_data, "_paged_get", no_alpaca)
        assert len(sim_data.fetch_minute_bars_day("TEST", DAY)) == 1

    def test_extended_hours_bars_are_kept_despite_zero_volume(self, monkeypatch):
        """Yahoo serves real, moving prices before 09:30 but reports every one
        of those minutes at volume 0. Dropping them on that basis would cut the
        stored day down to the regular session and blind every pre-market read."""
        self._fake_yfinance(monkeypatch, self._minute_frame([
            ("04:00", 99.0, 0.0),
            ("04:01", 99.4, 0.0),
            ("09:30", 100.0, 5000.0),
            ("18:00", 101.0, 0.0),
        ]))

        bars = sim_data.fetch_minute_bars_day("TEST", DAY)

        assert [b["c"] for b in bars] == [99.0, 99.4, 100.0, 101.0]
        assert [b["v"] for b in bars] == [0.0, 0.0, 5000.0, 0.0]

    def test_a_minute_with_no_price_at_all_is_dropped(self, monkeypatch):
        frame = self._minute_frame([("09:30", 100.0, 10.0), ("09:31", 101.0, 10.0)])
        frame.iloc[1, :] = float("nan")
        self._fake_yfinance(monkeypatch, frame)

        assert [b["t"] for b in sim_data.fetch_minute_bars_day("TEST", DAY)] == [
            "2026-06-15T13:30:00Z"
        ]

    def test_bars_carry_no_vwap_field(self, monkeypatch):
        """Yahoo publishes no per-bar VWAP. Downstream (`analyze_intraday`,
        the chart's VWAP line) branches on the key's presence, so omitting it
        loses the VWAP note; inventing one would make it wrong instead."""
        self._fake_yfinance(monkeypatch, self._minute_frame([("09:30", 100.0, 10.0)]))
        assert "vw" not in sim_data.fetch_minute_bars_day("TEST", DAY)[0]

    def test_a_day_outside_yahoos_window_is_empty_not_an_error(self, monkeypatch):
        """Yahoo refuses 1-minute data older than 30 days; the fetch returns
        the same "nothing for this day" a holiday gives, which create_dataset
        already handles."""
        self._fake_yfinance(monkeypatch, None)
        assert sim_data.fetch_minute_bars_day("TEST", date(2020, 1, 6)) == []

    def test_a_new_dataset_is_stored_under_the_yfinance_feed(self, store, monkeypatch):
        calls = []

        def fake_minute(symbol, day, key="", secret="", feed=sim_data.DEFAULT_FEED):
            calls.append((day, feed))
            return [_bar(OPEN_UTC + timedelta(days=(day - DAY).days), 100.0)]

        monkeypatch.setattr(sim_data, "fetch_minute_bars_day", fake_minute)
        monkeypatch.setattr(sim_data, "fetch_daily_bars_range", lambda *a, **k: [])
        monkeypatch.setattr(
            sim_data, "fetch_market_indicator_closes",
            lambda *a, **k: {"spy": [], "vix": [], "vix3m": []},
        )
        day = date(2026, 6, 16)

        ds = sim_data.create_dataset("yf", ["TEST"], day, day)

        assert ds.feed == "yfinance"
        # The week before, less the fixture's own stored session.
        before = [d for d in minute_momentum.prior_week_days(day) if d != DAY]
        assert calls == [*((d, "yfinance") for d in before), (day, "yfinance")]
        assert sim_data.bars_path("TEST", day, "yfinance").exists()
        # The same day on the Alpaca tape is a different file and still absent.
        assert not sim_data.bars_path("TEST", day, "iex").exists()

    def test_the_thirty_day_horizon_is_announced_before_downloading(self, store, monkeypatch):
        """A day Yahoo won't serve stores empty, which on disk is
        indistinguishable from a holiday -- so say it up front."""
        monkeypatch.setattr(sim_data, "fetch_minute_bars_day", lambda *a, **k: [])
        monkeypatch.setattr(sim_data, "fetch_daily_bars_range", lambda *a, **k: [])
        monkeypatch.setattr(
            sim_data, "fetch_market_indicator_closes",
            lambda *a, **k: {"spy": [], "vix": [], "vix3m": []},
        )
        old = date.today() - timedelta(days=sim_data.YF_MINUTE_WINDOW_DAYS + 5)
        messages = []

        sim_data.create_dataset("old", ["TEST"], old, old, progress=messages.append)

        assert any("30 days" in m and m.startswith("warning") for m in messages)

    def test_the_alpaca_feeds_still_require_credentials(self, store, monkeypatch):
        monkeypatch.setattr(
            sim_data, "fetch_minute_bars_day",
            lambda *a, **k: pytest.fail("must not download without credentials"),
        )
        with pytest.raises(ValueError, match="Alpaca credentials"):
            sim_data.create_dataset("d", ["TEST"], DAY, DAY, feed="iex")

    def test_news_is_skipped_rather_than_failing_without_credentials(self, store, monkeypatch):
        """News is Alpaca-only; a credential-free yfinance dataset has none."""
        monkeypatch.setattr(
            sim_data, "fetch_news_day",
            lambda *a, **k: pytest.fail("must not reach Alpaca news without credentials"),
        )
        monkeypatch.setattr(sim_data, "fetch_minute_bars_day", lambda *a, **k: [])
        monkeypatch.setattr(sim_data, "fetch_daily_bars_range", lambda *a, **k: [])
        monkeypatch.setattr(
            sim_data, "fetch_market_indicator_closes",
            lambda *a, **k: {"spy": [], "vix": [], "vix3m": []},
        )
        day = date(2026, 6, 16)

        sim_data.create_dataset("yf", ["TEST"], day, day)

        assert sim_data.load_news("TEST", day) == []


def _written(path, moment: datetime) -> None:
    """Back-date a stored file to when it was (supposedly) downloaded."""
    os.utime(path, (moment.timestamp(), moment.timestamp()))


def _session(day: date, minutes: int, close: float = 100.0) -> list[dict]:
    open_utc = OPEN_UTC + timedelta(days=(day - DAY).days)
    return [_bar(open_utc + timedelta(minutes=i), close) for i in range(minutes)]


class TestIncompleteDays:
    """A day downloaded before it was over is a prefix of it, and used to stay
    one: 2026-09-09 was fetched at 10:29 ET, every later dataset counted it as
    stored, and a replay ran out of tape before the flatten."""

    SESSION = date(2026, 6, 16)  # a Tuesday
    MID_SESSION = datetime(2026, 6, 16, 14, 29, tzinfo=timezone.utc)  # 10:29 EDT
    NEXT_MORNING = datetime(2026, 6, 17, 9, 0, tzinfo=timezone.utc)

    def _fetchers(self, monkeypatch, calls, minutes=390, news=()):
        def fake_minute(symbol, day, key="", secret="", feed=sim_data.DEFAULT_FEED):
            calls.append((symbol, day, feed))
            return _session(day, minutes)

        monkeypatch.setattr(sim_data, "fetch_minute_bars_day", fake_minute)
        monkeypatch.setattr(sim_data, "fetch_news_day", lambda *a, **k: list(news))
        monkeypatch.setattr(sim_data, "fetch_daily_bars_range", lambda *a, **k: [_bar(OPEN_UTC, 99.0)])
        monkeypatch.setattr(
            sim_data, "fetch_market_indicator_closes",
            lambda *a, **k: {"spy": [], "vix": [], "vix3m": []},
        )

    def _store_partial(self, minutes=60, feed="iex"):
        path = sim_data.bars_path("TEST", self.SESSION, feed)
        sim_data._write_gz(path, _session(self.SESSION, minutes))
        _written(path, self.MID_SESSION)
        return path

    def test_a_day_written_before_it_was_over_is_not_whole(self, store):
        self._store_partial()
        assert not sim_data.stored_day_complete("TEST", self.SESSION, "iex")
        assert "before the day was over" in sim_data.incomplete_reason("TEST", self.SESSION, "iex")

        _written(sim_data.bars_path("TEST", self.SESSION, "iex"), self.NEXT_MORNING)
        assert sim_data.stored_day_complete("TEST", self.SESSION, "iex")

    AFTER_CLOSE = datetime(2026, 6, 16, 20, 31, tzinfo=timezone.utc)  # 16:31 EDT
    EVENING = datetime(2026, 6, 16, 23, 0, tzinfo=timezone.utc)  # 19:00 EDT

    def test_a_download_after_the_close_holds_the_whole_session(self, store):
        """A replay trades the regular session only, so a 16:30 download is
        whole for it -- the after-hours tape to 20:00 ET is still to come."""
        path = self._store_partial()
        _written(path, datetime(2026, 6, 16, 20, 29, tzinfo=timezone.utc))  # 16:29 EDT
        assert "before the day was over" in sim_data.incomplete_reason(
            "TEST", self.SESSION, "iex", session_only=True,
        )

        _written(path, self.AFTER_CLOSE)
        assert sim_data.incomplete_reason("TEST", self.SESSION, "iex", session_only=True) is None
        assert "after-hours" in sim_data.incomplete_reason("TEST", self.SESSION, "iex")
        assert not sim_data.stored_day_complete("TEST", self.SESSION, "iex")
        _written(path, sim_data.day_final_at(self.SESSION))
        assert sim_data.stored_day_complete("TEST", self.SESSION, "iex")

    def test_the_after_hours_tape_is_fetched_once_it_is_over(self, store):
        _written(self._store_partial(), self.AFTER_CLOSE)

        [item] = sim_data.incomplete_files(feed="iex", now=self.EVENING)
        assert item.session_whole and not item.fixable
        [item] = sim_data.incomplete_files(feed="iex", now=sim_data.day_final_at(self.SESSION))
        assert item.session_whole and item.fixable

    def test_a_day_short_of_its_session_is_fetched_once_the_session_is_over(self, store):
        self._store_partial()  # 10:29 EDT

        [item] = sim_data.incomplete_files(feed="iex", now=self.MID_SESSION + timedelta(hours=1))
        assert not item.session_whole and not item.fixable
        [item] = sim_data.incomplete_files(feed="iex", now=self.AFTER_CLOSE)
        assert not item.session_whole and item.fixable

    def test_create_dataset_keeps_a_whole_session_until_the_after_hours_are_over(self, store):
        """Downloading it again before 20:30 ET would add only part of the
        after-hours tape and retire every run that read the day."""
        _written(self._store_partial(), self.AFTER_CLOSE)
        progress = []

        assert not sim_data._needs_download("TEST", self.SESSION, "iex", progress.append, now=self.EVENING)
        assert sim_data._needs_download(
            "TEST", self.SESSION, "iex", progress.append, now=sim_data.day_final_at(self.SESSION),
        )

    def test_create_dataset_downloads_a_day_short_of_its_session_again(self, store):
        self._store_partial()
        assert sim_data._needs_download("TEST", self.SESSION, "iex", [].append, now=self.EVENING)

    def _freeze(self, monkeypatch, moment: datetime) -> None:
        class Frozen(datetime):
            @classmethod
            def now(cls, tz=None):
                return moment.astimezone(tz) if tz else moment

        monkeypatch.setattr(sim_data, "datetime", Frozen)

    def test_todays_sip_window_is_held_back_to_what_a_free_plan_serves(self, monkeypatch):
        """A free/basic plan answers 403 for a SIP window reaching into the
        trailing 15 minutes -- today's 20:00 ET end included -- and the 403
        failed the whole dataset."""
        asked = []
        monkeypatch.setattr(sim_data, "_paged_get", lambda url, params, *a: asked.append(params) or [])
        self._freeze(monkeypatch, self.AFTER_CLOSE)

        sim_data.fetch_minute_bars_day("TEST", self.SESSION, "k", "s", "sip")
        sim_data.fetch_minute_bars_day("TEST", self.SESSION, "k", "s", "iex")
        sim_data.fetch_minute_bars_day("TEST", DAY, "k", "s", "sip")

        sip_today, iex_today, sip_before = (datetime.fromisoformat(p["end"]) for p in asked)
        assert sip_today == self.AFTER_CLOSE - timedelta(minutes=sim_data.SIP_DELAY_MIN)
        assert iex_today == datetime(2026, 6, 17, 0, 0, tzinfo=timezone.utc)  # 20:00 EDT
        assert sip_before == datetime(2026, 6, 16, 0, 0, tzinfo=timezone.utc)

    def test_a_sip_day_not_begun_is_not_asked_for(self, monkeypatch):
        monkeypatch.setattr(sim_data, "_paged_get", lambda *a: pytest.fail("nothing to ask for yet"))
        self._freeze(monkeypatch, self.AFTER_CLOSE)
        assert sim_data.fetch_minute_bars_day("TEST", date(2026, 6, 17), "k", "s", "sip") == []

    def test_create_dataset_downloads_a_partial_day_again(self, store, monkeypatch):
        calls = []
        self._fetchers(monkeypatch, calls)
        self._store_partial(minutes=60)

        ds = sim_data.create_dataset("d", ["TEST"], self.SESSION, self.SESSION, "k", "s", feed="iex")

        assert ("TEST", self.SESSION, "iex") in calls
        assert len(sim_data.load_day_bars("TEST", self.SESSION, "iex")) == 390
        assert sim_data.stored_day_complete("TEST", self.SESSION, "iex")
        assert ds.days == [self.SESSION.isoformat()]

    def test_a_whole_day_is_not_downloaded_again(self, store, monkeypatch):
        calls = []
        self._fetchers(monkeypatch, calls)
        sim_data._write_gz(sim_data.bars_path("TEST", self.SESSION, "iex"), _session(self.SESSION, 390))

        sim_data.create_dataset("d", ["TEST"], self.SESSION, self.SESSION, "k", "s", feed="iex")

        assert ("TEST", self.SESSION, "iex") not in calls

    def test_a_download_never_replaces_more_bars_with_fewer(self, store, monkeypatch):
        """Yahoo lets a day go after 30 days and answers [] -- the 60 stored
        minutes are then worth more than none, and stay incomplete."""
        calls = []
        self._fetchers(monkeypatch, calls, minutes=0)
        self._store_partial(minutes=60)
        messages = []

        sim_data.create_dataset(
            "d", ["TEST"], self.SESSION, self.SESSION, "k", "s", feed="iex", progress=messages.append,
        )

        assert len(sim_data.load_day_bars("TEST", self.SESSION, "iex")) == 60
        assert not sim_data.stored_day_complete("TEST", self.SESSION, "iex")
        assert any("kept the stored copy" in m for m in messages)

    def test_a_day_stored_empty_although_it_traded_is_not_whole(self, store):
        """A failed fetch reads as [] -- a holiday, unless the daily history
        says the session happened."""
        path = sim_data.bars_path("TEST", self.SESSION)
        sim_data._write_gz(path, [])
        assert sim_data.stored_day_complete("TEST", self.SESSION)  # no daily row: a holiday

        stored = sim_data._read_gz(sim_data.daily_path("TEST"))
        stored["bars"].append(_bar(datetime(2026, 6, 16, tzinfo=timezone.utc), 99.0))
        sim_data._write_gz(sim_data.daily_path("TEST"), stored)
        assert "daily history" in sim_data.incomplete_reason("TEST", self.SESSION)

    def test_repair_downloads_what_is_now_whole_and_leaves_the_rest(self, store, monkeypatch):
        calls = []
        self._fetchers(monkeypatch, calls)
        self._store_partial()
        # Still trading on the real clock: a download now is another prefix.
        tomorrow = date.today() + timedelta(days=1)
        future = sim_data.bars_path("TEST", tomorrow, "iex")
        sim_data._write_gz(future, [])

        repaired = sim_data.repair_incomplete("k", "s", feed="iex")

        assert [(f.symbol, f.day) for f in repaired] == [("TEST", self.SESSION)]
        assert calls == [("TEST", self.SESSION, "iex")]
        assert sim_data.stored_day_complete("TEST", self.SESSION, "iex")
        assert not sim_data.stored_day_complete("TEST", tomorrow, "iex")

    def test_repair_leaves_a_yfinance_day_yahoo_no_longer_serves(self, store, monkeypatch):
        calls = []
        self._fetchers(monkeypatch, calls)
        self._store_partial(feed="yfinance")
        [item] = sim_data.incomplete_files(feed="yfinance")
        assert not item.fixable

        assert sim_data.repair_incomplete(feed="yfinance") == []
        assert calls == []

    def test_repair_needs_credentials_for_the_alpaca_tapes(self, store, monkeypatch):
        calls = []
        self._fetchers(monkeypatch, calls)
        monkeypatch.delenv("ALPACA_API_KEY", raising=False)
        monkeypatch.delenv("ALPACA_SECRET", raising=False)
        self._store_partial()
        messages = []

        assert sim_data.repair_incomplete(feed="iex", progress=messages.append) == []
        assert calls == []
        assert any("no Alpaca credentials" in m for m in messages)

    def test_news_fetched_mid_session_is_fetched_again(self, store, monkeypatch):
        self._fetchers(monkeypatch, [], news=[{"id": 1}, {"id": 2}])
        npath = sim_data.news_path("TEST", self.SESSION)
        sim_data._write_gz(npath, [{"id": 1}])
        _written(npath, self.MID_SESSION)

        sim_data.repair_incomplete("k", "s", symbols=["TEST"])

        assert sim_data.load_news("TEST", self.SESSION) == [{"id": 1}, {"id": 2}]

    def test_a_daily_history_fetched_mid_session_does_not_cover_that_day(self, store):
        path = sim_data.daily_path("TEST")
        meta = sim_data._read_gz(path)
        meta.update(start="2025-01-01", end=self.SESSION.isoformat())
        meta["bars"].append(_bar(datetime(2026, 6, 16, tzinfo=timezone.utc), 99.0))
        sim_data._write_gz(path, meta)
        _written(path, self.MID_SESSION)

        assert not sim_data._daily_covers("TEST", date(2026, 3, 2), self.SESSION)
        assert sim_data._daily_covers("TEST", date(2026, 3, 2), date(2026, 6, 15))
        [item] = [f for f in sim_data.incomplete_files() if f.kind == "daily"]
        assert item.day == self.SESSION

        # Recorded since the fix, and preferred over the mtime.
        meta["fetched_at"] = self.NEXT_MORNING.isoformat()
        sim_data._write_gz(path, meta)
        _written(path, self.MID_SESSION)
        assert sim_data._daily_covers("TEST", date(2026, 3, 2), self.SESSION)

    def test_a_daily_history_fetched_after_the_close_covers_that_day(self, store):
        """A daily bar is the regular session: nothing after 16:00 ET changes it."""
        path = sim_data.daily_path("TEST")
        meta = sim_data._read_gz(path)
        meta.update(start="2025-01-01", end=self.SESSION.isoformat(), fetched_at=self.AFTER_CLOSE.isoformat())
        meta["bars"].append(_bar(datetime(2026, 6, 16, tzinfo=timezone.utc), 99.0))
        sim_data._write_gz(path, meta)

        assert sim_data._daily_covers("TEST", date(2026, 3, 2), self.SESSION)
        assert [f for f in sim_data.incomplete_files() if f.kind == "daily"] == []

    def test_a_weekend_end_is_covered_by_fridays_close(self, store):
        path = sim_data.daily_path("TEST")
        meta = sim_data._read_gz(path)
        meta.update(start="2025-01-01", end="2026-06-20")  # a Saturday
        sim_data._write_gz(path, meta)
        _written(path, datetime(2026, 6, 20, 9, 0, tzinfo=timezone.utc))
        assert sim_data._daily_covers("TEST", date(2026, 3, 2), date(2026, 6, 20))

    def test_market_indicators_fetched_mid_session_are_fetched_again(self, store):
        rows = [{"date": "2025-01-02", "close": 1.0}, {"date": "2026-06-16", "close": 2.0}]
        sim_data._write_gz(sim_data.market_path(), {"spy": rows, "vix": rows, "vix3m": rows})
        _written(sim_data.market_path(), self.MID_SESSION)
        assert not sim_data._market_covers(date(2026, 3, 2), self.SESSION)
        _written(sim_data.market_path(), self.AFTER_CLOSE)
        assert sim_data._market_covers(date(2026, 3, 2), self.SESSION)

    def test_a_day_stored_before_it_began_joins_its_dataset_once_whole(self, store, monkeypatch):
        """Fetched the day before, it stored empty and was left out as a
        holiday (2026-08-21)."""
        self._fetchers(monkeypatch, [])
        path = sim_data.bars_path("TEST", self.SESSION, "iex")
        sim_data._write_gz(path, [])
        _written(path, datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc))
        sim_data._write_gz(sim_data.bars_path("TEST", DAY, "iex"), _session(DAY, 390))
        sim_data._save_manifest([sim_data.Dataset(
            name="d", symbols=["TEST"], start=DAY.isoformat(), end=self.SESSION.isoformat(),
            days=[DAY.isoformat()], feed="iex",
        )])

        sim_data.repair_incomplete("k", "s", feed="iex")

        assert sim_data.reconcile_dataset_days() == ["d"]
        assert sim_data.get_dataset("d").days == [DAY.isoformat(), self.SESSION.isoformat()]
        assert sim_data.reconcile_dataset_days() == []

    def test_a_replay_repairs_its_own_sessions_and_the_week_before(self, store, monkeypatch):
        calls = []
        self._fetchers(monkeypatch, calls)
        monkeypatch.setenv("ALPACA_API_KEY", "k")
        monkeypatch.setenv("ALPACA_SECRET", "s")
        self._store_partial()
        replayed = date(2026, 6, 17)
        assert minute_momentum.prior_week_days(replayed)[-1] == self.SESSION
        other = sim_data.bars_path("OTHER", self.SESSION, "iex")
        sim_data._write_gz(other, [])
        _written(other, self.MID_SESSION)

        sim_data.repair_for_replay(["TEST"], [replayed], "iex")

        assert calls == [("TEST", self.SESSION, "iex")]


def _tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(arguments))
    )


def _response(tool_calls, content=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        outer = self

        class _Completions:
            def create(self, model, messages, tools, tool_choice):
                outer.calls.append(messages)
                return outer._responses.pop(0)

        self.chat = SimpleNamespace(completions=_Completions())


def _scripted_client():
    """Cycle 1: arm a buy-the-breakout tactic at 103 and finalize with alert.
    Cycle 2 (woken by the fill): sell everything and check in after 5 minutes.
    Cycle 3 (that check-in): stand aside on a far-away alert for the rest of
    the day."""
    cycle1 = _response([
        _tool_call("c1a", "set_tactics", {
            "symbol": "TEST",
            "actions": [{
                "action": "buy", "quantity": 10,
                "conditions": [{"field": "last_price", "condition": "above", "value": 103.0}],
                "note": "breakout entry",
            }],
            "reasoning": "buy the break of 103",
        }),
        _tool_call("c1b", "submit_decision", {
            "action": "alert", "regime": "bullish", "reasoning": "waiting for the break", "alerts": [],
        }),
    ])
    cycle2 = _response([
        _tool_call("c2a", "submit_decision", {
            "action": "sell", "symbol": "TEST", "quantity": 10,
            "regime": "bullish", "reasoning": "taking the breakout profit",
            "wake_in_minutes": 5,
        }),
    ])
    cycle3 = _response([
        _tool_call("c3a", "submit_decision", {
            "action": "alert", "regime": "neutral", "reasoning": "nothing to do",
            "alerts": [{"symbol": "TEST", "field": "last_price", "condition": "above", "value": 99999}],
            "stand_aside": {
                "reason": "session_window",
                "evidence": {"price": 105.0, "atr": 0.2, "rvol_pace_armable": 0.9},
            },
        }),
    ])
    return FakeClient([cycle1, cycle2, cycle3])


def _run_sim(store):
    market = SimMarket(["TEST"], [DAY])
    config = SimulationConfig(
        personality="momentum", provider="openai", model="fake", api_key="",
        symbols=["TEST"], days=[DAY], starting_cash=10_000.0,
    )
    engine = SimulationEngine(market, config)
    result = engine.run(client=_scripted_client())
    return market, result


class TestEngine:
    def test_full_session_replay(self, store):
        market, result = _run_sim(store)
        assert result.error is None
        assert result.cycles_run == 3

        actions = [(d["action"], d["status"]) for d in result.decisions]
        assert actions == [
            ("tactics", "armed"),  # cycle 1: arm the breakout entry
            ("alert", "noop"),  # cycle 1: finalize (empty alerts, tactics armed)
            ("buy", "filled"),  # tactic fires mid-fast-forward
            ("sell", "filled"),  # cycle 2, woken by the fill
            ("alert", "noop"),  # cycle 3, the check-in cycle 2 asked for
        ]
        buy, sell = result.decisions[2], result.decisions[3]
        # The tactic fired on the first bar closing >= 103 (bar 30, completes
        # 14:01Z) and filled at that bar's close -- simulated time throughout.
        assert buy["price"] == pytest.approx(103.0)
        assert buy["ts"].startswith("2026-06-15T14:01")
        assert "Tactics triggered" in buy["reasoning"]
        assert sell["price"] >= buy["price"]  # ramping tape: sold at/above the entry

        # Equity: one point per completed bar, valued in simulated time.
        assert len(result.equity) == 60
        assert result.equity[0]["ts"].startswith("2026-06-15")
        # Each fill pays Alpaca's fees, which add up to the day's estimate.
        assert result.config_summary["fees"] == trading_costs.fee_model_name()
        fees = buy["fee"] + sell["fee"]
        assert fees == pytest.approx(trading_costs.estimate_fees(result.decisions).total)
        assert buy["fee"] == 0.01  # 10 sh of CAT fee: the day's first cent
        expected_final = 10_000.0 + 10 * (sell["price"] - buy["price"]) - fees
        assert result.final_value == pytest.approx(expected_final)

    def test_clock_restored_after_run(self, store):
        _run_sim(store)
        assert not clock.is_simulated()

    def test_result_records_the_prompt_and_tools_that_produced_it(self, store):
        # `prompt_overridden` alone can't distinguish two revisions of the
        # built-in prompt, so the run has to carry the resolved text itself.
        _, result = _run_sim(store)
        assert result.prompt_used == MOMENTUM_SYSTEM_PROMPT
        assert "get_quote" in result.tool_names
        assert "analyze_swing_levels" in result.tool_names

    def test_result_records_an_overriding_prompt(self, store):
        market = SimMarket(["TEST"], [DAY])
        config = SimulationConfig(
            personality="momentum", provider="openai", model="fake", api_key="",
            symbols=["TEST"], days=[DAY], starting_cash=10_000.0,
            system_prompt_override="custom plan",
        )
        result = SimulationEngine(market, config).run(client=_scripted_client())
        assert result.prompt_used == "custom plan"

    def test_summary_and_oracle(self, store):
        market, result = _run_sim(store)
        summary = sim_results.summarize_run(result, market)
        assert summary["trades_filled"] == 2
        # Oracle: buy 100.0, sell 105.9 -> 5.9%.
        assert summary["oracle_ceiling_pct"] == pytest.approx(5.9, abs=0.01)
        assert summary["profit_efficiency"] is not None
        assert summary["return_pct"] == pytest.approx(
            (result.final_value / 10_000.0 - 1.0) * 100.0
        )


class TestRuleAgentRecords:
    """Stored Apple Trader records outlive the strategies they were run on.

    A record on a model that has been removed still decodes -- Results reads it
    -- but it is refused rather than replayed on the model that is left, which
    would file one strategy's numbers under another's name."""

    def test_a_record_on_a_removed_model_decodes_but_will_not_build(self):
        agent = rule_agent(APPLE_TRADER_KEY)
        config = agent.from_record({
            "model_key": "nbeats", "entry_mode": "anticipate", "prob_threshold": 0.5,
            "trail_pct": 0.5, "reversal_threshold": 0.3, "ticker": "AAPL",
        })
        assert config.model_key == "nbeats"
        with pytest.raises(RuntimeError, match="removed"):
            agent.build(config)

    def test_a_record_without_a_model_key_is_the_persistence_run_it_was(self):
        """Records from before the field existed ran the persistence
        classifier, so they are refused too rather than decoding to today's
        default."""
        agent = rule_agent(APPLE_TRADER_KEY)
        config = agent.from_record({"prob_threshold": 0.5})
        assert config.model_key == "persistence"
        with pytest.raises(RuntimeError, match="removed"):
            agent.build(config)

    def test_a_removed_model_signs_as_itself(self):
        assert config_signature(AppleTraderConfig(model_key="nbeats")).startswith(
            "nbeats_AAPL("
        )

    def test_a_record_from_before_the_managed_exit_replays_without_it(self):
        """A position used to leave only at the sell level or the flatten, so a
        record without the exit fields must neither pick up today's stop and
        momentum take nor sign as a run that had them."""
        agent = rule_agent(APPLE_TRADER_KEY)
        old = agent.from_record({"model_key": "highlow", "buy_k": 0.75, "sell_k": 0.10})
        assert (old.stop_k, old.stop_gain_fraction, old.momentum_drop) == (0.0, 0.0, 0.0)
        assert (old.momentum_fade_bars, old.negative_momentum_bars) == (0, 0)
        assert agent.signature(old) == "highlow_AAPL(buy=H-0.75A,sell=H-0.1A,size=95%)"

        today = agent.from_record(agent.to_record(AppleTraderConfig(model_key="highlow")))
        assert today.stop_gain_fraction > 0 and today.momentum_confirmation_bars > 0
        assert today.negative_momentum_bars == 0
        assert today.momentum_drop == 0 and today.momentum_fade_bars == 0
        assert agent.signature(today) != agent.signature(
            replace(today, stop_gain_fraction=0.0)
        )

    def test_a_record_from_before_the_stop_was_a_share_of_the_gain_keeps_its_adrs(self):
        """The stop used to be written in ADRs under the fill, with no reference
        to what the trade was playing for. A record saying 0.2 of those replays
        at 0.2 of those -- reading it as 0.2 of a gain it never mentioned would
        be a different stop, filed in Results beside the original."""
        agent = rule_agent(APPLE_TRADER_KEY)
        old = agent.from_record({
            "model_key": "highlow", "buy_k": 0.75, "sell_k": 0.10, "stop_k": 0.2,
        })
        assert (old.stop_k, old.stop_gain_fraction) == (0.2, 0.0)
        assert ",stop=E-0.2A" in agent.signature(old)
        # $10 an ADR: the legacy 0.2 ADR, not 0.2 of the 0.65-ADR gain.
        assert apple_trader.stop_distance(old, 10.0) == pytest.approx(2.0)

    def test_a_record_from_before_the_look_back_keeps_its_sigma_take(self):
        """The take used to fire on a fall of `momentum_drop` sigmas from the
        peak. A record saying 1σ replays that rule and signs as it was filed,
        rather than picking up today's 15-bar turn beside it."""
        agent = rule_agent(APPLE_TRADER_KEY)
        old = agent.from_record({
            "model_key": "highlow", "buy_k": 0.75, "sell_k": 0.10, "momentum_drop": 1.0,
        })
        assert (old.momentum_drop, old.momentum_fade_bars) == (1.0, 0)
        assert old.negative_momentum_bars == 0
        assert "@mom-1," in agent.signature(old)

        today = agent.from_record(agent.to_record(AppleTraderConfig(model_key="highlow")))
        assert "@conf>=15m+loss," in agent.signature(today)
        assert ",confirm=3b" in agent.signature(today)

    def test_the_take_trigger_round_trips_and_old_records_read_momentum(self):
        """A record from before 2026-10-19 has no `take_trigger` and replays the
        momentum take it was run under; a zone take comes back as one."""
        agent = rule_agent(APPLE_TRADER_KEY)
        record = agent.to_record(AppleTraderConfig(model_key="highlow"))
        for name in ("take_trigger", "zone_min_bars", "zone_width"):
            record.pop(name)
        old = agent.from_record(record)
        assert old.take_trigger == "momentum"
        assert agent.signature(old) == agent.signature(AppleTraderConfig(model_key="highlow"))

        zone = AppleTraderConfig(model_key="highlow", take_trigger="zone", zone_min_bars=25)
        back = agent.from_record(agent.to_record(zone))
        assert (back.take_trigger, back.zone_min_bars, back.zone_width) == ("zone", 25, 3.0)
        assert "@zone25b/3u" in agent.signature(back)

    def test_a_record_from_the_gain_gate_keeps_it(self):
        """From 2026-09-29 to 10-02 the take waited for 0.2 of the predicted gain
        rather than for time. Such a record carries the 0.2 and no wait: it
        replays the gate it was run under and signs as it was filed."""
        agent = rule_agent(APPLE_TRADER_KEY)
        record = agent.to_record(AppleTraderConfig(model_key="highlow"))
        record["take_min_gain_fraction"] = 0.2
        record.pop("take_after_minutes")
        record.pop("take_in_loss")
        record.pop("take_under_buy_stands_down")
        old = agent.from_record(record)
        assert (old.take_min_gain_fraction, old.take_after_minutes) == (0.2, 0)
        assert "@conf>=0.2G," in agent.signature(old)

    def test_a_record_from_before_the_take_at_a_loss_takes_in_profit_only(self):
        """Until 2026-10-06 the take fired in profit only. A record without
        `take_in_loss` replays that and signs as it was filed, with no `+loss`."""
        agent = rule_agent(APPLE_TRADER_KEY)
        record = agent.to_record(AppleTraderConfig(model_key="highlow"))
        record.pop("take_in_loss")
        record.pop("take_under_buy_stands_down")
        old = agent.from_record(record)
        assert not old.take_in_loss
        assert "@conf>=15m," in agent.signature(old)

    def test_a_record_from_before_the_take_under_buy_rule_keeps_buying(self):
        """Until 2026-10-22 a take at or under the buy level left the level
        armed. A record without `take_under_buy_stands_down` replays that and
        signs as it was filed, with no `+end<buy`."""
        agent = rule_agent(APPLE_TRADER_KEY)
        record = agent.to_record(AppleTraderConfig(model_key="highlow"))
        record.pop("take_under_buy_stands_down")
        old = agent.from_record(record)
        assert not old.take_under_buy_stands_down
        assert "@conf>=15m+loss," in agent.signature(old)

    def test_a_record_from_before_negative_momentum_keeps_its_turn(self):
        """From 2026-09-21 to -23 the take fired on the sigma score turning from
        positive to balanced over `momentum_fade_bars`. A record saying 15
        replays that turn and signs as it was filed, rather than picking up
        today's negative-momentum streak beside it."""
        agent = rule_agent(APPLE_TRADER_KEY)
        old = agent.from_record({
            "model_key": "highlow", "buy_k": 0.75, "sell_k": 0.10,
            "momentum_fade_bars": 15,
        })
        assert (old.momentum_fade_bars, old.negative_momentum_bars) == (15, 0)
        assert "@fade15b," in agent.signature(old)

    def test_a_record_written_today_carries_the_new_unit(self):
        agent = rule_agent(APPLE_TRADER_KEY)
        # A pair no tuning job picked a stop for, so the shared default.
        record = agent.to_record(AppleTraderConfig(model_key="highlow", ticker="AMGN"))
        assert record["stop_gain_fraction"] == 0.5 and record["stop_k"] == 0.0
        assert ",stop=E-0.5G" in agent.signature(agent.from_record(record))

    def test_a_record_from_before_the_intraday_update_replays_without_it(self):
        """The two levels used to be set at 9:35 and held all day, whatever the
        session went on to print. A record without the field describes a run
        that did that, so it must not pick up today's default -- nor sign as a
        run whose levels moved."""
        agent = rule_agent(APPLE_TRADER_KEY)
        old = agent.from_record({
            "model_key": "highlow", "buy_k": 0.75, "sell_k": 0.10,
            "stop_k": 0.2, "momentum_drop": 1.0,
        })
        assert old.breach_update == "off"
        assert "breach" not in agent.signature(old)

        today = agent.from_record(agent.to_record(AppleTraderConfig(model_key="highlow")))
        assert today.breach_update == "shift"
        assert "levels=" not in agent.signature(today)   # the default source signs nothing
        assert ",breach=shift" in agent.signature(today)
        assert agent.signature(today) != agent.signature(
            replace(today, breach_update="brownian")
        )


    def test_a_record_from_before_the_circuit_breaker_keeps_re_arming(self):
        """A session used to go on buying its levels however badly the last trade
        went, stopping only on a stop. 0 is that rule, and it signs as it did."""
        agent = rule_agent(APPLE_TRADER_KEY)
        old = agent.from_record({"model_key": "highlow", "buy_k": 0.75, "sell_k": 0.10})
        assert old.min_win_k == 0.0
        assert "min_win" not in agent.signature(old)

        today = agent.from_record(agent.to_record(AppleTraderConfig(model_key="highlow")))
        assert today.min_win_k == 0.10   # AAPL's own default
        assert ",min_win=0.1R" in agent.signature(today)

class TestDayRangeEngine:
    """The day-range rules replayed end to end on the engine.

    On HighLow, with its forecast stubbed -- `tests/test_highlow_model.py` pins
    that against the notebook -- so what this covers is the wiring: the
    strategy the model selects, the levels working over a real stored tape, and
    the opening window reaching the forecast from the dataset.
    """

    # 105.50 predicted high on a $4 average daily range puts the notebook's
    # 0.75 / 0.10 levels (pinned by `_run`) at 102.50 and 105.10, which the tape
    # below crosses in that order.
    FORECAST = {
        "pred_high": 105.5, "pred_low": 99.0, "prev_avg": 102.0,
        "adr14_abs": 4.0, "or_high": 104.1, "or_low": 103.9,
    }

    @pytest.fixture()
    def dayrange_store(self, tmp_path, monkeypatch, request):
        """A stored session that dips under the buy level and recovers through
        the sell level: five flat opening minutes the forecast is built on, a
        slide to 102.4, then a climb to 105.5.

        Written for AAPL unless the test is parameterised with another symbol
        (`indirect=True`), which is how the same session is replayed under
        another ticker the model was fitted on.
        """
        symbol = getattr(request, "param", "AAPL")
        monkeypatch.setattr(sim_data, "STORE_DIR", tmp_path / "store")
        monkeypatch.setattr(sim_data, "MANIFEST_PATH", tmp_path / "datasets.json")
        prices = (
            [104.0] * 5
            + [104.0 - 0.16 * (i + 1) for i in range(10)]   # down to ~102.4
            + [102.4 + 0.20 * (i + 1) for i in range(16)]   # back up to ~105.6
            + [105.0] * 5
        )
        bars = [
            _bar(OPEN_UTC + timedelta(minutes=i), price, volume=1000.0 + 37 * (i % 13))
            for i, price in enumerate(prices)
        ]
        sim_data._write_gz(sim_data.bars_path(symbol, DAY), bars)
        sim_data._write_gz(sim_data.daily_path(symbol), {
            "symbol": symbol, "start": "2026-05-16", "end": "2026-06-15",
            "bars": [
                _bar(datetime(2026, 6, 15, tzinfo=timezone.utc) - timedelta(days=i), 99.0)
                for i in range(30, 0, -1)
            ],
        })
        return symbol

    def _stub_model(self, monkeypatch) -> dict:
        """The bundle and the forecast, replaced at the model module so the
        registry, the config check and the trader all see the stub."""
        highlow = pytest.importorskip("agent_stonks.highlow_model")
        bundle = {
            "kind": "highlow", "model": None, "metadata": {}, "daily_models": ["lgbm", "nbeats"],
            "opening_minutes": 5, "opening_feed": "sip", "lookback": 32,
            "trained_at": "2026-09-15",
        }
        seen: dict = {}

        def forecast(bundle_, ticker, opening, session_date, key=None, secret=None):
            seen["ticker"] = ticker
            seen["opening"] = opening
            return dict(self.FORECAST)

        monkeypatch.setattr(highlow, "load_bundle", lambda ticker=None: bundle)
        monkeypatch.setattr(highlow, "forecast_session", forecast)
        return seen

    def _run(self, monkeypatch, rule_config: "dict | None" = None, symbol: str = "AAPL"):
        seen = self._stub_model(monkeypatch)
        rules = {
            "model_key": "highlow", "ticker": symbol, "buy_k": 0.75, "sell_k": 0.10,
            # Written out, like a record made today: the tape here dives
            # straight to the buy level, which the confirmation would not buy.
            "momentum_confirmation_bars": 0,
            **(rule_config or {}),
        }
        market = SimMarket([symbol], [DAY])
        config = SimulationConfig(
            personality=APPLE_TRADER_KEY, provider=RULE_PROVIDER,
            model=config_signature(AppleTraderConfig(**rules)), api_key="",
            symbols=[symbol], days=[DAY], starting_cash=10_000.0, rule_config=rules,
        )
        return seen, SimulationEngine(market, config).run()

    def test_buys_the_dip_under_the_buy_level_and_sells_at_the_target(
        self, dayrange_store, monkeypatch
    ):
        _, result = self._run(monkeypatch)
        assert result.error is None
        actions = [(d["action"], d["status"]) for d in result.decisions]
        assert actions[:2] == [("buy", "filled"), ("sell", "filled")]
        buy, sell = result.decisions[0], result.decisions[1]
        assert "102.50" in buy["reasoning"]
        assert "Target" in sell["reasoning"]
        assert float(buy["price"]) <= 102.6
        assert float(sell["price"]) >= 105.0
        assert parse_ts(sell["ts"]) > parse_ts(buy["ts"])

    def test_moving_the_levels_moves_the_fills(self, dayrange_store, monkeypatch):
        """The two knobs are the strategy: a shallower buy distance enters
        higher up the slide, and an earlier sell exits sooner."""
        _, deep = self._run(monkeypatch)
        _, shallow = self._run(monkeypatch, {"buy_k": 0.2, "sell_k": 0.05})
        assert float(shallow.decisions[0]["price"]) > float(deep.decisions[0]["price"])
        assert parse_ts(shallow.decisions[0]["ts"]) < parse_ts(deep.decisions[0]["ts"])

    def test_the_forecast_is_built_on_the_first_five_stored_minutes(
        self, dayrange_store, monkeypatch
    ):
        seen, _ = self._run(monkeypatch)
        opening = seen["opening"]
        assert len(opening) == 5
        assert opening.index[0].strftime("%H:%M") == "09:30"
        assert opening.index[-1].strftime("%H:%M") == "09:34"

    def test_a_missing_bundle_fails_loudly(self, dayrange_store, monkeypatch):
        highlow = pytest.importorskip("agent_stonks.highlow_model")
        monkeypatch.setattr(highlow, "load_bundle", lambda ticker=None: None)
        market = SimMarket(["AAPL"], [DAY])
        config = SimulationConfig(
            personality=APPLE_TRADER_KEY, provider=RULE_PROVIDER, model="rules",
            api_key="", symbols=["AAPL"], days=[DAY],
            rule_config={"model_key": "highlow"},
        )
        result = SimulationEngine(market, config).run()
        error = result.error or ""
        assert "highlow15m_AAPL.joblib" in error
        assert "PyTorch" in error

    @pytest.mark.parametrize("dayrange_store", ["INTC", "MU"], indirect=True)
    def test_the_retrained_symbols_replay_on_the_same_day_loop(
        self, dayrange_store, monkeypatch
    ):
        """HighLow was fitted per ticker, so INTC and MU are the same strategy
        on another tape -- nothing about the loop, the levels or the ledger
        changes, and the run is filed under its own symbol."""
        symbol = dayrange_store
        seen, result = self._run(monkeypatch, symbol=symbol)
        assert result.error is None
        assert [d["symbol"] for d in result.decisions][:2] == [symbol, symbol]
        assert result.config_summary["rule_config"]["ticker"] == symbol
        # The opening window came from that symbol's stored bars -- there are
        # no AAPL bars in this dataset at all, so a path still hard-coded to
        # AAPL could not have produced a forecast.
        assert seen["ticker"] == symbol
        assert len(seen["opening"]) == 5

    def test_a_model_cannot_be_pointed_at_a_symbol_it_was_not_fitted_on(
        self, dayrange_store, monkeypatch
    ):
        """The pairing check reaches SimLab through the same `config_error`
        the live loop uses, so a record naming one cannot be replayed."""
        market = SimMarket(["MSFT"], [DAY])
        config = SimulationConfig(
            personality=APPLE_TRADER_KEY, provider=RULE_PROVIDER, model="rules",
            api_key="", symbols=["MSFT"], days=[DAY],
            rule_config={"model_key": "highlow", "ticker": "MSFT"},
        )
        error = SimulationEngine(market, config).run().error or ""
        assert "cannot trade MSFT" in error and "AAPL, INTC, MU, NVDA, AMGN, TMO, AMD, MCD only" in error

    def test_the_dataset_is_checked_against_the_configured_symbol(
        self, dayrange_store, monkeypatch
    ):
        """An AAPL dataset and an INTC config is a run that cannot trade."""
        self._stub_model(monkeypatch)
        market = SimMarket(["AAPL"], [DAY])
        config = SimulationConfig(
            personality=APPLE_TRADER_KEY, provider=RULE_PROVIDER, model="rules",
            api_key="", symbols=["AAPL"], days=[DAY],
            rule_config={"model_key": "highlow", "ticker": "INTC"},
        )
        assert "only trades INTC" in (SimulationEngine(market, config).run().error or "")

    def test_the_strategy_leads_the_configuration_signature(self, dayrange_store, monkeypatch):
        """Results groups on this string. A day-range run and a momentum run
        are different strategies, not two settings of one."""
        _, result = self._run(monkeypatch)
        assert result.config_summary["rule_based"] is True
        assert config_signature(
            AppleTraderConfig(model_key="highlow")
        ).startswith("highlow_AAPL(buy=")

    def _store_last_week(self, symbol="AAPL"):
        """The Friday before DAY, moving $0.50 a minute either way: a neutral
        band of +-$0.05."""
        friday = OPEN_UTC - timedelta(days=3)
        bars = [_bar(friday + timedelta(minutes=i), 100.0 + 0.5 * (i % 2)) for i in range(40)]
        sim_data._write_gz(sim_data.bars_path(symbol, date(2026, 6, 12)), bars)

    def test_the_momentum_confirmation_replays_from_the_stored_week(
        self, dayrange_store, monkeypatch
    ):
        """On, over its own tape: a slide under the $102.50 buy level that is
        not bought, a turn that is (101.95: -0.02 a bar over 3, neutral; change
        +0.10, positive -- "about to start rising"), a climb held through the
        $105.10 sell level, and the sale once the top flattens out."""
        self._store_last_week()
        prices = (
            [104.0] * 5
            + [104.0 - 0.2 * (i + 1) for i in range(10)]    # down to 102.0
            + [101.9, 101.85, 101.95]                        # the turn
            + [101.95 + 0.25 * (i + 1) for i in range(15)]   # up to 105.7
            + [105.5] * 5
        )
        sim_data._write_gz(sim_data.bars_path("AAPL", DAY), [
            _bar(OPEN_UTC + timedelta(minutes=i), price) for i, price in enumerate(prices)
        ])
        _, plain = self._run(monkeypatch)
        _, confirmed = self._run(monkeypatch, {"momentum_confirmation_bars": 3})
        assert confirmed.error is None
        fills = [d for d in confirmed.decisions if d["status"] == "filled"]
        assert [d["action"] for d in fills] == ["buy", "sell"]
        plain_fills = [d for d in plain.decisions if d["status"] == "filled"]
        # Bought at the turn, after the plain rule bought the slide.
        assert parse_ts(fills[0]["ts"]) > parse_ts(plain_fills[0]["ts"])
        assert float(fills[0]["price"]) == pytest.approx(101.95)
        # Held past the level while the climb went on, sold when it stopped.
        assert "Target" in fills[1]["reasoning"]
        assert float(fills[1]["price"]) == pytest.approx(105.5)
        assert ",confirm=3b" in confirmed.config_summary["model"]

    def test_without_last_week_the_confirmation_trades_nothing(
        self, dayrange_store, monkeypatch
    ):
        _, result = self._run(monkeypatch, {"momentum_confirmation_bars": 3})
        assert result.error is None
        assert not [d for d in result.decisions if d["status"] == "filled"]

    def test_the_managed_exit_reaches_the_trader_through_the_record(
        self, dayrange_store, monkeypatch
    ):
        """A record with the exit on replays with it -- the momentum score
        computed over the stored session -- and still trades the tape."""
        _, result = self._run(
            monkeypatch,
            {"stop_gain_fraction": 0.5, "negative_momentum_bars": 15, "hold_min_gain_k": 0.3},
        )
        assert result.error is None
        assert result.config_summary["rule_config"]["stop_gain_fraction"] == 0.5
        fills = [d for d in result.decisions if d["status"] == "filled"]
        assert fills[0]["action"] == "buy"
        assert fills[-1]["action"] == "sell"

    # --- the race (`agent_stonks.orchestra`) on the same engine -------------

    def _run_race(
        self, monkeypatch, racers: "list[dict]", symbols: "list[str]",
        selection: "dict | None" = None,
    ):
        from agent_stonks.orchestra import ORCHESTRA_KEY

        self._stub_model(monkeypatch)
        record = {"racers": [
            {"model_key": "highlow", "buy_k": 0.75, "sell_k": 0.10,
             "momentum_confirmation_bars": 0, **r}
            for r in racers
        ], "selection": selection}
        agent = rule_agent(ORCHESTRA_KEY)
        config = SimulationConfig(
            personality=ORCHESTRA_KEY, provider=RULE_PROVIDER,
            model=agent.signature(agent.from_record(record)), api_key="",
            symbols=symbols, days=[DAY], starting_cash=10_000.0, rule_config=record,
        )
        return SimulationEngine(SimMarket(symbols, [DAY]), config).run()

    def test_a_race_of_one_replays_exactly_as_apple_trader(self, dayrange_store, monkeypatch):
        _, single = self._run(monkeypatch)
        raced = self._run_race(monkeypatch, [{"ticker": "AAPL"}], ["AAPL"])
        assert single.error is None and raced.error is None
        strip = lambda ds: [  # noqa: E731
            (d["ts"], d["symbol"], d["action"], d["status"], d["price"], d["filled_quantity"])
            for d in ds
        ]
        assert strip(raced.decisions) == strip(single.decisions)
        assert raced.final_value == pytest.approx(single.final_value)

    @pytest.mark.parametrize("bias, trades", [("neutral", True), ("bearish", False)])
    def test_the_0934_pick_replays_from_the_cached_briefing(
        self, dayrange_store, monkeypatch, tmp_path, bias, trades
    ):
        """The selection reads the briefing cached for the replayed day -- here
        a confidently bearish one keeps the only pair out -- and never writes one."""
        from simlab import session_context

        monkeypatch.setattr(session_context, "BRIEFING_DIR", tmp_path / "briefings")
        monkeypatch.setattr(session_context, "earnings_dates", lambda symbol, fetch=None: [])
        path = session_context.briefing_path("AAPL", DAY.isoformat(), "gemini", "m")
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"bias": bias, "confidence": "high"}))
        result = self._run_race(
            monkeypatch, [{"ticker": "AAPL"}], ["AAPL"],
            selection={"max_pairs": 1, "briefing_provider": "gemini", "briefing_model": "m"},
        )
        assert result.error is None
        assert bool([d for d in result.decisions if d["status"] == "filled"]) == trades
        line = next(e["text"] for e in result.agent_log if e["text"].startswith("Candidates at 09:34"))
        assert ("Left out: AAPL · HighLow — bearish briefing, high confidence" in line) == (not trades)
        assert ",brief=gemini/m)" in result.config_summary["model"]
        assert len(list((tmp_path / "briefings").rglob("*.json"))) == 1

    def test_a_race_needs_every_racers_symbol_in_the_dataset(
        self, dayrange_store, monkeypatch
    ):
        result = self._run_race(
            monkeypatch, [{"ticker": "AAPL"}, {"ticker": "INTC"}], ["AAPL"],
        )
        assert "trades AAPL, INTC" in (result.error or "")

    def test_a_orchestra_record_round_trips_and_signs_every_pair(self):
        from agent_stonks.orchestra import ORCHESTRA_KEY, build_orchestra_config

        agent = rule_agent(ORCHESTRA_KEY)
        race = build_orchestra_config(["AAPL:highlow", "INTC:highlow"], AppleTraderConfig())
        back = agent.from_record(json.loads(json.dumps(agent.to_record(race))))
        assert back == race
        assert agent.symbols(back) == ["AAPL", "INTC"]
        assert agent.signature(back).startswith("orchestra[highlow_AAPL@")


class TestRuleAgentRegistry:
    """What the engine, the runner and the UI rely on being true of *every*
    rule agent, so adding one cannot half-wire it."""

    def test_every_rule_agent_is_replayable(self):
        assert set(RULE_AGENTS) == {APPLE_TRADER_KEY, "orchestra", "pear_trader"}
        for key, agent in RULE_AGENTS.items():
            assert agent.key == key
            assert agent.default_ticker and agent.label
            # The symbol is asked of a config, not of the agent, so the engine's
            # dataset check reads whatever instrument the config picked.
            assert agent.ticker(agent.from_record(None)) == agent.default_ticker
            # Prompt-driven and rule-driven are the two kinds of agent, and no
            # agent is both: the UI splits the picker on exactly this.
            assert not sim_prompts.has_prompt(key)

    def test_a_config_survives_the_experiment_record(self):
        for agent in RULE_AGENTS.values():
            defaults = agent.from_record(None)
            record = json.loads(json.dumps(agent.to_record(defaults)))
            assert agent.from_record(record) == defaults

    def test_signatures_separate_configurations(self):
        # Results groups runs on this string, so two rule sets that trade
        # differently must not collapse into one "already tested" row. Signed
        # on the day-range model, whose signature reads no threshold and so
        # needs no bundle on disk to answer.
        agent = rule_agent(APPLE_TRADER_KEY)
        base = agent.from_record({"model_key": "highlow"})
        assert agent.signature(base) == agent.signature(
            agent.from_record({"model_key": "highlow"})
        )
        for field, value in (
            ("buy_k", 0.2), ("sell_k", 0.3), ("position_pct", 50.0),
            ("stop_k", 0.5), ("momentum_drop", 2.0), ("momentum_fade_bars", 10),
            ("negative_momentum_bars", 10),
        ):
            other = replace(base, **{field: value})
            assert agent.signature(other) != agent.signature(base), field


class TestOracle:
    def test_best_round_trip_orders_matter(self):
        assert sim_results.oracle_best_round_trip([105, 100, 104]) == pytest.approx(4.0)
        assert sim_results.oracle_best_round_trip([105, 104, 103]) == 0.0
        assert sim_results.oracle_best_round_trip([]) == 0.0


class TestJudgeContext:
    def test_entry_context_includes_tape_and_outcome(self, store):
        market, result = _run_sim(store)
        buy = result.decisions[2]
        exit_decision = _first_exit_after(buy, result.decisions)
        assert exit_decision is not None and exit_decision["action"] == "sell"
        context = _entry_context(buy, exit_decision, market)
        assert "ENTRY: buy" in context
        assert "TAPE BEFORE ENTRY" in context
        assert "max favorable excursion" in context
        assert "EXIT: sold" in context

    def test_run_reviewer_sees_why_the_agent_stood_aside(self):
        """A no-trade session used to reach the reviewer as a row of zeros, so it
        could only say "cannot verify" -- now it gets the stand-aside records
        and the plans that were armed."""
        def alert(minute, reason=None):
            return {
                "ts": f"2026-09-17T14:{minute:02d}:00+00:00", "symbol": "AAPL", "action": "alert",
                "reasoning": "no setup", "alerts": [
                    {"symbol": "AAPL", "field": "last_price", "condition": "below", "value": 330.0}
                ],
                "stand_aside": (
                    {"reason": reason, "evidence": {"rvol_pace_armable": 0.7, "atr": 0.3}} if reason else None
                ),
            }
        decisions = [alert(m, "no_actionable_level") for m in range(30)] + [
            alert(31, "reward_risk_fails"),
            alert(32),
            {"ts": "2026-09-17T14:40:00+00:00", "symbol": "AAPL", "action": "tactics",
             "tactics": ["buy 10 AAPL when previous_minute_close above 335.6"]},
        ]

        lines = _non_trading_context(decisions)
        text = "\n".join(lines)

        assert "32 finalized with an alert, 1 conditional plans armed" in text
        assert "no_actionable_level x30, reward_risk_fails x1" in text
        assert "1 alert decisions carry no stand-aside record" in text
        assert "STAND-ASIDE SAMPLE (12 of 31)" in text
        assert "previous_minute_close above 335.6" in text

    def test_run_reviewer_context_is_empty_without_non_trading_cycles(self):
        assert _non_trading_context([{"action": "buy", "status": "filled"}]) == []


class TestPatches:
    def test_market_indicators_clip_to_sim_time(self, store):
        sim_data._write_gz(sim_data.market_path(), {
            "spy": [
                {"date": "2026-06-12", "close": 500.0},
                {"date": "2026-06-15", "close": 501.0},
                {"date": "2026-06-16", "close": 502.0},
            ],
            "vix": [{"date": "2026-06-15", "close": 15.0}],
            "vix3m": [],
        })
        market = SimMarket(["TEST"], [DAY])
        from agent_stonks import historical

        with simulation_context(market):
            clock.set_simulated(OPEN_UTC)
            series = historical.fetch_market_indicators()
            # 2026-06-16 is the future from the pinned clock -- must be clipped.
            assert list(series["spy"].values) == [500.0, 501.0]
            assert float(series["vix"].iloc[-1]) == 15.0
        assert not clock.is_simulated()

    def test_the_daily_history_a_session_model_reads_is_dataset_backed(self, store):
        """Live this is a yfinance download of the last 420 days. Inside a
        simulation it has to be the stored bars, clipped to the simulated day,
        or a per-session model forecasts today off a history that runs to
        wall-clock today."""
        from agent_stonks import historical

        stored = sim_data._read_gz(sim_data.daily_path("TEST"))
        stored["bars"].append(_bar(datetime(2026, 6, 15, tzinfo=timezone.utc), 123.0))
        sim_data._write_gz(sim_data.daily_path("TEST"), stored)

        with simulation_context(SimMarket(["TEST"], [DAY])):
            clock.set_simulated(OPEN_UTC + timedelta(minutes=10))
            bars = historical.fetch_daily_ohlc_bars("TEST")
            assert bars and all(str(b["t"])[:10] < "2026-06-15" for b in bars)
            assert set(bars[0]) == {"t", "o", "h", "l", "c", "v"}
            assert historical.fetch_session_open("TEST") == pytest.approx(122.95)

    def test_no_options_chain_is_fetched_for_a_past_day(self, store):
        from agent_stonks import gamma_history

        with simulation_context(SimMarket(["TEST"], [DAY])):
            # Apple Trader's negative-gamma rule asks for a fresh chain each
            # cycle; a replay reads only the net gamma the live app kept.
            assert gamma_history.refresh_chain(object()) is None

    def test_patches_are_restored(self, store):
        from agent_stonks import historical

        original = historical.fetch_market_indicators
        with simulation_context(SimMarket(["TEST"], [DAY])):
            assert historical.fetch_market_indicators is not original
        assert historical.fetch_market_indicators is original


class TestPrompts:
    def test_override_roundtrip(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sim_prompts, "PROMPTS_DIR", tmp_path / "prompts")
        assert sim_prompts.get_prompt("momentum") == sim_prompts.default_prompt("momentum")
        assert not sim_prompts.has_override("momentum")
        sim_prompts.save_override("momentum", "You are a test agent.")
        assert sim_prompts.get_prompt("momentum") == "You are a test agent."
        sim_prompts.reset_override("momentum")
        assert sim_prompts.get_prompt("momentum") == sim_prompts.default_prompt("momentum")

    def test_unknown_personality_rejected(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sim_prompts, "PROMPTS_DIR", tmp_path / "prompts")
        with pytest.raises(KeyError):
            sim_prompts.save_override("nope", "x")

    def test_the_rule_agent_has_no_prompt(self, tmp_path, monkeypatch):
        """It is configured by numbers, not text, so every prompt helper is a
        no-op for it rather than a KeyError."""
        monkeypatch.setattr(sim_prompts, "PROMPTS_DIR", tmp_path / "prompts")
        assert not sim_prompts.has_prompt(APPLE_TRADER_KEY)
        assert sim_prompts.get_prompt(APPLE_TRADER_KEY) == ""
        assert not sim_prompts.has_override(APPLE_TRADER_KEY)
        assert sim_prompts.get_override(APPLE_TRADER_KEY) is None


class TestExperiments:
    @pytest.fixture(autouse=True)
    def exp_store(self, tmp_path, monkeypatch):
        from simlab import experiments as sim_experiments

        monkeypatch.setattr(sim_experiments, "EXPERIMENTS_DIR", tmp_path / "experiments")
        self.experiments = sim_experiments

    def _submit(self, **overrides):
        config = {
            "personality": "momentum", "provider": "openai", "model": "gpt-test",
            "api_key": "sk-secret", "symbols": ["TEST"], "days": [DAY.isoformat()],
            "starting_cash": 100_000.0,
            "max_cycles_per_day": 40, "system_prompt_override": None,
            "run_judge": False,
        }
        config.update(overrides)
        return self.experiments.submit("ds1", config)

    def test_submit_and_finalize_scrubs_api_key(self):
        exp = self._submit(judge_api_key="sk-judge")
        assert exp["status"] == self.experiments.WAITING
        stored = self.experiments.get_experiment(exp["experiment_id"])
        assert stored["config"]["api_key"] == "sk-secret"

        done = self.experiments.finalize(
            exp["experiment_id"], self.experiments.FINISHED, run_id="run-1",
            result_summary={"return_pct": 1.5},
        )
        assert done["status"] == self.experiments.FINISHED
        assert done["run_id"] == "run-1"
        assert done["config"]["api_key"] == ""
        assert done["config"]["judge_api_key"] == ""
        assert done["finished_at"] is not None

    def test_tick_spawns_up_to_limit_oldest_first(self, monkeypatch):
        first = self._submit()
        second = self._submit()
        third = self._submit()
        spawned = []
        monkeypatch.setattr(self.experiments, "spawn", spawned.append)
        self.experiments.tick(max_parallel=2)
        assert spawned == [first["experiment_id"], second["experiment_id"]]
        assert third["experiment_id"] not in spawned

    def test_tick_counts_running_against_limit(self, monkeypatch):
        running = self._submit()
        self.experiments.update(
            running["experiment_id"], status=self.experiments.RUNNING, pid=99999999
        )
        waiting = self._submit()
        spawned = []
        monkeypatch.setattr(self.experiments, "spawn", spawned.append)
        monkeypatch.setattr(self.experiments, "_pid_alive", lambda pid: True)
        self.experiments.tick(max_parallel=1)
        assert spawned == []
        self.experiments.tick(max_parallel=2)
        assert spawned == [waiting["experiment_id"]]

    def test_stop_kills_the_worker_and_finalizes(self, monkeypatch):
        exp = self._submit()
        self.experiments.update(
            exp["experiment_id"], status=self.experiments.RUNNING, pid=4242
        )
        killed = []
        monkeypatch.setattr(self.experiments, "_pid_alive", lambda pid: True)
        monkeypatch.setattr(self.experiments.os, "getpgid", lambda pid: pid)
        monkeypatch.setattr(
            self.experiments.os, "killpg", lambda pgid, sig: killed.append((pgid, sig))
        )
        stopped = self.experiments.stop(exp["experiment_id"])
        assert killed == [(4242, self.experiments.signal.SIGTERM)]
        assert stopped["status"] == self.experiments.FAILED
        assert stopped["error"] == self.experiments.STOPPED_ERROR
        assert stopped["config"]["api_key"] == ""

    def test_stop_leaves_a_finished_experiment_alone(self, monkeypatch):
        exp = self._submit()
        self.experiments.finalize(
            exp["experiment_id"], self.experiments.FINISHED, run_id="run-1"
        )
        monkeypatch.setattr(self.experiments, "_pid_alive", lambda pid: True)
        untouched = self.experiments.stop(exp["experiment_id"])
        assert untouched["status"] == self.experiments.FINISHED
        assert untouched["run_id"] == "run-1"
        assert untouched["error"] is None

    def test_stop_finalizes_a_waiting_experiment_without_a_worker(self):
        exp = self._submit()
        stopped = self.experiments.stop(exp["experiment_id"])
        assert stopped["status"] == self.experiments.FAILED
        assert stopped["error"] == self.experiments.STOPPED_ERROR

    def test_stopped_experiment_is_not_reaped_again(self, monkeypatch):
        exp = self._submit()
        self.experiments.update(
            exp["experiment_id"], status=self.experiments.RUNNING, pid=4242
        )
        monkeypatch.setattr(self.experiments, "_pid_alive", lambda pid: False)
        monkeypatch.setattr(self.experiments, "spawn", lambda _id: None)
        self.experiments.stop(exp["experiment_id"])
        self.experiments.tick(max_parallel=1)
        after = self.experiments.get_experiment(exp["experiment_id"])
        assert after["error"] == self.experiments.STOPPED_ERROR

    def test_tick_reaps_dead_workers(self, monkeypatch):
        exp = self._submit()
        self.experiments.update(
            exp["experiment_id"], status=self.experiments.RUNNING, pid=99999999
        )
        monkeypatch.setattr(self.experiments, "_pid_alive", lambda pid: False)
        monkeypatch.setattr(self.experiments, "spawn", lambda _id: None)
        self.experiments.tick(max_parallel=1)
        reaped = self.experiments.get_experiment(exp["experiment_id"])
        assert reaped["status"] == self.experiments.FAILED
        assert "died" in reaped["error"]

    def test_clear_finished_keeps_active(self):
        active = self._submit()
        done = self._submit()
        self.experiments.finalize(done["experiment_id"], self.experiments.FINISHED)
        assert self.experiments.clear_finished() == 1
        ids = [e["experiment_id"] for e in self.experiments.list_experiments()]
        assert ids == [active["experiment_id"]]


class TestBreakdown:
    def _run(self, model="gpt-a", dataset="ds1", personality="momentum",
             return_pct=1.0, efficiency=0.5, judge_score=7.0):
        record = {
            "dataset": dataset,
            "config_summary": {"provider": "openai", "model": model, "personality": personality},
            "summary": {"return_pct": return_pct, "profit_efficiency": efficiency},
        }
        if judge_score is not None:
            record["judge"] = {"overall_score": judge_score}
        return record

    def test_groups_by_model(self):
        rows = sim_results.breakdown(
            [
                self._run(model="gpt-a", return_pct=2.0, efficiency=0.8, judge_score=8.0),
                self._run(model="gpt-a", return_pct=0.0, efficiency=0.2, judge_score=None),
                self._run(model="gpt-b", return_pct=-1.0, efficiency=0.1),
            ],
            by="model",
        )
        assert [r["group"] for r in rows] == ["openai/gpt-a", "openai/gpt-b"]
        top = rows[0]
        assert top["runs"] == 2
        assert top["avg_return_pct"] == 1.0
        assert top["best_return_pct"] == 2.0
        assert top["avg_profit_efficiency"] == 0.5
        assert top["avg_judge_score"] == 8.0  # unjudged run skipped

    def test_groups_by_dataset_and_agent(self):
        runs = [
            self._run(dataset="ds1", personality="momentum"),
            self._run(dataset="ds2", personality="contrarian", efficiency=None),
        ]
        by_dataset = sim_results.breakdown(runs, by="dataset")
        assert {r["group"] for r in by_dataset} == {"ds1", "ds2"}
        by_agent = sim_results.breakdown(runs, by="agent")
        assert {r["group"] for r in by_agent} == {"momentum", "contrarian"}
        no_eff = next(r for r in by_agent if r["group"] == "contrarian")
        assert no_eff["avg_profit_efficiency"] is None
        # None-efficiency groups sort after scored ones.
        assert by_agent[-1]["group"] == "contrarian"

    def test_best_run_names_the_winning_run(self):
        rows = sim_results.breakdown(
            [
                self._run(model="gpt-a", dataset="ds1", personality="momentum", return_pct=2.0),
                self._run(model="gpt-a", dataset="ds2", personality="breakout", return_pct=5.0),
            ],
            by="model",
        )
        best = rows[0]["best_run"]
        assert rows[0]["best_return_pct"] == 5.0
        assert best["return_pct"] == 5.0
        assert (best["provider"], best["model"]) == ("openai", "gpt-a")
        assert best["personality"] == "breakout"
        assert best["dataset"] == "ds2"

    def test_best_run_absent_without_returns(self):
        rows = sim_results.breakdown([self._run(return_pct=None)], by="model")
        assert rows[0]["best_return_pct"] is None
        assert rows[0]["best_run"] is None

    def test_unknown_dimension_rejected(self):
        with pytest.raises(ValueError):
            sim_results.breakdown([], by="provider-only")

    def test_return_per_session_divides_by_every_session(self):
        record = self._run(return_pct=2.5)
        record["config_summary"]["days"] = ["2026-10-19", "2026-10-20", "2026-10-21",
                                            "2026-10-22", "2026-10-23"]
        assert sim_results.return_per_session(record) == pytest.approx(0.5)
        assert sim_results.return_per_session(self._run(return_pct=2.5)) is None  # no days
        record["summary"]["return_pct"] = None
        assert sim_results.return_per_session(record) is None


class TestInstrumentBreakdown:
    """Which symbol a stored run is filed under, and why it is one row.

    A rule run's setup names its instrument; an LLM run trades whatever basket
    it was handed. Both have to land somewhere honest without a whole-run
    return ever being counted under more than one symbol.
    """

    def _run(self, symbols=("AAPL",), ticker=None, return_pct=1.0, **extra):
        config = {
            "provider": "openai", "model": "gpt-a", "personality": "momentum",
            "symbols": list(symbols),
        }
        if ticker is not None:
            config["rule_based"] = True
            config["rule_config"] = {"ticker": ticker}
        config.update(extra)
        return {
            "run_id": "r1",
            "dataset": "ds1",
            "config_summary": config,
            "summary": {"return_pct": return_pct, "profit_efficiency": 0.5},
        }

    def test_a_single_symbol_run_is_that_instrument(self):
        assert sim_results.instrument_key(self._run(symbols=["GOOGL"])) == "GOOGL"

    def test_a_rule_setup_names_the_instrument(self):
        assert sim_results.instrument_key(
            self._run(symbols=["AAPL"], ticker="INTC")
        ) == "INTC"

    def test_a_legacy_rule_run_is_filed_under_what_it_traded(self):
        """Runs stored before the Simulate tab narrowed a rule experiment's
        symbols carry the whole basket they were handed. The setup's ticker is
        what that run actually traded, and reading the basket instead would
        file an ordinary AAPL run under "several"."""
        record = self._run(symbols=["NVDA", "AAPL", "GOOGL", "INTC"], ticker="AAPL")
        assert sim_results.instrument_key(record) == "AAPL"

    def test_a_basket_run_gets_its_own_row(self):
        """Only an LLM agent can produce one. Its return is a fact about the
        basket, so attributing it to each symbol would count it four times."""
        record = self._run(symbols=["NVDA", "AAPL", "GOOGL", "INTC"])
        assert sim_results.instrument_key(record) == sim_results.MULTI_INSTRUMENT

    def test_a_record_without_symbols_is_not_lost(self):
        assert sim_results.instrument_key({}) == sim_results.UNKNOWN_INSTRUMENT

    def test_symbols_are_normalised(self):
        assert sim_results.instrument_key(self._run(symbols=[" spy "])) == "SPY"
        assert sim_results.instrument_key(
            self._run(symbols=["AAPL"], ticker=" intc ")
        ) == "INTC"

    def test_runs_group_by_instrument(self):
        rows = sim_results.breakdown(
            [
                self._run(symbols=["AAPL"], return_pct=2.0),
                self._run(symbols=["AAPL"], return_pct=0.0),
                self._run(symbols=["INTC"], return_pct=5.0),
            ],
            by="instrument",
        )
        by_group = {r["group"]: r for r in rows}
        assert set(by_group) == {"AAPL", "INTC"}
        assert by_group["AAPL"]["runs"] == 2
        assert by_group["AAPL"]["avg_return_pct"] == 1.0
        assert by_group["INTC"]["runs"] == 1
        assert by_group["INTC"]["best_return_pct"] == 5.0

    def test_every_run_lands_in_exactly_one_group(self):
        """What keeps the instrument rows readable beside the other three:
        the columns mean the same thing in every view because a run is counted
        once, whatever it was handed."""
        runs = [
            self._run(symbols=["AAPL"]),
            self._run(symbols=["AAPL"], ticker="GOOGL"),
            self._run(symbols=["NVDA", "META"]),
            self._run(symbols=[]),
        ]
        rows = sim_results.breakdown(runs, by="instrument")
        assert sum(r["runs"] for r in rows) == len(runs)

    def test_the_winning_run_names_its_instrument(self):
        """In a breakdown along any other dimension the instrument is invisible,
        which is what the best-run tooltip is for."""
        rows = sim_results.breakdown(
            [
                self._run(symbols=["AAPL"], return_pct=2.0),
                self._run(symbols=["INTC"], return_pct=9.0),
            ],
            by="model",
        )
        assert rows[0]["best_run"]["instrument"] == "INTC"

    def test_instrument_is_an_offered_dimension(self):
        assert "instrument" in sim_results.BREAKDOWN_DIMENSIONS
        assert set(sim_app._BREAKDOWN_DIMENSIONS.values()) <= set(
            sim_results.BREAKDOWN_DIMENSIONS
        )
        assert "instrument" in sim_app._BREAKDOWN_DIMENSIONS.values()


class TestDecisionTrigger:
    """What fired a fill, named in two or three words.

    The strings below are copied verbatim from `apple_trader` and the tactic
    executor -- the whole classifier is a bet on
    those openings, so the test has to be a sample of the real thing rather
    than a paraphrase. If a trader is reworded, this fails and the tag is
    updated; the failure mode in the app meanwhile is a missing headline, never
    a wrong one.
    """

    def _reason(self, text):
        return {"action": "sell", "reasoning": text}

    def test_the_day_range_stop_is_named(self):
        """Its reason reads "the bar traded down to" like the buy's does, so it
        has to be told apart before the buy level is."""
        assert sim_results.decision_trigger(self._reason(
            "Stop loss: the bar traded down to $99.70, at or through the $99.75 stop "
            "(half the predicted gain, $3.25, under the $103.00 fill). The day is not "
            "going the way the forecast said, so the position is closed at market "
            "(-3.20%) and nothing more is bought this session."
        )) == "Stop loss"

    def test_the_day_range_levels_are_named_apart(self):
        buy = sim_results.decision_trigger(self._reason(
            "The bar traded down to $341.16, at or through the $341.42 buy level — "
            "0.75 average daily ranges ($6.34 each) below the $346.17 high."
        ))
        sell = sim_results.decision_trigger(self._reason(
            "Target: the bar traded up to $88.83, at or through the $88.63 sell "
            "level (H − 0.15 × ADR). Selling at market (+2.90%)."
        ))
        assert buy == "Predicted-range buy level"
        assert sell == "Predicted-range sell level"

    def test_the_closing_bell_is_not_a_signal(self):
        """Worth its own tag: a flatten at the close says nothing about the
        strategy, and reading it as an exit signal would misjudge the run."""
        assert sim_results.decision_trigger(self._reason(
            "Session ends in 5 min. Momentum, regimes and every model feature are "
            "intraday, so the position is flattened rather than carried overnight."
        )) == "Flattened at the close"

    def test_an_llm_tactic_fill_is_named(self):
        assert sim_results.decision_trigger(self._reason(
            "Tactics triggered (last_price below 304.4569 held 60s): Reassess "
            "sustained lower 2σ stretch."
        )) == "Armed tactic"

    def test_an_unrecognised_reason_gets_no_tag(self):
        """The safe failure: a reworded trader loses its headline and keeps its
        prose. A wrong tag would be worse than none."""
        assert sim_results.decision_trigger(self._reason(
            "Exit the full position now. Trajectory overrides the volume levels."
        )) == ""

    def test_a_decision_without_a_reason_gets_no_tag(self):
        assert sim_results.decision_trigger({"action": "buy"}) == ""
        assert sim_results.decision_trigger({}) == ""


class TestDecisionHover:
    """The marker tooltip. What was traded, and the condition that fired."""

    def _fill(self, **over):
        return {
            "ts": "2026-08-31T18:14:00+00:00", "symbol": "INTC", "action": "buy",
            "filled_quantity": 556.9882, "price": 89.76850128173828,
            "status": "filled",
            "reasoning": "Trailing stop: $89.46 is -0.52% off the $89.93 high.",
            **over,
        }

    def test_it_leads_with_the_trade(self):
        card = sim_app._decision_hover(self._fill())
        assert "<b>BUY</b>" in card
        assert "$89.77" in card
        assert "2026-08-31 18:14" in card

    def test_fractional_shares_keep_their_precision(self):
        """The fraction is what the position-sizing rule chose, not noise."""
        assert "556.9882 sh" in sim_app._decision_hover(self._fill())
        assert "3.2849 sh" in sim_app._decision_hover(
            self._fill(filled_quantity=3.2848810798042805)
        )

    def test_a_whole_share_count_is_not_padded(self):
        assert "10 sh" in sim_app._decision_hover(self._fill(filled_quantity=10.0))

    def test_it_carries_the_trigger_and_the_reason(self):
        card = sim_app._decision_hover(self._fill())
        assert "Trailing stop" in card
        assert "-0.52% off the $89.93 high" in card.replace("<br>", " ")

    def test_the_reason_is_wrapped(self):
        """Plotly sizes a hover label to its longest line, so an unwrapped
        400-character reason is a tooltip wider than the chart."""
        card = sim_app._decision_hover(self._fill(reasoning="word " * 200))
        assert all(
            len(line) <= sim_app._HOVER_WIDTH + 10 for line in card.split("<br>")
        )

    def test_a_very_long_reason_is_capped(self):
        """An LLM can justify a fill at length, and a tooltip taller than the
        plot covers the tape it is explaining."""
        card = sim_app._decision_hover(self._fill(reasoning="word " * 500))
        assert card.count("<br>") <= sim_app._HOVER_MAX_LINES + 4
        assert "Decisions below" in card

    def test_markup_in_a_reason_cannot_break_the_card(self):
        card = sim_app._decision_hover(
            self._fill(reasoning="proba >= 0.05 <b>not bold</b>")
        )
        assert "<b>not bold</b>" not in card
        assert "&gt;=" in card

    def test_a_fill_with_no_reason_says_so(self):
        card = sim_app._decision_hover(self._fill(reasoning=""))
        assert "No reason recorded" in card

    def test_an_unfilled_quantity_falls_back_to_what_was_asked(self):
        card = sim_app._decision_hover(
            self._fill(filled_quantity=None, requested_quantity=12.5)
        )
        assert "12.5 sh" in card


class TestMLModelBreakdown:
    """Which saved model produced a run's decisions.

    A different axis from `model`, which is the LLM (or the rule set's
    signature). Three kinds of run answer it three ways, and the point of the
    tests is that each lands somewhere honest: one model, a decoded set of
    them, or -- for an LLM, which loads none -- its provider.
    """

    def _llm(self, provider="openai", **extra):
        return {
            "run_id": "r1", "dataset": "ds1",
            "config_summary": {
                "provider": provider, "model": "gpt-a", "personality": "momentum",
                "symbols": ["AAPL"], **extra,
            },
            "summary": {"return_pct": 1.0, "profit_efficiency": 0.5},
        }

    def _apple(self, model_key="highlow", return_pct=1.0):
        return {
            "run_id": "r1", "dataset": "ds1",
            "config_summary": {
                "provider": "rules", "model": "sig", "personality": APPLE_TRADER_KEY,
                "symbols": ["AAPL"], "rule_based": True,
                "rule_config": {"model_key": model_key, "ticker": "AAPL"},
            },
            "summary": {"return_pct": return_pct, "profit_efficiency": 0.5},
        }

    def test_apple_trader_is_the_model_it_names(self):
        assert sim_results.ml_model_key(self._apple("highlow")) == "highlow"

    def test_an_llm_run_is_grouped_by_provider(self):
        assert sim_results.ml_model_key(self._llm("anthropic")) == (
            sim_results.LLM_MODEL_PREFIX + "anthropic"
        )

    def test_two_llm_models_from_one_provider_share_a_row(self):
        """The whole point of grouping LLMs by provider on this axis: the rows
        compare approaches, and one row per LLM model would swamp the four ML
        ones."""
        runs = [self._llm("openai"), self._llm("openai")]
        runs[1]["config_summary"]["model"] = "gpt-b"
        rows = sim_results.breakdown(runs, by="ml_model")
        assert len(rows) == 1 and rows[0]["runs"] == 2

    def test_every_run_lands_in_exactly_one_group(self):
        runs = [
            self._llm("openai"), self._llm("gemini"),
            self._apple("nbeats"), self._apple("persistence"), self._apple(""),
        ]
        rows = sim_results.breakdown(runs, by="ml_model")
        assert sum(r["runs"] for r in rows) == len(runs)

    def test_the_winning_run_names_its_ml_model(self):
        rows = sim_results.breakdown(
            [self._apple("nbeats", return_pct=1.0),
             self._apple("highlow", return_pct=9.0)],
            by="agent",
        )
        assert rows[0]["best_run"]["ml_model"] == "highlow"

    # `ml_models` is the same extraction without the grouping rules, and it is
    # what the Results chart reads to draw the run's own forecasts over its
    # tape. The difference that matters is the two "no answer" cases: a
    # breakdown must file every run somewhere, a chart must not claim a model
    # made trades it cannot name.

    def test_ml_models_lists_the_bundle_a_rule_run_loaded(self):
        assert sim_results.ml_models(self._apple("highlow")) == ["highlow"]

    def test_ml_models_refuses_to_guess_where_the_record_cannot_say(self):
        assert sim_results.ml_models(self._apple("")) is None
        assert sim_results.ml_model_key(self._apple("")) == sim_results.UNKNOWN_INSTRUMENT
        # An LLM run loads no saved model, and its provider -- which is what
        # the breakdown files it under -- is not one.
        assert sim_results.ml_models(self._llm("openai")) is None

    def test_the_chart_preselects_what_the_run_traded_on(self):
        """The two halves joined: a stored run in, the overlay selection its
        chart opens with out. This is the whole feature, and it lives in two
        modules that know nothing about each other."""
        from agent_stonks import model_overlays

        ran = model_overlays.for_models(
            sim_results.ml_models(self._apple("highlow")), "AAPL"
        )
        assert ran["keys"] == [model_overlays.HIGHLOW_RANGE_KEY]

    def test_an_llm_run_preselects_nothing(self):
        """Nothing in it can answer "was the model right", so the chart opens
        as it always did and the picker is there to ask anyway."""
        from agent_stonks import model_overlays

        ran = model_overlays.for_models(
            sim_results.ml_models(self._llm("openai")) or [], "AAPL"
        )
        assert ran["keys"] == []


class TestMLModelLabels:
    """The row labels. Keys are stored; labels are rendered, so a model renamed
    in `apple_models` moves its row without touching stored runs."""

    def test_a_model_key_becomes_its_registry_name(self):
        assert sim_app._ml_model_label("highlow2") == "HighLow2 model"
        # A removed model is not in the registry any more, so a stored run on
        # it shows its key rather than borrowing a real model's name.
        assert sim_app._ml_model_label("nbeats") == "nbeats"
        assert sim_app._ml_model_label("dayrange") == "dayrange"

    def test_a_provider_is_marked_as_an_llm(self):
        assert sim_app._ml_model_label("llm:openai") == "openai (LLM)"

    def test_the_sentinel_is_shown_as_it_is(self):
        assert sim_app._ml_model_label(sim_results.UNKNOWN_INSTRUMENT) == (
            sim_results.UNKNOWN_INSTRUMENT
        )

    def test_an_unknown_key_is_never_shown_as_a_real_model(self):
        """`apple_models.get` falls back to the default model for an unknown
        key so a stored run still replays. Printing that model's name over a
        key that is not one would be a quiet lie about which model ran."""
        assert sim_app._ml_model_label("") == sim_results.UNKNOWN_INSTRUMENT
        assert sim_app._ml_model_label("retired_model") == "retired_model"

    def test_labels_stay_short_enough_for_the_table(self):
        """The breakdown table does not wrap, so every label a real run can
        produce has to fit a first column."""
        for key in list(apple_models.MODELS) + ["llm:anthropic"]:
            assert len(sim_app._ml_model_label(key)) <= 48


class TestTopRuns:
    def _run(self, run_id="r1", return_pct=1.0, efficiency=0.5, **config):
        return {
            "run_id": run_id,
            "dataset": config.pop("dataset", "ds1"),
            "config_summary": {
                "provider": "openai", "model": "gpt-a", "personality": "momentum",
                **config,
            },
            "summary": {"return_pct": return_pct, "profit_efficiency": efficiency},
        }

    def test_ranks_by_the_chosen_metric(self):
        runs = [
            self._run(run_id="r1", return_pct=1.0, efficiency=0.9),
            self._run(run_id="r2", return_pct=5.0, efficiency=0.1),
            self._run(run_id="r3", return_pct=3.0, efficiency=0.5),
        ]
        by_return = sim_results.top_runs(runs, by="return_pct")
        assert [r["run_id"] for r in by_return] == ["r2", "r3", "r1"]
        by_efficiency = sim_results.top_runs(runs, by="profit_efficiency")
        assert [r["run_id"] for r in by_efficiency] == ["r1", "r3", "r2"]

    def test_limit_and_identity(self):
        runs = [self._run(run_id=f"r{i}", return_pct=float(i)) for i in range(5)]
        top = sim_results.top_runs(runs, by="return_pct", limit=3)
        assert [r["run_id"] for r in top] == ["r4", "r3", "r2"]
        assert top[0]["model"] == "openai/gpt-a"
        assert top[0]["personality"] == "momentum"
        assert top[0]["dataset"] == "ds1"
        # Both metrics travel with the row, whichever one it was ranked on.
        assert top[0]["profit_efficiency"] == 0.5

    def test_runs_without_the_metric_drop_out(self):
        runs = [self._run(run_id="r1", efficiency=None), self._run(run_id="r2")]
        assert [r["run_id"] for r in sim_results.top_runs(runs, by="profit_efficiency")] == ["r2"]
        # ...but still rank on a metric they do have.
        assert len(sim_results.top_runs(runs, by="return_pct")) == 2

    def test_unknown_metric_rejected(self):
        with pytest.raises(ValueError):
            sim_results.top_runs([], by="judge_score")

    def test_worst_reads_the_same_ranking_from_the_other_end(self):
        runs = [
            self._run(run_id="r1", return_pct=1.0, efficiency=0.9),
            self._run(run_id="r2", return_pct=5.0, efficiency=0.1),
            self._run(run_id="r3", return_pct=3.0, efficiency=0.5),
        ]
        assert [r["run_id"] for r in sim_results.top_runs(runs, worst=True)] == [
            "r1", "r3", "r2"
        ]
        assert [
            r["run_id"]
            for r in sim_results.top_runs(runs, by="profit_efficiency", worst=True)
        ] == ["r2", "r3", "r1"]

    def test_worst_takes_the_limit_from_the_bottom(self):
        runs = [self._run(run_id=f"r{i}", return_pct=float(i)) for i in range(5)]
        top = sim_results.top_runs(runs, by="return_pct", limit=3, worst=True)
        assert [r["run_id"] for r in top] == ["r0", "r1", "r2"]

    def test_an_unscored_run_is_not_a_bad_one(self):
        """Dropping runs missing the metric is what keeps the worst end honest:
        no profit efficiency means unscored, not the worst score there is."""
        runs = [self._run(run_id="r1", efficiency=None),
                self._run(run_id="r2", efficiency=0.4)]
        worst = sim_results.top_runs(runs, by="profit_efficiency", worst=True)
        assert [r["run_id"] for r in worst] == ["r2"]

    def test_losses_rank_worst_first(self):
        runs = [self._run(run_id="win", return_pct=2.0),
                self._run(run_id="small_loss", return_pct=-0.5),
                self._run(run_id="big_loss", return_pct=-4.0)]
        worst = sim_results.top_runs(runs, by="return_pct", worst=True)
        assert [r["run_id"] for r in worst] == ["big_loss", "small_loss", "win"]


class TestOpenRunInResults:
    """The Summary card's click-through. The state it writes is the whole
    mechanism: the Results picker seeds from `last_run_id`, and the tab bar is
    a widget whose key names the open tab."""

    @pytest.fixture(autouse=True)
    def session(self, monkeypatch):
        state: dict = {}
        monkeypatch.setattr(sim_app.st, "session_state", state)
        return state

    def test_it_points_results_at_the_run_and_switches_to_it(self, session):
        sim_app._open_run_in_results("20260916-165818-da42f5")
        assert session["last_run_id"] == "20260916-165818-da42f5"
        assert session[sim_app.TAB_STATE_KEY] == sim_app.TAB_RESULTS

    def test_it_clears_the_filters_results_keeps_of_its_own(self, session):
        """Summary and Results filter separately, so a run one can see may be
        one the other has hidden -- and its picker would open something else."""
        for dimension, *_ in sim_app._RUN_FILTERS:
            session[f"results_filter_{dimension}"] = ["something"]
        session["summary_filter_dataset"] = ["kept"]

        sim_app._open_run_in_results("r1")

        assert all(
            session[f"results_filter_{dimension}"] == []
            for dimension, *_ in sim_app._RUN_FILTERS
        )
        # Summary's own filters are the user's view and are left alone.
        assert session["summary_filter_dataset"] == ["kept"]

    def test_the_tab_it_opens_is_one_of_the_tabs(self):
        """A label that is not in the bar would be silently ignored."""
        assert sim_app.TAB_RESULTS in sim_app.SIMLAB_TABS


class TestRunFilters:
    def _run(self, model="gpt-a", dataset="ds1", provider="openai",
             personality="momentum", symbols=("AAPL",)):
        return {
            "dataset": dataset,
            "config_summary": {
                "provider": provider, "model": model,
                "personality": personality, "symbols": list(symbols),
            },
        }

    def _rule_run(self, ticker="AAPL", model_key="persistence", dataset="ds1"):
        """A rule run, whose instrument and ML model come out of its setup
        rather than out of the LLM fields."""
        return {
            "dataset": dataset,
            "config_summary": {
                "provider": "rules", "model": f"rules/{model_key}",
                "personality": "apple_trader", "rule_based": True,
                "symbols": [ticker],
                "rule_config": {"ticker": ticker, "model_key": model_key},
            },
        }

    def _runs(self):
        return [
            self._run(model="gpt-a", dataset="ds1"),
            self._run(model="gpt-b", dataset="ds1"),
            self._run(model="gpt-a", dataset="ds2"),
        ]

    def test_options_are_the_distinct_keys(self):
        options = sim_results.filter_options(self._runs() + [self._run(dataset="")])
        assert options["datasets"] == ["ds1", "ds2", sim_results.NO_DATASET]
        assert options["models"] == ["openai/gpt-a", "openai/gpt-b"]

    def test_options_cover_the_new_dimensions(self):
        runs = [
            self._run(personality="momentum", symbols=["AAPL"]),
            self._run(personality="contrarian", symbols=["INTC"]),
            self._rule_run(ticker="GOOGL", model_key="highlow"),
        ]
        options = sim_results.filter_options(runs)
        assert options["agents"] == ["apple_trader", "contrarian", "momentum"]
        assert options["instruments"] == ["AAPL", "GOOGL", "INTC"]
        # LLM runs group by provider on this axis; the rule run names its model.
        assert options["ml_models"] == [
            "highlow", f"{sim_results.LLM_MODEL_PREFIX}openai",
        ]

    def test_sentinel_options_sort_last(self):
        runs = [
            self._run(dataset="", symbols=["AAPL", "INTC"]),
            self._run(dataset="zz", symbols=["AAPL"]),
        ]
        options = sim_results.filter_options(runs)
        assert options["datasets"] == ["zz", sim_results.NO_DATASET]
        assert options["instruments"] == ["AAPL", sim_results.MULTI_INSTRUMENT]

    def test_empty_filters_keep_everything(self):
        runs = self._runs()
        assert sim_results.filter_runs(runs) == runs
        assert sim_results.filter_runs(runs, datasets=[], models=[]) == runs
        assert sim_results.filter_runs(
            runs, agents=[], instruments=[], ml_models=[]
        ) == runs

    def test_filters_combine(self):
        runs = self._runs()
        assert len(sim_results.filter_runs(runs, datasets=["ds1"])) == 2
        assert len(sim_results.filter_runs(runs, models=["openai/gpt-a"])) == 2
        both = sim_results.filter_runs(runs, datasets=["ds1"], models=["openai/gpt-a"])
        assert both == [runs[0]]

    def test_new_filters_select_and_intersect(self):
        aapl = self._rule_run(ticker="AAPL", model_key="persistence")
        intc = self._rule_run(ticker="INTC", model_key="persistence")
        googl = self._rule_run(ticker="GOOGL", model_key="highlow")
        llm = self._run(personality="momentum", symbols=["AAPL"])
        runs = [aapl, intc, googl, llm]

        assert sim_results.filter_runs(runs, instruments=["AAPL"]) == [aapl, llm]
        assert sim_results.filter_runs(runs, ml_models=["persistence"]) == [aapl, intc]
        assert sim_results.filter_runs(runs, agents=["momentum"]) == [llm]
        # Dimensions are AND-ed: narrowing one never widens another.
        assert sim_results.filter_runs(
            runs, instruments=["AAPL"], ml_models=["persistence"]
        ) == [aapl]
        assert sim_results.filter_runs(
            runs, instruments=["AAPL"], agents=["momentum"]
        ) == [llm]
        assert sim_results.filter_runs(
            runs, instruments=["INTC"], ml_models=["highlow"]
        ) == []

    def test_filter_keys_match_breakdown_groups(self):
        runs = self._runs()
        by_model = {r["group"] for r in sim_results.breakdown(runs, by="model")}
        assert by_model == set(sim_results.filter_options(runs)["models"])
        by_dataset = {r["group"] for r in sim_results.breakdown(runs, by="dataset")}
        assert by_dataset == set(sim_results.filter_options(runs)["datasets"])

    def test_every_filter_agrees_with_its_breakdown(self):
        """A selection and the row it narrows to have to be the same key, or
        picking a row's value in the filter would empty the page."""
        runs = [
            self._run(personality="momentum", symbols=["AAPL"]),
            self._run(personality="contrarian", symbols=["INTC"], dataset="ds2"),
            self._rule_run(ticker="GOOGL", model_key="highlow"),
        ]
        options = sim_results.filter_options(runs)
        pairs = {
            "agents": "agent", "instruments": "instrument",
            "ml_models": "ml_model", "models": "model", "datasets": "dataset",
        }
        for option_key, dimension in pairs.items():
            groups = {r["group"] for r in sim_results.breakdown(runs, by=dimension)}
            assert groups == set(options[option_key]), dimension
            for value in options[option_key]:
                assert sim_results.filter_runs(runs, **{option_key: [value]}), (
                    dimension, value,
                )


class TestPriorRuns:
    def _run(self, run_id="r1", personality="momentum", provider="openai",
             model="gpt-a", dataset="ds1", agent_log=None, **fields):
        record = {
            "run_id": run_id,
            "dataset": dataset,
            "config_summary": {
                "personality": personality, "provider": provider, "model": model,
                "days": [DAY.isoformat()],
            },
            "summary": {"return_pct": 1.0, "profit_efficiency": 0.5},
            "cycles_run": 10,
            "agent_log": agent_log if agent_log is not None else [{"type": "cycle"}],
        }
        record.update(fields)
        return record

    def test_counts_only_error_log_entries(self):
        record = self._run(agent_log=[
            {"type": "cycle"},
            {"type": "error", "text": "LLM call failed: Error code: 429"},
            {"type": "error", "text": "Agent cycle failed: boom"},
        ])
        assert sim_results.cycle_error_count(record) == 2
        assert sim_results.cycle_error_count(self._run()) == 0
        assert sim_results.cycle_error_count({}) == 0

    def test_matches_only_the_full_combination(self):
        runs = [
            self._run(run_id="match"),
            self._run(run_id="other-agent", personality="breakout"),
            self._run(run_id="other-model", model="gpt-b"),
            self._run(run_id="other-provider", provider="anthropic"),
            self._run(run_id="other-dataset", dataset="ds2"),
        ]
        prior = sim_results.find_prior_runs(runs, "momentum", "openai", "gpt-a", "ds1")
        assert [r["run_id"] for r in prior["clean"]] == ["match"]
        assert prior["degraded"] == []

    def test_llm_errors_make_a_run_degraded_not_clean(self):
        runs = [
            self._run(run_id="clean"),
            self._run(run_id="llm-error", agent_log=[
                {"type": "error", "text": "LLM call failed: Error code: 429"}]),
            self._run(run_id="engine-error", error="no simulated tape price"),
            self._run(run_id="interrupted", interrupted=True),
            self._run(run_id="no-cycles", cycles_run=0),
        ]
        prior = sim_results.find_prior_runs(runs, "momentum", "openai", "gpt-a", "ds1")
        assert [r["run_id"] for r in prior["clean"]] == ["clean"]
        assert [r["run_id"] for r in prior["degraded"]] == [
            "llm-error", "engine-error", "interrupted", "no-cycles"
        ]

    def test_no_prior_runs(self):
        prior = sim_results.find_prior_runs([], "momentum", "openai", "gpt-a", "ds1")
        assert prior == {"clean": [], "degraded": []}

    def test_store_signature_tracks_changes(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sim_results, "RUNS_DIR", tmp_path / "runs")
        assert sim_results.store_signature() == ()
        (tmp_path / "runs").mkdir()
        (tmp_path / "runs" / "a.json").write_text("{}")
        first = sim_results.store_signature()
        assert len(first) == 1
        (tmp_path / "runs" / "b.json").write_text("{}")
        assert sim_results.store_signature() != first

    def test_delete_all_runs_empties_the_store(self, tmp_path, monkeypatch):
        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(sim_results, "RUNS_DIR", runs_dir)
        # No store yet -- nothing to delete, and no directory is created.
        assert sim_results.delete_all_runs() == 0
        runs_dir.mkdir()
        for name in ("a.json", "b.json"):
            (runs_dir / name).write_text("{}")
        (runs_dir / "notes.txt").write_text("keep me")

        assert sim_results.delete_all_runs() == 2
        assert sim_results.list_runs() == []
        assert sim_results.store_signature() == ()
        assert (runs_dir / "notes.txt").exists()


class TestRunnerJudgeSelection:
    """The judge LLM is picked independently of the agent's, falling back to it."""

    def _run_with(self, monkeypatch, config: dict) -> dict:
        from simlab import runner

        captured: dict = {}

        def fake_judge_run(decisions, summary, prompt, market, provider, api_key,
                           model, progress=lambda msg: None):
            captured.update(provider=provider, api_key=api_key, model=model)
            return {}

        class FakeEngine:
            def __init__(self, *a, **kw):
                pass

            def run(self):
                return SimpleNamespace(cycles_run=1, decisions=[])

        monkeypatch.setattr(
            runner.experiments, "get_experiment",
            lambda _id: {"config": config, "dataset": "ds1"},
        )
        monkeypatch.setattr(runner, "SimMarket", lambda *a, **kw: object())
        monkeypatch.setattr(runner, "SimulationEngine", FakeEngine)
        monkeypatch.setattr(runner.sim_results, "summarize_run", lambda *a, **kw: {})
        monkeypatch.setattr(runner.sim_results, "save_run", lambda *a, **kw: {"run_id": "r1"})
        monkeypatch.setattr(runner.sim_prompts, "get_prompt", lambda _p: "brief")
        monkeypatch.setattr(runner.sim_judge, "judge_run", fake_judge_run)
        runner.run_experiment("exp-1")
        return captured

    @staticmethod
    def _config(**overrides) -> dict:
        config = {
            "personality": "momentum", "provider": "openai", "model": "gpt-test",
            "api_key": "sk-agent", "symbols": ["TEST"], "days": [DAY.isoformat()],
            "starting_cash": 100_000.0,
            "max_cycles_per_day": 40, "system_prompt_override": None,
            "run_judge": True,
        }
        config.update(overrides)
        return config

    def test_separate_judge_llm_is_used(self, monkeypatch):
        captured = self._run_with(monkeypatch, self._config(
            judge_provider="anthropic", judge_model="claude-sonnet-5",
            judge_api_key="sk-judge",
        ))
        assert captured == {
            "provider": "anthropic", "model": "claude-sonnet-5", "api_key": "sk-judge",
        }

    def test_falls_back_to_the_agent_llm(self, monkeypatch):
        """Experiments queued before the judge picker existed still judge."""
        captured = self._run_with(monkeypatch, self._config())
        assert captured == {
            "provider": "openai", "model": "gpt-test", "api_key": "sk-agent",
        }

    def test_the_rule_agent_is_never_judged(self, monkeypatch):
        """Profit metrics only. The judge grades stated reasoning against the
        tape; the rule agent states none of its own, so it is skipped even when
        the experiment record explicitly asks for a judge."""
        captured = self._run_with(monkeypatch, self._config(
            personality=APPLE_TRADER_KEY, provider=RULE_PROVIDER,
            model=config_signature(), api_key="", run_judge=True,
        ))
        assert captured == {}


class TestVolumeFetchPatches:
    """The volume tools' yfinance fetches must serve stored bars clipped to the
    simulated clock -- live they would return wall-clock-today data (a
    different day entirely inside a simulation) or a full day including the
    simulated future."""

    def test_intraday_volume_bars_clip_to_sim_now(self, store):
        from agent_stonks import historical

        with simulation_context(SimMarket(["TEST"], [DAY])):
            clock.set_simulated(OPEN_UTC + timedelta(minutes=30))
            bars = historical.fetch_intraday_volume_bars("TEST")
            # Bar stamped T is visible once T+60s <= now: bars 0..29.
            assert len(bars) == 30
            assert bars[-1]["t"] == (OPEN_UTC + timedelta(minutes=29)).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )

    def test_dated_fetch_of_sim_day_clips_to_sim_now(self, store):
        from agent_stonks import historical

        with simulation_context(SimMarket(["TEST"], [DAY])):
            clock.set_simulated(OPEN_UTC + timedelta(minutes=10))
            bars = historical.fetch_intraday_bars_for_date("TEST", DAY.isoformat())
            assert len(bars) == 10  # not the stored day's full 60

    def test_dated_fetch_of_unstored_day_is_empty(self, store):
        from agent_stonks import historical

        with simulation_context(SimMarket(["TEST"], [DAY])):
            clock.set_simulated(OPEN_UTC)
            assert historical.fetch_intraday_bars_for_date("TEST", "2026-06-12") == []

    def test_dated_fetch_rejects_bad_format(self, store):
        from agent_stonks import historical

        with simulation_context(SimMarket(["TEST"], [DAY])):
            clock.set_simulated(OPEN_UTC)
            with pytest.raises(ValueError):
                historical.fetch_intraday_bars_for_date("TEST", "yesterday")

    def test_daily_volume_bars_shape_and_clip(self, store):
        from agent_stonks import historical

        with simulation_context(SimMarket(["TEST"], [DAY])):
            clock.set_simulated(OPEN_UTC + timedelta(minutes=30))
            daily = historical.fetch_daily_volume_bars("TEST")
            assert daily, "expected prior daily bars plus today's partial"
            assert set(daily[0]) == {"t", "v"}
            # Last row is the sim day's partial; nothing beyond the sim day.
            assert daily[-1]["t"] == DAY.isoformat()
            assert all(row["t"] <= DAY.isoformat() for row in daily)


class TestPriceChartSessions:
    """The Results price chart across more than one day.

    `_price_chart` is where the two session helpers are actually applied, so
    these pin the wiring rather than the arithmetic (`tests/test_charts.py`
    covers that).
    """

    def bars(self, days=("2024-01-15", "2024-01-16")):
        out = []
        for day in days:
            idx = pd.date_range(
                f"{day} 04:00", f"{day} 19:59", freq="1min", tz="America/New_York"
            )
            out += [
                {"t": ts.tz_convert("UTC").isoformat(), "o": 100.0, "h": 100.5,
                 "l": 99.5, "c": 100.0, "v": 1000.0}
                for ts in idx
            ]
        return out

    def test_the_night_between_two_days_is_removed_from_the_axis(self):
        from simlab.app import _price_chart

        fig = _price_chart("AAPL", self.bars(), [])
        assert len(fig.layout.xaxis.rangebreaks) == 1

    def test_session_boundaries_are_drawn(self):
        from agent_stonks.charts import SESSION_MARKER_COLOR
        from simlab.app import _price_chart

        fig = _price_chart("AAPL", self.bars(), [])
        marks = [
            s for s in fig.layout.shapes if s.line.color == SESSION_MARKER_COLOR
        ]
        # One open per day. No 16:00 rule: the last drawn bar is 15:59, and
        # with the night collapsed it would sit on the next day's open.
        assert len(marks) == 2

    def test_only_the_regular_session_is_drawn(self):
        from simlab.app import _price_chart

        fig = _price_chart("AAPL", self.bars(), [])
        local = pd.to_datetime(list(fig.data[0].x), utc=True).tz_convert("America/New_York")
        assert len(local) == 2 * 390
        assert local.min().strftime("%H:%M") == "09:30"
        assert local.max().strftime("%H:%M") == "15:59"
        assert all("09:30" <= t.strftime("%H:%M") < "16:00" for t in local)

    def test_a_fill_outside_the_session_does_not_widen_the_axis(self):
        from simlab.app import _price_chart

        pre_bell = pd.Timestamp("2024-01-15 09:00", tz="America/New_York")
        fill = {"symbol": "AAPL", "action": "buy", "status": "filled",
                "ts": pre_bell.tz_convert("UTC").isoformat(), "price": 100.0}
        fig = _price_chart("AAPL", self.bars(), [fill])
        lo, hi = (pd.Timestamp(x) for x in fig.layout.xaxis.range)
        assert lo == pd.Timestamp("2024-01-15 09:30", tz="America/New_York")
        assert hi == pd.Timestamp("2024-01-16 15:59", tz="America/New_York")

    def test_the_breaks_survive_the_shared_chart_layout(self):
        """`chart_layout` sets `xaxis=dict(gridcolor=...)` afterwards, which
        merges rather than replaces -- pinned because a replace would silently
        put the empty nights back."""
        from simlab.app import _price_chart

        fig = _price_chart("AAPL", self.bars(), [])
        assert fig.layout.xaxis.gridcolor
        assert fig.layout.xaxis.rangebreaks

    def test_no_bars_is_still_a_figure(self):
        from simlab.app import _price_chart

        assert _price_chart("AAPL", [], []) is not None


class TestRuleSetupSlots:
    """The Simulate tab's per-agent setup slots.

    A slot is an opaque id owning one set of widget keys, which is the whole
    point: removing the middle of three setups must leave the other two's
    inputs where they were, and indexing by position would shuffle them.
    """

    @pytest.fixture(autouse=True)
    def session(self, monkeypatch):
        state: dict = {}
        monkeypatch.setattr(sim_app.st, "session_state", state)
        return state

    def test_an_agent_starts_with_one_setup(self):
        assert len(sim_app._rule_slots(APPLE_TRADER_KEY)) == 1

    def test_adding_appends_a_new_distinct_slot(self):
        first = list(sim_app._rule_slots(APPLE_TRADER_KEY))
        sim_app._add_rule_slot(APPLE_TRADER_KEY)
        slots = sim_app._rule_slots(APPLE_TRADER_KEY)
        assert len(slots) == 2
        assert slots[0] == first[0]
        assert slots[0] != slots[1]

    def test_removing_the_middle_leaves_the_others_untouched(self):
        for _ in range(2):
            sim_app._add_rule_slot(APPLE_TRADER_KEY)
        first, middle, last = sim_app._rule_slots(APPLE_TRADER_KEY)
        sim_app._drop_rule_slot(APPLE_TRADER_KEY, middle)
        assert sim_app._rule_slots(APPLE_TRADER_KEY) == [first, last]

    def test_the_last_setup_cannot_be_removed(self):
        only = sim_app._rule_slots(APPLE_TRADER_KEY)[0]
        sim_app._drop_rule_slot(APPLE_TRADER_KEY, only)
        assert sim_app._rule_slots(APPLE_TRADER_KEY) == [only]

    def test_removing_an_unknown_slot_is_a_no_op(self):
        slots = list(sim_app._rule_slots(APPLE_TRADER_KEY))
        sim_app._add_rule_slot(APPLE_TRADER_KEY)
        sim_app._drop_rule_slot(APPLE_TRADER_KEY, "not-a-slot")
        assert sim_app._rule_slots(APPLE_TRADER_KEY)[0] == slots[0]


class TestSweptSetupTitles:
    """How a setup that expands into a grid names itself.

    A plain setup collapses to its signature, which is the string Results
    groups runs by -- a glance at the collapsed titles answers whether these
    are different configurations. A swept setup has no single signature, so it
    reports the count instead.
    """

    def test_one_configuration_collapses_to_its_signature(self):
        assert sim_app._setup_title(["highlow_AAPL(buy=H-0.4A)"]) == (
            "highlow_AAPL(buy=H-0.4A)"
        )

    def test_a_grid_collapses_to_its_count(self):
        assert sim_app._setup_title(["a", "b", "c"]) == "3 configurations"

    def test_one_signature_is_shown_whole(self):
        assert sim_app._setup_signatures(["only"]) == "`only`"

    def test_a_grids_signatures_are_truncated(self):
        text = sim_app._setup_signatures(["a", "b", "c", "d", "e"], show=3)
        assert "`a`" in text and "`c`" in text and "`d`" not in text
        assert "and 2 more" in text

    def test_a_setup_that_queues_nothing_says_so(self):
        assert "nothing" in sim_app._setup_signatures([])


class TestSweptSetupsQueueAsConfigurations:
    """A swept setup reaches `_rule_combinations` flattened, exactly as several
    hand-added setups would -- the tab has one notion of a configuration."""

    def test_a_grid_queues_one_experiment_per_cell_per_dataset(self):
        configs, _ = sim_tuning.expand(
            AppleTraderConfig(ticker="AAPL"),
            [{"name": "buy_k", "values": [0.5, 0.6, 0.7]}],
        )
        combos, by_combo = sim_app._rule_combinations(
            {APPLE_TRADER_KEY: configs}, ["ds1", "ds2"]
        )
        assert len(combos) == 6
        assert {round(by_combo[c].buy_k, 2) for c in combos} == {0.5, 0.6, 0.7}

    def test_a_grid_and_the_same_setups_added_by_hand_are_the_same_batch(self):
        axes = [{"name": "breach_update", "values": ["off", "extreme"]}]
        swept, _ = sim_tuning.expand(AppleTraderConfig(ticker="AAPL"), axes)
        by_hand = [
            AppleTraderConfig(ticker="AAPL", breach_update="off"),
            AppleTraderConfig(ticker="AAPL", breach_update="extreme"),
        ]
        one, _ = sim_app._rule_combinations({APPLE_TRADER_KEY: swept}, ["ds1"])
        two, _ = sim_app._rule_combinations({APPLE_TRADER_KEY: by_hand}, ["ds1"])
        assert one == two

    def test_a_grid_cell_matching_another_setup_is_queued_once(self):
        """The signature is the identity: a swept cell and a hand-added setup
        that sign the same are one experiment, as two hand-added ones are."""
        axes = [{"name": "buy_k", "values": [0.5, 0.6]}]
        swept, _ = sim_tuning.expand(AppleTraderConfig(ticker="AAPL"), axes)
        combos, _ = sim_app._rule_combinations(
            {APPLE_TRADER_KEY: swept + [AppleTraderConfig(ticker="AAPL", buy_k=0.5)]},
            ["ds1"],
        )
        assert len(combos) == 2


class TestRuleCombinations:
    """Several setups of one agent are several experiments."""

    def setups(self, *configs):
        return {APPLE_TRADER_KEY: list(configs)}

    def test_one_combination_per_setup_per_dataset(self):
        setups = self.setups(
            AppleTraderConfig(buy_k=0.35),
            AppleTraderConfig(buy_k=0.50),
        )
        combos, _ = sim_app._rule_combinations(setups, ["ds1", "ds2"])
        assert len(combos) == 4
        assert {c[3] for c in combos} == {"ds1", "ds2"}

    def test_each_setup_gets_its_own_signature(self):
        setups = self.setups(
            AppleTraderConfig(buy_k=0.35),
            AppleTraderConfig(buy_k=0.50),
        )
        combos, _ = sim_app._rule_combinations(setups, ["ds1"])
        assert len({c[2] for c in combos}) == 2

    def test_a_combination_maps_back_to_the_settings_that_made_it(self):
        slow, fast = AppleTraderConfig(buy_k=0.35), AppleTraderConfig(buy_k=0.50)
        combos, by_combo = sim_app._rule_combinations(self.setups(slow, fast), ["ds1"])
        assert [by_combo[c].buy_k for c in combos] == [0.35, 0.50]

    def test_two_identical_setups_are_one_experiment(self):
        """Identical settings are the same configuration; Results would file
        the two runs as one row whatever this did."""
        same = AppleTraderConfig(buy_k=0.35)
        combos, _ = sim_app._rule_combinations(self.setups(same, same), ["ds1"])
        assert len(combos) == 1

    def test_setups_the_signature_cannot_tell_apart_are_one_experiment(self):
        """The closing flatten is in neither agent's signature.

        So two setups differing only in it are one configuration everywhere
        downstream -- the run record's `model` field, the already-tested check
        and the Results grouping are all that string. Queueing both would
        produce two runs shown as a single row.
        """
        combos, _ = sim_app._rule_combinations(
            self.setups(
                AppleTraderConfig(flatten_before_close_min=5),
                AppleTraderConfig(flatten_before_close_min=9),
            ),
            ["ds1"],
        )
        assert len(combos) == 1

    def test_setups_on_different_instruments_are_different_combinations(self):
        combos, _ = sim_app._rule_combinations(
            {APPLE_TRADER_KEY: [
                AppleTraderConfig(model_key="highlow", ticker="AAPL"),
                AppleTraderConfig(model_key="highlow", ticker="GOOGL"),
            ]},
            ["ds1"],
        )
        assert len(combos) == 2
        assert len({c[2] for c in combos}) == 2

    def test_no_datasets_is_no_combinations(self):
        assert sim_app._rule_combinations(self.setups(AppleTraderConfig()), []) == ([], {})


class TestExperimentSymbols:
    """What each queued experiment is handed, which is now per combination.

    The whole point of the change: a rule run loads its own symbol's bars and
    no others, so the symbol boxes stop being a step that can only be got
    wrong, while the LLM basket -- which really is a configuration -- stays a
    choice.
    """

    def test_a_rule_agent_gets_only_its_own_instrument(self):
        assert sim_app._experiment_symbols(
            APPLE_TRADER_KEY,
            AppleTraderConfig(model_key="highlow", ticker="GOOGL"),
            ["AAPL", "GOOGL", "SPY"],
        ) == ["GOOGL"]

    def test_the_basket_does_not_have_to_contain_it(self):
        """A rule run is no longer gated by the selection, so an instrument
        absent from the basket is still queued -- whether the *dataset* carries
        it is what `_rule_agents_missing_ticker` answers."""
        assert sim_app._experiment_symbols(
            APPLE_TRADER_KEY,
            AppleTraderConfig(model_key="highlow", ticker="INTC"),
            ["AAPL"],
        ) == ["INTC"]

    def test_an_llm_agent_gets_the_whole_basket(self):
        assert sim_app._experiment_symbols(
            "momentum", None, ["AAPL", "GOOGL"]
        ) == ["AAPL", "GOOGL"]

    def test_the_basket_is_copied_not_aliased(self):
        """Every combination is submitted from one scope dict; a shared list
        would let one experiment record mutate another's."""
        basket = ["AAPL"]
        out = sim_app._experiment_symbols("momentum", None, basket)
        assert out == basket and out is not basket


class TestConfiguredRuleTickers:
    """Which instruments the Simulate tab will actually trade.

    The dataset scope is drawn above the agent setups but derives its symbols
    from them, so the answer is read out of the widgets' stored state rather
    than from the rendered setups. These pin that reading -- including the case
    that makes it safe, which is a slot whose instrument widget has not been
    drawn yet reporting exactly the value that widget will come up with.
    """

    @pytest.fixture(autouse=True)
    def session(self, monkeypatch):
        state: dict = {}
        monkeypatch.setattr(sim_app.st, "session_state", state)
        return state

    def test_an_unrendered_setup_reports_the_agent_default(self, session):
        tickers = sim_app._configured_rule_tickers([APPLE_TRADER_KEY])
        assert tickers == {
            APPLE_TRADER_KEY: [RULE_AGENTS[APPLE_TRADER_KEY].default_ticker]
        }

    def test_a_stored_instrument_wins_over_the_default(self, session):
        slot = sim_app._rule_slots(APPLE_TRADER_KEY)[0]
        session[f"sim_rule_{APPLE_TRADER_KEY}_{slot}_ticker"] = "GOOGL"
        assert sim_app._configured_rule_tickers([APPLE_TRADER_KEY]) == {
            APPLE_TRADER_KEY: ["GOOGL"]
        }

    def test_every_slot_contributes_its_own_instrument(self, session):
        sim_app._add_rule_slot(APPLE_TRADER_KEY)
        first, second = sim_app._rule_slots(APPLE_TRADER_KEY)
        session[f"sim_rule_{APPLE_TRADER_KEY}_{first}_ticker"] = "AAPL"
        session[f"sim_rule_{APPLE_TRADER_KEY}_{second}_ticker"] = "INTC"
        assert sim_app._configured_rule_tickers([APPLE_TRADER_KEY]) == {
            APPLE_TRADER_KEY: ["AAPL", "INTC"]
        }

    def test_two_slots_on_one_instrument_report_it_once(self, session):
        sim_app._add_rule_slot(APPLE_TRADER_KEY)
        for slot in sim_app._rule_slots(APPLE_TRADER_KEY):
            session[f"sim_rule_{APPLE_TRADER_KEY}_{slot}_ticker"] = "AAPL"
        assert sim_app._configured_rule_tickers([APPLE_TRADER_KEY]) == {
            APPLE_TRADER_KEY: ["AAPL"]
        }

    def test_a_stored_instrument_is_normalised(self, session):
        """What comes back has to be squared with the dataset's own spelling."""
        slot = sim_app._rule_slots(APPLE_TRADER_KEY)[0]
        session[f"sim_rule_{APPLE_TRADER_KEY}_{slot}_ticker"] = "  intc "
        assert sim_app._configured_rule_tickers([APPLE_TRADER_KEY]) == {
            APPLE_TRADER_KEY: ["INTC"]
        }

    def test_an_llm_agent_contributes_nothing(self, session):
        """It has no instrument of its own -- it trades the basket it is
        handed, which is the one thing on that row still worth choosing."""
        assert sim_app._configured_rule_tickers(["momentum"]) == {}

class TestRuleSetupTickerCheck:
    """A setup whose symbol a dataset does not carry cannot trade at all.

    Checked against the *dataset*, not against what is ticked on the page:
    since a rule run is queued with its own symbol whichever boxes are
    selected, the only thing that can defeat it is the bars not being there.
    """

    def datasets(self, **symbols_by_name):
        return {
            name: SimpleNamespace(name=name, symbols=syms)
            for name, syms in symbols_by_name.items()
        }

    def test_a_setup_the_dataset_covers_is_not_reported(self):
        missing = sim_app._rule_agents_missing_ticker(
            {APPLE_TRADER_KEY: [AppleTraderConfig(ticker="AAPL")]},
            self.datasets(ds1=["AAPL", "SPY"]), ["ds1"],
        )
        assert missing == []

    def test_only_the_setup_that_is_missing_is_reported(self):
        missing = sim_app._rule_agents_missing_ticker(
            {APPLE_TRADER_KEY: [
                AppleTraderConfig(model_key="highlow", ticker="AAPL"),
                AppleTraderConfig(model_key="highlow", ticker="GOOGL"),
            ]},
            self.datasets(ds1=["AAPL"]), ["ds1"],
        )
        assert missing == [(APPLE_TRADER_KEY, "GOOGL", ["ds1"])]

    def test_one_symbol_is_reported_once_however_many_setups_use_it(self):
        missing = sim_app._rule_agents_missing_ticker(
            {APPLE_TRADER_KEY: [
                AppleTraderConfig(ticker="AAPL", buy_k=0.35),
                AppleTraderConfig(ticker="AAPL", buy_k=0.50),
            ]},
            self.datasets(ds1=["SPY"]), ["ds1"],
        )
        assert missing == [(APPLE_TRADER_KEY, "AAPL", ["ds1"])]

    def test_every_dataset_missing_the_symbol_is_named(self):
        missing = sim_app._rule_agents_missing_ticker(
            {APPLE_TRADER_KEY: [AppleTraderConfig(ticker="AAPL")]},
            self.datasets(ds1=["SPY"], ds2=["AAPL"], ds3=[]), ["ds1", "ds2", "ds3"],
        )
        assert missing == [(APPLE_TRADER_KEY, "AAPL", ["ds1", "ds3"])]


class TestBreachShiftRecords:
    """"Move to the extreme so far" moves both sides since 2026-09-23 ("shift");
    a record made under the rule it used to mean ("extreme") replays that."""

    def test_a_record_under_the_earlier_rule_replays_it_and_keeps_its_signature(self):
        agent = rule_agent(APPLE_TRADER_KEY)
        old = agent.from_record({"model_key": "highlow", "breach_update": "extreme"})
        assert old.breach_update == "extreme"
        assert ",breach=extreme" in agent.signature(old)

    def test_a_shift_record_still_signs_as_shift(self):
        """The default moved to "brownian" on 2026-09-29; a record made under
        "shift" names it, so it keeps its signature."""
        agent = rule_agent(APPLE_TRADER_KEY)
        record = agent.to_record(AppleTraderConfig(model_key="highlow", breach_update="shift"))
        assert ",breach=shift" in agent.signature(agent.from_record(record))

    def test_the_earlier_rule_is_a_valid_sweep_value_but_not_offered(self):
        from ml_lab import tuning as tu

        choice = tu.CHOICES["breach_update"]
        assert "extreme" in choice.options
        assert "extreme" not in choice.pickable
        assert choice.pickable == ("off", "shift", "brownian", "conditional", "hybrid")

