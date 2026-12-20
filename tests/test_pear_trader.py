"""Pear Trader: PerfectPair's AMD-MU divergence rule (agent_stonks/pear_trader.py).

Every test trades a hand-made pack on hand-made tapes: both stocks' typical
15-minute move is 10 bps in every slot, so a move of 20 bps is 2 typical moves,
and each interval's minutes all print the interval's close. The research's own
2026 test, replayed through `run_cycle` trade for trade, is a scratch check
rather than a test (it needs PerfectPair's data); `tests/test_pear_model.py`
pins the arithmetic to the exporter.
"""
import json
import math
from dataclasses import asdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from agent_stonks import clock, market_hours, pear_model, session_store
from agent_stonks import pear_trader as pt
from agent_stonks.broker import Broker
from agent_stonks.decisions import DecisionTracker
from agent_stonks.state import AppState

TZ = market_hours.MARKET_TZ
DAY = datetime(2026, 7, 21, 9, 30, tzinfo=TZ)
SCALE = 0.001

PACK = {
    "pair": ["AMD", "MU"],
    "minutes": 15,
    "session_minutes": 390,
    "kappa": 1.0,
    "scale": {"lookback_sessions": 20, "min_sessions": 5, "smooth_bars": 3,
              "min_bars_per_session": 250},
    "fit": {"from": "2024-01-02", "through": "2025-12-31", "beta_ab": 0.6, "beta_ba": 0.6,
            "score_percentiles": {"1": -0.7, "2.5": -0.6, "5": -0.45, "10": -0.3, "25": 0.0,
                                  "50": 0.25, "75": 0.6, "90": 0.8}},
    "rule": {"entry_pct": 10.0, "exit_pct": 50.0, "hold_intervals": 12, "last_entry_minute": 375},
    "results": {"test": {"from": "2026-01-02", "mean_bps": 3.9, "trades": 281, "t_stat": 0.66}},
}


class Fills(Broker):
    """Fills at the close of the newest minute the clock has seen."""

    def __init__(self, tape):
        self.tape = tape

    def get_current_price(self, symbol, key, secret, feed="iex"):
        return float(self.tape.frame(symbol)["close"].iloc[-1])

    def submit_order(self, symbol, side, quantity, price):
        return {"status": "filled", "filled_qty": quantity, "filled_price": price}


class Tape:
    """Per-interval closes of both stocks, as minute bars: every minute of
    interval j prints its close."""

    def __init__(self, monkeypatch, amd, mu, day=DAY):
        self.day = day
        self.closes = {"AMD": list(amd), "MU": list(mu)}
        self.frames = {s: self._frame(c) for s, c in self.closes.items()}
        monkeypatch.setattr(pt.momentum_regime, "minute_frame", lambda ss: self.frame(ss.symbol))

    def _frame(self, closes):
        rows = [(15 * j + k, c) for j, c in enumerate(closes) for k in range(15)]
        idx = pd.DatetimeIndex([self.day + timedelta(minutes=m) for m, _ in rows])
        return pd.DataFrame({
            "open": [c for _, c in rows], "high": [c for _, c in rows],
            "low": [c for _, c in rows], "close": [c for _, c in rows],
            "volume": 100.0, "minutes_from_open": [float(m) for m, _ in rows],
        }, index=idx)

    def frame(self, symbol):
        f = self.frames[symbol]
        return f[f.index + pd.Timedelta(minutes=1) <= pd.Timestamp(clock.now())]


class Sym:
    def __init__(self, symbol):
        self.symbol = symbol


@pytest.fixture(autouse=True)
def scales(monkeypatch):
    calls = []

    def fake(pack, symbol, day, key=None, secret=None):
        calls.append((symbol, pd.Timestamp(day).date()))
        return np.full(26, SCALE), 20

    monkeypatch.setattr(pear_model, "session_scale", fake)
    yield calls
    clock.clear()


def setup(monkeypatch, amd, mu, config=None, cash=10_000.0):
    tape = Tape(monkeypatch, amd, mu)
    state = AppState()
    state.symbols = ["AMD", "MU"]
    state.symbol_states = {s: Sym(s) for s in state.symbols}
    tracker = DecisionTracker(starting_cash=cash, broker=Fills(tape), trade_cost=0.0)
    trader = pt.PearTrader(config or pt.PearTraderConfig(), PACK)
    return trader, state, tracker


def run(trader, state, tracker, until_minute, start_minute=1, day=DAY):
    """One cycle a few seconds after each minute closes, as the live loop runs."""
    outcomes = {}
    for m in range(start_minute, until_minute + 1):
        clock.set_simulated(day + timedelta(minutes=m, seconds=5))
        outcomes[m] = trader.run_cycle(state, tracker)
        trader.publish(state)  # as the live loop does after every cycle
    return outcomes


def fills(tracker):
    return [(d.action, d.symbol, d.price) for d in tracker.decisions if d.status == "filled"]


def hhmm(decision):
    return pd.Timestamp(decision.ts).tz_convert(TZ).strftime("%H:%M")


# 09:45-10:00: AMD +20 bps, MU -20 bps -- C = 2(2)(-2)/(4+4+1) = -0.89, under
# p10 (-0.30); MU is the one below what AMD implies (gap 0.6*2 + 2 = 3.2).
AMD = [100.0, 100.2] + [100.2] * 24
MU_HEALS = [50.0, 49.9, 49.9, 50.1] + [50.1] * 22


class TestEntry:
    def test_a_divergence_buys_the_laggard_at_the_interval_close(self, monkeypatch):
        trader, state, tracker = setup(monkeypatch, AMD, [50.0, 49.9] + [49.9] * 24)
        out = run(trader, state, tracker, 30)
        assert fills(tracker) == [("buy", "MU", 49.9)]
        assert out[30] == pt.rule_agent.BOUGHT
        assert all(o != pt.rule_agent.BOUGHT for m, o in out.items() if m != 30)
        assert trader.entry["s"] == 1
        assert tracker.position_for("MU") == 190  # 95% of $10,000 at $49.90

    def test_nothing_is_read_before_the_first_interval_is_over(self, monkeypatch):
        trader, state, tracker = setup(monkeypatch, AMD, MU_HEALS)
        out = run(trader, state, tracker, 15)
        assert set(out.values()) == {pt.rule_agent.WARMING_UP, pt.rule_agent.HOLD}
        assert trader.last_interval == 0
        assert fills(tracker) == []

    def test_moving_together_buys_nothing(self, monkeypatch):
        trader, state, tracker = setup(monkeypatch, AMD, [50.0, 50.1] + [50.1] * 24)
        run(trader, state, tracker, 120)
        assert fills(tracker) == []

    def test_no_buy_after_the_last_entry_minute(self, monkeypatch):
        late_amd = [100.0] * 25 + [100.2]
        late_mu = [50.0] * 25 + [49.9]
        cfg = pt.PearTraderConfig(flatten_before_close_min=0)
        trader, state, tracker = setup(monkeypatch, late_amd, late_mu, cfg)
        run(trader, state, tracker, 389)
        assert fills(tracker) == []
        # The same divergence one interval earlier (15:30-15:45) buys at 15:45.
        trader, state, tracker = setup(monkeypatch, [100.0] * 24 + [100.2] * 2, [50.0] * 24 + [49.9] * 2,
                                       pt.PearTraderConfig(flatten_before_close_min=5))
        run(trader, state, tracker, 380)
        assert fills(tracker) == [("buy", "MU", 49.9)]
        assert hhmm(tracker.decisions[0]) == "15:45"


class TestExit:
    def test_sells_once_the_pair_has_healed_since_the_divergence(self, monkeypatch):
        trader, state, tracker = setup(monkeypatch, AMD, MU_HEALS)
        run(trader, state, tracker, 75)
        assert fills(tracker) == [("buy", "MU", 49.9), ("sell", "MU", 50.1)]
        sale = tracker.decisions[1]
        assert hhmm(sale) == "10:30"
        assert [e for e in state.agent_log if e.get("type") == "decision"][-1]["exit"] == pt.EXIT_HEALED
        assert trader.entry is None

    def test_one_interval_back_to_normal_does_not_sell_an_unhealed_gap(self, monkeypatch):
        """10:00-10:15 both rise together (C of that interval is high) but the
        gap since 09:45 is still open: the window exit holds."""
        trader, state, tracker = setup(monkeypatch, [100.0, 100.2, 100.4] + [100.4] * 23,
                                       [50.0, 49.9, 50.0] + [50.0] * 23)
        run(trader, state, tracker, 45)
        read = state.pear_trader["reads"][-1]
        assert read["c"] > 0.25 and read["window"] < 0.25
        assert fills(tracker) == [("buy", "MU", 49.9)]

    def test_no_buy_at_the_close_that_sold_a_healed_position(self, monkeypatch):
        """At 10:30 the pair has healed since 09:45, and that same interval is a
        new divergence: the sale goes through and nothing is bought.

        10:15-10:30: AMD -10 bps and MU +50 bps, C = 2(-1)(5)/(1+25+1) = -0.37;
        since 09:45 AMD is +10 and MU +30 bps over sqrt(3) typical moves, C 0.46."""
        amd3, mu3 = 100.2 * math.exp(-0.001), 49.9 * math.exp(0.005)
        amd = [100.0, 100.2, 100.2, amd3] + [amd3] * 22
        mu = [50.0, 49.9, 49.9, mu3] + [mu3] * 22
        trader, state, tracker = setup(monkeypatch, amd, mu)
        run(trader, state, tracker, 60)
        reads = {r["end"]: r for r in state.pear_trader["reads"]}
        assert reads["10:30"]["window"] == pytest.approx(2 / (13 / 3), rel=1e-2)
        assert reads["10:30"]["c"] == pytest.approx(-10 / 27, rel=1e-2)
        assert fills(tracker) == [("buy", "MU", 49.9), ("sell", "MU", pytest.approx(mu3))]

    def test_the_time_limit_sells_and_the_same_close_may_buy_again(self, monkeypatch):
        mu = [50.0, 49.9] + [49.9] * 11 + [49.8] + [49.8] * 12  # never heals
        amd = [100.0, 100.2] + [100.2] * 11 + [100.4] + [100.4] * 12
        trader, state, tracker = setup(monkeypatch, amd, mu, pt.PearTraderConfig(hold_intervals=12))
        run(trader, state, tracker, 15 * 14 + 2)
        got = fills(tracker)
        assert got[:2] == [("buy", "MU", 49.9), ("sell", "MU", 49.8)]
        # 12 intervals after 09:45-10:00 closes at 13:00; the 12:45-13:00
        # interval is a fresh divergence, bought at the same close.
        assert [hhmm(d) for d in tracker.decisions] == [
            "10:00", "13:00", "13:00"]
        assert got[2] == ("buy", "MU", 49.8)
        exits = [e.get("exit") for e in state.agent_log if e.get("type") == "decision"]
        assert exits[1] == pt.EXIT_TIME

    def test_flattens_before_the_close(self, monkeypatch):
        amd = [100.0] * 24 + [100.2] * 2
        mu = [50.0] * 24 + [49.9] * 2
        trader, state, tracker = setup(monkeypatch, amd, mu)
        run(trader, state, tracker, 386)
        assert [d.action for d in tracker.decisions] == ["buy", "sell"]
        assert hhmm(tracker.decisions[1]) == "15:55"
        assert [e for e in state.agent_log if e.get("type") == "decision"][-1]["exit"] == pt.EXIT_FLATTEN


class TestTheDay:
    def test_typical_moves_are_read_once_a_session(self, monkeypatch, scales):
        trader, state, tracker = setup(monkeypatch, AMD, MU_HEALS)
        run(trader, state, tracker, 60)
        assert scales == [("AMD", DAY.date()), ("MU", DAY.date())]

    def test_a_half_day_is_sat_out(self, monkeypatch, scales):
        half = datetime(2026, 11, 27, 9, 30, tzinfo=TZ)
        trader, state, tracker = setup(monkeypatch, AMD, MU_HEALS)
        out = run(trader, state, tracker, 30, day=half)
        assert scales == [] and fills(tracker) == []
        assert set(out.values()) == {pt.rule_agent.NO_DATA}
        assert trader.activity(pt.rule_agent.NO_DATA, tracker)[1] == "Agent sits today out (half day)"

    def test_too_little_history_blocks_the_day(self, monkeypatch):
        monkeypatch.setattr(pear_model, "session_scale", lambda *a, **k: (np.full(26, np.nan), 3))
        trader, state, tracker = setup(monkeypatch, AMD, MU_HEALS)
        run(trader, state, tracker, 30)
        assert fills(tracker) == []
        assert trader.activity(pt.rule_agent.NO_DATA, tracker)[0] == pt.rule_agent.FAILED
        assert any("at least 5" in e["text"] for e in state.agent_log if e["type"] == "error")

    def test_a_failed_history_fetch_is_retried(self, monkeypatch):
        calls = []

        def flaky(pack, symbol, day, key=None, secret=None):
            calls.append(symbol)
            if len(calls) == 1:
                raise ConnectionError("no route")
            return np.full(26, SCALE), 20

        monkeypatch.setattr(pear_model, "session_scale", flaky)
        trader, state, tracker = setup(monkeypatch, AMD, [50.0, 49.9] + [49.9] * 24)
        run(trader, state, tracker, 30)
        assert fills(tracker) == [("buy", "MU", 49.9)]

    def test_a_pair_symbol_not_streamed_trades_nothing(self, monkeypatch):
        trader, state, tracker = setup(monkeypatch, AMD, MU_HEALS)
        del state.symbol_states["MU"]
        assert run(trader, state, tracker, 30)[30] == pt.rule_agent.NO_DATA


class TestRestart:
    def test_a_new_trader_continues_the_position_on_its_divergence(self, monkeypatch):
        trader, state, tracker = setup(monkeypatch, AMD, MU_HEALS)
        run(trader, state, tracker, 40)
        trader.publish(state)
        # The day file round trip, then a new trader on the same ledger.
        record = session_store._pear_record(state.pear_trader)
        state.pear_trader = {**record, "running": False}
        second = pt.PearTrader(pt.PearTraderConfig(), PACK)
        run(second, state, tracker, 75, start_minute=41)
        assert fills(tracker) == [("buy", "MU", 49.9), ("sell", "MU", 50.1)]
        assert any("continues its MU position" in e.get("text", "") for e in state.agent_log)

    def test_a_position_it_did_not_buy_is_adopted_from_now(self, monkeypatch):
        trader, state, tracker = setup(monkeypatch, AMD, MU_HEALS)
        clock.set_simulated(DAY + timedelta(minutes=20))
        tracker.record_trade("AMD", "buy", 10, "by hand", "", "")
        run(trader, state, tracker, 22, start_minute=21)
        assert trader.entry["symbol"] == "AMD" and trader.entry["adopted"]
        assert trader.entry["s"] == 1

    def test_a_position_sold_elsewhere_is_forgotten(self, monkeypatch):
        trader, state, tracker = setup(monkeypatch, AMD, [50.0, 49.9] + [49.9] * 24)
        run(trader, state, tracker, 31)
        tracker.record_trade("MU", "sell", tracker.position_for("MU"), "sell everything", "", "")
        run(trader, state, tracker, 33, start_minute=32)
        assert trader.entry is None


class TestConfig:
    def test_the_default_is_the_tested_rule(self):
        c = pt.PearTraderConfig()
        assert (c.pair, c.entry_pct, c.exit_pct, c.hold_intervals, c.last_entry_minute) == (
            ("AMD", "MU"), 10.0, 50.0, 12, 375)
        assert pt.config_signature(c) == "pear[AMD-MU,15m,in<p10,out>=p50,hold=12x15m,size=95%]"
        assert pt.config_error(c, PACK) is None

    def test_only_the_percentiles_the_model_carries(self):
        assert "does not carry" in pt.config_error(pt.PearTraderConfig(entry_pct=7.0), PACK)
        assert "must be under" in pt.config_error(pt.PearTraderConfig(entry_pct=50.0, exit_pct=25.0), PACK)
        assert "fitted on AMD–MU" in pt.config_error(pt.PearTraderConfig(pair=("AMD", "NVDA")), PACK)
        assert pt.config_error(pt.PearTraderConfig(), None) == pear_model.unavailable_reason()

    def test_a_config_survives_the_json_round_trip(self):
        c = pt.PearTraderConfig(entry_pct=5.0, hold_intervals=6, position_pct=50.0)
        raw = asdict(c)
        raw["pair"] = list(raw["pair"])
        assert pt.as_config(raw) == c
        assert pt.as_config({**raw, "unknown": 1}) == c

    def test_the_session_record_keeps_the_position(self):
        state = AppState()
        state.pear_trader = {"date": "2026-07-21", "pair": ["AMD", "MU"], "running": True,
                             "entry": {"symbol": "MU", "s": 1}, "reads": [], "used": {}}
        assert session_store._pear_record(state.pear_trader)["entry"] == {"symbol": "MU", "s": 1}
        assert session_store._pear_record(None) is None


def test_simlab_files_pear_runs_under_its_own_model():
    from simlab import results as sim_results
    from simlab.rule_agents import rule_agent

    agent = rule_agent(pt.PEAR_TRADER_KEY)
    config = agent.from_record(None)
    record = json.loads(json.dumps(agent.to_record(config)))
    assert agent.from_record(record) == config
    assert agent.symbols(config) == ["AMD", "MU"]
    run = {"config_summary": {"rule_based": True, "personality": pt.PEAR_TRADER_KEY,
                              "rule_config": record}}
    assert sim_results.ml_model_key(run) == "PerfectPair AMD–MU"
    # Not one of Apple Trader's models: nothing to overlay on the chart.
    assert sim_results.ml_models(run) is None
