"""Apple Trader on Next2h: the room rules, driven by a scripted forecast.

These pin the RULES -- notebook 5's pick, `trading._run` -- without the saved
model or market data: when a forecast is a buy (room up at least `next2h_rr` ×
the room down), the take and the stop hung off the decision bar's close, the
stop before the take, the two-hour clock, the decision again on the exit bar
-- plus how the strategy is kept apart from the others (the signature, the
settings, the tuning axes, a restart) and that Orchestra offers it.
`TestNotebookParity` drives the trader through each stock's test sessions
(AMD's and MU's 199, AAPL's 184) on its notebook's own forecasts and bars and asks for the rule's
test trades back (AMD's 68, MU's 420; AAPL's rule makes none, so its
pack's parity rule's 776). The forecast itself is pinned by
`tests/test_next2h_model.py`.
"""

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from tests.notebook_data import ROOT as NOTEBOOK_ROOT
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from agent_stonks import apple_models, clock, orchestra
from agent_stonks import apple_trader as at
from agent_stonks.apple_trader import AppleTraderConfig, config_signature
from agent_stonks.broker import Broker
from agent_stonks.decisions import DecisionTracker
from agent_stonks.state import AppState
from ml_lab import tuning

TICKER = "AMD"
# 10:30 ET on a Tuesday.
MIDSESSION = datetime(2026, 7, 21, 14, 30, tzinfo=timezone.utc)
ADR = 0.03
BUNDLE = {"kind": "next2h", "path": "stub"}
RR, KAPPA, LAM, HOLD = 1.1, 0.75, 3.0, 120


class FakeBroker(Broker):
    def __init__(self, price: float = 100.0):
        self.price = price

    def get_current_price(self, symbol, key, secret, feed="iex") -> float:
        return self.price

    def submit_order(self, symbol, side, quantity, price) -> dict:
        return {"status": "filled", "filled_qty": quantity, "filled_price": price}


@pytest.fixture
def state() -> AppState:
    s = AppState()
    s.set_symbols([TICKER])
    s.api_key, s.api_secret, s.feed = "k", "s", "iex"
    return s


@pytest.fixture(autouse=True)
def market_open():
    clock.set_simulated(MIDSESSION)
    yield
    clock.clear()


def _forecast(minute: int, price: float, up: float, down: float) -> dict:
    """A `next2h_model.forecast_at` answer for rooms `up` and `down` (log)."""
    return {
        "minute": minute, "price": price, "adr": ADR, "vol_clock": 1.0,
        "up": up / ADR, "dn": down / ADR, "U": up, "D": down,
        "pred_high": price * math.exp(up), "pred_low": price * math.exp(-down),
        "ratio": up / down if down else float("nan"),
    }


def fake_module(forecasts: dict, adr=ADR) -> SimpleNamespace:
    """`next2h_model` as the trader reads it, answering from `forecasts`
    (minute -> forecast dict or exception)."""

    def forecast_at(bundle, ticker, day, minute, key=None, secret=None):
        found = forecasts.get(minute)
        if isinstance(found, Exception):
            raise found
        if found is None:
            raise ValueError(f"no forecast at {minute}")
        return found

    def session_adr(bundle, ticker, day, key=None, secret=None):
        if isinstance(adr, Exception):
            raise adr
        return adr

    return SimpleNamespace(
        forecast_at=forecast_at, session_adr=session_adr, FIRST_DECISION=4, LAST_DECISION=269,
        is_fomc_scaled=lambda *a, **k: False, is_half_day=lambda day: False,
        is_session=lambda day: True, warm=lambda *a, **k: None,
    )


class Tape:
    """Today's closed bars and the rooms scripted for each of them:
    `append(close, up=..., down=..., low=..., high=...)`, minute 60 (10:30) onwards."""

    OPEN = pd.Timestamp("2026-07-21 09:30", tz="America/New_York")

    def __init__(self, monkeypatch, broker: FakeBroker):
        self.broker = broker
        self.rows: "list[dict]" = []
        self.index: "list[pd.Timestamp]" = []
        self.forecasts: "dict[int, dict | Exception]" = {}
        self.module = fake_module(self.forecasts)
        monkeypatch.setattr(at, "_next2h", lambda: self.module)
        monkeypatch.setattr(at.momentum_regime, "minute_frame", lambda *a, **k: self.frame())

    def append(self, close: float, up: float = 0.0, down: float = 0.01, low=None, high=None,
               error: "Exception | None" = None, minute=None) -> int:
        minute = 60 + len(self.rows) if minute is None else minute
        self.index.append(self.OPEN + pd.Timedelta(minutes=minute))
        self.rows.append({"open": close, "high": close if high is None else high,
                          "low": close if low is None else low, "close": close, "volume": 1e5})
        if error is not None:
            self.forecasts[minute] = error
        elif 4 <= minute <= 269:
            self.forecasts[minute] = _forecast(minute, close, up, down)
        self.broker.price = close
        return minute

    def frame(self) -> pd.DataFrame:
        return at.momentum_regime.add_session_columns(
            pd.DataFrame(self.rows, index=pd.DatetimeIndex(self.index))
        )


def next2h_config(**kwargs) -> AppleTraderConfig:
    """Notebook 5's pick; no days off and none of the circuit breakers, which
    the notebook does not have."""
    kwargs.setdefault("skip_events", ())
    kwargs.setdefault("no_buy_spy_fall_k", 0.0)
    kwargs.setdefault("sell_on_spy_drop_k", 0.0)
    kwargs.setdefault("no_buy_down_negative_gamma", False)
    kwargs.setdefault("ticker", TICKER)
    return AppleTraderConfig(model_key=apple_models.NEXT2H_KEY, **kwargs)


def _setup(monkeypatch, state, **config):
    broker = FakeBroker(100.0)
    tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
    tape = Tape(monkeypatch, broker)
    trader = at.build_trader(next2h_config(**config), BUNDLE)
    assert isinstance(trader, at.Next2hTrader)
    return trader, tracker, tape


def cycle(trader, state, tracker) -> str:
    """One cycle as the live loop runs it: the rules, then the memory published."""
    outcome = trader.run_cycle(BUNDLE, state, tracker)
    trader.publish_memory(state)
    return outcome


def _exits(state) -> "list[str]":
    return [e.get("exit") for e in state.agent_log if e.get("type") == "decision" and e.get("action") == "sell"]


UP, DOWN = 0.012, 0.010          # ratio 1.2: a buy at rr 1.1
TAKE = 100.0 * math.exp(KAPPA * UP)
STOP = 100.0 * math.exp(-LAM * DOWN)


class TestEntry:
    def test_more_room_up_than_the_entry_asks_buys_with_a_take_and_a_stop(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=UP, down=DOWN)
        assert cycle(trader, state, tracker) == "bought"
        assert tracker.position_for(TICKER) > 0
        assert trader.entry["take"] == pytest.approx(TAKE)
        assert trader.entry["stop"] == pytest.approx(STOP)
        assert trader.entry["due"] == 60 + HOLD

    @pytest.mark.parametrize("up, down", [
        (0.0109, 0.010),         # under 1.1 ×
        (0.012, 0.0),            # no room down: the notebook skips it
        (0.0, -0.01),            # no room up
        (float("nan"), 0.01),
    ])
    def test_no_buy_without_enough_room_up(self, monkeypatch, state, up, down):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=up, down=down)
        assert cycle(trader, state, tracker) == "hold"
        assert tracker.position_for(TICKER) == 0

    def test_exactly_the_entry_ratio_buys(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=RR * 0.01, down=0.01)
        assert cycle(trader, state, tracker) == "bought"

    def test_the_take_and_stop_hang_off_the_decision_close_not_the_fill(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=UP, down=DOWN)
        tape.broker.price = 100.5           # the fill is worse than the decision bar's close
        cycle(trader, state, tracker)
        assert trader.entry["price"] == pytest.approx(100.5)
        assert trader.entry["take"] == pytest.approx(TAKE)

    def test_no_forecast_outside_09_34_to_13_59(self, monkeypatch, state):
        for minute in (3, 270):
            trader, tracker, tape = _setup(monkeypatch, state)
            tape.forecasts[minute] = _forecast(minute, 100.0, UP, DOWN)
            tape.append(100.0, minute=minute)
            assert cycle(trader, state, tracker) == "hold"
            assert tracker.position_for(TICKER) == 0

    def test_a_forecast_that_fails_is_said_once(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        for _ in range(3):
            tape.append(100.0, error=ValueError("no option positioning"))
            assert cycle(trader, state, tracker) == "hold"
        errors = [e for e in state.agent_log if e.get("type") == "error"]
        assert len(errors) == 1 and "no option positioning" in errors[0]["text"]

    def test_no_adr_no_session(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.module.session_adr = lambda *a, **k: (_ for _ in ()).throw(ValueError("too little history"))
        tape.append(100.0, up=UP, down=DOWN)
        assert cycle(trader, state, tracker) == "no_data"
        assert trader.blocked is not None

    def test_a_bar_read_twice_is_acted_on_once(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        held = tracker.position_for(TICKER)
        assert cycle(trader, state, tracker) == "hold"
        assert tracker.position_for(TICKER) == held

    def test_held_it_buys_no_more(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        held = tracker.position_for(TICKER)
        tape.append(100.0, up=UP * 2, down=DOWN)
        assert cycle(trader, state, tracker) == "hold"
        assert tracker.position_for(TICKER) == held


class TestExits:
    def test_the_take(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        tape.append(TAKE, high=TAKE)
        assert cycle(trader, state, tracker) == "sold"
        assert _exits(state) == ["take"]

    def test_the_stop(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        tape.append(STOP, low=STOP)
        assert cycle(trader, state, tracker) == "sold"
        assert _exits(state) == ["stop"]

    def test_a_bar_touching_both_is_a_stop(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        tape.append(100.0, low=STOP - 0.01, high=TAKE + 0.01)
        cycle(trader, state, tracker)
        assert _exits(state) == ["stop"]

    def test_out_after_the_hold(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state, next2h_hold_minutes=3)
        tape.append(100.0, up=UP, down=DOWN)        # decided at 60, due at 63
        cycle(trader, state, tracker)
        for _ in range(2):
            tape.append(100.0)
            assert cycle(trader, state, tracker) == "hold"
        tape.append(100.0)
        assert cycle(trader, state, tracker) == "sold"
        assert _exits(state) == ["time"]

    def test_a_take_or_stop_switched_off_never_sells(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state, next2h_take_k=0.0, next2h_stop_k=0.0)
        tape.append(100.0, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        assert trader.entry["take"] is None and trader.entry["stop"] is None
        tape.append(100.0, low=90.0, high=110.0)
        assert cycle(trader, state, tracker) == "hold"

    def test_the_flatten(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        monkeypatch.setattr(trader, "closing_soon", lambda: True)
        tape.append(100.0)
        assert cycle(trader, state, tracker) == "sold"
        assert _exits(state) == ["flatten"]

    def test_an_adopted_position_takes_this_bars_forecast(self, monkeypatch, state):
        """A position the ledger holds and no run remembers (a restart): its
        clock starts at this bar, its levels hang off this bar's forecast."""
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=0.0, down=DOWN)
        tracker.record_trade(TICKER, "buy", 10, "earlier run", "k", "s", "iex")
        cycle(trader, state, tracker)
        assert trader.entry["due"] == 60 + HOLD
        assert trader.entry["take"] is None            # no room up to hang a take off
        assert trader.entry["stop"] == pytest.approx(STOP)


class TestRenewal:
    """No sale on a bar that would buy again: the position is kept, on that bar's take,
    stop and clock. Until 2026-12-27 it sold and bought back in the same minute, as the
    notebook does."""

    #: The bar after the buy, by the exit it calls for: (close, low, high).
    EXIT_BARS = {
        "take": (TAKE, None, TAKE), "stop": (STOP, STOP, None), "time": (100.5, None, None),
    }

    def _held(self, monkeypatch, state, **config):
        trader, tracker, tape = _setup(monkeypatch, state, next2h_hold_minutes=1, **config)
        tape.append(100.0, up=UP, down=DOWN)
        assert cycle(trader, state, tracker) == "bought"
        return trader, tracker, tape

    def _exit_bar(self, tape, kind, up=UP, down=DOWN):
        close, low, high = self.EXIT_BARS[kind]
        return close, tape.append(close, low=low, high=high, up=up, down=down)

    @pytest.mark.parametrize("kind", list(EXIT_BARS))
    def test_no_exit_sells_while_the_bar_would_buy(self, monkeypatch, state, kind):
        trader, tracker, tape = self._held(monkeypatch, state)
        shares, fill = tracker.position_for(TICKER), trader.entry["price"]
        close, minute = self._exit_bar(tape, kind)
        assert cycle(trader, state, tracker) == "hold"
        assert _exits(state) == [] and len(tracker.snapshot()["decisions"]) == 1
        assert tracker.position_for(TICKER) == shares and trader.entry["price"] == fill
        assert (trader.entry["decided"], trader.entry["due"]) == (minute, minute + 1)
        assert trader.entry["take"] == pytest.approx(close * math.exp(KAPPA * UP))
        assert trader.entry["stop"] == pytest.approx(close * math.exp(-LAM * DOWN))
        said = [e["text"] for e in state.agent_log if "The buy condition still holds" in e.get("text", "")]
        assert len(said) == 1

    @pytest.mark.parametrize("kind", list(EXIT_BARS))
    def test_the_same_bar_sells_once_the_condition_is_off(self, monkeypatch, state, kind):
        trader, tracker, tape = self._held(monkeypatch, state)
        self._exit_bar(tape, kind, up=0.0109)       # 1.09 x, under the 1.1 entry
        assert cycle(trader, state, tracker) == "sold"
        assert _exits(state) == [kind] and tracker.position_for(TICKER) == 0

    def test_the_new_levels_are_the_ones_that_sell(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        tape.append(TAKE, high=TAKE, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        tape.append(TAKE, high=TAKE)                # the first take: no longer one
        assert cycle(trader, state, tracker) == "hold"
        higher = TAKE * math.exp(KAPPA * UP)
        tape.append(higher, high=higher)
        assert cycle(trader, state, tracker) == "sold"
        assert _exits(state) == ["take"]

    @pytest.mark.parametrize("refuse", ["hand", "spy", "gamma", "gate"])
    def test_what_refuses_a_buy_lets_the_exit_sell(self, monkeypatch, state, refuse):
        """A pair that may not buy is not kept in its position by a forecast."""
        trader, tracker, tape = self._held(monkeypatch, state)
        if refuse == "hand":
            monkeypatch.setattr(trader, "_stopped_by_hand", lambda *a, **k: True)
        elif refuse == "spy":
            trader.session["spy_breaker"] = "SPY fell"
        elif refuse == "gamma":
            monkeypatch.setattr(trader, "_down_negative_gamma", lambda *a, **k: "it is down")
        else:
            trader.entry_gate = lambda: "Orchestra stopped for the day"
        self._exit_bar(tape, "take")
        assert cycle(trader, state, tracker) == "sold"
        assert _exits(state) == ["take"] and tracker.position_for(TICKER) == 0

    def test_a_restart_takes_back_the_renewed_levels(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        tape.append(TAKE, high=TAKE, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        kept = dict(trader.entry)
        again = at.build_trader(next2h_config(), BUNDLE)
        tape.append(TAKE)
        cycle(again, state, tracker)
        for name in ("price", "take", "stop", "due", "decided"):
            assert again.entry[name] == kept[name]


class TestAdrStop:
    """The stop loss: ADRs under the fill, whatever the forecast says, then a pause."""

    K = 0.5
    LOSS = 100.0 * math.exp(-0.5 * ADR)
    PAUSE = 15

    def _held(self, monkeypatch, state, **config):
        config = {"next2h_adr_stop_k": self.K, "next2h_stop_k": 0.0, **config}
        trader, tracker, tape = _setup(monkeypatch, state, **config)
        tape.append(100.0, up=UP, down=DOWN)
        assert cycle(trader, state, tracker) == "bought"
        return trader, tracker, tape

    def test_it_sells_while_the_bar_would_still_buy(self, monkeypatch, state):
        trader, tracker, tape = self._held(monkeypatch, state)
        tape.append(self.LOSS, low=self.LOSS - 0.01, up=UP, down=DOWN)
        assert cycle(trader, state, tracker) == "sold"
        assert _exits(state) == ["adr_stop"] and tracker.position_for(TICKER) == 0

    def test_above_it_nothing_sells(self, monkeypatch, state):
        trader, tracker, tape = self._held(monkeypatch, state)
        tape.append(self.LOSS + 0.05, low=self.LOSS + 0.01)
        assert cycle(trader, state, tracker) == "hold"

    def test_off_by_default(self, monkeypatch, state):
        trader, tracker, tape = self._held(monkeypatch, state, next2h_adr_stop_k=0.0)
        assert AppleTraderConfig(model_key=apple_models.NEXT2H_KEY).next2h_adr_stop_k == 0
        tape.append(80.0, up=UP, down=DOWN)
        assert cycle(trader, state, tracker) == "hold"

    def test_it_comes_before_the_stop_on_the_same_bar(self, monkeypatch, state):
        trader, tracker, tape = self._held(monkeypatch, state, next2h_stop_k=LAM)
        tape.append(90.0, low=90.0)
        cycle(trader, state, tracker)
        assert _exits(state) == ["adr_stop"]

    def test_no_buy_until_the_pause_is_over(self, monkeypatch, state):
        trader, tracker, tape = self._held(monkeypatch, state)
        stopped = tape.append(self.LOSS, low=self.LOSS - 0.01, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        for _ in range(self.PAUSE - 1):
            tape.append(self.LOSS, up=UP, down=DOWN)
            assert cycle(trader, state, tracker) == "hold"
        assert tape.append(self.LOSS, up=UP, down=DOWN) == stopped + self.PAUSE
        assert cycle(trader, state, tracker) == "bought"

    def test_a_renewal_does_not_move_it(self, monkeypatch, state):
        """It hangs off the fill, not off the bar the position was kept on."""
        trader, tracker, tape = self._held(monkeypatch, state)
        before = trader._adr_stop()
        assert before == pytest.approx(self.LOSS)
        tape.append(TAKE, high=TAKE, up=UP, down=DOWN)
        assert cycle(trader, state, tracker) == "hold"
        assert trader.entry["decided"] == 61 and trader._adr_stop() == before

    def test_a_restart_keeps_the_stop_and_the_pause(self, monkeypatch, state):
        trader, tracker, tape = self._held(monkeypatch, state)
        config = next2h_config(next2h_adr_stop_k=self.K, next2h_stop_k=0.0)
        again = at.build_trader(config, BUNDLE)
        tape.append(self.LOSS, low=self.LOSS - 0.01, up=UP, down=DOWN)
        assert cycle(again, state, tracker) == "sold"
        third = at.build_trader(config, BUNDLE)
        tape.append(self.LOSS, up=UP, down=DOWN)
        assert cycle(third, state, tracker) == "hold"
        assert third.session["cool_until"] == again.session["cool_until"] == 61 + self.PAUSE

    def test_the_record_carries_it_for_the_chart(self, monkeypatch, state):
        trader, tracker, tape = self._held(monkeypatch, state)
        assert trader.session["history"][-1]["adr_stop"] == pytest.approx(self.LOSS)

    def test_it_is_signed_and_listed_only_when_on(self):
        on, off = next2h_config(next2h_adr_stop_k=0.5), next2h_config()
        assert "stop=3D,sl=0.5A,hold=120m" in config_signature(on) and "sl=" not in config_signature(off)
        rows = {name: value for _, name, value in at.config_settings(on)}
        assert rows["Stop loss"] == "0.5 ADR under the fill"

    def test_a_record_from_before_it_has_none(self):
        from dataclasses import asdict

        from simlab.rule_agents import rule_agent

        raw = asdict(next2h_config(next2h_adr_stop_k=0.5))
        raw.pop("next2h_adr_stop_k")
        assert rule_agent(at.APPLE_TRADER_KEY).from_record(raw).next2h_adr_stop_k == 0


class TestRestart:
    def test_a_restart_takes_back_the_position_its_levels_and_clock(self, monkeypatch, state):
        trader, tracker, tape = _setup(monkeypatch, state)
        tape.append(100.0, up=UP, down=DOWN)
        cycle(trader, state, tracker)
        before = dict(trader.entry)
        again = at.build_trader(next2h_config(), BUNDLE)
        tape.append(100.0)
        cycle(again, state, tracker)
        for name in ("take", "stop", "due", "decided"):
            assert again.entry[name] == before[name]

    def test_a_config_built_before_the_rename_comes_back_as_next2h(self):
        """GoodMoments3 became Next2h on 2026-12-21. An agent started before
        that keeps publishing configs of the old class, by the old names."""

        @dataclass
        class OldConfig:
            ticker: str = "MU"
            model_key: str = "goodmoments3"
            gm3_rr: float = 0.95
            gm3_hold_minutes: int = 90

        c = at.as_config(OldConfig())
        assert (c.model_key, c.ticker, c.next2h_rr, c.next2h_hold_minutes) == ("next2h", "MU", 0.95, 90)


class TestStrategy:
    def test_the_signature_carries_only_its_own_rules(self):
        c = next2h_config(position_pct=50.0)
        assert config_signature(c) == (
            "next2h_AMD(rr=1.1,take=0.75U,stop=3D,hold=120m,size=50%)"
        )
        assert config_signature(next2h_config(next2h_take_k=0, next2h_stop_k=0)).startswith(
            "next2h_AMD(rr=1.1,take=off,stop=off,"
        )
        # A day-range field changes nothing under these rules.
        assert config_signature(next2h_config(buy_k=0.9)) == config_signature(next2h_config())

    def test_its_settings_rows(self):
        rows = {(group, name): value for group, name, value in at.config_settings(next2h_config())}
        assert rows[("Signal", "Entry: room up at least")] == "1.1 × the room down"
        assert rows[("Signal", "Out after")] == "120 min"

    @pytest.mark.parametrize("field, value", [
        ("next2h_rr", 0.0), ("next2h_take_k", -0.1), ("next2h_stop_k", -1.0),
        ("next2h_adr_stop_k", -0.1), ("next2h_adr_stop_k", float("nan")),
        ("next2h_hold_minutes", 0), ("next2h_hold_minutes", 2.5),
    ])
    def test_bad_numbers_are_refused(self, field, value):
        with pytest.raises(ValueError):
            next2h_config(**{field: value})

    def test_the_model_is_amds_mus_and_aapls_and_runs_its_own_rules(self):
        assert apple_models.strategy(apple_models.NEXT2H_KEY) == apple_models.STRATEGY_ROOM
        for ticker in ("AMD", "MU", "AAPL"):
            assert apple_models.NEXT2H_KEY in apple_models.keys_for(ticker)
        assert apple_models.NEXT2H_KEY not in apple_models.keys_for("GOOG")   # removed 2026-12-25
        assert apple_models.NEXT2H_KEY not in apple_models.keys_for("NVDA")

    def test_a_new_mu_run_starts_on_mus_long_only_rule(self):
        """MU's notebook picked a rule that mostly sells short; a new run starts on its
        long-only rule on MU's own ratio (`config.APPLE_TRADER_NEXT2H_RULES_BY_TICKER`)."""
        assert at.gm_rules_for("MU", apple_models.NEXT2H_KEY) == {"next2h_rr": 0.933, "next2h_take_k": 1.0}
        assert at.gm_rules_for("AMD", apple_models.NEXT2H_KEY) == {}
        assert at.gm_rules_for("MU", apple_models.GOODMOMENTS_KEY) == {"gm_enter": 0.08, "gm_exit": -0.02}
        c = at.shipped_config("MU", apple_models.NEXT2H_KEY)
        assert (c.next2h_rr, c.next2h_take_k, c.next2h_stop_k, c.next2h_hold_minutes) == (0.933, 1.0, 3.0, 120)
        assert config_signature(c).startswith("next2h_MU(rr=0.933,take=1U,stop=3D,hold=120m,")

    def test_a_new_aapl_run_starts_on_aapls_long_only_rule(self):
        """AAPL's notebook picked a rule that sold short on every trade; a new run starts on the
        long-only rule on AAPL's own ratio its notebook declared before the test (which made no
        test trade)."""
        assert at.gm_rules_for("AAPL", apple_models.NEXT2H_KEY) == {"next2h_rr": 1.047, "next2h_take_k": 1.0}
        c = at.shipped_config("AAPL", apple_models.NEXT2H_KEY)
        assert (c.next2h_rr, c.next2h_take_k, c.next2h_stop_k, c.next2h_hold_minutes) == (1.047, 1.0, 3.0, 120)
        assert config_signature(c).startswith("next2h_AAPL(rr=1.047,take=1U,stop=3D,hold=120m,")

    def test_orchestra_races_it(self):
        """Since 2026-12-20 (the user's request): every stock with a pack is a pair."""
        assert apple_models.STRATEGY_ROOM in orchestra.STRATEGIES
        offered = orchestra.all_pairs()
        for ticker in apple_models.NEXT2H_TICKERS:
            assert f"{ticker}:{apple_models.NEXT2H_KEY}" in offered
        assert orchestra.pair_fields(apple_models.NEXT2H_KEY) == orchestra.ROOM_PAIR_FIELDS

    def test_tuning_offers_only_its_own_axes(self):
        key = apple_models.NEXT2H_KEY
        assert tuning.axes_for(key, ["buy_k", "gm_enter", "next2h_rr", "next2h_stop_k", "position_pct"]) == [
            "next2h_rr", "next2h_stop_k", "position_pct",
        ]
        assert tuning.default_axes(key) == ("next2h_rr", "next2h_stop_k")
        assert "next2h_rr" not in tuning.axes_for(apple_models.HIGHLOW_KEY, ["next2h_rr", "buy_k"])


class TestForm:
    """The Apple Trader form's Next2h section: notebook 5's numbers, read into
    the configuration, and none of the other rule sets' knobs."""

    @staticmethod
    def _form() -> None:
        import streamlit as st

        from agent_stonks import apple_trader_ui

        copy = apple_trader_ui.FormCopy(
            prefix="t", unavailable_suffix="", instrument_help="", model_help=""
        )
        st.session_state["out"] = apple_trader_ui.params(["AMD"], copy)

    @pytest.fixture
    def app(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        monkeypatch.setattr(apple_models, "load", lambda *a, **k: {"model": "stub"})
        app = AppTest.from_function(self._form, default_timeout=30)
        app.run()
        app.selectbox(key="t_ticker").select("AMD").run()
        app.selectbox(key="t_model_AMD").select(apple_models.NEXT2H_KEY).run()
        assert not app.exception, app.exception
        return app

    def test_it_opens_on_notebook_5s_rules(self, app):
        out = app.session_state["out"]
        assert out.model_key == apple_models.NEXT2H_KEY
        assert (out.next2h_rr, out.next2h_take_k, out.next2h_stop_k, out.next2h_hold_minutes) == (RR, KAPPA, LAM, HOLD)
        keys = {w.key for w in app.number_input}
        assert not any(k and k.startswith(("t_gm_enter", "t_ff_", "t_buy_k")) for k in keys)

    def test_mu_opens_on_its_long_only_rule(self, app):
        app.selectbox(key="t_ticker").select("MU").run()
        app.selectbox(key="t_model_MU").select(apple_models.NEXT2H_KEY).run()
        assert not app.exception, app.exception
        out = app.session_state["out"]
        assert (out.ticker, out.next2h_rr, out.next2h_take_k, out.next2h_stop_k) == ("MU", 0.933, 1.0, 3.0)
        assert app.number_input(key="t_next2h_rr_next2h_MU").value == pytest.approx(0.933)

    def test_aapl_opens_on_its_long_only_rule(self, app):
        app.selectbox(key="t_ticker").select("AAPL").run()
        app.selectbox(key="t_model_AAPL").select(apple_models.NEXT2H_KEY).run()
        assert not app.exception, app.exception
        out = app.session_state["out"]
        assert (out.ticker, out.next2h_rr, out.next2h_take_k, out.next2h_stop_k) == ("AAPL", 1.047, 1.0, 3.0)
        assert app.number_input(key="t_next2h_rr_next2h_AAPL").value == pytest.approx(1.047)

    def test_its_numbers_reach_the_configuration(self, app):
        app.number_input(key="t_next2h_rr_next2h_AMD").set_value(1.2).run()
        app.number_input(key="t_next2h_stop_k_next2h_AMD").set_value(0.0).run()
        app.number_input(key="t_next2h_adr_stop_k_next2h_AMD").set_value(0.5).run()
        app.number_input(key="t_next2h_hold_minutes_next2h_AMD").set_value(90).run()
        out = app.session_state["out"]
        assert (out.next2h_rr, out.next2h_stop_k, out.next2h_hold_minutes) == (1.2, 0.0, 90)
        assert out.next2h_adr_stop_k == 0.5
        assert "stop=off" in config_signature(out)


# --- parity with notebook 5 ----------------------------------------------------

NEXT2H_DIR = NOTEBOOK_ROOT / "Next2h"
GM_DATA = NOTEBOOK_ROOT / "GoodMoments" / "data"
# Per stock: its notebook's predictions, its GoodMoments minute bars, and how many test trades
# the pack's rule made -- or, where the pack carries a parity rule (AAPL's rule never trades on
# the test), that rule's.
PARITY = {
    "AMD": (NEXT2H_DIR / "data", GM_DATA / "AMD" / "minutes.parquet", 68),
    "MU": (NEXT2H_DIR / "data" / "MU", GM_DATA / "MU" / "minutes.parquet", 420),
    "AAPL": (NEXT2H_DIR / "data" / "AAPL", GM_DATA / "minutes.parquet", 776),
}


@pytest.mark.parity
class TestNotebookParity:
    @pytest.mark.parametrize("ticker", list(PARITY))
    def test_the_rules_test_trades_come_back(self, monkeypatch, state, ticker):
        """The rule's test trades (AMD: notebook 5's pick; MU: its long-only rule;
        AAPL: its pack's parity rule, rr 1.0, since its own makes no test trade),
        decided bar by bar by the app's trader on the notebook's own forecasts
        (`pred_high`/`pred_low` × ADR, `trading.room`) and SIP bars: the same
        sessions, decision minutes, exit minutes and exit reasons. Fills differ
        by design (market orders after the bar), so prices are not compared.

        Renewals are off here: the notebook sells on a bar that buys again and
        counts the next stretch as a trade of its own (`Next2hTrader.RENEWS`).

        One difference by design: the app flattens 5 minutes before the bell,
        while the notebook runs a trade decided after about 13:55 to the 15:59
        bar's close. Such a trade must be the notebook's in its day and entry,
        and sold by the flatten no later than the notebook sold it (no decision
        comes after 13:59, so nothing later can differ)."""
        pred_dir, minutes_path, n_trades = PARITY[ticker]
        pack = apple_models.MODELS[apple_models.NEXT2H_KEY].path(ticker)
        if not ((pred_dir / "pred_high.parquet").exists() and minutes_path.exists() and pack.exists()):
            pytest.skip(f"needs FinNotebooks/Next2h's {ticker} predictions, its minutes and the pack")
        raw = json.loads(pack.read_text())
        rules, want = raw["rules"], raw["check"]["trades"]
        if raw["check"].get("parity"):
            rules, want = {**rules, **raw["check"]["parity"]["rule"]}, raw["check"]["parity"]["trades"]
        state.set_symbols([ticker])
        hi = pd.read_parquet(pred_dir / "pred_high.parquet")
        lo = pd.read_parquet(pred_dir / "pred_low.parquet")
        pred = hi.rename(columns={"pred": "pred_up"}).merge(
            lo[["date", "minute", "pred"]].rename(columns={"pred": "pred_dn"}), on=["date", "minute"]
        )
        pred = pred[pred["split"] == "test"]
        pred = pred.assign(U=pred["pred_up"] * pred["adr"], D=pred["pred_dn"] * pred["adr"])
        bars = pd.read_parquet(minutes_path)
        bars_by_day = bars.groupby("date", sort=False)
        want = pd.DataFrame(want)
        assert len(want) == n_trades

        broker = FakeBroker(100.0)
        tracker = DecisionTracker(starting_cash=1e9, broker=broker)
        forecasts: dict = {}
        monkeypatch.setattr(at, "_next2h", lambda: fake_module(forecasts))
        view = {}
        monkeypatch.setattr(at.momentum_regime, "minute_frame", lambda *a, **k: view["frame"])
        trader = at.build_trader(next2h_config(
            ticker=ticker, position_pct=10.0,
            next2h_rr=rules["rr"], next2h_take_k=rules["kappa"], next2h_stop_k=rules["lam"],
        ), BUNDLE)
        trader.quiet_read = True
        trader.RENEWS = False
        fills: "list[tuple[pd.Timestamp, str, str | None]]" = []
        log_decision = trader.log_decision

        def capture(state_, decision, extra=None):
            if decision.status == "filled":
                fills.append((pd.Timestamp(clock.now()), decision.action, (extra or {}).get("exit")))
            log_decision(state_, decision, extra)

        monkeypatch.setattr(trader, "log_decision", capture)

        for day, rows in pred.groupby("date", sort=True):
            day = pd.Timestamp(day)
            p = rows.set_index("minute")
            forecasts.clear()
            for minute, row in p.iterrows():
                if np.isfinite(row["U"]) and np.isfinite(row["D"]):
                    forecasts[int(minute)] = {
                        "minute": int(minute), "price": float(row["close"]), "U": float(row["U"]),
                        "D": float(row["D"]), "pred_high": float(row["close"] * math.exp(row["U"])),
                        "pred_low": float(row["close"] * math.exp(-row["D"])),
                        "ratio": float(row["U"] / row["D"]) if row["D"] else float("nan"),
                    }
            b = bars_by_day.get_group(day).sort_values("minute")
            open_ts = pd.Timestamp(day).tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30)
            whole = at.momentum_regime.add_session_columns(pd.DataFrame(
                {c: b[c].to_numpy(float) for c in ("open", "high", "low", "close", "volume")},
                index=pd.DatetimeIndex([open_ts + pd.Timedelta(minutes=int(m)) for m in b["minute"]]),
            ))
            for i in range(len(whole)):
                # Each cycle at the bar's close, as the live loop runs it.
                clock.set_simulated((whole.index[i] + pd.Timedelta(minutes=1)).to_pydatetime())
                view["frame"] = whole.iloc[: i + 1]
                broker.price = float(whole["close"].iloc[i])
                trader.run_cycle(BUNDLE, state, tracker)

        def bar_of(stamp: pd.Timestamp) -> "tuple[str, int]":
            bar = stamp.tz_convert("America/New_York") - pd.Timedelta(minutes=1)
            return f"{bar:%Y-%m-%d}", int((bar - bar.normalize()).total_seconds() // 60) - 570

        names = {"take": "take profit", "stop": "stop", "time": "time", "flatten": "flatten"}
        got = []
        for (bought, buy, _), (sold, sell, exit_) in zip(fills[::2], fills[1::2]):
            assert (buy, sell) == ("buy", "sell")
            day, decided = bar_of(bought)
            got.append({"date": day, "entry_min": decided + 1, "exit_min": bar_of(sold)[1],
                        "reason": names[exit_]})
        assert len(fills) % 2 == 0
        want = want[["date", "entry_min", "exit_min", "reason"]].to_dict("records")
        flattened = [(g, w) for g, w in zip(got, want) if g["reason"] == "flatten"]
        for g, w in flattened:
            assert (g["date"], g["entry_min"]) == (w["date"], w["entry_min"]) and w["exit_min"] >= g["exit_min"]
        assert [g for g in got if g["reason"] != "flatten"] == [
            w for g, w in zip(got, want) if g["reason"] != "flatten"
        ]
        assert len(got) == len(want)
