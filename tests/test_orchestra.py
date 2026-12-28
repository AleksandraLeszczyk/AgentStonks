"""Orchestra: Apple Trader's rules on several (ticker, model) pairs over one ledger.

Each racer is a real `DayRangeTrader` on a stubbed forecast, so these pin what
the race adds -- who may buy, who holds, when the race reopens -- and that it
changes nothing about any one racer's own rules: a race of one trades exactly
as a single run does.
"""
import math
from dataclasses import field, fields, make_dataclass, replace
from datetime import datetime, timezone

import pandas as pd
import pytest

from agent_stonks import orchestra as ar
from agent_stonks import apple_trader as at
from agent_stonks import clock, model_overlays, orchestra_defaults, session_store
from agent_stonks.broker import Broker
from agent_stonks.decisions import DecisionTracker
from agent_stonks.state import AppState
from tests.test_apple_trader import dayrange_config

MIDSESSION = datetime(2026, 7, 21, 14, 30, tzinfo=timezone.utc)
OPEN = pd.Timestamp("2026-07-21 09:30", tz="America/New_York")
BUNDLE = {"opening_minutes": 5}

# One forecast per symbol, each a $10 ADR under a $110 high, so at the
# notebook's 0.75 / 0.10 every racer buys at 102.50 and sells at 109.00.
FORECAST = {
    "pred_high": 110.0, "pred_low": 95.0, "prev_avg": 102.0,
    "adr14_abs": 10.0, "or_high": 103.0, "or_low": 101.0,
}
BUY_LEVEL, SELL_LEVEL = 102.5, 109.0


class Broker2(Broker):
    """Fills every order at the symbol's own last price."""

    def __init__(self):
        self.prices: dict[str, float] = {}

    def get_current_price(self, symbol, key, secret, feed="iex") -> float:
        return self.prices[symbol]

    def submit_order(self, symbol, side, quantity, price) -> dict:
        return {"status": "filled", "filled_qty": quantity, "filled_price": price}


class Tapes:
    """Today's minute bars per symbol, each opening with the 09:30 window the
    forecast is built on; `bar` appends the next tradable minute to all of
    them at once, as the clock would."""

    def __init__(self, monkeypatch, symbols, broker=None, open_=OPEN, opening=5):
        self.open = open_
        self.broker = broker
        self.rows = {s: [] for s in symbols}
        self.index: list[pd.Timestamp] = []
        self.forecasts: list[str] = []
        for _ in range(opening):
            self.opening_bar()
        monkeypatch.setattr(at.momentum_regime, "minute_frame", lambda ss: self.frame(ss.symbol))
        monkeypatch.setattr(at.momentum_regime, "compute_momentum", lambda frame, *a, **k: frame)
        monkeypatch.setattr(at, "session_forecast", self._forecast)
        monkeypatch.setattr(at.historical, "fetch_intraday_bars", lambda *a, **k: [])

    def _forecast(self, bundle, ticker, opening, today, key=None, secret=None):
        self.forecasts.append(ticker)
        return dict(FORECAST), None

    def opening_bar(self):
        """The next minute of the 09:30 opening window, on every symbol."""
        i = len(self.index)
        self._stamp(i)
        for s in self.rows:
            self._row(s, 101.0 + i * 0.1, low=100.9, high=101.5)

    def _stamp(self, offset):
        self.index.append(self.open + pd.Timedelta(minutes=offset))

    def _row(self, symbol, close, low=None, high=None):
        self.rows[symbol].append({
            "open": close, "high": close if high is None else high,
            "low": close if low is None else low, "close": close,
            "volume": 1.0e5, "mom": float("nan"),
        })
        if self.broker is not None:
            self.broker.prices[symbol] = close

    def bar(self, **closes):
        """The next minute. `closes[symbol]` is `close` or `(close, low)` or
        `(close, low, high)`; a symbol not named prints a flat 104."""
        self._stamp(60 + len(self.index))
        for symbol in self.rows:
            spec = closes.get(symbol, 104.0)
            spec = spec if isinstance(spec, tuple) else (spec,)
            self._row(symbol, *spec)

    def frame(self, symbol) -> pd.DataFrame:
        rows = self.rows[symbol]
        return at.momentum_regime.add_session_columns(
            pd.DataFrame(rows, index=pd.DatetimeIndex(self.index[: len(rows)]))
        )


@pytest.fixture
def market_open():
    clock.set_simulated(MIDSESSION)
    yield
    clock.clear()


def make_state(symbols) -> AppState:
    state = AppState()
    state.set_symbols(symbols)
    state.api_key, state.api_secret, state.feed = "k", "s", "iex"
    # The bar buffer is taken as the opening window rather than re-fetched.
    state.bar_tape_override = "yfinance"
    return state


def racer(ticker, model_key="highlow", **kwargs):
    return replace(dayrange_config(**kwargs), ticker=ticker, model_key=model_key)


def make_race(
    *configs, selection=None, sources=None, halt_on_stop=False, one_holder=False,
) -> ar.Orchestra:
    race = ar.OrchestraConfig(
        list(configs), selection=selection, halt_on_stop=halt_on_stop, one_holder=one_holder,
    )
    return ar.build_orchestra(race, {k: BUNDLE for k in race.keys}, sources=sources)


def fills(tracker):
    return [(d.symbol, d.action, d.filled_quantity) for d in tracker.decisions if d.status == "filled"]


class TestDaysOff:
    def test_a_pair_sitting_the_day_out_leaves_the_race_to_the_rest(self, market_open, monkeypatch):
        """Each racer checks its own symbol: a geo shock flagged in AAPL's
        briefing benches AAPL's pair, and INTC's still races."""
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        made = pd.Timestamp("2026-07-21 08:30", tz="America/New_York").to_pydatetime()
        at.event_days.record_verdict("AAPL", "geo", "strikes", made)
        at.event_days.record_verdict("INTC", "none", "", made)
        days = at.event_days.CATEGORIES
        race = make_race(racer("AAPL", skip_events=days), racer("INTC", skip_events=days))

        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)

        board = {row["key"]: row["status"] for row in state.orchestra["board"]}
        assert board["AAPL:highlow"] == "sits out today (Geopolitical shock)"
        assert [f[:2] for f in fills(tracker)] == [("INTC", "buy")]


class TestFirstFillTakesTheRace:
    def test_two_buys_on_one_bar_the_first_gets_the_cash_the_next_what_is_left(
        self, market_open, monkeypatch
    ):
        """The user's request of 2026-10-28: both pairs hold. The earlier racer
        in the race's order -- the more profitable in tuning -- is read first
        and buys 95% of the cash; the next buys 95% of what is left."""
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(racer("AAPL"), racer("INTC"))

        race.run_cycle(state, tracker)  # the forecasts
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"

        # $9,500 buys 92 AAPL at $103; 95% of the $522.85 left (after the
        # fee) buys 4 INTC.
        assert fills(tracker) == [("AAPL", "buy", 92), ("INTC", "buy", 4)]
        assert race.holders() == ["AAPL:highlow", "INTC:highlow"]
        assert race.holder == "AAPL:highlow"
        texts = [e.get("text", "") for e in state.agent_log]
        assert "AAPL · HighLow filled: Orchestra holds it." in texts
        assert "INTC · HighLow filled: Orchestra holds it beside AAPL · HighLow." in texts
        # Every pair holds: nobody is left to buy with the cash.
        assert not [t for t in texts if t.startswith("The $")]
        board = {row["key"]: row["status"] for row in state.orchestra["board"]}
        assert board == {"AAPL:highlow": "holding", "INTC:highlow": "holding"}
        assert state.orchestra["holders"] == ["AAPL:highlow", "INTC:highlow"]
        assert race.activity("bought", tracker)[1] == "Agent holding AAPL · HighLow, INTC · HighLow"

    def test_a_later_buy_takes_what_is_left_and_each_sells_its_own(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker, trade_cost=1.15)  # the dollar figures below assume a flat fee
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(racer("AAPL"), racer("INTC"))
        race.run_cycle(state, tracker)
        tapes.bar(INTC=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert race.holders() == ["INTC:highlow"]
        # INTC holds; AAPL, earlier in the order, still races for what is left.
        line = [e["text"] for e in state.agent_log if e.get("text", "").startswith("Orchestra at ")][-1]
        assert line.startswith("Orchestra at ") and "the pairs without a position" in line
        assert "AAPL · HighLow $104.00 vs buy $102.50" in line

        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"
        assert fills(tracker) == [("INTC", "buy", 92), ("AAPL", "buy", 4)]

        # AAPL reaches its target and sells its own 4; INTC holds on.
        tapes.bar(AAPL=(109.5, 109.0, SELL_LEVEL + 0.5))
        assert race.run_cycle(state, tracker) == "sold"
        assert fills(tracker)[-1] == ("AAPL", "sell", 4)
        assert race.holders() == ["INTC:highlow"] and tracker.position_for("INTC") == 92
        texts = [e.get("text", "") for e in state.agent_log]
        flat = texts.index("AAPL · HighLow is flat again; Orchestra still holds INTC · HighLow.")
        # Said once the bar is read, INTC too: a share of AAPL fits in it.
        cash = next(t for t in texts[flat:] if t.startswith("The $"))
        assert cash == "The $546.55 cash left is open to AAPL · HighLow, in that order."

    def test_who_may_buy_with_the_cash_left_is_said_once_every_pair_is_read(
        self, market_open, monkeypatch
    ):
        """A run started mid-session (live, 2026-10-28): AAPL buys on its first
        bar, before INTC -- read after it -- has its levels. The cash left is
        open to INTC, and is said so once INTC has been read."""
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker, trade_cost=1.15)  # the dollar figures below assume a flat fee
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(racer("AAPL"), racer("INTC"))
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=102.9)
        assert race.run_cycle(state, tracker) == "bought"
        texts = [e.get("text", "") for e in state.agent_log]
        filled = texts.index("AAPL · HighLow filled: Orchestra holds it.")
        assert "The $522.85 cash left is open to INTC · HighLow, in that order." in texts[filled:]

        # A bar on which nothing is bought or sold says nothing of it again.
        tapes.bar(AAPL=103.5, INTC=102.9)
        race.run_cycle(state, tracker)
        assert sum(t.startswith("The $") for t in (e.get("text", "") for e in state.agent_log)) == 1

    def test_a_dearer_share_that_fits_joins_a_holding(self, market_open, monkeypatch):
        """Any share that fits in the cash left may join a holding, whatever
        it costs against the held ones (the user's choice, 2026-10-28, after
        trying "only a cheaper share" for a few hours)."""
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(racer("AAPL"), racer("INTC"))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=104.5)
        race.run_cycle(state, tracker)
        assert race.holders() == ["AAPL:highlow"]
        # INTC dips through its buy level and closes at $104.50, above AAPL's $103.50.
        tapes.bar(AAPL=103.5, INTC=(104.5, BUY_LEVEL - 0.1))
        assert race.run_cycle(state, tracker) == "bought"
        assert fills(tracker) == [("AAPL", "buy", 92), ("INTC", "buy", 4)]
        assert race.holders() == ["AAPL:highlow", "INTC:highlow"]

    def test_a_pair_the_cash_left_buys_no_share_of_waits_for_it(self, market_open, monkeypatch):
        """At 100% the first buy leaves less than a share: the other pair is
        refused once, and buys when the holder's sale brings the cash back."""
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker, trade_cost=1.15)  # the dollar figures below assume a flat fee
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(racer("AAPL", position_pct=100.0), racer("INTC", position_pct=100.0))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        for _ in range(2):
            tapes.bar(AAPL=104.0, INTC=(103.0, BUY_LEVEL - 0.01))
            race.run_cycle(state, tracker)
        assert fills(tracker) == [("AAPL", "buy", 97)]
        refusals = [e for e in state.agent_log if "cash left while" in e.get("text", "")]
        assert [e["text"] for e in refusals] == [
            "INTC reached its buy level at 10:35, but the $7.85 cash left while Orchestra "
            "holds AAPL · HighLow buys not one share."
        ]
        assert refusals[0]["racer"] == "INTC · HighLow"
        board = {row["key"]: row["status"] for row in state.orchestra["board"]}
        assert board["INTC:highlow"] == "waiting for cash"

        tapes.bar(AAPL=(109.5, 109.0, SELL_LEVEL + 0.5), INTC=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert [f[:2] for f in fills(tracker)][-2:] == [("AAPL", "sell"), ("INTC", "buy")]
        assert race.holders() == ["INTC:highlow"]


class TestOneHolder:
    """`one_holder`: what a SimLab record from before 2026-10-28 replays --
    the first racer to fill holds alone until its position is closed."""

    def test_the_first_racer_to_fill_holds_and_the_rest_wait(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(racer("AAPL"), racer("INTC"), one_holder=True)

        race.run_cycle(state, tracker)  # the forecasts
        # Both dip through their buy level on the same bar: the earlier racer
        # in the race's order is read first and takes it.
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"

        assert race.holder == "AAPL:highlow"
        assert [f[:2] for f in fills(tracker)] == [("AAPL", "buy")]
        assert tracker.position_for("INTC") == 0
        refusals = [e["text"] for e in state.agent_log if "Orchestra is following" in e.get("text", "")]
        assert len(refusals) == 1 and refusals[0].startswith("INTC reached its buy level")
        board = {row["key"]: row["status"] for row in state.orchestra["board"]}
        assert board == {"AAPL:highlow": "holding", "INTC:highlow": "waiting for the holder"}
        assert any(
            e.get("text", "").startswith("AAPL · HighLow filled first: Orchestra follows it alone")
            for e in state.agent_log
        )

    def test_a_gated_racer_is_reported_once_per_holding(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(racer("AAPL"), racer("INTC"), one_holder=True)
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        for _ in range(3):
            tapes.bar(AAPL=104.0, INTC=(103.0, BUY_LEVEL - 0.01))
            race.run_cycle(state, tracker)
        refusals = [e for e in state.agent_log if "Orchestra is following" in e.get("text", "")]
        assert len(refusals) == 1
        assert refusals[0]["racer"] == "INTC · HighLow"


class TestTheRaceReopens:
    def test_after_the_holder_sells_at_its_target_another_racer_can_buy(
        self, market_open, monkeypatch
    ):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(racer("AAPL"), racer("INTC"))
        race.run_cycle(state, tracker)

        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(109.5, 109.0, SELL_LEVEL + 0.5))
        assert race.run_cycle(state, tracker) == "sold"
        assert race.holder is None
        assert any("the race is open" in e.get("text", "") for e in state.agent_log)

        tapes.bar(INTC=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"
        assert race.holder == "INTC:highlow"
        assert [f[:2] for f in fills(tracker)] == [
            ("AAPL", "buy"), ("AAPL", "sell"), ("INTC", "buy"),
        ]

    def test_the_holder_is_read_first_so_the_race_reopens_on_its_exit_bar(
        self, market_open, monkeypatch
    ):
        """INTC is first in the order, but AAPL holds: AAPL's sale on this bar
        frees the cash before INTC's dip on the same bar is judged."""
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["INTC", "AAPL"], broker)
        state = make_state(["INTC", "AAPL"])
        race = make_race(racer("INTC"), racer("AAPL"))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert race.holder == "AAPL:highlow"

        tapes.bar(AAPL=(109.5, 109.0, SELL_LEVEL + 0.5), INTC=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert race.holder == "INTC:highlow"
        assert [f[:2] for f in fills(tracker)][-2:] == [("AAPL", "sell"), ("INTC", "buy")]

    def test_a_breaker_stand_down_keeps_the_others_racing(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        # A trade has to clear 1 ADR a share; the target pays 0.65, so any
        # closed AAPL trade stands AAPL down.
        race = make_race(racer("AAPL", min_win_k=1.0), racer("INTC", min_win_k=1.0))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(109.5, 109.0, SELL_LEVEL + 0.5))
        race.run_cycle(state, tracker)

        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"
        assert race.holder == "INTC:highlow"
        statuses = {row["key"]: row["status"] for row in state.orchestra["board"]}
        assert statuses["AAPL:highlow"].startswith("stood down")


class TestOneSymbolTwoModels:
    def test_a_racer_on_the_holders_symbol_does_not_take_its_position(
        self, market_open, monkeypatch
    ):
        """AAPL on two models: the second sees AAPL as flat while the first
        holds it, so it neither adopts the position nor manages it."""
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL"], broker)
        state = make_state(["AAPL"])
        first = racer("AAPL", "highlow")
        # A shallower buy and an earlier sell under the second model.
        second = racer("AAPL", "highlow2", buy_k=0.40, sell_k=0.30)
        race = make_race(first, second)
        race.run_cycle(state, tracker)

        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert race.holder == "AAPL:highlow"
        assert race.by_key["AAPL:highlow2"].trader.entry is None
        # Cash is left, but only one pair holds a symbol.
        assert any(
            e.get("text", "").endswith(", but AAPL · HighLow holds AAPL already.")
            for e in state.agent_log
        )
        board = {row["key"]: row["status"] for row in state.orchestra["board"]}
        assert board["AAPL:highlow2"] == "waiting for AAPL · HighLow to sell"

        # Through the second racer's sell level (107.00) but not the holder's:
        # nothing is sold, because the second racer holds nothing.
        tapes.bar(AAPL=(107.5, 107.0, 107.5))
        race.run_cycle(state, tracker)
        assert [f[:2] for f in fills(tracker)] == [("AAPL", "buy")]
        assert race.by_key["AAPL:highlow2"].trader.entry is None
        # Each racer keeps its own record, under its own key.
        assert set(state.orchestra_levels) == {"AAPL:highlow", "AAPL:highlow2"}
        assert state.apple_trader_levels is None


class TestTheOrderBuysGoIn:
    """The user's request of 2026-10-28: when several pairs buy, the one with
    the highest average profit a session in ML Lab's tuning goes first."""

    PROFITS = {"INTC:highlow": 566.99, "AAPL:highlow": 217.42, "BE:highlow": 9.0}

    def test_build_puts_a_race_in_order_of_tuning_profit(self):
        race = ar.build_orchestra_config(
            ["MU:highlow", "AAPL:highlow", "INTC:highlow"], at.AppleTraderConfig(),
            profits=self.PROFITS,
        )
        # Never tuned last; a pair not in the race is not kept.
        assert race.keys == ["INTC:highlow", "AAPL:highlow", "MU:highlow"]
        assert race.profit_per_session == {"INTC:highlow": 566.99, "AAPL:highlow": 217.42}

    def test_a_split_keeps_the_order_given_and_no_profits(self):
        split = ar.build_orchestra_config(
            ["AAPL:highlow", "INTC:highlow"], at.AppleTraderConfig(), mode=ar.MODE_SPLIT,
            budget_pct={"AAPL:highlow": 50.0, "INTC:highlow": 50.0}, profits=self.PROFITS,
        )
        assert split.keys == ["AAPL:highlow", "INTC:highlow"]
        assert split.profit_per_session == {}

    def test_the_most_profitable_pair_gets_the_cash_on_a_shared_bar(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        keys = ar.rank_pairs(["AAPL:highlow", "INTC:highlow"], self.PROFITS)
        config = ar.OrchestraConfig(
            [racer(key.partition(":")[0]) for key in keys], profit_per_session=self.PROFITS,
        )
        race = ar.build_orchestra(config, {k: BUNDLE for k in config.keys})
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert fills(tracker) == [("INTC", "buy", 92), ("AAPL", "buy", 4)]
        assert [(row["key"], row["profit_per_session"]) for row in state.orchestra["board"]] == [
            ("INTC:highlow", 566.99), ("AAPL:highlow", 217.42),
        ]

    def test_the_caption_lists_the_order(self):
        from agent_stonks.apple_trader_ui import profit_order_caption

        text = profit_order_caption(
            ["MU:highlow", "AAPL:highlow", "INTC:highlow"], self.PROFITS,
            ar.rank_pairs, ar.racer_label,
        )
        assert text == (
            "Buys on the same bar go to the most profitable pair first — its average profit "
            "a session in ML Lab's tuning: INTC · HighLow $566.99 · AAPL · HighLow $217.42. "
            "Then, never tuned: MU · HighLow."
        )
        assert "in the order the pairs were picked" in profit_order_caption(
            ["MU:highlow", "AAPL:highlow"], {}, ar.rank_pairs, ar.racer_label,
        )

    def test_tuning_profits_are_the_ml_summarys_per_session_over_all_tuning(
        self, monkeypatch, tmp_path
    ):
        from ml_lab import ml_summary
        from ml_lab import tuning as sim_tuning

        calls = []

        def series(jobs):
            calls.append(jobs)
            return [
                ml_summary.BaseSeries(
                    "highlow", "INTC", "sig", (), 100_000.0,
                    daily={"2026-10-01": 300.0, "2026-10-02": -100.0, "2026-10-20": 400.0},
                ),
                ml_summary.BaseSeries("goodmoments", "AMD", "sig", (), 100_000.0),
            ]

        monkeypatch.setattr(ml_summary, "base_series", series)
        monkeypatch.setattr(sim_tuning, "list_jobs", lambda: [])
        # Every session counted, the oldest too; a pair with none left out.
        assert ar.tuning_profits() == {"INTC:highlow": pytest.approx(200.0)}
        assert ar.tuning_profits() == {"INTC:highlow": pytest.approx(200.0)}
        assert len(calls) == 1
        # A job written, or a configuration set, reads them again.
        sim_tuning.TUNING_DIR.mkdir(parents=True)
        (sim_tuning.TUNING_DIR / "job.json").write_text("{}")
        ar.tuning_profits()
        assert len(calls) == 2

    def test_a_store_that_cannot_be_read_is_no_order(self, monkeypatch):
        from ml_lab import ml_summary

        def broken(jobs):
            raise ValueError("bad record")

        monkeypatch.setattr(ml_summary, "base_series", broken)
        assert ar.tuning_profits() == {}

    def test_several_holders_sign_so_and_a_record_from_before_holds_one(self):
        from simlab.rule_agents import rule_agent

        agent = rule_agent(ar.ORCHESTRA_KEY)
        race = ar.build_orchestra_config(
            ["AAPL:highlow", "INTC:highlow"], at.AppleTraderConfig(), profits=self.PROFITS,
        )
        sig = ar.orchestra_signature(race)
        assert sig.startswith("orchestra[highlow_INTC@") and sig.endswith(",hold=several)")
        assert agent.from_record(agent.to_record(race)) == race
        legacy = agent.to_record(race)
        del legacy["one_holder"], legacy["profit_per_session"]
        old = agent.from_record(legacy)
        assert old.one_holder is True and old.profit_per_session == {}
        assert ar.orchestra_signature(old) == sig.replace(",hold=several", "")
        # Nothing to tell apart: one symbol, one pair, a split.
        for other in (
            ar.build_orchestra_config(["AAPL:highlow", "AAPL:highlow2"], at.AppleTraderConfig()),
            ar.build_orchestra_config(["AAPL:highlow"], at.AppleTraderConfig()),
            ar.build_orchestra_config(
                ["AAPL:highlow", "INTC:highlow"], at.AppleTraderConfig(), mode=ar.MODE_SPLIT,
                budget_pct={"AAPL:highlow": 50.0, "INTC:highlow": 50.0},
            ),
        ):
            assert "hold=" not in ar.orchestra_signature(other)


class TestStopOut:
    def test_a_stop_out_stands_only_that_pair_down(self, market_open, monkeypatch):
        """The user's request of 2026-10-27: the pair that stopped out sits the
        day out, and the race goes on to the others."""
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(racer("AAPL", stop_gain_fraction=0.5), racer("INTC", stop_gain_fraction=0.5))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(99.0, 98.0, 99.5))
        assert race.run_cycle(state, tracker) == "sold"
        # Nothing stops the agent, and the race is open again -- without AAPL.
        assert race.halt is None and race.holder is None
        texts = [e.get("text", "") for e in state.agent_log]
        sat_out = next(
            i for i, t in enumerate(texts)
            if t.startswith("AAPL · HighLow stopped out: it sits out the rest of today.")
        )
        assert texts[sat_out + 1] == (
            "AAPL · HighLow is flat again, so the race is open: INTC · HighLow can buy."
        )
        statuses = {row["key"]: row["status"] for row in state.orchestra["board"]}
        assert statuses == {"AAPL:highlow": "stood down (stopped out)", "INTC:highlow": "racing"}

        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"
        assert [f[:2] for f in fills(tracker)] == [("AAPL", "buy"), ("AAPL", "sell"), ("INTC", "buy")]
        assert race.holder == "INTC:highlow"

        # Started again the same day (a crash, a refresh, ▶ Stop and ▶ Start):
        # the stopped pair stays out -- the run never stopped, so this is no
        # say-so to re-arm it.
        race.publish_memory(state)
        again = make_race(racer("AAPL", stop_gain_fraction=0.5), racer("INTC", stop_gain_fraction=0.5))
        again.run_cycle(state, tracker)
        assert again.holder == "INTC:highlow"
        assert again.by_key["AAPL:highlow"].trader.plan["stand_down"] == "stopped out"

    def _stopped_out(self, monkeypatch):
        """AAPL stopped out of a race with INTC, which races on."""
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(racer("AAPL", stop_gain_fraction=0.5), racer("INTC", stop_gain_fraction=0.5))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(99.0, 98.0, 99.5))
        assert race.run_cycle(state, tracker) == "sold"
        race.publish_memory(state)
        return state, tracker, tapes, race

    def test_a_lift_from_the_portfolio_tab_arms_the_pair_again(self, market_open, monkeypatch):
        """The user's request of 2026-11-02: a button per instrument lifts the
        circuit breaker, and the pair trades again from its next bar."""
        state, tracker, tapes, race = self._stopped_out(monkeypatch)
        assert at.breaker_hold(state.orchestra_levels["AAPL:highlow"]) == (
            "stood down for the day (stopped out)"
        )
        at.ask_breaker_lift(state, "AAPL:highlow")
        assert at.breaker_lift_asked(state, "AAPL:highlow") is not None

        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"
        assert race.holder == "AAPL:highlow"
        assert at.breaker_lift_asked(state, "AAPL:highlow") is None
        assert at.breaker_hold(state.orchestra_levels["AAPL:highlow"]) is None
        assert any(
            (e.get("text") or "").startswith(
                "AAPL: circuit breaker lifted by hand from the Portfolio tab (stopped out)"
            )
            for e in state.agent_log
        )
        assert {row["key"]: row["status"] for row in state.orchestra["board"]}["INTC:highlow"] == "racing"

    def test_a_lift_asked_while_stopped_holds_through_the_next_start(self, market_open, monkeypatch):
        """Asked between ▶ Stop and ▶ Start: the restart takes the stand-down
        back from the record first, and the ask lifts it on the first bar."""
        state, tracker, tapes, race = self._stopped_out(monkeypatch)
        at.ask_breaker_lift(state, "AAPL:highlow")
        again = make_race(racer("AAPL", stop_gain_fraction=0.5), racer("INTC", stop_gain_fraction=0.5))
        again.run_cycle(state, tracker)
        assert "stand_down" not in again.by_key["AAPL:highlow"].trader.plan
        texts = [e.get("text") or "" for e in state.agent_log]
        resumed = next(i for i, t in enumerate(texts) if "which had stood down (stopped out)" in t)
        lifted = next(i for i, t in enumerate(texts) if "circuit breaker lifted by hand" in t)
        assert lifted > resumed

    def test_an_ask_from_another_day_lifts_nothing(self, market_open, monkeypatch):
        state, tracker, tapes, race = self._stopped_out(monkeypatch)
        at.ask_breaker_lift(state, "AAPL:highlow")
        state.breaker_lifts["AAPL:highlow"]["day"] = "2026-07-20"
        assert at.breaker_lift_asked(state, "AAPL:highlow") is None
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert race.by_key["AAPL:highlow"].trader.plan["stand_down"] == "stopped out"
        assert state.breaker_lifts == {}

    def test_a_race_of_one_still_stops(self, market_open, monkeypatch):
        """Nobody is left to race on, and an Apple Trader run stops there too."""
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL"], broker)
        state = make_state(["AAPL"])
        race = make_race(racer("AAPL", stop_gain_fraction=0.5))
        assert race.by_key["AAPL:highlow"].trader.rearm_after_stop is True
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(99.0, 98.0, 99.5))
        assert race.run_cycle(state, tracker) == "sold"
        assert race.halt == "AAPL · HighLow stopped out"

    def test_a_record_from_before_halts_the_race_for_the_day(self, market_open, monkeypatch):
        """`halt_on_stop`, what SimLab replays a record made before 2026-10-27
        with: any pair's stop-out closes every pair's entries."""
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(
            racer("AAPL", stop_gain_fraction=0.5), racer("INTC", stop_gain_fraction=0.5),
            halt_on_stop=True,
        )
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(99.0, 98.0, 99.5))
        assert race.run_cycle(state, tracker) == "sold"
        assert race.halt and race.halt.startswith("AAPL · HighLow")

        # A replay keeps going bar by bar: the race stays down all session.
        tapes.bar(INTC=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "hold"
        assert tracker.position_for("INTC") == 0

        # The next session is a new race.
        clock.set_simulated(datetime(2026, 7, 22, 14, 30, tzinfo=timezone.utc))
        tapes = Tapes(
            monkeypatch, ["AAPL", "INTC"], broker,
            open_=pd.Timestamp("2026-07-22 09:30", tz="America/New_York"),
        )
        race.run_cycle(state, tracker)
        tapes.bar(INTC=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"
        assert race.halt is None and race.holder == "INTC:highlow"


class TestByHand:
    """The Portfolio tab's "Sell" and "Stop trading" per pair (2026-11-09, the
    user's request), in a race."""

    def _race(self, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(racer("AAPL"), racer("INTC"))
        race.run_cycle(state, tracker)
        return state, tracker, tapes, race

    def test_a_stopped_pair_sits_out_and_the_others_race_on(self, market_open, monkeypatch):
        state, tracker, tapes, race = self._race(monkeypatch)
        at.stop_by_hand(state, "AAPL:highlow")
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "hold"
        statuses = {row["key"]: row["status"] for row in state.orchestra["board"]}
        assert statuses == {"AAPL:highlow": "stopped by hand", "INTC:highlow": "racing"}
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"
        assert [f[:2] for f in fills(tracker)] == [("INTC", "buy")]
        at.end_hand_stop(state, "AAPL:highlow")
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert race.holders() == ["AAPL:highlow", "INTC:highlow"]

    def test_sell_frees_the_symbol_for_the_race(self, market_open, monkeypatch):
        state, tracker, tapes, race = self._race(monkeypatch)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"
        assert race.holder == "AAPL:highlow"
        at.ask_hand_sell(state, "AAPL:highlow")
        # The cycle the wake runs, on the same bar.
        assert race.run_cycle(state, tracker) == "sold"
        assert tracker.position_for("AAPL") == 0
        assert race.holder is None and state.orchestra["holders"] == []
        assert [f[:2] for f in fills(tracker)] == [("AAPL", "buy"), ("AAPL", "sell")]

    def test_a_pair_on_a_symbol_another_holds_sells_nothing(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL"], broker)
        state = make_state(["AAPL"])
        race = make_race(racer("AAPL"), racer("AAPL", model_key="highlow2"))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"
        assert race.holder == "AAPL:highlow"
        at.ask_hand_sell(state, "AAPL:highlow2")
        race.run_cycle(state, tracker)
        assert tracker.position_for("AAPL") > 0
        assert at.hand_sell_asked(state, "AAPL:highlow2") is None

    def test_every_pair_stopped(self, market_open, monkeypatch):
        state, tracker, tapes, race = self._race(monkeypatch)
        at.stop_by_hand(state, "AAPL:highlow")
        at.stop_by_hand(state, "INTC:highlow")
        tapes.bar()
        outcome = race.run_cycle(state, tracker)
        assert race.activity(outcome, tracker) == ("🟠", "Agent stopped trading by hand")


class TestARaceOfOneIsASingleRun:
    """The race adds nothing to one racer: same decisions, same log."""

    PATH = [
        dict(AAPL=104.0),
        dict(AAPL=(103.0, BUY_LEVEL - 0.01)),
        dict(AAPL=104.0),
        dict(AAPL=(109.5, 109.0, SELL_LEVEL + 0.5)),
        dict(AAPL=(103.0, BUY_LEVEL - 0.01)),
        dict(AAPL=(101.0, 99.0, 103.0)),
        dict(AAPL=(97.0, 96.0, 99.0)),
        dict(AAPL=(104.0, 103.0, 104.0)),
    ]

    @pytest.mark.parametrize("kwargs", [
        {},
        {"stop_gain_fraction": 0.5, "min_win_k": 0.3},
        {"scale_in": True, "position_pct": 50.0, "buy_step_k": 0.1},
    ])
    def test_same_decisions_and_log(self, market_open, monkeypatch, kwargs):
        def run(as_race: bool):
            broker = Broker2()
            tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
            tapes = Tapes(monkeypatch, ["AAPL"], broker)
            state = make_state(["AAPL"])
            config = racer("AAPL", **kwargs)
            if as_race:
                race = make_race(config)
                cycle = lambda: race.run_cycle(state, tracker)  # noqa: E731
            else:
                trader = at.DayRangeTrader(config)
                cycle = lambda: trader.run_cycle(BUNDLE, state, tracker)  # noqa: E731
            outcomes = [cycle()]
            for bar in self.PATH:
                tapes.bar(**bar)
                outcomes.append(cycle())
            decisions = [
                (d.symbol, d.action, d.status, d.filled_quantity, d.price, d.reasoning)
                for d in tracker.decisions
            ]
            log = [(e["type"], e.get("text")) for e in state.agent_log]
            return outcomes, decisions, log

        assert run(as_race=True) == run(as_race=False)


class TestOrchestraConfig:
    def test_refuses_a_pair_twice(self):
        with pytest.raises(ValueError, match="more than once"):
            ar.OrchestraConfig([racer("AAPL"), racer("AAPL")])

    def test_refuses_racers_whose_shared_rules_differ(self):
        with pytest.raises(ValueError, match="position_pct"):
            ar.OrchestraConfig([racer("AAPL"), racer("INTC", position_pct=50.0)])

    def test_takes_racers_of_the_class_before_a_module_reload(self):
        # Saving a file makes Streamlit unload the app's modules, so a race
        # started before the save keeps publishing configs of the old class --
        # here one that has not gained `take_trigger` yet and still has a field since
        # removed. Rebuilding the running race from them raised TypeError.
        aapl, intc = racer("AAPL"), racer("INTC")
        old_class = make_dataclass(
            "AppleTraderConfig",
            [(f.name, object, field(default=None))
             for f in fields(at.AppleTraderConfig) if f.name != "take_trigger"]
            + [("removed_since", object, field(default=None))],
        )
        stale = [
            old_class(**{f.name: getattr(c, f.name) for f in fields(old_class) if hasattr(c, f.name)})
            for c in (aapl, intc)
        ]
        assert not isinstance(stale[0], at.AppleTraderConfig)
        race = ar.OrchestraConfig(stale)
        assert race.racers == [aapl, intc]
        assert ar.racer_label(stale[1]) == ar.racer_label("INTC:highlow")

    def test_build_takes_each_pairs_own_tuned_numbers(self):
        race = ar.build_orchestra_config(["INTC:highlow", "AAPL:highlow2"], at.AppleTraderConfig())
        intc, aapl = race.racers
        assert (intc.buy_k, intc.sell_k) == at.dayrange_levels("INTC", "highlow")
        assert (aapl.buy_k, aapl.sell_k) == at.dayrange_levels("AAPL", "highlow2")
        assert race.tickers == ["INTC", "AAPL"]

    def test_build_takes_edited_numbers_where_given(self):
        race = ar.build_orchestra_config(
            ["MU:highlow", "INTC:highlow"], at.AppleTraderConfig(min_win_k=0.05),
            {"MU:highlow": {"buy_k": 0.9, "sell_k": 0.2, "momentum_confirmation_bars": 1.0},
             "INTC:highlow": {"momentum_confirmation_bars": 0, "min_win_k": 0.3}},
        )
        mu, intc = race.racers
        assert (mu.buy_k, mu.sell_k, mu.momentum_confirmation_bars) == (0.9, 0.2, 1)
        assert isinstance(mu.momentum_confirmation_bars, int)
        # What is not given is the pair's own; the breaker is not a pair's.
        assert (intc.buy_k, intc.sell_k) == at.dayrange_levels("INTC", "highlow")
        assert intc.momentum_confirmation_bars == 0
        assert mu.min_win_k == intc.min_win_k == 0.05

    def test_pairs_may_differ_in_their_stop_confirmation_and_breaker(self):
        """The stop and the confirmation are each pair's own; the breaker is
        one setting since 2026-10-26, but a record from before it has one per
        pair."""
        ar.OrchestraConfig([
            racer("AAPL", momentum_confirmation_bars=3, negative_momentum_bars=0, min_win_k=0.1,
                  stop_gain_fraction=0.3),
            racer("INTC", momentum_confirmation_bars=0, negative_momentum_bars=0, min_win_k=0.0,
                  stop_gain_fraction=0.9),
        ])
        with pytest.raises(ValueError, match="hold_min_gain_k"):
            ar.OrchestraConfig([racer("AAPL"), racer("INTC", hold_min_gain_k=0.9)])

    def test_build_takes_each_pairs_tuned_stop(self):
        race = ar.build_orchestra_config(
            ["INTC:highlow", "AAPL:highlow2"], at.AppleTraderConfig(stop_gain_fraction=0.1),
        )
        intc, aapl = race.racers
        assert intc.stop_gain_fraction == at.stop_for("INTC", "highlow")
        assert aapl.stop_gain_fraction == at.stop_for("AAPL", "highlow2")
        given = ar.build_orchestra_config(
            ["INTC:highlow"], at.AppleTraderConfig(), {"INTC:highlow": {"stop_gain_fraction": 0}},
        )
        assert given.racers[0].stop_gain_fraction == 0.0 and not given.racers[0].has_stop

    def test_signature_names_every_pair_and_the_shared_rules_once(self):
        race = ar.build_orchestra_config(["AAPL:highlow", "MU:highlow"], at.AppleTraderConfig())
        sig = ar.orchestra_signature(race)
        assert sig.startswith("orchestra[highlow_AAPL@")
        assert ",highlow_MU@" in sig
        assert sig.count("size=") == 1
        assert "min_win=" not in sig

    def test_one_confirmation_signs_with_the_rules_as_before(self):
        """Every record from before the confirmation was set per pair keeps
        the signature it was filed under."""
        race = ar.OrchestraConfig([
            racer("AAPL", momentum_confirmation_bars=3, negative_momentum_bars=0),
            racer("INTC", momentum_confirmation_bars=3, negative_momentum_bars=0),
        ])
        sig = ar.orchestra_signature(race)
        assert "/conf" not in sig
        assert ",confirm=3b" in sig and "take=70%@conf" in sig

    def test_confirmations_that_differ_sign_on_each_pair(self):
        race = ar.OrchestraConfig([
            racer("AAPL", momentum_confirmation_bars=0, negative_momentum_bars=0),
            racer("INTC", momentum_confirmation_bars=2, negative_momentum_bars=0),
            racer("MU", momentum_confirmation_bars=5, negative_momentum_bars=0),
        ])
        sig = ar.orchestra_signature(race)
        pairs, rules = sig.split("](")
        assert "highlow_AAPL@0.75/0.1A," in pairs
        assert "highlow_INTC@0.75/0.1A/conf2b," in pairs and pairs.endswith("highlow_MU@0.75/0.1A/conf5b")
        # The rules once, without the look-back -- and with the take it drives,
        # though the first pair has none.
        assert "confirm=" not in rules and "take=70%@conf" in rules

    def test_one_stop_signs_with_the_rules_as_before(self):
        race = ar.OrchestraConfig([
            racer("AAPL", stop_gain_fraction=0.5), racer("INTC", stop_gain_fraction=0.5),
        ])
        sig = ar.orchestra_signature(race)
        assert "/stop" not in sig and ",stop=E-0.5G" in sig

    def test_stops_that_differ_sign_on_each_pair(self):
        ladder = dict(scale_in=True, position_pct=50.0, buy_step_k=0.1)
        race = ar.OrchestraConfig([
            racer("AAPL", stop_gain_fraction=0.0, **ladder),
            racer("INTC", stop_gain_fraction=0.4, **ladder),
        ])
        pairs, rules = ar.orchestra_signature(race).split("](")
        assert "highlow_AAPL@0.75/0.1A," in pairs and pairs.endswith("highlow_INTC@0.75/0.1A/stop0.4G")
        # The rules once, without the stop -- and with what it drives on a
        # ladder, though the first pair has none.
        assert "stop=E-" not in rules and ",stop@fill" in rules

    def test_a_stop_out_that_stands_one_pair_down_signs_so(self):
        from simlab.rule_agents import rule_agent

        agent = rule_agent(ar.ORCHESTRA_KEY)
        pairs = [racer("AAPL", stop_gain_fraction=0.5), racer("INTC", stop_gain_fraction=0.5)]
        race = ar.OrchestraConfig(pairs)
        assert ar.orchestra_signature(race).endswith(",stop_out=pair,hold=several)")
        assert agent.from_record(agent.to_record(race)) == race
        # A record from before 2026-10-27: every pair's day ended on a stop-out,
        # and it signs as it always did.
        legacy = agent.to_record(race)
        del legacy["halt_on_stop"]
        old = agent.from_record(legacy)
        assert old.halt_on_stop is True
        assert ar.orchestra_signature(old) == ar.orchestra_signature(race).replace(",stop_out=pair", "")
        # Nothing to tell apart: no stop, a race of one, a split.
        no_stop = [replace(c, stop_gain_fraction=0.0) for c in pairs]
        assert "stop_out" not in ar.orchestra_signature(ar.OrchestraConfig(no_stop))
        assert "stop_out" not in ar.orchestra_signature(ar.OrchestraConfig(pairs[:1]))
        split = ar.OrchestraConfig(
            pairs, mode=ar.MODE_SPLIT, budget_pct={"AAPL:highlow": 50.0, "INTC:highlow": 50.0},
        )
        assert "stop_out" not in ar.orchestra_signature(split)

    def test_the_log_lists_each_pairs_stop_and_confirmation(self):
        assert ar.racer_terms(racer("INTC", momentum_confirmation_bars=1, stop_gain_fraction=0.4)) == (
            "buy 0.75 / sell 0.1 × ADR, stop 0.4 × the predicted gain, momentum confirmed over 1 bar"
        )
        assert ar.racer_terms(racer("MU", stop_gain_fraction=0.0)).endswith(
            ", no stop, no momentum confirmation"
        )
        assert ar.racer_terms(gm_racer("AMD", gm_confirm_bars=3)).endswith(
            " ADR, momentum confirmed over 3 bars"
        )

    def test_default_pairs_are_the_tuned_ones(self):
        assert set(ar.default_pairs()) == {
            f"{ticker}:{model}" for model, ticker in at.APPLE_TRADER_TUNED_LEVELS
        }


class TestTheChartAndTheSessionFile:
    def _raced(self, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_race(racer("AAPL", "highlow"), racer("AAPL", "highlow2"), racer("INTC"))
        race.run_cycle(state, tracker)
        tapes.bar(INTC=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        race.publish_memory(state)
        return state, tracker

    def test_a_symbols_chart_draws_its_first_racer_or_the_holder(self, market_open, monkeypatch):
        state, _ = self._raced(monkeypatch)
        config, record = model_overlays.live_trader_view(state, "AAPL")
        assert config.model_key == "highlow" and record["ticker"] == "AAPL"
        config, record = model_overlays.live_trader_view(state, "INTC")
        assert config.ticker == "INTC" and record["memory"]["entry"] is not None
        assert model_overlays.live_trader_view(state, "MU") == (None, None)

    def test_a_racers_chart_reads_the_form_before_its_record(self, market_open, monkeypatch):
        """The racer takes the form's distances at its next bar, and the chart
        draws them from the forming one -- so the form is what it hands over."""
        from dataclasses import replace

        state, _ = self._raced(monkeypatch)
        record = state.orchestra_levels["INTC:highlow"]
        edited = replace(record["config"], buy_k=record["config"].buy_k + 0.1)
        state.orchestra_configs = {"INTC:highlow": edited}
        assert model_overlays.live_trader_view(state, "INTC") == (edited, record)
        state.orchestra_configs = {}
        assert model_overlays.live_trader_view(state, "INTC") == (record["config"], record)

    def test_the_session_file_keeps_every_racer_and_the_holder(
        self, market_open, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(session_store, "SESSION_DIR", tmp_path)
        state, _ = self._raced(monkeypatch)
        record = session_store.loads(session_store.dumps(session_store.capture(state)))
        fresh = AppState()
        session_store.restore(fresh, record)
        assert set(fresh.orchestra_levels) == {"AAPL:highlow", "AAPL:highlow2", "INTC:highlow"}
        assert fresh.orchestra["holder"] == "INTC:highlow"
        assert fresh.orchestra["running"] is False
        assert fresh.orchestra_levels["INTC:highlow"]["memory"]["entry"] is not None

    def test_a_restarted_race_follows_every_racer_the_ledger_still_holds(
        self, market_open, monkeypatch
    ):
        """Two holders on two symbols: both are followed again, each with its
        own memory -- not the first racer on AAPL, which never bought."""
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        pairs = (racer("AAPL", "highlow"), racer("AAPL", "highlow2", buy_k=0.40), racer("INTC"))
        race = make_race(*pairs)
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(106.0, 105.9), INTC=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert race.holders() == ["AAPL:highlow2", "INTC:highlow"]
        race.publish_memory(state)

        again = make_race(*pairs)
        again.run_cycle(state, tracker)
        assert again.holders() == ["AAPL:highlow2", "INTC:highlow"]
        assert again.by_key["AAPL:highlow"].trader.entry is None
        assert again.by_key["AAPL:highlow2"].trader.entry["price"] == pytest.approx(106.0)

    def test_a_restarted_race_follows_the_racer_the_ledger_still_holds(
        self, market_open, monkeypatch
    ):
        state, tracker = self._raced(monkeypatch)
        race = make_race(racer("AAPL", "highlow"), racer("AAPL", "highlow2"), racer("INTC"))
        race.run_cycle(state, tracker)
        assert race.holder == "INTC:highlow"
        # Its own memory came back with it: the fill, not a re-adoption.
        assert race.by_key["INTC:highlow"].trader.entry["price"] == pytest.approx(103.0)


class TestTheLiveLoop:
    def _stub(self):
        class StoppedOut:
            blocked = None
            plan = None
            last_close = None
            last_bar_ts = None
            halt = None

            def __init__(self, config, bundle=None):
                self.ticker = config.ticker

            def run_cycle(self, bundle, state, tracker):
                self.halt = "stopped out"
                return "sold"

            def activity(self, outcome, tracker):
                return "🟢", "Agent holding"

            def publish_memory(self, state):
                pass

        return StoppedOut

    def test_a_stop_out_stands_the_pair_down_and_the_agent_runs_on(self, market_open, monkeypatch):
        import threading
        import time

        monkeypatch.setattr(ar.apple_models, "load", lambda key, ticker=None: BUNDLE)
        monkeypatch.setattr(at, "config_error", lambda config, bundle=None: None)
        monkeypatch.setattr(at, "build_trader", self._stub())
        state = make_state(["AAPL", "INTC"])
        state.agent_running = True
        stop_event = threading.Event()
        state.agent_stop_event = stop_event
        race = ar.OrchestraConfig([racer("AAPL", stop_gain_fraction=0.5), racer("INTC")])
        tracker = DecisionTracker(starting_cash=10_000.0, broker=Broker2())
        loop = threading.Thread(
            target=ar._orchestra_loop, args=(state, tracker, race, 60, stop_event), daemon=True,
        )
        loop.start()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not any(
            "sits out the rest of today" in e.get("text", "") for e in state.agent_log
        ):
            time.sleep(0.01)
        try:
            assert loop.is_alive() and not stop_event.is_set()
            texts = [e.get("text", "") for e in state.agent_log]
            assert any(
                t.startswith("AAPL · HighLow stopped out: it sits out the rest of today.")
                for t in texts
            )
            assert not any("Press ▶ Start Agent" in t for t in texts)
            # The opening lines say what a stop-out does now.
            assert any("stands that pair down for the day, and the others race on" in t for t in texts)
            assert any("after which this pair sits out the rest of the day" in t for t in texts)
        finally:
            stop_event.set()
            loop.join(timeout=10)

    @pytest.mark.parametrize("pairs, halt_on_stop", [(["AAPL"], False), (["AAPL", "INTC"], True)])
    def test_a_stop_out_stops_the_agent(self, market_open, monkeypatch, pairs, halt_on_stop):
        """A race of one, as an Apple Trader run -- and a race made with the
        rule from before 2026-10-27."""
        import threading

        monkeypatch.setattr(ar.apple_models, "load", lambda key, ticker=None: BUNDLE)
        monkeypatch.setattr(at, "config_error", lambda config, bundle=None: None)
        monkeypatch.setattr(at, "build_trader", self._stub())
        state = make_state(pairs)
        state.agent_running = True
        stop_event = threading.Event()
        state.agent_stop_event = stop_event
        race = ar.OrchestraConfig([racer(t) for t in pairs], halt_on_stop=halt_on_stop)
        tracker = DecisionTracker(starting_cash=10_000.0, broker=Broker2())
        loop = threading.Thread(
            target=ar._orchestra_loop, args=(state, tracker, race, 60, stop_event), daemon=True,
        )
        loop.start()
        loop.join(timeout=10)

        assert not loop.is_alive() and stop_event.is_set()
        assert state.agent_running is False
        assert state.orchestra["running"] is False
        assert any("Press ▶ Start Agent" in e.get("text", "") for e in state.agent_log)

    def test_a_racer_whose_model_cannot_load_is_left_out(self, market_open, monkeypatch):
        import threading

        monkeypatch.setattr(
            ar.apple_models, "load",
            lambda key, ticker=None: None if ticker == "INTC" else BUNDLE,
        )
        monkeypatch.setattr(at, "config_error", lambda config, bundle=None: None)
        monkeypatch.setattr(at, "build_trader", self._stub())
        state = make_state(["AAPL", "INTC"])
        stop_event = threading.Event()
        state.agent_stop_event = stop_event
        race = ar.OrchestraConfig([racer("AAPL"), racer("INTC")])
        tracker = DecisionTracker(starting_cash=10_000.0, broker=Broker2())
        loop = threading.Thread(
            target=ar._orchestra_loop, args=(state, tracker, race, 60, stop_event), daemon=True,
        )
        loop.start()
        loop.join(timeout=10)

        errors = [e["text"] for e in state.agent_log if e["type"] == "error"]
        assert any(t.startswith("INTC · HighLow is left out of Orchestra") for t in errors)
        assert state.orchestra["order"] == ["AAPL:highlow"]



class _Sources:
    """Briefings and earnings for the 09:34 selection, per ticker."""

    def __init__(self, briefings=None, earnings=None):
        self.briefings = briefings or {}
        self.earnings_by = earnings or {}

    def briefing(self, ticker, day, state):
        b = self.briefings.get(ticker)
        return (b, "") if b else (None, "no briefing")

    def earnings(self, ticker, day):
        return self.earnings_by.get(ticker, [])


def _daily(monkeypatch, adr_by_ticker):
    """Fourteen completed sessions per symbol at a $100 close and the given
    daily range -- what the selection's ADR and gap are read from."""
    from agent_stonks import candidates as cd

    def bars(ticker, *a, **k):
        adr = adr_by_ticker.get(ticker, 1.0)
        return [
            {"t": f"2026-07-{d:02d}", "o": 100.0, "h": 100.0 + adr / 2, "l": 100.0 - adr / 2, "c": 100.0}
            for d in range(1, 15)
        ]

    monkeypatch.setattr(cd.historical, "fetch_daily_ohlc_bars", bars)
    monkeypatch.setattr(cd.historical, "fetch_session_open", lambda *a, **k: None)


class TestTheMorningPick:
    """Orchestra's 09:34 candidate selection (`agent_stonks.candidates`)."""

    def test_picks_once_at_0934_and_the_rest_never_forecast(self, market_open, monkeypatch):
        from agent_stonks.candidates import SelectionRules

        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC", "MU"], broker, opening=3)
        # The same levels on all three; INTC's wider day makes its target worth
        # the most of its price.
        _daily(monkeypatch, {"AAPL": 2.0, "INTC": 6.0, "MU": 4.0})
        state = make_state(["AAPL", "INTC", "MU"])
        race = make_race(
            racer("AAPL"), racer("INTC"), racer("MU"),
            selection=SelectionRules(max_pairs=1), sources=_Sources(),
        )

        # 09:33: three opening minutes in -- nothing is decided, nothing read.
        assert race.run_cycle(state, tracker) == "warming_up"
        assert state.orchestra["selection"] is None
        assert tapes.forecasts == []
        assert race.activity("warming_up", tracker)[1] == "Agent waiting to pick its candidates at 09:34"

        # 09:34: the fourth is in, and the pick is made.
        tapes.opening_bar()
        race.run_cycle(state, tracker)
        picked = state.orchestra["selection"]
        assert [r["key"] for r in picked["rows"] if r["selected"]] == ["INTC:highlow"]
        assert set(race.benched) == {"AAPL:highlow", "MU:highlow"}
        line = next(e["text"] for e in state.agent_log if e["text"].startswith("Candidates at 09:34"))
        assert "INTC · HighLow" in line and "Left out: AAPL · HighLow" in line

        # 09:35: only the candidate forecasts, and only it may buy.
        tapes.opening_bar()
        race.run_cycle(state, tracker)
        assert tapes.forecasts == ["INTC"]
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=104.0)
        assert race.run_cycle(state, tracker) == "hold"
        tapes.bar(INTC=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"
        assert [f[:2] for f in fills(tracker)] == [("INTC", "buy")]
        statuses = {row["key"]: row["status"] for row in state.orchestra["board"]}
        assert statuses["AAPL:highlow"].startswith("sits out today (ranked #")

    def test_a_confidently_bearish_morning_keeps_a_pair_out(self, market_open, monkeypatch):
        from agent_stonks.candidates import SelectionRules

        tracker = DecisionTracker(starting_cash=10_000.0, broker=Broker2())
        Tapes(monkeypatch, ["AAPL", "INTC"], Broker2(), opening=4)
        _daily(monkeypatch, {"AAPL": 6.0, "INTC": 2.0})
        state = make_state(["AAPL", "INTC"])
        race = make_race(
            racer("AAPL"), racer("INTC"),
            selection=SelectionRules(max_pairs=0),
            sources=_Sources(briefings={"AAPL": {"bias": "bearish", "confidence": "high"}}),
        )
        race.run_cycle(state, tracker)
        assert race.benched == {"AAPL:highlow": "bearish briefing, high confidence"}

    def test_earnings_since_the_last_close_keep_a_pair_out(self, market_open, monkeypatch):
        from agent_stonks.candidates import SelectionRules

        tracker = DecisionTracker(starting_cash=10_000.0, broker=Broker2())
        Tapes(monkeypatch, ["AAPL", "INTC"], Broker2(), opening=4)
        _daily(monkeypatch, {})
        state = make_state(["AAPL", "INTC"])
        race = make_race(
            racer("AAPL"), racer("INTC"),
            selection=SelectionRules(max_pairs=0),
            sources=_Sources(earnings={"INTC": [pd.Timestamp("2026-07-20 16:05-04:00")]}),
        )
        race.run_cycle(state, tracker)
        assert list(race.benched) == ["INTC:highlow"]
        assert race.benched["INTC:highlow"].startswith("earnings 2026-07-20 16:05")

    def test_a_restart_keeps_the_mornings_pick(self, market_open, monkeypatch):
        from agent_stonks.candidates import SelectionRules

        tracker = DecisionTracker(starting_cash=10_000.0, broker=Broker2())
        Tapes(monkeypatch, ["AAPL", "INTC"], Broker2(), opening=4)
        _daily(monkeypatch, {"AAPL": 2.0, "INTC": 6.0})
        state = make_state(["AAPL", "INTC"])
        rules = SelectionRules(max_pairs=1)
        make_race(racer("AAPL"), racer("INTC"), selection=rules, sources=_Sources()).run_cycle(state, tracker)
        assert [r["key"] for r in state.orchestra["selection"]["rows"] if r["selected"]] == ["INTC:highlow"]

        # Later the same morning the facts would say otherwise; the pick stands.
        _daily(monkeypatch, {"AAPL": 9.0, "INTC": 1.0})
        again = make_race(racer("AAPL"), racer("INTC"), selection=rules, sources=_Sources())
        again.run_cycle(state, tracker)
        assert list(again.benched) == ["AAPL:highlow"]
        assert any(e["text"].startswith("Keeping today's candidates") for e in state.agent_log)

    def test_the_selection_is_in_the_signature_and_the_record(self):
        from agent_stonks.candidates import SelectionRules
        from simlab.rule_agents import rule_agent

        agent = rule_agent(ar.ORCHESTRA_KEY)
        race = ar.build_orchestra_config(
            ["AAPL:highlow", "INTC:highlow"], at.AppleTraderConfig(),
            selection=SelectionRules(max_pairs=1, briefing_provider="gemini", briefing_model="g"),
        )
        assert ",select=1,earn,bear=high,brief=gemini/g)" in ar.orchestra_signature(race)
        assert agent.from_record(agent.to_record(race)) == race
        # A record from before the selection existed raced every pair all day.
        legacy = agent.to_record(race)
        del legacy["selection"]
        assert agent.from_record(legacy).selection is None


# --- the split: every pair at once, each on its own share of the budget --------


def make_split(shares: dict, *configs) -> ar.Orchestra:
    race = ar.OrchestraConfig(list(configs), mode=ar.MODE_SPLIT, budget_pct=shares)
    return ar.build_orchestra(race, {k: BUNDLE for k in race.keys})


def flat_racer(ticker, model_key="highlow", **kwargs):
    """A racer with no stop unless a test gives it one: a bar that dips to one
    pair's buy level must not stop out another pair already holding."""
    kwargs.setdefault("stop_gain_fraction", 0.0)
    return racer(ticker, model_key, **kwargs)


class TestSplit:
    def test_every_pair_buys_at_once_on_its_own_share(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker, trade_cost=1.15)  # the dollar figures below assume a flat fee
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_split(
            {"AAPL:highlow": 60.0, "INTC:highlow": 40.0}, flat_racer("AAPL"), flat_racer("INTC"),
        )
        race.run_cycle(state, tracker)
        assert race.budget_base == 10_000.0

        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"

        # 95% of each pair's own share, at the $103 close: 5,700 / 103 and 3,800 / 103.
        assert fills(tracker) == [("AAPL", "buy", 55.0), ("INTC", "buy", 36.0)]
        fee = tracker.trade_cost
        aapl, intc = race.accounts["AAPL:highlow"], race.accounts["INTC:highlow"]
        assert aapl.cash == pytest.approx(6_000.0 - 55 * 103.0 - fee)
        assert intc.cash == pytest.approx(4_000.0 - 36 * 103.0 - fee)
        assert (aapl.shares, intc.shares) == (55.0, 36.0)
        assert race.holder is None and state.orchestra["holders"] == ["AAPL:highlow", "INTC:highlow"]
        assert not any("Orchestra is following" in e.get("text", "") for e in state.agent_log)
        board = {row["key"]: row for row in state.orchestra["board"]}
        assert board["AAPL:highlow"]["status"] == board["INTC:highlow"]["status"] == "holding"
        assert board["INTC:highlow"]["budget_pct"] == 40.0

    def test_what_no_pair_is_given_stays_in_cash(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL"], broker)
        state = make_state(["AAPL"])
        race = make_split({"AAPL:highlow": 30.0}, flat_racer("AAPL"))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        # 95% of $3,000.
        assert fills(tracker) == [("AAPL", "buy", 27.0)]

    def test_two_pairs_on_one_symbol_each_hold_and_sell_their_own(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL"], broker)
        state = make_state(["AAPL"])
        # HighLow buys at 106.00 and sells at 107.00; the day range at 102.50 / 109.00.
        race = make_split(
            {"AAPL:highlow": 50.0, "AAPL:highlow2": 50.0},
            flat_racer("AAPL", "highlow"),
            flat_racer("AAPL", "highlow2", buy_k=0.40, sell_k=0.30),
        )
        race.run_cycle(state, tracker)

        tapes.bar(AAPL=(106.5, 105.9, 106.6))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01, 103.5))
        race.run_cycle(state, tracker)
        assert fills(tracker) == [("AAPL", "buy", 44.0), ("AAPL", "buy", 46.0)]
        assert tracker.position_for("AAPL") == 90.0

        # Through HighLow's sell, short of the day range's: HighLow sells its
        # 44 and nothing more; the day range keeps its own 46.
        tapes.bar(AAPL=(107.5, 107.0, 107.5))
        assert race.run_cycle(state, tracker) == "sold"
        assert fills(tracker)[-1] == ("AAPL", "sell", 44.0)
        assert tracker.position_for("AAPL") == 46.0
        assert race.accounts["AAPL:highlow2"].shares == 0.0
        assert race.by_key["AAPL:highlow"].trader.entry["price"] == pytest.approx(103.0)
        assert state.orchestra["holders"] == ["AAPL:highlow"]

    def test_a_stop_out_stands_only_that_pair_down(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_split(
            {"AAPL:highlow": 50.0, "INTC:highlow": 50.0},
            racer("AAPL", stop_gain_fraction=0.5), racer("INTC", stop_gain_fraction=0.5),
        )
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(99.0, 98.0, 99.5))
        assert race.run_cycle(state, tracker) == "sold"
        # Nothing stops the agent: the others have positions to manage.
        assert race.halt is None
        assert any(
            e.get("text", "").startswith("AAPL · HighLow stopped out: it sits out the rest")
            for e in state.agent_log
        )

        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=(103.0, BUY_LEVEL - 0.01))
        assert race.run_cycle(state, tracker) == "bought"
        assert [f[:2] for f in fills(tracker)] == [("AAPL", "buy"), ("AAPL", "sell"), ("INTC", "buy")]
        statuses = {row["key"]: row["status"] for row in state.orchestra["board"]}
        assert statuses["AAPL:highlow"] == "stood down (stopped out)"

        # Started again the same day (a crash, or ▶ Stop and ▶ Start): the
        # stopped pair stays out -- the run never stopped, so this is no say-so.
        race.publish_memory(state)
        again = make_split(
            {"AAPL:highlow": 50.0, "INTC:highlow": 50.0},
            racer("AAPL", stop_gain_fraction=0.5), racer("INTC", stop_gain_fraction=0.5),
        )
        again.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=104.0)
        again.run_cycle(state, tracker)
        assert [f[:2] for f in fills(tracker)][-1] == ("INTC", "buy")
        assert again.by_key["AAPL:highlow"].trader.plan["stand_down"] == "stopped out"

    def test_a_restart_continues_the_days_budget_and_accounts(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        shares = {"AAPL:highlow": 50.0, "INTC:highlow": 40.0}
        race = make_split(shares, flat_racer("AAPL"), flat_racer("INTC"))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        race.publish_memory(state)
        aapl = race.accounts["AAPL:highlow"]

        # The ledger is now mostly AAPL; the budget is not re-read off it, and
        # INTC's share of it is moved up, out of the cash nobody was given.
        again = make_split({**shares, "INTC:highlow": 50.0}, flat_racer("AAPL"), flat_racer("INTC"))
        again.run_cycle(state, tracker)
        assert again.budget_base == 10_000.0
        assert again.accounts["AAPL:highlow"] == aapl
        assert again.accounts["INTC:highlow"].cash == pytest.approx(5_000.0)
        assert again.by_key["AAPL:highlow"].trader.entry["price"] == pytest.approx(103.0)

        tapes.bar(INTC=(103.0, BUY_LEVEL - 0.01))
        again.run_cycle(state, tracker)
        # 95% of $5,000 at $103.
        assert fills(tracker)[-1] == ("INTC", "buy", 46.0)

    def test_the_session_file_keeps_the_budget(self, market_open, monkeypatch, tmp_path):
        monkeypatch.setattr(session_store, "SESSION_DIR", tmp_path)
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        race = make_split(
            {"AAPL:highlow": 50.0, "INTC:highlow": 25.0}, flat_racer("AAPL"), flat_racer("INTC"),
        )
        race.run_cycle(state, tracker)
        tapes.bar(INTC=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)

        record = session_store.loads(session_store.dumps(session_store.capture(state)))
        fresh = AppState()
        session_store.restore(fresh, record)
        assert fresh.orchestra["mode"] == "split"
        assert fresh.orchestra["holders"] == ["INTC:highlow"]
        budget = fresh.orchestra["budget"]
        assert budget["base"] == 10_000.0
        # 95% of $2,500 at $103.
        assert budget["accounts"]["INTC:highlow"]["shares"] == 23.0
        assert budget["accounts"]["AAPL:highlow"] == {"pct": 50.0, "cash": 5_000.0, "shares": 0.0}

    def test_a_ledger_already_holding_is_booked_to_the_first_pair_on_it(
        self, market_open, monkeypatch
    ):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker, trade_cost=1.15)  # the dollar figures below assume a flat fee
        tapes = Tapes(monkeypatch, ["AAPL", "INTC"], broker)
        state = make_state(["AAPL", "INTC"])
        broker.prices["AAPL"] = 100.0
        tracker.record_trade("AAPL", "buy", 20, "earlier", "k", "s")
        monkeypatch.setattr(state, "mark_price", lambda symbol: 100.0)
        race = make_split(
            {"AAPL:highlow": 50.0, "INTC:highlow": 50.0}, flat_racer("AAPL"), flat_racer("INTC"),
        )
        race.run_cycle(state, tracker)
        cash = 10_000.0 - 2_000.0 - tracker.trade_cost
        assert race.budget_base == pytest.approx(cash + 2_000.0)
        assert race.accounts["AAPL:highlow"].shares == 20.0
        assert race.accounts["AAPL:highlow"].cash == pytest.approx(race.budget_base / 2 - 2_000.0)
        assert race.accounts["INTC:highlow"].cash == pytest.approx(race.budget_base / 2)
        del tapes

    def test_shares_sold_outside_the_app_come_off_the_last_pair_on_the_symbol(
        self, market_open, monkeypatch
    ):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL"], broker)
        state = make_state(["AAPL"])
        race = make_split(
            {"AAPL:highlow": 50.0, "AAPL:highlow2": 50.0},
            flat_racer("AAPL", "highlow"),
            flat_racer("AAPL", "highlow2", buy_k=0.40, sell_k=0.30),
        )
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(106.5, 105.9, 106.6))
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01, 103.5))
        race.run_cycle(state, tracker)
        assert tracker.position_for("AAPL") == 90.0

        # 50 of the 90 sold by hand: HighLow (listed last) loses its 44 first.
        tracker.record_trade("AAPL", "sell", 50, "by hand", "k", "s")
        # Above HighLow's 106.00 buy, so the flat pair does not buy straight back.
        tapes.bar(AAPL=(106.8, 106.2, 106.9))
        race.run_cycle(state, tracker)
        assert race.accounts["AAPL:highlow2"].shares == 0.0
        assert race.accounts["AAPL:highlow"].shares == 40.0
        assert state.orchestra["holders"] == ["AAPL:highlow"]

    def test_a_restart_hands_a_dropped_pairs_shares_to_the_next_pair_on_it(
        self, market_open, monkeypatch
    ):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL"], broker)
        state = make_state(["AAPL"])
        monkeypatch.setattr(state, "mark_price", lambda symbol: 106.5)
        race = make_split(
            {"AAPL:highlow2": 50.0, "AAPL:highlow": 50.0},
            flat_racer("AAPL", "highlow2", buy_k=0.40, sell_k=0.30),
            flat_racer("AAPL", "highlow"),
        )
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(106.5, 105.9, 106.6))
        race.run_cycle(state, tracker)
        assert race.accounts["AAPL:highlow2"].shares == 44.0

        # Started again without HighLow: its 44 are the day range's to manage.
        again = make_split({"AAPL:highlow": 50.0}, flat_racer("AAPL", "highlow"))
        again.run_cycle(state, tracker)
        assert again.accounts["AAPL:highlow"].shares == 44.0
        assert again.accounts["AAPL:highlow"].cash == pytest.approx(5_000.0 - 44 * 106.5)
        assert any("no pair bought" in e.get("text", "") for e in state.agent_log)

    def test_the_chart_draws_the_pair_holding_the_symbol(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL"], broker)
        state = make_state(["AAPL"])
        race = make_split(
            {"AAPL:highlow": 50.0, "AAPL:highlow2": 50.0},
            flat_racer("AAPL", "highlow"),
            flat_racer("AAPL", "highlow2", buy_k=0.40, sell_k=0.30),
        )
        race.run_cycle(state, tracker)
        tapes.bar(AAPL=(106.5, 105.9, 106.6))
        race.run_cycle(state, tracker)
        race.publish_memory(state)
        config, record = model_overlays.live_trader_view(state, "AAPL")
        assert config.model_key == "highlow2" and record["memory"]["entry"] is not None


class TestASplitOfOneIsASingleRun:
    """One pair given the whole budget: the same decisions and log as an
    Apple Trader run -- its account is the ledger's cash to the cent."""

    @pytest.mark.parametrize("kwargs", [
        {},
        {"stop_gain_fraction": 0.5, "min_win_k": 0.3},
        {"scale_in": True, "position_pct": 50.0, "buy_step_k": 0.1},
    ])
    def test_same_decisions_and_log(self, market_open, monkeypatch, kwargs):
        def run(as_split: bool):
            broker = Broker2()
            tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
            tapes = Tapes(monkeypatch, ["AAPL"], broker)
            state = make_state(["AAPL"])
            config = racer("AAPL", **kwargs)
            if as_split:
                race = make_split({"AAPL:highlow": 100.0}, config)
                cycle = lambda: race.run_cycle(state, tracker)  # noqa: E731
            else:
                trader = at.DayRangeTrader(config)
                cycle = lambda: trader.run_cycle(BUNDLE, state, tracker)  # noqa: E731
            outcomes = [cycle()]
            for bar in TestARaceOfOneIsASingleRun.PATH:
                tapes.bar(**bar)
                outcomes.append(cycle())
            decisions = [
                (d.symbol, d.action, d.status, d.filled_quantity, d.price, d.reasoning)
                for d in tracker.decisions
            ]
            log = [(e["type"], e.get("text")) for e in state.agent_log]
            return outcomes, decisions, log

        assert run(as_split=True) == run(as_split=False)


class TestEachPairsOwnNumbers:
    """Each pair trades on its own stop and its own momentum confirmation
    period (2026-10-26): in a split of two on one tape, each trades exactly as
    an Apple Trader run of it alone on its share would."""

    CONFIRMATION = (
        {"AAPL": dict(momentum_confirmation_bars=0), "INTC": dict(momentum_confirmation_bars=2)},
        [
            dict(AAPL=104.0, INTC=104.0),
            dict(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=(103.0, BUY_LEVEL - 0.01)),
            dict(AAPL=(103.5, BUY_LEVEL - 0.01), INTC=(103.5, BUY_LEVEL - 0.01)),
            dict(AAPL=(104.0, BUY_LEVEL - 0.01), INTC=(104.0, BUY_LEVEL - 0.01)),
            dict(AAPL=(109.5, 109.0, SELL_LEVEL + 0.5), INTC=(109.5, 109.0, SELL_LEVEL + 0.5)),
            dict(AAPL=(108.0, 107.5, 109.5), INTC=(108.0, 107.5, 109.5)),
            dict(AAPL=104.0, INTC=104.0),
        ],
    )
    # INTC's stop, 0.3 of the 6.50 the levels are apart, sits at 101.05 under
    # a 103 fill; AAPL has none and rides the dip to the target.
    STOP = (
        {"AAPL": dict(stop_gain_fraction=0.0), "INTC": dict(stop_gain_fraction=0.3)},
        [
            dict(AAPL=104.0, INTC=104.0),
            dict(AAPL=(103.0, BUY_LEVEL - 0.01), INTC=(103.0, BUY_LEVEL - 0.01)),
            dict(AAPL=(101.5, 100.5, 103.0), INTC=(101.5, 100.5, 103.0)),
            dict(AAPL=(105.0, 101.0, 105.0), INTC=(105.0, 101.0, 105.0)),
            dict(AAPL=(109.5, 109.0, SELL_LEVEL + 0.5), INTC=(109.5, 109.0, SELL_LEVEL + 0.5)),
            dict(AAPL=104.0, INTC=104.0),
        ],
    )

    @staticmethod
    def _config(ticker, own):
        kwargs = {"momentum_confirmation_bars": 0, "negative_momentum_bars": 0, **own[ticker]}
        return flat_racer(ticker, **kwargs)

    @staticmethod
    def _run(monkeypatch, symbols, cash, cycle_for, path):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=cash, broker=broker)
        tapes = Tapes(monkeypatch, symbols, broker)
        state = make_state(symbols)
        for symbol in symbols:
            state.sym(symbol).abs_mean_minute_momentum = 0.05
        cycle = cycle_for(state, tracker)
        cycle()
        for bar in path:
            tapes.bar(**{s: v for s, v in bar.items() if s in symbols})
            cycle()
        return [
            (d.symbol, d.action, d.status, d.filled_quantity, d.price)
            for d in tracker.decisions
        ]

    @pytest.mark.parametrize("case", ["CONFIRMATION", "STOP"])
    def test_each_pair_trades_as_its_own_run(self, market_open, monkeypatch, case):
        own, path = getattr(self, case)

        def split(state, tracker):
            race = make_split(
                {"AAPL:highlow": 50.0, "INTC:highlow": 50.0},
                self._config("AAPL", own), self._config("INTC", own),
            )
            return lambda: race.run_cycle(state, tracker)

        both = self._run(monkeypatch, ["AAPL", "INTC"], 10_000.0, split, path)
        for ticker in ("AAPL", "INTC"):
            def single(state, tracker, ticker=ticker):
                trader = at.DayRangeTrader(self._config(ticker, own))
                return lambda: trader.run_cycle(BUNDLE, state, tracker)

            alone = self._run(monkeypatch, [ticker], 5_000.0, single, path)
            assert [d for d in both if d[0] == ticker] == alone
        # The same tape, two pairs' own numbers, two different days.
        aapl = [d[1:] for d in both if d[0] == "AAPL"]
        intc = [d[1:] for d in both if d[0] == "INTC"]
        assert aapl and intc and aapl != intc


class TestSplitConfig:
    def test_refuses_shares_over_100(self):
        with pytest.raises(ValueError, match="at most 100%"):
            ar.OrchestraConfig(
                [racer("AAPL"), racer("INTC")], mode=ar.MODE_SPLIT,
                budget_pct={"AAPL:highlow": 60.0, "INTC:highlow": 50.0},
            )

    def test_refuses_a_pair_without_a_share(self):
        with pytest.raises(ValueError, match="INTC · HighLow has no share"):
            ar.OrchestraConfig(
                [racer("AAPL"), racer("INTC")], mode=ar.MODE_SPLIT,
                budget_pct={"AAPL:highlow": 60.0},
            )

    def test_refuses_the_morning_pick(self):
        from agent_stonks.candidates import SelectionRules

        with pytest.raises(ValueError, match="09:34"):
            ar.OrchestraConfig(
                [racer("AAPL")], mode=ar.MODE_SPLIT, budget_pct={"AAPL:highlow": 100.0},
                selection=SelectionRules(),
            )

    def test_keeps_only_its_own_pairs_shares(self):
        # A pair left out of the run takes its share into cash.
        race = ar.OrchestraConfig(
            [racer("AAPL")], mode=ar.MODE_SPLIT,
            budget_pct={"AAPL:highlow": 60.0, "INTC:highlow": 40.0},
        )
        assert race.budget_pct == {"AAPL:highlow": 60.0}

    def test_a_race_carries_no_shares(self):
        race = ar.OrchestraConfig([racer("AAPL")], budget_pct={"AAPL:highlow": 60.0})
        assert race.mode == ar.MODE_RACE and race.budget_pct == {}

    def test_signature_and_record(self):
        from simlab.rule_agents import rule_agent

        agent = rule_agent(ar.ORCHESTRA_KEY)
        split = ar.build_orchestra_config(
            ["AAPL:highlow", "MU:highlow"], at.AppleTraderConfig(),
            mode=ar.MODE_SPLIT, budget_pct={"AAPL:highlow": 60.0, "MU:highlow": 40.0},
        )
        sig = ar.orchestra_signature(split)
        assert sig.startswith("orchestra[split:highlow_AAPL@") and "=60%," in sig
        assert sig.split("](")[0].endswith("=40%")
        assert agent.from_record(agent.to_record(split)) == split
        # A race signs as it always has, and a record from before the split
        # existed is a race.
        race = ar.build_orchestra_config(["AAPL:highlow", "MU:highlow"], at.AppleTraderConfig())
        pairs = ar.orchestra_signature(race).split("](")[0]
        assert pairs.startswith("orchestra[highlow_AAPL@") and "%" not in pairs
        legacy = agent.to_record(race)
        del legacy["mode"], legacy["budget_pct"]
        assert agent.from_record(legacy) == race


# --- the default pairs, set from ML Lab's Insights ---------------------------


def _orchestra_form_seeded() -> None:
    """`_orchestra_form` with a running Orchestra's configuration as its seed."""
    import streamlit as st

    from agent_stonks import apple_trader_ui

    copy = apple_trader_ui.FormCopy(
        prefix="o", unavailable_suffix="", instrument_help="", model_help=""
    )
    st.session_state["out"] = apple_trader_ui.orchestra_params(
        None, copy, seed=st.session_state.get("seed")
    )


class TestDefaultPairsSet:
    """"Set Orchestra" on ML Lab's Insights (`orchestra_defaults`): what
    Orchestra's pair picker opens on."""

    TUNED = {f"{ticker}:{model}" for model, ticker in at.APPLE_TRADER_TUNED_LEVELS}

    def test_the_stored_pairs_in_picker_order(self):
        orchestra_defaults.set_pairs(["MU:highlow", "AAPL:goodmoments"])
        assert ar.default_pairs() == [
            k for k in ar.all_pairs() if k in {"MU:highlow", "AAPL:goodmoments"}
        ]

    def test_a_pair_orchestra_does_not_offer_is_dropped(self):
        """A removed model (HighLow's BE bundle, Fast&Furious). Next2h is
        offered since 2026-12-20, so it stays."""
        orchestra_defaults.set_pairs(["MU:highlow", "BE:highlow", "AAPL:fastfurious", "MU:next2h"])
        assert ar.default_pairs() == ["MU:highlow", "MU:next2h"]

    def test_with_none_left_the_tuned_pairs_are_back(self):
        orchestra_defaults.set_pairs(["BE:highlow"])
        assert set(ar.default_pairs()) == self.TUNED
        orchestra_defaults.set_pairs(["MU:highlow"])
        orchestra_defaults.clear()
        assert set(ar.default_pairs()) == self.TUNED

    def test_nothing_set_or_an_unreadable_file_is_nothing_stored(self):
        assert orchestra_defaults.pairs() is None
        orchestra_defaults.PAIRS_PATH.write_text("{not json", encoding="utf-8")
        assert orchestra_defaults.pairs() is None
        with pytest.raises(ValueError):
            orchestra_defaults.set_pairs([])

    def test_the_picker_key_follows_the_stored_pairs(self):
        """Unchanged with nothing set, so a remembered pick stays where it was."""
        assert ar.pairs_widget() == "pairs"
        orchestra_defaults.set_pairs(["MU:highlow"])
        first = ar.pairs_widget()
        orchestra_defaults.set_pairs(["AAPL:highlow"])
        assert first.startswith("pairs_set") and ar.pairs_widget() not in ("pairs", first)
        orchestra_defaults.clear()
        assert ar.pairs_widget() == "pairs"

    def _run(self, **state):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_orchestra_form_seeded, default_timeout=30)
        for key, value in state.items():
            app.session_state[key] = value
        app.run()
        assert not app.exception, app.exception
        return [ar.racer_key(r) for r in app.session_state["out"].racers]

    def test_a_new_default_replaces_an_earlier_pick(self):
        orchestra_defaults.set_pairs(["MU:highlow"])
        assert self._run(o_pairs=["INTC:highlow"]) == ["MU:highlow"]

    def test_while_orchestra_runs_the_picker_reopens_on_its_pairs(self):
        running = ar.build_orchestra_config(["AAPL:highlow"], at.AppleTraderConfig())
        orchestra_defaults.set_pairs(["MU:highlow"])
        assert self._run(seed=running) == ["AAPL:highlow"]


# --- the circuit breaker, and each pair's confirmation -------------------------


def _orchestra_form() -> None:
    import streamlit as st

    from agent_stonks import apple_trader_ui

    copy = apple_trader_ui.FormCopy(
        prefix="o", unavailable_suffix="", instrument_help="", model_help=""
    )
    st.session_state["out"] = apple_trader_ui.orchestra_params(None, copy)


class _PairForm:
    PAIRS = ["AAPL:highlow", "INTC:highlow"]

    def _run(self, **state):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_orchestra_form, default_timeout=30)
        app.session_state["o_pairs"] = self.PAIRS
        for key, value in state.items():
            app.session_state[key] = value
        app.run()
        assert not app.exception, app.exception
        return app

    @staticmethod
    def _racers(app, name) -> "dict[str, float]":
        return {r.ticker: getattr(r, name) for r in app.session_state["out"].racers}


class TestTheFormOrdersARace(_PairForm):
    """The pairs picked race in the order of their tuning profit a session,
    which the form lists under the picker; a split keeps the order picked."""

    @pytest.fixture(autouse=True)
    def _profits(self, monkeypatch):
        monkeypatch.setattr(ar, "tuning_profits", lambda: {"INTC:highlow": 500.0, "AAPL:highlow": 100.0})

    def test_a_race_is_ranked_and_says_so(self):
        app = self._run()
        race = app.session_state["out"]
        assert race.keys == ["INTC:highlow", "AAPL:highlow"]
        assert race.profit_per_session == {"INTC:highlow": 500.0, "AAPL:highlow": 100.0}
        # Escaped on screen: two dollar amounts on one line would be read as LaTeX.
        assert any(
            "INTC · HighLow \\$500.00 · AAPL · HighLow \\$100.00" in c.value for c in app.caption
        )

    def test_a_split_keeps_the_order_picked(self):
        app = self._run(o_mode=ar.MODE_SPLIT)
        split = app.session_state["out"]
        assert split.keys == ["AAPL:highlow", "INTC:highlow"] and split.profit_per_session == {}
        assert not any("most profitable pair first" in c.value for c in app.caption)


class TestOneCircuitBreaker(_PairForm):
    """One "stand down after a weak trade" for every day-range pair (the
    user's request, 2026-10-26): its own box and threshold, under the shared
    rules, rather than a box and a number on each pair's row."""

    KEY, BOX = "o_min_win_k", "o_min_win_on"

    def test_on_at_the_shipped_threshold_for_every_pair(self):
        app = self._run()
        assert app.checkbox(key=self.BOX).value is True
        assert self._racers(app, "min_win_k") == {
            "AAPL": pytest.approx(at.APPLE_TRADER_MIN_WIN_K),
            "INTC": pytest.approx(at.APPLE_TRADER_MIN_WIN_K),
        }
        assert not [w for w in app.number_input if w.key.startswith("o_min_win_k_")]

    def test_one_threshold_and_one_box_for_all(self):
        app = self._run()
        app.number_input(key=self.KEY).set_value(0.07).run()
        assert self._racers(app, "min_win_k") == {"AAPL": 0.07, "INTC": 0.07}
        app.checkbox(key=self.BOX).uncheck().run()
        assert app.number_input(key=self.KEY).disabled
        assert self._racers(app, "min_win_k") == {"AAPL": 0.0, "INTC": 0.0}
        assert "/mw" not in ar.orchestra_signature(app.session_state["out"])
        app.checkbox(key=self.BOX).check().run()
        assert self._racers(app, "min_win_k") == {"AAPL": 0.07, "INTC": 0.07}

    def test_a_kept_zero_opens_it_unticked(self):
        """A 0 remembered from before the box (`last_setup`) meant "off"."""
        app = self._run(**{self.KEY: 0.0})
        assert app.checkbox(key=self.BOX).value is False
        assert app.number_input(key=self.KEY).value == pytest.approx(at.APPLE_TRADER_MIN_WIN_K)
        assert self._racers(app, "min_win_k") == {"AAPL": 0.0, "INTC": 0.0}

    def test_a_pair_it_stands_down_on_every_trade_is_named(self):
        app = self._run()
        app.number_input(key=self.KEY).set_value(0.7).run()
        assert any("every trade stands" in w.value for w in app.warning)


class TestConfirmationPerPair(_PairForm):
    """Each pair's stop and momentum confirmation period, on its row (the
    user's requests, 2026-10-26): each was one setting for every pair."""

    def test_each_row_opens_on_its_pairs_own(self):
        from dataclasses import asdict

        from agent_stonks import base_configs

        base_configs.set_base(asdict(at.AppleTraderConfig(
            ticker="INTC", model_key="highlow", momentum_confirmation_bars=1,
        )))
        app = self._run()
        assert self._racers(app, "momentum_confirmation_bars") == {
            "AAPL": at.APPLE_TRADER_MOMENTUM_CONFIRMATION_BARS, "INTC": 1,
        }
        # No shared period any more.
        assert not [w for w in app.number_input if w.key == "o_momentum_confirmation_bars"]

    def test_setting_one_pair_leaves_the_other(self):
        app = self._run()
        app.number_input(key="o_momentum_confirmation_bars_highlow_INTC").set_value(0).run()
        confirm = self._racers(app, "momentum_confirmation_bars")
        assert confirm == {"AAPL": at.APPLE_TRADER_MOMENTUM_CONFIRMATION_BARS, "INTC": 0}
        sig = ar.orchestra_signature(app.session_state["out"])
        aapl, intc = sig.split("](")[0].split(",highlow_INTC@")
        assert f"/conf{confirm['AAPL']}b" in aapl and "/conf" not in intc
        # The momentum fade stays on while any pair confirms: its wait greys
        # out once none does (the share stays open, the zone sells it too).
        assert not app.number_input(key="o_take_after_minutes").disabled
        app.number_input(key="o_momentum_confirmation_bars_highlow_AAPL").set_value(0).run()
        assert app.number_input(key="o_take_after_minutes").disabled
        assert not app.number_input(key="o_take_pct").disabled
        app.number_input(key="o_zone_length").set_value(20).run()
        assert not app.number_input(key="o_take_after_minutes").disabled

    def test_a_running_racers_reopens_its_row(self):
        from streamlit.testing.v1 import AppTest

        running = ar.build_orchestra_config(
            ["AAPL:highlow"], at.AppleTraderConfig(),
            {"AAPL:highlow": {"momentum_confirmation_bars": 6}},
        )
        app = AppTest.from_function(_orchestra_form_seeded, default_timeout=30)
        app.session_state["seed"] = running
        app.run()
        assert not app.exception, app.exception
        assert app.session_state["out"].racers[0].momentum_confirmation_bars == 6

    def test_each_row_has_its_own_stop(self):
        app = self._run()
        assert self._racers(app, "stop_gain_fraction") == {
            "AAPL": at.stop_for("AAPL", "highlow"), "INTC": at.stop_for("INTC", "highlow"),
        }
        # No shared stop under the exits any more.
        assert not [w for w in app.number_input if w.key == "o_stop_gain_fraction"]
        app.number_input(key="o_stop_gain_fraction_highlow_INTC").set_value(0.0).run()
        assert self._racers(app, "stop_gain_fraction") == {
            "AAPL": at.stop_for("AAPL", "highlow"), "INTC": 0.0,
        }
        app.number_input(key="o_stop_gain_fraction_highlow_AAPL").set_value(1.5).run()
        assert any("stop is wider than the predicted gain" in w.value for w in app.warning)

    def test_a_running_racers_stop_reopens_its_row(self):
        from streamlit.testing.v1 import AppTest

        running = ar.build_orchestra_config(
            ["AAPL:highlow"], at.AppleTraderConfig(),
            {"AAPL:highlow": {"stop_gain_fraction": 0.25}},
        )
        app = AppTest.from_function(_orchestra_form_seeded, default_timeout=30)
        app.session_state["seed"] = running
        app.run()
        assert not app.exception, app.exception
        assert app.session_state["out"].racers[0].stop_gain_fraction == 0.25

    def test_a_goodmoments_row_has_its_own(self):
        self.PAIRS = ["AAPL:highlow", "AMD:goodmoments"]
        app = self._run()
        assert app.session_state["out"].racers[1].gm_confirm_bars == 0
        app.number_input(key="o_gm_confirm_bars_goodmoments_AMD").set_value(4).run()
        amd = app.session_state["out"].racers[1]
        assert amd.gm_confirm_bars == 4 and isinstance(amd.gm_confirm_bars, int)
        assert ",confirm=4b)" in ar.orchestra_signature(app.session_state["out"])


# --- GoodMoments pairs: an edge read every bar, beside the levels ---------------

GM_ADR = 0.02  # take +0.4%, stop -1.5% at GoodMoments' defaults (log terms)


class Edges:
    """GoodMoments' forecasts, scripted per symbol and bar: `edges[(ticker,
    minute)]`. A bar not scripted reads an edge of 0 -- no buy."""

    def __init__(self, monkeypatch):
        from types import SimpleNamespace

        self.edges: "dict[tuple[str, int], float]" = {}

        def forecast_at(bundle, ticker, day, minute, key=None, secret=None):
            edge = self.edges.get((ticker, minute), 0.0)
            return {"minute": minute, "p": 0.5 + edge, "p_tv": 0.5, "edge": edge,
                    "price": None, "adr": GM_ADR, "p_reach": 0.5}

        fake = SimpleNamespace(
            forecast_at=forecast_at, session_adr=lambda *a, **k: GM_ADR, LAST_FORECAST=388,
            TARGET_ADR=0.2, is_half_day=lambda day: False, is_session=lambda day: True,
            warm=lambda *a, **k: None,
        )
        monkeypatch.setattr(at, "_goodmoments", lambda: fake)

    def next(self, tapes: Tapes, ticker: str, edge: float) -> None:
        """The edge `ticker` reads on the bar `tapes.bar` appends next."""
        self.edges[(ticker, 60 + len(tapes.index))] = edge


def gm_racer(ticker="AMD", model_key="goodmoments", **kwargs):
    """A GoodMoments racer sharing `racer`'s size, flatten and days off."""
    return replace(dayrange_config(), ticker=ticker, model_key=model_key, **kwargs)


class TestGoodMomentsPairsRace:
    def _setup(self, monkeypatch, *configs, one_holder=False):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "AMD"], broker)
        edges = Edges(monkeypatch)
        state = make_state(["AAPL", "AMD"])
        race = make_race(*configs, one_holder=one_holder)
        race.run_cycle(state, tracker)  # the forecasts, and GoodMoments' 09:34 read
        return tracker, tapes, edges, state, race

    def test_its_edge_takes_the_race_and_its_take_reopens_it(self, market_open, monkeypatch):
        # At 100% GoodMoments' buy leaves HighLow less than a share.
        tracker, tapes, edges, state, race = self._setup(
            monkeypatch, racer("AAPL", position_pct=100.0), gm_racer("AMD", position_pct=100.0),
        )
        edges.next(tapes, "AMD", 0.05)
        tapes.bar(AMD=104.0)
        assert race.run_cycle(state, tracker) == "bought"
        assert race.holder == "AMD:goodmoments"

        # HighLow's buy level is reached while GoodMoments holds: refused.
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), AMD=104.1)
        race.run_cycle(state, tracker)
        assert tracker.position_for("AAPL") == 0
        refused = [e["text"] for e in state.agent_log if "cash left while" in e.get("text", "")]
        assert refused == [refused[0]] and refused[0].startswith("AAPL reached its buy level")
        assert "AMD · GoodMoments" in refused[0]

        # Through the take (104 x e^0.004 = 104.42): sold, and the race is open.
        tapes.bar(AMD=(104.5, 104.4, 104.5))
        assert race.run_cycle(state, tracker) == "sold"
        assert race.holder is None
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert race.holder == "AAPL:highlow"
        assert [f[:2] for f in fills(tracker)] == [
            ("AMD", "buy"), ("AMD", "sell"), ("AAPL", "buy"),
        ]

    @pytest.mark.parametrize("one_holder, refusal, status", [
        (False, "cash left while Orchestra holds AAPL · HighLow", "waiting for cash"),
        (True, "Orchestra is following AAPL · HighLow", "waiting for the holder"),
    ])
    def test_its_edge_is_refused_while_another_pair_holds(
        self, market_open, monkeypatch, one_holder, refusal, status
    ):
        tracker, tapes, edges, state, race = self._setup(
            monkeypatch, racer("AAPL", position_pct=100.0), gm_racer("AMD", position_pct=100.0),
            one_holder=one_holder,
        )
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert race.holder == "AAPL:highlow"
        edges.next(tapes, "AMD", 0.05)
        tapes.bar(AAPL=104.0, AMD=104.0)
        race.run_cycle(state, tracker)
        assert tracker.position_for("AMD") == 0
        refused = [e for e in state.agent_log if refusal in e.get("text", "")]
        assert len(refused) == 1
        assert refused[0]["text"].startswith("AMD had an edge at its entry at ")
        assert refused[0]["racer"] == "AMD · GoodMoments"
        board = {row["key"]: row for row in state.orchestra["board"]}
        assert board["AMD:goodmoments"]["status"] == status
        assert board["AMD:goodmoments"]["edge"] == pytest.approx(0.05)
        assert board["AMD:goodmoments"]["entry"] == pytest.approx(0.02)

    def test_a_spy_fall_stands_every_pair_down(self, market_open, monkeypatch):
        """The SPY circuit breaker (2026-12-03): every racer reads the same
        SPY, so each stands down on the same bar, GoodMoments ones too."""
        monkeypatch.setattr(
            at.market_fall, "read",
            lambda *a, **k: at.market_fall.SpyMove(60, 600.0, 594.0, -1.0, 0.25),
        )
        tracker, tapes, edges, state, race = self._setup(
            monkeypatch, racer("AAPL", no_buy_spy_fall_k=3), gm_racer("AMD", no_buy_spy_fall_k=3),
        )
        tapes.bar(AAPL=104.0, AMD=104.0)
        race.run_cycle(state, tracker)
        edges.next(tapes, "AMD", 0.05)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), AMD=104.0)
        race.run_cycle(state, tracker)
        assert tracker.position_for("AAPL") == 0 and tracker.position_for("AMD") == 0
        board = {row["key"]: row["status"] for row in state.orchestra["board"]}
        for key in ("AAPL:highlow", "AMD:goodmoments"):
            assert board[key].startswith("stood down (SPY -1.00% from its open at "), board

    def test_its_stop_pauses_only_it_and_never_stops_the_race(self, market_open, monkeypatch):
        tracker, tapes, edges, state, race = self._setup(
            monkeypatch, racer("AAPL"), gm_racer("AMD"),
        )
        edges.next(tapes, "AMD", 0.05)
        tapes.bar(AMD=104.0)
        race.run_cycle(state, tracker)
        # Through the stop (104 x e^-0.015 = 102.45).
        tapes.bar(AMD=(102.0, 102.0, 104.0))
        assert race.run_cycle(state, tracker) == "sold"
        assert race.halt is None and race.holder is None
        board = {row["key"]: row["status"] for row in state.orchestra["board"]}
        assert board["AMD:goodmoments"].startswith("paused after a stop, until ")
        assert board["AAPL:highlow"] == "racing"
        # The race is open to the others on the next bar.
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert race.holder == "AAPL:highlow"

    def test_the_race_line_puts_its_edge_beside_the_levels(self, market_open, monkeypatch):
        tracker, tapes, edges, state, race = self._setup(
            monkeypatch, racer("AAPL"), gm_racer("AMD"),
        )
        edges.next(tapes, "AMD", 0.01)
        tapes.bar(AMD=104.0)
        race.run_cycle(state, tracker)
        line = [e["text"] for e in state.agent_log if e.get("text", "").startswith("Orchestra at ")][-1]
        assert "nearest to a buy first, in each pair's level unit: AAPL · HighLow $104.00" in line
        assert "; GoodMoments' edge, nearest to its entry first: AMD · GoodMoments edge +0.010 vs entry +0.020" in line
        assert race.activity("hold", tracker)[1].startswith("Agent watching 2 pairs — nearest: AAPL · HighLow")


class TestARaceOfOneGoodMomentsPairIsASingleRun:
    """A GoodMoments pair races exactly as Apple Trader runs it alone."""

    # (close, low, high, edge) per bar after the opening window.
    PATH = [
        (104.0, 104.0, 104.0, 0.0),
        (104.0, 104.0, 104.0, 0.05),    # buy
        (104.2, 104.2, 104.2, 0.0),
        (104.6, 104.1, 104.6, 0.0),     # take
        (104.0, 104.0, 104.0, 0.05),    # buy again
        (102.0, 102.0, 104.0, 0.0),     # stop
        (102.5, 102.5, 102.5, 0.05),    # paused
        (102.6, 102.6, 102.6, 0.0),
    ]

    # The hybrid's HighLow buy level at 110 - 0.05 x 10 = 109.50, over every close.
    @pytest.mark.parametrize("model_key, kwargs", [
        ("goodmoments", {}),
        ("highlow_goodmoments", {"buy_k": 0.05, "sell_k": 0.0}),
    ])
    def test_same_decisions_and_log(self, market_open, monkeypatch, model_key, kwargs):
        def run(as_race: bool):
            broker = Broker2()
            tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
            tapes = Tapes(monkeypatch, ["AAPL"], broker)
            edges = Edges(monkeypatch)
            state = make_state(["AAPL"])
            config = gm_racer("AAPL", model_key, **kwargs)
            # The hybrid's bundle carries HighLow's under its key.
            bundle = {**BUNDLE, "highlow": BUNDLE}
            if as_race:
                race = ar.build_orchestra(ar.OrchestraConfig([config]), {ar.racer_key(config): bundle})
                cycle = lambda: race.run_cycle(state, tracker)  # noqa: E731
            else:
                trader = at.build_trader(config, bundle)
                cycle = lambda: trader.run_cycle(bundle, state, tracker)  # noqa: E731
            outcomes = [cycle()]
            for close, low, high, edge in self.PATH:
                edges.next(tapes, "AAPL", edge)
                tapes.bar(AAPL=(close, low, high))
                outcomes.append(cycle())
            decisions = [
                (d.symbol, d.action, d.status, d.filled_quantity, d.price, d.reasoning)
                for d in tracker.decisions
            ]
            log = [(e["type"], e.get("text")) for e in state.agent_log]
            return outcomes, decisions, log

        raced = run(as_race=True)
        assert raced == run(as_race=False)
        assert [d[1] for d in raced[1]] == ["buy", "sell", "buy", "sell"]


class TestGoodMomentsPairsSplit:
    def test_a_goodmoments_pair_trades_its_own_share_beside_a_day_range_pair(
        self, market_open, monkeypatch,
    ):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "AMD"], broker)
        edges = Edges(monkeypatch)
        state = make_state(["AAPL", "AMD"])
        race = make_split(
            {"AAPL:highlow": 60.0, "AMD:goodmoments": 40.0},
            flat_racer("AAPL"), gm_racer("AMD", stop_gain_fraction=0.0),
        )
        race.run_cycle(state, tracker)
        edges.next(tapes, "AMD", 0.05)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), AMD=104.0)
        race.run_cycle(state, tracker)
        # 95% of each pair's own share: 5,700 / 103 and 3,800 / 104.
        assert fills(tracker) == [("AAPL", "buy", 55.0), ("AMD", "buy", 36.0)]
        assert state.orchestra["holders"] == ["AAPL:highlow", "AMD:goodmoments"]


class TestGoodMomentsPairsConfig:
    def test_they_share_only_the_size_the_flatten_and_the_days_off(self):
        # A GoodMoments pair keeps its own rules: another stop, unit, ladder...
        mixed = ar.OrchestraConfig([
            racer("AAPL"), gm_racer("AMD", stop_gain_fraction=0.9, level_unit="pred_range",
                                    scale_in=True, take_after_minutes=5),
        ])
        assert mixed.keys == ["AAPL:highlow", "AMD:goodmoments"]
        for shared in (dict(position_pct=50.0), dict(skip_events=("cpi",)),
                       dict(flatten_before_close_min=1)):
            with pytest.raises(ValueError, match=next(iter(shared))):
                ar.OrchestraConfig([racer("AAPL"), gm_racer("AMD", **shared)])
        # ...and two GoodMoments pairs need not agree on theirs.
        ar.OrchestraConfig([gm_racer("AAPL", gm_confirm_bars=3), gm_racer("AMD", gm_exit=0.0)])

    def test_build_opens_each_on_its_own_configuration(self):
        from dataclasses import asdict

        from agent_stonks import base_configs

        base_configs.set_base(asdict(at.AppleTraderConfig(
            model_key="goodmoments", ticker="AAPL", gm_enter=0.08, gm_take_k=0.5,
            gm_take_min_k=0.2, gm_stop_k=0.3, gm_confirm_bars=3, position_pct=80.0, skip_events=(),
        )))
        base = at.AppleTraderConfig(position_pct=60.0, skip_events=("cpi",))
        race = ar.build_orchestra_config(
            ["AAPL:highlow", "AAPL:goodmoments", "AMD:goodmoments", "AAPL:highlow_goodmoments"],
            base,
            {"AAPL:goodmoments": {"gm_take_k": 0.15},
             "AAPL:highlow_goodmoments": {"buy_k": 0.8, "gm_enter": 0.05, "sell_k": 0.4}},
        )
        _, gm, amd, hybrid = race.racers
        # Its base, the number set here, and Orchestra's size and days off.
        assert (gm.gm_enter, gm.gm_take_k, gm.gm_stop_k, gm.gm_confirm_bars) == (0.08, 0.15, 0.3, 3)
        assert gm.gm_take_min_k == 0.15  # the volatility take cut to the take
        assert (gm.position_pct, gm.skip_events) == (60.0, ("cpi",))
        # No base: the shipped defaults, AMD's own stop.
        assert (amd.gm_enter, amd.gm_take_k, amd.gm_stop_k) == (0.02, 0.2, 0.5)
        # The hybrid: GoodMoments' base under HighLow's level, with its buy set
        # here -- and nothing it is not given (the sell stays 0).
        assert (hybrid.buy_k, hybrid.sell_k, hybrid.gm_enter) == (0.8, 0.0, 0.05)
        assert (hybrid.gm_take_k, hybrid.gm_take_min_k) == (0.5, 0.2)
        assert isinstance(
            ar.build_orchestra(race, {k: BUNDLE for k in race.keys}).by_key[
                "AAPL:highlow_goodmoments"].trader,
            at.HighLowGoodMomentsTrader,
        )
        # A take of 0 is off, and its curve with it.
        off = ar.build_orchestra_config(["AAPL:goodmoments"], base, {"AAPL:goodmoments": {"gm_take_k": 0}})
        assert (off.racers[0].gm_take_k, off.racers[0].gm_take_min_k) == (0.0, None)

    def test_signature_signs_its_whole_rule_set_and_the_shared_rules_once(self):
        base = at.AppleTraderConfig()
        ranged = ar.build_orchestra_config(["AAPL:highlow"], base)
        mixed = ar.build_orchestra_config(["AAPL:highlow", "AMD:goodmoments"], base)
        sig = ar.orchestra_signature(mixed)
        assert sig.startswith("orchestra[highlow_AAPL@")
        assert ",goodmoments_AMD(enter=+0.02,exit=off,take=0.2A,stop=0.5A,raise=0.05/stop)](" in sig
        assert sig.count("size=") == 1
        # The shared rules are the day-range pair's, as without it -- and, with
        # someone left to race on, a stop-out stands only that pair down.
        assert sig.split("](")[1] == (
            ar.orchestra_signature(ranged).split("](")[1][:-1] + ",stop_out=pair,hold=several)"
        )
        alone = ar.orchestra_signature(ar.build_orchestra_config(["AMD:goodmoments"], base))
        # The SPY breaker (3) and the rapid SPY drop exit (10) are on by
        # default since 2026-12-03, the negative-gamma rule since 2026-12-07,
        # each signed once.
        assert alone.endswith(
            "](size=95%,nobuy=day<0&gamma<0,breaker=spy<-3xusual,spydrop=10x/10m,"
            "skip=earn+cpi+nfp+mkt+geo)"
        )
        split = ar.build_orchestra_config(
            ["AMD:goodmoments"], base, mode=ar.MODE_SPLIT, budget_pct={"AMD:goodmoments": 40},
        )
        assert "stop=0.5A,raise=0.05/stop)=40%](" in ar.orchestra_signature(split)

    def test_simlab_round_trips_it(self):
        from simlab.rule_agents import rule_agent

        agent = rule_agent(ar.ORCHESTRA_KEY)
        race = ar.build_orchestra_config(
            ["AAPL:highlow", "AMD:goodmoments", "AAPL:highlow_goodmoments"], at.AppleTraderConfig(),
        )
        assert agent.from_record(agent.to_record(race)) == race
        assert agent.signature(agent.from_record(agent.to_record(race))) == agent.signature(race)

    def test_the_morning_pick_ranks_it_by_its_take(self):
        from agent_stonks import candidates

        assert candidates.target_k(gm_racer("AMD", gm_take_k=0.35)) == 0.35
        assert candidates.target_k(racer("AAPL")) == pytest.approx(0.65)


class TestGoodMomentsPairsForm:
    def _run(self, pairs, **state):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_orchestra_form, default_timeout=30)
        app.session_state["o_pairs"] = pairs
        for key, value in state.items():
            app.session_state[key] = value
        app.run()
        assert not app.exception, app.exception
        return app

    def test_a_row_of_entry_take_and_stop_beside_the_levels(self):
        pairs = ["AAPL:highlow", "AMD:goodmoments", "AAPL:highlow_goodmoments"]
        app = self._run(pairs, o_gm_enter_goodmoments_AMD=0.04)
        app.number_input(key="o_buy_k_highlow_goodmoments_AAPL").set_value(0.9).run()
        race = app.session_state["out"]
        assert race.keys == pairs
        _, amd, hybrid = race.racers
        assert (amd.gm_enter, amd.gm_take_k, amd.gm_stop_k) == (0.04, 0.2, 0.5)
        assert hybrid.buy_k == 0.9 and hybrid.sell_k == 0.0
        # Only the hybrid has a buy distance in the signal table.
        assert not [w for w in app.number_input if w.key == "o_buy_k_goodmoments_AMD"]
        # The size every pair shares.
        app.number_input(key="o_dayrange_size").set_value(50.0).run()
        assert {r.position_pct for r in app.session_state["out"].racers} == {50.0}

    def test_goodmoments_pairs_alone_draw_no_day_range_rules(self):
        app = self._run(["AAPL:goodmoments", "AMD:goodmoments"])
        keys = {w.key for w in app.number_input} | {w.key for w in app.selectbox}
        assert "o_dayrange_size" in keys
        assert "o_level_unit" not in keys and "o_take_trigger" not in keys
        app.multiselect(key="o_skip_events").set_value(["cpi"]).run()
        race = app.session_state["out"]
        assert [r.skip_events for r in race.racers] == [("cpi",), ("cpi",)]
        # AAPL's own stop (0.75) and AMD's (0.5), not one shared stop.
        assert [r.gm_stop_k for r in race.racers] == [0.75, 0.5]

    def test_split_gives_each_its_share(self):
        app = self._run(["AAPL:highlow", "AMD:goodmoments"], o_mode=ar.MODE_SPLIT)
        assert app.session_state["out"].budget_pct == {"AAPL:highlow": 50.0, "AMD:goodmoments": 50.0}


class TestTimeLimitIsShared:
    """One time limit for every pair (2026-11-02), GoodMoments pairs too."""

    def test_every_pair_gets_it(self):
        base = replace(at.AppleTraderConfig(), time_limit_minutes=30)
        race = ar.build_orchestra_config(["MU:highlow", "AAPL:goodmoments"], base)
        assert {r.time_limit_minutes for r in race.racers} == {30}

    def test_signed_once_with_the_shared_rules(self):
        base = replace(at.AppleTraderConfig(), time_limit_minutes=30)
        mixed = ar.orchestra_signature(
            ar.build_orchestra_config(["MU:highlow", "AAPL:goodmoments"], base)
        )
        assert mixed.count(",time=30m@profit") == 1
        alone = ar.orchestra_signature(ar.build_orchestra_config(["AAPL:goodmoments"], base))
        assert alone.count(",time=30m@profit") == 1
        off = ar.orchestra_signature(
            ar.build_orchestra_config(["MU:highlow", "AAPL:goodmoments"], at.AppleTraderConfig())
        )
        assert ",time=" not in off


class TestSpyFallRuleIsShared:
    """One SPY circuit breaker for every pair (2026-11-18, a breaker since
    2026-12-03), GoodMoments pairs too."""

    def test_every_pair_gets_it(self):
        base = replace(at.AppleTraderConfig(), no_buy_spy_fall_k=4.0)
        race = ar.build_orchestra_config(["MU:highlow", "AAPL:goodmoments"], base)
        assert {r.no_buy_spy_fall_k for r in race.racers} == {4.0}

    def test_signed_once_with_the_shared_rules(self):
        base = replace(at.AppleTraderConfig(), no_buy_spy_fall_k=3.0)
        for pairs in (["MU:highlow", "AAPL:goodmoments"], ["AAPL:goodmoments"]):
            sig = ar.orchestra_signature(ar.build_orchestra_config(pairs, base))
            assert sig.count(",breaker=spy<-3xusual") == 1

    def test_the_form_number_reaches_every_pair(self):
        from streamlit.testing.v1 import AppTest

        for pairs in (["AAPL:highlow", "AMD:goodmoments"], ["AAPL:goodmoments", "AMD:goodmoments"]):
            app = AppTest.from_function(_orchestra_form, default_timeout=30)
            app.session_state["o_pairs"] = pairs
            app.run()
            [box] = [b for b in app.checkbox if b.label == at.SPY_FALL_LABEL]
            assert box.value
            [number] = [n for n in app.number_input if n.label.startswith("…by more than (× its usual")]
            number.set_value(4.0).run()
            assert not app.exception, app.exception
            assert {r.no_buy_spy_fall_k for r in app.session_state["out"].racers} == {4.0}
            [box] = [b for b in app.checkbox if b.label == at.SPY_FALL_LABEL]
            box.uncheck().run()
            assert not app.exception, app.exception
            assert {r.no_buy_spy_fall_k for r in app.session_state["out"].racers} == {0.0}


class TestSpyDropExitIsShared:
    """One rapid SPY drop exit for every pair (2026-12-03), GoodMoments pairs
    too: the form's box sits in the shared Exits, or beside the time limit
    when the pairs are GoodMoments alone."""

    def test_every_pair_gets_it(self):
        base = replace(at.AppleTraderConfig(), sell_on_spy_drop_k=8.0)
        race = ar.build_orchestra_config(["MU:highlow", "AAPL:goodmoments"], base)
        assert {r.sell_on_spy_drop_k for r in race.racers} == {8.0}

    def test_signed_once_with_the_shared_rules(self):
        base = replace(at.AppleTraderConfig(), sell_on_spy_drop_k=10.0)
        for pairs in (["MU:highlow", "AAPL:goodmoments"], ["AAPL:goodmoments"]):
            sig = ar.orchestra_signature(ar.build_orchestra_config(pairs, base))
            assert sig.count(",spydrop=10x/10m") == 1

    def test_the_form_number_reaches_every_pair(self):
        from streamlit.testing.v1 import AppTest

        for pairs in (["AAPL:highlow", "AMD:goodmoments"], ["AAPL:goodmoments", "AMD:goodmoments"]):
            app = AppTest.from_function(_orchestra_form, default_timeout=30)
            app.session_state["o_pairs"] = pairs
            app.run()
            [box] = [b for b in app.checkbox if b.label == at.SPY_DROP_LABEL]
            assert box.value
            [number] = [n for n in app.number_input if n.label.startswith("…on a fall over")]
            number.set_value(12.0).run()
            assert not app.exception, app.exception
            assert {r.sell_on_spy_drop_k for r in app.session_state["out"].racers} == {12.0}
            [box] = [b for b in app.checkbox if b.label == at.SPY_DROP_LABEL]
            box.uncheck().run()
            assert not app.exception, app.exception
            assert {r.sell_on_spy_drop_k for r in app.session_state["out"].racers} == {0.0}


class TestDownGammaRuleIsShared:
    """One negative-gamma rule for every pair (2026-11-05), GoodMoments pairs too."""

    def test_every_pair_gets_it(self):
        base = replace(at.AppleTraderConfig(), no_buy_down_negative_gamma=True)
        race = ar.build_orchestra_config(["MU:highlow", "AAPL:goodmoments"], base)
        assert {r.no_buy_down_negative_gamma for r in race.racers} == {True}

    def test_signed_once_with_the_shared_rules(self):
        base = replace(at.AppleTraderConfig(), no_buy_down_negative_gamma=True)
        for pairs in (["MU:highlow", "AAPL:goodmoments"], ["AAPL:goodmoments"]):
            sig = ar.orchestra_signature(ar.build_orchestra_config(pairs, base))
            assert sig.count(",nobuy=day<0&gamma<0") == 1
        off = ar.orchestra_signature(ar.build_orchestra_config(
            ["MU:highlow", "AAPL:goodmoments"],
            replace(at.AppleTraderConfig(), no_buy_down_negative_gamma=False),
        ))
        assert "nobuy" not in off

    def test_the_form_box_reaches_every_pair(self):
        from streamlit.testing.v1 import AppTest

        for pairs in (["AAPL:highlow", "AMD:goodmoments"], ["AAPL:goodmoments", "AMD:goodmoments"]):
            app = AppTest.from_function(_orchestra_form, default_timeout=30)
            app.session_state["o_pairs"] = pairs
            app.run()
            [box] = [c for c in app.checkbox if c.label == at.DOWN_GAMMA_LABEL]
            # Ticked by default since 2026-12-07; unticked, no pair keeps it.
            assert box.value is True
            assert {r.no_buy_down_negative_gamma for r in app.session_state["out"].racers} == {True}
            box.uncheck().run()
            assert not app.exception, app.exception
            assert {r.no_buy_down_negative_gamma for r in app.session_state["out"].racers} == {False}


# --- Next2h pairs (2026-12-20) -------------------------------------------

NEXT2H_ADR = 0.03
# A buy at notebook 5's AMD rule (rr 1.1): 1.2 × as much room up as down. At a
# 104 close its take is 104 × e^(0.75 × 0.012) = 104.94, its stop
# 104 × e^(-3 × 0.01) = 100.93.
BUY_ROOMS = (0.012, 0.01)
NO_ROOMS = (0.001, 0.01)


class Rooms:
    """Next2h's forecasts, scripted per symbol and bar: `rooms[(ticker,
    minute)] = (up, down)`, log distances from the bar's close. A bar not
    scripted reads 0.1 × as much room up as down -- no buy."""

    def __init__(self, monkeypatch, tapes: Tapes):
        from types import SimpleNamespace

        self.rooms: "dict[tuple[str, int], tuple[float, float]]" = {}

        def forecast_at(bundle, ticker, day, minute, key=None, secret=None):
            up, down = self.rooms.get((ticker, minute), NO_ROOMS)
            price = tapes.rows[ticker][-1]["close"]
            return {
                "minute": minute, "price": price, "adr": NEXT2H_ADR, "vol_clock": 1.0,
                "up": up / NEXT2H_ADR, "dn": down / NEXT2H_ADR, "U": up, "D": down,
                "pred_high": price * math.exp(up), "pred_low": price * math.exp(-down),
                "ratio": up / down,
            }

        fake = SimpleNamespace(
            forecast_at=forecast_at, session_adr=lambda *a, **k: NEXT2H_ADR,
            FIRST_DECISION=4, LAST_DECISION=269, is_fomc_scaled=lambda *a, **k: False,
            is_half_day=lambda day: False, is_session=lambda day: True,
            warm=lambda *a, **k: None,
        )
        monkeypatch.setattr(at, "_next2h", lambda: fake)

    def next(self, tapes: Tapes, ticker: str, rooms: "tuple[float, float]") -> None:
        """The rooms `ticker` reads on the bar `tapes.bar` appends next."""
        self.rooms[(ticker, 60 + len(tapes.index))] = rooms


def next2h_racer(ticker="AMD", **kwargs):
    """A Next2h racer on AMD's notebook rule, sharing `racer`'s size,
    flatten and days off."""
    for name, value in (("next2h_rr", 1.1), ("next2h_take_k", 0.75), ("next2h_stop_k", 3.0),
                        ("next2h_hold_minutes", 120)):
        kwargs.setdefault(name, value)
    return replace(dayrange_config(), ticker=ticker, model_key="next2h", **kwargs)


class TestNext2hPairsRace:
    def _setup(self, monkeypatch, *configs, one_holder=False):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "AMD"], broker)
        rooms = Rooms(monkeypatch, tapes)
        state = make_state(["AAPL", "AMD"])
        race = make_race(*configs, one_holder=one_holder)
        race.run_cycle(state, tracker)  # the forecasts, and Next2h's 09:34 read
        return tracker, tapes, rooms, state, race

    def test_its_rooms_take_the_race_and_its_take_reopens_it(self, market_open, monkeypatch):
        # At 100% Next2h's buy leaves HighLow less than a share.
        tracker, tapes, rooms, state, race = self._setup(
            monkeypatch, racer("AAPL", position_pct=100.0), next2h_racer("AMD", position_pct=100.0),
        )
        rooms.next(tapes, "AMD", BUY_ROOMS)
        tapes.bar(AMD=104.0)
        assert race.run_cycle(state, tracker) == "bought"
        assert race.holder == "AMD:next2h"

        # HighLow's buy level is reached while Next2h holds: refused.
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), AMD=104.1)
        race.run_cycle(state, tracker)
        assert tracker.position_for("AAPL") == 0
        assert any(
            "cash left while Orchestra holds AMD · Next2h" in e.get("text", "")
            for e in state.agent_log
        )

        # Through the take (104.94): sold, and the race is open.
        tapes.bar(AMD=(105.0, 104.8, 105.0))
        assert race.run_cycle(state, tracker) == "sold"
        assert race.holder is None
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert race.holder == "AAPL:highlow"
        assert [f[:2] for f in fills(tracker)] == [
            ("AMD", "buy"), ("AMD", "sell"), ("AAPL", "buy"),
        ]

    def test_its_buy_is_refused_while_another_pair_holds(self, market_open, monkeypatch):
        tracker, tapes, rooms, state, race = self._setup(
            monkeypatch, racer("AAPL", position_pct=100.0), next2h_racer("AMD", position_pct=100.0),
        )
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01))
        race.run_cycle(state, tracker)
        assert race.holder == "AAPL:highlow"
        rooms.next(tapes, "AMD", BUY_ROOMS)
        tapes.bar(AAPL=104.0, AMD=104.0)
        race.run_cycle(state, tracker)
        assert tracker.position_for("AMD") == 0
        refused = [e for e in state.agent_log if "cash left while Orchestra holds AAPL · HighLow" in e.get("text", "")]
        assert len(refused) == 1
        assert refused[0]["text"].startswith("AMD had more room up than down at ")
        assert refused[0]["racer"] == "AMD · Next2h"
        row = {row["key"]: row for row in state.orchestra["board"]}["AMD:next2h"]
        assert (row["kind"], row["status"]) == ("room", "waiting for cash")
        assert row["ratio"] == pytest.approx(1.2) and row["rr"] == 1.1

    def test_its_stop_stands_nothing_down(self, market_open, monkeypatch):
        """A Next2h stop is a sale like any other: nothing is stood down, and
        the pair may buy again from the next bar. On a bar that would still
        buy, it does not sell at all."""
        tracker, tapes, rooms, state, race = self._setup(
            monkeypatch, racer("AAPL"), next2h_racer("AMD"),
        )
        rooms.next(tapes, "AMD", BUY_ROOMS)
        tapes.bar(AMD=104.0)
        race.run_cycle(state, tracker)
        # Through the stop (100.93), and the bar's own rooms call for a buy.
        rooms.next(tapes, "AMD", BUY_ROOMS)
        tapes.bar(AMD=(101.0, 100.5, 104.0))
        assert race.run_cycle(state, tracker) == "hold"
        assert race.holder == "AMD:next2h"
        assert [f[:2] for f in fills(tracker)] == [("AMD", "buy")]
        # Through the renewed stop (98.02), the rooms no longer calling for one.
        rooms.next(tapes, "AMD", (0.0, 0.01))
        tapes.bar(AMD=(98.0, 97.5, 101.0))
        assert race.run_cycle(state, tracker) == "sold"
        assert race.halt is None and race.holder is None
        rooms.next(tapes, "AMD", BUY_ROOMS)
        tapes.bar(AMD=98.0)
        assert race.run_cycle(state, tracker) == "bought"
        assert [f[:2] for f in fills(tracker)] == [("AMD", "buy"), ("AMD", "sell"), ("AMD", "buy")]
        assert not [e for e in state.agent_log if "sits out the rest of today" in e.get("text", "")]

    def test_its_stop_loss_in_adrs_pauses_only_that_pair(self, market_open, monkeypatch):
        """Under the fill, sold while the bar would still buy; then that pair
        waits out the pause, on the board too, and nothing is stood down."""
        pair = next2h_racer("AMD", next2h_adr_stop_k=0.5)
        tracker, tapes, rooms, state, race = self._setup(monkeypatch, racer("AAPL"), pair)
        rooms.next(tapes, "AMD", BUY_ROOMS)
        tapes.bar(AMD=104.0)
        race.run_cycle(state, tracker)
        assert race.holder == "AMD:next2h"
        loss = race.by_key["AMD:next2h"].trader._adr_stop()
        assert loss < 104.0
        rooms.next(tapes, "AMD", BUY_ROOMS)
        tapes.bar(AMD=(loss, loss - 0.01, 104.0))
        assert race.run_cycle(state, tracker) == "sold"
        assert race.halt is None and race.holder is None
        rooms.next(tapes, "AMD", BUY_ROOMS)
        tapes.bar(AMD=loss)
        race.run_cycle(state, tracker)
        assert [f[:2] for f in fills(tracker)] == [("AMD", "buy"), ("AMD", "sell")]
        board = {row["key"]: row for row in state.orchestra["board"]}
        assert board["AMD:next2h"]["status"].startswith("paused after a stop, until ")
        assert "stood down" not in board["AAPL:highlow"]["status"]
        assert "a Next2h stop loss pauses only that pair, for 15 bars" in ar._signal_stop_terms([pair])

    def test_the_race_line_and_the_board_show_its_room_ratio(self, market_open, monkeypatch):
        tracker, tapes, rooms, state, race = self._setup(
            monkeypatch, racer("AAPL"), next2h_racer("AMD"),
        )
        rooms.next(tapes, "AMD", (0.0105, 0.01))
        tapes.bar(AMD=104.0)
        race.run_cycle(state, tracker)
        line = [e["text"] for e in state.agent_log if e.get("text", "").startswith("Orchestra at ")][-1]
        assert "nearest to a buy first, in each pair's level unit: AAPL · HighLow $104.00" in line
        assert (
            "; Next2h's room up over room down, nearest to its entry first: "
            "AMD · Next2h ratio 1.050 vs entry 1.1"
        ) in line
        row = {row["key"]: row for row in state.orchestra["board"]}["AMD:next2h"]
        assert (row["kind"], row["status"]) == ("room", "racing")
        assert race.activity("hold", tracker)[1].startswith("Agent watching 2 pairs — nearest: AAPL · HighLow")

    def test_next2h_pairs_alone_say_the_nearest_ratio(self, market_open, monkeypatch):
        tracker, tapes, rooms, state, race = self._setup(
            monkeypatch, next2h_racer("AAPL"), next2h_racer("AMD"),
        )
        rooms.next(tapes, "AMD", (0.0105, 0.01))
        rooms.next(tapes, "AAPL", (0.009, 0.01))
        tapes.bar(AMD=104.0, AAPL=104.0)
        race.run_cycle(state, tracker)
        assert race.activity("hold", tracker)[1] == (
            "Agent watching 2 pairs — nearest: AMD · Next2h, room ratio 1.050 against "
            "its 1.1 entry"
        )

    def test_it_buys_only_between_its_first_and_last_forecast(self, market_open, monkeypatch):
        tracker, tapes, rooms, state, race = self._setup(
            monkeypatch, racer("AAPL"), next2h_racer("AMD"),
        )
        amd = race.by_key["AMD:next2h"]
        assert race._status(amd) == "racing" and race._armed(amd)
        amd.trader.last_minute = 3
        assert race._status(amd) == "waiting for the forecast" and not race._armed(amd)
        amd.trader.last_minute = 270
        assert race._status(amd) == "no new entries after 13:59" and not race._armed(amd)


class TestARaceOfOneNext2hPairIsASingleRun:
    """A Next2h pair races exactly as Apple Trader runs it alone."""

    # (close, low, high, rooms) per bar after the opening window.
    PATH = [
        (104.0, 104.0, 104.0, NO_ROOMS),
        (104.0, 104.0, 104.0, BUY_ROOMS),    # buy: take 104.94, stop 100.93
        (104.5, 104.3, 104.6, NO_ROOMS),
        (105.0, 104.8, 105.0, NO_ROOMS),     # take
        (104.0, 104.0, 104.0, BUY_ROOMS),    # buy again
        (101.0, 100.5, 104.0, BUY_ROOMS),    # through the stop, but it would buy: kept
        (101.2, 101.1, 101.3, NO_ROOMS),
        (98.0, 97.5, 98.2, NO_ROOMS),        # the renewed stop, 98.02
    ]

    def test_same_decisions_and_log(self, market_open, monkeypatch):
        def run(as_race: bool):
            broker = Broker2()
            tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
            tapes = Tapes(monkeypatch, ["AMD"], broker)
            rooms = Rooms(monkeypatch, tapes)
            state = make_state(["AMD"])
            config = next2h_racer("AMD")
            bundle = {"kind": "next2h"}
            if as_race:
                race = ar.build_orchestra(ar.OrchestraConfig([config]), {ar.racer_key(config): bundle})
                cycle = lambda: race.run_cycle(state, tracker)  # noqa: E731
            else:
                trader = at.build_trader(config, bundle)
                cycle = lambda: trader.run_cycle(bundle, state, tracker)  # noqa: E731
            outcomes = [cycle()]
            for close, low, high, room in self.PATH:
                rooms.next(tapes, "AMD", room)
                tapes.bar(AMD=(close, low, high))
                outcomes.append(cycle())
            decisions = [
                (d.symbol, d.action, d.status, d.filled_quantity, d.price, d.reasoning)
                for d in tracker.decisions
            ]
            log = [(e["type"], e.get("text")) for e in state.agent_log]
            return outcomes, decisions, log

        raced = run(as_race=True)
        assert raced == run(as_race=False)
        assert [d[1] for d in raced[1]] == ["buy", "sell", "buy", "sell"]


class TestNext2hPairsSplit:
    def test_it_trades_its_own_share_beside_a_day_range_pair(self, market_open, monkeypatch):
        broker = Broker2()
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tapes = Tapes(monkeypatch, ["AAPL", "AMD"], broker)
        rooms = Rooms(monkeypatch, tapes)
        state = make_state(["AAPL", "AMD"])
        race = make_split(
            {"AAPL:highlow": 60.0, "AMD:next2h": 40.0},
            flat_racer("AAPL"), next2h_racer("AMD"),
        )
        race.run_cycle(state, tracker)
        rooms.next(tapes, "AMD", BUY_ROOMS)
        tapes.bar(AAPL=(103.0, BUY_LEVEL - 0.01), AMD=104.0)
        race.run_cycle(state, tracker)
        # 95% of each pair's own share: 5,700 / 103 and 3,800 / 104.
        assert fills(tracker) == [("AAPL", "buy", 55.0), ("AMD", "buy", 36.0)]
        assert state.orchestra["holders"] == ["AAPL:highlow", "AMD:next2h"]


class TestNext2hPairsConfig:
    def test_it_shares_only_what_every_pair_shares(self):
        # Its own rules, unlike a day-range pair's...
        ar.OrchestraConfig([racer("AAPL"), next2h_racer("AMD", stop_gain_fraction=0.9, next2h_rr=0.9)])
        for shared in (dict(position_pct=50.0), dict(skip_events=("cpi",))):
            with pytest.raises(ValueError, match=next(iter(shared))):
                ar.OrchestraConfig([racer("AAPL"), next2h_racer("AMD", **shared)])
        # ...and two Next2h pairs, or one beside a GoodMoments one, need not agree on theirs.
        ar.OrchestraConfig([next2h_racer("AAPL", next2h_rr=1.047), next2h_racer("AMD"), gm_racer("MU")])

    def test_build_opens_each_on_its_own_configuration(self):
        from dataclasses import asdict

        from agent_stonks import base_configs

        base_configs.set_base(asdict(at.AppleTraderConfig(
            model_key="next2h", ticker="MU", next2h_rr=0.95, next2h_take_k=0.8, next2h_stop_k=2.5,
            next2h_hold_minutes=90, position_pct=80.0, skip_events=(),
        )))
        base = at.AppleTraderConfig(position_pct=60.0, skip_events=("cpi",))
        race = ar.build_orchestra_config(
            ["AAPL:highlow", "MU:next2h", "AMD:next2h", "AAPL:next2h"],
            base,
            {"MU:next2h": {"next2h_take_k": 0.5, "gm_enter": 0.3},
             "AAPL:next2h": {"next2h_hold_minutes": 60.0}},
        )
        _, mu, amd, aapl = race.racers
        # Its base, the number set here (and nothing it is not given), and
        # Orchestra's size and days off.
        assert (mu.next2h_rr, mu.next2h_take_k, mu.next2h_stop_k, mu.next2h_hold_minutes) == (0.95, 0.5, 2.5, 90)
        assert mu.gm_enter == at.AppleTraderConfig().gm_enter
        assert (mu.position_pct, mu.skip_events) == (60.0, ("cpi",))
        # No base: each stock's shipped rule.
        assert (amd.next2h_rr, amd.next2h_take_k, amd.next2h_stop_k, amd.next2h_hold_minutes) == (1.1, 0.75, 3.0, 120)
        assert (aapl.next2h_rr, aapl.next2h_take_k, aapl.next2h_hold_minutes) == (1.047, 1.0, 60)
        assert isinstance(aapl.next2h_hold_minutes, int)
        assert isinstance(
            ar.build_orchestra(race, {k: BUNDLE for k in race.keys}).by_key["MU:next2h"].trader,
            at.Next2hTrader,
        )

    def test_signature_signs_its_rule_and_the_shared_rules_once(self):
        base = at.AppleTraderConfig()
        ranged = ar.build_orchestra_config(["AAPL:highlow"], base)
        mixed = ar.build_orchestra_config(["AAPL:highlow", "AMD:next2h"], base)
        sig = ar.orchestra_signature(mixed)
        assert sig.startswith("orchestra[highlow_AAPL@")
        assert ",next2h_AMD(rr=1.1,take=0.75U,stop=3D,hold=120m)](" in sig
        assert sig.count("size=") == 1
        assert sig.split("](")[1] == (
            ar.orchestra_signature(ranged).split("](")[1][:-1] + ",stop_out=pair,hold=several)"
        )
        alone = ar.orchestra_signature(ar.build_orchestra_config(["AMD:next2h"], base))
        assert alone == (
            "orchestra[next2h_AMD(rr=1.1,take=0.75U,stop=3D,hold=120m)](size=95%,"
            "nobuy=day<0&gamma<0,breaker=spy<-3xusual,spydrop=10x/10m,skip=earn+cpi+nfp+mkt+geo)"
        )
        # Beside a GoodMoments pair the shared rules are read off it, whichever
        # comes first: Next2h's own sign no time limit.
        timed = replace(base, time_limit_minutes=30)
        for pairs in (["AMD:next2h", "AAPL:goodmoments"], ["AAPL:goodmoments", "AMD:next2h"]):
            sig = ar.orchestra_signature(ar.build_orchestra_config(
                pairs, timed, mode=ar.MODE_SPLIT, budget_pct={k: 50 for k in pairs},
            ))
            assert sig.count(",time=30m@profit") == 1, sig

    def test_simlab_round_trips_it(self):
        from simlab.rule_agents import rule_agent

        agent = rule_agent(ar.ORCHESTRA_KEY)
        race = ar.build_orchestra_config(
            ["AAPL:highlow", "AMD:next2h", "AAPL:goodmoments"], at.AppleTraderConfig(),
            {"AMD:next2h": {"next2h_rr": 1.2, "next2h_hold_minutes": 60}},
        )
        assert agent.from_record(agent.to_record(race)) == race
        assert agent.signature(agent.from_record(agent.to_record(race))) == agent.signature(race)

    def test_the_log_lists_its_rule(self):
        config = next2h_racer("AMD", next2h_stop_k=0.0)
        assert ar.racer_terms(config) == (
            "room up at least 1.1 × the room down, take 0.75 × the room up / stop off, "
            "out after 120 min"
        )
        kept = [racer("AAPL"), gm_racer("AMD"), next2h_racer("MU")]
        assert ar._how_pairs_read(kept) == (
            "Each day-range pair forecasts its own session at 9:35 and rests its own levels, "
            "each GoodMoments pair reads its own edge at the close of every bar, each "
            "Next2h pair forecasts its own room up and down at the close of every bar "
            "from 09:34 to 13:59"
        )
        assert ar._how_pairs_read([next2h_racer("MU")]) == (
            "Each forecasts its own room up and down at the close of every bar from 09:34 to 13:59"
        )
        assert ar._signal_stop_terms([racer("AAPL"), next2h_racer("MU")]) == (
            " (a Next2h stop pauses nothing: that pair may buy again from the next bar)."
        )

    def test_the_morning_pick_ranks_it_by_its_take_on_a_typical_first_forecast(self, monkeypatch):
        """Its take is a share of a room up forecast one bar after the pick, so
        it is ranked on the room up its first forecast typically gave on its
        notebook's test sessions: the median of its pack's 09:34 check rows."""
        from agent_stonks import apple_models, candidates

        rows = [{"minute": 4, "pred_up": up} for up in (0.2, 0.3, 0.25, 0.4)] + [
            {"minute": 5, "pred_up": 9.0},
        ]
        monkeypatch.setattr(apple_models, "load", lambda key, ticker: {"check": {"rows": rows}})
        assert candidates.typical_room_up("next2h", "AMD") == pytest.approx(0.275)
        assert candidates.target_k(next2h_racer("AMD", next2h_take_k=0.8)) == pytest.approx(0.22)
        # No pack: no target, ranked after every pair with one.
        monkeypatch.setattr(apple_models, "load", lambda key, ticker: None)
        assert candidates.target_k(next2h_racer("AMD")) == 0.0


class TestNext2hPairsForm:
    def _run(self, pairs, **state):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_orchestra_form, default_timeout=30)
        app.session_state["o_pairs"] = pairs
        for key, value in state.items():
            app.session_state[key] = value
        app.run()
        assert not app.exception, app.exception
        return app

    def test_a_row_of_entry_take_stop_and_clock_beside_the_others(self):
        pairs = ["AAPL:highlow", "AMD:goodmoments", "MU:next2h"]
        app = self._run(pairs, o_next2h_rr_next2h_MU=0.95)
        app.number_input(key="o_next2h_hold_minutes_next2h_MU").set_value(60).run()
        race = app.session_state["out"]
        assert race.keys == pairs
        mu = race.racers[2]
        assert (mu.next2h_rr, mu.next2h_take_k, mu.next2h_stop_k, mu.next2h_hold_minutes) == (0.95, 1.0, 3.0, 60)
        # GoodMoments' table has no Next2h row, and the other way round.
        keys = {w.key for w in app.number_input}
        assert "o_gm_enter_next2h_MU" not in keys
        assert "o_next2h_rr_goodmoments_AMD" not in keys
        # The size every pair shares.
        app.number_input(key="o_dayrange_size").set_value(50.0).run()
        assert {r.position_pct for r in app.session_state["out"].racers} == {50.0}

    def test_next2h_pairs_alone_draw_no_time_limit(self):
        app = self._run(["AMD:next2h", "MU:next2h"])
        keys = {w.key for w in app.number_input} | {w.key for w in app.selectbox}
        assert "o_dayrange_size" in keys
        assert "o_time_limit_minutes" not in keys and "o_level_unit" not in keys
        race = app.session_state["out"]
        # Each stock's own rule.
        assert [r.next2h_rr for r in race.racers] == [1.1, 0.933]
        # Beside a GoodMoments pair, which reads it, the time limit is back.
        app = self._run(["AMD:next2h", "AAPL:goodmoments"])
        assert "o_time_limit_minutes" in {w.key for w in app.number_input}

    def test_split_gives_it_its_share(self):
        app = self._run(["AAPL:highlow", "AMD:next2h"], o_mode=ar.MODE_SPLIT)
        assert app.session_state["out"].budget_pct == {"AAPL:highlow": 50.0, "AMD:next2h": 50.0}
