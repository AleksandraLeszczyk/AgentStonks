from dataclasses import asdict
from datetime import datetime, timedelta, timezone

import pytest

from agent_stonks import clock
from agent_stonks.broker import Broker
from agent_stonks.decisions import DecisionTracker
from agent_stonks.trading_costs import ALPACA_EQUITY_FEES, estimate_fees


class FakeBroker(Broker):
    def __init__(self, price: float = 100.0):
        self.price = price
        self.orders: list[tuple] = []

    def get_current_price(self, symbol, key, secret, feed="iex") -> float:
        return self.price

    def submit_order(self, symbol, side, quantity, price) -> dict:
        self.orders.append((symbol, side, quantity, price))
        return {"status": "filled", "filled_qty": quantity, "filled_price": price}


class TestRecordSleep:
    def test_records_noop_decision_without_price(self):
        tracker = DecisionTracker(starting_cash=1000.0, broker=FakeBroker())
        decision = tracker.record_sleep("AAPL", "no clear edge")
        assert decision.action == "sleep"
        assert decision.status == "noop"
        assert decision.price is None
        assert decision.filled_quantity == 0
        assert decision.fee == 0.0
        assert tracker.cash == 1000.0
        assert tracker.positions.get("AAPL", 0.0) == 0.0


class TestRecordTradeBuy:
    def test_buy_deducts_cash_and_adds_position(self):
        tracker = DecisionTracker(starting_cash=1000.0, broker=FakeBroker(price=100.0), trade_cost=0.0)
        decision = tracker.record_trade("AAPL", "buy", 5, "bullish breakout", "k", "s")
        assert decision.status == "filled"
        assert decision.filled_quantity == 5
        assert decision.price == 100.0
        assert tracker.cash == 500.0
        assert tracker.positions["AAPL"] == 5.0

    def test_buy_clamps_to_affordable_whole_shares(self):
        tracker = DecisionTracker(starting_cash=250.0, broker=FakeBroker(price=100.0), trade_cost=0.0)
        decision = tracker.record_trade("AAPL", "buy", 10, "go big", "k", "s")
        assert decision.filled_quantity == 2.0
        assert tracker.cash == 50.0
        assert tracker.positions["AAPL"] == 2.0

    def test_fractional_request_is_rounded_down_to_whole_shares(self):
        broker = FakeBroker(price=100.0)
        tracker = DecisionTracker(starting_cash=1000.0, broker=broker, trade_cost=0.0)
        decision = tracker.record_trade("AAPL", "buy", 3.9, "x", "k", "s")
        assert decision.requested_quantity == 3.9
        assert decision.filled_quantity == 3.0
        assert broker.orders == [("AAPL", "buy", 3.0, 100.0)]
        assert tracker.positions["AAPL"] == 3.0

    def test_request_below_one_share_is_rejected(self):
        broker = FakeBroker(price=100.0)
        tracker = DecisionTracker(starting_cash=1000.0, broker=broker, trade_cost=0.0)
        decision = tracker.record_trade("AAPL", "buy", 0.7, "x", "k", "s")
        assert decision.status == "rejected"
        assert decision.filled_quantity == 0
        assert broker.orders == []

    def test_buy_with_zero_cash_is_rejected(self):
        tracker = DecisionTracker(starting_cash=0.0, broker=FakeBroker(price=100.0))
        decision = tracker.record_trade("AAPL", "buy", 5, "go big", "k", "s")
        assert decision.status == "rejected"
        assert decision.filled_quantity == 0


class TestRecordTradeSell:
    def test_sell_clamps_to_current_position(self):
        broker = FakeBroker(price=100.0)
        tracker = DecisionTracker(starting_cash=0.0, broker=broker, trade_cost=0.0)
        tracker.positions["AAPL"] = 3.0
        decision = tracker.record_trade("AAPL", "sell", 10, "take profit", "k", "s")
        assert decision.filled_quantity == 3.0
        assert tracker.positions.get("AAPL", 0.0) == 0.0
        assert tracker.cash == 300.0

    def test_sell_of_a_fractional_position_sells_only_whole_shares(self):
        tracker = DecisionTracker(starting_cash=0.0, broker=FakeBroker(price=100.0), trade_cost=0.0)
        tracker.positions["AAPL"] = 3.6
        decision = tracker.record_trade("AAPL", "sell", 10, "take profit", "k", "s")
        assert decision.filled_quantity == 3.0
        assert tracker.positions["AAPL"] == pytest.approx(0.6)

    def test_sell_with_no_position_is_rejected(self):
        tracker = DecisionTracker(starting_cash=0.0, broker=FakeBroker(price=100.0))
        decision = tracker.record_trade("AAPL", "sell", 5, "take profit", "k", "s")
        assert decision.status == "rejected"
        assert decision.filled_quantity == 0

    def test_invalid_action_raises(self):
        tracker = DecisionTracker(broker=FakeBroker())
        with pytest.raises(ValueError):
            tracker.record_trade("AAPL", "hold", 5, "?", "k", "s")


class TestAlpacaFees:
    """The default: a simulated fill pays Alpaca's pass-through fees, charged
    as what it adds to each fee type's day total rounded up to the cent."""

    @pytest.fixture(autouse=True)
    def frozen_clock(self, monkeypatch):
        self.now = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)  # 10:00 ET
        monkeypatch.setattr(clock, "now", lambda: self.now)

    def test_default_is_alpaca_not_a_flat_fee(self):
        tracker = DecisionTracker(broker=FakeBroker())
        assert tracker.fee_schedule is ALPACA_EQUITY_FEES
        assert tracker.trade_cost == 0.0
        assert tracker.fee_model == "alpaca 2026-11-17"
        assert DecisionTracker(broker=FakeBroker(), trade_cost=1.15).fee_model == "flat 1.15"

    def test_round_trip_pays_what_the_estimate_says(self):
        tracker = DecisionTracker(starting_cash=20_000.0, broker=FakeBroker(price=200.0))
        buy = tracker.record_trade("AAPL", "buy", 50, "in", "k", "s")
        # CAT on 50 shares is $0.00015: the day's CAT total goes from $0 to $0.01.
        assert buy.fee == 0.01
        assert tracker.cash == pytest.approx(20_000.0 - 10_000.0 - 0.01)
        sell = tracker.record_trade("AAPL", "sell", 50, "out", "k", "s")
        # SEC $0.206 -> $0.21; CAT's day total is still within its first cent.
        assert sell.fee == 0.21
        assert tracker.cash == pytest.approx(20_000.0 - 0.22)
        fills = [asdict(d) for d in tracker.decisions]
        assert estimate_fees(fills).total == pytest.approx(buy.fee + sell.fee)

    def test_the_day_total_is_rounded_not_each_fill(self):
        tracker = DecisionTracker(starting_cash=0.0, broker=FakeBroker(price=100.0))
        tracker.positions["AAPL"] = 100.0
        fees = [tracker.record_trade("AAPL", "sell", 10, "x", "k", "s").fee for _ in range(10)]
        # $0.0206 of SEC fee a sale: the day's total crosses a cent on some
        # sales and not others, and ends at Alpaca's $0.21 (+ $0.01 CAT), not
        # ten sales rounded up apiece ($0.40).
        assert sum(fees) == pytest.approx(0.22)
        assert fees[0] == 0.04  # $0.03 SEC + $0.01 CAT

    def test_a_new_day_starts_its_totals_again(self):
        tracker = DecisionTracker(starting_cash=10_000.0, broker=FakeBroker(price=100.0))
        assert tracker.record_trade("AAPL", "buy", 1, "x", "k", "s").fee == 0.01
        assert tracker.record_trade("AAPL", "buy", 1, "x", "k", "s").fee == 0.0
        self.now += timedelta(days=1)
        assert tracker.record_trade("AAPL", "buy", 1, "x", "k", "s").fee == 0.01

    def test_buy_leaves_room_for_its_own_fee(self):
        tracker = DecisionTracker(starting_cash=1_000.0, broker=FakeBroker(price=100.0))
        decision = tracker.record_trade("AAPL", "buy", 10, "all in", "k", "s")
        # Ten shares would leave nothing for the $0.01 CAT fee.
        assert decision.filled_quantity == 9.0
        assert tracker.cash == pytest.approx(1_000.0 - 900.0 - 0.01)


class TestTradeCostFee:

    def test_buy_deducts_fee_on_top_of_cost(self):
        tracker = DecisionTracker(starting_cash=1000.0, broker=FakeBroker(price=100.0), trade_cost=1.0)
        decision = tracker.record_trade("AAPL", "buy", 5, "bullish breakout", "k", "s")
        assert decision.fee == 1.0
        assert tracker.cash == 1000.0 - 5 * 100.0 - 1.0
        assert tracker.positions["AAPL"] == 5.0

    def test_buy_affordable_quantity_reserves_fee(self):
        tracker = DecisionTracker(starting_cash=101.0, broker=FakeBroker(price=100.0), trade_cost=1.0)
        decision = tracker.record_trade("AAPL", "buy", 5, "go big", "k", "s")
        assert decision.filled_quantity == 1.0
        assert tracker.cash == 0.0

    def test_sell_deducts_fee_from_proceeds(self):
        tracker = DecisionTracker(starting_cash=0.0, broker=FakeBroker(price=100.0), trade_cost=1.0)
        tracker.positions["AAPL"] = 3.0
        decision = tracker.record_trade("AAPL", "sell", 3, "take profit", "k", "s")
        assert decision.fee == 1.0
        assert tracker.cash == 3 * 100.0 - 1.0

    def test_rejected_trade_has_no_fee(self):
        tracker = DecisionTracker(starting_cash=0.0, broker=FakeBroker(price=100.0), trade_cost=1.0)
        decision = tracker.record_trade("AAPL", "buy", 5, "go big", "k", "s")
        assert decision.status == "rejected"
        assert decision.fee == 0.0
        assert tracker.cash == 0.0


class TestSnapshotAndMarkers:
    def test_snapshot_reflects_cash_and_position(self):
        tracker = DecisionTracker(starting_cash=1000.0, broker=FakeBroker(price=50.0), trade_cost=0.0)
        tracker.record_trade("AAPL", "buy", 4, "x", "k", "s")
        snap = tracker.snapshot()
        assert snap["cash"] == 800.0
        assert snap["positions"] == {"AAPL": 4.0}
        assert len(snap["decisions"]) == 1

    def test_trade_markers_excludes_sleep_and_rejected(self):
        tracker = DecisionTracker(starting_cash=1000.0, broker=FakeBroker(price=50.0), trade_cost=0.0)
        tracker.record_sleep("AAPL", "no edge")
        tracker.record_trade("AAPL", "buy", 4, "x", "k", "s")
        tracker.record_trade("AAPL", "sell", 100, "y", "k", "s")  # filled (clamped to 4)
        tracker.record_trade("AAPL", "sell", 5, "z", "k", "s")  # rejected, no position left
        markers = tracker.trade_markers()
        assert len(markers) == 2
        assert {m["action"] for m in markers} == {"buy", "sell"}


class TestLimitOrders:
    """A simulated broker fills at the quote or not at all, so the tracker
    applies the limit to the quote itself."""

    def _tracker(self, price):
        broker = FakeBroker(price=price)
        return DecisionTracker(starting_cash=1000.0, broker=broker, trade_cost=0.0), broker

    def test_a_buy_quoted_above_its_limit_fills_nothing(self):
        tracker, broker = self._tracker(100.5)
        decision = tracker.record_trade("AAPL", "buy", 5, "dip", "k", "s", limit_price=100.0)
        assert decision.status == "rejected"
        assert decision.limit_missed and decision.limit_price == 100.0
        assert decision.filled_quantity == 0 and decision.requested_quantity == 5
        assert "$100.50 is above the $100.00 limit" in decision.reasoning
        assert broker.orders == []
        assert tracker.cash == 1000.0 and tracker.positions.get("AAPL", 0.0) == 0.0

    def test_a_buy_at_or_under_its_limit_fills_at_the_quote(self):
        for quote in (100.0, 99.5):
            tracker, _ = self._tracker(quote)
            decision = tracker.record_trade(
                "AAPL", "buy", 5, "dip", "k", "s", limit_price=100.0
            )
            assert decision.status == "filled" and decision.price == quote
            assert decision.limit_price == 100.0 and not decision.limit_missed

    def test_a_sell_quoted_below_its_limit_fills_nothing(self):
        tracker, _ = self._tracker(100.0)
        tracker.record_trade("AAPL", "buy", 5, "x", "k", "s")
        tracker.broker.price = 99.0
        decision = tracker.record_trade("AAPL", "sell", 5, "x", "k", "s", limit_price=100.0)
        assert decision.status == "rejected" and decision.limit_missed
        assert tracker.positions["AAPL"] == 5

    def test_without_a_limit_nothing_changes(self):
        tracker, _ = self._tracker(100.5)
        decision = tracker.record_trade("AAPL", "buy", 5, "x", "k", "s")
        assert decision.status == "filled" and decision.limit_price is None
