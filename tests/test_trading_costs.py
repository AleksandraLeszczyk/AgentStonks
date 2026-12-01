from datetime import date

import pytest

from agent_stonks.trading_costs import (
    ALPACA_EQUITY_FEES,
    FeeSchedule,
    charged_kinds,
    estimate_fees,
    fill_fees,
    round_up_cent,
)


def _fill(ts, action, qty, price, symbol="AAPL", status="filled"):
    return {
        "ts": ts,
        "symbol": symbol,
        "action": action,
        "filled_quantity": qty,
        "price": price,
        "status": status,
    }


class TestFillFees:
    def test_buy_pays_cat_only(self):
        fees = fill_fees("buy", 100, 200.0)
        assert fees["sec"] == 0.0 and fees["taf"] == 0.0
        assert fees["cat"] == pytest.approx(100 * 0.000003)

    def test_sell_pays_sec_on_value_and_cat_on_shares(self):
        fees = fill_fees("sell", 100, 200.0)
        assert fees["sec"] == pytest.approx(20_000 * 0.0000206)  # $0.412
        assert fees["cat"] == pytest.approx(100 * 0.000003)
        assert fees["taf"] == 0.0  # $0 a share on the current schedule

    def test_taf_per_share_and_cap(self):
        schedule = FeeSchedule(
            as_of="x", sec_rate=0.0, taf_per_share=0.000166, taf_max_per_trade=8.30,
            cat_per_share=0.0,
        )
        assert fill_fees("sell", 1_000, 10.0, schedule)["taf"] == pytest.approx(0.166)
        assert fill_fees("sell", 1_000_000, 10.0, schedule)["taf"] == 8.30
        assert fill_fees("buy", 1_000, 10.0, schedule)["taf"] == 0.0


class TestRoundUpCent:
    @pytest.mark.parametrize(
        "amount, cents",
        [(0.0, 0.0), (-1.0, 0.0), (0.00015, 0.01), (0.206, 0.21), (0.21, 0.21),
         (0.1 + 0.11, 0.21), (1.2300000001, 1.23)],
    )
    def test_rounds_up_without_float_noise(self, amount, cents):
        assert round_up_cent(amount) == cents


class TestEstimateFees:
    def test_round_trip(self):
        # 50 AAPL bought and sold at $200: $10,000 each way.
        est = estimate_fees([
            _fill("2026-11-30T15:00:00+00:00", "buy", 50, 200.0),
            _fill("2026-11-30T16:00:00+00:00", "sell", 50, 200.0),
        ])
        assert est.fills == 2
        assert est.traded_value == 20_000.0 and est.sold_value == 10_000.0
        assert est.by_kind["sec"] == 0.21  # 0.206 rounded up
        assert est.by_kind["cat"] == 0.01  # 100 sh × $0.000003 = $0.0003 rounded up
        assert est.total == 0.22
        assert est.accrued == pytest.approx(0.206 + 0.0003)
        assert est.per_fill == pytest.approx([0.00015, 0.206 + 0.00015])
        assert est.bps == pytest.approx(0.22 / 20_000 * 1e4)

    def test_rounds_each_fee_type_per_day_not_per_fill(self):
        # Ten sells of $1,000 each: $0.0206 SEC apiece. Rounded per fill that
        # would be 10 × $0.03 = $0.30; Alpaca rounds the day's $0.206 to $0.21.
        fills = [
            _fill(f"2026-11-30T15:{m:02d}:00+00:00", "sell", 10, 100.0) for m in range(10)
        ]
        assert estimate_fees(fills).by_kind["sec"] == 0.21

    def test_days_are_rounded_apart_on_the_et_date(self):
        fills = [
            # 23:30 UTC on 11-30 is still 11-30 in New York ...
            _fill("2026-11-30T23:30:00+00:00", "sell", 10, 100.0),
            # ... and 14:30 UTC on 12-01 is the next ET day.
            _fill("2026-12-01T14:30:00+00:00", "sell", 10, 100.0),
        ]
        est = estimate_fees(fills)
        assert set(est.by_day) == {date(2026, 11, 30), date(2026, 12, 1)}
        # Each day: SEC $0.0206 → $0.03, CAT $0.00003 → $0.01.
        assert est.by_day[date(2026, 11, 30)] == 0.04
        assert est.total == 0.08

    def test_naive_timestamp_is_read_as_utc(self):
        est = estimate_fees([_fill("2026-12-01T03:00:00", "buy", 1, 10.0)])
        assert set(est.by_day) == {date(2026, 11, 30)}

    def test_symbols_split_the_rounded_total(self):
        est = estimate_fees([
            _fill("2026-11-30T15:00:00+00:00", "sell", 30, 100.0, symbol="AAPL"),
            _fill("2026-11-30T15:01:00+00:00", "sell", 10, 100.0, symbol="NVDA"),
        ])
        assert sum(est.by_symbol.values()) == pytest.approx(est.total)
        # Same price, so each symbol's share follows its shares: 3 : 1.
        assert est.by_symbol["AAPL"] == pytest.approx(3 * est.by_symbol["NVDA"])
        assert sum(est.by_symbol_kind["AAPL"].values()) == pytest.approx(est.by_symbol["AAPL"])
        assert est.traded_by_symbol == {"AAPL": 3_000.0, "NVDA": 1_000.0}

    def test_non_fills_cost_nothing_and_keep_their_place(self):
        est = estimate_fees([
            _fill("2026-11-30T15:00:00+00:00", "buy", 10, 100.0, status="rejected"),
            {"ts": "2026-11-30T15:00:00+00:00", "symbol": "AAPL", "action": "alert",
             "filled_quantity": 0, "price": None, "status": "noop"},
            _fill("2026-11-30T15:01:00+00:00", "buy", 10, 100.0),
        ])
        assert est.fills == 1
        assert est.per_fill[:2] == [0.0, 0.0] and est.per_fill[2] > 0
        assert est.total == 0.01

    def test_nothing_traded(self):
        est = estimate_fees([])
        assert est.total == 0.0 and est.bps is None and est.by_symbol == {}


def test_charged_kinds_leave_out_a_zero_rate():
    assert charged_kinds(ALPACA_EQUITY_FEES) == ["sec", "cat"]
