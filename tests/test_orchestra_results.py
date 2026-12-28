"""SimLab's Results tab splits an Orchestra run's profit and loss: per instrument
through the run, over its sells (a histogram), and by exit reason (box plots).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from agent_stonks import apple_trader, pear_trader
from simlab import app as sim_app
from simlab import results as sim_results

DAY = "2026-12-21T"
FEE = 1.0


def _fill(clock, symbol, action, shares, price, *, pair=None, exit_=None, reason="", fee=FEE,
          day=DAY):
    """One fill as the run record holds it: the ledger's decision, and the
    trader's log entry that names its pair and its exit kind."""
    ts = f"{day}{clock}:00+00:00"
    decision = {
        "ts": ts, "symbol": symbol, "action": action, "status": "filled", "price": price,
        "requested_quantity": shares, "filled_quantity": shares, "fee": fee, "reasoning": reason,
    }
    entry = {
        "ts": ts, "type": "decision", "symbol": symbol, "action": action, "status": "filled",
        "price": price, "quantity": shares, "reasoning": reason,
        "racer": pair or f"{symbol} · HighLow",
    }
    if exit_:
        entry["exit"] = exit_
    return decision, entry


def _record(*fills, personality="orchestra", symbols=("AMD", "MU"), cash=10_000.0):
    """A stored run of these fills, its ledger filled in as the engine does."""
    positions: dict[str, float] = {}
    left = cash
    decisions, log = [], []
    for decision, entry in fills:
        sign = 1 if decision["action"] == "buy" else -1
        shares = decision["filled_quantity"]
        symbol = decision["symbol"]
        left -= sign * shares * decision["price"] + decision["fee"]
        positions[symbol] = positions.get(symbol, 0.0) + sign * shares
        decisions.append({**decision, "cash_after": left, "positions_after": dict(positions)})
        log.append(entry)
    return {
        "run_id": "r1", "starting_cash": cash, "decisions": decisions, "agent_log": log,
        "equity": [], "summary": {"profit": round(left - cash, 2)},
        "config_summary": {
            "personality": personality, "rule_based": True, "symbols": list(symbols),
            "days": ["2026-12-21"], "model": "rules", "feed": "live",
        },
    }


def _market(**closes):
    """A stored tape of consecutive minute bars from 09:30 ET (14:30 UTC)."""
    open_ = datetime(2026, 12, 21, 14, 30, tzinfo=timezone.utc)
    series = {}
    for symbol, prices in closes.items():
        ts = [open_ + timedelta(minutes=i) for i in range(len(prices))]
        series[symbol] = SimpleNamespace(minute_bars=[{"c": p} for p in prices], minute_ts=ts)
    return SimpleNamespace(series=series)


ROUND_TRIPS = (
    _fill("14:32", "MU", "buy", 10, 100.0),
    _fill("14:33", "AMD", "buy", 5, 200.0),
    _fill("14:34", "MU", "sell", 10, 110.0, exit_="target"),
    _fill("14:35", "AMD", "sell", 5, 190.0, exit_="stop"),
)


class TestClosedTrades:
    def test_a_sell_is_net_of_both_sides_fees(self):
        won, lost = sim_results.closed_trades(_record(*ROUND_TRIPS))
        assert (won["symbol"], won["pnl"], won["exit"]) == ("MU", pytest.approx(98.0), "Sell level")
        assert (lost["symbol"], lost["pnl"], lost["exit"]) == (
            "AMD", pytest.approx(-52.0), "Stop loss")
        assert won["pnl_pct"] == pytest.approx(98.0 / 1001.0 * 100)
        assert won["opened"].startswith("2026-12-21T14:32")

    def test_the_trades_add_up_to_the_run(self):
        record = _record(*ROUND_TRIPS)
        total = sum(t["pnl"] for t in sim_results.closed_trades(record))
        assert total == pytest.approx(record["summary"]["profit"])

    def test_adds_sell_at_their_average_cost(self):
        trade, = sim_results.closed_trades(_record(
            _fill("14:32", "MU", "buy", 10, 100.0, fee=0.0),
            _fill("14:33", "MU", "buy", 10, 90.0, fee=0.0),
            _fill("14:34", "MU", "sell", 20, 96.0, exit_="target", fee=0.0),
        ))
        assert trade["avg_cost"] == pytest.approx(95.0)
        assert trade["pnl"] == pytest.approx(20.0)

    def test_a_position_sold_in_two_pieces_is_two_trades(self):
        """Each piece has its own reason, so neither can speak for both."""
        take, runner = sim_results.closed_trades(_record(
            _fill("14:32", "MU", "buy", 10, 100.0, fee=0.0),
            _fill("14:40", "MU", "sell", 7, 104.0, exit_="momentum_take", fee=0.0,
                  reason="Momentum take: momentum over the last 3 bars is negative"),
            _fill("14:50", "MU", "sell", 3, 100.0, exit_="breakeven", fee=0.0),
        ))
        assert (take["exit"], take["pnl"]) == ("Momentum take", pytest.approx(28.0))
        assert (runner["exit"], runner["pnl"]) == ("Breakeven", pytest.approx(0.0))

    def test_two_pairs_on_one_symbol_keep_their_own_cost(self):
        """An Orchestra split may hold MU twice, bought at different prices."""
        a, b = "MU · HighLow", "MU · GoodMoments"
        first, second = sim_results.closed_trades(_record(
            _fill("14:32", "MU", "buy", 10, 100.0, pair=a, fee=0.0),
            _fill("14:33", "MU", "buy", 10, 120.0, pair=b, fee=0.0),
            _fill("14:34", "MU", "sell", 10, 110.0, pair=b, exit_="stop", fee=0.0),
            _fill("14:35", "MU", "sell", 10, 110.0, pair=a, exit_="target", fee=0.0),
        ))
        assert (first["pair"], first["pnl"]) == (b, pytest.approx(-100.0))
        assert (second["pair"], second["pnl"]) == (a, pytest.approx(100.0))

    def test_only_filled_sells_count(self):
        rejected, entry = _fill("14:34", "MU", "sell", 10, 110.0, exit_="target")
        rejected["status"] = entry["status"] = "rejected"
        record = _record(_fill("14:32", "MU", "buy", 10, 100.0))
        record["decisions"].append(rejected)
        record["agent_log"].append(entry)
        assert sim_results.closed_trades(record) == []


class TestExitReason:
    def test_every_exit_a_trader_can_log_has_a_name(self):
        kinds = {
            value
            for module in (apple_trader, pear_trader)
            for owner in (module, *(c for c in vars(module).values() if isinstance(c, type)))
            for name, value in vars(owner).items()
            if name.startswith("EXIT_") and isinstance(value, str)
        }
        assert {"stop", "target", "momentum_take", "flatten"} <= kinds
        assert kinds <= set(sim_results._EXIT_REASONS)

    def test_a_take_at_a_forming_zone_is_told_from_a_momentum_take(self):
        sale = {"reasoning": "Zone take: a stall zone formed since the fill"}
        assert sim_results.exit_reason(sale, "momentum_take") == "Zone take"

    def test_an_unknown_kind_reads_as_itself(self):
        assert sim_results.exit_reason({}, "moon_phase") == "Moon phase"

    def test_without_a_kind_the_reasoning_says(self):
        sale = {"reasoning": "Stop loss: the bar traded down to $99.70"}
        assert sim_results.exit_reason(sale, None) == "Stop loss"
        assert sim_results.exit_reason({}, None) == sim_results.EXIT_NOT_RECORDED


class TestInstrumentCurves:
    def test_the_instruments_add_up_to_the_account_minute_by_minute(self):
        market = _market(MU=[100, 100, 105, 108, 110, 111], AMD=[200, 200, 200, 195, 190, 180])
        curves = sim_app._instrument_curves(_record(*ROUND_TRIPS), market)
        settled = {p["ts"][11:16]: p["pnl"] for p in curves["points"]}
        # The 14:32 bar completes at 14:33: MU's 10 shares are marked at 105.
        assert settled["14:33"] == {"MU": pytest.approx(49.0), "AMD": pytest.approx(-1.0)}
        assert settled["14:36"] == {"MU": pytest.approx(98.0), "AMD": pytest.approx(-52.0)}

    def test_only_the_regular_session_is_drawn(self):
        market = _market(MU=[100, 101])
        night = market.series["MU"].minute_ts[0] + timedelta(hours=9)
        market.series["MU"].minute_bars.append({"c": 150})
        market.series["MU"].minute_ts.append(night)
        curves = sim_app._instrument_curves(
            _record(_fill("14:31", "MU", "buy", 1, 100.0)), market)
        assert curves["points"][-1]["ts"].startswith("2026-12-21T14:32")

    @pytest.mark.parametrize("market", [None, _market(MU=[], AMD=[]), _market(MU=[100, 100])])
    def test_without_a_whole_tape_the_fills_still_tell_the_result(self, market):
        """A run outlives its dataset, and must not read as one that never traded."""
        curves = sim_app._instrument_curves(_record(*ROUND_TRIPS), market)
        assert len(curves["fills"]) == len(ROUND_TRIPS)
        assert curves["points"][-1]["pnl"] == {
            "MU": pytest.approx(98.0), "AMD": pytest.approx(-52.0)}

    def test_the_chart_drops_the_night_and_marks_each_day_once(self):
        fills = [
            _fill("14:32", s, "buy", 1, 100.0, day=day)
            for day in ("2026-12-21T", "2026-12-22T") for s in ("AAPL", "AMD", "INTC", "MU")
        ]
        curves = sim_app._instrument_curves(_record(*fills), None)
        fig = sim_app._instrument_pnl_chart(curves)
        assert all(len(axis.rangebreaks) == 1 for axis in fig.select_xaxes())
        texts = [a.text.strip() for a in fig.layout.annotations]
        # Four instruments: a panel each under the total.
        assert texts[:5] == ["Total", "AAPL", "AMD", "INTC", "MU"]


class TestPnlHistogram:
    def _bars(self, *pnls):
        fig = sim_app._pnl_histogram([{"pnl": p} for p in pnls])
        return {trace.name: dict(zip(trace.x, trace.y)) for trace in fig.data}

    def test_no_bar_mixes_gains_with_losses(self):
        bars = self._bars(-0.5, 0.5, -150.0, 320.0)
        assert all(x < 0 for x in bars["Loss"]) and all(x > 0 for x in bars["Gain"])
        assert sum(bars["Loss"].values()) == 2 and sum(bars["Gain"].values()) == 2

    def test_every_sell_is_in_one_bar(self):
        pnls = [-1240.0, -1190.0, -20.4, -1.0, 0.0, 3.0, 790.0, 1290.0]
        bars = self._bars(*pnls)
        assert sum(sum(side.values()) for side in bars.values()) == len(pnls)

    def test_a_run_that_only_won_has_no_loss_series(self):
        assert set(self._bars(10.0, 20.0)) == {"Gain"}

    @pytest.mark.parametrize("values, width", [
        ([0.0], 1.0), ([-1000.0, 600.0], 100.0), ([-1240.0, 1290.0], 200.0), ([0.3, 0.8], 0.05),
    ])
    def test_the_bar_width_is_round(self, values, width):
        assert sim_app._bin_width(values) == pytest.approx(width)


class TestExitBoxChart:
    def test_one_box_a_reason_best_median_on_top(self):
        fig = sim_app._exit_box_chart(sim_results.closed_trades(_record(*ROUND_TRIPS)))
        # Plotly stacks a horizontal box plot from the bottom.
        assert [box.name for box in fig.data] == ["Stop loss (1)", "Sell level (1)"]
        assert list(fig.data[1].x) == [pytest.approx(98.0)]


def _page(record):
    from simlab import app as sim_app

    sim_app._render_run(record)


class TestOnThePage:
    def _run(self, record, monkeypatch):
        from streamlit.testing.v1 import AppTest

        def _gone(*args):
            raise FileNotFoundError("no tape")

        monkeypatch.setattr(sim_app, "SimMarket", _gone)
        app = AppTest.from_function(_page, args=(record,), default_timeout=30).run()
        assert not app.exception, [e.value for e in app.exception]
        titles = [
            json.loads(c.proto.spec)["layout"].get("title", {}).get("text")
            for c in app.get("plotly_chart")
        ]
        return titles, [c.value for c in app.caption]

    def test_an_orchestra_run_shows_the_three_charts(self, monkeypatch):
        charts, captions = self._run(
            _record(*ROUND_TRIPS, symbols=("AMD", "MU", "TMO")), monkeypatch)
        assert charts == [
            "<b>Profit/loss per instrument</b>", "<b>Sells by profit/loss</b>",
            "<b>Profit/loss by exit reason</b>",
        ]
        assert "MU +\\$98.00 · AMD −\\$52.00 · not traded: TMO" in captions
        assert any(c.startswith("2 sells: 1 gained, 1 lost") for c in captions)

    def test_another_agents_run_does_not(self, monkeypatch):
        charts, _ = self._run(
            _record(*ROUND_TRIPS, personality="apple_trader"), monkeypatch)
        assert not charts

    def test_a_run_that_never_traded_says_so(self, monkeypatch):
        charts, captions = self._run(_record(), monkeypatch)
        assert not charts and any("Nothing was traded" in c for c in captions)

    def test_a_run_that_never_sold_keeps_the_instrument_chart(self, monkeypatch):
        charts, captions = self._run(
            _record(_fill("14:32", "MU", "buy", 10, 100.0)), monkeypatch)
        assert len(charts) == 1 and any("Nothing was sold" in c for c in captions)
