"""Order routing: the Trading API client, AlpacaBroker, venue selection, and
the ledger's live-trade path.

Every order here is mocked. Nothing in this file may reach a real Alpaca
account, paper or otherwise.
"""
import threading
import time

import pytest
import requests

from agent_stonks import trading_mode, trading_rest
from agent_stonks.broker import AlpacaBroker, PaperBroker
from agent_stonks.config import LIVE_TRADING_ENV_FLAG
from agent_stonks.decisions import DecisionTracker
from agent_stonks.state import AppState
from agent_stonks.trading_rest import TradingCredentials, TradingError

PAPER = TradingCredentials(key="k", secret="s", live=False)
LIVE = TradingCredentials(key="k", secret="s", live=True)
PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"


# Credentials are stripped for every test by tests/conftest.py, so a test that
# wants one sets it itself and the value is always fake.


class TestCredentials:
    def test_paper_and_live_point_at_different_hosts(self):
        assert PAPER.base_url == PAPER_URL
        assert LIVE.base_url == LIVE_URL
        assert "LIVE" in LIVE.venue and "paper" in PAPER.venue

    def test_unconfigured_credentials_refuse_to_call(self):
        with pytest.raises(TradingError):
            trading_rest.get_account(TradingCredentials(key="", secret=""))


class TestTradingRest:
    def test_surfaces_alpacas_error_message_not_just_the_status(self, requests_mock):
        # A bare "403 Forbidden" hides the only useful part of a rejection.
        requests_mock.post(
            f"{PAPER_URL}/v2/orders",
            status_code=403,
            json={"message": "insufficient buying power"},
        )
        with pytest.raises(TradingError, match="insufficient buying power"):
            trading_rest.submit_order("AAPL", "buy", 1, PAPER)

    def test_sends_credentials_in_alpaca_headers(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/account", json={"cash": "1000"})
        trading_rest.get_account(PAPER)
        headers = requests_mock.last_request.headers
        assert headers["APCA-API-KEY-ID"] == "k"
        assert headers["APCA-API-SECRET-KEY"] == "s"

    def test_formats_a_fractional_quantity_alpaca_accepts(self, requests_mock):
        requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        trading_rest.submit_order("AAPL", "buy", 12.837100000, PAPER)
        assert requests_mock.last_request.json()["qty"] == "12.8371"

    def test_does_not_send_scientific_notation(self, requests_mock):
        requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        trading_rest.submit_order("AAPL", "buy", 0.00001, PAPER)
        assert requests_mock.last_request.json()["qty"] == "0.00001"

    def test_rejects_a_bad_side_before_reaching_the_network(self):
        with pytest.raises(ValueError):
            trading_rest.submit_order("AAPL", "hold", 1, PAPER)

    def test_rejects_a_non_positive_quantity(self):
        with pytest.raises(ValueError):
            trading_rest.submit_order("AAPL", "buy", 0, PAPER)

    def test_positions_come_back_keyed_by_symbol(self, requests_mock):
        requests_mock.get(
            f"{PAPER_URL}/v2/positions",
            json=[{"symbol": "AAPL", "qty": "10"}, {"symbol": "TSLA", "qty": "-4"}],
        )
        assert trading_rest.positions_by_symbol(PAPER) == {"AAPL": 10.0, "TSLA": -4.0}

    def test_wait_for_fill_polls_until_terminal(self, requests_mock):
        requests_mock.get(
            f"{PAPER_URL}/v2/orders/o1",
            [
                {"json": {"id": "o1", "status": "new", "filled_qty": "0"}},
                {"json": {"id": "o1", "status": "partially_filled", "filled_qty": "3"}},
                {"json": {"id": "o1", "status": "filled", "filled_qty": "10",
                          "filled_avg_price": "101.5"}},
            ],
        )
        order = trading_rest.wait_for_fill("o1", PAPER, timeout_sec=5, sleep=lambda _: None)
        assert order["status"] == "filled"
        assert order["filled_qty"] == "10"

    def test_wait_for_fill_gives_up_without_cancelling(self, requests_mock):
        # Cancelling a working order is a trading decision, not a timeout.
        requests_mock.get(
            f"{PAPER_URL}/v2/orders/o1", json={"id": "o1", "status": "new", "filled_qty": "0"}
        )
        order = trading_rest.wait_for_fill("o1", PAPER, timeout_sec=0, sleep=lambda _: None)
        assert order["status"] == "new"
        assert not any(r.method == "DELETE" for r in requests_mock.request_history)


def _account(requests_mock, cash="10000", buying_power="10000", positions=None, **extra):
    requests_mock.get(
        f"{PAPER_URL}/v2/account",
        json={"id": "paper-1", "cash": cash, "buying_power": buying_power, "equity": cash,
              "status": "ACTIVE", **extra},
    )
    requests_mock.get(f"{PAPER_URL}/v2/positions", json=positions or [])


class TestAlpacaBroker:
    @pytest.fixture(autouse=True)
    def _buy_account(self, requests_mock):
        _account(requests_mock)
        requests_mock.get(f"{PAPER_URL}/v2/orders", json=[])

    def test_refresh_replaces_the_whole_account_without_a_local_trade(self, requests_mock):
        tracker = DecisionTracker(broker=AlpacaBroker(PAPER))
        _account(requests_mock, cash="1000")
        assert tracker.sync_from_broker()
        _account(requests_mock, cash="-200", equity="1010", positions=[{
            "symbol": "MU", "qty": "10", "avg_entry_price": "120",
            "current_price": "121", "market_value": "1210",
            "unrealized_pl": "10.01", "unrealized_plpc": "0.00834",
        }])
        assert tracker.refresh_venue_value() == 1010
        snap = tracker.snapshot()
        assert (snap["cash"], snap["positions"]) == (-200, {"MU": 10})
        assert snap["venue_account"]["position_details"]["MU"] == {
            "avg_cost": 120, "last": 121, "market_value": 1210,
            "open_pnl": 10.01, "open_pct": pytest.approx(0.834),
        }
        assert len(requests_mock.request_history) == 6  # orders, account, positions per refresh
        _account(requests_mock, cash="1011")
        tracker.refresh_venue_value()
        assert tracker.snapshot()["positions"] == {}
        assert tracker.snapshot()["venue_account"]["position_details"] == {}

    @pytest.mark.parametrize("bad_positions", [None, {}, [{"symbol": "MU"}]])
    def test_bad_positions_do_not_publish_new_cash_or_equity(self, requests_mock, bad_positions):
        tracker = DecisionTracker(broker=AlpacaBroker(PAPER))
        _account(requests_mock, cash="100", equity="500", positions=[{"symbol": "MU", "qty": "2"}])
        assert tracker.sync_from_broker()
        before = tracker.snapshot()
        _account(requests_mock, cash="800")
        requests_mock.get(f"{PAPER_URL}/v2/positions", json=bad_positions)
        assert tracker.refresh_venue_value() is None
        after = tracker.snapshot()
        assert after["venue_stale"]
        assert after["venue_account"] == before["venue_account"]
        assert (after["cash"], after["venue_value"], after["positions"]) == (100, 500, {"MU": 2})

    def _broker(self) -> AlpacaBroker:
        return AlpacaBroker(PAPER, fill_timeout_sec=5, sleep=lambda _: None)

    def test_is_not_simulated(self):
        assert self._broker().is_simulated is False
        assert PaperBroker().is_simulated is True

    def test_account_snapshot_reads_cash_and_positions(self, requests_mock):
        _account(requests_mock, cash="2500.5", positions=[{"symbol": "AAPL", "qty": "7"}])
        snap = self._broker().account_snapshot()
        assert snap["cash"] == 2500.5
        assert snap["positions"] == {"AAPL": 7.0}

    def test_a_failed_account_read_returns_none_not_an_empty_account(self, requests_mock):
        # None means "don't know"; an empty dict would zero the ledger's cash
        # and wipe every position on a transient network blip.
        requests_mock.get(f"{PAPER_URL}/v2/account", status_code=500, json={})
        assert self._broker().account_snapshot() is None

    def test_flags_a_blocked_account(self, requests_mock):
        _account(requests_mock, trading_blocked=True)
        assert self._broker().account_snapshot()["blocked"] is True

    def test_account_value_is_the_accounts_equity(self, requests_mock):
        # Equity, not cash: the account is worth what it holds as well as what
        # it has spare, and the portfolio-value display is about the total.
        requests_mock.get(
            f"{PAPER_URL}/v2/account",
            json={"cash": "2500.50", "equity": "53210.75", "status": "ACTIVE"},
        )
        assert self._broker().account_value() == 53210.75

    def test_account_value_costs_one_request_not_two(self, requests_mock):
        # It is read on a timer for as long as the agent runs; pulling the
        # positions list alongside it would double that traffic for nothing.
        requests_mock.get(f"{PAPER_URL}/v2/account", json={"equity": "100"})
        self._broker().account_value()
        assert len(requests_mock.request_history) == 1

    def test_a_failed_value_read_returns_none_not_zero(self, requests_mock):
        # A zero would read as "the account is empty" on screen.
        requests_mock.get(f"{PAPER_URL}/v2/account", status_code=500, json={})
        assert self._broker().account_value() is None

    @pytest.mark.parametrize(
        "exc", [requests.exceptions.ConnectTimeout, requests.exceptions.ReadTimeout,
                requests.exceptions.ConnectionError],
    )
    def test_an_account_read_that_never_gets_an_answer_is_a_failed_read(self, requests_mock, exc):
        # 2026-11-06: on a bad Wi-Fi link the timeout escaped as requests' own
        # exception, so the portfolio panel showed a traceback -- and the read
        # right after a fill would have dropped the fill from the ledger.
        requests_mock.get(f"{PAPER_URL}/v2/account", exc=exc)
        assert self._broker().account_value() is None
        assert self._broker().account_snapshot() is None

    def test_a_timed_out_refresh_keeps_the_last_value_on_screen(self, requests_mock):
        _account(requests_mock, equity="53210.75")
        tracker = DecisionTracker(starting_cash=1000.0, broker=self._broker())
        tracker.refresh_venue_value()

        requests_mock.get(f"{PAPER_URL}/v2/account", exc=requests.exceptions.ConnectTimeout)
        assert tracker.refresh_venue_value() is None
        assert tracker.snapshot()["venue_value"] == 53210.75

    def test_paper_and_live_values_come_from_their_own_accounts(self, requests_mock):
        # The whole point of two hosts and two key pairs. A paper balance shown
        # as the live one -- or the reverse -- is the most consequential thing
        # this app could get wrong about money.
        requests_mock.get(f"{PAPER_URL}/v2/account", json={"equity": "100000"})
        requests_mock.get(f"{LIVE_URL}/v2/account", json={"equity": "4321.10"})

        paper = AlpacaBroker(PAPER, fill_timeout_sec=5, sleep=lambda _: None)
        live = AlpacaBroker(LIVE, fill_timeout_sec=5, sleep=lambda _: None)

        assert paper.account_value() == 100000.0
        assert live.account_value() == 4321.10
        hosts = [r.url.split("/v2/")[0] for r in requests_mock.request_history]
        assert hosts == [PAPER_URL, LIVE_URL]

    def test_floors_a_fractional_quantity_on_a_whole_share_symbol(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/BRK.A", json={"fractionable": False})
        # Rounding up would spend money the sizing never allowed for.
        assert self._broker().normalize_quantity("BRK.A", 12.9) == 12.0

    def test_keeps_a_fractional_quantity_where_the_symbol_allows_it(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/AAPL", json={"fractionable": True})
        assert self._broker().normalize_quantity("AAPL", 12.9) == 12.9

    def test_an_unknown_asset_is_treated_as_whole_share_only(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/ZZZZ", status_code=404, json={})
        assert self._broker().normalize_quantity("ZZZZ", 12.9) == 12.0

    def test_rejects_rather_than_ordering_when_the_quantity_rounds_to_zero(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/BRK.A", json={"fractionable": False})
        posted = requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        report = self._broker().submit_order("BRK.A", "buy", 0.4, 100.0)
        assert report["status"] == "rejected"
        assert "whole shares" in report["reason"]
        assert posted.call_count == 0

    def test_reports_the_brokers_average_fill_not_the_quoted_price(self, requests_mock):
        # Slippage between the two is the thing routing a real order reveals.
        requests_mock.get(f"{PAPER_URL}/v2/assets/AAPL", json={"fractionable": True})
        requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        requests_mock.get(
            f"{PAPER_URL}/v2/orders/o1",
            json={"id": "o1", "status": "filled", "filled_qty": "10",
                  "filled_avg_price": "101.73"},
        )
        report = self._broker().submit_order("AAPL", "buy", 10, price=102.0)
        assert report["status"] == "filled"
        assert report["filled_qty"] == 10.0
        assert report["filled_price"] == 101.73

    def test_reports_a_partial_fill_as_what_it_is(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/AAPL", json={"fractionable": True})
        requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        requests_mock.get(
            f"{PAPER_URL}/v2/orders/o1",
            json={"id": "o1", "status": "canceled", "filled_qty": "4",
                  "filled_avg_price": "100"},
        )
        report = self._broker().submit_order("AAPL", "buy", 10, price=100.0)
        assert report["filled_qty"] == 4.0
        assert "partial fill: 4 of 10" in report["reason"]

    def test_a_rejected_order_is_a_result_not_an_exception(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/AAPL", json={"fractionable": True})
        requests_mock.post(
            f"{PAPER_URL}/v2/orders", status_code=403,
            json={"message": "insufficient buying power"},
        )
        report = self._broker().submit_order("AAPL", "buy", 10, price=100.0)
        assert report["status"] == "rejected"
        assert report["filled_qty"] == 0.0
        assert "insufficient buying power" in report["reason"]

    def test_an_order_still_working_reports_no_fill_and_says_so(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/AAPL", json={"fractionable": True})
        requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        requests_mock.get(
            f"{PAPER_URL}/v2/orders/o1", json={"id": "o1", "status": "new", "filled_qty": "0"}
        )
        broker = AlpacaBroker(PAPER, fill_timeout_sec=0, sleep=lambda _: None)
        report = broker.submit_order("AAPL", "sell", 10, price=100.0)
        assert report["status"] == "rejected"
        assert "still working" in report["reason"]
        assert "NOT cancelled" in report["reason"]

    def test_a_limit_buy_is_sent_as_a_limit_floored_to_the_cent(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/AAPL", json={"fractionable": True})
        posted = requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        requests_mock.get(
            f"{PAPER_URL}/v2/orders/o1",
            json={"id": "o1", "status": "filled", "filled_qty": "10",
                  "filled_avg_price": "315.80"},
        )
        report = self._broker().submit_order(
            "AAPL", "buy", 10, price=316.0, limit_price=315.8279
        )
        body = posted.last_request.json()
        # Never a cent over the level it was asked not to pay more than.
        assert body["type"] == "limit" and body["limit_price"] == "315.82"
        assert report["status"] == "filled" and report["limit_price"] == 315.82
        assert report["filled_price"] == 315.80

    def test_an_exact_cent_limit_is_not_pushed_a_cent_away(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/AAPL", json={"fractionable": True})
        posted = requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        requests_mock.get(
            f"{PAPER_URL}/v2/orders/o1",
            json={"id": "o1", "status": "filled", "filled_qty": "1",
                  "filled_avg_price": "315.82"},
        )
        self._broker().submit_order("AAPL", "buy", 1, price=316.0, limit_price=315.82)
        assert posted.last_request.json()["limit_price"] == "315.82"

    def test_a_market_sell_stays_a_market_order(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/AAPL", json={"fractionable": True})
        posted = requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        requests_mock.get(
            f"{PAPER_URL}/v2/orders/o1",
            json={"id": "o1", "status": "filled", "filled_qty": "1",
                  "filled_avg_price": "100"},
        )
        self._broker().submit_order("AAPL", "sell", 1, price=100.0)
        body = posted.last_request.json()
        assert body["type"] == "market" and "limit_price" not in body

    def test_an_unfilled_limit_is_cancelled_and_reported_as_missed(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/AAPL", json={"fractionable": True})
        requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        requests_mock.get(
            f"{PAPER_URL}/v2/orders/o1",
            [
                {"json": {"id": "o1", "status": "new", "filled_qty": "0"}},
                {"json": {"id": "o1", "status": "canceled", "filled_qty": "0"}},
            ],
        )
        cancelled = requests_mock.delete(f"{PAPER_URL}/v2/orders/o1", status_code=204)
        broker = AlpacaBroker(PAPER, fill_timeout_sec=0, sleep=lambda _: None)
        report = broker.submit_order("AAPL", "buy", 10, price=101.0, limit_price=100.0)
        assert cancelled.call_count == 1
        assert report["status"] == "rejected" and report["limit_missed"] is True
        assert "$100.00 limit was not reached" in report["reason"]

    def test_a_limit_that_filled_before_the_cancel_keeps_its_fill(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/AAPL", json={"fractionable": True})
        requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        requests_mock.get(
            f"{PAPER_URL}/v2/orders/o1",
            [
                {"json": {"id": "o1", "status": "new", "filled_qty": "0"}},
                {"json": {"id": "o1", "status": "filled", "filled_qty": "10",
                          "filled_avg_price": "99.98"}},
            ],
        )
        requests_mock.delete(
            f"{PAPER_URL}/v2/orders/o1", status_code=422,
            json={"message": "order is already in \"filled\" state"},
        )
        broker = AlpacaBroker(PAPER, fill_timeout_sec=0, sleep=lambda _: None)
        report = broker.submit_order("AAPL", "buy", 10, price=101.0, limit_price=100.0)
        assert report["status"] == "filled" and report["filled_qty"] == 10.0
        assert "limit_missed" not in report

    def test_a_partly_filled_limit_cancels_the_rest(self, requests_mock):
        requests_mock.get(f"{PAPER_URL}/v2/assets/AAPL", json={"fractionable": True})
        requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        requests_mock.get(
            f"{PAPER_URL}/v2/orders/o1",
            [
                {"json": {"id": "o1", "status": "partially_filled", "filled_qty": "4",
                          "filled_avg_price": "100"}},
                {"json": {"id": "o1", "status": "canceled", "filled_qty": "4",
                          "filled_avg_price": "100"}},
            ],
        )
        cancelled = requests_mock.delete(f"{PAPER_URL}/v2/orders/o1", status_code=204)
        broker = AlpacaBroker(PAPER, fill_timeout_sec=0, sleep=lambda _: None)
        report = broker.submit_order("AAPL", "buy", 10, price=100.0, limit_price=100.0)
        assert cancelled.call_count == 1
        assert report["filled_qty"] == 4.0
        assert "the rest was cancelled" in report["reason"]

    def test_the_tracker_records_a_missed_live_limit(self, requests_mock):
        _account(requests_mock, cash="10000", buying_power="10000")
        requests_mock.get(f"{PAPER_URL}/v2/assets/AAPL", json={"fractionable": True})
        requests_mock.post(f"{PAPER_URL}/v2/orders", json={"id": "o1"})
        requests_mock.get(
            f"{PAPER_URL}/v2/orders/o1",
            json={"id": "o1", "status": "canceled", "filled_qty": "0"},
        )
        broker = AlpacaBroker(PAPER, fill_timeout_sec=0, sleep=lambda _: None)
        broker.get_current_price = lambda *a, **k: 101.0
        tracker = DecisionTracker(starting_cash=0.0, broker=broker)
        decision = tracker.record_trade(
            "AAPL", "buy", 10, "dip", "k", "s", limit_price=100.0
        )
        assert decision.status == "rejected"
        assert decision.limit_missed and decision.limit_price == 100.0

    def test_buying_power_can_further_restrict_cash(self, requests_mock):
        _account(requests_mock, cash="10000", buying_power="500")
        assert self._broker().max_quantity("AAPL", "buy", 100.0) == 5.0

    def test_max_quantity_for_a_sell_is_the_brokers_position(self, requests_mock):
        _account(requests_mock, positions=[{"symbol": "AAPL", "qty": "3"}])
        assert self._broker().max_quantity("AAPL", "sell", 100.0) == 3.0


class TestResolveBroker:
    def test_local_never_touches_the_network(self):
        broker, mode, _ = trading_mode.resolve_broker("local")
        assert mode == "local" and broker.is_simulated

    def test_live_refused_without_the_environment_flag(self, monkeypatch):
        # The one gate on live trading, and it lives outside the app: having
        # the keys is not enough, and neither is picking the mode.
        monkeypatch.setenv("ALPACA_LIVE_API_KEY", "k")
        monkeypatch.setenv("ALPACA_LIVE_SECRET", "s")
        broker, mode, msg = trading_mode.resolve_broker("alpaca_live")
        assert mode == "local" and broker.is_simulated
        assert LIVE_TRADING_ENV_FLAG in msg

    def test_the_env_flag_must_be_truthy_not_merely_present(self, monkeypatch):
        monkeypatch.setenv(LIVE_TRADING_ENV_FLAG, "false")
        monkeypatch.setenv("ALPACA_LIVE_API_KEY", "k")
        monkeypatch.setenv("ALPACA_LIVE_SECRET", "s")
        _, mode, msg = trading_mode.resolve_broker("alpaca_live")
        assert mode == "local"
        assert LIVE_TRADING_ENV_FLAG in msg

    def test_live_is_armed_by_the_env_flag_alone(self, monkeypatch, requests_mock):
        monkeypatch.setenv(LIVE_TRADING_ENV_FLAG, "true")
        monkeypatch.setenv("ALPACA_LIVE_API_KEY", "k")
        monkeypatch.setenv("ALPACA_LIVE_SECRET", "s")
        requests_mock.get(
            f"{LIVE_URL}/v2/account",
            json={"cash": "500", "equity": "500", "status": "ACTIVE"},
        )
        broker, mode, _ = trading_mode.resolve_broker("alpaca_live")
        assert mode == "alpaca_live"
        assert broker.is_simulated is False and broker.is_live is True

    def test_paper_falls_back_when_its_keys_are_missing(self):
        broker, mode, msg = trading_mode.resolve_broker("alpaca_paper")
        assert mode == "local" and broker.is_simulated
        assert "ALPACA_PAPER_API_KEY" in msg

    def test_paper_may_fall_back_to_the_market_data_keys(self, monkeypatch, requests_mock):
        # An Alpaca paper key is usually the one already in ALPACA_API_KEY;
        # making the user paste it twice buys nothing on an account with no
        # real money in it.
        monkeypatch.setenv("ALPACA_API_KEY", "k")
        monkeypatch.setenv("ALPACA_SECRET", "s")
        requests_mock.get(
            f"{PAPER_URL}/v2/account",
            json={"cash": "100000", "equity": "100000", "status": "ACTIVE"},
        )
        _, mode, _ = trading_mode.resolve_broker("alpaca_paper")
        assert mode == "alpaca_paper"

    def test_live_NEVER_borrows_the_market_data_keys(self, monkeypatch, requests_mock):
        # The one inheritance that must not exist: if ALPACA_API_KEY happened to
        # be a live key, letting live fall back to it would make the difference
        # between simulated and real money depend on which variable was set.
        monkeypatch.setenv(LIVE_TRADING_ENV_FLAG, "true")
        monkeypatch.setenv("ALPACA_API_KEY", "k")
        monkeypatch.setenv("ALPACA_SECRET", "s")
        account = requests_mock.get(f"{LIVE_URL}/v2/account", json={"status": "ACTIVE"})

        broker, mode, msg = trading_mode.resolve_broker("alpaca_live")

        assert mode == "local" and broker.is_simulated
        assert "ALPACA_LIVE_API_KEY" in msg
        assert account.call_count == 0  # the live account was never even contacted

    def test_a_blocked_account_is_refused_before_any_order(self, monkeypatch, requests_mock):
        monkeypatch.setenv("ALPACA_PAPER_API_KEY", "k")
        monkeypatch.setenv("ALPACA_PAPER_SECRET", "s")
        requests_mock.get(
            f"{PAPER_URL}/v2/account",
            json={"cash": "0", "equity": "0", "status": "ACCOUNT_CLOSED",
                  "trading_blocked": True},
        )
        broker, mode, msg = trading_mode.resolve_broker("alpaca_paper")
        assert mode == "local" and broker.is_simulated
        assert "blocked" in msg

    def test_bad_credentials_fall_back_rather_than_raising(self, monkeypatch, requests_mock):
        monkeypatch.setenv("ALPACA_PAPER_API_KEY", "k")
        monkeypatch.setenv("ALPACA_PAPER_SECRET", "s")
        requests_mock.get(f"{PAPER_URL}/v2/account", status_code=401, json={"message": "auth"})
        _, mode, _ = trading_mode.resolve_broker("alpaca_paper")
        assert mode == "local"

    def test_an_account_that_cannot_be_reached_is_waited_for_not_simulated(
        self, monkeypatch, requests_mock
    ):
        # 2026-12-15: a requests.ConnectionError escaped into the Agent tab.
        # Falling back to local here would open a simulated ledger in place of
        # the live account's day over a dropped Wi-Fi.
        monkeypatch.setenv("ALPACA_PAPER_API_KEY", "k")
        monkeypatch.setenv("ALPACA_PAPER_SECRET", "s")
        requests_mock.get(
            f"{PAPER_URL}/v2/account",
            exc=requests.exceptions.ConnectionError(
                "HTTPSConnectionPool(host='paper-api.alpaca.markets', port=443): Max "
                "retries exceeded with url: /v2/account (Caused by NameResolutionError("
                "\"Failed to resolve 'paper-api.alpaca.markets'\"))"
            ),
        )
        with pytest.raises(trading_mode.VenueUnreachable, match="paper-api.alpaca.markets"):
            trading_mode.resolve_broker("alpaca_paper")

    def test_a_timeout_is_waited_for_too(self, monkeypatch, requests_mock):
        monkeypatch.setenv("ALPACA_PAPER_API_KEY", "k")
        monkeypatch.setenv("ALPACA_PAPER_SECRET", "s")
        requests_mock.get(f"{PAPER_URL}/v2/account", exc=requests.exceptions.ReadTimeout)
        with pytest.raises(trading_mode.VenueUnreachable):
            trading_mode.resolve_broker("alpaca_paper")

    @pytest.mark.parametrize("status", [500, 503, 429])
    def test_alpaca_down_or_busy_is_waited_for(self, monkeypatch, requests_mock, status):
        monkeypatch.setenv("ALPACA_PAPER_API_KEY", "k")
        monkeypatch.setenv("ALPACA_PAPER_SECRET", "s")
        requests_mock.get(f"{PAPER_URL}/v2/account", status_code=status, json={"message": "x"})
        with pytest.raises(trading_mode.VenueUnreachable):
            trading_mode.resolve_broker("alpaca_paper")

    def test_an_unknown_mode_falls_back_to_the_default(self):
        # Default is alpaca_paper; with no keys at all in this test env it
        # degrades once more to local rather than raising.
        _, mode, _ = trading_mode.resolve_broker("bogus")
        assert mode == "local"


class _StubBroker(PaperBroker):
    """A non-simulated broker with scripted answers, so the ledger's live path
    can be exercised without any HTTP at all."""

    def __init__(self, report, snapshot, ceiling=None, price=100.0):
        self.report = report
        self.snapshot = snapshot
        self.ceiling = ceiling
        self.price = price
        self.orders: list[tuple] = []

    @property
    def is_simulated(self) -> bool:
        return False

    @property
    def venue(self) -> str:
        return "stub venue"

    def get_current_price(self, symbol, key, secret, feed="iex") -> float:
        return self.price

    def max_quantity(self, symbol, side, price):
        return self.ceiling

    def account_snapshot(self):
        return self.snapshot

    def submit_order(self, symbol, side, quantity, price) -> dict:
        self.orders.append((symbol, side, quantity, price))
        return self.report


class TestLedgerOnALiveBroker:
    def test_failed_post_fill_read_keeps_the_last_confirmed_display_separate(self):
        broker = _StubBroker(
            report={"status": "filled", "filled_qty": 1.0, "filled_price": 100.0},
            snapshot={"cash": 500, "equity": 500, "positions": {}},
        )
        tracker = DecisionTracker(broker=broker)
        assert tracker.sync_from_broker()
        broker.snapshot = None
        tracker.record_trade("MU", "buy", 1, "entry", "k", "s")
        snap = tracker.snapshot()
        assert snap["venue_stale"]
        assert snap["positions"] == {"MU": 1}
        assert snap["venue_account"]["positions"] == {}
        assert snap["venue_account"]["cash"] == snap["venue_value"] == 500

    def test_cash_and_positions_come_from_the_account_not_arithmetic(self):
        # The venue is the truth: a fill at a different price, or a position
        # moved outside this app, must not leave the ledger disagreeing.
        broker = _StubBroker(
            report={"status": "filled", "filled_qty": 10.0, "filled_price": 101.5},
            snapshot={"cash": 8985.0, "positions": {"AAPL": 10.0}, "buying_power": 8985.0},
        )
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)

        decision = tracker.record_trade("AAPL", "buy", 10, "entry", "k", "s")

        assert decision.status == "filled"
        assert decision.filled_quantity == 10.0
        assert decision.price == 101.5
        assert tracker.cash == 8985.0
        assert tracker.positions == {"AAPL": 10.0}

    def test_records_the_partial_fill_the_venue_reported(self):
        broker = _StubBroker(
            report={"status": "filled", "filled_qty": 4.0, "filled_price": 100.0,
                    "reason": "partial fill: 4 of 10 shares"},
            snapshot={"cash": 9600.0, "positions": {"AAPL": 4.0}, "buying_power": 9600.0},
        )
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)

        decision = tracker.record_trade("AAPL", "buy", 10, "entry", "k", "s")

        assert decision.requested_quantity == 10
        assert decision.filled_quantity == 4.0
        assert "partial fill" in decision.reasoning
        assert tracker.positions == {"AAPL": 4.0}

    def test_a_rejection_is_recorded_with_the_brokers_reason(self):
        broker = _StubBroker(
            report={"status": "rejected", "filled_qty": 0.0, "filled_price": 100.0,
                    "reason": "insufficient buying power"},
            snapshot={"cash": 10_000.0, "positions": {}, "buying_power": 10_000.0},
        )
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)

        decision = tracker.record_trade("AAPL", "buy", 10, "entry", "k", "s")

        assert decision.status == "rejected"
        assert decision.filled_quantity == 0.0
        assert "insufficient buying power" in decision.reasoning
        assert tracker.cash == 10_000.0

    def test_clamps_the_request_to_what_the_venue_allows(self):
        broker = _StubBroker(
            report={"status": "filled", "filled_qty": 5.0, "filled_price": 100.0},
            snapshot={"cash": 0.0, "positions": {"AAPL": 5.0}, "buying_power": 0.0},
            ceiling=5.0,
        )
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)

        tracker.record_trade("AAPL", "buy", 100, "entry", "k", "s")

        assert broker.orders == [("AAPL", "buy", 5.0, 100.0)]

    def test_no_order_is_sent_when_the_venue_allows_nothing(self):
        broker = _StubBroker(
            report={"status": "filled", "filled_qty": 1.0, "filled_price": 100.0},
            snapshot={"cash": 0.0, "positions": {}, "buying_power": 0.0},
            ceiling=0.0,
        )
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)

        decision = tracker.record_trade("AAPL", "buy", 10, "entry", "k", "s")

        assert broker.orders == []
        assert decision.status == "rejected"
        assert "no buying power" in decision.reasoning

    def test_charges_no_modelled_fee_on_a_real_venue(self):
        # Alpaca takes no commission and the real fees are already inside the
        # cash the account reports -- charging a fee here would double-count.
        broker = _StubBroker(
            report={"status": "filled", "filled_qty": 10.0, "filled_price": 100.0},
            snapshot={"cash": 9000.0, "positions": {"AAPL": 10.0}, "buying_power": 9000.0},
        )
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker, trade_cost=1.15)

        decision = tracker.record_trade("AAPL", "buy", 10, "entry", "k", "s")

        assert decision.fee == 0.0

    def test_falls_back_to_local_arithmetic_when_the_account_read_fails(self):
        # An unreachable broker should leave a stale-but-plausible ledger,
        # not a zeroed one.
        broker = _StubBroker(
            report={"status": "filled", "filled_qty": 10.0, "filled_price": 100.0},
            snapshot=None,
        )
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)

        tracker.record_trade("AAPL", "buy", 10, "entry", "k", "s")

        assert tracker.cash == 9000.0
        assert tracker.positions == {"AAPL": 10.0}

    def test_sync_adopts_the_accounts_balance_and_holdings(self):
        broker = _StubBroker(
            report={}, snapshot={"cash": 4321.0, "positions": {"TSLA": 3.0}},
        )
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)

        assert tracker.sync_from_broker() is True
        assert tracker.cash == 4321.0
        assert tracker.positions == {"TSLA": 3.0}

    def test_sync_reports_failure_without_touching_the_ledger(self):
        broker = _StubBroker(report={}, snapshot=None)
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)

        assert tracker.sync_from_broker() is False
        assert tracker.cash == 10_000.0

    def test_the_simulated_path_is_untouched(self):
        # The local ledger must keep behaving exactly as it always has, fee
        # included -- simlab and every strategy test depend on it.
        tracker = DecisionTracker(
            starting_cash=1000.0, broker=_SimPriced(100.0), trade_cost=1.0
        )
        decision = tracker.record_trade("AAPL", "buy", 5, "entry", "k", "s")
        assert decision.fee == 1.0
        assert tracker.cash == pytest.approx(1000.0 - 500.0 - 1.0)


class _SimPriced(PaperBroker):
    def __init__(self, price):
        self.price = price

    def get_current_price(self, symbol, key, secret, feed="iex"):
        return self.price


class _ValuedStub(_StubBroker):
    """A non-simulated broker whose account is worth more than this app can see
    -- the ordinary case, since an account holds things the app never bought."""

    def __init__(self, value, snapshot=None):
        super().__init__(report={}, snapshot=snapshot)
        self._value = value
        self.value_reads = 0

    def account_value(self):
        self.value_reads += 1
        return self._value

    def account_snapshot(self):
        if self.snapshot is not None:
            return self.snapshot
        value = self.account_value()
        if value is None:
            return None
        return {"equity": value, "positions": {}, "cash": value}


class TestPortfolioValueComesFromTheAccount:
    """The bug this guards: "Portfolio value" showed a locally reconstructed
    number while the Alpaca account said something else."""

    def test_a_simulated_broker_has_no_venue_value(self):
        # Local simulation: the in-memory ledger is the whole truth, and there
        # is no account to ask.
        tracker = DecisionTracker(starting_cash=1000.0, broker=PaperBroker())
        assert tracker.venue_value() is None
        assert tracker.snapshot()["venue_value"] is None

    def test_the_accounts_value_is_read_from_the_venue(self):
        tracker = DecisionTracker(starting_cash=1000.0, broker=_ValuedStub(53_210.75))
        assert tracker.refresh_venue_value() == 53_210.75
        assert tracker.snapshot()["venue_value"] == 53_210.75

    def test_syncing_the_ledger_also_primes_the_value(self):
        # One account read at session start, not two: the snapshot already
        # carries the equity.
        broker = _ValuedStub(
            0.0,
            snapshot={"cash": 4321.0, "positions": {"TSLA": 3.0}, "equity": 9876.5},
        )
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)

        assert tracker.sync_from_broker() is True
        assert tracker.snapshot()["venue_value"] == 9876.5
        assert broker.value_reads == 0

    def test_a_fill_updates_the_value_from_the_same_account_read(self):
        broker = _ValuedStub(
            0.0,
            snapshot={"cash": 8985.0, "positions": {"AAPL": 10.0}, "equity": 9990.0},
        )
        broker.report = {"status": "filled", "filled_qty": 10.0, "filled_price": 101.5}
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)

        tracker.record_trade("AAPL", "buy", 10, "entry", "k", "s")

        assert tracker.snapshot()["venue_value"] == 9990.0

    def test_reading_the_value_never_blocks_on_the_network(self):
        # Marked to market from the websocket thread on every streamed trade:
        # an HTTP call there would stall the tape.
        started, release = threading.Event(), threading.Event()

        class _Slow(_ValuedStub):
            def account_value(self):
                started.set()
                release.wait(5)
                return 999.0

        tracker = DecisionTracker(starting_cash=1000.0, broker=_Slow(999.0))

        assert tracker.venue_value() is None  # returns at once, nothing cached
        assert started.wait(2), "the account read should happen off this thread"
        release.set()

        deadline = time.monotonic() + 2
        while tracker.venue_value() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert tracker.venue_value() == 999.0

    def test_a_venue_that_keeps_failing_is_retried_on_the_interval(self, monkeypatch):
        # Not on every streamed trade, which would be thousands of requests a
        # session against an account that is already not answering.
        monkeypatch.setattr("agent_stonks.decisions.VENUE_VALUE_REFRESH_SEC", 3600.0)
        broker = _ValuedStub(None)
        tracker = DecisionTracker(starting_cash=1000.0, broker=broker)

        for _ in range(50):
            assert tracker.venue_value() is None
            time.sleep(0.002)

        assert broker.value_reads == 1

    def test_a_failed_refresh_keeps_the_last_value_the_account_gave(self):
        # Falling back to the local sum would make the number jump to a
        # different quantity, which reads as the portfolio moving.
        broker = _ValuedStub(53_210.75)
        tracker = DecisionTracker(starting_cash=1000.0, broker=broker)
        tracker.refresh_venue_value()

        broker._value = None
        assert tracker.refresh_venue_value() is None
        assert tracker.snapshot()["venue_value"] == 53_210.75


class TestMarkToMarketOnARealAccount:
    def _state(self, tracker, symbol="AAPL", price=50.0):
        state = AppState()
        state.set_symbols([symbol])
        state.sym(symbol).last_price = price
        state.decision_tracker = tracker
        return state

    def test_the_portfolio_is_worth_what_the_account_says(self):
        broker = _ValuedStub(
            0.0,
            snapshot={"cash": 1000.0, "positions": {"AAPL": 10.0}, "equity": 53_210.75},
        )
        tracker = DecisionTracker(starting_cash=1000.0, broker=broker)
        tracker.sync_from_broker()
        state = self._state(tracker)

        # Marking the ledger locally would say 1000 + 10 * 50 = 1500.
        assert state.mark_to_market() == 53_210.75
        assert state.portfolio_value == 53_210.75

    def test_holdings_the_app_does_not_stream_are_not_dropped(self):
        # The local sum silently skips a position it has no price for; the
        # account's own value includes it.
        broker = _ValuedStub(
            0.0,
            snapshot={"cash": 1000.0, "positions": {"NVDA": 40.0}, "equity": 80_000.0},
        )
        tracker = DecisionTracker(starting_cash=1000.0, broker=broker)
        tracker.sync_from_broker()
        state = self._state(tracker)  # streams AAPL only

        assert state.mark_to_market() == 80_000.0

    def test_an_account_that_has_not_answered_keeps_the_last_value(self):
        # 2026-12-15, restarted during an outage: no venue value, and the
        # local sum (cash + unpriced MU) was $213.67 of a $4,014 account.
        tracker = DecisionTracker(starting_cash=1000.0, broker=_ValuedStub(None))
        tracker.cash = 213.67
        tracker.positions = {"MU": 5.0}
        state = self._state(tracker)  # streams AAPL only: MU has no price
        state.agent_equity_history = [{"ts": "2026-12-15T15:44:46+00:00", "value": 4014.42}]

        assert state.mark_to_market() == 4014.42
        assert state.portfolio_value == 4014.42

    def test_no_initial_broker_read_never_shows_the_configured_budget_as_equity(self):
        tracker = DecisionTracker(starting_cash=1000.0, broker=_ValuedStub(None))
        assert self._state(tracker).mark_to_market() is None

    def test_this_process_s_last_value_comes_before_the_restored_curve(self):
        tracker = DecisionTracker(starting_cash=1000.0, broker=_ValuedStub(None))
        state = self._state(tracker)
        state.agent_equity_history = [{"ts": "2026-12-15T15:00:00+00:00", "value": 1.0}]
        state.portfolio_value = 4043.32

        assert state.mark_to_market() == 4043.32

    def test_a_held_symbol_with_no_price_keeps_the_last_value(self):
        tracker = DecisionTracker(starting_cash=1000.0, broker=PaperBroker())
        tracker.cash = 500.0
        tracker.positions = {"AAPL": 10.0, "MU": 5.0}
        state = self._state(tracker, price=50.0)
        state.portfolio_value = 4_000.0

        assert state.mark_to_market() == 4_000.0

    def test_with_nothing_known_an_unpriced_holding_is_no_value_not_the_cash(self):
        tracker = DecisionTracker(starting_cash=1000.0, broker=PaperBroker())
        tracker.cash = 500.0
        tracker.positions = {"MU": 5.0}
        state = self._state(tracker)

        assert state.mark_to_market() is None

    def test_local_simulation_still_marks_the_ledger_itself(self):
        tracker = DecisionTracker(starting_cash=1000.0, broker=PaperBroker())
        tracker.cash = 500.0
        tracker.positions = {"AAPL": 10.0}
        state = self._state(tracker, price=50.0)

        assert state.mark_to_market() == 1000.0

