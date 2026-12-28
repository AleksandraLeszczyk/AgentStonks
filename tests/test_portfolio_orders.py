"""Broker order snapshots, the cash-only budget and the Portfolio display."""
from decimal import Decimal

import pytest
import requests
from streamlit.testing.v1 import AppTest

from agent_stonks import cash_orders, ui
from agent_stonks.broker import AlpacaBroker
from agent_stonks.decisions import DecisionTracker
from agent_stonks.state import AppState
from agent_stonks.trading_rest import TradingCredentials

PAPER = TradingCredentials("test", "test")
URL = PAPER.base_url + "/v2"


@pytest.fixture
def account(requests_mock, monkeypatch):
    state = AppState()
    state.trading_mode = "alpaca_paper"
    state.decision_tracker = DecisionTracker(broker=AlpacaBroker(PAPER))
    monkeypatch.setattr(ui, "_get_state", lambda: state)
    account = {"id": "paper", "cash": "1000", "equity": "1000", "buying_power": "4000"}
    requests_mock.get(URL + "/account", json=lambda request, context: account)
    requests_mock.get(URL + "/positions", json=[])
    requests_mock.get(URL + "/orders", json=[])
    return state.decision_tracker, account


def panel():
    app = AppTest.from_string("from agent_stonks.ui import _holdings_panel\n_holdings_panel()").run()
    assert not app.exception
    return app


def metrics(app):
    return {m.label: m.value for m in app.metric}


def working(**changes):
    return {
        "id": "123", "client_order_id": "manual", "symbol": "MU", "side": "buy",
        "type": "limit", "status": "partially_filled", "qty": "10", "filled_qty": "3",
        "limit_price": "80", **changes,
    }


def test_portfolio_lists_all_orders_even_with_no_holdings(account, requests_mock):
    tracker, _ = account
    orders = requests_mock.get(URL + "/orders", json=[
        working(), working(id="124", symbol="AMD", side="sell", type="market",
                           status="pending_cancel", limit_price=None, qty="2", filled_qty="0"),
    ])
    assert tracker.sync_from_broker()
    app = panel()
    assert orders.call_count == 1
    assert orders.last_request.qs["status"] == ["open"]
    values = metrics(app)
    assert values["Alpaca paper cash"] == "$1,000.00"
    assert values["Pending orders"] == "2"
    assert values["Reserved for buys"] == "$560.00"
    assert values["Available for new buys"] == "$440.00"
    table = app.dataframe[0].value
    assert table["Symbol"].tolist() == ["MU", "AMD"]
    assert table["Side"].tolist() == ["Buy", "Sell"]
    assert table["Filled"].tolist() == [3, 0]
    assert table["Remaining"].tolist() == [7, 2]
    assert table["Reserved"].tolist() == [560, 0]
    assert table["Status"].tolist() == ["partially_filled", "pending_cancel"]
    assert not any(r.method != "GET" for r in requests_mock.request_history)
    assert tracker.broker.max_quantity("AAPL", "buy", 10) == 44
    requests_mock.get(URL + "/orders", json=[])
    tracker.sync_from_broker()
    app.run()
    assert metrics(app)["Pending orders"] == "0"
    assert metrics(app)["Available for new buys"] == "$1,000.00"
    assert not app.dataframe


@pytest.mark.parametrize(("changes", "expected"), [
    ({"cash": "-150"}, "$0.00"),
    ({"buying_power": "250"}, "$250.00"),
    ({"account_blocked": True}, "$0.00"),
    ({"cash": "200"}, "$0.00"),
    ({"cash": "1000"}, "$440.00"),
])
def test_available_cash_uses_the_buy_sizing_rules(account, requests_mock, changes, expected):
    tracker, balances = account
    balances.update(changes)
    requests_mock.get(URL + "/orders", json=[working()])
    tracker.sync_from_broker()
    assert metrics(panel())["Available for new buys"] == expected
    assert tracker.broker.max_quantity("AMD", "buy", 1) == int(expected[1:-3])


def test_unknown_buy_cost_keeps_orders_visible_and_blocks_buys(account, requests_mock):
    tracker, _ = account
    requests_mock.get(URL + "/orders", json=[working(type="market", limit_price=None)])
    tracker.sync_from_broker()
    app = panel()
    assert metrics(app)["Reserved for buys"] == "—"
    assert metrics(app)["Available for new buys"] == "$0.00"
    assert app.warning and app.dataframe[0].value.loc[0, "Symbol"] == "MU"


def test_failed_order_read_is_never_an_empty_book_or_spendable_cash(account, requests_mock):
    tracker, _ = account
    tracker.sync_from_broker()
    requests_mock.get(URL + "/orders", exc=requests.ReadTimeout)
    assert tracker.sync_from_broker()
    app = panel()
    assert metrics(app)["Alpaca paper cash"] == "$1,000.00"
    assert metrics(app)["Pending orders"] == metrics(app)["Available for new buys"] == "—"
    assert app.warning
    requests_mock.get(URL + "/orders", json=[])
    tracker.sync_from_broker()
    requests_mock.get(URL + "/account", status_code=503)
    assert not tracker.sync_from_broker()
    app.run()
    assert metrics(app)["Available for new buys"] == "—"


def test_timeout_shown_once_and_rechecked_without_submitting_or_releasing(account, requests_mock):
    tracker, _ = account
    post = requests_mock.post(URL + "/orders", exc=requests.ReadTimeout)
    ref = tracker.broker.submit_order("MU", "buy", 10, 80)["order_ref"]
    requests_mock.get(URL + "/orders", json=[working(client_order_id=ref)])
    tracker.sync_from_broker()
    app = panel()
    assert metrics(app)["Pending orders"] == "1"
    assert metrics(app)["Reserved for buys"] == "$560.00"
    assert metrics(app)["Available for new buys"] == "$0.00"
    assert any(ref in w.value for w in app.warning)
    assert tracker.broker.max_quantity("AMD", "buy", 100) == 0
    path, = cash_orders.ORDER_DIR.glob("*.json")
    original = path.read_bytes()
    requests_mock.get(URL + "/orders", json=[])
    requests_mock.get(URL + "/orders:by_client_order_id", status_code=404, json={})
    tracker.sync_from_broker()
    app.run()
    assert metrics(app)["Available for new buys"] == "$0.00"
    assert any(ref in w.value for w in app.warning)
    requests_mock.get(URL + "/orders:by_client_order_id", json={"status": "canceled", "filled_qty": "0"})
    tracker.sync_from_broker()
    app.run()
    assert metrics(app)["Available for new buys"] == "$1,000.00"
    assert path.read_bytes() == original and post.call_count == 1
    assert all(r.method == "GET" for r in requests_mock.request_history
               if r is not post.last_request)


def test_lagging_balance_and_app_pause_are_reflected(account, requests_mock):
    tracker, _ = account
    requests_mock.post(URL + "/orders", json={"id": "o"})
    requests_mock.get(URL + "/orders/o", json={
        "status": "filled", "filled_qty": "3", "filled_avg_price": "100"
    })
    tracker.broker.submit_order("MU", "buy", 3, 100)
    tracker.sync_from_broker()
    app = panel()
    assert metrics(app)["Reserved for buys"] == "$0.00"
    assert metrics(app)["Available for new buys"] == "$700.00"
    assert any("$300.00" in c.value for c in app.caption)
    tracker.halt_buys("Paused for testing")
    app.run()
    assert metrics(app)["Available for new buys"] == "$0.00"
    assert any("Paused for testing" in w.value for w in app.warning)


def test_live_fee_is_in_both_reservation_and_execution(account, requests_mock):
    creds = TradingCredentials("test", "test", True)
    url = creds.base_url + "/v2"
    requests_mock.get(url + "/orders", json=[working()])
    requests_mock.get(url + "/account", json=account[1])
    requests_mock.get(url + "/positions", json=[])
    tracker = DecisionTracker(broker=AlpacaBroker(creds))
    tracker.sync_from_broker()
    budget = tracker.snapshot()["venue_account"]["order_budget"]
    assert budget["reserved"] == Decimal("560.01")
    assert budget["available"] == Decimal("439.99")
    assert tracker.broker.max_quantity("AMD", "buy", 110) == 3
