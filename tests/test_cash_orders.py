"""Safety tests for the last step before a broker submission. All orders mocked."""
import threading

import pytest
import requests

from agent_stonks.broker import AlpacaBroker
from agent_stonks.decisions import DecisionTracker
from agent_stonks.trading_rest import TradingCredentials

PAPER = TradingCredentials("test", "test")
URL = PAPER.base_url + "/v2"


def broker():
    b = AlpacaBroker(PAPER, fill_timeout_sec=0, sleep=lambda _: None)
    b.get_current_price = lambda *args: 100
    return b


@pytest.fixture
def market(requests_mock, monkeypatch):
    monkeypatch.setattr("agent_stonks.broker.LIMIT_CANCEL_WAIT_SEC", 0)
    state = {"cash": "1000", "buying_power": "4000", "id": "paper-id", "equity": "1000"}
    requests_mock.get(URL + "/account", json=lambda request, context: state)
    requests_mock.get(URL + "/positions", json=[])
    requests_mock.get(URL + "/orders", json=[])
    for symbol in ("MU", "AMD"):
        requests_mock.get(URL + "/assets/" + symbol, json={"fractionable": True})
    return state


def buy(symbol="MU", qty=20, limit=None):
    return DecisionTracker(broker=broker()).record_trade(
        symbol, "buy", qty, "entry", "k", "s", limit_price=limit
    )


def accept(mock, filled=1, price=100):
    post = mock.post(URL + "/orders", json={"id": "o1"})
    mock.get(URL + "/orders/o1", json={
        "status": "filled", "filled_qty": str(filled), "filled_avg_price": str(price)
    })
    return post


@pytest.mark.parametrize("cash", ["-100", "0", "99.99", "nan"])
def test_margin_does_not_fund_a_buy(market, requests_mock, cash):
    market["cash"] = cash
    post = accept(requests_mock)
    assert buy().status == "rejected"
    assert not post.called


@pytest.mark.parametrize(("price", "qty"), [(None, 10), (120, 8), (90, 11)])
def test_cash_ceiling_is_enforced_at_the_executable_limit(market, requests_mock, price, qty):
    post = accept(requests_mock, qty, price or 100)
    assert buy(limit=price).status == "filled"
    body = post.last_request.json()
    assert body["qty"] == str(qty)
    assert body["type"] == "limit" and float(body["limit_price"]) == (price or 100)
    assert float(body["limit_price"]) * qty <= float(market["cash"])


@pytest.mark.parametrize("path", ["account", "orders", "positions"])
def test_missing_preflight_data_does_not_submit(market, requests_mock, path):
    requests_mock.get(URL + "/" + path, exc=requests.ReadTimeout)
    post = accept(requests_mock)
    assert buy().status == "rejected"
    assert not post.called


def test_reserves_remaining_limit_quantity_and_ignores_pending_sale(market, requests_mock):
    requests_mock.get(URL + "/orders", json=[
        {"symbol": "AMD", "side": "buy", "type": "limit", "qty": "10",
         "limit_price": "80", "filled_qty": "3", "status": "partially_filled"},
        {"symbol": "MU", "side": "sell", "qty": "50"},
    ])
    post = accept(requests_mock, 4)
    assert buy("AMD").status != "filled"
    assert buy().filled_quantity == 4
    assert post.call_count == 1 and post.last_request.json()["qty"] == "4"


@pytest.mark.parametrize("orders", [
    [{"side": "buy", "symbol": "AMD", "type": "market", "qty": "1"}],
    [{"side": "buy", "symbol": "AMD", "type": "limit", "qty": "1", "limit_price": "NaN"}],
    [{"side": "buy", "symbol": "AMD", "type": "limit", "qty": "1", "limit_price": "10"}] * 500,
    None,
])
def test_unknown_or_incomplete_reservation_stops_buys(market, requests_mock, orders):
    requests_mock.get(URL + "/orders", json=orders)
    post = accept(requests_mock)
    assert buy().status == "rejected"
    assert not post.called


def test_lost_submission_reply_is_recovered_by_reference_across_trackers(market, requests_mock):
    post = requests_mock.post(URL + "/orders", exc=requests.ReadTimeout)
    first = buy(qty=2)
    assert first.status == "pending" and not first.limit_missed
    ref = post.last_request.json()["client_order_id"]
    assert first.order_ref == ref
    lookup = requests_mock.get(URL + "/orders:by_client_order_id", [
        {"status_code": 404, "json": {}},
        {"json": {"status": "new", "filled_qty": "0"}},
        {"json": {"status": "filled", "filled_qty": "2", "filled_avg_price": "100"}},
    ])
    # Empty open-orders list alone cannot disprove a submitted buy.
    assert buy().status != "filled"
    assert buy("AMD").status != "filled"
    market["cash"] = "800"
    requests_mock.get(URL + "/positions", json=[{"symbol": "MU", "qty": "2"}])
    assert buy().status != "filled"
    assert buy().status != "filled"
    assert post.call_count == 1
    assert lookup.last_request.qs["client_order_id"] == [ref]


def test_unconfirmed_cancel_stays_pending_until_broker_confirms_zero_fill(market, requests_mock):
    post = requests_mock.post(URL + "/orders", json={"id": "o1"})
    requests_mock.get(URL + "/orders/o1", json={"status": "new", "filled_qty": "0"})
    requests_mock.delete(URL + "/orders/o1", exc=requests.ReadTimeout)
    first = buy()
    assert first.status == "pending" and not first.limit_missed
    requests_mock.get(URL + "/orders:by_client_order_id", json={"status": "pending_cancel", "filled_qty": "0"})
    buy()
    assert post.call_count == 1
    requests_mock.get(URL + "/orders:by_client_order_id", json={"status": "canceled", "filled_qty": "0"})
    next_post = accept(requests_mock)
    assert buy(qty=1).status == "filled"
    assert next_post.call_count == 1


def test_stale_balance_cannot_be_spent_twice(market, requests_mock):
    post = accept(requests_mock, 10)
    assert buy().filled_quantity == 10
    assert buy("AMD").status != "filled"
    assert post.call_count == 1


def test_concurrent_sessions_cannot_spend_the_same_balance(market, requests_mock):
    sent, release = threading.Event(), threading.Event()

    def slow_submit(request, context):
        sent.set()
        release.wait(3)
        return {"id": "o1"}

    post = requests_mock.post(URL + "/orders", json=slow_submit)
    requests_mock.get(URL + "/orders/o1", json={"status": "filled", "filled_qty": "10", "filled_avg_price": "100"})
    thread = threading.Thread(target=buy)
    thread.start()
    try:
        assert sent.wait(2)
        assert broker().submit_order("AMD", "buy", 1, 100)["status"] == "rejected"
    finally:
        release.set()
        thread.join(4)
    assert post.call_count == 1


@pytest.mark.parametrize("filled", ["1", "2"])
def test_timeout_fill_during_cancel_protects_the_entry_until_exit(market, requests_mock, filled):
    post = requests_mock.post(URL + "/orders", json={"id": "o1"})
    requests_mock.get(URL + "/orders/o1", [
        {"json": {"status": "new", "filled_qty": "0"}},
        {"json": {"status": "filled" if filled == "2" else "canceled",
                  "filled_qty": filled, "filled_avg_price": "100"}},
    ])
    requests_mock.delete(URL + "/orders/o1", status_code=204)
    assert buy(qty=2).filled_quantity == float(filled)
    # Balance and position can both lag behind the fill.
    assert buy(qty=2).status != "filled"
    assert post.call_count == 1
    market["cash"] = str(1000 - 100 * int(filled))
    requests_mock.get(URL + "/positions", json=[{"symbol": "MU", "qty": filled}])
    tracker = DecisionTracker(broker=broker())
    assert tracker.sync_from_broker()
    # A confirmed exit frees the symbol and the proceeds are now in cash.
    requests_mock.get(URL + "/positions", json=[])
    market["cash"] = "1100"
    post = accept(requests_mock, 11)
    assert buy().filled_quantity == 11
    assert post.last_request.json()["qty"] == "11"


def test_stale_cash_is_reduced_after_each_fill(market, requests_mock):
    accept(requests_mock, 3)
    assert buy(qty=3).filled_quantity == 3
    post = accept(requests_mock, 7)
    assert buy("AMD").filled_quantity == 7
    assert post.last_request.json()["qty"] == "7"
    assert buy().status == "rejected"
    assert post.call_count == 1


def test_partial_fill_with_uncertain_cancel_cannot_be_retried(market, requests_mock):
    post = requests_mock.post(URL + "/orders", json={"id": "o1"})
    requests_mock.get(URL + "/orders/o1", json={
        "status": "partially_filled", "filled_qty": "2", "filled_avg_price": "99"
    })
    requests_mock.delete(URL + "/orders/o1", exc=requests.ReadTimeout)
    first = buy()
    assert first.filled_quantity == 2 and not first.limit_missed
    requests_mock.get(URL + "/orders:by_client_order_id", json={"status": "canceled", "filled_qty": "0"})
    buy()
    assert post.call_count == 1


def test_account_switch_does_not_reuse_a_pending_order(market, requests_mock):
    requests_mock.post(URL + "/orders", exc=requests.ReadTimeout)
    assert buy().status == "pending"
    market["id"] = "second-account"
    post = accept(requests_mock, 1)
    assert buy(qty=1).status == "filled"
    assert post.call_count == 1


def test_live_buy_leaves_room_for_fees(requests_mock):
    creds = TradingCredentials("test", "test", live=True)
    url = creds.base_url + "/v2"
    requests_mock.get(url + "/account", json={
        "cash": "1000", "equity": "2000", "buying_power": "4000", "id": "test-live"
    })
    requests_mock.get(url + "/positions", json=[])
    requests_mock.get(url + "/orders", json=[])
    live = AlpacaBroker(creds)
    assert live.max_quantity("MU", "buy", 100) == 9
    requests_mock.post(url + "/orders", json={"id": "test"})
    requests_mock.get(url + "/orders/test", json={
        "status": "filled", "filled_qty": "1", "filled_avg_price": "100",
    })
    assert live.submit_order("MU", "buy", 1, 100)["status"] == "filled"
    requests_mock.get(url + "/account", json={
        "cash": "900", "equity": "2000", "buying_power": "4000", "id": "test-live"
    })
    # The trade's cost is reflected but the day's CAT fees are still to post.
    assert live.max_quantity("AMD", "buy", 899.99) == 0
    assert live.max_quantity("AMD", "buy", 899.98) == 1


def test_replay_delayed_amd_and_two_mu_signals(market, requests_mock):
    market.update(cash="87025.09", buying_power="348100.36")
    tracker = DecisionTracker(broker=broker())
    quotes = iter([473.77, 735.32, 736.02])
    tracker.broker.get_current_price = lambda *args: next(quotes)
    post = requests_mock.post(URL + "/orders", json={"id": "amd"})
    requests_mock.get(URL + "/orders/amd", json={"status": "new", "filled_qty": "0"})
    requests_mock.delete(URL + "/orders/amd", exc=requests.ReadTimeout)
    assert tracker.record_trade("AMD", "buy", 174, "entry", "k", "s").status == "pending"
    requests_mock.get(URL + "/orders:by_client_order_id", [
        {"json": {"status": "pending_cancel", "filled_qty": "0"}},
        {"json": {"status": "filled", "filled_qty": "174", "filled_avg_price": "473.77"}},
    ])
    assert tracker.record_trade("MU", "buy", 112, "entry", "k", "s").status == "rejected"
    assert post.call_count == 1
    # The next cash read is still the pre-AMD amount. Only six MU shares fit.
    mu = accept(requests_mock, 6, 736.02)
    decision = tracker.record_trade("MU", "buy", 112, "entry", "k", "s")
    assert decision.filled_quantity == 6 and mu.call_count == 1
    assert mu.last_request.json()["qty"] == "6"
    assert 174 * 473.77 + 6 * 736.02 <= float(market["cash"])


def test_cancel_cannot_erase_a_previously_observed_fill(market, requests_mock):
    post = requests_mock.post(URL + "/orders", json={"id": "o1"})
    requests_mock.get(URL + "/orders/o1", [
        {"json": {"status": "partially_filled", "filled_qty": "2", "filled_avg_price": "99"}},
        {"json": {"status": "canceled", "filled_qty": "0"}},
    ])
    requests_mock.delete(URL + "/orders/o1", status_code=204)
    first = buy()
    assert first.filled_quantity == 2 and not first.limit_missed
    requests_mock.get(URL + "/orders:by_client_order_id", json={"status": "canceled", "filled_qty": "0"})
    buy()
    assert post.call_count == 1


def test_failure_to_persist_order_reference_prevents_submission(market, requests_mock, monkeypatch):
    def disk_full(*args):
        raise OSError("disk full")
    monkeypatch.setattr("agent_stonks.cash_orders._save", disk_full)
    post = accept(requests_mock)
    assert buy().status == "rejected"
    assert not post.called
