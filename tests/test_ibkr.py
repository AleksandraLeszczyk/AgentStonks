"""Interactive Brokers order routing: reading TWS's account values, the TWS
API client, IbkrBroker, the ledger's IBKR fills, and choosing the venue.

Nothing here reaches a real TWS / IB Gateway: tests/conftest.py refuses to make
the real `ib_async.IB`, and every client below is given `FakeIB`, which plays a
gateway on the client's own event loop. The data objects (Trade, Fill,
AccountValue, ...) are ib_async's own, so the readers are tested against the
shapes the library really produces.
"""
from __future__ import annotations

import asyncio
import itertools
import threading
from datetime import datetime, timezone

import pytest
from ib_async import (
    AccountValue,
    CommissionReport,
    Execution,
    Fill,
    Option,
    OrderStatus,
    PortfolioItem,
    Position,
    Stock,
    Trade,
    TradeLogEntry,
)
from ib_async.order import Order

from agent_stonks import ibkr_trading, trading_mode
from agent_stonks.broker import IbkrBroker, PaperBroker
from agent_stonks.decisions import DecisionTracker
from agent_stonks.ibkr_trading import (
    CashReconciler,
    IbkrClient,
    IbkrConnection,
    IbkrError,
    account_figures,
    stock_positions,
    trade_report,
)

PAPER_ACCT = "DU1234567"
LIVE_ACCT = "U7654321"


# --- ib_async objects -------------------------------------------------------------


def _values(account=PAPER_ACCT, cash=10_000.0, equity=12_000.0, bp=40_000.0, base="USD", usd_rate=None):
    rows = [
        AccountValue(account, "AccountType", "INDIVIDUAL", "", ""),
        AccountValue(account, "TotalCashValue", str(cash), base, ""),
        AccountValue(account, "NetLiquidation", str(equity), base, ""),
        AccountValue(account, "BuyingPower", str(bp), base, ""),
        AccountValue(account, "CashBalance", str(cash), "BASE", ""),
        AccountValue(account, "ExchangeRate", "1.00", base, ""),
    ]
    if usd_rate is not None:
        rows.append(AccountValue(account, "ExchangeRate", str(usd_rate), "USD", ""))
    return rows


def _trade(action="BUY", qty=10, status="Submitted", order_id=7):
    order = Order(orderId=order_id, action=action, totalQuantity=qty, orderType="MKT")
    return Trade(Stock("AAPL", "SMART", "USD"), order, OrderStatus(orderId=order_id, status=status), [], [])


_exec_ids = itertools.count(1)


def _add_fill(trade, shares, price, account=PAPER_ACCT, commission=None):
    execution = Execution(
        execId=f"e{next(_exec_ids)}", acctNumber=account, shares=shares, price=price,
        side="BOT" if trade.order.action == "BUY" else "SLD", orderId=trade.order.orderId,
    )
    fill = Fill(trade.contract, execution, CommissionReport(), datetime.now(timezone.utc))
    trade.fills.append(fill)
    filled = sum(f.execution.shares for f in trade.fills)
    trade.orderStatus.filled = filled
    trade.orderStatus.remaining = trade.order.totalQuantity - filled
    trade.orderStatus.avgFillPrice = price
    if commission is not None:
        fill.commissionReport.execId = execution.execId
        fill.commissionReport.commission = commission
        fill.commissionReport.currency = "USD"
    return fill


class TestReaders:
    def test_usd_account_figures(self):
        f = account_figures(_values(), PAPER_ACCT)
        assert (f["cash"], f["equity"], f["buying_power"]) == (10_000.0, 12_000.0, 40_000.0)
        assert f["currency"] == "USD" and f["account_type"] == "INDIVIDUAL"

    def test_a_euro_account_is_converted_to_dollars(self):
        # 1 USD = 0.8 EUR: 8000 EUR of cash is 10000 USD.
        f = account_figures(
            _values(cash=8_000.0, equity=9_600.0, bp=32_000.0, base="EUR", usd_rate=0.8),
            PAPER_ACCT,
        )
        assert f["cash"] == pytest.approx(10_000.0)
        assert f["equity"] == pytest.approx(12_000.0)
        assert f["buying_power"] == pytest.approx(40_000.0)
        assert f["currency"] == "EUR"

    def test_a_euro_account_without_a_dollar_rate_is_an_error_not_a_guess(self):
        with pytest.raises(IbkrError, match="USD exchange rate"):
            account_figures(_values(base="EUR"), PAPER_ACCT)

    def test_cash_translated_into_dollars_cannot_fund_a_us_stock_buy(self):
        balances = _values() + [AccountValue(PAPER_ACCT, "CashBalance", "9000", "EUR", "")]
        assert account_figures(balances, PAPER_ACCT)["usd_cash"] == 0
        balances.append(AccountValue(PAPER_ACCT, "CashBalance", "700", "USD", ""))
        balances.append(AccountValue(PAPER_ACCT, "SettledCash", "600", "USD", ""))
        assert account_figures(balances, PAPER_ACCT)["usd_cash"] == 600

    def test_no_values_yet_is_an_error(self):
        with pytest.raises(IbkrError, match="no TotalCashValue"):
            account_figures([], PAPER_ACCT)

    def test_other_accounts_are_ignored(self):
        rows = _values(account="DU999", cash=1.0) + _values()
        assert account_figures(rows, PAPER_ACCT)["cash"] == 10_000.0

    def test_only_us_dollar_stocks_are_positions(self):
        positions = [
            Position(PAPER_ACCT, Stock("AAPL", "SMART", "USD"), 10, 150.0),
            Position(PAPER_ACCT, Stock("BRK B", "SMART", "USD"), 3, 400.0),
            # An AAPL option counted as AAPL shares would be sold as shares.
            Position(PAPER_ACCT, Option("AAPL", "20261218", 200, "C", "SMART"), 2, 5.0),
            Position(PAPER_ACCT, Stock("SAP", "SMART", "EUR"), 5, 120.0),
            Position("DU999", Stock("MSFT", "SMART", "USD"), 7, 300.0),
            Position(PAPER_ACCT, Stock("TSLA", "SMART", "USD"), 0, 0.0),
        ]
        assert stock_positions(positions, PAPER_ACCT) == {"AAPL": 10.0, "BRK.B": 3.0}

    def test_paper_accounts_are_told_by_their_id(self):
        assert ibkr_trading.is_paper_account("DU1234567")
        assert ibkr_trading.is_paper_account("df111")
        assert not ibkr_trading.is_paper_account("U7654321")
        assert not ibkr_trading.is_paper_account("")

    def test_share_classes_are_spelled_ibkrs_way(self):
        assert ibkr_trading.ib_symbol("brk.b") == "BRK B"
        assert ibkr_trading.app_symbol("BRK B") == "BRK.B"


class TestTradeReport:
    def test_filled_with_its_commission(self):
        trade = _trade(status="Filled")
        _add_fill(trade, 4, 100.0, commission=1.0)
        _add_fill(trade, 6, 101.0, commission=1.05)
        report = trade_report(trade)
        assert report["filled"] == 10 and report["done"]
        assert report["avg_fill_price"] == pytest.approx(100.6)
        assert report["commission"] == pytest.approx(2.05)
        assert report["commission_complete"]

    def test_a_commission_not_in_yet_is_said(self):
        trade = _trade(status="Filled")
        _add_fill(trade, 10, 100.0)
        report = trade_report(trade)
        assert report["commission"] == 0.0 and not report["commission_complete"]

    def test_a_fill_reported_before_its_executions_uses_the_status(self):
        trade = _trade(status="Filled")
        trade.orderStatus.filled = 10
        trade.orderStatus.avgFillPrice = 99.5
        report = trade_report(trade)
        assert report["filled"] == 10 and report["avg_fill_price"] == 99.5
        assert not report["commission_complete"]

    def test_a_rejection_carries_ibkrs_reason(self):
        trade = _trade(status="Cancelled")
        trade.log.append(TradeLogEntry(
            datetime.now(timezone.utc), "Cancelled",
            "Error 201, reqId 7: Order rejected - reason: insufficient funds, contract: Stock(...)",
            201,
        ))
        report = trade_report(trade)
        assert report["message"] == "IBKR error 201: Order rejected - reason: insufficient funds"
        assert report["filled"] == 0 and report["done"]


class TestCashReconciler:
    def test_a_fill_counts_until_the_reported_cash_moves(self):
        r = CashReconciler()
        r.on_reported_cash(10_000.0)
        r.on_fill("e1", -1_000.0)
        r.on_commission("e1", 1.0)
        assert r.adjustment() == pytest.approx(-1_001.0)
        # The same number again is a periodic resend, not the fill landing.
        r.on_reported_cash(10_000.0)
        assert r.adjustment() == pytest.approx(-1_001.0)
        r.on_reported_cash(8_999.0)
        assert r.adjustment() == 0.0

    def test_a_pending_fill_expires(self):
        now = [0.0]
        r = CashReconciler(max_age_sec=240, clock=lambda: now[0])
        r.on_reported_cash(10_000.0)
        r.on_fill("e1", -1_000.0)
        now[0] = 239.0
        assert r.adjustment() == -1_000.0
        now[0] = 240.0
        assert r.adjustment() == 0.0

    def test_a_commission_for_no_pending_fill_is_ignored(self):
        r = CashReconciler()
        r.on_commission("nope", 1.0)
        assert r.adjustment() == 0.0


# --- a gateway, played on the client's loop ------------------------------------------


class FakeEvent:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self

    def disconnect(self, handler):
        self.handlers.remove(handler)

    def emit(self, *args):
        for handler in list(self.handlers):
            handler(*args)


class FakeGateway:
    """What a TWS login looks like from the API: which ports answer, which
    client ids are taken, the accounts, their values and positions, and what
    happens to an order (`on_place`, run on the client's loop)."""

    def __init__(self, accounts=(PAPER_ACCT,), ports=(4002,), busy_ids=()):
        self.accounts = list(accounts)
        self.ports = set(ports)
        self.busy_ids = set(busy_ids)
        self.values = _values(account=self.accounts[0])
        self.positions = []
        self.unknown = set()
        self.attempts = []
        self.placed = []
        self.cancelled = []
        # Orders TWS hands back to a new connection on the same client id.
        self.open_trades = []
        self.ibs = []
        self.on_place = lambda ib, trade: None
        self.on_cancel = lambda ib, trade: _set_status(trade, "Cancelled")
        self._ids = itertools.count(1)


def _set_status(trade, status):
    trade.orderStatus.status = status


class FakeIB:
    def __init__(self, gw: FakeGateway):
        self.gw = gw
        self.connected = False
        self.accountValueEvent = FakeEvent()
        self.execDetailsEvent = FakeEvent()
        self.commissionReportEvent = FakeEvent()
        self.disconnectedEvent = FakeEvent()
        gw.ibs.append(self)

    async def connectAsync(self, host, port, clientId, timeout, account, readonly=False):
        self.readonly = readonly
        self.gw.attempts.append((port, clientId))
        if port not in self.gw.ports:
            raise ConnectionRefusedError(61, "refused")
        if clientId in self.gw.busy_ids:
            raise TimeoutError()
        self.connected = True

    def isConnected(self):
        return self.connected

    def disconnect(self):
        self.connected = False

    def managedAccounts(self):
        return list(self.gw.accounts)

    def accountValues(self, account=""):
        return [v for v in self.gw.values if not account or v.account == account]

    def positions(self, account=""):
        return [p for p in self.gw.positions if not account or p.account == account]

    def portfolio(self, account=""):
        return getattr(self.gw, "portfolio", [])

    def openTrades(self):
        return list(self.gw.open_trades)

    async def reqAllOpenOrdersAsync(self):
        return self.gw.open_trades

    async def reqCompletedOrdersAsync(self, apiOnly):
        return getattr(self.gw, "completed_trades", [])

    async def qualifyContractsAsync(self, *contracts):
        out = []
        for c in contracts:
            if c.symbol in self.gw.unknown:
                out.append(None)
            else:
                c.conId = 1000 + len(c.symbol)
                out.append(c)
        return out

    def placeOrder(self, contract, order):
        order.orderId = next(self.gw._ids)
        trade = Trade(contract, order, OrderStatus(orderId=order.orderId, status="PreSubmitted"), [], [])
        self.gw.placed.append(trade)
        self.gw.on_place(self, trade)
        return trade

    def cancelOrder(self, order):
        self.gw.cancelled.append(order.orderId)
        trade = next(
            (t for t in self.gw.placed + self.gw.open_trades if t.order.orderId == order.orderId),
            None,
        )
        if trade is not None:
            self.gw.on_cancel(self, trade)
        return trade

    # what the gateway pushes
    def fill(self, trade, shares, price, commission=None, status="Filled"):
        fill = _add_fill(trade, shares, price, account=self.gw.accounts[0])
        trade.orderStatus.status = status
        self.execDetailsEvent.emit(trade, fill)
        if commission is not None:
            fill.commissionReport.execId = fill.execution.execId
            fill.commissionReport.commission = commission
            self.commissionReportEvent.emit(trade, fill, fill.commissionReport)

    def push_cash(self, cash):
        account = self.gw.accounts[0]
        self.gw.values = [
            AccountValue(v.account, v.tag, str(cash), v.currency, v.modelCode)
            if v.tag == "TotalCashValue" and v.account == account else v
            for v in self.gw.values
        ]
        self.accountValueEvent.emit(AccountValue(account, "TotalCashValue", str(cash), "USD", ""))


def _later(delay, fn, *args):
    """Run `fn` on the client's loop `delay` seconds from now (inside on_place)."""
    asyncio.get_running_loop().call_later(delay, fn, *args)


def _client(gw, **conn_kwargs) -> IbkrClient:
    conn = IbkrConnection(**{"ports": (4002, 7497), **conn_kwargs})
    client = IbkrClient(
        conn, ib_factory=lambda: FakeIB(gw), connect_timeout=1.0,
        request_timeout=2.0, commission_wait=0.3,
    )
    ibkr_trading._clients[client.key] = client  # closed by conftest
    return client


class TestIbkrClient:
    def test_read_only_portfolio_orders_match_gateway_and_buy_reserve(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        from agent_stonks import ui
        from agent_stonks.state import AppState

        gw = FakeGateway()
        gw.values = _values(cash=1_000)
        gw.values.append(AccountValue(PAPER_ACCT, "CashBalance", "800", "USD", ""))
        buy = _trade(qty=10)
        buy.order.account = PAPER_ACCT
        buy.order.orderType = "LMT"
        buy.order.orderRef = "agentstonks-123"
        buy.order.lmtPrice = 80
        buy.order.permId = 123
        _add_fill(buy, 3, 79)
        sale = _trade("SELL", qty=5, order_id=8, status="PendingCancel")
        sale.order.account = PAPER_ACCT
        sale.contract.symbol = "BRK B"
        other = _trade(order_id=9)
        other.order.account = LIVE_ACCT
        gw.open_trades = [buy, sale, other]
        state = AppState()
        state.trading_mode = "ibkr_paper"
        display = IbkrBroker(_client(gw, readonly=True))
        state.decision_tracker = DecisionTracker(broker=display)
        assert state.decision_tracker.sync_from_broker()
        monkeypatch.setattr(ui, "_get_state", lambda: state)
        app = AppTest.from_string("from agent_stonks.ui import _holdings_panel\n_holdings_panel()").run()
        assert not app.exception
        metrics = {m.label: m.value for m in app.metric}
        assert metrics["IBKR paper cash"] == "$1,000.00"
        assert metrics["Pending orders"] == "2"
        assert metrics["Reserved for buys"] == "$561.07"
        assert metrics["Available for new buys"] == "$238.93"
        table = app.dataframe[0].value
        assert table["Symbol"].tolist() == ["AAPL", "BRK.B"]
        assert table["Reserved"].tolist() == [561.07, 0]
        assert table["Remaining"].tolist() == [7, 5]
        assert table["Order ID"].tolist() == ["123", "8"]
        assert table["Status"].tolist() == ["Submitted", "PendingCancel"]
        assert display.max_quantity("AMD", "buy", 100) == 2
        assert not gw.placed and not gw.cancelled

    def test_cash_after_other_clients_working_buys_and_fees(self):
        gw = FakeGateway()
        gw.values = _values(cash=1_000)
        order = _trade(qty=10)
        order.order.account = PAPER_ACCT
        order.order.orderType = "LMT"
        order.order.lmtPrice = 80.0
        _add_fill(order, 3, 79)
        other = _trade()
        other.order.account = LIVE_ACCT
        sale = _trade("SELL")
        sale.order.account = PAPER_ACCT
        gw.open_trades = [order, other, sale]
        broker = IbkrBroker(_client(gw))
        assert broker.max_quantity("AAPL", "buy", 100) == 0
        assert broker.max_quantity("AMD", "buy", 100) == 4
        order.order.orderType = "MKT"
        assert broker.max_quantity("AMD", "buy", 100) == 0
        gw.open_trades.clear()
        gw.values.append(AccountValue(PAPER_ACCT, "CashBalance", "300", "USD", ""))
        assert broker.max_quantity("AMD", "buy", 100) == 2

    def test_ambiguous_submission_reconciles_by_account_and_reference_after_reconnect(self):
        gw = FakeGateway()
        def lost_response(ib, trade):
            raise TimeoutError()
        gw.on_place = lost_response
        client = _client(gw)
        broker = IbkrBroker(client)
        first = broker.submit_order("AAPL", "buy", 2, 100)
        assert first["status"] == "pending"
        order = gw.placed[0]
        assert first["order_ref"] == order.order.orderRef
        gw.ibs[-1].connected = False
        assert broker.submit_order("AAPL", "buy", 2, 100)["status"] != "filled"
        _set_status(order, "Cancelled")
        order.order.filledQuantity = 1
        gw.completed_trades = [order]
        order.order.account = LIVE_ACCT
        broker.submit_order("AMD", "buy", 1, 100)
        order.order.account = PAPER_ACCT
        broker.submit_order("AAPL", "buy", 2, 100)
        assert len(gw.placed) == 1
        assert broker.max_quantity("AMD", "buy", 100) == 98

    def test_unqualified_stock_does_not_lock_out_other_orders(self):
        gw = FakeGateway()
        gw.unknown = {"ZZZZ"}
        broker = IbkrBroker(_client(gw))
        assert broker.submit_order("ZZZZ", "buy", 1, 100)["status"] == "rejected"
        assert broker.max_quantity("AMD", "buy", 100) == 99
        assert gw.placed == []

    def test_connects_on_the_first_port_that_answers(self):
        gw = FakeGateway(ports=(7497,))
        client = _client(gw)
        client.connect()
        assert client.port == 7497 and client.account == PAPER_ACCT
        # A refused port is not retried with other client ids.
        assert gw.attempts == [(4002, 101), (7497, 101)]

    def test_a_client_id_in_use_takes_the_next_one(self):
        gw = FakeGateway(busy_ids={101})
        client = _client(gw)
        client.connect()
        assert client.client_id == 102

    def test_nothing_listening_says_where_it_looked(self):
        client = _client(FakeGateway(ports=()))
        with pytest.raises(IbkrError, match=r"127\.0\.0\.1:4002 or :7497.*Enable ActiveX"):
            client.connect()

    def test_several_accounts_need_one_named(self):
        client = _client(FakeGateway(accounts=("DU1", "DU2")))
        with pytest.raises(IbkrError, match="several accounts"):
            client.connect()
        assert not client.connected

    def test_a_named_account_the_login_does_not_have_is_refused(self):
        client = _client(FakeGateway(accounts=("DU1", "DU2")), account="DU3")
        with pytest.raises(IbkrError, match="not DU3"):
            client.connect()

    def test_a_named_account_is_traded(self):
        gw = FakeGateway(accounts=("DU1", "DU2"))
        gw.values = _values(account="DU2")
        client = _client(gw, account="DU2")
        client.connect()
        assert client.account == "DU2"
        assert client.account_state()["cash"] == 10_000.0

    def test_account_state(self):
        gw = FakeGateway()
        gw.positions = [Position(PAPER_ACCT, Stock("AAPL", "SMART", "USD"), 10, 150.0)]
        state = _client(gw).account_state()
        assert state["positions"] == {"AAPL": 10.0}
        assert (state["cash"], state["equity"], state["buying_power"]) == (10_000.0, 12_000.0, 40_000.0)

    def test_portfolio_connection_cannot_place_or_cancel_orders(self, monkeypatch):
        gw = FakeGateway()
        client = _client(gw, readonly=True)
        monkeypatch.setattr(client, "_cancel_orphans", lambda ib: pytest.fail("cancelled orders"))
        assert IbkrBroker(client).account_snapshot()["equity"] == 12_000
        assert gw.ibs[-1].readonly
        with pytest.raises(IbkrError, match="read-only"):
            client.place_order("MU", "buy", 1)
        with pytest.raises(IbkrError, match="read-only"):
            client.cancel_order(1, 5)

    def test_portfolio_never_displays_a_live_account_as_paper(self):
        client = _client(FakeGateway(accounts=(LIVE_ACCT,)), readonly=True)
        assert IbkrBroker(client).account_snapshot() is None

    def test_portfolio_matches_only_this_accounts_current_us_stock_quantity(self):
        gw = FakeGateway()
        stock = Stock("BRK B", "SMART", "USD")
        gw.positions = [Position(PAPER_ACCT, stock, 3, 150.0)]
        gw.portfolio = [
            PortfolioItem(stock, 3, 160, 480, 150, 30.01, 0, PAPER_ACCT),
            PortfolioItem(stock, 3, 160, 480, 140, 60, 0, LIVE_ACCT),
            PortfolioItem(Option("BRK B"), 3, 2, 600, 1, 300, 0, PAPER_ACCT),
        ]
        broker = IbkrBroker(_client(gw))
        snap = broker.account_snapshot()
        assert snap["position_details"] == {
            "BRK.B": {"avg_cost": 150, "last": 160, "market_value": 480, "open_pnl": 30.01}
        }
        gw.positions = [Position(PAPER_ACCT, stock, 2, 151.0)]
        snap = broker.account_snapshot()
        assert snap["positions"] == {"BRK.B": 2}
        assert snap["position_details"]["BRK.B"] == {"avg_cost": 151}

    def test_reconnects_after_the_gateway_dropped(self):
        gw = FakeGateway()
        client = _client(gw)
        client.connect()
        gw.ibs[-1].connected = False
        assert client.account_state()["account"] == PAPER_ACCT
        assert len(gw.ibs) == 2

    def test_market_order_fills(self):
        gw = FakeGateway()
        gw.on_place = lambda ib, t: _later(0.05, ib.fill, t, 10, 101.25, 1.0)
        client = _client(gw)
        order_id = client.place_order("aapl", "buy", 10, order_ref="agentstonks-x")
        report = client.wait_for_order(order_id, 2.0)
        assert report["status"] == "Filled" and report["filled"] == 10
        assert report["avg_fill_price"] == 101.25 and report["commission"] == 1.0
        order = gw.placed[0].order
        assert (order.action, order.orderType, order.tif) == ("BUY", "MKT", "DAY")
        assert order.account == PAPER_ACCT and order.orderRef == "agentstonks-x"
        assert gw.placed[0].contract.symbol == "AAPL"

    def test_limit_order_carries_its_price(self):
        gw = FakeGateway()
        client = _client(gw)
        client.place_order("AAPL", "sell", 5, limit_price=187.5)
        order = gw.placed[0].order
        assert (order.action, order.orderType, order.lmtPrice) == ("SELL", "LMT", 187.5)

    def test_an_unknown_symbol_is_refused_before_an_order(self):
        gw = FakeGateway()
        gw.unknown = {"ZZZZ"}
        with pytest.raises(IbkrError, match="ZZZZ"):
            _client(gw).place_order("ZZZZ", "buy", 1)
        assert gw.placed == []

    def test_cancel_reads_back_how_the_order_ended(self):
        gw = FakeGateway()
        client = _client(gw)
        order_id = client.place_order("AAPL", "buy", 10, limit_price=100.0)
        report = client.cancel_order(order_id, 1.0)
        assert gw.cancelled == [order_id] and report["status"] == "Cancelled"

    def test_cash_counts_own_fill_until_tws_reports_it(self):
        gw = FakeGateway()
        gw.on_place = lambda ib, t: _later(0.01, ib.fill, t, 10, 100.0, 1.0)
        client = _client(gw)
        client.connect()
        client.wait_for_order(client.place_order("AAPL", "buy", 10), 2.0)
        # TWS has not pushed the new cash yet: the fill is applied to it.
        state = client.account_state()
        assert state["cash"] == pytest.approx(10_000.0 - 1_000.0 - 1.0)
        assert state["buying_power"] == pytest.approx(40_000.0 - 1_001.0)
        tracker = DecisionTracker(broker=IbkrBroker(client))
        assert tracker.sync_from_broker()
        assert tracker.snapshot()["venue_account"]["cash"] == 10_000.0
        assert tracker.cash == 8_999.0
        # Now it has: the reported number is the truth again.
        _run_on_loop(client, gw.ibs[-1].push_cash, 8_999.0)
        assert client.account_state()["cash"] == pytest.approx(8_999.0)

    def test_executions_not_placed_by_this_client_do_not_move_cash(self):
        # The start-up sync replays the day's executions; TWS's cash has them.
        gw = FakeGateway()
        client = _client(gw)
        client.connect()
        stranger = _trade(order_id=999)
        _run_on_loop(client, gw.ibs[-1].fill, stranger, 10, 100.0, 1.0)
        assert client.account_state()["cash"] == 10_000.0

    def test_its_own_leftover_limit_orders_are_cancelled_on_connect(self):
        # A limit whose wait was cut short by a dropped connection (or a crash)
        # would otherwise rest at IBKR and fill with nobody watching.
        gw = FakeGateway()
        ours = _trade(order_id=31, status="Submitted")
        ours.order.orderType, ours.order.lmtPrice = "LMT", 100.0
        ours.order.orderRef = "agentstonks-abc"
        ours_market = _trade(order_id=32, status="PreSubmitted")
        ours_market.order.orderRef = "agentstonks-def"
        manual = _trade(order_id=33, status="Submitted")
        manual.order.orderType, manual.order.orderRef = "LMT", ""
        gw.open_trades = [ours, ours_market, manual]
        _client(gw).connect()
        assert gw.cancelled == [31]

    def test_a_closed_client_refuses(self):
        client = _client(FakeGateway())
        client.close()
        with pytest.raises(IbkrError, match="closed"):
            client.account_state()


def _run_on_loop(client, fn, *args):
    """Call `fn` on the client's loop thread, as TWS's pushes arrive."""
    done = threading.Event()

    def run():
        fn(*args)
        done.set()

    client._loop.call_soon_threadsafe(run)
    assert done.wait(2.0)


class TestRegistry:
    def test_one_client_per_gateway(self):
        conn = IbkrConnection(ports=(4002,))
        assert ibkr_trading.client_for(conn) is ibkr_trading.client_for(conn)
        other = IbkrConnection(ports=(4001,), live=True)
        assert ibkr_trading.client_for(other) is not ibkr_trading.client_for(conn)

    def test_a_client_left_running_by_a_reload_is_adopted(self, monkeypatch):
        conn = IbkrConnection(ports=(4002,))
        first = ibkr_trading.client_for(conn)
        # What a Streamlit reload does to the module's registry.
        ibkr_trading._clients.clear()
        monkeypatch.setattr(ibkr_trading, "ADOPT_RUNNING", True)
        try:
            assert ibkr_trading.client_for(conn) is first
        finally:
            first.close()

    def test_release_closes_and_forgets(self):
        conn = IbkrConnection(ports=(4002,))
        client = ibkr_trading.client_for(conn)
        ibkr_trading.release(client)
        assert client.closed and conn.key not in ibkr_trading._clients
        assert ibkr_trading.client_for(conn) is not client


# --- IbkrBroker ------------------------------------------------------------------------


class StubClient:
    """IbkrClient's interface with scripted answers -- no loop, no gateway."""

    def __init__(self, *, live=False, account=PAPER_ACCT, finals=None, cancelled=None,
                 state=None, place_error=None, wait_error=None):
        self.conn = IbkrConnection(ports=(4001,) if live else (4002,), live=live)
        self.account = account
        self.port = self.conn.ports[0]
        self.finals = list(finals or [])
        self.cancelled_final = cancelled
        self.state = state or {
            "account": account, "cash": 10_000.0, "equity": 12_000.0,
            "buying_power": 40_000.0, "positions": {}, "currency": "USD",
        }
        self.place_error = place_error
        self.wait_error = wait_error
        self.placed = []
        self.cancels = []
        self.connects = 0

    def connect(self):
        self.connects += 1

    def account_state(self):
        if isinstance(self.state, Exception):
            raise self.state
        return dict(self.state)

    def open_orders(self):
        return []

    def resolve_buy(self, ref):
        return None

    def place_order(self, symbol, side, quantity, *, limit_price=None, order_ref=""):
        if self.place_error:
            raise self.place_error
        self.placed.append((symbol, side, quantity, limit_price, order_ref))
        return 42

    def wait_for_order(self, order_id, timeout_sec):
        if self.wait_error:
            raise self.wait_error
        return self.finals.pop(0)

    def cancel_order(self, order_id, wait_sec):
        self.cancels.append(order_id)
        return self.cancelled_final


def _final(status="Filled", filled=0.0, avg=None, commission=0.0, message="", done=None, why=""):
    return {
        "order_id": 42, "status": status,
        "done": status in ibkr_trading.DONE_ORDER_STATUSES if done is None else done,
        "filled": filled, "remaining": 0.0, "avg_fill_price": avg,
        "commission": commission, "commission_complete": True,
        "message": message, "why_held": why,
    }


class TestIbkrBroker:
    def test_partial_commission_keeps_the_unreported_fee_reserve(self):
        final = _final(filled=1, avg=100, commission=0.20)
        final["commission_complete"] = False
        client = StubClient(finals=[final])
        broker = IbkrBroker(client)
        client.state["cash"] = 202
        assert broker.submit_order("AMD", "buy", 1, 100)["status"] == "filled"
        client.state["cash"] = 101.80
        assert broker.max_quantity("MU", "buy", 100) == 0

    def test_negative_cash_blocks_ibkr_order_despite_margin(self):
        client = StubClient()
        client.state["cash"] = -100
        assert IbkrBroker(client).submit_order("MU", "buy", 1, 100)["status"] == "rejected"
        assert not client.placed

    def test_identity(self):
        paper, live = IbkrBroker(StubClient()), IbkrBroker(StubClient(live=True))
        assert not paper.is_simulated and not paper.is_live and paper.venue == "IBKR paper"
        assert live.is_live and live.venue == "IBKR LIVE"

    def test_quote_capped_buy_reports_ibkrs_price_and_commission(self):
        client = StubClient(finals=[_final(filled=10, avg=101.3, commission=1.0)])
        report = IbkrBroker(client).submit_order("aapl", "buy", 10, 101.5)
        assert report == {
            "status": "filled", "filled_qty": 10, "filled_price": 101.3,
            "order_id": "42", "broker_status": "Filled", "commission": 1.0,
            "order_ref": client.placed[0][-1], "limit_price": 101.5,
        }
        symbol, side, qty, limit, ref = client.placed[0]
        assert (symbol, side, qty, limit) == ("AAPL", "buy", 10.0, 101.5)
        assert ref.startswith("agentstonks-")

    def test_whole_shares_only(self):
        client = StubClient(finals=[_final(filled=2, avg=100.0)])
        IbkrBroker(client).submit_order("AAPL", "buy", 2.7, 100.0)
        assert client.placed[0][2] == 2.0
        report = IbkrBroker(StubClient()).submit_order("AAPL", "buy", 0.6, 100.0)
        assert report["status"] == "rejected" and "whole shares" in report["reason"]

    def test_a_limit_is_rounded_to_its_side_of_the_cent(self):
        client = StubClient(finals=[_final(filled=1, avg=100.0)] * 2)
        broker = IbkrBroker(client)
        broker.submit_order("AAPL", "buy", 1, 100.0, limit_price=100.019)
        broker.submit_order("AAPL", "sell", 1, 100.0, limit_price=100.011)
        assert [p[3] for p in client.placed] == [100.01, 100.02]

    def test_an_unreached_limit_is_cancelled(self):
        client = StubClient(
            finals=[_final(status="Submitted")],
            cancelled=_final(status="Cancelled"),
        )
        report = IbkrBroker(client, fill_timeout_sec=20).submit_order(
            "AAPL", "buy", 10, 101.0, limit_price=100.0
        )
        assert client.cancels == [42]
        assert report["status"] == "rejected" and report["limit_missed"]
        assert "$100.00 limit was not reached" in report["reason"]

    def test_a_limit_that_filled_during_the_cancel_is_kept(self):
        client = StubClient(
            finals=[_final(status="Submitted")],
            cancelled=_final(filled=10, avg=99.9, commission=1.0),
        )
        report = IbkrBroker(client).submit_order("AAPL", "buy", 10, 101.0, limit_price=100.0)
        assert report["status"] == "filled" and report["filled_qty"] == 10
        assert "limit_missed" not in report

    def test_a_cancel_that_cannot_be_sent_is_not_a_missed_limit(self):
        # The order may still rest at IBKR: "missed" would invite a second one.
        class CancelFails(StubClient):
            def cancel_order(self, order_id, wait_sec):
                raise IbkrError("not connected")

        client = CancelFails(finals=[_final(status="Submitted")])
        report = IbkrBroker(client).submit_order("AAPL", "buy", 10, 101.0, limit_price=100.0)
        assert report["status"] == "pending" and not report.get("limit_missed")
        assert "cancel could not be sent (not connected)" in report["reason"]
        assert "may still be working" in report["reason"]

    def test_a_working_market_sell_is_left_with_the_broker(self):
        client = StubClient(finals=[_final(status="PreSubmitted", why="market closed")])
        report = IbkrBroker(client, fill_timeout_sec=20).submit_order("AAPL", "sell", 10, 101.0)
        assert client.cancels == []
        assert "NOT cancelled" in report["reason"] and "market closed" in report["reason"]

    def test_an_order_stuck_on_a_validation_warning_is_cancelled(self):
        # E.g. the API is set to read-only: the order never moves on its own.
        message = "IBKR error 321: API interface is currently in Read-Only mode"
        client = StubClient(
            finals=[_final(status="ValidationError", message=message)],
            cancelled=_final(status="Cancelled", message=message),
        )
        report = IbkrBroker(client).submit_order("AAPL", "buy", 10, 101.0)
        assert client.cancels == [42]
        assert report["status"] == "rejected" and report["reason"] == message

    def test_a_rejection_carries_ibkrs_reason(self):
        client = StubClient(finals=[_final(status="Cancelled", message="IBKR error 201: no funds")])
        report = IbkrBroker(client).submit_order("AAPL", "buy", 10, 101.0, limit_price=100.0)
        assert report["reason"] == "IBKR error 201: no funds"
        assert not report.get("limit_missed")

    def test_a_partial_market_fill_says_the_rest_is_working(self):
        client = StubClient(finals=[_final(status="Submitted", filled=4, avg=101.0)])
        report = IbkrBroker(client).submit_order("AAPL", "sell", 10, 101.0)
        assert report["filled_qty"] == 4 and "still with the broker" in report["reason"]

    def test_a_refused_placement_is_a_rejection(self):
        client = StubClient(place_error=ibkr_trading.OrderNotSent("not connected"))
        report = IbkrBroker(client).submit_order("AAPL", "buy", 10, 101.0)
        assert report["status"] == "rejected" and report["reason"] == "not connected"

    def test_an_order_that_cannot_be_followed_stays_pending(self):
        client = StubClient(wait_error=IbkrError("no answer"))
        report = IbkrBroker(client).submit_order("AAPL", "buy", 10, 101.0)
        assert report["status"] == "pending" and report["filled_qty"] == 0.0
        assert client.cancels == [42]

    def test_account_reads(self):
        state = {"account": PAPER_ACCT, "cash": 5_000.0, "equity": 9_000.0,
                 "buying_power": 20_000.0, "positions": {"AAPL": 10.0}, "currency": "USD"}
        broker = IbkrBroker(StubClient(state=state))
        snap = broker.account_snapshot()
        assert snap["cash"] == 5_000.0 and snap["positions"] == {"AAPL": 10.0}
        assert broker.account_value() == 9_000.0
        assert broker.max_quantity("AAPL", "buy", 100.0) == 49
        assert broker.max_quantity("aapl", "sell", 100.0) == 10.0

    def test_a_failed_account_read_is_none_not_an_empty_account(self):
        broker = IbkrBroker(StubClient(state=IbkrError("down")))
        assert broker.account_snapshot() is None
        assert broker.account_value() is None
        assert broker.max_quantity("AAPL", "buy", 100.0) == 0


class TestLedgerOnIbkr:
    def test_a_fill_records_ibkrs_commission_and_the_accounts_cash(self, monkeypatch):
        after = {"account": PAPER_ACCT, "cash": 8_999.0, "equity": 11_999.0,
                 "buying_power": 36_000.0, "positions": {"AAPL": 10.0}, "currency": "USD"}
        client = StubClient(finals=[_final(filled=10, avg=100.0, commission=1.0)])
        broker = IbkrBroker(client)
        monkeypatch.setattr(broker, "get_current_price", lambda *a, **k: 100.0)
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker, trade_cost=0.0)
        client.state = after
        decision = tracker.record_trade("AAPL", "buy", 10, "test", "k", "s")
        assert decision.status == "filled" and decision.filled_quantity == 10
        assert decision.fee == 1.0
        # The account's cash, which has the commission out already -- not
        # charged a second time.
        assert decision.cash_after == 8_999.0 and tracker.cash == 8_999.0

    def test_an_unreadable_account_books_the_fill_and_its_commission(self, monkeypatch):
        client = StubClient(finals=[_final(filled=10, avg=100.0, commission=1.0)])
        broker = IbkrBroker(client)
        monkeypatch.setattr(broker, "get_current_price", lambda *a, **k: 100.0)
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker, trade_cost=0.0)
        def fill_then_drop(*args):
            client.state = IbkrError("down")
            return client.finals.pop()
        monkeypatch.setattr(client, "wait_for_order", fill_then_drop)
        decision = tracker.record_trade("AAPL", "buy", 10, "test", "k", "s")
        assert decision.cash_after == pytest.approx(10_000.0 - 1_000.0 - 1.0)


# --- choosing the venue ------------------------------------------------------------------


@pytest.fixture
def stub_gateway(monkeypatch):
    """`client_for` hands out one StubClient per test; `released` records the
    clients the resolution closed."""
    made = {}
    released = []

    def client_for(conn):
        client = made.setdefault("client", StubClient(live=conn.live, account=made.get("account", PAPER_ACCT)))
        client.conn = conn
        return client

    monkeypatch.setattr(ibkr_trading, "client_for", client_for)
    monkeypatch.setattr(ibkr_trading, "release", released.append)
    return made, released


class TestResolveIbkr:
    def test_paper_on_a_paper_login(self, stub_gateway):
        broker, mode, msg = trading_mode.resolve_broker("ibkr_paper")
        assert isinstance(broker, IbkrBroker) and mode == "ibkr_paper"
        assert not broker.is_live
        assert PAPER_ACCT in msg and "cash $10,000.00" in msg

    def test_paper_on_a_live_login_is_refused(self, stub_gateway):
        made, released = stub_gateway
        made["account"] = LIVE_ACCT
        broker, mode, msg = trading_mode.resolve_broker("ibkr_paper")
        assert isinstance(broker, PaperBroker) and mode == "local"
        assert "LIVE account" in msg and "nothing was sent" in msg
        assert released == [made["client"]]

    def test_live_needs_its_own_flag(self, stub_gateway, monkeypatch):
        made, _ = stub_gateway
        # Alpaca's flag does not arm IBKR's live account.
        monkeypatch.setenv("ALPACA_ENABLE_LIVE_TRADING", "true")
        broker, mode, msg = trading_mode.resolve_broker("ibkr_live")
        assert mode == "local" and "IBKR_ENABLE_LIVE_TRADING" in msg
        assert "client" not in made  # never even connected

    def test_ibkrs_flag_does_not_arm_alpaca(self, monkeypatch):
        monkeypatch.setenv("IBKR_ENABLE_LIVE_TRADING", "true")
        _, mode, msg = trading_mode.resolve_broker("alpaca_live")
        assert mode == "local" and "ALPACA_ENABLE_LIVE_TRADING" in msg

    def test_live_on_a_live_login(self, stub_gateway, monkeypatch):
        made, _ = stub_gateway
        made["account"] = LIVE_ACCT
        monkeypatch.setenv("IBKR_ENABLE_LIVE_TRADING", "true")
        broker, mode, _ = trading_mode.resolve_broker("ibkr_live")
        assert mode == "ibkr_live" and broker.is_live and broker.account == LIVE_ACCT

    def test_live_on_a_paper_login_is_refused(self, stub_gateway, monkeypatch):
        _, released = stub_gateway
        monkeypatch.setenv("IBKR_ENABLE_LIVE_TRADING", "true")
        _, mode, msg = trading_mode.resolve_broker("ibkr_live")
        assert mode == "local" and "PAPER account" in msg and released

    def test_an_unreachable_gateway_falls_back(self, stub_gateway, monkeypatch):
        made, _ = stub_gateway

        def boom(conn):
            raise IbkrError("IBKR paper: could not connect")

        monkeypatch.setattr(ibkr_trading, "client_for", boom)
        broker, mode, msg = trading_mode.resolve_broker("ibkr_paper")
        assert isinstance(broker, PaperBroker) and mode == "local"
        assert msg == "IBKR paper: could not connect. Falling back to local simulation."

    def test_an_unreadable_account_falls_back(self, stub_gateway):
        made, _ = stub_gateway
        made["client"] = StubClient(state=IbkrError("no account values yet"))
        _, mode, msg = trading_mode.resolve_broker("ibkr_paper")
        assert mode == "local" and "no account values yet" in msg

    def test_a_bad_port_falls_back(self, monkeypatch):
        monkeypatch.setenv("IBKR_PAPER_PORT", "four thousand")
        _, mode, msg = trading_mode.resolve_broker("ibkr_paper")
        assert mode == "local" and "IBKR_PAPER_PORT" in msg

    def test_without_ib_async_it_falls_back_and_says_why(self):
        # conftest's stand-in for a missing / forbidden IB; same path.
        _, mode, msg = trading_mode.resolve_broker("ibkr_paper")
        assert mode == "local" and "tests may not connect" in msg

    def test_connection_from_the_environment(self, monkeypatch):
        conn = trading_mode.ibkr_connection_for("ibkr_paper")
        assert conn.ports == (4002, 7497) and conn.host == "127.0.0.1" and not conn.live
        assert trading_mode.ibkr_connection_for("ibkr_live").ports == (4001, 7496)
        monkeypatch.setenv("IBKR_HOST", "10.0.0.5")
        monkeypatch.setenv("IBKR_PAPER_PORT", "7497")
        monkeypatch.setenv("IBKR_CLIENT_ID", "9")
        monkeypatch.setenv("IBKR_PAPER_ACCOUNT", "du42")
        monkeypatch.setenv("IBKR_LIVE_ACCOUNT", "U1")
        conn = trading_mode.ibkr_connection_for("ibkr_paper")
        assert (conn.host, conn.ports, conn.client_id, conn.account) == ("10.0.0.5", (7497,), 9, "DU42")


class TestVenueNames:
    def test_badges_and_labels(self):
        from agent_stonks import ui
        from agent_stonks.agent_prompts import execution_venue_addendum
        from agent_stonks.state import AppState

        assert "IBKR" in ui._venue_badge("ibkr_paper") and "paper" in ui._venue_badge("ibkr_paper")
        assert "LIVE" in ui._venue_badge("ibkr_live")
        state = AppState()
        state.trading_mode = "ibkr_live"
        assert ui._cash_label(state) == "IBKR LIVE cash"
        assert ui._portfolio_value_label(state) == "Portfolio value (IBKR LIVE)"
        state.trading_mode = "alpaca_paper"
        assert ui._cash_label(state) == "Alpaca paper cash"
        state.trading_mode = "local"
        assert ui._cash_label(state) == "Paper cash"
        assert "IBKR PAPER ACCOUNT" in execution_venue_addendum("ibkr_paper")
        assert "REAL MONEY" in execution_venue_addendum("ibkr_live")
