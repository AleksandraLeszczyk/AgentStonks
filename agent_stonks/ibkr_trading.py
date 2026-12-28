"""Interactive Brokers trading through the TWS API: account, positions, orders.

The IBKR counterpart of `trading_rest`, and like it a place that can move
money. There is no HTTP host and no key pair here: TWS or IB Gateway runs beside
the app, logged in to one IBKR account, and this module connects to its API
socket through `ib_async`. Three things about that shape everything below.

* **Which account it is, is the login's business.** A gateway trades whatever
  account it is logged in to. Paper and live are told apart by the account id
  it reports -- paper ids start with "D" (DU..., DF...) -- never by the port,
  which only says where to look. `trading_mode` checks the id before a single
  order can be sent, so a paper choice pointed at a live login is refused
  rather than trusted.

* **The API is asynchronous and lives on one event loop.** `ib_async` runs on
  asyncio; the app calls from Streamlit's script threads and from agent
  threads. So each `IbkrClient` owns a daemon thread running an event loop of
  its own, its `IB` object is created and used there and only there, and every
  public method hands a coroutine to that loop and waits for the answer.

* **Cash is pushed late.** TWS sends account values (cash, buying power, net
  liquidation) when they change, but at most every three minutes; positions
  arrive the moment they change. A ledger that read cash straight after a fill
  could still show the money the buy spent -- and size the next buy with it.
  `CashReconciler` applies the app's own fills to the reported cash until the
  reported cash moves.

All money is converted to US dollars. TWS reports account values in the
account's base currency (EUR for an account opened in euros), while every
price and every ledger figure in this app is in dollars.

`ib_async` is imported lazily: the app, and every other venue, runs without it.
"""
from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from .cash_orders import OpenOrder, optional_amount
from .config import (
    IBKR_CLIENT_ID_TRIES,
    IBKR_COMMISSION_WAIT_SEC,
    IBKR_CONNECT_TIMEOUT_SEC,
    IBKR_DEFAULT_CLIENT_ID,
    IBKR_DEFAULT_HOST,
    IBKR_PAPER_PORTS,
    IBKR_PENDING_FILL_MAX_AGE_SEC,
    IBKR_REQUEST_TIMEOUT_SEC,
)

logger = logging.getLogger(__name__)

# How often a working order is looked at while waiting for it. On the client's
# own loop, so it costs a dictionary read, not a request.
_ORDER_POLL_SEC = 0.1

# Order states TWS will not move away from on its own (ib_async's DoneStates).
DONE_ORDER_STATUSES = frozenset({"Filled", "Cancelled", "ApiCancelled", "Inactive"})

# Every order this app sends carries an orderRef starting with this, so its
# own orders can be told from the account's others (see `_cancel_orphans`).
ORDER_REF_PREFIX = "agentstonks-"

# What the account values are read for, by TWS tag.
_FIGURE_TAGS: dict[str, str] = {
    "cash": "TotalCashValue",
    "equity": "NetLiquidation",
    "buying_power": "BuyingPower",
}


class IbkrError(RuntimeError):
    """A connection, account read or order the caller has to handle: the
    gateway is not running, the account is not the one asked for, an order was
    refused, a request went unanswered."""


class OrderNotSent(IbkrError):
    """A failure known to have happened before calling placeOrder."""


@dataclass(frozen=True)
class IbkrConnection:
    """Where one IBKR account's gateway is, and which account is meant.

    `live` is what the user picked, carried so every log line and message can
    say which kind of money is at stake. It is a claim, not a fact: the
    account id the gateway reports is what `trading_mode` checks it against.
    """

    host: str = IBKR_DEFAULT_HOST
    # Tried in order; the first that answers is used.
    ports: tuple[int, ...] = IBKR_PAPER_PORTS
    client_id: int = IBKR_DEFAULT_CLIENT_ID
    # "" when the login has exactly one account, which is then the one.
    account: str = ""
    live: bool = False
    readonly: bool = False

    @property
    def venue(self) -> str:
        return "IBKR LIVE" if self.live else "IBKR paper"

    @property
    def key(self) -> tuple:
        """Identity as a plain tuple. Dataclass equality compares classes, and
        a Streamlit reload makes a new class (see `client_for`)."""
        return (self.host, tuple(self.ports), int(self.client_id), self.account, self.live, self.readonly)

    def where(self) -> str:
        return f"{self.host}:" + " or :".join(str(p) for p in self.ports)


def available() -> bool:
    """Whether the `ib_async` package is installed."""
    import importlib.util

    return importlib.util.find_spec("ib_async") is not None


def is_paper_account(account_id: str) -> bool:
    """IBKR paper account ids start with "D" (DU1234567, DF... for an advisor's
    paper master); live ones never do."""
    return str(account_id or "").strip().upper().startswith("D")


def ib_symbol(symbol: str) -> str:
    """IBKR's spelling of a ticker: a share class takes a space (BRK.B is
    "BRK B")."""
    return symbol.strip().upper().replace(".", " ").replace("/", " ")


def app_symbol(symbol: str) -> str:
    """The app's spelling of an IBKR ticker, the inverse of `ib_symbol`."""
    return str(symbol).strip().upper().replace(" ", ".")


# --- reading what TWS sent -----------------------------------------------------


def _float(text) -> Optional[float]:
    try:
        value = float(text)
        # TWS uses the maximum double as its unset value.
        return value if math.isfinite(value) and abs(value) < 1e308 else None
    except (TypeError, ValueError):
        return None


def account_figures(values, account: str) -> dict:
    """The account's cash, net liquidation value and buying power in US
    dollars, from TWS account values (ib_async `AccountValue`s).

    Each comes in the account's base currency and is converted with the
    account's own exchange rates: TWS sends an "ExchangeRate" value per
    currency, the base units one unit of it is worth. An account whose base is
    not the dollar and that has sent no dollar rate cannot be converted, and
    that is an error rather than a guess -- a euro balance read as dollars
    would size every order wrong.
    """
    figures: dict[str, tuple[float, str]] = {}
    rates: dict[str, float] = {}
    dollars = []
    foreign_balance = False
    usd_balance = False
    account_type = None
    for v in values:
        if v.account != account or getattr(v, "modelCode", ""):
            continue
        if v.tag == "AccountType":
            account_type = v.value
            continue
        if v.tag in ("CashBalance", "SettledCash") and v.currency == "USD":
            dollars.append(_float(v.value) or 0.0)
            if v.tag == "CashBalance":
                usd_balance = True
        if v.tag == "CashBalance" and v.currency not in ("", "USD", "BASE") and _float(v.value) != 0:
            foreign_balance = True
        number = _float(v.value)
        if number is None:
            continue
        if v.tag == "ExchangeRate":
            rates[v.currency] = number
        elif v.tag in _FIGURE_TAGS.values() and v.currency not in ("", "BASE"):
            figures[v.tag] = (number, v.currency)

    missing = [tag for tag in ("TotalCashValue", "NetLiquidation") if tag not in figures]
    if missing:
        raise IbkrError(
            f"TWS has sent no {' or '.join(missing)} for account {account} yet"
        )
    base = figures["NetLiquidation"][1]

    def to_usd(amount: float, currency: str) -> float:
        if currency == "USD":
            return amount
        to_base = 1.0 if currency == base else rates.get(currency)
        usd_in_base = rates.get("USD")
        if not to_base or not usd_in_base:
            raise IbkrError(
                f"account {account} reports in {currency} and TWS has sent no "
                "USD exchange rate to convert it with"
            )
        return amount * to_base / usd_in_base

    out = {
        name: to_usd(*figures[tag])
        for name, tag in _FIGURE_TAGS.items()
        if tag in figures
    }
    # A login without margin data still has its cash to spend.
    out.setdefault("buying_power", out["cash"])
    # TotalCashValue can include other currencies translated to the base.
    # Those funds cannot back a USD order without a conversion or a loan.
    if not usd_balance and (foreign_balance or base != "USD"):
        out["usd_cash"] = 0.0
    else:
        out["usd_cash"] = min(dollars) if dollars else out["cash"]
    out["currency"] = base
    out["account_type"] = account_type
    return out


def _stock_symbol(item, account: str) -> Optional[str]:
    contract = item.contract
    if item.account != account or getattr(contract, "secType", "") != "STK":
        return None
    if (getattr(contract, "currency", "") or "USD") != "USD":
        return None
    return app_symbol(contract.symbol)


def stock_positions(positions, account: str) -> dict[str, float]:
    """US-dollar stock positions as {symbol: signed quantity}, the shape the
    ledger keeps.

    Everything else the account holds -- options, futures, a stock listed in
    another currency -- is left out. The ledger is keyed by ticker alone, and an
    AAPL option counted as AAPL shares would be sold as shares.
    """
    out: dict[str, float] = {}
    for p in positions:
        symbol = _stock_symbol(p, account)
        if not symbol:
            continue
        quantity = _float(p.position)
        if quantity is None:
            raise IbkrError(f"Missing quantity for {symbol}")
        if quantity:
            out[symbol] = out.get(symbol, 0.0) + quantity
    return out


def _stock_details(positions, portfolio, quantities, account: str) -> dict:
    """TWS pushes positions and portfolio marks separately. A fill can leave
    the portfolio reporting P&L for the old size until its next update."""
    details = {}
    for p in positions:
        symbol = _stock_symbol(p, account)
        if symbol in quantities and _float(p.position) == quantities[symbol]:
            cost = _float(p.avgCost)
            if cost is not None:
                details[symbol] = {"avg_cost": cost}
    for item in portfolio:
        symbol = _stock_symbol(item, account)
        if symbol not in quantities or _float(item.position) != quantities[symbol]:
            continue
        for field, raw in (
            ("avg_cost", item.averageCost), ("last", item.marketPrice),
            ("market_value", item.marketValue), ("open_pnl", item.unrealizedPNL),
        ):
            value = _float(raw)
            if value is not None:
                details.setdefault(symbol, {})[field] = value
    return details


def _log_message(entry) -> str:
    """"Error 201, reqId 12: Order rejected - reason: ..., contract: Stock(...)"
    as "IBKR error 201: Order rejected - reason: ..."."""
    text = str(entry.message or "")
    _, _, rest = text.partition(": ")
    rest = (rest or text).split(", contract: ")[0].strip()
    return f"IBKR error {entry.errorCode}: {rest}" if entry.errorCode else rest


def trade_report(trade) -> dict:
    """What one order did, from its ib_async `Trade`, as plain values.

    Quantity and average price come from the executions where there are any
    (each carries its own shares and price), and from the order status where
    TWS has reported a fill whose executions have not arrived yet.
    `commission` is the sum of the commission reports in so far -- IBKR's
    commissions on US stocks are charged in dollars -- and
    `commission_complete` says whether every execution has one.
    """
    status = trade.orderStatus
    execs = [f for f in trade.fills]
    exec_shares = sum(float(f.execution.shares) for f in execs)
    status_filled = float(status.filled or 0.0)
    filled = max(exec_shares, status_filled)
    avg: Optional[float] = None
    if exec_shares > 0 and exec_shares >= status_filled:
        avg = sum(float(f.execution.shares) * float(f.execution.price) for f in execs) / exec_shares
    elif status.avgFillPrice:
        avg = float(status.avgFillPrice)
    reported = [f for f in execs if getattr(f.commissionReport, "execId", "")]
    errors = [e for e in trade.log if getattr(e, "errorCode", 0)]
    return {
        "order_id": int(trade.order.orderId),
        "status": str(status.status or ""),
        "done": status.status in DONE_ORDER_STATUSES,
        "filled": filled,
        "remaining": float(status.remaining or 0.0),
        "avg_fill_price": avg,
        "commission": sum(float(f.commissionReport.commission or 0.0) for f in reported),
        "commission_complete": exec_shares >= filled and len(reported) == len(execs),
        "message": _log_message(errors[-1]) if errors else "",
        "why_held": str(getattr(status, "whyHeld", "") or ""),
    }


class CashReconciler:
    """The reported cash, with this app's own fills applied until it has them.

    TWS computes an account value when it sends it, so a cash value that
    arrives after a fill and differs from the one before has that fill in it.
    Until then the fill's cash -- its value and, once reported, its commission
    -- is held here as pending and added to what TWS last said. A fill pending
    longer than `max_age_sec` is assumed to be in the reported cash whatever
    the number did: TWS sends a changed value within three minutes.
    """

    def __init__(
        self,
        max_age_sec: float = IBKR_PENDING_FILL_MAX_AGE_SEC,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_age_sec = max_age_sec
        self._clock = clock
        self._lock = threading.Lock()
        self._reported: Optional[float] = None
        # exec id -> [cash change in USD, when it was recorded]
        self._pending: dict[str, list] = {}

    def on_reported_cash(self, value: float) -> None:
        with self._lock:
            if self._reported is not None and value != self._reported:
                self._pending.clear()
            self._reported = value

    def on_fill(self, exec_id: str, cash_change: float) -> None:
        with self._lock:
            if exec_id not in self._pending:
                self._pending[exec_id] = [cash_change, self._clock()]

    def on_commission(self, exec_id: str, commission: float) -> None:
        with self._lock:
            if exec_id in self._pending:
                self._pending[exec_id][0] -= commission

    def adjustment(self) -> float:
        """What to add to the reported cash: the pending fills' cash."""
        with self._lock:
            now = self._clock()
            self._pending = {
                k: v for k, v in self._pending.items() if now - v[1] < self.max_age_sec
            }
            return sum(v[0] for v in self._pending.values())


# --- the connection ----------------------------------------------------------------


def _default_ib_factory():
    """A fresh `ib_async.IB`. Called on the client's own loop thread."""
    try:
        from ib_async import IB
    except ImportError as exc:
        raise IbkrError(
            "IBKR trading needs the ib_async package (pip install ib_async)"
        ) from exc
    return IB()


def _order_classes():
    from ib_async import LimitOrder, MarketOrder, Stock

    return LimitOrder, MarketOrder, Stock


class IbkrClient:
    """One TWS API connection, on an event loop of its own.

    Thread-safe: every public method runs its work on the loop thread and
    waits for it, so the `IB` object is never touched from two threads. A
    method that finds the connection gone connects again first -- IB Gateway
    restarts once a day, and TWS drops API clients when it is closed.
    """

    #: Bumped whenever the public interface changes, so a client still running
    #: under the code from before a Streamlit reload is adopted only by code
    #: that calls it the same way (`client_for`).
    PROTOCOL = 4

    def __init__(
        self,
        conn: IbkrConnection,
        *,
        ib_factory: Optional[Callable[[], object]] = None,
        connect_timeout: float = IBKR_CONNECT_TIMEOUT_SEC,
        request_timeout: float = IBKR_REQUEST_TIMEOUT_SEC,
        commission_wait: float = IBKR_COMMISSION_WAIT_SEC,
        reconciler: Optional[CashReconciler] = None,
    ) -> None:
        self.conn = conn
        self.key = conn.key
        self._ib_factory = ib_factory or _default_ib_factory
        self._connect_timeout = connect_timeout
        self._request_timeout = request_timeout
        self._commission_wait = commission_wait
        self.cash = reconciler or CashReconciler()
        self._ib = None
        # What the live connection is: the port that answered, the client id
        # it got, and the account it trades.
        self.port: Optional[int] = None
        self.client_id: Optional[int] = None
        self.account = ""
        self.accounts: list[str] = []
        self.closed = False
        self._connect_lock = threading.Lock()
        self._open_orders_lock = asyncio.Lock()
        self._completed_orders_lock = asyncio.Lock()
        self._contracts: dict[str, object] = {}
        # order id -> Trade, for orders this client placed on this connection.
        self._trades: dict[int, object] = {}
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop, name=f"ibkr-api {conn.venue} {conn.where()}", daemon=True
        )
        # Found again by `client_for` after a module reload.
        self._thread.ibkr_client = self
        self._thread.start()

    # --- plumbing ---------------------------------------------------------
    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    @property
    def alive(self) -> bool:
        return not self.closed and self._thread.is_alive()

    @property
    def connected(self) -> bool:
        ib = self._ib
        return ib is not None and bool(ib.isConnected())

    def _call(self, coro, timeout: float):
        """Run `coro` on the loop thread and wait for its result."""
        if not self.alive:
            coro.close()
            raise IbkrError(f"{self.conn.venue}: the TWS connection was closed")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout)
        except IbkrError:
            raise
        except TimeoutError:
            future.cancel()
            raise IbkrError(
                f"{self.conn.venue}: no answer from TWS / IB Gateway within {timeout:.0f}s"
            ) from None
        except Exception as exc:  # the API's own errors, as the caller's kind
            raise IbkrError(f"{self.conn.venue}: {exc!r}") from exc

    def _require_ib(self):
        ib = self._ib
        if ib is None or not ib.isConnected():
            raise IbkrError(f"{self.conn.venue}: not connected to TWS / IB Gateway")
        return ib

    # --- connecting -------------------------------------------------------
    def connect(self) -> None:
        """Connect if not connected. Raises IbkrError when no port answers or
        the login is not the account asked for."""
        with self._connect_lock:
            if self.connected:
                return
            attempts = max(1, len(self.conn.ports)) * IBKR_CLIENT_ID_TRIES
            self._call(self._connect(), self._connect_timeout * attempts + 5.0)

    async def _connect(self) -> None:
        self._drop_ib()
        problems: list[str] = []
        for port in self.conn.ports:
            for offset in range(IBKR_CLIENT_ID_TRIES):
                client_id = self.conn.client_id + offset
                ib = self._ib_factory()
                try:
                    await ib.connectAsync(
                        self.conn.host, port, clientId=client_id,
                        timeout=self._connect_timeout, account=self.conn.account,
                        readonly=self.conn.readonly,
                    )
                except ConnectionRefusedError:
                    # Nothing listening: the next port, not the next client id.
                    problems.append(f":{port} refused the connection")
                    break
                except (TimeoutError, ConnectionError, OSError) as exc:
                    # The port answered but the API did not start: most often
                    # the client id is held by another connection (one left
                    # behind by a reload), so the next id is tried.
                    problems.append(f":{port} client id {client_id}: {exc!r}")
                    _quiet_disconnect(ib)
                    continue
                self._adopt(ib, port, client_id)
                return
        raise IbkrError(
            f"{self.conn.venue}: could not connect to TWS / IB Gateway at "
            f"{self.conn.where()} ({'; '.join(problems) or 'no port to try'}). Is it "
            "running and logged in, with Configure → API → Settings → \"Enable "
            "ActiveX and Socket Clients\" on?"
        )

    def _adopt(self, ib, port: int, client_id: int) -> None:
        accounts = [str(a) for a in ib.managedAccounts()]
        # A reconnect during an order must keep the preflight's account.
        wanted = self.conn.account or self.account
        if wanted and wanted not in accounts:
            _quiet_disconnect(ib)
            raise IbkrError(
                f"{self.conn.venue}: the gateway at {self.conn.host}:{port} is logged in "
                f"to {', '.join(accounts) or 'no account'}, not {wanted}"
            )
        account = wanted or (accounts[0] if len(accounts) == 1 else "")
        if not account:
            _quiet_disconnect(ib)
            raise IbkrError(
                f"{self.conn.venue}: the gateway at {self.conn.host}:{port} manages "
                f"several accounts ({', '.join(accounts)}); name the one to trade in "
                "IBKR_PAPER_ACCOUNT / IBKR_LIVE_ACCOUNT"
            )
        self._ib, self.port, self.client_id = ib, port, client_id
        self.account, self.accounts = account, accounts
        self._trades = {}
        ib.accountValueEvent += self._on_account_value
        ib.execDetailsEvent += self._on_exec
        ib.commissionReportEvent += self._on_commission
        ib.disconnectedEvent += self._on_disconnected
        for value in ib.accountValues(account):
            self._on_account_value(value)
        logger.info(
            "%s: connected to %s:%s as client %s, account %s",
            self.conn.venue, self.conn.host, port, client_id, account,
        )
        if not self.conn.readonly:
            self._cancel_orphans(ib)

    def _cancel_orphans(self, ib) -> None:
        """Cancel this app's limit orders still resting from a connection that
        is gone.

        A limit order is only ever meant to work for the broker's fill wait
        (`IbkrBroker.submit_order`), then be cancelled. If the connection drops
        -- or the app dies -- inside that wait, the cancel is never sent and the
        order keeps resting at IBKR while the app has written it off: a buy
        nobody decided on, filling later. Orders survive a disconnect, and a new
        connection on the same client id gets them back from TWS, so they are
        cancelled here. Market orders left working are left alone, as they are
        everywhere else (they fill within moments at the open)."""
        try:
            open_trades = list(ib.openTrades())
        except Exception:
            logger.exception("%s: could not list open orders", self.conn.venue)
            return
        for trade in open_trades:
            order = trade.order
            if (
                str(getattr(order, "orderRef", "") or "").startswith(ORDER_REF_PREFIX)
                and getattr(order, "account", "") in ("", self.account)
                and getattr(order, "orderType", "") == "LMT"
                and trade.orderStatus.status not in DONE_ORDER_STATUSES
            ):
                logger.warning(
                    "%s: cancelling leftover limit order %s (%s %g %s @ %s)",
                    self.conn.venue, order.orderId, order.action, order.totalQuantity,
                    getattr(trade.contract, "symbol", "?"), order.lmtPrice,
                )
                try:
                    ib.cancelOrder(order)
                except Exception:
                    logger.exception("%s: cancel of order %s failed", self.conn.venue, order.orderId)

    def _drop_ib(self) -> None:
        ib, self._ib = self._ib, None
        if ib is not None:
            for event, handler in (
                ("accountValueEvent", self._on_account_value),
                ("execDetailsEvent", self._on_exec),
                ("commissionReportEvent", self._on_commission),
                ("disconnectedEvent", self._on_disconnected),
            ):
                try:
                    getattr(ib, event).disconnect(handler)
                except Exception:
                    pass
            _quiet_disconnect(ib)

    def close(self) -> None:
        """Disconnect and stop the loop thread. The client is not usable after."""
        if self.closed:
            return
        try:
            self._call(self._close(), self._request_timeout)
        except IbkrError:
            pass
        self.closed = True
        self._loop.call_soon_threadsafe(self._loop.stop)

    async def _close(self) -> None:
        self._drop_ib()

    # --- events (on the loop thread) ------------------------------------------
    def _on_account_value(self, value) -> None:
        if (
            value.account == self.account
            and value.tag == "TotalCashValue"
            and value.currency not in ("", "BASE")
            and not getattr(value, "modelCode", "")
        ):
            number = _float(value.value)
            if number is not None:
                self.cash.on_reported_cash(number)

    def _on_exec(self, trade, fill) -> None:
        """One of this client's own orders filled (some of) its quantity."""
        if int(trade.order.orderId) not in self._trades:
            # An execution from the start-up sync, or another client's: the
            # reported cash already has it, or will without our help.
            return
        execution = fill.execution
        if execution.acctNumber and execution.acctNumber != self.account:
            return
        value = float(execution.shares) * float(execution.price)
        self.cash.on_fill(execution.execId, -value if execution.side == "BOT" else value)

    def _on_commission(self, trade, fill, report) -> None:
        self.cash.on_commission(report.execId, float(report.commission or 0.0))

    def _on_disconnected(self) -> None:
        logger.warning(
            "%s: TWS / IB Gateway connection lost; the next request reconnects",
            self.conn.venue,
        )

    # --- account ------------------------------------------------------------
    def account_state(self) -> dict:
        """Cash, net liquidation value and buying power in USD, the stock
        positions, and which account this is."""
        self.connect()
        return self._call(self._account_state(), self._request_timeout)

    async def _account_state(self) -> dict:
        ib = self._require_ib()
        figures = account_figures(ib.accountValues(self.account), self.account)
        pending = self.cash.adjustment()
        positions = ib.positions(self.account)
        quantities = stock_positions(positions, self.account)
        return {
            "account": self.account,
            # Sizing accounts for fills TWS has not included in its cash
            # update yet. The account display shows TWS's actual field.
            "reported_cash": figures["cash"],
            "usd_cash": figures["usd_cash"],
            "cash": figures["cash"] + pending,
            "equity": figures["equity"],
            "buying_power": max(0.0, figures["buying_power"] + pending),
            "positions": quantities,
            "position_details": _stock_details(
                positions, ib.portfolio(self.account), quantities, self.account
            ),
            "currency": figures["currency"],
            "account_type": figures["account_type"],
            "pending_cash": pending,
        }

    # --- orders -------------------------------------------------------------
    def open_orders(self) -> list[OpenOrder]:
        """Include manual orders and orders entered through other client IDs."""
        self.connect()
        return self._call(self._open_orders(), self._request_timeout)

    async def _open_orders(self) -> list[OpenOrder]:
        # ib_async uses a single callback key for all open order requests.
        # A Portfolio refresh must not replace the preflight's pending request.
        async with self._open_orders_lock:
            trades = await self._require_ib().reqAllOpenOrdersAsync()
        result = []
        for trade in trades:
            order, contract = trade.order, trade.contract
            if order.account and order.account != self.account:
                continue
            if not order.account:
                raise IbkrError("Cannot identify the account of an open order")
            kind = {"LMT": "limit", "STP LMT": "stop_limit", "MKT": "market",
                    "STP": "stop"}.get(order.orderType, order.orderType)
            limit = _float(order.lmtPrice) if kind in ("limit", "stop_limit") else None
            result.append(OpenOrder(
                symbol=app_symbol(contract.symbol) if contract.symbol else "",
                side=order.action.lower(), kind=kind, status=trade.orderStatus.status or "open",
                quantity=optional_amount(_float(order.totalQuantity)),
                filled=optional_amount(trade_report(trade)["filled"]),
                limit=optional_amount(limit) if contract.currency == "USD" else None,
                order_id=str(order.permId or order.orderId),
                ref=str(order.orderRef or ""),
                usd_stock=contract.secType == "STK" and contract.currency == "USD",
            ))
        return result

    def resolve_buy(self, ref: str):
        """Return a final quantity and price only for this account's exact buy."""
        self.connect()
        return self._call(self._resolve_buy(ref), self._request_timeout)

    async def _resolve_buy(self, ref: str):
        def matches(trade):
            order = trade.order
            return order.account == self.account and order.orderRef == ref and order.action == "BUY"

        for trade in self._trades.values():
            if matches(trade):
                report = trade_report(trade)
                if report["status"] in ("Cancelled", "ApiCancelled", "Filled"):
                    qty = report["filled"]
                    if qty >= 0 and (qty or report["status"] != "Filled"):
                        return qty, report["avg_fill_price"]
        # After a reconnect the old order id can be reused. Completed-order
        # callbacks carry filledQuantity on Order, not on OrderStatus.
        async with self._completed_orders_lock:
            completed = await self._require_ib().reqCompletedOrdersAsync(False)
        for trade in completed:
            if matches(trade) and trade.orderStatus.status in ("Cancelled", "ApiCancelled", "Filled"):
                qty = _float(trade.order.filledQuantity)
                if qty is not None and qty >= 0 and (qty or trade.orderStatus.status != "Filled"):
                    return qty, None  # reserve at the submitted limit
        return None

    def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        *,
        limit_price: Optional[float] = None,
        order_ref: str = "",
    ) -> int:
        """Send a DAY market order -- or a limit order at `limit_price` -- and
        return its order id. Placed is not filled: see `wait_for_order`."""
        if self.conn.readonly:
            raise OrderNotSent("Portfolio connection is read-only")
        side = side.lower()
        if side not in ("buy", "sell"):
            raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
        if quantity <= 0:
            raise ValueError(f"quantity must be positive, got {quantity!r}")
        try:
            self.connect()
        except IbkrError as exc:
            raise OrderNotSent(str(exc)) from exc
        return self._call(
            self._place(symbol.upper(), side, quantity, limit_price, order_ref),
            self._request_timeout * 2,
        )

    async def _place(self, symbol, side, quantity, limit_price, order_ref) -> int:
        try:
            ib = self._require_ib()
            contract = await self._contract(ib, symbol)
        except (IbkrError, TimeoutError) as exc:
            raise OrderNotSent(f"Could not qualify {symbol}: {exc}") from exc
        LimitOrder, MarketOrder, _ = _order_classes()
        action = "BUY" if side == "buy" else "SELL"
        if limit_price is None:
            order = MarketOrder(action, quantity)
        else:
            order = LimitOrder(action, quantity, round(float(limit_price), 2))
        order.tif = "DAY"
        order.account = self.account
        order.orderRef = order_ref
        logger.info(
            "%s: submitting %s %g %s%s", self.conn.venue, side, quantity, symbol,
            "" if limit_price is None else f" limit {limit_price:.2f}",
        )
        trade = ib.placeOrder(contract, order)
        order_id = int(trade.order.orderId)
        self._trades[order_id] = trade
        return order_id

    async def _contract(self, ib, symbol: str):
        """The qualified US stock contract for `symbol`, looked up once."""
        if symbol in self._contracts:
            return self._contracts[symbol]
        _, _, Stock = _order_classes()
        found = await asyncio.wait_for(
            ib.qualifyContractsAsync(Stock(ib_symbol(symbol), "SMART", "USD")),
            self._request_timeout,
        )
        found = [c for c in (found or []) if c is not None and getattr(c, "conId", 0)]
        if not found:
            raise IbkrError(
                f"IBKR found no single US-dollar stock {symbol} (unknown or ambiguous symbol)"
            )
        self._contracts[symbol] = found[0]
        return found[0]

    def wait_for_order(self, order_id: int, timeout_sec: float) -> dict:
        """Wait until the order is done or `timeout_sec` passes, then return
        `trade_report` for it. Never cancels."""
        return self._call(
            self._wait(order_id, timeout_sec),
            timeout_sec + self._commission_wait + self._request_timeout,
        )

    async def _wait(self, order_id: int, timeout_sec: float) -> dict:
        trade = self._trade(order_id)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_sec
        while trade.orderStatus.status not in DONE_ORDER_STATUSES and loop.time() < deadline:
            await asyncio.sleep(_ORDER_POLL_SEC)
        # Commission reports trail their executions.
        deadline = loop.time() + self._commission_wait
        while (
            trade.fills
            and not trade_report(trade)["commission_complete"]
            and loop.time() < deadline
        ):
            await asyncio.sleep(_ORDER_POLL_SEC)
        return trade_report(trade)

    def cancel_order(self, order_id: int, wait_sec: float) -> dict:
        """Cancel the order if it is still working, wait up to `wait_sec` for
        it to end, and return how it ended -- which can be filled: an order
        can fill between the last look and the cancel."""
        if self.conn.readonly:
            raise IbkrError("Portfolio connection is read-only")
        return self._call(
            self._cancel(order_id, wait_sec),
            wait_sec + self._commission_wait + self._request_timeout,
        )

    async def _cancel(self, order_id: int, wait_sec: float) -> dict:
        trade = self._trade(order_id)
        if trade.orderStatus.status not in DONE_ORDER_STATUSES:
            self._require_ib().cancelOrder(trade.order)
        return await self._wait(order_id, wait_sec)

    def _trade(self, order_id: int):
        trade = self._trades.get(int(order_id))
        if trade is None:
            raise IbkrError(
                f"{self.conn.venue}: order {order_id} is not one this connection "
                "placed (the connection was re-established since)"
            )
        return trade


def _quiet_disconnect(ib) -> None:
    try:
        ib.disconnect()
    except Exception:
        pass


# --- one client per gateway --------------------------------------------------------

_clients: dict[tuple, IbkrClient] = {}
_clients_lock = threading.Lock()
# Whether `client_for` looks for a client left running by the code before a
# Streamlit reload (tests turn it off: their clients are not the app's).
ADOPT_RUNNING = True


def _running_client(key: tuple):
    """A client for `key` still running from before a module reload, if any.

    Saving an app file makes Streamlit evict every app module, so the
    registry below starts empty while the old client -- its thread, its
    connection, its client id -- is still up and may be serving a running
    agent's broker. Opening a second connection would only take the next
    client id; adopting the first keeps one connection per gateway. Only a
    client of the same PROTOCOL is adopted: older code with another interface
    is left to the agent that holds it.
    """
    for thread in threading.enumerate():
        client = getattr(thread, "ibkr_client", None)
        if client is None or not thread.is_alive():
            continue
        if getattr(client, "PROTOCOL", None) != IbkrClient.PROTOCOL:
            continue
        if getattr(client, "key", None) == key and not getattr(client, "closed", True):
            return client
    return None


def client_for(conn: IbkrConnection) -> IbkrClient:
    """The process's client for this gateway and account, made on first use.
    Not connected yet: the caller calls `connect()`."""
    with _clients_lock:
        client = _clients.get(conn.key)
        if client is None or not client.alive:
            client = (_running_client(conn.key) if ADOPT_RUNNING else None) or IbkrClient(conn)
            _clients[conn.key] = client
        return client


def release(client: IbkrClient) -> None:
    """Close a client and forget it, so nothing keeps a connection to an
    account the app refused to trade."""
    with _clients_lock:
        if _clients.get(client.key) is client:
            del _clients[client.key]
    client.close()
