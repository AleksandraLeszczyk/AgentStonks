"""
Order execution abstraction.

`DecisionTracker` talks to a `Broker`, not directly to Alpaca, so the same
decision-tracking logic serves three very different places an order can go:

    PaperBroker   real prices, invented fills, nothing leaves the process
    SimBroker     (simlab) fills against a stored historical tape
    AlpacaBroker  a real order to Alpaca, paper or live account
    IbkrBroker    a real order to Interactive Brokers, through TWS / IB Gateway

The first two are *simulated*: they always say yes, at the price asked, for the
quantity asked. The real ones can say no. That difference is the whole reason
`is_simulated` exists -- a simulated broker lets the local ledger stay the
record of truth, while a real one makes the broker's account the truth and
demotes the ledger to a mirror of it. See `DecisionTracker.record_trade`.
"""
from __future__ import annotations

import abc
import logging
import math
import uuid

import requests

from . import cash_orders, ibkr_trading, trading_rest
from .cash_orders import OpenOrder, number, optional_amount
from .config import ORDER_FILL_TIMEOUT_SEC
from .ibkr_trading import IbkrError
from .rest import fetch_latest_trade
from .trading_rest import TradingCredentials, TradingError

logger = logging.getLogger(__name__)

# What an account *read* can fail with: Alpaca refusing (TradingError) or the
# request never getting an answer -- a timeout or dropped connection raises
# requests' own exceptions, which TradingError does not cover. Orders are left
# out on purpose: a POST that timed out may still have reached Alpaca, so it is
# not the same thing as a rejection.
_ACCOUNT_READ_FAILURES = (TradingError, requests.RequestException)


class Broker(abc.ABC):
    @abc.abstractmethod
    def get_current_price(self, symbol: str, key: str, secret: str, feed: str = "iex") -> float:
        """Return a fresh current price for `symbol`, independent of any cached data."""

    @abc.abstractmethod
    def submit_order(self, symbol: str, side: str, quantity: float, price: float) -> dict:
        """Execute an order and return a fill report.

        The report carries `status` ("filled" | "rejected" | "partial" | ...),
        `filled_qty` and `filled_price`. A simulated broker echoes back what it
        was asked for; a real one reports what the venue actually did, which may
        be less, at a different price, or nothing at all.

        A limit is passed as a keyword, `limit_price=`, and only when there is
        one -- a simulated broker never sees it, because `DecisionTracker`
        applies the limit to the quoted price itself before asking (see
        `record_trade`).
        """

    @property
    def is_simulated(self) -> bool:
        """True when fills are invented locally and no order leaves the process.

        `DecisionTracker` uses this to decide who owns the cash balance: itself,
        or the venue.
        """
        return True

    @property
    def venue(self) -> str:
        """Human name for where orders go, for logs and the UI badge."""
        return "local simulation"

    def account_snapshot(self) -> "dict | None":
        """Account cash, equity, signed positions and position_details keyed by
        ticker (avg_cost, last, market_value, open_pnl, open_pct as available).
        None for a simulation or a failed read."""
        return None

    def account_value(self) -> "float | None":
        """The venue's own total account value -- cash plus the market value of
        every position it holds -- or None when the local ledger is the only
        record there is.

        For equity-only callers. The dashboard needs the full account_snapshot.
        """
        return None

    def max_quantity(self, symbol: str, side: str, price: float) -> "float | None":
        """Largest quantity the venue would accept, or None for "no opinion"
        (the caller falls back to its own cash arithmetic)."""
        return None


class PaperBroker(Broker):
    """Mock broker: prices are real (fetched from Alpaca), but orders only
    mutate an in-memory ledger via DecisionTracker — no real trades are placed."""

    def get_current_price(self, symbol: str, key: str, secret: str, feed: str = "iex") -> float:
        trade = fetch_latest_trade(symbol, key, secret, feed)
        price = trade.get("p")
        if price is None:
            raise RuntimeError(f"No latest trade price available for {symbol}")
        return float(price)

    def submit_order(self, symbol: str, side: str, quantity: float, price: float) -> dict:
        return {"status": "filled", "filled_qty": quantity, "filled_price": price}


class CashBroker(Broker):
    """All external buys, including direct broker calls, pass the cash guard."""
    guards_buys = True

    def max_quantity(self, symbol: str, side: str, price: float) -> float | None:
        if side.lower() == "buy":
            return cash_orders.buy(self, symbol, None, price, preview=True).get("maximum", 0)
        snap = self.account_snapshot()
        if snap is None:
            return None
        return max(0.0, snap["positions"].get(symbol.upper(), 0.0))

    def submit_order(self, symbol, side, quantity, price, limit_price=None) -> dict:
        if side.lower() == "buy":
            return cash_orders.buy(self, symbol, quantity, price, limit_price)
        if side.lower() != "sell":
            raise ValueError(f"invalid side: {side}")
        return self._submit_order(symbol, "sell", quantity, price, limit_price,
                                  f"agentstonks-{uuid.uuid4().hex[:20]}")


class AlpacaBroker(CashBroker):
    """Routes orders to a real Alpaca account -- paper or live.

    Buys are cash-backed DAY limits for whole shares. A market sell can still
    queue or fill partially. Each report carries the actual quantity filled.

    The account is the source of truth for cash and positions. After every
    order this broker re-reads both, so the app's ledger converges on the
    broker's even when a fill lands differently than the request implied.
    """

    def __init__(
        self,
        creds: TradingCredentials,
        fill_timeout_sec: float = ORDER_FILL_TIMEOUT_SEC,
        sleep: "callable | None" = None,
    ) -> None:
        self.creds = creds
        self.fill_timeout_sec = fill_timeout_sec
        self._sleep = sleep
        # Asset tradability changes about as often as a listing does, so it is
        # fetched once per symbol per session rather than on every order.
        self._asset_cache: dict[str, dict] = {}

    # --- identity -------------------------------------------------------
    @property
    def is_simulated(self) -> bool:
        return False

    @property
    def venue(self) -> str:
        return self.creds.venue

    @property
    def is_live(self) -> bool:
        return self.creds.live

    # --- prices ---------------------------------------------------------
    def get_current_price(self, symbol: str, key: str, secret: str, feed: str = "iex") -> float:
        """Still the market-data API: the trading account does not publish a tape,
        and the app's own data credentials are what is entitled to read one."""
        trade = fetch_latest_trade(symbol, key, secret, feed)
        price = trade.get("p")
        if price is None:
            raise RuntimeError(f"No latest trade price available for {symbol}")
        return float(price)

    # --- account --------------------------------------------------------
    def account_snapshot(self) -> "dict | None":
        try:
            account = trading_rest.get_account(self.creds)
            cash, equity = float(account["cash"]), float(account["equity"])
            if not math.isfinite(cash) or not math.isfinite(equity):
                raise TradingError("Invalid account balances")
            buying_power = float(account.get("buying_power") or 0.0)
            # /positions can already be on a later tick than /account.
            # Keep the three account totals on the very same valuation.
            invested = None
            if account.get("long_market_value") is not None and account.get("short_market_value") is not None:
                invested = float(account["long_market_value"]) - abs(float(account["short_market_value"]))
                if not math.isfinite(invested):
                    raise TradingError("Invalid account market value")
            positions, details = trading_rest.position_snapshot(self.creds)
        except (*_ACCOUNT_READ_FAILURES, KeyError, TypeError, ValueError) as exc:
            # A failed read must not be mistaken for "the account is empty":
            # returning None leaves the ledger on its last known values rather
            # than zeroing cash and every position.
            logger.warning("%s: account snapshot failed: %s", self.venue, exc)
            return None
        return {
            "account_id": account.get("id"),
            "cash": cash,
            "positions": positions,
            "position_details": details,
            "invested": invested,
            "buying_power": buying_power,
            "equity": equity,
            "blocked": bool(
                account.get("trading_blocked")
                or account.get("account_blocked")
                or account.get("transfers_blocked")
            ),
            "status": account.get("status"),
        }

    def account_value(self) -> "float | None":
        """Alpaca's own equity for *this* account -- the paper account's or the
        live account's, never a blend: the host and key pair travel together in
        `self.creds`.

        This is the account's total value as Alpaca computes it, which is not
        the same thing as the app's ledger marked to market. It includes
        positions this session never opened, symbols the app does not stream
        (and therefore cannot price), and any cash movement that happened
        outside the app. Those are exactly the gaps that make a locally
        reconstructed number drift away from what the broker shows.
        """
        try:
            account = trading_rest.get_account(self.creds)
        except _ACCOUNT_READ_FAILURES as exc:
            # Same reasoning as account_snapshot: a failed read is not "the
            # account is worth nothing". The caller keeps its last good value.
            logger.warning("%s: account value read failed: %s", self.venue, exc)
            return None
        equity = account.get("equity")
        if equity is None:
            return None
        return float(equity)

    def asset(self, symbol: str) -> dict:
        symbol = symbol.upper()
        if symbol not in self._asset_cache:
            self._asset_cache[symbol] = trading_rest.get_asset(symbol, self.creds)
        return self._asset_cache[symbol]

    def normalize_quantity(self, symbol: str, quantity: float) -> float:
        """Round a requested quantity to something the venue will accept.

        The app sizes positions as a fraction of cash, so it asks for things like
        12.8371 shares. Alpaca takes that on a fractionable symbol and rejects it
        on any other, where the order has to be whole shares -- rounded *down*,
        since rounding up would spend money the sizing did not allow for.
        """
        if quantity <= 0:
            return 0.0
        try:
            fractionable = bool(self.asset(symbol).get("fractionable"))
        except TradingError as exc:
            # Unknown: treat as whole-share-only, the choice that cannot produce
            # a rejection.
            logger.warning("%s: asset lookup failed for %s: %s", self.venue, symbol, exc)
            fractionable = False
        if not fractionable:
            return float(int(quantity))
        return round(quantity, 9)

    def open_orders(self) -> list[OpenOrder]:
        result = []
        for order in trading_rest.open_orders(self.creds):
            if not isinstance(order, dict):
                raise TradingError("Invalid open order")
            symbol = order.get("symbol")
            result.append(OpenOrder(
                symbol=symbol.strip().upper() if isinstance(symbol, str) else "",
                side=str(order.get("side") or "").lower(),
                kind=str(order.get("type") or order.get("order_type") or ""),
                status=str(order.get("status") or "open"),
                quantity=optional_amount(order.get("qty")),
                filled=optional_amount(order.get("filled_qty", 0)),
                limit=optional_amount(order.get("limit_price")),
                order_id=str(order.get("id") or ""),
                ref=str(order.get("client_order_id") or ""),
                usd_stock=order.get("asset_class", "us_equity") == "us_equity",
            ))
        return result

    def resolve_buy(self, ref: str):
        order = trading_rest.get_order_by_reference(ref, self.creds)
        if (order["status"] not in trading_rest.TERMINAL_ORDER_STATUSES
                or order.get("client_order_id", ref) != ref or order.get("side", "buy") != "buy"):
            return None
        qty = number(order["filled_qty"])
        if qty < 0 or (order["status"] == "filled" and not qty):
            return None
        return qty, order.get("filled_avg_price")

    def _submit_order(self, symbol, side, quantity, price, limit_price, order_ref) -> dict:
        """All buys are capped. Cancel an unfilled limit and confirm its final state."""
        symbol = symbol.upper()
        qty = quantity if side == "buy" else self.normalize_quantity(symbol, quantity)
        if qty <= 0:
            return {
                "status": "rejected",
                "filled_qty": 0.0,
                "filled_price": price,
                "reason": (
                    f"{symbol} is not fractionable and the requested {quantity:.4f} "
                    "shares rounds down to zero whole shares"
                ),
            }
        limit = None if limit_price is None else _limit_cents(side, limit_price)
        try:
            order = trading_rest.submit_order(
                symbol, side, qty, self.creds,
                client_order_id=order_ref,
                **(
                    {"order_type": "limit", "limit_price": limit}
                    if limit is not None else {}
                ),
            )
        except TradingError as exc:
            if side == "buy" and exc.status not in (400, 401, 403, 422):
                raise  # ambiguous POST: keep the original reference
            return {
                "status": "rejected", "filled_qty": 0.0, "filled_price": price,
                "reason": str(exc),
            }

        if not order or not order.get("id"):
            raise TradingError("No order ID in submission response")
        order_id = str(order["id"])
        try:
            final = trading_rest.wait_for_fill(
                order_id, self.creds, self.fill_timeout_sec, sleep=self._sleep
            )
        except _ACCOUNT_READ_FAILURES as exc:
            logger.warning("%s: could not poll order %s: %s", self.venue, order_id, exc)
            final = order
        timed_out = final.get("status") not in trading_rest.TERMINAL_ORDER_STATUSES
        if limit is not None and timed_out:
            final = self._cancel_limit(order_id, final)

        filled_qty = float(final.get("filled_qty") or 0.0)
        filled_price = final.get("filled_avg_price")
        status = str(final.get("status") or "")
        report = {
            "status": "filled" if filled_qty > 0 else "rejected",
            "filled_qty": filled_qty,
            # Alpaca's average fill, not the pre-trade quote -- slippage between
            # the two is exactly what routing a real order is meant to reveal.
            "filled_price": float(filled_price) if filled_price else (limit if side == "buy" else price),
            "order_id": order_id,
            "broker_status": status,
        }
        if limit is not None:
            report["limit_price"] = limit
        if side == "buy" and timed_out:
            report["timed_out"] = True
        if side == "buy" and (status not in trading_rest.TERMINAL_ORDER_STATUSES
                              or final.get("filled_qty") is None
                              or (status == "filled" and not filled_qty)):
            report["pending"] = True
            report["status"] = "filled" if filled_qty else "pending"
            report["reason"] = f"Buy {order_ref} still unconfirmed ({status}). New buys blocked"
            return report
        if filled_qty <= 0:
            if limit is not None and status in ("canceled", "expired") and not final.get("reject_reason"):
                report["limit_missed"] = True
                report["reason"] = (
                    f"the ${limit:,.2f} limit was not reached within "
                    f"{self.fill_timeout_sec:.0f}s (order {status}); nothing filled"
                )
            else:
                report["reason"] = _no_fill_reason(final, status, self.fill_timeout_sec)
        elif filled_qty < qty:
            report["status"] = "filled"
            report["reason"] = (
                f"partial fill: {filled_qty:g} of {qty:g} shares "
                f"(order {status}); the rest is still with the broker"
                if limit is None else
                f"partial fill: {filled_qty:g} of {qty:g} shares at the "
                f"${limit:,.2f} limit; the rest was cancelled"
            )
        return report

    def _cancel_limit(self, order_id: str, last: dict) -> dict:
        """Cancel a limit order still working and return how it ended.

        The order can fill between the last poll and the cancel -- the venue
        then refuses the cancel -- so the answer is always read back rather
        than assumed to be "cancelled, nothing filled". A read that fails
        leaves the last one seen, which undercounts at worst; the next account
        sync takes the position from the broker either way.
        """
        try:
            trading_rest.cancel_order(order_id, self.creds)
        except _ACCOUNT_READ_FAILURES as exc:
            logger.info("%s: cancel of limit order %s refused: %s", self.venue, order_id, exc)
        try:
            final = trading_rest.wait_for_fill(
                order_id, self.creds, LIMIT_CANCEL_WAIT_SEC, sleep=self._sleep
            )
            if number(final.get("filled_qty") or 0) < number(last.get("filled_qty") or 0):
                # A contradictory cancellation must not erase a known partial
                # fill or authorize a replacement for the whole order.
                return last
            return final
        except _ACCOUNT_READ_FAILURES as exc:
            logger.warning("%s: could not re-read order %s: %s", self.venue, order_id, exc)
            return last


class IbkrBroker(CashBroker):
    """Routes orders to an Interactive Brokers account through TWS or IB
    Gateway (`ibkr_trading.IbkrClient`) -- paper or live, whichever account
    the gateway is logged in to (`trading_mode` has checked which).

    As on Alpaca, a working market sell is left with the broker. For a limit
    we request cancellation and check what actually filled.

    Two differences. IBKR charges a commission, and reports it per fill: it is
    passed on as the report's `commission`, which the tracker records as the
    fill's fee (the account's cash already has it taken out). And the API takes
    whole shares only, so a quantity is rounded down to one.

    Prices still come from the app's market-data API. A gateway's own quotes
    need a market-data subscription the account may not have, and the fill
    price that matters is the one IBKR reports back.
    """

    def __init__(self, client, fill_timeout_sec: float = ORDER_FILL_TIMEOUT_SEC) -> None:
        self.client = client
        self.fill_timeout_sec = fill_timeout_sec

    # --- identity -------------------------------------------------------
    @property
    def is_simulated(self) -> bool:
        return False

    @property
    def venue(self) -> str:
        return self.client.conn.venue

    @property
    def is_live(self) -> bool:
        return bool(self.client.conn.live)

    @property
    def account(self) -> str:
        return self.client.account

    # --- prices ---------------------------------------------------------
    def get_current_price(self, symbol: str, key: str, secret: str, feed: str = "iex") -> float:
        trade = fetch_latest_trade(symbol, key, secret, feed)
        price = trade.get("p")
        if price is None:
            raise RuntimeError(f"No latest trade price available for {symbol}")
        return float(price)

    # --- account --------------------------------------------------------
    def _state(self) -> "dict | None":
        try:
            state = self.client.account_state()
            if ibkr_trading.is_paper_account(state["account"]) == self.is_live:
                raise IbkrError("Gateway account does not match the selected venue")
            return state
        except IbkrError as exc:
            # Not "the account is empty": None leaves the ledger on its last
            # known values (see AlpacaBroker.account_snapshot).
            logger.warning("%s: account read failed: %s", self.venue, exc)
            return None

    def account_snapshot(self) -> "dict | None":
        state = self._state()
        if state is None:
            return None
        return {
            "account_id": state["account"],
            "usd_cash": state.get("usd_cash", state["cash"]),
            "cash": float(state["cash"]),
            "reported_cash": float(state.get("reported_cash", state["cash"])),
            "positions": dict(state["positions"]),
            "position_details": state.get("position_details", {}),
            "buying_power": float(state["buying_power"]),
            "equity": float(state["equity"]),
            # TWS has no "trading blocked" flag to read; a restricted account
            # shows up as rejected orders, each with IBKR's reason.
            "blocked": False,
            "status": f"account {state['account']}",
        }

    def account_value(self) -> "float | None":
        """IBKR's net liquidation value for this account, in dollars."""
        state = self._state()
        return None if state is None else float(state["equity"])

    def open_orders(self) -> list[OpenOrder]:
        return self.client.open_orders()

    def resolve_buy(self, ref: str):
        return self.client.resolve_buy(ref)

    def _submit_order(self, symbol, side, quantity, price, limit_price, order_ref) -> dict:
        """Place a DAY order at IBKR and report actual fills and commission."""
        symbol = symbol.upper()
        qty = float(math.floor(quantity + 1e-9)) if quantity > 0 else 0.0
        if qty <= 0:
            return {
                "status": "rejected", "filled_qty": 0.0, "filled_price": price,
                "reason": f"IBKR takes whole shares and {quantity:.4f} rounds down to none",
            }
        limit = None if limit_price is None else _limit_cents(side, limit_price)
        try:
            order_id = self.client.place_order(
                symbol, side, qty, limit_price=limit,
                order_ref=order_ref,
            )
        except (IbkrError, ValueError) as exc:
            if side == "buy" and not isinstance(exc, (ibkr_trading.OrderNotSent, ValueError)):
                raise  # could have been sent before the socket stopped responding
            return {
                "status": "rejected", "filled_qty": 0.0, "filled_price": price,
                "reason": str(exc),
            }

        try:
            final = self.client.wait_for_order(order_id, self.fill_timeout_sec)
            # An order TWS holds on a validation warning -- the API set to
            # read-only, a precautionary limit -- will not move on its own;
            # cancelled, like a limit nobody reached, rather than left to fill
            # some time after nobody is watching it.
            stuck = final["status"] == "ValidationError"
            timed_out = not final["done"]
            if not final["done"] and (limit is not None or stuck):
                final = self._cancel(order_id, final)
        except IbkrError as exc:
            logger.warning("%s: could not follow order %s: %s", self.venue, order_id, exc)
            if side == "buy":
                timed_out = True
                final = self.client.cancel_order(order_id, LIMIT_CANCEL_WAIT_SEC)
            else:
                return {
                    "status": "unknown", "filled_qty": 0.0, "filled_price": price,
                    "order_id": str(order_id), "reason": str(exc),
                }

        filled_qty = float(final["filled"])
        avg = final["avg_fill_price"]
        status = final["status"]
        report = {
            "status": "filled" if filled_qty > 0 else "rejected",
            "filled_qty": filled_qty,
            # IBKR's average fill, not the pre-trade quote.
            "filled_price": float(avg) if avg else (limit if side == "buy" else price),
            "order_id": str(order_id),
            "broker_status": status,
            "commission": float(final["commission"]),
        }
        if limit is not None:
            report["limit_price"] = limit
        if side == "buy" and timed_out:
            report["timed_out"] = True
        if side == "buy" and (not final["done"] or status == "Inactive"
                              or (status == "Filled" and not filled_qty)):
            report["pending"] = True
            report["status"] = "filled" if filled_qty else "pending"
            failure = final.get("cancel_failed")
            note = f"cancel could not be sent ({failure})" if failure else "cancel not confirmed"
            report["reason"] = f"{note}. Buy {order_ref} may still be working. New buys blocked"
            return report
        if filled_qty <= 0:
            if final.get("cancel_failed"):
                # Not `limit_missed`: the order may still be resting at IBKR,
                # and a caller that took it as missed could send another.
                report["reason"] = (
                    f"nothing filled within {self.fill_timeout_sec:.0f}s and the cancel "
                    f"could not be sent ({final['cancel_failed']}); the order may still "
                    "be working at IBKR until the connection is back, when it is "
                    "cancelled. The next account sync picks up any fill"
                )
            elif limit is not None and not final["message"]:
                report["limit_missed"] = True
                report["reason"] = (
                    f"the ${limit:,.2f} limit was not reached within "
                    f"{self.fill_timeout_sec:.0f}s (order {status}); nothing filled"
                )
            else:
                report["reason"] = _ibkr_no_fill_reason(final, self.fill_timeout_sec)
        elif filled_qty < qty:
            report["reason"] = (
                f"partial fill: {filled_qty:g} of {qty:g} shares "
                f"(order {status}); the rest is still with the broker"
                if limit is None and not final["done"] else
                f"partial fill: {filled_qty:g} of {qty:g} shares "
                f"(order {status}); the rest was cancelled"
            )
        if filled_qty > 0 and not final["commission_complete"]:
            report["commission_pending"] = True
            logger.info(
                "%s: order %s reported before all its commission reports arrived",
                self.venue, order_id,
            )
        return report

    def _cancel(self, order_id: int, last: dict) -> dict:
        """Cancel a working order and return how it ended (it may have filled
        meanwhile). When the cancel cannot be sent, the last state seen comes
        back marked `cancel_failed`; the client cancels the order on its next
        connection (`IbkrClient._cancel_orphans`)."""
        try:
            final = self.client.cancel_order(order_id, LIMIT_CANCEL_WAIT_SEC)
            return last if final["filled"] < last["filled"] else final
        except IbkrError as exc:
            logger.warning("%s: cancel of order %s failed: %s", self.venue, order_id, exc)
            return {**last, "cancel_failed": str(exc)}


def _ibkr_no_fill_reason(final: dict, timeout_sec: float) -> str:
    """Why an IBKR order produced nothing, in IBKR's words where it has any."""
    if final.get("message"):
        return str(final["message"])
    status = final.get("status") or "unknown"
    if not final.get("done"):
        held = f", held: {final['why_held']}" if final.get("why_held") else ""
        return (
            f"still working after {timeout_sec:.0f}s (order {status}{held}) — it was "
            "NOT cancelled and may yet fill; the next account sync will pick it up"
        )
    return f"order finished as {status} with nothing filled"


#: How long a cancelled limit order is polled for its final state.
LIMIT_CANCEL_WAIT_SEC = 5.0


def _limit_cents(side: str, limit_price: float) -> float:
    """The limit rounded to a cent the venue accepts, on the side of the limit
    it is a limit on: a buy never above it, a sell never below. A plain round
    could put a buy limit half a cent over the level it was asked not to pay
    more than. The inner round absorbs float noise (315.82 x 100 is not quite
    31582) so an exact cent is not pushed a cent away."""
    cents = round(limit_price * 100, 6)
    cents = math.floor(cents) if side.lower() == "buy" else math.ceil(cents)
    return cents / 100


def _no_fill_reason(order: dict, status: str, timeout_sec: float) -> str:
    """Why an order produced nothing, in the venue's words where it has any."""
    if order.get("reject_reason"):
        return str(order["reject_reason"])
    if status in ("new", "accepted", "pending_new", "partially_filled"):
        return (
            f"still working after {timeout_sec:.0f}s (order {status}) — it was NOT "
            "cancelled and may yet fill; the next account sync will pick it up"
        )
    return f"order finished as {status or 'unknown'} with nothing filled"
