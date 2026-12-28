"""Cash-only buy admission shared by the two external brokers.

A file lock serializes the preflight and submission across trackers, Streamlit
reloads and processes sharing the data directory. The small account journal
survives a crash even between sending an order and learning its broker ID.
Sells never acquire this lock.
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_CEILING, ROUND_DOWN, Decimal, InvalidOperation
from pathlib import Path

from filelock import FileLock, Timeout

from .market_hours import MARKET_TZ
from .trading_costs import ALPACA_EQUITY_FEES

logger = logging.getLogger(__name__)
ORDER_DIR = Path(__file__).resolve().parents[1] / "data" / "order_state"
CENT = Decimal("0.01")


def number(value) -> Decimal:
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("Non-finite broker amount")
    return result


def optional_amount(value) -> Decimal | None:
    """Keep an order visible even when the venue gives no usable size or price."""
    if value is None:
        return None
    try:
        return number(value)
    except (ValueError, InvalidOperation):
        return None


@dataclass(frozen=True)
class OpenOrder:
    """One broker-reported working order, including sells and unpriced buys."""
    symbol: str
    side: str
    kind: str
    status: str
    quantity: Decimal | None
    filled: Decimal | None
    limit: Decimal | None
    order_id: str
    ref: str
    usd_stock: bool

    @property
    def remaining(self) -> Decimal | None:
        if self.quantity is None or self.filled is None or not 0 <= self.filled <= self.quantity:
            return None
        return self.quantity - self.filled

    def reserve(self, broker) -> Decimal | None:
        if self.side == "sell":
            return Decimal(0)
        qty = self.remaining
        if (self.side != "buy" or not self.symbol or not self.usd_stock
                or self.kind not in ("limit", "stop_limit") or not qty
                or self.limit is None or self.limit <= 0):
            return None
        return qty * self.limit + _fee(broker, qty)


def _fee(broker, qty: Decimal) -> Decimal:
    if broker.venue.startswith("IBKR"):
        # US stock commission minimum plus a per-share allowance for routing,
        # clearing and regulatory charges. Never count rebates as cash.
        return (max(Decimal(1), qty * Decimal("0.005")) + qty * CENT).quantize(
            CENT, rounding=ROUND_CEILING
        )
    if broker.is_live:
        return (qty * number(ALPACA_EQUITY_FEES.cat_per_share)).quantize(CENT, rounding=ROUND_CEILING)
    return Decimal(0)


def _affordable(broker, budget: Decimal, limit: Decimal) -> int:
    # Binary search also handles a minimum commission and exact-cent boundaries.
    low, high = 0, max(0, int(budget // limit))
    while low < high:
        qty = (low + high + 1) // 2
        if limit * qty + _fee(broker, Decimal(qty)) <= budget:
            low = qty
        else:
            high = qty - 1
    return low


def _save(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _journal(broker, snap) -> Path:
    key = uuid.uuid5(uuid.NAMESPACE_URL, f"{broker.venue}/{snap['account_id']}")
    return ORDER_DIR / f"{key}.json"


def _fee_hold(state) -> Decimal:
    """Keep today's unposted charges separate from any delay in the principal debit."""
    today = datetime.now(MARKET_TZ).date().isoformat()
    if state.get("fee_day") != today:
        state.update(fee_day=today, fee_hold="0")
    return number(state["fee_hold"])


def _settle(state, broker, qty, price, *, late: bool, commission=0, fees_final=False) -> None:
    order = state.pop("pending")
    qty = number(qty)
    if qty < number(order.get("filled", 0)) or qty > number(order["qty"]):
        raise ValueError("Broker fill quantity conflicts with the order")
    if not qty:
        return
    # The next account read can still show the cash from before this fill.
    # Keep a running ceiling across several fills between balance updates.
    unit_price = number(price or order["limit"])
    if unit_price <= 0:
        raise ValueError("Invalid fill price")
    cost = qty * unit_price
    charge = max(number(commission), 0)
    state["ceiling"] = str(number(order["cash"]) - cost - charge)
    if not fees_final:
        state["fee_hold"] = str(_fee_hold(state) + max(0, _fee(broker, qty) - charge))
    if late:
        state["late"][order["symbol"]] = {
            "before": order["position"], "seen": order.get("seen", False),
        }


def _available(state, snap):
    pending = state.get("pending")
    if pending and snap["positions"].get(pending["symbol"], 0) > pending["position"]:
        pending["seen"] = True
    for ticker, fill in list(state["late"].items()):
        if snap["positions"].get(ticker, 0) > fill["before"]:
            fill["seen"] = True
        elif fill["seen"]:
            # A delayed entry is not a fresh signal to add to the same holding.
            del state["late"][ticker]
    cash = number(snap["cash"])
    reported = number(snap.get("reported_cash", cash))
    cash = min(cash, reported, number(snap.get("usd_cash", cash)))
    if "ceiling" in state:
        if reported <= number(state["ceiling"]):
            del state["ceiling"]
        else:
            cash = min(cash, number(state["ceiling"]))
    return cash


def _budget(broker, snap, state, orders, *, recheck=True):
    """One calculation for the Portfolio tab and the final pre-submit check.

    Buying power may already include the broker's own reservations. Apply it
    as a separate cap so the same order is never deducted twice.
    """
    pending = state.get("pending")
    working = pending and any(o.side == "buy" and o.ref == pending["ref"] for o in orders)
    if pending and not working and recheck:
        # Even an empty open list cannot prove cancellation. The original
        # reference must be confirmed terminal before releasing the hold.
        try:
            result = broker.resolve_buy(pending["ref"])
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, InvalidOperation):
            result = None
        if result is not None:
            _settle(state, broker, *result, late=True)
            pending = None
    cash = _available(state, snap)
    rows = [(order, order.reserve(broker)) for order in orders]
    reserved = sum((amount for _, amount in rows if amount is not None), Decimal(0))
    fees = _fee_hold(state)
    power = number(snap["buying_power"])
    reason = None
    if any(amount is None for _, amount in rows):
        reserved = None
        reason = "The maximum cost of a pending buy is unknown."
    if snap.get("blocked"):
        reason = "The broker has restricted this account."
    if pending:
        reason = f"Awaiting confirmation of the {pending['symbol']} buy `{pending['ref']}`."
        if not working:
            reserved = None  # no reliable remaining quantity
    available = Decimal(0) if reason else max(Decimal(0), min(cash - reserved - fees, power))
    return {
        "orders": rows, "reserved": reserved, "available": available,
        "cash_limit": cash, "buying_power": power, "fee_hold": fees,
        "blocked": reason, "restricted_symbols": sorted(state["late"]),
    }


def portfolio_budget(broker, snap, orders, *, recheck: bool = True) -> dict | None:
    """Project the cash guard on a private journal copy. Never send, cancel,
    clear a pending reference or take the submission lock for a display read.
    """
    if orders is None or not snap.get("account_id"):
        return None
    path = _journal(broker, snap)
    state = json.loads(path.read_text()) if path.exists() else {"late": {}}
    return _budget(broker, snap, state, orders, recheck=recheck)


def observe(broker, snap, read_started_ns: int) -> None:
    """Remember confirmed debits and position changes even between buy signals.

    A whole round trip may happen before the next buy. An account refresh
    never submits, cancels or releases an unconfirmed order.
    """
    path = _journal(broker, snap)
    try:
        if not path.exists():
            return
        with FileLock(ORDER_DIR / f"{broker.venue}.lock", timeout=0):
            if path.stat().st_mtime_ns > read_started_ns:
                return  # this snapshot predates a change to the journal
            previous = path.read_text()
            state = json.loads(previous)
            _available(state, snap)
            if json.dumps(state) != previous:
                _save(path, state)
    except Timeout:
        pass  # next buy will check again
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation) as exc:
        logger.warning("%s: could not update cash reservation: %s", broker.venue, exc)


def _refusal(price, reason, *, ref=None) -> dict:
    return {
        "status": "pending" if ref else "rejected", "filled_qty": 0.0, "filled_price": price,
        "reason": reason, "order_ref": ref,
    }


def buy(broker, symbol, quantity, price, limit_price=None, *, preview=False) -> dict:
    """Submit at most one bounded buy. A preview only returns the cash ceiling."""
    symbol = symbol.strip().upper()
    ref = None
    try:
        limit = number(price if limit_price is None else limit_price).quantize(CENT, rounding=ROUND_DOWN)
        if not symbol or limit <= 0 or number(price) <= 0:
            raise ValueError("Invalid buy price")
        ORDER_DIR.mkdir(parents=True, exist_ok=True)
        # Reject a competing signal immediately instead of queuing a second buy.
        with FileLock(ORDER_DIR / f"{broker.venue}.lock", timeout=0):
            orders = broker.open_orders()
            snap = broker.account_snapshot()
            if not snap or snap.get("blocked") or not snap.get("account_id"):
                raise ValueError("Account blocked or cash and positions unavailable")
            path = _journal(broker, snap)
            previous = path.read_text() if path.exists() else None
            state = json.loads(previous) if previous is not None else {"late": {}}
            budget = _budget(broker, snap, state, orders)
            if previous is not None and json.dumps(state) != previous:
                _save(path, state)
            if symbol in state["late"]:
                raise ValueError(f"Earlier {symbol} buy filled after timeout. Duplicate entry blocked")
            if budget["blocked"]:
                raise ValueError(budget["blocked"])
            if any(order.side == "buy" and order.symbol == symbol for order in orders):
                raise ValueError(f"A {symbol} buy is already working")
            maximum = _affordable(broker, budget["available"], limit)
            if preview:
                return {"maximum": maximum}
            qty = min(int(number(quantity)), maximum)
            if qty < 1:
                raise ValueError("No whole shares affordable with available cash after pending buys and fees")
            order_ref = f"agentstonks-{uuid.uuid4().hex[:20]}"
            state["pending"] = {
                "ref": order_ref, "symbol": symbol, "qty": qty,
                "cash": str(budget["cash_limit"]), "limit": str(limit),
                "position": snap["positions"].get(symbol, 0),
            }
            _save(path, state)
            ref = order_ref
            report = broker._submit_order(symbol, "buy", qty, price, float(limit), ref)
            report["order_ref"] = ref
            if report["status"] in ("pending", "unknown") or report.get("pending"):
                if report["filled_qty"]:
                    state["pending"]["filled"] = report["filled_qty"]
                    _save(path, state)
                return report
            _settle(
                state, broker, report["filled_qty"], report["filled_price"],
                late=report.get("timed_out", False), commission=report.get("commission", 0),
                fees_final="commission" in report and not report.get("commission_pending"),
            )
            try:
                _save(path, state)
            except OSError:
                # The durable pre-submit reference remains for the next check.
                logger.exception("%s: could not persist final state for %s", broker.venue, ref)
            return report
    except Timeout:
        return _refusal(price, "Another buy is being checked or submitted")
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation, RuntimeError) as exc:
        if ref:
            logger.warning("%s: buy %s unconfirmed: %s", broker.venue, ref, exc)
            return _refusal(price, f"Buy {ref} unconfirmed. New buys blocked pending reconciliation", ref=ref)
        return _refusal(price, f"Buy not sent: {exc}")
