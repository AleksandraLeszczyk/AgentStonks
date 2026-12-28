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


@dataclass(frozen=True)
class WorkingBuy:
    symbol: str
    remaining: Decimal
    limit: Decimal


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


def _reconcile(broker, state, snap):
    """Never infer cancellation from a missing order or a timeout."""
    pending = state.get("pending")
    if pending:
        result = broker.resolve_buy(pending["ref"])
        if result is None:
            raise ValueError(f"{pending['symbol']} buy {pending['ref']} is still unconfirmed")
        qty, price = result
        _settle(state, broker, qty, price, late=True)
    return _available(state, snap)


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
            open_buys = broker.open_buys()
            snap = broker.account_snapshot()
            if not snap or snap.get("blocked") or not snap.get("account_id"):
                raise ValueError("Account blocked or cash and positions unavailable")
            path = _journal(broker, snap)
            previous = path.read_text() if path.exists() else None
            state = json.loads(previous) if previous is not None else {"late": {}}
            cash = _reconcile(broker, state, snap)
            if previous is not None and json.dumps(state) != previous:
                _save(path, state)
            if symbol in state["late"]:
                raise ValueError(f"Earlier {symbol} buy filled after timeout. Duplicate entry blocked")
            reserved = _fee_hold(state)
            for order in open_buys:
                if order.symbol == symbol:
                    raise ValueError(f"A {symbol} buy is already working")
                if order.remaining <= 0 or order.limit <= 0:
                    raise ValueError("Cannot price a pending buy")
                reserved += order.remaining * order.limit + _fee(broker, order.remaining)
            budget = min(cash - reserved, number(snap["buying_power"]))
            maximum = _affordable(broker, budget, limit)
            if preview:
                return {"maximum": maximum}
            qty = min(int(number(quantity)), maximum)
            if qty < 1:
                raise ValueError("No whole shares affordable with available cash after pending buys and fees")
            order_ref = f"agentstonks-{uuid.uuid4().hex[:20]}"
            state["pending"] = {
                "ref": order_ref, "symbol": symbol, "qty": qty, "cash": str(cash), "limit": str(limit),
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
