"""
What Alpaca would charge for the ledger's fills.

Alpaca charges no commission on US-listed stocks and ETFs traded through the
API. What it does charge are the regulatory fees it passes through:

* SEC transaction fee (Section 31): sells only, a rate times the sale's value.
* FINRA Trading Activity Fee (TAF): sells only, per share sold, capped per
  trade. Alpaca's schedule lists it at $0 a share at present.
* FINRA Consolidated Audit Trail fee (CAT): buys and sells, per executed
  equivalent share -- one share of an NMS stock is one.

Each is computed on the exact executed quantity, then added up per fee type,
per account, per day, and each day's total is rounded UP to the cent. They
accrue in the account's balances intraday and are posted at the end of the
day. So one fill has no fee of its own in whole cents: `per_fill` below is its
exact share, and the totals are what the day's rounding makes of them.

The local simulation charges a fill what it adds to those rounded day
totals (`charge_on_fill`), so its ledger pays to the cent what the estimate
says. A paper account is charged none of this (Alpaca's paper trading docs list
regulatory fees among what paper trading does not account for): on paper the
estimate is what a live account would have paid for the same fills.

Rates are from Alpaca's Brokerage Fee Schedule ("BrokFeeSched", dated
2026-11-17, files.alpaca.markets/disclosures/library/BrokFeeSched.pdf). They
change -- the SEC resets its rate at least once a year -- so they are kept in
one place, `ALPACA_EQUITY_FEES`, with the date they were read.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Iterable, Optional

import pandas as pd

from . import market_hours


@dataclass(frozen=True)
class FeeSchedule:
    """Pass-through fees on US equity trades. Rates in dollars."""

    as_of: str
    # Times the sale's value (price × shares), sells only.
    sec_rate: float
    # Per share sold, capped at `taf_max_per_trade` a trade (None: no cap).
    taf_per_share: float
    taf_max_per_trade: Optional[float]
    # Per share bought or sold.
    cat_per_share: float


ALPACA_EQUITY_FEES = FeeSchedule(
    as_of="2026-11-17",
    sec_rate=0.0000206,
    taf_per_share=0.0,
    taf_max_per_trade=None,
    cat_per_share=0.000003,
)

# Every fee type, in the order the Portfolio tab lists them.
FEE_KINDS: tuple[str, ...] = ("sec", "taf", "cat")
FEE_LABELS: dict[str, str] = {"sec": "SEC fee", "taf": "FINRA TAF", "cat": "CAT fee"}


def fee_model_name(schedule: FeeSchedule = ALPACA_EQUITY_FEES) -> str:
    """How a ledger or a stored run names these fees: "alpaca <schedule date>"."""
    return f"alpaca {schedule.as_of}"


def charged_kinds(schedule: FeeSchedule = ALPACA_EQUITY_FEES) -> list[str]:
    """The fee types `schedule` charges anything for, so a fee at $0 a share
    is not shown as a column of zeros."""
    rates = {"sec": schedule.sec_rate, "taf": schedule.taf_per_share, "cat": schedule.cat_per_share}
    return [k for k in FEE_KINDS if rates[k] > 0]


def fill_fees(
    action: str, shares: float, price: float, schedule: FeeSchedule = ALPACA_EQUITY_FEES
) -> dict[str, float]:
    """One fill's fees by type, exact (not rounded): {"sec", "taf", "cat"}."""
    shares = abs(float(shares))
    sell = action == "sell"
    taf = shares * schedule.taf_per_share if sell else 0.0
    if schedule.taf_max_per_trade is not None:
        taf = min(taf, schedule.taf_max_per_trade)
    return {
        "sec": shares * float(price) * schedule.sec_rate if sell else 0.0,
        "taf": taf,
        "cat": shares * schedule.cat_per_share,
    }


def round_up_cent(amount: float) -> float:
    """`amount` rounded up to the cent, as Alpaca rounds a day's fee total.
    Float noise is cleared first, so $0.21 stays $0.21 rather than going to
    $0.22 on a 20.999999999 cents."""
    if amount <= 0:
        return 0.0
    return math.ceil(round(amount * 100, 6)) / 100


def charge_on_fill(
    earlier: Iterable[tuple[str, float, float]],
    action: str,
    shares: float,
    price: float,
    schedule: FeeSchedule = ALPACA_EQUITY_FEES,
) -> float:
    """What one fill adds to the fees Alpaca posts for its day, given the
    day's `earlier` fills as (action, shares, price): per fee type, the day's
    running total rounded up to the cent after the fill, less the same before
    it. So a day's charges add up to exactly what `estimate_fees` gives for
    the day -- the first share bought pays the CAT fee's whole cent, and the
    next few hundred thousand nothing."""
    before = dict.fromkeys(FEE_KINDS, 0.0)
    for a, q, p in earlier:
        for kind, amount in fill_fees(a, q, p, schedule).items():
            before[kind] += amount
    fees = fill_fees(action, shares, price, schedule)
    return round(
        sum(round_up_cent(before[k] + fees[k]) - round_up_cent(before[k]) for k in FEE_KINDS), 2
    )


def _is_fill(decision: dict) -> bool:
    return (
        decision.get("status") == "filled"
        and decision.get("action") in ("buy", "sell")
        and decision.get("price") is not None
        and float(decision.get("filled_quantity") or 0.0) > 0
    )


def et_day(ts: "str | datetime") -> date:
    """The ET day of a ledger timestamp (UTC, as `clock.now()` writes it; a
    naive one is read as UTC) -- the day Alpaca adds a fee up over."""
    if isinstance(ts, datetime):
        stamp = ts
    else:
        try:
            stamp = datetime.fromisoformat(str(ts))
        except ValueError:
            stamp = pd.Timestamp(ts).to_pydatetime()
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(market_hours.MARKET_TZ).date()


@dataclass
class FeeEstimate:
    """What Alpaca would charge for a set of fills.

    `total` and `by_kind` are as Alpaca posts them: each fee type's daily sum
    rounded up to the cent. `accrued` is the exact sum before that rounding.
    `by_symbol` splits each day's rounded totals over the symbols in
    proportion to what each accrued, so the symbols add up to `total`.
    `per_fill` is each fill's exact fees, in the order the fills were given
    (0.0 for a decision that is not a fill)."""

    schedule: FeeSchedule
    total: float = 0.0
    by_kind: dict[str, float] = field(default_factory=lambda: dict.fromkeys(FEE_KINDS, 0.0))
    accrued: float = 0.0
    by_symbol: dict[str, float] = field(default_factory=dict)
    by_symbol_kind: dict[str, dict[str, float]] = field(default_factory=dict)
    by_day: dict[date, float] = field(default_factory=dict)
    per_fill: list[float] = field(default_factory=list)
    fills: int = 0
    traded_value: float = 0.0
    sold_value: float = 0.0
    traded_by_symbol: dict[str, float] = field(default_factory=dict)

    @property
    def bps(self) -> Optional[float]:
        """`total` in basis points of the value traded (buys and sells)."""
        return self.total / self.traded_value * 1e4 if self.traded_value else None


def estimate_fees(
    decisions: list[dict], schedule: FeeSchedule = ALPACA_EQUITY_FEES
) -> FeeEstimate:
    """Alpaca's pass-through fees on `decisions`' fills (ledger decision dicts:
    symbol, action, filled_quantity, price, ts, status)."""
    est = FeeEstimate(schedule=schedule)
    # (day, kind) -> {symbol: exact fees}
    accrued: dict[tuple[date, str], dict[str, float]] = {}
    for d in decisions:
        if not _is_fill(d):
            est.per_fill.append(0.0)
            continue
        symbol = str(d.get("symbol") or "")
        shares = float(d["filled_quantity"])
        price = float(d["price"])
        fees = fill_fees(d["action"], shares, price, schedule)
        est.per_fill.append(sum(fees.values()))
        est.fills += 1
        value = shares * price
        est.traded_value += value
        est.traded_by_symbol[symbol] = est.traded_by_symbol.get(symbol, 0.0) + value
        if d["action"] == "sell":
            est.sold_value += value
        day = et_day(d["ts"])
        for kind, amount in fees.items():
            if amount > 0:
                per_symbol = accrued.setdefault((day, kind), {})
                per_symbol[symbol] = per_symbol.get(symbol, 0.0) + amount

    for symbol in est.traded_by_symbol:
        est.by_symbol[symbol] = 0.0
        est.by_symbol_kind[symbol] = dict.fromkeys(FEE_KINDS, 0.0)
    for (day, kind), per_symbol in accrued.items():
        exact = sum(per_symbol.values())
        charged = round_up_cent(exact)
        est.accrued += exact
        est.total += charged
        est.by_kind[kind] += charged
        est.by_day[day] = est.by_day.get(day, 0.0) + charged
        for symbol, amount in per_symbol.items():
            share = charged * amount / exact
            est.by_symbol[symbol] += share
            est.by_symbol_kind[symbol][kind] += share
    # Sums of cents, cleared of float noise.
    est.total = round(est.total, 2)
    est.by_kind = {k: round(v, 2) for k, v in est.by_kind.items()}
    est.by_day = {k: round(v, 2) for k, v in sorted(est.by_day.items())}
    return est
