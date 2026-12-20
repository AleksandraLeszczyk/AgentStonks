"""Pear Trader: PerfectPair's AMD-MU divergence rule, sold once the pair has healed.

A rule-based agent (no LLM), like Apple Trader, but it trades a *pair*: AMD and
MU, which move together inside a day more than almost any other two names the
research looked at (within-day correlation 0.66 at 15 minutes). The rule is
notebook 05's ``window`` exit, the one sell rule that stayed positive from
validation to test on both pairs (`Code/PerfectPair`, README "Sell when the
correlation is back to normal"):

* **Read** at the close of every 15-minute interval (09:45, 10:00, ... 15:45):
  each stock's move over the interval in its own typical-move units, and their
  co-movement C (`pear_model`).
* **Buy** the laggard when C is under the fit period's 10th percentile -- the
  two moved apart far more than usual -- and the stock that is lower than the
  other implies (gap = beta * other - self > 0) is bought, as a market order
  sent right after the interval closes (the research filled at the next
  minute's open). No new buy after 15:45, one position at a time.
* **Sell** at an interval close once C *since the divergence* -- each stock's
  cumulative move from the close before the divergence interval to now -- is
  back at or above its fit-period median: the gap has healed. Otherwise after
  12 intervals (3 hours), and before the bell at the closing flatten.

After a healed sale nothing is bought at that same interval close; after a
3-hour sale the same close may buy again, as in the research's simulation.

What the research says about it, so nobody mistakes it for an edge: on the
2026 test it made +3.9 bps a trade over 281 trades (t = 0.66) after 1 bp a
side; healed trades made about +19 bps gross and the ones the 3-hour limit
sold lost about 32. Random entries with the same exits did as well 29% of the
time. The exported pack carries those numbers and every test trade.

Against the research
--------------------
* **The tape.** The model was fitted on Alpaca SIP bars. The typical moves are
  read from SIP history here too (`pear_model.history`), but today's closes are
  the live buffer's -- settled SIP for bars over 15 minutes old, the live
  source's for the newest minutes -- so a close can differ by a cent or two.
* **Fills.** A market order sent a few seconds after the interval closed,
  rather than the next minute's open.
* **The flatten** closes `flatten_before_close_min` before the bell rather than
  at the 15:59 close, so the last interval (15:45-16:00) is never read.
* **Size.** `position_pct` of the cash, as the other rule agents size, rather
  than a fixed $10k.
* **Half days** are sat out: the model was fitted on full sessions only.
"""
from __future__ import annotations

import math
import threading
from dataclasses import asdict, dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from . import clock, market_hours, momentum_regime, pear_model, rule_agent
from .config import (
    APPLE_TRADER_CYCLE_SEC,
    APPLE_TRADER_FLATTEN_BEFORE_CLOSE_MIN,
    APPLE_TRADER_POSITION_PCT,
)
from .decisions import DecisionTracker
from .rule_agent import BaseTrader, order_quantity
from .state import AppState
from .state import append_agent_log as _log

# The agent's identity: its personality key (also every SimLab run's), what the
# pickers call it and its face.
PEAR_TRADER_KEY = "pear_trader"
PEAR_TRADER_LABEL = "Pear Trader (rule-based, no LLM)"
PEAR_TRADER_AVATAR = "Pear-Trader.png"

PAIR = pear_model.PAIR

# Notebook 05's chosen window rule for AMD-MU, as the exported pack's `rule`
# says it: picked on validation (Jul-Dec 2025) and run once on the 2026 test.
DEFAULT_ENTRY_PCT = 10.0
DEFAULT_EXIT_PCT = 50.0
DEFAULT_HOLD_INTERVALS = 12
DEFAULT_LAST_ENTRY_MINUTE = 375  # 15:45

# A rule loop runs a few seconds after every minute. The interval that just
# closed is read once both stocks' last minute bar of it is in the buffer --
# or, if one never arrives (a minute nobody traded on the live source), this
# long after the interval closed, on the last price there is.
READY_GRACE_SEC = 75

# Why a position was sold -- carried on the log entry.
EXIT_HEALED = "healed"
EXIT_TIME = "time"
EXIT_FLATTEN = "flatten"


@dataclass(frozen=True)
class PearTraderConfig:
    """What a Pear Trader run trades on: the pair, the rule's three numbers,
    the latest entry, the size and the closing flatten.

    The entry and exit levels are *percentiles* of C over the model's fit
    period, so only the ones the exported pack carries can be picked
    (`pear_model.percentiles`): 1, 2.5, 5, 10, 25, 50, 75 and 90.
    """

    pair: tuple = PAIR
    entry_pct: float = DEFAULT_ENTRY_PCT
    exit_pct: float = DEFAULT_EXIT_PCT
    hold_intervals: int = DEFAULT_HOLD_INTERVALS
    last_entry_minute: int = DEFAULT_LAST_ENTRY_MINUTE
    position_pct: float = APPLE_TRADER_POSITION_PCT
    flatten_before_close_min: int = APPLE_TRADER_FLATTEN_BEFORE_CLOSE_MIN

    def __post_init__(self) -> None:
        object.__setattr__(self, "pair", tuple(str(t).upper() for t in self.pair))

    @property
    def ticker(self) -> str:
        """The first stock of the pair: what `BaseTrader` calls the agent's
        symbol, and what a picker shows for a run that trades two."""
        return self.pair[0]

    @property
    def tickers(self) -> "list[str]":
        return list(self.pair)


def as_config(value) -> PearTraderConfig:
    """A config back from a dict, or from a config of a class a code reload has
    since replaced (`isinstance` would fail on it)."""
    if value is None:
        return PearTraderConfig()
    raw = value if isinstance(value, dict) else asdict(value)
    known = {f for f in PearTraderConfig.__dataclass_fields__}
    return PearTraderConfig(**{k: v for k, v in raw.items() if k in known})


def config_error(config: PearTraderConfig, pack: "dict | None") -> "str | None":
    """Why `config` cannot run on `pack`, or None."""
    if pack is None:
        return pear_model.unavailable_reason()
    if tuple(config.pair) != tuple(pack["pair"]):
        return (
            f"the model was fitted on {'–'.join(pack['pair'])}, not {'–'.join(config.pair)}"
        )
    have = pear_model.percentiles(pack)
    for name, pct in (("entry", config.entry_pct), ("exit", config.exit_pct)):
        if float(pct) not in have:
            return (
                f"the {name} level is the fit period's p{pct:g} of C, which the model "
                f"does not carry (it has p{', p'.join(f'{p:g}' for p in have)})"
            )
    if pear_model.percentile(pack, config.entry_pct) >= pear_model.percentile(pack, config.exit_pct):
        return (
            f"the entry level (p{config.entry_pct:g}) must be under the level that counts "
            f"as healed (p{config.exit_pct:g})"
        )
    if int(config.hold_intervals) < 1:
        return "the time limit must be at least one interval"
    if not 0 < float(config.position_pct) <= 100:
        return "the position size must be between 0 and 100% of the cash"
    return None


def config_signature(config: "PearTraderConfig | None" = None) -> str:
    """The identity SimLab files a run under, standing in for a model name.
    The flatten is left out, as it is from Apple Trader's."""
    c = config or PearTraderConfig()
    last = "" if c.last_entry_minute == DEFAULT_LAST_ENTRY_MINUTE else f",last={_clock(c.last_entry_minute)}"
    return (
        f"pear[{'-'.join(c.pair)},15m,in<p{c.entry_pct:g},out>=p{c.exit_pct:g},"
        f"hold={c.hold_intervals}x15m{last},size={c.position_pct:g}%]"
    )


def config_settings(config: "PearTraderConfig | None" = None, pack: "dict | None" = None
                    ) -> "list[tuple[str, str, str]]":
    """(section, setting, value) rows describing a run, for the Agent tab and
    SimLab's run page."""
    c = config or PearTraderConfig()
    pack = pack if pack is not None else pear_model.load()

    def level(pct: float) -> str:
        if pack is None:
            return f"p{pct:g}"
        try:
            return f"p{pct:g} of C ({pear_model.percentile(pack, pct):+.3f})"
        except KeyError:
            return f"p{pct:g} (not in the model)"

    return [
        ("Pair", "Stocks", " and ".join(c.pair)),
        ("Pair", "Reads", "every 15-minute close, 09:45–15:45"),
        ("Entry", "Buy the laggard when C is under", level(c.entry_pct)),
        ("Entry", "Last buy", _clock(c.last_entry_minute)),
        ("Exit", "Sell when C since the divergence reaches", level(c.exit_pct)),
        ("Exit", "Time limit", f"{c.hold_intervals} intervals ({c.hold_intervals * 15} min)"),
        ("Exit", "Flatten", f"{c.flatten_before_close_min} min before the close"),
        ("Size", "Position", f"{c.position_pct:g}% of the cash"),
    ]


def _clock(minute: int) -> str:
    t = 9 * 60 + 30 + int(minute)
    return f"{t // 60:02d}:{t % 60:02d}"


def _credentials(state: AppState) -> "tuple[str | None, str | None]":
    """The sidebar's Alpaca keys live; the environment's in a replay, whose
    state carries placeholders (the dataset is patched in, the SIP history
    behind the typical moves is not)."""
    if getattr(state, "bar_tape_override", ""):
        return None, None
    return getattr(state, "api_key", "") or None, getattr(state, "api_secret", "") or None


def _is_half_day(day) -> bool:
    from .newsimpact_model import early_close

    return bool(early_close(pd.DatetimeIndex([pd.Timestamp(day)]))[0])


class PearTrader(BaseTrader):
    """The state machine. One per run; `run_cycle` is called once a minute."""

    AGENT_NAME = "Pear Trader"
    ENTRY_TRIGGER_TEXT = "AMD–MU divergence"

    def __init__(self, config: "PearTraderConfig | None" = None, pack: "dict | None" = None) -> None:
        config = config or PearTraderConfig()
        super().__init__(config)
        self.pack = pack if pack is not None else pear_model.load()
        if self.pack is None:
            raise RuntimeError(pear_model.unavailable_reason())
        refusal = config_error(config, self.pack)
        if refusal is not None:
            raise RuntimeError(refusal)
        self.pair = tuple(config.pair)
        self.minutes = int(self.pack["minutes"])
        self.session_minutes = int(self.pack["session_minutes"])
        self.n = pear_model.intervals(self.pack)
        self.kappa = float(self.pack["kappa"])
        self.entry_level = pear_model.percentile(self.pack, config.entry_pct)
        self.exit_level = pear_model.percentile(self.pack, config.exit_pct)
        # Today's typical moves and the reads so far; None before the session
        # is planned.
        self.session: "dict | None" = None
        # The last interval acted on, and the one a healed sale happened at
        # (no buy at that same close).
        self.last_interval: "int | None" = None
        self.no_entry_at: "int | None" = None
        # A sale the rules called for that has not filled yet: retried every
        # minute rather than at the next interval close.
        self.exit_due: "str | None" = None
        self._plan_note: "str | None" = None
        self._other_note: "list | None" = None

    # --- the status line -------------------------------------------------

    def activity(self, outcome: str, tracker: DecisionTracker) -> "tuple[str, str]":
        if outcome == rule_agent.CLOSED:
            return rule_agent.WAITING, "Agent waiting for session start"
        if self.blocked is not None:
            if self.blocked.get("sit_out"):
                return rule_agent.WAITING, f"Agent sits today out ({self.blocked['reason']})"
            return rule_agent.FAILED, "Agent cannot trade today — see the log"
        if outcome == rule_agent.NO_DATA:
            return rule_agent.WAITING, f"Agent waiting for {' and '.join(self.pair)} bars"
        if self.entry is not None:
            window = self.entry.get("window")
            since = _clock((int(self.entry["s"])) * self.minutes)
            read = "" if window is None else f", C since {since} {window:+.2f} (sells at {self.exit_level:+.2f})"
            return rule_agent.TRADING, f"Agent holding {self.entry['symbol']}{read}"
        if self.last_interval is None:
            return rule_agent.WAITING, "Agent waiting for the first 15-minute close"
        return rule_agent.TRADING, f"Agent watching {'–'.join(self.pair)} at each 15-minute close"

    # --- pre-flight -------------------------------------------------------

    def _preflight(self, state: AppState):
        states = {}
        for symbol in self.pair:
            sym_state = state.sym(symbol)
            if sym_state is None:
                _log(state, {"type": "error",
                             "text": f"{symbol} is not being streamed; Pear Trader needs both "
                                     f"{' and '.join(self.pair)}."})
                return None, rule_agent.NO_DATA
            states[symbol] = sym_state
        if not market_hours.is_market_open():
            _log(state, {"type": "status",
                         "text": f"Market closed -- {self.AGENT_NAME} is not watching bars."})
            return None, rule_agent.CLOSED
        return states, None

    # --- one cycle --------------------------------------------------------

    def run_cycle(self, state: AppState, tracker: DecisionTracker) -> str:
        states, refused = self._preflight(state)
        if refused is not None:
            return refused
        now = clock.now().astimezone(market_hours.MARKET_TZ)
        today = pd.Timestamp(now.date())
        self._roll_session(today)
        if self.blocked is not None:
            return rule_agent.NO_DATA
        if self.session is None and not self._plan_session(state, today):
            return rule_agent.NO_DATA

        frames = {t: momentum_regime.minute_frame(states[t]) for t in self.pair}
        if not all(len(f) for f in frames.values()):
            return rule_agent.NO_DATA
        held = self._held(state, tracker, now)

        # 1. The flatten: nothing is held into the close, nothing bought.
        if self.closing_soon():
            if held is not None:
                return self._sell(state, tracker, held, EXIT_FLATTEN, (
                    f"Inside the last {self.config.flatten_before_close_min} min of the session: "
                    "flattening before the close."
                ))
            return rule_agent.HOLD
        # 2. A sale already called for that has not filled: again, now.
        if held is not None and self.exit_due is not None:
            return self._sell(state, tracker, held, self.exit_due,
                              f"Retrying the {self.exit_due} sale that did not fill.")

        j = self._ready_interval(now, frames)
        if j is None or (self.last_interval is not None and j <= self.last_interval):
            return rule_agent.WARMING_UP if self.last_interval is None else rule_agent.HOLD
        self.last_interval = j
        bars = {t: pear_model.interval_bars(frames[t], self.minutes, self.session_minutes)
                for t in self.pair}
        read = self._read(j, bars)
        outcome = rule_agent.HOLD

        # 3. The position: healed, or out of time.
        if held is not None:
            s = int(self.entry["s"])
            window = pear_model.window_score(
                bars[self.pair[0]][0], bars[self.pair[1]][0],
                self.session["scale"][self.pair[0]], self.session["scale"][self.pair[1]],
                s, j, self.kappa,
            )
            self.entry["window"] = None if math.isnan(window) else window
            read["window"] = self.entry["window"]
            self._log_read(state, read, held)
            if j - s >= int(self.config.hold_intervals):
                outcome = self._sell(state, tracker, held, EXIT_TIME, (
                    f"{self.config.hold_intervals} intervals ({self.config.hold_intervals * 15} min) "
                    f"since the divergence at {_clock(s * self.minutes)} and it has not healed "
                    + ("" if math.isnan(window) else f"(C since then {window:+.2f}, healed at "
                       f"{self.exit_level:+.2f})")
                    + ": the time limit sells."
                ))
                read["action"] = f"sold {held} (time)"
                if outcome != rule_agent.SOLD:
                    return outcome
            elif not math.isnan(window) and window >= self.exit_level:
                outcome = self._sell(state, tracker, held, EXIT_HEALED, (
                    f"The divergence that began at {_clock(s * self.minutes)} has healed: C since "
                    f"then is {window:+.2f}, at or above the fit period's p{self.config.exit_pct:g} "
                    f"({self.exit_level:+.2f})."
                ))
                read["action"] = f"sold {held} (healed)"
                self.no_entry_at = j
                return outcome
            else:
                return rule_agent.HOLD
        else:
            self._log_read(state, read, None)

        # 4. A new divergence: buy the laggard.
        if j == self.no_entry_at or (j + 1) * self.minutes > int(self.config.last_entry_minute):
            return outcome
        score = read["c"]
        if score is None or not score < self.entry_level:
            return outcome
        side, gap = pear_model.laggard(self.pack, read["a"], read["b"])
        symbol, other = self.pair[side], self.pair[1 - side]
        if not gap > 0:
            _log(state, {"type": "status", "text": (
                f"{'–'.join(self.pair)} diverged at {read['label']} (C {score:+.2f}), but neither "
                "stock is below what the other implies; no buy."
            )})
            return outcome
        units = {self.pair[0]: read["a"], self.pair[1]: read["b"]}
        reasoning = (
            f"{'–'.join(self.pair)} diverged over {read['label']}: {self.pair[0]} {units[self.pair[0]]:+.2f} "
            f"and {self.pair[1]} {units[self.pair[1]]:+.2f} typical moves, C {score:+.2f}, under the "
            f"fit period's p{self.config.entry_pct:g} ({self.entry_level:+.2f}). {symbol} is "
            f"{gap:.2f} typical moves below what {other} implies: buying it, to sell once the pair "
            f"has healed (C since the divergence ≥ {self.exit_level:+.2f}) or after "
            f"{self.config.hold_intervals * 15} min."
        )
        if self._buy(state, tracker, symbol, frames[symbol], reasoning,
                     {"interval": read["label"], "c": score, "gap": gap}, j, gap, score):
            read["action"] = f"bought {symbol}"
            return rule_agent.BOUGHT
        return outcome

    # --- the session ------------------------------------------------------

    def _roll_session(self, today) -> None:
        if self.session is not None and self.session["date"] != today:
            self.session = None
            self.last_interval = None
            self.no_entry_at = None
            self.exit_due = None
            self.entry = None
            self._plan_note = None
        if self.blocked is not None and self.blocked["date"] != today:
            self.blocked = None

    def _plan_session(self, state: AppState, today) -> bool:
        """Today's typical moves for both stocks, once. False -- and the day
        blocked when the reason is permanent -- when there are none."""
        if _is_half_day(today):
            self.blocked = {"date": today, "sit_out": True, "reason": "half day"}
            _log(state, {"type": "status", "text": (
                "Today closes at 13:00, and the PerfectPair model was fitted on full sessions "
                "only: Pear Trader sits today out."
            )})
            return False
        key, secret = _credentials(state)
        scale, used = {}, {}
        try:
            for symbol in self.pair:
                scale[symbol], used[symbol] = pear_model.session_scale(
                    self.pack, symbol, today, key, secret
                )
        except Exception as exc:  # noqa: BLE001 -- a fetch that failed is retried next minute
            note = f"{type(exc).__name__}: {exc}"
            if note != self._plan_note:
                self._plan_note = note
                _log(state, {"type": "error", "text": (
                    f"Pear Trader could not read the typical moves (SIP history), trying again: {note}"
                )})
            return False
        need = int(self.pack["scale"]["min_sessions"])
        short = [s for s in self.pair if used[s] < need]
        if short:
            self.blocked = {"date": today, "reason": "not enough history"}
            _log(state, {"type": "error", "text": (
                f"Pear Trader needs at least {need} earlier full sessions of "
                f"{' and '.join(short)} for the typical moves and found "
                + ", ".join(f"{used[s]} of {s}" for s in short) + ": it cannot trade today."
            )})
            return False
        self.session = {"date": today, "scale": scale, "used": used, "reads": []}
        _log(state, {"type": "status", "text": (
            f"Pear Trader read typical 15-minute moves from the last "
            + " and ".join(f"{used[s]} sessions of {s}" for s in self.pair)
            + " (SIP): "
            + "; ".join(
                f"{s} {1e4 * float(np.nanmedian(scale[s])):.1f} bps at the median slot" for s in self.pair
            )
            + "."
        )})
        return True

    def _ready_interval(self, now, frames) -> "int | None":
        """The newest interval that has closed and can be read, or None."""
        opened = now.replace(hour=9, minute=30, second=0, microsecond=0)
        elapsed = (now - opened).total_seconds()
        j = int(elapsed // (self.minutes * 60)) - 1
        if j < 0:
            return None
        j = min(j, self.n - 1)
        last_minute = (j + 1) * self.minutes - 1
        since_close = elapsed - (j + 1) * self.minutes * 60
        have = all(
            len(f) and float(f["minutes_from_open"].iloc[-1]) >= last_minute - 1e-6
            for f in frames.values()
        )
        if have or since_close >= READY_GRACE_SEC:
            return j
        # The last bar of interval j is not in yet: the one before, if new.
        return j - 1 if j >= 1 else None

    def _read(self, j: int, bars: dict) -> dict:
        """Interval j's moves in typical units and their C."""
        a_sym, b_sym = self.pair
        scale = self.session["scale"]
        units = []
        for symbol in self.pair:
            close, volume = bars[symbol]
            ret = pear_model.interval_returns(close[: j + 1], volume[: j + 1])
            units.append(float(ret[j] / scale[symbol][j]) if j >= 1 else float("nan"))
        a, b = units
        c = pear_model.comovement(a, b, self.kappa)
        start = _clock(j * self.minutes)
        end = _clock((j + 1) * self.minutes)
        read = {
            "j": j,
            "label": f"{start}–{end}",
            "end": end,
            "a": None if math.isnan(a) else a,
            "b": None if math.isnan(b) else b,
            "c": None if not math.isfinite(c) else float(c),
            "window": None,
            "action": "",
        }
        self.session["reads"].append(read)
        return read

    def _log_read(self, state: AppState, read: dict, held: "str | None") -> None:
        a_sym, b_sym = self.pair
        if read["c"] is None:
            text = f"{a_sym}–{b_sym} {read['label']}: no score (a move or its typical size is unknown)."
        else:
            text = (
                f"{a_sym}–{b_sym} {read['label']}: {a_sym} {read['a']:+.2f}, {b_sym} {read['b']:+.2f} "
                f"typical moves, C {read['c']:+.2f} (buys under {self.entry_level:+.2f})"
            )
            if held is not None and read.get("window") is not None:
                since = _clock(int(self.entry["s"]) * self.minutes)
                text += (
                    f"; holding {held}, C since {since} {read['window']:+.2f} "
                    f"(sells at {self.exit_level:+.2f})"
                )
            text += "."
        _log(state, {"type": "analysis", "text": text})

    # --- the position -----------------------------------------------------

    def _held(self, state: AppState, tracker: DecisionTracker, now) -> "str | None":
        """The pair stock this trader holds, adopting a position it does not
        remember (a restart onto today's ledger)."""
        held = [t for t in self.pair if tracker.position_for(t) > 0]
        if self.entry is not None and self.entry["symbol"] not in held:
            # Sold elsewhere (Sell everything, the broker): nothing to manage.
            self.entry = None
            self.exit_due = None
        if not held:
            return None
        if self.entry is None:
            memory = self._memory(state, now)
            if memory is not None and memory.get("symbol") in held:
                self.entry = dict(memory)
                self.no_entry_at = memory.get("no_entry_at")
                _log(state, {"type": "status", "text": (
                    f"Pear Trader continues its {memory['symbol']} position, bought on the "
                    f"divergence at {_clock(int(memory['s']) * self.minutes)}."
                )})
            else:
                symbol = held[0]
                elapsed = (now - now.replace(hour=9, minute=30, second=0, microsecond=0)).total_seconds()
                s = max(1, int(elapsed // (self.minutes * 60)) - 1)
                self.entry = {"symbol": symbol, "s": s, "price": None, "gap": None, "c": None,
                              "adopted": True}
                _log(state, {"type": "status", "text": (
                    f"The ledger holds {symbol}, which Pear Trader did not buy this run: it "
                    f"manages it as if the divergence began at {_clock(s * self.minutes)} -- sold "
                    "once the pair has healed since then, after the time limit, or at the flatten."
                )})
        others = [t for t in held if t != self.entry["symbol"]]
        if others and others != self._other_note:
            self._other_note = others
            _log(state, {"type": "status", "text": (
                f"The ledger also holds {', '.join(others)}; Pear Trader manages one position at a "
                f"time ({self.entry['symbol']}) and leaves it alone."
            )})
        return self.entry["symbol"]

    def _memory(self, state: AppState, now) -> "dict | None":
        record = getattr(state, "pear_trader", None) or {}
        if str(record.get("date") or "") != now.date().isoformat():
            return None
        entry = record.get("entry")
        return entry if isinstance(entry, dict) and "s" in entry else None

    def _buy(self, state, tracker, symbol, frame, reasoning, extra, j, gap, score) -> bool:
        price = float(frame["close"].iloc[-1])
        cash = tracker.snapshot()["cash"]
        quantity = order_quantity(cash, price, self.config.position_pct)
        if quantity <= 0:
            _log(state, {"type": "status", "text": (
                f"{self.ENTRY_TRIGGER_TEXT} but ${cash:,.2f} cash buys no {symbol}."
            )})
            return False
        decision = tracker.record_trade(
            symbol, "buy", quantity, reasoning, state.api_key, state.api_secret, state.feed,
        )
        self.last_buy = decision
        self.log_decision(state, decision, extra)
        if decision.status != "filled":
            return False
        self.entry = {"symbol": symbol, "s": int(j), "price": decision.price, "gap": gap,
                      "c": score, "window": None, "at": clock.now().isoformat()}
        self.exit_due = None
        return True

    def _sell(self, state, tracker, symbol, reason, reasoning) -> str:
        quantity = tracker.position_for(symbol)
        if quantity <= 0:
            self.entry, self.exit_due = None, None
            return rule_agent.HOLD
        decision = tracker.record_trade(
            symbol, "sell", quantity, reasoning, state.api_key, state.api_secret, state.feed,
        )
        self.log_decision(state, decision, {"exit": reason})
        if decision.status == "filled" and tracker.position_for(symbol) <= 0:
            self.entry, self.exit_due = None, None
            return rule_agent.SOLD
        self.exit_due = reason
        return rule_agent.HOLD

    # --- what the app shows -----------------------------------------------

    def publish(self, state: AppState, running: bool = True) -> None:
        """The trader's state for the Portfolio tab and the session file: the
        open position and its divergence (what a restart continues), and
        today's reads. Before the session is planned (the history fetch
        failed, or the market is closed) the record is left as it is but for
        `running`: it may hold a position a restart has yet to continue."""
        session = self.session
        if session is None:
            record = getattr(state, "pear_trader", None)
            if record:
                state.pear_trader = {**record, "running": running}
            return
        state.pear_trader = {
            "date": session["date"].date().isoformat(),
            "pair": list(self.pair),
            "running": running,
            "config": asdict(self.config),
            "entry_level": self.entry_level,
            "exit_level": self.exit_level,
            "entry": None if self.entry is None else {**self.entry, "no_entry_at": self.no_entry_at},
            "reads": list(session["reads"])[-40:],
            "used": dict(session["used"]),
        }


def build_pear_trader(config: "PearTraderConfig | None" = None) -> PearTrader:
    """A trader on the installed model, or a RuntimeError saying why not."""
    return PearTrader(as_config(config), pear_model.load())


# --- the loop -------------------------------------------------------------------


def armed_summary(trader: PearTrader) -> str:
    c, pack = trader.config, trader.pack
    test = (pack.get("results") or {}).get("test") or {}
    tested = (
        f" On the {test.get('from', '')[:4]} test it made {test['mean_bps']:+.1f} bps a trade over "
        f"{int(test['trades'])} trades (t = {test['t_stat']:.2f}) — not yet evidence of an edge."
        if test.get("mean_bps") is not None else ""
    )
    return (
        f"Pear Trader watching {'–'.join(c.pair)} at every 15-minute close. It buys the laggard "
        f"when C is under p{c.entry_pct:g} ({trader.entry_level:+.3f}) — the stock lower than the "
        f"other implies (β {pack['fit']['beta_ab']:.3f} / {pack['fit']['beta_ba']:.3f}) — until "
        f"{_clock(c.last_entry_minute)}, and sells it once C since the divergence is back at "
        f"p{c.exit_pct:g} ({trader.exit_level:+.3f}), after {c.hold_intervals * 15} min, or "
        f"{c.flatten_before_close_min} min before the close. {c.position_pct:g}% of the cash, one "
        f"position at a time. Model fitted {pack['fit']['from']}–{pack['fit']['through']}.{tested}"
    )


def _pear_loop(state: AppState, tracker: DecisionTracker, config: PearTraderConfig,
               cycle_sec: int, stop_event: threading.Event) -> None:
    try:
        trader = build_pear_trader(config)
    except RuntimeError as exc:
        _log(state, {"type": "error", "text": f"Pear Trader cannot start: {exc}"})
        rule_agent.end_session(state, tracker, None)
        return
    _log(state, {"type": "status", "text": armed_summary(trader)})

    def cycle() -> str:
        outcome = trader.run_cycle(state, tracker)
        state.agent_activity = trader.activity(outcome, tracker)
        trader.publish(state)
        return outcome

    try:
        rule_agent.run_loop(state, tracker, cycle, stop_event, cycle_sec, "Pear Trader")
    finally:
        # Unless a newer run has already replaced this one.
        if getattr(state, "pear_trader", None) and state.agent_stop_event is stop_event:
            state.pear_trader = {**state.pear_trader, "running": False}


def launch_pear_trader(state: AppState, tracker: DecisionTracker,
                       config: "PearTraderConfig | None" = None,
                       cycle_sec: int = APPLE_TRADER_CYCLE_SEC) -> None:
    """Stop any running agent for this state, then start Pear Trader's loop.
    Both stocks of the pair must already be streamed."""
    from .agent import stop_agent

    config = as_config(config)
    rule_agent.launch(
        state, tracker, PEAR_TRADER_KEY, config.tickers,
        target=_pear_loop,
        args=(state, tracker, config, cycle_sec),
        stop_agent=stop_agent,
    )
