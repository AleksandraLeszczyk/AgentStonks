"""Simulation run records: scoring, persistence, and optional Langfuse export.

A finished simulation is summarized (profit, trade counts, an oracle
best-round-trip ceiling and the profit efficiency against it -- the same
oracle the live daily scoring uses), optionally judged by an LLM
(``simlab.judge``), and saved as one JSON file under ``data/simlab/runs/``.

When Langfuse is configured the headline metrics are also registered there as
scores on a ``simlab-run`` trace, so runs line up next to the live agent's
traces and daily scores in the same project. The local JSON stays the source
of truth -- Langfuse is an export target, never a dependency.
"""
from __future__ import annotations

import json
import uuid
from collections import defaultdict, deque
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from agent_stonks import observability as obs

from .engine import SimulationResult
from .market import SimMarket

RUNS_DIR = Path(__file__).resolve().parent.parent / "data" / "simlab" / "runs"

# Stand-in group/filter key for runs saved without a dataset name.
NO_DATASET = "(no dataset)"

# A run that traded a basket rather than one instrument -- only an LLM agent
# can produce one, since a rule agent is single-symbol by design. Its return is
# a fact about the basket, so it gets its own row rather than being counted
# once under each symbol it held.
MULTI_INSTRUMENT = "(multi-instrument)"
# A record with no symbols at all: not something the app writes, but a stored
# file is JSON on disk and a breakdown should not lose a run to a missing key.
UNKNOWN_INSTRUMENT = "(unknown)"

# An LLM run has no saved model at all, so on this axis it is grouped by
# provider. Prefixed so the two kinds of thing sharing the axis stay
# distinguishable: `results` keeps the key, the UI renders the label.
LLM_MODEL_PREFIX = "llm:"


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def oracle_best_round_trip(closes: list[float]) -> float:
    """Max single-round-trip profit percentage over an ordered close series
    (buy at the running minimum, sell at the best later price). 0 when the
    series never rises."""
    best = 0.0
    low: Optional[float] = None
    for price in closes:
        if price <= 0:
            continue
        if low is None or price < low:
            low = price
            continue
        best = max(best, (price / low - 1.0) * 100.0)
    return best


def summarize_run(result: SimulationResult, market: SimMarket) -> dict:
    """Headline stats: return, fees, trade counts, and the oracle ceiling."""
    decisions = result.decisions
    fills = [d for d in decisions if d.get("status") == "filled" and d.get("action") in ("buy", "sell")]
    per_symbol_oracle = {}
    for symbol, series in market.series.items():
        closes = [float(b["c"]) for b in series.minute_bars if b.get("c") is not None]
        per_symbol_oracle[symbol] = round(oracle_best_round_trip(closes), 3)
    oracle_ceiling = max(per_symbol_oracle.values(), default=0.0)
    return_pct = (
        (result.final_value / result.starting_cash - 1.0) * 100.0 if result.starting_cash else 0.0
    )
    efficiency = (return_pct / oracle_ceiling) if oracle_ceiling > 0 else None
    return {
        "starting_cash": result.starting_cash,
        "final_value": round(result.final_value, 2),
        "profit": round(result.final_value - result.starting_cash, 2),
        "return_pct": round(return_pct, 4),
        "total_fees": round(sum(d.get("fee") or 0.0 for d in decisions), 2),
        "cycles_run": result.cycles_run,
        "trades_filled": len(fills),
        "buys": sum(1 for d in fills if d["action"] == "buy"),
        "sells": sum(1 for d in fills if d["action"] == "sell"),
        "tactics_armed": sum(1 for d in decisions if d.get("action") == "tactics"),
        "alerts_set": sum(1 for d in decisions if d.get("action") == "alert"),
        "oracle_best_round_trip_pct": per_symbol_oracle,
        "oracle_ceiling_pct": round(oracle_ceiling, 3),
        "profit_efficiency": round(efficiency, 4) if efficiency is not None else None,
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_run(
    result: SimulationResult,
    summary: dict,
    judge_report: "dict | None" = None,
    dataset_name: str = "",
) -> dict:
    """Persist one finished run; returns the full stored record."""
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    record = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_name,
        **asdict(result),
        "summary": summary,
        "judge": judge_report,
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / f"{run_id}.json").write_text(json.dumps(record, indent=2, default=str))
    _export_to_langfuse(record)
    return record


def list_runs() -> list[dict]:
    """Stored run records, newest first (full records -- they're small)."""
    if not RUNS_DIR.exists():
        return []
    records = []
    for path in sorted(RUNS_DIR.glob("*.json"), reverse=True):
        try:
            records.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return records


def cycle_error_count(record: dict) -> int:
    """Cycle-level failures logged during a run -- in practice almost always a
    failed LLM call (rate limit, rejected key, refused request). The engine
    logs one and carries on, so a run can finish and still be a degraded test."""
    return sum(
        1 for entry in (record.get("agent_log") or []) if entry.get("type") == "error"
    )


def find_prior_runs(
    runs: list[dict], personality: str, provider: str, model: str, dataset: str
) -> dict[str, list[dict]]:
    """Stored runs for this exact (agent, provider/model, dataset) combination,
    newest first, split into ``clean`` -- finished end to end with no failed
    cycles, so re-running buys nothing -- and ``degraded``, which are worth
    running again."""
    clean, degraded = [], []
    for record in runs:
        config = record.get("config_summary") or {}
        if (
            config.get("personality") != personality
            or config.get("provider") != provider
            or config.get("model") != model
            or (record.get("dataset") or "") != dataset
        ):
            continue
        healthy = (
            not record.get("error")
            and not record.get("interrupted")
            and (record.get("cycles_run") or 0) > 0
            and cycle_error_count(record) == 0
        )
        (clean if healthy else degraded).append(record)
    return {"clean": clean, "degraded": degraded}


def store_signature() -> tuple:
    """Cheap fingerprint of the run store (file name + mtime). Lets the UI cache
    parsed run records and drop them the moment a run is added or deleted."""
    if not RUNS_DIR.exists():
        return ()
    try:
        return tuple(sorted((p.name, p.stat().st_mtime) for p in RUNS_DIR.glob("*.json")))
    except OSError:
        return ()


def model_key(record: dict) -> str:
    """``provider/model`` identity of a stored run -- the same string the model
    breakdown groups on, so filters and rows always agree."""
    config = record.get("config_summary") or {}
    return f"{config.get('provider', '?')}/{config.get('model', '?')}"


def dataset_key(record: dict) -> str:
    return record.get("dataset") or NO_DATASET


def instrument_key(record: dict) -> str:
    """Which instrument a stored run traded.

    Not simply `config_summary["symbols"]`, because the two kinds of run mean
    different things by it:

    * a **rule run** is single-symbol by design and its setup names the
      instrument, so `rule_config["ticker"]` is the authority. It also has to
      be: runs stored before the Simulate tab narrowed a rule experiment's
      symbols carry the whole basket they were handed, and reading that would
      file a perfectly ordinary AAPL run under "several".
    * an **LLM run** trades across whatever basket it was given. One symbol is
      an instrument; several is a different kind of run, and there is no honest
      way to file it under one of them.

    A run that was handed an instrument and never traded still belongs to it --
    "flat all day" is a result about that symbol, not an absence of one -- so
    this reads the configuration rather than the fills.
    """
    config = record.get("config_summary") or {}
    rule_config = config.get("rule_config") or {}
    ticker = str(rule_config.get("ticker") or "").strip().upper()
    if ticker:
        return ticker
    symbols = [str(s).strip().upper() for s in (config.get("symbols") or []) if s]
    if len(symbols) == 1:
        return symbols[0]
    if not symbols:
        return UNKNOWN_INSTRUMENT
    return MULTI_INSTRUMENT


def ml_models(record: dict) -> "list[str] | None":
    """The `apple_models` keys a stored run actually loaded, or None when the
    record cannot say.

    The list behind `ml_model_key`, kept separate because two callers want two
    different things out of the same fact. That one wants a *group*: one string
    per run, with an answer for every run so none falls out of a breakdown.
    This one wants the models themselves, so the Results chart can draw what
    they predicted (`model_overlays.for_models`), and there an honest "I don't
    know" is better than a sentinel -- an LLM run and a rule record that names
    no model both mean "do not claim a model made these trades".
    """
    config = record.get("config_summary") or {}
    if not config.get("rule_based"):
        return None
    rule_config = config.get("rule_config") or {}
    # Apple Trader: one named model, and it is the whole strategy.
    named = str(rule_config.get("model_key") or "").strip()
    if named:
        return [named]
    # Orchestra (`agent_stonks.orchestra`): every model a pair ran on, in order.
    raced = [
        str(r.get("model_key") or "").strip()
        for r in rule_config.get("racers") or [] if isinstance(r, dict)
    ]
    raced = list(dict.fromkeys(m for m in raced if m))
    return raced or None


def ml_model_key(record: dict) -> str:
    """Which saved ML model a stored run's decisions came out of.

    A different question from `model_key`, which is the *LLM* behind a run (and
    the rule set's signature where there is no LLM). This one asks what the app
    actually loaded out of `Code/Models`, and the two kinds of run answer it
    differently:

    * **Apple Trader** is one model by construction -- the model it names is
      the strategy, and picking a different one changes which rules exist. Its
      `model_key` is the answer.
    * an **LLM agent** loads no saved model at all. Grouping every LLM run into
      one row would hide the comparison worth making on this axis, so they are
      grouped by **provider** -- which is the closest thing an LLM run has to
      "which model produced this", at a granularity that stays readable beside
      four ML rows.

    Which model a rule run loaded is `ml_models`' answer; this adds a name for
    the case that has none to name.
    """
    config = record.get("config_summary") or {}
    if not config.get("rule_based"):
        provider = str(config.get("provider") or "?").strip() or "?"
        return f"{LLM_MODEL_PREFIX}{provider}"

    rule_config = config.get("rule_config") or {}
    if rule_config.get("pair") and "entry_pct" in rule_config:
        # Pear Trader (`agent_stonks.pear_trader`): PerfectPair's pair model,
        # not one of `apple_models`, and no overlay to draw for it.
        return "PerfectPair " + "–".join(str(t) for t in rule_config["pair"])
    models = ml_models(record)
    # An unreadable configuration is still a run that happened; losing it from
    # the breakdown would be worse than filing it as unknown.
    if not models:
        return UNKNOWN_INSTRUMENT
    # Orchestra over several models is its own group, named by all of them.
    return "+".join(models)


def agent_key(record: dict) -> str:
    """Which agent personality ran -- the same key the agent breakdown groups
    on, so a filter selection and a table row always mean the same run."""
    return (record.get("config_summary") or {}).get("personality") or "?"


def return_per_session(record: dict) -> Optional[float]:
    """A stored run's return as a % of starting cash per session -- every
    session in its dataset counted, traded or not, the same rate ML Lab's
    Tuning and Insights divide by. None when the record cannot say."""
    return_pct = (record.get("summary") or {}).get("return_pct")
    days = (record.get("config_summary") or {}).get("days") or []
    if return_pct is None or not days:
        return None
    return float(return_pct) / len(days)


# Sentinels are answers, not names, and they read as noise at the top of an
# option list -- so every option list sorts them to the end.
_SENTINELS = (NO_DATASET, MULTI_INSTRUMENT, UNKNOWN_INSTRUMENT)


def _sorted_options(keys: "set[str]") -> list[str]:
    return sorted(keys, key=lambda key: (key in _SENTINELS, key))


def filter_options(runs: list[dict]) -> dict[str, list[str]]:
    """The values actually present in the stored runs, per filter dimension,
    sorted -- the option lists for the Results filters.

    Every list holds *stored* keys, never display labels: the agent and ML
    model lists are rendered through the same labellers the breakdown table
    uses, so renaming an agent or a model moves the option without invalidating
    a stored run or a selection.
    """
    return {
        "datasets": _sorted_options({dataset_key(r) for r in runs}),
        "models": _sorted_options({model_key(r) for r in runs}),
        "agents": _sorted_options({agent_key(r) for r in runs}),
        "instruments": _sorted_options({instrument_key(r) for r in runs}),
        "ml_models": _sorted_options({ml_model_key(r) for r in runs}),
    }


# Each filter dimension and the key function it matches on. Sharing one table
# between `filter_options` above and `filter_runs` below is what keeps the two
# from drifting: an option can only be offered for a dimension that is also
# filtered on, and both read the same key out of a record.
_FILTER_KEYS = {
    "datasets": dataset_key,
    "models": model_key,
    "agents": agent_key,
    "instruments": instrument_key,
    "ml_models": ml_model_key,
}


def filter_runs(
    runs: list[dict],
    datasets: "list[str] | None" = None,
    models: "list[str] | None" = None,
    agents: "list[str] | None" = None,
    instruments: "list[str] | None" = None,
    ml_models: "list[str] | None" = None,
) -> list[dict]:
    """Runs matching every non-empty filter. An empty (or omitted) filter means
    "no restriction on this dimension", so no selection shows everything, and
    dimensions combine with AND -- narrowing one never widens another."""
    selected = {
        "datasets": set(datasets or ()),
        "models": set(models or ()),
        "agents": set(agents or ()),
        "instruments": set(instruments or ()),
        "ml_models": set(ml_models or ()),
    }
    active = [(_FILTER_KEYS[dim], values) for dim, values in selected.items() if values]
    return [
        record
        for record in runs
        if all(key_of(record) in values for key_of, values in active)
    ]


# What fired a decision, in two or three words, keyed on how the trader that
# wrote the reason opens its sentence.
#
# The traders already explain themselves in prose -- "Trailing stop: $89.46 is
# -0.52% off the $89.93 high..." is a complete answer -- and this only adds the
# headline, so a chart hover says *which kind* of thing fired before the reader
# has parsed the sentence. Every opening below is a literal from
# `apple_trader` or the LLM agent's tactic executor.
#
# Order matters: the first marker that matches wins, so more specific openings
# come before the prefixes they extend. Anything unrecognised falls back to no
# tag at all -- the reason itself is always shown, so a trader whose wording
# changes loses the headline and never gains a wrong one.
_DECISION_TRIGGERS: "tuple[tuple[str, str], ...]" = (
    # --- Apple Trader, day-range strategy ---
    # Before the buy level: the stop's reason reads "the bar traded down to" too.
    ("stop loss:", "Stop loss"),
    ("the bar traded down to", "Predicted-range buy level"),
    ("target:", "Predicted-range sell level"),
    # --- every Apple Trader strategy: the closing bell, not a signal ---
    ("session ends in", "Flattened at the close"),
    # --- the LLM agents, whose fills come from tactics they armed earlier ---
    ("tactics triggered", "Armed tactic"),
)


def decision_trigger(decision: dict) -> str:
    """What fired this decision, in two or three words, or "" if unrecognised.

    Derived from the reason the trader wrote rather than from a stored field,
    which is a deliberate trade-off: it works on every run already in the
    store, and the cost is that a reworded trader silently loses its headline.
    That is the right way round for this to fail -- the reason itself is always
    displayed, so an unmatched decision is less scannable, never mislabelled.

    A structured trigger recorded at decision time would be sturdier and is the
    thing to add if these tags ever carry more weight than a hover label.
    """
    reason = str(decision.get("reasoning") or "").strip().lower()
    if not reason:
        return ""
    for marker, tag in _DECISION_TRIGGERS:
        if reason.startswith(marker) or marker in reason:
            return tag
    return ""


# Which rule sold a position, by the kind the rule traders put on the sale's log
# entry (`exit`, the EXIT_* names in `apple_trader` and `pear_trader`). One name
# may serve several models: every model's "stop" is a stop loss.
_EXIT_REASONS: dict[str, str] = {
    "stop": "Stop loss",
    "adr_stop": "ADR stop loss",
    "target": "Sell level",
    "take": "Take",
    "momentum_take": "Momentum take",
    "breakeven": "Breakeven",
    "breach": "Breach exit",
    "signal": "Signal gone",
    "time": "Hold time over",
    "time_limit": "Time limit",
    "healed": "Pair healed",
    "spy_drop": "Rapid SPY drop",
    "flatten": "Flattened at the close",
    "hand": "Sold by hand",
}
EXIT_NOT_RECORDED = "Not recorded"


def exit_reason(sale: dict, kind: "str | None") -> str:
    """Why a sale was made, in two or three words: the exit `kind` its trader
    logged, else what its reasoning opens with (`decision_trigger`)."""
    if not kind:
        return decision_trigger(sale) or EXIT_NOT_RECORDED
    if kind == "momentum_take" and str(sale.get("reasoning") or "").startswith("Zone take"):
        # One rule, two triggers (`AppleTraderConfig.take_trigger`), one kind.
        return "Zone take"
    return _EXIT_REASONS.get(kind) or str(kind).replace("_", " ").capitalize()


def _is_fill(entry: dict, quantity: str) -> bool:
    return (
        entry.get("status") == "filled"
        and entry.get("action") in ("buy", "sell")
        and entry.get("price") is not None
        and float(entry.get(quantity) or 0.0) > 0
    )


def closed_trades(record: dict) -> list[dict]:
    """One row per filled sell of a stored run, in the ledger's order: what it
    made against the average cost of the shares it sold, and why it was sold.

    `pnl` has both sides' fees in it, so the rows add up to the run's profit
    whenever the run ended holding nothing. A position sold in two pieces (a
    momentum take, then its runner) is two rows: each piece has its own reason.

    The exit kind and the pair behind a fill are on the agent log's entry for
    it, not on the decision, so the two are matched. The pair matters as well
    as the symbol: in an Orchestra split two pairs may hold the same symbol at
    different costs, and each sells only its own shares.
    """
    logged: "dict[tuple, deque]" = defaultdict(deque)
    for entry in record.get("agent_log") or []:
        if entry.get("type") == "decision" and _is_fill(entry, "quantity"):
            logged[
                (entry.get("ts"), entry.get("symbol"), entry["action"],
                 entry["quantity"], entry["price"])
            ].append(entry)

    books: "dict[tuple, dict]" = {}
    trades: list[dict] = []
    for d in record.get("decisions") or []:
        if not _is_fill(d, "filled_quantity"):
            continue
        shares, price = float(d["filled_quantity"]), float(d["price"])
        fee = float(d.get("fee") or 0.0)
        entries = logged.get(
            (d.get("ts"), d.get("symbol"), d["action"], d["filled_quantity"], d["price"])
        )
        entry = entries.popleft() if entries else {}
        key = (d.get("symbol"), entry.get("racer"))
        book = books.setdefault(key, {"shares": 0.0, "cost": 0.0, "opened": None})
        if d["action"] == "buy":
            if not book["shares"]:
                book["opened"] = d.get("ts")
            book["shares"] += shares
            book["cost"] += shares * price + fee
            continue
        # Shares no buy here paid for have no cost to compare with.
        matched = min(shares, book["shares"])
        if matched <= 0:
            continue
        cost = book["cost"] * matched / book["shares"]
        pnl = matched * price - fee - cost
        trades.append({
            "ts": d.get("ts"),
            "opened": book["opened"],
            "symbol": d.get("symbol"),
            "pair": entry.get("racer") or d.get("symbol"),
            "shares": matched,
            "avg_cost": cost / matched,
            "price": price,
            "pnl": pnl,
            "pnl_pct": pnl / cost * 100.0 if cost else None,
            "exit": exit_reason(d, entry.get("exit")),
        })
        book["shares"] -= matched
        book["cost"] -= cost
        if book["shares"] < 1e-9:
            book.update(shares=0.0, cost=0.0, opened=None)
    return trades


BREAKDOWN_DIMENSIONS = ("model", "dataset", "agent", "instrument", "ml_model")


def breakdown(runs: list[dict], by: str) -> list[dict]:
    """Aggregate stored runs along one dimension: ``model`` (provider/model),
    ``dataset``, ``agent`` (personality), ``instrument`` (the symbol the run
    traded), or ``ml_model`` (the saved model behind its decisions, with LLM
    runs grouped by provider). Averages skip runs where a metric is unavailable
    (no judge report, oracle ceiling of 0). Each row also carries ``best_run``
    -- the identity (model, agent, dataset, instrument, run id) of the run behind
    ``best_return_pct``, since the other dimensions are invisible in a
    breakdown along one of them.

    Every dimension groups whole runs, and every metric stays a whole-run
    metric. That is what makes the instrument rows readable next to the others:
    a run appears in exactly one group here, never split across symbols and
    never counted twice, so "avg return" means the same thing in all four
    views. It is also why a basket run gets its own row instead of being
    attributed to each symbol it held -- see `instrument_key`.
    """
    if by not in BREAKDOWN_DIMENSIONS:
        raise ValueError(f"unknown breakdown dimension: {by}")
    groups: dict[str, dict] = {}
    for record in runs:
        config = record.get("config_summary") or {}
        summary = record.get("summary") or {}
        if by == "model":
            key = model_key(record)
        elif by == "dataset":
            key = dataset_key(record)
        elif by == "instrument":
            key = instrument_key(record)
        elif by == "ml_model":
            key = ml_model_key(record)
        else:
            key = agent_key(record)
        group = groups.setdefault(
            key, {"count": 0, "returns": [], "efficiencies": [], "scores": [], "best": None}
        )
        group["count"] += 1
        if summary.get("return_pct") is not None:
            return_pct = float(summary["return_pct"])
            group["returns"].append(return_pct)
            if group["best"] is None or return_pct > group["best"]["return_pct"]:
                group["best"] = {
                    "return_pct": return_pct,
                    "run_id": record.get("run_id") or "",
                    "provider": config.get("provider") or "",
                    "model": config.get("model") or "",
                    "personality": config.get("personality") or "",
                    "dataset": record.get("dataset") or "",
                    "instrument": instrument_key(record),
                    "ml_model": ml_model_key(record),
                }
        if summary.get("profit_efficiency") is not None:
            group["efficiencies"].append(float(summary["profit_efficiency"]))
        judge = record.get("judge") or {}
        if judge.get("overall_score") is not None:
            group["scores"].append(float(judge["overall_score"]))

    def _avg(values: list[float]) -> Optional[float]:
        return round(sum(values) / len(values), 4) if values else None

    rows = [
        {
            "group": key,
            "runs": g["count"],
            "avg_return_pct": _avg(g["returns"]),
            "best_return_pct": round(max(g["returns"]), 4) if g["returns"] else None,
            "best_run": g["best"],
            "avg_profit_efficiency": _avg(g["efficiencies"]),
            "avg_judge_score": _avg(g["scores"]),
        }
        for key, g in groups.items()
    ]
    rows.sort(key=lambda r: (r["avg_profit_efficiency"] is None,
                             -(r["avg_profit_efficiency"] or 0.0)))
    return rows


def top_runs(
    runs: list[dict], by: str = "return_pct", limit: int = 3, worst: bool = False
) -> list[dict]:
    """The best single runs by one summary metric, highest first -- or, with
    `worst`, the same ranking read from the other end.

    Runs missing that metric (an oracle ceiling of 0 leaves no profit
    efficiency) drop out rather than ranking as zero, which is what keeps the
    worst end honest: a run with no profit efficiency is unscored, not bad.
    Each row carries both metrics plus the run's identity, so a card can show
    what it was ranked on and what it scored on the other."""
    if by not in ("return_pct", "profit_efficiency"):
        raise ValueError(f"unknown top-run metric: {by}")
    scored = []
    for record in runs:
        summary = record.get("summary") or {}
        value = summary.get(by)
        if value is None:
            continue
        config = record.get("config_summary") or {}
        efficiency = summary.get("profit_efficiency")
        return_pct = summary.get("return_pct")
        scored.append({
            "value": float(value),
            "run_id": record.get("run_id") or "",
            "personality": config.get("personality") or "",
            "model": model_key(record),
            "dataset": dataset_key(record),
            "return_pct": None if return_pct is None else float(return_pct),
            "profit_efficiency": None if efficiency is None else float(efficiency),
        })
    scored.sort(key=lambda row: row["value"] if worst else -row["value"])
    return scored[:limit]


def delete_run(run_id: str) -> None:
    path = RUNS_DIR / f"{run_id}.json"
    if path.exists():
        path.unlink()


def delete_all_runs() -> int:
    """Drop every stored run; returns how many records were removed. Only the
    local store is touched -- scores already exported to Langfuse stay there."""
    if not RUNS_DIR.exists():
        return 0
    removed = 0
    for path in RUNS_DIR.glob("*.json"):
        try:
            path.unlink()
        except OSError:
            continue
        removed += 1
    return removed


# ---------------------------------------------------------------------------
# Langfuse export (no-op when unconfigured, like the rest of observability)
# ---------------------------------------------------------------------------

def _export_to_langfuse(record: dict) -> None:
    if not obs.is_enabled():
        return
    summary = record.get("summary") or {}
    config = record.get("config_summary") or {}
    label = (
        f"simlab-run:{config.get('personality')}:{record.get('dataset') or ','.join(config.get('symbols', []))}"
    )
    comment = json.dumps(
        {"run_id": record["run_id"], **{k: config.get(k) for k in ("personality", "model", "days")}}
    )
    scores = {
        "sim-return-pct": summary.get("return_pct"),
        "sim-profit-efficiency": summary.get("profit_efficiency"),
    }
    judge = record.get("judge") or {}
    if judge.get("overall_score") is not None:
        scores["sim-judge-overall"] = judge["overall_score"]
    for name, value in scores.items():
        if value is None:
            continue
        obs.record_score(
            trace_name=label, name=name, value=float(value), comment=comment, input=summary
        )
