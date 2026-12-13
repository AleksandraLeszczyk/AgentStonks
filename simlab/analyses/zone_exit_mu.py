"""Custom analysis "Zone-formation exit for MU" (2026-12-04).

Does selling at a forming stall zone (`zone_min_bars` > 0, see
`apple_trader.zone_take_on`) add profit or Sharpe? The only tuning job that
sweeps it is MU HighLow `JOB_ID`: buy × sell × zone length × zone band over
8 weeks. It never ran zone length 0, so this replays the job's buy × sell
points with the zone switched off -- same base, sessions, tape and cash -- and
compares every zone cell with the zone-off cell at its buy and sell. A few
configurations are also replayed fill by fill to see how their trades ended.

    python -m simlab.analyses.zone_exit_mu             # replays only what is not cached
    python -m simlab.analyses.zone_exit_mu --replay    # replays everything again

Replays are cached under `analyses.inputs_dir(ANALYSIS_ID)`. Before building,
the job's base and one of its zone cells are replayed too and must give the
job's own numbers to the cent: if the store or the trader changed since the
job ran, the zone-off replays would not be comparable and nothing is saved.
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from agent_stonks.config import PALETTE

from ml_lab import tuning
from . import figure_block, inputs_dir, save, table_block, text_block

ANALYSIS_ID = "zone-exit-mu"
NAME = "Zone-formation exit for MU"
JOB_ID = "20261204-194912-6cf257"
# MU HighLow's base configuration as set from this job on 2026-12-04: the
# job's best profit.
CURRENT = {"buy_k": 0.4, "sell_k": 0.2, "zone_min_bars": 14, "zone_width": 2.0}
# Replayed fill by fill: the current configuration and the job's base with
# the zone off and on, a short wide zone that fires often, and the
# zone's best buy × sell point after the current one.
EXIT_CONFIGS = {
    "Zone off · buy 0.40 · sell 0.20": {"buy_k": 0.4, "sell_k": 0.2, "zone_min_bars": 0},
    "Zone 14 × 2.0 · buy 0.40 · sell 0.20 (current)": CURRENT,
    "Zone off · buy 0.45 · sell 0.20": {"buy_k": 0.45, "sell_k": 0.2, "zone_min_bars": 0},
    "Zone 14 × 2.0 · buy 0.45 · sell 0.20": {
        "buy_k": 0.45, "sell_k": 0.2, "zone_min_bars": 14, "zone_width": 2.0},
    "Zone 6 × 5.0 · buy 0.45 · sell 0.20": {
        "buy_k": 0.45, "sell_k": 0.2, "zone_min_bars": 6, "zone_width": 5.0},
    "Zone off · buy 0.35 · sell 0.15": {"buy_k": 0.35, "sell_k": 0.15, "zone_min_bars": 0},
    "Zone 14 × 2.0 · buy 0.35 · sell 0.15": {
        "buy_k": 0.35, "sell_k": 0.15, "zone_min_bars": 14, "zone_width": 2.0},
}
EXIT_KINDS = {  # a sell's reasoning opens with its exit
    "Target": "Sell level", "Stop loss": "Stop loss", "Zone take": "Zone take",
    "Momentum take": "Momentum take", "Breakeven": "Breakeven",
    "Session ends": "Close flatten",
}
_FLAT = 0.5  # a session moved by less than this is unchanged
_REPO = Path(__file__).resolve().parents[2]


# --- replays -----------------------------------------------------------------


def _env() -> None:
    # HighLow's forecast reads Alpaca keys: without them every session replays
    # as a silent no-trade day.
    from dotenv import load_dotenv

    load_dotenv(_REPO / ".env")


def _evaluate(task: tuple) -> dict:
    dataset, base, overrides, cash = task
    _env()
    return {"dataset": dataset["name"], "overrides": overrides,
            "result": tuning.evaluate(dataset, base, overrides, cash)}


def _replay_fills(task: tuple) -> dict:
    label, dataset, base, overrides, cash = task
    _env()
    from agent_stonks.apple_trader import config_signature
    from simlab.engine import SimulationConfig, SimulationEngine
    from simlab.market import SimMarket

    config = tuning.make_config(base, overrides)
    days = [date.fromisoformat(d) for d in dataset["days"]]
    sim = SimulationConfig(
        personality=tuning.APPLE_TRADER_KEY, provider=tuning.RULE_PROVIDER,
        model=config_signature(config), api_key="", symbols=[config.ticker], days=days,
        starting_cash=float(cash), rule_config=asdict(config), feed=dataset["feed"],
    )
    result = SimulationEngine(SimMarket([config.ticker], days, dataset["feed"]), sim).run()
    fills = [d for d in result.decisions if d.get("status") == "filled"]
    keep = ("ts", "action", "filled_quantity", "price", "reasoning", "cash_after",
            "position_after", "fee")
    scored = tuning.score(result, days)
    return {"label": label, "dataset": dataset["name"], "overrides": overrides,
            "fills": [{k: f.get(k) for k in keep} for f in fills],
            "daily": scored["daily"], "profit": scored["profit"]}


def _cached(path: Path, refresh: bool) -> "list[dict]":
    if refresh or not path.exists():
        return []
    return json.loads(path.read_text())


def _entry_key(entry: dict) -> tuple:
    return entry["dataset"], tuning.overrides_key(entry["overrides"])


def _run(fn, tasks: list, workers: int) -> "list[dict]":
    if not tasks:
        return []
    print(f"replaying {len(tasks)} dataset(s) on {workers} worker(s)…", flush=True)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        return list(pool.map(fn, tasks))


def zone_off_overrides(job: dict) -> "list[dict]":
    """The job's buy × sell points with the zone off, then the two cells
    that check a replay today still gives the job's numbers: its base and
    the current configuration."""
    axes = {a["name"]: a["values"] for a in job["spec"]["axes"]}
    off = [{"buy_k": b, "sell_k": s, "zone_min_bars": 0}
           for b, s in itertools.product(axes["buy_k"], axes["sell_k"])]
    return off + [{}, dict(CURRENT)]


def zone_off_entries(job: dict, refresh: bool = False, workers: int = 4) -> "list[dict]":
    path = inputs_dir(ANALYSIS_ID) / "zone_off.json"
    spec = job["spec"]
    have = {_entry_key(e): e for e in _cached(path, refresh)}
    tasks = [
        (ds, spec["base"], o, spec["starting_cash"])
        for o in zone_off_overrides(job) for ds in spec["datasets"]
        if (ds["name"], tuning.overrides_key(o)) not in have
    ]
    for entry in _run(_evaluate, tasks, workers):
        have[_entry_key(entry)] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(have.values())))
    return list(have.values())


def exit_entries(job: dict, refresh: bool = False, workers: int = 4) -> "list[dict]":
    path = inputs_dir(ANALYSIS_ID) / "exits.json"
    spec = job["spec"]
    have = {(e["label"], e["dataset"]): e for e in _cached(path, refresh)
            if EXIT_CONFIGS.get(e["label"]) == e.get("overrides")}
    tasks = [
        (label, ds, spec["base"], o, spec["starting_cash"])
        for label, o in EXIT_CONFIGS.items() for ds in spec["datasets"]
        if (label, ds["name"]) not in have
    ]
    for entry in _run(_replay_fills, tasks, workers):
        have[(entry["label"], entry["dataset"])] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(have.values())))
    return list(have.values())


def mismatches(job: dict, entries: "list[dict]") -> "list[str]":
    """Check cells (base, current) whose replay today differs from the job's."""
    out = []
    for e in entries:
        o = e["overrides"]
        if o not in ({}, CURRENT):
            continue
        stored = (job.get("baseline") or {}).get(e["dataset"]) if not o else tuning.cell_at(
            job, e["dataset"], o)
        if not stored or stored.get("profit") != e["result"].get("profit") or stored.get(
                "daily") != e["result"].get("daily"):
            out.append(f"{e['dataset']} {o or 'base'}: job {stored and stored.get('profit')}, "
                       f"replay {e['result'].get('profit')}")
    return out


# --- numbers -----------------------------------------------------------------


def _stats(cell: dict) -> dict:
    return {
        "profit": cell["profit"], "per_session": tuning.daily_profit(cell),
        "sharpe": tuning.sharpe(cell), "win_rate": tuning.win_rate(cell),
        "trades": cell.get("trades"), "worst_day": cell["worst_day"],
        "sessions": tuning.session_profits(cell),
    }


def sign_flip_p(diffs: "list[float]", draws: int = 20_000, seed: int = 0) -> "float | None":
    """Two-sided paired sign-flip test of a total: the share of random sign
    flips of the sessions that changed whose total is at least as far from
    zero. Exact up to 16 changed sessions; None when nothing changed."""
    moved = [d for d in diffs if abs(d) > _FLAT]
    if not moved:
        return None
    total = abs(sum(moved))
    if len(moved) <= 16:
        flips = list(itertools.product((1, -1), repeat=len(moved)))
    else:
        rng = random.Random(seed)
        flips = [[rng.choice((1, -1)) for _ in moved] for _ in range(draws)]
    hits = sum(1 for signs in flips
               if abs(sum(s * d for s, d in zip(signs, moved))) >= total - 1e-9)
    return hits / len(flips)


def compare(job: dict, off: "list[dict]") -> "tuple[pd.DataFrame, dict]":
    """Every scored zone cell beside the zone-off cell at its buy and sell.

    Returns the frame (one row per zone cell) and the zone-off cells summed
    over the job's datasets, by (buy, sell).
    """
    names = tuning.dataset_names(job["spec"])
    parts: dict = {}
    for e in off:
        o = e["overrides"]
        if set(o) == {"buy_k", "sell_k", "zone_min_bars"} and o["zone_min_bars"] == 0:
            parts.setdefault((o["buy_k"], o["sell_k"]), {})[e["dataset"]] = e["result"]
    off_cells = {}
    for (b, s), by_name in parts.items():
        cell = tuning.combine({"buy_k": b, "sell_k": s, "zone_min_bars": 0},
                              [by_name.get(n) for n in names])
        if tuning.is_scored(cell):
            off_cells[(b, s)] = cell
    rows = []
    for cell in tuning.summed_cells(job):
        o = cell["overrides"]
        base = off_cells.get((o["buy_k"], o["sell_k"]))
        if not tuning.is_scored(cell) or base is None:
            continue
        on, of = _stats(cell), _stats(base)
        diffs = [a - b for a, b in zip(on["sessions"], of["sessions"])]
        weeks = [
            tuning.cell_at(job, n, o)["profit"] - parts[(o["buy_k"], o["sell_k"])][n]["profit"]
            for n in names
        ]
        rows.append({
            **o, **{f"{k}_on": v for k, v in on.items() if k != "sessions"},
            **{f"{k}_off": v for k, v in of.items() if k != "sessions"},
            "d_profit": on["profit"] - of["profit"],
            "d_sharpe": (on["sharpe"] - of["sharpe"])
            if on["sharpe"] is not None and of["sharpe"] is not None else float("nan"),
            "sessions_changed": sum(1 for d in diffs if abs(d) > _FLAT),
            "weeks_better": sum(1 for w in weeks if w > _FLAT),
            "weeks_worse": sum(1 for w in weeks if w < -_FLAT),
            "diffs": diffs, "sessions_on": on["sessions"], "sessions_off": of["sessions"],
        })
    return pd.DataFrame(rows), off_cells


def exit_kind(reasoning: str) -> str:
    for prefix, kind in EXIT_KINDS.items():
        if str(reasoning).startswith(prefix):
            return kind
    return "Other"


def exit_mix(entries: "list[dict]") -> pd.DataFrame:
    """How each replayed configuration's sells ended, and the round trips
    the zone take closed (whole position out) with what they made."""
    rows = []
    for label in EXIT_CONFIGS:
        mine = [e for e in entries if e["label"] == label]
        if not mine:
            continue
        counts = dict.fromkeys(EXIT_KINDS.values(), 0)
        trips = closed = 0
        closed_pnl = 0.0
        for e in mine:
            opened = None
            for f in e["fills"]:
                if f["action"] == "buy" and opened is None:
                    opened = (f["cash_after"] + f["price"] * f["filled_quantity"]
                              + (f.get("fee") or 0))
                if f["action"] != "sell":
                    continue
                kind = exit_kind(f["reasoning"])
                counts[kind] = counts.get(kind, 0) + 1
                if f["position_after"] == 0 and opened is not None:
                    trips += 1
                    if kind == "Zone take":
                        closed += 1
                        closed_pnl += f["cash_after"] - opened
                    opened = None
        rows.append({"Configuration": label, "Profit ($)": sum(e["profit"] for e in mine),
                     "Round trips": trips, **{k: v for k, v in counts.items() if v or k in (
                         "Sell level", "Stop loss", "Zone take")},
                     "Closed by the zone": closed, "Their P&L ($)": round(closed_pnl, 2)})
    frame = pd.DataFrame(rows).fillna(0)
    counted = [c for c in frame.columns
               if c not in ("Configuration", "Profit ($)", "Their P&L ($)")]
    frame[counted] = frame[counted].astype(int)
    order = ["Configuration", "Profit ($)", "Round trips", *[
        k for k in (*EXIT_KINDS.values(), "Other") if k in frame.columns],
        "Closed by the zone", "Their P&L ($)"]
    return frame[order]


# --- figures -----------------------------------------------------------------


def _layout(fig: go.Figure, height: int, title: str = "") -> go.Figure:
    fig.update_layout(
        title=title, height=height, margin=dict(l=50, r=20, t=60, b=40),
        paper_bgcolor=PALETTE["bg"], plot_bgcolor=PALETTE["panel"],
        font=dict(color=PALETTE["text"]), showlegend=True,
        legend=dict(orientation="h", y=-0.2),
    )
    fig.update_xaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    fig.update_yaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    return fig


def _usd(value: float) -> str:
    return f"{'+' if value >= 0 else '−'}${abs(value):,.0f}"


def current_heatmaps(frame: pd.DataFrame) -> go.Figure:
    here = frame[(frame.buy_k == CURRENT["buy_k"]) & (frame.sell_k == CURRENT["sell_k"])]
    lengths = sorted(here.zone_min_bars.unique())
    bands = sorted(here.zone_width.unique())
    at = {(r.zone_min_bars, r.zone_width): r for r in here.itertuples()}
    off_sharpe = here.sharpe_off.iloc[0]
    dp = [[at[(n, w)].d_profit for w in bands] for n in lengths]
    sh = [[at[(n, w)].sharpe_on for w in bands] for n in lengths]
    xs, ys = [f"{w:g}" for w in bands], [f"{n}" for n in lengths]
    fig = make_subplots(1, 2, horizontal_spacing=0.08, subplot_titles=(
        f"Profit against the zone off (${here.profit_off.iloc[0]:,.0f})",
        f"Sharpe ratio (zone off {off_sharpe:.2f})",
    ))
    fig.add_trace(go.Heatmap(
        z=dp, x=xs, y=ys, text=[[_usd(v) for v in row] for row in dp],
        texttemplate="%{text}", colorscale="RdYlGn", zmid=0, showscale=False,
        hovertemplate="Zone %{y} bars × %{x}<br>%{text} against the zone off<extra></extra>",
    ), 1, 1)
    fig.add_trace(go.Heatmap(
        z=sh, x=xs, y=ys, text=[[f"{v:.2f}" for v in row] for row in sh],
        texttemplate="%{text}", colorscale="RdYlGn", zmid=off_sharpe, showscale=False,
        hovertemplate="Zone %{y} bars × %{x}<br>Sharpe %{text}<extra></extra>",
    ), 1, 2)
    i, j = lengths.index(CURRENT["zone_min_bars"]), bands.index(CURRENT["zone_width"])
    for col in (1, 2):
        fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                      line=dict(color=PALETTE["accent"], width=3), row=1, col=col)
    fig.update_xaxes(title="Zone band (× minute move)", type="category")
    fig.update_yaxes(title="Zone length (bars)", type="category", col=1)
    fig.update_yaxes(type="category", col=2)
    _layout(fig, 440)
    fig.update_layout(showlegend=False)
    return fig


def session_labels(job: dict) -> "list[str]":
    """Each session's label in the order a summed cell lists its session
    profits (`tuning.combine`): dataset by dataset as the job adds them, each
    dataset's days in order. A day two datasets share is named twice."""
    spec = job["spec"]
    by_name = {ds["name"]: sorted(ds["days"]) for ds in spec["datasets"]}
    days = [(d, n) for n in tuning.dataset_names(spec) for d in by_name[n]]
    shared = {d for d, _ in days if sum(1 for e, _ in days if e == d) > 1}
    return [f"{d} ({n})" if d in shared else d for d, n in days]


def current_sessions(frame: pd.DataFrame, days: "list[str]") -> go.Figure:
    row = frame[(frame.buy_k == CURRENT["buy_k"]) & (frame.sell_k == CURRENT["sell_k"])
                & (frame.zone_min_bars == CURRENT["zone_min_bars"])
                & (frame.zone_width == CURRENT["zone_width"])].iloc[0]
    diffs = row.diffs
    fig = go.Figure(go.Bar(
        x=days, y=diffs,
        marker_color=[PALETTE["up"] if d > _FLAT else PALETTE["down"] if d < -_FLAT
                      else PALETTE["muted"] for d in diffs],
        customdata=list(zip(row.sessions_on, row.sessions_off)),
        hovertemplate=("%{x}<br>Zone on %{customdata[0]:$,.0f} · zone off "
                       "%{customdata[1]:$,.0f}<br>Difference %{y:$,.0f}<extra></extra>"),
        name="Zone on − zone off",
    ))
    fig.update_xaxes(type="category", tickangle=-60)
    fig.update_yaxes(title="Session profit difference", tickformat="$,.0f")
    return _layout(fig, 360)


def all_cells(frame: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    groups = (
        ("Zone better", frame.d_profit > _FLAT, PALETTE["up"]),
        ("Zone worse", frame.d_profit < -_FLAT, PALETTE["down"]),
        ("Unchanged (zone never fired)", frame.d_profit.abs() <= _FLAT, PALETTE["muted"]),
    )
    for name, mask, color in groups:
        part = frame[mask]
        fig.add_trace(go.Scatter(
            x=part.profit_off, y=part.profit_on, mode="markers", name=f"{name} ({len(part)})",
            marker=dict(color=color, size=6, opacity=0.6),
            customdata=part[["buy_k", "sell_k", "zone_min_bars", "zone_width", "d_profit"]],
            hovertemplate=("Buy %{customdata[0]:.2f} · sell %{customdata[1]:.2f} · zone "
                           "%{customdata[2]} × %{customdata[3]:g}<br>Zone off %{x:$,.0f} → "
                           "on %{y:$,.0f} (%{customdata[4]:+$,.0f})<extra></extra>"),
        ))
    low = min(frame.profit_off.min(), frame.profit_on.min())
    high = max(frame.profit_off.max(), frame.profit_on.max())
    fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="Same as zone off",
                             line=dict(color=PALETTE["text"], dash="dash", width=1),
                             hoverinfo="skip"))
    cur = frame[(frame.buy_k == CURRENT["buy_k"]) & (frame.sell_k == CURRENT["sell_k"])
                & (frame.zone_min_bars == CURRENT["zone_min_bars"])
                & (frame.zone_width == CURRENT["zone_width"])]
    fig.add_trace(go.Scatter(
        x=cur.profit_off, y=cur.profit_on, mode="markers", name="Current configuration",
        marker=dict(symbol="star", size=16, color=PALETTE["accent"],
                    line=dict(color=PALETTE["bg"], width=1)),
        hovertemplate="Current configuration<br>Zone off %{x:$,.0f} → on %{y:$,.0f}<extra></extra>",
    ))
    fig.update_xaxes(title="Zone off: profit over every session", tickformat="$,.0f")
    fig.update_yaxes(title="Zone on: profit over every session", tickformat="$,.0f")
    return _layout(fig, 520)


def by_buy_distance(frame: pd.DataFrame) -> go.Figure:
    groups = frame.groupby("buy_k")
    buys = sorted(frame.buy_k.unique())
    losing = {b for b in buys if (groups.get_group(b).profit_off <= 0).all()}
    xs = [f"{b:.2f}" + (" (losing)" if b in losing else "") for b in buys]
    mean_dp = [groups.get_group(b).d_profit.mean() for b in buys]
    mean_ds = [groups.get_group(b).d_sharpe.mean() for b in buys]
    better = [f"{(groups.get_group(b).d_profit > _FLAT).sum()} of {len(groups.get_group(b))} better"
              for b in buys]
    fig = make_subplots(1, 2, horizontal_spacing=0.1, subplot_titles=(
        "Mean profit change", "Mean Sharpe change"))
    colors = lambda values: [PALETTE["up"] if v > 0 else PALETTE["down"] for v in values]  # noqa: E731
    fig.add_trace(go.Bar(x=xs, y=mean_dp, marker_color=colors(mean_dp), customdata=better,
                         hovertemplate="Buy %{x}<br>%{y:$,.0f} · %{customdata}<extra></extra>"),
                  1, 1)
    fig.add_trace(go.Bar(x=xs, y=mean_ds, marker_color=colors(mean_ds), customdata=better,
                         hovertemplate="Buy %{x}<br>%{y:+.2f} · %{customdata}<extra></extra>"),
                  1, 2)
    fig.update_xaxes(title="Buy distance", type="category")
    fig.update_yaxes(tickformat="$,.0f", col=1)
    fig.update_yaxes(tickformat="+.2f", col=2)
    _layout(fig, 400)
    fig.update_layout(showlegend=False)
    return fig


# --- tables ------------------------------------------------------------------


def _config_row(label: str, row, sessions: int) -> dict:
    on = row is not None and "d_profit" in row
    return {
        "Configuration": label,
        "Profit ($)": row["profit_on"] if on else row["profit_off"],
        "Profit a session ($)": (row["profit_on"] if on else row["profit_off"]) / sessions,
        "Sharpe": row["sharpe_on"] if on else row["sharpe_off"],
        "Win rate": row["win_rate_on"] if on else row["win_rate_off"],
        "Worst day ($)": row["worst_day_on"] if on else row["worst_day_off"],
        "Against zone off ($)": row["d_profit"] if on else None,
        "Sessions changed": row["sessions_changed"] if on else None,
        "Weeks better / worse": f"{row['weeks_better']} / {row['weeks_worse']}" if on else "—",
        "Sign-flip p": sign_flip_p(row["diffs"]) if on else None,
    }


def current_table(frame: pd.DataFrame, sessions: int) -> pd.DataFrame:
    here = frame[(frame.buy_k == CURRENT["buy_k"]) & (frame.sell_k == CURRENT["sell_k"])]
    cur = here[(here.zone_min_bars == CURRENT["zone_min_bars"])
               & (here.zone_width == CURRENT["zone_width"])].iloc[0]
    others = here.drop(cur.name)
    zone = lambda r: f"Zone {int(r['zone_min_bars'])} bars × {r['zone_width']:.1f}"  # noqa: E731
    ranked = others.sort_values("d_profit")
    median = ranked.iloc[len(ranked) // 2]
    picks = [
        ("Zone off", {k: cur[k] for k in cur.index if k.endswith("_off")}),
        (f"{zone(cur)} (current)", cur),
        (f"Best other by profit: {zone(ranked.iloc[-1])}", ranked.iloc[-1]),
        (f"Best by Sharpe: {zone(here.loc[here.sharpe_on.idxmax()])}",
         here.loc[here.sharpe_on.idxmax()]),
        (f"Median zone setting: {zone(median)}", median),
        (f"Worst: {zone(ranked.iloc[0])}", ranked.iloc[0]),
    ]
    return pd.DataFrame([_config_row(label, row, sessions) for label, row in picks])


def region_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, part in (("Profitable with the zone off", frame[frame.profit_off > 0]),
                       ("Losing with the zone off", frame[frame.profit_off <= 0])):
        if part.empty:
            continue
        rows.append({
            "Setups": name, "Zone cells": len(part),
            "Buy × sell points": len(part[["buy_k", "sell_k"]].drop_duplicates()),
            "Zone better": int((part.d_profit > _FLAT).sum()),
            "Zone worse": int((part.d_profit < -_FLAT).sum()),
            "Unchanged": int((part.d_profit.abs() <= _FLAT).sum()),
            "Mean profit change ($)": part.d_profit.mean(),
            "Median profit change ($)": part.d_profit.median(),
            "Mean Sharpe change": part.d_sharpe.mean(),
            "Median Sharpe change": part.d_sharpe.median(),
            "Still losing with the zone": int((part.profit_on < 0).sum()),
        })
    return pd.DataFrame(rows)


def setting_table(frame: pd.DataFrame) -> pd.DataFrame:
    part = frame[frame.profit_off > 0]
    rows = []
    for (n, w), g in part.groupby(["zone_min_bars", "zone_width"]):
        rows.append({
            "Zone length (bars)": int(n), "Zone band": float(w),
            "Points better": f"{int((g.d_profit > _FLAT).sum())} of {len(g)}",
            "Share better": (g.d_profit > _FLAT).mean() * 100,
            "Mean profit change ($)": g.d_profit.mean(),
            "Median profit change ($)": g.d_profit.median(),
            "Mean Sharpe change": g.d_sharpe.mean(),
        })
    return pd.DataFrame(rows)


def off_grid_table(off_cells: dict, sessions: int) -> pd.DataFrame:
    buys = sorted({b for b, _ in off_cells})
    sells = sorted({s for _, s in off_cells})
    rows = []
    for b in buys:
        row = {"Buy distance": f"{b:.2f}"}
        for s in sells:
            cell = off_cells.get((b, s))
            row[f"Profit at sell {s:.2f} ($)"] = cell["profit"] if cell else None
            row[f"Sharpe at sell {s:.2f}"] = tuning.sharpe(cell) if cell else None
        rows.append(row)
    return pd.DataFrame(rows)


# --- the record --------------------------------------------------------------


_USD = "%,.0f"
_SIGNED_USD = "%+,.0f"


def build(job: dict, off: "list[dict]", exits: "list[dict]") -> dict:
    frame, off_cells = compare(job, off)
    if frame.empty:
        raise ValueError("no zone cell has a zone-off cell to compare with")
    spec = job["spec"]
    days = sorted({d for ds in spec["datasets"] for d in ds["days"]})
    sessions = sum(len(ds["days"]) for ds in spec["datasets"])
    first, last = date.fromisoformat(days[0]), date.fromisoformat(days[-1])
    span = f"{first:%d %b} – {last:%d %b %Y}"

    regions = region_table(frame)
    good = regions.iloc[0]
    bad = regions.iloc[1] if len(regions) > 1 else None
    current = current_table(frame, sessions)
    off_row, cur_row = current.iloc[0], current.iloc[1]
    here = frame[(frame.buy_k == CURRENT["buy_k"]) & (frame.sell_k == CURRENT["sell_k"])]
    others = here[~((here.zone_min_bars == CURRENT["zone_min_bars"])
                    & (here.zone_width == CURRENT["zone_width"]))]
    settings = setting_table(frame)
    p = cur_row["Sign-flip p"]

    summary = "\n".join([
        "**No edge.** Where MU HighLow makes money, adding the zone exit usually lowers "
        "profit and leaves the Sharpe ratio where it was. It only shrinks the losses of "
        "setups that lose anyway.",
        "",
        f"- **Profitable setups** ({good['Zone cells']} zone cells): the zone is worse in "
        f"{good['Zone worse']}, better in {good['Zone better']}, unchanged in "
        f"{good['Unchanged']}; mean {_usd(good['Mean profit change ($)'])}, median Sharpe change "
        f"{good['Median Sharpe change']:+.2f}.",
        *([f"- **Losing setups** ({bad['Zone cells']} cells): "
           f"{_usd(bad['Mean profit change ($)'])} and {bad['Mean Sharpe change']:+.2f} Sharpe on "
           f"average, but {bad['Still losing with the zone']} still lose."] if bad is not None
          else []),
        f"- **Current configuration** (buy {CURRENT['buy_k']:.2f}, sell {CURRENT['sell_k']:.2f}, "
        f"zone {CURRENT['zone_min_bars']} bars × {CURRENT['zone_width']:.1f}): "
        f"${cur_row['Profit ($)']:,.0f}, Sharpe {cur_row['Sharpe']:.2f}, against "
        f"${off_row['Profit ($)']:,.0f}, {off_row['Sharpe']:.2f} with the zone off — "
        f"{_usd(cur_row['Against zone off ($)'])} from {int(cur_row['Sessions changed'])} of {sessions} "
        f"sessions" + (f" (sign-flip p {p:.2f})" if p is not None else "") + ". "
        f"{int((others.d_profit < -_FLAT).sum())} of the other {len(others)} zone settings "
        "there make less than the zone off.",
        f"- **No zone length or band helps consistently**: each setting beats the zone off "
        f"at only {settings['Share better'].min():.0f}–{settings['Share better'].max():.0f}% "
        "of the profitable buy × sell points.",
        "",
        "Suggested: switch MU's zone exit off — about the same result on these weeks, one "
        "fragile setting fewer. In future zone sweeps, put 0 on the zone length axis.",
    ])
    method = "\n".join([
        f"- **Data**: tuning job `{JOB_ID}` (MU, HighLow), {len(spec['datasets'])} weeks, "
        f"{sessions} sessions, {span}, every session in sample.",
        "- **Zone off**: the job never ran zone length 0, so each of its buy × sell points was "
        "replayed with it off — same base, sessions, tape and starting cash. Two of the job's "
        "own cells (its base and the current configuration) were replayed alongside and "
        "matched the job to the cent.",
        "- **What zone off means here**: the base has momentum confirmation 0, so the momentum "
        "take is off too — with the zone off there is no take exit at all, only the sell "
        "level, the stop loss and the close flatten. Switching the zone on also brings the "
        "runner and breakeven rules that come with any take.",
        "- **Sign-flip p**: a paired test over the sessions the zone changed — the share of "
        "random sign flips of those differences whose total is at least as far from zero.",
        "- **Limits**: one ticker and one model, 8 weeks; the profitable / losing split is by "
        "the zone-off profit at the same buy and sell.",
    ])

    # `$…$` pairs would read as LaTeX in st.markdown.
    summary, method = summary.replace("$", "\\$"), method.replace("$", "\\$")
    blocks = [
        table_block(
            current, f"At the current buy and sell ({CURRENT['buy_k']:.2f} / "
            f"{CURRENT['sell_k']:.2f})",
            f"Profit over all {sessions} sessions. *Against zone off*: the difference at the "
            "same buy and sell; *Sessions changed*: sessions whose profit moved by more than "
            "50¢.",
            {"Profit ($)": _USD, "Profit a session ($)": _USD, "Sharpe": "%.2f",
             "Win rate": "%.1f%%", "Worst day ($)": _SIGNED_USD,
             "Against zone off ($)": _SIGNED_USD, "Sessions changed": "%d",
             "Sign-flip p": "%.2f"},
        ),
        figure_block(
            current_heatmaps(frame), "Every zone setting at the current buy and sell",
            "Framed: the current configuration. Left, the difference in profit from the zone "
            "off; right, the Sharpe ratio, coloured around the zone off's.",
        ),
        figure_block(
            current_sessions(frame, session_labels(job)),
            "The current configuration, session by session",
            "Session profit with the zone on minus with it off. Grey sessions did not change: "
            "the zone never formed before the sell level, the stop or the close.",
        ),
        figure_block(
            all_cells(frame), "Every zone cell against the zone off at its buy and sell",
            "Above the dashed line the zone exit made more; below, less. Red points under "
            "the line on the right are profitable setups the zone made worse; green ones on "
            "the left, losing setups it lost less on.",
        ),
        figure_block(
            by_buy_distance(frame), "By buy distance",
            "Mean change from adding the zone exit, over every zone setting and sell distance "
            "at that buy distance.",
        ),
        table_block(
            regions, "Profitable and losing setups",
            "A zone cell counts as profitable when the zone-off cell at its buy and sell made "
            "money.",
            {"Mean profit change ($)": _SIGNED_USD, "Median profit change ($)": _SIGNED_USD,
             "Mean Sharpe change": "%+.2f", "Median Sharpe change": "%+.2f"},
        ),
        table_block(
            settings, "By zone setting (profitable setups only)",
            "Each setting over the buy × sell points that made money with the zone off.",
            {"Zone band": "%.1f", "Share better": "%.0f%%",
             "Mean profit change ($)": _SIGNED_USD, "Median profit change ($)": _SIGNED_USD,
             "Mean Sharpe change": "%+.2f"},
        ),
        table_block(
            exit_mix(exits), "How the trades ended",
            "Sells by the exit that made them, from replaying each configuration fill by fill. "
            "A zone take sells 70% of the position, or all of it when the sell level is too "
            "close to keep a runner for; *Closed by the zone* counts the round trips it ended.",
            {"Profit ($)": _SIGNED_USD, "Their P&L ($)": _SIGNED_USD},
        ),
        table_block(
            off_grid_table(off_cells, sessions), "Zone off: every buy × sell point",
            f"Profit over all {sessions} sessions and its Sharpe ratio, replayed for this "
            "analysis.",
            {c: (_USD if c.startswith("Profit") else "%.2f")
             for c in off_grid_table(off_cells, sessions).columns if c != "Buy distance"},
        ),
        text_block(method, "Method and limits"),
    ]
    return {
        "id": ANALYSIS_ID, "name": NAME,
        "about": f"MU · HighLow · tuning job {JOB_ID} · {sessions} sessions, {span}",
        "summary": summary, "blocks": blocks,
    }


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description=NAME)
    parser.add_argument("--replay", action="store_true", help="ignore cached replays")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    _env()
    job = tuning.get_job(JOB_ID)
    if job is None:
        print(f"tuning job {JOB_ID} not found", file=sys.stderr)
        return 1
    off = zone_off_entries(job, args.replay, args.workers)
    wrong = mismatches(job, off)
    if wrong:
        print("replays no longer match the job — re-run it before this analysis:\n  "
              + "\n  ".join(wrong), file=sys.stderr)
        return 1
    exits = exit_entries(job, args.replay, args.workers)
    print(f"saved {save(build(job, off, exits))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
