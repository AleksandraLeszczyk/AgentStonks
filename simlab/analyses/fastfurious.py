"""Custom analysis "Fast&Furious model" (2026-12-20).

Fast&Furious (`fastfurious`, AAPL) was removed from the apps on 2026-12-20.
This record keeps what it showed: how it traded, what its notebook found, its
two tuning jobs and their grids, the metrics of its configuration beside the
other AAPL pairs' on the same sessions, and its profit session by session.

    python -m simlab.analyses.fastfurious

Nothing is replayed: the model's code is gone. The final job was run on the
day of the removal, on the model and rules the app last traded, over the same
50 sessions the other AAPL pairs' current configurations are replayed on; the
first is the October job on the original model. Every number is read off the
two archived jobs, the other pairs' base replays (`tuning/bases/`, kept to the
final job's sessions) and SimLab's stored minute bars (for holding AAPL
through each session). Before saving, the builder checks that the final job
is the shipped configuration's grid on one tape with every session forecast,
that its starting configuration and the current cell are the same replays,
that each comparison covers every session, and that its own session sums give
ML Lab's totals for the same cells. If any check fails, nothing is saved.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from agent_stonks.config import PALETTE
from agent_stonks.market_hours import MARKET_TZ

from ml_lab import tuning
from .. import data as sim_data
from . import figure_block, save, table_block, text_block

ANALYSIS_ID = "fastfurious-model"
NAME = "Fast&Furious model"
MODEL_KEY = "fastfurious"
TICKER = "AAPL"
ADDED, AMENDED, REMOVED = "2026-10-13", "2026-10-21", "2026-12-20"
ARCHIVE = sim_data.SIMLAB_DIR / "archive" / "2026-12-20"
# The first job was archived with the rest of SimLab on 2026-10-21, when the
# `live` tape replaced the old ones; it stays in that snapshot.
FIRST_ARCHIVE = sim_data.SIMLAB_DIR / "archive" / "2026-10-21"
# The first job: the original model (`fastfurious_AAPL`) and its rules, on
# yfinance bars, special days sat out. The final one: the amended model the
# app traded from 2026-10-21, on the `live` tape, every day traded.
JOB_FIRST = "20261013-140300-8ec7cc"
JOB_FINAL = "20261220-200700-1428b0"
AXES = ("ff_entry_quantile", "ff_stop_k")
AXIS_TEXT = {
    "ff_entry_quantile": "Entry threshold, quantile of |forecast| over the last 20 sessions",
    "ff_stop_k": "Stop, × the forecast 2-hour drop under the fill",
}
# No base configuration was ever stored for the pair: it traded the shipped
# defaults, the amended re-run's pick (`config.APPLE_TRADER_FF_*`).
SHIPPED = {"ff_entry_quantile": 0.9, "ff_stop_k": 2.0, "ff_hold_minutes": 30,
           "ff_exit_on_sell_signal": False}
# The amended re-run of the notebook's selection had looked at 2026 through
# its test month (8 Sep – 9 Oct) before it picked these rules: the sessions to
# this day were seen, the ones after it were not.
SEEN_THROUGH = "2026-10-09"
# The other AAPL pairs, each at its own current configuration.
COMPARE = {
    "highlow": "HighLow, its current configuration",
    "highlow2": "HighLow2, its current configuration",
    "goodmoments": "GoodMoments, its current configuration",
    "highlow_goodmoments": "HighLow + GoodMoments, its current configuration",
    # Removed 2026-12-25 with its base replays: the saved record has its row,
    # a rebuild would not find it.
    "highlow_chain": "HighLow Chain, its current configuration",
    "medianmove": "MedianMove (no model), its current configuration",
}
HOLD_NAME = "Holding AAPL through every session"
# The live app's saved sessions (`session_store`), one file a trading day.
SESSIONS_DIR = sim_data.SIMLAB_DIR.parent / "sessions"
_USD = "%,.0f"
_SIGNED_USD = "%+,.0f"
# A job's totals are summed from each dataset's rounded profit, this
# builder's from each session's: they part by cents.
_PROFIT_TOLERANCE = 0.50
_SHARPE_TOLERANCE = 0.001


# --- reading the archive -----------------------------------------------------


def load_job(job_id: str, archive: Path) -> dict:
    return json.loads((archive / "tuning" / f"{job_id}.json").read_text())


def axis_overrides(config: dict) -> dict:
    """A configuration's place on the jobs' grid."""
    return {name: config[name] for name in AXES}


def label(overrides: dict) -> str:
    """quantile / stop, as the grid writes them."""
    return f"{overrides['ff_entry_quantile']:.2f} / {overrides['ff_stop_k']:g}"


def job_days(job: dict) -> "list[str]":
    return sorted(day for ds in job["spec"]["datasets"] for day in ds["days"])


def sessions_of(job: dict, overrides: "dict | None") -> "tuple[dict, dict]":
    """Each session's profit and fill counts of one cell of `job` (its
    starting configuration with `overrides` None), over every dataset."""
    daily, counts = {}, {}
    for name in tuning.dataset_names(job["spec"]):
        cell = (job.get("baseline") or {}).get(name) if overrides is None \
            else tuning.cell_at(job, name, overrides)
        if not tuning.is_scored(cell):
            raise ValueError(f"job {job['job_id']} has no scored cell for {overrides} on {name}")
        for day, profit in cell["daily"].items():
            if day in daily:
                raise ValueError(f"job {job['job_id']}: session {day} is in two datasets")
            daily[day] = float(profit)
        counts.update(cell.get("day_counts") or {})
    return daily, counts


def sessions_of_base(path: Path, days: "list[str]", feed: str) -> "tuple[dict, dict, list[str]]":
    """A base replay's profit and fill counts on `days`, and when it was
    replayed. Every one of `days` has to be in it, on `feed`."""
    record = json.loads(path.read_text())
    daily, counts, when = {}, {}, set()
    for entry in record["datasets"].values():
        if entry.get("feed") != feed:
            continue
        cell = entry["cell"]
        for day, profit in (cell.get("daily") or {}).items():
            if day in days:
                daily[day] = float(profit)
                when.add(str(entry.get("replayed_at", ""))[:10])
        for day, count in (cell.get("day_counts") or {}).items():
            if day in days:
                counts[day] = count
    missing = sorted(set(days) - set(daily))
    if missing:
        raise ValueError(f"{path.name} has no {feed} replay of {len(missing)} sessions: "
                         f"{missing[:3]}…")
    return daily, counts, sorted(d for d in when if d)


def _et_minute(bar: dict) -> "tuple[int, int]":
    when = datetime.fromisoformat(str(bar["t"]).replace("Z", "+00:00")).astimezone(MARKET_TZ)
    return when.hour, when.minute


def held_sessions(days: "list[str]", feed: str, cash: float, pct: float,
                  load=sim_data.load_day_bars) -> dict:
    """What `pct`% of `cash` made holding the ticker from each session's 09:30
    open to its 15:59 close, no fees -- the notebook's "long the session"."""
    out = {}
    for day in days:
        bars = {_et_minute(b): b for b in load(TICKER, date.fromisoformat(day), feed)}
        first, last = bars.get((9, 30)), bars.get((15, 59))
        if first is None or last is None:
            raise ValueError(f"SimLab's {feed} bars of {day} have no 09:30 or 15:59 bar")
        out[day] = cash * pct / 100.0 * (float(last["c"]) / float(first["o"]) - 1.0)
    return out


def live_sessions(folder: Path = SESSIONS_DIR) -> "list[str]":
    """The live app's saved sessions that ran the model: the days whose file
    names its key."""
    needle = f'"{MODEL_KEY}"'
    return sorted(p.stem for p in folder.glob("*.json") if needle in p.read_text(errors="ignore"))


# --- numbers -----------------------------------------------------------------


def metrics(daily: dict, counts: "dict | None") -> dict:
    """Profit, ML Lab's Sharpe ratio (every session counted, traded or not),
    round trips and wins (None without fill counts), the sessions that made or
    lost money, the best and worst session and the largest fall of the
    running total from its high."""
    days = sorted(daily)
    values = [daily[d] for d in days]
    run = high = drawdown = 0.0
    for value in values:
        run += value
        high = max(high, run)
        drawdown = max(drawdown, high - run)
    trips = wins = None
    if counts is not None:
        trips = sum(c.get("round_trips") or 0 for d, c in counts.items() if d in daily)
        wins = sum(c.get("wins") or 0 for d, c in counts.items() if d in daily)
    std = statistics.stdev(values) if len(values) > 1 else None
    return {
        "sessions": len(values), "profit": sum(values),
        "sharpe": tuning.sharpe_ratio(sum(values) / len(values), std) if values else None,
        "round_trips": trips, "wins": wins,
        "win_rate": 100.0 * wins / trips if trips else None,
        "days_traded": sum(1 for v in values if v), "days_up": sum(1 for v in values if v > 0),
        "days_down": sum(1 for v in values if v < 0),
        "best_day": max(values), "worst_day": min(values), "max_drawdown": drawdown,
    }


def largest_drawdown(daily: dict) -> "tuple[float, str, str]":
    """The largest fall of the running total: its size, the session of the
    high it fell from and the session it bottomed on."""
    run, high, high_day, best = 0.0, 0.0, None, (0.0, None, None)
    for day in sorted(daily):
        run += daily[day]
        if run > high:
            high, high_day = run, day
        if high - run > best[0]:
            best = (high - run, high_day, day)
    return best


def mismatches(job: dict, overrides: "dict | None") -> "list[str]":
    """Where this builder's sums of a cell differ from ML Lab's own."""
    daily, counts = sessions_of(job, overrides)
    mine = metrics(daily, counts if counts else None)
    summed = tuning.summed_baseline(job) if overrides is None \
        else tuning.summed_cell(job, overrides)
    where = f"{job['job_id']} {'start' if overrides is None else label(overrides)}"
    out = []
    if abs(mine["profit"] - summed["profit"]) > _PROFIT_TOLERANCE:
        out.append(f"{where}: profit {mine['profit']:.2f} ≠ {summed['profit']:.2f}")
    if counts and (mine["round_trips"], mine["wins"]) != (summed["round_trips"], summed["wins"]):
        out.append(f"{where}: round trips / wins {mine['round_trips']}/{mine['wins']} ≠ "
                   f"{summed['round_trips']}/{summed['wins']}")
    sharpe = tuning.sharpe(summed)
    if sharpe is not None and mine["sharpe"] is not None \
            and abs(mine["sharpe"] - sharpe) > _SHARPE_TOLERANCE:
        out.append(f"{where}: Sharpe {mine['sharpe']:.4f} ≠ {sharpe:.4f}")
    return out


def _all_cells(job: dict) -> "list[tuple[str, dict]]":
    out = [(name, cell) for name, cells in (job.get("cells") or {}).items() for cell in cells]
    out += [(name, cell) for name, cell in (job.get("baseline") or {}).items()]
    return out


def checks(first: dict, final: dict) -> "list[str]":
    """Why the record would be wrong, or nothing."""
    out = []
    for job in (first, final):
        base = job["spec"]["base"]
        if base.get("model_key") != MODEL_KEY or base.get("ticker") != TICKER:
            out.append(f"job {job['job_id']} is not {MODEL_KEY} on {TICKER}")
        if job.get("status") != tuning.FINISHED:
            out.append(f"job {job['job_id']} is {job.get('status')}, not finished")
        if [a["name"] for a in job["spec"]["axes"]] != list(AXES):
            out.append(f"job {job['job_id']} does not sweep {AXES}")
    base = final["spec"]["base"]
    shipped = {k: base.get(k) for k in SHIPPED}
    if shipped != SHIPPED:
        out.append(f"job {JOB_FINAL} does not start from the shipped rules: {shipped}")
    if base.get("skip_events"):
        out.append(f"job {JOB_FINAL} sits days out ({base['skip_events']})")
    feeds = {ds.get("feed") for ds in final["spec"]["datasets"]}
    if len(feeds) != 1:
        out.append(f"job {JOB_FINAL}'s datasets are on more than one tape: {sorted(map(str, feeds))}")
    expected = len(tuning.combos(final["spec"])) + 1
    for name in tuning.dataset_names(final["spec"]):
        have = len((final.get("cells") or {}).get(name) or []) + bool((final.get("baseline") or {}).get(name))
        if have != expected:
            out.append(f"job {JOB_FINAL} has {have} of {expected} replays on {name}")
    for name, cell in _all_cells(final):
        if not tuning.is_scored(cell):
            out.append(f"job {JOB_FINAL}: an unscored cell on {name} ({cell.get('error') or cell.get('invalid')})")
        elif cell.get("no_forecast_days"):
            out.append(f"job {JOB_FINAL}: {name} {cell['overrides']} could not forecast "
                       f"{cell['no_forecast_days']}")
    if out:
        return out
    current = axis_overrides(base)
    # The starting configuration is the current cell: one replay made twice.
    for name in tuning.dataset_names(final["spec"]):
        start = (final.get("baseline") or {}).get(name) or {}
        cell = tuning.cell_at(final, name, current) or {}
        if start.get("daily") != cell.get("daily"):
            out.append(f"job {JOB_FINAL}: the start and the cell {label(current)} differ on {name}")
    if tuning.summed_cell(final, current) is None:
        out.append(f"job {JOB_FINAL} has no cell at its start {label(current)}")
    for job in (first, final):
        bests = tuning.bests(job)
        # The first job's start (0.95 / 1.5) is not on its own grid.
        start = axis_overrides(job["spec"]["base"])
        cells = [None] + ([start] if on_grid(job, start) else []) + [
            b["overrides"] for b in bests.values() if b]
        seen = []
        for overrides in cells:
            if overrides in seen:
                continue
            seen.append(overrides)
            if overrides is not None and tuning.summed_cell(job, overrides) is None:
                out.append(f"job {job['job_id']} has no summed cell at {label(overrides)}")
                continue
            out += mismatches(job, overrides)
    return out


def on_grid(job: dict, overrides: dict) -> bool:
    return all(overrides[a["name"]] in a["values"] for a in job["spec"]["axes"])


def grid_frame(job: dict) -> pd.DataFrame:
    """Profit, Sharpe and round trips of every combination, summed."""
    return pd.DataFrame([
        {"ff_entry_quantile": c["overrides"]["ff_entry_quantile"],
         "ff_stop_k": c["overrides"]["ff_stop_k"], "profit": c["profit"],
         "sharpe": tuning.sharpe(c), "round_trips": c.get("round_trips")}
        for c in tuning.summed_cells(job) if tuning.is_scored(c)
    ])


def profitable(job: dict) -> "tuple[int, int]":
    cells = [c for c in tuning.summed_cells(job) if tuning.is_scored(c)]
    return sum(1 for c in cells if c["profit"] > 0), len(cells)


def _usd(value: float) -> str:
    return f"{'+' if value >= 0 else '−'}${abs(value):,.0f}"


def _day(day: str) -> str:
    return f"{date.fromisoformat(day):%-d %b}"


def _span(days: "list[str]") -> str:
    first, last = date.fromisoformat(days[0]), date.fromisoformat(days[-1])
    return f"{first:%-d %b} – {last:%-d %b %Y}"


def _gap(days: "list[str]") -> "tuple[str, str] | None":
    """The first and last weekday of the longest stretch without a session,
    when it is longer than a weekend."""
    best = None
    for before, after in zip(days, days[1:]):
        a, b = date.fromisoformat(before), date.fromisoformat(after)
        if (b - a).days > 4 and (best is None or (b - a) > best[1] - best[0]):
            best = (a, b)
    if best is None:
        return None
    first = pd.bdate_range(best[0], best[1])[1]
    last = pd.bdate_range(best[0], best[1])[-2]
    return first.date().isoformat(), last.date().isoformat()


# --- figures -----------------------------------------------------------------


def _layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=60, r=20, t=40, b=40),
        paper_bgcolor=PALETTE["bg"], plot_bgcolor=PALETTE["panel"],
        font=dict(color=PALETTE["text"]), legend=dict(orientation="h", y=-0.12),
    )
    fig.update_xaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    fig.update_yaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    return fig


def _k(value: "float | None") -> str:
    if value is None:
        return ""
    if abs(value) < 50:
        return "0.0"
    return f"{'+' if value >= 0 else '−'}{abs(value) / 1000:.1f}"


def grid_heatmap(frame: pd.DataFrame, solid: dict, dotted: "dict | None") -> go.Figure:
    """Profit of every quantile × stop, one cell framed solid and one dotted
    (none, or the same cell: solid only)."""
    qs = sorted(frame.ff_entry_quantile.unique())
    stops = sorted(frame.ff_stop_k.unique())
    at = {(r.ff_entry_quantile, r.ff_stop_k): r.profit for r in frame.itertuples()}
    z = [[at.get((q, s)) for s in stops] for q in qs]
    xs, ys = [f"{s:g}" for s in stops], [f"{q:.2f}" for q in qs]
    fig = go.Figure(go.Heatmap(
        z=z, x=xs, y=ys, text=[[_k(v) for v in row] for row in z], texttemplate="%{text}",
        colorscale="RdYlGn", zmid=0, showscale=False, xgap=2, ygap=2,
        hovertemplate="Quantile %{y} · stop %{x}<br>%{z:$,.0f}<extra></extra>",
    ))
    frames = [(dotted, PALETTE["text"], "dot")] if dotted and dotted != solid else []
    for overrides, color, dash in frames + [(solid, PALETTE["accent"], "solid")]:
        i, j = qs.index(overrides["ff_entry_quantile"]), stops.index(overrides["ff_stop_k"])
        fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                      line=dict(color=color, width=3, dash=dash))
    fig.update_xaxes(title="Stop (× the forecast 2-hour drop under the fill)", type="category",
                     showgrid=False)
    fig.update_yaxes(title="Entry threshold (quantile of the last 20 sessions)", type="category",
                     autorange="reversed", showgrid=False)
    _layout(fig, 440)
    fig.update_layout(showlegend=False)
    return fig


def daily_figure(current: dict, best: dict, best_name: str, days: "list[str]") -> go.Figure:
    """Running totals (the current configuration and the grid's best) over
    each session's profit, with the sessions the notebook had seen shaded."""
    index = pd.to_datetime(days)
    run = pd.Series([current[d] for d in days], index=index).cumsum()
    run_best = pd.Series([best[d] for d in days], index=index).cumsum()
    profits = [current[d] for d in days]
    fig = make_subplots(2, 1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(
        x=run_best.index, y=run_best.values, name=best_name,
        line=dict(color=PALETTE["muted"], dash="dash", width=1.5),
        hovertemplate="%{x|%-d %b}<br>Grid's best %{y:$,.0f}<extra></extra>",
    ), 1, 1)
    fig.add_trace(go.Scatter(
        x=run.index, y=run.values, name="Current configuration", mode="lines+markers",
        line=dict(color=PALETTE["accent"], width=2.5), marker=dict(size=4),
        hovertemplate="%{x|%-d %b}<br>Running total %{y:$,.0f}<extra></extra>",
    ), 1, 1)
    fig.add_trace(go.Bar(
        x=index, y=profits, name="Session profit", showlegend=False,
        marker_color=[PALETTE["up"] if v > 0 else PALETTE["down"] for v in profits],
        hovertemplate="%{x|%-d %b}<br>%{y:$,.0f}<extra></extra>",
    ), 2, 1)
    size, high_day, low_day = largest_drawdown(current)
    if high_day and low_day:
        fig.add_trace(go.Scatter(
            x=pd.to_datetime([high_day, low_day]), y=[run[high_day], run[low_day]],
            mode="markers+text", showlegend=False, hoverinfo="skip",
            marker=dict(size=9, color=PALETTE["accent"], line=dict(color=PALETTE["bg"], width=1)),
            text=["", f"−${size:,.0f} from {_day(high_day)}"], textposition="bottom center",
        ), 1, 1)
    seen = [d for d in days if d <= SEEN_THROUGH]
    if seen:
        x0 = pd.Timestamp(seen[0]) - pd.Timedelta(hours=12)
        x1 = pd.Timestamp(seen[-1]) + pd.Timedelta(hours=12)
        fig.add_vrect(x0=x0, x1=x1, fillcolor=PALETTE["orange"], opacity=0.08, line_width=0,
                      row="all", col=1)
        fig.add_annotation(x=x0 + (x1 - x0) / 2, y=1, yref="y domain", yanchor="top",
                           text="seen by the notebook's re-run", showarrow=False, row=1, col=1)
    gap = _gap(days)
    if gap:
        x0 = pd.Timestamp(gap[0]) - pd.Timedelta(hours=12)
        x1 = pd.Timestamp(gap[1]) + pd.Timedelta(hours=12)
        fig.add_vrect(x0=x0, x1=x1, fillcolor=PALETTE["grid"], opacity=0.5, line_width=0,
                      row="all", col=1)
        fig.add_annotation(x=x0 + (x1 - x0) / 2, y=1, yref="y domain", yanchor="top",
                           text="not simulated", showarrow=False, row=1, col=1)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], tickformat="%-d %b")
    top = max(run.max(), run_best.max(), 0.0)
    bottom = min(run.min(), run_best.min(), 0.0)
    pad = max(top - bottom, 1.0)
    fig.update_yaxes(title="Running total", tickformat="$,.0f", row=1, col=1,
                     range=[bottom - 0.08 * pad, top + 0.25 * pad])
    fig.update_yaxes(title="Session", tickformat="$,.0f", row=2, col=1)
    return _layout(fig, 560)


# --- tables ------------------------------------------------------------------


def jobs_table(first: dict, final: dict) -> pd.DataFrame:
    rows = []
    for tag, job, what in (
        ("First", first, "original model (fastfurious_AAPL) and its rules"),
        ("Final", final, "amended model (fastfurious_AAPL_amended), the rules the app traded"),
    ):
        best = tuning.bests(job)
        win, total = profitable(job)
        start = tuning.summed_baseline(job)
        days = job_days(job)
        rows.append({
            "Job": f"{tag} · {job['job_id']}",
            "Run": str(job.get("created_at", ""))[:10],
            "Model and rules": what,
            "Tape": ", ".join(sorted({str(ds.get("feed")) for ds in job["spec"]["datasets"]})),
            "Sessions": f"{len(days)} ({_span(days)})",
            "Days sat out": ", ".join(job["spec"]["base"].get("skip_events") or ()) or "none",
            "Starting configuration (quantile / stop)": label(axis_overrides(job["spec"]["base"])),
            "Starting profit ($)": start["profit"],
            "Combinations profitable": f"{win:,} of {total:,}",
            "Best by profit": label(best["profit"]["overrides"]),
            "Best profit ($)": best["profit"]["profit"],
            "Best by Sharpe": label(best["sharpe"]["overrides"]) if best["sharpe"] else "",
            "Best Sharpe": tuning.sharpe(best["sharpe"]) if best["sharpe"] else None,
        })
    return pd.DataFrame(rows)


def _swept(values: list) -> str:
    steps = {round(b - a, 6) for a, b in zip(values, values[1:])}
    if len(values) > 3 and len(steps) == 1:
        return f"{values[0]:g} → {values[-1]:g}, step {steps.pop():g} ({len(values)})"
    return ", ".join(f"{v:g}" for v in values)


def axes_table(first: dict, final: dict) -> pd.DataFrame:
    best_first = tuning.bests(first)["profit"]["overrides"]
    best_final = tuning.bests(final)["profit"]["overrides"]
    return pd.DataFrame([
        {"Axis": axis["name"], "What it sets": AXIS_TEXT[axis["name"]],
         "Values swept (final job)": _swept(axis["values"]),
         "Shipped": f"{SHIPPED[axis['name']]:g}",
         "First job best": f"{best_first[axis['name']]:g}",
         "Final job best": f"{best_final[axis['name']]:g}"}
        for axis in final["spec"]["axes"]
    ])


def metrics_row(name: str, m: dict) -> dict:
    return {
        "Configuration": name, "Profit ($)": m["profit"], "Sharpe": m["sharpe"],
        "Round trips": m["round_trips"], "Win rate": m["win_rate"],
        "Days traded": m["days_traded"], "Up days": m["days_up"], "Down days": m["days_down"],
        "Best day ($)": m["best_day"], "Worst day ($)": m["worst_day"],
        "Max drawdown ($)": m["max_drawdown"],
    }


def daily_table(current: dict, counts: dict, best: dict, held: dict) -> pd.DataFrame:
    rows, run = [], 0.0
    for day in sorted(current):
        run += current[day]
        traded = day in counts or current[day] != 0
        rows.append({
            "Session": day,
            "Profit ($)": current[day] if traded else None,
            "Running total ($)": run,
            "Round trips": (counts.get(day) or {}).get("round_trips") if traded else None,
            "Won": (counts.get(day) or {}).get("wins") if traded else None,
            "Grid's best ($)": best[day] if best[day] != 0 else None,
            "Holding AAPL ($)": held[day],
        })
    return pd.DataFrame(rows)


# --- the record --------------------------------------------------------------

HOW_IT_TRADED = """\
- **Question**: at the close of every minute from 09:31 to 15:30, what will AAPL's average \
1-minute momentum be over the next 30 minutes, log(close in 30 min / close now) / 30, in units \
of its recent volatility.
- **Model**: LightGBM, Huber loss, three seeds, fitted on 2021 – 4 Sep 2026. From 21 Oct the \
amended re-run of its feature selection: 20 features — last night's option table (call and put \
walls, dealer gamma there and at the close, 1-day and 30-day implied vol, put/call volume), \
the analysts' consensus target and days since the last up- or downgrade, and the session as a \
basic-plan trader sees it (SIP to 15 minutes ago, IEX since: gap, opening range, realised \
volatility and volume against their norms, time of day). A second LightGBM pair forecast the \
next two hours' high and low, for the stop only.
- **Entry**: a market buy after the bar when the forecast is at or above the threshold, the \
`ff_entry_quantile` of |forecast| over every minute of the previous 20 sessions (0.90: its \
top 10%). After a stop, the next buy waits for the forecast to leave the buy zone first.
- **Exits**: a stop `ff_stop_k` × the forecast 2-hour drop under the fill (2.0); out \
`ff_hold_minutes` after the last buy signal (30, a fresh one restarts the clock); the flatten \
5 minutes before the close. Long only: a sell signal closes nothing \
(`ff_exit_on_sell_signal` off).
- **Size**: 95% of cash. A stop does not end the session, unlike the day-range rules'.
- **Not applied**: the negative-gamma and SPY rules every other pair has on are written for the \
day-range and GoodMoments rules; Fast&Furious never read them."""

# The notebook's own evaluation of the amended pick, quoted from
# `config.py` (FinNotebooks/Fast&Furious, experiments/selection/
# evaluate_amended.py): $10,000 a trade, 1 bp a side.
NOTEBOOK_COLUMNS = ["Window", "Trades", "Won (%)", "Net bps a trade", "Net P&L ($)",
                    "Beats placebos (%)", "Rank correlation (IC)"]
NOTEBOOK_ROWS = [
    ["Apr – Dec 2025 (where the rules were chosen)", 110, 69, 13.0, 1426, 94.5, 0.047],
    ["2026 to 4 Sep", 120, 53, 2.8, 334, 43.5, -0.002],
    ["8 Sep – 9 Oct 2026 (test month)", 14, 57, 19.5, 273, 91.5, 0.02],
]


def _escape(text: str) -> str:
    # `$…$` pairs would read as LaTeX in st.markdown and st.caption.
    return text.replace("$", "\\$")


def build(first: dict, final: dict, bases_dir: Path = tuning.TUNING_DIR / "bases",
          held: "dict | None" = None, live: "list[str] | None" = None) -> dict:
    base = final["spec"]["base"]
    current_cell = axis_overrides(base)
    days = job_days(final)
    feed = final["spec"]["datasets"][0].get("feed", "")
    cash = float(final["spec"].get("starting_cash") or 0)
    span = _span(days)

    current, current_counts = sessions_of(final, current_cell)
    bests = tuning.bests(final)
    best_profit = bests["profit"]["overrides"]
    best_sharpe = bests["sharpe"]["overrides"] if bests["sharpe"] else None
    best_daily, best_counts = sessions_of(final, best_profit)
    best_name = f"Grid's best by profit ({label(best_profit)})"
    if held is None:
        held = held_sessions(days, feed, cash, float(base.get("position_pct") or 95.0))
    if live is None:
        live = live_sessions()
    configs = [("Current configuration (0.90 / 2, the shipped rules)", current, current_counts),
               (best_name, best_daily, best_counts)]
    if best_sharpe and best_sharpe != best_profit:
        configs.append((f"Grid's best by Sharpe ({label(best_sharpe)})", *sessions_of(final, best_sharpe)))
    replayed = {}
    for key, name in COMPARE.items():
        daily, counts, when = sessions_of_base(bases_dir / f"{key}_{TICKER}.json", days, feed)
        configs.append((name, daily, counts))
        replayed[name] = when
    configs.append((HOLD_NAME, held, None))
    by_name = {name: metrics(d, c) for name, d, c in configs}
    table = pd.DataFrame([metrics_row(name, by_name[name]) for name, _, _ in configs])
    cur = by_name[configs[0][0]]
    best_m = by_name[best_name]
    hold = by_name[HOLD_NAME]
    pairs = {COMPARE[k].split(",")[0]: by_name[COMPARE[k]] for k in COMPARE}

    seen = [d for d in days if d <= SEEN_THROUGH]
    unseen = [d for d in days if d > SEEN_THROUGH]
    seen_total = sum(current[d] for d in seen)
    unseen_total = sum(current[d] for d in unseen)
    unseen_traded = [d for d in unseen if current[d] != 0]
    dd, dd_high, dd_low = largest_drawdown(current)
    win_final, total_final = profitable(final)
    win_first, total_first = profitable(first)
    first_best = tuning.bests(first)["profit"]
    first_start = tuning.summed_baseline(first)
    first_days = job_days(first)
    above = sorted((n for n, m in pairs.items() if m["profit"] > cur["profit"]),
                   key=lambda n: -pairs[n]["profit"])

    drawdown = (f", largest drawdown ${dd:,.0f} ({_day(dd_high)} to {_day(dd_low)})"
                if dd > 0 else ", no drawdown")
    won = f"{cur['win_rate']:.0f}% won" if cur["win_rate"] is not None else "none won"
    lines = [
        f"**Fast&Furious** forecast {TICKER}'s average momentum over the next 30 minutes at the "
        f"close of every minute and traded its own rules on it: buy when the forecast is in the "
        "top 10% of its recent ones, out 30 minutes after the last signal or at a stop. Added "
        f"{ADDED}, on the amended model from {AMENDED}, removed {REMOVED}; "
        + ("no saved live session ran it." if not live else
           f"the live app ran it on {len(live)} saved sessions ({', '.join(map(_day, live))})."),
        "",
        f"- **Current configuration** (quantile / stop {label(current_cell)}, the shipped rules; no "
        f"base was ever set): **{_usd(cur['profit'])} over {cur['sessions']} sessions** "
        f"({span}, ${cash:,.0f}), Sharpe {cur['sharpe']:.2f}, {cur['round_trips']} round trips, "
        f"{won}, {cur['days_traded']} sessions traded{drawdown}.",
    ]
    if seen and unseen:
        lines.append(
            f"- The rules were fixed before these sessions, but the notebook's re-run that chose "
            f"them had looked at 2026 through {_day(SEEN_THROUGH)}. On the {len(seen)} sessions "
            f"to then it made {_usd(seen_total)}; on the {len(unseen)} after ({_day(unseen[0])} – "
            f"{_day(unseen[-1])}), which nothing had seen, {_usd(unseen_total)}, trading on "
            f"{len(unseen_traded)} of them.")
    lines.append(
        f"- **The final grid** (same sessions, {total_final:,} combinations of entry quantile and "
        f"stop): {win_final:,} made money. Its best, {label(best_profit)}, made "
        f"{_usd(best_m['profit'])} (Sharpe {best_m['sharpe']:.2f}), picked on the sessions it "
        "is scored on.")
    if above:
        lines.append(
            f"- On the same sessions {len(above)} of the {len(pairs)} other {TICKER} pairs made "
            f"more ({', '.join(f'{n} {_usd(pairs[n]["profit"])}' for n in above)})"
            + (f"; {len(pairs) - len(above)} made less." if len(above) < len(pairs) else "."))
    else:
        lines.append(f"- On the same sessions it made more than every other {TICKER} pair "
                     f"({', '.join(f'{n} {_usd(m['profit'])}' for n, m in pairs.items())}).")
    sharper = [n for n, m in pairs.items() if (m["sharpe"] or 0) > (cur["sharpe"] or 0)]
    lines.append(
        f"- Its Sharpe ratio, {cur['sharpe']:.2f}, was "
        + ("higher than every other pair's." if not sharper else
           f"beaten by {len(sharper)} of them ({', '.join(f'{n} {pairs[n]["sharpe"]:.2f}' for n in sharper)})."))
    lines.append(
        f"- Holding {TICKER} through every session (95%, open to close, no fees) made "
        f"{_usd(hold['profit'])}, {'more' if hold['profit'] > cur['profit'] else 'less'} than "
        "the current configuration.")
    lines += [
        f"- **The first job** (original model and rules, {len(first_days)} sessions "
        f"{_span(first_days)}, yfinance bars, special days sat out): {win_first:,} of "
        f"{total_first:,} combinations made money; its starting configuration "
        f"{_usd(first_start['profit'])}, its best ({label(first_best['overrides'])}) "
        f"{_usd(first_best['profit'])}.",
        "",
        "The notebook's own verdict on the amended model, before any of this: it \"rescues "
        "nothing\" — its ranking edge was gone on 2026 and holding AAPL made more.",
    ]
    summary = "\n".join(lines)
    dates = {d for when in replayed.values() for d in when}
    comparisons = f"all replayed {dates.pop()}" if len(dates) == 1 else "; ".join(
        f"{name.split(',')[0]} replayed {', '.join(when) or '?'}" for name, when in replayed.items())
    caveats = "\n".join([
        f"- **Hold-out**: the current configuration was chosen by the notebook on Apr – Dec 2025, "
        f"before every session here, so its row is out of sample — but the notebook's re-run had "
        f"already seen 2026 through {_day(SEEN_THROUGH)} (shaded in the figure). The model was "
        "fitted through 4 Sep 2026. The grid's best rows are in-sample: picked on the sessions "
        "they are scored on.",
        f"- **Tape**: SimLab's `{feed}` feed (SIP minute bars once 15 minutes old, IEX for the "
        f"newest 15), the tape the live app trades on. Each week starts on ${cash:,.0f}. "
        "Earnings, CPI, jobs-report and other special days are all traded in the final job; the "
        "first job sat them out, on yfinance's bars.",
        f"- **Sessions**: {len(final['spec']['datasets'])} weekly datasets, {span}."
        + (f" {_day(_gap(days)[0])} – {_day(_gap(days)[1])} are not in them." if _gap(days) else ""),
        f"- **Fees**: the final job ran on {str(final.get('created_at', ''))[:10]}, with Alpaca's "
        "fee schedule; the first (October) ran before fees were charged.",
        f"- **Comparison rows** are the other {TICKER} pairs' base replays, kept to these "
        f"sessions ({comparisons}). They have the negative-gamma and SPY rules on; Fast&Furious "
        f"never read them. *{HOLD_NAME}*: 95% of ${cash:,.0f} from the 09:30 open to the 15:59 "
        "close of SimLab's stored bars, no fees. Rebuilding this record reads them again.",
        "- **Sharpe** is ML Lab's: mean profit a session over its standard deviation, every "
        "session counted (traded or not), × √252. Max drawdown is the largest fall of the "
        "running total from its high.",
        "- **The notebook's figures** are quoted from it, not recomputed: its simulator fills at "
        "the next bar's open and $10,000 a trade; SimLab's market orders fill after the bar.",
        "- **Nothing here can be replayed**: the model's code was removed. Files: "
        f"`data/simlab/archive/2026-12-20/tuning/{JOB_FINAL}.json` (final job), "
        f"`data/simlab/archive/2026-10-21/tuning/{JOB_FIRST}.json` (first job). The saved "
        "models stay in `Code/Models` (`fastfurious_AAPL_amended.*`).",
    ])

    frame_final = grid_frame(final)
    frame_first = grid_frame(first)
    first_best_overrides = first_best["overrides"]
    blocks = [
        text_block(_escape(HOW_IT_TRADED), "How it traded"),
        table_block(
            pd.DataFrame(NOTEBOOK_ROWS, columns=NOTEBOOK_COLUMNS),
            "The notebook's evaluation of the amended rules (quoted, not recomputed)",
            "Quantile 0.90, stop 2, long only, \\$10,000 a trade, 1 bp a side. The rank "
            "correlation is the momentum forecast's with the next half hour, over every minute. "
            "2026 and the test month had been seen before the re-run picked these rules.",
            {"Net bps a trade": "%.1f", "Net P&L ($)": _SIGNED_USD, "Beats placebos (%)": "%.1f",
             "Rank correlation (IC)": "%+.3f"},
        ),
        table_block(
            jobs_table(first, final), "Tuning jobs",
            _escape(f"Only {TICKER} was tuned: it was the only ticker the app had a bundle for. "
                    "The final job was run on the day of the removal, so the model's last "
                    "configuration has a replay on the sessions the other pairs are scored on."),
            {"Starting profit ($)": _SIGNED_USD, "Best profit ($)": _SIGNED_USD,
             "Best Sharpe": "%.2f"},
        ),
        table_block(
            axes_table(first, final), "Tuning grid",
            "Both jobs swept the same values. Held fixed: hold 30 minutes after the last signal, "
            "95% position size, flatten 5 minutes before the close; the first job closed a long "
            "on a sell signal (the original rules), the final one did not.",
        ),
        figure_block(
            grid_heatmap(frame_final, current_cell, best_profit),
            _escape(f"Final job: profit of every entry quantile × stop over {len(days)} "
                    "sessions ($ thousands)"),
            _escape(f"{len(frame_final)} combinations, the amended model on the `{feed}` tape. "
                    f"Framed solid: the current configuration ({label(current_cell)}, "
                    f"{_usd(cur['profit'])}); dotted: the best ({label(best_profit)}, "
                    f"{_usd(best_m['profit'])})."),
        ),
        figure_block(
            grid_heatmap(frame_first, first_best_overrides, None),
            _escape(f"First job: the original model, {len(first_days)} sessions "
                    f"({_span(first_days)}, $ thousands)"),
            _escape(f"Yfinance bars, special days sat out, a sell signal closing a long. Framed: "
                    f"the best ({label(first_best_overrides)}, {_usd(first_best['profit'])}). "
                    f"The original rules ({label(axis_overrides(first['spec']['base']))}) are "
                    f"off this grid; as the job's start they made {_usd(first_start['profit'])}."),
        ),
        table_block(
            table, f"Metrics ({TICKER}, {len(days)} sessions)",
            _escape("Comparison rows: the other AAPL pairs at their own current configurations, "
                    "replayed on the same sessions, and holding AAPL through each (no fills "
                    "counted)."),
            {"Profit ($)": _USD, "Sharpe": "%.2f", "Round trips": "%d", "Win rate": "%.0f%%",
             "Days traded": "%d", "Up days": "%d", "Down days": "%d", "Best day ($)": _USD,
             "Worst day ($)": _USD, "Max drawdown ($)": _USD},
        ),
        figure_block(
            daily_figure(current, best_daily, best_name, days),
            "Daily simulated profit and loss, current configuration",
            _escape(f"Final job, cell {label(current_cell)}. Dashed: the grid's best "
                    f"({label(best_profit)}), picked in-sample. Weekends are left out."),
        ),
        table_block(
            daily_table(current, current_counts, best_daily, held),
            "Every session, current configuration",
            "*None*: no trade that session. *Grid's best*: the best combination by profit, the "
            "same session. *Holding AAPL*: 95% of the cash from the open to the close.",
            {"Profit ($)": _SIGNED_USD, "Running total ($)": _SIGNED_USD, "Round trips": "%d",
             "Won": "%d", "Grid's best ($)": _SIGNED_USD, "Holding AAPL ($)": _SIGNED_USD},
        ),
        text_block(_escape(caveats), "Sources and caveats"),
    ]
    return {
        "id": ANALYSIS_ID, "name": NAME,
        "about": f"{TICKER} · {MODEL_KEY} (removed {REMOVED}) · jobs {JOB_FIRST}, {JOB_FINAL} · "
                 f"{len(days)} sessions, {span}",
        "summary": _escape(summary), "blocks": blocks,
    }


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description=NAME)
    parser.parse_args(argv)
    try:
        first, final = load_job(JOB_FIRST, FIRST_ARCHIVE), load_job(JOB_FINAL, ARCHIVE)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"the archive does not read: {exc}", file=sys.stderr)
        return 1
    wrong = checks(first, final)
    if wrong:
        print("not saved:\n  " + "\n  ".join(wrong), file=sys.stderr)
        return 1
    try:
        record = build(first, final)
    except ValueError as exc:
        print(f"not saved: {exc}", file=sys.stderr)
        return 1
    print(f"saved {save(record)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
