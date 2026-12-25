"""Custom analysis "HighLow2 + GoodMoments strategy" (2026-12-20).

The AAPL hybrid `highlow2_goodmoments` was removed from the apps on
2026-12-20, and everything ML Lab had tuned for it moved to `ARCHIVE` (see
that folder's README). This record keeps what it showed: the approach, the
two tuning jobs and their grid, the metrics of its current configuration
beside the jobs' other picks and the other AAPL pairs, and its profit session
by session.

    python -m simlab.analyses.highlow2_goodmoments

Nothing is replayed: the model's code is gone. Every number is read off the
archived jobs (each session's profit and its fill counts, as the jobs stored
them) and, for the comparison rows, off the other AAPL pairs' base replays
(`tuning/bases/`), kept to the jobs' sessions. Before saving, the builder
checks that the archived base configuration is a cell of job B, that both
jobs cover the same sessions on the same tape, that each comparison replay
covers all of them, and that its own session sums give ML Lab's totals for
the same cells. If any check fails, nothing is saved.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from agent_stonks.config import PALETTE

from ml_lab import tuning
from .. import data as sim_data
from . import figure_block, save, table_block, text_block

ANALYSIS_ID = "highlow2-goodmoments-strategy"
NAME = "HighLow2 + GoodMoments strategy"
MODEL_KEY = "highlow2_goodmoments"
TICKER = "AAPL"
ADDED, REMOVED = "2026-10-21", "2026-12-20"
ARCHIVE = sim_data.SIMLAB_DIR / "archive" / "2026-12-20"
BASE_FILE = ARCHIVE / f"apple_trader_base_{MODEL_KEY}_{TICKER}.json"
# Job A swept the grid with every rule of the time; job B swept it again with
# "no buy on a down, negative-gamma day" switched on. Job A's best became the
# pair's base configuration (2026-11-08); the rule was switched on in every
# stored base on 2026-12-07, which makes the current configuration job B's
# cell at job A's best.
JOB_A = "20261028-191824-cad830"
JOB_B = "20261106-011557-0d4814"
AXES = ("gm_enter", "buy_k", "gm_take_k", "gm_stop_k")
AXIS_TEXT = {
    "gm_enter": "Edge a buy needs",
    "buy_k": "HighLow2 buy level, × predicted range under the predicted high",
    "gm_take_k": "Take, ADR above the fill",
    "gm_stop_k": "Stop, ADR below the fill",
}
# The other AAPL pairs, each at its own base configuration.
COMPARE = {
    "goodmoments": "GoodMoments alone, its current configuration",
    "highlow2": "HighLow2 alone, its current configuration",
    "highlow_goodmoments": "HighLow + GoodMoments, its current configuration",
}
# The last session of the opening run (10 winners in its first 24 sessions);
# after it the configuration lost money net. The split the summary and the
# daily figure are told by.
TURN = "2026-10-22"
_USD = "%,.0f"
_SIGNED_USD = "%+,.0f"
# A job's totals are summed from each dataset's rounded profit, this
# builder's from each session's: they part by cents.
_PROFIT_TOLERANCE = 0.50
_SHARPE_TOLERANCE = 0.001


# --- reading the archive -----------------------------------------------------


def load_job(job_id: str, archive: Path = ARCHIVE) -> dict:
    return json.loads((archive / "tuning" / f"{job_id}.json").read_text())


def load_base(path: Path = BASE_FILE) -> dict:
    return json.loads(path.read_text())


def axis_overrides(config: dict) -> dict:
    """A configuration's place on the jobs' grid."""
    return {name: config[name] for name in AXES}


def label(overrides: dict) -> str:
    """enter / buy / take / stop, as the grid writes them."""
    return " / ".join(
        f"{overrides[name]:.2f}" if name in ("gm_enter", "buy_k") else f"{overrides[name]:g}"
        for name in AXES
    )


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
    for name, entry in record["datasets"].items():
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


# --- numbers -----------------------------------------------------------------


def metrics(daily: dict, counts: dict) -> dict:
    """Profit, ML Lab's Sharpe ratio (every session counted, traded or not),
    round trips and wins, the sessions that made or lost money, the best and
    worst session and the largest fall of the running total from its high."""
    days = sorted(daily)
    values = [daily[d] for d in days]
    run = high = drawdown = 0.0
    for value in values:
        run += value
        high = max(high, run)
        drawdown = max(drawdown, high - run)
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


def mismatches(job: dict, overrides: "dict | None", name=label) -> "list[str]":
    """Where this builder's sums of a cell differ from ML Lab's own; `name`
    writes the cell's settings."""
    daily, counts = sessions_of(job, overrides)
    mine = metrics(daily, counts)
    summed = tuning.summed_baseline(job) if overrides is None \
        else tuning.summed_cell(job, overrides)
    where = f"{job['job_id']} {'start' if overrides is None else name(overrides)}"
    out = []
    if abs(mine["profit"] - summed["profit"]) > _PROFIT_TOLERANCE:
        out.append(f"{where}: profit {mine['profit']:.2f} ≠ {summed['profit']:.2f}")
    if (mine["round_trips"], mine["wins"]) != (summed["round_trips"], summed["wins"]):
        out.append(f"{where}: round trips / wins {mine['round_trips']}/{mine['wins']} ≠ "
                   f"{summed['round_trips']}/{summed['wins']}")
    sharpe = tuning.sharpe(summed)
    if sharpe is not None and abs(mine["sharpe"] - sharpe) > _SHARPE_TOLERANCE:
        out.append(f"{where}: Sharpe {mine['sharpe']:.4f} ≠ {sharpe:.4f}")
    return out


def checks(job_a: dict, job_b: dict, base: dict) -> "list[str]":
    """Why the record would be wrong, or nothing."""
    out = []
    current = axis_overrides(base["config"])
    if base["config"].get("model_key") != MODEL_KEY or base["config"].get("ticker") != TICKER:
        out.append(f"{BASE_FILE.name} is not {MODEL_KEY} on {TICKER}")
    if not base["config"].get("no_buy_down_negative_gamma"):
        out.append("the archived base does not have the negative-gamma rule on")
    if not job_b["spec"]["base"].get("no_buy_down_negative_gamma"):
        out.append(f"job {JOB_B} was not swept with the negative-gamma rule")
    if job_days(job_a) != job_days(job_b):
        out.append("the two jobs do not cover the same sessions")
    feeds = {ds.get("feed") for job in (job_a, job_b) for ds in job["spec"]["datasets"]}
    if len(feeds) != 1:
        out.append(f"the jobs' datasets are on more than one tape: {sorted(map(str, feeds))}")
    for job in (job_a, job_b):
        if [a["name"] for a in job["spec"]["axes"]] != list(AXES):
            out.append(f"job {job['job_id']} does not sweep {AXES}")
        if any(tuning.cell_at(job, name, current) is None
               for name in tuning.dataset_names(job["spec"])):
            out.append(f"job {job['job_id']} has no cell at the base {label(current)}")
            continue
        best = (job.get("best") or {}).get("overrides")
        for overrides in (current, None) + ((best,) if best and best != current else ()):
            out += mismatches(job, overrides)
    return out


def grid_slice(job: dict, take: float, stop: float) -> pd.DataFrame:
    """Profit of every entry × buy distance at one take and stop."""
    rows = [
        {"gm_enter": c["overrides"]["gm_enter"], "buy_k": c["overrides"]["buy_k"],
         "profit": c["profit"]}
        for c in tuning.summed_cells(job)
        if tuning.is_scored(c) and c["overrides"]["gm_take_k"] == take
        and c["overrides"]["gm_stop_k"] == stop
    ]
    return pd.DataFrame(rows)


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


def grid_heatmap(frame: pd.DataFrame, best: dict) -> go.Figure:
    enters = sorted(frame.gm_enter.unique())
    buys = sorted(frame.buy_k.unique())
    at = {(r.gm_enter, r.buy_k): r.profit for r in frame.itertuples()}
    z = [[at.get((e, b)) for b in buys] for e in enters]
    text = [["" if v is None else "0.0" if abs(v) < 50 else
             f"{'+' if v >= 0 else '−'}{abs(v) / 1000:.1f}" for v in row] for row in z]
    xs, ys = [f"{b:.2f}" for b in buys], [f"{e:.2f}" for e in enters]
    fig = go.Figure(go.Heatmap(
        z=z, x=xs, y=ys, text=text, texttemplate="%{text}", colorscale="RdYlGn", zmid=0,
        showscale=False, xgap=2, ygap=2,
        hovertemplate="Entry %{y} · buy %{x}<br>%{z:$,.0f}<extra></extra>",
    ))
    i, j = enters.index(best["gm_enter"]), buys.index(best["buy_k"])
    fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                  line=dict(color=PALETTE["accent"], width=3))
    fig.update_xaxes(title="Buy distance under HighLow2's predicted high (× predicted range)",
                     type="category", showgrid=False)
    fig.update_yaxes(title="Entry edge (gm_enter)", type="category", autorange="reversed",
                     showgrid=False)
    _layout(fig, 460)
    fig.update_layout(showlegend=False)
    return fig


def daily_figure(current: dict, without_rule: dict, days: "list[str]") -> go.Figure:
    """Running totals (the current configuration and the same cell without
    the negative-gamma rule) over each session's profit."""
    run = pd.Series([current[d] for d in days], index=pd.to_datetime(days)).cumsum()
    run_off = pd.Series([without_rule[d] for d in days], index=pd.to_datetime(days)).cumsum()
    profits = [current[d] for d in days]
    fig = make_subplots(2, 1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(
        x=run_off.index, y=run_off.values, name="Same cell without the negative-gamma rule",
        line=dict(color=PALETTE["muted"], dash="dash", width=1.5),
        hovertemplate="%{x|%-d %b}<br>Without the rule %{y:$,.0f}<extra></extra>",
    ), 1, 1)
    fig.add_trace(go.Scatter(
        x=run.index, y=run.values, name="Current configuration", mode="lines+markers",
        line=dict(color=PALETTE["accent"], width=2.5), marker=dict(size=4),
        hovertemplate="%{x|%-d %b}<br>Running total %{y:$,.0f}<extra></extra>",
    ), 1, 1)
    fig.add_trace(go.Bar(
        x=pd.to_datetime(days), y=profits, name="Session profit", showlegend=False,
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
    if TURN in current:
        fig.add_annotation(x=pd.Timestamp(TURN), y=run[TURN], text=f"{_usd(run[TURN])} by {_day(TURN)}",
                           showarrow=True, arrowcolor=PALETTE["muted"], ay=-75, ax=0, row=1, col=1,
                           bgcolor=PALETTE["panel"])
    gap = _gap(days)
    if gap:
        x0 = pd.Timestamp(gap[0]) - pd.Timedelta(hours=12)
        x1 = pd.Timestamp(gap[1]) + pd.Timedelta(hours=12)
        fig.add_vrect(x0=x0, x1=x1, fillcolor=PALETTE["grid"], opacity=0.5, line_width=0,
                      row="all", col=1)
        fig.add_annotation(x=x0 + (x1 - x0) / 2, y=1, yref="y domain", yanchor="top",
                           text="not simulated", showarrow=False, row=1, col=1)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], tickformat="%-d %b")
    # Headroom over the higher line for the turn's label.
    top = max(run.max(), run_off.max(), 0.0)
    bottom = min(run.min(), run_off.min(), 0.0)
    fig.update_yaxes(title="Running total", tickformat="$,.0f", row=1, col=1,
                     range=[bottom - 0.05 * (top - bottom), top + 0.25 * (top - bottom)])
    fig.update_yaxes(title="Session", tickformat="$,.0f", row=2, col=1)
    return _layout(fig, 560)


# --- tables ------------------------------------------------------------------


def jobs_table(job_a: dict, job_b: dict) -> pd.DataFrame:
    rows = []
    for tag, job in (("A", job_a), ("B", job_b)):
        best = tuning.bests(job)
        win, total = profitable(job)
        rule = job["spec"]["base"].get("no_buy_down_negative_gamma")
        rows.append({
            "Job": f"{tag} · {job['job_id']}",
            "Created": str(job.get("created_at", ""))[:10],
            "Rules beyond the grid": "no buy on a down, negative-gamma day" if rule else "none",
            "Combinations profitable": f"{win:,} of {total:,}",
            "Best by profit (enter / buy / take / stop)": label(best["profit"]["overrides"]),
            "Best profit ($)": best["profit"]["profit"],
            "Best by Sharpe (enter / buy / take / stop)": label(best["sharpe"]["overrides"]),
            "Best Sharpe": tuning.sharpe(best["sharpe"]),
            "Profit at best Sharpe ($)": best["sharpe"]["profit"],
            "Round trips at best Sharpe": best["sharpe"]["round_trips"],
        })
    return pd.DataFrame(rows)


def _swept(values: list) -> str:
    steps = {round(b - a, 6) for a, b in zip(values, values[1:])}
    if len(values) > 3 and len(steps) == 1:
        return f"{values[0]:g} → {values[-1]:g}, step {steps.pop():g} ({len(values)})"
    return ", ".join(f"{v:g}" for v in values)


def axes_table(job_a: dict, job_b: dict) -> pd.DataFrame:
    best_a = tuning.bests(job_a)["profit"]["overrides"]
    best_b = tuning.bests(job_b)["profit"]["overrides"]
    return pd.DataFrame([
        {"Axis": axis["name"], "What it sets": AXIS_TEXT[axis["name"]],
         "Values swept": _swept(axis["values"]),
         "Job A best": f"{best_a[axis['name']]:g}", "Job B best": f"{best_b[axis['name']]:g}"}
        for axis in job_a["spec"]["axes"]
    ])


def metrics_row(name: str, m: dict) -> dict:
    return {
        "Configuration": name, "Profit ($)": m["profit"], "Sharpe": m["sharpe"],
        "Round trips": m["round_trips"], "Win rate": m["win_rate"],
        "Days traded": m["days_traded"], "Up days": m["days_up"], "Down days": m["days_down"],
        "Best day ($)": m["best_day"], "Worst day ($)": m["worst_day"],
        "Max drawdown ($)": m["max_drawdown"],
    }


def daily_table(current: dict, counts: dict, without_rule: dict) -> pd.DataFrame:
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
            "Without the rule ($)": without_rule[day] if without_rule[day] != 0 else None,
        })
    return pd.DataFrame(rows)


# --- the record --------------------------------------------------------------

HOW_IT_TRADED = """\
- **Signal**: GoodMoments' edge, made at every bar's close: its probability that a later bar \
trades 0.2 ADR above this close, less the time-and-volatility model's probability. A buy needs \
the edge at or above the entry threshold (`gm_enter`).
- **09:30–09:34**: the edge alone buys, because HighLow2's forecast is made from these five bars.
- **From 09:35**: a buy also needs the bar to close at or under HighLow2's buy level, its \
predicted session high minus `buy_k` × its predicted range. A breach of the forecast moves the \
level (Brownian rule, width kept).
- **Orders**: a market buy once the bar has closed, sized at 95% of cash.
- **Exits, all GoodMoments'**: take at +`gm_take_k` ADR and stop at −`gm_stop_k` ADR from the \
fill, 15 bars without entries after a stop, flatten 5 minutes before the close. HighLow2's own \
sell level, stop and ladder are not used.
- **No buy on a down, negative-gamma day** (price below the open and net gamma below zero), \
switched on in every stored configuration on 2026-12-07."""


def _escape(text: str) -> str:
    # `$…$` pairs would read as LaTeX in st.markdown and st.caption.
    return text.replace("$", "\\$")


def build(job_a: dict, job_b: dict, base: dict, bases_dir: Path = tuning.TUNING_DIR / "bases") -> dict:
    current_cell = axis_overrides(base["config"])
    days = job_days(job_b)
    feed = job_b["spec"]["datasets"][0].get("feed", "")
    cash = float(job_b["spec"].get("starting_cash") or 0)
    span = _span(days)

    current, current_counts = sessions_of(job_b, current_cell)
    without_rule, without_counts = sessions_of(job_a, current_cell)
    best_b = tuning.bests(job_b)["profit"]["overrides"]
    configs = [
        ("Current configuration (job A pick + negative-gamma rule)", current, current_counts),
        ("Job A pick, before the negative-gamma rule", without_rule, without_counts),
        (f"Job B best ({label(best_b)})", *sessions_of(job_b, best_b)),
        (f"Job B starting configuration ({label(axis_overrides(job_b['spec']['base']))})",
         *sessions_of(job_b, None)),
        (f"Job A starting configuration ({label(axis_overrides(job_a['spec']['base']))})",
         *sessions_of(job_a, None)),
    ]
    replayed = {}
    for key, name in COMPARE.items():
        daily, counts, when = sessions_of_base(bases_dir / f"{key}_{TICKER}.json", days, feed)
        configs.append((name, daily, counts))
        replayed[name] = when
    table = pd.DataFrame([metrics_row(name, metrics(d, c)) for name, d, c in configs])
    by_name = {name: metrics(d, c) for name, d, c in configs}
    cur = by_name[configs[0][0]]
    off = by_name[configs[1][0]]
    best_b_m = by_name[configs[2][0]]
    alone_gm, alone_hl2, kept = (by_name[n] for n in COMPARE.values())

    turn_total = sum(v for d, v in current.items() if d <= TURN)
    before = [d for d in sorted(current) if d <= TURN]
    after = [d for d in sorted(current) if d > TURN]
    after_traded = [d for d in after if current[d] != 0]
    after_losses = [d for d in after_traded if current[d] < 0]
    gamma = {d: current[d] - without_rule[d] for d in days}
    cost_day, save_day = min(gamma, key=gamma.get), max(gamma, key=gamma.get)
    dd, dd_high, dd_low = largest_drawdown(current)
    win_a, total_a = profitable(job_a)
    heat = grid_slice(job_a, current_cell["gm_take_k"], current_cell["gm_stop_k"])
    all_up = [b for b, g in heat.groupby("buy_k") if (g.profit > 0).all()]
    deepest = max(a["values"] for a in job_a["spec"]["axes"] if a["name"] == "buy_k")[-1]

    drawdown = (f", largest drawdown ${dd:,.0f} ({_day(dd_high)} to {_day(dd_low)})"
                if dd > 0 else ", no drawdown")
    lines = [
        f"**HighLow2 + GoodMoments** was an {TICKER}-only hybrid (added {ADDED}, removed "
        f"{REMOVED}) that traded GoodMoments' signal with HighLow2's day-range forecast as a "
        "second vote, and exited on GoodMoments' take and stop.",
        "",
        f"- **Current configuration** (enter / buy / take / stop {label(current_cell)}, with no "
        f"buy on a down, negative-gamma day): **{_usd(cur['profit'])} over {cur['sessions']} "
        f"sessions** ({span}, ${cash:,.0f}), Sharpe {cur['sharpe']:.2f}, "
        f"{cur['round_trips']} round trips, {cur['win_rate'] or 0:.0f}% won{drawdown}.",
    ]
    if before and after:
        late = cur["profit"] - turn_total
        lines.append(
            f"- By {_day(TURN)} it had made {_usd(turn_total)} in {len(before)} sessions; from "
            f"{_day(after[0])} to {_day(after[-1])} it {'lost' if late < 0 else 'made'} "
            f"${abs(late):,.0f} net, {len(after_losses)} of its {len(after_traded)} traded "
            "sessions losses.")
    rule = cur["profit"] - off["profit"]
    swings = []
    if gamma[cost_day] < 0:
        swings.append(f"${-gamma[cost_day]:,.0f} lost on {_day(cost_day)}")
    if gamma[save_day] > 0:
        swings.append(f"${gamma[save_day]:,.0f} saved on {_day(save_day)}")
    lines.append(
        f"- The negative-gamma rule {'cost' if rule < 0 else 'added'} ${abs(rule):,.0f} against "
        f"the same settings without it ({_usd(off['profit'])}, job A's best)."
        + (f" Its largest swings: {', '.join(swings)}." if swings else "")
        + f" Job B's own best ({label(best_b)}) made {_usd(best_b_m['profit'])}, Sharpe "
        f"{best_b_m['sharpe']:.2f}.")
    halves = max(alone_gm["profit"], alone_hl2["profit"])
    lines += [
        f"- On the same sessions it made {'more' if cur['profit'] > halves else 'less'} than "
        f"{'either half' if cur['profit'] > halves else 'the better half'} alone (GoodMoments "
        f"{_usd(alone_gm['profit'])}, HighLow2 {_usd(alone_hl2['profit'])}). HighLow + "
        f"GoodMoments, the hybrid kept, made {_usd(kept['profit'])} at a Sharpe of "
        f"{kept['sharpe']:.2f}.",
        f"- Job A: {win_a:,} of its {total_a:,} combinations made money. At the best's take and "
        "stop, every entry threshold made money with the buy distance at "
        f"{', '.join(f'{b:.2f}' for b in all_up) or 'none'}. The grid stopped at "
        f"{deepest:.2f}, so deeper buy levels were never tried.",
        "",
        "Every figure is an in-sample SimLab replay: each configuration was picked on the "
        "sessions it is scored on.",
    ]
    summary = "\n".join(lines)
    dates = {d for when in replayed.values() for d in when}
    comparisons = f"all replayed {dates.pop()}" if len(dates) == 1 else "; ".join(
        f"{name.split(',')[0]} replayed {', '.join(when) or '?'}" for name, when in replayed.items())
    scored = sorted({str(job.get('finished_at', ''))[:10] for job in (job_a, job_b)})
    caveats = "\n".join([
        f"- **No hold-out**: each configuration was picked on the same {len(days)} sessions it "
        "is scored on. GoodMoments' AAPL model was fitted through 2026-10-16, so the sessions "
        "before that are in-sample for its forecasts too.",
        f"- **Tape**: SimLab's `{feed}` feed (SIP minute bars once 15 minutes old, IEX for the "
        f"newest 15), the tape the live app traded on. Each week starts on ${cash:,.0f}. "
        "Earnings, CPI, jobs-report and other special days are all traded.",
        f"- **Sessions**: {len(job_b['spec']['datasets'])} weekly datasets, {span}."
        + (f" {_day(_gap(days)[0])} – {_day(_gap(days)[1])} are not in them." if _gap(days) else ""),
        f"- **Fees**: both jobs were last scored on {' and '.join(scored)}, with Alpaca's fee "
        "schedule (charged since 2026-12-01).",
        f"- **Comparison rows** are the other {TICKER} pairs' base replays, kept to these "
        f"sessions ({comparisons}). Rebuilding this record reads them again.",
        "- **Sharpe** is ML Lab's: mean profit a session over its standard deviation, every "
        "session counted (traded or not), × √252. Max drawdown is the largest fall of the "
        "running total from its high.",
        "- **Nothing here can be replayed**: the model's code was removed. Files: "
        f"`data/simlab/archive/2026-12-20/tuning/{JOB_A}.json` (job A), "
        f"`…/{JOB_B}.json` (job B), `…/{BASE_FILE.name}` (the stored base, set "
        f"{str(base.get('set_at', ''))[:10]}).",
    ])

    best_a = tuning.bests(job_a)["profit"]["overrides"]
    blocks = [
        text_block(_escape(HOW_IT_TRADED), "How it traded"),
        table_block(
            jobs_table(job_a, job_b), "Tuning jobs",
            _escape(f"Only {TICKER} was tuned: the hybrid existed only where both GoodMoments "
                    f"and HighLow2 were fitted. Both jobs swept the same grid over the same "
                    f"{len(days)} sessions; job A's best became the pair's base configuration "
                    f"on {str(base.get('set_at', ''))[:10]}."),
            {"Best profit ($)": _USD,
             "Best Sharpe": "%.2f", "Profit at best Sharpe ($)": _USD,
             "Round trips at best Sharpe": "%d"},
        ),
        table_block(
            axes_table(job_a, job_b), "Tuning grid",
            "Held fixed in both jobs: 95% position size, Brownian breach rule with the width "
            "kept, no days off, no circuit breaker.",
        ),
        figure_block(
            grid_heatmap(heat, best_a),
            _escape(f"Job A: profit of every entry × buy distance at take "
                    f"{current_cell['gm_take_k']:g} / stop {current_cell['gm_stop_k']:g} "
                    "($ thousands)"),
            _escape(f"{len(heat)} of the job's {total_a:,} combinations. Framed: the best "
                    f"({label(best_a)}, {_usd(tuning.bests(job_a)['profit']['profit'])}), later "
                    "the pair's current configuration with the negative-gamma rule added."),
        ),
        table_block(
            table, f"Metrics ({TICKER}, {len(days)} sessions)",
            "Comparison rows: the other AAPL pairs at their own current configurations, "
            "replayed on the same sessions.",
            {"Profit ($)": _USD, "Sharpe": "%.2f", "Round trips": "%d", "Win rate": "%.0f%%",
             "Days traded": "%d", "Up days": "%d", "Down days": "%d", "Best day ($)": _USD,
             "Worst day ($)": _USD, "Max drawdown ($)": _USD},
        ),
        figure_block(
            daily_figure(current, without_rule, days),
            "Daily simulated profit and loss, current configuration",
            _escape(f"Job B, cell {label(current_cell)}. Dashed: job A's same cell, without "
                    "the negative-gamma rule. Weekends are left out."),
        ),
        table_block(
            daily_table(current, current_counts, without_rule),
            "Every session, current configuration",
            "*None*: no trade that session. *Without the rule*: the same cell in job A.",
            {"Profit ($)": _SIGNED_USD, "Running total ($)": _SIGNED_USD, "Round trips": "%d",
             "Won": "%d", "Without the rule ($)": _SIGNED_USD},
        ),
        text_block(_escape(caveats), "Sources and caveats"),
    ]
    return {
        "id": ANALYSIS_ID, "name": NAME,
        "about": f"{TICKER} · {MODEL_KEY} (removed {REMOVED}) · jobs {JOB_A}, {JOB_B} · "
                 f"{len(days)} sessions, {span}",
        "summary": _escape(summary), "blocks": blocks,
    }


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description=NAME)
    parser.parse_args(argv)
    try:
        job_a, job_b, base = load_job(JOB_A), load_job(JOB_B), load_base()
    except (OSError, json.JSONDecodeError) as exc:
        print(f"the archive does not read: {exc}", file=sys.stderr)
        return 1
    wrong = checks(job_a, job_b, base)
    if wrong:
        print("not saved:\n  " + "\n  ".join(wrong), file=sys.stderr)
        return 1
    try:
        record = build(job_a, job_b, base)
    except ValueError as exc:
        print(f"not saved: {exc}", file=sys.stderr)
        return 1
    print(f"saved {save(record)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
