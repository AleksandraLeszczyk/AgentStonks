"""Custom analyses "HighLow + GoodMoments on AMD" and "… on MU" (2026-12-25).

The hybrid `highlow_goodmoments` was removed from AMD and MU on 2026-12-25; it
still runs on AAPL and NVDA. These two records keep what it showed on them: how
it traded, the tuning jobs and their grids, what HighLow's vote changed, its
current configuration beside the instrument's other models, and every session
it traded.

    python -m simlab.analyses.highlow_goodmoments            # both
    python -m simlab.analyses.highlow_goodmoments --ticker AMD

Built on the day of the removal, while the pairs could still be replayed: the
grids and the current configurations are read off the stored tuning jobs and
base replays, the other models' numbers are the ones ML Lab's Insights shows,
and each configuration is replayed once more without HighLow's vote (the same
settings on GoodMoments alone). Before saving, the builder replays the hybrid's
own current and starting configurations too and checks that they make the stored
trades, session by session (profits to within `FEE_DRIFT` a round trip), checks
its session sums against ML Lab's totals, and checks that every model compared
covers the same sessions. If any check fails, nothing is saved.

The jobs, base configurations and base replays it reads were deleted once the
records were saved, so it cannot run again: it stays as the account of how each
number was made. The records themselves are complete without it.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from agent_stonks import apple_models, base_configs
from agent_stonks.config import PALETTE
from agent_stonks.market_hours import MARKET_TZ

from ml_lab import base_replays, ml_summary, tuning
from . import figure_block, inputs_dir, save, table_block, text_block
# The AAPL hybrid's report reads the same grid (enter / buy / take / stop) off
# the same kind of job, so its arithmetic and its house style are used as is.
from .highlow2_goodmoments import (
    AXES, _day, _escape, _gap, _layout, _span, _swept, axis_overrides, grid_heatmap, grid_slice,
    job_days, label, metrics, mismatches, profitable, sessions_of,
)

MODEL_KEY = "highlow_goodmoments"
ADDED, REMOVED = "2026-11-05", "2026-12-25"
# GoodMoments' AMD and MU models were both fitted on 2024-03-01 – 2026-10-16
# (`fit_window` in their packs): sessions to this day are in-sample for it.
MODEL_SEEN = "2026-10-16"
STARTING_CASH = 100_000.0
# The jobs' cells were scored on slightly dearer fees than a replay is charged
# now: the same fills part by $0.2 – $0.7 a round trip.
FEE_DRIFT = 1.0
# Alpaca's minute is shared with the live app (`base_replays.WORKERS`).
WORKERS = 2
AXIS_TEXT = {
    "gm_enter": "Edge a buy needs",
    "buy_k": "HighLow buy level, × predicted range under the predicted high",
    "gm_take_k": "Take, ADR above the fill",
    "gm_stop_k": "Stop, ADR below the fill",
}
_USD = "%,.0f"
_SIGNED_USD = "%+,.0f"


@dataclass(frozen=True)
class Pair:
    ticker: str
    # (tag, job id, what sets the job apart), the current configuration's first.
    jobs: "tuple[tuple[str, str, str], ...]"
    # What the jobs held fixed beyond the grid.
    fixed: str
    # What the current configuration adds to its job's rules.
    added: str = ""

    @property
    def analysis_id(self) -> str:
        return f"highlow-goodmoments-{self.ticker.lower()}"

    @property
    def name(self) -> str:
        return f"HighLow + GoodMoments on {self.ticker}"


PAIRS = {
    "AMD": Pair(
        "AMD", (("A", "20261106-171948-433c44", "Brownian breach rule"),),
        "the circuit breaker (+0.1 on the entry per stop), no sale on a fading edge",
    ),
    "MU": Pair(
        "MU", (("A", "20261106-131746-90280f", "conditional breach rule"),
               ("B", "20261108-055542-553365", "Brownian breach rule")),
        "the circuit breaker (+0.05 on the entry per stop), a sale once the edge falls under "
        "−0.02",
        added="CPI and jobs-report days sat out",
    ),
}


# --- replays -----------------------------------------------------------------


def _evaluate(task: tuple) -> dict:
    dataset, config = task
    return tuning.evaluate(dataset, config, {}, STARTING_CASH)


def replayed(analysis_id: str, asked: "dict[str, tuple[dict, list[dict]]]",
             evaluate=_evaluate, workers: int = WORKERS) -> "dict[str, list[dict]]":
    """{name: its cell on each dataset} of every (configuration, datasets)
    asked for, all on one pool. Cached under `inputs_dir`, so a record can be
    rebuilt without replaying."""
    path = inputs_dir(analysis_id) / "replays.json"
    cells = json.loads(path.read_text()) if path.exists() else {}

    def key(config: dict, dataset: dict) -> str:
        return f"{base_configs.digest(config)} {dataset['name']} {dataset['days'][-1]}"

    tasks = {key(config, d): ({k: d[k] for k in ("name", "days", "feed")}, config)
             for config, datasets in asked.values() for d in datasets}
    todo = {k: t for k, t in tasks.items() if k not in cells}
    if todo:
        print(f"{analysis_id}: replaying {len(todo)} weeks on {workers} workers", flush=True)
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            cells.update(zip(todo, pool.map(evaluate, todo.values())))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cells))
    out = {}
    for name, (config, datasets) in asked.items():
        out[name] = [cells[key(config, d)] for d in datasets]
        for dataset, cell in zip(datasets, out[name]):
            if not tuning.is_scored(cell):
                raise ValueError(f"{dataset['name']} did not replay: "
                                 f"{cell.get('invalid') or cell.get('error')}")
    return out


def replays(analysis_id: str, asked: "dict[str, tuple[dict, list[dict]]]",
            evaluate=_evaluate, workers: int = WORKERS) -> dict:
    """`replayed`, each as (daily, counts, sessions with no forecast)."""
    out = {}
    for name, cells in replayed(analysis_id, asked, evaluate, workers).items():
        daily, counts, unforecast = {}, {}, []
        for cell in cells:
            daily.update({d: float(p) for d, p in cell["daily"].items()})
            counts.update(cell["day_counts"])
            unforecast += cell["no_forecast_days"]
        out[name] = (daily, counts, sorted(unforecast))
    return out


def without_vote(config: dict) -> dict:
    """The same settings with no second vote: GoodMoments alone."""
    return {**config, "model_key": apple_models.GOODMOMENTS_KEY}


# --- the instrument's models, as Insights reads them -------------------------


def counts_of(config, jobs: "list[dict]") -> dict:
    """Fill counts by session of every replay of `config`, laid over each other
    in the order `ml_summary` lays their profits: older jobs first, the base's
    own replays last."""
    cells = [cell for job in sorted(jobs, key=lambda j: str(j.get("created_at") or ""))
             for cell, _ in ml_summary.base_matches(job, config)]
    cells += [d["cell"] for d in base_replays.datasets(config)]
    out: dict = {}
    for cell in cells:
        for day in cell["daily"]:
            out[day] = (cell.get("day_counts") or {}).get(day) or {}
    return out


@dataclass
class Current:
    """One model's current configuration on the instrument, by its own rule: a
    session it sits out made nothing (`BaseSeries.profit`)."""

    key: str
    config: object
    set_on: str
    daily: dict
    counts: dict
    # Sessions its days-off rule left out though the replay traded them.
    left_out: "set[str]"
    no_forecast: "list[str]"


def current_configurations(ticker: str) -> "dict[str, Current]":
    """Every model with a current configuration on `ticker`."""
    jobs = [j for j in tuning.list_jobs()
            if not tuning.is_derived(j)
            and str(j["spec"]["base"].get("ticker") or "").upper() == ticker]
    bases = {k: v for k, v in ml_summary.stored_bases().items() if k[1] == ticker}
    out = {}
    for series in ml_summary.base_series(jobs, bases):
        if series.source != ml_summary.FROM_BASE:
            continue
        config, _ = bases[(series.model_key, ticker)]
        own = [j for j in jobs if j["spec"]["base"].get("model_key") == series.model_key]
        counts = counts_of(config, own)
        out[series.model_key] = Current(
            series.model_key, config, picked_on(series.base_set_at),
            {d: series.profit(d) for d in sorted(series.daily)},
            {d: c for d, c in counts.items() if d not in series.left_out},
            set(series.left_out), sorted(series.no_forecast),
        )
    return out


def picked_on(set_at: str) -> str:
    """The ET date a configuration was stored on."""
    return datetime.fromisoformat(set_at).astimezone(MARKET_TZ).date().isoformat()


# --- numbers -----------------------------------------------------------------


def total(daily: dict, after: str = "", through: str = "9999") -> float:
    return sum(p for d, p in daily.items() if after < d <= through)


def _usd(value: float) -> str:
    sign = "" if abs(value) < 0.5 else "+" if value > 0 else "−"
    return f"{sign}${abs(value):,.0f}"


def swept(values: list) -> str:
    """The values an axis swept, each evenly spaced stretch by its ends: MU's
    entry thresholds are two ranges with 0.13 between them."""
    step = min(round(b - a, 6) for a, b in zip(values, values[1:]))
    runs = [[values[0]]]
    for before, value in zip(values, values[1:]):
        if round(value - before, 6) == step:
            runs[-1].append(value)
        else:
            runs.append([value])
    return "; ".join(map(_swept, runs))


def grid_frame(job: dict, picked: str) -> pd.DataFrame:
    """Every combination of a job's grid with its profit on the sessions to
    the pick, on those after it, and its round trips."""
    rows: "dict[str, dict]" = {}
    for name in tuning.dataset_names(job["spec"]):
        for cell in job["cells"][name]:
            if not tuning.is_scored(cell):
                continue
            key = tuning.overrides_key(cell["overrides"])
            row = rows.setdefault(key, {**cell["overrides"], "before": 0.0, "after": 0.0,
                                        "trips": 0})
            row["before"] += total(cell["daily"], through=picked)
            row["after"] += total(cell["daily"], after=picked)
            row["trips"] += sum(c.get("round_trips") or 0 for c in cell["day_counts"].values())
    return pd.DataFrame(rows.values())


def parted(mine: tuple, stored: tuple) -> "list[str]":
    """The sessions two replays of one configuration traded differently on:
    other fills, or profits further apart than fees explain."""
    def trips(replayed, day):
        c = replayed[1].get(day) or {}
        return c.get("buys") or 0, c.get("round_trips") or 0, c.get("wins") or 0

    return sorted(
        d for d in set(mine[0]) | set(stored[0])
        if trips(mine, d) != trips(stored, d)
        or abs(mine[0].get(d, 0.0) - stored[0].get(d, 0.0))
        > max(0.01, FEE_DRIFT * trips(mine, d)[1])
    )


# --- figures -----------------------------------------------------------------


def threshold_figure(frame: pd.DataFrame, current: float, picked: str, after_n: int,
                     axis: str = "gm_enter", what: str = "Entry edge (gm_enter)",
                     name: str = "Entry") -> go.Figure:
    """The median combination's profit at each value of one axis (the entry
    threshold's), on the sessions the configuration was picked on and on the
    ones since."""
    by = frame.groupby(axis)[["before", "after"]].median()
    xs = [f"{e:.2f}" for e in by.index]
    fig = go.Figure()
    for column, part, colour in (
        ("before", f"To the pick on {_day(picked)}", PALETTE["accent"]),
        ("after", f"The {after_n} sessions since", PALETTE["orange"]),
    ):
        fig.add_trace(go.Bar(
            x=xs, y=by[column], name=part, marker_color=colour,
            hovertemplate=name + " %{x}<br>%{y:$,.0f}<extra>" + part + "</extra>",
        ))
    # By position: plotly reads "0.09" on a category axis as the number, not the label.
    fig.add_annotation(x=xs.index(f"{current:.2f}"), y=1, yref="paper", yanchor="top",
                       text="current", showarrow=False, bgcolor=PALETTE["panel"])
    fig.update_xaxes(title=what, type="category", showgrid=False)
    fig.update_yaxes(title="Median profit", tickformat="$,.0f")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    _layout(fig, 380)
    fig.update_layout(legend=dict(orientation="h", y=1.02, yanchor="bottom"))
    return fig


def running_figure(lines: "list[tuple[str, dict]]", days: "list[str]", picked: str) -> go.Figure:
    """Running totals, the hybrid's current configuration first and solid,
    over its profit session by session."""
    styles = [dict(color=PALETTE["accent"], width=2.5),
              dict(color=PALETTE["orange"], width=2, dash="dash"),
              dict(color=PALETTE["muted"], width=2, dash="dot")]
    fig = make_subplots(2, 1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.06)
    for (name, daily), style in zip(lines, styles):
        run = pd.Series([daily.get(d) for d in days if d in daily],
                        index=pd.to_datetime([d for d in days if d in daily])).cumsum()
        fig.add_trace(go.Scatter(
            x=run.index, y=run.values, name=name, line={**style, "shape": "hv"},
            hovertemplate="%{x|%-d %b}<br>%{y:$,.0f}<extra>" + name + "</extra>",
        ), 1, 1)
    profits = [lines[0][1][d] for d in days]
    fig.add_trace(go.Bar(
        x=pd.to_datetime(days), y=profits, showlegend=False,
        marker_color=[PALETTE["up"] if v > 0 else PALETTE["down"] for v in profits],
        hovertemplate="%{x|%-d %b}<br>%{y:$,.0f}<extra>Current configuration</extra>",
    ), 2, 1)
    fig.add_vline(x=pd.Timestamp(picked), line=dict(color=PALETTE["muted"], width=1, dash="dash"))
    fig.add_annotation(x=pd.Timestamp(picked), y=1, yref="y domain", yanchor="top", xanchor="left",
                       xshift=6, text=f"picked {_day(picked)}", showarrow=False, row=1, col=1,
                       bgcolor=PALETTE["panel"])
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], tickformat="%-d %b")
    # Headroom over the highest line for the pick's label.
    totals = [v for t in fig.data if t.yaxis == "y" for v in t.y]
    low, high = min(0.0, *totals), max(0.0, *totals)
    fig.update_yaxes(title="Running total", tickformat="$,.0f", row=1, col=1,
                     range=[low - 0.05 * (high - low), high + 0.2 * (high - low)])
    fig.update_yaxes(title="Session", tickformat="$,.0f", row=2, col=1)
    _layout(fig, 520)
    fig.update_layout(legend=dict(orientation="h", y=1.02, yanchor="bottom"))
    return fig


# --- tables ------------------------------------------------------------------


def jobs_table(pair: Pair, jobs: "list[dict]") -> pd.DataFrame:
    rows = []
    for (tag, job_id, rule), job in zip(pair.jobs, jobs):
        best = tuning.bests(job)
        start = tuning.summed_baseline(job)
        win, count = profitable(job)
        rows.append({
            "Job": f"{tag} · {job_id}", "Created": str(job.get("created_at", ""))[:10],
            "Rule": rule, "Sessions": len(job_days(job)),
            "Combinations profitable": f"{win:,} of {count:,}",
            "Starting configuration ($)": start["profit"],
            "Best by profit": label(best["profit"]["overrides"]),
            "Best profit ($)": best["profit"]["profit"],
            "Best by Sharpe": label(best["sharpe"]["overrides"]),
            "Best Sharpe": tuning.sharpe(best["sharpe"]),
        })
    return pd.DataFrame(rows)


def axes_table(pair: Pair, jobs: "list[dict]", current: dict) -> pd.DataFrame:
    rows = []
    for name in AXES:
        row = {"Axis": name, "What it sets": AXIS_TEXT[name]}
        for (tag, _, _), job in zip(pair.jobs, jobs):
            values = next(a["values"] for a in job["spec"]["axes"] if a["name"] == name)
            row[f"Job {tag} swept"] = swept(values)
        row["Current configuration"] = f"{current[name]:g}"
        rows.append(row)
    return pd.DataFrame(rows)


def vote_table(rows: "list[tuple[str, dict, dict, dict, dict]]") -> pd.DataFrame:
    out = []
    for name, voted, voted_counts, alone, alone_counts in rows:
        a, b = metrics(voted, voted_counts), metrics(alone, alone_counts)
        out.append({
            "Configuration": name, "Sessions": a["sessions"],
            "With the vote ($)": a["profit"], "Round trips": a["round_trips"],
            "Without it ($)": b["profit"], "Round trips without": b["round_trips"],
            "The vote's effect ($)": a["profit"] - b["profit"],
        })
    return pd.DataFrame(out)


def models_table(current: "dict[str, Current]", picked: str, first: str = MODEL_KEY) -> pd.DataFrame:
    order = [first, *sorted((k for k in current if k != first),
                                key=lambda k: -total(current[k].daily))]
    rows = []
    for key in order:
        c = current[key]
        m = metrics(c.daily, c.counts)
        rows.append({
            "Model": apple_models.get(key).label.replace(" model", ""), "Set on": c.set_on,
            "Profit ($)": m["profit"], f"Since {_day(picked)} ($)": total(c.daily, after=picked),
            "Sharpe": m["sharpe"], "Round trips": m["round_trips"], "Win rate": m["win_rate"],
            "Days traded": sum(1 for d in c.daily if (c.counts.get(d) or {}).get("buys")),
            "Worst day ($)": m["worst_day"], "Max drawdown ($)": m["max_drawdown"],
        })
    return pd.DataFrame(rows)


def sessions_table(current: Current, alone: dict, alone_counts: dict,
                   no_rule: dict, no_rule_counts: dict) -> pd.DataFrame:
    """Every session the current configuration traded, or would have without
    HighLow's vote or the negative-gamma rule."""
    def traded(counts, day):
        return bool((counts.get(day) or {}).get("buys"))

    days = [d for d in sorted(current.daily)
            if traded(current.counts, d) or traded(alone_counts, d) or traded(no_rule_counts, d)]
    return pd.DataFrame([{
        "Session": d,
        "Profit ($)": current.daily[d] if traded(current.counts, d) else None,
        "Round trips": (current.counts.get(d) or {}).get("round_trips") or None,
        "Won": current.counts[d].get("wins") if traded(current.counts, d) else None,
        "Without the vote ($)": alone[d] if traded(alone_counts, d) else None,
        "Without the negative-gamma rule ($)": no_rule[d] if traded(no_rule_counts, d) else None,
    } for d in days])


# --- the record --------------------------------------------------------------


def how_it_traded(pair: Pair, current: dict) -> str:
    return f"""\
- **Signal**: GoodMoments' edge, made at every bar's close: its probability that a later bar \
trades 0.2 ADR above this close, less the time-and-volatility model's probability. A buy needs \
the edge at or above the entry threshold (`gm_enter`).
- **09:30–09:34**: the edge alone buys, because HighLow's forecast is made from these five bars.
- **From 09:35**: a buy also needs the bar to close at or under HighLow's buy level, its \
predicted session high minus `buy_k` × its predicted range. A breach of the forecast moves the \
level ({current['breach_update']} rule, width kept).
- **Orders**: a market buy once the bar has closed, sized at {current['position_pct']:g}% of cash.
- **Exits, all GoodMoments'**: take at +`gm_take_k` ADR and stop at −`gm_stop_k` ADR from the \
fill, 15 bars without entries after a stop, flatten {current['flatten_before_close_min']} minutes \
before the close. HighLow's own sell level, stop and ladder are not used.
- **Held fixed on {pair.ticker}**: {pair.fixed}{"; " + pair.added if pair.added else ""}.
- **No buy on a down, negative-gamma day** (price below the open and net gamma below zero), \
switched on in every stored configuration on 2026-12-07. The tuning \
{"job was" if len(pair.jobs) == 1 else "jobs were"} set up without it."""


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%"


@dataclass
class Findings:
    """Everything the record says, computed and checked."""

    pair: Pair
    jobs: "list[dict]"
    entry: dict
    models: "dict[str, Current]"
    # (name, with the vote's daily and counts, without it's)
    votes: "list[tuple[str, dict, dict, dict, dict]]"
    no_rule: "tuple[dict, dict]"

    @property
    def current(self) -> Current:
        return self.models[MODEL_KEY]


def gather(pair: Pair) -> Findings:
    """Read, replay and check everything one record needs."""
    jobs = [tuning.get_job(job_id) for _, job_id, _ in pair.jobs]
    entry = base_configs.entry(MODEL_KEY, pair.ticker)
    if None in jobs or entry is None:
        raise ValueError(f"{pair.ticker}'s jobs or its current configuration are not in the store")
    job, spec = jobs[0], jobs[0]["spec"]
    models = current_configurations(pair.ticker)
    current = models[MODEL_KEY]
    cell = axis_overrides(entry["config"])
    days = sorted(current.daily)

    wrong = []
    for j in jobs:
        best = tuning.bests(j)
        if tuning.missing_replays(j) or [a["name"] for a in j["spec"]["axes"]] != list(AXES):
            wrong.append(f"job {j['job_id']} is not a whole {AXES} grid")
        for overrides in (None, best["profit"]["overrides"], best["sharpe"]["overrides"]):
            wrong += mismatches(j, overrides)
    wrong += mismatches(job, cell)
    if spec["base"].get("no_buy_down_negative_gamma") \
            or not entry["config"]["no_buy_down_negative_gamma"]:
        wrong.append("the negative-gamma rule is not what sets the current configuration "
                     "apart from its cell")
    short = sorted(k for k, v in models.items() if sorted(v.daily) != days)
    if short:
        wrong.append(f"{short} do not cover the hybrid's sessions")

    # The stored replays trade the special days the configuration sits out
    # (`base_replays`), so the ones made here do too, and both are read flat there.
    weeks = base_replays.datasets(current.config)
    whole = json.loads(json.dumps(asdict(replace(current.config, skip_events=()))))
    kept = ({d: p for w in weeks for d, p in w["cell"]["daily"].items()},
            {d: c for w in weeks for d, c in w["cell"]["day_counts"].items()})
    # One row a configuration, named after everything it was: MU's grid starts
    # on its own best.
    rows: "dict[str, tuple[list[str], dict | None]]" = {}
    start = label(axis_overrides(spec["base"]))
    rows[start] = (["starting configuration"], None)
    for by in ("profit", "sharpe"):
        o = tuning.bests(job)[by]["overrides"]
        rows.setdefault(label(o), ([], o))[0].append(f"best by {by.replace('sharpe', 'Sharpe')}")
    asked = {"current": (whole, weeks), "current alone": (without_vote(whole), weeks),
             "start": (spec["base"], spec["datasets"])}
    asked.update({text: (without_vote({**spec["base"], **(o or {})}), spec["datasets"])
                  for text, (_, o) in rows.items()})
    made = replays(pair.analysis_id, asked)
    for name, stored in (("current", kept), ("start", sessions_of(job, None))):
        if parted(made[name], stored):
            wrong.append(f"the {name} configuration replays differently on "
                         f"{parted(made[name], stored)}")
    if made["current alone"][2] != current.no_forecast:
        wrong.append(f"without the vote, no forecast on {made['current alone'][2]}")
    if wrong:
        raise ValueError("; ".join(wrong))

    alone, alone_counts, _ = made["current alone"]
    votes = [(f"Current configuration ({label(cell)})", current.daily, current.counts,
              {d: 0.0 if d in current.left_out else p for d, p in alone.items()},
              {d: c for d, c in alone_counts.items() if d not in current.left_out})]
    for text, (names, o) in rows.items():
        votes.append((f"Job A's {' and '.join(names)} ({text})", *sessions_of(job, o),
                      *made[text][:2]))
    return Findings(pair, jobs, entry, models, votes, sessions_of(job, cell))


def summary_lines(f: Findings) -> "list[str]":
    ticker, current, job = f.pair.ticker, f.current, f.jobs[0]
    cell, picked = axis_overrides(f.entry["config"]), current.set_on
    days = sorted(current.daily)
    since = [d for d in days if d > picked]
    unseen = [d for d in days if d > MODEL_SEEN]
    traded = [d for d in days if (current.counts.get(d) or {}).get("buys")]
    m = metrics(current.daily, current.counts)
    since_trips = sum((current.counts.get(d) or {}).get("round_trips") or 0 for d in since)
    effect = [total(v[1]) - total(v[3]) for v in f.votes]
    frame = grid_frame(job, picked)
    after_n = sum(1 for d in job_days(job) if d > picked)
    win, count = profitable(job)
    after_win = int((frame.after > 0).sum())
    by = frame.groupby("gm_enter")[["before", "after"]].median()
    low, here = by.index[0], cell["gm_enter"]
    shared = set(job_days(job))
    rule = sum(p for d, p in current.daily.items() if d in shared) - total(f.no_rule[0])
    rest = sorted(((apple_models.get(k).label.replace(" model", ""), total(c.daily))
                   for k, c in f.models.items() if k != MODEL_KEY), key=lambda r: -r[1])
    ahead = [r for r in rest if r[1] > m["profit"]]

    lines = [
        f"**HighLow + GoodMoments** traded GoodMoments' signal on {ticker} with HighLow's "
        f"day-range forecast as a second vote on every buy after 9:35. Added {ADDED}, removed from "
        f"{ticker} on {REMOVED}. It was only ever simulated: no saved live session ran it.",
        "",
        f"- **Current configuration** (enter / buy / take / stop {label(cell)}, picked "
        f"{_day(picked)}): **{_usd(m['profit'])} over {m['sessions']} sessions** ({_span(days)}, "
        f"${STARTING_CASH:,.0f}), from {_count(m['round_trips'], 'round trip')} "
        f"({m['wins']} won) on {_count(len(traded), 'session')}.",
        "- **Since it was picked** it "
        + (f"made {_usd(total(current.daily, after=picked))} from "
           f"{_count(since_trips, 'round trip')}" if since_trips else "has not traded once")
        + f" in {len(since)} sessions. Its last trade was on {_day(traded[-1])}.",
        f"- **On sessions its signal had not seen**: GoodMoments was fitted on sessions through "
        f"{_day(MODEL_SEEN)}. On the {len(unseen)} after that the configuration made "
        f"{_usd(total(current.daily, after=MODEL_SEEN))}; on the {len(days) - len(unseen)} "
        f"before, {_usd(total(current.daily, through=MODEL_SEEN))}.",
        f"- **HighLow's vote** {'added' if effect[0] >= 0 else 'cost'} ${abs(effect[0]):,.0f} at "
        "the current configuration, which was picked with the vote on. At the starting settings, "
        f"taken from the two models' own configurations, it "
        f"{'added' if effect[1] >= 0 else 'cost'} ${abs(effect[1]):,.0f}.",
        f"- **The grid**: {win:,} of job A's {count:,} combinations ({_pct(win, count)}) made "
        f"money over its {len(shared)} sessions. On the {after_n} of them after the pick, "
        f"{after_win:,} ({_pct(after_win, count)}) did. The median combination at the lowest entry "
        f"threshold ({low:.2f}) made {_usd(by.before[low])} through the pick and "
        f"{_usd(by.after[low])} after it; at the current {here:.2f}, {_usd(by.before[here])} and "
        f"{_usd(by.after[here])}.",
        "- **The negative-gamma rule** "
        + (f"{'added' if rule > 0 else 'cost'} ${abs(rule):,.0f}: the same cell without it made "
           f"{_usd(total(f.no_rule[0]))}." if abs(rule) >= FEE_DRIFT * max(1, m["round_trips"])
           else "changed no trade."),
        f"- **Against {ticker}'s other models**, each at its own current configuration on the same "
        f"sessions, {len(ahead)} of {len(rest)} made more: "
        f"{', '.join(f'{n} {_usd(p)}' for n, p in rest)}. Some were picked on these sessions, "
        "later than this one.",
        "",
        "With so few trades, none of this measures an edge: a Sharpe ratio on them says little.",
    ]
    return lines


def caveats(f: Findings) -> str:
    current, days = f.current, sorted(f.current.daily)
    gap = _gap(days)
    lines = [
        f"- **In-sample**: the current configuration was picked on {_day(f.current.set_on)} on the "
        "sessions to then, and the grids' best rows on every session they are scored on.",
        "- **Tape**: SimLab's `live` feed (SIP minute bars once 15 minutes old, IEX for the newest "
        f"15), the tape the live app trades on. Each week starts on ${STARTING_CASH:,.0f}. The "
        "jobs trade every special day.",
        f"- **Sessions**: {_span(days)}."
        + (f" {_day(gap[0])} – {_day(gap[1])} are not simulated." if gap else "")
        + (f" GoodMoments had no forecast on {', '.join(map(_day, current.no_forecast))}, so "
           "nothing could trade." if current.no_forecast else ""),
        "- **Without the vote**: the same settings replayed on GoodMoments alone on "
        f"{REMOVED}. The jobs' own cells were scored on slightly dearer fees, under "
        f"${FEE_DRIFT:.0f} a round trip apart.",
        "- **Other models**: ML Lab Insights' numbers, special days a configuration sits out "
        "counted as flat. *Set on* is when each configuration was stored; a later date means it "
        "was picked with more of these sessions in view. "
        "Models with no stored configuration are left out.",
        "- **Sharpe** is ML Lab's: mean profit a session over its standard deviation, every "
        "session counted, × √252. Max drawdown is the largest fall of the running total.",
        f"- **Source data**: tuning {'job' if len(f.jobs) == 1 else 'jobs'} "
        f"{', '.join(j['job_id'] for j in f.jobs)}, the pair's current configuration and its base "
        f"replays, deleted after this report was saved on {REMOVED}. The hybrid still runs on "
        "AAPL and NVDA, and HighLow and GoodMoments are still on "
        f"{f.pair.ticker}.",
    ]
    return "\n".join(lines)


def build(f: Findings) -> dict:
    pair, current, job = f.pair, f.current, f.jobs[0]
    cell, picked = axis_overrides(f.entry["config"]), current.set_on
    days = sorted(current.daily)
    frame = grid_frame(job, picked)
    after_n = sum(1 for d in job_days(job) if d > picked)
    heat = grid_slice(job, cell["gm_take_k"], cell["gm_stop_k"])
    figure = grid_heatmap(heat, cell)
    figure.update_xaxes(title="Buy distance under HighLow's predicted high (× predicted range)")
    figure.update_layout(height=max(460, 30 * heat.gm_enter.nunique()))
    alone, alone_counts = f.votes[0][3:]
    ruled = parted((current.daily, current.counts),
                   ({**current.daily, **{d: p for d, p in f.no_rule[0].items()
                                         if d not in current.left_out}},
                    {**current.counts, **{d: c for d, c in f.no_rule[1].items()
                                          if d not in current.left_out}}))
    lines = [("Current configuration", current.daily), ("Without HighLow's vote", alone)]
    if ruled:
        lines.append(("Without the negative-gamma rule", f.no_rule[0]))
    money = {"Profit ($)": _SIGNED_USD}
    blocks = [
        text_block(_escape(how_it_traded(pair, f.entry["config"])), "How it traded"),
        table_block(
            models_table(f.models, picked), f"Against {pair.ticker}'s other models",
            _escape(f"{len(days)} sessions, {_span(days)}, each model at its own current "
                    "configuration. One picked later than this one had more of these sessions in "
                    "view (*Set on*)."),
            {**money, f"Since {_day(picked)} ($)": _SIGNED_USD, "Sharpe": "%.2f",
             "Round trips": "%d", "Win rate": "%.0f%%", "Days traded": "%d",
             "Worst day ($)": _SIGNED_USD, "Max drawdown ($)": _USD},
        ),
        table_block(
            vote_table(f.votes), "What HighLow's vote changed",
            "The same settings with and without the second vote on buys after 9:35.",
            {"Sessions": "%d", "With the vote ($)": _SIGNED_USD, "Round trips": "%d",
             "Without it ($)": _SIGNED_USD, "Round trips without": "%d",
             "The vote's effect ($)": _SIGNED_USD},
        ),
        figure_block(
            running_figure(lines, days, picked), "Running profit and each session's",
            "" if ruled else "Without the negative-gamma rule it made the same trades.",
        ),
        table_block(
            sessions_table(current, alone, alone_counts, *f.no_rule), "Every session with a trade",
            "*None*: no trade that session under those settings. The other sessions had no trade "
            "under any of the three.",
            {**money, "Round trips": "%d", "Won": "%d", "Without the vote ($)": _SIGNED_USD,
             "Without the negative-gamma rule ($)": _SIGNED_USD},
        ),
        table_block(
            jobs_table(pair, f.jobs), "Tuning jobs",
            "Settings read enter / buy / take / stop. "
            + ("Job A's grid was extended once, to higher entry thresholds. " if job.get("merged")
               else "")
            + f"The current configuration is a cell of job A, set on {_day(picked)}.",
            {"Sessions": "%d", "Starting configuration ($)": _SIGNED_USD,
             "Best profit ($)": _SIGNED_USD, "Best Sharpe": "%.2f"},
        ),
        table_block(axes_table(pair, f.jobs, cell), "Tuning grid",
                    f"Held fixed: {pair.fixed}."),
        figure_block(
            figure,
            _escape(f"Job A: profit of every entry × buy distance at take {cell['gm_take_k']:g} / "
                    f"stop {cell['gm_stop_k']:g} ($ thousands)"),
            _escape(f"{len(heat)} of the job's {len(frame):,} combinations over "
                    f"{len(job_days(job))} sessions, without the negative-gamma rule. Framed: the "
                    f"current configuration's cell ({_usd(total(f.no_rule[0]))})."),
        ),
        figure_block(
            threshold_figure(frame, cell["gm_enter"], picked, after_n),
            "Entry threshold: before the pick and after it",
            "Job A, the median over every buy distance, take and stop at each threshold. A median "
            "of zero means at least half the combinations made nothing.",
        ),
        text_block(_escape(caveats(f)), "Sources and caveats"),
    ]
    return {
        "id": pair.analysis_id, "name": pair.name,
        "about": f"{pair.ticker} · {MODEL_KEY} (removed from {pair.ticker} {REMOVED}) · "
                 f"{len(days)} sessions, {_span(days)}",
        "summary": _escape("\n".join(summary_lines(f))), "blocks": blocks,
    }


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description="HighLow + GoodMoments on AMD and MU")
    parser.add_argument("--ticker", choices=sorted(PAIRS), help="one record only")
    args = parser.parse_args(argv)
    from simlab import runner  # noqa: F401 -- loads .env: the forecasts read Alpaca

    failed = False
    for ticker in [args.ticker] if args.ticker else PAIRS:
        try:
            print(f"saved {save(build(gather(PAIRS[ticker])))}")
        except ValueError as exc:
            print(f"{ticker} not saved: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
