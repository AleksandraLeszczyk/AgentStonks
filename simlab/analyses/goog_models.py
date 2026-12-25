"""Custom analysis "GOOG models" (2026-12-25).

GOOG (Alphabet's class C line) had three models in Apple Trader, all removed on
2026-12-25: HighLow2 (its own bundle, tuned twice), Next2h (its own pack, tuned
once) and MedianMove (no model: HighLow2's rules on a median forecast, never
tuned). This record keeps what they showed: each at the configuration the app
started it on, over the same sessions, how good HighLow2's forecast was beside
the median, the three tuning jobs and their grids, and every session traded.

    python -m simlab.analyses.goog_models

Built on the day of the removal, while the models could still be replayed. The
grids are read off the stored tuning jobs. Every configuration compared is
replayed here over the same twelve weeks; before saving, the builder checks
that HighLow2's current configuration, its job's starting and best settings and
Next2h's starting and best ones make the trades ML Lab has stored for them,
session by session (profits to within `FEE_DRIFT` a sale), and its session sums
against ML Lab's totals (job A's profits only: its first cells have no fill
counts by session). MedianMove had nothing stored to check against. If any
check fails, nothing is saved.

The models, the jobs, the stored configuration and the replays it reads were
removed once the record was saved, so it cannot run again: it stays as the
account of how each number was made. The record itself is complete without it.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass

import pandas as pd
import plotly.graph_objects as go

from agent_stonks import apple_models, apple_trader, base_configs
from agent_stonks.config import PALETTE

from ml_lab import drift, tuning
from . import figure_block, save, table_block, text_block
# The house style and the arithmetic of the earlier removed models' reports,
# which read the same kind of job, base replays and Insights numbers.
from .highlow2_goodmoments import (
    _day, _escape, _gap, _layout, _span, job_days, metrics, mismatches, profitable, sessions_of,
)
from .highlow_chain import parted
from .highlow_goodmoments import (
    STARTING_CASH, _count, _pct, _usd, current_configurations, grid_frame, replays, running_figure,
    swept, total,
)

TICKER = "GOOG"
ANALYSIS_ID = "goog-models"
NAME = "GOOG models"
REMOVED = "2026-12-25"
HIGHLOW2, NEXT2H, MEDIANMOVE = (
    apple_models.HIGHLOW2_KEY, apple_models.NEXT2H_KEY, apple_models.MEDIANMOVE_KEY)
LABELS = {HIGHLOW2: "HighLow2", NEXT2H: "Next2h", MEDIANMOVE: "MedianMove"}
# HighLow2's first job (the shift breach rule, the scale-in ladder and the
# momentum take on), its second (Brownian breach rule, neither), Next2h's.
JOB_A, JOB_B, JOB_N = "20261026-201223-bc6cf8", "20261213-003408-e02d8e", "20261221-034645-5ae1db"
HIGHLOW2_FITTED = "2026-09-04"   # `data.fit_through` in its sidecar
NEXT2H_FITTED = "31 Dec 2025"    # `trained_on` in its pack
FEE_DRIFT = 1.0
WORKERS = 4
AXES = {
    JOB_B: ("buy_k", "sell_k", "momentum_confirmation_bars", "stop_gain_fraction"),
    JOB_A: ("buy_k", "momentum_confirmation_bars", "stop_gain_fraction"),
    JOB_N: ("next2h_rr", "next2h_stop_k", "next2h_take_k", "next2h_hold_minutes"),
}
AXIS_TEXT = {
    "buy_k": "Buy level, × predicted range under the predicted high",
    "sell_k": "Sell level, × predicted range under the predicted high",
    "momentum_confirmation_bars": "Bars of momentum that have to confirm (0 = off)",
    "stop_gain_fraction": "Stop under the fill, × the gain from buy to sell level",
    "next2h_rr": "Room up ÷ room down a buy needs",
    "next2h_stop_k": "Stop, × the forecast fall",
    "next2h_take_k": "Take, × the forecast rise",
    "next2h_hold_minutes": "Longest hold, minutes",
}
_USD = "%,.0f"
_SIGNED_USD = "%+,.0f"


def label(overrides: dict) -> str:
    """A grid's settings in its axes' order, as the tables write them."""
    order = next(a for a in AXES.values() if set(a) == set(overrides))
    return " / ".join(f"{overrides[n]:.2f}" if n in ("buy_k", "sell_k") else f"{overrides[n]:g}"
                      for n in order)


def on_model(config: dict, model_key: str) -> dict:
    """The same settings on another model's forecast."""
    return {**config, "model_key": model_key}


# --- numbers -----------------------------------------------------------------


def held(days: "list[str]", feed: str) -> dict:
    """What buying GOOG at 9:30 and selling at the close made each session, on
    the 95% of cash the models size at. No fees."""
    from datetime import date

    out = {}
    for day in days:
        bars = drift._session_frame(TICKER, date.fromisoformat(day), feed)
        first, last = float(bars["open"].iloc[0]), float(bars["close"].iloc[-1])
        out[day] = 0.95 * STARTING_CASH * (last / first - 1.0)
    return out


def forecast_table(rows: "dict[str, list[dict]]", days: "list[str]") -> pd.DataFrame:
    """How far each 9:35 forecast of the day's high and low missed."""
    out = []
    by = {key: {r["date"]: r for r in found if r["date"] in days} for key, found in rows.items()}
    shared = sorted(set.intersection(*(set(v) for v in by.values())))
    for key, found in by.items():
        mine = pd.DataFrame([found[d] for d in shared])
        other = pd.DataFrame([by[next(k for k in by if k != key)][d] for d in shared])
        out.append({
            "Forecast": LABELS[key], "Sessions": len(shared),
            "Miss (% of the usual range)": mine.mae_pct_adr.mean(),
            "Miss ($)": mine.mae_usd.mean(),
            "High missed by (bps)": 1e4 * mine.abs_err_high.mean(),
            "Low missed by (bps)": 1e4 * mine.abs_err_low.mean(),
            "High leans (bps)": 1e4 * mine.bias_high.mean(),
            "Low leans (bps)": 1e4 * mine.bias_low.mean(),
            "Sessions closer": int((mine.mae_usd < other.mae_usd).sum()),
        })
    return pd.DataFrame(out)


def grid_at(frame: pd.DataFrame, y: str, x: str, fixed: dict) -> pd.DataFrame:
    """The profit of every y × x cell with the other axes held at `fixed`."""
    at = frame
    for name, value in fixed.items():
        at = at[(at[name] - value).abs() < 1e-9]
    return at.assign(profit=at.before + at.after).pivot(index=y, columns=x, values="profit")


def heatmap(grid: pd.DataFrame, y_title: str, x_title: str,
            framed: "tuple[float, float] | None") -> go.Figure:
    """Profit by two axes ($ thousands in the cells), one cell framed."""
    xs, ys = [f"{v:g}" for v in grid.columns], [f"{v:g}" for v in grid.index]
    text = [["" if pd.isna(v) else "0.0" if abs(v) < 50 else
             f"{'+' if v >= 0 else '−'}{abs(v) / 1000:.1f}" for v in row] for row in grid.values]
    fig = go.Figure(go.Heatmap(
        z=[[None if pd.isna(v) else v for v in row] for row in grid.values], x=xs, y=ys, text=text,
        texttemplate="%{text}", colorscale="RdYlGn", zmid=0, showscale=False, xgap=2, ygap=2,
        hovertemplate=y_title + " %{y}<br>" + x_title + " %{x}<br>%{z:$,.0f}<extra></extra>",
    ))
    if framed is not None:
        i, j = ys.index(f"{framed[0]:g}"), xs.index(f"{framed[1]:g}")
        fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                      line=dict(color=PALETTE["accent"], width=3))
    fig.update_xaxes(title=x_title, type="category", showgrid=False)
    fig.update_yaxes(title=y_title, type="category", autorange="reversed", showgrid=False)
    _layout(fig, max(380, 34 * len(ys) + 90))
    fig.update_layout(showlegend=False)
    return fig


# --- the record --------------------------------------------------------------


@dataclass
class Findings:
    """Everything the record says, computed and checked."""

    jobs: "dict[str, dict]"
    configs: "dict[str, dict]"            # model -> the configuration the app started it on
    picked: str                           # when HighLow2's was stored
    made: "dict[str, tuple]"              # every replay: daily, counts, no-forecast sessions
    hold: dict
    errors: "dict[str, list[dict]]"
    left_out: "set[str]"

    @property
    def days(self) -> "list[str]":
        return sorted(self.made[HIGHLOW2][0])


def _best(job: dict) -> dict:
    return tuning.bests(job)["profit"]["overrides"]


def _within(replay: tuple, days: "set[str]", flat: "set[str]" = frozenset()) -> tuple:
    """A replay's daily and counts on `days`, `flat` sessions left out of it."""
    keep = {d for d in replay[0] if d in days and d not in flat}
    return ({d: replay[0][d] for d in keep}, {d: c for d, c in replay[1].items() if d in keep})


def resized(mine: tuple, stored: tuple, day: str) -> bool:
    """Whether a session made the same trades at another size: one replay sat
    out a session earlier in the week and came to it with other cash."""
    counts = [{k: (r[1].get(day) or {}).get(k) or 0 for k in ("buys", "sells", "round_trips")}
              for r in (mine, stored)]
    gap = abs(mine[0][day] - stored[0][day])
    return counts[0] == counts[1] and gap <= FEE_DRIFT * counts[0]["sells"] + 0.03 * abs(stored[0][day])


def gather() -> Findings:
    """Read, replay and check everything the record needs."""
    jobs = {j: tuning.get_job(j) for j in (JOB_A, JOB_B, JOB_N)}
    entry = base_configs.entry(HIGHLOW2, TICKER)
    if None in jobs.values() or entry is None:
        raise ValueError("a job or HighLow2's current configuration is not in the store")
    stored = current_configurations(TICKER)[HIGHLOW2]
    configs = {k: json.loads(json.dumps(asdict(apple_trader.default_config(TICKER, k))))
               for k in LABELS}
    days = sorted(stored.daily)

    wrong = []
    for job_id, job in jobs.items():
        if tuning.missing_replays(job) or {a["name"] for a in job["spec"]["axes"]} != set(AXES[job_id]):
            wrong.append(f"job {job_id} is not a whole {AXES[job_id]} grid")
        for overrides in (None, _best(job)):
            found = mismatches(job, overrides, label)
            if job_id == JOB_A:  # its first cells were kept without fill counts by session
                found = [m for m in found if "round trips / wins" not in m]
            wrong += found
    cell = {n: entry["config"][n] for n in AXES[JOB_B]}
    wrong += mismatches(jobs[JOB_B], cell, label)
    if any(base_configs.stored(k, TICKER) for k in (NEXT2H, MEDIANMOVE)):
        wrong.append("Next2h or MedianMove has a stored configuration of its own")

    # Next2h's job covers eleven of the twelve weeks, HighLow2's jobs swept the
    # twelfth around the current configuration only: everything is replayed on all.
    weeks = {d["name"]: {k: d[k] for k in ("name", "days", "feed")}
             for d in jobs[JOB_B]["spec"]["datasets"] + jobs[JOB_B]["spec"]["partial"]}
    weeks = sorted(weeks.values(), key=lambda d: d["days"][0])
    if sorted(d for w in weeks for d in w["days"]) != days:
        wrong.append("the replayed weeks are not the sessions Insights reads")
    start, best = jobs[JOB_B]["spec"]["base"], _best(jobs[JOB_B])
    asked = {
        **{k: (configs[k], weeks) for k in LABELS},
        "start": (start, weeks), "best": ({**start, **best}, weeks),
        "start median": (on_model(start, MEDIANMOVE), weeks),
        "best median": (on_model({**start, **best}, MEDIANMOVE), weeks),
        "next2h best": ({**jobs[JOB_N]["spec"]["base"], **_best(jobs[JOB_N])}, weeks),
    }
    made = replays(ANALYSIS_ID, asked, workers=WORKERS)

    left = stored.left_out
    for name, mine, against in (
        ("HighLow2 current", made[HIGHLOW2][:2], (stored.daily, stored.counts)),
        ("HighLow2 start", made["start"], sessions_of(jobs[JOB_B], None)),
        ("HighLow2 best", made["best"], sessions_of(jobs[JOB_B], best)),
        ("Next2h start", made[NEXT2H], sessions_of(jobs[JOB_N], None)),
        ("Next2h best", made["next2h best"], sessions_of(jobs[JOB_N], _best(jobs[JOB_N]))),
    ):
        # Next2h's current configuration sits out the special days its job traded.
        flat = left if name == "Next2h start" else set()
        shared = set(against[0])
        mine, against = _within(mine, shared, flat), _within(against, shared, flat)
        apart = [d for d in parted(mine, against)
                 if not (flat and resized(mine, against, d))]
        if apart:
            wrong.append(f"{name} replays differently on {apart}")
    for name in (HIGHLOW2, MEDIANMOVE):
        if made[name][2]:
            wrong.append(f"{name} had no forecast on {made[name][2]}")
    for name in LABELS:
        traded = [d for d in left if (made[name][1].get(d) or {}).get("buys")]
        if traded:
            wrong.append(f"{name} traded {traded}, which its days-off rule sits out")
    errors = {}
    for key in (HIGHLOW2, MEDIANMOVE):
        errors[key] = drift._evaluate_highlow_family(key, TICKER, weeks[0]["feed"])["rows"]
        missing = sorted(set(days) - {r["date"] for r in errors[key]})
        if missing:
            wrong.append(f"{key}'s forecast is not scored on {missing}")
    if wrong:
        raise ValueError("; ".join(wrong))
    return Findings(jobs, configs, stored.set_on, made, held(days, weeks[0]["feed"]), errors, left)


def models_table(f: Findings) -> pd.DataFrame:
    rows = []
    since = f"Since {_day(f.picked)} ($)"
    named = {HIGHLOW2: f"Tuned, set {_day(f.picked)}", NEXT2H: "Its notebook's rule, untuned",
             MEDIANMOVE: "HighLow2's configuration"}
    for key, what in named.items():
        daily, counts, _ = f.made[key]
        m = metrics(daily, counts)
        rows.append({
            "Model": LABELS[key], "Configuration": what, "Profit ($)": m["profit"],
            since: total(daily, after=f.picked), "Sharpe": m["sharpe"],
            "Round trips": m["round_trips"], "Win rate": m["win_rate"],
            "Days traded": sum(1 for c in counts.values() if c.get("buys")),
            "Worst day ($)": m["worst_day"], "Max drawdown ($)": m["max_drawdown"],
        })
    m = metrics(f.hold, {})
    rows.append({
        "Model": "Holding GOOG", "Configuration": "Bought at 9:30, sold at the close, every day",
        "Profit ($)": m["profit"], since: total(f.hold, after=f.picked), "Sharpe": m["sharpe"],
        "Round trips": None, "Win rate": None, "Days traded": m["sessions"],
        "Worst day ($)": m["worst_day"], "Max drawdown ($)": m["max_drawdown"],
    })
    return pd.DataFrame(rows)


def versus_table(f: Findings) -> pd.DataFrame:
    """HighLow2's forecast against the median's under the same settings."""
    job = f.jobs[JOB_B]
    out = []
    for name, model, median in (
        (f"Current · {label({n: f.configs[HIGHLOW2][n] for n in AXES[JOB_B]})}", HIGHLOW2, MEDIANMOVE),
        (f"Job B's start · {label({n: job['spec']['base'][n] for n in AXES[JOB_B]})}",
         "start", "start median"),
        (f"Job B's best · {label(_best(job))}", "best", "best median"),
    ):
        a, b = metrics(*f.made[model][:2]), metrics(*f.made[median][:2])
        out.append({
            "Settings": name, "HighLow2 ($)": a["profit"], "Round trips": a["round_trips"],
            "MedianMove ($)": b["profit"], "Round trips, median": b["round_trips"],
            "HighLow2's lead ($)": a["profit"] - b["profit"],
            f"Lead since {_day(f.picked)} ($)":
                total(f.made[model][0], after=f.picked) - total(f.made[median][0], after=f.picked),
        })
    return pd.DataFrame(out)


def jobs_table(f: Findings) -> pd.DataFrame:
    what = {
        JOB_A: ("A · HighLow2", "Shift breach rule, scale-in ladder, momentum take"),
        JOB_B: ("B · HighLow2", "Brownian breach rule, one entry, 30-minute time limit"),
        JOB_N: ("N · Next2h", "Room rules, long only"),
    }
    rows = []
    for job_id, (tag, rules) in what.items():
        job = f.jobs[job_id]
        win, count = profitable(job)
        best = tuning.bests(job)
        start = job["spec"]["base"]
        rows.append({
            "Job": tag, "Id": job_id, "Rules held fixed": rules, "Sessions": len(job_days(job)),
            "Profitable": f"{win:,} of {count:,}",
            "Start": label({n: start[n] for n in AXES[job_id]}),
            "Start ($)": tuning.summed_baseline(job)["profit"],
            "Best": label(best["profit"]["overrides"]), "Best ($)": best["profit"]["profit"],
            "Best Sharpe": tuning.sharpe(best["sharpe"]),
        })
    return pd.DataFrame(rows)


def axes_table(f: Findings) -> pd.DataFrame:
    rows = []
    for job_id, tag in ((JOB_A, "A"), (JOB_B, "B"), (JOB_N, "N")):
        job = f.jobs[job_id]
        config = f.configs[NEXT2H if job_id == JOB_N else HIGHLOW2]
        for axis in job["spec"]["axes"]:
            rows.append({
                "Job": tag, "Axis": axis["name"], "What it sets": AXIS_TEXT[axis["name"]],
                "Values swept": swept(axis["values"]), "App ran": f"{config[axis['name']]:g}",
                "Best by profit": f"{_best(job)[axis['name']]:g}",
            })
    return pd.DataFrame(rows)


def sessions_table(f: Findings) -> pd.DataFrame:
    """Every session a model traded, beside what the stock did."""
    rows = []
    for day in f.days:
        profits = {k: f.made[k][0][day] if (f.made[k][1].get(day) or {}).get("buys") else None
                   for k in LABELS}
        if any(p is not None for p in profits.values()):
            rows.append({"Session": day, **{f"{LABELS[k]} ($)": p for k, p in profits.items()},
                         "Holding GOOG ($)": f.hold[day]})
    return pd.DataFrame(rows)


def how_they_traded(f: Findings) -> str:
    hl, n2h = f.configs[HIGHLOW2], f.configs[NEXT2H]
    return f"""\
- **HighLow2** (added 2026-10-26): at 9:35, one forecast of the whole session's high and low, \
from IEX's first five minutes, the pre-market and the daily history. GOOG had its own bundle, \
fitted with AAPL, MSFT, AMZN, META and NVDA pooled in. It buys on a limit \
{hl['buy_k']:g} × the predicted range under the predicted high and sells {hl['sell_k']:g} × under \
it, or at a stop {hl['stop_gain_fraction']:g} × that gain under the fill, on the first close above \
the fill once {hl['time_limit_minutes']} minutes have passed, on a breach, or \
{hl['flatten_before_close_min']} minutes before the close.
- **MedianMove** (offered on GOOG since 2026-11-04): the same rules and settings with no model. Its \
high and low are the 9:35 price plus and minus the median move of the last 60 sessions. It was \
never tuned on GOOG.
- **Next2h** (added 2026-12-20): at every bar from 9:34 to 13:59, the highest high and the lowest \
low of the next two hours. Its high is a volatility clock alone, its low the clock times an \
XGBoost model that also read GOOGL's gap, QQQ, SMH and GOOG's option positioning. It buys when \
the room up is {n2h['next2h_rr']:g} × the room down or more, takes at {n2h['next2h_take_k']:g} × \
the room up, stops at {n2h['next2h_stop_k']:g} × the room down and is out after \
{n2h['next2h_hold_minutes']} minutes. It does not buy while GOOG is under its open with net gamma \
below zero.
- **All three** size at {hl['position_pct']:g}% of cash and sit out the day after earnings, CPI, \
jobs-report, market-shock and geopolitical days."""


def summary_lines(f: Findings) -> "list[str]":
    days = f.days
    since = [d for d in days if d > f.picked]
    m = {k: metrics(*f.made[k][:2]) for k in LABELS}
    late = {k: total(f.made[k][0], after=f.picked) for k in LABELS}
    table = forecast_table(f.errors, days).set_index("Forecast")
    miss = table["Miss (% of the usual range)"]
    closer = int(table["Sessions closer"]["HighLow2"])
    versus = versus_table(f)
    leads = list(versus["HighLow2's lead ($)"])
    job_b, job_n = f.jobs[JOB_B], f.jobs[JOB_N]
    frame = grid_frame(job_b, f.picked).dropna(subset=["before"])
    after_n = sum(1 for d in job_days(job_b) if d > f.picked)
    wins = {j: profitable(job) for j, job in f.jobs.items()}
    cell = {n: f.configs[HIGHLOW2][n] for n in AXES[JOB_B]}
    beside = {k: tuning.summed_cell(job_b, {**cell, "buy_k": k})["profit"]
              for k in (round(cell["buy_k"] - 0.05, 2), round(cell["buy_k"] + 0.05, 2))}
    n_days = set(job_days(job_n))
    best_n_after = sum(p for d, p in f.made["next2h best"][0].items() if d not in n_days)
    big = {k: max(f.made[k][0], key=f.made[k][0].get) for k in LABELS}
    rested = sum(p for d, p in f.made[NEXT2H][0].items() if d in n_days)
    traded_all = tuning.summed_baseline(job_n)["profit"]
    hold = metrics(f.hold, {})
    trips = [m[k]["round_trips"] for k in LABELS]

    def share(key: str) -> str:
        top = f.made[key][0][big[key]]
        return (f"One session, {_day(big[key])}, made {_usd(top)} of that profit "
                f"({_pct(round(top), round(m[key]['profit']))})")

    return [
        "GOOG had three models in Apple Trader: **HighLow2**, **Next2h** and **MedianMove**. All "
        f"were removed on {REMOVED}. They were only ever simulated: no saved live session ran one.",
        "",
        f"- **Results** over the same {len(days)} sessions ({_span(days)}, "
        f"${STARTING_CASH:,.0f}), each as the app ran it: "
        + "; ".join(f"{LABELS[k]} **{_usd(m[k]['profit'])}** from "
                    f"{_count(m[k]['round_trips'], 'round trip')} ({m[k]['wins']} won)"
                    for k in LABELS)
        + f". Holding GOOG from open to close every session made {_usd(hold['profit'])}.",
        f"- **HighLow2** was the only one running on a tuned configuration, picked on "
        f"{_day(f.picked)} on the sessions to then. {share(HIGHLOW2)}. In the "
        f"{len(since)} sessions since the pick it made {_usd(late[HIGHLOW2])}, against "
        f"{_usd(late[MEDIANMOVE])} for MedianMove and {_usd(late[NEXT2H])} for Next2h.",
        f"- **HighLow2's forecast was about as good as no model.** It missed the day's high and "
        f"low by {miss['HighLow2']:.1f}% of GOOG's usual range on average, the plain median by "
        f"{miss['MedianMove']:.1f}%, and it was the closer of the two on {closer} of {len(days)} "
        "sessions.",
        f"- **Trading that forecast instead of the median** was worth {_usd(leads[0])} at the "
        f"current settings and {_usd(leads[2])} at job B's best, both picked on HighLow2's own "
        f"results, and {_usd(leads[1])} at job B's start, whose levels had not been tuned on GOOG.",
        f"- **HighLow2's grids**: {wins[JOB_A][0]:,} of job A's {wins[JOB_A][1]:,} combinations "
        f"({_pct(*wins[JOB_A])}) made money, and {wins[JOB_B][0]:,} of job B's "
        f"{wins[JOB_B][1]:,} ({_pct(*wins[JOB_B])}), which swapped the breach rule and dropped the "
        f"ladder. On the {after_n} sessions of job B after the pick, "
        f"{_pct(int((frame.after > 0).sum()), len(frame))} of them did. The current settings are a "
        f"thin ridge: a buy distance of {cell['buy_k']:g} made "
        f"{_usd(tuning.summed_cell(job_b, cell)['profit'])} on the job's sessions, and with nothing "
        f"else changed {' and '.join(f'{k:g} made {_usd(v)}' for k, v in beside.items())}.",
        f"- **Next2h's profit is fragile.** {share(NEXT2H)}, and it depends on sitting "
        f"out special days: over its job's {len(n_days)} sessions the same rule made "
        f"{_usd(rested)} without them and {_usd(traded_all)} with them. {wins[JOB_N][0]:,} of the "
        f"job's {wins[JOB_N][1]:,} combinations ({_pct(*wins[JOB_N])}) made money. The best made "
        f"{_usd(tuning.bests(job_n)['profit']['profit'])}, and {_usd(best_n_after)} on the "
        f"{len(days) - len(n_days)} sessions after the job. Its notebook found no edge either: "
        "+$304 at $10,000 a trade over 184 test sessions, against +$1,356 for holding GOOG.",
        "",
        f"With {min(trips)} to {max(trips)} round trips each, there are too few trades to tell any "
        "of these profits from luck.",
    ]


def caveats(f: Findings) -> str:
    gap = _gap(f.days)
    silent = f.made[NEXT2H][2]
    return "\n".join([
        f"- **In-sample**: HighLow2's configuration was picked on {_day(f.picked)}, and the grids' "
        "best rows on every session they are scored on. The models themselves had seen none of "
        f"these sessions: HighLow2 was fitted through {_day(HIGHLOW2_FITTED)}, Next2h through "
        f"{NEXT2H_FITTED}.",
        "- **Tape**: SimLab's `live` feed (SIP minute bars once 15 minutes old, IEX for the newest "
        f"15), the tape the live app trades on. Each week starts on ${STARTING_CASH:,.0f}.",
        f"- **Sessions**: {_span(f.days)}."
        + (f" {_day(gap[0])} – {_day(gap[1])} are not simulated." if gap else "")
        + f" {len(f.left_out)} were sat out as special days. The tuning jobs trade them."
        + (f" Next2h had no forecast on {', '.join(map(_day, silent))}." if silent else ""),
        f"- **Replays**: every comparison was replayed on {REMOVED} on that day's fees. The jobs' "
        f"own cells were scored on slightly different ones, under ${FEE_DRIFT:.0f} a sale apart.",
        "- **Holding GOOG** buys 95% of the cash at the 9:30 open and sells at the last bar's "
        "close, every session, with no fees.",
        "- **Forecast misses** are against the stored daily bar's high and low, averaged over the "
        "two. *Leans* is predicted minus actual: above zero the high was set too high, or the low "
        "not low enough. The usual range is the 14-day average daily range.",
        "- **Sharpe** is ML Lab's: mean profit a session over its standard deviation, every "
        "session counted, × √252. Max drawdown is the largest fall of the running total.",
        "- **GOOGL is another ticker** and is not part of this report or of the removal.",
        f"- **Source data**: tuning jobs {JOB_A}, {JOB_B} and {JOB_N}, HighLow2's current "
        f"configuration and its replay, removed after this report was saved on {REMOVED}. "
        "HighLow2, Next2h and MedianMove still run on other instruments.",
    ])


def build(f: Findings) -> dict:
    days = f.days
    since = f"Since {_day(f.picked)} ($)"
    lines = [(LABELS[k], f.made[k][0]) for k in (HIGHLOW2, NEXT2H, MEDIANMOVE)]
    cell = {n: f.configs[HIGHLOW2][n] for n in AXES[JOB_B]}
    frame_b = grid_frame(f.jobs[JOB_B], f.picked).dropna(subset=["before"])
    grid_b = grid_at(frame_b, "buy_k", "sell_k",
                     {n: cell[n] for n in ("momentum_confirmation_bars", "stop_gain_fraction")})
    frame_n = grid_frame(f.jobs[JOB_N], f.picked)
    n2h = f.configs[NEXT2H]
    grid_n = grid_at(frame_n, "next2h_rr", "next2h_take_k",
                     {n: n2h[n] for n in ("next2h_stop_k", "next2h_hold_minutes")})
    best_n = _best(f.jobs[JOB_N])
    blocks = [
        text_block(_escape(how_they_traded(f)), "The three models"),
        table_block(
            models_table(f), "Results, each as the app ran it",
            _escape(f"{len(days)} sessions, {_span(days)}. HighLow2 had a stored configuration; "
                    "the other two started from their defaults."),
            {"Profit ($)": _SIGNED_USD, since: _SIGNED_USD, "Sharpe": "%.2f", "Round trips": "%d",
             "Win rate": "%.0f%%", "Days traded": "%d", "Worst day ($)": _SIGNED_USD,
             "Max drawdown ($)": _USD},
        ),
        figure_block(running_figure(lines, days, f.picked),
                     "Running profit of the three, and HighLow2's session by session",
                     "The dashed line marks when HighLow2's configuration was picked."),
        table_block(
            forecast_table(f.errors, days), "HighLow2's forecast against the median's",
            "Both forecast the day's high and low at 9:35. MedianMove has no model in it, so the "
            "difference is what HighLow2's model added.",
            {"Sessions": "%d", "Miss (% of the usual range)": "%.1f", "Miss ($)": "%.2f",
             "High missed by (bps)": "%.0f", "Low missed by (bps)": "%.0f",
             "High leans (bps)": "%+.0f", "Low leans (bps)": "%+.0f", "Sessions closer": "%d"},
        ),
        table_block(
            versus_table(f), "Trading HighLow2's forecast and the median's",
            "The same settings on both forecasts. Settings read buy / sell / confirmation bars / "
            f"stop. All are over the {len(days)} sessions, job B's {len(job_days(f.jobs[JOB_B]))} and the "
            "week after them. Job B's rows trade special days.",
            {"HighLow2 ($)": _SIGNED_USD, "Round trips": "%d", "MedianMove ($)": _SIGNED_USD,
             "Round trips, median": "%d", "HighLow2's lead ($)": _SIGNED_USD,
             f"Lead since {_day(f.picked)} ($)": _SIGNED_USD},
        ),
        table_block(
            jobs_table(f), "Tuning jobs",
            "Settings read, for A, buy / confirmation bars / stop; for B, buy / sell / "
            "confirmation bars / stop; for N, room ratio / stop / take / hold.",
            {"Sessions": "%d", "Start ($)": _SIGNED_USD, "Best ($)": _SIGNED_USD,
             "Best Sharpe": "%.2f"},
        ),
        table_block(axes_table(f), "Tuning grids",
                    "*App ran* is the configuration the app started the model on."),
        figure_block(
            heatmap(grid_b, "Buy distance", "Sell distance", (cell["buy_k"], cell["sell_k"])),
            _escape(f"HighLow2, job B: buy × sell distance at "
                    f"{cell['momentum_confirmation_bars']} confirmation bars, stop "
                    f"{cell['stop_gain_fraction']:g} ($ thousands)"),
            _escape(f"{len(job_days(f.jobs[JOB_B]))} sessions, special days traded. Framed: the "
                    f"current configuration's cell "
                    f"({_usd(tuning.summed_cell(f.jobs[JOB_B], cell)['profit'])})."),
        ),
        figure_block(
            heatmap(grid_n, "Room ratio", "Take", None),
            _escape(f"Next2h: room ratio × take at stop {n2h['next2h_stop_k']:g}, hold "
                    f"{n2h['next2h_hold_minutes']} minutes ($ thousands)"),
            _escape(f"{len(job_days(f.jobs[JOB_N]))} sessions, special days traded. The app ran "
                    f"ratio {n2h['next2h_rr']:g} and take {n2h['next2h_take_k']:g}, just off this "
                    f"grid. Its best cell is {label(best_n)}, at another stop."),
        ),
        table_block(
            sessions_table(f), "Every session with a trade",
            "*None*: that model did not trade.",
            {**{f"{LABELS[k]} ($)": _SIGNED_USD for k in LABELS}, "Holding GOOG ($)": _SIGNED_USD},
        ),
        text_block(_escape(caveats(f)), "Sources and caveats"),
    ]
    return {
        "id": ANALYSIS_ID, "name": NAME,
        "about": f"{TICKER} · {', '.join(LABELS.values())} (removed {REMOVED}) · {len(days)} sessions, "
                 f"{_span(days)}",
        "summary": _escape("\n".join(summary_lines(f))), "blocks": blocks,
    }


def main() -> int:
    from simlab import runner  # noqa: F401 -- loads .env: the forecasts read Alpaca

    try:
        print(f"saved {save(build(gather()))}")
    except ValueError as exc:
        print(f"not saved: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
