"""Custom analysis "Profit by day of week" (2026-12-27).

What each instrument made on Mondays, Tuesdays, … on its current
configurations -- the ones "Set as current configuration" stored
(`agent_stonks.base_configs`), one per model the instrument trades on.

    python -m simlab.analyses.day_of_week

Nothing is replayed. Every session's profit is the one ML Lab's Insights reads
for the pair (`ml_summary.base_series`): the tuning jobs' replays of exactly
that configuration, and over them the ones made of it on its own
(`base_replays`). A session the configuration sits out by its own rule is a
flat one, as Insights counts it. An instrument with several models is the mean
of them, each its own account.

Twelve sessions a weekday is few, so the record also says how far to trust a
gap between weekdays: how often one as wide comes from shuffling each week's
sessions over its days (`chance`), and whether the best weekday was the best
in both halves of the weeks.

Before saving, the builder checks that no current configuration lacks a
session SimLab has stored, that the models of one instrument cover the same
sessions, that its totals are Insights' own, and that SimLab's stored runs of
exactly these configurations made the same profit session by session. If any
check fails, nothing is saved. Run it again after more weeks are swept or a
configuration is changed: every number and claim is computed.
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from agent_stonks import apple_models, event_days
from agent_stonks.config import PALETTE

from ml_lab import base_replays, ml_summary, tuning
from .. import data as sim_data
from .. import results
from . import figure_block, save, table_block, text_block
from .highlow2_goodmoments import _day, _gap, _layout, _span, _usd

ANALYSIS_ID = "day-of-week-profit"
NAME = "Profit by day of week"
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
SHORT = tuple(name[:3] for name in WEEKDAYS)
ANY_DAY = "All days"
EVERYTHING = "All instruments"
SHUFFLES = 10_000
SIGNIFICANT = 5.0  # % of shuffles
# An average closer to nothing than this is not called a losing day.
LOSING_USD = 10.0
_SIGNED_USD = "%+,.0f"
# A SimLab run and the replay ML Lab kept of the same configuration: Next2h's
# replays from before 2026-12-27 paid the fees of selling and buying straight
# back, about 1% of a session.
RUN_TOLERANCE_USD = 25.0
RUN_TOLERANCE = 0.01
# House red and green, darkened until white text reads on them, about a
# neutral middle.
_SCALE = [[0.0, "#c23b38"], [0.5, PALETTE["grid"]], [1.0, "#14866c"]]


# --- the sessions ------------------------------------------------------------


def frame_of(series: "list[ml_summary.BaseSeries]") -> pd.DataFrame:
    """A row per pair and session: `ticker`, `model`, `day`, `weekday` (0 is
    Monday), `week` (its Monday) and `profit` by the configuration's own rule."""
    rows = []
    for s in series:
        for day in sorted(s.daily):
            when = date.fromisoformat(day)
            rows.append((s.ticker, s.model_key, day, when.weekday(),
                         (pd.Timestamp(when) - pd.Timedelta(days=when.weekday())).date().isoformat(),
                         s.profit(day)))
    return pd.DataFrame(rows, columns=["ticker", "model", "day", "weekday", "week", "profit"])


def by_instrument(frame: pd.DataFrame) -> pd.DataFrame:
    """Each instrument's sessions, the mean of its models'."""
    return frame.groupby(["ticker", "day", "weekday", "week"], as_index=False).profit.mean()


def everything(instruments: pd.DataFrame) -> pd.DataFrame:
    """Every session, the mean of the instruments that have it."""
    out = instruments.groupby(["day", "weekday", "week"], as_index=False).profit.mean()
    return out.assign(ticker=EVERYTHING)


def averages(sessions: pd.DataFrame) -> "list[float]":
    """The average profit a session on each weekday, NaN with none."""
    means = sessions.groupby("weekday").profit.mean()
    return [float(means.get(i, float("nan"))) for i in range(len(WEEKDAYS))]


def order(instruments: pd.DataFrame) -> "list[str]":
    """The instruments, the most profitable a session first."""
    return list(instruments.groupby("ticker").profit.mean().sort_values(ascending=False).index)


# --- how far to trust a gap ----------------------------------------------------


def chance(sessions: pd.DataFrame, shuffles: int = SHUFFLES, seed: int = 0) -> "tuple[float, float]":
    """(gap, how often chance makes one as wide, in %): the gap between the
    best and the worst weekday's average, against the same sessions with each
    week's profits dealt over its own days at random. Within the week, so a
    good or a bad week stays one."""
    weekday = sessions.weekday.to_numpy()
    profit = sessions.profit.to_numpy(dtype=float)
    week = pd.factorize(sessions.week, sort=True)[0]
    by_week = np.argsort(week, kind="stable")
    weekday, profit, week = weekday[by_week], profit[by_week], week[by_week]

    def gaps(dealt: np.ndarray) -> np.ndarray:
        means = [
            np.where(weekday == i, dealt, 0.0).sum(axis=1) / (weekday == i).sum()
            for i in np.unique(weekday)
        ]
        return np.max(means, axis=0) - np.min(means, axis=0)

    actual = float(gaps(profit[None, :])[0])
    # Sorting week + a random fraction permutes inside each week alone.
    dealt = np.argsort(week + np.random.default_rng(seed).random((shuffles, len(week))), axis=1)
    wider = int((gaps(profit[dealt]) >= actual - 1e-9).sum())
    return actual, 100.0 * (wider + 1) / (shuffles + 1)


def halves(sessions: pd.DataFrame) -> "tuple[int, int]":
    """The best weekday of the first half of the weeks, and of the second."""
    weeks = sorted(sessions.week.unique())
    early = sessions.week.isin(weeks[: len(weeks) // 2])
    return tuple(int(np.nanargmax(averages(part))) for part in (sessions[early], sessions[~early]))


def reading(sessions: pd.DataFrame) -> dict:
    """What one instrument's weekdays say, and how far to trust it."""
    means = averages(sessions)
    best, worst = int(np.nanargmax(means)), int(np.nanargmin(means))
    of_best = sessions[sessions.weekday == best].profit.sort_values()
    gap, by_chance = chance(sessions, SHUFFLES)
    first, second = halves(sessions)
    return {
        "means": means, "best": best, "worst": worst, "gap": gap, "chance": by_chance,
        "without_top": float(of_best.iloc[:-1].mean()) if len(of_best) > 1 else float("nan"),
        "first": first, "second": second, "sessions": len(sessions),
    }


# --- SimLab's own runs -----------------------------------------------------------


def run_gaps(series: "list[ml_summary.BaseSeries]", bases: dict, runs: "list[dict]") -> "list[dict]":
    """Each session a SimLab run of exactly a pair's current configuration
    traded or sat through, beside the profit read here for it."""
    kept = {(s.model_key, s.ticker): s for s in series}
    out = []
    for run in runs:
        summary = run.get("config_summary") or {}
        if summary.get("personality") != tuning.APPLE_TRADER_KEY or not summary.get("rule_config"):
            continue
        if run.get("error") or run.get("interrupted"):
            continue
        try:
            config = tuning.make_config(summary["rule_config"], {})
        except (KeyError, TypeError, ValueError):
            continue  # a removed model, or a field since narrowed
        key = (config.model_key, config.ticker)
        if key not in kept or bases[key][0] != config:
            continue
        made = Counter()
        for trade in results.closed_trades(run):
            made[str(trade["ts"])[:10]] += trade["pnl"]
        out += [
            {"run": run["run_id"], "pair": key, "day": str(day), "run_profit": float(made[str(day)]),
             "profit": kept[key].profit(str(day))}
            for day in summary.get("days") or () if str(day) in kept[key].daily
        ]
    return out


def checks(series, bases: dict, missing: "list[dict]", compared: "list[dict]") -> "list[str]":
    """Why the record would be wrong, or nothing."""
    out = [
        f"{p['config'].ticker} {p['config'].model_key} has no replay of its current configuration "
        f"on {', '.join(d['name'] for d in p['datasets'])}: press Replay on ML Lab's Insights"
        for p in missing
    ]
    days: "dict[str, dict]" = {}
    for s in series:
        days.setdefault(s.ticker, {})[s.model_key] = set(s.daily)
    for ticker, found in days.items():
        if len({frozenset(d) for d in found.values()}) > 1:
            out.append(f"{ticker}'s models do not cover the same sessions")
    frame = frame_of(series)
    if (frame.weekday >= len(WEEKDAYS)).any():
        out.append("a session is on a weekend")
    span = ml_summary.window(series, ml_summary.ALL)
    totals = frame.groupby(["model", "ticker"]).profit.sum()
    for s in series:
        theirs = ml_summary.pair_metrics(s, span)
        mine = float(totals.get((s.model_key, s.ticker), float("nan")))
        if theirs is None or not abs(mine - theirs["profit"]) <= 0.01:
            out.append(f"{s.ticker} {s.model_key}: {mine:.2f} is not Insights' "
                       f"{(theirs or {}).get('profit')}")
    for c in compared:
        allowed = max(RUN_TOLERANCE_USD, RUN_TOLERANCE * abs(c["profit"]))
        if abs(c["run_profit"] - c["profit"]) > allowed:
            out.append(f"SimLab run {c['run']} made {c['run_profit']:+.2f} on {c['day']}, "
                       f"the replay read here {c['profit']:+.2f}")
    return out


# --- figures -----------------------------------------------------------------


def _model(model_key: str) -> str:
    return apple_models.MODELS[model_key].label.removesuffix(" model")


def _signed(value: float) -> str:
    return "" if np.isnan(value) else f"{'+' if value >= 0 else '−'}{abs(value):,.0f}"


def heatmap(rows: "list[tuple[str, pd.DataFrame]]", ruled: "list[int]" = ()) -> go.Figure:
    """The average profit a session: a named row each, a column a weekday and
    one for all of them. A line is ruled above each row of `ruled`."""
    z = [[*averages(sessions), float(sessions.profit.mean())] for _, sessions in rows]
    counts = [
        [*(int((sessions.weekday == i).sum()) for i in range(len(WEEKDAYS))), len(sessions)]
        for _, sessions in rows
    ]
    limit = float(np.nanmax(np.abs(z)))
    columns = [*WEEKDAYS, ANY_DAY]
    fig = go.Figure(go.Heatmap(
        z=z, x=columns, y=[name for name, _ in rows], customdata=counts,
        text=[[_signed(v) for v in row] for row in z], texttemplate="%{text}",
        textfont=dict(color="#ffffff", size=13), colorscale=_SCALE, zmin=-limit, zmax=limit,
        xgap=2, ygap=2, colorbar=dict(title="$ a session", thickness=12),
        hovertemplate="%{y}, %{x}: %{z:+,.0f} $ a session over %{customdata} sessions"
        "<extra></extra>",
    ))
    line = dict(color=PALETTE["bg"], width=8)
    fig.add_shape(type="line", x0=len(WEEKDAYS) - 0.5, x1=len(WEEKDAYS) - 0.5, y0=-0.5,
                  y1=len(rows) - 0.5, line=line)
    for index in ruled:
        fig.add_shape(type="line", x0=-0.5, x1=len(columns) - 0.5, y0=index - 0.5,
                      y1=index - 0.5, line=line)
    _layout(fig, 34 * len(rows) + 90)
    fig.update_xaxes(side="top", showgrid=False, type="category", fixedrange=True)
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category", automargin=True,
                     fixedrange=True)
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    return fig


def spread_figure(instruments: pd.DataFrame, tickers: "list[str]") -> go.Figure:
    """A panel an instrument: every session a dot over its weekday, the
    average a bar. Each on its own scale."""
    columns = 4
    rows = -(-len(tickers) // columns)
    fig = make_subplots(rows, columns, subplot_titles=tickers, vertical_spacing=0.14,
                        horizontal_spacing=0.07)
    for index, ticker in enumerate(tickers):
        at = dict(row=index // columns + 1, col=index % columns + 1)
        sessions = instruments[instruments.ticker == ticker]
        fig.add_trace(go.Bar(
            x=list(range(len(WEEKDAYS))), y=averages(sessions), name="Average", width=0.7,
            marker=dict(color=PALETTE["accent"], opacity=0.85), legendgroup="average",
            showlegend=index == 0, customdata=WEEKDAYS,
            hovertemplate=f"{ticker}, %{{customdata}}: %{{y:+,.0f}} $ a session<extra></extra>",
        ), **at)
        # Side by side in date order, so sessions of one size do not hide.
        place = sessions.sort_values("day").groupby("weekday").cumcount()
        many = sessions.groupby("weekday").day.transform("size")
        fig.add_trace(go.Scatter(
            x=sessions.weekday + 0.5 * ((place + 0.5) / many - 0.5), y=sessions.profit,
            mode="markers", name="One session", legendgroup="session", showlegend=index == 0,
            marker=dict(color=PALETTE["text"], size=5, opacity=0.75,
                        line=dict(color=PALETTE["panel"], width=1)),
            customdata=[_day(d) for d in sessions.day],
            hovertemplate=f"{ticker}, %{{customdata}}: %{{y:+,.0f}} $<extra></extra>",
        ), **at)
    _layout(fig, 260 * rows + 80)
    fig.update_xaxes(tickvals=list(range(len(WEEKDAYS))), ticktext=SHORT, showgrid=False,
                     range=[-0.6, len(WEEKDAYS) - 0.4])
    fig.update_yaxes(tickformat="~s", zerolinecolor=PALETTE["muted"])
    fig.update_layout(margin=dict(l=50, r=20, t=40, b=60), bargap=0.2,
                      legend=dict(orientation="h", y=-0.08))
    return fig


# --- tables ------------------------------------------------------------------


def pair_table(frame: pd.DataFrame, tickers: "list[str]") -> pd.DataFrame:
    """Every current configuration's total on each weekday."""
    rows = []
    for ticker, model in pairs_in_order(frame, tickers):
        sessions = frame[(frame.ticker == ticker) & (frame.model == model)]
        totals = sessions.groupby("weekday").profit.sum()
        rows.append({
            "Instrument": ticker, "Model": _model(model), "Sessions": len(sessions),
            **{f"{SHORT[i]} ($)": totals.get(i) for i in range(len(WEEKDAYS))},
            "Total ($)": sessions.profit.sum(),
        })
    return pd.DataFrame(rows)


def pairs_in_order(frame: pd.DataFrame, tickers: "list[str]") -> "list[tuple[str, str]]":
    """(instrument, model): the instruments in `tickers`' order, each one's
    models the most profitable first."""
    totals = frame.groupby(["ticker", "model"]).profit.sum()
    return [
        (ticker, model) for ticker in tickers
        for model in totals[ticker].sort_values(ascending=False).index
    ]


def trust_table(read: "dict[str, dict]") -> pd.DataFrame:
    return pd.DataFrame([{
        "Instrument": "All" if name == EVERYTHING else name,
        "Best day": SHORT[r["best"]],
        "Average ($)": r["means"][r["best"]],
        "Without top session ($)": r["without_top"],
        "Worst day": SHORT[r["worst"]],
        "Worst average ($)": r["means"][r["worst"]],
        "Gap by chance (%)": r["chance"],
        "Best, 1st half": SHORT[r["first"]],
        "Best, 2nd half": SHORT[r["second"]],
    } for name, r in read.items()])


# --- words -------------------------------------------------------------------


def _money(value: float) -> str:
    """Escaped: two bare $ in one paragraph read as a formula."""
    return _usd(value).replace("$", "\\$")


def _and(words: "list[str]") -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def summary(read: "dict[str, dict]", overall: dict) -> str:
    best_on = [
        f"{WEEKDAYS[i]} for {_and([t for t, r in read.items() if r['best'] == i])}"
        for i in range(len(WEEKDAYS)) if any(r["best"] == i for r in read.values())
    ]
    losing = [
        (r["means"][i], f"{t} on {WEEKDAYS[i]}s ({_money(r['means'][i])} a session)")
        for t, r in read.items() for i in range(len(WEEKDAYS)) if r["means"][i] < -LOSING_USD
    ]
    clear = [t for t, r in read.items() if r["chance"] < SIGNIFICANT]
    nearest = min(read, key=lambda t: read[t]["chance"])
    same = [t for t, r in read.items() if r["first"] == r["second"]]
    lines = [
        "**No weekday is best for every instrument.** The most profitable day a session: "
        f"{'; '.join(best_on)}." if len(best_on) > 1 else
        f"**{WEEKDAYS[next(iter(read.values()))['best']]} is the best weekday for every "
        "instrument.**",
        "",
        f"- **Days that lost more than \\${LOSING_USD:.0f} a session on average:** "
        + (f"{_and([text for _, text in sorted(losing)])}." if losing else "none."),
        f"- **All instruments together:** {WEEKDAYS[overall['best']]} is the best day "
        f"({_money(overall['means'][overall['best']])} a session) and "
        f"{WEEKDAYS[overall['worst']]} the weakest "
        f"({_money(overall['means'][overall['worst']])}). Chance alone makes a gap that wide "
        f"{overall['chance']:.0f}% of the time.",
        (f"- **Too few sessions to skip or favour a day.** No instrument's gap between its best "
         f"and worst weekday is wider than chance makes 5% of the time; the nearest is {nearest} "
         f"({read[nearest]['chance']:.0f}%)." if not clear else
         f"- **Wider than chance makes 5% of the time:** the gap between the best and worst "
         f"weekday of {_and(clear)}. Out of {len(read)} instruments tested, one can pass by luck.")
        + " The best weekday stayed the best in both halves of the weeks for "
        + (f"{len(same)} of {len(read)} instruments ({_and(same)})." if same else
           f"none of the {len(read)} instruments."),
    ]
    return "\n".join(lines)


def method(series, frame: pd.DataFrame, compared: "list[dict]", unset: "list[str]") -> str:
    days = sorted(frame.day.unique())
    gap = _gap(days)
    full = frame.groupby("ticker").day.agg(["min", "max", "nunique"])
    short = [
        f"{t} {_day(r['min'])} – {_day(r['max'])}, {r['nunique']} sessions"
        for t, r in full.iterrows() if r["nunique"] < len(days)
    ]
    left = Counter(date.fromisoformat(d).weekday() for s in series for d in s.left_out)
    kinds = Counter(k for s in series for found in s.left_out.values() for k in found)
    blind = Counter(d for s in series for d in s.no_forecast if d not in s.left_out)
    per_day = Counter(date.fromisoformat(d).weekday() for d in days)
    lines = [
        f"- **Sessions:** {len(days)} from {_span(days)}: "
        + ", ".join(f"{per_day[i]} {WEEKDAYS[i]}s" for i in range(len(WEEKDAYS))) + "."
        + (f" No data is stored for {_day(gap[0])} – {_day(gap[1])}." if gap else "")
        + (f" Shorter: {'; '.join(short)}." if short else ""),
        "- **Profit:** each configuration trades its own account of "
        f"\\${series[0].starting_cash:,.0f}, after fees. An instrument is the average of its "
        "models, not their sum.",
        "- **Configurations were tuned on part of these sessions,** so the size of the profits "
        "flatters them. The weekday played no part in the tuning.",
    ]
    if left:
        lines.append(
            f"- **Sessions sat out count as \\$0:** {sum(left.values())} of {len(frame)}, by the "
            "configurations' own days-off rules ("
            + ", ".join(ml_summary.event_label(k) for k, _ in kinds.most_common()) + "). "
            f"{_and([f'{left[i]} on {WEEKDAYS[i]}s' for i, _ in left.most_common()])}."
        )
    if blind:
        lines.append("- **No forecast, so no trade:** " + "; ".join(
            f"{count} configurations on {date.fromisoformat(d):%A} {_day(d)}"
            for d, count in sorted(blind.items())) + ". Counted as \\$0.")
    if compared:
        widest = max(abs(c["run_profit"] - c["profit"]) for c in compared)
        lines.append(
            f"- **Checked against SimLab:** {len({c['run'] for c in compared})} stored runs of "
            f"exactly these configurations, {len(compared)} sessions, part from the profits here "
            f"by at most \\${widest:,.0f} a session. Orchestra runs are left out: their pairs share "
            "one account."
        )
    if unset:
        lines.append("- **Not included, no current configuration set:** " + ", ".join(unset) + ".")
    return "\n".join(lines)


# --- the record ----------------------------------------------------------------


def build(series, compared: "list[dict]", unset: "list[str]") -> dict:
    frame = frame_of(series)
    instruments = by_instrument(frame)
    tickers = order(instruments)
    whole = everything(instruments)
    read = {t: reading(instruments[instruments.ticker == t]) for t in tickers}
    overall = reading(whole)
    pairs = pairs_in_order(frame, tickers)
    starts = [i for i, (t, _) in enumerate(pairs) if i and t != pairs[i - 1][0]]
    return {
        "id": ANALYSIS_ID, "name": NAME,
        "about": f"{len(tickers)} instruments · {len(series)} current configurations · "
                 f"{_span(sorted(frame.day.unique()))}",
        "summary": summary(read, overall),
        "blocks": [
            figure_block(
                heatmap([*((t, instruments[instruments.ticker == t]) for t in tickers),
                         (EVERYTHING, whole)], ruled=[len(tickers)]),
                "Average profit a session, by instrument (\\$)",
                "An instrument with several models is the average of their current "
                "configurations. Best instrument first.",
            ),
            figure_block(
                heatmap([(f"{t} · {_model(m)}", frame[(frame.ticker == t) & (frame.model == m)])
                         for t, m in pairs], ruled=starts),
                "Average profit a session, by current configuration (\\$)",
                "Colour runs on this figure's own scale, wider than the one above.",
            ),
            figure_block(
                spread_figure(instruments, tickers),
                "The sessions behind the averages (\\$)",
                "Each dot is one session. Every instrument has its own scale.",
            ),
            table_block(
                trust_table({**read, EVERYTHING: overall}),
                "How far to trust a weekday",
                "*Gap by chance*: how often a gap this wide between the best and worst "
                f"weekday appears when each week's profits are shuffled over its days "
                f"({SHUFFLES:,} times). Under {SIGNIFICANT:.0f}% would be worth a second look. "
                "The halves are the first and second half of the instrument's weeks.",
                {"Average ($)": _SIGNED_USD, "Without top session ($)": _SIGNED_USD,
                 "Worst average ($)": _SIGNED_USD, "Gap by chance (%)": "%.0f"},
            ),
            table_block(
                pair_table(frame, tickers), "Total profit, by current configuration",
                "Totals over all sessions, each configuration on its own account.",
                {**{f"{d} ($)": _SIGNED_USD for d in SHORT}, "Total ($)": _SIGNED_USD},
            ),
            text_block(method(series, frame, compared, unset), "What is counted"),
        ],
    }


def main() -> int:
    bases = ml_summary.stored_bases()
    found = ml_summary.base_series(tuning.list_jobs(), bases)
    series = [s for s in found if s.tuned]
    missing = base_replays.pending(series, sim_data.list_datasets(), bases)
    compared = run_gaps(series, bases, results.list_runs())
    problems = checks(series, bases, missing, compared)
    if problems:
        print("Not saved:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    held = {(s.model_key, s.ticker) for s in series}
    unset = [f"{ticker} {_model(key)}" for key, ticker in
             sorted(ml_summary.registry_pairs(), key=lambda p: (p[1], p[0]))
             if (key, ticker) not in held]
    path = save(build(series, compared, unset))
    print(f"{len(series)} configurations, {len(compared)} sessions checked against SimLab's runs")
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
