"""Custom analysis "HighLow Chain on AAPL" (2026-12-25).

The chain `highlow_chain` strung three FinNotebooks forecasts together --
HighLow2's of the whole session at 9:35, then HighLow_1h's and HighLow_4h's of
what is left of the window, re-made every five minutes -- and was removed on
2026-12-25. AAPL was its only instrument. This record keeps what it showed: how
it traded, what the later forecasts changed against HighLow2 alone, which
forecast its trades were opened on, its tuning job and grid, its current
configuration beside AAPL's other models, and every session it traded.

    python -m simlab.analyses.highlow_chain

Built on the day of the removal, while the chain could still be replayed. The
grid and the current configuration are read off the stored tuning job and base
replays, the other models' numbers are the ones ML Lab's Insights shows, and
each configuration is replayed once more on HighLow2 alone (the same settings,
its 9:35 forecast kept all session). Before saving, the builder replays the
chain's own current and starting configurations too and checks that they make
the stored trades, session by session (profits to within `FEE_DRIFT` a sale),
checks its session sums against ML Lab's totals, and checks that every model
compared covers the same sessions. If any check fails, nothing is saved.

The model, the job, the current configuration and the base replays it reads
were removed once the record was saved, so it cannot run again: it stays as the
account of how each number was made. The record itself is complete without it.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime

import pandas as pd
import plotly.graph_objects as go

from agent_stonks import apple_models, base_configs
from agent_stonks.config import PALETTE
from agent_stonks.market_hours import MARKET_TZ

from ml_lab import base_replays, tuning
from . import figure_block, save, table_block, text_block
# The house style and the arithmetic of the two hybrids' reports, which read
# the same kind of job, base replays and Insights numbers.
from .highlow2_goodmoments import (
    _day, _escape, _gap, _layout, _span, job_days, metrics, mismatches, profitable, sessions_of,
)
from .highlow_goodmoments import (
    STARTING_CASH, Current, _count, _pct, _usd, current_configurations, grid_frame,
    models_table, replayed, running_figure, swept, threshold_figure, total,
)

MODEL_KEY = "highlow_chain"
TICKER = "AAPL"
ANALYSIS_ID = "highlow-chain-aapl"
NAME = "HighLow Chain on AAPL"
ADDED, REMOVED = "2026-11-04", "2026-12-25"
JOB_ID = "20261104-232043-59f704"
# `fit_through` / `data.fit_through` in all three bundles.
FITTED_THROUGH = "2026-09-04"
# The job's cells were scored on dearer fees than a replay is charged now: the
# same fills part by $0.3 – $0.8 a sale, and the chain can sell in two parts.
FEE_DRIFT = 1.0
AXES = ("buy_k", "sell_k", "stop_gain_fraction", "momentum_confirmation_bars")
AXIS_TEXT = {
    "buy_k": "Buy level, × predicted range under the predicted high",
    "sell_k": "Sell level, × predicted range under the predicted high",
    "stop_gain_fraction": "Stop under the fill, × the gain from buy to sell level",
    "momentum_confirmation_bars": "Bars of momentum that have to confirm (0 = off)",
}
_USD = "%,.0f"
_SIGNED_USD = "%+,.0f"
# The hours each forecast stands, in minutes after 9:30.
HOURS = (
    ("HighLow2 (to 10:29)", 0, 60),
    ("HighLow_1h (10:30 – 13:29)", 60, 240),
    ("HighLow_4h (from 13:30)", 240, 390),
)
EXITS = {  # a sell's reasoning opens with its exit
    "Target": "sell level", "Stop loss": "stop", "Breach exit": "breach",
    "Session ends": "close",
}


def label(overrides: dict) -> str:
    """buy / sell / stop / bars."""
    return (f"{overrides['buy_k']:.2f} / {overrides['sell_k']:.2f} / "
            f"{overrides['stop_gain_fraction']:g} / {overrides['momentum_confirmation_bars']:g}")


def axis_overrides(config: dict) -> dict:
    """A configuration's place on the job's grid."""
    return {name: config[name] for name in AXES}


# --- replays, with their round trips -----------------------------------------


def trips_of(fills: "list[dict]", cash: float) -> "list[dict]":
    """Each round trip of a replay's fills: when its first buy filled, what it
    made (fees in) and the exit that closed it."""
    out, opened, before = [], None, cash
    for fill in fills:
        if opened is None and fill["action"] == "buy":
            opened, start = str(fill["ts"]), before
        before = float(fill["cash_after"])
        if opened is not None and float(fill["position_after"] or 0.0) <= 0.0:
            why = str(fill.get("reasoning") or "")
            out.append({"opened": opened, "profit": round(before - start, 2),
                        "exit": next((v for k, v in EXITS.items() if why.startswith(k)), "other")})
            opened = None
    return out


# The two lines the trader logs when a window model makes no forecast.
_NO_WINDOW = re.compile(r"HighLow Chain makes no HighLow_1h|HighLow_[14]h could not forecast at")


def _evaluate(task: tuple) -> dict:
    """`tuning.evaluate`, keeping the round trips and the sessions the window
    models could not forecast."""
    from agent_stonks.apple_trader import config_signature
    from simlab import runner  # noqa: F401 -- loads .env: the forecasts read Alpaca
    from simlab.engine import SimulationConfig, SimulationEngine
    from simlab.market import SimMarket

    dataset, record = task
    config = tuning.make_config(record, {})
    days = [date.fromisoformat(d) for d in dataset["days"]]
    sim = SimulationConfig(
        personality=tuning.APPLE_TRADER_KEY, provider=tuning.RULE_PROVIDER,
        model=config_signature(config), api_key="", symbols=[config.ticker], days=days,
        starting_cash=STARTING_CASH, rule_config=asdict(config), feed=dataset["feed"],
        quiet_read=True,
    )
    result = SimulationEngine(SimMarket([config.ticker], days, dataset["feed"]), sim).run()
    fills = [d for d in result.decisions if d.get("status") == "filled"]
    silent = {datetime.fromisoformat(str(e["ts"])).astimezone(MARKET_TZ).date().isoformat():
              str(e["text"]) for e in result.agent_log if _NO_WINDOW.search(str(e.get("text", "")))}
    return {"overrides": {}, **tuning.score(result, days), "trips": trips_of(fills, STARTING_CASH),
            "no_windows": silent}


def on_highlow2(config: dict) -> dict:
    """The same settings with HighLow2's 9:35 forecast kept all session."""
    return {**config, "model_key": apple_models.HIGHLOW2_KEY}


@dataclass
class Replay:
    daily: dict
    counts: dict
    trips: "list[dict]"
    no_forecast: "list[str]"
    no_windows: "dict[str, str]"

    def without(self, days: "set[str]") -> "Replay":
        """The replay with `days` sat out: flat, and none of their trades."""
        return Replay({d: 0.0 if d in days else p for d, p in self.daily.items()},
                      {d: c for d, c in self.counts.items() if d not in days},
                      [t for t in self.trips if session_of(t["opened"]) not in days],
                      self.no_forecast, self.no_windows)


def gathered(cells: "list[dict]") -> Replay:
    out = Replay({}, {}, [], [], {})
    for cell in cells:
        out.daily.update({d: float(p) for d, p in cell["daily"].items()})
        out.counts.update(cell["day_counts"])
        out.trips += cell["trips"]
        out.no_forecast += cell["no_forecast_days"]
        out.no_windows.update(cell["no_windows"])
    return out


def parted(mine: tuple, stored: tuple) -> "list[str]":
    """The sessions two replays of one configuration traded differently on:
    other fills, or profits further apart than fees explain. Wins are not
    compared: a trade that made $0.31 lost a cent on the job's fees."""
    def fills(replay, day):
        c = replay[1].get(day) or {}
        return tuple(c.get(k) or 0 for k in ("buys", "sells", "round_trips"))

    return sorted(
        d for d in set(mine[0]) | set(stored[0])
        if fills(mine, d) != fills(stored, d)
        or abs(mine[0].get(d, 0.0) - stored[0].get(d, 0.0))
        > max(0.01, FEE_DRIFT * fills(mine, d)[1])
    )


# --- numbers -----------------------------------------------------------------


def session_of(stamp: str) -> str:
    return datetime.fromisoformat(stamp).astimezone(MARKET_TZ).date().isoformat()


def forecast_at(stamp: str, whole_day: "set[str]") -> str:
    """The forecast that stood when a trade opened at `stamp`. On `whole_day`
    sessions the window models made none, so HighLow2's stood to the close."""
    at = datetime.fromisoformat(stamp).astimezone(MARKET_TZ)
    minute = at.hour * 60 + at.minute - (9 * 60 + 30)
    if at.date().isoformat() in whole_day:
        return HOURS[0][0]
    return next(name for name, first, end in HOURS if first <= minute < end)


def hours_table(chain: Replay, alone: Replay, picked: str) -> pd.DataFrame:
    """Round trips by the forecast standing when they opened, against the ones
    HighLow2 alone opened in the same hours."""
    whole_day = set(chain.no_windows)
    rows = []
    for name, *_ in HOURS:
        mine = [t for t in chain.trips if forecast_at(t["opened"], whole_day) == name]
        its = [t for t in alone.trips if forecast_at(t["opened"], whole_day) == name]
        rows.append({
            "Opened on": name, "Round trips": len(mine),
            "Won": sum(t["profit"] > 0 for t in mine),
            "Stopped out": sum(t["exit"] == "stop" for t in mine),
            "Profit ($)": sum(t["profit"] for t in mine),
            f"Since {_day(picked)} ($)": sum(t["profit"] for t in mine
                                            if session_of(t["opened"]) > picked),
            "HighLow2 alone, round trips": len(its),
            "HighLow2 alone ($)": sum(t["profit"] for t in its),
        })
    return pd.DataFrame(rows)


def windows_table(rows: "list[tuple[str, dict, dict, dict, dict]]", picked: str) -> pd.DataFrame:
    out = []
    for name, chained, chained_counts, alone, alone_counts in rows:
        a, b = metrics(chained, chained_counts), metrics(alone, alone_counts)
        out.append({
            "Configuration": name, "Sessions": a["sessions"],
            "HighLow Chain ($)": a["profit"], "Round trips": a["round_trips"],
            "HighLow2 alone ($)": b["profit"], "Round trips alone": b["round_trips"],
            "The later forecasts' effect ($)": a["profit"] - b["profit"],
            f"Effect since {_day(picked)} ($)":
                total(chained, after=picked) - total(alone, after=picked),
        })
    return pd.DataFrame(out)


def job_table(job: dict) -> pd.DataFrame:
    best, start = tuning.bests(job), tuning.summed_baseline(job)
    win, count = profitable(job)
    return pd.DataFrame([{
        "Job": job["job_id"], "Created": str(job["created_at"])[:10],
        "Sessions": len(job_days(job)), "Combinations profitable": f"{win:,} of {count:,}",
        "Starting configuration": label(axis_overrides(job["spec"]["base"])),
        "Starting profit ($)": start["profit"],
        "Best by profit": label(best["profit"]["overrides"]),
        "Best profit ($)": best["profit"]["profit"],
        "Best by Sharpe": label(best["sharpe"]["overrides"]),
        "Best Sharpe": tuning.sharpe(best["sharpe"]),
    }])


def axes_table(job: dict, current: dict) -> pd.DataFrame:
    best = tuning.bests(job)["profit"]["overrides"]
    return pd.DataFrame([{
        "Axis": a["name"], "What it sets": AXIS_TEXT[a["name"]], "Values swept": swept(a["values"]),
        "Current configuration": f"{current[a['name']]:g}", "Best by profit": f"{best[a['name']]:g}",
    } for a in job["spec"]["axes"]])


def sessions_table(current: Current, alone: Replay, no_rule: Replay) -> pd.DataFrame:
    """Every session the current configuration traded, or would have on
    HighLow2 alone or without the negative-gamma rule."""
    def traded(counts, day):
        return bool((counts.get(day) or {}).get("buys"))

    days = [d for d in sorted(current.daily) if traded(current.counts, d)
            or traded(alone.counts, d) or traded(no_rule.counts, d)]
    return pd.DataFrame([{
        "Session": d,
        "Profit ($)": current.daily[d] if traded(current.counts, d) else None,
        "Round trips": (current.counts.get(d) or {}).get("round_trips") or None,
        "Won": current.counts[d].get("wins") if traded(current.counts, d) else None,
        "HighLow2 alone ($)": alone.daily[d] if traded(alone.counts, d) else None,
        "Without the negative-gamma rule ($)": no_rule.daily[d] if traded(no_rule.counts, d) else None,
    } for d in days])


# --- figures -----------------------------------------------------------------


def grid_heatmap(frame: pd.DataFrame, current: dict) -> go.Figure:
    """Profit of every buy × sell distance at the current stop and confirmation."""
    at = frame[(frame.stop_gain_fraction == current["stop_gain_fraction"])
               & (frame.momentum_confirmation_bars == current["momentum_confirmation_bars"])]
    grid = (at.assign(profit=at.before + at.after)
            .pivot(index="buy_k", columns="sell_k", values="profit"))
    xs, ys = [f"{v:.2f}" for v in grid.columns], [f"{v:.2f}" for v in grid.index]
    text = [["" if pd.isna(v) else "0.0" if abs(v) < 50 else
             f"{'+' if v >= 0 else '−'}{abs(v) / 1000:.1f}" for v in row] for row in grid.values]
    fig = go.Figure(go.Heatmap(
        z=[[None if pd.isna(v) else v for v in row] for row in grid.values], x=xs, y=ys, text=text,
        texttemplate="%{text}", colorscale="RdYlGn", zmid=0, showscale=False, xgap=2, ygap=2,
        hovertemplate="Buy %{y} · sell %{x}<br>%{z:$,.0f}<extra></extra>",
    ))
    i = ys.index(f"{current['buy_k']:.2f}")
    j = xs.index(f"{current['sell_k']:.2f}")
    fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                  line=dict(color=PALETTE["accent"], width=3))
    fig.update_xaxes(title="Sell distance under the predicted high (× predicted range)",
                     type="category", showgrid=False)
    fig.update_yaxes(title="Buy distance (× predicted range)", type="category",
                     autorange="reversed", showgrid=False)
    _layout(fig, 460)
    fig.update_layout(showlegend=False)
    return fig


# --- the record --------------------------------------------------------------


@dataclass
class Findings:
    """Everything the record says, computed and checked."""

    job: dict
    entry: dict
    models: "dict[str, Current]"
    chain: Replay          # the current configuration, special days sat out
    alone: Replay          # the same on HighLow2 alone
    # (name, the chain's daily and counts, HighLow2 alone's)
    versus: "list[tuple[str, dict, dict, dict, dict]]"
    no_rule: Replay        # the current configuration without the negative-gamma rule
    special_days: float    # what the sessions it sits out would have made

    @property
    def current(self) -> Current:
        return self.models[MODEL_KEY]


def gather() -> Findings:
    """Read, replay and check everything the record needs."""
    job, entry = tuning.get_job(JOB_ID), base_configs.entry(MODEL_KEY, TICKER)
    if job is None or entry is None:
        raise ValueError("the job or the current configuration is not in the store")
    spec = job["spec"]
    models = current_configurations(TICKER)
    current = models[MODEL_KEY]
    cell, days = axis_overrides(entry["config"]), sorted(current.daily)
    best = tuning.bests(job)

    wrong = []
    if tuning.missing_replays(job) or [a["name"] for a in spec["axes"]] != list(AXES):
        wrong.append(f"job {JOB_ID} is not a whole {AXES} grid")
    for overrides in (None, cell, best["profit"]["overrides"], best["sharpe"]["overrides"]):
        wrong += mismatches(job, overrides, label)
    if spec["base"].get("no_buy_down_negative_gamma") \
            or not entry["config"]["no_buy_down_negative_gamma"]:
        wrong.append("the negative-gamma rule is not what sets the current configuration "
                     "apart from its cell")
    short = sorted(k for k, v in models.items() if sorted(v.daily) != days)
    if short:
        wrong.append(f"{short} do not cover the chain's sessions")

    # The stored replays trade the special days the configuration sits out
    # (`base_replays`), so the ones made here do too, and both are read flat there.
    weeks = base_replays.datasets(current.config)
    whole = json.loads(json.dumps(asdict(replace(current.config, skip_events=()))))
    rows: "dict[str, tuple[list[str], dict | None]]" = {
        label(axis_overrides(spec["base"])): (["Job's start"], None)}
    for by in ("profit", "sharpe"):
        o = best[by]["overrides"]
        rows.setdefault(label(o), ([], o))[0].append(f"Best {by.replace('sharpe', 'Sharpe')}")
    # Both sides of every comparison are replayed here, on one fee schedule.
    asked = {"current": (whole, weeks), "current alone": (on_highlow2(whole), weeks),
             "no rule": ({**whole, "no_buy_down_negative_gamma": False}, weeks)}
    for text, (_, o) in rows.items():
        config = {**spec["base"], **(o or {})}
        asked[text] = (config, spec["datasets"])
        asked[f"{text} alone"] = (on_highlow2(config), spec["datasets"])
    made = {name: gathered(cells)
            for name, cells in replayed(ANALYSIS_ID, asked, _evaluate).items()}
    kept = ({d: p for w in weeks for d, p in w["cell"]["daily"].items()},
            {d: c for w in weeks for d, c in w["cell"]["day_counts"].items()})
    shared = set(job_days(job))
    checked = [("current", kept), ("no rule", sessions_of(job, cell)),
               *((text, sessions_of(job, o)) for text, (_, o) in rows.items())]
    for name, stored in checked:
        mine = made[name]
        if name == "no rule":  # the job stops a week before the base replays
            mine = mine.without(set(mine.daily) - shared)
            mine.daily = {d: p for d, p in mine.daily.items() if d in shared}
        apart = parted((mine.daily, mine.counts), stored)
        if apart:
            wrong.append(f"the {name} configuration replays differently on {apart}")
    for name, m in made.items():
        if m.no_forecast:
            wrong.append(f"{name} had no 9:35 forecast on {m.no_forecast}")
        if abs(sum(t["profit"] for t in m.trips) - sum(m.daily.values())) > 1.0:
            wrong.append(f"{name}'s round trips do not add up to its sessions")
    if wrong:
        raise ValueError("; ".join(wrong))

    left = current.left_out
    chain, alone = made["current"].without(left), made["current alone"].without(left)
    versus = [(f"Current · {label(cell)}", current.daily, current.counts,
               alone.daily, alone.counts)]
    for text, (names, o) in rows.items():
        mine, its = made[text], made[f"{text} alone"]
        versus.append((f"{', '.join(names)} · {text}", mine.daily, mine.counts,
                       its.daily, its.counts))
    return Findings(job, entry, models, chain, alone, versus, made["no rule"].without(left),
                    sum(kept[0][d] for d in left))


def how_it_traded(f: Findings) -> str:
    config = f.entry["config"]
    gain = config["buy_k"] - config["sell_k"]
    return f"""\
- **Three forecasts of the high and low**, each used for its own hours: HighLow2's of the whole \
session, made at 9:35; from 10:30, HighLow_1h's of the high and low from now to 13:30; from 13:30, \
HighLow_4h's from now to the close. The last two are made again every five minutes, and each new \
one replaces the range. A half day has no later forecasts, so HighLow2's stands.
- **Everything else is the day-range strategy** HighLow2 also trades, with the levels hung off \
whichever forecast is the latest.
- **Buy**: a limit order at the predicted high minus {config['buy_k']:g} × the predicted range, \
sized at {config['position_pct']:g}% of cash.
- **Sell**: at the predicted high minus {config['sell_k']:g} × the range; at a stop \
{config['stop_gain_fraction']:g} × the gain between the two levels under the fill \
({config['stop_gain_fraction'] * gain:.2f} × the range); when a bar trades through the predicted \
high; or {config['flatten_before_close_min']} minutes before the close.
- **Between forecasts**, a breach of the range extends it (Brownian rule, width kept).
- **Stand-down**: a trade that makes less than {config['min_win_k']:g} × the range a share ends \
the day's buying.
- **Days off**: the day after earnings, CPI and jobs-report days.
- **No buy on a down, negative-gamma day** (price below the open and net gamma below zero), \
switched on in every stored configuration on 2026-12-07. The tuning job was set up without it."""


def _of(part: int, whole: int) -> str:
    return f"all {whole}" if part == whole else f"{part} of {whole}"


def _effect(value: float) -> str:
    return f"{'added' if value >= 0 else 'cost'} ${abs(value):,.0f}"


def summary_lines(f: Findings) -> "list[str]":
    current, job, cell = f.current, f.job, axis_overrides(f.entry["config"])
    picked, days = current.set_on, sorted(current.daily)
    since = [d for d in days if d > picked]
    traded = [d for d in days if (current.counts.get(d) or {}).get("buys")]
    m = metrics(current.daily, current.counts)
    frame = grid_frame(job, picked)
    after_n = sum(1 for d in job_days(job) if d > picked)
    win, count = profitable(job)
    before_win, after_win = int((frame.before > 0).sum()), int((frame.after > 0).sum())
    best = tuning.bests(job)["profit"]
    shared = set(job_days(job))
    unruled = total(f.no_rule.daily)
    rule = m["profit"] - unruled
    alone = total(f.alone.daily)
    alone_since = total(f.alone.daily, after=picked)
    hours = hours_table(f.chain, f.alone, picked)
    rest = sorted(((apple_models.get(k).label.replace(" model", ""), total(c.daily), c.set_on)
                   for k, c in f.models.items() if k != MODEL_KEY), key=lambda r: -r[1])
    ahead = sum(r[1] > m["profit"] for r in rest)
    later = sum(r[2] > picked for r in rest)
    grid_effect = [total(v[1]) - total(v[3]) for v in f.versus[1:]]
    return [
        "**HighLow Chain** traded HighLow2's day-range forecast on AAPL and, from 10:30, replaced "
        "it every five minutes with one of two later models' forecasts of what was left of the "
        f"window. Added {ADDED}, removed on {REMOVED}. It was only ever simulated: no saved live "
        "session ran it.",
        "",
        f"- **Current configuration** (buy / sell / stop / confirmation bars {label(cell)}, picked "
        f"{_day(picked)}): **{_usd(m['profit'])} over {m['sessions']} sessions** ({_span(days)}, "
        f"${STARTING_CASH:,.0f}), Sharpe {m['sharpe']:.1f}, from "
        f"{_count(m['round_trips'], 'round trip')} ({m['wins']} won) on "
        f"{_count(len(traded), 'session')}.",
        f"- **Since it was picked** it made {_usd(total(current.daily, after=picked))} in "
        f"{len(since)} sessions; the {len(days) - len(since)} sessions to the pick made "
        f"{_usd(total(current.daily, through=picked))}.",
        f"- **The later forecasts** {_effect(m['profit'] - alone)} at these settings: HighLow2's "
        f"9:35 forecast kept all session made {_usd(alone)}, and {_usd(alone_since)} since the pick. But these settings "
        "were picked with the later forecasts on. At the job's starting settings they "
        f"{_effect(grid_effect[0])}, and at its best ones, also picked with them on, they "
        f"{_effect(grid_effect[-1])}.",
        "- **By the forecast a trade opened on**: "
        + "; ".join(f"{r['Opened on']} {_usd(r['Profit ($)'])} from "
                    f"{_count(r['Round trips'], 'round trip')}" for _, r in hours.iterrows())
        + ".",
        f"- **The grid**: {win:,} of the job's {count:,} combinations ({_pct(win, count)}) made "
        f"money over its {len(shared)} sessions: {_pct(before_win, count)} on the "
        f"{len(shared) - after_n} to the pick, {_pct(after_win, count)} on the {after_n} after it. "
        f"The best ({label(best['overrides'])}) made {_usd(best['profit'])}, picked on all of them.",
        "- **The negative-gamma rule** "
        + (f"{_effect(rule)}: without it the same settings "
           f"made {_usd(unruled)}." if f.no_rule.counts != f.chain.counts else "changed no trade.")
        + f" Sitting out special days {'cost' if f.special_days > 0 else 'saved'} "
        f"${abs(f.special_days):,.0f}.",
        f"- **Against AAPL's other models**, each at its own current configuration on the same "
        f"sessions, {_of(ahead, len(rest))} made more: "
        f"{', '.join(f'{n} {_usd(p)}' for n, p, _ in rest)}. {_of(later, len(rest)).capitalize()} "
        "were picked later than this one, with more of these sessions in view.",
    ]


def caveats(f: Findings) -> str:
    current, days = f.current, sorted(f.current.daily)
    gap = _gap(days)
    silent = sorted(f.chain.no_windows)
    return "\n".join([
        f"- **In-sample**: the current configuration was picked on {_day(current.set_on)} on the "
        "sessions to 30 October, and the grid's best rows on every session they are scored on. "
        f"All three models were fitted on sessions through {_day(FITTED_THROUGH)}, before the "
        "first one here.",
        "- **Tape**: SimLab's `live` feed (SIP minute bars once 15 minutes old, IEX for the newest "
        f"15), the tape the live app trades on. Each week starts on ${STARTING_CASH:,.0f}. The job "
        "trades every special day.",
        f"- **Sessions**: {_span(days)}."
        + (f" {_day(gap[0])} – {_day(gap[1])} are not simulated." if gap else "")
        + (f" The later models made no forecast on {', '.join(map(_day, silent))}, so HighLow2's "
           "stood all session." if silent else ""),
        f"- **HighLow2 alone**: the same settings replayed on HighLow2 on {REMOVED}. They are not "
        "HighLow2's own current configuration, which is in the table of AAPL's other models. The "
        f"job's own cells were scored on slightly dearer fees, under ${FEE_DRIFT:.0f} a sale apart; "
        "the comparisons replay both sides on today's, so their profits are a little above the "
        "job's.",
        "- **Other models**: ML Lab Insights' numbers, special days a configuration sits out "
        "counted as flat. *Set on* is when each configuration was stored. Models with no stored "
        "configuration are left out.",
        "- **Sharpe** is ML Lab's: mean profit a session over its standard deviation, every "
        "session counted, × √252. Max drawdown is the largest fall of the running total.",
        f"- **Source data**: tuning job {JOB_ID}, the current configuration and its base replays, "
        f"deleted after this report was saved on {REMOVED}. HighLow2 still runs on AAPL.",
    ])


def build(f: Findings) -> dict:
    current, job, cell = f.current, f.job, axis_overrides(f.entry["config"])
    picked, days = current.set_on, sorted(current.daily)
    frame = grid_frame(job, picked).dropna(subset=["before"])
    after_n = sum(1 for d in job_days(job) if d > picked)
    since = f"Since {_day(picked)} ($)"
    money = {"Profit ($)": _SIGNED_USD}
    lines = [("Current configuration", current.daily),
             ("HighLow2 alone, same settings", f.alone.daily),
             ("Without the negative-gamma rule", f.no_rule.daily)]
    blocks = [
        text_block(_escape(how_it_traded(f)), "How it traded"),
        table_block(
            models_table(f.models, picked, MODEL_KEY), "Against AAPL's other models",
            _escape(f"{len(days)} sessions, {_span(days)}, each model at its own current "
                    "configuration. One picked later than this one had more of these sessions in "
                    "view (*Set on*)."),
            {**money, since: _SIGNED_USD, "Sharpe": "%.2f", "Round trips": "%d",
             "Win rate": "%.0f%%", "Days traded": "%d", "Worst day ($)": _SIGNED_USD,
             "Max drawdown ($)": _USD},
        ),
        table_block(
            windows_table(f.versus, picked), "What the later forecasts changed",
            "The same settings with the forecast re-made from 10:30 and with HighLow2's 9:35 "
            "forecast kept all session. Settings read buy / sell / stop / confirmation bars. The "
            "job's rows trade special days and are without the negative-gamma rule.",
            {"Sessions": "%d", "HighLow Chain ($)": _SIGNED_USD, "Round trips": "%d",
             "HighLow2 alone ($)": _SIGNED_USD, "Round trips alone": "%d",
             "The later forecasts' effect ($)": _SIGNED_USD,
             f"Effect since {_day(picked)} ($)": _SIGNED_USD},
        ),
        table_block(
            hours_table(f.chain, f.alone, picked), "Which forecast its trades opened on",
            "The current configuration's round trips by the forecast standing at the first buy, "
            "beside those the same settings opened on HighLow2 alone in the same hours. A trade "
            "still open when a new forecast came was closed on that one's levels.",
            {"Round trips": "%d", "Won": "%d", "Stopped out": "%d", **money, since: _SIGNED_USD,
             "HighLow2 alone, round trips": "%d", "HighLow2 alone ($)": _SIGNED_USD},
        ),
        figure_block(
            running_figure(lines, days, picked), "Running profit and each session's",
        ),
        table_block(
            sessions_table(current, f.alone, f.no_rule), "Every session with a trade",
            "*None*: no trade that session under those settings. The other sessions had no trade "
            "under any of the three.",
            {**money, "Round trips": "%d", "Won": "%d", "HighLow2 alone ($)": _SIGNED_USD,
             "Without the negative-gamma rule ($)": _SIGNED_USD},
        ),
        table_block(
            job_table(job), "Tuning job",
            "Settings read buy / sell / stop / confirmation bars. The current configuration is a "
            f"cell of this job, set on {_day(picked)}.",
            {"Sessions": "%d", "Starting profit ($)": _SIGNED_USD,
             "Best profit ($)": _SIGNED_USD, "Best Sharpe": "%.2f"},
        ),
        table_block(axes_table(job, cell), "Tuning grid",
                    "A sell level at or under the buy level is no strategy, so those "
                    "combinations are left out."),
        figure_block(
            grid_heatmap(frame, cell),
            _escape(f"Profit of every buy × sell distance at stop {cell['stop_gain_fraction']:g}, "
                    f"{cell['momentum_confirmation_bars']} confirmation bars ($ thousands)"),
            _escape(f"{len(job_days(job))} sessions, special days traded, without the "
                    "negative-gamma rule. Framed: the current configuration's cell "
                    f"({_usd(tuning.summed_cell(job, cell)['profit'])})."),
        ),
        figure_block(
            threshold_figure(frame, cell["buy_k"], picked, after_n, "buy_k",
                             "Buy distance (× predicted range under the predicted high)", "Buy"),
            "Buy distance: before the pick and after it",
            "The median over every sell distance, stop and confirmation period at each buy "
            "distance.",
        ),
        text_block(_escape(caveats(f)), "Sources and caveats"),
    ]
    return {
        "id": ANALYSIS_ID, "name": NAME,
        "about": f"{TICKER} · {MODEL_KEY} (removed {REMOVED}) · {len(days)} sessions, "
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
