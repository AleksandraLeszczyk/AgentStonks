"""ML Lab Streamlit UI: insights / models / tuning / drift / datasets.

Run with ``streamlit run ml_main.py``. The models' side of what used to be one
app with SimLab: which settings each model should trade on (Tuning), what its
current configuration has made lately (Insights), and whether it is still as
accurate as when it was trained (Drift). It replays through SimLab's engine on
SimLab's datasets, and starts no experiments: agents are simulated in SimLab
(``simlab.app``). What both apps draw is in ``simlab.shared_ui``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
from datetime import date, datetime, timedelta
from itertools import combinations
from typing import Callable

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from agent_stonks import (
    apple_models,
    apple_trader_ui,
    base_configs,
    event_days,
    model_overlays,
    orchestra_defaults,
)
from agent_stonks.agent_notes import agent_note, agent_note_style
from agent_stonks.apple_trader import (
    APPLE_TRADER_KEY,
    base_error,
    base_record,
    default_config,
)
from agent_stonks.charts import _rgba
from agent_stonks.config import MODEL_OVERLAY_COLORS, PALETTE
from agent_stonks.market_hours import MARKET_TZ
from agent_stonks.model_catalogue_ui import model_catalogue_panel
from agent_stonks.orchestra import all_pairs as orchestra_all_pairs
from agent_stonks.orchestra import default_pairs as default_orchestra_pairs
from agent_stonks.orchestra import racer_label
from simlab import data as sim_data
from simlab import results as sim_results
from simlab import session_context as sim_session
from simlab.market import SimMarket
from simlab.rule_agents import rule_agent
from simlab.shared_ui import (
    chart_layout,
    draw_tab,
    load_runs,
    refresh_tab_keep,
    render_apple_params,
    render_datasets_tab,
    repair_incomplete_store,
    stored_runs,
)

from . import base_replays
from . import drift as sim_drift
from . import job_descriptions
from . import ml_summary
from . import special_days as sim_special
from . import tuning as sim_tuning



_apple_model_label = apple_trader_ui.model_label


# ---------------------------------------------------------------------------
# Tab — drift
# ---------------------------------------------------------------------------

_DRIFT_GROUP_LABELS = {sim_drift.DAY: "Day", sim_drift.WEEK: "Week"}
# One colour per instrument, assigned from the chosen list rather than per
# chart, so a symbol keeps its colour all the way down the tab and the eye can
# follow it from one model's chart into the next.
_DRIFT_SERIES_COLORS = (
    PALETTE["accent"], PALETTE["orange"], PALETTE["up"],
    "#c084fc", "#f472b6", "#facc15",
)
# What one press of Update covered: the tape, the instruments, and the stored
# bars behind them. Any of the three changing would make the numbers on screen
# stale, and recomputing them means loading PyTorch and LightGBM -- so the tab
# asks for the button again rather than doing that on a rerun nobody asked for.
_DRIFT_SCOPE_KEY = "drift_scope"
_DRIFT_UPDATED_KEY = "drift_updated_at"
# Above this many sessions in one series, the dots go and the line stays --
# `intraday_vol` is scored on the whole daily history, which is years of it.
_DRIFT_MARKER_LIMIT = 60


@st.cache_data(show_spinner=False)
def _drift_result(model_key: str, ticker: str, feed: str, signature: tuple) -> dict:
    """One model's per-session metrics on one instrument's stored tape.

    Keyed on the stored bars and the saved model file (`drift.signature`), so a
    new download or a retrain recomputes and nothing else does -- which is what
    makes Update cheap the second time: the pairs where neither has moved come
    straight back out. Scoring loads the model, PyTorch for the day-range
    bundle, which is why the tab computes on request rather than whenever
    ML Lab reruns.
    """
    return sim_drift.MODELS[model_key].evaluate(ticker, feed)


def _drift_color(ticker: str, tickers: "list[str]") -> str:
    index = tickers.index(ticker) if ticker in tickers else 0
    return _DRIFT_SERIES_COLORS[index % len(_DRIFT_SERIES_COLORS)]


def _drift_scope(feed: str, symbols: "list[str]") -> tuple:
    """Everything an update would be computed from, as one comparable value.

    The saved model files are in it as well as the stored bars, so retraining a
    bundle marks the tab stale on its own -- the case the old single-model view
    needed an explicit "Recompute" button for.
    """
    return (feed, tuple(symbols), tuple(
        sim_drift.signature(model_key, ticker, feed)
        for model_key, ticker in sim_drift.pairs(feed, symbols)
    ))


def _drift_update(feed: str, symbols: "list[str]") -> None:
    """Score every model on every chosen instrument, with the progress visible.

    Every pair goes through `_drift_result`, so this is one cache fill rather
    than a separate code path -- a pair already scored on unchanged bars costs
    a dictionary lookup, and only the new work shows on the bar.
    """
    todo = sim_drift.pairs(feed, symbols)
    progress = st.progress(0.0, text="Scoring…")
    for done, (model_key, ticker) in enumerate(todo):
        model = sim_drift.MODELS[model_key]
        progress.progress(done / len(todo), text=f"{model.label} · {ticker}")
        _drift_result(model_key, ticker, feed, sim_drift.signature(model_key, ticker, feed))
    progress.empty()
    st.session_state[_DRIFT_SCOPE_KEY] = _drift_scope(feed, symbols)
    st.session_state[_DRIFT_UPDATED_KEY] = datetime.now().strftime("%H:%M:%S")


def _drift_scoreboard(feed: str, symbols: "list[str]") -> "list[dict]":
    """Every (model, instrument) pair, with its rows, its cutoffs and its notes.

    Read out of the cache Update filled, so this runs on every rerun of the tab
    without rescoring anything.
    """
    board = []
    for model_key, ticker in sim_drift.pairs(feed, symbols):
        model = sim_drift.MODELS[model_key]
        result = _drift_result(
            model_key, ticker, feed, sim_drift.signature(model_key, ticker, feed)
        )
        training = model.training(ticker)
        board.append({
            "model": model,
            "ticker": ticker,
            "rows": result.get("rows") or [],
            "notes": result.get("notes") or [],
            "cutoffs": training.get("cutoffs") or [],
            "references": training.get("references") or [],
        })
    return board


def _drift_signed(metric, value: "float | None") -> str:
    """A change in a metric's own units, always with its sign."""
    return "—" if value is None else metric.fmt.replace("%", "%+", 1) % value


def _drift_verdict(metric, test) -> str:
    """One test as a sentence: whether it moved, which way, and by how much.

    "Worse" rather than "up" wherever the metric has a good direction, because
    up is bad for an error and good for a correlation and nobody should have to
    remember which column they are in. A bias has no good direction -- only
    zero is -- so it only ever *changed*.
    """
    if test.p is None:
        return f"Not tested — {test.note}"
    if not test.significant:
        return f"No significant change (p {test.p:.2f})"
    worse = sim_drift.worsened(metric, test.statistic)
    headline = {True: "Worse", False: "Better", None: "Changed"}[worse]
    moved = "rising" if test.statistic > 0 else "falling"
    effect = (
        f", {_drift_signed(metric, test.effect)} {test.effect_label}"
        if test.effect is not None else ""
    )
    return f"{headline} — {moved}{effect} (p {test.p:.3f})"


def _drift_row(entry: dict, metric) -> dict:
    """One (model, instrument) pair as a table row, for one metric.

    The two means share a cell as `inside → after`, which is the comparison
    anyone reads them for and costs one column instead of three; where a store
    sits entirely on one side of a cutoff -- which two of the three models do --
    the empty half says so at a glance.
    """
    assessment = sim_drift.assess(entry["rows"], metric, entry["cutoffs"])
    inside, after = assessment["parts"]["inside"], assessment["parts"]["after"]

    def mean(part: dict) -> str:
        return metric.fmt % part["mean"] if part["n"] else "—"

    return {
        # Without the project in brackets: the section below says which model
        # this is at length, and here it costs the column its readable width.
        "Model": entry["model"].label.split(" (")[0],
        "Instrument": entry["ticker"],
        "Metric": metric.name,
        "Sessions": assessment["n"],
        "In training → after": f"{mean(inside)} → {mean(after)}",
        "Trend over time": _drift_verdict(metric, assessment["trend"]),
        "Across the cutoff": _drift_verdict(metric, assessment["split"]),
    }


def _drift_table(rows: "list[dict]", drop: "tuple[str, ...]" = ()) -> None:
    """The scoreboard, with the two verdict columns given the room to be read.

    Widths set rather than left to the grid: the verdicts are sentences and the
    numbers are four characters, and the browser's guess gives them equal thirds
    and truncates the only two columns anyone opened the tab for.
    """
    text = st.column_config.TextColumn
    st.dataframe(
        pd.DataFrame([{k: v for k, v in r.items() if k not in drop} for r in rows]),
        hide_index=True, width="stretch", column_config={
            "Model": text("Model", width="medium"),
            "Instrument": text("Instrument", width="small"),
            "Metric": text("Metric", width="medium"),
            "Sessions": st.column_config.NumberColumn("Sessions", width="small"),
            "In training → after": text(
                "In training → after", width="medium",
                help="The metric's mean on the sessions the model saw in training and on "
                     "the ones after its last cutoff. One side empty means the whole "
                     "store falls on the other.",
            ),
            "Trend over time": text(
                "Trend over time", width="large",
                help="Mann–Kendall on the per-session values: is the metric going "
                     "anywhere over the whole scored stretch?",
            ),
            "Across the cutoff": text(
                "Across the cutoff", width="large",
                help="Mann–Whitney U on the sessions after the model's last training "
                     "cutoff against the ones inside it: is it worse where it is blind?",
            ),
        },
    )


def render_drift_tab() -> None:
    agent_note(
        "How every saved model's accuracy moves over time on the sessions the datasets "
        "hold, session by session or week by week, against the dates its training data "
        "ended. Each session is scored the way a live run would have seen it — daily "
        "history strictly before the day, that day's opening print and minutes — and "
        "compared with what the day actually did. A model is only really being tested to "
        "the right of its last cutoff."
    )

    col_feed, col_symbols, col_group = st.columns([1, 3, 1], vertical_alignment="bottom")
    feed = col_feed.selectbox(
        "Tape", list(sim_data.FEEDS), key="drift_feed",
        help="Which stored bars to score on. The same day on two tapes is two sets of bars.",
    )
    stored = sim_drift.stored_symbols(feed)
    if not stored:
        st.info(
            f"Nothing stored on the `{feed}` tape. Download a dataset in the Datasets tab."
        )
        return
    symbols = col_symbols.multiselect(
        "Instruments", stored, default=sim_drift.default_symbols(feed),
        key=f"drift_symbols_{feed}",
        help="Every model is scored on every instrument it exists for. The default is the "
             "symbols a per-instrument model was actually fitted for; the open-profile "
             "pack transfers, so it can be scored on any of them.",
    )
    by = col_group.segmented_control(
        "Group by", list(_DRIFT_GROUP_LABELS), format_func=_DRIFT_GROUP_LABELS.get,
        default=sim_drift.DAY, key="drift_group",
    ) or sim_drift.DAY
    if not symbols:
        st.info("Choose at least one instrument.")
        return

    todo = sim_drift.pairs(feed, symbols)
    scope = _drift_scope(feed, symbols)
    current = st.session_state.get(_DRIFT_SCOPE_KEY) == scope
    col_button, col_status = st.columns([1, 4], vertical_alignment="bottom")
    if col_button.button(
        "Update", type="primary" if not current else "secondary",
        icon=":material/refresh:", key="drift_update", width="stretch",
        help="Score every model on every chosen instrument. Pairs whose stored bars have "
             "not changed and whose model file has not been retrained come back out of "
             "the cache.",
    ):
        _drift_update(feed, symbols)
        st.rerun()
    if not current:
        col_status.caption(
            f":material/info: {len(todo)} model–instrument pair"
            f"{'s' if len(todo) != 1 else ''} to score across {len(sim_drift.MODELS)} models"
            + (
                " — the stored bars or a model file have changed since the last update."
                if st.session_state.get(_DRIFT_SCOPE_KEY) is not None
                else ". Scoring loads the models, so it runs when asked."
            )
        )
        return
    col_status.caption(
        f":material/check_circle: Updated at {st.session_state.get(_DRIFT_UPDATED_KEY, '—')} · "
        f"{len(todo)} model–instrument pair{'s' if len(todo) != 1 else ''} · cached until the "
        "stored bars or a model file change"
    )

    board = _drift_scoreboard(feed, symbols)
    st.markdown("#### Overview")
    agent_note(
        "Each model by the one number the Models tab grades it on, measured again on "
        "the stored sessions. Two rank tests on the per-session values ask whether it has "
        "actually moved: a Mann–Kendall trend over the whole stretch, and a Mann–Whitney U "
        "either side of the model's last training cutoff. Significant means p < "
        f"{sim_drift.ALPHA:g}. The metrics are **not comparable across rows** — a MAE as "
        "a share of ADR and an EMD in bps answer different questions."
    )
    scored = [
        _drift_row(entry, entry["model"].headline_metric)
        for entry in board if entry["rows"]
    ]
    if scored:
        _drift_table(scored)
    else:
        st.warning(
            f"Nothing on the `{feed}` tape could be scored. Each model says why in its "
            "section below — usually a missing model file or a missing dependency."
        )

    for model_key, model in sim_drift.MODELS.items():
        entries = [e for e in board if e["model"].key == model_key]
        st.markdown(f"#### {model.label}")
        agent_note(model.summary)
        agent_note(f":material/neurology: On the Models tab — {model.catalogue_metric}")
        if not entries:
            # Headed and explained rather than dropped: a model quietly missing
            # from the tab reads as a model that has nothing wrong with it.
            st.info(
                f"None of the chosen instruments has a {model.label} model"
                + (f" — it exists for {', '.join(model.tickers)}." if model.tickers else ".")
            )
            continue
        metrics = {m.key: m for m in model.metrics}
        metric = metrics[st.selectbox(
            "Metric", list(metrics), format_func=lambda k: metrics[k].label,
            key=f"drift_metric_{model_key}",
        )]
        if metric.help:
            agent_note(metric.help)
        charted = [e for e in entries if any(r.get(metric.key) is not None for r in e["rows"])]
        if not charted:
            st.warning(
                f"No stored session on `{feed}` could be scored for this metric."
                + ("".join(f" {n}" for e in entries for n in e["notes"]))
            )
            continue
        st.plotly_chart(
            _drift_chart(charted, metric, by, symbols),
            key=f"drift_chart_{model_key}_{metric.key}_{by}_{feed}",
        )
        _drift_references(charted, metric)
        if metric.key != model.headline:
            _drift_table([_drift_row(e, metric) for e in charted], drop=("Model",))
        with st.expander(f"{model.label} — session detail"):
            _drift_detail(charted, metric, by)


def _drift_references(entries: "list[dict]", metric) -> None:
    """What the model's own evaluation said, in the metric's units.

    The chart draws these as dotted lines and the line cannot carry the
    sentence explaining what window the number came off, which is the part that
    decides whether it is a fair thing to be measured against.
    """
    # Grouped on the label and the sentence, not on the value: each ticker's
    # day-range bundle was graded on its own test window, so three references
    # differ only in their number and repeating the sentence three times is how
    # a useful caption becomes an unread one.
    seen: "dict[tuple, list]" = {}
    for entry in entries:
        for ref in (r for r in entry["references"] if r.metric == metric.key):
            seen.setdefault((ref.label, ref.note), []).append((entry["ticker"], ref.value))
    if not seen:
        return
    parts = []
    for (label, note), found in seen.items():
        shared = len({value for _, value in found}) == 1 and len(found) == len(entries)
        values = (
            metric.fmt % found[0][1] if shared
            else ", ".join(f"{ticker} {metric.fmt % value}" for ticker, value in found)
        )
        parts.append(f"**{label}** {values}" + (f" — {note}" if note else ""))
    st.caption(":material/flag: " + " · ".join(parts))


def _drift_detail(entries: "list[dict]", metric, by: str) -> None:
    """Per-instrument: what was scored, what could not be, and the period means."""
    for entry in entries:
        st.markdown(f"**{entry['ticker']}**")
        for note in entry["notes"]:
            st.caption(f":material/info: {note}")
        if entry["cutoffs"]:
            st.caption(" · ".join(
                f"**{c.label}** {c.date}" + (f" — {c.note}" if c.note else "")
                for c in sorted(entry["cutoffs"], key=lambda c: c.date)
            ))
        groups = sim_drift.aggregate(entry["rows"], metric.key, by)
        number = st.column_config.NumberColumn
        st.dataframe(
            pd.DataFrame([{
                "period": g["label"],
                "sessions": g["n"],
                "mean": g["mean"],
                "min": g["min"],
                "max": g["max"],
                "data": (
                    "in training" if sim_drift.in_training(g["end"], entry["cutoffs"])
                    else "after cutoff"
                ),
            } for g in groups]),
            hide_index=True, width="stretch", column_config={
                "period": _DRIFT_GROUP_LABELS[by],
                "sessions": "Sessions",
                "mean": number(f"Mean {metric.unit}".strip(), format=metric.fmt),
                "min": number("Min", format=metric.fmt),
                "max": number("Max", format=metric.fmt),
                "data": "Data",
            },
        )


def _drift_chart(entries: "list[dict]", metric, by: str, tickers: "list[str]") -> go.Figure:
    """One model's metric over time, one instrument per colour.

    A chart per model rather than one for everything: within a model the
    instruments share units and are worth reading against each other, and across
    models they are a MAE as a share of ADR and an EMD in bps on the same axis,
    which would be a chart that lies.

    Two things the single-instrument version did not have to think about.
    Instruments that stopped learning on the same day -- which is every one of
    them for the two models fitted on a shared window -- get *one* cutoff line
    naming them all, because three dashed lines on the same date and three
    labels in the same place read as neither. And the training stretch is shaded
    only when there is one instrument on the chart, since overlapping
    rectangles shade nothing in particular.
    """
    fig = go.Figure()
    single = len(entries) == 1
    dates: "list[str]" = []
    # Both collected rather than drawn in the loop, and both keyed on the thing
    # itself: the open-profile pack is one model graded once, so three
    # instruments carry the same two reference numbers and the same cutoff, and
    # drawing them per instrument means six lines where there are two facts.
    marks: "dict[str, dict]" = {}          # cutoff date -> instruments, label
    refs: "dict[tuple, dict]" = {}         # (label, value) -> instruments
    for entry in entries:
        ticker, colour = entry["ticker"], _drift_color(entry["ticker"], tickers)
        rows = sorted(
            (r for r in entry["rows"] if r.get(metric.key) is not None),
            key=lambda r: r["date"],
        )
        own = [r["date"] for r in rows]
        dates += own
        weekly = by == sim_drift.WEEK
        # Three years of daily bars with a dot on every one of them is a
        # hairball, and the dots carry nothing the line does not.
        crowded = len(own) > _DRIFT_MARKER_LIMIT
        fig.add_trace(go.Scatter(
            x=own, y=[r[metric.key] for r in rows],
            mode="markers" if weekly else ("lines" if crowded else "lines+markers"),
            name=f"{ticker} · session" if weekly else ticker, legendgroup=ticker,
            opacity=0.3 if weekly else (0.75 if crowded else 1.0),
            marker=dict(size=4 if crowded else 6, color=colour),
            line=dict(color=colour, width=1.0 if crowded else 1.5),
            hovertemplate=(
                f"<b>{ticker}</b> %{{x|%a %d %b %Y}}<br>{metric.label}: "
                f"%{{y:{metric.hover}}}<extra></extra>"
            ),
        ))
        if weekly:
            groups = sim_drift.aggregate(rows, metric.key, by)
            fig.add_trace(go.Scatter(
                x=[g["start"] for g in groups], y=[g["mean"] for g in groups],
                mode="lines+markers", name=f"{ticker} · weekly mean", legendgroup=ticker,
                marker=dict(size=8, color=colour), line=dict(color=colour, width=2.5),
                customdata=[[g["label"], g["n"]] for g in groups],
                hovertemplate=(
                    f"<b>{ticker}</b> %{{customdata[0]}}<br>{metric.label}: "
                    f"%{{y:{metric.hover}}}<br>%{{customdata[1]}} sessions<extra></extra>"
                ),
            ))
        for ref in (r for r in entry["references"] if r.metric == metric.key):
            key = (ref.label, round(ref.value, 9))
            refs.setdefault(key, {"value": ref.value, "label": ref.label, "tickers": []})
            refs[key]["tickers"].append(ticker)
        cutoffs = sorted(entry["cutoffs"], key=lambda c: c.date)
        if single and cutoffs and own:
            fig.add_shape(
                type="rect", xref="x", yref="paper", y0=0, y1=1, line_width=0,
                x0=min([*own, cutoffs[0].date]), x1=cutoffs[-1].date,
                fillcolor="rgba(148,163,184,0.10)", layer="below",
            )
        for cutoff in (cutoffs if single else cutoffs[-1:]):
            mark = marks.setdefault(cutoff.date, {"tickers": [], "label": cutoff.label})
            mark["tickers"].append(ticker)
    first = min(dates)
    for i, (day, mark) in enumerate(sorted(marks.items())):
        named = mark["tickers"]
        colour = (
            _drift_color(named[0], tickers) if not single and len(named) == 1
            else PALETTE["down"]
        )
        fig.add_shape(
            type="line", xref="x", yref="paper", x0=day, x1=day, y0=0, y1=1,
            line=dict(color=colour, dash="dash", width=1.5),
        )
        fig.add_annotation(
            xref="x", yref="paper", x=day, y=1.0 - 0.07 * i, showarrow=False,
            # A cutoff before the first scored session sits on the left edge,
            # where a right-anchored label runs off the chart. Hang it off the
            # inside of its line instead.
            xanchor="left" if day <= first else "right",
            yanchor="top", font=dict(color=colour, size=11),
            text=(
                f" {mark['label']} {day} " if single
                else f" {', '.join(named)} trained through {day} "
            ),
        )
    for i, ref in enumerate(sorted(refs.values(), key=lambda r: r["value"])):
        named = ref["tickers"]
        shared = single or len(named) == len(entries)
        colour = (
            PALETTE["muted"] if len(named) > 1 and not single
            else _drift_color(named[0], tickers)
        )
        fig.add_hline(y=ref["value"], line=dict(color=colour, dash="dot", width=1.5))
        fig.add_annotation(
            # Staggered leftwards rather than all at x=1: two references within
            # a rounding error of each other land on the same pixel otherwise,
            # and a model graded against a baseline always has two.
            xref="paper", x=1.0 - 0.15 * i, y=ref["value"], showarrow=False,
            xanchor="right", yanchor="bottom", font=dict(color=colour, size=11),
            text=(ref["label"] if shared else f"{', '.join(named)} · {ref['label']}")
                 + " " + metric.fmt % ref["value"],
        )
    # Fitted to what is drawn: autorange pads a date axis by weeks, which put an
    # empty month in front of the first cutoff.
    pad = timedelta(days=3)
    fig.update_xaxes(
        type="date", rangebreaks=[dict(bounds=["sat", "mon"])],
        range=[
            (date.fromisoformat(min([*dates, *marks])) - pad).isoformat(),
            (date.fromisoformat(max(dates)) + pad).isoformat(),
        ],
    )
    fig.update_yaxes(title=f"{metric.label} {metric.unit}".strip())
    fig.update_layout(title=(
        f"{entries[0]['ticker']} · " if single else ""
    ) + f"{metric.label} by {_DRIFT_GROUP_LABELS[by].lower()}")
    return chart_layout(fig, height=440)


# ---------------------------------------------------------------------------
# Tab — tuning
# ---------------------------------------------------------------------------

_TUNE_PREFIX = "tune"
# The New tuning job form filled from a past job ("Fill new job form" on its
# results): {"count", "job_id", "label", "spec"}, spec None once "Start from
# the current configuration" is clicked. Every widget key of the form ends with
# the count (`_tuning_form_suffix`), so each fill draws fresh widgets, which
# open on the job's values -- widgets already drawn would keep what they hold.
_TUNE_FORM_FROM = "tune_form_from"


def _tuning_form_suffix() -> str:
    found = st.session_state.get(_TUNE_FORM_FROM)
    return f"_from{found['count']}" if found else ""


def _tuning_fill_form(job_id: str, label: str, spec: "dict | None") -> None:
    """on_click of "Fill new job form" (and, with no spec, of "Start from the
    current configuration"): the form opens on `spec` on this run."""
    count = int((st.session_state.get(_TUNE_FORM_FROM) or {}).get("count", 0)) + 1
    st.session_state[_TUNE_FORM_FROM] = {
        "count": count, "job_id": job_id, "label": label, "spec": spec,
    }
    if spec is not None:
        st.toast(
            "The New tuning job form at the top of the tab is filled from this job.",
            icon=":material/edit_note:",
        )


def _tuning_fill_refusal(spec: dict) -> "str | None":
    """Why the form cannot open on a job's configuration, or None if it can:
    the same configurations "Set as current configuration" refuses -- a rule
    kept only so old records replay has no knob, and the form would carry it
    into the new job unseen."""
    try:
        return base_error(sim_tuning.make_config(spec["base"], {}))
    except (KeyError, TypeError, ValueError) as exc:
        return f"Its configuration does not decode ({exc})."


def _tuning_fill_spec(spec: dict) -> dict:
    """What "Fill new job form" fills: the job as submitted, a merged one over
    its newest ranges (`tuning.merge_jobs`) -- the union of its ranges is
    mostly combinations none of its jobs swept, and the form would sweep them."""
    if not spec.get("grids"):
        return spec
    return {**{k: v for k, v in spec.items() if k != "grids"}, "axes": spec["grids"][-1]}


def _tuning_ranges_text(axes: list[dict]) -> str:
    """One grid's ranges, "Buy 0.30–0.85 × Sell 0.05–0.45"."""
    parts = []
    for axis in axes:
        ticks = [sim_tuning.axis_tick(axis["name"], v) for v in axis["values"]]
        shown = (
            "/".join(ticks) if axis["name"] in sim_tuning.CHOICES or len(ticks) < 3
            else f"{ticks[0]}–{ticks[-1]}"
        )
        parts.append(f"{_tuning_param_label(axis['name'])} {shown}")
    return " × ".join(parts)


def _tuning_merged_note(job: dict) -> str:
    """A merged job's caption: what it was merged from (`tuning.merge_jobs`)."""
    spec = job["spec"]
    ranges = "; ".join(_tuning_ranges_text(g) for g in spec.get("grids") or [spec["axes"]])
    others = ", ".join(f"`{m['job_id']}`" for m in job["merged"])
    return (
        f":material/merge: Merged with {others} — the same configuration, datasets and "
        f"cash over other ranges: {ranges}."
    )


def _tuning_filled_range(name: str, values: "list | None") -> tuple:
    """A past job's values of one numeric axis as from/to/step, inside what the
    boxes take; the axis's default range without them."""
    tunable = sim_tuning.TUNABLES[name]
    if not values:
        return tunable.default_range
    ordered = sorted(values)
    step = round(ordered[1] - ordered[0], 6) if len(ordered) > 1 else tunable.default_range[2]

    def inside(value: float) -> float:
        return min(max(value, tunable.minimum), tunable.maximum)

    return inside(ordered[0]), inside(ordered[-1]), min(max(step, tunable.step), tunable.maximum)


def _tuning_param_label(name: str) -> str:
    """An axis's name without its unit, for tables, titles and captions."""
    return sim_tuning.axis_title(name)


def _tuning_value(name: str, value) -> str:
    """One value on an axis: a formatted number, or a rule under its own name."""
    return sim_tuning.value_label(name, value)


def _tuning_values_text(values: "dict | None") -> str:
    """One cell's settings, for the selection's caption and chart title.

    In the chart's tick form rather than the form's: both of the places this
    appears sit next to a heatmap axis or a `config_signature`, and a cell that
    the grid calls `brownian` and the table calls "Brownian extension,
    volatility implied by ADR" reads as two different things.
    """
    if not values:
        return "—"
    return ", ".join(
        f"{_tuning_param_label(n)} {sim_tuning.axis_tick(n, v)}" for n, v in values.items()
    )


def _tuning_metric_text(metric: str, value) -> str:
    if value is None:
        return ""
    if metric in ("profit", "per_session", "worst_day"):
        return f"{value:+,.0f}"
    if metric == "return_pct":
        return f"{value:+.2f}%"
    return f"{value:g}"


# Settings a derived grid can differ by that are not numbers, in the short
# form `config_signature` writes them as — `breach=brownian`, `contain` —
# since that is what they are called everywhere else in this app.
_SHORT_FIELD_LABELS = {
    "breach_update": "breach",
    "breach_hold_bars": "held bars",
    "breach_hold_k": "held past",
    "breach_reach_k": "reach",
    "breach_decay": "decay",
    "breach_rearm": "rearm",
    "next2h_only": "skip buy level",
    "level_unit": "unit",
    "contain_range": "contain",
    "breach_exit": "breach exit",
    "take_trigger": "take on",
}


def _field_text(name: str, value) -> str:
    """One configuration field as `label value`, compactly enough for a label."""
    if name in sim_tuning.TUNABLES:
        return f"{_tuning_param_label(name)} {_tuning_value(name, value)}"
    return f"{_SHORT_FIELD_LABELS.get(name, name)} {value}"


def _derived_discriminators(jobs: list[dict]) -> dict[str, str]:
    """For each derived grid, the shared settings that tell it from its look-alikes.

    Several grids over the same instrument, axes and dataset are common and
    read identically otherwise — the run store holds one momentum sweep per
    breach policy, say. What separates them is a setting none of them sweeps,
    so it appears nowhere else in the label; this diffs the base configurations
    within each look-alike group and names only the fields that actually move.

    The base configurations are diffed rather than their signatures because a
    signature omits a setting that is switched off, and "off" is exactly the
    variant that would otherwise have nothing to show.
    """
    groups: dict[tuple, list[dict]] = {}
    for job in jobs:
        if not sim_tuning.is_derived(job):
            continue
        spec = job["spec"]
        key = (
            spec["base"]["ticker"],
            tuple(a["name"] for a in spec["axes"]),
            tuple(sim_tuning.dataset_names(spec)),
        )
        groups.setdefault(key, []).append(job)
    text: dict[str, str] = {}
    for group in groups.values():
        if len(group) < 2:
            continue
        axes = {a["name"] for a in group[0]["spec"]["axes"]}
        moving = [
            name
            for name in group[0]["spec"]["base"]
            if name not in axes
            and len({json.dumps(j["spec"]["base"].get(name), default=str) for j in group}) > 1
        ]
        for job in group:
            text[job["job_id"]] = ", ".join(
                _field_text(name, job["spec"]["base"].get(name)) for name in moving
            )
    return text


_TUNE_COST_KEY = "tune_cost_bps"


def _tuning_cost_bps() -> float:
    """The Tuning tab's spread and slippage, in basis points a side: as set
    under **Tuning results**, or what it starts at until that is drawn."""
    value = st.session_state.get(_TUNE_COST_KEY)
    return sim_tuning.COST_BPS if value is None else float(value)


def _render_tuning_cost() -> float:
    """The setting everything on the tab is read after (2026-12-29, the
    user's): a replay fills at the bar's close and pays only Alpaca's fees, so
    the spread and slippage come out of its stored profits here
    (`tuning.with_trading_cost`), with nothing replayed."""
    column, _ = st.columns([1, 2])
    column.number_input(
        "Spread and slippage (bp per side)", min_value=0.0, max_value=50.0,
        value=sim_tuning.COST_BPS, step=0.5, format="%.1f", key=_TUNE_COST_KEY,
        help="Taken out of every buy and every sell, in basis points of its value: 1 bp is "
        "\\$1 on \\$10,000. Replays fill at the bar's closing price and pay only Alpaca's "
        "fees (about 0.1 bp), so this is what crossing the spread and the price moving "
        "under the order would cost on top. It changes the profits, returns, Sharpe "
        "ratios, heatmaps and best options on this tab and replays nothing: the trades "
        "stay the same, and win rates stay as replayed. 0 shows the results as replayed, "
        "which is what Insights and SimLab show. The starting value is an assumption, not "
        "a measured spread.",
    )
    return _tuning_cost_bps()


def _tuning_headline_parts(job: dict, markdown: bool) -> list[str]:
    """The numbers in a job's name: what the options table under it opens on
    (`tuning.headline`) -- the special sessions its switches leave out sat out,
    the same best-profit and best-Sharpe combinations, which need not be one.
    It follows those switches, as it does every dataset swept and the spread
    and slippage set above them (`_render_tuning_cost`). Not the
    breach-day ones: no configuration can trade only those sessions, so a
    profit over them is a way to read the job and not what it made."""
    read = sim_tuning.headline(job, _tuning_days_out(job), _tuning_cost_bps())
    cell = read["profit"]
    if cell is None:
        return []
    rate = sim_tuning.win_rate(cell)
    daily = sim_tuning.daily_profit(cell)
    ratio = sim_tuning.sharpe(read["sharpe"])
    # Escaped in markdown, where a bare "$" opens a formula.
    dollar = "\\$" if markdown else "$"
    parts = [
        f"win {rate:.0f}%" if rate is not None else "win —",
        f"{'−' if daily < 0 else '+'}{dollar}{abs(daily):,.2f}/day",
        "best Sharpe " + (
            "—" if ratio is None else f"{'−' if ratio < 0 else ''}{abs(ratio):.2f}"
        ),
    ]
    # A grid no job swept says how much of it is filled after its ranges.
    if read["swept"] < read["combos"] and not sim_tuning.is_derived(job):
        parts.append(f"only {read['swept']:,} of {read['combos']:,} combinations swept")
    return parts


def _markdown_text(text: str) -> str:
    """Text somebody else wrote, as it reads: nothing in it is markdown."""
    return re.sub(r"([\\`*_{}\[\]()#~$:<>|])", r"\\\1", text)


def _tuning_about(job: dict, described: "dict[str, str]") -> str:
    """What a job is about, in its name: what it does differently from the
    first job of its pair where the pair has several (`described`,
    `job_descriptions.descriptions`) -- those mostly sweep the same parameters,
    and read as one job by them -- else the parameters it sweeps."""
    return described.get(job["job_id"]) or " × ".join(
        _tuning_param_label(a["name"]) for a in job["spec"]["axes"]
    )


def _tuning_job_order(job: dict) -> tuple:
    """Jobs by instrument and model, a pair's in the order they started -- so
    the first is the one the others are described against."""
    base = job["spec"]["base"]
    return (
        base["ticker"].casefold(), _apple_model_label(base.get("model_key", "")).casefold(),
        sim_tuning.is_derived(job), job.get("created_at") or "",
    )


def _tuning_job_label(
    job: dict, markdown: bool = True, detail: str = "",
    described: "dict[str, str] | None" = None,
) -> str:
    """One job as a line: the instrument, the win rate and the profit a session
    of its best-profit combination and the best Sharpe ratio any combination
    has (`_tuning_headline_parts`), the model in its colour, what the job is
    about (`_tuning_about`) and when it started."""
    spec = job["spec"]
    about = _tuning_about(job, described or {})
    ticker = spec["base"]["ticker"]
    # The model is part of what a grid is about -- the same levels mean
    # different prices under the day-range and the high/low forecast -- and the
    # picker otherwise shows two jobs of one ticker as the same line.
    model = _apple_model_label(spec["base"].get("model_key", ""))
    if markdown:
        ticker, about = f"**{ticker}**", _markdown_text(about)
        color = _ml_model_text_color(spec["base"].get("model_key", ""))
        model = f':color[{model}]{{foreground="{color}"}}'
    head = " · ".join([ticker, *_tuning_headline_parts(job, markdown), model, about])
    started = (job.get("created_at") or "")[:16].replace("T", " ")
    # No dataset names: a job's datasets change as they are added and dropped,
    # and the results below list them anyway.
    if sim_tuning.is_derived(job):
        filled = len(job["cells"].get(sim_tuning.dataset_names(spec)[0]) or ())
        total = len(sim_tuning.grid(spec["axes"]))
        route = f"{filled}/{total} cells from stored runs"
        return " · ".join(
            part for part in (head, route, detail, f"newest run {started} UTC") if part
        )
    return f"{head} · {started} UTC"


def render_tuning_tab() -> None:
    agent_note(
        "Sweep a grid of Apple Trader's parameters over one or more datasets — a heatmap "
        "per dataset, then their sum — and see where the current configuration sits and "
        "which combinations made the most, the steadiest and the most often. Every cell "
        "is a full replay through the same engine and trader as "
        "SimLab's Simulate — market fills, the managed exit, the flatten — so a cell's number is "
        "what a Simulate run of that configuration would show, less the spread and slippage "
        "set under Tuning results, which no replay pays. A square shows its profit "
        "a session, every session counted, traded or not, and under it (±) the standard "
        "deviation of its sessions' profits. A finished job takes a "
        "new dataset (a new week, say) with the same settings, and datasets can be "
        "dropped again — or added to every job at once under **Sweep missing datasets**."
    )
    _render_tuning_jobs()
    submitted = sim_tuning.list_jobs()
    # Jobs that are one grid in several ranges, finished before a worker
    # merged its own as it finished (`tuning.merge_jobs`; nothing while a job
    # or a sweep runs).
    merges = sim_tuning.merge_jobs(submitted)
    for merge in merges:
        st.toast(
            f"Merged {', '.join(merge['merged'])} into {merge['into']}: the same "
            "configuration over other ranges.",
            icon=":material/merge:",
        )
    if merges:
        submitted = sim_tuning.list_jobs()
    if job_descriptions.write_missing(submitted):
        st.fragment(run_every=1.0)(_await_job_descriptions)()
    # Keyed by the fill, so a fill opens the form even if it was collapsed.
    with st.expander(
        "New tuning job", icon=":material/tune:",
        expanded=not submitted or _TUNE_FORM_FROM in st.session_state,
        key=f"tune_new_job{_tuning_form_suffix()}",
    ):
        _render_tuning_form()
    # Drawn only while open: costing the plan scores every job's grid against
    # the run store, a couple of seconds over twenty jobs.
    sweep = st.expander(
        "Sweep missing datasets", icon=":material/playlist_add:",
        key="tune_sweep_missing", on_change="rerun",
    )
    with sweep:
        if sweep.open:
            _render_tuning_sweep(submitted)
    # Derived grids are offered beside the submitted jobs rather than in their
    # own section: they answer the same question in the same shape, and the
    # useful comparison is between a grid somebody swept and a grid the store
    # already held -- which is hard to make across two lists.
    jobs = submitted + _derived_jobs(sim_results.store_signature())
    if jobs:
        st.divider()
        _render_tuning_results(jobs)


def _await_job_descriptions() -> None:
    """Draws the tab again once the lines a job is named by are written."""
    if not job_descriptions.writing():
        st.rerun()


@st.cache_data(show_spinner=False)
def _derived_jobs(signature: tuple) -> list[dict]:
    # `signature` is the cache key and is deliberately unused -- see `load_runs`.
    # Cached because assembling these scores every run that lands on a grid, and
    # the tab re-renders on every widget touch.
    return sim_tuning.derived_jobs(load_runs(signature))


def _render_tuning_jobs() -> None:
    # Refreshes itself while a job or a sweep runs, like the experiment
    # pipeline, and renders statically once nothing is running. A sweep counts
    # on its own: between two of its jobs nothing else is running.
    running = sorted(
        j["job_id"] for j in sim_tuning.list_jobs() if j["status"] == sim_tuning.RUNNING
    )
    auto_refresh = bool(running) or sim_tuning.sweep_active(sim_tuning.get_sweep())
    # A full run draws the results below from the store as it is now, so only
    # the card's own reruns need to spot a job that finished. The tab is not
    # drawn while hidden (`draw_tab`): ids left from when it was last open
    # would read as a finish and draw the whole tab twice on reopening.
    st.session_state["tune_running_ids"] = running
    st.fragment(run_every=3.0 if auto_refresh else None)(
        lambda: _render_tuning_jobs_body(auto_refresh)
    )()


def _render_tuning_jobs_body(auto_refresh: bool) -> None:
    jobs = sim_tuning.list_jobs()
    active = [j for j in jobs if j["status"] == sim_tuning.RUNNING]
    queue = sim_tuning.get_sweep()
    sweeping = sim_tuning.sweep_active(queue)
    running = sorted(j["job_id"] for j in active)
    before = st.session_state.get("tune_running_ids")
    st.session_state["tune_running_ids"] = running
    if auto_refresh and not active and not sweeping:
        st.rerun()  # the last job just finished -- redraw its results below
    if before is not None and set(before) - set(running):
        st.rerun()  # one of several, or one of a sweep's, finished -- likewise
    if not active and not sweeping:
        return
    st.markdown("##### :material/grid_on: Running")
    described = job_descriptions.descriptions(jobs)
    if sweeping:
        _render_tuning_sweep_card(
            queue, {j["job_id"]: _tuning_short_label(j, described) for j in jobs}, active,
        )
    current = sim_tuning.sweep_current(queue)
    for job in sorted(active, key=_tuning_job_order):
        with st.container(border=True):
            st.markdown(_tuning_job_label(job, described=described))
            done = int(job["progress"]["done"])
            total = max(int(job["progress"]["total"]), 1)
            reused = int(job["progress"].get("reused") or 0)
            st.progress(
                min(done / total, 1.0),
                text=f"{done} of {total} replays"
                + (f" ({reused} reused from stored runs)" if reused else ""),
            )
            with st.container(horizontal=True, vertical_alignment="center"):
                line = sim_tuning.last_log_line(job["job_id"])
                if line:
                    st.caption(line)
                if st.button(
                    "Stop", key=f"tune_stop_{job['job_id']}", icon=":material/stop_circle:",
                    help="Kill the worker and its pool. The cells finished so far are kept."
                    + (" The sweep then moves on to its next job."
                       if job["job_id"] == current else ""),
                ):
                    sim_tuning.stop(job["job_id"])
                    st.toast("Tuning job stopped", icon=":material/stop_circle:")
                    st.rerun()


_TUNE_SWEEP_STATUS = {
    sim_tuning.SWEEP_WAITING: "Waiting",
    sim_tuning.RUNNING: "Sweeping",
    sim_tuning.FINISHED: "Done",
    sim_tuning.SWEEP_SKIPPED: "Skipped",
    sim_tuning.FAILED: "Did not finish",
}


def _tuning_duration(seconds: float, short: bool = False) -> str:
    """A rough duration: "roughly 6 min", "roughly 2 h 05 min" (`short`: "6 min")."""
    minutes = max(seconds, 0.0) / 60.0
    if minutes < 1:
        return "<1 min" if short else "under a minute"
    if minutes < 90:
        text = f"{minutes:.0f} min"
    else:
        hours, rest = divmod(round(minutes), 60)
        text = f"{hours} h {rest:02d} min"
    return text if short else f"roughly {text}"


def _tuning_short_label(job: dict, described: "dict[str, str] | None" = None) -> str:
    """Ticker, model and start time, and what sets the job apart from the
    others of its pair where it is `described`: a job in a table (a full label
    is cut off before its start time, and two grids of one model then read the
    same)."""
    spec = job["spec"]
    model = _apple_model_label(spec["base"].get("model_key", ""))
    started = (job.get("created_at") or "")[:16].replace("T", " ")
    about = (described or {}).get(job["job_id"])
    return " · ".join(p for p in (spec["base"]["ticker"], model, about, started) if p)


def _tuning_sweep_name(item: dict, labels: dict[str, str]) -> str:
    """One sweep item by name: a job by its label, a pair's current configuration
    (`tuning.start_sweep`) by the pair."""
    base = item.get("base")
    if base:
        return f"{_ml_pair(base['model_key'], base['ticker'])} · current configuration"
    label = labels.get(item["job_id"], f"{item['job_id']} (deleted)")
    return f"{label} · neighborhood" if item.get("around") else label


def _tuning_sweep_rows(queue: dict, labels: dict[str, str]) -> list[dict]:
    return [
        {
            "Status": _TUNE_SWEEP_STATUS.get(item["status"], item["status"]),
            "Job": _tuning_sweep_name(item, labels),
            "Datasets": ", ".join(d["name"] for d in item["datasets"]),
            "Note": item.get("detail") or "",
        }
        for item in queue["items"]
    ]


def _render_tuning_sweep_card(queue: dict, labels: dict[str, str], active: list[dict]) -> None:
    """The running sweep, in the Running list: how far, which job now, Stop."""
    items = queue["items"]
    left = (sim_tuning.SWEEP_WAITING, sim_tuning.RUNNING)
    done = sum(1 for item in items if item["status"] not in left)
    current = next((item for item in items if item["status"] == sim_tuning.RUNNING), None)
    started = (queue.get("created_at") or "")[:16].replace("T", " ")
    with st.container(border=True):
        st.markdown(
            f"**Sweeping missing datasets** · {_tuning_sweep_size(items)}, "
            f"one at a time · started {started} UTC"
        )
        st.progress(min(done / max(len(items), 1), 1.0), text=f"{done} of {len(items)} done")
        with st.container(horizontal=True, vertical_alignment="center"):
            if current is not None and current.get("base"):
                run = base_replays.status() or {}
                st.caption(
                    "Now replaying the current configurations: "
                    f"{int(run.get('done') or 0)} of {int(run.get('total') or 0)} replays"
                )
            elif current is not None:
                names = ", ".join(d["name"] for d in current["datasets"])
                st.caption(f"Now {_tuning_sweep_name(current, labels)} — {names}")
            elif active:
                st.caption("Waiting for the running tuning job to finish before the next one.")
            else:
                st.caption("Starting the next job…")
            if st.button(
                "Stop the sweep", key="tune_sweep_stop", icon=":material/stop_circle:",
                help="Stops the job it is sweeping now — its finished cells are kept, and "
                "**Sweep missing** on its results replays the rest — and starts no more. "
                "Jobs it has not reached are left as they were, so their datasets are still "
                "missing.",
            ):
                sim_tuning.stop_sweep()
                st.toast("Sweep stopped", icon=":material/stop_circle:")
                st.rerun()
        with st.expander(f"Sweep queue ({_tuning_sweep_size(items)})", icon=":material/list:"):
            st.dataframe(_tuning_sweep_rows(queue, labels), hide_index=True)


def _tuning_sweep_size(items: list[dict]) -> str:
    """What a sweep takes on: "14 current configurations and 8 jobs"."""
    bases = sum(1 for item in items if item.get("base"))
    around = sum(1 for item in items if item.get("around"))
    parts = [
        f"{count} {word}{'s' if count != 1 else ''}"
        for count, word in (
            (bases, "current configuration"), (around, "neighborhood"),
            (len(items) - bases - around, "job"),
        )
        if count
    ]
    return " and ".join(parts) or "0 jobs"


def _tuning_sweep_summary(queue: dict, labels: dict[str, str]) -> str:
    """The last sweep: when, how its items ended, and which did not finish --
    a job has its datasets now, so this section no longer offers it, while a
    current configuration is offered again."""
    started = (queue.get("created_at") or "")[:16].replace("T", " ")
    counts: dict[str, int] = {}
    for item in queue["items"]:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    parts = [
        f"{counts[status]} {word}"
        for status, word in (
            (sim_tuning.FINISHED, "swept"),
            (sim_tuning.SWEEP_SKIPPED, "skipped"),
            (sim_tuning.FAILED, "did not finish"),
            (sim_tuning.SWEEP_WAITING, "not reached"),
        )
        if counts.get(status)
    ]
    ended = "stopped" if queue.get("error") == sim_tuning.STOPPED_ERROR else (
        f"failed ({queue['error']})" if queue.get("error") else "finished"
    )
    failed = [i for i in queue["items"] if i["status"] == sim_tuning.FAILED]
    unfinished = [
        f"{_tuning_sweep_name(i, labels)} ({_markdown_text(i.get('detail') or 'did not finish')})"
        for i in failed
    ]
    rest = []
    if any(not i.get("base") for i in failed):
        rest.append("**Sweep missing** on a job's results replays the rest of it")
    if any(i.get("base") for i in failed):
        rest.append("a current configuration still missing is offered again below")
    return (
        f"Last sweep, started {started} UTC, {ended}: " + " · ".join(parts) + "."
        + (f" Not finished: {'; '.join(unfinished)} — {', and '.join(rest)}."
           if unfinished else "")
    )


@st.cache_data(show_spinner=False, max_entries=256)
def _tuning_sweep_cost(
    key: str, datasets_json: str, around_json: str, signature: tuple, _job: dict
) -> dict:
    """`tuning.sweep_cost` plus the row's note, for one job of the sweep table.

    `key` stands in for `_job`, which the cache leaves out of its key (hashing
    a record's cells costs more than the work): it is the job's spec, status
    and progress, so it moves whenever the answer can. `signature` is the run
    store's -- the cache key, deliberately unused, as in `load_runs`.
    """
    datasets, around = json.loads(datasets_json), json.loads(around_json)
    asked = None if around is None else sim_tuning.neighborhood(_job["spec"], around)
    prior = sim_tuning.prior_cells(_job["spec"], stored_runs(), datasets, asked)
    return {
        **sim_tuning.sweep_cost(_job, datasets, prior, around),
        "note": _tuning_sweep_note(_job, datasets),
    }


def _tuning_sweep_note(job: dict, datasets: list[dict]) -> str:
    """What to know before sweeping `datasets` into this job, or ""."""
    spec = job["spec"]
    notes = []
    if job["status"] == sim_tuning.RUNNING:
        notes.append("running now — swept once it finishes")
    else:
        holes = sim_tuning.missing_replays(job)
        if holes:
            notes.append(f"also replays the {holes:,} it lacks already")
    for added in datasets:
        for have in spec["datasets"]:
            shared = sim_tuning.overlapping_days(added["days"], have["days"])
            if shared:
                notes.append(
                    f"{added['name']} shares {len(shared)} session"
                    f"{'s' if len(shared) != 1 else ''} with {have['name']} (counted twice)"
                )
    feeds = sorted({d["feed"] for d in spec["datasets"]})
    for added in datasets:
        if feeds and added["feed"] not in feeds:
            notes.append(
                f"{added['name']} reads the {added['feed']} tape, the job {', '.join(feeds)}"
            )
    return "; ".join(notes)


# How much of the grid "Sweep missing datasets" replays, in the order its
# dropdown lists them: one replay a pair, minutes a job, hours a job.
_SWEEP_CURRENT, _SWEEP_AROUND, _SWEEP_GRID = "current", "around", "grid"
_TUNE_SWEEP_SCOPES = {
    _SWEEP_CURRENT: "Current configuration",
    _SWEEP_AROUND: "Current configuration neighborhood",
    _SWEEP_GRID: "Whole grid",
}
# What each says when no stored dataset is left for it.
_TUNE_SWEEP_NOTHING = {
    _SWEEP_CURRENT: "Every current configuration is replayed on every stored dataset that "
    "carries its ticker.",
    _SWEEP_AROUND: "Every current configuration is replayed on every stored dataset that "
    "carries its ticker, and so are the combinations next to it on every tuning job whose "
    "grid has it.",
    _SWEEP_GRID: "Every tuning job has every stored dataset that carries its ticker, and "
    "every current configuration is replayed on them.",
}


def _tuning_sweep_plan(
    scope: str, jobs: list[dict], datasets: list[dict], missing: list[dict],
    places: "dict[str, dict | None]",
) -> list[dict]:
    """What a sweep of `datasets` takes on (`tuning.start_sweep`'s items), the
    current configurations first: a minute's work, against the jobs' hours.

    `missing` is what the current configurations lack (`base_replays.pending`).
    Under "Whole grid" only those no job's sweep would answer are replayed on
    their own; the other two run no whole grid, so there all of them are.
    `places` is where each job's grid has its pair's current configuration
    (`_tuning_current_place`): a job without it has no neighborhood to sweep.
    """
    if scope == _SWEEP_GRID:
        return base_replays.sweep_plan(missing, jobs) + sim_tuning.sweep_plan(jobs, datasets)
    plan = base_replays.sweep_plan(missing, [])
    if scope == _SWEEP_AROUND:
        for job in jobs:
            if not _tuning_on_grid(places[job["job_id"]]):
                continue
            around = places[job["job_id"]]["overrides"]
            todo = sim_tuning.missing_around(job, datasets, around)
            if todo:
                plan.append({"job_id": job["job_id"], "datasets": todo, "around": around})
    return plan


def _tuning_on_grid(place: "dict | None") -> bool:
    """Whether a job's grid has the current configuration's values
    (`_tuning_current_place`)."""
    return place is not None and not place["off"] and not place.get("between")


def _render_tuning_sweep(jobs: list[dict]) -> None:
    """Add the datasets stored jobs lack to all of them at once, then sweep them.

    One dropdown says how much is replayed on them (since 2026-12-24, the
    user's: ticking and unticking rows was the only way to sweep the current
    configurations alone): the pairs' current configurations, those and the
    combinations next to them on each job's grid (`tuning.add_neighborhood`),
    or each job's whole grid -- what "Add and sweep" does for one job. The jobs
    run one after another (`tuning.run_sweep`), and the table lists what will.

    A pair's current configuration no job's grid holds is a row of its own
    under "Whole grid" too (`base_replays.sweep_plan`): its job having the
    dataset says nothing about it, and Insights reads that configuration's
    replays only.
    """
    agent_note(
        "Replays datasets the tuning jobs don't have yet, one job at a time, each on its own "
        "workers. **What to sweep** says how much of them: **Current configuration** is one "
        "replay a dataset for each pair, what Insights shows. **Current configuration "
        "neighborhood** adds the combinations one step away on every parameter of each tuning "
        "job whose grid has it; the job keeps such a dataset apart from its others, and a "
        "switch on its results counts it. **Whole grid** adds the dataset to every job whose "
        "ticker it carries and sweeps all of its combinations, as **Add and sweep** on a "
        "job's results does, without replaying again what a neighborhood sweep already did."
    )
    queue = sim_tuning.get_sweep()
    described = job_descriptions.descriptions(jobs)
    if sim_tuning.sweep_active(queue):
        st.info(
            "A sweep is running — its progress is under **Running** at the top of the tab.",
            icon=":material/hourglass_top:",
        )
        return
    if queue is not None and queue.get("items"):
        st.caption(_tuning_sweep_summary(
            queue, {j["job_id"]: _tuning_short_label(j, described) for j in jobs},
        ))
    # In the results picker's order.
    stored = sorted((j for j in jobs if not sim_tuning.is_derived(j)), key=_tuning_job_order)
    by_id = {j["job_id"]: j for j in stored}
    by_name = {d.name: d for d in sim_data.list_datasets()}
    bases = ml_summary.stored_bases()
    scope = st.selectbox(
        "What to sweep", list(_TUNE_SWEEP_SCOPES), format_func=_TUNE_SWEEP_SCOPES.get,
        key="tune_sweep_scope",
        help="**Current configuration**: only what each pair is set to now, a minute or so. "
        "**Current configuration neighborhood**: that and the combinations one step away on "
        "each parameter of its tuning jobs. **Whole grid**: every combination of every "
        "tuning job, which takes hours.",
    )
    places = {} if scope != _SWEEP_AROUND else {
        job_id: _tuning_current_place(job["spec"], job["spec"]["axes"])
        for job_id, job in by_id.items()
    }
    specs = [_tuning_dataset_spec(d) for d in by_name.values()]
    everything = _tuning_sweep_plan(
        scope, stored, specs,
        base_replays.pending(ml_summary.base_series(stored, bases), list(by_name.values()), bases),
        places,
    )
    lacking = {d["name"] for item in everything for d in item["datasets"]}
    if not lacking:
        st.caption(_TUNE_SWEEP_NOTHING[scope])
        return
    # Newest first, the newest picked: the weekly case is one new week.
    options = sorted(lacking, key=lambda n: (str(by_name[n].end), n), reverse=True)
    chosen = st.multiselect(
        "Datasets", options, default=options[:1],
        format_func=lambda n: _tuning_describe_dataset(by_name[n]),
        # A new set of options draws a fresh widget, back on the newest.
        key="tune_sweep_datasets_" + hashlib.sha1("|".join(options).encode()).hexdigest()[:8],
        help="Every stored dataset that something in **What to sweep** has not been replayed "
        "on. A job or a pair takes those of them that carry its ticker.",
    )
    if not chosen:
        st.caption("Pick a dataset to sweep.")
        return
    plan = [
        {**item, "datasets": todo} for item in everything
        if (todo := [d for d in item["datasets"] if d["name"] in chosen])
    ]
    signature = sim_results.store_signature()
    rows = []
    replays = reused = seconds = 0
    for item in plan:
        if item.get("base"):
            count = len(item["datasets"])
            name = _tuning_sweep_name(item, {})
            about = "What Insights shows" + (
                "; no tuning job's grid holds it" if scope == _SWEEP_GRID else ""
            )
            cost = {"replays": count, "reused": 0, "note": "",
                    "seconds": base_replays.estimate_seconds(count)}
        else:
            job = by_id[item["job_id"]]
            name = _tuning_short_label(job)
            about = _tuning_about(job, described)
            key = json.dumps(
                [job["job_id"], job["status"], job.get("progress"), job["spec"]],
                sort_keys=True, default=str,
            )
            cost = _tuning_sweep_cost(
                key, json.dumps(item["datasets"], sort_keys=True),
                json.dumps(item.get("around")), signature, job,
            )
        note = [cost["note"]] if cost["note"] else []
        if item.get("around"):
            note.insert(0, _tuning_around_note(places[item["job_id"]]))
        replays += cost["replays"]
        reused += cost["reused"]
        seconds += cost["seconds"]
        rows.append({
            "Job": name, "About": about,
            "Adds": ", ".join(d["name"] for d in item["datasets"]),
            "Replays": cost["replays"], "Time": _tuning_duration(cost["seconds"], short=True),
            "Note": "; ".join(n for n in note if n),
        })
    st.dataframe(
        pd.DataFrame(rows), hide_index=True,
        column_config={
            "Job": st.column_config.TextColumn(
                "Job", help="Ticker, model and when the job started (UTC), or the pair whose "
                "current configuration is replayed on its own.",
            ),
            "About": st.column_config.TextColumn(
                "About", help="The parameters it tunes; where the pair has several jobs, what "
                "this one does differently from the first.",
            ),
            "Adds": st.column_config.TextColumn("Adds"),
            "Replays": st.column_config.NumberColumn(
                "Replays", format="%d",
                help="What is asked for on every added dataset — the job's whole grid and its "
                "baseline, or the current configuration's neighborhood — less what is already "
                "replayed; a stopped job's own holes too.",
            ),
            "Time": st.column_config.TextColumn("Time", help="A rough guide, not a promise."),
            "Note": st.column_config.TextColumn("Note"),
        },
    )
    if scope == _SWEEP_AROUND:
        added = [d for d in specs if d["name"] in chosen]
        off = [
            _tuning_short_label(job, described) for job in stored
            if not _tuning_on_grid(places[job["job_id"]])
            and sim_tuning.missing_datasets(job, added)
        ]
        if off:
            st.caption(
                f"Left out, as the current configuration is not on their grid: {'; '.join(off)}."
            )
    waiting = any(j["status"] == sim_tuning.RUNNING for j in stored)
    size = _tuning_sweep_size(plan)
    st.caption(
        f"{replays:,} replays over {size}"
        + (f", {reused:,} more already in the run store" if reused else "")
        + f" · {_tuning_duration(seconds)}, one after another."
        + (" It starts once the tuning job running now finishes." if waiting else "")
    )
    if st.button(
        f"Sweep {size}", icon=":material/play_arrow:", type="primary", key="tune_sweep_go",
    ):
        try:
            sim_tuning.start_sweep(plan)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.toast(f"Sweeping {', '.join(chosen)} over {size}", icon=":material/playlist_add:")
            st.rerun()


def _tuning_around_note(place: dict) -> str:
    """What to know of a neighborhood whose job keeps other settings than the
    current configuration's (`_tuning_current_place`), or "". The days off are
    no difference in what is replayed: they are left out on reading."""
    count = sum(1 for d in place["differ"] if d != "Sit out these sessions")
    if not count:
        return ""
    return (
        f"{count} setting{'s' if count != 1 else ''} it does not tune "
        f"differ{'' if count != 1 else 's'} from the current configuration"
    )


def _tuning_dataset_spec(dataset) -> dict:
    return {
        "name": dataset.name,
        "days": list(dataset.days),
        "feed": dataset.feed,
        "symbols": [str(s).upper() for s in (dataset.symbols or [])],
    }


def _tuning_describe_dataset(dataset) -> str:
    """One dataset for a picker: name, size, span and tape."""
    return (
        f"{dataset.name} · {len(dataset.days)} sessions · {dataset.start} → {dataset.end} "
        f"· {dataset.feed}"
    )


def _render_tuning_overlaps(datasets: "list[dict]") -> None:
    """Warn about datasets that would be summed over the same sessions or tapes.

    A session two datasets share is replayed on both and so counted twice in
    the sum -- it weighs double in the best options. Mixed tapes are allowed but said
    out loud: fills differ between them, so part of any difference between
    two heatmaps is the tape.
    """
    for first, second in combinations(datasets, 2):
        shared = sim_tuning.overlapping_days(first["days"], second["days"])
        if shared:
            st.warning(
                f"`{first['name']}` and `{second['name']}` share {len(shared)} session"
                f"{'s' if len(shared) != 1 else ''} ({', '.join(shared[:5])}"
                f"{'…' if len(shared) > 5 else ''}). The sum counts those twice, so they "
                "weigh double in the best options."
            )
    feeds = sorted({d["feed"] for d in datasets})
    if len(feeds) > 1:
        st.info(
            f"These datasets read different tapes ({', '.join(feeds)}). Fills differ "
            "between tapes, so part of any difference between their heatmaps is the tape."
        )


def _tuning_range(
    name: str, suffix: str = "", filled: "list | None" = None
) -> "tuple[list, str]":
    """One numeric axis from a from/to/step row: (values, "") or ([], why not).

    SimLab's Simulate sweep asks the same three boxes (`simlab.app._sweep_range`) and
    both hand the answer to `tuning.axis_values`, so a range means the same
    thing in both places. The problem comes back rather than being shown here
    because the Tuning tab reports one problem at a time, above the button it
    disables -- a red box under each bad row and a live button is the arrangement
    that gets a broken grid queued. `filled` is a past job's values of the
    axis, which the row opens on (`_tuning_filled_range`).
    """
    tunable = sim_tuning.TUNABLES[name]
    cast = int if tunable.integer else float
    start0, stop0, step0 = _tuning_filled_range(name, filled)
    bounds = dict(
        min_value=cast(tunable.minimum), max_value=cast(tunable.maximum),
        step=cast(tunable.step), format=tunable.fmt,
    )
    col_from, col_to, col_step = st.columns(3)
    start = col_from.number_input(
        f"{tunable.label}: from", value=cast(start0), key=f"tune_{name}_from{suffix}", **bounds
    )
    stop = col_to.number_input("to", value=cast(stop0), key=f"tune_{name}_to{suffix}", **bounds)
    step = col_step.number_input(
        "step", min_value=cast(tunable.step), max_value=cast(tunable.maximum),
        value=cast(step0), step=cast(tunable.step), format=tunable.fmt,
        key=f"tune_{name}_step{suffix}",
    )
    try:
        return sim_tuning.axis_values(name, start, stop, step), ""
    except ValueError as exc:
        return [], str(exc)


def _render_tuning_form() -> None:
    datasets = sim_data.list_datasets()
    if not datasets:
        st.info("Download a dataset first (Datasets tab).")
        return
    symbols = sorted({str(s).upper() for d in datasets for s in (d.symbols or [])})
    # A past job's settings ("Fill new job form" on its results), which every
    # widget below opens on; keys end with `suffix` so they are drawn fresh.
    suffix = _tuning_form_suffix()
    filled = (st.session_state.get(_TUNE_FORM_FROM) or {}).get("spec") or {}
    template = None
    if filled:
        try:
            template = sim_tuning.make_config(filled["base"], {})
        except (TypeError, ValueError):
            pass  # refused by the button already (`_tuning_fill_refusal`)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(
                f":material/edit_note: Filled from {st.session_state[_TUNE_FORM_FROM]['label']}"
                " — its configuration, the parameters it swept and their ranges, its "
                "datasets and run settings. Change what you want to compare and run it as "
                "a new job."
            )
            st.button(
                "Start from the current configuration", icon=":material/restart_alt:",
                key="tune_form_reset", on_click=_tuning_fill_form, args=("", "", None),
            )

    st.markdown("**Configuration**")
    agent_note(
        "Every parameter the grid does not sweep comes from here. It opens on the pair's "
        "current configuration"
        + (", filled from the job above while its pair is picked." if filled else ".")
        + " Every session is replayed, special days included: a job's results leave "
        "earnings, CPI, jobs-report and shock sessions out, kind by kind."
    )
    # No days off (since 2026-11-06, the user's): a job replays every session
    # and its special-days switches sit kinds out afterwards.
    base = render_apple_params(symbols, _TUNE_PREFIX + suffix, template, days_off=False)

    st.markdown("**Parameters to tune**")
    offered = sim_tuning.axes_for(
        base.model_key, [a for a in sim_tuning.AXES if a not in sim_tuning.LEGACY_AXES]
    )
    filled_axes = {a["name"]: a["values"] for a in filled.get("axes", ())}
    names = st.multiselect(
        "Tune",
        offered,
        default=(
            [n for n in filled_axes if n in offered][:sim_tuning.MAX_AXES]
            or list(sim_tuning.default_axes(base.model_key))
        ),
        max_selections=sim_tuning.MAX_AXES,
        # Per rule set (and window): each offers different parameters.
        format_func=sim_tuning.sweep_label,
        key=f"tune_axes_{sim_tuning.axes_family(base.model_key)}{suffix}",
        help="One parameter draws a bar chart, two a heatmap — the first one is its rows. "
             "A third, a fourth and a fifth are each shown over that heatmap one value at "
             "a time, "
             "or collapsed: each square at its best value of that parameter, or averaged "
             "over all of them. "
             "A number is swept over a range; a rule is swept over the options you tick, "
             "so a grid can put the levels under each forecast policy side by side.",
    )
    axes: list[dict] = []
    problems: list[str] = []
    for name in names:
        choice = sim_tuning.CHOICES.get(name)
        if choice is not None:
            values = st.multiselect(
                choice.label, list(choice.pickable),
                default=(
                    [v for v in filled_axes.get(name, ()) if v in choice.pickable]
                    or list(choice.pickable)
                ),
                format_func=lambda key, c=choice: c.labels.get(key, key),
                key=f"tune_{name}_options{suffix}",
                help="Each ticked option is a row (or a column) of the grid: the same "
                     "sweep replayed under that rule.",
            )
            if not values:
                problems.append(f"{choice.label}: no values to try.")
                continue
        else:
            values, problem = _tuning_range(name, suffix, filled_axes.get(name))
            if problem:
                problems.append(problem)
                continue
        axes.append({"name": name, "values": values})
        st.caption(
            f"{len(values)} values: {', '.join(_tuning_value(name, v) for v in values)} — "
            f"the configuration above has {_tuning_value(name, getattr(base, name))}."
        )

    st.markdown("**Datasets**")
    carrying = [
        d for d in datasets
        if base.ticker in {str(s).upper() for s in (d.symbols or [])}
    ]
    if not carrying:
        st.warning(f"No stored dataset carries {base.ticker}. Download one in the Datasets tab.")
        return
    # Oldest first, the order the results show them in.
    stored = {d.name: d for d in carrying}
    by_name = {
        d["name"]: stored[d["name"]]
        for d in sim_tuning.chronological([_tuning_dataset_spec(d) for d in carrying])
    }
    newest = max(carrying, key=lambda d: str(d.end)).name
    # A filled job's datasets on its own instrument only: another's are not its.
    filled_names = (
        [d["name"] for d in filled.get("datasets", ())]
        if template is not None and template.ticker.upper() == base.ticker else []
    )
    gone = [n for n in filled_names if n not in by_name]
    if gone:
        st.caption(
            f":material/info: Not stored any more, so left out: {', '.join(f'`{n}`' for n in gone)}."
        )
    chosen = st.multiselect(
        "Sweep on", list(by_name),
        default=[n for n in filled_names if n in by_name] or [newest],
        format_func=lambda n: _tuning_describe_dataset(by_name[n]),
        key=f"tune_datasets_{base.ticker}{suffix}",
        help="The grid is swept on every dataset picked here, each drawn as its own "
        "heatmap, and the best options are read off their sum. A finished job takes more datasets "
        "later with the same settings.",
    )
    picked = [by_name[name] for name in chosen]
    _render_tuning_overlaps([_tuning_dataset_spec(d) for d in picked])

    st.markdown("**Best options**")
    agent_note(
        "Read off the sum of every dataset's heatmap: the combinations with the best "
        "total profit, Sharpe ratio and win rate."
    )
    # No minimum share of days traded since 2026-11-14 (the user's ask; it
    # was a "Must trade on at least" slider): a new job stores 0, and an older
    # one keeps the share it was saved with (`bests`).
    col_cash, _ = st.columns(2)
    starting_cash = col_cash.number_input(
        "Starting cash", value=float(filled.get("starting_cash") or 100_000.0), step=10_000.0,
        key=f"tune_cash{suffix}",
        help="Each dataset is replayed from this cash, so a cell's summed return is its "
        "total profit as a share of it.",
    )
    col_reuse, col_workers = st.columns([3, 1], vertical_alignment="bottom")
    reuse_runs = col_reuse.checkbox(
        "Reuse stored runs", value=bool(filled.get("reuse_runs", True)),
        key=f"tune_reuse_runs{suffix}",
        help="A cell is the same replay a Simulate run of that configuration is, so a "
        "matching run already in the store answers it — same rules, same sessions, same "
        "tape, same starting cash. Those cells fill in below before anything is queued "
        "and the job only replays the rest.",
    )
    cpus = os.cpu_count() or 2
    workers = col_workers.number_input(
        "Parallel workers", min_value=1, max_value=max(1, cpus),
        value=min(max(1, cpus), max(1, int(filled.get("workers") or min(4, max(1, cpus - 1))))),
        key=f"tune_workers{suffix}",
        help="Replays run in separate processes, each loading the day-range model once.",
    )

    spec = {
        "base": rule_agent(APPLE_TRADER_KEY).to_record(base),
        "axes": axes,
        "datasets": [_tuning_dataset_spec(d) for d in picked],
        "starting_cash": float(starting_cash),
        "min_traded_share": 0.0,
        "reuse_runs": bool(reuse_runs),
        "workers": int(workers),
    }
    problem = problems[0] if problems else sim_tuning.validate(spec)
    if problem:
        st.error(problem)
    else:
        cells = sim_tuning.grid(axes)
        refused = 0
        for overrides in cells:
            try:
                sim_tuning.make_config(spec["base"], overrides)
            except (TypeError, ValueError):
                refused += 1
        runs = stored_runs()
        prior = sim_tuning.prior_cells(spec, runs)
        reused = sum(len(found) for found in prior.values())
        minutes = sim_tuning.estimated_seconds(spec, prior) / 60.0
        duration = "under a minute" if minutes < 1 else f"roughly {minutes:.0f} min"
        st.caption(
            f"{len(cells)} combinations"
            + (f" ({refused} refused by the configuration, left blank)" if refused else "")
            + f" × {len(picked)} dataset{'s' if len(picked) != 1 else ''}"
            + f" · {sim_tuning.total_replays(spec)} replays"
            + (f", {reused} of them already in the run store" if reused else "")
            + f" · {duration} with {workers} worker{'s' if workers != 1 else ''}."
        )
        _render_tuning_prior(spec, axes, prior, runs)
    if st.button(
        "Run tuning", type="primary", icon=":material/play_arrow:",
        disabled=bool(problem), key="tune_run",
    ):
        record = sim_tuning.submit(spec, runs=stored_runs())
        st.session_state["tune_selected_job"] = record["job_id"]
        st.toast("Tuning job started", icon=":material/tune:")
        st.rerun()


def _tuning_current_place(spec: dict, axes: list[dict]) -> "dict | None":
    """Where the pair's current configuration sits on the grid -- what a new
    run of it starts from now (`apple_trader.default_config`): the one set
    from a tuning job, else the shipped defaults. None if it cannot be read.

    `{"overrides": its values of the swept parameters, "off": [(name, value)]
    of those the grid does not have, "differ": [settings, as the form names
    them, it has otherwise than the grid's combination at its values]}`.

    A combination is the job's configuration with the swept values on top,
    so the current one *is* a combination only if nothing differs, the
    days-off rule as the job is read included (`_render_tuning_special_days`).
    Compared setting by setting as the form shows them
    (`tuning.compare_settings`) rather than as stored records: a field the
    model never reads -- a GoodMoments setting on a HighLow pair, say --
    changes the record and not one trade.
    """
    try:
        own = sim_tuning.make_config(spec["base"], {})
        current = default_config(own.ticker, own.model_key)
        found = {a["name"]: getattr(current, a["name"]) for a in axes}
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    off = [(a["name"], found[a["name"]]) for a in axes if found[a["name"]] not in a["values"]]
    if off:
        return {"overrides": found, "off": off, "differ": []}
    members = sim_tuning.grid_members(spec)
    if members is not None and sim_tuning.overrides_key(found) not in members:
        # Every value is on an axis, but from ranges of different merged jobs.
        return {"overrides": found, "off": [], "between": True, "differ": []}
    try:
        on_grid = sim_tuning.make_config(spec["base"], found)
    except (TypeError, ValueError):
        return None
    differ = [r["setting"] for r in sim_tuning.compare_settings(current, on_grid) if r["changed"]]
    return {"overrides": found, "off": [], "differ": differ}


def _tuning_current_marks(spec: dict, axes: list[dict]) -> dict:
    """The current configuration's mark, {label: its place on the grid}
    (`_tuning_current_place`), or nothing if one of its values is not on the
    grid. "Current configuration*" when it differs in a setting the grid
    does not sweep: the frame marks its values, the squares stay the job's."""
    place = _tuning_current_place(spec, axes)
    if place is None or place["off"] or place.get("between"):
        return {}
    label = "Current configuration" + ("*" if place["differ"] else "")
    return {label: place["overrides"]}


def _tuning_current_note(place: "dict | None") -> str:
    """The heatmaps caption's sentence on the current configuration when it is
    not simply a square of the grid (`_tuning_current_place`), else ""."""
    if place is None:
        return ""
    if place["off"]:
        values = " and ".join(
            f"{_tuning_param_label(name)} {sim_tuning.axis_tick(name, value)}"
            for name, value in place["off"]
        )
        return (
            f" The current configuration is not on this grid: its {values} is not among "
            "the values swept."
        )
    if place.get("between"):
        return (
            " The current configuration is not on this grid: its values come from the "
            "ranges of different merged jobs, a combination none of them swept."
        )
    if not place["differ"]:
        return ""
    return (
        " \\* The current configuration differs from this job in "
        + ", ".join(d.lower() for d in place["differ"])
        + ": its frame marks its values, but the squares are this job's configuration "
        "there."
        + (
            " Special days above set which sessions the grid counts."
            if "Sit out these sessions" in place["differ"] else ""
        )
    )


# A best combination's mark, by what it is best at (`tuning.bests`).
_TUNING_BEST_LABELS = {
    "profit": "Best profit",
    "sharpe": "Best Sharpe",
    "win_rate": "Best win rate",
}


def _tuning_result_marks(job: dict, chosen: "dict | None") -> dict:
    """What a job's heatmaps outline, {label: configuration}: the current
    configuration (`_tuning_current_marks`), the combinations with the best
    total profit, Sharpe ratio and win rate over every dataset
    (`tuning.bests`), and the square or option selected. Nothing is chosen for
    the user (since 2026-10-27, the user's: no pick): the bests are options
    side by side, and the configuration block and the session-by-session
    chart show only what was selected."""
    spec = job["spec"]
    marks = _tuning_current_marks(spec, spec["axes"])
    for name, cell in sim_tuning.bests(job).items():
        if cell is not None:
            marks[_TUNING_BEST_LABELS[name]] = cell["overrides"]
    if chosen is not None:
        marks["Selected"] = chosen
    return marks


def _render_tuning_prior(
    spec: dict, axes: list[dict], prior: dict, runs: list[dict]
) -> None:
    """What the run store already says about this grid, before anything is queued.

    A tuning cell and a Simulate run of the same configuration are the same
    replay, so a grid is rarely a blank sheet: anything swept from the Simulate
    tab, or left behind by an earlier tuning job, already answers part of it.
    Drawing that first does two things — it says what the job is actually going
    to cost, and it often answers the question before the job is queued at all.

    Only the cells with a stored run are filled; the rest of the surface is left
    transparent, which is the honest picture — an empty square here means "not
    tried", never "tried and flat". One heatmap per dataset that has any.
    """
    base = spec["base"]
    ticker, model = base["ticker"], base.get("model_key", "")
    pair = f"{ticker} on {_apple_model_label(model)}"
    stored = sim_tuning.runs_for_pair(runs, ticker, model)
    stale = sum(1 for record in stored if sim_tuning.run_is_stale(record))
    aged = (
        f" {stale} stored {pair} run{'s were' if stale != 1 else ' was'} saved before the "
        "data it read was last refreshed — a different daily history means a different "
        "forecast, so those have to be replayed rather than reused."
        if stale else ""
    )
    base_key = sim_tuning.overrides_key({})
    # After the same spread and slippage as the results below it.
    charge = sim_tuning.cell_cost(spec, _tuning_cost_bps())
    swept = {
        name: [charge(cell) for key, cell in found.items() if key != base_key]
        for name, found in prior.items()
    }
    swept = {name: cells for name, cells in swept.items() if cells}
    if not swept:
        if not stored:
            why = f"nothing has traded {pair} yet"
        else:
            why = (
                f"none of the {len(stored)} stored {pair} run"
                f"{'s' if len(stored) != 1 else ''} answers a cell of it — a run has to "
                "share every setting the grid does not sweep, plus the sessions, the "
                "tape and the starting cash."
                + aged
            )
        st.caption(f":material/history: No stored run covers this grid ({why})")
        return
    total = len(sim_tuning.grid(axes)) * len(prior)
    st.markdown(
        f"**Already run** — {sum(len(c) for c in swept.values())} of {total} "
        "combinations over the datasets picked"
    )
    marks = _tuning_current_marks(spec, axes)
    view = _tuning_view_picker(
        axes, marks, key="tune_prior_view",
        current=(_tuning_current_place(spec, axes) or {}).get("overrides"),
    )
    _render_tuning_charts([
        (
            f"tune_prior_heat_{index}",
            _tuning_view_heatmap(cells, axes, marks, f"From stored runs · {name}", view),
        )
        for index, (name, cells) in enumerate(swept.items())
    ])
    if aged:
        st.caption(f":material/history: {aged.strip()}")
    agent_note(
        f"Stored {pair} runs matching this configuration in everything the grid "
        "does not sweep, and still current — same sessions, same tape, same starting "
        "cash, and nothing they read has changed since. Blank squares are combinations "
        "nobody has replayed, and they are what the job would run."
    )


def _render_tuning_charts(
    charts: "list[tuple[str, go.Figure]]", job_id: "str | None" = None
) -> None:
    """Heatmaps two to a row; a lone one gets the whole width.

    With a `job_id`, a click on a square shows that configuration in the job's
    results (`_tuning_on_click`).
    """
    def draw(target, key: str, fig: go.Figure) -> None:
        if job_id is None:
            target.plotly_chart(fig, key=key)
            return
        target.plotly_chart(
            fig, key=key, selection_mode="points",
            on_select=lambda: _tuning_on_click(job_id, key),
        )

    if len(charts) == 1:
        draw(st, *charts[0])
        return
    for start in range(0, len(charts), 2):
        for column, (key, fig) in zip(st.columns(2), charts[start:start + 2]):
            draw(column, key, fig)


def _tuning_chosen_key(job_id: str) -> str:
    return f"tune_chosen_{job_id}"


def _tuning_on_click(job_id: str, chart_key: str) -> None:
    """Remember the configuration of the square just clicked, for the results.

    The configuration rides in the clicked point's customdata
    (`_tuning_heatmap`'s `config_of`). It is kept under its own key rather than
    read off the chart: the chart's selection is lost whenever its figure
    changes, and the figure changes on the very next run -- it outlines the
    square that was clicked. A click on a square with nothing to show (blank,
    refused) or a double-click, which clears the chart's selection, keeps
    whatever was shown before.
    """
    state = st.session_state.get(chart_key) or {}
    for point in (state.get("selection") or {}).get("points") or ():
        custom = point.get("customdata")
        if isinstance(custom, (list, tuple)) and len(custom) > 3 and custom[3]:
            st.session_state[_tuning_chosen_key(job_id)] = json.loads(custom[3])
            return


def _tuning_on_option(job_id: str, table_key: str, options: "list[dict]") -> None:
    """Remember the configuration of the options-table row just clicked
    (`_tuning_option_rows`, in the order `options` lists them). A click that
    clears the row keeps whatever was selected before."""
    state = st.session_state.get(table_key) or {}
    for row in (state.get("selection") or {}).get("rows") or ():
        if 0 <= row < len(options):
            st.session_state[_tuning_chosen_key(job_id)] = options[row]
            return


def _tuning_chosen(job: dict) -> "dict | None":
    """The configuration selected -- a square clicked on one of the job's
    heatmaps, or a row of its options table -- or None while nothing is. A
    configuration no longer on the job's grid is forgotten."""
    chosen = st.session_state.get(_tuning_chosen_key(job["job_id"]))
    if not chosen:
        return None
    key = sim_tuning.overrides_key(chosen)
    if key not in {sim_tuning.overrides_key(o) for o in sim_tuning.combos(job["spec"])}:
        return None
    # In the job's order of parameters, whichever two the heatmap it was
    # clicked on had first (`_tuning_axes_picker`).
    order = [axis["name"] for axis in job["spec"]["axes"]]
    return {name: chosen[name] for name in sorted(chosen, key=order.index)}


def _tuning_shown_cell(job: dict, name: str, chosen: "dict | None") -> "dict | None":
    """The selected configuration's cell on one dataset; None with nothing selected."""
    if chosen is None:
        return None
    return sim_tuning.cell_at(job, name, chosen)


# The bests a grid's heatmap collapses a parameter past its second to.
_SLICE_BEST_LABELS = {
    sim_tuning.SLICE_SHARPE: "Best Sharpe",
    sim_tuning.SLICE_PROFIT: "Best profit",
    sim_tuning.SLICE_WIN_RATE: "Best win rate",
}
# The switch entry that holds a parameter at the current configuration's value
# (`_tuning_view_picker`), which hands it on as that value.
_SLICE_CURRENT = "current"
# What the switch offers beside the parameter's values, as it names them.
_SLICE_LABELS = {
    **_SLICE_BEST_LABELS,
    _SLICE_CURRENT: "Current pick",
    sim_tuning.SLICE_MEAN: "Average",
}


def _slice_best_phrase(view: str) -> str:
    """A best view inside a sentence: "best Sharpe"."""
    label = _SLICE_BEST_LABELS[view]
    return label[0].lower() + label[1:]


# The clicked configuration's mark: a hue the heatmaps' red-yellow-green scale
# never uses, so it shows on any square.
_TUNING_SELECTED_COLOR = "#e040fb"


def _tuning_on_axis(key: str, widget: str, slot: int, pair: "list[str]") -> None:
    """A heatmap side's switch just moved (`_tuning_axes_picker`): put the
    parameter picked on that side, and one already on the other side swaps
    over to take its place."""
    picked = st.session_state.get(widget)
    if picked is None or picked == pair[slot]:
        return
    new = list(pair)
    if picked == new[1 - slot]:
        new[1 - slot] = new[slot]
    new[slot] = picked
    st.session_state[key] = new


def _tuning_axes_picker(axes: list[dict], key: str) -> list[dict]:
    """`axes` with the two parameters picked for the heatmap's rows and
    columns first (`tuning.heatmap_axes`), any two of the grid's -- the first
    two until something else is picked (2026-12-04, the user's). The rest
    then get `_tuning_view_picker`'s switches. Drawn only on a grid of three
    or more: with two, both are on the heatmap already.

    The pair lives under `key`, a plain key the script owns, and each side's
    widget key carries the pair: a pick that swaps the sides moves both
    switches, and fresh widgets open on the new pair rather than taking a
    Session State write over the value they were drawn with.
    """
    if len(axes) < 3:
        return list(axes)
    shown = sim_tuning.heatmap_axes(axes, st.session_state.get(key))
    pair = [shown[0]["name"], shown[1]["name"]]
    names = [axis["name"] for axis in axes]
    for slot, side in enumerate(("Heatmap rows", "Heatmap columns")):
        widget = f"{key}_{slot}_" + "_".join(pair)
        st.segmented_control(
            side, names, default=pair[slot], required=True,
            format_func=_tuning_param_label, key=widget,
            on_change=_tuning_on_axis, args=(key, widget, slot, pair),
            help="Which two of the swept parameters the heatmap is drawn over; the "
            "others get a switch each below. Picking the one already on the other "
            "side swaps rows and columns.",
        )
    return shown


def _tuning_view_picker(
    axes: list[dict], marks: dict, key: str, current: "dict | None" = None
) -> list:
    """Which view of each parameter past the first two the heatmaps show, one
    switch each; empty with fewer axes. The first two are the heatmap's, in
    whatever order they were put (`_tuning_axes_picker`).

    An index into an axis's values draws the grid at that value; `SLICE_BESTS`
    and `SLICE_MEAN` collapse the axis (`tuning.slice_cells`). "Current pick"
    (2026-12-12, the user's) comes back as the index of the value the pair's
    current configuration has, and follows it when another is set; `current`
    is that configuration's values of the swept parameters, and a switch whose
    parameter was not swept at its own does not offer it. Each starts on
    the slice the first of `marks` sits on -- the current configuration, else
    the best profit, on a job's results -- so the heatmap opens on an outline.

    The key carries the axis, so a form whose third parameter changes does not
    hand a new axis an index into the old one's values.
    """
    views = []
    on_heatmap = " and ".join(_tuning_param_label(axis["name"]) for axis in axes[:2])
    for axis in axes[2:]:
        name, values = axis["name"], axis["values"]
        param = _tuning_param_label(name)
        default = next(
            (values.index(o[name]) for o in marks.values() if o and o.get(name) in values), 0
        )
        options = [*range(len(values)), *_SLICE_LABELS]
        own = (current or {}).get(name)
        if own in values:
            current_help = (
                f"**Current pick** holds {param} at the pair's current configuration's value, "
                f"{sim_tuning.axis_tick(name, own)}."
            )
        else:
            options.remove(_SLICE_CURRENT)
            current_help = (
                "There is no **Current pick** here: the pair's current configuration has "
                f"{param} {sim_tuning.axis_tick(name, own)}, which was not swept."
                if own is not None else ""
            )
        widget = f"{key}_{name}_{len(values)}"
        if st.session_state.get(widget, default) not in options:
            # On Current pick when a configuration off this axis became current.
            del st.session_state[widget]
        view = st.segmented_control(
            param, options, default=default, required=True,
            format_func=lambda o, name=name, values=values: (
                _SLICE_LABELS.get(o) or sim_tuning.axis_tick(name, values[o])
            ),
            key=widget,
            help=f"The heatmaps show {on_heatmap}, each square its profit a session. A value "
            f"of {param} draws the grid at that value. **Best Sharpe**, **Best profit** and "
            f"**Best win rate** draw each square at whichever {param} has the highest Sharpe "
            "ratio, profit or win rate in that square, so two squares can be at different "
            "values — the hover names each one's. A square with no Sharpe ratio or win rate "
            f"at any value (no trades, say) goes by profit. {current_help} **Average** draws "
            f"each square's profit a session and its std averaged over every {param} the "
            "configuration accepts."
            + (
                " With one switch on a best and another on Average, the average comes first: "
                "each square is at the value whose average over the Average parameters is "
                "best. Switches on different bests are settled from the last to the first: "
                "the last one's best at each value of the one before it, then the best of "
                "those."
                if len(axes) > 3 else ""
            ),
        )
        view = default if view is None else view
        views.append(values.index(own) if view == _SLICE_CURRENT else view)
    return views


def _tuning_view_heatmap(
    cells: list[dict], axes: list[dict], marks: dict, title: str, view,
    clickable: bool = False, members: "set[str] | None" = None,
) -> go.Figure:
    """`_tuning_heatmap` for a grid of any size, every axis past the second
    drawn as `view` says (`tuning.slice_views`) -- a merged job's collapsed
    over each square's own combinations (`members`, `tuning.grid_members`).

    Every mark is outlined wherever it sits on the first two axes, whatever
    the view (since 2026-10-28, the user's: the best Sharpe ratio and win
    rate mostly sit at another value of the third parameter than the one the
    heatmaps open on, and went unseen). On a slice, a mark held at another
    value of an axis says which in its legend label, "Best Sharpe (Stop loss
    0.30)": its square's number is the slice's, not its own.

    `clickable` lets a click name the square's configuration: the values the
    axes are held at, and on a best view the values it won at. A square with an
    axis on Average is several configurations, so it names none.
    """
    cells = sim_tuning.with_session_stats(cells)
    if len(axes) < 3:
        config_of = (lambda cell: cell["overrides"]) if clickable else None
        return _tuning_heatmap(cells, axes, marks, title, config_of=config_of)
    views = sim_tuning.slice_views(view, axes)
    held: dict = {}
    titles = [title]
    for axis, v in zip(axes[2:], views):
        name, param = axis["name"], _tuning_param_label(axis["name"])
        if v in sim_tuning.SLICE_BESTS:
            titles.append(f"{param} at {_slice_best_phrase(v)}")
        elif v == sim_tuning.SLICE_MEAN:
            titles.append(f"average over {param}")
        else:
            held[name] = axis["values"][int(v)]
            titles.append(f"{param} {sim_tuning.axis_tick(name, held[name])}")
    shown = {}
    for label, o in marks.items():
        o = o or {}
        if any(name not in o for name in held):
            continue
        away = [
            f"{_tuning_param_label(name)} {sim_tuning.axis_tick(name, o[name])}"
            for name, value in held.items() if o[name] != value
        ]
        shown[f"{label} ({', '.join(away)})" if away else label] = o
    metric_label, config_of = None, None
    if sim_tuning.SLICE_MEAN in views:
        metric_label = f"Average {sim_tuning.METRICS[_TUNING_HEAT_METRIC].lower()}"
    elif clickable:
        config_of = lambda cell: {  # noqa: E731
            **cell["overrides"], **held, **(cell.get("best_of") or {}).get("values", {}),
        }
    return _tuning_heatmap(
        sim_tuning.slice_cells(cells, axes, views, _TUNING_HEAT_METRIC, members), axes[:2], shown,
        " · ".join(titles), metric_label=metric_label, config_of=config_of,
    )


def _tuning_square_text(metric: str, cell: dict) -> str:
    """A scored square's label: its `metric`, and under it the session spread
    (`tuning.session_std`) when it has one."""
    text = _tuning_metric_text(metric, cell[metric])
    std = sim_tuning.session_std(cell)
    return text if std is None else f"{text}<br>±{std:,.0f}"


def _tuning_hover_data(cell: "dict | None", metric: str = "per_session") -> list:
    """[`metric` and the session spread, the total and a line on days and
    datasets, a line on the parameters past the second] for one cell's hover.

    The third line is empty except on a collapsed view (`tuning.slice_cells`):
    which values of the collapsed parameters a square's best is at and what
    it is the best by, and what its average is over.

    Formatted here rather than in the hovertemplate: plotly ignores a format
    spec on a heatmap's nested `customdata`.
    """
    if not sim_tuning.is_scored(cell):
        return ["", "", ""]
    best_of, mean_of = cell.get("best_of"), cell.get("mean_of")
    if mean_of:
        note = f"{cell['days_traded']:g}/{cell['days']} days traded on average"
    else:
        note = f"{cell['days_traded']}/{cell['days']} days traded"
    if "datasets" in cell:
        note += f" · in profit on {cell['datasets_up']}/{cell['datasets']} datasets"
    further = []
    if best_of:
        won, at = best_of["values"], {}
        for name, value in won.items():
            at.setdefault(best_of["by"][name], []).append(
                f"{_tuning_param_label(name)} {sim_tuning.axis_tick(name, value)}"
            )
        line = " · ".join(
            _slice_best_phrase(view)
            # The one number a square and its hover do not show otherwise.
            + (f" ({sim_tuning.win_rate(cell):.0f}%)" if view == sim_tuning.SLICE_WIN_RATE else "")
            + f" at {', '.join(params)}"
            for view, params in at.items()
        )
        further.append(
            line[0].upper() + line[1:]
            + f" (of {best_of['count']} {'values' if len(won) == 1 else 'combinations'})"
        )
    if mean_of:
        over = " × ".join(_tuning_param_label(name) for name in mean_of["names"])
        line = (
            f"Average of {mean_of['count']} {over} "
            f"{'values' if len(mean_of['names']) == 1 else 'combinations'}: "
            f"{_tuning_metric_text(metric, mean_of['low'])} to "
            f"{_tuning_metric_text(metric, mean_of['high'])}"
        )
        if mean_of["of"] > mean_of["count"]:
            line += f" ({mean_of['of'] - mean_of['count']} refused or errored, left out)"
        further.append(line)
    third = "<br>".join(further)
    std, sharpe = sim_tuning.session_std(cell), sim_tuning.sharpe(cell)
    value = (
        _tuning_metric_text(metric, cell[metric])
        + (f" · std {std:,.0f}" if std is not None else "")
        + (f" · Sharpe {sharpe:+.2f}" if sharpe is not None else "")
    )
    total = f"Total {cell['profit']:+,.0f} · return {cell['return_pct']:+.2f}%"
    return [value, f"{total}<br>{note}", third]


# What the heatmaps are coloured by: the total over the number of sessions, so
# a grid of one week and the sum of five read in the same units.
_TUNING_HEAT_METRIC = "per_session"

# How each mark is drawn, by its label: (colour, dash, symbol, size). A
# heatmap frames its square in the colour and dash; a one-parameter grid's bar
# carries the open symbol, at its size, at its top. Colours off the heatmaps'
# red-yellow-green scale, and a dash or a shape as well, because marks share a
# square often -- the best profit and the best Sharpe ratio most of all. The
# current configuration keeps the pink the job's base used to have, the best
# profit the blue the pick used to have.
_TUNING_MARK_STYLES = {
    "Current configuration": ("#ffabab", "solid", "square-open", 22),
    "Best profit": ("#0068c9", "solid", "square-open", 16),
    "Best Sharpe": ("#7c4dff", "dash", "diamond-open", 20),
    "Best win rate": ("#00e5ff", "dot", "circle-open", 13),
    "Selected": (_TUNING_SELECTED_COLOR, "solid", "square-open", 10),
}

# A heatmap frame's half width and height, in squares, and how much further in
# each frame sharing a square sits. Taller steps than wide: squares are wider
# than they are tall.
_TUNING_FRAME_HALF = 0.47
_TUNING_FRAME_STEP = (0.07, 0.13)
# What every frame is drawn over, so a pale one still shows on a pale square:
# the page's own background.
_TUNING_FRAME_UNDERLAY = PALETTE["bg"]


def _tuning_mark_style(label: str) -> tuple:
    """A mark's (colour, dash, symbol, size): "Best Sharpe (Stop loss 0.30)",
    a mark on another slice (`_tuning_view_heatmap`), is drawn as its mark."""
    return next(
        (style for name, style in _TUNING_MARK_STYLES.items() if label.startswith(name)),
        (PALETTE["text"], "solid", "square-open", 16),
    )


def _tuning_heatmap(
    cells: list[dict], axes: list[dict], marks: dict, title: str,
    metric: str = _TUNING_HEAT_METRIC,
    metric_label: "str | None" = None,
    config_of: "Callable[[dict], dict] | None" = None,
) -> go.Figure:
    """The grid coloured by `metric`; `marks` outlines named cells (the current
    settings, the bests, the square clicked), each as `_tuning_mark_style`
    draws its label.

    Cells come with their session stats (`tuning.with_session_stats`): each
    square is labelled with its profit a session and, under it, the standard
    deviation of its sessions' profits -- a bar's is its error bar. The hover
    adds the total and the return: the total is what the best profit is
    ranked on, the return is what it means against the cash.
    A grid of three or four axes comes here already sliced to its first two
    (`_tuning_view_heatmap`), and the hover then says what was done with the
    others.

    With `config_of`, a square can be clicked: each scored one carries its
    configuration (`config_of(cell)`, as JSON) as a fourth customdata entry,
    which `_tuning_on_click` reads. Plotly selects points of scatter-like
    traces only, never a heatmap's squares, so a clickable heatmap gets an
    invisible marker at each square's centre, and the hover moves onto those
    markers. With no limit on the hover distance the nearest centre answers,
    and on a grid that is the square under the cursor.
    """
    by_key = {sim_tuning.overrides_key(c["overrides"]): c for c in cells}

    def cell_at(overrides: dict) -> "dict | None":
        return by_key.get(sim_tuning.overrides_key(overrides))

    def custom_of(cell: "dict | None") -> list:
        data = _tuning_hover_data(cell, metric)
        if config_of is not None and sim_tuning.is_scored(cell):
            data.append(json.dumps(config_of(cell)))
        return data

    metric_label = metric_label or sim_tuning.METRICS[metric]
    collapsed = any(c.get("best_of") or c.get("mean_of") for c in cells)
    hover_tail = (
        f"{metric_label}: %{{customdata[0]}}<br>%{{customdata[1]}}"
        + ("<br>%{customdata[2]}" if collapsed else "") + "<extra></extra>"
    )
    # A click selects a point in plotly, which dims every other point of every
    # selectable trace until the next run redraws the chart; the outlines and
    # bars keep their look.
    undimmed = dict(marker=dict(opacity=1))
    fig = go.Figure()
    if len(axes) == 1:
        axis = axes[0]
        xs = [sim_tuning.axis_tick(axis["name"], v) for v in axis["values"]]
        found = [cell_at({axis["name"]: value}) for value in axis["values"]]
        ys = [cell[metric] if sim_tuning.is_scored(cell) else None for cell in found]
        stds = [sim_tuning.session_std(cell) for cell in found]
        fig.add_trace(go.Bar(
            x=xs, y=ys, name=metric_label,
            marker_color=[PALETTE["up"] if (y or 0) >= 0 else PALETTE["down"] for y in ys],
            text=[_tuning_metric_text(metric, y) for y in ys], textposition="inside",
            error_y=dict(
                type="data", array=[s or 0 for s in stds], visible=any(stds),
                color=PALETTE["muted"], thickness=1.5,
            ),
            customdata=[custom_of(cell) for cell in found], unselected=undimmed,
            hovertemplate=f"{_tuning_param_label(axis['name'])} %{{x}}<br>" + hover_tail,
        ))
        for label, overrides in marks.items():
            value = (overrides or {}).get(axis["name"])
            if value in axis["values"]:
                y = ys[axis["values"].index(value)]
                color, _, symbol, size = _tuning_mark_style(label)
                fig.add_trace(go.Scatter(
                    x=[sim_tuning.axis_tick(axis["name"], value)], y=[y or 0], mode="markers",
                    name=label, hoverinfo="skip", unselected=undimmed,
                    marker=dict(symbol=symbol, size=size, color=color, line=dict(
                        width=2, color=color)),
                ))
        fig.update_xaxes(title=_tuning_param_label(axis["name"]), type="category")
        fig.update_yaxes(title=metric_label)
    else:
        row_axis, col_axis = axes
        xs = [sim_tuning.axis_tick(col_axis["name"], v) for v in col_axis["values"]]
        ys = [sim_tuning.axis_tick(row_axis["name"], v) for v in row_axis["values"]]
        position = (
            f"{_tuning_param_label(row_axis['name'])} %{{y}}<br>"
            f"{_tuning_param_label(col_axis['name'])} %{{x}}<br>"
        )
        z, text, custom = [], [], []
        # The clickable overlay's markers, one per square, flat.
        point_x, point_y, point_text, point_custom, point_hover = [], [], [], [], []
        for row_value, y in zip(row_axis["values"], ys):
            z_row, text_row, custom_row = [], [], []
            for col_value, x in zip(col_axis["values"], xs):
                cell = cell_at({row_axis["name"]: row_value, col_axis["name"]: col_value})
                if sim_tuning.is_scored(cell):
                    z_row.append(cell[metric])
                    text_row.append(_tuning_square_text(metric, cell))
                    hover = hover_tail
                else:
                    z_row.append(None)
                    text_row.append("×" if cell and "invalid" in cell else "")
                    hover = (
                        "Not replayed yet" if cell is None
                        else "Refused by the configuration" if "invalid" in cell
                        else "The replay ended with an error"
                    ) + "<extra></extra>"
                custom_row.append(custom_of(cell))
                point_x.append(x)
                point_y.append(y)
                point_text.append(text_row[-1])
                point_custom.append(custom_row[-1])
                point_hover.append(position + hover)
            z.append(z_row)
            text.append(text_row)
            custom.append(custom_row)
        centred = metric in ("profit", "per_session", "return_pct", "worst_day")
        fig.add_trace(go.Heatmap(
            z=z, x=xs, y=ys, text=text, texttemplate="%{text}", colorscale="RdYlGn",
            zmid=0 if centred else None, hoverongaps=False, customdata=custom,
            colorbar=dict(title=metric_label),
            hovertemplate=position + hover_tail,
            hoverinfo="skip" if config_of is not None else None,
        ))
        if config_of is not None:
            fig.add_trace(go.Scatter(
                x=point_x, y=point_y, mode="markers", name="", showlegend=False,
                marker=dict(size=1, opacity=0), unselected=dict(marker=dict(opacity=0)),
                text=point_text, customdata=point_custom, hovertemplate=point_hover,
            ))
            fig.update_layout(hoverdistance=-1, dragmode="zoom")
        # A mark is a frame on its square's own border -- the square's size
        # whatever the grid's, and clear of its numbers -- in the order `marks`
        # lists them, each frame on a square already framed a step further in.
        # A category axis places a shape by the category's index. Every frame
        # first gets a solid dark underlay a little wider than itself, then
        # every frame its colour on top: the pale ones (the current
        # configuration's pink, the win rate's cyan) were lost on the scale's
        # pale yellows and greens. The legend entry is an empty line trace in
        # the frame's colour and dash.
        framed: dict = {}
        frames = []
        for label, overrides in marks.items():
            overrides = overrides or {}
            row_value, col_value = overrides.get(row_axis["name"]), overrides.get(col_axis["name"])
            if row_value in row_axis["values"] and col_value in col_axis["values"]:
                at = (col_axis["values"].index(col_value), row_axis["values"].index(row_value))
                level = framed[at] = framed.get(at, -1) + 1
                half_x = _TUNING_FRAME_HALF - _TUNING_FRAME_STEP[0] * level
                half_y = _TUNING_FRAME_HALF - _TUNING_FRAME_STEP[1] * level
                box = dict(
                    type="rect", xref="x", yref="y",
                    x0=at[0] - half_x, x1=at[0] + half_x, y0=at[1] - half_y, y1=at[1] + half_y,
                )
                frames.append((label, box))
        for _, box in frames:
            fig.add_shape(**box, line=dict(color=_TUNING_FRAME_UNDERLAY, width=5))
        for label, box in frames:
            color, dash, _, _ = _tuning_mark_style(label)
            fig.add_shape(**box, line=dict(color=color, width=3, dash=dash))
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="lines", name=label, hoverinfo="skip",
                line=dict(color=color, width=3, dash=dash),
            ))
        # The whole grid, in grid order, even while cells are still missing --
        # a category axis otherwise shows only the values something was drawn at.
        fig.update_xaxes(
            title=_tuning_param_label(col_axis["name"]), type="category",
            categoryorder="array", categoryarray=xs,
        )
        fig.update_yaxes(
            title=_tuning_param_label(row_axis["name"]), type="category",
            categoryorder="array", categoryarray=ys,
        )
    fig.update_layout(title=title, legend=dict(orientation="h", y=-0.25))
    return chart_layout(fig, height=440)


def _tuning_options(job: dict, chosen: "dict | None") -> "list[tuple[list[str], dict]]":
    """The configurations worth a look, as (roles, configuration), in the
    heatmaps' legend order (`_tuning_result_marks`): the current
    configuration, the best profit, Sharpe ratio and win rate, and the one
    selected. A configuration playing several roles is one option."""
    options: dict = {}
    for label, overrides in _tuning_result_marks(job, chosen).items():
        key = sim_tuning.overrides_key(overrides)
        options.setdefault(key, ([], overrides))[0].append(label)
    return list(options.values())


def _tuning_option_rows(
    job: dict, chosen: "dict | None" = None
) -> "tuple[list[dict], list[dict]]":
    """The options table, a row per option (`_tuning_options`), and each
    row's configuration in the same order.

    A row is the option's swept values, then over every session of every
    dataset (`tuning.summed_cell`) its profit and return a session, Sharpe
    ratio, win rate, days and worst day, then its profit a session on each
    dataset, oldest first. A session's rather than a total (since 2026-10-27,
    the user's: datasets of different lengths were not comparable as totals),
    every session counted, traded or not -- the heatmaps' *Profit a session*
    (`tuning.daily_profit`). A combination not yet replayed on every dataset
    has no sum, so its numbers are blank.
    """
    spec = job["spec"]
    names = sim_tuning.dataset_names(spec, by_date=True)
    rows, configs = [], []
    for roles, overrides in _tuning_options(job, chosen):
        total = sim_tuning.summed_cell(job, overrides)
        scored = sim_tuning.is_scored(total) and bool(total.get("days"))
        row = {"option": " · ".join(roles)}
        row.update({
            _tuning_param_label(a["name"]): overrides.get(a["name"]) for a in spec["axes"]
        })
        row.update(
            profit=sim_tuning.daily_profit(total) if scored else None,
            return_pct=total["return_pct"] / total["days"] if scored else None,
            sharpe=sim_tuning.sharpe(total) if scored else None,
            win_rate=sim_tuning.win_rate(total) if scored else None,
            wins=(
                f"{total['wins']} of {total['round_trips']}"
                if scored and total.get("round_trips") is not None else "—"
            ),
            days=(
                f"{total['days_up']} up · {total['days_traded']} traded / {total['days']}"
                if scored else "—"
            ),
            worst_day=total["worst_day"] if scored else None,
        )
        if len(names) > 1:
            row["datasets_up"] = (
                f"{total['datasets_up']} of {total['datasets']}" if scored else "—"
            )
        for index, name in enumerate(names):
            part = sim_tuning.cell_at(job, name, overrides)
            row[f"ds_{index}"] = (
                sim_tuning.daily_profit(part)
                if sim_tuning.is_scored(part) and part.get("days") else None
            )
        rows.append(row)
        configs.append(overrides)
    return rows, configs


# What a setting the selected configuration changes is tinted in: its outline
# colour on the heatmaps, faint enough to read through in either theme.
_TUNING_CHANGED_TINT = "background-color: rgba(224, 64, 251, 0.25)"


def _tuning_current_origin(model_key: str, ticker: str) -> str:
    """Where a pair's current configuration comes from
    (`apple_trader.default_config`), in words: when it was set and from which
    job -- for MedianMove or HiLo Next with none of its own, its HighLow model's
    (`base_record`), HiLo Next's entry being Next2h's -- or the shipped defaults."""
    _, based_on = base_record(model_key, ticker)
    current = base_configs.entry(based_on, ticker) if based_on else None
    gate = apple_models.gate_of(model_key) if based_on != model_key else None
    entry = f" with {_apple_model_label(gate)}'s entry" if gate else ""
    if current is None:
        return f"the shipped defaults{entry}"
    source = current.get("source") or {}
    origin = f" from job `{source['job_id']}`" if source.get("job_id") else ""
    whose = "" if based_on == model_key else f"{_apple_model_label(based_on)}'s current configuration, "
    return f"{whose}the one set {str(current.get('set_at', ''))[:10]}{origin}{',' if entry else ''}{entry}"


def _render_tuning_config_compare(job: dict, chosen: dict) -> None:
    """The pair's current configuration -- what a new run of it starts from
    now (`apple_trader.default_config`): the one set here, else the shipped
    defaults -- and the selected one side by side in words, setting by
    setting (`tuning.compare_settings`), what the selected one changes
    tinted, folded away above a caption naming what changed."""
    spec = job["spec"]
    try:
        other = sim_tuning.make_config(spec["base"], chosen)
    except (TypeError, ValueError):
        return
    model_key, ticker = other.model_key, other.ticker
    current = default_config(ticker, model_key)
    rows = sim_tuning.compare_settings(current, other)
    # The section once per group, as the form heads it, not on every row.
    for row, before in zip(rows, [None, *rows]):
        row["group"] = row["section"] if before is None or before["section"] != row["section"] else ""
    frame = pd.DataFrame({
        "": [r["group"] for r in rows],
        "Setting": [r["setting"] for r in rows],
        "Current": [r["base"] if r["base"] is not None else "—" for r in rows],
        "Selected": [r["other"] if r["other"] is not None else "—" for r in rows],
    })
    # Folded away: the caption below says what changed, and the whole table is
    # wanted only to read a setting in full.
    with st.expander("Configuration: current vs selected"):
        # A static table rather than a dataframe: it wraps a long value instead
        # of cutting it off, and a comparison is read whole, never sorted or
        # scrolled.
        st.table(
            frame.style.apply(
                lambda r: [_TUNING_CHANGED_TINT if rows[r.name]["changed"] else ""] * len(r),
                axis=1,
            ),
            hide_index=True,
        )
    changed = [r["setting"].lower() for r in rows if r["changed"]]
    st.caption(
        f"The current configuration is {_tuning_current_origin(model_key, ticker)}. "
        + (
            f"The selected one changes {len(changed)} setting"
            f"{'' if len(changed) == 1 else 's'} of it, tinted: {', '.join(changed)}."
            if changed else "The selected one is the current configuration."
        )
    )
    agent_note(
        "Set these in an Apple Trader setup in SimLab's Simulate tab to replay it with its "
        "full ledger, charts and decisions."
    )


def _render_tuning_set_base(job: dict, chosen: dict) -> None:
    """"Set as current configuration": the selected configuration becomes what
    every new run of its (model, ticker) pair starts from, in the live app's
    Apple Trader and Orchestra forms, in SimLab's Simulate and in this app's Tuning form
    -- stored as the pair's base (`base_configs`). Beside it, what that would
    change, and the way back to the shipped defaults.

    The whole configuration is kept, not only the swept values: the selected
    combination was measured under every other setting of the job too.
    """
    job_id = job["job_id"]
    try:
        config = sim_tuning.make_config(job["spec"]["base"], chosen)
    except (TypeError, ValueError):
        return
    record = rule_agent(APPLE_TRADER_KEY).to_record(config)
    model_key, ticker = config.model_key, config.ticker
    pair = f"{_apple_model_label(model_key)} on {ticker}"
    current = base_configs.entry(model_key, ticker)
    is_current = current is not None and (
        base_configs.digest(current["config"]) == base_configs.digest(record)
    )
    refusal = (
        "The job is still running." if job["status"] == sim_tuning.RUNNING
        else base_error(config)
    )
    with st.container(horizontal=True, vertical_alignment="center"):
        set_clicked = st.button(
            "Set as current configuration", icon=":material/push_pin:",
            key=f"tune_set_base_{job_id}", disabled=is_current or bool(refusal),
            help=f"Make the selected configuration what every new run of {pair} starts "
            "from: the live app's Apple Trader and Orchestra forms and SimLab's Simulate "
            "and Tuning forms open on it, open pages included. The whole configuration is "
            "kept, not only the values swept here, its days-off rule included — with any "
            "kind of special day unticked above. Nothing already running or already "
            "stored changes.",
        )
        clear_clicked = current is not None and st.button(
            "Restore shipped defaults", icon=":material/restart_alt:",
            key=f"tune_clear_base_{job_id}",
            help=f"New runs of {pair} start from "
            + (
                f"{_apple_model_label(parent)}'s configuration on {ticker} again"
                + (
                    f", with {_apple_model_label(gate)}'s entry."
                    if (gate := apple_models.gate_of(model_key)) else "."
                )
                if (parent := apple_models.rules_of(model_key, ticker))
                else "the defaults the code ships again."
            ),
        )
    starts = _tuning_current_origin(model_key, ticker)
    if is_current:
        st.caption(
            f":material/check_circle: The selected configuration is {pair}'s current "
            f"configuration (set {str(current.get('set_at', ''))[:10]}): new runs of the "
            "pair start from it."
        )
    elif refusal:
        st.caption(
            ":material/block: The selected configuration cannot be made current. "
            f"{refusal} New runs of {pair} start from {starts}."
        )
    else:
        changes = apple_trader_ui.config_changes(config, default_config(ticker, model_key), "now")
        st.caption(
            f"New runs of {pair} start from {starts}. "
            + (
                f"Setting the selected configuration changes {'; '.join(changes)}."
                if changes else "The selected configuration starts from the same one."
            )
        )
    if set_clicked:
        base_configs.set_base(record, source={
            "job_id": job_id, "overrides": chosen, "label": "selected",
            # The special sessions switched off on the job's results, which
            # the record's days-off rule (`skip_events`) now sits out.
            "left_out_days": list(job.get("excluded_days") or ()),
        })
        st.toast(f"{pair} now starts from the selected configuration.", icon=":material/push_pin:")
        st.rerun()
    if clear_clicked:
        base_configs.clear(model_key, ticker)
        st.toast(
            f"{pair} starts from {_tuning_current_origin(model_key, ticker)} again.",
            icon=":material/restart_alt:",
        )
        st.rerun()


def _tuning_usd(value: float, cents: bool = False) -> str:
    """A signed dollar amount for markdown: `+$134`, `−$517` (`+$82.40` with cents).

    The `$` is escaped because Streamlit's markdown reads a pair of bare dollar
    signs as a formula and typesets everything between them.
    """
    return f"{'+' if value >= 0 else '−'}\\${abs(value):,.{2 if cents else 0}f}"


_TUNING_WIN_RATE_HELP = (
    "Share of round trips that made money, fees included, before the spread and slippage "
    "set above. A round trip runs from the "
    "buy that opens a flat book to the sell that flattens it, however many rungs and "
    "partial takes it had. Blank for a cell replayed before round trips were counted."
)
_TUNING_SHARPE_HELP = (
    f"Annualized Sharpe ratio: profit a session ÷ its std × √{sim_tuning.TRADING_DAYS}, every "
    "session counted, traded or not, the risk-free rate taken as zero. On one week's five "
    "sessions it is a rough read; the sum's is over every session of every dataset."
)


def _tuning_cell_rows(job: dict) -> list[dict]:
    """Every summed combination, the most total profit first, with each
    dataset's share."""
    names = sim_tuning.dataset_names(job["spec"], by_date=True)
    per_dataset = [
        {sim_tuning.overrides_key(c["overrides"]): c for c in job["cells"].get(name) or ()}
        for name in names
    ]
    rows = []
    for cell in sim_tuning.summed_cells(job):
        if not sim_tuning.is_scored(cell):
            continue
        key = sim_tuning.overrides_key(cell["overrides"])
        row = {
            _tuning_param_label(name): value for name, value in cell["overrides"].items()
        }
        row.update(
            profit=cell["profit"], return_pct=cell["return_pct"],
            sharpe=sim_tuning.sharpe(cell), trades=cell["trades"],
            win_rate=sim_tuning.win_rate(cell),
            days_up=cell["days_up"], days_traded=cell["days_traded"],
            worst_day=cell["worst_day"],
        )
        for index, found in enumerate(per_dataset):
            part = found.get(key)
            row[f"ds_{index}"] = part["profit"] if sim_tuning.is_scored(part) else None
        row["source"] = (
            f"{cell['reused']} of {cell['datasets']} from stored runs" if cell["reused"]
            else "swept"
        )
        rows.append(row)
    rows.sort(key=lambda r: r["profit"], reverse=True)
    return rows


def _tuning_session_bars(symbol: str, feed: str, days: list[str]) -> dict[str, dict]:
    """Each session's stored daily bar (o, h, l, c), keyed by ET date.

    Daily bars are stamped at midnight exchange time in UTC (04:00Z or 05:00Z),
    so the session a bar belongs to is its date in ET, not in UTC. A day with no
    stored daily bar is left out rather than drawn as an empty candle.
    """
    wanted = set(days)
    bars = {}
    for bar in sim_data.load_daily_bars(symbol, feed):
        day = pd.Timestamp(bar["t"]).tz_convert(MARKET_TZ).date().isoformat()
        if day in wanted:
            bars[day] = {k: bar[k] for k in ("o", "h", "l", "c")}
    return bars


_BIAS_MARK = {
    "bullish": ("▲", PALETTE["up"]),
    "neutral": ("→", PALETTE["muted"]),
    "bearish": ("▼", PALETTE["down"]),
}


def _tuning_color(index: int) -> str:
    """One dataset's colour, in the order the job shows them (oldest first)."""
    return _DRIFT_SERIES_COLORS[index % len(_DRIFT_SERIES_COLORS)]


def _tuning_shown_days(job: dict, chosen: "dict | None" = None) -> dict[str, list[str]]:
    """{feed: sessions the selected configuration (`chosen`) was scored on}
    across every dataset of the job; empty with nothing selected."""
    by_feed: dict[str, list[str]] = {}
    for dataset in job["spec"]["datasets"]:
        cell = _tuning_shown_cell(job, dataset["name"], chosen)
        if sim_tuning.is_scored(cell):
            by_feed.setdefault(dataset["feed"], []).extend(cell["daily"])
    return by_feed


def _tuning_session_context(job: dict, chosen: "dict | None" = None) -> dict:
    """The VIX open and the pre-market bias of every session the selected
    configuration (`chosen`) was scored on.

    The biases are only read from the briefings already cached
    (`session_context`), from the provider/model that covers the most of these
    sessions; the Tuning tab never writes one -- a briefing is an LLM call. A
    session without a cached briefing shows "no bias".
    """
    symbol = job["spec"]["base"]["ticker"]
    days = sorted({d for ds in _tuning_shown_days(job, chosen).values() for d in ds})
    # On a tie, the briefings this tab used to write: the env's provider.
    briefer = sim_session.briefing_provider()
    source, biases = sim_session.cached_biases(
        symbol, days, prefer=briefer[:2] if briefer else None
    )
    return {
        "vix": sim_session.vix_opens(days),
        "biases": biases,
        "provider": f"{source[0]} · {source[1]}" if source else None,
        "missing": [d for d in days if d not in biases],
    }


@st.cache_data(show_spinner="Forecasting each session's day range…")
def _tuning_forecast(symbol: str, model_key: str, feed: str, day: str, signature: tuple) -> dict:
    """One session's morning forecast of its high and low, as the replay made it.

    The stored tape's opening minutes `_overlay_day` hands the overlays, so the
    range is the one every cell's levels hung off at 09:35, whatever the
    configuration did with it afterwards. `signature`
    (`drift.signature`) is the half of the key that moves when the store or
    the model does; a day with no forecast is cached with its reason, as
    `_overlay_day` caches its notes.
    """
    session = date.fromisoformat(day)
    market = SimMarket([symbol], [session], feed)
    result = model_overlays.session_forecast(
        model_key, symbol, market.series[symbol].minute_bars, session_date=session,
    )
    forecast = result["forecast"]
    bars = market.series[symbol].minute_bars
    return {
        "high": float(forecast["pred_high"]) if forecast else None,
        "low": float(forecast["pred_low"]) if forecast else None,
        "made_at": f"{pd.Timestamp(result['made_at']):%H:%M}" if forecast else None,
        "problem": result["problem"],
        "overlay": result["overlay"],
        # When the tape first went outside it, for the breach-day switches.
        "breach": sim_special.forecast_breach(
            bars, forecast["pred_high"], forecast["pred_low"], result["made_at"],
        ) if forecast else None,
    }


def _tuning_forecasts(job: dict, chosen: "dict | None" = None) -> dict:
    """{"days": {day: forecast}, "overlay", "notes"} for every session the
    selected configuration (`chosen`) was scored on, from the model that
    configuration trades on."""
    spec = job["spec"]
    symbol = spec["base"]["ticker"]
    shown = chosen or {}
    # The model whose forecast the levels hang off, which is also whose saved
    # file the cache key reads.
    model_key = model_overlays.trader_model(
        sim_tuning.make_config(spec["base"], shown), symbol
    )
    out = {"days": {}, "overlay": None, "notes": []}
    missing: dict[str, str] = {}
    for feed, days in _tuning_shown_days(job, chosen).items():
        signature = sim_drift.signature(model_key, symbol, feed)
        for day in days:
            found = _tuning_forecast(symbol, model_key, feed, day, signature)
            out["overlay"] = found["overlay"]
            if found["high"] is None:
                missing[day] = found["problem"]
            else:
                out["days"][day] = found
    if missing:
        first = min(missing)
        out["notes"].append(
            f"No predicted range for {len(missing)} session(s) — {first}: {missing[first]}"
        )
    return out


def _tuning_day_label(day: str, context: dict) -> str:
    lines = [day]
    record = context["biases"].get(day)
    if record:
        icon, color = _BIAS_MARK.get(record["bias"], ("?", PALETTE["muted"]))
        lines.append(f"<span style='color:{color}'>{icon} {record['bias']}</span>")
    else:
        lines.append(f"<span style='color:{PALETTE['muted']}'>no bias</span>")
    vix = context["vix"].get(day)
    lines.append(f"VIX {vix:.1f}" if vix is not None else "VIX –")
    return "<br>".join(lines)


def _tuning_day_hover(day: str, context: dict) -> str:
    record = context["biases"].get(day)
    vix = context["vix"].get(day)
    bias = f"{record['bias']} ({record['confidence']} confidence)" if record else "no briefing"
    return f"pre-market: {bias}<br>VIX open: " + (f"{vix:.2f}" if vix is not None else "–")


def _tuning_forecast_hover(forecast: dict, bar: "dict | None") -> str:
    lines = [
        f"predicted {forecast['low']:.2f} – {forecast['high']:.2f} "
        f"(forecast at {forecast['made_at']})"
    ]
    if bar is not None:
        lines.append(f"actual {bar['l']:.2f} – {bar['h']:.2f}")
        lines.append(
            f"actual − predicted: high {bar['h'] - forecast['high']:+.2f}, "
            f"low {bar['l'] - forecast['low']:+.2f}"
        )
    return "<br>".join(lines)


def _tuning_move_hover(bar: dict) -> str:
    """A session's open → close and high − low, in dollars and against its open."""
    move, span = bar["c"] - bar["o"], bar["h"] - bar["l"]
    return (
        f"open {bar['o']:.2f} → close {bar['c']:.2f}: {move:+.2f} ({move / bar['o']:+.2%})"
        f"<br>high {bar['h']:.2f} − low {bar['l']:.2f}: {span:.2f} "
        f"({span / bar['o']:.2%} of the open)"
    )


def _tuning_daily_chart(
    job: dict,
    context: "dict | None" = None,
    chosen: "dict | None" = None,
    forecasts: "dict | None" = None,
) -> go.Figure:
    """The selected configuration's (`chosen`'s) profit per session over the
    daily candles, and under them each session's open → close and high − low;
    the market panels alone with nothing selected. `forecasts`
    (`_tuning_forecasts`) boxes each session's predicted high and low behind
    its candle."""
    spec = job["spec"]
    symbol = spec["base"]["ticker"]
    context = context or {"vix": {}, "biases": {}}
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        row_heights=[0.34, 0.34, 0.16, 0.16],
    )
    bars: dict[str, dict] = {}
    for index, dataset in enumerate(sim_tuning.chronological(spec["datasets"])):
        cell = _tuning_shown_cell(job, dataset["name"], chosen)
        if not sim_tuning.is_scored(cell):
            continue
        days = list(cell["daily"])
        found = _tuning_session_bars(symbol, dataset["feed"], days)
        bars.update(found)
        # The day's move and range ride along, so one hover on a profit
        # reads it against what the market did.
        fig.add_trace(go.Bar(
            x=days, y=[cell["daily"][d] for d in days],
            name=f"Selected on {dataset['name']}", marker_color=_tuning_color(index),
            hovertext=[
                _tuning_day_hover(d, context)
                + (f"<br>{_tuning_move_hover(found[d])}" if d in found else "")
                for d in days
            ],
        ), row=1, col=1)
    predicted = (forecasts or {}).get("days") or {}
    if predicted:
        # A box from the predicted low to the predicted high, behind the candle:
        # a wick through its lid or floor is the session trading outside the
        # forecast. Added before the candles so they draw over it.
        overlay = forecasts["overlay"]
        color = MODEL_OVERLAY_COLORS[overlay]
        days = sorted(predicted)
        fig.add_trace(go.Bar(
            x=days,
            base=[predicted[d]["low"] for d in days],
            y=[predicted[d]["high"] - predicted[d]["low"] for d in days],
            width=0.7,
            name=model_overlays.label(overlay),
            marker=dict(color=_rgba(color, 0.18), line=dict(color=color, width=1.5)),
            customdata=[_tuning_forecast_hover(predicted[d], bars.get(d)) for d in days],
            hovertemplate="%{customdata}<extra></extra>",
        ), row=2, col=1)
    if bars:
        days = sorted(bars)
        fig.add_trace(go.Candlestick(
            x=days,
            open=[bars[d]["o"] for d in days],
            high=[bars[d]["h"] for d in days],
            low=[bars[d]["l"] for d in days],
            close=[bars[d]["c"] for d in days],
            name=f"{symbol} daily",
            increasing_line_color=PALETTE["up"],
            decreasing_line_color=PALETTE["down"],
        ), row=2, col=1)
        # The candle's body and its whole length as bars of their own, read
        # off a zero line rather than off the price.
        moves = [bars[d]["c"] - bars[d]["o"] for d in days]
        hover = [_tuning_move_hover(bars[d]) for d in days]
        fig.add_trace(go.Bar(
            x=days, y=moves, name="Open → close", showlegend=False,
            marker_color=[PALETTE["up"] if m >= 0 else PALETTE["down"] for m in moves],
            customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        ), row=3, col=1)
        fig.add_trace(go.Bar(
            x=days, y=[bars[d]["h"] - bars[d]["l"] for d in days], name="High − low",
            showlegend=False, marker_color=PALETTE["muted"],
            customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        ), row=4, col=1)
    fig.update_xaxes(
        type="category", categoryorder="category ascending", gridcolor=PALETTE["grid"],
        rangeslider_visible=False,
    )
    # Each session's label carries what the morning looked like: the pre-market
    # briefing's call and the VIX's opening print. Set on the bottom axis only,
    # the one a shared x shows.
    shown_days = _tuning_shown_days(job, chosen).values()
    all_days = sorted({d for ds in shown_days for d in ds} | set(bars))
    fig.update_xaxes(
        tickvals=all_days, ticktext=[_tuning_day_label(d, context) for d in all_days],
        row=4, col=1,
    )
    fig.update_yaxes(title="Profit ($)", row=1, col=1)
    fig.update_yaxes(title=f"{symbol} ($)", row=2, col=1)
    fig.update_yaxes(title="Open→close", row=3, col=1)
    fig.update_yaxes(title="High−low", rangemode="tozero", row=4, col=1)
    fig.update_yaxes(gridcolor=PALETTE["grid"])
    fig.update_yaxes(zeroline=True, zerolinecolor=PALETTE["muted"], row=3, col=1)
    # The configuration as a subtitle: on the title's line it ran under the
    # chart's toolbar.
    fig.update_layout(
        title=dict(text="Session by session") if chosen is None else dict(
            text="Selected — session by session",
            subtitle=dict(text=_tuning_values_text(chosen)),
        ),
        barmode="group",
    )
    chart_layout(fig, height=760)
    fig.update_layout(margin=dict(t=70, b=80))
    return fig


def _tuning_session_spread(job: dict, chosen: dict) -> "list[tuple[str, float, bool]]":
    """(day, profit, traded) for every session the selected configuration
    (`chosen`) was scored on, dataset by dataset: a session two datasets share
    is in it once for each, as the sum's profit a session and Sharpe ratio
    count it."""
    out = []
    for dataset in sim_tuning.chronological(job["spec"]["datasets"]):
        cell = _tuning_shown_cell(job, dataset["name"], chosen)
        if not sim_tuning.is_scored(cell):
            continue
        traded = sim_tuning.traded_sessions(cell)
        out.extend(
            (day, float(profit), day in traded) for day, profit in sorted(cell["daily"].items())
        )
    return out


def _tuning_bin_width(span: float, count: int) -> float:
    """The round bin width -- 1, 2, 2.5 or 5 × a power of ten dollars --
    nearest to 2√`count` bins (8 to 30) over `span` dollars."""
    target = min(max(round(2 * math.sqrt(count)), 8), 30)
    raw = max(span / target, 0.01)
    power = 10 ** math.floor(math.log10(raw))
    return min((m * power for m in (1, 2, 2.5, 5, 10)), key=lambda w: abs(math.log(w / raw)))


def _tuning_profit_histogram(job: dict, chosen: dict) -> "go.Figure | None":
    """How the selected configuration's (`chosen`'s) session profits spread:
    sessions that bought, binned by their profit with $0 on a bin edge, red
    under it and green over it; the sessions without a trade as a grey bar of
    their own at $0, between the two; the mean and median of every session.
    None with no session scored."""
    spread = _tuning_session_spread(job, chosen)
    if not spread:
        return None
    profits = [profit for _, profit, _ in spread]
    idle = [day for day, _, traded in spread if not traded]
    width = _tuning_bin_width(
        max(0.0, *profits) - min(0.0, *profits), max(len(spread) - len(idle), 1)
    )
    cents = width != round(width)
    usd = lambda v: f"{'+' if v >= 0 else '−'}${abs(v):,.{2 if cents else 0}f}"  # noqa: E731

    def listed(days: "list[str]") -> str:
        """Up to eight of `days`, four to a hover line."""
        lines = [", ".join(days[i:i + 4]) for i in range(0, min(len(days), 8), 4)]
        return "<br>".join(lines) + (f"<br>and {len(days) - 8} more" if len(days) > 8 else "")

    # Rounded before the floor: 0.3 / 0.1 is 2.999… and would land a bin low.
    bins: dict[int, list[str]] = {}
    for day, profit, traded in spread:
        if traded:
            bins.setdefault(math.floor(round(profit / width, 9)), []).append(day)
    fig = go.Figure()
    for name, color, keys in (
        ("Losing sessions", PALETTE["down"], [k for k in sorted(bins) if k < 0]),
        ("Winning sessions", PALETTE["up"], [k for k in sorted(bins) if k >= 0]),
    ):
        if not keys:
            continue
        # Bars narrower than their bin leave a gap at every edge; the one at
        # $0 holds the no-trade bar, so nothing overlaps.
        fig.add_trace(go.Bar(
            x=[(k + 0.5) * width for k in keys], y=[len(bins[k]) for k in keys],
            width=0.7 * width, name=name, marker_color=color,
            customdata=[[f"{usd(k * width)} to {usd((k + 1) * width)}", listed(bins[k])]
                        for k in keys],
            hovertemplate="%{customdata[0]}<br>%{y} session(s):<br>%{customdata[1]}"
            "<extra></extra>",
        ))
    if idle:
        fig.add_trace(go.Bar(
            x=[0.0], y=[len(idle)], width=0.24 * width, name="No trade",
            marker_color=PALETTE["muted"], customdata=[[listed(idle)]],
            hovertemplate="No trade<br>%{y} session(s):<br>%{customdata[0]}<extra></extra>",
        ))
    top = max([len(days) for days in bins.values()] + [len(idle)])
    for name, value, color, dash in (
        ("Mean", statistics.fmean(profits), PALETTE["accent"], "solid"),
        ("Median", statistics.median(profits), PALETTE["orange"], "dash"),
    ):
        fig.add_trace(go.Scatter(
            x=[value, value], y=[0, top * 1.08], mode="lines", name=f"{name} {usd(value)}",
            line=dict(color=color, width=2, dash=dash),
            hovertemplate=f"{name} of every session: {usd(value)}<extra></extra>",
        ))
    fig.add_vline(x=0, line=dict(color=PALETTE["muted"], width=1), layer="below")
    fig.update_layout(
        title=dict(
            text="Selected — profit per session",
            subtitle=dict(text=_tuning_values_text(chosen)),
        ),
        barmode="overlay",
    )
    chart_layout(fig, height=360)
    fig.update_layout(margin=dict(t=70))
    # Plotly.js 3.6 drops a format with a sign in it ("+$,.0f") as a bad one.
    fig.update_xaxes(title="Profit in the session ($)", tickformat="$,.2~f", zeroline=False)
    fig.update_yaxes(
        title="Sessions", rangemode="tozero", tickformat=",d", dtick=1 if top <= 10 else None,
    )
    return fig


def _tuning_spread_caption(job: dict, chosen: dict) -> str:
    """Under the histogram: the session counts it is drawn from, the best and
    the worst."""
    spread = _tuning_session_spread(job, chosen)
    profits = [profit for _, profit, _ in spread]
    traded = [profit for _, profit, done in spread if done]
    up = sum(1 for p in traded if p > 0.005)
    down = sum(1 for p in traded if p < -0.005)
    idle = len(spread) - len(traded)
    return (
        f"{len(spread)} sessions: {up} up, {down} down"
        + (f", {idle} without a trade" if idle else "")
        + f" · best {_tuning_usd(max(profits), cents=True)}, "
        f"worst {_tuning_usd(min(profits), cents=True)}."
    )


def _render_tuning_session_context(
    job: dict, context: dict, chosen: "dict | None" = None
) -> None:
    """Under the chart: where the labels come from, and each morning's briefing,
    beside the selected configuration's (`chosen`'s) profit that day."""
    if not context["biases"]:
        st.caption(
            ":material/info: No cached pre-market briefing for these sessions, so they "
            "carry no bias. The Tuning tab only reads briefings, it never writes them."
        )
        return
    if context["missing"]:
        st.caption(
            f":material/info: {len(context['missing'])} session(s) have no cached "
            f"{context['provider']} briefing and show no bias — the Tuning tab only reads "
            "briefings, it never writes them."
        )
    profit = {}
    for name in sim_tuning.dataset_names(job["spec"]):
        cell = _tuning_shown_cell(job, name, chosen)
        if sim_tuning.is_scored(cell):
            profit.update(cell["daily"])
    rows = [
        {
            "day": day,
            "bias": record["bias"],
            "confidence": record["confidence"],
            "vix_open": context["vix"].get(day),
            "profit": profit.get(day),
            "summary": record["summary"],
        }
        for day, record in sorted(context["biases"].items())
    ]
    with st.expander(
        f"Pre-market briefings ({context['provider']})", icon=":material/wb_twilight:"
    ):
        agent_note(
            "Written as of 09:25 ET each session from what was known then — the daily "
            "closes and SPY/VIX/VIX3M closes before that day, the week's news up to "
            "09:25, and the earnings schedule; no fundamentals, analyst targets or "
            "alternative data, which have no point-in-time history. Read from the cache "
            "(`data/simlab/session_context/briefings/`), never written here: the first "
            "answer cached for a session is the one kept. VIX open is ^VIX's opening "
            "print that day."
        )
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            "day": "Session",
            "bias": "Bias",
            "confidence": "Confidence",
            "vix_open": st.column_config.NumberColumn("VIX open", format="%.2f"),
            "profit": st.column_config.NumberColumn(
                "Selected profit ($)", format="%+.2f"
            ),
            "summary": st.column_config.TextColumn("Summary", width="large"),
        })


def _tuning_special_key(job_id: str, kind: str) -> str:
    """The widget key of one kind of special session's switch on one job."""
    return f"tune_special_{job_id}_{kind}"


def _tuning_special_spec(spec: dict) -> str:
    """What a job's special sessions depend on, as the two caches' key."""
    return json.dumps(
        {"base": {"ticker": spec["base"]["ticker"]}, "datasets": spec["datasets"]},
        sort_keys=True,
    )


@st.cache_data(ttl=600, show_spinner=False)
def _tuning_special_sessions(spec_json: str) -> "list[dict]":
    """`special_days.special_days` for one job. Cached ten minutes: a calendar
    row or a briefing verdict added meanwhile shows by then."""
    return sim_special.special_days(json.loads(spec_json))


@st.cache_data(ttl=600, show_spinner=False)
def _tuning_special_rows(spec_json: str) -> "tuple[list[dict], dict]":
    """(`_tuning_special_sessions`, each earnings row's result) for one job:
    the results may be fetched, so only the job shown asks for them.

    The CPI and jobs-report lookups are not in here -- they are read on every
    run, so a lookup shows the moment it is kept.
    """
    spec = json.loads(spec_json)
    rows = _tuning_special_sessions(spec_json)
    reports = [r["report"] for r in rows if r.get("report")]
    earnings = sim_special.earnings_results(spec["base"]["ticker"], reports) if reports else {}
    return rows, earnings


def _tuning_current_skips(spec: dict) -> "set[str]":
    """The kinds of special session the pair's current configuration sits out."""
    try:
        own = sim_tuning.make_config(spec["base"], {})
        return set(default_config(own.ticker, own.model_key).skip_events or ())
    except (TypeError, ValueError):
        return set()


def _tuning_left_out(job: dict, rows: "list[dict]") -> "list[str]":
    """The kinds of special session (of `rows`) a job is read without: those
    switched off, or while its switches have not been drawn -- every job but
    the one shown -- the ones its current configuration sits out, which is how
    they start. A kind the job itself sat out has no replay to leave out."""
    sat_out = set(job["spec"]["base"].get("skip_events") or ())
    current_skips = _tuning_current_skips(job["spec"])
    found = {r["category"] for r in rows}
    return [
        k for k in event_days.CATEGORIES
        if k in found and k not in sat_out
        and not st.session_state.get(
            _tuning_special_key(job["job_id"], k), k not in current_skips
        )
    ]


def _tuning_days_out(job: dict) -> "set[str]":
    """The sessions `_render_tuning_special_days` reads a job without."""
    rows = _tuning_special_sessions(_tuning_special_spec(job["spec"]))
    left_out = _tuning_left_out(job, rows)
    return {r["day"] for r in rows if r["category"] in left_out}


def _render_tuning_special_days(job: dict) -> dict:
    """The job's special sessions -- earnings, CPI, jobs reports, shocks -- and
    one switch per kind; returns the job as the rest of its results read it.

    Each session shows what was expected, what came and the surprise
    (`special_days.outcome_cells`), and what each option of the table under
    it (`_tuning_options`) -- the current configuration, the bests and the
    one selected -- made on it as replayed, so the sessions read with nothing
    selected too. A kind switched off is left out of everything under it:
    the job comes back as if every configuration had sat those sessions out
    (`tuning.without_days`) -- profits, heatmaps and best options -- with the
    kind in the job's days-off rule, so the selected configuration, and the
    one "Set as current configuration" keeps, sits them out too.

    A kind the job's configuration already sat out has no replay to measure,
    so its switch is off and cannot be turned on. A kind none of the job's
    sessions is has nothing to measure either, and no switch: the job reads
    as the pair's current configuration has it, so a job replayed with no
    days off -- every new one since 2026-11-06 -- does not drop it from the
    configuration "Set as current configuration" keeps.
    """
    spec = job["spec"]
    rows, earnings = _tuning_special_rows(_tuning_special_spec(spec))
    job_id = job["job_id"]
    kinds = [k for k in event_days.CATEGORIES if any(r["category"] == k for r in rows)]
    sat_out = set(spec["base"].get("skip_events") or ())
    measured = [k for k in kinds if k not in sat_out]
    # The switches are drawn below the numbers they change, so their state is
    # read first: last run's, or for a kind never switched, as the pair's
    # current configuration trades -- off for a kind it sits out (since
    # 2026-10-28, the user's: a square made current with a kind switched off
    # came back ticked, so the current configuration was not on the grid).
    current_skips = _tuning_current_skips(spec)
    unmet = [k for k in event_days.CATEGORIES if k in current_skips and k not in kinds]
    if not rows:
        return sim_tuning.without_days(job, (), unmet)
    for kind in measured:
        st.session_state.setdefault(_tuning_special_key(job_id, kind), kind not in current_skips)
    left_out = _tuning_left_out(job, rows)
    days_out = {r["day"] for r in rows if r["category"] in left_out}
    read = sim_tuning.without_days(job, days_out, [*left_out, *unmet])
    # A column per option rather than the selected one's alone (since
    # 2026-11-07, the user's: nothing is selected for them, so the column
    # read None until a square was clicked). The options are the read job's,
    # as the table under this one lists them; what each made is the stored
    # job's, so a session left out still shows what it made as replayed.
    options = _tuning_options(read, _tuning_chosen(read))

    def made(overrides: dict, row: dict) -> "float | None":
        # The first dataset that has the session scored: one not swept yet
        # leaves the session to the next that shares it.
        for name in row["datasets"]:
            cell = sim_tuning.cell_at(job, name, overrides)
            if sim_tuning.is_scored(cell) and row["day"] not in (cell.get("sat_out_days") or ()):
                found = (cell.get("daily") or {}).get(row["day"])
                if found is not None:
                    return found
        return None

    table, impact = [], {}
    for row in rows:
        day, kind = row["day"], row["category"]
        mine = {f"option_{i}": made(overrides, row) for i, (_, overrides) in enumerate(options)}
        status = (
            "never traded" if kind in sat_out
            else "left out" if day in days_out else "counted"
        )
        release = sim_special.release_outcome(kind, day) if kind in sim_special.RELEASES else None
        table.append({
            "day": day, "datasets": ", ".join(row["datasets"]),
            "kind": event_days.LABELS[kind], "event": row["what"],
            **sim_special.outcome_cells(row, earnings),
            "source": ((release or {}).get("sources") or [None])[0],
            **mine, "status": status,
        })
        if kind in measured:
            for column, profit in mine.items():
                by_kind = impact.setdefault(column, {})
                by_kind[kind] = by_kind.get(kind, 0.0) + (profit or 0.0)

    sessions = len({r["day"] for r in rows})
    with st.expander(
        f"Special days — {sessions} session{'s' if sessions != 1 else ''} with earnings, "
        "a CPI or jobs release, or a shock",
        icon=":material/event:", expanded=bool(measured),
    ):
        agent_note(
            "The sessions a days-off rule acts on, found as a replay finds them. Untick a "
            "kind to read everything below — profits, heatmaps and best options — as if "
            "every configuration had sat those sessions out: each one's profit taken out, "
            "the session kept as one that did not trade. The selected configuration then "
            "sits that kind out too, and **Set as current configuration** keeps it so. A "
            "kind the current configuration sits out starts unticked, so the grid opens "
            "as it trades."
        )
        with st.container(horizontal=True):
            for kind in kinds:
                count = len({r["day"] for r in rows if r["category"] == kind})
                label = f"{event_days.LABELS[kind]} ({count})"
                if kind in sat_out:
                    st.checkbox(
                        label, value=False, disabled=True,
                        key=f"tune_special_sat_{job_id}_{kind}",
                        help="This job's configuration sat these sessions out, so it "
                        "never traded them and there is nothing to put back.",
                    )
                else:
                    st.checkbox(
                        label, key=_tuning_special_key(job_id, kind),
                        help="Ticked: counted like any other session. Unticked: every "
                        "configuration below sits these sessions out, and so does the "
                        "selected one.",
                    )
        labels = {f"option_{i}": " · ".join(roles) for i, (roles, _) in enumerate(options)}
        money = st.column_config.NumberColumn
        st.dataframe(
            pd.DataFrame(table), hide_index=True, placeholder="—",
            # What the session made first; where it came from last.
            column_order=[
                "day", "kind", *labels, "status", "measure", "expected", "actual",
                "surprise", "more", "event", "datasets", "source",
            ],
            column_config={
                "day": "Session", "datasets": "Dataset", "kind": "Kind", "event": "Event",
                "measure": "Measure", "expected": "Expected", "actual": "Actual",
                "surprise": "Surprise",
                "more": st.column_config.TextColumn(
                    "Also", help="The release's other figures: actual vs expected (surprise)."
                ),
                "source": st.column_config.LinkColumn(
                    "Source", display_text="page",
                    help="The first page the lookup read, for a CPI or jobs release.",
                ),
                **{
                    column: money(
                        f"{label} ($)", format="%+.2f",
                        help="What this option — a row of the table below — made on the "
                        "session, a session left out too, after the spread and slippage set "
                        "above. — where it never traded the session or has not replayed it yet.",
                    )
                    for column, label in labels.items()
                },
                "status": "Counted",
            },
        )
        if impact:
            st.caption(
                "These sessions made — "
                + "; ".join(
                    f"{labels[column]}: "
                    + ", ".join(
                        f"{event_days.LABELS[kind]} {_tuning_usd(profit)}"
                        for kind, profit in by_kind.items()
                    )
                    for column, by_kind in impact.items()
                )
                + "."
            )
            agent_note(
                "Taking a session out leaves the days after it as replayed: sitting it out "
                "would have sized them from slightly different cash."
            )
        never = [event_days.LABELS[k] for k in kinds if k in sat_out]
        if never:
            st.caption(
                f":material/info: This job's configuration sat out {', '.join(never)} "
                "sessions, so it never traded them. A new job replays every session, so "
                "its results measure them."
            )
        if unmet:
            st.caption(
                ":material/info: No session here is a "
                f"{', '.join(event_days.LABELS[k] for k in unmet)}: the job reads as "
                "the current configuration has it, sitting them out."
            )
        errors_key = f"tune_special_errors_{job_id}"
        for error in st.session_state.get(errors_key, ()):
            st.warning(error)
        missing = sim_special.missing_releases(rows)
        if missing and st.button(
            f"Look up expected and actual figures for {len(missing)} "
            f"release{'s' if len(missing) != 1 else ''}",
            icon=":material/travel_explore:", key=f"tune_special_lookup_{job_id}",
            help=f"Claude ({sim_special.LOOKUP_MODEL}) searches the web for each CPI or "
            "jobs report's consensus and actual figures — about half a minute and \\$0.20 "
            "a release. Each answer is kept, with the pages it came from, and serves "
            "every job.",
        ):
            errors = []
            with st.status("Looking releases up…") as status:
                for kind, day in missing:
                    status.update(label=f"Looking up the {event_days.LABELS[kind]} of {day}…")
                    try:
                        sim_special.lookup_release(kind, day)
                    except Exception as exc:  # noqa: BLE001 -- one failure, not the tab
                        errors.append(f"{event_days.LABELS[kind]} of {day}: {exc}")
            st.session_state[errors_key] = errors
            st.rerun()
    if left_out:
        st.caption(
            f":material/event_busy: Leaving out {len(days_out)} special "
            f"session{'s' if len(days_out) != 1 else ''} "
            f"({', '.join(event_days.LABELS[k] for k in left_out)}): everything below "
            "reads the job as if every configuration had sat "
            f"{'it' if len(days_out) == 1 else 'them'} out."
        )
    return read


def _tuning_breach_key(job_id: str, kind: str) -> str:
    """Where one breach-day switch on one job keeps whether it is ticked.

    Not the checkbox's own key: the checkbox lives inside a lazy expander and
    is not drawn while that is shut, and Streamlit drops a widget's state on
    the first run that does not draw it -- an unticked kind would come back
    ticked as soon as the box was closed, though the reading below goes on
    leaving it out. Nor seeded into a widget key: a value put there on a run
    before the widget exists is not sent to the browser when it is first
    drawn (Streamlit 1.59), which then shows -- and on its next report sends
    back -- its own unticked default. The checkbox is `<this>_box`, drawn from
    this value and writing it back on change (`_keep_tuning_breach_switch`)."""
    return f"tune_breach_{job_id}_{kind}"


def _keep_tuning_breach_switch(key: str) -> None:
    st.session_state[key] = bool(st.session_state[f"{key}_box"])


def _tuning_breach_rows(job: dict) -> "list[dict] | None":
    """One row per session of the job: what the tape did to its morning
    forecast (`special_days.forecast_breach`), or None for a model that makes
    no range forecast -- GoodMoments, Next2h -- where nothing can be
    breached. A hybrid's is its levels model's, which its buy level hangs off.
    Each session's forecast is `_tuning_forecast`'s, cached as the session
    chart caches it."""
    spec = job["spec"]
    symbol = spec["base"]["ticker"]
    try:
        config = sim_tuning.make_config(spec["base"], {})
    except (TypeError, ValueError):
        return None
    model_key = model_overlays.trader_model(config, symbol)
    levels = apple_models.levels_of(model_key) or model_key
    if apple_models.strategy(levels) != apple_models.STRATEGY_DAYRANGE:
        return None
    found: dict[str, dict] = {}
    for dataset in spec["datasets"]:
        signature = sim_drift.signature(model_key, symbol, dataset["feed"])
        for day in sorted(dataset["days"]):
            row = found.get(day)
            if row is not None:
                row["datasets"].append(dataset["name"])
                continue
            forecast = _tuning_forecast(symbol, model_key, dataset["feed"], day, signature)
            found[day] = {
                "day": day, "datasets": [dataset["name"]], "forecast": forecast,
                "breach": forecast.get("breach"),
            }
    return [found[day] for day in sorted(found)]


def _tuning_breach_words(breach: "dict | None") -> str:
    """What the tape did to the forecast, for the table: "↑ 10:15", "↓ 11:02",
    both, "none", or "no forecast"."""
    if not breach:
        return "no forecast"
    sides = [
        f"{mark} {breach[side]}" for side, mark in (("high", "↑"), ("low", "↓"))
        if breach.get(side)
    ]
    return " · ".join(sides) if sides else "none"


def _render_tuning_breach_days(job: dict) -> dict:
    """The job's sessions split by whether the tape traded outside the morning
    forecast, one switch per kind (2026-12-03, the user's request: "include /
    exclude breach and non-breach days from analysis -- similar to special
    days"); returns the job as the rest of its results read it.

    A breach rule -- the extension, how far it goes, whether it shrinks, the
    re-arm -- acts only on a session that went outside the 9:35 range, so its
    worth is read best over those sessions alone. Unlike a special day no
    configuration can sit one out (the breach is known only at the bar that
    makes it), so a kind switched off leaves the reading, not the
    configuration: those sessions are dropped from every profit, session
    count, Sharpe ratio and best option below (`tuning.without_days` with
    `drop`), and **Set as current configuration** keeps the configuration as
    it is. A session with no forecast is neither kind: it is read only while
    both are.

    Every session's forecast has to be made once to know, so the table is
    worked out only while its expander is open -- or while a switch is off,
    which the reading below needs.
    """
    job_id = job["job_id"]
    for kind in sim_special.BREACH_KINDS:
        st.session_state.setdefault(_tuning_breach_key(job_id, kind), True)
    left_out = [
        k for k in sim_special.BREACH_KINDS if not st.session_state[_tuning_breach_key(job_id, k)]
    ]
    box = st.expander(
        "Breach days — sessions that traded outside the morning forecast",
        icon=":material/swap_vert:", key=f"tune_breach_open_{job_id}", on_change="rerun",
    )
    if not box.open and not left_out:
        return job
    rows = _tuning_breach_rows(job)
    if rows is None:
        with box:
            st.caption(
                "This model makes no morning forecast of the day's range, so no session "
                "can trade outside one."
            )
        return job
    kinds = {r["day"]: (r["breach"] or {}).get("kind") for r in rows}
    dropped = (
        set() if not left_out
        else {day for day, kind in kinds.items() if kind is None or kind in left_out}
    )
    read = sim_tuning.without_days(job, dropped, drop=True) if dropped else job
    if box.open:
        with box:
            _render_tuning_breach_table(job, read, rows, dropped)
    if left_out:
        kept = len(rows) - len(dropped)
        st.caption(
            f":material/filter_alt: Reading {kept} of {len(rows)} session"
            f"{'s' if len(rows) != 1 else ''} — "
            + ", ".join(
                sim_special.BREACH_LABELS[k] for k in sim_special.BREACH_KINDS if k not in left_out
            ).lower()
            + " only: everything below — profit and return a session, Sharpe, win rate, "
            "worst day, heatmaps and best options — is over those sessions alone."
            if kept else
            ":material/filter_alt: Both kinds of breach day are switched off, so no "
            "session is left to read."
        )
    return read


def _render_tuning_breach_table(job: dict, read: dict, rows: "list[dict]", dropped: set) -> None:
    """The breach-day switches and the session table under them."""
    job_id = job["job_id"]
    counts = {
        k: sum(1 for r in rows if (r["breach"] or {}).get("kind") == k)
        for k in sim_special.BREACH_KINDS
    }
    agent_note(
        "Each session's 09:35 forecast against the bars after it, as the replay made it. "
        "A breach rule — the extension, its size, its shrinking, waiting for a dip after "
        "an update — only acts on a session that traded outside the forecast, so untick "
        "a kind to read everything below over the other kind alone. These sessions are "
        "dropped from the reading, not sat out: no configuration can know a breach is "
        "coming, so **Set as current configuration** keeps the configuration as it is. "
        "A session with no forecast is read only while both kinds are."
    )
    with st.container(horizontal=True):
        for kind in sim_special.BREACH_KINDS:
            key = _tuning_breach_key(job_id, kind)
            st.checkbox(
                f"{sim_special.BREACH_LABELS[kind]} ({counts[kind]})",
                value=bool(st.session_state[key]), key=f"{key}_box",
                on_change=_keep_tuning_breach_switch, args=(key,),
                help="Ticked: read like any other session. Unticked: dropped from every "
                "number below.",
            )
    options = _tuning_options(read, _tuning_chosen(read))

    def made(overrides: dict, row: dict) -> "float | None":
        for name in row["datasets"]:
            cell = sim_tuning.cell_at(job, name, overrides)
            if sim_tuning.is_scored(cell):
                found = (cell.get("daily") or {}).get(row["day"])
                if found is not None:
                    return found
        return None

    table = []
    for row in rows:
        forecast, breach = row["forecast"], row["breach"] or {}
        table.append({
            "day": row["day"],
            "breach": _tuning_breach_words(row["breach"]),
            "predicted": (
                f"{forecast['low']:,.2f} – {forecast['high']:,.2f}"
                if forecast.get("high") is not None else None
            ),
            "traded": (
                f"{breach['bottom']:,.2f} – {breach['top']:,.2f}"
                if breach.get("top") is not None else None
            ),
            **{f"option_{i}": made(o, row) for i, (_, o) in enumerate(options)},
            "status": row["day"] not in dropped,
            "datasets": ", ".join(row["datasets"]),
        })
    labels = {f"option_{i}": " · ".join(roles) for i, (roles, _) in enumerate(options)}
    money = st.column_config.NumberColumn
    st.dataframe(
        pd.DataFrame(table), hide_index=True, placeholder="—",
        column_order=["day", "breach", *labels, "status", "predicted", "traded", "datasets"],
        column_config={
            "day": "Session",
            "breach": st.column_config.TextColumn(
                "Breach", help="The first bar through the predicted high (↑) and low (↓)."
            ),
            "predicted": st.column_config.TextColumn(
                "Predicted range", help="The morning forecast the levels hung off."
            ),
            "traded": st.column_config.TextColumn(
                "Traded after it", help="The session's low – high over the bars after the "
                "forecast was made."
            ),
            **{
                column: money(
                    f"{label} ($)", format="%+.2f",
                    help="What this option — a row of the table below — made on the "
                    "session, a dropped session too, after the spread and slippage set above.",
                )
                for column, label in labels.items()
            },
            "status": st.column_config.CheckboxColumn("Read"),
            "datasets": "Dataset",
        },
    )
    by_kind: dict[str, dict[str, float]] = {}
    for line in table:
        kind = next(
            (r["breach"] or {}).get("kind") for r in rows if r["day"] == line["day"]
        )
        if kind is None:
            continue
        for column in labels:
            by_kind.setdefault(column, {})
            by_kind[column][kind] = by_kind[column].get(kind, 0.0) + (line[column] or 0.0)
    if by_kind:
        st.caption(
            "These sessions made — "
            + "; ".join(
                f"{labels[column]}: "
                + ", ".join(
                    f"{sim_special.BREACH_LABELS[k].lower()} {_tuning_usd(profit)} "
                    f"({_tuning_usd(profit / counts[k]) if counts[k] else '—'} a session)"
                    for k, profit in sorted(
                        found.items(), key=lambda kv: sim_special.BREACH_KINDS.index(kv[0])
                    )
                )
                for column, found in by_kind.items()
            )
            + "."
        )


def _render_tuning_notes(job: dict) -> None:
    for dataset in sim_tuning.chronological(job["spec"]["datasets"]):
        name = dataset["name"]
        cells = [*(job["cells"].get(name) or ()), job["baseline"].get(name)]
        errors = [c for c in cells if c and c.get("error")]
        if errors:
            st.warning(
                f"{len(errors)} replay(s) on `{name}` ended with an error — "
                f"the first: {errors[0]['error']}"
            )
        base = job["baseline"].get(name)
        missing = (base or {}).get("no_forecast_days") or []
        if missing:
            st.warning(
                f"On `{name}` the day-range model could not forecast "
                f"{len(missing)} of {base['days']} sessions ({', '.join(missing)}), so no "
                "configuration traded them. The usual cause is too little daily history "
                "before the dataset's first day."
            )
        sat_out = (base or {}).get("sat_out_days") or []
        if sat_out:
            st.caption(
                f":material/event_busy: On `{name}` every configuration sat out "
                f"{len(sat_out)} of {base['days']} sessions ({', '.join(sat_out)}) under the "
                "job's days-off rule — the day after earnings, a CPI or jobs release, or a "
                "shock."
            )
    reused = 0 if sim_tuning.is_derived(job) else sim_tuning.reused_count(job)
    if reused:
        st.caption(
            f":material/history: {reused} of this job's {job['progress']['total']} replays "
            "came out of the run store — a stored simulation of the same configuration "
            "over the same sessions, tape and starting cash — rather than being swept "
            "again. Which cells is in the table below."
        )
    refused = sum(1 for c in sim_tuning.summed_cells(job) if "invalid" in c)
    if refused:
        st.caption(
            f":material/block: {refused} combination{'s' if refused != 1 else ''} the "
            "configuration refuses — a sell distance at or above the buy distance, say — "
            "are marked × and were not replayed."
        )


def _render_derived_header(job: dict) -> None:
    """What a derived grid is, and the offer to finish it.

    Nobody submitted this one: it is the stored runs that happen to agree on
    everything except its axes, read as the grid they describe. So it comes
    with the caveats a submitted job does not have — one dataset, no minimum
    share of days traded anyone chose — and the one action worth
    offering is to turn it into a real job, which replays the holes and reuses
    every cell already on screen. Once it is a job, more datasets can be added.
    """
    spec = job["spec"]
    axes = spec["axes"]
    [name] = sim_tuning.dataset_names(spec)
    cells = sim_tuning.grid(axes)
    filled = len(job["cells"].get(name) or ())
    missing = len(cells) - filled
    st.info(
        f"**Assembled from {filled} stored run{'s' if filled != 1 else ''}**, not swept as a "
        "job. They agree on every setting except "
        + " and ".join(f"**{_tuning_param_label(a['name'])}**" for a in axes)
        + f", so they read as a grid of {' × '.join(str(len(a['values'])) for a in axes)} "
        f"over `{name}` — "
        + (
            f"{missing} of its {len(cells)} combinations nobody has run, left blank below."
            if missing else "and every combination has been run."
        ),
        icon=":material/auto_awesome_mosaic:",
    )
    agent_note(
        "Incomplete by construction: there is only the one dataset, and the best options "
        "are read with no minimum share of days traded — nobody chose any of that. Read "
        "it as what has been tried, not as a tuned answer."
    )
    if not missing:
        return
    workers = min(4, max(1, (os.cpu_count() or 2) - 1))
    spec = {**spec, "workers": workers}
    problem = sim_tuning.validate(spec)
    if problem:
        st.caption(f":material/block: This grid cannot be submitted as a job: {problem}")
        return
    # What the job would reuse is this grid's own cells -- it was assembled by
    # the same match `prior_cells` makes -- so the estimate reads them off the
    # job rather than scoring the whole store again.
    filled_cells = {
        name: {
            sim_tuning.overrides_key(c["overrides"]): c
            for c in [*job["cells"][name], job["baseline"][name]] if c
        },
    }
    minutes = sim_tuning.estimated_seconds(spec, filled_cells) / 60.0
    duration = "under a minute" if minutes < 1 else f"roughly {minutes:.0f} min"
    with st.container(horizontal=True, vertical_alignment="center"):
        if st.button(
            f"Sweep the {missing} missing combination{'s' if missing != 1 else ''}",
            icon=":material/play_arrow:", type="primary", key=f"tune_fill_{job['job_id']}",
            help="Queues a real tuning job over this grid. The cells above are reused as "
            "they are, so only the blanks are replayed.",
        ):
            record = sim_tuning.submit(spec, runs=stored_runs())
            st.session_state["tune_selected_job"] = record["job_id"]
            st.toast("Tuning job started", icon=":material/tune:")
            st.rerun()
        st.caption(
            f"{duration} with {workers} workers."
        )
    agent_note(
        "Once it is a job, more datasets can be added to it; for a wider range, copy these "
        "settings into **New tuning job**."
    )


def _render_tuning_dataset_controls(job: dict) -> None:
    """Add a dataset to a finished job, finish a stopped one, or drop a dataset.

    The weekly chore this tab is for: a new week of tape arrives, it is swept
    with the job's own settings, and the sum and the best options are re-read
    with it.
    """
    spec = job["spec"]
    job_id = job["job_id"]
    ticker = spec["base"]["ticker"]
    names = sim_tuning.dataset_names(spec, by_date=True)
    addable = sorted(
        (
            d for d in sim_data.list_datasets()
            if ticker in {str(s).upper() for s in (d.symbols or [])} and d.name not in names
        ),
        key=lambda d: str(d.end), reverse=True,
    )
    missing = sim_tuning.missing_replays(job)
    col_add, col_actions = st.columns([3, 2], vertical_alignment="bottom")
    chosen = None
    if addable:
        by_name = {d.name: d for d in addable}
        chosen = by_name[col_add.selectbox(
            "Add a dataset", list(by_name),
            format_func=lambda n: _tuning_describe_dataset(by_name[n]),
            key=f"tune_add_{job_id}",
            help="Swept with this job's configuration, grid and cash, then summed with "
            "the others.",
        )]
    else:
        col_add.caption(f"Every stored dataset that carries {ticker} is already in this job.")
    with col_actions.container(horizontal=True, vertical_alignment="bottom"):
        if chosen is not None and st.button(
            "Add and sweep", icon=":material/add:", type="primary",
            key=f"tune_add_go_{job_id}",
        ):
            try:
                sim_tuning.add_dataset(job_id, _tuning_dataset_spec(chosen), runs=stored_runs())
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.toast(f"Sweeping {chosen.name}", icon=":material/tune:")
                st.rerun()
        if missing and st.button(
            f"Sweep {missing} missing", icon=":material/play_arrow:",
            key=f"tune_resume_{job_id}",
            help="Replays only what this job has no answer for yet — the rest of a stopped "
            "job, say. Stored runs are reused where they match.",
        ):
            sim_tuning.resume(job_id, runs=stored_runs())
            st.toast("Tuning job resumed", icon=":material/tune:")
            st.rerun()
        # A job keeps at least one dataset of its own; one swept only around the
        # current configuration can always go.
        removable = [
            *(names if len(names) > 1 else ()),
            *(d["name"] for d in sim_tuning.chronological(sim_tuning.partial_datasets(spec))),
        ]
        if removable:
            with st.popover("Remove a dataset", icon=":material/remove:"):
                dropped = st.selectbox("Dataset", removable, key=f"tune_remove_{job_id}")
                st.caption(
                    "Its cells are dropped and the sum and the best options are re-read "
                    "from the rest; nothing is replayed. Adding it back sweeps it again, except "
                    "where the run store answers a cell."
                )
                if st.button(
                    "Remove", icon=":material/delete:", key=f"tune_remove_go_{job_id}",
                ):
                    sim_tuning.remove_dataset(job_id, dropped)
                    st.toast(f"Removed {dropped}", icon=":material/remove:")
                    st.rerun()
    if chosen is not None:
        added = _tuning_dataset_spec(chosen)
        _render_tuning_overlaps(sim_tuning.chronological([*spec["datasets"], added]))
        prior = sim_tuning.prior_cells(spec, stored_runs(), [added])
        minutes = sim_tuning.estimated_seconds(spec, prior, [added]) / 60.0
        found = len(prior[added["name"]])
        # What a sweep around the current configuration did is not done again.
        swept = len(job["cells"].get(added["name"]) or ())
        st.caption(
            f"Adding `{chosen.name}` is {len(sim_tuning.combos(spec)) + 1 - swept} replays"
            + (f", {found} of them already in the run store" if found else "")
            + " · " + ("under a minute" if minutes < 1 else f"roughly {minutes:.0f} min")
            + f" with {spec.get('workers') or 1} worker"
            + ("s" if int(spec.get("workers") or 1) != 1 else "") + "."
        )


def _render_tuning_partial(job: dict) -> dict:
    """The datasets a job has swept only around the current configuration
    (`tuning.partial_datasets`), one switch each; returns the job as the rest
    of its results read it.

    Off to begin with: a combination is summed once every dataset has replayed
    it, so counting one leaves only the combinations swept there -- a close-up
    of the grid (`tuning.with_partial`), where the job otherwise reads whole.
    """
    spec = job["spec"]
    partial = sim_tuning.chronological(sim_tuning.partial_datasets(spec))
    if not partial:
        return job
    sizes = {d["name"]: len(d["combos"]) for d in partial}
    total = len(sim_tuning.combos(spec))
    counted = st.pills(
        "Swept only around the current configuration", list(sizes), selection_mode="multi",
        format_func=lambda n: f"{n} · {sizes[n]:,} of {total:,} combinations",
        # Other datasets draw a fresh widget, with none of them counted.
        key=f"tune_partial_{job['job_id']}_"
        + hashlib.sha1("|".join(sizes).encode()).hexdigest()[:8],
        help="Not counted below until switched on. Everything below is then read over the "
        "combinations swept on every dataset: the current configuration and those next to it. "
        "**Add and sweep** above fills in the rest of the grid.",
    )
    read = sim_tuning.with_partial(job, counted)
    if counted and read is job:
        st.caption("No combination was swept on all of these, so none of them is counted.")
    elif counted:
        st.caption(
            f":material/filter_alt: Counting {', '.join(counted)}: everything below is over the "
            f"{len(sim_tuning.combos(read['spec'])):,} combinations swept on every dataset."
        )
    return read


def _tuning_on_job(key: str) -> None:
    if st.session_state[key] is not None:
        st.session_state["tune_selected_job"] = st.session_state[key]


def _tuning_job_picker(
    jobs: list[dict], labels: "dict[str, str]", plain: "dict[str, str]", wanted: "str | None",
) -> str:
    """The job whose results are shown, picked from a list that opens under its
    name (`labels`, with `plain` the same without markdown, to filter by). A
    list of its own rather than a selectbox, whose options are plain text: here
    each model's name is in its colour, and a long name wraps."""
    ids = [j["job_id"] for j in sorted(jobs, key=_tuning_job_order)]
    shown = wanted if wanted in ids else ids[0]
    # The browser sends a pick back as the job's name, and a name changes as
    # its job is swept: one picked from names since redrawn would be nobody's.
    # The callback reads it against the names it was picked from, and a fresh
    # list -- a key of the names and the job shown -- opens on it, closed.
    key = "tune_job_" + hashlib.sha1(
        json.dumps([shown, labels], sort_keys=True).encode()
    ).hexdigest()[:10]
    st.caption(
        "Tuning job",
        help="The win rate and the profit a session are the best-profit combination's; "
        "the Sharpe ratio is the best any combination has. Both are read over every "
        "dataset swept, after the spread and slippage set above and without the special days "
        "switched off below — the numbers the job's own table opens on. A job alone in its pair is named by the parameters it "
        "tunes; where an instrument and model have several jobs, each is named by what it "
        "does differently from the first, put into words by a language model.",
    )
    with st.popover(labels[shown], width="stretch", key=key):
        typed = st.text_input(
            "Filter the jobs", key=f"{key}_filter", label_visibility="collapsed",
            placeholder="Filter: an instrument, a model, a word", icon=":material/search:",
        )
        words = typed.casefold().split()
        listed = [i for i in ids if all(w in plain[i].casefold() for w in words)]
        if listed:
            chosen = f"{key}_{hashlib.sha1(' '.join(words).encode()).hexdigest()[:6]}"
            st.radio(
                "Tuning job", listed, index=listed.index(shown) if shown in listed else None,
                format_func=labels.get, key=chosen, label_visibility="collapsed",
                on_change=_tuning_on_job, args=(chosen,),
            )
        else:
            st.caption("No job matches.")
    return shown


def _render_tuning_results(jobs: list[dict]) -> None:
    st.markdown("##### :material/grid_on: Tuning results")
    bps = _render_tuning_cost()  # before the jobs' names, which are read after it
    wanted = st.session_state.get("tune_selected_job")
    if wanted and all(j["job_id"] != wanted for j in jobs):
        # Merged, as it finished, into the job whose ranges it continues.
        wanted = sim_tuning.merged_into(wanted, jobs) or wanted
    detail = _derived_discriminators(jobs)
    described = job_descriptions.descriptions(jobs)
    labels, plain = (
        {
            j["job_id"]: _tuning_job_label(
                j, markdown, detail.get(j["job_id"], ""), described,
            )
            for j in jobs
        }
        for markdown in (True, False)
    )
    job_id = _tuning_job_picker(jobs, labels, plain, wanted)
    # The job shown, whoever picked it: here, or a new run or Insights'
    # links, which name it in `wanted`.
    st.session_state["tune_selected_job"] = job_id
    job = next(j for j in jobs if j["job_id"] == job_id)
    spec = job["spec"]
    axes = spec["axes"]
    names = sim_tuning.dataset_names(spec, by_date=True)

    if job["status"] == sim_tuning.RUNNING:
        st.info("Still running — the heatmap fills in as each combination finishes"
                + (" on every dataset." if len(names) > 1 else "."),
                icon=":material/hourglass_top:")
    elif job["status"] == sim_tuning.FAILED:
        st.error(
            f"This job did not finish ({job.get('error')}). What was swept before it "
            "stopped is shown below; **Sweep missing** replays the rest."
        )
    elif sim_tuning.is_derived(job):
        _render_derived_header(job)
    if job.get("merged"):
        st.caption(_tuning_merged_note(job))
        agent_note(
            "A combination of values from different ranges was never swept, so its square is "
            "blank; an added dataset is swept over these ranges only. Where they overlap, the "
            "oldest job's replays are kept."
        )

    # Only a job saved before the minimum went (2026-11-14) can carry one.
    share = float(spec.get("min_traded_share") or 0)
    st.caption(
        "Best options read off "
        + (f"the sum of {len(names)} datasets" if len(names) > 1 else "the grid")
        + (f", among combinations trading on at least {share:.0%} of days" if share else "")
        + f" · starting cash \\${float(spec['starting_cash']):,.0f} per dataset"
        + (f" · after {bps:g} bp a side of spread and slippage." if bps else ".")
    )
    if job["status"] not in (sim_tuning.RUNNING, sim_tuning.DERIVED):
        _render_tuning_dataset_controls(job)
    # `spec` stays the job as submitted; what is read below is `job`'s.
    whole, job = job, _render_tuning_partial(job)
    axes = job["spec"]["axes"]
    # A close-up has fewer values, and the switches below know them by place.
    close_up = "" if job is whole else (
        "_near" + hashlib.sha1(json.dumps(axes).encode()).hexdigest()[:8]
    )
    names = sim_tuning.dataset_names(job["spec"], by_date=True)
    members = sim_tuning.grid_members(job["spec"])
    # From here on every profit is after spread and slippage; first, so the
    # sessions the switches below take out go with what they paid.
    job = sim_tuning.with_trading_cost(job, bps)
    # And the job is read without the special sessions switched off
    # there: the options, the heatmaps and the configuration.
    job = _render_tuning_special_days(job)
    # And without the sessions the breach-day switches leave out of the reading.
    job = _render_tuning_breach_days(job)

    # Nothing is chosen for the user (since 2026-10-27, the user's: no pick,
    # no comparison with the configuration the job swept from): the table
    # lists the current configuration and the best options side by side, and
    # a row or a heatmap square clicked is what the configuration block and
    # the session-by-session chart show.
    chosen = _tuning_chosen(job)
    money = st.column_config.NumberColumn
    rows, configs = _tuning_option_rows(job, chosen)
    if rows:
        # Keyed on the selection, so a new one -- clicked here or on a heatmap
        # -- draws a fresh table rather than one still ticking the row before.
        table_key = (
            f"tune_options_{job_id}_"
            + hashlib.sha1(sim_tuning.overrides_key(chosen).encode()).hexdigest()[:8]
        )
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, placeholder="—", key=table_key,
            on_select=lambda: _tuning_on_option(job_id, table_key, configs),
            selection_mode="single-row",
            column_config={
                "option": st.column_config.TextColumn(
                    "Option",
                    help="What this combination is: the current configuration — what a "
                    "new run of the pair starts from now — or the best total profit, "
                    "Sharpe ratio or win rate, or the one selected. Click a row to "
                    "select it.",
                ),
                "profit": money("Profit / session ($)", format="%+.2f"),
                "return_pct": money("Return / session", format="%+.3f%%"),
                "sharpe": money("Sharpe", format="%+.2f", help=_TUNING_SHARPE_HELP),
                "win_rate": money("Win rate", format="%.0f%%", help=_TUNING_WIN_RATE_HELP),
                "wins": st.column_config.TextColumn(
                    "Wins", help="Winning round trips of all its round trips."
                ),
                "days": "Days",
                "worst_day": money("Worst day ($)", format="%+.2f"),
                "datasets_up": st.column_config.TextColumn(
                    "In profit on", help="How many of the datasets it made money on."
                ),
                **{
                    f"ds_{index}": money(f"{name} ($ / session)", format="%+.2f")
                    for index, name in enumerate(names)
                },
            },
        )
    if chosen is not None:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f":material/ads_click: Selected: {_tuning_values_text(chosen)}.")
            st.button(
                "Clear selection", icon=":material/close:", key=f"tune_unchoose_{job_id}",
                on_click=st.session_state.pop, args=(_tuning_chosen_key(job_id), None),
            )
        _render_tuning_config_compare(job, chosen)
        _render_tuning_set_base(job, chosen)
    else:
        agent_note(
            ":material/ads_click: Click a row above or a square on a heatmap below to "
            "select a configuration: its settings against the current ones, the button "
            "that makes it current, its sessions one by one and how their profits spread."
        )

    marks = _tuning_result_marks(job, chosen)
    prefix = "From stored runs · " if sim_tuning.is_derived(job) else ""
    # The two parameters the heatmap is drawn over, any two of the grid's;
    # `shown` is the axes in that order, the heatmap's two first.
    shown = _tuning_axes_picker(axes, key=f"tune_axes_{job_id}")
    place = _tuning_current_place(job["spec"], axes)
    view = _tuning_view_picker(
        shown, marks, key=f"tune_view_{job_id}{close_up}",
        current=(place or {}).get("overrides"),
    )
    # An Average square is several configurations at once, so it cannot be one.
    clickable = sim_tuning.SLICE_MEAN not in view
    # Only the sum (since 2026-10-28, the user's: a heatmap per dataset was too
    # much to read); each dataset's own share is in the tables' per-dataset
    # columns. A job of one dataset draws that dataset, which is its sum.
    if len(names) > 1:
        heat = (
            f"tune_heat_sum_{job_id}",
            _tuning_view_heatmap(
                sim_tuning.summed_cells(job), shown, marks,
                f"Sum of all {len(names)} datasets", view, clickable=clickable,
                members=members,
            ),
        )
    else:
        heat = (
            f"tune_heat_{job_id}_0",
            _tuning_view_heatmap(
                job["cells"].get(names[0]) or [], shown, marks, f"{prefix}{names[0]}", view,
                clickable=clickable, members=members,
            ),
        )
    _render_tuning_charts([heat], job_id=job_id if clickable else None)
    if len(names) > 1:
        agent_note(
            "A combination is summed once every dataset has replayed it; what it made on "
            "each one is in the tables' per-dataset columns. The best options are read off "
            "this sum, so every dataset is in sample: one worth keeping is in profit on "
            "most of them, not carried by one."
        )
    params = [_tuning_param_label(a["name"]) for a in shown[2:]]
    further = ", ".join(params[:-1]) + " and " + params[-1] if len(params) > 1 else "".join(params)
    on_heatmap = " by ".join(_tuning_param_label(a["name"]) for a in shown[:2])
    if len(axes) == 3:
        agent_note(
            f"The heatmap is {on_heatmap}; the switch above picks what to "
            f"show of {further}. Every outline sits where its combination is on those "
            f"two, whatever its own value of {further}; on one value, an outline at another "
            "names it in the legend, and the square's number is this value's, not its "
            "own — the table above has its own. A collapsed square fills in "
            f"once every {further} has been replayed there, and refused combinations are "
            "left out of its average."
        )
    elif len(axes) > 3:
        agent_note(
            f"The heatmap is {on_heatmap}; the switches above pick what to "
            f"show of {further}. Every outline sits where its combination is on those "
            "two, whatever its own values there; held at one value, an outline at another "
            "names it in the legend, and the square's number is the view's, not its own — "
            "the table above has its own. With one switch on a best and another on "
            "Average, the average comes first: each square is at the value whose average "
            "over the Average parameters is best. A collapsed square fills in once "
            "every combination it needs has been replayed there, and refused combinations "
            "are left out of its average."
        )
    off_grid = _tuning_current_note(place).strip()
    if off_grid:
        st.caption(off_grid)
    agent_note(
        ":material/crop_free: Outlined: the "
        "**current configuration** — what a new run of the pair starts from now — and the "
        "best **total profit**, **Sharpe ratio** and **win rate** "
        + (f"summed over all {len(names)} datasets" if len(names) > 1 else "of the grid")
        + (f", each among combinations trading on at least {share:.0%} of days" if share else "")
        + "; a win rate tie goes to the bigger profit."
    )
    agent_note(
        f":material/ads_click: Click a {'bar' if len(axes) == 1 else 'square'} to select "
        "that configuration for the table above and the session-by-session chart below; "
        "it is marked in magenta"
        + (
            " — on Best Sharpe, Best profit or Best win rate, at the "
            f"{further if len(axes) == 3 else 'values'} it won at. "
            "An Average square is several configurations, so it cannot be clicked."
            if len(axes) > 2 else "."
        )
    )
    _render_tuning_notes(job)

    rows = _tuning_cell_rows(job)
    if rows:
        per_dataset = {
            f"ds_{index}": money(f"{name} ($)", format="%+.2f")
            for index, name in enumerate(names)
        }
        with st.expander(f"Every combination ({len(rows)})", icon=":material/table_rows:"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
                "profit": money("Total profit ($)", format="%+.2f"),
                "return_pct": money("Total return", format="%+.2f%%"),
                "sharpe": money("Sharpe", format="%+.2f", help=_TUNING_SHARPE_HELP),
                "trades": "Trades",
                "win_rate": money("Win rate", format="%.0f%%", help=_TUNING_WIN_RATE_HELP),
                "days_up": "Days up",
                "days_traded": "Days traded",
                "worst_day": money("Worst day ($)", format="%+.2f"),
                **per_dataset,
                "source": st.column_config.TextColumn(
                    "Where from",
                    help="`swept` — replayed by this job. Otherwise how many of the "
                    "datasets' replays were taken from a stored simulation run of the same "
                    "configuration over the same sessions.",
                ),
            })

    if chosen is not None and _tuning_shown_days(job, chosen):
        context = _tuning_session_context(job, chosen)
        forecasts = _tuning_forecasts(job, chosen)
        st.plotly_chart(
            _tuning_daily_chart(job, context, chosen, forecasts), key=f"tune_daily_{job_id}"
        )
        for note in forecasts["notes"]:
            st.caption(f":material/info: {note}")
        _render_tuning_session_context(job, context, chosen)
        histogram = _tuning_profit_histogram(job, chosen)
        if histogram is not None:
            st.plotly_chart(histogram, key=f"tune_spread_{job_id}")
            st.caption(_tuning_spread_caption(job, chosen))
            agent_note(
                "After fees and the spread and slippage set above; every session counted, "
                "traded or not, and one that two datasets share once for each — as the profit a session and the Sharpe ratio "
                "count them."
            )

    with st.container(horizontal=True):
        # The job as submitted (`spec`), not as the special-days switches read it.
        refusal = _tuning_fill_refusal(spec)
        st.button(
            "Fill new job form", icon=":material/edit_note:", key=f"tune_form_from_{job_id}",
            on_click=_tuning_fill_form, args=(job_id, labels[job_id], _tuning_fill_spec(spec)),
            disabled=bool(refusal),
            help=refusal or "Fill the **New tuning job** form at the top of the tab with "
            "this job's settings — its configuration, the parameters it swept and their "
            "ranges, its datasets and run settings — to change what you want to compare. "
            "A merged job fills its newest ranges. "
            "The days off are the job's own, not the special days switched off here. "
            "Nothing runs until **Run tuning**.",
        )
        # A derived grid has no record to delete -- it is the runs themselves, and
        # they are Results' to remove.
        if job["status"] not in (sim_tuning.RUNNING, sim_tuning.DERIVED) and st.button(
            "Delete this tuning job", icon=":material/delete:", key=f"tune_delete_{job_id}"
        ):
            sim_tuning.delete_job(job_id)
            st.session_state.pop("tune_selected_job", None)
            st.rerun()


# ---------------------------------------------------------------------------
# Tab — insights: the models' current configurations, read off the tuning jobs
# ---------------------------------------------------------------------------

_ML_WINDOWS = {
    ml_summary.WEEK: "Last week",
    ml_summary.MONTH: "Last month",
    ml_summary.ALL: "All tuning data",
}
# One colour per model on the bar chart, by its place in the registry, so a
# model keeps its colour whatever the window or the ranking. A model added to
# the registry needs one added here, or it shares the first model's; a model
# removed takes its colour with it (HighLow2 + GoodMoments' #818cf8, after
# #facc15, and Fast&Furious's #f472b6, after #a78bfa, both 2026-12-20), so
# the ones after it keep theirs.
_ML_MODEL_COLORS = [
    "#60a5fa", "#26c6a2", "#fb923c", "#a78bfa", "#facc15", "#b45309", "#22d3ee", "#e879f9", "#f43f5e",
]


def _ml_model_color(model_key: str) -> str:
    keys = list(apple_models.MODELS)
    index = keys.index(model_key) if model_key in keys else len(keys)
    return _ML_MODEL_COLORS[index % len(_ML_MODEL_COLORS)]


def _luminance(color: str) -> float:
    """A #rrggbb colour's relative luminance (WCAG), 0 black to 1 white."""
    channels = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    red, green, blue = (
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    )
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _readable(color: str, dark: bool) -> str:
    """`color`, for text: lightened on a dark page or darkened on a light one
    just until it reads (4.5:1, what WCAG asks of text). A colour picked for a
    bar can be too dark or too pale for words."""
    page = _luminance("#262730" if dark else "#f0f2f6")  # Streamlit's shaded backgrounds
    toward = 255 if dark else 0
    for step in range(21):
        mixed = "#" + "".join(
            f"{round(c + (toward - c) * step / 20):02x}"
            for c in (int(color[i:i + 2], 16) for i in (1, 3, 5))
        )
        light, deep = sorted((_luminance(mixed), page), reverse=True)
        if (light + 0.05) / (deep + 0.05) >= 4.5:
            return mixed
    return mixed


def _ml_model_text_color(model_key: str) -> str:
    """The model's colour on the Insights chart, for its name in text."""
    return _readable(_ml_model_color(model_key), st.context.theme.type != "light")


def _ml_model(model_key: str) -> str:
    """A model's name without the trailing "model", for tight columns."""
    return _apple_model_label(model_key).replace(" model", "")


def _ml_pair(model_key: str, ticker: str) -> str:
    """`AMD · HighLow`: an instrument and the model it trades on."""
    return f"{ticker} · {_ml_model(model_key)}"


def _ml_day(day: str) -> str:
    return date.fromisoformat(day).strftime("%a %d %b")


def _ml_sharpe_column(whose: str):
    """A table's Sharpe ratio column; `whose` opens its help ("The pair's ")."""
    return st.column_config.NumberColumn(
        "Sharpe", format="%+.2f",
        help=f"{whose}annualized Sharpe ratio over the window: profit a session ÷ its std × "
        f"√{sim_tuning.TRADING_DAYS}, every session counted, the risk-free rate taken as zero. "
        "On a few weeks of sessions it is a rough read.",
    )


def _ml_usd(value: float) -> str:
    """A signed whole-dollar amount outside markdown (a metric, a chart label)."""
    return f"{'+' if value >= 0 else '-'}${abs(value):,.0f}"


_ML_TUNING = {
    ml_summary.TUNED: "Only tuned models",
    ml_summary.ANY_TUNING: "All models",
    ml_summary.UNTUNED: "Untuned models",
}


def _ml_filters(
    series: "list[ml_summary.BaseSeries]", untuned: "list[dict]"
) -> "tuple[list[str], str, str]":
    """The instruments picked (none: every one) and what the model and the
    tuning filters are on (`ml_summary.pick_series`), off three switches under
    the window's (2026-12-12, the user's). The first two offer what the tab
    has something on: a pair a tuning job has replayed, or an untuned one."""
    tickers = sorted({s.ticker for s in series} | {p["ticker"] for p in untuned})
    listed = {s.model_key for s in series} | {p["model_key"] for p in untuned}
    models = [
        ml_summary.ALL_MODELS, ml_summary.BEST_MODEL,
        *(key for key in apple_models.MODELS if key in listed),
    ]
    labels = {ml_summary.ALL_MODELS: "All models", ml_summary.BEST_MODEL: "Best per instrument"}
    # A pick whose last job has since been deleted is no longer offered.
    key = "ml_summary_instruments"
    if not set(st.session_state.get(key) or ()) <= set(tickers):
        st.session_state[key] = [t for t in st.session_state[key] if t in tickers]
    picked = st.multiselect("Instruments", tickers, key=key, placeholder="All instruments")
    key = "ml_summary_model"
    if st.session_state.get(key, ml_summary.ALL_MODELS) not in models:
        del st.session_state[key]
    model = st.segmented_control(
        "Model", models, default=ml_summary.ALL_MODELS, required=True, key=key,
        format_func=lambda m: labels.get(m) or _ml_model(m),
        help="**Best per instrument** shows each instrument on the one model whose current "
        "configuration made the most a session there over the window, so another window can "
        "show another model. It is picked on the same sessions it is shown over, which "
        "flatters it.",
    ) or ml_summary.ALL_MODELS
    tuned = st.segmented_control(
        "Tuning", list(_ML_TUNING), format_func=_ML_TUNING.get,
        default=ml_summary.TUNED, required=True, key="ml_summary_tuning",
        help="A tuned model has a current configuration set from the Tuning tab on that "
        "instrument. An untuned one has none and is listed under *Not tuned yet*; it has "
        "numbers too only if a tuning job has replayed it.",
    ) or ml_summary.TUNED
    return picked, model, tuned


def render_insights_tab() -> None:
    agent_note(
        "How each model has done lately in its current configuration, instrument by "
        "instrument, and how it did on event days — CPI and jobs reports, the day after "
        "earnings, geopolitical and market shocks — against a normal day. Each model "
        "and instrument is read off replays of exactly its current configuration, the one *Set "
        "as current configuration* stored: a tuning job's, or made from here where no job has "
        "one. The Tuning tab names a job by the *best* combination of its grid over every "
        "dataset, so the two differ where the current configuration is another combination or the "
        "window is shorter. Special days the current configuration sits out are flat sessions "
        "in the profits and returns, and show what they would have made in the event table. A "
        "pair with no current configuration set is read from the starting configuration of its "
        "job reaching the latest session."
    )
    jobs = sim_tuning.list_jobs()
    datasets = sim_data.list_datasets()
    bases = ml_summary.stored_bases()
    every = ml_summary.base_series(jobs, bases)
    untuned = ml_summary.untuned_pairs(every, jobs, datasets)
    _render_ml_replays(base_replays.pending(every, datasets, bases))
    # A configuration nothing has replayed yet has no numbers: it is named above.
    series = [s for s in every if s.daily]
    if not series:
        st.info(
            "No tuning job has replayed a current configuration yet — start one in the "
            "Tuning tab.",
            icon=":material/tune:",
        )
        _render_ml_untuned(untuned)
        return
    name = st.segmented_control(
        "Window", list(_ML_WINDOWS), format_func=_ML_WINDOWS.get,
        default=ml_summary.MONTH, key="ml_summary_window",
    ) or ml_summary.MONTH
    # The window is counted over every pair, so the filters never move it.
    span = ml_summary.window(series, name)
    tickers, model, tuned = _ml_filters(series, untuned)
    one_model = model not in (ml_summary.ALL_MODELS, ml_summary.BEST_MODEL)
    # Every model of the instruments picked, and of those the ones shown.
    pool = ml_summary.pick_series(series, span, tickers, tuning=tuned)
    shown = ml_summary.pick_series(pool, span, model=model)
    rows = [r for r in (ml_summary.pair_metrics(s, span) for s in shown) if r]
    # What the best of each instrument was not compared with is worth naming too.
    missing = [
        _ml_pair(s.model_key, s.ticker) for s in (shown if one_model else pool)
        if s.last_day < span[0]
    ]
    first = min(d for s in series for d in s.daily if d >= span[0])
    st.caption(
        f"Sessions {_ml_day(first)} → {_ml_day(span[1])} {span[1][:4]}, counted back from "
        "the latest session any tuning job has replayed."
        + (f" Not replayed in this window: {', '.join(missing)}." if missing else "")
        + (
            f" Showing {len(shown)} of the {len(series)} pairs replayed."
            if len(shown) < len(series) else ""
        )
    )
    agent_note(
        "Every session counts, traded or not, and each pair is its own account at the job's "
        "starting cash."
    )
    untuned = [
        p for p in untuned
        if (not tickers or p["ticker"] in tickers) and (not one_model or p["model_key"] == model)
    ]
    if rows:
        _render_ml_models(rows, ml_summary.weekly(shown, span), name)
    elif tuned != ml_summary.UNTUNED:
        # Untuned pairs mostly have no replay: those are what is listed below.
        st.info(
            "No tuning job has replayed "
            + (f"{_ml_model(model)}'s current configuration" if one_model
               else "a current configuration")
            + (f" on {', '.join(tickers)}" if tickers else "") + " in this window."
            # The filter opens on the tuned ones, so what it hides is said here.
            + (
                f" The Tuning filter hides {len(untuned)} untuned "
                f"pair{'s' if len(untuned) != 1 else ''}."
                if tuned == ml_summary.TUNED and untuned else ""
            ),
            icon=":material/filter_alt_off:",
        )
    if tuned != ml_summary.TUNED:
        _render_ml_untuned(untuned, filtered=bool(tickers) or one_model)
    if rows:
        st.divider()
        _render_ml_events(shown, span, dated_by=series)


def _render_ml_replays(pending: "list[dict]") -> None:
    """The current configurations with sessions nothing has replayed
    (`base_replays.pending`), and the button that replays them -- or how far a
    run of them is. Nothing while every one is replayed."""
    if base_replays.active():
        st.fragment(run_every=2.0)(_await_base_replays)()
        return
    if not pending:
        return
    total = sum(len(p["datasets"]) for p in pending)
    with st.container(border=True, horizontal=True, vertical_alignment="center"):
        one = len(pending) == 1
        st.markdown(
            f":material/history: **{len(pending)} current configuration{'' if one else 's'}** "
            f"{'has' if one else 'have'} sessions not replayed yet, so "
            f"{'it is' if one else 'they are'} missing or incomplete below."
        )
        if st.button(
            "Replay " + ("it" if one else "them"), icon=":material/play_arrow:", type="primary",
            key="ml_base_replays",
            help=", ".join(
                _ml_pair(p["config"].model_key, p["config"].ticker) for p in pending
            ) + f". {total} replay{'' if total == 1 else 's'}, about "
            f"{_tuning_duration(base_replays.estimate_seconds(total))}, in the background.",
        ):
            base_replays.start(total)
            st.rerun()
    last = base_replays.status()
    if last and last.get("error"):
        st.caption(
            f":material/error: The last run did not finish: {_markdown_text(last['error'][:300])}"
        )


def _await_base_replays() -> None:
    """A run's progress, and the tab drawn again once it is over."""
    run = base_replays.status() or {}
    if run.get("status") != sim_tuning.RUNNING:
        st.rerun()
    done, total = int(run.get("done") or 0), max(int(run.get("total") or 0), 1)
    st.progress(
        min(done / total, 1.0),
        text=f"Replaying the current configurations: {done} of {total} replays. The numbers "
        "below fill in when it is done.",
    )


_ML_UNTUNED_STATUS = {
    ml_summary.NO_JOB: "No tuning job",
    ml_summary.JOB_RUNNING: "Job running, nothing to show yet",
    ml_summary.NOT_SCORED: "Jobs never scored their starting configuration",
    ml_summary.NO_BASE: "Tuned, no current configuration set",
}


def _render_ml_untuned(pairs: "list[dict]", filtered: bool = False) -> None:
    """`filtered`: `pairs` are only those on the instruments or the model
    picked (`_ml_filters`)."""
    st.markdown("##### :material/pending_actions: Not tuned yet")
    if not pairs:
        st.caption(
            "Every pair the filters above leave has a current configuration set from tuning."
            if filtered else
            "Every model has a current configuration set from tuning on every instrument it "
            "was fitted on."
        )
        return
    agent_note(
        "Model × instrument pairs the app can trade with no current configuration set: a new "
        "run of one starts from the shipped defaults (a hybrid, from its two models' current "
        "configurations; MedianMove, from its HighLow model's; HiLo Next, from HighLow's with "
        "Next2h's entry). A pair no tuning job has replayed "
        "is missing above: "
        "start one in the Tuning tab, on a dataset that carries the instrument. A tuned "
        "one is above, read off its job's starting configuration: pick one in the Tuning "
        "tab and *Set as current configuration*."
    )
    st.dataframe(pd.DataFrame([
        {
            "ticker": p["ticker"],
            "model": _apple_model_label(p["model_key"]),
            "status": _ML_UNTUNED_STATUS[p["status"]],
            "datasets": p["datasets"],
            "jobs": ", ".join(p["job_ids"]) or None,
        }
        for p in pairs
    ]), hide_index=True, placeholder="—", column_config={
        "ticker": "Instrument",
        "model": "Model",
        "status": st.column_config.TextColumn(
            "Why", width="medium",
            help="No tuning job; a job running that has not replayed its starting "
            "configuration yet; jobs that never scored theirs (failed, stopped or every "
            "replay an error); or tuned, but no pick set as the current configuration.",
        ),
        "datasets": st.column_config.NumberColumn(
            "Datasets",
            help="Datasets that carry the instrument. A tuning job needs one: with none, "
            "create one in the Datasets tab first.",
        ),
        "jobs": st.column_config.TextColumn("Tuning jobs", help="The pair's jobs, newest first."),
    })


def _render_ml_models(rows: "list[dict]", weekly: "list[dict]", window: str) -> None:
    models = ml_summary.model_metrics(rows)
    st.markdown("##### :material/leaderboard: Models in their current configuration")
    best_pair = max(rows, key=lambda r: r["per_session"])
    worst_pair = min(rows, key=lambda r: r["per_session"])
    up = sum(1 for r in rows if r["profit"] > 0)
    with st.container(horizontal=True):
        st.metric(
            "Best model", _apple_model_label(models[0]["model_key"]),
            f"{_ml_usd(models[0]['per_session'])} a session", border=True,
            help="Its mean profit a session over the instruments it trades.",
        )
        st.metric(
            "Best instrument", _ml_pair(best_pair["model_key"], best_pair["ticker"]),
            f"{_ml_usd(best_pair['per_session'])} a session", border=True,
        )
        st.metric(
            "Worst instrument", _ml_pair(worst_pair["model_key"], worst_pair["ticker"]),
            f"{_ml_usd(worst_pair['per_session'])} a session", border=True,
        )
        st.metric(
            "Pairs in profit", f"{up} of {len(rows)}", border=True,
            help="Model × instrument pairs whose current configuration made money over "
            "the window.",
        )

    money = st.column_config.NumberColumn
    st.dataframe(pd.DataFrame([
        {
            "model": _apple_model_label(m["model_key"]),
            "per_session": m["per_session"],
            "session_std": m["session_std"],
            "sharpe": m["sharpe"],
            "in_profit": f"{m['in_profit']} of {m['instruments']}",
            "best": m["best"],
            "worst": m["worst"],
        }
        for m in models
    ]), hide_index=True, placeholder="—", column_config={
        "model": "Model",
        "per_session": money(
            "Profit a session ($)", format="%+.2f",
            help="The mean over its instruments of each one's profit a session: every "
            "instrument is its own account, so each counts alike.",
        ),
        "session_std": money(
            "Std a session ($)", format="%.2f",
            help="The mean over its instruments of each one's standard deviation of profit "
            "from session to session over the window.",
        ),
        "sharpe": _ml_sharpe_column("The mean over its instruments of each one's "),
        "in_profit": "Instruments in profit",
        "best": "Best instrument",
        "worst": "Worst instrument",
    })

    ordered = sorted(rows, key=lambda r: r["per_session"])
    fig = go.Figure()
    for m in models:
        group = [r for r in ordered if r["model_key"] == m["model_key"]]
        fig.add_trace(go.Bar(
            x=[r["per_session"] for r in group],
            y=[_ml_pair(r["model_key"], r["ticker"]) for r in group],
            orientation="h", name=_apple_model_label(m["model_key"]),
            marker_color=_ml_model_color(m["model_key"]),
            text=[_ml_usd(r["per_session"]) for r in group], textposition="outside",
            hovertemplate="%{y}: %{x:+,.2f} $ a session<extra></extra>",
        ))
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=[_ml_pair(r["model_key"], r["ticker"]) for r in ordered],
    )
    fig.update_layout(
        title="Profit a session, by instrument ($)", barmode="overlay",
        legend=dict(orientation="h", y=-0.15),
    )
    st.plotly_chart(chart_layout(fig, height=max(280, 32 * len(rows) + 120)))

    _render_ml_pairs(rows, window)

    weeks = sorted({w["week"] for w in weekly})
    if len(weeks) > 1:
        pairs = [_ml_pair(r["model_key"], r["ticker"]) for r in ordered]
        cells = {(_ml_pair(w["model_key"], w["ticker"]), w["week"]): w for w in weekly}
        z = [[(cells.get((p, w)) or {}).get("per_session") for w in weeks] for p in pairs]
        # A window rarely starts on a Monday, so its first week can be a day or two.
        sessions = [[(cells.get((p, w)) or {}).get("sessions") or 0 for w in weeks] for p in pairs]
        fig = go.Figure(go.Heatmap(
            z=z, x=[f"w/c {_ml_day(w)}" for w in weeks], y=pairs, customdata=sessions,
            text=[[_ml_usd(v) if v is not None else "" for v in row] for row in z],
            texttemplate="%{text}", colorscale="RdYlGn", zmid=0, hoverongaps=False,
            colorbar=dict(title="$ a session"),
            hovertemplate="%{y}, %{x}: %{z:+,.2f} $ a session over %{customdata} "
            "sessions<extra></extra>",
        ))
        fig.update_layout(title="Week by week: profit a session ($)")
        st.plotly_chart(chart_layout(fig, height=max(280, 32 * len(pairs) + 120)))


def _render_ml_pairs(rows: "list[dict]", window: str) -> None:
    """Every pair shown, the most profitable first: a click on its job opens
    the job in the Tuning tab, and its box is what Set Orchestra takes
    (`_render_ml_orchestra`)."""
    money = st.column_config.NumberColumn
    by_profit = sorted(rows, key=lambda r: r["per_session"], reverse=True)
    table_jobs = [r["job_ids"] for r in by_profit]
    keys = [f"{r['ticker']}:{r['model_key']}" for r in by_profit]
    current = default_orchestra_pairs()
    # The boxes open ticked on the pairs Orchestra opens on now. Keyed on the
    # pairs and that default, so other filters or a new default tick them
    # afresh rather than keeping ticks made against other rows; and on a count
    # each opened job raises, so the table comes back with no cell selected and
    # the same job can be clicked again.
    digest = hashlib.sha1(json.dumps([keys, current]).encode("utf-8")).hexdigest()[:8]
    table_key = f"ml_pairs_{st.session_state.get(_ML_PAIRS_OPENED, 0)}_{digest}"
    picked = st.dataframe(pd.DataFrame([
        {
            "ticker": r["ticker"],
            "model": _apple_model_label(r["model_key"]),
            "per_session": r["per_session"],
            "return_pct": r["return_pct"],
            "session_std": r["session_std"],
            "sharpe": r["sharpe"],
            "sessions": r["sessions"],
            "trades": r["trades_per_session"],
            "days": 100.0 * r["days_up"] / r["sessions"],
            "best_day": r["best_day"],
            "worst_day": r["worst_day"],
            "skips": ", ".join(ml_summary.event_label(c) for c in r["skip_events"]) or "—",
            "jobs": ", ".join(r["job_ids"]),
        }
        for r in by_profit
    ]), hide_index=True, placeholder="—", key=table_key,
        selection_mode=["multi-row", "single-cell"],
        selection_default={"selection": {"rows": [i for i, k in enumerate(keys) if k in current]}},
        on_select=lambda: _ml_open_job(table_key, table_jobs),
        column_config={
        "ticker": "Instrument",
        "model": "Model",
        "per_session": money("Profit a session ($)", format="%+.2f"),
        "return_pct": money("Return a session", format="%+.3f%%",
                            help="Profit a session as a share of the starting cash."),
        "session_std": money(
            "Std a session ($)", format="%.2f",
            help="The standard deviation of the profit from session to session over the "
            "window, every session counted, traded or not.",
        ),
        "sharpe": _ml_sharpe_column("The pair's "),
        "sessions": "Sessions",
        "trades": money(
            "Trades a session", format="%.1f",
            help="Buy fills a session, every rung of a ladder counted, as the Tuning tab's "
            "Trades counts them — every session counted, traded or not. A replay scored "
            "before its fills were counted session by session (before 2026-10-27) has its "
            "dataset's total shared over the sessions it traded: exact over its whole week, "
            "near it where the window starts mid-week.",
        ),
        "days": money(
            "Days up", format="%.0f%%",
            help="The share of the window's sessions that made money, every session "
            "counted: one it made no trade on, or sat out by rule, is not up.",
        ),
        "best_day": money("Best day ($)", format="%+.2f"),
        "worst_day": money("Worst day ($)", format="%+.2f"),
        "skips": st.column_config.TextColumn(
            "Sits out",
            help="The days its current configuration makes no trade on by rule "
            "(`skip_events`): those count as flat sessions above. Where a tuning job replayed "
            "it trading them anyway, the event table below shows what they made, marked *left out*.",
        ),
        "jobs": st.column_config.TextColumn(
            "Tuning jobs",
            help="The jobs whose replays were read, newest first — or, where no job has "
            "replayed the current configuration itself, the one it was picked from. Click one to open its "
            "results in the Tuning tab (the newest, where there are several).",
        ),
    })
    agent_note(
        ":material/ads_click: Click a job under **Tuning jobs** to open its results in the "
        "Tuning tab. Tick the pairs Orchestra should open on and press **Set Orchestra**."
    )
    _render_ml_orchestra(keys, picked.selection.rows, window)


# How many jobs the pairs table has opened, which keys the table afresh.
_ML_PAIRS_OPENED = "ml_pairs_opened"


def _ml_open_job(table_key: str, jobs: "list[list[str]]") -> None:
    """Open the job of the pairs-table cell just clicked under Tuning jobs
    (its row's newest, `jobs` in the table's order) in the Tuning tab -- a
    callback for the reason SimLab's `_open_run_in_results` is one. A click on any other
    column does nothing."""
    state = st.session_state.get(table_key) or {}
    for row, column in (state.get("selection") or {}).get("cells") or ():
        if column == "jobs" and 0 <= row < len(jobs) and jobs[row]:
            st.session_state["tune_selected_job"] = jobs[row][0]
            st.session_state[_ML_PAIRS_OPENED] = st.session_state.get(_ML_PAIRS_OPENED, 0) + 1
            st.session_state[TAB_STATE_KEY] = TAB_TUNING
            return


# What "Set Orchestra" just did, for the rerun its click causes to say so.
_ML_ORCHESTRA_DONE = "ml_orchestra_done"


def _ml_set_orchestra(pairs: "list[str]", window: str) -> None:
    """Make `pairs` Orchestra's default pairs (an on_click callback)."""
    orchestra_defaults.set_pairs(pairs, source={"from": "ML Lab Insights", "window": window})
    st.session_state[_ML_ORCHESTRA_DONE] = "set"


def _ml_restore_orchestra() -> None:
    """Back to the tuned pairs (an on_click callback)."""
    orchestra_defaults.clear()
    st.session_state[_ML_ORCHESTRA_DONE] = "restored"


def _render_ml_orchestra(keys: "list[str]", ticked: "list[int]", window: str) -> None:
    """Under the pairs table, the button that makes its ticked pairs
    Orchestra's default pairs (`orchestra_defaults`): what its pair picker
    opens on, live and here. `keys` are the table's rows as racer keys. The
    button replaces the default whole, so a pair of it the table does not show
    is named as about to go."""
    current = default_orchestra_pairs()
    chosen = [keys[i] for i in ticked if i < len(keys)]
    offered = set(orchestra_all_pairs())
    racers = [k for k in chosen if k in offered]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(
            "Set Orchestra", icon=":material/queue_music:", type="primary",
            disabled=not racers, key="ml_set_orchestra",
            on_click=_ml_set_orchestra, args=(racers, window),
            help="Makes the ticked pairs, and only those, what Orchestra's pair picker opens "
            "on — in the live app and in SimLab's Simulate setups, on their next rerun. A "
            "running Orchestra keeps its pairs until ▶ Start.",
        )
        if orchestra_defaults.pairs() is not None:
            st.button(
                "Restore the tuned pairs", icon=":material/undo:", key="ml_restore_orchestra",
                on_click=_ml_restore_orchestra,
                help="Orchestra opens on every pair ML Lab's tuning has picked levels for, "
                "as it did before a default was set here.",
            )
    dropped = [k for k in current if k not in keys]
    if dropped and racers:
        st.caption(
            f":material/warning: Set Orchestra would also drop "
            f"{', '.join(racer_label(k) for k in dropped)}: not in the table above, and only "
            "the ticked pairs are kept."
        )
    left_out = [k for k in chosen if k not in offered]
    if left_out:
        st.caption(
            f":material/warning: {', '.join(racer_label(k) for k in left_out)} cannot race "
            "in Orchestra, so Set Orchestra leaves "
            f"{'it' if len(left_out) == 1 else 'them'} out."
        )
    done = st.session_state.pop(_ML_ORCHESTRA_DONE, None)
    stored = orchestra_defaults.load()
    names = ", ".join(racer_label(k) for k in current)
    if done == "set":
        st.success(f"Orchestra now opens on {names}.", icon=":material/check_circle:")
    elif done == "restored":
        st.success(f"Orchestra opens on the tuned pairs again: {names}.",
                   icon=":material/check_circle:")
    else:
        st.caption(
            f"Orchestra opens on {names} — "
            + (f"set here on {stored['set_at'][:10]}." if stored
               else "the tuned pairs; nothing has been set here.")
        )


def _render_ml_events(
    series: "list[ml_summary.BaseSeries]", span: "tuple[str, str]",
    dated_by: "list[ml_summary.BaseSeries]",
) -> None:
    """The event days of `series`, the pairs shown. `dated_by` is every pair:
    a shock counts for the whole market once any instrument's briefing flagged
    it, so what is a normal day must not change with the pairs shown."""
    st.markdown("##### :material/event: Event days against a normal day")
    days = [d for s in dated_by for d in s.daily]
    events = ml_summary.events_by_day(sorted({s.ticker for s in dated_by}), days)
    impact, normals = ml_summary.event_impact(series, events, span)
    if not impact:
        st.info(
            "No event day in this window — no CPI or jobs report, no report for any of the "
            "instruments, no shock the calendar or a briefing flagged.",
            icon=":material/event_available:",
        )
        return
    summaries = ml_summary.event_summaries(impact)
    lines = [_ml_event_line(g) for g in summaries]
    instruments = ml_summary.instrument_impact(impact)
    better = [i for i in instruments if i["delta"] > 0]
    worse = [i for i in reversed(instruments) if i["delta"] <= 0]

    def instrument_text(i: dict) -> str:
        return (
            f"**{i['ticker']}** {_tuning_usd(i['delta'])} a session against a normal day "
            f"({_tuning_usd(i['event_mean'])} on event days, {_tuning_usd(i['normal_mean'])} "
            f"normally; {i['better']} of {i['sessions']} better)"
        )

    if better:
        lines.append(":green[**Did better on event days:**] " + "; ".join(map(instrument_text, better)))
    if worse:
        lines.append(":red[**Did worse on event days:**] " + "; ".join(map(instrument_text, worse)))
    st.markdown("\n".join(f"- {line}" for line in lines))
    counted = [n["normal_days"] for n in normals if n["normal_days"]]
    if counted:
        st.caption(
            f"{len(summaries)} event day{'s' if len(summaries) != 1 else ''} in the window, "
            "each a single session per pair, set against the pair's own mean on the window's "
            f"normal days ({min(counted)}–{max(counted)} of them)."
        )
        agent_note(
            "This is what happened, not an estimate of what an event does. A normal day has "
            "no event and was traded under a forecast; a session the current configuration "
            "sat out by its own rule is not counted either way. Events are dated after the fact — the calendar's "
            "every row, the day after a report, a shock a pre-market briefing flagged — so a "
            "shock that broke mid-session counts here although no trader could have sat it out."
        )

    columns = sorted({r["day"] for r in impact})
    pairs = sorted(
        {(r["model_key"], r["ticker"]) for r in impact}, key=lambda p: (p[1], p[0]), reverse=True
    )
    by_cell = {(r["model_key"], r["ticker"], r["day"]): r for r in impact}
    # A day's column names every event any pair had on it, an instrument's own
    # (a report) with the instrument.
    labels: "dict[str, dict[str, None]]" = {}
    for r in impact:
        labels.setdefault(r["day"], {}).update(
            dict.fromkeys(e.label + (f" ({e.scope})" if e.scope else "") for e in r["events"])
        )
    z, text = [], []
    for model_key, ticker in pairs:
        z_row, text_row = [], []
        for day in columns:
            row = by_cell.get((model_key, ticker, day))
            z_row.append(row["delta"] if row and row["delta"] is not None else None)
            text_row.append(
                "" if row is None else "sat out" if row["sat_out"]
                else "no forecast" if row["delta"] is None
                else _ml_usd(row["delta"]) + ("*" if row["left_out"] else "")
            )
        z.append(z_row)
        text.append(text_row)
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"{_ml_day(d)} · {' + '.join(labels[d])}" for d in columns],
        y=[_ml_pair(m, t) for m, t in pairs],
        text=text, texttemplate="%{text}", colorscale="RdYlGn", zmid=0, hoverongaps=False,
        colorbar=dict(title="$ vs normal"),
        hovertemplate="%{y}, %{x}: %{z:+,.2f} $ against a normal day<extra></extra>",
    ))
    fig.update_layout(title="What each event day made against a normal day ($)")
    st.plotly_chart(chart_layout(fig, height=max(280, 32 * len(pairs) + 140)))
    if any(r["left_out"] for r in impact):
        st.caption(
            "\\* Left out by the pair's current configuration: shown from a tuning job's "
            "replay of it that traded the session, and counted as a flat session in the profits "
            "and returns above, as its own rule makes it."
        )

    money = st.column_config.NumberColumn
    with st.expander(f"Every event session ({len(impact)})", icon=":material/table_rows:"):
        st.dataframe(pd.DataFrame([
            {
                "day": r["day"],
                "event": " + ".join(
                    e.label + (f" ({e.what})" if e.what else "") for e in r["events"]
                ),
                "ticker": r["ticker"],
                "model": _apple_model_label(r["model_key"]),
                "profit": r["profit"],
                "normal": r["normal_mean"],
                "delta": r["delta"],
                "sigma": r["sigma"],
                "note": "sat out by its current configuration" if r["sat_out"]
                else "no forecast" if r["delta"] is None
                else "left out by its current configuration; a replay traded it"
                if r["left_out"] else "",
            }
            for r in sorted(impact, key=lambda r: (r["day"], r["ticker"]), reverse=True)
        ]), hide_index=True, column_config={
            "day": "Day",
            "event": st.column_config.TextColumn("Event", width="large"),
            "ticker": "Instrument",
            "model": "Model",
            "profit": money("Profit ($)", format="%+.2f"),
            "normal": money("Normal day ($)", format="%+.2f",
                            help="The pair's mean profit on the window's normal days."),
            "delta": money("Against normal ($)", format="%+.2f"),
            "sigma": money(
                "In normal spreads", format="%+.1f",
                help="The difference in standard deviations of the pair's normal days: "
                "beyond ±1 is a session out of the ordinary for that pair.",
            ),
            "note": "Note",
        })


def _ml_event_line(group: dict) -> str:
    """One event day as an insight line: what it was, and who did better or
    worse on it than on a normal day."""
    scopes = sorted({e.scope for e in group["events"] if e.scope})
    what = " + ".join(e.label for e in group["events"])
    head = f"**{_ml_day(group['day'])} · {what}**" + (f" ({', '.join(scopes)})" if scopes else "")
    rows = group["rows"]
    skipped = group["skipped"]
    left = sum(1 for r in rows if r.get("left_out"))
    parts = []
    if left:
        parts.append(
            f"{left} left out by {'its' if left == 1 else 'their'} current "
            f"configuration{'' if left == 1 else 's'}, shown as replayed"
        )
    if skipped:
        sat = sum(1 for r in skipped if r["sat_out"])
        if sat:
            parts.append(f"{sat} sat it out by {'its' if sat == 1 else 'their'} current "
                         f"configuration{'' if sat == 1 else 's'}")
        if len(skipped) - sat:
            parts.append(f"{len(skipped) - sat} had no forecast")
    tail = " (" + ", ".join(parts) + ")" if parts else ""
    if not rows:
        return f"{head} — not traded{tail}."
    if len(rows) == 1:
        r = rows[0]
        return (
            f"{head} — {_ml_pair(r['model_key'], r['ticker'])} made {_tuning_usd(r['profit'])}, "
            f"\\${abs(r['delta']):,.0f} {'more' if r['delta'] >= 0 else 'less'} than on "
            f"a normal day ({_tuning_usd(r['normal_mean'])}){tail}."
        )
    best, worst = group["best"], group["worst"]
    return (
        f"{head} — {group['better']} of {len(rows)} pairs made more than on a normal day{tail}. "
        f"Best: {_ml_pair(best['model_key'], best['ticker'])} {_tuning_usd(best['delta'])} "
        f"against normal; worst: {_ml_pair(worst['model_key'], worst['ticker'])} "
        f"{_tuning_usd(worst['delta'])}."
    )


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------

# Labels rather than a literal list at the call site, as in `simlab.app`: the
# active tab is session state (`TAB_STATE_KEY`) and the value stored there is a
# label. The order is the user's (2026-12-13): what the models' current
# configurations have made, the models themselves, the settings they trade on,
# how they have held up, and the data all of it reads.
TAB_INSIGHTS = ":material/query_stats: Insights"
TAB_MODELS = ":material/neurology: Models"
TAB_TUNING = ":material/tune: Tuning"
TAB_DRIFT = ":material/monitoring: Drift"
TAB_DATASETS = ":material/database: Datasets"
ML_LAB_TABS = [TAB_INSIGHTS, TAB_MODELS, TAB_TUNING, TAB_DRIFT, TAB_DATASETS]
TAB_STATE_KEY = "ml_lab_tab"


def build_ui() -> None:
    st.set_page_config(page_title="AgentStonks ML Lab", page_icon="🧠", layout="wide")
    agent_note_style()
    st.title("ML Lab — model tuning and drift")
    agent_note(
        "Tune the settings each model trades on, see what its current configuration has made "
        "lately, and check that it is still as accurate as when it was trained. The agents are "
        "simulated in **SimLab** (`streamlit run sim_main.py`), on the same datasets."
    )
    # Parse each tuning job once per version of its file, not on every rerun
    # (`tuning.keep_parsed_records`): only this process, never a worker's.
    sim_tuning.keep_parsed_records()
    repair_incomplete_store()
    refresh_tab_keep()
    tab_insights, tab_models, tab_tuning, tab_drift, tab_datasets = st.tabs(
        ML_LAB_TABS, key=TAB_STATE_KEY,
        # Makes the active tab writable, which is how a job on Insights opens in
        # Tuning (`_ml_open_job`), and tells `draw_tab` which tab is open so the
        # hidden ones are skipped: Insights and Tuning each read the whole
        # tuning store, and Drift loads models.
        on_change="rerun",
    )
    draw_tab(TAB_INSIGHTS, tab_insights, render_insights_tab)
    draw_tab(TAB_MODELS, tab_models, model_catalogue_panel)
    draw_tab(TAB_TUNING, tab_tuning, render_tuning_tab)
    draw_tab(TAB_DRIFT, tab_drift, render_drift_tab)
    draw_tab(TAB_DATASETS, tab_datasets, render_datasets_tab)
