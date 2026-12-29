"""Parameter tuning for Apple Trader: sweep one grid over several datasets and sum them.

TimeToChange3's notebook 05 swept the buy and sell distances over its sessions
and read a profit heatmap; `scripts/sweep_levels.py` turned that into the
per-ticker defaults this app shipped first. This module is the same exercise
on SimLab's replay engine, with two differences that are the point of doing it here:

* **every cell is a real replay.** Each combination runs through
  `SimulationEngine` with the real `DayRangeTrader` -- market fills near the
  bar's close, the managed exit, the flatten window -- not a re-implementation
  of the rule. What a cell scores is what that configuration would have done in
  a Simulate run, down to the fill. The notebook's limit fills at the level are
  kinder, so expect lower numbers than its heatmap.
* **the grid is swept on every dataset of the job, and the pick is read off
  their sum.** A grid always has a best cell, and on a handful of sessions it
  is mostly the luckiest one. One week's heatmap says little; the same grid
  over several weeks, heatmap by heatmap and then summed, shows which region
  keeps paying. The pick is the best total profit on that sum, or its best
  Sharpe ratio (`PICK_SHARPE`).

A job grows. Tuning is a weekly chore -- a new week of tape arrives, and the
question is whether the pick still holds with it -- so a finished job takes a
new dataset (`add_dataset`): the same base configuration and axes are swept
over it, and the sum and the pick are re-read. A dataset can be dropped again
(`remove_dataset`), which costs no replay at all. The same chore over every job
at once is a *sweep* (`start_sweep`): one detached process adds the datasets
each job lacks and runs the jobs one after another, the base configurations
no job replays first. A sweep need not be the whole grid: it can take only the
pairs' current configurations, or only the squares next to them
(`neighborhood`), which a job keeps beside its datasets (`partial_datasets`).

Jobs written before this (2026-09-26) had exactly two datasets, a *tune* and a
*test* one, under `spec.tune_dataset` / `spec.test_dataset`. `_upgrade` reads
them as a job over those two datasets, so they take part in the new workflow
like any other.

What a job is
-------------
One JSON record under `data/simlab/tuning/`, plus a sidecar log. Cells are kept
per dataset, keyed by the dataset's name (`record["cells"][name]`, likewise
`record["baseline"][name]`). The work runs in a detached worker
(`python -m ml_lab.tuning <job_id>`) for the same reason experiments do: the
simulation clock and `simulation_context` are process globals, so one process
can host one replay at a time. Cells fan out over a spawn-context process pool
inside that worker. The progress bar reads the checkpoint plus its JSONL
journal, compacted periodically and at completion. The worker replays whatever
the record has no answer for yet, which is what makes adding a dataset or
resuming a stopped job the same operation as running a new one.

Up to five parameters are tuned at once. Two is what a heatmap can show, so a
third, a fourth and a fifth are each shown over the first two's heatmap one value
at a time, or collapsed square by square to their best value or their average
(`slice_cells`). Every other field comes from the base configuration. A combination the config refuses
(a sell level at or under the buy level, a take fraction of 0) is recorded as
an *invalid* cell rather than replayed or silently dropped, so the heatmap
shows the hole where it is.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import multiprocessing
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from agent_stonks.apple_trader import (
    APPLE_TRADER_KEY,
    RULE_PROVIDER,
    AppleTraderConfig,
    config_settings,
    config_signature,
    model_ticker_error,
)
from agent_stonks.config import (
    BREACH_LABELS,
    BREACH_OFFERED,
    BREACH_POLICIES,
    TAKE_TRIGGERS,
    TAKE_TRIGGER_LABELS,
)
from agent_stonks import apple_models, cache_files, event_days, trading_costs
from simlab.replay_inputs import replay_inputs as _replay_inputs, replay_version
from agent_stonks.apple_models import (
    STRATEGY_DAYRANGE, STRATEGY_PROBABILITY, STRATEGY_ROOM, STRATEGY_BARRIER,
)
from agent_stonks.market_hours import MARKET_TZ

TUNING_DIR = Path(__file__).resolve().parent.parent / "data" / "simlab" / "tuning"
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

RUNNING = "running"
FINISHED = "finished"
FAILED = "failed"
STOPPED_ERROR = "stopped by user"

# The two roles a job's datasets had before a job could hold any number of
# them. Only `_upgrade` reads them now.
TUNE = "tune"
TEST = "test"
BASELINE = "baseline"

#: What the pick is chosen on: the total profit over every dataset of a job
#: (unless it picks by Sharpe ratio, `PICK_SHARPE`).
PICK_METRIC = "profit"

# How many parameters one job sweeps. A heatmap shows two; a third, a
# fourth and a fifth are each shown a slice at a time over them, or collapsed
# (`slice_cells`). Five and 2000 since 2026-12-04 (the user's; four and 1200
# before).
MAX_AXES = 5
# A guard against a slip of the step size queueing hours of replays.
MAX_CELLS = 2000
# The same guard for the Simulate tab's per-setup sweep, and much lower for a
# reason: a tuning cell is a replay on a pooled worker inside one job, while a
# swept configuration there is a queued *experiment* -- its own subprocess, its
# own run record, its own row in Results. A hundred of those is an afternoon
# and a Results page nobody reads.
MAX_SWEEP_CONFIGS = 64

# How the best cell is chosen on the tuning dataset.
PICK_MAX = "max"
PICK_PLATEAU = "plateau"
# Not the most profit but the most profit for how much it swung from session
# to session (`sharpe`): a steady earner over a bigger total carried by a day.
PICK_SHARPE = "sharpe"
# The highest share of winning round trips (`win_rate`): one of the best
# options the Tuning tab lists and outlines (`bests`).
PICK_WIN_RATE = "win_rate"

# What a cell is scored by. Every metric is "higher is better". The labels
# carry no "$": they reach Streamlit markdown, where a bare dollar sign opens a
# formula.
METRICS = {
    "profit": "Total profit",
    # What the heatmaps are drawn by (`with_session_stats`): the total over
    # the sessions, so it ranks a job's cells as the total does.
    "per_session": "Profit a session",
    "return_pct": "Return",
    "days_up": "Profitable days",
    "worst_day": "Worst day",
}

# A day's profit below this many dollars in either direction is a flat day,
# not a win or a loss -- float noise on a ledger that never traded.
_FLAT_DAY_USD = 0.005


@dataclass(frozen=True)
class Tunable:
    """One `AppleTraderConfig` field a grid can sweep, and its legal range.

    `default_range` is the (from, to, step) the form starts on: coarse enough
    that a two-parameter grid stays a few dozen replays, wide enough to reach
    past every shipped default.
    """

    name: str
    label: str
    minimum: float
    maximum: float
    step: float
    default_range: "tuple[float, float, float]"
    fmt: str = "%.2f"
    integer: bool = False


TUNABLES: "dict[str, Tunable]" = {
    t.name: t
    for t in (
        # "unit" rather than "ADR": which yardstick a k is counted in is the
        # run's own `level_unit`, and a grid swept under one is not comparable
        # with a grid swept under the other. The setup form names it; a column
        # header has no room to and must not name the wrong one.
        Tunable("buy_k", "Buy distance (× unit below H)", 0.05, 3.0, 0.05, (0.30, 0.90, 0.10)),
        Tunable("sell_k", "Sell distance (× unit below H)", 0.0, 3.0, 0.05, (0.05, 0.45, 0.10)),
        # The other sell level, over the fill rather than under H. Its 0 is the
        # sell under H (`sell_k`), so one axis from 0 sets the two side by side;
        # above 0 a `sell_k` axis is not read and collapses.
        Tunable(
            "sell_gain_k", "Sell above the fill (× unit, 0 = below H)", 0.0, 3.0, 0.05,
            (0.0, 0.60, 0.10),
        ),
        Tunable(
            "stop_gain_fraction", "Stop loss (× the predicted gain)", 0.0, 3.0, 0.05,
            (0.0, 1.0, 0.25),
        ),
        # Under "brownian" or "conditional": the share of the Brownian reach an
        # extension adds past the extreme. 0 is the extreme so far, 1 the walk's
        # expected further run (2026-12-03).
        Tunable(
            "breach_reach_k", "Breach extension (× Brownian reach)", 0.0, 3.0, 0.05,
            (0.0, 1.0, 0.25),
        ),
        Tunable(
            "momentum_confirmation_bars", "Momentum confirmation period (bars)", 0, 60, 1,
            (2, 15, 1), "%d", integer=True,
        ),
        # The take and the entry gate as they were 2026-09-23 to -24. Still
        # tunables so a stored sweep over one reads back as the grid it was;
        # not offered for a new one (`LEGACY_AXES`), since neither can be set
        # beside the confirmation.
        Tunable(
            "negative_momentum_bars", "Negative momentum look-back, legacy (bars)", 0, 120, 1,
            (5, 30, 5), "%d", integer=True,
        ),
        Tunable(
            "negative_for_bars", "Negative for, legacy (bars in a row)", 1, 60, 1,
            (1, 10, 1), "%d", integer=True,
        ),
        # The take as it used to be written (`AppleTraderConfig.momentum_fade_bars`
        # and, before that, `momentum_drop`). Still tunables so a stored sweep
        # over either is still read back as the grid it was (`derived_jobs`);
        # not offered for a new one (`LEGACY_AXES`), since neither can be set
        # beside the negative-momentum look-back.
        Tunable(
            "momentum_fade_bars", "Momentum fade look-back, legacy (bars)", 0, 120, 1,
            (5, 30, 5), "%d", integer=True,
        ),
        Tunable(
            "momentum_drop", "Momentum fade, legacy (σ off its peak)", 0.0, 5.0, 0.1,
            (0.0, 2.0, 0.5), "%.1f",
        ),
        # 0 is the take off -- the momentum fade and the zone alike, since the
        # zone sells the same share.
        Tunable("take_fraction", "Share taken on negative momentum", 0.0, 1.0, 0.05, (0.30, 1.0, 0.10)),
        # The forming-zone take's zone; nothing else reads them, and the
        # signature leaves them out while it is off. 0 is the zone off (the
        # form's "either"); 1 is a refused cell.
        Tunable(
            "zone_min_bars", "Zone length (bars)", 0, 120, 1,
            (10, 30, 5), "%d", integer=True,
        ),
        Tunable(
            "zone_width", "Zone band (× minute move)", 0.5, 10.0, 0.5,
            (2.0, 5.0, 1.0), "%.1f",
        ),
        Tunable(
            "take_after_minutes", "Take only after time (min)", 0, 390, 1,
            (0, 30, 5), "%d", integer=True,
        ),
        Tunable(
            "time_limit_minutes", "Time limit: sell in profit after (min)", 0, 390, 5,
            (0, 120, 30), "%d", integer=True,
        ),
        # The gate the time above replaced (2026-09-29 to 10-02). Still a
        # tunable so a stored sweep over it reads back as the grid it was; not
        # offered for a new one (`LEGACY_AXES`).
        Tunable(
            "take_min_gain_fraction", "Take only after gaining, legacy (× predicted gain)",
            0.0, 1.0, 0.05, (0.0, 0.50, 0.10),
        ),
        Tunable(
            "hold_min_gain_k", "Keep a runner if target ≥ (× unit)", 0.0, 3.0, 0.05,
            (0.0, 0.60, 0.10),
        ),
        Tunable(
            "min_win_k", "Stand down under (× unit a share)", 0.0, 3.0, 0.05,
            (0.0, 0.40, 0.10),
        ),
        Tunable(
            "max_fall_k", "No buy into a fall over, legacy (× unit)", 0.0, 3.0, 0.05,
            (0.0, 0.50, 0.10),
        ),
        Tunable(
            "position_pct", "Position size (% of cash)", 1.0, 100.0, 5.0,
            (25.0, 100.0, 25.0), "%.0f",
        ),
        Tunable(
            "flatten_before_close_min", "Flatten before close (min)", 1, 60, 1,
            (1, 15, 2), "%d", integer=True,
        ),
        # GoodMoments' rules (the probability strategy): only a grid on that
        # model offers them, and only they are offered there (`axes_for`). The
        # notebook's own grid was entry 0.02-0.10 x stop 0.2-0.75 x take 0.2 or
        # none (`gm_exit` is not an axis: "off" is not a number on a grid).
        Tunable(
            "gm_enter", "Entry: edge at least", -0.20, 0.30, 0.005,
            (0.0, 0.10, 0.02), "%.3f",
        ),
        Tunable(
            "gm_take_k", "Take-profit (ADR over the fill; at peak volatility if adaptive)",
            0.0, 2.0, 0.05, (0.10, 0.40, 0.10),
        ),
        # A number here makes the take follow the intraday volatility curve,
        # from `gm_take_k` at its peak to this at its trough; a cell above the
        # take-profit is an invalid hole.
        Tunable(
            "gm_take_min_k", "Take-profit at the quietest minute (ADR, follows volatility)",
            0.0, 2.0, 0.05, (0.05, 0.20, 0.05),
        ),
        Tunable(
            "gm_stop_k", "Stop (ADR under the fill)", 0.0, 3.0, 0.05,
            (0.25, 1.0, 0.25),
        ),
        Tunable(
            "gm_confirm_bars", "Momentum confirmation period (bars, GoodMoments)", 0, 60, 1,
            (0, 6, 1), "%d", integer=True,
        ),
        # GoodMoments' circuit breaker: how much each stop raises the entry
        # for the rest of the session; 0 is the notebook's rule.
        Tunable(
            "gm_stop_raise", "Entry raise per stop (edge, circuit breaker)", 0.0, 0.30, 0.005,
            (0.0, 0.10, 0.025), "%.3f",
        ),
        Tunable("gm5_enter", "Entry probability (at least)", 0.01, 1.0, 0.01,
                (0.75, 0.81, 0.01), "%.3f"),
        Tunable("gm5_exit", "Exit probability (at most)", 0.0, 0.99, 0.01,
                (0.50, 0.74, 0.04), "%.3f"),
        Tunable("gm5_take_k", "Take-profit (ADR over fill)", 0.005, 2.0, 0.005,
                (0.10, 0.25, 0.025), "%.3f"),
        Tunable("gm5_stop_k", "Stop (ADR under fill)", 0.005, 3.0, 0.005,
                (0.075, 0.30, 0.075), "%.3f"),
        # Next2h's rules (the room strategy), the same way. Notebook 5's
        # grid was room ratio 1.0-1.25 x take 0.5-1.0 x stop 0.5-3 (x long only
        # or both sides, which this long-only ledger does not offer). The grid
        # starts at 0.85 to take in MU's 0.933: MU's room up is almost never
        # above its room down, so 1.0 and up would be a grid of no trades.
        Tunable(
            "next2h_rr", "Entry: room up at least (× the room down)", 0.5, 3.0, 0.05,
            (0.85, 1.25, 0.05), "%.2f",
        ),
        Tunable(
            "next2h_take_k", "Take-profit (× the room up)", 0.0, 2.0, 0.05,
            (0.5, 1.0, 0.25),
        ),
        Tunable(
            "next2h_stop_k", "Stop (× the room down)", 0.0, 6.0, 0.25,
            (0.5, 3.0, 0.5),
        ),
        # The app's own (2026-12-27): under ~0.2 it is inside the noise of a few minutes,
        # over ~0.6 it hardly ever sells.
        Tunable(
            "next2h_adr_stop_k", "Stop loss (ADR under the fill, Next2h)", 0.0, 3.0, 0.05,
            (0.2, 0.6, 0.1),
        ),
        Tunable(
            "next2h_hold_minutes", "Out after (min from the decision, Next2h)", 1, 390, 5,
            (60, 120, 30), "%d", integer=True,
        ),
    )
}

@dataclass(frozen=True)
class Choice:
    """One `AppleTraderConfig` field varied over a fixed set of rules.

    The counterpart of `Tunable` for the settings that are not numbers: which
    reference the levels hang off, and what happens when the session trades
    through the forecast. They have no range and no step -- a sweep over one is
    a set of named alternatives, and the whole set is the useful default.

    A grid axis like any other, in the Tuning tab as well as the Simulate
    tab's per-setup sweep: a heatmap with a row per rule reads exactly as one
    with a row per level, and a sweep of the levels under each forecast policy
    is the comparison the policies have never had.

    What a set of rules does not have is a *neighbourhood*. Two adjacent buy
    distances are nearly the same strategy, which is what makes the plateau
    pick mean something; two forecast policies are not near each other in any
    sense, so `pick_best` reads a plateau along the numeric axes only.
    """

    name: str
    label: str
    options: "tuple[str, ...]"
    #: option -> what the form and the captions call it.
    labels: "dict[str, str]"
    #: The same field named for a chart axis or a job label, where `label` is a
    #: whole sentence and what it sits next to is two words.
    short: str = ""
    #: What a picker offers for a new sweep, when that is not all of `options`:
    #: an earlier rule stays a valid option so a stored job still reads back,
    #: but is not offered again.
    offered: "tuple[str, ...]" = ()
    #: option -> a chart tick, for options that are not words themselves: a
    #: switch's True and False tick as "on" and "off".
    ticks: "dict" = field(default_factory=dict)

    @property
    def pickable(self) -> "tuple[str, ...]":
        """The options a picker lists for a new sweep."""
        return self.offered or self.options


CHOICES: "dict[str, Choice]" = {
    c.name: c
    for c in (
        Choice(
            "breach_update", "If the session trades outside the forecast",
            tuple(BREACH_POLICIES), dict(BREACH_LABELS), short="Forecast breach",
            offered=tuple(BREACH_OFFERED),
        ),
        Choice(
            "take_trigger", "Take short of the sell level",
            tuple(TAKE_TRIGGERS), dict(TAKE_TRIGGER_LABELS), short="Take trigger",
        ),
        # Two switches as two-option rules (2026-12-03): the options are the
        # field's own values, so a cell's overrides are a config's as they are.
        Choice(
            "breach_decay", "Breach extension shrinks with the time left",
            (False, True),
            {False: "Held where the breach left it", True: "Shrinks with the time left"},
            short="Extension shrinks", ticks={False: "off", True: "on"},
        ),
        Choice(
            "breach_rearm", "A buy level moved onto the price waits for a dip",
            (False, True),
            {False: "Buys on the bar that moved it", True: "Waits for a dip"},
            short="Re-arm after update", ticks={False: "off", True: "on"},
        ),
        # HiLo Next's two entries (2026-12-25): only a grid on that model
        # offers it (`axes_for`).
        Choice(
            "next2h_only", "What a buy needs besides Next2h's entry",
            (False, True),
            {False: "The price at the buy level", True: "Nothing: the buy level is skipped"},
            short="Skip the buy level", ticks={False: "off", True: "on"},
        ),
    )
}

# What the Simulate tab's per-setup sweep offers, in the order the form lists
# it: the two levels, then the rules about what they hang off, then the exits
# and the sizing -- the same reading order as the setup form above it.
#
# `flatten_before_close_min` is a `Tunable` and is deliberately not here. The
# run signature does not carry it (`config_signature`), and Results identifies
# a configuration by that signature, so varying it would queue several runs
# that collapse into one row -- a grid that looks like a comparison and is not.
BARRIER_AXES = ("gm5_enter", "gm5_exit", "gm5_take_k", "gm5_stop_k")
SWEEPABLE: "tuple[str, ...]" = (
    "buy_k",
    "sell_k",
    "sell_gain_k",
    "breach_update",
    "breach_reach_k",
    "breach_decay",
    "breach_rearm",
    "stop_gain_fraction",
    "momentum_confirmation_bars",
    "take_fraction",
    "take_after_minutes",
    "zone_min_bars",
    "zone_width",
    "time_limit_minutes",
    "min_win_k",
    "position_pct",
    "gm_enter",
    "gm_take_k",
    "gm_take_min_k",
    "gm_stop_k",
    "gm_confirm_bars",
    "gm_stop_raise",
    *BARRIER_AXES,
    "next2h_rr",
    "next2h_take_k",
    "next2h_stop_k",
    "next2h_adr_stop_k",
    "next2h_hold_minutes",
    "next2h_only",
)


# Everything a grid axis may be, numbers first: the order the Tuning tab and
# the Simulate tab's sweep both list their pickers in.
AXES: "tuple[str, ...]" = tuple(TUNABLES) + tuple(CHOICES)

# The fields GoodMoments' rules read, and so the only axes a grid on it can
# move -- a day-range field varied under it would queue the same replay many
# times over (the signature leaves those out), and these varied under a
# day-range model the same.
PROBABILITY_AXES: "tuple[str, ...]" = (
    "gm_enter", "gm_take_k", "gm_take_min_k", "gm_stop_k", "gm_confirm_bars", "gm_stop_raise",
    "time_limit_minutes", "position_pct",
)
# Next2h's fields, for the same reason.
ROOM_AXES: "tuple[str, ...]" = (
    "next2h_rr", "next2h_take_k", "next2h_stop_k", "next2h_adr_stop_k", "next2h_hold_minutes",
    "position_pct",
)
# A hybrid on GoodMoments' rules (`apple_models.levels_of`) reads those, plus
# the buy level its second vote is made at and how a breach moves it.
HYBRID_LEVEL_AXES: "tuple[str, ...]" = ("buy_k", "breach_update", "breach_reach_k", "breach_decay")
# What a new grid on each rule set starts from.
DEFAULT_AXES = {
    STRATEGY_DAYRANGE: ("buy_k", "sell_k"),
    STRATEGY_PROBABILITY: ("gm_enter", "gm_stop_k"),
    STRATEGY_ROOM: ("next2h_rr", "next2h_stop_k"),
    STRATEGY_BARRIER: ("gm5_enter", "gm5_stop_k"),
}
HYBRID_DEFAULT_AXES = ("gm_enter", "buy_k")
# A day-range model whose buys Next2h allows (`apple_models.gate_of`) sweeps its
# entry where the others sweep the momentum confirmation, which it has not.
GATED_DEFAULT_AXES = ("buy_k", "next2h_rr")


def axes_for(model_key: "str | None", names) -> "list[str]":
    """`names`, narrowed to the axes the named model's rule set reads."""
    if apple_models.strategy(model_key) == STRATEGY_PROBABILITY:
        hybrid = HYBRID_LEVEL_AXES if apple_models.levels_of(model_key) else ()
        return [n for n in names if n in PROBABILITY_AXES or n in hybrid]
    if apple_models.strategy(model_key) == STRATEGY_ROOM:
        return [n for n in names if n in ROOM_AXES]
    if apple_models.strategy(model_key) == STRATEGY_BARRIER:
        return [n for n in names if n in BARRIER_AXES or n == "position_pct"]
    gated = apple_models.gate_of(model_key) is not None
    return [
        n for n in names
        if (n in ("next2h_rr", "next2h_only") and gated) or not (
            n.startswith(("gm_", "gm5_", "next2h_"))
            or (n == "momentum_confirmation_bars" and gated)
        )
    ]


def default_axes(model_key: "str | None") -> "tuple[str, ...]":
    """What a new grid on the named model starts from."""
    if apple_models.levels_of(model_key):
        return HYBRID_DEFAULT_AXES
    if apple_models.gate_of(model_key):
        return GATED_DEFAULT_AXES
    return DEFAULT_AXES[apple_models.strategy(model_key)]


def axes_family(model_key: "str | None") -> str:
    """What the axis pickers are keyed by: the axes on offer differ per rule
    set, and a hybrid's from its rule set's."""
    family = apple_models.strategy(model_key)
    if apple_models.gate_of(model_key):
        return f"{family}+gate"
    return f"{family}+levels" if apple_models.levels_of(model_key) else family

# Axes a stored grid may have but a new one is not offered: a field kept only
# so old records replay.
LEGACY_AXES: "tuple[str, ...]" = (
    "momentum_fade_bars", "momentum_drop",
    "negative_momentum_bars", "negative_for_bars", "max_fall_k",
    "take_min_gain_fraction",
    # Off the form since 2026-10-27: the momentum fade and the zone are two
    # exits now, each switched off by its own 0, and the runner threshold is
    # a fixed rule.
    "take_trigger", "hold_min_gain_k",
)


def sweep_label(name: str) -> str:
    """One sweepable field's name, whether it is numeric or a set of rules."""
    field = TUNABLES.get(name) or CHOICES.get(name)
    return field.label if field else name


def value_label(name: str, value) -> str:
    """One value of one sweepable field, as the form and the captions show it."""
    choice = CHOICES.get(name)
    if choice is not None:
        return choice.labels.get(value, str(value))
    tunable = TUNABLES.get(name)
    try:
        return tunable.fmt % value if tunable else str(value)
    except TypeError:
        return str(value)


def axis_title(name: str) -> str:
    """An axis's name for a chart, a table or a job label: no unit, no sentence.

    `Tunable.label` carries the unit a k is counted in, which a form needs and
    an axis title next to its own tick values does not; `Choice.label` is a
    sentence for the same reason. Both are trimmed to the field's name here so
    a heatmap's two titles are the two parameters and not a paragraph.
    """
    choice = CHOICES.get(name)
    if choice is not None:
        return choice.short or choice.label
    return sweep_label(name).split(" (")[0]


def axis_tick(name: str, value) -> str:
    """One axis value, short enough to be a chart tick.

    A rule comes out as its own key -- `extreme`, `brownian` -- which is what
    `config_signature` writes and what a caption elsewhere in the app calls it.
    The sentence in `Choice.labels` is the axis *title*'s job; repeated down
    the side of a heatmap it is most of the chart.
    """
    choice = CHOICES.get(name)
    if choice is not None:
        return choice.ticks.get(value, str(value))
    return value_label(name, value)


# Wall-clock seconds one worker spends replaying one session, for the form's
# estimate. Measured on a stored AAPL week (a 4-session replay in ~0.6-0.8 s
# once the market index and the replay minute frame were in); each pool worker
# also pays a few seconds up front to import torch and load the bundle. A rough
# guide, not a promise.
SECONDS_PER_SESSION = 0.25


def estimated_seconds(
    spec: dict, prior: "dict | None" = None, datasets: "list[dict] | None" = None
) -> float:
    """Roughly how long sweeping `datasets` (default: all of the job's) takes.

    `prior` is `prior_cells`' answer, `{dataset name: {cell key: cell}}`: those
    replays are already on disk and the job skips them, so they cost nothing
    but still count towards its total.
    """
    cells = len(combos(spec))
    prior = prior or {}
    datasets = spec["datasets"] if datasets is None else datasets
    sessions = sum(
        (cells + 1 - len(prior.get(d["name"]) or ())) * len(d["days"]) for d in datasets
    )
    workers = max(1, min(int(spec.get("workers") or 1), (cells + 1) * max(len(datasets), 1)))
    return SECONDS_PER_SESSION * max(sessions, 0) / workers


# --- the grid ---------------------------------------------------------------


def axis_values(name: str, start: float, stop: float, step: float) -> list:
    """`start, start+step, ... <= stop` for one parameter, rounded to clean numbers."""
    tunable = TUNABLES[name]
    if step <= 0:
        raise ValueError(f"{tunable.label}: the step must be positive.")
    if stop < start:
        raise ValueError(f"{tunable.label}: the end is below the start.")
    if start < tunable.minimum or stop > tunable.maximum:
        raise ValueError(
            f"{tunable.label}: allowed range is {tunable.minimum:g} to {tunable.maximum:g}."
        )
    count = int(math.floor((stop - start) / step + 1e-9)) + 1
    values = [round(start + i * step, 6) for i in range(count)]
    return [int(round(v)) for v in values] if tunable.integer else values


def cell_count(axes: "list[dict]") -> int:
    """How many combinations `grid` would produce, without producing them.

    A size guard has to run *before* the grid exists: seven axes of ten values
    is ten million override dicts, and a form that builds them to find out it
    should not have is a hung page rather than a refusal.
    """
    count = 1
    for axis in axes:
        count *= len(axis["values"])
    return count


def grid(axes: "list[dict]") -> "list[dict]":
    """Every combination of the axes' values, as override dicts, row by row."""
    if not axes:
        return [{}]
    names = [axis["name"] for axis in axes]
    return [dict(zip(names, combo)) for combo in product(*(axis["values"] for axis in axes))]


def combos(spec: dict) -> "list[dict]":
    """Every combination a job sweeps, as override dicts in grid order.

    A job's grid is the product of its axes -- unless it is several jobs
    merged (`merge_jobs`): then `spec["grids"]` holds the grid each of them
    swept, `spec["axes"]` the union of their values, and the job is those
    grids' combinations together, in the order of the product of the union.
    The rest of that product -- a buy level from one range with a stop from
    the other -- is no combination of the job: nobody asked for it, so it is
    not replayed, counted missing or swept onto a dataset the job adds, and
    its square is blank.
    """
    axes = spec["axes"]
    grids = spec.get("grids")
    if not grids:
        return grid(axes)
    found: "dict[str, dict]" = {}
    for part in grids:
        for overrides in grid(part):
            found.setdefault(overrides_key(overrides), overrides)
    places = [{value: i for i, value in enumerate(axis["values"])} for axis in axes]
    names = [axis["name"] for axis in axes]
    ordered = sorted(
        found.values(), key=lambda o: tuple(p[o[n]] for p, n in zip(places, names))
    )
    return [{n: o[n] for n in names} for o in ordered]


def grid_members(spec: dict) -> "set[str] | None":
    """The `overrides_key`s of a merged job's combinations (`combos`), or None
    for a job whose grid is the whole product of its axes."""
    return {overrides_key(o) for o in combos(spec)} if spec.get("grids") else None


def _steps(axes: "list[dict]") -> "list[tuple[int, ...]]":
    """The offsets from a cell to its neighbourhood, itself included: one step
    either way along every axis, diagonals too.

    A neighbour only means something where a step along the axis is a small
    change in the same setting. It is on a numeric axis -- 0.35 is nearly
    0.30 -- and it is not on a set of rules, where the order is only the one
    the form lists them in. So a choice axis offers no offsets and a
    neighbourhood stays within one rule.
    """
    return list(product(*(
        (-1, 0, 1) if axis["name"] in TUNABLES else (0,) for axis in axes
    )))


def neighborhood(spec: dict, around: dict) -> "list[dict]":
    """The combinations of a job's grid at `around` and next to it (`_steps`),
    in grid order; none if `around` is not one of them."""
    axes = spec["axes"]
    try:
        here = _position({"overrides": around}, axes)
    except (KeyError, ValueError):
        return []  # a value the grid does not have
    cells = {_position({"overrides": o}, axes): o for o in combos(spec)}
    if here not in cells:
        return []  # between the ranges of a merged job's grids
    near = {tuple(p + step for p, step in zip(here, steps)) for steps in _steps(axes)}
    return [o for position, o in cells.items() if position in near]


def make_config(base: dict, overrides: dict) -> AppleTraderConfig:
    """The base configuration with one cell's values on top (may raise ValueError).

    Decoded through `rule_agents`, not straight into the dataclass, because a
    job's `base` is a *stored record* and outlives the fields it was written
    with. A key that did not exist when the job was saved has to decode to what
    its absence meant then (`_APPLE_LEGACY`) rather than to today's default --
    otherwise re-opening a job silently re-signs and re-runs it as a strategy it
    was never tuned under, and the heatmap already on screen belongs to a
    different configuration from the one its caption names.
    """
    from simlab.rule_agents import rule_agent

    return rule_agent(APPLE_TRADER_KEY).from_record({**base, **overrides})


def compare_settings(base: AppleTraderConfig, other: AppleTraderConfig) -> "list[dict]":
    """Two configurations side by side, setting by setting (`config_settings`):
    `{section, setting, base, other, changed}` in the form's order.

    A row only one of them has -- the ladder's step where only one buys less
    than everything, say -- is kept where it belongs rather than appended, with
    None on the side that has no such setting, and counts as changed.
    """
    left = {(s, name): value for s, name, value in config_settings(base)}
    right = {(s, name): value for s, name, value in config_settings(other)}
    order = list(left)
    previous = None
    for key in right:
        if key not in left:
            order.insert(order.index(previous) + 1 if previous is not None else 0, key)
        previous = key
    return [
        {
            "section": section, "setting": name,
            "base": left.get((section, name)), "other": right.get((section, name)),
            "changed": left.get((section, name)) != right.get((section, name)),
        }
        for section, name in order
    ]


def expand(
    base: AppleTraderConfig, axes: "list[dict]"
) -> "tuple[list[AppleTraderConfig], list[tuple[dict, str]]]":
    """`base` crossed with every combination of `axes`: (configurations, refused).

    The Simulate tab's sweep, and the one place that decides what a grid of
    settings actually queues. `axes` is the same `[{"name", "values"}]` shape
    `grid` takes, so a sweep and a tuning job describe a grid identically.

    Two kinds of cell never become a run, and they are different:

    * **refused** -- the configuration is not a strategy at all, and
      `AppleTraderConfig` says why (a sell level at or under the buy level, a
      take fraction of nothing). Returned with its reason rather than dropped,
      because a grid quietly one row short is worse than one that explains
      itself.
    * **collapsed** -- the configuration is real but signs the same as one
      already in the list, which happens whenever a varied field is switched
      off by another (`take_fraction` means nothing with `negative_momentum_bars` at 0,
      and the signature leaves it out). The whole pipeline identifies a run by
      its signature, so queueing both would be one Results row run twice.
      Silently collapsed here; the caller compares against `cell_count(axes)`
      to say how many.

    Order is the grid's, so the first configuration is every axis at its first
    value and the list reads like the form above it.
    """
    record = asdict(base)
    configs: "list[AppleTraderConfig]" = []
    refused: "list[tuple[dict, str]]" = []
    seen: "set[str]" = set()
    for overrides in grid(axes):
        try:
            config = make_config(record, overrides)
        except (TypeError, ValueError) as exc:
            refused.append((overrides, str(exc)))
            continue
        signature = config_signature(config)
        if signature in seen:
            continue
        seen.add(signature)
        configs.append(config)
    return configs, refused


# --- one cell ---------------------------------------------------------------


def evaluate(dataset: dict, base: dict, overrides: dict, starting_cash: float) -> dict:
    """Replay Apple Trader over one dataset with `overrides` applied to `base`.

    Module-level and dependency-light so a spawn-context pool worker can import
    and call it. The market is loaded per call: it is a few JSON files and
    costs milliseconds, where holding one per process would make the result
    depend on which worker happened to run the cell.
    """
    from simlab.engine import SimulationConfig, SimulationEngine
    from simlab.market import SimMarket

    try:
        config = make_config(base, overrides)
    except (TypeError, ValueError) as exc:
        return {"overrides": overrides, "invalid": str(exc)}

    days = [date.fromisoformat(d) for d in dataset["days"]]
    market = SimMarket([config.ticker], days, dataset["feed"])
    sim = SimulationConfig(
        personality=APPLE_TRADER_KEY,
        provider=RULE_PROVIDER,
        model=config_signature(config),
        api_key="",
        symbols=[config.ticker],
        days=days,
        starting_cash=float(starting_cash),
        rule_config=asdict(config),
        feed=dataset["feed"],
        quiet_read=True,
    )
    result = SimulationEngine(market, sim).run()
    return {"overrides": overrides, **score(result, days)}


def score(result, days: "list[date]") -> dict:
    """A replay's result as the numbers a grid is compared on.

    The account runs across the whole dataset, as in a Simulate run, and a
    day's profit is the change in marked equity from the previous day's last
    step to this day's -- the trader flattens before every close, so each day
    is close to an independent sample.
    """
    last_value: "dict[date, float]" = {}
    for point in result.equity:
        stamp = datetime.fromisoformat(str(point["ts"]))
        last_value[stamp.astimezone(MARKET_TZ).date()] = float(point["value"])

    daily: "dict[str, float]" = {}
    previous = float(result.starting_cash)
    for day in days:
        value = last_value.get(day, previous)
        daily[day.isoformat()] = round(value - previous, 2)
        previous = value

    buys_by_day: "dict[str, int]" = {}
    fills = [d for d in result.decisions if d.get("status") == "filled"]
    for decision in fills:
        if decision.get("action") != "buy":
            continue
        day = datetime.fromisoformat(str(decision["ts"])).astimezone(MARKET_TZ).date()
        buys_by_day[day.isoformat()] = buys_by_day.get(day.isoformat(), 0) + 1

    no_forecast, sat_out = set(), set()
    for event in result.agent_log:
        outcome = event.get("session_outcome")
        if outcome is None:  # Older archives predate structured planner events.
            text = str(event.get("text", ""))
            if event.get("type") == "analysis" and "sits out" in text:
                outcome = "sat_out"
            elif event.get("type") == "error" and (
                "Apple Trader cannot forecast" in text or
                ("cannot read" in text and "forecasts" in text and "will not trade" in text)
            ):
                outcome = "forecast_failed"
        if outcome in ("forecast_failed", "missing_bars", "sat_out"):
            stamp = event.get("session_date") or datetime.fromisoformat(
                str(event["ts"])).astimezone(MARKET_TZ).date().isoformat()
            (sat_out if outcome == "sat_out" else no_forecast).add(stamp)
    profits = list(daily.values())
    profit = float(result.final_value) - float(result.starting_cash)
    round_trips, wins = _round_trips(fills, float(result.starting_cash))
    return {
        # Each session's share of the counts below, so a session can be taken
        # back out of them (`exclude_days`).
        "day_counts": _day_counts(fills, float(result.starting_cash)),
        "profit": round(profit, 2),
        "return_pct": round(100.0 * profit / result.starting_cash, 4)
        if result.starting_cash else 0.0,
        "trades": sum(buys_by_day.values()),
        "sells": sum(1 for d in fills if d.get("action") == "sell"),
        "days": len(days),
        "days_traded": len(buys_by_day),
        "days_up": sum(1 for p in profits if p > _FLAT_DAY_USD),
        "days_down": sum(1 for p in profits if p < -_FLAT_DAY_USD),
        "round_trips": round_trips,
        "wins": wins,
        "worst_day": min(profits) if profits else 0.0,
        "best_day": max(profits) if profits else 0.0,
        "daily": daily,
        "no_forecast_days": sorted(no_forecast),
        "sat_out_days": sorted(sat_out),
        "error": result.error,
    }


def _round_trips(
    fills: "list[dict]", starting_cash: float
) -> "tuple[int | None, int | None]":
    """(round trips, winning ones) over a replay's fills, in the order made.

    A round trip runs from the buy that opens a flat book to the fill that
    flattens it again, however many rungs were added or partial takes sold in
    between; it won if the cash it ended on beats the cash it started from,
    fees included. A position still open at the end of the replay is not a
    round trip -- the trader flattens before every close, so that is a replay
    cut short rather than a trade. Apple Trader holds one ticker, so the book
    is flat when that ticker's position is. (None, None) when a fill does not
    say what it left behind.
    """
    closes = _round_trip_closes(fills, starting_cash)
    if closes is None:
        return None, None
    return len(closes), sum(1 for _, won in closes if won)


def _fill_day(fill: dict) -> "str | None":
    """The ET session date a fill was made on, or None for one with no stamp."""
    if not fill.get("ts"):
        return None
    return datetime.fromisoformat(str(fill["ts"])).astimezone(MARKET_TZ).date().isoformat()


def _round_trip_closes(
    fills: "list[dict]", starting_cash: float
) -> "list[tuple[str | None, bool]] | None":
    """(the day of the fill that closed it, whether it won) for every round trip
    `_round_trips` counts, in order; None when it counts none."""
    if any("cash_after" not in f or "position_after" not in f for f in fills):
        return None
    closes = []
    cash = starting_cash
    opened_with = None
    for fill in fills:
        if opened_with is None and fill.get("action") == "buy":
            opened_with = cash
        cash = float(fill["cash_after"])
        if opened_with is not None and float(fill.get("position_after") or 0.0) <= 0.0:
            closes.append((_fill_day(fill), cash - opened_with > _FLAT_DAY_USD))
            opened_with = None
    return closes


def _day_counts(fills: "list[dict]", starting_cash: float) -> "dict[str, dict]":
    """{day: {buys, sells, round_trips, wins}} for every session with a fill,
    a round trip counted on the day of the fill that closed it -- the trader
    flattens before every close, so that is the day it opened too. Round trips
    are None where `_round_trips` counts none."""
    counts: "dict[str, dict]" = {}

    def on(day: "str | None") -> dict:
        return counts.setdefault(day, {"buys": 0, "sells": 0, "round_trips": 0, "wins": 0})

    for fill in fills:
        if fill.get("action") in ("buy", "sell"):
            on(_fill_day(fill))[f"{fill['action']}s"] += 1
    closes = _round_trip_closes(fills, starting_cash)
    for day, won in closes or ():
        on(day)["round_trips"] += 1
        on(day)["wins"] += int(won)
    if closes is None:
        for found in counts.values():
            found["round_trips"] = found["wins"] = None
    counts.pop(None, None)
    return counts


def win_rate(cell: "dict | None") -> "float | None":
    """Winning round trips as a percentage, or None with none to count.

    None too for a cell scored before round trips were counted: its replay
    kept no fills, so there is nothing to count them from.
    """
    if not cell or not cell.get("round_trips"):
        return None
    return round(100.0 * cell["wins"] / cell["round_trips"], 1)


def is_scored(cell: "dict | None") -> bool:
    return bool(cell) and "invalid" not in cell and not cell.get("error")


# --- cells a stored run already answers -------------------------------------
#
# A tuning cell and a Simulate run are the same thing: `evaluate` builds the
# identical `SimulationConfig` the Simulate tab does and hands it to the same
# engine. So a cell whose configuration, sessions, tape and starting cash match
# a run already in the store has an answer on disk, and replaying it would
# produce that answer again -- the replay is deterministic, which is what
# `test_a_cell_is_exactly_a_simulate_run` pins.
#
# Two uses follow from that. The Tuning form draws the grid a job *would*
# sweep filled in wherever the store already covers it, before anything is
# queued; and the job itself is seeded with those cells and only replays the
# holes.
#
# What has to match is every field of the decoded configuration -- not the
# signature, which deliberately leaves out `flatten_before_close_min` and
# writes a switched-off exit as nothing, so two runs that share one are not
# necessarily the same replay. Records are decoded through `make_config`
# first, so a run stored before a field existed matches the cell that means
# what it meant then rather than falling out for lack of a key.


def overrides_key(overrides: "dict | None") -> str:
    """One cell's overrides as a dict key, independent of the order they were
    written in."""
    return json.dumps(overrides or {}, sort_keys=True)


def _days_key(days) -> "tuple[str, ...]":
    """A dataset's sessions as an order-independent key -- the tape a replay
    reads, not the order a form listed it in."""
    return tuple(sorted(str(d)[:10] for d in days or ()))


def _config_key(config: AppleTraderConfig) -> str:
    return json.dumps(asdict(config), sort_keys=True, default=str)


def _replay_key(config: AppleTraderConfig, days, feed, starting_cash) -> tuple:
    """Everything that decides what a replay of `config` produces.

    The cash is in it because every metric a grid is read on is a dollar
    amount, and the tape is because fills differ between feeds -- the same
    reason the Tuning form warns when the two datasets disagree about it.
    """
    return (
        _config_key(config), str(feed or ""), _days_key(days),
        round(float(starting_cash or 0.0), 2),
    )


def _last_changed(paths: "list[Path]") -> "datetime | None":
    """When any of these files was last written, or None if none exists."""
    newest = None
    for path in paths:
        try:
            stamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        except OSError:
            continue
        if newest is None or stamp > newest:
            newest = stamp
    return newest


def run_is_stale(record: dict) -> bool:
    """Unversioned runs remain readable but cannot prove replay equivalence."""
    try:
        saved = datetime.fromisoformat(str(record.get("created_at")))
        config = make_config((record.get("config_summary") or {}).get("rule_config") or {}, {})
    except (TypeError, ValueError):
        return True
    if saved.tzinfo is None:
        return True
    summary = record.get("config_summary") or {}
    days, feed = summary.get("days"), summary.get("feed")
    if not summary.get("replay_version") or summary["replay_version"] != replay_version(config, days, feed):
        return True
    changed = _last_changed(_replay_inputs(config, days, feed))
    return changed is not None and changed > saved


def run_replay_key(record: dict) -> "tuple | None":
    """Which replay a stored simulation run *is*, or None if it is not one.

    None covers every run that cannot stand in for a cell: an LLM run, a
    different rule agent, a run that errored or was interrupted before the end,
    a rule set this build can no longer decode or would refuse to run (a record
    naming a removed model -- see `rule_agents._APPLE_LEGACY`), a run whose
    fills paid other fees than a replay now would (`fees`; every run stored
    before 2026-12-01 paid a flat $1.15 a fill), and a run whose inputs have
    moved on under it (`run_is_stale`).

    A run whose day-range model could not forecast some sessions is *not*
    excluded: those days are an ordinary part of a replay and `score` reports
    them (`no_forecast_days`) exactly as it would for a freshly swept cell.
    """
    config = record.get("config_summary") or {}
    if config.get("personality") != APPLE_TRADER_KEY or not config.get("rule_based"):
        return None
    if record.get("error") or record.get("interrupted") or not (record.get("cycles_run") or 0):
        return None
    if config.get("fees") != trading_costs.fee_model_name():
        return None
    try:
        decoded = make_config(config.get("rule_config") or {}, {})
    except (TypeError, ValueError):
        return None
    if model_ticker_error(decoded) is not None:
        return None
    if run_is_stale(record):
        return None
    return _replay_key(
        decoded, config.get("days"), config.get("feed"), config.get("starting_cash")
    )


def score_run(record: dict, days: "list[date]") -> dict:
    """A stored run scored as a grid cell.

    A saved record carries the engine's own result at its top level
    (`results.save_run` spreads `asdict(result)` into it), so this is the same
    `score` call `evaluate` makes on a fresh replay, over the same fields.
    """
    return score(SimpleNamespace(**record), days)


def runs_for_pair(runs: "list[dict]", ticker: str, model_key: str) -> "list[dict]":
    """Stored Apple Trader runs for one instrument and one saved model.

    The pair a tuning grid is about: the model decides which rules exist and
    the symbol is part of the model's identity, so no run outside the pair can
    ever answer one of its cells. Used for the Tuning form's count of what the
    store holds -- how much of it lands on *this* grid is `prior_cells`.
    """
    wanted = str(ticker or "").strip().upper()
    found = []
    for record in runs:
        config = record.get("config_summary") or {}
        if config.get("personality") != APPLE_TRADER_KEY or not config.get("rule_based"):
            continue
        rule_config = config.get("rule_config") or {}
        if str(rule_config.get("ticker") or "").strip().upper() != wanted:
            continue
        if str(rule_config.get("model_key") or "") == str(model_key or ""):
            found.append(record)
    return found


def index_runs(runs: "list[dict]") -> "dict[tuple, dict]":
    """Stored runs keyed by the replay each one is, newest first wins.

    Newest rather than best, deliberately: two runs with the same key are the
    same replay of the same configuration over the same tape, so they agree,
    and where a code change has made them disagree the later one is the one
    this build would produce.
    """
    index: "dict[tuple, dict]" = {}
    for record in runs:
        key = run_replay_key(record)
        if key is not None:
            index.setdefault(key, record)
    return index


def prior_cell(
    index: "dict[tuple, dict]", spec: dict, dataset: dict, overrides: dict
) -> "dict | None":
    """One grid cell answered out of the run index, or None if nothing matches.

    An invalid combination is never looked up: it is a hole in the grid, and
    the caller marks it as one.
    """
    try:
        config = make_config(spec["base"], overrides)
    except (TypeError, ValueError):
        return None
    record = index.get(
        _replay_key(config, dataset.get("days"), dataset.get("feed"), spec["starting_cash"])
    )
    if record is None:
        return None
    days = [date.fromisoformat(str(d)[:10]) for d in dataset["days"]]
    return {
        "overrides": dict(overrides),
        "run_id": record.get("run_id") or "",
        "run_dataset": record.get("dataset") or "",
        **score_run(record, days),
    }


def prior_cells(
    spec: dict, runs: "list[dict] | None" = None, datasets: "list[dict] | None" = None,
    asked: "list[dict] | None" = None,
) -> "dict[str, dict[str, dict]]":
    """Every cell of this job's grid the run store already answers.

    Returns `{dataset name: {overrides_key: cell}}` for `datasets` (default:
    every dataset of the job), with the baseline under `overrides_key({})` --
    or for the combinations `asked` only, without it.

    Nothing here runs a replay, so this is cheap enough for the form to call on
    every rerun -- it parses the store (cached upstream) and scores the records
    that land on the grid.
    """
    datasets = (spec.get("datasets") or []) if datasets is None else datasets
    found: "dict[str, dict[str, dict]]" = {d["name"]: {} for d in datasets}
    if not spec.get("reuse_runs", True) or not datasets:
        return found
    if runs is None:
        from simlab.results import list_runs

        runs = list_runs()
    index = index_runs(runs)
    if not index:
        return found
    cells = [*combos(spec), {}] if asked is None else asked
    for dataset in datasets:
        for overrides in cells:
            cell = prior_cell(index, spec, dataset, overrides)
            if cell is not None:
                found[dataset["name"]][overrides_key(overrides)] = cell
    return found


def reused_count(record: dict) -> int:
    """How many of a job's replays came out of the run store rather than a
    fresh sweep -- countable against `progress["total"]`."""
    cells = [
        cell
        for name in dataset_names(record["spec"])
        for cell in [*(record["cells"].get(name) or ()), record["baseline"].get(name)]
    ]
    return sum(1 for c in cells if c and c.get("run_id"))


# --- grids the run store already holds --------------------------------------
#
# A tuning job is a grid of replays over one dataset. Nothing says that grid
# has to have been *asked for*: a Simulate sweep of the two levels, or a
# handful of setups queued one afternoon to compare a stop, leaves the same
# thing behind -- several runs of one configuration with one or two fields
# moved. Those are a tuning job that was run without ever being submitted, and
# they are worth reading as one rather than as rows in Results.
#
# So the Tuning tab also offers *derived* jobs: job records assembled out of
# the run store, with the cells the runs answer filled and the rest of the
# lattice left as holes. They are incomplete by construction -- nobody chose a
# base configuration, a second dataset or a pick rule, and the grid is only as
# dense as the runs happen to be -- and the tab offers to finish one, which
# submits a real job that reuses every filled cell and replays only the holes.


#: A job nobody submitted: assembled from stored runs rather than swept.
DERIVED = "from stored runs"

#: The fewest filled cells a derived grid is worth offering. Two runs that
#: happen to differ in one field are a pair, not a surface.
MIN_DERIVED_CELLS = 3

#: How many derived grids the tab offers, densest first. A store of a few
#: hundred runs holds a long tail of small ones and the picker has to stay
#: readable.
MAX_DERIVED = 20


def _axis_candidates() -> "list[tuple[str, ...]]":
    """Every set of one or two tunables a derived grid could be over.

    In `TUNABLES` order, so a two-axis grid's rows and columns come out in the
    same reading order the form lists them in.
    """
    names = list(TUNABLES)
    return [(n,) for n in names] + [tuple(pair) for pair in combinations(names, 2)]


def _axis_lattice(name: str, values: "list") -> "list":
    """The axis a set of swept values implies, holes included.

    Observed values alone can never leave a hole on a one-axis grid -- every
    value on the axis is there because some run had it -- so a sweep that is
    missing a step would read as complete. Where the values sit on a regular
    step, that step is the axis and the gaps in it are holes.

    Only where that is unambiguous, because guessing a finer axis than anyone
    swept would invent holes rather than find them. Every gap has to be a whole
    number of the smallest one, that step has to be a multiple of the field's
    own granularity, and the filled axis may not come out more than twice as
    long as what was actually run: 0.40, 0.45 and 0.75 are three settings
    somebody tried, not a 0.05 sweep with five holes in it.

    Values a run actually used are carried through as they were stored, not as
    the arithmetic reproduces them -- a cell is looked up by its overrides, and
    0.7 + 0.1 is not 0.8.
    """
    tunable = TUNABLES[name]
    if len(values) < 3:
        return list(values)
    gaps = [later - earlier for earlier, later in zip(values, values[1:])]
    step = min(gaps)
    if step <= 0:
        return list(values)
    def off_grid(value: float, unit: float) -> bool:
        return abs(value / unit - round(value / unit)) > 1e-6
    if any(off_grid(gap, step) for gap in gaps) or off_grid(step, tunable.step):
        return list(values)
    count = int(round((values[-1] - values[0]) / step)) + 1
    if count > 2 * len(values) or count > MAX_CELLS:
        return list(values)
    lattice = []
    for index in range(count):
        value = round(values[0] + index * step, 6)
        if tunable.integer:
            value = int(round(value))
        stored = next((v for v in values if abs(v - value) <= 1e-6), None)
        lattice.append(value if stored is None else stored)
    return lattice


def _derived_id(names: "tuple[str, ...]", bucket: tuple) -> str:
    """A stable id for one derived grid, so a selection survives a rerun.

    Hashed from what defines the grid -- the axes and the configuration,
    dataset and cash every cell shares -- and not from the runs in it, so a
    grid keeps its id when a new run fills one of its holes.
    """
    blob = json.dumps([list(names), list(bucket)], sort_keys=True, default=str)
    return "runs-" + hashlib.sha1(blob.encode()).hexdigest()[:10]


def _derived_job(names: "tuple[str, ...]", bucket: tuple, found: dict) -> dict:
    """One derived grid as a job record the Tuning tab can render unchanged.

    `found` maps a cell's `overrides_key` to the (record, config, overrides) of
    the newest run answering it, newest cell first.

    The base configuration is the newest of those runs. A derived grid has no
    untuned base to compare against -- nobody nominated one -- and the most
    recent run is the honest stand-in: it is a configuration that was actually
    chosen, its cell is on the grid by construction, and the heatmap's outline
    then marks where the last thing anyone ran sits on the surface.
    """
    _, feed, days, cash = bucket
    newest, base_config, _ = next(iter(found.values()))
    # A dataset's name is what a job keys its cells by, so it cannot be empty
    # even for a run that was stored without one.
    name = newest.get("dataset") or f"{days[0]} → {days[-1]}"
    axes = [
        {
            "name": name,
            "values": _axis_lattice(
                name, sorted({o[name] for _, _, o in found.values()})
            ),
        }
        for name in names
    ]
    spec = {
        "base": asdict(base_config),
        "axes": axes,
        "datasets": [{
            "name": name,
            "days": list(days),
            "feed": feed,
            # What the replay needs, rather than whatever basket the runs were
            # handed: a rule agent trades one symbol and `validate` only asks
            # that the dataset carries it.
            "symbols": [base_config.ticker],
        }],
        "starting_cash": cash,
        # Nobody chose these. The least-assuming pair -- the highest cell, no
        # minimum share of days traded -- so the marker says "the best anyone
        # has run" and nothing more; the form is where a real pick is set up.
        "rule": PICK_MAX,
        "min_traded_share": 0.0,
        "reuse_runs": True,
        "workers": 1,
    }
    sessions = [date.fromisoformat(day) for day in days]
    cells = [
        {
            "overrides": dict(overrides),
            "run_id": record.get("run_id") or "",
            "run_dataset": record.get("dataset") or "",
            **score_run(record, sessions),
        }
        for record, _, overrides in found.values()
    ]
    order = [overrides_key(o) for o in grid(axes)]
    cells.sort(key=lambda cell: order.index(overrides_key(cell["overrides"])))
    baseline = next(
        (
            {**cell, "overrides": {}}
            for cell in cells
            if cell["run_id"] == (newest.get("run_id") or "")
        ),
        None,
    )
    record = {
        "job_id": _derived_id(names, bucket),
        "created_at": newest.get("created_at") or "",
        "finished_at": newest.get("created_at") or "",
        "status": DERIVED,
        "pid": None,
        "error": None,
        "spec": spec,
        # Against what a submitted job would have replayed, so "6 of 30" reads
        # as how much of the grid the store actually covers.
        "progress": {
            "done": len(cells) + 1, "total": len(order) + 1, "reused": len(cells) + 1,
        },
        "cells": {name: cells},
        "baseline": {name: baseline},
        "best": None,
    }
    return refresh_pick(record)


def derived_jobs(runs: "list[dict] | None" = None) -> "list[dict]":
    """Every tuning grid the run store already holds, densest first.

    A grid is a set of stored runs that agree on everything except one or two
    tunable fields, and on the sessions, the tape and the starting cash -- the
    same match `prior_cells` makes, read the other way round: instead of asking
    which runs answer a grid somebody described, this asks which grids the runs
    describe by themselves. Only runs that could stand in for a cell at all are
    considered (`run_replay_key`), so a stale or unfinished run never invents a
    grid.

    Every axis must take at least two values, or it is not an axis; a grid of
    fewer than `MIN_DERIVED_CELLS` runs is a coincidence rather than a sweep.
    One run belongs to as many grids as it fits, but a grid whose runs are all
    inside a denser one is dropped -- a two-axis sweep would otherwise also be
    offered as each of its rows and each of its columns.
    """
    if runs is None:
        from simlab.results import list_runs

        runs = list_runs()
    usable = []
    for record in runs:  # newest first, and every dict below keeps that order
        key = run_replay_key(record)
        if key is None:
            continue
        config = make_config(record["config_summary"]["rule_config"], {})
        usable.append((record, config, asdict(config), key))
    if not usable:
        return []

    candidates = []
    for names in _axis_candidates():
        buckets: "dict[tuple, dict]" = {}
        for record, config, fields, (_, feed, days, cash) in usable:
            shared = json.dumps(
                {k: v for k, v in fields.items() if k not in names},
                sort_keys=True, default=str,
            )
            overrides = {name: fields[name] for name in names}
            buckets.setdefault((shared, feed, days, cash), {}).setdefault(
                overrides_key(overrides), (record, config, overrides)
            )
        for bucket, found in buckets.items():
            if len(found) < MIN_DERIVED_CELLS:
                continue
            if any(
                len({o[name] for _, _, o in found.values()}) < 2 for name in names
            ):
                continue  # a field that never moved is not an axis
            candidates.append((names, bucket, found))

    jobs, covered = [], []
    for names, bucket, found in sorted(candidates, key=lambda c: -len(c[2])):
        ids = {record.get("run_id") for record, _, _ in found.values()}
        if any(ids <= seen for seen in covered):
            continue
        covered.append(ids)
        jobs.append(_derived_job(names, bucket, found))
        if len(jobs) >= MAX_DERIVED:
            break
    return jobs


def is_derived(job: dict) -> bool:
    return job.get("status") == DERIVED


# --- picking ----------------------------------------------------------------


def _position(cell: dict, axes: "list[dict]") -> "tuple[int, ...]":
    return tuple(axis["values"].index(cell["overrides"][axis["name"]]) for axis in axes)


def pick_best(
    cells: "list[dict]",
    axes: "list[dict]",
    metric: str = "profit",
    rule: str = PICK_MAX,
    min_traded_share: float = 0.0,
) -> "dict | None":
    """The best of `cells`, with the `pick_score` it won on.

    A job hands it the grid summed over all of its datasets (`summed_cells`).

    `PICK_MAX` takes the highest metric. `PICK_PLATEAU` takes the cell whose
    neighbourhood -- itself and every adjacent cell on the grid, diagonals
    included, along every axis (up to 27 cells on a three-axis grid, 81 on a
    four-axis one, 243 on a five-axis one) --
    scores best on average, which is how `sweep_levels.py` chose
    the shipped defaults: the middle of a profitable region rather than its
    sharpest point, which on a few sessions is usually a fluke.
    `PICK_SHARPE` takes the highest annualized Sharpe ratio (`sharpe`) over
    every session, whatever `metric` says; a cell with none -- fewer than two
    sessions kept, or one that never moved -- has nothing to rank it by and is
    not eligible. `PICK_WIN_RATE` takes the highest `win_rate`, a cell with no
    round trips counted not eligible; a rate of a few round trips ties often
    (every 2 of 2 is 100%), so its ties go to the higher `metric`.

    A cell is eligible only if it traded on at least `min_traded_share` of the
    days, so a deep entry that filled once cannot win on that one fill.
    Invalid cells and cells whose replay errored are never picked and never
    count as a neighbour. Ties go to the earlier cell in grid order.
    """
    scored = [c for c in cells if is_scored(c)]
    if not scored:
        return None
    by_position = {_position(c, axes): c for c in scored}

    # Within each rule of a choice axis, never smeared across them (`_steps`).
    offsets = _steps(axes)

    def plateau(cell: dict) -> float:
        here = _position(cell, axes)
        values = [
            float(other[metric])
            for offset in offsets
            if (other := by_position.get(tuple(p + o for p, o in zip(here, offset))))
        ]
        return sum(values) / len(values)

    eligible = [
        c for c in scored if c["days_traded"] >= min_traded_share * max(c["days"], 1)
    ]
    rank = (
        plateau if rule == PICK_PLATEAU
        else sharpe if rule == PICK_SHARPE
        else win_rate if rule == PICK_WIN_RATE
        else (lambda c: float(c[metric]))
    )
    # Each cell ranked once: a Sharpe ratio is the dear part of naming a job.
    ranked = [(score, c) for c in eligible if (score := rank(c)) is not None]
    if not ranked:
        return None
    tie = (lambda c: float(c[metric])) if rule == PICK_WIN_RATE else (lambda c: 0.0)
    score, best = max(ranked, key=lambda r: (r[0], tie(r[1])))  # the first of equal keys
    return {**best, "pick_score": round(score, 4)}


# What the heatmaps outline the best combination by, beside the pick, and the
# rule each is ranked under (`bests`).
BESTS = {"profit": PICK_MAX, "sharpe": PICK_SHARPE, "win_rate": PICK_WIN_RATE}


def bests(record: dict) -> "dict[str, dict | None]":
    """The combination of the summed grid with the best total profit, the best
    Sharpe ratio and the best win rate (`BESTS`), whatever rule the job picks
    by -- each under its minimum share of days traded, as the pick is, so the
    first two are what the pick would be under `PICK_MAX` and `PICK_SHARPE`.
    None for one with no eligible combination yet."""
    return kept_memo(
        record, "bests", lambda: _bests(record["spec"], summed_cells(record), BESTS)
    )


def _bests(spec: dict, summed: "list[dict]", names) -> "dict[str, dict | None]":
    share = float(spec.get("min_traded_share") or 0.0)
    return {
        name: pick_best(summed, spec["axes"], PICK_METRIC, BESTS[name], share)
        for name in names
    }


def headline(record: dict, days=(), bps: float = 0.0) -> dict:
    """What a job's name says of it: the combinations with the best total
    profit (`profit`) and the best Sharpe ratio (`sharpe`), as `bests` finds
    them, read over every dataset of the job with `days` sat out
    (`without_days`) and `bps` basis points a side of spread and slippage
    taken out (`with_trading_cost`) -- so a name says what the results under it
    open on -- and how many of the grid's `combos` every dataset has answered (`swept`).
    While a dataset is being swept those are the only ones with a sum, so the
    bests are the best of them.

    Worked out again whenever the job's file does: every finished or added
    dataset moves it. Only the two cells are kept beside the record, not the
    view they are read off: names are drawn for every job at once, which would
    push every view in use out of the few that are kept (`_KEPT_VIEWS`).
    """
    days = frozenset(days)

    cash = float(record["spec"].get("starting_cash") or 0.0)
    charge = cell_cost(record["spec"], bps)

    def work() -> dict:
        # What the two views would sum to, without a copy of the job for each.
        summed = summed_cells(record) if not days and bps <= 0 else _summed_cells(
            record, lambda cell: exclude_days(charge(cell), days, cash)
        )
        return {
            **_bests(record["spec"], summed, ("profit", "sharpe")),
            "swept": len(summed), "combos": len(combos(record["spec"])),
        }

    # One kept for each setting tried, so going back to one is not worked out again.
    return kept_memo(record, ("headline", max(float(bps), 0.0)), work, depends=days)


def overlapping_days(first: "list[str]", second: "list[str]") -> "list[str]":
    """Sessions two datasets share -- summed, those sessions count twice."""
    return sorted(set(first) & set(second))


# --- a third, a fourth and a fifth axis -------------------------------------
#
# A heatmap shows two parameters. A job may sweep up to three more, and
# every view of it is still a heatmap over two of them -- the first two, or
# any two put first (`heatmap_axes`): each further axis held at one of its
# values, or collapsed square by square -- to its best value there, or to the
# average over all of its values.

#: Each square at whichever value of the parameter has the best Sharpe ratio,
#: the best profit or the best win rate there (2026-12-12, the user's; one
#: "best of all" before, which was the best profit and did not say so).
SLICE_SHARPE = "best_sharpe"
SLICE_PROFIT = "best_profit"
SLICE_WIN_RATE = "best_win_rate"
SLICE_BESTS = (SLICE_SHARPE, SLICE_PROFIT, SLICE_WIN_RATE)
#: Each square averaged over every value of the parameter.
SLICE_MEAN = "mean"


def slice_views(view, axes: "list[dict]") -> list:
    """`view` as one entry per axis past the second.

    A three-axis grid may take its one view as it is; any other grid takes a
    list of them.
    """
    views = list(view) if isinstance(view, (list, tuple)) else [view]
    if len(views) != max(len(axes) - 2, 0):
        raise ValueError(f"{len(views)} views for {len(axes)} axes")
    return views


def heatmap_axes(axes: "list[dict]", pair=None) -> "list[dict]":
    """`axes` with the two a heatmap is drawn over first -- `pair`, the
    (rows, columns) names -- and the rest after them in the job's order.

    Every view works on this order: `slice_cells` and the view switches read
    "the first two" as the heatmap's and everything past them as the axes
    held or collapsed, and since cells are matched by their overrides, which
    carry names, any two axes can be the heatmap's (2026-12-04, the user's).
    A pair that is not two different axes of the grid -- none chosen yet, or
    chosen on a grid whose axes have since changed -- leaves the job's order.
    """
    names = [axis["name"] for axis in axes]
    if (
        not pair or len(pair) != 2 or pair[0] == pair[1]
        or any(name not in names for name in pair)
    ):
        return list(axes)
    by_name = {axis["name"]: axis for axis in axes}
    return [by_name[pair[0]], by_name[pair[1]], *(a for a in axes if a["name"] not in pair)]


def _unscored(parts: "list[dict]") -> dict:
    """What a square with nothing scored among `parts` is: refused if every
    part is, else errored."""
    errored = next((p for p in parts if "invalid" not in p), None)
    if errored is None:
        return {"invalid": parts[0]["invalid"]}
    return {"error": errored.get("error") or "no score"}


def _averaged(parts: "list[dict]", names: "list[str]", metric: str) -> dict:
    """`parts` averaged over what the configuration accepts (`slice_cells`)."""
    scored = [p for p in parts if is_scored(p)]
    if not scored:
        return _unscored(parts)
    mean = lambda field: sum(float(p.get(field) or 0) for p in scored) / len(scored)  # noqa: E731
    found = [float(p[metric]) for p in scored]
    stds = [p.get("session_std") for p in scored]
    counted = all(p.get("round_trips") is not None for p in scored)
    return {
        "return_pct": round(mean("return_pct"), 4),
        "profit": round(mean("profit"), 2),
        metric: round(mean(metric), 2),
        "days": scored[0].get("days") or 0,
        "days_traded": round(mean("days_traded"), 1),
        # Cells drawn by `with_session_stats`: the average of their spreads.
        **({"session_std": round(statistics.fmean(stds), 2)}
           if all(s is not None for s in stds) else {}),
        # Their ratio is the win rate of every part's round trips together,
        # what a best win rate among averages is chosen by.
        "round_trips": mean("round_trips") if counted else None,
        "wins": mean("wins") if counted else None,
        "error": None,
        "mean_of": {
            "names": list(names), "count": len(scored), "of": len(parts),
            "low": min(found), "high": max(found),
        },
    }


def _slice_rank(cell: dict, view: str, metric: str) -> "tuple[bool, float, float]":
    """What a scored cell is ranked by under one of `SLICE_BESTS`, as
    `pick_best` ranks the same three: a tie on the win rate goes to the higher
    `metric`. The first entry is False for a cell with no Sharpe ratio or win
    rate, which ranks below every cell with one, by its `metric`."""
    value = float(cell[metric])
    if view == SLICE_PROFIT:
        return True, value, 0.0
    score = sharpe(cell) if view == SLICE_SHARPE else win_rate(cell)
    if score is None:
        return False, value, 0.0
    return True, score, value if view == SLICE_WIN_RATE else 0.0


def _best_group(
    groups: "list[tuple[dict, dict]]", best: "list[tuple[str, str]]", metric: str
) -> "tuple[dict, dict, dict]":
    """The winner among `groups`, (values of the best axes, scored cell) in
    grid order, with what each axis was won on: (values, cell, {axis: view}).

    `best` is the best axes as (name, view). The last is settled first: at
    each value of the axes before it, its own best by its own view; the one
    before it then has its best among those. Axes on the same view come out at
    the best of all their combinations either way. An axis whose every
    candidate has no Sharpe ratio or win rate is settled by `metric`, and says
    so by coming back as `SLICE_PROFIT`.
    """
    if not best:
        [(chosen, cell)] = groups
        return chosen, cell, {}
    (name, view), *rest = best
    by_value: dict = {}
    for chosen, cell in groups:
        by_value.setdefault(chosen[name], []).append((chosen, cell))
    chosen, cell, by = max(
        (_best_group(found, rest, metric) for found in by_value.values()),
        key=lambda won: _slice_rank(won[1], view, metric),  # the first of equal keys
    )
    ranked = _slice_rank(cell, view, metric)[0]
    return chosen, cell, {name: view if ranked else SLICE_PROFIT, **by}


def slice_cells(
    cells: "list[dict]", axes: "list[dict]", view, metric: str = PICK_METRIC,
    members: "set[str] | None" = None,
) -> "list[dict]":
    """A grid of three to five axes as a grid over its first two.

    `view` says what to show of each axis past the second (`slice_views`):
    an index into the axis's values holds it at that value, and
    `SLICE_BESTS` / `SLICE_MEAN` collapse it:

    * mean: `metric`, the profit, the return, the days traded and -- when
      every part has one -- the session spread (`session_std`) averaged over
      the combinations of the averaged axes the configuration accepts, with
      `mean_of` naming those axes and saying how many combinations that was
      out of how many, and the lowest and highest `metric` among them.
    * best: each square's cell with the highest Sharpe ratio, `metric` or win
      rate over the combinations of the best axes, as it is, with `best_of`
      naming the values it won at and what each was won on. Ties go to the
      earlier combination in grid order. Axes on different bests are settled
      from the last to the first (`_best_group`). No minimum share of days
      traded applies: this is a picture of the surface, not the pick.

    With axes on both, the average comes first and the best is chosen
    among the averages: a square is at the values of the best axes whose
    average over the averaged ones is highest -- one setting that holds up
    whatever the others are, and so one that can be named, which an average
    of each value's own best could not. An average's Sharpe ratio is its
    profit over its spread, and its win rate that of all its round trips.

    A square collapses only once every combination it needs has an answer,
    for the reason `combine` waits for every dataset: the best or the average
    of three values out of five would read as a finished square. A square
    whose every combination is refused is refused; one with nothing scored and
    a replay that errored is errored.

    `members` is a merged job's combinations (`grid_members`): a square then
    collapses over the combinations of its own that are on the job, and one
    with none is not drawn. A best value with none of its averaged
    combinations there is not a candidate.

    The cells come back with only the first two axes in their overrides, so
    they draw as any two-axis grid. A grid of fewer than three axes is
    returned as it is.
    """
    if len(axes) < 3:
        return list(cells)
    further = list(zip(axes[2:], slice_views(view, axes)))
    held = {
        axis["name"]: axis["values"][int(v)]
        for axis, v in further if v not in (*SLICE_BESTS, SLICE_MEAN)
    }
    averaged = [axis for axis, v in further if v == SLICE_MEAN]
    best = [axis for axis, v in further if v in SLICE_BESTS]
    best_views = [(axis["name"], v) for axis, v in further if v in SLICE_BESTS]
    by_key = {overrides_key(c["overrides"]): c for c in cells}
    out: "list[dict]" = []
    for overrides in grid(axes[:2]):
        # One (values of the best axes, cell) per combination of the best
        # axes, each averaged over the averaged ones; None once one is missing.
        groups: "list[tuple[dict, dict]] | None" = []
        for chosen in grid(best):
            keys = [
                overrides_key({**overrides, **held, **chosen, **over}) for over in grid(averaged)
            ]
            if members is not None:
                keys = [key for key in keys if key in members]
                if not keys:
                    continue
            parts = [by_key.get(key) for key in keys]
            if any(p is None for p in parts):
                groups = None
                break
            groups.append((chosen, _averaged(parts, [a["name"] for a in averaged], metric)
                           if averaged else parts[0]))
        if not groups:
            continue
        if not best:
            [(_, cell)] = groups
            out.append({**cell, "overrides": dict(overrides)})
            continue
        scored = [(chosen, cell) for chosen, cell in groups if is_scored(cell)]
        if not scored:
            out.append({"overrides": dict(overrides), **_unscored([c for _, c in groups])})
            continue
        chosen, winner, by = _best_group(scored, best_views, metric)
        out.append({
            **winner, "overrides": dict(overrides),
            "best_of": {"values": dict(chosen), "by": by, "count": len(scored)},
        })
    return out


# --- the sum over datasets --------------------------------------------------


def chronological(datasets) -> "list[dict]":
    """Datasets oldest first: by first session, then last session, then name.

    The order everything is *shown* in. The record keeps the order they were
    added in, which is the order they are replayed and summed in -- left alone
    so a re-read sum or pick cannot move by a float's last bit.
    """
    def period(d: dict) -> tuple:
        days = sorted(d.get("days") or ())
        return (days[0], days[-1]) if days else ("", "")

    return sorted(datasets or (), key=lambda d: (*period(d), d["name"]))


def dataset_names(spec: dict, by_date: bool = False) -> "list[str]":
    """A job's datasets by name, in the order they were added -- or, with
    `by_date`, oldest first (`chronological`), the order they are shown in."""
    datasets = spec.get("datasets") or ()
    return [d["name"] for d in (chronological(datasets) if by_date else datasets)]


# --- datasets swept only around the current configuration --------------------
#
# A job's whole grid on a new week is hours of replays; the squares next to the
# current configuration are minutes, and say whether it still sits well. A
# dataset swept that way cannot be one of the job's: a combination is summed
# once every dataset has replayed it (`combine`), so the rest of the heatmap
# would go blank. It is kept beside them instead, in `spec["partial"]` -- the
# dataset with the `combos` asked for on it -- its cells with the others'. The
# job reads as it did until `with_partial` counts it, and sweeping the whole
# grid on it later (`add_datasets`) replays only what is left.


def partial_datasets(spec: dict) -> "list[dict]":
    """The datasets a job has swept for some of its combinations only, each
    with those `combos`, in the order they were added."""
    return list(spec.get("partial") or ())


def _asked(spec: dict) -> "list[tuple[dict, list[dict], bool]]":
    """What a job replays, dataset by dataset: (dataset, combinations, whether
    its base configuration too) -- the whole grid and the base on each of its
    datasets, only the combinations asked for on a partial one."""
    cells = combos(spec)
    return [
        *((d, cells, True) for d in spec.get("datasets") or ()),
        *((d, d["combos"], False) for d in partial_datasets(spec)),
    ]


def with_partial(record: dict, names) -> dict:
    """The job read over its partial datasets `names` too, on the combinations
    swept on all of them: its grid cut down to those, so every square of it has
    a sum. The stored record is not touched, and it comes back as it is with
    no such dataset, or none of whose combinations were swept on them all."""
    spec = record["spec"]
    counted = [d for d in partial_datasets(spec) if d["name"] in set(names)]
    if not counted:
        return record
    shared = set.intersection(*({overrides_key(o) for o in d["combos"]} for d in counted))
    if not shared:
        return record
    key = ("with_partial", tuple(d["name"] for d in counted))
    return _kept_view(record, key, lambda: _with_partial(record, counted, shared))


def _with_partial(record: dict, counted: "list[dict]", shared: "set[str]") -> dict:
    """`with_partial` worked out afresh, with its summed grid as `_summed`."""
    spec = record["spec"]
    kept = [o for o in combos(spec) if overrides_key(o) in shared]
    axes = [
        {**axis, "values": [v for v in axis["values"] if any(o[axis["name"]] == v for o in kept)]}
        for axis in spec["axes"]
    ]
    view = {k: v for k, v in spec.items() if k not in ("partial", "grids")}
    view["axes"] = axes
    if len(kept) < cell_count(axes):
        # Not every combination of those values: each kept one a grid of its own.
        view["grids"] = [
            [{"name": a["name"], "values": [o[a["name"]]]} for a in axes] for o in kept
        ]
    view["datasets"] = [
        *spec["datasets"], *({k: v for k, v in d.items() if k != "combos"} for d in counted)
    ]
    names = dataset_names(view)
    out = {
        **record,
        "spec": view,
        "cells": {
            name: [c for c in record["cells"].get(name) or ()
                   if overrides_key(c["overrides"]) in shared]
            for name in names
        },
        "baseline": {name: (record.get("baseline") or {}).get(name) for name in names},
    }
    summed = _summed_cells(out)
    _pick_into(out, summed)
    out["_summed"] = summed
    return out


def _cells_by_key(record: dict, name: str) -> "dict[str, dict]":
    return kept_memo(record, ("cells_by_key", name), lambda: {
        overrides_key(c["overrides"]): c for c in record["cells"].get(name) or ()
    })


def combine(overrides: dict, parts: "list[dict | None]") -> "dict | None":
    """One grid cell summed over datasets, or None while a dataset has no answer.

    Each dataset is its own replay starting from the same cash, so profits add,
    and so do returns: the summed return is the total profit as a share of the
    starting cash. Counts add too; the worst and best day are the extremes over
    every session.

    A cell the configuration refuses is refused on every dataset, so one
    `invalid` part makes the sum invalid. A replay that errored makes the sum
    unscored rather than a number missing one dataset's share. A dataset that
    has not been swept yet leaves the sum a hole -- a partial total would read
    as a bad cell rather than an unfinished one.
    """
    if not parts:
        return None
    refused = next((p for p in parts if p and "invalid" in p), None)
    if refused is not None:
        return {"overrides": dict(overrides), "invalid": refused["invalid"]}
    if any(p is None for p in parts):
        return None
    errored = next((p for p in parts if p.get("error")), None)
    if errored is not None:
        return {"overrides": dict(overrides), "error": errored["error"]}
    total = lambda field: sum(p.get(field) or 0 for p in parts)  # noqa: E731
    # A dataset scored before round trips were counted leaves the sum without
    # them, rather than a rate over the other datasets' trades only. Likewise
    # a dataset whose trades on a day taken out are not known (`exclude_days`).
    counted = all(p.get("round_trips") is not None for p in parts)
    known = lambda field: total(field) if all(p.get(field) is not None for p in parts) else None  # noqa: E731
    sessions = [session_profits(p) for p in parts]
    return {
        "overrides": dict(overrides),
        "profit": round(total("profit"), 2),
        "return_pct": round(total("return_pct"), 4),
        "trades": known("trades"),
        "sells": known("sells"),
        "days": total("days"),
        "days_traded": total("days_traded"),
        "days_up": total("days_up"),
        "days_down": total("days_down"),
        "round_trips": total("round_trips") if counted else None,
        "wins": total("wins") if counted else None,
        "worst_day": min(p["worst_day"] for p in parts),
        "best_day": max(p["best_day"] for p in parts),
        "session_profits": (
            None if any(s is None for s in sessions) else [x for s in sessions for x in s]
        ),
        "datasets": len(parts),
        "datasets_up": sum(1 for p in parts if p["profit"] > _FLAT_DAY_USD),
        "reused": sum(1 for p in parts if p.get("run_id")),
        "error": None,
    }


# --- spread and slippage, after the fact --------------------------------------
#
# A replay fills at a bar's close and pays Alpaca's pass-through fees
# (`trading_costs`, about 0.1 bp of what is traded). It pays nothing for the
# spread it would cross or for the price moving under the order, so every
# stored profit is before them. The Tuning tab's "Spread and slippage" setting
# takes them out of the stored cells as they are read: an estimate off each
# session's fills, with no replay.

# Basis points of a fill's value, on the buy and on the sell, that the tab
# starts at. An assumption, not a spread measured on these tickers.
COST_BPS = 1.0


@functools.lru_cache(maxsize=4096)
def _bought_share(buys: float, round_trips: "float | None", position: float) -> float:
    """What `buys` over `round_trips` spent, in accounts: each buy takes
    `position` (a fraction) of the cash that is left, so a second one inside a
    round trip adds only its share of the rest, and the cash is whole again
    once the trip is closed. A trip's buys are taken as the average one's."""
    if buys <= 0:
        return 0.0
    trips = min(max(round_trips or 1, 1), buys) if buys >= 1 else buys
    return trips * (1.0 - (1.0 - position) ** (buys / trips))


def with_cost(
    cell: "dict | None", position_pct: float, starting_cash: float, bps: float,
) -> "dict | None":
    """`cell` with `bps` basis points of every buy and every sell taken out of
    its profits: each session's, and all that is read off them.

    What a session traded is not kept, so it is worked out: its buys and round
    trips (`day_counts`) at `position_pct` of the account as it stood that
    morning, sold again for about what they cost. A cell scored before those
    were kept has its buys and round trips shared out over the sessions it
    traded.

    The fills are the replay's: which trades are made, their sizes and the
    round trips won stay as they were, since what one round trip made is not
    kept either. A cell with nothing to charge, a refused or an errored one is
    returned as it is.
    """
    if not is_scored(cell) or bps <= 0:
        return cell
    daily = cell.get("daily") or {}
    counts = cell.get("day_counts")
    if counts is not None:
        fills = {day: (c["buys"], c["round_trips"]) for day, c in counts.items()}
    else:
        traded = sorted(traded_sessions(cell))
        fills = {
            day: ((cell.get("trades") or 0) / len(traded),
                  (cell.get("round_trips") or 0) / len(traded))
            for day in traded
        }
    if not fills:
        return cell
    position = min(max(float(position_pct) / 100.0, 0.0), 1.0)
    account, charged, left = float(starting_cash), 0.0, {}
    for day in sorted(daily):
        profit = left[day] = float(daily[day])
        if day in fills and account > 0:
            # Bought, and sold again for about as much: both sides pay.
            cost = round(2.0 * _bought_share(*fills[day], position) * account * bps / 10_000.0, 2)
            charged += cost
            left[day] = round(profit - cost, 2)
        account += profit
    if not charged:
        return cell
    profits = list(left.values())
    return {
        **cell,
        "profit": round(float(cell["profit"]) - charged, 2),
        "return_pct": round(
            float(cell["return_pct"]) - (100.0 * charged / starting_cash if starting_cash else 0.0), 4
        ),
        "daily": left,
        "days_up": sum(1 for p in profits if p > _FLAT_DAY_USD),
        "days_down": sum(1 for p in profits if p < -_FLAT_DAY_USD),
        "worst_day": min(profits),
        "best_day": max(profits),
    }


def cell_cost(spec: dict, bps: float) -> "Callable[[dict | None], dict | None]":
    """`with_cost` for the cells of a job or a grid with this `spec`: each at
    its own position size where that is swept, else the base's."""
    cash = float(spec.get("starting_cash") or 0.0)
    pct = spec["base"].get("position_pct", AppleTraderConfig.position_pct)
    return lambda cell: with_cost(
        cell, ((cell or {}).get("overrides") or {}).get("position_pct", pct), cash, bps
    )


def with_trading_cost(record: dict, bps: float) -> dict:
    """The job with `bps` basis points a side of spread and slippage taken out
    of every cell and baseline (`with_cost`), and the pick re-read off the new
    sum. The stored record is not touched; at 0 it comes back as it is."""
    if bps <= 0:
        return record
    return _kept_view(
        record, ("with_trading_cost", float(bps)), lambda: _with_trading_cost(record, bps)
    )


def _with_trading_cost(record: dict, bps: float) -> dict:
    """`with_trading_cost` worked out afresh, with its summed grid as `_summed`."""
    charge = cell_cost(record["spec"], bps)
    out = {
        **record,
        "cells": {name: [charge(c) for c in found] for name, found in record["cells"].items()},
        "baseline": {
            name: charge(cell) for name, cell in (record.get("baseline") or {}).items()
        },
    }
    summed = _summed_cells(out)
    _pick_into(out, summed)
    out["_summed"] = summed
    return out


# --- sessions sat out after the fact -----------------------------------------
#
# A job replayed with every special session traded (an empty days-off rule)
# can be read as if its configurations had sat some of those sessions out: the
# Tuning tab's special-days switches. Sitting a session out makes nothing that
# day, so the question needs no replay.


def exclude_days(
    cell: "dict | None", days, starting_cash: float, drop: bool = False,
) -> "dict | None":
    """`cell` as if its configuration had sat `days` out: each one's profit
    taken back out, and the session kept as one that did not trade -- what the
    days-off rule does, so a profit a session still counts it.

    With `drop` the sessions leave the count as well: not sat out but not
    looked at -- the breach-day switches (2026-12-03), which read a job over
    the sessions the tape did (or did not) trade outside the forecast. No
    configuration can sit out a day it learns the kind of only at 10:15, so a
    profit a session, a Sharpe ratio and the worst day are then the kept
    sessions' alone (`dropped_days` lists the rest).

    Exact for the day itself. The days after it are kept as replayed, though
    sitting one out would have left them a different cash to size from; the
    trader flattens before every close, so that is the size of what is left,
    not its direction.

    The counts come off each day's fills (`day_counts`). A cell scored before
    those were kept has its days traded read off its daily profits instead,
    and its trades and round trips left unknown (None) once a day it traded is
    taken out. A refused or errored cell is returned as it is.
    """
    if not is_scored(cell):
        return cell
    days = set(days)
    daily = dict(cell.get("daily") or {})
    counts = cell.get("day_counts")
    present = sorted(days & set(daily))
    gone = [
        day for day in present
        if float(daily[day]) != 0.0 or day in (counts or {})
    ]
    if not gone and not (drop and present):
        return cell
    out = {**cell}
    removed = sum(float(daily[day]) for day in gone)
    for day in gone:
        daily[day] = 0.0
    if drop:
        for day in present:
            del daily[day]
        out.update(days=int(cell["days"]) - len(present), dropped_days=present)
    profits = list(daily.values())
    out.update(
        profit=round(float(cell["profit"]) - removed, 2),
        return_pct=round(
            float(cell["return_pct"]) - (100.0 * removed / starting_cash if starting_cash else 0.0), 4
        ),
        daily=daily,
        days_up=sum(1 for p in profits if p > _FLAT_DAY_USD),
        days_down=sum(1 for p in profits if p < -_FLAT_DAY_USD),
        worst_day=min(profits) if profits else 0.0,
        best_day=max(profits) if profits else 0.0,
    )
    if not drop:
        out["excluded_days"] = sorted(days & set(daily))
    if counts is not None:
        lost = [counts[day] for day in gone if day in counts]
        minus = lambda field, key: (  # noqa: E731
            None if cell.get(field) is None or any(c[key] is None for c in lost)
            else cell[field] - sum(c[key] for c in lost)
        )
        out.update(
            days_traded=cell["days_traded"] - sum(1 for c in lost if c["buys"]),
            trades=minus("trades", "buys"), sells=minus("sells", "sells"),
            round_trips=minus("round_trips", "round_trips"), wins=minus("wins", "wins"),
            day_counts={day: c for day, c in counts.items() if day not in days},
        )
    else:
        traded = [day for day in gone if abs(float(cell["daily"][day])) > _FLAT_DAY_USD]
        out.update(days_traded=max(int(cell["days_traded"]) - len(traded), 0))
        if traded:
            out.update(trades=None, sells=None, round_trips=None, wins=None)
    return out


def without_days(record: dict, days, skip_events=(), drop: bool = False) -> dict:
    """The job as if its base had also sat out the `skip_events` categories,
    which take `days` out of every replay (`exclude_days`): every dataset's
    cells and baseline, the base configuration's days-off rule, and the pick
    re-read off the new sum. The stored record is not touched; with no days
    and no categories it comes back as it is.

    With `drop` the days leave every replay's session count too
    (`exclude_days`) and the base is left as it is: the job read over the other
    sessions only, which no days-off rule could trade (`dropped_days`).
    """
    days = set(days)
    if not days and not skip_events:
        return record
    key = ("without_days", frozenset(days), tuple(sorted(set(skip_events))), drop)
    return _kept_view(record, key, lambda: _without_days(record, days, skip_events, drop))


def _without_days(record: dict, days, skip_events=(), drop: bool = False) -> dict:
    """`without_days` worked out afresh, with its summed grid as `_summed`."""
    cash = float(record["spec"].get("starting_cash") or 0.0)
    base = dict(record["spec"]["base"])
    if not drop:
        base["skip_events"] = list(
            event_days.normalise([*(base.get("skip_events") or ()), *skip_events])
        )
    out = {
        **record,
        "spec": {**record["spec"], "base": base},
        "cells": {
            name: [exclude_days(c, days, cash, drop=drop) for c in found]
            for name, found in record["cells"].items()
        },
        "baseline": {
            name: exclude_days(cell, days, cash, drop=drop)
            for name, cell in record["baseline"].items()
        },
    }
    if drop:
        out["dropped_days"] = sorted({*(record.get("dropped_days") or ()), *days})
    else:
        out["excluded_days"] = sorted(days)
    # The pick is re-read off the new sum, which `_kept_view` keeps.
    summed = _summed_cells(out)
    _pick_into(out, summed)
    out["_summed"] = summed
    return out


def summed_cells(record: dict) -> "list[dict]":
    """The grid summed over every dataset of the job, in grid order.

    Only cells every dataset has answered are summed (plus refused ones), so
    while a job runs the sum fills in as each combination completes everywhere.
    Kept beside a kept record (`kept_memo`): read it, never change it.
    """
    return kept_memo(record, "summed_cells", lambda: _summed_cells(record))


def _summed_cells(
    record: dict, read: "Callable[[dict | None], dict | None] | None" = None,
) -> "list[dict]":
    """`summed_cells` worked out afresh, over each cell as `read` gives it."""
    names = dataset_names(record["spec"])
    by_name = [_cells_by_key(record, name) for name in names]
    out = []
    for overrides in combos(record["spec"]):
        key = overrides_key(overrides)
        parts = [cells.get(key) for cells in by_name]
        cell = combine(overrides, parts if read is None else [read(p) for p in parts])
        if cell is not None:
            out.append(cell)
    return out


def daily_profit(cell: "dict | None") -> "float | None":
    """A summed cell's total profit over its sessions -- every session, traded
    or not -- or None for a hole, a refusal or an error."""
    if not cell or "profit" not in cell or cell.get("error") or not cell.get("days"):
        return None
    return cell["profit"] / cell["days"]


def session_profits(cell: "dict | None") -> "list[float] | None":
    """Every session's profit of a scored cell -- its own `daily`, or a sum's
    over every dataset (`combine`) -- or None for a cell that did not keep
    them. A session two summed datasets share is in it twice, as it is in the
    sum's profit."""
    if not is_scored(cell):
        return None
    if "session_profits" in cell:
        return cell["session_profits"]
    daily = cell.get("daily")
    if not daily or len(daily) != cell.get("days"):
        return None
    return [float(daily[day]) for day in sorted(daily)]


def traded_sessions(cell: "dict | None") -> "set[str]":
    """The sessions a scored cell bought on: off its fills (`day_counts`), or,
    for a cell scored before those were kept, the ones whose profit was not
    flat. A session sat out (`exclude_days`) is in neither."""
    if not is_scored(cell):
        return set()
    counts = cell.get("day_counts")
    if counts is not None:
        return {day for day, found in counts.items() if found.get("buys")}
    return {
        day for day, profit in (cell.get("daily") or {}).items()
        if abs(float(profit)) > _FLAT_DAY_USD
    }


def session_std(cell: "dict | None") -> "float | None":
    """How much a scored cell's profit moved from session to session: the
    sample standard deviation over every session, traded or not, as
    `daily_profit` counts them. None with fewer than two sessions or a cell
    that did not keep them. A collapsed square (`slice_cells`) carries its
    own: the average of its values'."""
    if not is_scored(cell):
        return None
    if "session_std" in cell:
        return cell["session_std"]
    profits = session_profits(cell)
    return statistics.stdev(profits) if profits and len(profits) > 1 else None


# Sessions in a trading year, what a session's Sharpe ratio is scaled up by.
TRADING_DAYS = 252


def sharpe_ratio(per_session: "float | None", std: "float | None") -> "float | None":
    """The annualized Sharpe ratio of a profit a session and its standard
    deviation: their ratio × √`TRADING_DAYS`, the risk-free rate taken as zero
    -- every configuration ends the day flat in cash. Dollars rather than
    returns: an account starts each dataset on the same cash and moves little
    against it within one, so the two read alike. None without a spread to
    divide by."""
    if per_session is None or not std:
        return None
    return per_session / std * math.sqrt(TRADING_DAYS)


def sharpe(cell: "dict | None") -> "float | None":
    """A scored cell's annualized Sharpe ratio (`sharpe_ratio`) over its
    sessions, every one counted, traded or not."""
    return sharpe_ratio(daily_profit(cell), session_std(cell))


def with_session_stats(cells: "list[dict]") -> "list[dict]":
    """`cells` with each scored one's profit a session (`per_session`,
    `daily_profit`) and its spread (`session_std`) set: what the heatmaps are
    drawn by."""
    return [
        {**c, "per_session": daily_profit(c), "session_std": session_std(c)}
        if is_scored(c) else c
        for c in cells
    ]


def summed_baseline(record: dict) -> "dict | None":
    """The base configuration summed over every dataset of the job."""
    names = dataset_names(record["spec"])
    return combine({}, [(record.get("baseline") or {}).get(name) for name in names])


def summed_cell(record: dict, overrides: dict) -> "dict | None":
    """One combination summed over every dataset of the job (`combine`)."""
    return combine(
        overrides, [cell_at(record, name, overrides) for name in dataset_names(record["spec"])]
    )


def cell_at(record: dict, name: str, overrides: dict) -> "dict | None":
    """One combination's own cell on one dataset, or None if it has none yet."""
    return _cells_by_key(record, name).get(overrides_key(overrides))


def pick_cell(record: dict, name: str) -> "dict | None":
    """The pick's own cell on one dataset: its share of the summed total."""
    best = record.get("best")
    if not best:
        return None
    return cell_at(record, name, best["overrides"])


def refresh_pick(record: dict) -> dict:
    """Re-read the pick off the summed grid; returns the record.

    The best total profit -- or Sharpe ratio, under `PICK_SHARPE` -- under the
    job's pick rule and minimum share of days traded, counted over every
    session of every dataset.
    """
    return _pick_into(record, summed_cells(record))


def _pick_into(record: dict, summed: "list[dict]") -> dict:
    spec = record["spec"]
    record["best"] = pick_best(
        summed, spec["axes"], PICK_METRIC,
        spec.get("rule", PICK_MAX), float(spec.get("min_traded_share") or 0.0),
    )
    return record


def missing_replays(record: dict) -> int:
    """How many replays the record still has no answer for, over all datasets."""
    return sum(len(keys) for _, keys in _holes(record))


def _holes(record: dict) -> "list[tuple[dict, set[str]]]":
    """(dataset, the `overrides_key`s it has no answer for) for each dataset the
    record asks any of (`_asked`), the baseline under `overrides_key({})`."""
    out = []
    for dataset, cells, with_base in _asked(record["spec"]):
        have = _cells_by_key(record, dataset["name"])
        keys = {key for c in cells if (key := overrides_key(c)) not in have}
        if with_base and (record.get("baseline") or {}).get(dataset["name"]) is None:
            keys.add(overrides_key({}))
        out.append((dataset, keys))
    return out


# --- the job store ----------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path(job_id: str) -> Path:
    return TUNING_DIR / f"{job_id}.json"


def log_path(job_id: str) -> Path:
    return TUNING_DIR / f"{job_id}.log"


def description_path(job_id: str) -> Path:
    """What sets the job apart from its pair's first one (`job_descriptions`).
    A folder of its own: `list_jobs` reads every .json beside the records."""
    return TUNING_DIR / "descriptions" / f"{job_id}.json"


def _replace(path: Path, record: dict) -> None:
    """Temp file + rename, so a reader never sees a half-written record.

    The temp name is the writer's own: the app and a worker (or the sweep) may
    write one record at once -- a Stop, a reaped worker -- and with a shared
    name the first rename takes the other writer's file away from under it.
    """
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(record, indent=2, default=str))
    tmp.replace(path)


# The worker is the only journal writer. A checkpoint is published before
# truncation, so an interrupted compaction can leave a duplicate prefix.
CHECKPOINT_CELLS = 512


def _journal(path: Path) -> Path:
    return path.with_suffix(".jsonl")


def _checkpoint(path: Path, record: dict) -> None:
    _replace(path, record)
    _journal(path).unlink(missing_ok=True)


def _write(record: dict) -> None:
    path = _path(record["job_id"])
    with cache_files.locked(path):
        _checkpoint(path, record)


def _append_result(record: dict, name: str, kind: str, result: dict) -> None:
    path = _path(record["job_id"])
    row = json.dumps([name, kind, result], separators=(",", ":"), default=str)
    with cache_files.locked(path):
        with _journal(path).open("a", encoding="utf-8") as out:
            out.write(row + "\n")
        if record["progress"]["done"] % CHECKPOINT_CELLS == 0:
            _checkpoint(path, record)


def _read_record(path: Path) -> dict:
    with cache_files.locked(path):
        record = _upgrade(json.loads(path.read_text()))
        tail = _journal(path)
        if not tail.exists():
            return record
        seen = {}
        with tail.open("rb") as rows:
            for line in rows:
                if not line.endswith(b"\n"):
                    break  # Only the last append can be torn.
                name, kind, result = json.loads(line)
                if kind == BASELINE:
                    if record["baseline"].get(name) is None:
                        record["baseline"][name] = result
                    continue
                if name not in seen:
                    seen[name] = set(_cells_by_key(record, name))
                key = overrides_key(result["overrides"])
                if key not in seen[name]:
                    record["cells"][name].append(result)
                    seen[name].add(key)
        record["progress"]["done"] = _answered(record)
        return record


def get_job(job_id: str) -> "dict | None":
    """One job record, parsed afresh: what the write paths change and write
    back, so never the shared copy `list_jobs` may keep."""
    try:
        return _read_record(_path(job_id))
    except (OSError, json.JSONDecodeError):
        return None


# --- parsed records kept between listings ----------------------------------
# ML Lab lists the store on every rerun -- several times on the Tuning tab,
# again on Insights -- and parsing it (~300 MB of JSON, 2026-12) costs over a
# second a time. With `keep_parsed_records()`, which only the app calls, each
# record is parsed once per version of its file. A write is temp file +
# rename (`_replace`), so a new (inode, mtime, size) is a new version. Workers
# and the sweep do not keep them: a sweep lives for hours and would hold the
# whole parsed store (~650 MB) all that time.
#
# What is worked out of a kept record is kept beside it (`kept_memo`): its
# summed grid, its bests, its cells by combination, Insights' matches of
# each stored base, and its views after spread and slippage
# (`with_trading_cost`) and without some days (`without_days`, the Tuning
# tab's special- and breach-day switches), which get the same treatment. A memo holds (depends, value); a view is held under its own key. All of it goes when the file changes; views
# beyond the last `_KEPT_VIEWS` go too, each a copy of its job's cells.
#
# A kept record, and everything kept beside it, is shared by every reader until
# its file changes: never change one in place -- build a new dict, as
# `without_days` does -- and write through `get_job`, which parses afresh.

_keep_parsed = False
_parsed: "dict[Path, tuple[tuple, dict]]" = {}  # path -> (file version, record)
# id -> (record or view, {what was worked out of it}, its file, id of the
# kept object it is a view of or None, its key in that one's memo)
_kept: "dict[int, tuple[dict, dict, Path, int | None, object]]" = {}
_views: "list[int]" = []  # kept views, least recently read first
_KEPT_VIEWS = 8  # two jobs' worth: a job is read through up to four
_parsed_lock = threading.RLock()
_MISSING = object()


def keep_parsed_records(keep: bool = True) -> None:
    """Keep listed records between `list_jobs` calls (`keep=False` drops them)."""
    global _keep_parsed
    with _parsed_lock:
        _keep_parsed = keep
        if not keep:
            _parsed.clear()
            _kept.clear()
            _views.clear()


def _file_version(path: Path) -> tuple:
    stat = path.stat()
    return (stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size,
            cache_files.version(_journal(path)))


def store_version() -> tuple:
    """Every job file's name and version: changes whenever a job does."""
    if not TUNING_DIR.exists():
        return ()
    out = []
    for path in sorted(TUNING_DIR.glob("*.json")):
        try:
            out.append((path.name, *_file_version(path)))
        except OSError:
            continue
    return tuple(out)


def _kept_entry(record: dict) -> "tuple | None":
    entry = _kept.get(id(record))
    return entry if entry is not None and entry[0] is record else None


def _forget(ids) -> None:
    """Forget kept objects and every view read off them (lock held)."""
    stack = list(ids)
    while stack:
        gone = stack.pop()
        entry = _kept.pop(gone, None)
        if entry is None:
            continue
        if gone in _views:
            _views.remove(gone)
        parent = _kept.get(entry[3]) if entry[3] is not None else None
        if parent is not None:
            parent[1].pop(entry[4], None)
        stack += [k for k, e in _kept.items() if e[3] == gone]


def _drop_path(path: Path) -> None:
    """Forget the record kept for `path` and all kept beside it (lock held)."""
    _parsed.pop(path, None)
    _forget([k for k, e in _kept.items() if e[2] == path])


def kept_memo(record: dict, name, compute: "Callable[[], object]", depends=None):
    """`compute()`, worked out once per version of a kept record's file (or
    once per kept view) and kept beside it; done afresh for any other record,
    a derived job say. `depends` is whatever else the value is worked out of
    (a version of another file): a new one works it out again, in its place.
    The value is shared: read it, never change it."""
    with _parsed_lock:
        entry = _kept_entry(record)
        memo = None if entry is None else entry[1]
        found = None if memo is None else memo.get(name)
    if found is not None and found[0] == depends:
        return found[1]
    value = compute()
    if memo is not None:
        with _parsed_lock:
            memo[name] = (depends, value)
    return value


def _kept_view(record: dict, key: tuple, build: "Callable[[], dict]") -> dict:
    """A view of `record` (`without_days`), kept beside it when it is kept:
    `build()` makes it, with its summed grid worked out, once."""
    with _parsed_lock:
        parent = _kept_entry(record)
        view = None if parent is None else parent[1].get(key)
        if view is not None:
            _views.remove(id(view))
            _views.append(id(view))
            return view
    view = build()
    if parent is not None:
        with _parsed_lock:
            if _kept_entry(record) is parent:  # its file did not change meanwhile
                _kept[id(view)] = (view, {"summed_cells": (None, view.pop("_summed"))},
                                   parent[2], id(record), key)
                parent[1][key] = view
                _views.append(id(view))
                while len(_views) > _KEPT_VIEWS:
                    _forget([_views[0]])
                return view
    view.pop("_summed", None)
    return view


def _listed(path: Path) -> dict:
    """The record at `path` as `list_jobs` gives it: upgraded, a dead worker's
    job marked failed -- from the kept parse while its file is unchanged."""
    if not _keep_parsed:
        return _reap(_read_record(path))
    version = _file_version(path)  # before reading: a newer file reads again
    with _parsed_lock:
        hit = _parsed.get(path)
    if hit is not None and hit[0] == version:
        return _reap(hit[1])  # a worker can die without writing a word
    record = _reap(_read_record(path))
    with _parsed_lock:
        if _keep_parsed:
            _drop_path(path)
            _parsed[path] = (version, record)
            _kept[id(record)] = (record, {}, path, None, None)
    return record


def list_jobs() -> "list[dict]":
    """Every job record, newest first, with dead workers marked failed."""
    if not TUNING_DIR.exists():
        return []
    jobs = []
    paths = sorted(TUNING_DIR.glob("*.json"), reverse=True)
    for path in paths:
        try:
            jobs.append(_listed(path))
        except (OSError, json.JSONDecodeError):
            continue
    if _keep_parsed:
        with _parsed_lock:
            for gone in set(_parsed) - set(paths):
                _drop_path(gone)  # deleted, merged aside, or another store
    return jobs


def _answered(record: dict) -> int:
    """How many replays the record holds an answer for, over all datasets."""
    return sum(
        len(record["cells"].get(name) or ()) + (record["baseline"].get(name) is not None)
        for name in dataset_names(record["spec"])
    ) + sum(
        overrides_key(o) in _cells_by_key(record, d["name"])
        for d in partial_datasets(record["spec"]) for o in d["combos"]
    )


def _upgrade(record: dict) -> dict:
    """A job stored with a tune and a test dataset, read as a job over both.

    Before 2026-09-26 a job had exactly two roles: the grid was swept on the
    *tune* dataset, the pick chosen there, and either the whole grid or only
    the pick (plus the baseline) replayed on the *test* dataset. Both become
    ordinary datasets of the job, in that order. A test dataset whose grid was
    not swept keeps only the replays it had -- the pick and the baseline -- so
    the rest of its grid is holes that resuming the job fills.

    The pick is re-read off the sum, which is what a pick means now, so an old
    job's marker moves from the tuning week's best cell to the best total over
    both weeks. The stored metric goes with it: the sum is ranked on profit.

    In memory only: the file keeps its old shape until something rewrites it
    (adding or removing a dataset, resuming), and a worker still running under
    the old code keeps writing the shape it knows.
    """
    spec = record.get("spec") or {}
    if "datasets" in spec:
        return record
    datasets: "list[dict]" = []
    cells: "dict[str, list[dict]]" = {}
    baseline: "dict[str, dict | None]" = {}
    for role, key in ((TUNE, "tune_dataset"), (TEST, "test_dataset")):
        dataset = spec.get(key)
        if not dataset or dataset["name"] in cells:
            continue
        found = list((record.get("cells") or {}).get(role) or ())
        if role == TEST and not spec.get("sweep_test_grid"):
            found = [c for c in (record.get("best_test"),) if c]
        datasets.append(dataset)
        cells[dataset["name"]] = found
        baseline[dataset["name"]] = (record.get("baseline") or {}).get(role)
    upgraded = {
        k: v for k, v in record.items() if k not in ("best_test",)
    }
    upgraded["spec"] = {
        **{k: v for k, v in spec.items()
           if k not in ("tune_dataset", "test_dataset", "sweep_test_grid", "metric")},
        "datasets": datasets,
    }
    upgraded["cells"] = cells
    upgraded["baseline"] = baseline
    upgraded["progress"] = {
        **(record.get("progress") or {}),
        "done": _answered(upgraded),
        "total": total_replays(upgraded["spec"]),
    }
    upgraded["progress"]["reused"] = reused_count(upgraded)
    if upgraded.get("status") != RUNNING:
        refresh_pick(upgraded)
    return upgraded


def delete_job(job_id: str) -> None:
    for path in (_path(job_id), _journal(_path(job_id)), log_path(job_id), description_path(job_id)):
        if path.exists():
            path.unlink()


def total_replays(spec: dict) -> int:
    """How many replays a job runs: the grid plus the baseline, on every dataset,
    and the combinations asked for on each partial one."""
    return sum(len(cells) + with_base for _, cells, with_base in _asked(spec))


def validate(spec: dict) -> "str | None":
    """Why this job cannot run, or None."""
    axes = spec.get("axes") or []
    if not 1 <= len(axes) <= MAX_AXES:
        return f"Pick one to {MAX_AXES} parameters to tune (got {len(axes)})."
    if len({a["name"] for a in axes}) != len(axes):
        return "The same parameter is tuned twice."
    for axis in axes:
        if axis["name"] not in AXES:
            return f"{axis['name']} is not a tunable parameter."
        if not axis.get("values"):
            return f"{sweep_label(axis['name'])}: no values to try."
        choice = CHOICES.get(axis["name"])
        # A stored job outlives the rules it was written with, and a spec is
        # rewritten by hand often enough while debugging. An option that no
        # longer exists would replay as the config's default and be reported
        # under the name of a rule it never ran.
        if choice is not None:
            unknown = [v for v in axis["values"] if v not in choice.options]
            if unknown:
                return f"{choice.label}: {', '.join(map(str, unknown))} is not an option."
    # A merged job's grids are guarded one by one: each was a job of its own,
    # and together they replay no more than they did apart.
    grids = spec.get("grids") or [axes]
    for part in grids:
        if [a["name"] for a in part] != [a["name"] for a in axes] or any(
            v not in whole["values"] for a, whole in zip(part, axes) for v in a["values"]
        ):
            return "A merged grid does not lie on the job's parameters."
    cells = max(cell_count(part) for part in grids)
    if cells > MAX_CELLS:
        return f"{cells} combinations is more than the {MAX_CELLS} one job may sweep."
    datasets = spec.get("datasets") or []
    if not datasets:
        return "Pick at least one dataset."
    names = [d["name"] for d in datasets]
    # Cells are kept per dataset name, so a name twice would be one set of
    # cells counted twice in the sum.
    if len(set(names)) != len(names):
        return "The same dataset is in the job twice."
    ticker = spec["base"]["ticker"]
    for dataset in datasets:
        if ticker not in (dataset.get("symbols") or []):
            return f"Dataset {dataset['name']} does not carry {ticker}."
    return None


def _seed(
    record: dict, runs: "list[dict] | None", datasets: "list[dict]",
    asked: "list[dict] | None" = None,
) -> int:
    """Fill the record's holes on `datasets` from the run store -- those of the
    combinations `asked`, by default the whole grid's and the baselines; how
    many it filled.

    A cell or baseline the record already holds is never replaced -- it is the
    same replay either way, and the one on the record is the one on screen.
    """
    prior = prior_cells(record["spec"], runs, datasets, asked)
    base_key = overrides_key({})
    filled = 0
    for dataset in datasets:
        name = dataset["name"]
        have = _cells_by_key(record, name)
        cells = record["cells"].setdefault(name, [])
        for key, cell in prior[name].items():
            if key == base_key:
                if record["baseline"].get(name) is None:
                    record["baseline"][name] = cell
                    filled += 1
            elif key not in have:
                cells.append(cell)
                filled += 1
    return filled


def _spawn(record: dict) -> subprocess.Popen:
    """Start the detached worker for this record, write it, and hand back the
    process -- for a caller that waits on it (`run_sweep`)."""
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    path = _path(record["job_id"])
    # A fast child must not append until its PID is part of the checkpoint.
    with cache_files.locked(path), log_path(record["job_id"]).open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "ml_lab.tuning", record["job_id"]],
            cwd=_PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        record["pid"] = proc.pid
        _checkpoint(path, record)
    return proc


def _launch(record: dict) -> dict:
    """Start the detached worker for this record, and write it."""
    _spawn(record)
    return record


def submit(spec: dict, launch: bool = True, runs: "list[dict] | None" = None) -> dict:
    """Store a job and start its worker. Raises ValueError for an invalid spec.

    The record is seeded with every cell the run store already answers
    (`prior_cells`), so the heatmaps are partly drawn the moment the job
    appears and the worker only replays the holes. Those cells count as done
    against the job's full total, which stays what the grid asks for -- a job
    that reused half its grid ran the whole grid, it just did not have to
    replay it.

    `runs` is the already-parsed store when the caller has one (the UI caches
    it); left out, the store is read here.
    """
    problem = validate(spec)
    if problem:
        raise ValueError(problem)
    job_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    names = dataset_names(spec)
    record = {
        "job_id": job_id,
        "created_at": _now_iso(),
        "finished_at": None,
        "status": RUNNING,
        "pid": None,
        "error": None,
        "spec": spec,
        "progress": {"done": 0, "total": total_replays(spec), "reused": 0},
        "cells": {name: [] for name in names},
        "baseline": {name: None for name in names},
        "best": None,
    }
    reused = _seed(record, runs, spec["datasets"])
    record["progress"].update(done=reused, reused=reused)
    _write(record)
    return _launch(record) if launch else record


def _editable(job_id: str) -> dict:
    """A stored job that may be changed now -- not running, not derived."""
    record = get_job(job_id)
    if record is None:
        raise ValueError(f"No tuning job {job_id}.")
    if record.get("status") == RUNNING:
        raise ValueError("The job is still running — wait for it to finish, or stop it.")
    return record


def _restart(record: dict, reused: int, launch: bool) -> dict:
    """Set the record running again over whatever it still lacks."""
    record["progress"] = {
        "done": _answered(record),
        "total": total_replays(record["spec"]),
        "reused": int((record.get("progress") or {}).get("reused") or 0) + reused,
    }
    record.update(status=RUNNING, error=None, finished_at=None, best=None, pid=None)
    _write(record)
    return _launch(record) if launch else record


def add_dataset(
    job_id: str, dataset: dict, runs: "list[dict] | None" = None, launch: bool = True
) -> dict:
    """Sweep the job's grid over one more dataset, then re-read the sum and the pick.

    The base configuration, the axes, the cash and the pick rule are the job's
    own, so the new heatmap is directly comparable with the ones already there.
    Cells the run store answers are filled in first, as at submit.
    """
    return add_datasets(job_id, [dataset], runs, launch)


def add_datasets(
    job_id: str, datasets: "list[dict]", runs: "list[dict] | None" = None,
    launch: bool = True,
) -> dict:
    """`add_dataset` for several datasets at once: one restart sweeps them all.

    One the job had swept in part (`partial_datasets`) keeps those cells: only
    the rest of the grid is replayed."""
    record = _editable(job_id)
    spec = {**record["spec"], "datasets": [*record["spec"]["datasets"], *datasets]}
    names = {d["name"] for d in datasets}
    before = partial_datasets(spec)
    _set_partial(spec, [d for d in before if d["name"] not in names])
    problem = validate(spec)
    if problem:
        raise ValueError(problem)
    record["spec"] = spec
    for dataset in datasets:
        name = dataset["name"]
        swept = any(d["name"] == name for d in before)
        record["cells"][name] = list(record["cells"].get(name) or ()) if swept else []
        record["baseline"][name] = None
    return _restart(record, _seed(record, runs, datasets), launch)


def _set_partial(spec: dict, partial: "list[dict]") -> None:
    """Set `spec`'s partial datasets in place; none leaves no trace of them."""
    if partial:
        spec["partial"] = partial
    else:
        spec.pop("partial", None)


def add_neighborhood(
    job_id: str, datasets: "list[dict]", around: dict,
    runs: "list[dict] | None" = None, launch: bool = True,
) -> dict:
    """Sweep the squares at and next to `around` (`neighborhood`) over datasets
    the job does not have, kept beside its own (`partial_datasets`).

    A dataset swept so before, around another configuration say, keeps what it
    has and gains the combinations it lacks.
    """
    record = _editable(job_id)
    spec = dict(record["spec"])
    asked = neighborhood(spec, around)
    if not asked:
        raise ValueError("the configuration is not on the job's grid")
    problem = validate({**spec, "datasets": [*spec["datasets"], *datasets]})
    if problem:
        raise ValueError(problem)
    order = [overrides_key(o) for o in combos(spec)]
    partial = {d["name"]: d for d in partial_datasets(spec)}
    for dataset in datasets:
        name = dataset["name"]
        found = {
            overrides_key(o): o for o in [*(partial.get(name) or {}).get("combos", ()), *asked]
        }
        partial[name] = {**dataset, "combos": [found[key] for key in order if key in found]}
        record["cells"].setdefault(name, [])
    _set_partial(spec, list(partial.values()))
    record["spec"] = spec
    return _restart(record, _seed(record, runs, datasets, asked), launch)


def resume(job_id: str, runs: "list[dict] | None" = None, launch: bool = True) -> dict:
    """Replay whatever a stopped or failed job, or an upgraded one, still lacks."""
    record = _editable(job_id)
    reused = _seed(record, runs, record["spec"]["datasets"])
    for dataset in partial_datasets(record["spec"]):
        reused += _seed(record, runs, [dataset], dataset["combos"])
    return _restart(record, reused, launch)


def remove_dataset(job_id: str, name: str) -> dict:
    """Drop one dataset and its cells from a job, and re-read the sum and the pick.

    Nothing is replayed. The dropped cells are gone with it -- adding the
    dataset back sweeps it again, except where the run store answers a cell.
    A job keeps at least one dataset; deleting the job is the way to lose that.
    One swept in part only (`partial_datasets`) can always go.
    """
    record = _editable(job_id)
    names = dataset_names(record["spec"])
    partial = partial_datasets(record["spec"])
    swept_in_part = any(d["name"] == name for d in partial)
    if name not in names and not swept_in_part:
        raise ValueError(f"{name} is not a dataset of this job.")
    if len(names) == 1 and not swept_in_part:
        raise ValueError("A job needs at least one dataset — delete the job instead.")
    record["spec"] = {
        **record["spec"],
        "datasets": [d for d in record["spec"]["datasets"] if d["name"] != name],
    }
    _set_partial(record["spec"], [d for d in partial if d["name"] != name])
    record["cells"].pop(name, None)
    record["baseline"].pop(name, None)
    record["progress"] = {
        "done": _answered(record),
        "total": total_replays(record["spec"]),
        "reused": reused_count(record),
    }
    # A job that stopped part-way through the dataset just dropped may have
    # nothing left to replay: it is then as finished as any other.
    if record.get("status") == FAILED and not missing_replays(record):
        record.update(status=FINISHED, error=None, finished_at=_now_iso())
    refresh_pick(record)
    _write(record)
    return record


# --- one grid asked for in several goes -------------------------------------
#
# The same configuration tuned again over other ranges of the same parameters
# -- the buy level up to 0.90 where the first job stopped at 0.85, to see past
# its edge -- is one grid asked for in two goes. Kept apart, neither job's best
# options know of the other's squares. So finished jobs that differ only in
# those ranges are merged (since 2026-11-07, the user's): the oldest keeps its
# id and takes every cell it lacks from the others, each of which is moved, as
# it was, under `merged/`. Where the ranges overlap, the oldest's replays stay.
#
# A worker merges its own job as it finishes (`run_job`); the Tuning tab
# merges what is left -- jobs finished before this existed -- once nothing
# runs.

#: Where a job merged into another is kept, with its log -- a subdirectory,
#: because `list_jobs` reads every `*.json` of the tuning dir as a job.
MERGED_DIR = "merged"


def merge_key(job: dict) -> "str | None":
    """What jobs must share to be merged (`merge_jobs`), or None for one that
    merges with nothing: running, stopped, failed or derived, or with a
    configuration that does not decode.

    Everything a replay reads -- the configuration apart from the swept
    fields, each dataset's sessions and tape, the starting cash -- and the
    names of the swept fields, in any order. The configuration is compared
    decoded, as `prior_cell` compares a stored run, so a job saved before a
    field existed matches one saved with the field at what its absence meant.
    How results are read and run (the minimum share of days traded, workers,
    reuse) is not part of it: the merged job keeps the oldest's.
    """
    if job.get("status") != FINISHED:
        return None
    spec = job["spec"]
    names = sorted(a["name"] for a in spec["axes"])
    try:
        config = asdict(make_config(spec["base"], {}))
    except (KeyError, TypeError, ValueError):
        return None
    settings = {k: v for k, v in config.items() if k not in names}
    datasets = sorted(
        (d["name"], sorted(d.get("days") or ()), d.get("feed")) for d in spec["datasets"]
    )
    return json.dumps(
        [settings, names, float(spec.get("starting_cash") or 0.0), datasets],
        sort_keys=True, default=str,
    )


def _grids(spec: dict, order: "list[str]") -> "list[list[dict]]":
    """A job's grids (`combos`), each axis in `order`."""
    out = []
    for part in spec.get("grids") or [spec["axes"]]:
        by_name = {a["name"]: a for a in part}
        out.append([{"name": n, "values": list(by_name[n]["values"])} for n in order])
    return out


def _union_values(name: str, lists: "list[list]") -> list:
    """One axis's values over several grids: numbers in order, rules in the
    order the form lists them."""
    seen: list = []
    for values in lists:
        seen += [v for v in values if v not in seen]
    choice = CHOICES.get(name)
    if choice is None:
        return sorted(seen)
    return sorted(seen, key=lambda v: (v not in choice.options,
                                       choice.options.index(v) if v in choice.options else 0))


def _same_tape(first: dict, second: dict) -> bool:
    """Whether two datasets are the same sessions of the same tape."""
    return (sorted(first.get("days") or ()), first.get("feed")) == (
        sorted(second.get("days") or ()), second.get("feed")
    )


def _merged_partial(jobs: "list[dict]", order: "list[str]") -> "list[dict]":
    """The jobs' partial datasets together, each asked every combination any of
    them asked of it, with the axes in `order`. One an earlier job has under
    the same name over other sessions or another tape is left out."""
    out: "dict[str, dict]" = {}
    for job in jobs:
        for dataset in partial_datasets(job["spec"]):
            kept = out.setdefault(dataset["name"], {**dataset, "combos": []})
            if not _same_tape(kept, dataset):
                continue
            have = {overrides_key(o) for o in kept["combos"]}
            kept["combos"] += [
                {n: o[n] for n in order} for o in dataset["combos"] if overrides_key(o) not in have
            ]
    return list(out.values())


def _merged(survivor: dict, others: "list[dict]") -> dict:
    """`survivor` over its grids and the others', with every cell it lacks
    taken from them. Its own cells and baselines stay where it has them --
    its baseline is a replay of its own base, which may set a swept field
    otherwise -- except a cell whose replay errored, for one that did not."""
    spec = survivor["spec"]
    order = [a["name"] for a in spec["axes"]]
    grids: "list[list[dict]]" = []
    for job in (survivor, *others):
        grids += [g for g in _grids(job["spec"], order) if g not in grids]
    axes = [
        {**axis, "values": _union_values(axis["name"], [g[i]["values"] for g in grids])}
        for i, axis in enumerate(spec["axes"])
    ]
    merged_spec = {k: v for k, v in spec.items() if k != "grids"}
    merged_spec["axes"] = axes
    if len(grids) > 1:
        merged_spec["grids"] = grids
    partial = _merged_partial((survivor, *others), order)
    _set_partial(merged_spec, partial)
    names = dataset_names(spec)
    cells = {
        name: list(survivor["cells"].get(name) or ())
        for name in [*names, *(d["name"] for d in partial)]
    }
    baseline = dict(survivor.get("baseline") or {})
    for other in others:
        theirs = {d["name"]: d for d in partial_datasets(other["spec"])}
        shared = [d["name"] for d in partial
                  if d["name"] in theirs and _same_tape(d, theirs[d["name"]])]
        for name in [*names, *shared]:
            at = {overrides_key(c["overrides"]): i for i, c in enumerate(cells[name])}
            for cell in other["cells"].get(name) or ():
                # In the survivor's axis order, which the tables list them in.
                cell = {**cell, "overrides": {
                    **{n: cell["overrides"][n] for n in order if n in cell["overrides"]},
                    **cell["overrides"],
                }}
                key = overrides_key(cell["overrides"])
                if key not in at:
                    at[key] = len(cells[name])
                    cells[name].append(cell)
                elif is_scored(cell) and not is_scored(cells[name][at[key]]) \
                        and "invalid" not in cells[name][at[key]]:
                    cells[name][at[key]] = cell
            if name in names and baseline.get(name) is None:
                baseline[name] = (other.get("baseline") or {}).get(name)
    position = {overrides_key(o): i for i, o in enumerate(combos(merged_spec))}
    for name in cells:
        cells[name].sort(key=lambda c: position.get(overrides_key(c["overrides"]), len(position)))
    history: "list[dict]" = []
    for entry in [
        *(survivor.get("merged") or ()),
        *(e for o in others for e in (
            {"job_id": o["job_id"], "created_at": o.get("created_at"),
             "axes": _grids({"axes": o["spec"]["axes"]}, order)[0]},
            *(o.get("merged") or ()),
        )),
    ]:
        if all(entry["job_id"] != e["job_id"] for e in history):
            history.append(entry)
    record = {
        **survivor,
        "spec": merged_spec, "cells": cells, "baseline": baseline, "merged": history,
        "finished_at": max((j.get("finished_at") or "") for j in (survivor, *others)) or None,
    }
    record["progress"] = {
        "done": _answered(record), "total": total_replays(merged_spec),
        "reused": reused_count(record),
    }
    return refresh_pick(record)


def _move_aside(job: dict) -> None:
    """A job merged into another, kept as it was under `MERGED_DIR` with its log."""
    folder = TUNING_DIR / MERGED_DIR
    folder.mkdir(parents=True, exist_ok=True)
    _replace(folder / f"{job['job_id']}.json", job)
    log = log_path(job["job_id"])
    if log.exists():
        log.replace(folder / log.name)
    description_path(job["job_id"]).unlink(missing_ok=True)
    _path(job["job_id"]).unlink(missing_ok=True)


def merge_jobs(jobs: "list[dict] | None" = None, job_id: "str | None" = None) -> "list[dict]":
    """Merge finished jobs that are one grid in several ranges (`merge_key`)
    into the oldest of each such set; `[{"into": its id, "merged": [ids]}]`.

    A job whose every grid the older ones of its set already have -- the
    same ranges run again, after a change to the trader, say -- adds no range
    and is left as it is, a job of its own.

    With `job_id` (a worker, its job just written finished), only that job's
    set, whatever else runs. Without, every set -- but nothing while a job
    runs, whose worker may be merging the same records, or while a sweep is
    active, which adds datasets to jobs between two of them. `jobs` is the
    listed store when the caller has it (`list_jobs`).
    """
    jobs = list_jobs() if jobs is None or job_id is not None else jobs
    if job_id is None and (
        any(j.get("status") == RUNNING for j in jobs) or sweep_active(get_sweep())
    ):
        return []
    sets: "dict[str, list[dict]]" = {}
    for job in jobs:
        key = merge_key(job)
        if key is not None:
            sets.setdefault(key, []).append(job)
    done = []
    for found in sets.values():
        if len(found) < 2 or (job_id is not None and all(j["job_id"] != job_id for j in found)):
            continue
        found.sort(key=lambda j: (j.get("created_at") or "", j["job_id"]))
        survivor = found[0]
        order = [a["name"] for a in survivor["spec"]["axes"]]
        have = _grids(survivor["spec"], order)
        others = []
        for job in found[1:]:
            grids = _grids(job["spec"], order)
            if any(g not in have for g in grids):
                others.append(job)
                have += [g for g in grids if g not in have]
        if not others:
            continue
        record = _merged(survivor, others)
        _write(record)
        for other in others:
            _move_aside(other)
        ids = [o["job_id"] for o in others]
        with open(log_path(record["job_id"]), "a") as log:
            log.write(
                f"Merged {', '.join(ids)} into this job at {_now_iso()}: "
                f"{len(combos(record['spec']))} combinations over "
                f"{len(record['spec'].get('grids') or [None])} grids.\n"
            )
        done.append({"into": record["job_id"], "merged": ids})
    return done


def merged_into(job_id: str, jobs: "list[dict] | None" = None) -> "str | None":
    """The job a merged job's cells went to (`merge_jobs`), or None."""
    for job in list_jobs() if jobs is None else jobs:
        if any(m.get("job_id") == job_id for m in job.get("merged") or ()):
            return job["job_id"]
    return None


def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


def _reap(record: dict) -> dict:
    """A running record whose worker is gone is a failed job, not a stuck one."""
    if record.get("status") == RUNNING and record.get("pid") and not _pid_alive(record["pid"]):
        record.update(status=FAILED, error="worker process died", finished_at=_now_iso())
        _write(record)
    return record


def stop(job_id: str) -> "dict | None":
    """Kill the worker and its pool (one process group) and mark the job failed.

    The cells finished so far stay in the record: unlike an experiment, a
    half-swept grid is still a picture of the half that was swept, and
    `resume` replays only the rest.
    """
    record = get_job(job_id)
    if record is None or record["status"] != RUNNING:
        return record
    if _pid_alive(record.get("pid")):
        try:
            os.killpg(os.getpgid(int(record["pid"])), signal.SIGTERM)
        except (OSError, ValueError):
            pass
    record = get_job(job_id) or record
    if record["status"] == RUNNING:
        record.update(status=FAILED, error=STOPPED_ERROR, finished_at=_now_iso())
        refresh_pick(record)
        _write(record)
    return record


def last_log_line(job_id: str) -> str:
    try:
        lines = log_path(job_id).read_text().strip().splitlines()
        return lines[-1] if lines else ""
    except OSError:
        return ""


# --- sweeping missing datasets over every job -------------------------------
#
# `add_dataset` one job at a time is the weekly chore times the number of jobs.
# A sweep is that chore as one queue: for each job, the datasets it lacks are
# added and the job is run to the end, then the next job. One after another,
# not side by side -- every job already fans out over its own pool, and twenty
# pools at once would be some hundred processes each importing torch.
#
# The queue is one record (`_sweep_path`), run by a detached process
# (`python -m ml_lab.tuning --sweep`) that starts each job's ordinary worker
# and waits for it. Each job keeps its own process group, so stopping a job
# from its card stops that job and the sweep moves on; stopping the sweep stops
# the job it is on and starts no more. A job the sweep never reached is left as
# it was, so its datasets are still missing and the next sweep offers them.
#
# A job's grid need not hold its pair's base configuration: a rule switched on
# in the stored base that no job tunes leaves the job with every dataset and
# Insights, which reads the base's replays only, with nothing on them (AMD's
# HighLow, 2026-12-21). So a sweep also takes the base configurations no job's
# sweep would answer (`base_replays.sweep_plan`): an item with a `base` --
# `{"model_key", "ticker"}` -- and no job, all replayed in one go
# (`base_replays.run`).

#: A sweep item not started yet; one the sweep will not run, and why.
SWEEP_WAITING = "waiting"
SWEEP_SKIPPED = "skipped"

#: How often the sweep looks again while another job is running.
SWEEP_POLL_SECONDS = 15.0


def missing_datasets(job: dict, datasets: "list[dict]") -> "list[dict]":
    """Those of `datasets` this job could take and does not have, oldest first:
    they carry the job's ticker and the job holds no dataset of that name."""
    spec = job["spec"]
    ticker = spec["base"]["ticker"]
    have = set(dataset_names(spec))
    return chronological(
        d for d in datasets if d["name"] not in have and ticker in (d.get("symbols") or [])
    )


def sweep_plan(jobs: "list[dict]", datasets: "list[dict]") -> "list[dict]":
    """`[{"job_id", "datasets"}]`: every stored job that lacks one of `datasets`.

    Derived grids are no stored job -- there is nothing to add a dataset to.
    """
    plan = []
    for job in jobs:
        if is_derived(job):
            continue
        todo = missing_datasets(job, datasets)
        if todo:
            plan.append({"job_id": job["job_id"], "datasets": todo})
    return plan


def missing_around(job: dict, datasets: "list[dict]", around: dict) -> "list[dict]":
    """Those of `datasets` (`missing_datasets`) this job has not swept at and
    next to `around` (`neighborhood`), oldest first; none if it is off its grid."""
    keys = [overrides_key(o) for o in neighborhood(job["spec"], around)]
    return [
        d for d in missing_datasets(job, datasets)
        if any(key not in _cells_by_key(job, d["name"]) for key in keys)
    ]


def sweep_cost(
    job: dict, datasets: "list[dict]", prior: "dict | None" = None,
    around: "dict | None" = None,
) -> dict:
    """What sweeping `datasets` into this job replays: `{"replays", "reused", "seconds"}`
    -- its whole grid, or with `around` only the squares at and next to it.

    `prior` is `prior_cells`' answer for those datasets. What the job swept of
    one in part (`partial_datasets`) is not replayed. A stopped job's own
    holes are replayed by the same restart, so they count too -- but not a
    running job's, which its worker fills before the sweep gets to it.
    """
    spec = job["spec"]
    asked = [*combos(spec), {}] if around is None else neighborhood(spec, around)
    keys = {overrides_key(o) for o in asked}
    replays = reused = sessions = 0
    for dataset in datasets:
        left = keys - set(_cells_by_key(job, dataset["name"]))
        stored = left & set((prior or {}).get(dataset["name"]) or ())
        reused += len(stored)
        replays += len(left - stored)
        sessions += len(left - stored) * len(dataset["days"])
    workers = max(1, int(spec.get("workers") or 1))
    seconds = SECONDS_PER_SESSION * sessions / min(workers, max(replays, 1))
    if job.get("status") != RUNNING:
        swept = {d["name"] for d in datasets}
        for dataset, holes in _holes(job):
            count = len(holes - keys if dataset["name"] in swept else holes)
            replays += count
            seconds += SECONDS_PER_SESSION * count * len(dataset["days"]) / workers
    return {"replays": replays, "reused": reused, "seconds": seconds}


def _sweep_path() -> Path:
    # A subdirectory, so `list_jobs`' glob never reads the queue as a job.
    return TUNING_DIR / "sweep" / "queue.json"


def sweep_log_path() -> Path:
    return TUNING_DIR / "sweep" / "queue.log"


def _write_sweep(queue: dict) -> None:
    _sweep_path().parent.mkdir(parents=True, exist_ok=True)
    _replace(_sweep_path(), queue)


def get_sweep() -> "dict | None":
    """The latest sweep, with a dead sweep process marked failed (as `_reap`)."""
    try:
        queue = json.loads(_sweep_path().read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if queue.get("status") == RUNNING and queue.get("pid") and not _pid_alive(queue["pid"]):
        queue.update(status=FAILED, error="sweep process died", finished_at=_now_iso())
        _write_sweep(queue)
    return queue


def sweep_active(queue: "dict | None") -> bool:
    return bool(queue) and queue.get("status") == RUNNING


def sweep_current(queue: "dict | None") -> "str | None":
    """The job a running sweep is on now, or None (between two, or while it
    replays base configurations)."""
    if not sweep_active(queue):
        return None
    return next((i["job_id"] for i in queue["items"] if i["status"] == RUNNING), None)


def start_sweep(plan: "list[dict]", launch: bool = True) -> dict:
    """Queue `plan` (`sweep_plan`'s shape, `base_replays.sweep_plan`'s items
    among them) and start the sweep process. A job's item with `around` -- a
    combination of its grid -- sweeps the squares at and next to it only
    (`add_neighborhood`), not the whole grid.

    Raises ValueError while another sweep runs -- two would run their jobs side
    by side, which is what a sweep is there to avoid -- or for an empty plan.
    """
    if sweep_active(get_sweep()):
        raise ValueError("A sweep is already running — wait for it, or stop it.")
    if not plan:
        raise ValueError("No job lacks any of these datasets.")
    queue = {
        "created_at": _now_iso(),
        "finished_at": None,
        "status": RUNNING,
        "pid": None,
        "error": None,
        "items": [
            {"job_id": item["job_id"], "datasets": list(item["datasets"]),
             "status": SWEEP_WAITING, "detail": None,
             **{key: dict(item[key]) for key in ("base", "around") if item.get(key)}}
            for item in plan
        ],
    }
    _write_sweep(queue)
    if not launch:
        return queue
    log = open(sweep_log_path(), "ab")
    proc = subprocess.Popen(
        [sys.executable, "-m", "ml_lab.tuning", "--sweep"],
        cwd=_PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    queue["pid"] = proc.pid
    _write_sweep(queue)
    return queue


def stop_sweep() -> "dict | None":
    """Stop the sweep process, then the job it is on (its finished cells kept).

    The sweep goes first, so it cannot start the next job when this one dies.
    Jobs not reached stay as they were.
    """
    queue = get_sweep()
    if not sweep_active(queue):
        return queue
    if _pid_alive(queue.get("pid")):
        try:
            os.killpg(os.getpgid(int(queue["pid"])), signal.SIGTERM)
        except (OSError, ValueError):
            pass
    for item in queue["items"]:
        if item["status"] == RUNNING:
            if item.get("base"):
                # Replayed by the sweep process itself, which is gone.
                from . import base_replays

                base_replays.mark_stopped(queue.get("pid"))
            else:
                stop(item["job_id"])
            item.update(status=FAILED, detail=STOPPED_ERROR)
    queue.update(status=FAILED, error=STOPPED_ERROR, finished_at=_now_iso())
    _write_sweep(queue)
    return queue


def _run_spawned(record: dict) -> None:
    """Run one job in its own worker and wait for it."""
    _spawn(record).wait()


def _sweep_bases(queue: dict, progress: "Callable[[str], None]") -> None:
    """Replay every base configuration `queue` still waits on, in one run.

    As for a job, what each lacks is read again now: one replayed meanwhile
    (Insights' button), or whose base was changed or cleared, is not replayed
    for nothing."""
    from . import base_replays

    items = [i for i in queue["items"] if i.get("base") and i["status"] == SWEEP_WAITING]
    plan = []
    for item, found in zip(items, base_replays.still_pending(items)):
        if found is None:
            item.update(status=SWEEP_SKIPPED, detail="it is replayed on these datasets already")
            continue
        item.update(status=RUNNING, datasets=found["datasets"], started_at=_now_iso())
        plan.append((item, found))
    _write_sweep(queue)
    if not plan:
        return
    progress(f"Replaying {len(plan)} current configuration{'s' if len(plan) != 1 else ''}")
    failed = base_replays.run([found for _, found in plan], progress=progress)
    if not sweep_active(get_sweep()):
        return  # stopped meanwhile, and marked so by the stop
    for item, found in plan:
        config = found["config"]
        kept = {d["name"] for d in base_replays.datasets(config)}
        if all(d["name"] in kept for d in found["datasets"]):
            item.update(status=FINISHED, detail=None)
        else:
            start = f"{config.ticker} {config.model_key} "
            why = [line[len(start):] for line in failed if line.startswith(start)]
            item.update(status=FAILED, detail="; ".join(why) or "not replayed")
        item["finished_at"] = _now_iso()
    _write_sweep(queue)


def run_sweep(
    progress: "Callable[[str], None]" = print,
    run: "Callable[[dict], None] | None" = None,
    sleep: "Callable[[float], None]" = time.sleep,
) -> dict:
    """Work through the stored sweep, one job at a time, writing it as it goes.

    Before each job it waits while any tuning job runs -- one started by hand
    keeps its pool, and the sweep adds none beside it. What a job still lacks is read
    again at its turn: a dataset added by hand meanwhile is not added twice,
    and a job that has them all, or was deleted, is skipped with the reason.

    The queue is read again before every step, and a sweep stopped meanwhile
    (`stop_sweep`) starts nothing more -- the stop kills this process, and this
    is what holds if the kill missed. `run` (default `_run_spawned`) and
    `sleep` are the tests' way in.
    """
    run = run or _run_spawned
    if get_sweep() is None:
        raise RuntimeError("no sweep queued")
    while True:
        queue = get_sweep()
        if not sweep_active(queue):
            return queue
        index = next(
            (n for n, i in enumerate(queue["items"]) if i["status"] == SWEEP_WAITING), None
        )
        if index is None:
            break
        if any(j.get("status") == RUNNING for j in list_jobs()):
            sleep(SWEEP_POLL_SECONDS)
            continue
        item = queue["items"][index]
        if item.get("base"):
            from . import base_replays

            if base_replays.active():  # Insights' button started a run
                sleep(SWEEP_POLL_SECONDS)
                continue
            _sweep_bases(queue, progress)
            continue
        job = get_job(item["job_id"])
        around = item.get("around")
        todo = (
            [] if job is None
            else missing_datasets(job, item["datasets"]) if around is None
            else missing_around(job, item["datasets"], around)
        )
        if not todo:
            into = merged_into(item["job_id"]) if job is None else None
            item.update(
                status=SWEEP_SKIPPED,
                detail="it has these datasets already" if job is not None
                else f"it was merged into {into}" if into else "the job was deleted",
            )
            _write_sweep(queue)
            progress(f"{item['job_id']}: skipped, {item['detail']}")
            continue
        try:
            record = (
                add_datasets(item["job_id"], todo, launch=False) if around is None
                else add_neighborhood(item["job_id"], todo, around, launch=False)
            )
        except ValueError as exc:
            item.update(status=SWEEP_SKIPPED, detail=str(exc))
            _write_sweep(queue)
            progress(f"{item['job_id']}: skipped, {exc}")
            continue
        item.update(status=RUNNING, datasets=todo, started_at=_now_iso())
        _write_sweep(queue)
        progress(f"{item['job_id']}: sweeping {', '.join(d['name'] for d in todo)}")
        run(record)
        queue = get_sweep()
        if not sweep_active(queue):
            return queue  # stopped while the job ran, and marked so by the stop
        item = queue["items"][index]
        after = get_job(item["job_id"])
        after = _reap(after) if after else None
        # Merged, as it finished, into a job over other ranges (`merge_jobs`).
        into = merged_into(item["job_id"]) if after is None else None
        if into is not None:
            item.update(status=FINISHED, detail=f"merged into {into}")
        elif after and after.get("status") == FINISHED:
            item.update(status=FINISHED, detail=None)
        else:
            error = (after or {}).get("error") or "the job did not finish"
            item.update(status=FAILED, detail=error)
        item["finished_at"] = _now_iso()
        _write_sweep(queue)
        detail = f" ({item['detail']})" if item["detail"] else ""
        progress(f"{item['job_id']}: {item['status']}{detail}")
    queue.update(status=FINISHED, finished_at=_now_iso())
    _write_sweep(queue)
    progress("Sweep finished.")
    return queue


# --- the worker -------------------------------------------------------------


def _run_tasks(
    tasks: "list[tuple[str, str, dict]]",
    spec: dict,
    workers: int,
    on_done: "Callable[[str, str, dict], None]",
) -> None:
    """Evaluate (dataset name, kind, overrides) tasks, calling `on_done` as each lands.

    One worker runs them in this process, in order -- which is what the tests
    use. More fan out over a spawn-context pool: spawn rather than fork,
    because every child ends up importing torch through the day-range model and
    a forked OpenMP runtime is not something to rely on.
    """
    by_name = {
        d["name"]: {k: v for k, v in d.items() if k != "combos"} for d, _, _ in _asked(spec)
    }
    cash = spec["starting_cash"]
    if workers <= 1:
        for name, kind, overrides in tasks:
            on_done(name, kind, evaluate(by_name[name], spec["base"], overrides, cash))
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        pending = {}
        remaining = iter(tasks)
        while True:
            while len(pending) < workers * 2:
                task = next(remaining, None)
                if task is None:
                    break
                name, kind, overrides = task
                future = pool.submit(evaluate, by_name[name], spec["base"], overrides, cash)
                pending[future] = name, kind
            if not pending:
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                name, kind = pending.pop(future)
                on_done(name, kind, future.result())


def run_job(job_id: str, progress: "Callable[[str], None]" = print) -> dict:
    """Sweep every dataset, sum, pick -- writing the record as it goes.

    Only the replays the record does not already hold are run: `submit`,
    `add_dataset` and `resume` seed it with every cell the run store answers,
    and what is left is the holes -- on a new job the whole grid, on an added
    dataset that dataset's grid -- or the part of it asked for (`_asked`) --
    on a resumed job whatever was not reached.
    """
    record = get_job(job_id)
    if record is None:
        raise RuntimeError(f"unknown tuning job {job_id}")
    if _journal(_path(job_id)).exists():
        _write(record)  # Drop any torn suffix before appending on a restart.
    spec = record["spec"]
    cells = combos(spec)
    workers = max(1, int(spec.get("workers") or 1))

    def on_done(name: str, kind: str, result: dict) -> None:
        if kind == BASELINE:
            record["baseline"][name] = result
        else:
            record["cells"][name].append(result)
        record["progress"]["done"] += 1
        _append_result(record, name, kind, result)
        detail = result.get("invalid") or result.get("error") or f"${result.get('profit', 0):+,.2f}"
        progress(
            f"[{record['progress']['done']}/{record['progress']['total']}] {name} "
            f"{kind} {result['overrides'] or 'base'}: {detail}"
        )

    tasks = []
    asked = _asked(spec)
    for dataset, wanted, with_base in asked:
        name = dataset["name"]
        record["cells"].setdefault(name, [])
        have = _cells_by_key(record, name)
        tasks += [(name, "cell", c) for c in wanted if overrides_key(c) not in have]
        if with_base and record["baseline"].setdefault(name, None) is None:
            tasks.append((name, BASELINE, {}))
    # A session stored before it was over ends every replay of it early; fetch
    # it whole first if it can be had now (once here, not in every worker).
    from simlab import data as sim_data

    try:
        ticker = make_config(spec["base"], {}).ticker
    except (TypeError, ValueError):
        ticker = None  # every cell reports the invalid base itself
    for dataset, _, _ in asked if ticker else ():
        if any(name == dataset["name"] for name, _, _ in tasks):
            sim_data.repair_for_replay(
                [ticker], [date.fromisoformat(d) for d in dataset["days"]], dataset["feed"],
                progress=progress,
            )
    _run_tasks(tasks, spec, workers, on_done)

    order = {overrides_key(c): i for i, c in enumerate(cells)}
    for name in (dataset["name"] for dataset, _, _ in asked):
        record["cells"][name].sort(key=lambda c: order[overrides_key(c["overrides"])])
    refresh_pick(record)
    record.update(status=FINISHED, finished_at=_now_iso())
    _write(record)
    progress(f"Tuning job {job_id} finished.")
    try:
        merges = merge_jobs(job_id=job_id)
    except Exception as exc:  # noqa: BLE001 -- two jobs left apart, not a failed one
        progress(f"Not merged with a job over other ranges: {exc}")
        return record
    for merge in merges:
        progress(f"Merged {', '.join(merge['merged'])} into {merge['into']}.")
        return get_job(merge["into"]) or record
    return record


def main(argv: "list[str]") -> None:
    if len(argv) != 2:
        raise SystemExit("usage: python -m ml_lab.tuning <job_id> | --sweep")
    if argv[1] == "--sweep":
        try:
            run_sweep(progress=lambda m: print(m, flush=True))
        except Exception as exc:
            queue = get_sweep()
            if queue is not None:
                queue.update(status=FAILED, error=str(exc), finished_at=_now_iso())
                _write_sweep(queue)
            raise
        return
    job_id = argv[1]
    try:
        run_job(job_id, progress=lambda m: print(m, flush=True))
    except Exception as exc:
        record = get_job(job_id)
        if record is not None:
            record.update(status=FAILED, error=str(exc), finished_at=_now_iso())
            _write(record)
        raise


if __name__ == "__main__":
    main(sys.argv)
