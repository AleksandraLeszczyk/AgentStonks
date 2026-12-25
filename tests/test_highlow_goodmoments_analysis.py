"""Custom analyses "HighLow + GoodMoments on AMD" and "… on MU" (2026-12-25).

The pairs' tuning data was deleted once the two records were saved, so the
builder cannot run again: these pin the arithmetic it adds to the earlier
hybrid report's, on synthetic cells, and the saved records when present."""

import pytest

from ml_lab import tuning
from simlab import analyses
from simlab.analyses import highlow_goodmoments as hg

PICKED = "2026-11-08"
CELL = {"gm_enter": 0.02, "buy_k": 0.3, "gm_take_k": 0.1, "gm_stop_k": 0.2}


def cell(overrides, daily, trips=1):
    return {"overrides": overrides, "daily": daily, "profit": sum(daily.values()), "error": None,
            "day_counts": {d: {"buys": trips, "round_trips": trips, "wins": int(p > 0)}
                           for d, p in daily.items() if p}}


def test_a_grid_is_split_at_the_pick():
    other = {**CELL, "gm_enter": 0.03}
    job = {"spec": {"datasets": [{"name": "w1", "days": ["2026-11-06"]},
                                 {"name": "w2", "days": ["2026-11-09"]}]},
           "cells": {"w1": [cell(CELL, {"2026-11-06": -50.0}), cell(other, {"2026-11-06": 0.0})],
                     "w2": [cell(CELL, {"2026-11-09": 80.0}, trips=2),
                            cell(other, {"2026-11-09": 5.0})]}}
    frame = hg.grid_frame(job, PICKED).set_index("gm_enter")
    assert (frame.before[0.02], frame.after[0.02], frame.trips[0.02]) == (-50.0, 80.0, 3)
    assert (frame.before[0.03], frame.after[0.03], frame.trips[0.03]) == (0.0, 5.0, 1)


def test_replays_part_on_trades_and_on_more_than_fees():
    def made(profit, trips=2):
        return {"d1": profit}, {"d1": {"buys": trips, "round_trips": trips, "wins": 1}}

    assert hg.parted(made(100.0), made(100.0 + 2 * hg.FEE_DRIFT - 0.01)) == []
    assert hg.parted(made(100.0), made(100.0 + 2 * hg.FEE_DRIFT + 0.01)) == ["d1"]
    assert hg.parted(made(100.0), made(100.0, trips=1)) == ["d1"]
    # A session without a trade has no fee to part by.
    assert hg.parted(({"d1": 0.0}, {}), ({"d1": 0.5}, {})) == ["d1"]


def test_an_axis_of_two_ranges_reads_as_both():
    assert hg.swept([0.02, 0.03, 0.04, 0.05, 0.14, 0.15, 0.16, 0.17]) == (
        "0.02 → 0.05, step 0.01 (4); 0.14 → 0.17, step 0.01 (4)")
    assert hg.swept([0.1, 0.2, 0.3]) == "0.1, 0.2, 0.3"


def test_the_pick_is_dated_in_market_time():
    assert hg.picked_on("2026-11-09T04:20:08+00:00") == PICKED  # 23:20 ET the day before


def test_without_the_vote_the_settings_are_goodmoments():
    config = {"model_key": hg.MODEL_KEY, **CELL}
    assert hg.without_vote(config) == {"model_key": "goodmoments", **CELL}
    assert config["model_key"] == hg.MODEL_KEY


@pytest.mark.parametrize("ticker, profit, trips", [("AMD", 1590.38, 10), ("MU", 1438.82, 2)])
def test_the_saved_record(ticker, profit, trips):
    record = analyses.get(hg.PAIRS[ticker].analysis_id)
    if record is None:
        pytest.skip("not saved on this machine")
    analyses.check(record)
    models = next(b for b in record["blocks"] if b["title"].startswith("Against"))
    row = dict(zip(models["columns"], models["rows"][0]))
    assert row["Model"] == "HighLow + GoodMoments"
    assert (row["Profit ($)"], row["Round trips"]) == (pytest.approx(profit), trips)
    assert row["Since 8 Nov ($)"] == 0.0
    # `$…$` would read as LaTeX in the tab.
    assert "$" not in record["summary"].replace("\\$", "")


def test_a_job_is_scored_on_the_same_axes():
    assert set(hg.AXES) <= set(tuning.SWEEPABLE) and set(hg.AXIS_TEXT) == set(hg.AXES)
