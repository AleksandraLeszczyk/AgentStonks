"""Custom analysis "GOOG models" (2026-12-25).

The models and their tuning data were removed once the record was saved, so the
builder cannot run again: these pin the arithmetic it adds to the earlier
reports, on synthetic numbers, and the saved record when present."""

import pandas as pd
import pytest

from ml_lab import tuning
from simlab import analyses
from simlab.analyses import goog_models as gm

DAY = "2026-10-15"


def made(profit, buys=1, sells=1, trips=1):
    return {DAY: profit}, {DAY: {"buys": buys, "sells": sells, "round_trips": trips, "wins": 1}}


def test_a_resized_session_made_the_same_trades():
    # The rested replay came to the session with 1.5% more cash.
    assert gm.resized(made(486.6), made(479.65), DAY)
    assert not gm.resized(made(520.0), made(479.65), DAY)
    assert not gm.resized(made(479.65, sells=2), made(479.65), DAY)


def test_a_replay_is_kept_to_the_sessions_asked_for():
    replay = ({"a": 1.0, "b": 2.0, "c": 3.0}, {"a": {"buys": 1}, "b": {"buys": 1}})
    assert gm._within(replay, {"a", "b"}, {"b"}) == ({"a": 1.0}, {"a": {"buys": 1}})


def test_settings_are_written_in_their_jobs_order():
    assert gm.label({"stop_gain_fraction": 0.5, "buy_k": 0.85, "momentum_confirmation_bars": 3,
                     "sell_k": 0.05}) == "0.85 / 0.05 / 3 / 0.5"
    assert gm.label({"next2h_rr": 1.1, "next2h_take_k": 0.9, "next2h_stop_k": 2.5,
                     "next2h_hold_minutes": 120}) == "1.1 / 2.5 / 0.9 / 120"
    assert all(set(axes) <= set(tuning.SWEEPABLE) and set(axes) <= set(gm.AXIS_TEXT)
               for axes in gm.AXES.values())


def test_a_grid_is_cut_at_the_other_axes():
    frame = pd.DataFrame([
        {"x": 1, "y": 1, "z": 0.1 + 0.2, "before": 1.0, "after": 2.0},
        {"x": 2, "y": 1, "z": 0.3, "before": 4.0, "after": -1.0},
        {"x": 1, "y": 1, "z": 0.4, "before": 9.0, "after": 9.0},
    ])
    grid = gm.grid_at(frame, "y", "x", {"z": 0.3})
    assert grid.loc[1].to_dict() == {1: 3.0, 2: 3.0}


def test_forecasts_are_scored_on_the_sessions_both_made():
    def row(day, miss):
        return {"date": day, "mae_pct_adr": miss, "mae_usd": miss / 10, "abs_err_high": 0.001,
                "abs_err_low": 0.002, "bias_high": 0.0, "bias_low": 0.0}

    table = gm.forecast_table({
        gm.HIGHLOW2: [row("a", 10.0), row("b", 30.0), row("c", 99.0)],
        gm.MEDIANMOVE: [row("a", 20.0), row("b", 20.0)],
    }, ["a", "b", "c"]).set_index("Forecast")
    assert list(table["Sessions"]) == [2, 2]
    assert list(table["Miss (% of the usual range)"]) == [20.0, 20.0]
    assert list(table["Sessions closer"]) == [1, 1]


def test_the_saved_record():
    record = analyses.get(gm.ANALYSIS_ID)
    if record is None:
        pytest.skip("not saved on this machine")
    analyses.check(record)
    tables = {b["title"]: b for b in record["blocks"] if b["kind"] == analyses.TABLE}
    results = tables["Results, each as the app ran it"]
    rows = {r[0]: dict(zip(results["columns"], r)) for r in results["rows"]}
    assert {k: (round(v["Profit ($)"], 2), v["Round trips"]) for k, v in rows.items()} == {
        "HighLow2": (2693.73, 19), "Next2h": (3523.61, 69), "MedianMove": (167.88, 20),
        "Holding GOOG": (-14184.45, None),
    }
    # Every model's sessions add up to its profit.
    sessions = tables["Every session with a trade"]
    for name in ("HighLow2", "Next2h", "MedianMove"):
        at = sessions["columns"].index(f"{name} ($)")
        assert sum(r[at] or 0 for r in sessions["rows"]) == pytest.approx(
            rows[name]["Profit ($)"], abs=0.05)
    # `$…$` would read as LaTeX in the tab.
    assert "$" not in record["summary"].replace("\\$", "")
