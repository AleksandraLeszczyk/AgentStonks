"""Custom analysis "HighLow Chain on AAPL" (2026-12-25).

The model and its tuning data were removed once the record was saved, so the
builder cannot run again: these pin the arithmetic it adds to the hybrids'
reports, on synthetic fills, and the saved record when present."""

import pytest

from ml_lab import tuning
from simlab import analyses
from simlab.analyses import highlow_chain as hc

DAY = "2026-10-05"  # EDT: 13:30 UTC is the open


def fill(clock, action, cash, position, reasoning=""):
    return {"ts": f"{DAY}T{clock}:00+00:00", "action": action, "cash_after": cash,
            "position_after": position, "reasoning": reasoning}


def replay(profits, trips=(), no_windows=None):
    counts = {d: {"buys": 1, "sells": 1, "round_trips": 1, "wins": int(p > 0)}
              for d, p in profits.items() if p}
    return hc.Replay(dict(profits), counts, list(trips), [], no_windows or {})


def test_a_round_trip_runs_to_the_fill_that_flattens_it():
    trips = hc.trips_of([
        fill("13:47", "buy", 5_000.0, 277.0),
        fill("14:03", "sell", 71_000.0, 84.0, "Momentum take: …"),   # a partial sale
        fill("14:27", "sell", 100_300.0, 0.0, "Target: the bar traded up …"),
        fill("17:40", "buy", 5_300.0, 270.0),
        fill("17:52", "sell", 100_100.0, 0.0, "Stop loss: the bar traded down …"),
    ], 100_000.0)
    assert [(t["profit"], t["exit"]) for t in trips] == [(300.0, "sell level"), (-200.0, "stop")]
    assert [t["opened"][11:16] for t in trips] == ["13:47", "17:40"]


def test_a_trade_belongs_to_the_forecast_standing_when_it_opened():
    names = [name for name, *_ in hc.HOURS]
    at = {"14:29": names[0], "14:30": names[1], "17:29": names[1], "17:30": names[2]}
    for clock, name in at.items():
        assert hc.forecast_at(f"{DAY}T{clock}:00+00:00", set()) == name
        # A half day: HighLow2's forecast stood to the close.
        assert hc.forecast_at(f"{DAY}T{clock}:00+00:00", {DAY}) == names[0]


def test_the_hours_split_the_whole_profit():
    trips = [{"opened": f"{DAY}T{c}:00+00:00", "profit": p, "exit": x}
             for c, p, x in (("14:00", 50.0, "sell level"), ("15:00", -20.0, "stop"),
                             ("18:00", 5.0, "close"))]
    table = hc.hours_table(replay({DAY: 35.0}, trips), replay({DAY: 50.0}, trips[:1]), "2026-10-01")
    assert list(table["Profit ($)"]) == [50.0, -20.0, 5.0]
    assert list(table["Since 1 Oct ($)"]) == [50.0, -20.0, 5.0]
    assert list(table["Stopped out"]) == [0, 1, 0]
    assert list(table["HighLow2 alone, round trips"]) == [1, 0, 0]


def test_replays_part_on_trades_and_on_more_than_fees():
    def made(profit, sells=2, wins=1):
        return {DAY: profit}, {DAY: {"buys": 1, "sells": sells, "round_trips": 1, "wins": wins}}

    assert hc.parted(made(100.0), made(100.0 - 2 * hc.FEE_DRIFT + 0.01)) == []
    assert hc.parted(made(100.0), made(100.0 - 2 * hc.FEE_DRIFT - 0.01)) == [DAY]
    assert hc.parted(made(100.0), made(100.0, sells=1)) == [DAY]
    # $0.31 now, a cent lost on the job's fees: the same trade.
    assert hc.parted(made(0.31), made(-0.01, wins=0)) == []


def test_a_day_sat_out_is_flat_and_has_no_trades():
    trip = {"opened": f"{DAY}T14:00:00+00:00", "profit": 50.0, "exit": "stop"}
    out = replay({DAY: 50.0, "2026-10-06": 0.0}, [trip]).without({DAY})
    assert (out.daily, out.counts, out.trips) == ({DAY: 0.0, "2026-10-06": 0.0}, {}, [])


def test_the_job_is_scored_on_the_axes_described():
    assert set(hc.AXES) <= set(tuning.SWEEPABLE) and set(hc.AXIS_TEXT) == set(hc.AXES)
    assert hc.label({"buy_k": 0.85, "sell_k": 0.15, "stop_gain_fraction": 0.3,
                     "momentum_confirmation_bars": 0}) == "0.85 / 0.15 / 0.3 / 0"


def test_the_saved_record():
    record = analyses.get(hc.ANALYSIS_ID)
    if record is None:
        pytest.skip("not saved on this machine")
    analyses.check(record)
    tables = {b["title"]: b for b in record["blocks"] if b["kind"] == analyses.TABLE}
    models = tables["Against AAPL's other models"]
    row = dict(zip(models["columns"], models["rows"][0]))
    assert row["Model"] == "HighLow Chain"
    assert (row["Profit ($)"], row["Round trips"]) == (pytest.approx(1757.27), 63)
    assert row["Since 4 Nov ($)"] == pytest.approx(-1195.89)
    hours = tables["Which forecast its trades opened on"]
    at = hours["columns"].index("Profit ($)")
    assert sum(r[at] for r in hours["rows"]) == pytest.approx(row["Profit ($)"], abs=0.05)
    # `$…$` would read as LaTeX in the tab.
    assert "$" not in record["summary"].replace("\\$", "")
