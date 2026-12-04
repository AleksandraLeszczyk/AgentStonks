"""SimLab's custom analyses (2026-12-04): the saved-results store, the
"Zone-formation exit for MU" builder's numbers, and the Custom analysis tab
drawing a record after its name is clicked."""

import json
import math
from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from agent_stonks.apple_trader import AppleTraderConfig
from simlab import analyses
from simlab import data as sim_data
from simlab import tuning as tu
from simlab.analyses import zone_exit_mu as zx


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(analyses, "ANALYSES_DIR", tmp_path / "analyses")
    return tmp_path / "analyses"


def record(analysis_id="one", name="One", created_at="2026-12-01T12:00:00+00:00", **extra):
    return {"id": analysis_id, "name": name, "created_at": created_at, "about": "MU",
            "summary": "**Short.**", "blocks": [], **extra}


class TestStore:
    def test_a_saved_analysis_reads_back_whole(self, store):
        fig = go.Figure(go.Bar(x=["a", "b"], y=[1, -2]))
        frame = pd.DataFrame({"Name": ["x", "y"], "Profit": [1.5, float("nan")]})
        saved = record(blocks=[
            analyses.figure_block(fig, "Bars", "A caption."),
            analyses.table_block(frame, "Table", formats={"Profit": "$%,.0f"}),
            analyses.text_block("Some *text*.", "Notes"),
        ])
        analyses.save(saved)
        back = analyses.get("one")
        assert back == json.loads(json.dumps(saved))
        assert list(go.Figure(back["blocks"][0]["figure"]).data[0].y) == [1, -2]
        assert back["blocks"][1]["rows"] == [["x", 1.5], ["y", None]]

    def test_the_listing_is_newest_first_and_skips_what_does_not_read(self, store):
        analyses.save(record("old", "Old", "2026-11-01T00:00:00+00:00"))
        analyses.save(record("new", "New", "2026-12-04T00:00:00+00:00"))
        (store / "broken.json").write_text("{not json")
        (store / "other.json").write_text(json.dumps({"id": "someone-else", "name": "X"}))
        cache = analyses.inputs_dir("new")
        cache.mkdir(parents=True)
        (cache / "zone_off.json").write_text("[]")
        assert [a["id"] for a in analyses.list_analyses()] == ["new", "old"]
        assert analyses.list_analyses()[0] == {
            "id": "new", "name": "New", "about": "MU", "created_at": "2026-12-04T00:00:00+00:00"}

    def test_no_store_lists_nothing(self, store):
        assert analyses.list_analyses() == [] and analyses.get("none") is None

    def test_saving_again_replaces_and_stamps_a_missing_time(self, store):
        analyses.save(record())
        again = record(name="Renamed")
        del again["created_at"]
        analyses.save(again)
        assert analyses.get("one")["name"] == "Renamed"
        assert analyses.get("one")["created_at"] > "2026-12-01"
        assert [p.name for p in store.iterdir()] == ["one.json"]  # no temp file left

    @pytest.mark.parametrize("bad, message", [
        (record(analysis_id="Has Spaces"), "lower-case"),
        (record(analysis_id="../escape"), "lower-case"),
        (record(name="  "), "needs a name"),
        (record(blocks=[{"kind": "video"}]), "not one of"),
    ])
    def test_a_record_the_tab_could_not_draw_is_refused(self, store, bad, message):
        with pytest.raises(ValueError, match=message):
            analyses.save(bad)
        assert not store.exists()

    def test_table_cells_are_plain_json(self):
        frame = pd.DataFrame({"n": np.array([1, 2], dtype=np.int64), "f": [np.float64(0.5), np.nan],
                              "b": [np.bool_(True), False]})
        block = analyses.table_block(frame)
        assert block["rows"] == [[1, 0.5, True], [2, None, False]]
        assert json.loads(json.dumps(block))["rows"] == block["rows"]

    def test_a_format_for_a_missing_column_is_refused(self):
        with pytest.raises(ValueError, match="does not have"):
            analyses.table_block(pd.DataFrame({"a": [1]}), formats={"b": "%d"})


class TestSignFlip:
    def test_two_sessions_that_pull_apart_are_no_evidence(self):
        """The current MU configuration: +$188 from −$128 and +$317."""
        assert zx.sign_flip_p([-128.46, 316.61, 0.0, 0.2]) == 1.0

    def test_three_sessions_one_way_are_a_quarter_of_the_flips(self):
        assert zx.sign_flip_p([10.0, 20.0, 30.0]) == pytest.approx(2 / 8)

    def test_nothing_changed_has_no_p(self):
        assert zx.sign_flip_p([0.0, 0.3, -0.2]) is None

    def test_many_sessions_are_sampled_the_same_way_every_time(self):
        diffs = [float(i % 5 + 1) for i in range(30)]
        first = zx.sign_flip_p(diffs)
        assert first == zx.sign_flip_p(diffs) and first < 0.001


class TestExitKind:
    @pytest.mark.parametrize("text, kind", [
        ("Zone take: the price has stalled", "Zone take"),
        ("Target: the bar traded up to $1,062.01", "Sell level"),
        ("Stop loss: the bar traded down", "Stop loss"),
        ("Session ends in 5 min and the position is flattened", "Close flatten"),
        ("Something new", "Other"),
    ])
    def test_a_sell_is_named_by_how_its_reasoning_opens(self, text, kind):
        assert zx.exit_kind(text) == kind


# --- a small job shaped like the MU one ---------------------------------------

DAYS = {"d": ["2026-09-21", "2026-09-22"], "e": ["2026-09-28", "2026-09-29"]}
AXES = [{"name": "buy_k", "values": [0.4, 0.6]}, {"name": "sell_k", "values": [0.2]},
        {"name": "zone_min_bars", "values": [6, 14]}, {"name": "zone_width", "values": [2.0, 3.0]}]
# Zone off at each buy: profitable at 0.40, losing at 0.60, per dataset.
OFF = {0.4: {"d": [100.0, -50.0], "e": [80.0, 20.0]},
       0.6: {"d": [-100.0, -50.0], "e": [-30.0, 10.0]}}
# The zone on, by (buy, zone length, band): at 0.40 the current setting
# gains one session and the rest lose; at 0.60 everything cuts the loss.
ON = {
    (0.4, 14, 2.0): {"d": [100.0, 10.0], "e": [80.0, 20.0]},
    (0.4, 14, 3.0): {"d": [100.0, -50.0], "e": [80.0, 20.0]},
    (0.4, 6, 2.0): {"d": [40.0, -50.0], "e": [80.0, 20.0]},
    (0.4, 6, 3.0): {"d": [100.0, -50.0], "e": [20.0, 20.0]},
    (0.6, 14, 2.0): {"d": [-50.0, -50.0], "e": [-30.0, 10.0]},
    (0.6, 14, 3.0): {"d": [-100.0, -20.0], "e": [-30.0, 10.0]},
    (0.6, 6, 2.0): {"d": [-60.0, -50.0], "e": [-10.0, 10.0]},
    (0.6, 6, 3.0): {"d": [-100.0, -50.0], "e": [-30.0, 40.0]},
}


def cell(overrides, name, profits):
    daily = dict(zip(DAYS[name], profits))
    return {"overrides": overrides, "profit": sum(profits), "return_pct": sum(profits) / 100,
            "trades": 2, "sells": 2, "days": 2, "days_traded": 2,
            "days_up": sum(p > 0 for p in profits), "days_down": sum(p < 0 for p in profits),
            "round_trips": 2, "wins": sum(p > 0 for p in profits),
            "worst_day": min(profits), "best_day": max(profits), "daily": daily,
            "no_forecast_days": [], "error": None}


def small_job() -> dict:
    datasets = [{"name": n, "days": days, "feed": sim_data.DEFAULT_FEED, "symbols": ["MU"]}
                for n, days in DAYS.items()]
    cells = {n: [cell(o, n, ON[(o["buy_k"], o["zone_min_bars"], o["zone_width"])][n])
                 for o in tu.grid(AXES)] for n in DAYS}
    return {"job_id": zx.JOB_ID, "status": tu.FINISHED,
            "spec": {"base": asdict(AppleTraderConfig(ticker="MU")), "axes": AXES,
                     "datasets": datasets, "starting_cash": 100_000.0},
            "cells": cells, "baseline": {n: cell({}, n, OFF[0.4][n]) for n in DAYS},
            "best": None}


def small_off() -> "list[dict]":
    out = [{"dataset": n, "overrides": {"buy_k": b, "sell_k": 0.2, "zone_min_bars": 0},
            "result": cell({"buy_k": b, "sell_k": 0.2, "zone_min_bars": 0}, n, OFF[b][n])}
           for b in OFF for n in DAYS]
    job = small_job()
    out += [{"dataset": n, "overrides": {}, "result": job["baseline"][n]} for n in DAYS]
    out += [{"dataset": n, "overrides": dict(zx.CURRENT),
             "result": tu.cell_at(job, n, zx.CURRENT)} for n in DAYS]
    return out


def small_exits() -> "list[dict]":
    fills = [
        {"ts": "2026-09-21T14:00:00+00:00", "action": "buy", "filled_quantity": 10, "price": 100,
         "reasoning": "Buy", "cash_after": 9000, "position_after": 10, "fee": 0},
        {"ts": "2026-09-21T15:00:00+00:00", "action": "sell", "filled_quantity": 10,
         "price": 106, "reasoning": "Zone take: the price has stalled", "cash_after": 10060,
         "position_after": 0, "fee": 0},
        {"ts": "2026-09-22T14:00:00+00:00", "action": "buy", "filled_quantity": 10, "price": 100,
         "reasoning": "Buy", "cash_after": 9060, "position_after": 10, "fee": 0},
        {"ts": "2026-09-22T15:00:00+00:00", "action": "sell", "filled_quantity": 10, "price": 95,
         "reasoning": "Stop loss: the bar traded down", "cash_after": 10010,
         "position_after": 0, "fee": 0},
    ]
    label = "Zone 14 × 2.0 · buy 0.40 · sell 0.20 (current)"
    return [{"label": label, "dataset": "d", "overrides": zx.EXIT_CONFIGS[label],
             "fills": fills, "daily": {}, "profit": 10.0}]


class TestZoneExitBuild:
    def test_each_zone_cell_sits_beside_the_zone_off_at_its_buy_and_sell(self):
        frame, off_cells = zx.compare(small_job(), small_off())
        assert len(frame) == 8 and set(off_cells) == {(0.4, 0.2), (0.6, 0.2)}
        cur = frame[(frame.buy_k == 0.4) & (frame.zone_min_bars == 14) & (frame.zone_width == 2.0)]
        row = cur.iloc[0]
        assert (row.profit_off, row.profit_on, row.d_profit) == (150.0, 210.0, 60.0)
        assert row.sessions_changed == 1 and (row.weeks_better, row.weeks_worse) == (1, 0)
        assert row.diffs == [0.0, 60.0, 0.0, 0.0]

    def test_the_checks_catch_a_replay_that_no_longer_matches_the_job(self):
        job, off = small_job(), small_off()
        assert zx.mismatches(job, off) == []
        off[-1] = {**off[-1], "result": {**off[-1]["result"], "profit": 1.0}}
        assert zx.mismatches(job, off) == ["e {'buy_k': 0.4, 'sell_k': 0.2, 'zone_min_bars': "
                                           "14, 'zone_width': 2.0}: job 100.0, replay 1.0"]

    def test_profitable_and_losing_setups_are_told_apart(self):
        frame, _ = zx.compare(small_job(), small_off())
        regions = zx.region_table(frame).set_index("Setups")
        good = regions.loc["Profitable with the zone off"]
        assert (good["Zone cells"], good["Zone better"], good["Zone worse"],
                good["Unchanged"]) == (4, 1, 2, 1)
        bad = regions.loc["Losing with the zone off"]
        assert (bad["Zone better"], bad["Still losing with the zone"]) == (4, 4)

    def test_the_exit_mix_counts_what_the_zone_closed(self):
        mix = zx.exit_mix(small_exits()).iloc[0]
        assert (mix["Round trips"], mix["Zone take"], mix["Stop loss"]) == (2, 1, 1)
        assert (mix["Closed by the zone"], mix["Their P&L ($)"]) == (1, 60.0)

    def test_the_session_labels_follow_the_cells_order(self):
        job = small_job()
        assert zx.session_labels(job) == DAYS["d"] + DAYS["e"]
        job["spec"]["datasets"][1]["days"] = ["2026-09-22", "2026-09-29"]
        assert zx.session_labels(job)[1:3] == ["2026-09-22 (d)", "2026-09-22 (e)"]

    def test_the_record_reads_back_and_its_summary_carries_the_numbers(self, store):
        built = zx.build(small_job(), small_off(), small_exits())
        analyses.save(built)
        back = analyses.get(zx.ANALYSIS_ID)
        assert back["name"] == "Zone-formation exit for MU"
        assert "+\\$60 from 1 of 4 sessions" in back["summary"]
        assert "\\$210, Sharpe" in back["summary"]
        assert "$" not in back["summary"].replace("\\$", "")
        kinds = [b["kind"] for b in back["blocks"]]
        assert kinds.count("figure") == 4 and kinds.count("table") == 5 and kinds[-1] == "text"
        for block in back["blocks"]:
            if block["kind"] == "table":
                assert set(block["formats"]) <= set(block["columns"])
            if block["kind"] == "figure":
                go.Figure(block["figure"])  # reads back as a figure
        current = next(b for b in back["blocks"] if b["title"].startswith("At the current"))
        assert [r[0] for r in current["rows"]][:2] == ["Zone off", "Zone 14 bars × 2.0 (current)"]


# --- the tab -----------------------------------------------------------------


def _tab(directory: str) -> None:
    from pathlib import Path

    from simlab import analyses as store
    from simlab import app as sim_app

    store.ANALYSES_DIR = Path(directory)
    sim_app.render_analyses_tab()


class TestAnalysesTab:
    def run(self, store):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_tab, args=(str(store),), default_timeout=30)
        app.run()
        assert not app.exception, app.exception
        return app

    def test_an_empty_store_says_so(self, store):
        app = self.run(store)
        assert "No custom analysis" in app.info[0].value and not app.button

    def test_the_list_shows_names_and_nothing_until_one_is_clicked(self, store):
        analyses.save(zx.build(small_job(), small_off(), small_exits()))
        analyses.save(record("other", "Another study", "2026-11-01T00:00:00+00:00"))
        app = self.run(store)
        assert [b.label for b in app.button] == ["Zone-formation exit for MU", "Another study"]
        assert "Click an analysis" in app.info[0].value
        assert not app.dataframe

        app.button[0].click().run()
        assert not app.exception, app.exception
        assert app.session_state["analysis_chosen"] == zx.ANALYSIS_ID
        assert app.subheader[0].value == "Zone-formation exit for MU"
        assert any("No edge" in m.value for m in app.markdown)
        assert len(app.dataframe) == 5
        assert len(app.get("plotly_chart")) == 4
        assert app.button[0].proto.type == "primary"

        app.button[1].click().run()
        assert app.subheader[0].value == "Another study" and not app.dataframe

    def test_a_chosen_analysis_that_was_removed_goes_back_to_the_list(self, store):
        analyses.save(record())
        app = self.run(store)
        app.button[0].click().run()
        (store / "one.json").unlink()
        analyses.save(record("two", "Two"))
        app.run()
        assert not app.exception, app.exception
        assert "Click an analysis" in app.info[0].value
