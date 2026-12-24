"""Custom analysis "Fast&Furious model" (2026-12-20): the removed model's
report, built from its two archived tuning jobs without a replay. Synthetic
jobs pin the sums and the checks; the archive itself, when present, pins the
numbers the record was saved with."""

import json
import re

import pytest

from ml_lab import tuning
from simlab import analyses
from simlab.analyses import fastfurious as ff

WEEK_1 = ["2026-09-21", "2026-09-22"]
WEEK_2 = ["2026-10-12", "2026-10-13"]  # after SEEN_THROUGH, three weeks on: the gap
DAYS = WEEK_1 + WEEK_2
CURRENT = {"ff_entry_quantile": 0.9, "ff_stop_k": 2.0}
SHIPPED_BASE = {"model_key": ff.MODEL_KEY, "ticker": "AAPL", "position_pct": 95.0,
                "skip_events": [], **ff.SHIPPED}


def cell(overrides, daily, counts=None):
    values = list(daily.values())
    counts = counts if counts is not None else {
        d: {"buys": 1, "sells": 1, "round_trips": 1, "wins": int(p > 0)}
        for d, p in daily.items() if p}
    return {
        "overrides": dict(overrides), "profit": round(sum(values), 2),
        "return_pct": sum(values) / 1000, "trades": 2 * len(counts), "sells": len(counts),
        "days": len(values), "days_traded": sum(1 for v in values if v),
        "days_up": sum(1 for v in values if v > 0), "days_down": sum(1 for v in values if v < 0),
        "round_trips": sum(c["round_trips"] for c in counts.values()),
        "wins": sum(c["wins"] for c in counts.values()),
        "worst_day": min(values), "best_day": max(values), "daily": dict(daily),
        "day_counts": counts, "no_forecast_days": [], "error": None,
    }


def job(job_id, profits, base, feed="live"):
    """A two-week job over a 2 × 2 grid: `profits` maps (quantile, stop) to
    its four session profits; the start is the (0.9, 2.0) cell's replay
    when it is on the grid, else nothing traded."""
    datasets = [{"name": "w1", "days": WEEK_1, "feed": feed, "symbols": ["AAPL"]},
                {"name": "w2", "days": WEEK_2, "feed": feed, "symbols": ["AAPL"]}]
    start = profits.get((base["ff_entry_quantile"], base["ff_stop_k"]), (0, 0, 0, 0))
    cells, baseline = {}, {}
    for ds in datasets:
        idx = [DAYS.index(d) for d in ds["days"]]
        cells[ds["name"]] = [
            cell({"ff_entry_quantile": q, "ff_stop_k": s}, {DAYS[i]: p[i] for i in idx})
            for (q, s), p in sorted(profits.items())
        ]
        baseline[ds["name"]] = cell({}, {DAYS[i]: start[i] for i in idx})
    return {
        "job_id": job_id, "created_at": "2026-12-20T20:07:00+00:00",
        "finished_at": "2026-12-20T20:14:19+00:00", "status": "finished",
        "spec": {
            "base": base,
            "axes": [{"name": "ff_entry_quantile", "values": [0.9, 0.96]},
                     {"name": "ff_stop_k", "values": [1.0, 2.0]}],
            "datasets": datasets, "starting_cash": 100000.0, "min_traded_share": 0.0,
        },
        "cells": cells, "baseline": baseline, "best": None,
    }


FINAL_PROFITS = {(0.9, 1.0): [50, 0, -20, 10], (0.9, 2.0): [100, -300, 0, 250],
                 (0.96, 1.0): [300, 0, 0, 120], (0.96, 2.0): [-40, 0, 0, -10]}
FIRST_PROFITS = {(0.9, 1.0): [-50, 0, -20, -10], (0.9, 2.0): [-100, 30, 0, 0],
                 (0.96, 1.0): [20, 0, 0, 10], (0.96, 2.0): [-40, 0, 0, -10]}


@pytest.fixture()
def jobs():
    first = job("first", FIRST_PROFITS, {
        **SHIPPED_BASE, "ff_entry_quantile": 0.95, "ff_stop_k": 1.5,
        "ff_exit_on_sell_signal": True, "skip_events": ["earnings"]}, feed="yfinance")
    final = job("final", FINAL_PROFITS, dict(SHIPPED_BASE))
    return first, final


@pytest.fixture()
def bases_dir(tmp_path):
    for i, key in enumerate(ff.COMPARE):
        daily = {d: 10.0 * (i + 1) * (1 if n % 2 else -1) for n, d in enumerate(DAYS)}
        record = {"config": {}, "starting_cash": 100000.0, "datasets": {
            "w": {"days": DAYS, "feed": "live", "replayed_at": "2026-12-13T01:00:00+00:00",
                  "cell": cell({}, {**daily, "2026-12-14": 999.0})},
        }}
        (tmp_path / f"{key}_AAPL.json").write_text(json.dumps(record))
    return tmp_path


HELD = {d: v for d, v in zip(DAYS, [400.0, -900.0, 100.0, -50.0])}


def build(jobs, bases_dir, **kw):
    return ff.build(*jobs, bases_dir=bases_dir, held=kw.pop("held", HELD), live=kw.pop("live", []))


class TestNumbers:
    def test_without_fill_counts_round_trips_are_unknown(self):
        m = ff.metrics({"d1": 10.0, "d2": -5.0}, None)
        assert (m["profit"], m["round_trips"], m["win_rate"], m["days_traded"]) == (5.0, None, None, 2)

    def test_holding_the_session_is_the_0930_open_to_the_1559_close(self):
        bars = [{"t": "2026-09-21T13:29:00Z", "o": 1.0, "c": 1.0},
                {"t": "2026-09-21T13:30:00Z", "o": 200.0, "c": 201.0},
                {"t": "2026-09-21T19:59:00Z", "o": 209.0, "c": 210.0},
                {"t": "2026-09-21T20:00:00Z", "o": 999.0, "c": 999.0}]
        got = ff.held_sessions(["2026-09-21"], "live", 100_000.0, 95.0, load=lambda *_: bars)
        assert got["2026-09-21"] == pytest.approx(95_000.0 * (210.0 / 200.0 - 1))
        with pytest.raises(ValueError, match="no 09:30 or 15:59 bar"):
            ff.held_sessions(["2026-09-21"], "live", 100_000.0, 95.0, load=lambda *_: bars[:2])

    def test_a_live_session_counts_only_when_it_names_the_key(self, tmp_path):
        (tmp_path / "2026-10-14.json").write_text(json.dumps({"model_key": "fastfurious"}))
        (tmp_path / "2026-10-15.json").write_text(json.dumps({"overlays": ["fastfurious_signal"]}))
        assert ff.live_sessions(tmp_path) == ["2026-10-14"]

    def test_a_job_cell_reads_as_ml_lab_sums_it(self, jobs):
        _, final = jobs
        daily, _ = ff.sessions_of(final, CURRENT)
        assert daily == dict(zip(DAYS, [100, -300, 0, 250]))
        assert ff.mismatches(final, CURRENT) == [] and ff.mismatches(final, None) == []


class TestChecks:
    def test_consistent_jobs_pass(self, jobs):
        assert ff.checks(*jobs) == []

    def test_a_final_job_on_other_rules_is_caught(self, jobs):
        first, final = jobs
        final["spec"]["base"]["ff_hold_minutes"] = 15
        assert any("does not start from the shipped rules" in w for w in ff.checks(first, final))

    def test_a_session_it_could_not_forecast_is_caught(self, jobs):
        first, final = jobs
        final["cells"]["w2"][0]["no_forecast_days"] = ["2026-10-12"]
        assert any("could not forecast" in w for w in ff.checks(first, final))

    def test_a_missing_replay_is_caught(self, jobs):
        first, final = jobs
        final["cells"]["w1"].pop()
        assert any("has 4 of 5 replays on w1" in w for w in ff.checks(first, final))

    def test_a_start_that_is_not_the_current_cell_is_caught(self, jobs):
        first, final = jobs
        final["baseline"]["w1"]["daily"]["2026-09-21"] = 99.0
        assert any("the start and the cell" in w for w in ff.checks(first, final))

    def test_a_cell_that_no_longer_sums_to_its_total_is_caught(self, jobs):
        first, final = jobs
        final["cells"]["w1"][2]["daily"]["2026-09-21"] = 175.0  # (0.96, 1.0), the best
        assert any("profit" in w for w in ff.checks(first, final))


class TestRecord:
    def test_it_saves_and_reads_back(self, jobs, bases_dir, tmp_path, monkeypatch):
        monkeypatch.setattr(analyses, "ANALYSES_DIR", tmp_path / "analyses")
        analyses.save(build(jobs, bases_dir))
        back = analyses.get(ff.ANALYSIS_ID)
        assert back["name"] == ff.NAME
        assert [b["title"] for b in back["blocks"]] == [
            "How it traded",
            "The notebook's evaluation of the amended rules (quoted, not recomputed)",
            "Tuning jobs", "Tuning grid",
            "Final job: profit of every entry quantile × stop over 4 sessions (\\$ thousands)",
            "First job: the original model, 4 sessions (21 Sep – 13 Oct 2026, \\$ thousands)",
            "Metrics (AAPL, 4 sessions)", "Daily simulated profit and loss, current configuration",
            "Every session, current configuration", "Sources and caveats"]
        metrics = back["blocks"][6]
        rows = [dict(zip(metrics["columns"], r)) for r in metrics["rows"]]
        assert (rows[0]["Profit ($)"], rows[0]["Round trips"]) == (50, 3)
        assert rows[1]["Configuration"] == "Grid's best by profit (0.96 / 1)"
        assert rows[-1]["Configuration"] == ff.HOLD_NAME and rows[-1]["Round trips"] is None

    def test_every_dollar_sign_in_markdown_is_escaped(self, jobs, bases_dir):
        record = build(jobs, bases_dir)
        texts = [record["summary"]] + [
            t for b in record["blocks"] for t in (b.get("title", ""), b.get("caption", ""),
                                                   b.get("text", ""))]
        assert all(not re.search(r"(?<!\\)\$", t) for t in texts)

    def test_untraded_sessions_have_no_profit_in_the_session_table(self, jobs, bases_dir):
        table = build(jobs, bases_dir)["blocks"][8]
        rows = [dict(zip(table["columns"], r)) for r in table["rows"]]
        assert [r["Profit ($)"] for r in rows] == [100, -300, None, 250]
        assert [r["Running total ($)"] for r in rows] == [100, -200, -200, 50]
        assert [r["Grid's best ($)"] for r in rows] == [300, None, None, 120]
        assert [r["Holding AAPL ($)"] for r in rows] == list(HELD.values())

    def test_the_summary_splits_the_sessions_the_notebook_had_seen(self, jobs, bases_dir):
        summary = build(jobs, bases_dir)["summary"]
        assert "On the 2 sessions to then it made −\\$200; on the 2 after" in summary
        assert "no saved live session ran it" in summary

    def test_the_summary_survives_a_configuration_that_never_lost(self, jobs, bases_dir):
        first, final = jobs
        for ds in ("w1", "w2"):
            for c in final["cells"][ds] + [final["baseline"][ds]]:
                c["daily"] = {d: abs(v) * 100 for d, v in c["daily"].items()}
                c["profit"] = sum(c["daily"].values())
        summary = ff.build(first, final, bases_dir=bases_dir, held=HELD,
                           live=["2026-10-14"])["summary"]
        assert "no drawdown" in summary and "made more than every other AAPL pair" in summary
        assert "higher than every other pair's" in summary
        assert "ran it on 1 saved sessions (14 Oct)" in summary


@pytest.mark.skipif(not (ff.ARCHIVE / "tuning" / f"{ff.JOB_FINAL}.json").exists()
                    or not (ff.FIRST_ARCHIVE / "tuning" / f"{ff.JOB_FIRST}.json").exists(),
                    reason="the archives are not on this machine")
@pytest.mark.archive
class TestTheArchive:
    def jobs(self):
        return ff.load_job(ff.JOB_FIRST, ff.FIRST_ARCHIVE), ff.load_job(ff.JOB_FINAL, ff.ARCHIVE)

    def test_the_archive_passes_its_checks(self):
        assert ff.checks(*self.jobs()) == []

    def test_the_current_configuration_reads_as_the_report_has_it(self):
        _, final = self.jobs()
        current = ff.axis_overrides(final["spec"]["base"])
        m = ff.metrics(*ff.sessions_of(final, current))
        assert current == CURRENT
        assert (round(m["profit"]), round(m["sharpe"], 2), m["round_trips"], m["sessions"]) == (
            4941, 2.84, 41, 50)
        assert round(m["max_drawdown"]) == 1639
        assert tuning.bests(final)["profit"]["overrides"] == {"ff_entry_quantile": 0.96,
                                                              "ff_stop_k": 1.0}
