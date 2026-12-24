"""Custom analysis "HighLow2 + GoodMoments strategy" (2026-12-20): the
removed hybrid's report, built from its archived tuning jobs without a
replay. Synthetic jobs pin the sums and the checks; the archive itself, when
present, pins the numbers the record was saved with."""

import json
import math
import re
import statistics

import pytest

from ml_lab import tuning
from simlab import analyses
from simlab.analyses import highlow2_goodmoments as hg

WEEK_1 = ["2026-09-21", "2026-09-22"]
WEEK_2 = ["2026-10-05", "2026-10-06"]  # a week apart: the gap the figure marks
DAYS = WEEK_1 + WEEK_2
CURRENT = {"gm_enter": 0.04, "buy_k": 0.8, "gm_take_k": 0.3, "gm_stop_k": 0.5}
OTHER = {**CURRENT, "gm_enter": 0.02}
START = {**CURRENT, "gm_enter": 0.08, "buy_k": 0.85}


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
        "day_counts": counts, "error": None,
    }


def job(job_id, profits, rule, start_profits=(0, 0, 0, 0)):
    """A two-week job over the two-cell grid: `profits` maps an enter value
    to its four session profits."""
    datasets = [{"name": "w1", "days": WEEK_1, "feed": "live", "symbols": ["AAPL"]},
                {"name": "w2", "days": WEEK_2, "feed": "live", "symbols": ["AAPL"]}]
    cells, baseline = {}, {}
    for ds in datasets:
        idx = [DAYS.index(d) for d in ds["days"]]
        cells[ds["name"]] = [
            cell({**CURRENT, "gm_enter": e}, {DAYS[i]: p[i] for i in idx})
            for e, p in sorted(profits.items())
        ]
        baseline[ds["name"]] = cell({}, {DAYS[i]: start_profits[i] for i in idx})
    best = max(profits, key=lambda e: sum(profits[e]))
    return {
        "job_id": job_id, "created_at": "2026-10-28T19:18:24+00:00",
        "finished_at": "2026-12-12T06:30:06+00:00", "status": "finished",
        "spec": {
            "base": {"model_key": hg.MODEL_KEY, "ticker": "AAPL", **START,
                     "no_buy_down_negative_gamma": rule},
            "axes": [{"name": "gm_enter", "values": [0.02, 0.04]},
                     {"name": "buy_k", "values": [0.8]}, {"name": "gm_take_k", "values": [0.3]},
                     {"name": "gm_stop_k", "values": [0.5]}],
            "datasets": datasets, "starting_cash": 100000.0, "min_traded_share": 0.0,
        },
        "cells": cells, "baseline": baseline,
        "best": {"overrides": {**CURRENT, "gm_enter": best}, "profit": sum(profits[best])},
    }


@pytest.fixture()
def jobs():
    job_a = job("a", {0.04: [100, -300, 0, 250], 0.02: [50, 50, -20, 0]}, None)
    job_b = job("b", {0.04: [100, 0, 0, 250], 0.02: [10, 0, 0, 5]}, True)
    base = {"config": {"model_key": hg.MODEL_KEY, "ticker": "AAPL", **CURRENT,
                       "no_buy_down_negative_gamma": True},
            "set_at": "2026-11-08T03:30:57+00:00"}
    return job_a, job_b, base


@pytest.fixture()
def bases_dir(tmp_path):
    for i, key in enumerate(hg.COMPARE):
        daily = {d: 10.0 * (i + 1) * (1 if n % 2 else -1) for n, d in enumerate(DAYS)}
        record = {"config": {}, "starting_cash": 100000.0, "datasets": {
            "w": {"days": DAYS, "feed": "live", "replayed_at": "2026-12-13T01:00:00+00:00",
                  "cell": cell({}, {**daily, "2026-12-14": 999.0})},
        }}
        (tmp_path / f"{key}_AAPL.json").write_text(json.dumps(record))
    return tmp_path


class TestNumbers:
    def test_a_configuration_is_summed_session_by_session(self):
        daily = {"2026-09-21": 100.0, "2026-09-22": -300.0, "2026-09-23": 0.0,
                 "2026-09-24": 250.0}
        counts = {"2026-09-21": {"round_trips": 2, "wins": 2},
                  "2026-09-22": {"round_trips": 1, "wins": 0},
                  "2026-09-24": {"round_trips": 1, "wins": 1},
                  "2026-12-01": {"round_trips": 9, "wins": 9}}  # not one of its sessions
        m = hg.metrics(daily, counts)
        assert (m["profit"], m["round_trips"], m["wins"], m["win_rate"]) == (50.0, 4, 3, 75.0)
        assert (m["days_traded"], m["days_up"], m["days_down"]) == (3, 2, 1)
        assert (m["best_day"], m["worst_day"], m["max_drawdown"]) == (250.0, -300.0, 300.0)
        std = statistics.stdev(daily.values())
        assert m["sharpe"] == pytest.approx(12.5 / std * math.sqrt(tuning.TRADING_DAYS))

    def test_the_largest_drawdown_names_its_high_and_its_low(self):
        daily = {"d1": 100.0, "d2": -50.0, "d3": 200.0, "d4": -120.0, "d5": -100.0, "d6": 30.0}
        assert hg.largest_drawdown(daily) == (220.0, "d3", "d5")

    def test_a_job_cell_reads_as_ml_lab_sums_it(self, jobs):
        job_a, _, _ = jobs
        daily, counts = hg.sessions_of(job_a, CURRENT)
        assert daily == dict(zip(DAYS, [100, -300, 0, 250]))
        assert hg.mismatches(job_a, CURRENT) == [] and hg.mismatches(job_a, None) == []

    def test_a_session_in_two_datasets_is_refused(self, jobs):
        job_a, _, _ = jobs
        job_a["spec"]["datasets"][1]["days"] = WEEK_1
        job_a["cells"]["w2"] = [cell(c["overrides"], {WEEK_1[0]: 1.0}) for c in job_a["cells"]["w2"]]
        with pytest.raises(ValueError, match="in two datasets"):
            hg.sessions_of(job_a, CURRENT)

    def test_a_comparison_replay_has_to_cover_every_session(self, bases_dir):
        daily, _, when = hg.sessions_of_base(bases_dir / "goodmoments_AAPL.json", DAYS, "live")
        assert sorted(daily) == DAYS and when == ["2026-12-13"]  # the day outside is left out
        with pytest.raises(ValueError, match="no live replay of 1 sessions"):
            hg.sessions_of_base(bases_dir / "goodmoments_AAPL.json", DAYS + ["2026-10-07"], "live")
        with pytest.raises(ValueError, match="no iex replay"):
            hg.sessions_of_base(bases_dir / "goodmoments_AAPL.json", DAYS, "iex")

    def test_the_gap_is_the_weekdays_between_two_sessions_a_week_apart(self):
        assert hg._gap(DAYS) == ("2026-09-23", "2026-10-02")
        assert hg._gap(["2026-09-18", "2026-09-21"]) is None  # a weekend


class TestChecks:
    def test_consistent_jobs_pass(self, jobs):
        assert hg.checks(*jobs) == []

    def test_a_base_off_the_grid_is_caught(self, jobs):
        job_a, job_b, base = jobs
        base["config"]["buy_k"] = 0.75
        assert any("no cell at the base" in w for w in hg.checks(job_a, job_b, base))

    def test_job_b_without_the_rule_is_caught(self, jobs):
        job_a, job_b, base = jobs
        job_b["spec"]["base"]["no_buy_down_negative_gamma"] = False
        assert any("not swept with the negative-gamma rule" in w
                   for w in hg.checks(job_a, job_b, base))

    def test_jobs_on_different_sessions_are_caught(self, jobs):
        job_a, job_b, base = jobs
        job_b["spec"]["datasets"][1]["days"] = ["2026-10-05", "2026-10-07"]
        assert "the two jobs do not cover the same sessions" in hg.checks(job_a, job_b, base)

    def test_a_cell_that_no_longer_sums_to_its_total_is_caught(self, jobs):
        job_a, job_b, base = jobs
        job_b["cells"]["w1"][1]["daily"]["2026-09-21"] = 175.0  # the 0.04 cell
        assert any("profit" in w for w in hg.checks(job_a, job_b, base))


class TestRecord:
    def test_it_saves_and_reads_back(self, jobs, bases_dir, tmp_path, monkeypatch):
        monkeypatch.setattr(analyses, "ANALYSES_DIR", tmp_path / "analyses")
        analyses.save(hg.build(*jobs, bases_dir=bases_dir))
        back = analyses.get(hg.ANALYSIS_ID)
        assert back["name"] == hg.NAME
        assert [b["title"] for b in back["blocks"]] == [
            "How it traded", "Tuning jobs", "Tuning grid",
            "Job A: profit of every entry × buy distance at take 0.3 / stop 0.5 (\\$ thousands)",
            "Metrics (AAPL, 4 sessions)", "Daily simulated profit and loss, current configuration",
            "Every session, current configuration", "Sources and caveats"]
        metrics = back["blocks"][4]
        first = dict(zip(metrics["columns"], metrics["rows"][0]))
        assert first["Profit ($)"] == 350 and first["Round trips"] == 2

    def test_every_dollar_sign_in_markdown_is_escaped(self, jobs, bases_dir):
        record = hg.build(*jobs, bases_dir=bases_dir)
        texts = [record["summary"]] + [
            t for b in record["blocks"] for t in (b.get("title", ""), b.get("caption", ""),
                                                   b.get("text", ""))]
        assert all(not re.search(r"(?<!\\)\$", t) for t in texts)

    def test_untraded_sessions_have_no_profit_in_the_session_table(self, jobs, bases_dir):
        table = hg.build(*jobs, bases_dir=bases_dir)["blocks"][6]
        rows = [dict(zip(table["columns"], r)) for r in table["rows"]]
        assert [r["Profit ($)"] for r in rows] == [100, None, None, 250]
        assert [r["Running total ($)"] for r in rows] == [100, 100, 100, 350]
        assert [r["Without the rule ($)"] for r in rows] == [100, -300, None, 250]


@pytest.mark.skipif(not (hg.ARCHIVE / "tuning" / f"{hg.JOB_A}.json").exists(),
                    reason="the 2026-12-20 archive is not on this machine")
@pytest.mark.archive
class TestTheArchive:
    def test_the_archive_passes_its_checks(self):
        job_a, job_b, base = hg.load_job(hg.JOB_A), hg.load_job(hg.JOB_B), hg.load_base()
        assert hg.checks(job_a, job_b, base) == []

    def test_the_current_configuration_reads_as_the_report_has_it(self):
        job_b = hg.load_job(hg.JOB_B)
        current = hg.axis_overrides(hg.load_base()["config"])
        m = hg.metrics(*hg.sessions_of(job_b, current))
        assert current == CURRENT
        assert (round(m["profit"]), round(m["sharpe"], 2), m["round_trips"], m["sessions"]) == (
            4503, 3.33, 36, 50)
        assert round(m["max_drawdown"]) == 2329
        assert hg.largest_drawdown(hg.sessions_of(job_b, current)[0])[1:] == (
            "2026-10-27", "2026-11-05")
