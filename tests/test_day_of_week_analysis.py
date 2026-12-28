"""Custom analysis "Profit by day of week" (2026-12-27): its weekday averages,
the shuffle that says how far to trust a gap, and what it refuses to save, on
synthetic sessions."""

from dataclasses import asdict
from datetime import date, timedelta

import pandas as pd
import pytest

from agent_stonks.apple_trader import AppleTraderConfig
from ml_lab import ml_summary, tuning
from simlab import analyses
from simlab.analyses import day_of_week as dw

MONDAY = date(2026, 9, 21)


def series(ticker="AMD", model="highlow", weeks=12, made=lambda week, weekday: 10.0, **extra):
    """A pair with a session every weekday, `made` a function of its place."""
    return ml_summary.BaseSeries(
        model_key=model, ticker=ticker, signature="", skip_events=(), starting_cash=100_000.0,
        source=ml_summary.FROM_BASE,
        daily={(MONDAY + timedelta(weeks=w, days=d)).isoformat(): float(made(w, d))
               for w in range(weeks) for d in range(5)},
        **extra,
    )


def noisy(week, weekday):
    return ((week * 7 + weekday * 3) % 11 - 5) * 100.0


def test_a_session_the_configuration_sits_out_is_flat():
    s = series(left_out={MONDAY.isoformat(): ("cpi",)}, weeks=2)
    assert dw.averages(dw.frame_of([s])) == [5.0, 10.0, 10.0, 10.0, 10.0]


def test_an_instrument_is_the_mean_of_its_models_and_all_of_them_weigh_alike():
    frame = dw.frame_of([
        series(made=lambda w, d: 100.0), series(model="next2h", made=lambda w, d: 300.0),
        series("MU", made=lambda w, d: 50.0 * d),
    ])
    instruments = dw.by_instrument(frame)
    assert dw.averages(instruments[instruments.ticker == "AMD"]) == [200.0] * 5
    assert dw.averages(dw.everything(instruments)) == [100.0, 125.0, 150.0, 175.0, 200.0]
    assert dw.order(instruments) == ["AMD", "MU"]
    assert dw.pairs_in_order(frame, ["AMD", "MU"]) == [
        ("AMD", "next2h"), ("AMD", "highlow"), ("MU", "highlow")]


def test_a_missing_weekday_has_no_average():
    frame = dw.frame_of([series(weeks=1)])
    assert pd.isna(dw.averages(frame[frame.weekday != 2])[2])


class TestChance:
    def test_a_weekday_that_always_pays_is_not_chance(self):
        frame = dw.frame_of([series(made=lambda w, d: noisy(w, d) + (2000.0 if d == 3 else 0.0))])
        gap, by_chance = dw.chance(frame, shuffles=2000)
        assert gap > 1500 and by_chance < 1.0

    def test_a_good_week_is_not_a_weekday(self):
        # All of the money in one week: every weekday made the same.
        frame = dw.frame_of([series(made=lambda w, d: 5000.0 if w == 4 else 0.0)])
        assert dw.chance(frame, shuffles=200) == (0.0, 100.0)

    def test_the_same_sessions_give_the_same_answer_in_any_order(self):
        frame = dw.frame_of([series(made=noisy)])
        assert dw.chance(frame, shuffles=500) == dw.chance(frame, shuffles=500)
        assert dw.chance(frame.iloc[::-1], shuffles=500)[0] == dw.chance(frame, shuffles=500)[0]


def test_the_reading_names_the_best_day_and_its_halves():
    def made(week, weekday):
        if weekday == 0:
            return -50.0
        if weekday == 1:
            return 1300.0 if week == 0 else 100.0
        return 150.0 if weekday == 4 and week >= 6 else 0.0

    read = dw.reading(dw.frame_of([series(made=made)]))
    assert (read["best"], read["worst"]) == (1, 0)
    assert read["means"][1] == 200.0 and read["without_top"] == 100.0
    assert (read["first"], read["second"]) == (1, 4)


def test_the_summary_claims_only_what_passed(monkeypatch):
    base = {"means": [100.0, -40.0, -2.0, 50.0, 60.0], "best": 0, "worst": 1, "gap": 140.0,
            "without_top": 80.0, "first": 0, "second": 0, "sessions": 60}
    plain = dw.summary({"AMD": {**base, "chance": 30.0}, "MU": {**base, "chance": 60.0}},
                       {**base, "chance": 50.0})
    assert "Monday is the best weekday for every instrument" in plain
    assert "Too few sessions" in plain and "nearest is AMD (30%)" in plain
    assert "AMD on Tuesdays (−\\$40 a session)" in plain and "Wednesdays" not in plain
    passed = dw.summary({"AMD": {**base, "chance": 2.0}, "MU": {**base, "best": 3, "chance": 60.0}},
                        {**base, "chance": 50.0})
    assert "Too few sessions" not in passed and "worst weekday of AMD." in passed
    assert "Monday for AMD; Thursday for MU" in passed
    assert "$" not in plain.replace("\\$", "")  # two bare ones read as a formula


class TestChecks:
    def test_whole_and_agreeing_series_pass(self):
        found = [series(), series(model="next2h", made=noisy)]
        assert dw.checks(found, {}, [], []) == []

    def test_models_on_different_sessions_are_refused(self):
        assert dw.checks([series(), series(model="next2h", weeks=11)], {}, [], []) == [
            "AMD's models do not cover the same sessions"]

    def test_a_configuration_not_replayed_everywhere_is_refused(self):
        missing = [{"config": AppleTraderConfig(model_key="highlow", ticker="AMD"),
                    "datasets": [{"name": "week_x"}]}]
        assert "press Replay" in dw.checks([series()], {}, missing, [])[0]

    @pytest.mark.parametrize("run_profit, refused", [(1005.0, False), (1100.0, True)])
    def test_a_simlab_run_that_made_something_else_is_refused(self, run_profit, refused):
        compared = [{"run": "r", "day": MONDAY.isoformat(), "run_profit": run_profit,
                     "profit": 1000.0}]
        assert bool(dw.checks([series()], {}, [], compared)) is refused


def test_only_runs_of_the_current_configuration_are_compared():
    config = tuning.make_config(asdict(AppleTraderConfig(model_key="highlow", ticker="AMD")), {})
    day = MONDAY.isoformat()

    def run(run_id, **changed):
        return {"run_id": run_id, "decisions": [], "agent_log": [], "config_summary": {
            "personality": tuning.APPLE_TRADER_KEY, "days": [day, "2027-01-04"],
            "rule_config": {**asdict(config), **changed}}}

    runs = [run("same"), run("other", buy_k=config.buy_k + 0.1),
            {**run("cut"), "interrupted": True}, {"run_id": "llm", "config_summary": {}}]
    found = dw.run_gaps([series()], {("highlow", "AMD"): (config, "")}, runs)
    assert found == [{"run": "same", "pair": ("highlow", "AMD"), "day": day,
                      "run_profit": 0.0, "profit": 10.0}]


def test_the_record_is_one_the_tab_can_draw(tmp_path, monkeypatch):
    monkeypatch.setattr(analyses, "ANALYSES_DIR", tmp_path)
    monkeypatch.setattr(dw, "SHUFFLES", 50)
    found = [series(made=noisy), series(model="next2h", made=noisy),
             series("MU", weeks=10, no_forecast={MONDAY.isoformat()})]
    analyses.save(dw.build(found, [], ["AAPL Next2h"]))
    record = analyses.get(dw.ANALYSIS_ID)
    kinds = [b["kind"] for b in record["blocks"]]
    assert kinds == ["figure"] * 3 + ["table"] * 2 + ["text"]
    assert record["about"].startswith("2 instruments · 3 current configurations")
    heat = record["blocks"][0]["figure"]["data"][0]
    assert set(heat["y"]) == {"AMD", "MU", dw.EVERYTHING} and heat["y"][-1] == dw.EVERYTHING
    assert "50 sessions" in record["blocks"][-1]["text"]
