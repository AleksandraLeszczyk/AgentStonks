"""ML Lab's Insights tab's arithmetic (`ml_lab.ml_summary`): one base series per
pair read off the tuning jobs, the week/month windows, and event days set
against a pair's normal days."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, replace

import pytest

from agent_stonks import base_configs, event_days, orchestra
from agent_stonks.apple_trader import AppleTraderConfig
from ml_lab import ml_summary as ms
from ml_lab import ranking_cache
from ml_lab import tuning as tu
from simlab.data import Dataset


def baseline(daily: dict, sat_out=(), no_forecast=()) -> dict:
    profits = list(daily.values())
    return {
        "overrides": {}, "profit": sum(profits), "return_pct": 0.0, "trades": 1, "sells": 1,
        "days": len(profits), "days_traded": len(profits), "days_up": 0, "days_down": 0,
        "worst_day": min(profits), "best_day": max(profits), "daily": dict(daily),
        "no_forecast_days": list(no_forecast), "sat_out_days": list(sat_out), "error": None,
    }


def job(job_id: str, daily: dict, ticker="AMD", model="highlow", created="2026-10-20T10:00",
        skip=(), grid=None, buy_k=None, **cell) -> dict:
    """A finished job whose base replayed `daily` on one dataset, and each
    `grid` buy_k its own `daily`."""
    base = asdict(AppleTraderConfig(
        ticker=ticker, model_key=model, skip_events=tuple(skip),
        **({} if buy_k is None else {"buy_k": buy_k}),
    ))
    return {
        "job_id": job_id, "status": tu.FINISHED, "created_at": created,
        "spec": {
            "base": base, "axes": [{"name": "buy_k", "values": [0.5]}],
            "datasets": [{"name": "w", "days": sorted(daily), "feed": "live", "symbols": [ticker]}],
            "starting_cash": 100_000.0,
        },
        "baseline": {"w": baseline(daily, **cell)},
        "cells": {"w": [
            {**baseline(days), "overrides": {"buy_k": buy_k}}
            for buy_k, days in (grid or {}).items()
        ]},
    }


def stored(buy_k: float, ticker="AMD", set_at="2026-10-25T10:00") -> dict:
    """`bases` holding the pair's base at `buy_k`, as `stored_bases` decodes one."""
    record = asdict(AppleTraderConfig(
        ticker=ticker, model_key="highlow", buy_k=buy_k, skip_events=()
    ))
    config = tu.make_config(record, {})
    return {(config.model_key, config.ticker): (config, set_at)}


WEEK1 = {"2026-10-05": 100.0, "2026-10-06": -50.0, "2026-10-07": 0.0}
WEEK2 = {"2026-10-12": 300.0, "2026-10-13": 100.0, "2026-10-14": -200.0}


class TestBaseSeries:
    """Without a stored base, a pair is read from one job's own base."""

    def test_a_pair_is_read_from_the_job_reaching_its_latest_session(self):
        old_but_longer = job("a", {**WEEK1, **WEEK2}, created="2026-10-01T00:00")
        newer_but_shorter = job("b", WEEK1, created="2026-10-20T00:00")
        [series] = ms.base_series([newer_but_shorter, old_but_longer], bases={})
        assert series.job_ids == ["a"] and series.source == ms.FROM_JOB
        assert series.last_day == "2026-10-14"

    def test_on_a_tie_the_newest_job_wins_and_pairs_stay_apart(self):
        found = ms.base_series([
            job("old", WEEK1, created="2026-10-01T00:00"),
            job("new", WEEK1, created="2026-10-02T00:00"),
            job("mu", WEEK1, ticker="MU"),
        ], bases={})
        assert [(s.ticker, s.job_ids) for s in found] == [("AMD", ["new"]), ("MU", ["mu"])]

    def test_derived_grids_and_unscored_bases_are_skipped(self):
        derived = {**job("d", WEEK1), "status": tu.DERIVED}
        broken = job("x", WEEK1)
        broken["baseline"]["w"]["error"] = "boom"
        assert ms.base_series([derived, broken], bases={}) == []


class TestStoredBase:
    """With a stored base, a pair is read from that configuration's replays."""

    def test_a_square_of_a_grid_is_the_bases_replay(self):
        jobs = [job("a", WEEK1, grid={0.5: {"2026-10-05": 7.0}})]
        [series] = ms.base_series(jobs, bases=stored(0.5))
        assert series.source == ms.FROM_BASE and series.base_set_at == "2026-10-25T10:00"
        assert series.daily == {"2026-10-05": 7.0} and series.signature.startswith("highlow_AMD(buy=H-0.5")

    def test_setting_another_base_reads_its_own_replays(self):
        jobs = [job("a", WEEK1, grid={0.5: {"2026-10-05": 7.0}, 0.6: {"2026-10-05": -3.0}})]
        assert ms.base_series(jobs, bases=stored(0.6))[0].daily == {"2026-10-05": -3.0}

    def test_every_job_that_replayed_it_adds_its_sessions_the_newest_winning(self):
        jobs = [
            job("old", WEEK1, created="2026-10-01T00:00",
                grid={0.5: {"2026-10-05": 1.0, "2026-10-06": 2.0}}),
            job("new", WEEK2, created="2026-10-20T00:00",
                grid={0.5: {"2026-10-06": 5.0, "2026-10-12": 9.0}}),
        ]
        [series] = ms.base_series(jobs, bases=stored(0.5))
        assert series.daily == {"2026-10-05": 1.0, "2026-10-06": 5.0, "2026-10-12": 9.0}
        assert series.job_ids == ["new", "old"]

    def test_a_base_nothing_replayed_has_no_numbers(self):
        """Never its job's starting configuration's, another strategy's: those
        ranked MU's HighLow + GoodMoments first at +708 a session when its
        base made nothing (2026-12-12, the user's report)."""
        [series] = ms.base_series([job("a", WEEK1)], bases=stored(0.55))
        assert series.source == ms.NOT_REPLAYED and series.daily == {}
        assert series.base_set_at == "2026-10-25T10:00" and series.tuned
        assert series.job_ids == ["a"]
        assert ms.pair_metrics(series, ("2026-10-01", "2026-10-31")) is None

    def test_a_base_whose_jobs_are_gone_is_still_a_pair(self):
        [series] = ms.base_series([], bases=stored(0.55))
        assert series.source == ms.NOT_REPLAYED and series.job_ids == []

    def test_the_job_named_is_the_one_the_base_was_picked_from(self):
        # Both built at another buy level: a level left unset reads the stored base.
        kept = job("a", WEEK1, created="2026-10-01T00:00", buy_k=0.6)
        jobs = [job("b", WEEK1, created="2026-10-20T00:00", buy_k=0.6),
                {**kept, "merged": [{"job_id": "gone"}]}]
        base = AppleTraderConfig(ticker="AMD", model_key="highlow", buy_k=0.55, skip_events=())
        base_configs.set_base(asdict(base), source={"job_id": "gone"})
        assert ms.base_series(jobs, bases=stored(0.55))[0].job_ids == ["a"]
        base_configs.set_base(asdict(base))
        assert ms.base_series(jobs, bases=stored(0.55))[0].job_ids == ["b"]

    def test_a_failed_forecast_never_hides_a_session_that_had_one(self):
        jobs = [
            job("old", WEEK1, created="2026-10-01T00:00", buy_k=0.5),
            job("new", {**WEEK1, "2026-10-05": 0.0}, created="2026-10-20T00:00", buy_k=0.5,
                no_forecast=["2026-10-05"]),
        ]
        [series] = ms.base_series(jobs, bases=stored(0.5))
        assert series.daily == WEEK1 and series.no_forecast == set()


def dataset(*symbols: str) -> Dataset:
    return Dataset(name="w", symbols=list(symbols), start="2026-10-05", end="2026-10-09")


class TestUntunedPairs:
    """Every pair the app can trade that no job has scored a replay of."""

    PAIRS = [("highlow", "AMD"), ("highlow", "MU"), ("highlow2", "AAPL"), ("highlow2", "NVDA")]

    def untuned(self, jobs, datasets=(), bases=None):
        series = ms.base_series(jobs, bases=bases or {})
        return ms.untuned_pairs(series, jobs, list(datasets), pairs=self.PAIRS)

    def test_a_pair_with_its_base_replayed_is_tuned(self):
        found = self.untuned([job("a", WEEK1, grid={0.5: WEEK1})], bases=stored(0.5))
        assert [(p["ticker"], p["model_key"]) for p in found] == [
            ("AAPL", "highlow2"), ("MU", "highlow"), ("NVDA", "highlow2")
        ]
        assert all(p["status"] == ms.NO_JOB and p["job_ids"] == [] for p in found)

    def test_a_tuned_pair_with_no_base_set_is_listed(self):
        amd = next(p for p in self.untuned([job("a", WEEK1)]) if p["ticker"] == "AMD")
        assert (amd["status"], amd["job_ids"]) == (ms.NO_BASE, ["a"])

    def test_a_base_set_but_never_replayed_is_a_base(self):
        found = self.untuned([job("a", WEEK1)], bases=stored(0.55))
        assert "AMD" not in {p["ticker"] for p in found}

    def test_why_a_pair_with_jobs_is_still_untuned(self):
        running = {**job("r", WEEK1, ticker="MU"), "status": tu.RUNNING}
        running["baseline"] = {}
        failed = job("f", WEEK1, ticker="AAPL", model="highlow2", created="2026-10-01T00:00")
        failed["status"] = tu.FAILED
        failed["baseline"]["w"]["error"] = "boom"
        stopped = {**job("s", WEEK1, ticker="AAPL", model="highlow2"), "status": tu.FAILED}
        stopped["baseline"] = {}
        found = {(p["ticker"], p["model_key"]): p for p in self.untuned([running, failed, stopped])}
        assert found[("MU", "highlow")]["status"] == ms.JOB_RUNNING
        assert found[("AAPL", "highlow2")]["status"] == ms.NOT_SCORED
        assert found[("AAPL", "highlow2")]["job_ids"] == ["s", "f"]

    def test_a_running_job_that_scored_its_base_has_tuned_the_pair(self):
        running = {**job("r", WEEK1, ticker="MU"), "status": tu.RUNNING}
        mu = next(p for p in self.untuned([running]) if p["ticker"] == "MU")
        assert mu["status"] == ms.NO_BASE

    def test_how_many_datasets_carry_the_instrument(self):
        found = self.untuned([], datasets=[dataset("AMD", "MU"), dataset("mu", "GOOGL")])
        assert {(p["ticker"], p["datasets"]) for p in found} == {
            ("AMD", 1), ("MU", 2), ("AAPL", 0), ("NVDA", 0)
        }

    def test_the_registry_by_default(self):
        from agent_stonks import apple_models

        pairs = ms.registry_pairs()
        assert ("highlow", apple_models.DEFAULT_TICKER) in pairs
        assert all(t in apple_models.MODELS[k].tickers for k, t in pairs)


class TestWindows:
    def test_a_week_counts_back_from_the_latest_session_of_any_pair(self):
        series = ms.base_series(
            [job("a", {**WEEK1, **WEEK2}), job("m", WEEK1, ticker="MU")], bases={}
        )
        assert ms.window(series, ms.WEEK) == ("2026-10-08", "2026-10-14")
        assert ms.window(series, ms.ALL) == ("2026-10-05", "2026-10-14")
        mu = next(s for s in series if s.ticker == "MU")
        assert ms.pair_metrics(mu, ms.window(series, ms.WEEK)) is None

    def test_every_session_counts_traded_or_not(self):
        [series] = ms.base_series([job("a", {**WEEK1, **WEEK2})], bases={})
        week = ms.pair_metrics(series, ms.window([series], ms.WEEK))
        assert (week["sessions"], week["profit"], week["per_session"]) == (3, 200.0, 66.67)
        assert (week["days_up"], week["days_down"]) == (2, 1)
        assert week["return_pct"] == pytest.approx(0.0667)
        assert week["session_std"] == pytest.approx(251.66, abs=0.005)  # 300, 100, -200
        assert week["sharpe"] == pytest.approx(200.0 / 3 / 251.661 * 252 ** 0.5, abs=0.005)
        whole = ms.pair_metrics(series, ms.window([series], ms.ALL))
        assert whole["sessions"] == 6 and whole["worst_day"] == -200.0

    def test_a_model_is_the_mean_of_its_instruments(self):
        """Profit a session, its spread and the window's profit alike: per
        instrument, the spread over the instruments that have one."""
        rows = [
            {"model_key": "highlow", "ticker": "AMD", "per_session": 100.0, "profit": 500.0,
             "session_std": 300.0, "sharpe": 5.0},
            {"model_key": "highlow", "ticker": "MU", "per_session": -20.0, "profit": -100.0,
             "session_std": 100.0, "sharpe": -3.0},
            {"model_key": "goodmoments", "ticker": "AAPL", "per_session": 50.0, "profit": 250.0,
             "session_std": None, "sharpe": None},
        ]
        best, second = ms.model_metrics(rows)
        assert (best["model_key"], best["per_session"], best["profit"]) == ("goodmoments", 50.0, 250.0)
        assert best["session_std"] is None and best["sharpe"] is None
        assert (second["per_session"], second["profit"], second["in_profit"]) == (40.0, 200.0, 1)
        assert (second["session_std"], second["sharpe"]) == (200.0, 1.0)
        assert (second["best"], second["worst"]) == ("AMD", "MU")

    def test_each_instruments_best_is_the_model_with_the_most_a_session(self):
        rows = [
            {"model_key": model, "ticker": ticker, "per_session": per_session}
            for model, ticker, per_session in (
                ("highlow", "AAPL", 40.0), ("goodmoments", "AAPL", 90.0),
                ("highlow2", "AAPL", -10.0), ("highlow", "MU", 120.0),
            )
        ]
        assert ms.best_per_instrument(rows) == [rows[3], rows[1]]

    def test_weeks_start_on_monday(self):
        [series] = ms.base_series([job("a", {**WEEK1, **WEEK2})], bases={})
        weeks = ms.weekly([series], ms.window([series], ms.ALL))
        assert [(w["week"], w["per_session"]) for w in weeks] == [
            ("2026-10-05", 16.67), ("2026-10-12", 66.67)
        ]


def counts(**buys: int) -> dict:
    """A replay's `day_counts`, buys by day ("d05" = 2026-10-05)."""
    return {f"2026-10-{day[1:]}": {"buys": n, "sells": n, "round_trips": 1, "wins": 1}
            for day, n in buys.items()}


class TestTradesPerSession:
    """Buy fills a session (`pair_metrics`' trades_per_session), every session
    counted, traded or not, like the profit a session."""

    def test_a_replays_own_counts_session_by_session(self):
        counted = job("a", {**WEEK1, **WEEK2})
        counted["baseline"]["w"]["day_counts"] = counts(d05=2, d12=3, d13=1)
        [s] = ms.base_series([counted], bases={})
        assert ms.pair_metrics(s, ms.window([s], ms.WEEK))["trades_per_session"] == 1.33
        assert ms.pair_metrics(s, ms.window([s], ms.ALL))["trades_per_session"] == 1.0

    def test_an_older_replays_total_is_shared_over_the_sessions_it_traded(self):
        """Exact over its whole dataset; a window cutting it gets each traded
        session's share."""
        old = job("a", WEEK1)
        old["baseline"]["w"].update(trades=4, days_traded=2)  # 10-07 made nothing
        [s] = ms.base_series([old], bases={})
        assert s.buys == {"2026-10-05": 2.0, "2026-10-06": 2.0, "2026-10-07": 0.0}
        assert ms.pair_metrics(s, ms.window([s], ms.ALL))["trades_per_session"] == 1.33
        assert ms.pair_metrics(s, ("2026-10-06", "2026-10-07"))["trades_per_session"] == 1.0

    def test_with_traded_sessions_it_cannot_tell_apart_every_session_shares(self):
        old = job("a", WEEK1)
        old["baseline"]["w"].update(trades=6, days_traded=3)  # 3 traded, 2 made money
        [s] = ms.base_series([old], bases={})
        assert set(s.buys.values()) == {2.0}

    def test_a_newer_replay_brings_its_counts(self):
        old = job("old", WEEK1, created="2026-10-01T00:00", grid={0.5: {**WEEK1, **WEEK2}})
        new = job("new", WEEK2, created="2026-10-20T00:00", grid={0.5: WEEK2})
        new["cells"]["w"][0]["day_counts"] = counts(d12=5)
        [s] = ms.base_series([old, new], bases=stored(0.5))
        assert s.buys["2026-10-12"] == 5.0 and s.buys["2026-10-13"] == 0.0
        assert s.buys["2026-10-05"] == pytest.approx(1 / 6)  # the old one's buy, shared

    def test_a_session_with_no_count_leaves_the_rate_unknown(self):
        unknown = job("a", WEEK1)
        unknown["baseline"]["w"]["trades"] = None
        [s] = ms.base_series([unknown], bases={})
        assert ms.pair_metrics(s, ms.window([s], ms.ALL))["trades_per_session"] is None


class TestPickSeries:
    """The pairs the instrument and model filters leave (2026-12-12)."""

    def series(self) -> list:
        return ms.base_series([
            job("a", WEEK2, ticker="AMD"),  # 200 over the week
            job("b", {d: 2 * p for d, p in WEEK2.items()}, ticker="AMD", model="goodmoments"),
            job("c", WEEK2, ticker="MU"),
            job("d", {**WEEK1, "2026-10-12": -10.0}, ticker="MU", model="goodmoments"),
            job("e", WEEK1, ticker="TMO"),
        ], bases={})

    def pairs(self, *args, span=("2026-10-08", "2026-10-14"), **kwargs) -> list:
        return [
            (s.ticker, s.model_key) for s in ms.pick_series(self.series(), span, *args, **kwargs)
        ]

    def test_nothing_picked_is_every_pair(self):
        assert self.pairs() == [(s.ticker, s.model_key) for s in self.series()]

    def test_any_number_of_instruments_on_every_model(self):
        assert self.pairs(["TMO"]) == [("TMO", "highlow")]
        assert self.pairs(["TMO", "MU"]) == [
            ("MU", "goodmoments"), ("MU", "highlow"), ("TMO", "highlow"),
        ]

    def test_one_model_on_the_instruments_picked(self):
        assert self.pairs(model="goodmoments") == [("AMD", "goodmoments"), ("MU", "goodmoments")]
        assert self.pairs(["AMD"], "goodmoments") == [("AMD", "goodmoments")]
        assert self.pairs(["TMO"], "goodmoments") == []

    def test_the_best_of_each_instrument_in_the_window(self):
        """TMO was not replayed in it, so nothing is its best there."""
        assert self.pairs(model=ms.BEST_MODEL) == [("AMD", "goodmoments"), ("MU", "highlow")]
        assert self.pairs(["MU"], ms.BEST_MODEL) == [("MU", "highlow")]

    def test_tuned_pairs_are_the_ones_with_a_base_set_replayed_or_not(self):
        jobs = [job("a", WEEK2, grid={0.5: WEEK2}), job("b", WEEK2, ticker="MU"),
                job("c", WEEK2, ticker="TMO")]
        bases = {**stored(0.5), **stored(0.4, ticker="MU")}  # MU's no job replayed
        series = ms.base_series(jobs, bases)
        span = ms.window(series, ms.ALL)

        def left(tuning, *args):
            return [s.ticker for s in ms.pick_series(series, span, *args, tuning=tuning)]

        assert left(ms.TUNED) == ["AMD", "MU"] and left(ms.UNTUNED) == ["TMO"]
        assert left(ms.ANY_TUNING) == ["AMD", "MU", "TMO"]
        assert left(ms.TUNED, ["MU", "TMO"]) == ["MU"]

    def test_the_best_is_among_the_tuned_ones_when_only_they_are_shown(self):
        jobs = [job("a", WEEK2, buy_k=0.4),
                job("b", {d: 2 * p for d, p in WEEK2.items()}, model="goodmoments")]
        series = ms.base_series(jobs, stored(0.4))
        span = ms.window(series, ms.ALL)
        for tuning, best in ((ms.ANY_TUNING, "goodmoments"), (ms.TUNED, "highlow")):
            [found] = ms.pick_series(series, span, model=ms.BEST_MODEL, tuning=tuning)
            assert found.model_key == best

    def test_another_window_can_have_another_best(self):
        assert self.pairs(["MU", "TMO"], ms.BEST_MODEL, span=("2026-10-05", "2026-10-09")) == [
            ("MU", "goodmoments"), ("TMO", "highlow"),
        ]


def _summary_tab() -> None:
    from ml_lab import app as ml_app

    ml_app.render_insights_tab()


class TestSummaryFilters:
    """The filters under the window's, on the whole tab (ml_lab/app.py): AMD on
    HighLow is tuned, its base replayed by its job; AMD on GoodMoments and MU
    are replayed with no base set; TMO has no job."""

    PAIRS = [("highlow", "AMD"), ("highlow", "MU"), ("highlow", "TMO"), ("goodmoments", "AMD")]

    @pytest.fixture
    def app(self, opened):
        """The tab on every pair, tuned or not."""
        opened.segmented_control[2].set_value(ms.ANY_TUNING)
        return self.run(opened)

    @pytest.fixture
    def opened(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        from ml_lab import app as ml_app

        jobs = [
            job("a", WEEK2, ticker="AMD", buy_k=0.4),
            job("b", {d: 2 * p for d, p in WEEK2.items()}, ticker="AMD", model="goodmoments"),
            job("c", WEEK2, ticker="MU"),
        ]
        self.dated = []

        def events(tickers, days, **_):
            self.dated.append((tuple(tickers), len(set(days))))
            return {(t, "2026-10-14"): [ms.DayEvent(event_days.CPI, "CPI")] for t in tickers}

        monkeypatch.setattr(ml_app.sim_tuning, "list_jobs", lambda: jobs)
        monkeypatch.setattr(ml_app.sim_data, "list_datasets", lambda: [])
        monkeypatch.setattr(ms, "stored_bases", lambda: stored(0.4))
        monkeypatch.setattr(ms, "registry_pairs", lambda: self.PAIRS)
        monkeypatch.setattr(ms, "events_by_day", events)
        app = AppTest.from_function(_summary_tab, default_timeout=60)
        return self.run(app)

    @staticmethod
    def run(app):
        app.run()
        assert not app.exception, app.exception
        return app

    @staticmethod
    def table(app, column: str):
        """The table with `column`, as a frame."""
        return next(d.value for d in app.dataframe if column in d.value.columns)

    def shown(self, app) -> set:
        frame = self.table(app, "return_pct")
        return set(zip(frame["ticker"], frame["model"]))

    AMD_HL, AMD_GM = ("AMD", "HighLow model"), ("AMD", "GoodMoments model")
    MU_HL = ("MU", "HighLow model")

    def test_it_opens_on_the_tuned_pairs_of_every_instrument_and_model(self, opened):
        [picker] = opened.multiselect
        _, model, tuning = opened.segmented_control
        assert (picker.options, picker.value) == (["AMD", "MU", "TMO"], [])
        assert model.options == ["All models", "Best per instrument", "HighLow", "GoodMoments"]
        assert tuning.options == ["Only tuned models", "All models", "Untuned models"]
        assert (model.value, tuning.value) == (ms.ALL_MODELS, ms.TUNED)
        assert self.shown(opened) == {self.AMD_HL}

    def test_all_models_are_every_pair(self, app):
        assert self.shown(app) == {self.AMD_HL, self.AMD_GM, self.MU_HL}

    def test_with_nothing_tuned_to_show_it_says_what_the_filter_hides(self, opened):
        opened.multiselect[0].set_value(["MU"])
        self.run(opened)
        assert opened.info[0].value == (
            "No tuning job has replayed a current configuration on MU in this window. "
            "The Tuning filter hides 1 untuned pair."
        )

    def test_instruments_narrow_every_table(self, app):
        app.multiselect[0].set_value(["MU"])
        self.run(app)
        assert self.shown(app) == {self.MU_HL}
        assert set(self.table(app, "status")["ticker"]) == {"MU"}
        assert any("Showing 1 of the 3 pairs replayed." in c.value for c in app.caption)
        app.multiselect[0].set_value(["MU", "AMD"])
        self.run(app)
        assert len(self.shown(app)) == 3

    def test_best_per_instrument_shows_each_on_its_best_model(self, app):
        app.segmented_control[1].set_value(ms.BEST_MODEL)
        self.run(app)
        assert self.shown(app) == {self.AMD_GM, self.MU_HL}

    def test_one_model_on_every_instrument(self, app):
        app.segmented_control[1].set_value("highlow")
        self.run(app)
        assert self.shown(app) == {self.AMD_HL, self.MU_HL}

    def untuned(self, app) -> "list[tuple[str, str]]":
        frame = self.table(app, "status")
        return list(zip(frame["ticker"], frame["model"]))

    def test_with_every_base_replayed_there_is_nothing_to_replay(self, app):
        assert not any("not replayed yet" in m.value for m in app.markdown)
        assert not app.warning and "Replay it" not in [b.label for b in app.button]

    def test_only_tuned_models_leaves_out_the_untuned_and_their_table(self, app):
        app.segmented_control[2].set_value(ms.TUNED)
        self.run(app)
        assert self.shown(app) == {self.AMD_HL}
        assert not any("status" in d.value.columns for d in app.dataframe)
        assert not any("Not tuned yet" in m.value for m in app.markdown)

    def test_untuned_models_are_the_table_and_the_numbers_of_those_replayed(self, app):
        assert self.untuned(app) == [self.AMD_GM, self.MU_HL, ("TMO", "HighLow model")]
        app.segmented_control[2].set_value(ms.UNTUNED)
        self.run(app)
        assert self.shown(app) == {self.AMD_GM, self.MU_HL}
        assert self.untuned(app) == [self.AMD_GM, self.MU_HL, ("TMO", "HighLow model")]

    def test_an_untuned_pair_with_no_replay_is_listed_alone(self, app):
        app.multiselect[0].set_value(["TMO"])
        app.segmented_control[2].set_value(ms.UNTUNED)
        self.run(app)
        assert self.untuned(app) == [("TMO", "HighLow model")]
        assert len(app.dataframe) == 1 and not app.info

    def test_event_days_are_dated_by_every_pair_whatever_is_shown(self, app):
        app.multiselect[0].set_value(["MU"])
        self.run(app)
        assert self.dated[0] == self.dated[-1] == (("AMD", "MU"), 3)
        assert set(self.table(app, "sigma")["ticker"]) == {"MU"}

    def test_a_choice_no_pair_answers_says_so(self, app):
        app.multiselect[0].set_value(["MU"])
        app.segmented_control[1].set_value("goodmoments")
        self.run(app)
        assert app.info[0].value == (
            "No tuning job has replayed GoodMoments's current configuration on MU in this window."
        )

    def test_set_orchestra_warns_of_the_pairs_the_filter_hides(self, app):
        from agent_stonks import orchestra_defaults

        orchestra_defaults.set_pairs(["AMD:goodmoments", "MU:highlow"])
        self.run(app)
        dropped = "would also drop AMD · GoodMoments"
        assert not any(dropped in c.value for c in app.caption)
        app.multiselect[0].set_value(["MU"])
        self.run(app)
        assert any(dropped in c.value for c in app.caption)


def _open_job() -> None:
    import streamlit as st

    from ml_lab import app as ml_app

    ml_app._ml_open_job("ml_pairs_0", st.session_state["jobs"])


class TestOpenTuningJob:
    """A click on the pairs table's Tuning jobs cell (ml_lab/app.py)."""

    def run(self, cell):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_open_job, default_timeout=60)
        app.session_state["jobs"] = [["a"], ["new", "old"]]
        app.session_state["ml_pairs_0"] = {
            "selection": {"rows": [], "columns": [], "cells": [cell]}
        }
        app.run()
        assert not app.exception, app.exception
        return app

    def test_it_opens_the_rows_newest_job_in_the_tuning_tab(self):
        from ml_lab import app as ml_app

        app = self.run((1, "jobs"))
        assert app.session_state["tune_selected_job"] == "new"
        assert app.session_state[ml_app.TAB_STATE_KEY] == ml_app.TAB_TUNING
        assert app.session_state["ml_pairs_opened"] == 1

    def test_a_click_on_another_column_opens_nothing(self):
        app = self.run((1, "ticker"))
        assert "tune_selected_job" not in app.session_state
        assert "ml_pairs_opened" not in app.session_state


def _pairs_table() -> None:
    import streamlit as st

    from ml_lab import app as ml_app

    ml_app._render_ml_pairs(st.session_state["rows"], "month")


def test_every_model_has_a_colour_of_its_own():
    """HighLow + GoodMoments, the eighth, was drawn in HighLow's until 2026-12-12."""
    from agent_stonks import apple_models
    from ml_lab import app as ml_app

    colors = [ml_app._ml_model_color(key) for key in apple_models.MODELS]
    assert len(set(colors)) == len(colors)


class TestSetOrchestra:
    """The pairs table's boxes and the Set Orchestra button under it
    (ml_lab/app.py, `orchestra_defaults`) -- on a table of each instrument's
    best model until 2026-12-12."""

    @staticmethod
    def pair(ticker: str, model: str, per_session: float = 10.0) -> dict:
        return {"ticker": ticker, "model_key": model, "per_session": per_session,
                "return_pct": 0.01, "session_std": 40.0, "sharpe": 3.97,
                "sessions": 5, "days_up": 3, "trades_per_session": 1.0,
                "best_day": 60.0, "worst_day": -40.0, "skip_events": (), "job_ids": ["j"]}

    def run(self, rows):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_pairs_table, default_timeout=60)
        app.session_state["rows"] = rows
        app.run()
        assert not app.exception, app.exception
        return app

    def test_the_boxes_open_on_orchestras_pairs_and_the_button_sets_them(self):
        from agent_stonks import orchestra as ar
        from agent_stonks import orchestra_defaults

        rows = [self.pair("AAPL", "highlow"), self.pair("AMD", "goodmoments")]
        assert "AAPL:highlow" in ar.default_pairs() and "AMD:goodmoments" not in ar.default_pairs()
        app = self.run(rows)
        app.button(key="ml_set_orchestra").click().run()
        assert orchestra_defaults.pairs() == ["AAPL:highlow"]
        assert ar.default_pairs() == ["AAPL:highlow"]
        assert "now opens on AAPL · HighLow" in app.success[0].value

    def test_the_ticks_follow_the_tables_order(self):
        """Rows are drawn by profit, not in the order they come in."""
        from agent_stonks import orchestra_defaults

        orchestra_defaults.set_pairs(["MU:highlow"])
        app = self.run([self.pair("AMD", "goodmoments", 5.0), self.pair("MU", "highlow", 1.0),
                        self.pair("AAPL", "highlow", 9.0)])
        app.button(key="ml_set_orchestra").click().run()
        assert orchestra_defaults.pairs() == ["MU:highlow"]

    def test_restore_brings_the_tuned_pairs_back(self):
        from agent_stonks import orchestra_defaults

        orchestra_defaults.set_pairs(["AMD:goodmoments"])
        app = self.run([self.pair("AMD", "goodmoments")])
        app.button(key="ml_restore_orchestra").click().run()
        assert orchestra_defaults.pairs() is None
        assert "tuned pairs again" in app.success[0].value

    def test_nothing_ticked_sets_nothing(self):
        app = self.run([self.pair("AMD", "goodmoments")])
        assert app.button(key="ml_set_orchestra").disabled


CPI_ROW = {"date": "2026-10-14", "category": event_days.CPI, "scope": "ALL", "event": "CPI"}


class TestEventsByDay:
    def test_a_market_wide_row_is_every_instruments_and_a_scoped_one_its_own(self):
        rows = [CPI_ROW, {"date": "2026-10-13", "category": "product_event", "scope": "AAPL",
                          "event": "keynote"}]
        found = ms.events_by_day(
            ["AAPL", "AMD"], ["2026-10-13", "2026-10-14"], rows=rows,
            earnings=lambda t: [], verdict=lambda t, d: None,
        )
        assert set(found) == {("AAPL", "2026-10-13"), ("AAPL", "2026-10-14"), ("AMD", "2026-10-14")}
        [keynote] = found[("AAPL", "2026-10-13")]
        assert (keynote.label, keynote.scope) == ("Product event", "AAPL")
        assert found[("AMD", "2026-10-14")][0].scope == ""

    def test_the_day_after_a_report_from_the_kept_earnings_dates(self):
        found = ms.events_by_day(
            ["INTC"], ["2026-10-22", "2026-10-23"], rows=[],
            earnings=lambda t: ["2026-10-22T16:00:00-04:00"], verdict=lambda t, d: None,
        )
        [event] = found[("INTC", "2026-10-23")]
        assert event.category == event_days.EARNINGS and event.scope == "INTC"
        assert ("INTC", "2026-10-22") not in found

    def test_a_shock_any_briefing_flagged_is_the_whole_markets(self):
        def verdict(ticker, day):
            return {"shock": "geo", "reason": "strikes"} if (ticker, day) == ("AAPL", "2026-10-13") else None

        found = ms.events_by_day(
            ["AAPL", "TMO"], ["2026-10-13"], rows=[], earnings=lambda t: [], verdict=verdict,
        )
        assert [e.category for e in found[("TMO", "2026-10-13")]] == [event_days.GEO]


class TestEventImpact:
    EVENTS = {("AMD", "2026-10-14"): [ms.DayEvent(event_days.CPI, "CPI")]}

    def test_an_event_day_is_set_against_the_pairs_normal_days(self):
        [series] = ms.base_series([job("a", {**WEEK1, **WEEK2})], bases={})
        rows, normals = ms.event_impact([series], self.EVENTS, ms.window([series], ms.ALL))
        [row] = rows
        assert normals[0]["normal_days"] == 5
        assert row["normal_mean"] == pytest.approx(90.0)
        assert row["delta"] == pytest.approx(-290.0)
        assert row["sigma"] == pytest.approx(-290.0 / normals[0]["normal_spread"])

    def test_a_session_the_base_sat_out_is_shown_but_not_counted(self):
        [series] = ms.base_series([job("a", {**WEEK1, **WEEK2}, sat_out=["2026-10-14"],
                                       no_forecast=["2026-10-06"])], bases={})
        rows, normals = ms.event_impact([series], self.EVENTS, ms.window([series], ms.ALL))
        assert rows[0]["profit"] is None and rows[0]["sat_out"]
        assert normals[0]["normal_days"] == 4  # the day without a forecast is left out too
        summary = ms.event_summaries(rows)[0]
        assert summary["rows"] == [] and len(summary["skipped"]) == 1

    def test_who_did_better_and_worse_by_instrument(self):
        series = ms.base_series([
            job("a", {**WEEK1, **WEEK2}),
            job("m", {"2026-10-12": 0.0, "2026-10-13": 0.0, "2026-10-14": 500.0}, ticker="MU"),
        ], bases={})
        events = {**self.EVENTS, ("MU", "2026-10-14"): [ms.DayEvent(event_days.CPI, "CPI")]}
        rows, _ = ms.event_impact(series, events, ms.window(series, ms.ALL))
        [day] = ms.event_summaries(rows)
        assert (day["better"], day["worse"]) == (1, 1)
        assert (day["best"]["ticker"], day["worst"]["ticker"]) == ("MU", "AMD")
        assert [i["ticker"] for i in ms.instrument_impact(rows)] == ["MU", "AMD"]


class TestLeftOutDays:
    """A stored base saved with special days switched off on a job that traded
    them (`tuning.without_days`): its replays are that job's, the left-out
    sessions flat in the profits and shown as replayed in the event table."""

    CPI_DAY = "2026-10-14"

    @pytest.fixture(autouse=True)
    def _calendar(self, monkeypatch):
        from ml_lab import special_days

        monkeypatch.setattr(event_days, "load_calendar", lambda *a, **k: [{
            "date": self.CPI_DAY, "category": event_days.CPI, "scope": "ALL",
            "event": "BLS CPI", "source": "bls",
        }])
        monkeypatch.setattr(special_days.sim_data, "load_daily_bars", lambda *a, **k: [])
        monkeypatch.setattr(ms, "_kept_earnings", lambda ticker: [])

    def stored(self, skip=("cpi",)) -> dict:
        record = asdict(AppleTraderConfig(ticker="AMD", model_key="highlow", skip_events=skip))
        config = tu.make_config(record, {})
        return {(config.model_key, config.ticker): (config, "2026-10-25T10:00")}

    def series(self, jobs, skip=("cpi",)) -> ms.BaseSeries:
        [series] = ms.base_series(jobs, bases=self.stored(skip))
        return series

    def test_so_is_one_on_a_week_swept_only_around_it(self):
        """A neighborhood sweep's dataset is none of the job's own
        (`tuning.partial_datasets`), but its replays are read, special days
        included."""
        held = job("a", WEEK1)
        [week] = job("b", WEEK2)["spec"]["datasets"]
        held["spec"]["partial"] = [{**week, "name": "w2", "combos": [{"buy_k": 0.5}]}]
        config = tu.make_config(held["spec"]["base"], {})
        held["cells"]["w2"] = [{**baseline(WEEK2), "overrides": {"buy_k": config.buy_k}}]
        s = self.series([held])
        assert s.daily == {**WEEK1, **WEEK2} and s.left_out == {self.CPI_DAY: ("cpi",)}

    def test_a_replay_trading_more_special_days_is_the_bases(self):
        s = self.series([job("a", WEEK2)])
        assert s.source == ms.FROM_BASE and s.job_ids == ["a"]
        assert s.skip_events == ("cpi",)
        assert s.left_out == {self.CPI_DAY: ("cpi",)}
        assert s.daily[self.CPI_DAY] == -200.0 and s.profit(self.CPI_DAY) == 0.0

    def test_profits_and_returns_count_a_left_out_day_flat(self):
        s = self.series([job("a", WEEK2)])
        row = ms.pair_metrics(s, ms.window([s], ms.ALL))
        assert row["profit"] == pytest.approx(400.0) and row["sessions"] == 3
        assert row["per_session"] == pytest.approx(400.0 / 3, abs=0.01)
        assert row["sat_out"] == 1 and row["worst_day"] == 0.0
        # Its one buy shared over the three sessions, and none on the CPI day.
        assert row["trades_per_session"] == pytest.approx(2 / 9, abs=0.01)
        [week] = ms.weekly([s], ms.window([s], ms.ALL))
        assert week["per_session"] == pytest.approx(400.0 / 3, abs=0.01)

    def test_the_event_table_shows_what_it_made_even_undated(self):
        """`events` dates nothing here, and the left-out session is a row all
        the same; it is never one of the normal days."""
        s = self.series([job("a", {**WEEK1, **WEEK2})])
        rows, normals = ms.event_impact([s], {}, ms.window([s], ms.ALL))
        [row] = rows
        assert row["day"] == self.CPI_DAY and row["left_out"] and not row["sat_out"]
        assert row["profit"] == -200.0 and [e.category for e in row["events"]] == ["cpi"]
        assert normals[0]["normal_days"] == 5
        [summary] = ms.event_summaries(rows)
        assert summary["rows"] == [row]

    def test_a_replay_that_sat_it_out_never_hides_one_that_traded_it(self):
        traded = job("old", WEEK2, created="2026-10-01T00:00")
        sat = job("new", {**WEEK2, self.CPI_DAY: 0.0}, created="2026-10-20T00:00",
                  skip=("cpi",), sat_out=[self.CPI_DAY])
        s = self.series([traded, sat])
        assert s.job_ids == ["new", "old"]
        assert s.daily[self.CPI_DAY] == -200.0 and s.left_out == {self.CPI_DAY: ("cpi",)}
        assert self.CPI_DAY not in s.sat_out

    def test_kept_jobs_read_alike_and_a_new_base_file_compares_again(self, monkeypatch):
        """With ML Lab's kept records (`tuning.keep_parsed_records`) a pair's
        replays are matched once per version of the job and of the stored
        bases' file, and read as a fresh job's are."""
        tu._write(job("a", WEEK2))
        fresh = self.series(tu.list_jobs())
        tu.keep_parsed_records()
        compared = []
        real = ms._trades_more_days
        monkeypatch.setattr(ms, "_trades_more_days",
                            lambda *a: compared.append(1) or real(*a))
        assert self.series(tu.list_jobs()) == fresh
        once = len(compared)
        assert once > 0
        assert self.series(tu.list_jobs()) == fresh and len(compared) == once
        base_configs.BASE_PATH.write_text('{"version": 1, "pairs": {}}')
        assert self.series(tu.list_jobs()) == fresh and len(compared) == 2 * once

    def test_a_replay_sitting_out_more_than_the_base_is_not_its(self):
        """It has no answer for days the base trades."""
        s = self.series([job("a", WEEK2, skip=("cpi", "nfp"))])
        assert s.source == ms.NOT_REPLAYED and s.left_out == {}


def test_ranking_summary_redecodes_only_changed_jobs_and_bases(monkeypatch):
    bases = stored(.5)
    monkeypatch.setattr(ms, "stored_bases", lambda: bases)
    cache, reads = {}, []
    real = tu.get_job
    monkeypatch.setattr(tu, "get_job", lambda key: reads.append(key) or real(key))
    one = job("one", WEEK1, grid={.5: WEEK1, .7: WEEK2})
    two = job("two", WEEK2, ticker="INTC")
    for record in (one, two):
        tu._write(record)

    def check():
        compact = ms.ranking_jobs(tu.store_version(), cache)
        assert ms.base_series(compact) == ms.base_series(tu.list_jobs())

    check()
    assert set(reads) == {"one", "two"}
    reads.clear()
    check()
    assert reads == []
    tu._write(two)
    check()
    assert reads == ["two"]
    reads.clear()
    bases.update(stored(.7))
    check()
    assert reads == ["one"]
    tu.delete_job("one")
    check()
    assert list(cache) == [tu._path("two")]


class TestPersistentRankings:
    @pytest.fixture(autouse=True)
    def setup_store(self, monkeypatch):
        self.record = job("amd", WEEK1, buy_k=.5)
        self.record["progress"] = {"done": 1, "total": 3}
        tu._write(self.record)
        self.path = ranking_cache.path(tu.TUNING_DIR)
        self.reads = []
        read = tu.get_job
        monkeypatch.setattr(tu, "get_job", lambda key: self.reads.append(key) or read(key))
        monkeypatch.setattr(orchestra, "_ranking_jobs", {})

    def restart(self):
        orchestra._profits_cache = None
        orchestra._ranking_jobs = {}
        self.reads.clear()
        return orchestra.tuning_profits()

    def test_restart_uses_saved_results_without_reducing_the_jobs(self, monkeypatch):
        first = orchestra.tuning_profits()
        assert first == {"AMD:highlow": 16.67}
        assert self.path.is_file() and self.reads == ["amd"]
        first.clear()  # A caller cannot change either copy.
        monkeypatch.setattr(ms, "base_series", lambda *_: pytest.fail("unexpected reduction"))
        assert self.restart() == {"AMD:highlow": 16.67}
        assert self.reads == []

    def test_journal_base_and_deletion_refresh_only_the_affected_jobs(self):
        tu._write(job("intc", WEEK2, ticker="INTC"))
        tu._write({**job("derived", WEEK1), "status": tu.DERIVED})
        config = stored(.6)[("highlow", "AMD")][0]
        base_configs.set_base(asdict(config))
        assert orchestra.tuning_profits() == {"INTC:highlow": 66.67}
        cell = {**baseline({"2026-10-05": 300}), "overrides": {"buy_k": .6}}
        tu._append_result(self.record, "w", "cell", cell)
        assert self.restart() == {"AMD:highlow": 300, "INTC:highlow": 66.67}
        assert self.reads == ["amd"]

        # Preserve both size and timestamp on replacement, as a restored file can.
        path = base_configs.BASE_PATH
        stamp = path.stat()
        payload = json.loads(path.read_text())
        payload["pairs"]["highlow/AMD"]["config"]["buy_k"] = .5
        other = path.with_suffix(".new")
        other.write_text(json.dumps(payload, indent=1, sort_keys=True))
        assert other.stat().st_size == stamp.st_size
        os.utime(other, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        other.replace(path)
        assert self.restart() == {"AMD:highlow": 16.67, "INTC:highlow": 66.67}
        assert self.reads == ["amd"]
        tu.delete_job("intc")
        assert self.restart() == {"AMD:highlow": 16.67}
        assert self.reads == []
        assert "intc.json" not in json.loads(self.path.read_text())["jobs"]

    def test_calendar_and_base_replays_reuse_summaries_but_update_profits(self, tmp_path, monkeypatch):
        from ml_lab import base_replays

        calendar = tmp_path / "calendar.csv"
        monkeypatch.setattr(event_days, "CALENDAR_PATH", calendar)
        config = replace(stored(.5)[("highlow", "AMD")][0], skip_events=(event_days.CPI,))
        base_configs.set_base(asdict(config))
        assert orchestra.tuning_profits() == {"AMD:highlow": 16.67}
        calendar.write_text("date,category,scope,known_before_open\n2026-10-05,cpi,ALL,true\n")
        assert self.restart() == {"AMD:highlow": -16.67}
        assert self.reads == []
        base_replays._keep(config, 100_000, self.record["spec"]["datasets"][0],
                           baseline({"2026-10-06": 60}))
        assert self.restart() == {"AMD:highlow": 20}
        assert self.reads == []

    @pytest.mark.parametrize("damage", ["truncated", "wrong_total", "obsolete"])
    def test_a_bad_snapshot_is_rebuilt(self, damage, monkeypatch):
        first = orchestra.tuning_profits()
        if damage == "truncated":
            self.path.write_text('{"incomplete"')
        elif damage == "wrong_total":
            data = json.loads(self.path.read_text())
            data["profits"]["AMD:highlow"] = 9999
            self.path.write_text(json.dumps(data))
        else:
            monkeypatch.setattr(ranking_cache, "VERSION", ranking_cache.VERSION + 1)
        assert self.restart() == first and self.reads == ["amd"]
        assert self.restart() == first and self.reads == []

    def test_cache_write_failure_preserves_rankings_and_previous_snapshot(self, monkeypatch):
        orchestra.tuning_profits()
        before = self.path.read_bytes()
        tu._write(job("amd", WEEK2))

        def fail(*args):
            raise OSError("read only")

        monkeypatch.setattr(ranking_cache.cache_files, "publish_json", fail)
        assert self.restart() == {"AMD:highlow": 66.67}
        assert self.path.read_bytes() == before and orchestra.ranking_error() is None

    def test_a_concurrent_edit_never_publishes_a_mixed_ranking(self, monkeypatch):
        reduce_jobs = ms.base_series

        def changed(jobs):
            tu._write(job("amd", WEEK2))
            return reduce_jobs(jobs)

        with monkeypatch.context() as patch:
            patch.setattr(ms, "base_series", changed)
            orchestra.tuning_profits()
        assert orchestra.ranking_error() and not self.path.exists()
        assert orchestra.tuning_profits() == {"AMD:highlow": 66.67}
        assert self.path.is_file()
