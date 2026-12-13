"""The replays of the pairs' current configurations that no tuning job made
(`simlab.base_replays`): what is missing, keeping and reading them, and the ML
summary's button that runs them."""
from __future__ import annotations

import json
from dataclasses import asdict, replace

import pytest

from agent_stonks import event_days
from agent_stonks.apple_trader import AppleTraderConfig
from simlab import base_replays as br
from simlab import ml_summary as ms
from simlab import tuning as tu
from simlab.data import Dataset

from tests.test_ml_summary import WEEK1, WEEK2, baseline, job, stored



def dataset(name: str, days, *symbols: str) -> Dataset:
    days = sorted(days)
    return Dataset(name=name, symbols=list(symbols) or ["AMD"], start=days[0], end=days[-1],
                   days=days, feed="live")


def config_of(bases: dict):
    [(config, _)] = bases.values()
    return config


def keep(config, name: str, daily: dict, **cell) -> None:
    br._keep(config, 100_000.0, {"name": name, "days": sorted(daily), "feed": "live"},
             baseline(daily, **cell))


class TestKept:
    def test_a_base_no_job_replayed_is_read_from_its_own_replays(self):
        bases = stored(0.55)
        keep(config_of(bases), "w1", WEEK1)
        keep(config_of(bases), "w2", WEEK2)
        [series] = ms.base_series([job("a", {d: 999.0 for d in WEEK1})], bases)
        assert series.source == ms.FROM_BASE and series.job_ids == ["a"]
        assert series.daily == {**WEEK1, **WEEK2}

    def test_they_answer_for_that_configuration_only(self):
        bases = stored(0.55)
        keep(config_of(bases), "w1", WEEK1)
        assert br.datasets(config_of(stored(0.6))) == []
        [series] = ms.base_series([], stored(0.6))
        assert series.source == ms.NOT_REPLAYED
        # Another configuration's replay takes their place.
        keep(config_of(stored(0.6)), "w2", WEEK2)
        assert br.datasets(config_of(bases)) == []
        assert [d["name"] for d in br.datasets(config_of(stored(0.6)))] == ["w2"]

    def test_a_setting_added_since_does_not_drop_them(self):
        """It decodes to what its absence meant, as it does in the stored base
        -- or every new setting would leave every pair to be replayed again."""
        config = config_of(stored(0.55))
        keep(config, "w1", WEEK1)
        file = br.path("highlow", "AMD")
        record = json.loads(file.read_text())
        del record["config"]["no_buy_spy_fall_k"]
        file.write_text(json.dumps(record))
        legacy = tu.make_config({k: v for k, v in asdict(config).items()
                                 if k != "no_buy_spy_fall_k"}, {})
        assert [d["name"] for d in br.datasets(legacy)] == ["w1"]

    def test_another_choice_of_days_off_reads_the_same_replays(self, monkeypatch):
        """They trade every special day, so the ones the base sits out are flat
        in the profits and known for the event table."""
        from simlab import special_days

        monkeypatch.setattr(event_days, "load_calendar", lambda *a, **k: [{
            "date": "2026-10-14", "category": event_days.CPI, "scope": "ALL",
            "event": "BLS CPI", "source": "bls",
        }])
        monkeypatch.setattr(special_days.sim_data, "load_daily_bars", lambda *a, **k: [])
        monkeypatch.setattr(ms, "_kept_earnings", lambda ticker: [])
        config = config_of(stored(0.55))
        keep(config, "w2", WEEK2)
        sits_out = replace(config, skip_events=("cpi",))
        [series] = ms.base_series([], {("highlow", "AMD"): (sits_out, "2026-10-25")})
        assert series.left_out == {"2026-10-14": ("cpi",)}
        assert series.daily["2026-10-14"] == -200.0 and series.profit("2026-10-14") == 0.0

    def test_a_pair_is_ranked_by_its_base_not_its_jobs_start(self):
        """The user's MU (2026-12-12): HighLow's base made 589 a session, and
        HighLow + GoodMoments' none -- but its job's start 708, which put it
        first on ML summary."""
        day = {"2026-12-07": 0.0}
        hybrid = replace(config_of(stored(0.4, ticker="MU")), model_key="highlow_goodmoments")
        hybrid = tu.make_config(asdict(hybrid), {})
        bases = {**stored(0.45, ticker="MU"), ("highlow_goodmoments", "MU"): (hybrid, "2026-11-09")}
        jobs = [
            job("hl", {"2026-12-07": 500.0}, ticker="MU", grid={0.45: {"2026-12-07": 589.0}}),
            job("hg", {"2026-12-07": 708.0}, ticker="MU", model="highlow_goodmoments"),
        ]
        span = ("2026-12-01", "2026-12-31")

        def best():
            series = ms.base_series(jobs, bases)
            return [(s.model_key, ms.pair_metrics(s, span)["per_session"])
                    for s in ms.pick_series(series, span, model=ms.BEST_MODEL)]

        assert best() == [("highlow", 589.0)]  # unknown yet, so not ranked
        keep(hybrid, "w", day)
        assert best() == [("highlow", 589.0)]


class TestPending:
    def left(self, jobs, bases, *datasets) -> dict:
        series = ms.base_series(jobs, bases)
        return {
            (p["config"].ticker, p["config"].model_key): [d["name"] for d in p["datasets"]]
            for p in br.pending(series, list(datasets), bases)
        }

    def test_only_the_datasets_nothing_answers(self):
        w1, w2 = dataset("w1", WEEK1), dataset("w2", WEEK2)
        bases = stored(0.5)
        jobs = [job("a", WEEK1, grid={0.5: WEEK1})]
        assert self.left(jobs, bases, w1, w2, dataset("mu", WEEK2, "MU")) == {
            ("AMD", "highlow"): ["w2"]
        }
        keep(config_of(bases), "w2", WEEK2)
        assert self.left(jobs, bases, w1, w2) == {}

    def test_a_base_with_no_job_or_no_replay_is_missing_whole(self):
        w1 = dataset("w1", WEEK1)
        assert self.left([], stored(0.5), w1) == {("AMD", "highlow"): ["w1"]}
        assert self.left([job("a", WEEK1)], stored(0.5), w1) == {("AMD", "highlow"): ["w1"]}

    def test_a_pair_with_no_base_set_is_not_replayed(self):
        assert self.left([job("a", WEEK1)], {}, dataset("w1", WEEK1)) == {}

    def test_a_failed_forecast_is_replayed_once_more_and_then_believed(self):
        w1, failed = dataset("w1", WEEK1), ["2026-10-07"]
        jobs = [job("a", WEEK1, buy_k=0.5, no_forecast=failed)]
        bases = stored(0.5)
        assert self.left(jobs, bases, w1) == {("AMD", "highlow"): ["w1"]}
        keep(config_of(bases), "w1", WEEK1, no_forecast=failed)
        assert self.left(jobs, bases, w1) == {}


class TestRun:
    @pytest.fixture(autouse=True)
    def _no_repair(self, monkeypatch):
        from simlab import data as sim_data

        monkeypatch.setattr(sim_data, "repair_for_replay", lambda *a, **k: None)

    @pytest.fixture
    def plan(self):
        config = replace(config_of(stored(0.5)), skip_events=("cpi",))
        return [{"config": config, "starting_cash": 100_000.0, "datasets": [
            {"name": "w1", "days": sorted(WEEK1), "feed": "live"},
            {"name": "w2", "days": sorted(WEEK2), "feed": "live"},
        ]}]

    def run(self, plan, monkeypatch, answers: dict) -> "tuple[list, list]":
        """`answers`: each dataset's cells, one a try."""
        asked, slept = [], []

        def evaluate(dataset, base, overrides, cash):
            asked.append(dataset["name"])
            assert base["skip_events"] == [] and base["buy_k"] == 0.5 and cash == 100_000.0
            return answers[dataset["name"]].pop(0)

        monkeypatch.setattr(tu, "evaluate", evaluate)
        self.failed = br.run(plan, workers=1, progress=lambda line: None, sleep=slept.append)
        return asked, slept

    def test_each_replay_is_kept_with_every_special_day_traded(self, plan, monkeypatch):
        asked, slept = self.run(plan, monkeypatch, {"w1": [baseline(WEEK1)], "w2": [baseline(WEEK2)]})
        assert asked == ["w1", "w2"] and slept == [] and self.failed == []
        kept = br.datasets(plan[0]["config"])
        assert {d["name"]: d["cell"]["daily"] for d in kept} == {"w1": WEEK1, "w2": WEEK2}
        status = br.status()
        assert (status["status"], status["done"], status["total"]) == (tu.FINISHED, 2, 2)

    def test_a_session_with_no_forecast_is_replayed_again_before_it_is_kept(self, plan, monkeypatch):
        """Alpaca's 429 makes it a session with no trade, which would be kept
        as one that made nothing."""
        refused = baseline({d: 0.0 for d in WEEK1}, no_forecast=sorted(WEEK1))
        asked, slept = self.run(
            plan, monkeypatch, {"w1": [refused, baseline(WEEK1)], "w2": [baseline(WEEK2)]}
        )
        assert asked == ["w1", "w2", "w1"] and slept == [br.RETRY_WAIT_SECONDS]
        kept = {d["name"]: d["cell"] for d in br.datasets(plan[0]["config"])}
        assert kept["w1"]["daily"] == WEEK1 and kept["w1"]["no_forecast_days"] == []
        assert br.status()["done"] == 2

    def test_one_that_never_forecasts_is_kept_as_it_is(self, plan, monkeypatch):
        refused = baseline({d: 0.0 for d in WEEK1}, no_forecast=sorted(WEEK1))
        asked, _ = self.run(plan, monkeypatch, {
            "w1": [refused] * (br.RETRIES + 1), "w2": [baseline(WEEK2)],
        })
        assert asked.count("w1") == br.RETRIES + 1 and self.failed == []
        assert {d["name"] for d in br.datasets(plan[0]["config"])} == {"w1", "w2"}

    def test_a_replay_that_fails_is_named_and_not_kept(self, plan, monkeypatch):
        broken = {"overrides": {}, "error": "boom"}
        self.run(plan, monkeypatch, {
            "w1": [broken] * (br.RETRIES + 1), "w2": [baseline(WEEK2)],
        })
        assert self.failed == ["AMD highlow w1: boom"]
        assert [d["name"] for d in br.datasets(plan[0]["config"])] == ["w2"]
        assert br.status()["status"] == tu.FAILED and "boom" in br.status()["error"]

    def test_one_run_at_a_time_and_a_dead_one_is_over(self, monkeypatch):
        import os

        spawned = []
        monkeypatch.setattr(br, "_spawn", lambda: spawned.append(1) or os.getpid())
        assert br.status() is None and not br.active()
        assert br.start(5) and br.active()
        assert not br.start(5) and spawned == [1]
        monkeypatch.setattr(tu, "_pid_alive", lambda pid: False)
        assert not br.active() and br.status()["status"] == tu.FAILED


def _summary_tab() -> None:
    from simlab import app as sim_app

    sim_app.render_ml_summary_tab()


class TestButton:
    @pytest.fixture
    def app(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        from simlab import app as sim_app

        jobs = [job("a", WEEK2, ticker="AMD"), job("c", WEEK2, ticker="MU", buy_k=0.4)]
        monkeypatch.setattr(sim_app.sim_tuning, "list_jobs", lambda: jobs)
        monkeypatch.setattr(
            sim_app.sim_data, "list_datasets", lambda: [dataset("w2", WEEK2, "AMD", "MU")]
        )
        monkeypatch.setattr(ms, "stored_bases", lambda: {**stored(0.5), **stored(0.4, ticker="MU")})
        monkeypatch.setattr(ms, "registry_pairs", lambda: [("highlow", "AMD"), ("highlow", "MU")])
        monkeypatch.setattr(ms, "events_by_day", lambda *a, **k: {})
        return self.run(AppTest.from_function(_summary_tab, default_timeout=60))

    @staticmethod
    def run(app):
        app.run()
        assert not app.exception, app.exception
        return app

    @staticmethod
    def shown(app) -> list:
        frame = next(d.value for d in app.dataframe if "return_pct" in d.value.columns)
        return list(zip(frame["ticker"], frame["per_session"]))

    def test_a_base_not_replayed_is_offered_not_guessed(self, app, monkeypatch):
        """One line for all of them: a warning a pair was too many to read
        (2026-12-12, the user's)."""
        assert self.shown(app) == [("MU", pytest.approx(66.67))]
        [line] = [m.value for m in app.markdown if "not replayed yet" in m.value]
        assert "1 base configuration" in line
        started = []
        monkeypatch.setattr(br, "start", lambda total: started.append(total) or True)
        button = next(b for b in app.button if b.label == "Replay it")
        assert "AMD · HighLow" in button.help and "1 replay" in button.help
        button.click()
        self.run(app)
        assert started == [1]

    def test_once_replayed_it_is_in_the_numbers(self, app):
        keep(config_of(stored(0.5)), "w2", {d: 10.0 for d in WEEK2})
        self.run(app)
        assert self.shown(app) == [("MU", pytest.approx(66.67)), ("AMD", 10.0)]
        assert not any("not replayed yet" in m.value for m in app.markdown)

    def test_with_nothing_replayed_at_all_it_still_offers(self, app, monkeypatch):
        from simlab import app as sim_app

        monkeypatch.setattr(sim_app.sim_tuning, "list_jobs", lambda: [])
        self.run(app)
        assert any(b.label == "Replay them" for b in app.button) and app.info
