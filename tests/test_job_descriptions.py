"""What a tuning job is named by where its pair has several
(simlab/job_descriptions.py): its differences from the pair's first job, put
into words once and kept beside it. No test asks a real model (conftest)."""
import json
from dataclasses import asdict

import pytest

from agent_stonks.apple_trader import AppleTraderConfig
from simlab import job_descriptions as jd
from simlab import tuning as tu

REAL_ASK = jd._ask  # as written: conftest refuses it in every test


def job(job_id="first", created="2026-06-19T10:00:00+00:00", axes=None, cash=100_000.0, **base):
    axes = axes or {"buy_k": [0.3, 0.5]}
    config = AppleTraderConfig(**{"ticker": "AAPL", "model_key": "highlow", **base})
    return {
        "job_id": job_id, "created_at": created, "status": tu.FINISHED,
        "spec": {
            "base": asdict(config),
            "axes": [{"name": n, "values": v} for n, v in axes.items()],
            "datasets": [{"name": "w1", "days": ["2026-06-15"], "feed": "sip"}],
            "starting_cash": cash, "min_traded_share": 0.0, "workers": 1,
        },
        "cells": {"w1": []}, "baseline": {"w1": None},
    }


def later(job_id="second", **given):
    return job(job_id, created="2026-06-20T10:00:00+00:00", **given)


@pytest.fixture
def model(monkeypatch):
    """A stand-in for the language model: what it was asked, and its answers."""
    class Model:
        asked: list = []
        answers: list = []

    Model.asked, Model.answers = [], []

    def ask(asked):
        Model.asked.append(asked)
        answer = Model.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer, "test/model"

    monkeypatch.setattr(jd, "_keys", lambda: {"anthropic": "key"})
    monkeypatch.setattr(jd, "_ask", ask)
    return Model


def write(jobs) -> bool:
    started = jd.write_missing(jobs)
    if started:
        jd._writer.join(timeout=10)
    return started


class TestFacts:
    def test_a_rule_neither_grid_sweeps_is_a_difference(self):
        found = jd.facts(
            job(breach_update="conditional"), later(breach_update="hybrid", buy_k=0.45),
        )
        names = [name for name, _was, _now in found["settings"]]
        assert "Forecast breach: If the session trades outside the forecast" in names
        # Both sweep the buy distance, so what each started from says nothing.
        assert not any("Buy distance" in name for name in names)
        assert found["tuned"] == found["untuned"] == found["rules"] == []

    def test_a_parameter_only_one_sweeps_says_what_rule_it_sets(self):
        grid = {"buy_k": [0.3, 0.5], "zone_min_bars": [6, 12, 18]}
        found = jd.facts(job(zone_min_bars=0), later(axes=grid, zone_min_bars=0))
        assert found["settings"] == [] and found["tuned"] == ["Zone length (bars)"]
        [take] = [row for row in found["rules"] if "Take short" in row[0]]
        assert "forming zone: 12 bars" in take[2] and "forming zone" not in take[1]
        assert "Parameters only this job tunes: Zone length (bars)" in jd.question(found)

    def test_the_starting_cash_is_one(self):
        found = jd.facts(job(), later(cash=50_000.0))
        assert found["settings"] == [("Starting cash", "$100,000", "$50,000")]


class TestNames:
    def test_a_job_alone_in_its_pair_is_not_described(self, model):
        jobs = [job(), later(ticker="MU")]
        assert jd.descriptions(jobs) == {} and not write(jobs)

    def test_the_line_is_written_once_and_kept(self, model):
        jobs = [later(breach_update="hybrid"), job(breach_update="conditional")]
        plain = jd.descriptions(jobs)
        assert plain["first"] == jd.ORIGINAL and plain["second"].startswith("Differs in: ")
        model.answers = ["Hybrid Brownian extension"]
        assert write(jobs)
        assert jd.descriptions(jobs)["second"] == "Hybrid Brownian extension"
        assert not write(jobs) and len(model.asked) == 1
        assert json.loads(tu.description_path("second").read_text())["model"] == "test/model"

    def test_the_next_of_a_pair_is_told_the_lines_taken(self, model):
        jobs = [job(), later(breach_update="hybrid"),
                job("third", created="2026-06-21T10:00:00+00:00", breach_update="extreme")]
        model.answers = ["Line two", "Line three"]
        assert write(jobs)
        assert "Line two" not in model.asked[0] and "- Line two" in model.asked[1]
        assert jd.descriptions(jobs) == {
            "first": jd.ORIGINAL, "second": "Line two", "third": "Line three",
        }

    def test_without_its_original_it_is_described_against_the_next(self, model):
        second = later(breach_update="hybrid")
        third = job("third", created="2026-06-21T10:00:00+00:00", breach_update="extreme")
        model.answers = ["Line two", "Line three"]
        write([job(), second, third])
        left = [second, third]
        # The kept line compares with a job that is gone: not shown for it.
        assert jd.descriptions(left)["second"] == jd.ORIGINAL
        assert jd.descriptions(left)["third"].startswith("Differs in: ")
        model.answers = ["Line three again"]
        assert write(left)
        assert jd.descriptions(left)["third"] == "Line three again"

    def test_a_failure_keeps_the_plain_name_and_is_not_asked_on_every_click(self, model):
        jobs = [job(), later(breach_update="hybrid")]
        model.answers = [RuntimeError("no credit"), "Line two"]
        assert write(jobs) and not write(jobs) and len(model.asked) == 1
        assert jd.descriptions(jobs)["second"].startswith("Differs in: ")
        jd._failed.update({k: v - jd.RETRY_SECONDS for k, v in jd._failed.items()})
        assert write(jobs) and jd.descriptions(jobs)["second"] == "Line two"

    def test_the_same_settings_again_need_no_model(self, model):
        jobs = [job(), later(axes={"buy_k": [0.6, 0.7]}),
                job("third", created="2026-06-21T10:00:00+00:00")]
        named = jd.descriptions(jobs)
        assert named["second"] == "Same settings, other ranges"
        assert named["third"] == "Same settings, run again"
        assert not write(jobs)

    def test_a_deleted_job_takes_its_line_with_it(self, model):
        jobs = [job(), later(breach_update="hybrid")]
        model.answers = ["Line two"]
        write(jobs)
        assert tu.description_path("second").exists()
        tu.delete_job("second")
        assert not tu.description_path("second").exists()
        assert tu.list_jobs() == []  # the lines' folder holds no job


class TestAsking:
    def test_the_next_provider_answers_when_one_fails(self, monkeypatch):
        monkeypatch.setattr(jd, "_keys", lambda: {"anthropic": "a", "openai": "b"})
        tried = []

        def parse(provider, key, model, system, user, shape):
            tried.append((provider, key))
            if provider == "anthropic":
                raise RuntimeError("overloaded")
            return shape(description='"Sells at  forming zone."')

        monkeypatch.setattr(jd, "parse_structured", parse)
        text, by = REAL_ASK("what differs")
        assert text == "Sells at forming zone" and by.startswith("openai/")
        assert tried == [("anthropic", "a"), ("openai", "b")]


class TestJobLabel:
    def test_the_description_replaces_the_parameters_where_a_pair_has_several(self):
        from simlab import app as sim_app

        lone, described = job(), {"first": "Sells [half] at $5"}
        buy = sim_app._tuning_param_label("buy_k")
        assert f" · {buy} · " in sim_app._tuning_job_label(lone, markdown=False)
        named = sim_app._tuning_job_label(lone, markdown=False, described=described)
        assert " · Sells [half] at $5 · " in named and buy not in named
        # Somebody else's words: nothing in them is markdown.
        assert "Sells \\[half\\] at \\$5" in sim_app._tuning_job_label(lone, described=described)

    def test_a_pair_lists_its_first_job_first(self):
        from simlab import app as sim_app

        jobs = [later(), job("other", ticker="MU"), job(), later("another", ticker="AMD")]
        ordered = sorted(jobs, key=sim_app._tuning_job_order)
        assert [j["job_id"] for j in ordered] == ["first", "second", "another", "other"]

    def test_every_model_reads_on_a_dark_and_a_light_page(self):
        from agent_stonks import apple_models
        from simlab import app as sim_app

        for key in apple_models.MODELS:
            for dark, page in ((True, "#0e1117"), (False, "#ffffff")):
                color = sim_app._readable(sim_app._ml_model_color(key), dark)
                levels = sorted(sim_app._luminance(c) for c in (color, page))
                assert (levels[1] + 0.05) / (levels[0] + 0.05) >= 4.5
