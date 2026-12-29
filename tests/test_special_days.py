"""A tuning job's special sessions: which, what was expected, what came
(ml_lab/special_days.py)."""
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from agent_stonks import event_days
from ml_lab import special_days as sd


@pytest.fixture(autouse=True)
def _caches_in_tmp(monkeypatch, tmp_path):
    monkeypatch.setattr(sd, "RESULTS_DIR", tmp_path / "earnings_results")
    monkeypatch.setattr(sd, "RELEASES_DIR", tmp_path / "releases")


def daily_bar(day: str) -> dict:
    """A stored daily bar, stamped at midnight ET in UTC as the store keeps them."""
    return {"t": f"{day}T04:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}


@pytest.fixture
def week(monkeypatch):
    """INTC's week of 2026-10-19: a jobs report on the calendar, a report after
    the close on the 21st, a geopolitical shock flagged on the 23rd."""
    calendar = [
        {"date": "2026-10-20", "category": event_days.NFP, "scope": "ALL",
         "event": "BLS Employment Situation release, 08:30 ET", "source": "bls"},
        {"date": "2026-10-20", "category": event_days.GEO, "scope": "MSFT",
         "event": "someone else's", "source": "x"},
    ]
    monkeypatch.setattr(event_days, "load_calendar", lambda *a, **k: calendar)
    monkeypatch.setattr(sd, "earnings_dates", lambda symbol: ["2026-10-21T16:00:00-04:00"])
    monkeypatch.setattr(sd.sim_data, "load_daily_bars", lambda symbol, feed: [
        daily_bar(d) for d in ("2026-10-16", "2026-10-19", "2026-10-20", "2026-10-21")
    ])
    event_days.record_verdict(
        "INTC", "geo", "strikes overnight",
        datetime(2026, 10, 23, 8, 0, tzinfo=event_days.MARKET_TZ),
    )
    # Made after the opening window: a replay could not have read it.
    event_days.record_verdict(
        "INTC", "market", "late news",
        datetime(2026, 10, 22, 10, 0, tzinfo=event_days.MARKET_TZ),
    )
    days = ["2026-10-19", "2026-10-20", "2026-10-21", "2026-10-22", "2026-10-23"]
    return {
        "base": {"ticker": "INTC"},
        "datasets": [
            {"name": "w1", "days": days, "feed": "live"},
            {"name": "w2", "days": days[2:], "feed": "live"},
        ],
    }


class TestWhichSessions:
    def test_history_is_shared_within_one_call_and_kept_separate_by_feed(self, week, monkeypatch):
        calls = []
        read = sd.sim_data.load_daily_bars

        def counted(symbol, feed):
            calls.append((symbol, feed))
            return read(symbol, feed)

        monkeypatch.setattr(sd.sim_data, "load_daily_bars", counted)
        week["datasets"].append({**week["datasets"][0], "feed": "iex", "name": "other"})
        for n in (1, 2):
            rows = sd.special_days(week)
            assert calls == [("INTC", "live"), ("INTC", "iex")] * n
            assert rows[1]["datasets"] == ["w1", "w2", "other"]

    def test_the_sessions_a_replays_days_off_check_would_find(self, week):
        rows = sd.special_days(week)
        assert [(r["day"], r["category"]) for r in rows] == [
            ("2026-10-20", event_days.NFP),
            ("2026-10-22", event_days.EARNINGS),
            ("2026-10-23", event_days.GEO),
        ]
        earnings = rows[1]
        assert earnings["report"] == "2026-10-21 16:00 ET"
        assert earnings["what"] == "report 2026-10-21 16:00 ET"
        assert rows[2]["what"] == "strikes overnight"

    def test_a_session_in_two_datasets_is_one_row_naming_both(self, week):
        rows = {r["day"]: r for r in sd.special_days(week)}
        assert rows["2026-10-20"]["datasets"] == ["w1"]
        assert rows["2026-10-22"]["datasets"] == ["w1", "w2"]


class TestEarnings:
    ROWS = [
        {"time": "2026-10-21T16:00:00-04:00", "estimate": 0.4, "reported": 0.5,
         "surprise_pct": 25.0},
        {"time": "2026-07-23T16:00:00-04:00", "estimate": 0.2, "reported": 0.4,
         "surprise_pct": 100.0},
    ]

    def test_a_report_is_matched_on_its_et_date_and_kept(self):
        calls = []

        def fetch(symbol):
            calls.append(symbol)
            return self.ROWS

        found = sd.earnings_results("intc", ["2026-10-21 16:00 ET"], fetch=fetch)
        assert found["2026-10-21 16:00 ET"]["reported"] == 0.5
        assert sd.earnings_results("INTC", ["2026-10-21 16:00 ET"], fetch=fetch) == found
        assert calls == ["INTC"]

    def test_a_copy_fetched_before_the_report_is_fetched_again(self):
        before = [{**self.ROWS[0], "reported": None, "surprise_pct": None}, self.ROWS[1]]
        path = sd.RESULTS_DIR / "INTC.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({
            "symbol": "INTC", "rows": before,
            "fetched_at": datetime(2026, 10, 2, tzinfo=timezone.utc).isoformat(),
        }))
        found = sd.earnings_results("INTC", ["2026-10-21 16:00 ET"], fetch=lambda s: self.ROWS)
        assert found["2026-10-21 16:00 ET"]["reported"] == 0.5

    def test_a_report_yahoo_no_longer_lists_says_so(self):
        """SimLab keeps the dates it first read; one that later moved is not a report."""
        found = sd.earnings_results("INTC", ["2026-10-22 16:00 ET"], fetch=lambda s: self.ROWS)
        assert found == {"2026-10-22 16:00 ET": {"unlisted": True}}
        row = {"category": event_days.EARNINGS, "day": "2026-10-23", "report": "2026-10-22 16:00 ET"}
        assert sd.outcome_cells(row, found)["actual"] == "Yahoo lists no report then"

    def test_a_failed_fetch_is_no_numbers_not_an_error(self):
        def fetch(symbol):
            raise OSError("offline")

        assert sd.earnings_results("INTC", ["2026-10-21 16:00 ET"], fetch=fetch) == {}

    def test_the_cells_are_the_estimate_the_report_and_the_surprise(self):
        row = {"category": event_days.EARNINGS, "day": "2026-10-22", "report": "2026-10-21 16:00 ET"}
        found = sd.earnings_results("INTC", [row["report"]], fetch=lambda s: self.ROWS)
        assert sd.outcome_cells(row, found) == {
            "measure": "EPS", "expected": "0.40", "actual": "0.50", "surprise": "+25.0%",
            "more": "",
        }


def release(category="cpi", day="2026-10-14", **fields) -> dict:
    record = {
        "category": category, "day": day, "period": "September 2026",
        "measures": [
            {"name": "CPI m/m", "unit": "%", "expected": 0.2, "actual": 0.4},
            {"name": "CPI y/y", "unit": "%", "expected": 3.6, "actual": 3.7},
        ],
        "sources": ["https://example.com/cpi"], "note": "Dow Jones poll", **fields,
    }
    path = sd.release_path(category, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return record


class TestReleases:
    def test_the_first_measure_fills_the_columns_and_the_rest_go_under_also(self):
        release()
        cells = sd.outcome_cells({"category": "cpi", "day": "2026-10-14"})
        assert cells == {
            "measure": "CPI m/m", "expected": "0.2%", "actual": "0.4%", "surprise": "+0.2 pp",
            "more": "CPI y/y 3.7% vs 3.6% expected (+0.1 pp)",
        }

    def test_payrolls_are_in_thousands_and_a_missing_figure_is_a_dash(self):
        release("nfp", "2026-10-02", measures=[
            {"name": "Nonfarm payrolls", "unit": "k", "expected": 150, "actual": 1254},
            {"name": "Unemployment rate", "unit": "%", "expected": None, "actual": 4.3},
        ])
        cells = sd.outcome_cells({"category": "nfp", "day": "2026-10-02"})
        assert cells["actual"] == "1,254k"
        assert cells["surprise"] == "+1,104k"
        assert cells["more"] == "Unemployment rate 4.3% vs — expected (—)"

    def test_a_release_not_looked_up_is_blank_and_listed_as_missing(self):
        rows = [{"category": "cpi", "day": "2026-10-14"}, {"category": "cpi", "day": "2026-10-14"},
                {"category": "nfp", "day": "2026-10-02"}, {"category": "geo", "day": "2026-10-03"}]
        assert sd.outcome_cells(rows[0])["expected"] == ""
        assert sd.missing_releases(rows) == [("cpi", "2026-10-14"), ("nfp", "2026-10-02")]
        release()
        assert sd.missing_releases(rows) == [("nfp", "2026-10-02")]

    def test_a_shock_expected_nothing(self):
        assert sd.outcome_cells({"category": "geo", "day": "2026-10-03"}) == {
            "measure": "", "expected": "", "actual": "", "surprise": "", "more": "",
        }


class FakeMessages:
    """`client.beta.messages` answering with `responses` in turn."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def response(stop_reason, text=None):
    content = [SimpleNamespace(type="server_tool_use")]
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(stop_reason=stop_reason, content=content, model="claude-opus-5-5",
                           usage=None)


class TestLookup:
    ANSWER = {
        "period": "September 2026",
        "measures": [{"name": "CPI m/m", "unit": "%", "expected": 0.3, "actual": 0.4}],
        "sources": ["https://example.com"], "note": "",
    }

    def client(self, *responses):
        messages = FakeMessages(responses)
        return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages

    def test_the_answer_is_kept_and_a_paused_search_resumed(self):
        client, messages = self.client(
            response("pause_turn"), response("end_turn", json.dumps(self.ANSWER))
        )
        record = sd.lookup_release("cpi", "2026-10-14", client=client)
        assert record["measures"] == self.ANSWER["measures"]
        assert sd.release_outcome("cpi", "2026-10-14")["period"] == "September 2026"
        first, second = messages.calls
        assert first["model"] == sd.LOOKUP_MODEL
        assert first["tools"][0]["type"] == "web_search_20260209"
        assert "2026-10-14" in first["messages"][0]["content"]
        # The paused turn goes back as the assistant's, to be carried on.
        assert second["messages"][-1]["role"] == "assistant"

    def test_a_refusal_keeps_nothing(self):
        client, _ = self.client(response("refusal"))
        with pytest.raises(RuntimeError):
            sd.lookup_release("nfp", "2026-10-02", client=client)
        assert sd.release_outcome("nfp", "2026-10-02") is None

    def test_the_question_names_the_release_and_its_measures(self):
        question = sd._release_question("nfp", "2026-10-02")
        assert "Employment Situation" in question and "2026-10-02" in question
        assert "Nonfarm payrolls (thousands)" in question


# --- the switches on a job's results (ml_lab/app.py) ---------------------------


DAYS = ["2026-06-15", "2026-06-16"]


def cell(buy: float, profits: "list[float]") -> dict:
    return {
        "overrides": {"buy_k": buy}, "profit": sum(profits), "return_pct": sum(profits) / 100.0,
        "trades": 2, "sells": 2, "days": 2, "days_traded": 2,
        "days_up": sum(1 for p in profits if p > 0), "days_down": sum(1 for p in profits if p < 0),
        "worst_day": min(profits), "best_day": max(profits),
        "daily": dict(zip(DAYS, profits)), "no_forecast_days": [], "sat_out_days": [],
        "error": None,
    }


def job(skip_events=()) -> dict:
    from dataclasses import asdict

    from agent_stonks.apple_trader import AppleTraderConfig
    from ml_lab import tuning as tu

    base = {**asdict(AppleTraderConfig(ticker="AAPL")), "skip_events": list(skip_events)}
    sits_out = "cpi" in skip_events

    def replayed(buy: float, cpi_morning: float, other: float) -> dict:
        # A configuration that sits CPI out never trades that morning, and
        # the replay says so (`sat_out_days`), as `tuning.score` records it.
        made = cell(buy, [0.0 if sits_out else cpi_morning, other])
        if sits_out:
            made["sat_out_days"] = [DAYS[0]]
        return made

    record = {
        "job_id": "j", "status": tu.FINISHED,
        "spec": {
            "base": base, "axes": [{"name": "buy_k", "values": [0.3, 0.5]}],
            "datasets": [{"name": "w1", "days": DAYS, "feed": "live", "symbols": ["AAPL"]}],
            "starting_cash": 10_000.0, "rule": "max", "min_traded_share": 0.0,
        },
        # 0.3 made its money on the CPI morning; 0.5 on the ordinary day.
        "cells": {"w1": [replayed(0.3, 900.0, -100.0), replayed(0.5, -50.0, 400.0)]},
        "baseline": {"w1": replayed(0.4, 100.0, 0.0)},
        "best": None,
    }
    return tu.refresh_pick(record)


def _switches_app(record: dict) -> None:
    import json

    import streamlit as st

    from ml_lab import app as ml_app

    read = ml_app._render_tuning_special_days(record)
    st.text(json.dumps({
        "pick": read["best"]["overrides"], "skip_events": read["spec"]["base"]["skip_events"],
    }))


class TestTuningSwitches:
    ROWS = [{"day": "2026-06-15", "category": "cpi", "what": "BLS CPI release",
             "source": "calendar", "datasets": ["w1"], "report": None}]

    def app(self, monkeypatch, record, chosen=None, current_skips=None):
        """The switches over `record`, the pair's current configuration
        the job's own with `current_skips` as its days-off rule (the job's
        own when None)."""
        from dataclasses import asdict, replace

        from streamlit.testing.v1 import AppTest

        from agent_stonks import base_configs
        from ml_lab import app as ml_app
        from ml_lab import tuning as tu

        own = tu.make_config(record["spec"]["base"], {})
        if current_skips is not None:
            own = replace(own, skip_events=tuple(current_skips))
        base_configs.set_base(asdict(own))
        monkeypatch.setattr(ml_app, "_tuning_special_rows", lambda spec_json: (self.ROWS, {}))
        app = AppTest.from_function(_switches_app, args=(record,), default_timeout=30)
        if chosen is not None:
            app.session_state["tune_chosen_j"] = chosen
        app.run()
        assert not app.exception, app.exception
        return app

    def read(self, app) -> dict:
        return json.loads(app.text[-1].value)

    def test_a_kind_unticked_leaves_its_sessions_out_of_the_sum_and_into_the_rule(
        self, monkeypatch
    ):
        app = self.app(monkeypatch, job(), chosen={"buy_k": 0.3})
        assert self.read(app) == {"pick": {"buy_k": 0.3}, "skip_events": []}
        # A column per option of the table under it (since 2026-11-07): 0.3 is
        # the best profit, the best Sharpe and the one selected -- one option.
        table = app.dataframe[0].value
        assert list(table["kind"]) == ["CPI release"] and list(table["option_0"]) == [900.0]
        assert "option_1" not in table
        assert "base" not in table and list(table["status"]) == ["counted"]
        app.checkbox(key="tune_special_j_cpi").uncheck().run()
        assert self.read(app) == {"pick": {"buy_k": 0.5}, "skip_events": ["cpi"]}
        # The best moves to 0.5; the selection stays on 0.3. Each still shows
        # what it made on the session as replayed, left out as it now is.
        table = app.dataframe[0].value
        assert list(table["status"]) == ["left out"]
        assert list(table["option_0"]) == [-50.0] and list(table["option_1"]) == [900.0]
        assert any("Selected: CPI release +\\$900" in c.value for c in app.caption)
        assert any("Leaving out 1 special session" in c.value for c in app.caption)

    def test_a_kind_the_current_configuration_sits_out_starts_unticked(self, monkeypatch):
        """The job opens as the current configuration trades, so a square
        made current with the kind switched off is on the grid again."""
        app = self.app(monkeypatch, job(), current_skips=["cpi"])
        assert app.checkbox(key="tune_special_j_cpi").value is False
        assert self.read(app)["skip_events"] == ["cpi"]
        assert list(app.dataframe[0].value["status"]) == ["left out"]
        app.checkbox(key="tune_special_j_cpi").check().run()
        assert self.read(app)["skip_events"] == []

    def test_a_kind_no_session_is_follows_the_current_configuration(self, monkeypatch):
        """A job replayed with no days off keeps the current configuration's
        rule for a kind it never met, so Set as current does not drop it."""
        app = self.app(monkeypatch, job(), current_skips=["geo"])
        assert [box.key for box in app.checkbox] == ["tune_special_j_cpi"]
        assert self.read(app)["skip_events"] == ["geo"]
        assert any("No session here is a Geopolitical shock" in c.value for c in app.caption)
        app.checkbox(key="tune_special_j_cpi").uncheck().run()
        assert self.read(app)["skip_events"] == ["cpi", "geo"]

    def test_a_job_with_no_special_session_reads_as_the_current_configuration(
        self, monkeypatch
    ):
        self.ROWS = []
        app = self.app(monkeypatch, job(), current_skips=["cpi", "geo"])
        assert not app.checkbox
        assert self.read(app)["skip_events"] == ["cpi", "geo"]

    def test_a_kind_the_job_sat_out_cannot_be_put_back(self, monkeypatch):
        app = self.app(monkeypatch, job(skip_events=["cpi"]))
        [box] = app.checkbox
        assert box.disabled and box.value is False
        assert list(app.dataframe[0].value["status"]) == ["never traded"]
        # Never traded, so no option has a profit for it, only "—".
        assert list(app.dataframe[0].value["option_0"]) == [None]
        assert self.read(app)["skip_events"] == ["cpi"]


def _picker_app() -> None:
    """The job picker and the special-day switches, without the rest of the
    results drawn under them."""
    import streamlit as st

    from ml_lab import app as ml_app

    switches = ml_app._render_tuning_special_days

    class Drawn(Exception):
        pass

    def then_stop(job):
        switches(job)
        raise Drawn

    ml_app._render_tuning_special_days = then_stop
    try:
        ml_app._render_tuning_results(st.session_state["jobs"])
    except Drawn:
        pass
    finally:
        ml_app._render_tuning_special_days = switches


class TestJobName:
    """A job's name carries what its results open on (2026-12-12, the user's:
    "it seems to be off"): the same sessions left out, every dataset swept."""

    ROWS = TestTuningSwitches.ROWS

    @pytest.fixture
    def ml_app(self, monkeypatch):
        from ml_lab import app as ml_app

        monkeypatch.setattr(ml_app, "_tuning_special_sessions", lambda spec_json: self.ROWS)
        monkeypatch.setattr(ml_app, "_tuning_special_rows", lambda spec_json: (self.ROWS, {}))
        monkeypatch.setattr(ml_app, "_render_tuning_dataset_controls", lambda job: None)
        # The days are what these are about: read as replayed, before any
        # spread and slippage (`TestSpreadAndSlippage`).
        monkeypatch.setattr(ml_app.sim_tuning, "COST_BPS", 0.0)
        return ml_app

    def skips(self, record, *kinds) -> None:
        from dataclasses import asdict, replace

        from agent_stonks import base_configs
        from ml_lab import tuning as tu

        own = tu.make_config(record["spec"]["base"], {})
        base_configs.set_base(asdict(replace(own, skip_events=kinds)))

    def test_it_says_the_best_profit_and_the_best_sharpe(self, ml_app):
        record = job()
        self.skips(record)
        name = ml_app._tuning_job_label(record, markdown=False)
        # 0.3's $800 over two sessions, and its Sharpe: 400 / 707.1 x sqrt(252).
        assert "+$400.00/day · best Sharpe 8.98 · " in name
        assert "combinations swept" not in name
        assert "+\\$400.00/day" in ml_app._tuning_job_label(record)

    def test_the_days_the_current_configuration_sits_out_are_left_out_of_it(self, ml_app):
        """The results open without them, so the name is read without them."""
        record = job()
        self.skips(record, "cpi")
        # 0.5's $400 on the ordinary day, over both: the CPI morning sat out.
        assert "+$200.00/day" in ml_app._tuning_job_label(record, markdown=False)

    def test_a_grid_part_way_through_a_new_dataset_says_so(self, ml_app):
        record = job()
        self.skips(record)
        record["spec"]["datasets"].append({**record["spec"]["datasets"][0], "name": "w2"})
        record["cells"]["w2"] = [cell(0.5, [0.0, 400.0])]
        name = ml_app._tuning_job_label(record, markdown=False)
        assert "+$187.50/day" in name and "only 1 of 2 combinations swept" in name
        record["cells"]["w2"] = []  # no combination has a sum yet
        assert "/day" not in ml_app._tuning_job_label(record, markdown=False)

    def test_the_name_follows_the_switches_and_the_pick_survives_a_new_name(self, ml_app):
        from streamlit.testing.v1 import AppTest

        first, second = job(), job()
        second["job_id"] = "k"
        second["created_at"] = "2026-06-20T10:00:00+00:00"
        self.skips(first)
        app = AppTest.from_function(_picker_app, default_timeout=30)
        app.session_state["jobs"] = [first, second]
        app.run()
        assert not app.exception, app.exception
        [box] = app.radio
        assert box.value == "j" and "+\\$400.00/day" in box.options[0]
        app.checkbox(key="tune_special_j_cpi").uncheck().run()
        [box] = app.radio
        assert "+\\$200.00/day" in box.options[0] and "+\\$400.00/day" in box.options[1]
        # The job picked is swept further before the page hears of the pick.
        picked = box.set_value("k")
        second["cells"]["w1"][0] = cell(0.3, [2_000.0, -100.0])
        app.session_state["jobs"] = [first, second]
        picked.run()
        assert not app.exception, app.exception
        [box] = app.radio
        assert box.value == "k" and "+\\$950.00/day" in box.options[1]
        assert app.session_state["tune_selected_job"] == "k"

    def test_the_list_is_filtered_by_the_words_of_a_name(self, ml_app):
        from streamlit.testing.v1 import AppTest

        first, second = job(), job()
        second["job_id"] = "k"
        second["spec"]["base"]["ticker"] = "MU"
        self.skips(first)
        app = AppTest.from_function(_picker_app, default_timeout=30)
        app.session_state["jobs"] = [first, second]
        app.run()
        app.text_input[0].input("mu highlow").run()
        [box] = app.radio
        assert len(box.options) == 1 and "**MU**" in box.options[0]
        assert box.value is None and app.session_state["tune_selected_job"] == "j"
        box.set_value("k").run()
        assert not app.exception, app.exception
        assert app.session_state["tune_selected_job"] == "k"
        # Picked: every job is listed again, the filter cleared.
        assert app.radio[0].value == "k" and len(app.radio[0].options) == 2
        app.text_input[0].input("foreground").run()
        assert not app.radio and any("No job matches" in c.value for c in app.caption)

    def test_the_model_is_named_in_its_colour(self, ml_app):
        record = job()
        self.skips(record)
        model = ml_app._apple_model_label(record["spec"]["base"]["model_key"])
        color = ml_app._ml_model_text_color(record["spec"]["base"]["model_key"])
        assert f':color[{model}]{{foreground="{color}"}} · ' in ml_app._tuning_job_label(record)
        plain = ml_app._tuning_job_label(record, markdown=False)
        assert f" · {model} · " in plain and "foreground" not in plain


def _results_app() -> None:
    import streamlit as st

    from ml_lab import app as ml_app

    ml_app._render_tuning_results(st.session_state["jobs"])


class TestSpreadAndSlippage:
    """The setting over the results (2026-12-29, the user's): that many basis
    points of every buy and sell come out of all that is read below it."""

    @pytest.fixture
    def app(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        from ml_lab import app as ml_app

        monkeypatch.setattr(ml_app, "_tuning_special_sessions", lambda spec_json: [])
        monkeypatch.setattr(ml_app, "_tuning_special_rows", lambda spec_json: ([], {}))
        monkeypatch.setattr(ml_app, "_render_tuning_dataset_controls", lambda job: None)
        record = job()
        record["spec"]["base"]["position_pct"] = 95.0
        # 0.3 makes a little more than 0.5 as replayed, over ten times the trades.
        for cell_, made, trips in zip(record["cells"]["w1"], (400.0, 390.0), (20, 2)):
            cell_.update(
                profit=made, return_pct=made / 100.0, days_traded=2, trades=trips,
                sells=trips, round_trips=trips, wins=trips // 2,
                daily=dict(zip(DAYS, (0.6 * made, 0.4 * made))),
                day_counts={day: {"buys": trips // 2, "sells": trips // 2,
                                  "round_trips": trips // 2, "wins": trips // 4}
                            for day in DAYS},
            )
        app = AppTest.from_function(_results_app, default_timeout=60)
        app.session_state["jobs"] = [record]
        app.run()
        assert not app.exception, app.exception
        return app

    @staticmethod
    def best(app) -> dict:
        """The options table's best-profit row."""
        table = next(d.value for d in app.dataframe if "option" in d.value)
        return next(row for row in table.to_dict("records") if "profit" in str(row["option"]))

    def test_it_starts_at_one_basis_point_and_says_so(self, app):
        assert app.number_input(key="tune_cost_bps").value == 1.0
        assert any("after 1 bp a side of spread and slippage" in c.value for c in app.caption)
        # 0.5: $390 less a round trip of $9,500 a session, both sides at 1 bp.
        assert self.best(app)["profit"] == pytest.approx(195.0 - 1.92, abs=0.02)
        assert "+\\$193.0" in app.radio[0].options[0]

    def test_none_of_it_is_the_job_as_replayed(self, app):
        app.number_input(key="tune_cost_bps").set_value(0.0).run()
        assert not app.exception, app.exception
        assert self.best(app)["profit"] == pytest.approx(200.0)
        assert "+\\$200.00/day" in app.radio[0].options[0]
        assert not any("spread and slippage" in c.value for c in app.caption)

    def test_more_of_it_costs_more_and_leaves_the_win_rate(self, app):
        before = self.best(app)
        app.number_input(key="tune_cost_bps").set_value(5.0).run()
        assert not app.exception, app.exception
        after = self.best(app)
        assert after["profit"] == pytest.approx(195.0 - 9.61, abs=0.02)
        assert after["sharpe"] != before["sharpe"] and after["win_rate"] == before["win_rate"]


class TestForecastBreach:
    """Which sessions traded outside their morning forecast (2026-12-03): what
    the Tuning tab's breach-day switches sort a job's sessions by."""

    MADE = "2026-10-14 09:34"   # the forecast is made at the close of 9:34

    @staticmethod
    def bar(hhmm: str, high: float, low: float) -> dict:
        """A stored minute bar, stamped in UTC as the store keeps them (EDT)."""
        hour, minute = map(int, hhmm.split(":"))
        return {"t": f"2026-10-14T{hour + 4:02d}:{minute:02d}:00Z", "h": high, "l": low}

    def test_a_session_inside_its_forecast_is_a_no_breach_day(self):
        bars = [self.bar("09:40", 104.0, 101.0), self.bar("15:59", 109.5, 103.0)]
        read = sd.forecast_breach(bars, 110.0, 100.0, self.MADE)
        assert read == {"kind": sd.NO_BREACH, "high": None, "low": None,
                        "top": 109.5, "bottom": 101.0}

    def test_the_first_bar_through_each_side_is_named(self):
        bars = [self.bar("10:15", 110.5, 108.0), self.bar("11:00", 111.0, 107.0),
                self.bar("13:20", 104.0, 99.5)]
        read = sd.forecast_breach(bars, 110.0, 100.0, self.MADE)
        assert read["kind"] == sd.BREACH
        assert (read["high"], read["low"]) == ("10:15", "13:20")
        assert (read["top"], read["bottom"]) == (111.0, 99.5)

    def test_the_opening_window_and_the_after_hours_do_not_count(self):
        """The window is inside the forecast by its 9:35 clip; 16:00 on is not
        the session any trader reads."""
        bars = [self.bar("09:31", 112.0, 98.0), self.bar("09:34", 111.0, 99.0),
                self.bar("12:00", 105.0, 104.0), self.bar("16:00", 115.0, 95.0)]
        read = sd.forecast_breach(bars, 110.0, 100.0, self.MADE)
        assert read["kind"] == sd.NO_BREACH
        assert (read["top"], read["bottom"]) == (105.0, 104.0)

    def test_no_bars_is_no_breach_and_no_extremes(self):
        read = sd.forecast_breach([], 110.0, 100.0, self.MADE)
        assert read["kind"] == sd.NO_BREACH and read["top"] is None

    def test_both_kinds_are_labelled(self):
        assert set(sd.BREACH_LABELS) == set(sd.BREACH_KINDS) == {sd.BREACH, sd.NO_BREACH}
