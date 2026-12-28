"""⏰ Start at session start: the stream 5 minutes before the next open, an agent
started meanwhile 2 minutes before it (`agent_stonks.session_start`)."""
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
import requests

from agent_stonks import clock, email_stop, session_start, session_store, stream, ui
from agent_stonks.agent import sell_everything_and_stop, stop_agent
from agent_stonks.apple_trader import AppleTraderConfig
from agent_stonks.orchestra import build_orchestra_config
from agent_stonks.state import AppState

REAL_LAUNCH = session_start._launch

EVENING = datetime(2026, 12, 28, 5, 40, tzinfo=timezone.utc)  # Mon 00:40 ET
STREAM_AT = datetime(2026, 12, 28, 14, 25, tzinfo=timezone.utc)
AGENT_AT = datetime(2026, 12, 28, 14, 28, tzinfo=timezone.utc)
CONNECTION = {"feed": "iex", "timeframe": "1Min", "data_source": "finnhub", "history_feed": "auto"}
KEYS = {"key": "k", "secret": "s", "finnhub_token": "f"}


class Clock:
    def __init__(self, now):
        self.now = now


@pytest.fixture
def at(monkeypatch):
    hands = Clock(EVENING)
    monkeypatch.setattr(clock, "now", lambda: hands.now)
    return hands


@pytest.fixture
def shown(monkeypatch):
    said = {name: [] for name in ("info", "success", "warning", "error", "caption")}
    for name, texts in said.items():
        monkeypatch.setattr(ui.st, name, lambda text, *a, _t=texts, **k: _t.append(text))
    monkeypatch.setattr(ui.st, "session_state", {})
    return said


class Starts:
    """Stands in for the stream and agent starters, recording their calls."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.stream_ok = True
        self.agent_raises: "Exception | None" = None
        self.during = lambda: None

    def stream(self, state, syms, key, secret, feed, timeframe, **kw):
        self.calls.append(("stream", syms, dict(key=key, secret=secret, feed=feed,
                                                timeframe=timeframe, **kw)))
        self.during()
        if not self.stream_ok:
            state.stream_start_error = ValueError("Empty history for MU")
        return self.stream_ok

    def agent(self, state, syms, **kw):
        self.calls.append(("agent", syms, kw))
        self.during()
        if self.agent_raises:
            raise self.agent_raises
        state.agent_running = True
        return True

    @property
    def names(self):
        return [call[0] for call in self.calls]


@pytest.fixture
def starts(monkeypatch):
    fake = Starts()
    monkeypatch.setattr(ui, "_start_live_session", fake.stream)
    monkeypatch.setattr(ui, "_start_agent", fake.agent)
    monkeypatch.setattr(session_store, "save", lambda *a, **k: None)
    return fake


def agent_settings(**changed) -> dict:
    return {
        "personality": "apple_trader", "provider": "openai", "model": "",
        "apple_config": AppleTraderConfig(ticker="AAPL"), "trading_mode_choice": "alpaca_paper",
        "starting_budget": 5_000.0, "continue_today": True, "alpaca_key": "k",
        "alpaca_secret": "s", "feed": "iex", "data_source": "finnhub", "finnhub_token": "f",
        "history_feed": "auto", **changed,
    }


def planned(*parts, syms=("AAPL",)) -> AppState:
    app = AppState()
    ui._plan_stream_start(app, list(syms), KEYS, CONNECTION)
    if "agent" in parts:
        ui._plan_agent_start(app, list(syms), agent_settings())
    return app


# --- when -------------------------------------------------------------------------

@pytest.mark.parametrize("now, opens", [
    ("2026-12-28T05:40", "2026-12-28T14:30"),  # the night before, already Monday in New York
    ("2026-12-28T14:27", "2026-12-28T14:30"),  # inside the last five minutes
    ("2026-12-28T14:30", "2026-12-29T14:30"),  # the bell itself: the next session's
    ("2026-12-28T17:00", "2026-12-29T14:30"),
    ("2026-12-24T22:00", "2026-12-28T14:30"),  # Christmas and a weekend
    ("2026-12-31T22:00", "2027-01-04T14:30"),  # New Year's Day is a Friday
    ("2027-03-12T22:00", "2027-03-15T13:30"),  # daylight saving starts in between
])
def test_the_next_open(now, opens):
    utc = lambda text: datetime.fromisoformat(text).replace(tzinfo=timezone.utc)
    assert session_start.next_open(utc(now)) == utc(opens)


def test_the_day_is_named_only_when_it_is_another():
    assert session_start.when(STREAM_AT, EVENING) == "09:25 ET"
    assert session_start.when(STREAM_AT, EVENING - timedelta(days=2)) == "Mon 28 Dec 09:25 ET"


# --- the two starts ------------------------------------------------------------------

def test_the_stream_at_0925_and_the_agent_at_0928(at, shown, starts):
    app = planned("agent")
    session_start._tick(app)
    at.now = STREAM_AT - timedelta(seconds=1)
    session_start._tick(app)
    assert starts.calls == []

    at.now = STREAM_AT
    session_start._tick(app)
    session_start._tick(app)
    assert starts.calls == [("stream", ["AAPL"], {
        "key": "k", "secret": "s", "finnhub_token": "f", **CONNECTION,
    })]

    at.now = AGENT_AT - timedelta(seconds=1)
    session_start._tick(app)
    assert starts.names == ["stream"]
    at.now = AGENT_AT
    session_start._tick(app)
    session_start._tick(app)
    assert starts.names == ["stream", "agent"]
    assert starts.calls[1][2] == agent_settings()  # as on screen when it was pressed
    assert "as planned" in app.agent_log[-1]["text"]
    assert not session_start.waiting(app) and not session_start.PLAN_PATH.exists()


def test_without_start_agent_only_the_stream_starts(at, shown, starts):
    app = planned()
    at.now = AGENT_AT + timedelta(minutes=5)
    session_start._tick(app)
    session_start._tick(app)
    assert starts.names == ["stream"]


def test_an_orchestra_comes_back_from_plain_data(at, shown, starts):
    """The plan outlives a code save, after which the config's class is another."""
    config = build_orchestra_config(["AAPL:highlow", "MU:highlow"], AppleTraderConfig())
    app = planned(syms=("AAPL", "MU"))
    ui._plan_agent_start(app, ["AAPL", "MU"], agent_settings(personality="orchestra", apple_config=config))
    assert isinstance(session_start.plan_of(app)["agent"]["apple_config"], dict)
    at.now = AGENT_AT
    session_start._tick(app)
    session_start._tick(app)
    assert starts.calls[1][2]["apple_config"] == config


def test_the_agent_waits_only_while_the_stream_is_the_plans(at, shown, starts):
    assert not session_start.holds_agent(AppState())
    app = planned()
    assert session_start.holds_agent(app)
    at.now = STREAM_AT + timedelta(minutes=1)
    session_start._tick(app)  # the stream is up; the agent's time is 09:28
    assert session_start.holds_agent(app)
    at.now = AGENT_AT
    assert not session_start.holds_agent(app)


def test_start_agent_streams_the_symbols_on_screen(at, shown, starts):
    app = planned(syms=("AAPL",))
    ui._plan_agent_start(app, ["AAPL", "MU"], agent_settings())
    at.now = STREAM_AT
    session_start._tick(app)
    assert starts.calls[0][1] == ["AAPL", "MU"]


def test_a_setup_that_cannot_start_is_refused_at_the_click(at, shown, starts):
    app = planned(syms=("MU",))
    ui._plan_agent_start(app, ["MU"], agent_settings())
    assert "add AAPL to the symbols" in shown["error"][0]
    assert not session_start.waiting(app, "agent")


def test_planning_the_stream_again_keeps_the_agent(at, shown, starts):
    app = planned("agent")
    ui._plan_stream_start(app, ["AAPL", "NVDA"], KEYS, CONNECTION)
    plan = session_start.plan_of(app)
    assert plan["stream"]["symbols"] == ["AAPL", "NVDA"] and plan["agent"] is not None


# --- when it does not go as planned -----------------------------------------------------

def _retry_now(app):
    session_start.plan_of(app)["retry_at"] = 0


def test_a_stream_that_fails_is_tried_again_and_the_agent_waits_for_it(at, shown, starts):
    app = planned("agent")
    starts.stream_ok = False
    at.now = AGENT_AT
    session_start._tick(app)
    session_start._tick(app)  # not before RETRY_SEC
    assert starts.names == ["stream"]
    ui._session_start_status(app)
    assert "Empty history for MU" in shown["warning"][0]

    _retry_now(app)
    starts.stream_ok = True
    session_start._tick(app)
    session_start._tick(app)
    assert starts.names == ["stream", "stream", "agent"]


def test_an_agent_that_finds_no_connection_is_tried_again(at, shown, starts):
    app = planned("agent")
    at.now = AGENT_AT
    session_start._tick(app)
    starts.agent_raises = ui.NoConnection("Alpaca LIVE did not answer")
    session_start._tick(app)
    assert session_start.plan_of(app)["error"] == "Alpaca LIVE did not answer"
    starts.agent_raises = None
    _retry_now(app)
    at.now = AGENT_AT + timedelta(minutes=10)
    session_start._tick(app)
    assert "later than the 09:28 ET planned" in app.agent_log[-1]["text"]


def test_a_mac_that_slept_through_it_starts_when_it_wakes(at, shown, starts):
    app = planned("agent")
    at.now = AGENT_AT + timedelta(hours=1)
    session_start._tick(app)
    session_start._tick(app)
    assert starts.names == ["stream", "agent"]


def test_after_the_close_nothing_starts_and_the_sidebar_says_so(at, shown, starts):
    app = planned("agent")
    at.now = datetime(2026, 12, 28, 21, 0, tzinfo=timezone.utc)  # 16:00 ET
    session_start._tick(app)
    assert starts.calls == [] and not session_start.waiting(app)
    ui._session_start_status(app)
    assert "the stream and the agent never started" in shown["warning"][0]
    assert not session_start.holds_agent(app)


def test_a_refusal_at_its_time_is_reported_not_retried(at, shown, starts):
    app = planned()
    ui._plan_agent_start(app, ["AAPL"], agent_settings())
    session_start.plan_of(app)["agent"]["symbols"] = ["MU"]
    at.now = AGENT_AT
    session_start._tick(app)
    session_start._tick(app)
    assert starts.names == ["stream"] and not session_start.waiting(app)
    assert "add AAPL to the symbols" in session_start.note_of(app)


# --- cancelling ---------------------------------------------------------------------------

def test_stop_agent_cancels_only_the_agent(at, shown, starts):
    app = planned("agent")
    assert session_start.cancel(app, "agent") == ["agent"]
    assert session_start.waiting(app, "stream") and session_start.holds_agent(app)


def test_stop_cancels_both(at, shown, starts):
    app = planned("agent")
    assert session_start.cancel(app) == ["stream", "agent"]
    at.now = AGENT_AT
    session_start._tick(app)
    assert starts.calls == [] and not session_start.holds_agent(app)
    assert not session_start.PLAN_PATH.exists()


def test_start_takes_the_stream_over_and_the_agent_keeps_its_time(at, shown, starts):
    app = planned("agent")
    session_start.cancel(app, "stream")
    assert not session_start.holds_agent(app)  # ▶ Start Agent now starts at once
    session_start._tick(app)
    assert starts.calls == []
    at.now = AGENT_AT
    session_start._tick(app)
    assert starts.names == ["agent"]


def test_an_agent_stopped_while_it_was_being_started_is_stopped(at, shown, starts):
    app = planned("agent")
    at.now = AGENT_AT
    session_start._tick(app)
    starts.during = lambda: session_start.cancel(app, "agent")
    session_start._tick(app)
    assert starts.names == ["stream", "agent"]
    assert not app.agent_running
    assert "cancelled while it was being made" in app.agent_log[-1]["text"]


def test_start_agent_while_the_planned_one_is_being_started_waits_its_turn(at, shown, starts):
    """At 09:28 the plan no longer holds an agent, but a second start beside the
    first would be two agents on one ledger."""
    app = planned("agent")
    at.now = AGENT_AT
    session_start._tick(app)
    held = []
    starts.during = lambda: held.append(session_start.holds_agent(app))
    session_start._tick(app)
    assert held == [True] and not session_start.holds_agent(app)


def test_a_stream_stopped_while_it_was_loading_stays_stopped(at, shown, starts):
    app = planned("agent")
    at.now = AGENT_AT
    starts.stream_ok = False
    starts.during = lambda: session_start.cancel(app)
    session_start._tick(app)
    _retry_now(app)
    session_start._tick(app)
    assert starts.names == ["stream"]


def test_selling_everything_cancels_the_agent(at, shown, starts):
    app = planned("agent")
    sell_everything_and_stop(app)
    assert not session_start.waiting(app, "agent") and session_start.waiting(app, "stream")


def test_a_stop_email_cancels_an_agent_that_has_not_started(at, shown, starts):
    app = planned("agent")
    subject, body = email_stop.obey(app, "a@b.c", EVENING, EVENING)
    assert "Its start at the session's start was cancelled." in body
    assert not session_start.waiting(app, "agent")


# --- pages and restarts ----------------------------------------------------------------------

@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(stream, "_live_sessions", {})
    monkeypatch.setattr(stream, "_gone_since", {})


def test_a_plan_outlives_its_page_and_the_next_page_takes_it(at, shown, starts, registry):
    app = planned("agent")
    stream.register_live_session("gone", app)
    late = stream.SESSION_REAP_AFTER_SEC + 1
    stream.reap_dead_sessions(lambda sid: False, now=0.0)
    assert stream.reap_dead_sessions(lambda sid: False, now=late) == []
    assert stream.adopt_orphaned_session("new", lambda sid: False) is app

    session_start.cancel(app)
    stream.reap_dead_sessions(lambda sid: False, now=late)
    assert stream.reap_dead_sessions(lambda sid: False, now=3 * late) == ["new"]


def test_a_restart_goes_on_with_the_plan(at, shown, starts):
    before = planned("agent")
    assert "\"k\"" not in session_start.PLAN_PATH.read_text()  # no credentials on disk

    after = AppState()
    ui._rearm_session_start(after, KEYS)
    assert session_start.waiting(after, "stream") and session_start.waiting(after, "agent")
    at.now = AGENT_AT
    session_start._tick(after)
    session_start._tick(after)
    assert starts.names == ["stream", "agent"]
    assert starts.calls[1][2]["apple_config"] == AppleTraderConfig(ticker="AAPL")
    assert before is not after


def test_a_restart_with_automatic_resume_unticked_drops_it(at, shown, starts):
    planned("agent")
    ui.st.session_state[ui.AUTO_RESUME_KEY] = False
    after = AppState()
    ui._rearm_session_start(after, KEYS)
    assert not session_start.waiting(after) and not session_start.PLAN_PATH.exists()


def test_a_restart_without_keys_says_so(at, shown, starts):
    planned("agent")
    after = AppState()
    ui._rearm_session_start(after, {**KEYS, "key": ""})
    assert not session_start.waiting(after)
    assert "ALPACA_API_KEY" in session_start.note_of(after)


def test_dummy_data_never_takes_the_plan(at, shown, starts):
    planned("agent")
    ui.st.session_state[ui.DUMMY_DATA_KEY] = True
    after = AppState()
    ui._rearm_session_start(after, KEYS)
    assert not session_start.waiting(after) and session_start.PLAN_PATH.exists()


# --- the thread ---------------------------------------------------------------------------------

@pytest.fixture
def threads(monkeypatch):
    monkeypatch.setattr(session_start, "_launch", REAL_LAUNCH)
    monkeypatch.setattr(session_start, "TICK_SEC", 0.01)
    yield
    for thread, app in session_start._threads():
        session_start.cancel(app)
        thread.join(2)


def _until(true, timeout=3.0):
    end = time.monotonic() + timeout
    while not true() and time.monotonic() < end:
        time.sleep(0.01)
    assert true()


def test_the_thread_starts_both_and_ends(at, shown, starts, threads):
    app = planned("agent")
    (watching, _), = session_start._threads()
    time.sleep(0.05)
    assert starts.calls == []
    at.now = AGENT_AT
    _until(lambda: starts.names == ["stream", "agent"])
    watching.join(2)
    assert not watching.is_alive() and session_start._threads() == []

    ui._plan_stream_start(app, ["AAPL"], KEYS, CONNECTION)  # and again, for tomorrow
    assert len(session_start._threads()) == 1


def test_an_error_does_not_end_the_thread(at, shown, starts, threads, monkeypatch):
    monkeypatch.setattr(session_start, "RETRY_SEC", 0.0)
    app = planned()
    fails = iter([requests.exceptions.ConnectionError("down")])

    def during():
        for exc in fails:
            raise exc

    starts.during = during
    at.now = STREAM_AT
    _until(lambda: starts.names == ["stream", "stream"] and not session_start.waiting(app))


def test_a_new_page_in_the_same_process_never_doubles_the_plan(at, shown, starts, threads):
    """After a code save the registries are empty and the plan is on disk, as
    after a restart -- but its thread is still there."""
    app = planned("agent")
    second = AppState()
    ui._rearm_session_start(second, KEYS)
    assert not session_start.waiting(second)
    assert session_start.orphaned(lambda sid: True) is None  # its page is still open
    assert session_start.orphaned(lambda sid: False) is app
    session_start.shown_by(app, "new")
    assert session_start.orphaned(lambda sid: sid == "new") is None


# --- the page --------------------------------------------------------------------------------------

def test_the_sidebar_says_what_is_planned(at, shown, starts):
    app = planned("agent")
    shown["info"].clear()
    ui._session_start_status(app)
    said, = shown["info"]
    assert "The live stream (AAPL) starts 09:25 ET; ⏹ Stop cancels it." in said
    assert "Apple Trader" in said and "starts 09:28 ET on " in said
    assert "⏹ Stop Agent cancels it." in said
    assert ui._agent_status_text(app).startswith("⏰ starts 09:28 ET")


def test_nothing_without_a_plan(shown):
    ui._session_start_status(AppState())
    assert not any(shown.values())


def test_the_buttons_in_the_page(monkeypatch):
    """The real page: ⏰ plans the stream, ▶ Start Agent waits for it, ⏹ Stop
    cancels both; nothing is started."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(clock, "now", lambda: EVENING)
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_SECRET", "s")
    for name in ("_session_timer", "_page_watchdog", "_trade_sound_fragment"):
        monkeypatch.setattr(ui, name, lambda: None)  # components AppTest has none of
    refuse = lambda *a, **k: pytest.fail("started at once")
    monkeypatch.setattr(ui, "_start_live_session", refuse)
    monkeypatch.setattr(ui, "launch_apple_trader", refuse)
    page = AppTest.from_string("from agent_stonks.ui import build_ui\nbuild_ui()", default_timeout=60)
    page.session_state["agent_llm_personality"] = "apple_trader"
    page.run()
    order = [b.key for b in page.sidebar.button if str(b.key).startswith("stream_")]
    assert order == ["stream_start", "stream_start_at_open", "stream_stop"]

    page.button(key="stream_start_at_open").click().run()
    app = page.session_state["app_state"]
    assert not page.exception and session_start.waiting(app, "stream")
    page.button(key="agent_start").click().run()
    assert not page.exception
    assert session_start.plan_of(app)["agent"]["personality"] == "apple_trader"
    page.button(key="stream_stop").click().run()
    assert not page.exception and not session_start.waiting(app)
