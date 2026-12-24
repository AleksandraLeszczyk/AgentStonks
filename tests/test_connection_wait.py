"""Waiting for the connection instead of failing: the sidebar's connection
line, and starts that go ahead once it is back.

2026-12-15: the connection dropped 07:04–07:53 PT. After a restart in that
window, ▶ Start aborted on the history load and ▶ Start Agent died in the
Agent tab on a `requests.ConnectionError` from Alpaca's account check."""
import time
from datetime import datetime, timezone

import pytest
import requests

from agent_stonks import clock, connectivity, rule_agent, session_store, ui
from agent_stonks.agent import stop_agent
from agent_stonks.apple_trader import AppleTraderConfig
from agent_stonks.performance import compute_equity_curve
from agent_stonks.trading_mode import VenueUnreachable
from agent_stonks.trading_rest import TradingError

NOW = datetime(2026, 12, 15, 15, 48, tzinfo=timezone.utc)  # 10:48 ET

# The chain the Agent tab died on, as requests raises it.
DNS_FAILURE = requests.exceptions.ConnectionError(
    "HTTPSConnectionPool(host='api.alpaca.markets', port=443): Max retries exceeded "
    "with url: /v2/account (Caused by NameResolutionError(\"<urllib3.connection."
    "HTTPSConnection object at 0x13437c830>: Failed to resolve 'api.alpaca.markets' "
    "([Errno 8] nodename nor servname provided, or not known)\"))"
)


@pytest.fixture(autouse=True)
def frozen_clock(monkeypatch):
    monkeypatch.setattr(clock, "now", lambda: NOW)


@pytest.fixture
def offline(monkeypatch):
    """No connection, as the probe finds it."""
    monkeypatch.setattr(connectivity, "_probe", lambda: (False, "api.alpaca.markets: [Errno 8]"))
    connectivity.probe_now()
    yield
    connectivity._reset_for_tests(online=True)


@pytest.fixture
def shown(monkeypatch):
    said = {name: [] for name in ("info", "success", "warning", "error", "caption")}
    for name, texts in said.items():
        monkeypatch.setattr(ui.st, name, lambda text, *a, _t=texts, **k: _t.append(text))
    monkeypatch.setattr(ui.st, "session_state", {})
    return said


# --- telling the network from an answer -------------------------------------

class TestIsConnectionError:
    def test_the_agent_tab_s_traceback(self):
        assert connectivity.is_connection_error(DNS_FAILURE)

    def test_a_cause_deep_in_the_chain(self):
        try:
            try:
                raise OSError(8, "nodename nor servname provided, or not known")
            except OSError as exc:
                raise RuntimeError("every bar source failed for MU") from exc
        except RuntimeError as outer:
            assert connectivity.is_connection_error(outer)

    def test_yfinance_s_curl_timeouts(self):
        exc = Exception(
            "Failed to perform, curl: (28) Resolving timed out after 30001 milliseconds."
        )
        assert connectivity.is_connection_error(exc)

    def test_timeouts(self):
        assert connectivity.is_connection_error(requests.exceptions.ReadTimeout())

    @pytest.mark.parametrize("exc", [
        TradingError("Alpaca LIVE POST /v2/orders failed (403): insufficient buying power"),
        ValueError("could not convert string to float"),
        KeyError("c"),
        None,
    ])
    def test_answers_and_bugs_are_not(self, exc):
        assert not connectivity.is_connection_error(exc)

    def test_describe_names_the_host(self):
        assert connectivity.describe(DNS_FAILURE) == "api.alpaca.markets unreachable"


class TestStatus:
    def test_an_outage_and_its_end(self, monkeypatch):
        answers = iter([(False, "no route"), (False, "no route"), (True, "")])
        monkeypatch.setattr(connectivity, "_probe", lambda: next(answers))

        down = connectivity.probe_now()
        assert not down.online and down.error == "no route"
        still = connectivity.probe_now()
        assert still.since == down.since  # the outage's start, not the last probe
        back = connectivity.probe_now()
        assert back.online and back.last_outage == (down.since, back.since)

    def test_status_never_blocks_and_probes_in_the_background(self, monkeypatch):
        started = []
        monkeypatch.setattr(connectivity, "_probe_in_background", lambda: started.append(1))
        connectivity._reset_for_tests(online=True)
        monkeypatch.setattr(connectivity, "_probed_at", time.monotonic() - 3600)

        assert connectivity.status().online
        assert started == [1]

    def test_check_waits_for_a_fresh_probe(self, monkeypatch):
        monkeypatch.setattr(connectivity, "_probe", lambda: (False, "no route"))
        monkeypatch.setattr(connectivity, "_probed_at", time.monotonic() - 3600)
        assert not connectivity.check().online
        assert not connectivity.status().online  # recorded

    def test_check_counts_a_hanging_resolver_as_no_connection(self, monkeypatch):
        release = __import__("threading").Event()

        def hang():
            release.wait(5)
            return True, ""

        monkeypatch.setattr(connectivity, "_probe", hang)
        monkeypatch.setattr(connectivity, "_probed_at", time.monotonic() - 3600)
        try:
            assert not connectivity.check(timeout=0.1).online
        finally:
            release.set()

    def test_only_a_connection_failure_asks_for_a_probe(self, monkeypatch):
        started = []
        monkeypatch.setattr(connectivity, "_probe_in_background", lambda: started.append(1))
        assert not connectivity.note_failure(ValueError("bug"))
        assert connectivity.note_failure(DNS_FAILURE)
        assert started == [1]


# --- ▶ Start Agent ------------------------------------------------------------

@pytest.fixture
def launches(monkeypatch):
    configs: list = []

    def loop(state, tracker, config, cycle_sec, stop_event):
        stop_event.wait()
        state.agent_running = False

    def launch(state, tracker, config=None, cycle_sec=60):
        configs.append(config)
        rule_agent.launch(
            state, tracker, "apple_trader", config.ticker,
            target=loop, args=(state, tracker, config, cycle_sec), stop_agent=stop_agent,
        )

    monkeypatch.setattr(ui, "launch_apple_trader", launch)
    monkeypatch.setattr(session_store, "save", lambda *a, **k: None)
    monkeypatch.setattr(session_store, "archive", lambda *a, **k: None)
    yield configs


@pytest.fixture
def state():
    app = ui.AppState()
    app.set_symbols(["AAPL"])
    app.api_key = "k"  # the stream is up
    yield app
    stop_agent(app)


def _settings(**overrides) -> dict:
    return {
        "personality": "apple_trader", "provider": "openai", "model": "",
        "apple_config": AppleTraderConfig(), "trading_mode_choice": "local",
        "starting_budget": 10_000.0, **overrides,
    }


def _unreachable(mode):
    raise VenueUnreachable("Alpaca LIVE did not answer (api.alpaca.markets unreachable)")


def test_an_unreachable_account_stops_nothing_and_raises(state, shown, launches, monkeypatch):
    assert ui._start_agent(state, ["AAPL"], continue_today=True, **_settings())
    stop_event, tracker = state.agent_stop_event, state.decision_tracker
    monkeypatch.setattr(ui, "resolve_broker", _unreachable)

    with pytest.raises(ui.NoConnection, match="api.alpaca.markets"):
        ui._start_agent(
            state, ["AAPL"], continue_today=True,
            **_settings(trading_mode_choice="alpaca_live"),
        )

    # The run there was goes on, on the ledger it had: a refresh over a dropped
    # connection must not leave a position without its stop.
    assert state.agent_running and not stop_event.is_set()
    assert state.decision_tracker is tracker and state.trading_mode == "local"
    assert len(launches) == 1


def test_a_stream_that_cannot_load_raises_too(shown, launches, monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_SECRET", "s")
    app = ui.AppState()

    def no_history(state, *a, **k):
        state.stream_start_error = DNS_FAILURE
        return False

    monkeypatch.setattr(ui, "_start_live_session", no_history)
    with pytest.raises(ui.NoConnection):
        ui._start_agent(app, ["MU"], continue_today=True, **_settings(
            apple_config=AppleTraderConfig(ticker="MU"),
        ))
    assert not app.agent_running and launches == []


def test_the_stream_does_not_try_while_known_to_be_offline(offline, shown, monkeypatch):
    def fetch(*a, **k):
        pytest.fail("fetched while offline")

    monkeypatch.setattr(ui.bar_history, "resolve_history_feed", fetch)
    monkeypatch.setattr(ui.bar_history, "fetch_live_bars", fetch)
    app = ui.AppState()

    assert not ui._start_live_session(app, ["MU"], "k", "s", "iex", "1Min")
    assert connectivity.is_connection_error(app.stream_start_error)
    assert "Waiting for the connection" in app.status
    assert not shown["error"]


def test_a_stream_load_that_hits_the_outage_says_wait_not_failed(shown, monkeypatch):
    monkeypatch.setattr(ui.bar_history, "resolve_history_feed", lambda *a, **k: "sip")

    def fetch(*a, **k):
        raise DNS_FAILURE

    monkeypatch.setattr(ui.bar_history, "fetch_live_bars", fetch)
    monkeypatch.setattr(connectivity, "_probe_in_background", lambda: None)
    app = ui.AppState()

    assert not ui._start_live_session(app, ["MU"], "k", "s", "iex", "1Min")
    assert app.stream_start_error is DNS_FAILURE
    assert app.status.startswith("📡 Waiting for the connection — could not load MU")
    assert not shown["error"]


# --- the wait and its retry -----------------------------------------------------

class Starts:
    def __init__(self):
        self.calls: list[tuple] = []
        self.fail_with: "Exception | None" = None

    def agent(self, state, syms, **kw):
        self.calls.append(("agent", syms, kw))
        if self.fail_with:
            raise self.fail_with
        state.agent_running = True
        return True


@pytest.fixture
def starts(monkeypatch):
    fake = Starts()
    monkeypatch.setattr(ui, "_start_agent", fake.agent)
    monkeypatch.setattr(ui, "append_agent_log", lambda state, entry: state.agent_log.append(entry))
    monkeypatch.setattr(session_store, "save", lambda *a, **k: None)
    return fake


def _due(app) -> None:
    for wait in app.connection_waits.values():
        wait["retry_at"] = 0


def test_a_wait_is_announced_and_kept(shown):
    app = ui.AppState()
    ui._wait_for_connection(app, "agent", "Alpaca LIVE did not answer", ["MU"], {"x": 1})

    wait = app.connection_waits["agent"]
    assert wait["kind"] == "agent" and wait["symbols"] == ["MU"] and wait["kwargs"] == {"x": 1}
    assert wait["retry_at"] > time.time()
    assert "▶ Start Agent is waiting for the connection" in shown["warning"][0]
    assert "⏹ Stop Agent cancels it" in shown["warning"][0]


def test_no_retry_while_offline(offline, shown, starts):
    app = ui.AppState()
    ui._wait_for_connection(app, "agent", "down", ["MU"], {}, announce=False)
    _due(app)

    ui._retry_connection_wait(app)

    assert starts.calls == [] and app.connection_waits["agent"]


def test_no_retry_before_it_is_due(shown, starts):
    app = ui.AppState()
    ui._wait_for_connection(app, "agent", "down", ["MU"], {}, announce=False)

    ui._retry_connection_wait(app)

    assert starts.calls == []


def test_it_goes_ahead_once_the_connection_is_back(shown, starts):
    app = ui.AppState()
    ui._wait_for_connection(app, "agent", "down", ["MU"], {"personality": "p"}, announce=False)
    _due(app)

    ui._retry_connection_wait(app)

    assert starts.calls == [("agent", ["MU"], {"personality": "p"})]
    assert app.connection_waits == {} and app.agent_running
    assert "went ahead once the connection came back" in app.agent_log[-1]["text"]
    assert shown["success"]


def test_a_retry_that_finds_no_connection_again_keeps_waiting(shown, starts):
    app = ui.AppState()
    ui._wait_for_connection(app, "agent", "down", ["MU"], {}, announce=False)
    since = app.connection_waits["agent"]["since"]
    _due(app)
    starts.fail_with = ui.NoConnection("still down")

    ui._retry_connection_wait(app)

    wait = app.connection_waits["agent"]
    assert wait["since"] == since and wait["attempts"] == 2 and wait["reason"] == "still down"
    assert wait["retry_at"] > time.time()
    assert not shown["warning"]  # said once, under the button; the sidebar keeps saying it


def test_a_stream_wait_retries_the_stream(shown, monkeypatch):
    calls = []

    def stream(state, syms, **kw):
        calls.append((syms, kw))
        return True

    monkeypatch.setattr(ui, "_start_live_session", stream)
    app = ui.AppState()
    ui._wait_for_connection(app, "stream", "down", ["MU"], {"key": "k"}, announce=False)
    _due(app)

    ui._retry_connection_wait(app)

    assert calls == [(["MU"], {"key": "k"})] and app.connection_waits == {}


def test_an_agent_wait_does_not_drop_a_stream_wait_and_goes_after_it(shown, starts, monkeypatch):
    """▶ Start Agent counts a stream whose symbols are set as up: had its wait
    replaced ▶ Start's, the agent would have started with no stream."""
    order = []

    def stream(state, syms, **kw):
        order.append("stream")
        return True

    def agent(state, syms, **kw):
        order.append("agent")
        return True

    monkeypatch.setattr(ui, "_start_live_session", stream)
    monkeypatch.setattr(ui, "_start_agent", agent)
    app = ui.AppState()
    ui._wait_for_connection(app, "stream", "down", ["MU"], {}, announce=False)
    ui._wait_for_connection(app, "agent", "down", ["MU"], {}, announce=False)
    assert set(app.connection_waits) == {"stream", "agent"}
    _due(app)

    ui._retry_connection_wait(app)

    assert order == ["stream", "agent"] and app.connection_waits == {}


def test_a_stream_still_without_connection_holds_the_agent_back(shown, starts, monkeypatch):
    def stream(state, syms, **kw):
        state.stream_start_error = DNS_FAILURE
        return False

    monkeypatch.setattr(ui, "_start_live_session", stream)
    app = ui.AppState()
    ui._wait_for_connection(app, "stream", "down", ["MU"], {}, announce=False)
    ui._wait_for_connection(app, "agent", "down", ["MU"], {}, announce=False)
    _due(app)

    ui._retry_connection_wait(app)

    assert starts.calls == [] and set(app.connection_waits) == {"stream", "agent"}
    assert app.connection_waits["stream"]["attempts"] == 2


def test_stop_cancels_only_its_own_kind():
    app = ui.AppState()
    app.connection_waits = {"stream": {"kind": "stream"}, "agent": {"kind": "refresh"}}
    ui._cancel_connection_wait(app, "agent", "refresh")
    assert set(app.connection_waits) == {"stream"}
    ui._cancel_connection_wait(app, "stream")
    assert app.connection_waits == {}


# --- the sidebar ------------------------------------------------------------------

def test_the_sidebar_says_there_is_no_connection(offline, shown, monkeypatch):
    monkeypatch.setattr(ui, "_polling_alone", lambda: False)
    app = ui.AppState()

    ui._connection_status(app)

    assert shown["warning"][0].startswith("📡 **No connection** since ")


def test_the_sidebar_says_what_waits(shown, monkeypatch):
    monkeypatch.setattr(ui, "_polling_alone", lambda: False)
    app = ui.AppState()
    ui._wait_for_connection(app, "refresh", "Alpaca LIVE did not answer", ["MU"], {}, announce=False)

    ui._connection_status(app)

    assert shown["warning"] == [
        shown["warning"][0]
    ] and "🔄 Refresh Agent waits for the connection" in shown["warning"][0]


def test_the_sidebar_asks_for_a_full_run_once_a_retry_is_due(shown, monkeypatch):
    reruns = []
    monkeypatch.setattr(ui, "_polling_alone", lambda: True)
    monkeypatch.setattr(ui.st, "rerun", lambda scope="app": reruns.append(scope))
    app = ui.AppState()
    ui._wait_for_connection(app, "agent", "down", ["MU"], {}, announce=False)

    ui._connection_status(app)
    assert reruns == []
    _due(app)
    ui._connection_status(app)
    assert reruns == ["app"]


def test_nothing_while_all_is_well(shown):
    ui._connection_status(ui.AppState())
    assert not any(shown.values())


# --- the portfolio curve ------------------------------------------------------------

def test_the_curve_skips_points_with_an_unpriced_holding():
    decisions = [{
        "ts": "2026-12-15T15:00:00+00:00", "symbol": "MU", "action": "buy",
        "price": None, "cash_after": 213.67, "positions_after": {"MU": 5.0},
    }]
    bars = {"AMD": [
        {"t": "2026-12-15T15:01:00+00:00", "c": 410.0},
        {"t": "2026-12-15T15:02:00+00:00", "c": 411.0},
    ], "MU": [{"t": "2026-12-15T15:03:00+00:00", "c": 760.0}]}

    points = compute_equity_curve(
        bars, decisions, 4000.0, datetime(2026, 12, 15, 14, 30, tzinfo=timezone.utc)
    )

    # AMD's bars came while MU had no price: no point says the account was
    # worth its cash alone.
    assert [p["ts"] for p in points] == ["2026-12-15T15:03:00+00:00"]
    assert points[0]["value"] == pytest.approx(213.67 + 5 * 760.0)


def test_a_state_from_before_the_change_is_waited_on_too(shown, monkeypatch):
    """A code save reloads ui but keeps the running page's AppState, built by
    the class as it was: no `connection_waits` on it."""
    monkeypatch.setattr(ui, "_polling_alone", lambda: False)
    app = ui.AppState()
    del app.__dict__["connection_waits"]

    ui._connection_status(app)
    ui._retry_connection_wait(app)
    ui._cancel_connection_wait(app, "agent")
    ui._wait_for_connection(app, "agent", "down", ["MU"], {}, announce=False)

    assert app.connection_waits["agent"]["kind"] == "agent"


# --- points saved before the fix ---------------------------------------------------

from agent_stonks.performance import is_unvalued, repair_unvalued_points  # noqa: E402

BAD = {"ts": "2026-12-15T15:46:55+00:00", "cash": 213.67, "position": 5.0, "value": 213.67}


def test_a_point_at_the_cash_alone_while_holding_is_unvalued():
    assert is_unvalued(BAD)
    assert not is_unvalued({**BAD, "position": 0})  # flat: cash is the value
    assert not is_unvalued({**BAD, "value": 4014.42})
    assert not is_unvalued({"ts": "x", "value": 10_050.0})  # an old point, no cash


def test_repair_carries_the_last_value_and_drops_what_has_none():
    good = {"ts": "2026-12-15T15:44:46+00:00", "cash": 213.67, "position": 5.0, "value": 4014.42}
    assert repair_unvalued_points([BAD, good, BAD]) == [good, {**BAD, "value": 4014.42}]


def test_the_chart_repairs_the_points_it_keeps(monkeypatch):
    app = ui.AppState()
    good = {"ts": "2026-12-15T15:44:46+00:00", "cash": 213.67, "position": 5.0, "value": 4014.42}
    app.agent_equity_history = [good, BAD]
    monkeypatch.setattr(ui.market_hours, "is_market_open", lambda ts=None: True)

    points = ui._merge_live_history(app, [], datetime(2026, 12, 15, 14, 30, tzinfo=timezone.utc))

    assert [p["value"] for p in points] == [4014.42, 4014.42]
    assert app.agent_equity_history[-1]["value"] == 4014.42  # saved repaired, too


def test_the_last_known_value_is_never_an_unvalued_point():
    app = ui.AppState()
    good = {"ts": "2026-12-15T15:44:46+00:00", "cash": 213.67, "position": 5.0, "value": 4014.42}
    app.agent_equity_history = [good, BAD]
    assert app._last_known_value() == 4014.42


@pytest.mark.parametrize("reload_only", [False, True])
@pytest.mark.parametrize("interrupt", ["error", "stop"])
def test_basket_changes_publish_only_after_all_symbols_succeed(shown, monkeypatch, reload_only, interrupt):
    from types import SimpleNamespace

    app = ui.AppState()
    app.set_symbols(["AMD", "MU"])
    app.api_key = app.api_secret = "old"
    app.timeframe = "1Min"
    for state in app.iter_symbol_states():
        state.bars.append({"t": "2026-10-01T14:00:00Z", "c": 20})

    def fetch(symbol, *a, **kw):
        if symbol == "MU":
            if interrupt == "error":
                raise ValueError("no history")
            ui.stop_streams(app)
        return SimpleNamespace(bars=[{"t": "2026-10-01T14:00:00Z", "c": 50}],
                               provisional=set(), settled=set(), source="sip", failures=[])

    monkeypatch.setattr(ui.bar_history, "resolve_history_feed", lambda *a: "sip")
    monkeypatch.setattr(ui.bar_history, "fetch_live_bars", fetch)
    monkeypatch.setattr(ui.bar_history, "fetch_daily", lambda *a: ([], None))
    monkeypatch.setattr(ui, "fetch_trades", lambda *a: [])
    monkeypatch.setattr(ui, "fetch_live_news", lambda *a: [])
    monkeypatch.setattr(ui, "launch_stream", lambda *a, **kw: pytest.fail("started partial stream"))
    if reload_only:
        assert not ui._reload_timeframe(app, "5Min")
    else:
        assert not ui._start_live_session(app, ["AMD", "MU", "GOOG"], "k", "s", "iex", "5Min")
    assert app.symbols == ["AMD", "MU"]
    assert app.timeframe == "1Min" and app.api_key == "old"
    assert [s.bars[-1]["c"] for s in app.iter_symbol_states()] == [20, 20]


def test_stop_during_news_scoring_discards_late_results(shown, monkeypatch):
    from types import SimpleNamespace

    app = ui.AppState()
    app.set_symbols(["AMD"])
    target = app.sym("AMD")
    target.news = [{"headline": "test"}]
    monkeypatch.setattr(connectivity, "check", lambda: SimpleNamespace(online=True))
    monkeypatch.setattr(ui, "_load_basket", lambda *a: True)
    monkeypatch.setattr(ui.newsimpact_model, "uses_model", lambda *a: False)
    monkeypatch.setattr(ui.minute_momentum, "launch_refresh", lambda *a: None)
    monkeypatch.setenv(ui.ENV_KEYS[app.news_llm_provider], "test")

    def score(*args):
        ui.stop_streams(app)
        return {"late": "result"}

    monkeypatch.setattr(ui, "score_news_impacts", score)
    monkeypatch.setattr(ui, "launch_stream", lambda *a, **kw: pytest.fail("started after stop"))
    assert not ui._start_live_session(app, ["AMD"], "k", "s", "iex", "1Min")
    assert app.status == "Stopped" and target.news_impacts == {}
