import time

from agent_stonks import config, ui
from agent_stonks.broker import AlpacaBroker
from agent_stonks.decisions import DecisionTracker
from agent_stonks.state import AppState
from agent_stonks.trading_rest import TradingCredentials
from agent_stonks.ui import (
    _agent_momentum,
    _basket_label,
    _buy_time,
    _chart_start,
    _cash_label,
    _et_clock,
    _pnl_color,
    _signed_dollars,
    _venue_badge,
    _portfolio_value_label,
    _quote_html,
    _starting_value_label,
    build_news_html,
)


def test_gamma_card_uses_compact_dollars():
    card = _quote_html(100., 99., None, None, None, None, "AAPL", net_gamma=-1230000000)
    assert "-$1.23B" in card


class TestBuildNewsHtml:
    def test_returns_no_news_message_when_empty(self):
        html = build_news_html([], "AAPL")
        assert "No recent news" in html
        assert "AAPL" in html

    def test_renders_headline(self):
        news = [
            {
                "headline": "Apple hits record high",
                "summary": "Apple stock rallied on strong earnings.",
                "created_at": "2024-01-15T14:30:00Z",
                "url": "http://example.com/apple",
                "source": "Reuters",
            }
        ]
        html = build_news_html(news, "AAPL")
        assert "Apple hits record high" in html
        assert "Reuters" in html
        assert "http://example.com/apple" in html

    def test_caps_at_12_items(self):
        news = [
            {
                "headline": f"Headline {i}",
                "summary": "text",
                "created_at": "2024-01-15T14:30:00Z",
                "url": f"http://example.com/{i}",
                "source": "src",
            }
            for i in range(20)
        ]
        html = build_news_html(news, "AAPL")
        # Only the first 12 headlines should appear
        assert "Headline 11" in html
        assert "Headline 12" not in html

    def test_handles_missing_summary(self):
        news = [
            {
                "headline": "No summary here",
                "summary": None,
                "created_at": "2024-01-15T14:30:00Z",
                "url": "http://example.com",
                "source": "AP",
            }
        ]
        html = build_news_html(news, "AAPL")
        assert "No summary here" in html

    def test_marks_yahoo_articles(self):
        base = {"summary": "", "created_at": "2024-01-15T14:30:00Z", "url": "http://example.com"}
        news = [
            {**base, "id": "yf-1", "headline": "From Yahoo", "source": "Reuters", "feed": "yfinance"},
            {**base, "id": 2, "headline": "From Alpaca", "source": "benzinga"},
        ]
        html = build_news_html(news, "AAPL")
        assert html.count("via Yahoo") == 1
        assert "Reuters" in html


class TestMoneyLabelsNameTheAccount:
    """Paper and live are two separate Alpaca accounts with separate balances.
    A figure that does not say which one it came from is one the user has to
    guess about -- and guessing wrong about live money is the expensive way."""

    def _state(self, mode):
        state = AppState()
        state.trading_mode = mode
        return state

    def test_local_simulation_keeps_its_old_wording(self):
        state = self._state("local")
        assert _portfolio_value_label(state) == "Portfolio value"
        assert _starting_value_label(state) == "Starting budget"
        assert _cash_label(state) == "Paper cash"

    def test_the_paper_account_is_named(self):
        state = self._state("alpaca_paper")
        assert "paper" in _portfolio_value_label(state)
        assert "paper" in _cash_label(state)

    def test_the_live_account_is_named_unmistakably(self):
        state = self._state("alpaca_live")
        assert "LIVE" in _portfolio_value_label(state)
        assert "LIVE" in _cash_label(state)
        assert "paper" not in _portfolio_value_label(state).lower()

    def test_a_real_account_has_a_starting_value_not_a_budget(self):
        # Nothing was budgeted: the run opened on whatever the account held.
        for mode in ("alpaca_paper", "alpaca_live"):
            assert _starting_value_label(self._state(mode)) == "Value at start"


def test_account_metrics_and_table_use_one_broker_snapshot(monkeypatch, requests_mock):
    from streamlit.testing.v1 import AppTest

    creds = TradingCredentials("test", "test")
    state = AppState()
    state.trading_mode = "alpaca_paper"
    state.starting_budget = 900
    state.decision_tracker = DecisionTracker(broker=AlpacaBroker(creds))
    requests_mock.get(creds.base_url + "/v2/orders", json=[])
    requests_mock.get(creds.base_url + "/v2/account", json={
        "id": "test", "buying_power": "1000",
        "cash": "-100", "equity": "900", "long_market_value": "1000", "short_market_value": "0",
    })
    # A quote changed between /account and /positions.
    requests_mock.get(creds.base_url + "/v2/positions", json=[{
        "symbol": "MU", "qty": "10", "market_value": "1001", "avg_entry_price": "95",
        "current_price": "100.1", "unrealized_pl": "51",
    }])
    assert state.decision_tracker.sync_from_broker()
    monkeypatch.setattr(ui, "_get_state", lambda: state)
    app = AppTest.from_string("from agent_stonks.ui import _holdings_panel\n_holdings_panel()").run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Portfolio value (Alpaca paper)"] == "$900.00"
    assert metrics["Alpaca paper cash"] == "−$100.00"
    assert metrics["Invested"] == "$1,000.00"
    assert metrics["Open P&L"] == "+$51.00"
    assert app.dataframe[0].value.loc[0, "Avg cost"] == 95
    assert app.dataframe[0].value.loc[0, "Market value"] == 1001
    assert any("$1.00" in note.value for note in app.caption)
    assert len(requests_mock.request_history) == 3
    requests_mock.get(creds.base_url + "/v2/positions", status_code=503)
    assert not state.decision_tracker.sync_from_broker()
    app.run()
    assert app.warning and "last" in app.warning[0].value.lower()
    stale = {m.label: m.value for m in app.metric}
    for label in ("Pending orders", "Reserved for buys", "Available for new buys"):
        assert stale.pop(label) == "—"
        metrics.pop(label)
    assert stale == metrics


def test_unavailable_account_does_not_display_local_figures_or_sample_them(monkeypatch):
    from streamlit.testing.v1 import AppTest

    state = AppState()
    state.trading_mode = "alpaca_live"
    state.decision_tracker = DecisionTracker(broker=AlpacaBroker(TradingCredentials("", "", True)))
    assert not state.decision_tracker.sync_from_broker()
    monkeypatch.setattr(ui, "_get_state", lambda: state)
    app = AppTest.from_string("from agent_stonks.ui import _holdings_panel\n_holdings_panel()").run()
    assert not app.exception and app.warning
    assert not app.metric
    ui._record_live_equity_point(state)
    assert state.agent_equity_history == []


def test_restored_paper_ledger_reads_broker_without_enabling_order_routing(monkeypatch, requests_mock):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "test")
    monkeypatch.setenv("ALPACA_PAPER_SECRET", "test")
    state = AppState()
    state.trading_mode = "alpaca_paper"
    tracker = state.decision_tracker = DecisionTracker(starting_cash=700)
    tracker.positions = {"OLD": 3}
    url = "https://paper-api.alpaca.markets/v2"
    requests_mock.get(url + "/account", json={
        "id": "test", "cash": "500", "equity": "500", "buying_power": "1000",
    })
    requests_mock.get(url + "/orders", json=[])
    requests_mock.get(url + "/positions", json=[])
    snap = ui._portfolio_snapshot(state)
    deadline = time.monotonic() + 2
    while snap["venue_value"] is None and time.monotonic() < deadline:
        time.sleep(0.01)
        snap = ui._portfolio_snapshot(state)
    assert (snap["cash"], snap["positions"], snap["venue_value"]) == (500, {}, 500)
    assert tracker.broker.is_simulated and tracker.positions == {"OLD": 3}
    assert [r.method for r in requests_mock.request_history] == ["GET", "GET", "GET"]
    assert snap["order_budget"]["available"] == 500
    ui._record_live_equity_point(state, snap)
    ui._record_live_equity_point(state, snap)
    assert len(state.agent_equity_history) == 1
    assert state.agent_equity_history[0]["position"] == 0
    assert state.agent_equity_history[0]["cash"] == state.agent_equity_history[0]["value"] == 500


def test_incomplete_totals_are_distinct_from_a_flat_account():
    assert ui._holding_total([], "open_pnl") == 0
    assert ui._holding_total([{"open_pnl": 1}, {"open_pnl": None}], "open_pnl") is None


class TestVenueBadge:
    """The status line has to say where orders are going. The bug it replaces:
    a session that asked for live, was refused for want of live keys and
    degraded to simulation, said "Local simulation" under a dropdown still
    reading "Alpaca LIVE" -- and the one message explaining why had already
    scrolled away with the rerun that produced it."""

    def test_every_mode_has_a_distinguishable_badge(self):
        badges = {_venue_badge(m) for m in ("local", "alpaca_paper", "alpaca_live")}
        assert len(badges) == 3

    def test_live_is_not_mistakable_for_paper(self):
        assert "LIVE" in _venue_badge("alpaca_live")
        assert "paper" not in _venue_badge("alpaca_live").lower()
        assert "paper" in _venue_badge("alpaca_paper").lower()
        assert "LIVE" not in _venue_badge("alpaca_paper")

    def test_simulation_says_so(self):
        assert "simulation" in _venue_badge("local").lower()

    def test_an_unknown_mode_falls_back_to_its_own_name(self):
        assert _venue_badge("something_else") == "something_else"


class TestTheRequestedModeIsRemembered:
    """`trading_mode` is what the run got; `trading_mode_requested` is what was
    asked for. Keeping both is what lets the UI say they differ."""

    def test_nothing_is_requested_before_the_first_start(self):
        assert AppState().trading_mode_requested == ""

    def test_a_downgrade_leaves_the_two_disagreeing(self):
        # What resolve_broker does when live keys are missing.
        state = AppState()
        state.trading_mode_requested = "alpaca_live"
        state.trading_mode = "local"
        assert state.trading_mode != state.trading_mode_requested


class TestTheLiveSourceChoice:
    """The sidebar offers the source and the Alpaca feed as one choice."""

    def test_offers_finnhub_and_both_alpaca_feeds(self):
        assert list(config.LIVE_SOURCES) == ["finnhub", "alpaca:iex", "alpaca:sip"]

    def test_each_choice_names_a_source_and_a_feed(self):
        assert config.LIVE_SOURCES["alpaca:iex"] == ("alpaca", "iex")
        assert config.LIVE_SOURCES["alpaca:sip"] == ("alpaca", "sip")

    def test_finnhub_rides_on_iex_quotes(self):
        """Finnhub streams no Alpaca feed, but the quote poll and every agent's
        fill-price lookup still read one, so it is paired with the feed served
        on every Alpaca plan."""
        source, feed = config.LIVE_SOURCES["finnhub"]
        assert source == "finnhub"
        assert feed == "iex"

    def test_default_is_finnhub(self):
        assert config.DEFAULT_LIVE_SOURCE in config.LIVE_SOURCES
        assert config.LIVE_SOURCES[config.DEFAULT_LIVE_SOURCE][0] == config.DEFAULT_DATA_SOURCE

    def test_every_choice_is_labelled(self):
        assert set(config.LIVE_SOURCE_LABELS) == set(config.LIVE_SOURCES)
        assert config.LIVE_SOURCE_LABELS["alpaca:iex"] == "Alpaca (iex)"
        assert config.LIVE_SOURCE_LABELS["alpaca:sip"] == "Alpaca (sip)"


class TestLiveOptionWalls:
    CHAIN = {
        "strikes": [95.0, 100.0, 105.0],
        "calls_oi": [10, 50, 400],
        "puts_oi": [300, 40, 5],
        "calls_gamma_exposure": [1.0, 2.0, 1.0],
        "puts_gamma_exposure": [-1.0, -2.0, -1.0],
        "spot": 100.0,
    }

    def _sym_state(self, chain):
        from agent_stonks.state import SymbolState
        sym_state = SymbolState("AAPL", AppState())
        sym_state.options_chain = chain
        return sym_state

    def _stub_fetch(self, monkeypatch, calls, release=None):
        from agent_stonks import gamma_history
        monkeypatch.setattr(gamma_history, "_fetch_tried", {})
        monkeypatch.setattr(gamma_history, "_fetch_running", set())

        def fetch(sym, spot=None):
            calls.append(sym)
            if release is not None:
                release.wait(2)
            return self.CHAIN

        monkeypatch.setattr(gamma_history, "fetch_options_walls_data", fetch)

    def test_nothing_selected_fetches_nothing(self, monkeypatch):
        from agent_stonks.ui import _live_option_walls
        calls = []
        self._stub_fetch(monkeypatch, calls)
        assert _live_option_walls(self._sym_state(self.CHAIN), []) is None
        assert calls == []

    def test_selected_walls_from_the_latest_chain(self, monkeypatch):
        from agent_stonks.ui import _live_option_walls
        self._stub_fetch(monkeypatch, [])
        walls = _live_option_walls(self._sym_state(self.CHAIN), ["call_wall", "put_wall"])
        assert walls == {"call_wall": 105.0, "put_wall": 95.0}
        walls = _live_option_walls(self._sym_state(self.CHAIN), ["put_wall"])
        assert walls == {"put_wall": 95.0}

    def test_gamma_flip_is_where_net_gamma_changes_sign_nearest_the_last_trade(self, monkeypatch):
        from agent_stonks.options import gamma_flip, net_gamma_exposure
        from agent_stonks import gamma_history
        from agent_stonks.ui import _live_option_walls
        self._stub_fetch(monkeypatch, [])
        # Puts at 90 and 110, calls at 100: net gamma flips near 95 and 105.
        chain = {
            "strikes": [90.0, 100.0, 110.0],
            "calls_oi": [0, 800, 0], "puts_oi": [800, 0, 800],
            "calls_gamma_exposure": [0.0, 1.0, 0.0], "puts_gamma_exposure": [-1.0, 0.0, -1.0],
            "calls_iv": [0.3] * 3, "puts_iv": [0.3] * 3, "t_years": 5 / 365, "spot": 100.0,
        }
        # The background refresh hands back this chain, not the class's.
        monkeypatch.setattr(gamma_history, "fetch_options_walls_data", lambda sym, spot=None: chain)
        sym_state = self._sym_state(chain)
        sym_state.last_price = 106.0
        levels = _live_option_walls(sym_state, ["gamma_flip"])
        assert set(levels) == {"gamma_flip"}
        assert levels["gamma_flip"] == gamma_flip(chain, near=106.0)
        assert 103.0 < levels["gamma_flip"] < 107.0
        below, above = net_gamma_exposure(chain, [levels["gamma_flip"] - 0.01, levels["gamma_flip"] + 0.01])
        assert below * above < 0

    def test_gamma_flip_none_for_a_chain_without_ivs(self, monkeypatch):
        from agent_stonks.ui import _live_option_walls
        self._stub_fetch(monkeypatch, [])
        walls = _live_option_walls(self._sym_state(self.CHAIN), ["call_wall", "gamma_flip"])
        assert walls == {"call_wall": 105.0, "gamma_flip": None}

    def test_no_chain_yet_draws_nothing_and_fetches_once(self, monkeypatch):
        import threading
        import time as _time
        from agent_stonks.ui import _live_option_walls
        calls, release = [], threading.Event()
        self._stub_fetch(monkeypatch, calls, release)
        sym_state = self._sym_state(None)
        assert _live_option_walls(sym_state, ["call_wall"]) is None
        release.set()
        deadline = _time.monotonic() + 2
        while sym_state.options_chain is None and _time.monotonic() < deadline:
            _time.sleep(0.01)
        assert sym_state.options_chain == self.CHAIN
        # A second render inside the poll interval must not fetch again.
        assert _live_option_walls(sym_state, ["call_wall"]) == {"call_wall": 105.0}
        assert calls == ["AAPL"]


def _walls_tab_app():
    from agent_stonks import ui
    ui._options_walls_panel(["AAPL"])


class TestOptionsWallsPanel:
    """The Put/Call Walls tab's Expiring choice. The agent's nearest-expiry chain
    and its walls history stay whatever the tab shows."""

    NEAREST = {
        "symbol": "AAPL", "expiry": "2026-10-16", "spot": 100.0,
        "strikes": [95.0, 100.0, 105.0], "calls_oi": [10, 50, 400], "puts_oi": [300, 40, 5],
        "calls_gamma_exposure": [1.0, 2.0, 1.0], "puts_gamma_exposure": [-1.0, -2.0, -1.0],
        "fetched_at": "2026-10-15T13:00:00+00:00",
    }
    MONTH = {
        **NEAREST, "expiry": "2026-10-16 to 2026-10-30",
        "expiries": ["2026-10-16", "2026-10-23", "2026-10-30"],
        "strikes": [90.0, 100.0, 110.0], "calls_oi": [1, 2, 900], "puts_oi": [800, 2, 1],
    }

    def _setup(self, monkeypatch, window_fetch):
        from agent_stonks import ui
        from agent_stonks.background import BackgroundJobs
        state = AppState()
        state.set_symbols(["AAPL"])
        monkeypatch.setattr(ui, "_get_state", lambda: state)
        monkeypatch.setattr(ui, "_walls_window_chains", {})
        monkeypatch.setattr(ui, "_walls_window_history", {})
        monkeypatch.setattr(ui, "_walls_jobs", BackgroundJobs("test-walls"))
        monkeypatch.setattr(ui, "fetch_options_walls_data", lambda sym, spot=None: self.NEAREST)
        asked = []

        def fetch(sym, window, spot=None):
            asked.append(window)
            return window_fetch(window)

        monkeypatch.setattr(ui, "fetch_options_window_data", fetch)
        return state.sym("AAPL"), asked

    def test_the_chosen_window_is_drawn_and_the_agent_keeps_the_nearest(self, monkeypatch):
        from streamlit.testing.v1 import AppTest
        from agent_stonks import ui
        chains = {"tomorrow": {**self.NEAREST, "expiries": ["2026-10-16"]}, "month": self.MONTH}
        sym_state, asked = self._setup(monkeypatch, chains.__getitem__)

        app = AppTest.from_function(_walls_tab_app).run()
        assert not app.exception
        assert app.radio(key="walls_expiry_window").value == "tomorrow"
        assert any("Expiry 2026-10-16 ·" in c.value for c in app.caption)
        assert app.metric[0].value == "$105.00"

        app.radio(key="walls_expiry_window").set_value("month").run()
        assert not app.exception
        assert asked == ["tomorrow", "month"]
        assert any("Expiries 2026-10-16, 2026-10-23, 2026-10-30" in c.value for c in app.caption)
        assert app.metric[0].value == "$110.00"
        assert app.metric[1].value == "$90.00"
        # The agent's chain and walls history are the nearest expiry's throughout.
        assert sym_state.options_chain is self.NEAREST
        assert [(h["call_wall"], h["put_wall"]) for h in sym_state.options_wall_history] == [(105.0, 95.0)]
        # Each window keeps its own history.
        assert sorted(key[1] for key in ui._walls_window_history) == ["month", "tomorrow"]

    def test_no_expiry_in_the_window_says_so(self, monkeypatch):
        from streamlit.testing.v1 import AppTest
        from agent_stonks.options import NoExpiryInWindow

        def fetch(window):
            raise NoExpiryInWindow("No AAPL options expire by Tue 2026-10-20 — the next is Fri 2026-10-23.")

        sym_state, _ = self._setup(monkeypatch, fetch)
        app = AppTest.from_function(_walls_tab_app).run()
        assert not app.exception
        assert "No AAPL options expire by Tue 2026-10-20" in app.info[0].value
        assert not app.error
        assert sym_state.options_chain is self.NEAREST

    def test_a_failed_refresh_shows_the_last_chain_for_that_window(self, monkeypatch):
        from streamlit.testing.v1 import AppTest
        from agent_stonks import ui
        answers = [self.MONTH]

        def fetch(window):
            if answers:
                return answers.pop()
            raise RuntimeError("Yahoo said no")

        self._setup(monkeypatch, fetch)
        app = AppTest.from_function(_walls_tab_app).run()
        assert not app.exception
        history = dict(ui._walls_window_history)
        app.run()
        assert not app.exception
        assert "refresh failed: Yahoo said no" in app.warning[0].value
        assert any("Expiries 2026-10-16, 2026-10-23, 2026-10-30" in c.value for c in app.caption)
        assert ui._walls_window_history == history  # a stale chain adds no snapshot


    def test_a_slow_chain_does_not_hold_the_page(self, monkeypatch):
        import threading
        import time as _time
        from streamlit.testing.v1 import AppTest
        from agent_stonks import ui
        release = threading.Event()

        def fetch(window):
            release.wait(10)
            return self.MONTH

        self._setup(monkeypatch, fetch)
        monkeypatch.setattr(ui, "_WALLS_WAIT_SEC", 0.05)
        started = _time.monotonic()
        app = AppTest.from_function(_walls_tab_app).run()
        try:
            assert _time.monotonic() - started < 5
            assert not app.exception
            assert any("Loading the AAPL options chain" in c.value for c in app.caption)
            assert not app.metric
        finally:
            release.set()
        deadline = _time.monotonic() + 5
        while ui._walls_jobs.latest(("AAPL", "tomorrow", *ui.expiry_window("tomorrow"))) is None:
            assert _time.monotonic() < deadline
            _time.sleep(0.01)
        app.run()
        assert app.metric[0].value == "$110.00"


class TestBackgroundResultsAreDrawn:
    """What finishes on a background thread after a chart or the walls tab was
    drawn brings them back, once, without waiting for their slow poll."""

    def _state(self, monkeypatch):
        import streamlit as st
        from agent_stonks import ui
        from agent_stonks.background import BackgroundJobs
        monkeypatch.setattr(st, "session_state", {})
        monkeypatch.setattr(ui, "_baseline_jobs", BackgroundJobs("test-baseline"))
        monkeypatch.setattr(ui, "_walls_jobs", BackgroundJobs("test-walls"))
        state = AppState()
        state.set_symbols(["AAPL", "MU"])
        return ui, st, state

    def test_a_chart_is_due_only_when_its_overlays_moved_on(self, monkeypatch):
        ui, _, state = self._state(monkeypatch)
        ui._note_chart_drawn("AAPL", 0, 0)
        ui._note_chart_drawn("MU", 0, 0)
        assert ui._chart_news(state) == []
        state.sym("MU").model_overlay_version = 1
        assert ui._chart_news(state) == ["MU"]
        ui._note_chart_drawn("MU", 1, 0)
        assert ui._chart_news(state) == []

    def test_a_chart_is_due_when_its_volume_band_arrives_late(self, monkeypatch):
        ui, _, state = self._state(monkeypatch)
        ui._note_chart_drawn("AAPL", 0, 0)
        job = ui._baseline_jobs.submit(ui._baseline_key("AAPL", state), "bar", lambda: {"band": 1})
        assert job.done.wait(5)
        assert ui._chart_news(state) == ["AAPL"]
        ui._note_chart_drawn("AAPL", 0, job.seq)
        assert ui._chart_news(state) == []

    def test_the_walls_tab_is_due_after_a_late_download(self, monkeypatch):
        ui, st, _ = self._state(monkeypatch)
        assert ui._walls_news() == []
        st.session_state[ui._WALLS_FRAGMENT_KEY] = "walls-fragment"
        st.session_state[ui._WALLS_DRAWN_KEY] = ui._walls_jobs.seq()
        assert ui._walls_news() == []
        assert ui._walls_jobs.submit("k", "k", lambda: None).done.wait(5)
        assert ui._walls_news() == ["walls-fragment"]


class TestLivePriorProfile:
    LEVELS = {"date": "2026-10-05", "poc": 100.0, "peaks": [98.0, 103.0]}
    BARS = [{"t": "2026-10-06T14:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}]

    def _sym_state(self):
        from agent_stonks.state import SymbolState
        return SymbolState("AAPL", AppState())

    def test_nothing_selected_fetches_nothing(self, monkeypatch):
        from agent_stonks import ui
        calls = []
        monkeypatch.setattr(ui.prior_profile, "levels", lambda *a: calls.append(a))
        assert ui._live_prior_profile(self._sym_state(), self.BARS, []) is None
        assert calls == []

    def test_only_the_selected_parts_for_the_charts_day(self, monkeypatch):
        from datetime import date
        from agent_stonks import ui
        asked = []

        def levels(symbol, day, daily_bars):
            asked.append((symbol, day))
            return self.LEVELS

        monkeypatch.setattr(ui.prior_profile, "levels", levels)
        sym_state = self._sym_state()
        assert ui._live_prior_profile(sym_state, self.BARS, ["poc"]) == {"poc": 100.0, "peaks": []}
        assert ui._live_prior_profile(sym_state, self.BARS, ["peaks"]) == {"poc": None, "peaks": [98.0, 103.0]}
        assert ui._live_prior_profile(sym_state, self.BARS, ["poc", "peaks"]) == {
            "poc": 100.0, "peaks": [98.0, 103.0],
        }
        assert asked[0] == ("AAPL", date(2026, 10, 6))

    def test_none_until_fetched(self, monkeypatch):
        from agent_stonks import ui
        monkeypatch.setattr(ui.prior_profile, "levels", lambda *a: None)
        assert ui._live_prior_profile(self._sym_state(), self.BARS, ["poc"]) is None


class TestReportSections:
    CHAIN = TestLiveOptionWalls.CHAIN

    def _app(self, chain=None):
        from agent_stonks.state import SymbolState
        app = AppState()
        sym_state = SymbolState("AAPL", app)
        sym_state.options_chain = chain
        sym_state.news = [
            {"id": "1", "created_at": "2024-01-15T13:00:00Z", "headline": "Apple headline",
             "summary": "", "source": "benzinga", "url": "https://example.com"}
        ]
        app.symbol_states["AAPL"] = sym_state
        return app

    def test_briefing_cards_carry_the_phase_and_failures(self):
        from datetime import datetime, timezone
        from agent_stonks.premarket import PremarketBriefing
        from agent_stonks.ui import _report_briefing
        app = self._app()
        app.premarket_phase = "open"
        app.premarket_generated_at = datetime(2024, 1, 15, 15, 5, tzinfo=timezone.utc)
        app.premarket_briefings = {
            "AAPL": PremarketBriefing(
                overall_bias="bullish", confidence="high", summary="Gap up on earnings.",
                catalysts=[], technical_levels=[], risk_factors=[],
                macro_context="Calm tape.", key_levels_to_watch=[],
            )
        }
        app.premarket_errors = {"TSLA": "timeout"}
        out = _report_briefing(app, ["AAPL", "TSLA"])
        assert out["briefing_title"] == "Intraday Situation Briefing"
        assert out["briefing_note"] == "Generated 2024-01-15 10:05 ET · failed for TSLA: timeout"
        assert len(out["briefing_cards"]) == 1
        assert "Gap up on earnings." in out["briefing_cards"][0]

    def test_news_cards_per_streamed_symbol(self):
        from agent_stonks.ui import _report_news_cards
        cards = _report_news_cards(self._app(), ["AAPL", "MSFT"])
        assert len(cards) == 1
        assert "Apple headline" in cards[0]

    def test_option_walls_from_the_stored_chain(self, monkeypatch):
        from agent_stonks import ui
        monkeypatch.setattr(
            ui, "fetch_options_walls_data",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched")),
        )
        walls = ui._report_option_walls(self._app(self.CHAIN), ["AAPL"])
        assert [w["symbol"] for w in walls] == ["AAPL"]
        assert walls[0]["analysis"]["call_wall"] == 105.0
        assert walls[0]["fig"] is not None

    def test_option_walls_fetch_when_none_stored_and_skip_failures(self, monkeypatch):
        from agent_stonks import ui
        calls = []

        def fetch(sym, spot=None):
            calls.append(sym)
            if sym == "MSFT":
                raise RuntimeError("no chain")
            return self.CHAIN

        monkeypatch.setattr(ui, "fetch_options_walls_data", fetch)
        walls = ui._report_option_walls(self._app(None), ["AAPL", "MSFT"])
        assert calls == ["AAPL", "MSFT"]
        assert [w["symbol"] for w in walls] == ["AAPL"]


class TestAgentMomentum:
    """The look-back the momentum panels' agent lines are drawn over."""

    @staticmethod
    def state(personality="momentum", timeframe="1Min", running=False, form=None,
              levels=None):
        from types import SimpleNamespace

        return SimpleNamespace(
            llm_personality=personality, timeframe=timeframe, agent_running=running,
            apple_trader_config=form, apple_trader_levels=levels,
        )

    @staticmethod
    def sym(tactic_fields=(), alert_fields=(), status="armed"):
        from types import SimpleNamespace

        tactics = None
        if tactic_fields:
            tactics = SimpleNamespace(
                status=status,
                actions=[SimpleNamespace(conditions=[SimpleNamespace(field=f) for f in tactic_fields])],
            )
        return SimpleNamespace(tactics=tactics, alerts=[{"field": f} for f in alert_fields])

    @staticmethod
    def trader(take=15, fade=0, drop=0.0, fall=0.1, confirm=0):
        """A legacy config by default: the take / fall look-back."""
        from agent_stonks.apple_trader import AppleTraderConfig

        return AppleTraderConfig(
            model_key="dayrange", negative_momentum_bars=take, momentum_fade_bars=fade,
            momentum_drop=drop, max_fall_k=fall, momentum_confirmation_bars=confirm,
        )

    def test_apple_traders_confirmation_period(self):
        from agent_stonks.apple_trader import APPLE_TRADER_KEY

        form = self.trader(take=0, fall=0.0, confirm=7)
        assert _agent_momentum(self.state(APPLE_TRADER_KEY, form=form), self.sym()) == (
            7, "Apple Trader",
        )

    def test_no_momentum_falls_back_to_five_minutes(self):
        assert _agent_momentum(self.state(), self.sym()) == (5, "5 min")

    def test_five_minutes_is_one_bar_on_a_5min_chart(self):
        assert _agent_momentum(self.state(timeframe="5Min"), self.sym()) == (1, "5 min")

    def test_apple_traders_look_back(self):
        from agent_stonks.apple_trader import APPLE_TRADER_KEY

        bars, label = _agent_momentum(
            self.state(APPLE_TRADER_KEY, form=self.trader(take=22)), self.sym()
        )
        assert bars == 22 and label

    def test_apple_trader_with_only_the_fall_rule_reads_the_default_look_back(self):
        from agent_stonks.apple_trader import APPLE_TRADER_KEY

        bars, _ = _agent_momentum(
            self.state(APPLE_TRADER_KEY, form=self.trader(take=0, fall=0.1)), self.sym()
        )
        assert bars == config.APPLE_TRADER_NEGATIVE_MOMENTUM_BARS

    def test_apple_trader_reading_no_momentum_falls_back(self):
        from agent_stonks.apple_trader import APPLE_TRADER_KEY

        state = self.state(APPLE_TRADER_KEY, form=self.trader(take=0, fall=0.0))
        assert _agent_momentum(state, self.sym()) == (5, "5 min")

    def test_the_running_apple_traders_look_back_wins_over_the_form(self):
        from agent_stonks.apple_trader import APPLE_TRADER_KEY

        state = self.state(
            APPLE_TRADER_KEY, running=True, form=self.trader(take=22),
            levels={"config": self.trader(take=9)},
        )
        assert _agent_momentum(state, self.sym())[0] == 9

    def test_an_armed_momentum_tactic_uses_its_window(self):
        bars, label = _agent_momentum(self.state(), self.sym(tactic_fields=["momentum_pct"]))
        assert bars == config.TACTICS_MOMENTUM_WINDOW_MIN and label == "armed tactic"

    def test_the_tactic_window_is_converted_to_chart_bars(self):
        bars, _ = _agent_momentum(
            self.state(timeframe="5Min"), self.sym(tactic_fields=["momentum_pct"])
        )
        assert bars == 2

    def test_a_momentum_alert_counts_too(self):
        assert _agent_momentum(self.state(), self.sym(alert_fields=["momentum_pct"]))[0] == 10

    def test_a_spent_or_non_momentum_tactic_does_not(self):
        assert _agent_momentum(self.state(), self.sym(tactic_fields=["last_price"]))[0] == 5
        executed = self.sym(tactic_fields=["momentum_pct"], status="executed")
        assert _agent_momentum(self.state(), executed)[0] == 5


class TestVolumeBandSources:
    """`_volume_band_baseline`: one band per source on the chart, each from that
    source's own history."""

    TODAY = "2026-09-21"
    WEEK = ["2026-09-14", "2026-09-15", "2026-09-16", "2026-09-17", "2026-09-18"]

    def history(self, volume: float) -> list[dict]:
        return [
            {"t": f"{day}T16:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": volume}
            for day in self.WEEK
        ]

    def setup(self, monkeypatch, sip=True):
        from agent_stonks import ui

        fetched = []
        monkeypatch.setattr(ui, "_VOLUME_BAND_CACHE", {})
        monkeypatch.setattr(
            ui, "fetch_intraday_history_bars",
            lambda symbol, days: fetched.append("yfinance") or self.history(900.0),
        )

        def week(symbol, feed, key, secret, days):
            fetched.append(feed)
            if feed == "sip" and not sip:
                return []
            return self.history({"sip": 1000.0, "iex": 40.0}[feed])

        monkeypatch.setattr(ui.bar_history, "fetch_week_minute_bars", week)
        state = AppState()
        state.timeframe = "1Min"
        return ui, state, fetched

    def bars(self, *sources):
        return [
            {"t": f"{self.TODAY}T16:0{i}:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1, "src": s}
            for i, s in enumerate(sources)
        ]

    def test_each_source_is_read_against_its_own_history(self, monkeypatch):
        ui, state, fetched = self.setup(monkeypatch)
        base = ui._volume_band_baseline("AAPL", self.bars("yfinance", "iex", "sip"), state, "week_band")
        levels = {src: band["per_minute"][12 * 60] for src, band in base["band_by_source"].items()}
        assert levels == {"yfinance": 900.0, "iex": 40.0, "sip": 1000.0}
        assert sorted(fetched) == ["iex", "sip", "yfinance"]

    def test_finnhub_bars_read_sip_or_else_yfinance(self, monkeypatch):
        ui, state, _ = self.setup(monkeypatch)
        base = ui._volume_band_baseline("AAPL", self.bars("finnhub"), state, "week_band")
        assert base["band_by_source"]["finnhub"]["history"] == "sip"

        ui, state, _ = self.setup(monkeypatch, sip=False)
        base = ui._volume_band_baseline("AAPL", self.bars("finnhub"), state, "week_band")
        assert base["band_by_source"]["finnhub"]["history"] == "yfinance"

    def test_untagged_bars_fetch_nothing(self, monkeypatch):
        ui, state, fetched = self.setup(monkeypatch)
        bars = [{k: v for k, v in b.items() if k != "src"} for b in self.bars("sip")]
        assert ui._volume_band_baseline("AAPL", bars, state, "week_band") is None
        assert not fetched

    def test_the_daily_bars_timeframe_has_no_band(self, monkeypatch):
        ui, state, _ = self.setup(monkeypatch)
        state.timeframe = "1Day"
        assert ui._volume_band_baseline("AAPL", self.bars("sip"), state, "week_band") is None


class TestQuoteHtml:
    def _html(self, **kw):
        return _quote_html(
            100.0, 99.0, 99.9, 100, 100.1, 200, "AAPL",
            today_low=98.0, today_high=101.0, **kw,
        )

    def test_day_cards_are_clickable_toggles(self):
        html = self._html()
        assert 'data-toggle="day_low"' in html
        assert 'data-toggle="day_high"' in html
        assert "Prev Min" not in html

    def test_shown_line_card_is_highlighted(self):
        html = self._html(day_lines={"day_high"})
        high = html.split('data-toggle="day_high"')[1].split(">")[0]
        low = html.split('data-toggle="day_low"')[1].split(">")[0]
        assert config.PALETTE["accent"] in high and "Hide" in high
        assert config.PALETTE["accent"] not in low and "Show" in low


class TestChartStart:
    """The live chart starts five minutes before the open of its bars' own
    ET day, or at that day's first bar with pre-market on."""

    @staticmethod
    def _et(stamp):
        import pandas as pd

        return pd.Timestamp(stamp).tz_convert("America/New_York")

    def test_five_minutes_before_the_open_in_summer_and_winter(self):
        for last_bar in ("2026-09-29T15:00:00+00:00", "2026-12-15T16:00:00+00:00"):
            start = self._et(_chart_start([{"t": last_bar}], pre_market=False))
            assert (start.hour, start.minute) == (9, 25)
            assert start.date() == self._et(last_bar).date()

    def test_pre_market_starts_at_the_days_first_bar(self):
        start = self._et(_chart_start([{"t": "2026-09-29T15:00:00+00:00"}], pre_market=True))
        assert (start.hour, start.minute) == (0, 0)
        assert str(start.date()) == "2026-09-29"

    def test_an_evening_bar_is_still_its_own_day(self):
        # 23:30 ET on the 29th is 03:30 UTC on the 30th.
        start = self._et(_chart_start([{"t": "2026-09-30T03:30:00+00:00"}], pre_market=False))
        assert str(start.date()) == "2026-09-29"


class TestBuyTime:
    """Chart Settings → Show: "Since first buy" / "Since most recent buy"."""

    START = "2026-10-19T13:25:00+00:00"

    @staticmethod
    def trade(action, ts):
        return {"action": action, "ts": ts, "price": 100.0}

    def decisions(self):
        return [
            self.trade("buy", "2026-10-19T13:41:10+00:00"),
            self.trade("sell", "2026-10-19T14:02:00+00:00"),
            self.trade("buy", "2026-10-19T14:30:30+00:00"),
            self.trade("sell", "2026-10-19T15:10:00+00:00"),
        ]

    def test_the_first_and_the_most_recent_buy(self):
        import pandas as pd

        assert _buy_time(self.decisions(), self.START, "first") == pd.Timestamp("2026-10-19T13:41:10Z")
        assert _buy_time(self.decisions(), self.START, "last") == pd.Timestamp("2026-10-19T14:30:30Z")

    def test_sells_are_not_buys(self):
        assert _buy_time([self.trade("sell", "2026-10-19T14:02:00+00:00")], self.START, "last") is None

    def test_no_buy_yet(self):
        assert _buy_time([], self.START, "first") is None
        assert _buy_time(None, self.START, "last") is None

    def test_a_buy_before_the_chart_is_not_today(self):
        # Yesterday's buy, still in the tracker.
        old = self.trade("buy", "2026-10-16T19:00:00+00:00")
        assert _buy_time([old], self.START, "first") is None


def _chart_settings_app():
    from agent_stonks import ui
    ui._live_chart_controls()


class TestAggressivenessPanelChoice:
    """Chart Settings → Panels: Aggressiveness is offered, and off until chosen."""

    def test_off_by_default_and_on_when_chosen(self, monkeypatch):
        from streamlit.testing.v1 import AppTest
        from agent_stonks import ui
        state = AppState()
        monkeypatch.setattr(ui, "_get_state", lambda: state)

        app = AppTest.from_function(_chart_settings_app).run()
        assert not app.exception
        panels = app.multiselect(key="chart_panels")
        assert "Aggressiveness" in panels.options
        assert "Aggressiveness" not in panels.value
        assert state.show_aggressiveness is False and state.show_net_gamma is True

        panels.select("Aggressiveness").run()
        assert not app.exception
        assert state.show_aggressiveness is True


class TestOrchestraIsItsOwnAgent:
    """Orchestra is a personality of its own, not a mode of Apple Trader."""

    def test_listed_as_a_rule_agent_with_its_own_label_and_face(self):
        from agent_stonks import ui
        from agent_stonks.apple_trader import APPLE_TRADER_KEY
        from agent_stonks.orchestra import ORCHESTRA_KEY, ORCHESTRA_LABEL

        assert ORCHESTRA_KEY in ui.RULE_AGENT_KEYS
        assert ui._personality_label(ORCHESTRA_KEY) == ORCHESTRA_LABEL == "Orchestra (rule-based, no LLM)"
        assert ui._avatar_data_uri(ORCHESTRA_KEY)
        assert ui._avatar_data_uri(ORCHESTRA_KEY) != ui._avatar_data_uri(APPLE_TRADER_KEY)

    def test_its_settings_are_its_own_and_remembered(self):
        from agent_stonks import last_setup, ui

        assert ui._ORCHESTRA_COPY.prefix == "orchestra"
        assert ui._APPLE_TRADER_COPY.prefix == "apple_trader"
        assert last_setup.is_kept("orchestra_buy_k_highlow_AAPL")
        assert last_setup.is_kept("orchestra_pairs")
        # A button's value cannot be restored into a session, so it is not kept.
        assert not last_setup.is_kept("add_symbols_for_orchestra")

    def test_the_momentum_window_is_the_pairs_on_this_symbol(self):
        from types import SimpleNamespace

        from agent_stonks.apple_trader import AppleTraderConfig
        from agent_stonks.orchestra import ORCHESTRA_KEY

        state = SimpleNamespace(
            llm_personality=ORCHESTRA_KEY, timeframe="1Min", agent_running=False,
            apple_trader_config=None, apple_trader_levels=None, orchestra=None,
            orchestra_levels={},
            orchestra_configs={
                "INTC:dayrange": AppleTraderConfig(ticker="INTC", momentum_confirmation_bars=7),
            },
        )
        sym = SimpleNamespace(symbol="INTC", tactics=None, alerts=[])
        assert _agent_momentum(state, sym) == (7, "Orchestra")

    def test_a_restart_starts_the_same_orchestra_again(self):
        """The run spec ▶ Start saved decodes to the Orchestra it was: the mode,
        each pair's share and the 09:34 pick, not just the pairs."""
        from dataclasses import asdict

        from agent_stonks import ui
        from agent_stonks.apple_trader import AppleTraderConfig
        from agent_stonks.candidates import SelectionRules
        from agent_stonks.orchestra import MODE_SPLIT, build_orchestra_config

        pairs = ["AAPL:dayrange", "INTC:dayrange"]
        split = build_orchestra_config(
            pairs, AppleTraderConfig(), mode=MODE_SPLIT,
            budget_pct={"AAPL:dayrange": 70.0, "INTC:dayrange": 30.0},
        )
        race = build_orchestra_config(pairs, AppleTraderConfig(), selection=SelectionRules(max_pairs=1))
        assert ui._apple_config_from(asdict(split)) == split
        assert ui._apple_config_from(asdict(race)) == race

    def test_its_mode_and_shares_are_remembered(self):
        from agent_stonks import last_setup

        assert last_setup.is_kept("orchestra_mode")
        assert last_setup.is_kept("orchestra_budget_pct_highlow_AAPL")


def test_agent_log_card_shows_the_stand_aside_and_the_checkpoint():
    from agent_stonks.ui import _agent_entry_body

    body = _agent_entry_body({
        "type": "decision", "action": "alert", "price": None, "quantity": 0,
        "regime": "neutral", "reasoning": "quiet tape",
        "alerts": [{"symbol": "AAPL", "field": "last_price", "condition": "below", "value": 330.0}],
        "stand_aside": {"reason": "reward_risk_fails", "evidence": {"rvol_pace_armable": 0.7, "best_reward_risk": 1.6}},
        "checkpoints": [{"symbol": "AAPL", "field": "last_price", "condition": "above", "value": 105.0}],
    })
    assert "Stand aside: <b>reward risk fails</b>" in body
    assert "rvol_pace_armable=0.7" in body
    assert "+1R checkpoint <b>AAPL last_price above 105" in body


def test_agent_log_label_names_the_agent_on_analysis_and_trades():
    from agent_stonks.ui import _agent_entry_style

    def label(entry):
        return _agent_entry_style(entry)[2]

    assert label({"type": "analysis", "agent": "momentum", "text": "x"}) == "Momentum Trader: analysis"
    assert label({"type": "decision", "action": "sell", "symbol": "AAPL", "agent": "momentum"}) == (
        "Momentum Trader: SELL AAPL"
    )
    assert label({"type": "decision", "action": "buy", "symbol": "AAPL", "agent": "apple_trader"}) == (
        "Apple Trader: BUY AAPL"
    )
    # Old lines, a manual sell-all, and a key nobody knows keep the bare label.
    assert label({"type": "analysis", "text": "x"}) == "analysis"
    assert label({"type": "decision", "action": "sell", "symbol": "AAPL"}) == "SELL AAPL"
    assert label({"type": "decision", "action": "sell", "symbol": "AAPL", "agent": "gone"}) == "SELL AAPL"


def test_a_long_status_reads_as_a_lead_and_bullets():
    from agent_stonks.ui import _agent_entry_body

    text = (
        "Apple Trader armed on HighLow model (fitted 2026-09-15T21:25:55, held-out mean error $1.37): "
        "at 9:35 it forecasts where today's AAPL high and low will land, then rests a buy 0.7 × the "
        "predicted range below the predicted high and a sell 0.1 below it, until the closing flatten. "
        "A session that trades outside the forecast moves both sides of it (brownian extension, "
        "volatility implied by adr) and both levels with it. Both levels wait for momentum over the "
        "last 3 bars, vs. the prior bar. A stop-out stops the agent."
    )
    body = _agent_entry_body({"type": "status", "text": text})
    assert "font-weight:600'>Apple Trader armed on HighLow model (fitted 2026-09-15T21:25:55, " in body
    assert body.count("<li") == 4
    assert ">At 9:35 it forecasts" in body
    assert "vs. the prior bar. A stop-out" not in body and "vs. the prior bar.</li>" in body

    short = _agent_entry_body({"type": "status", "text": "Agent stopped. Bye."})
    assert short == "<div>Agent stopped. Bye.</div>"


def test_the_sidebar_agent_line_names_the_venue_and_what_the_agent_does():
    from agent_stonks.ui import _agent_status_text

    state = AppState()
    assert _agent_status_text(state) == "⚪ idle · no venue resolved yet — press ▶ Start Agent"

    state.trading_mode = state.trading_mode_requested = "alpaca_paper"
    state.agent_running = True
    state.symbols = ["AAPL"]
    state.agent_activity = ("🟢", "Agent holding AAPL")
    assert _agent_status_text(state) == (
        "🟢 running · 📝 Alpaca paper — watching AAPL · 🟢 Agent holding AAPL"
    )


def _chart_redraw_app():
    """A chart fragment and a form fragment, as on the live page: the form's
    edit asks for the chart to be drawn again (`_redraw_live_chart`)."""
    import streamlit as st

    from agent_stonks import ui

    st.session_state.setdefault("chart_runs", {"AAPL": 0, "MU": 0})

    @st.fragment
    def chart(symbol):
        ui._remember_chart_fragment(symbol)
        st.session_state.chart_runs[symbol] += 1

    @st.fragment
    def form():
        if st.button("edit", key="edit"):
            ui._redraw_live_chart()

    # One chart per symbol, as the Live tab draws them.
    chart("AAPL")
    chart("MU")
    form()


def test_an_edit_in_a_rules_form_draws_the_live_chart_again():
    """Queued behind the run that published the edit, not a poll later: the
    chart fragment runs once more after it."""
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_chart_redraw_app).run()
    assert not app.exception
    assert app.session_state["chart_runs"] == {"AAPL": 1, "MU": 1}
    app.run()
    assert app.session_state["chart_runs"] == {"AAPL": 2, "MU": 2}
    app.button(key="edit").click().run()
    assert not app.exception
    # The click's own run, then every symbol's chart alone.
    assert app.session_state["chart_runs"] == {"AAPL": 4, "MU": 4}


def _live_layout_app():
    from agent_stonks import ui
    ui._live_panel()


class TestLiveLayout:
    """Each symbol's quote cards right above its own chart."""

    def _setup(self, monkeypatch, symbols):
        import streamlit as st

        from agent_stonks import ui

        state = AppState()
        state.set_symbols(symbols)
        monkeypatch.setattr(ui, "_get_state", lambda: state)
        monkeypatch.setattr(ui, "_live_chart_controls", lambda: None)
        # The two fragments as markers: the quote card is a component AppTest
        # cannot mount, and the chart is its own tests' business.
        monkeypatch.setattr(ui, "_price_ticker", lambda sym: st.markdown(f"quote {sym}"))
        monkeypatch.setattr(ui, "_chart_panel", lambda sym: st.markdown(f"chart {sym}"))
        return state

    def test_every_quote_sits_on_its_own_chart(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        self._setup(monkeypatch, ["AAPL", "MU", "AMD"])
        app = AppTest.from_function(_live_layout_app).run()
        assert not app.exception
        assert [m.value for m in app.markdown] == [
            "quote AAPL", "chart AAPL", "quote MU", "chart MU", "quote AMD", "chart AMD",
        ]

    def test_new_symbols_lay_the_tab_out_again(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        state = self._setup(monkeypatch, ["AAPL"])
        app = AppTest.from_function(_live_layout_app).run()
        state.set_symbols(["MU", "AMD"])
        app.run()
        assert not app.exception
        assert [m.value for m in app.markdown] == ["quote MU", "chart MU", "quote AMD", "chart AMD"]

    def test_nothing_streamed_is_one_empty_chart(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        self._setup(monkeypatch, [])
        app = AppTest.from_function(_live_layout_app).run()
        assert not app.exception
        assert not app.markdown
        assert len(app.get("plotly_chart")) == 1


def test_no_chart_drawn_yet_means_nothing_to_redraw(monkeypatch):
    import streamlit as st

    from agent_stonks import ui

    monkeypatch.setattr(st, "session_state", {})
    ui._redraw_live_chart()  # no fragment id kept: a no-op, outside a run too


class TestPortfolioFormatting:
    def test_basket_label_names_up_to_four_symbols(self):
        assert _basket_label(["AAPL", "NVDA"]) == "AAPL, NVDA"
        assert _basket_label(["AAPL", "NVDA", "MU", "AMD"]) == "AAPL, NVDA, MU, AMD"
        assert _basket_label(["AAPL", "NVDA", "MU", "AMD", "INTC"]) == "AAPL, NVDA, MU +2"

    def test_signed_dollars(self):
        assert _signed_dollars(1234.5) == "+$1,234.50"
        assert _signed_dollars(-3.0) == "−$3.00"

    def test_pnl_color(self):
        assert config.PALETTE["up"] in _pnl_color(2.0)
        assert config.PALETTE["down"] in _pnl_color(-0.5)
        assert _pnl_color(0.0) == "" and _pnl_color(None) == "" and _pnl_color(float("nan")) == ""

    def test_et_clock(self):
        assert _et_clock("2024-01-15T14:00:30+00:00") == "09:00:30"
        assert _et_clock("2024-07-15T14:00:30") == "10:00:30"  # naive = UTC


def _breaker_controls_app():
    from agent_stonks import ui
    ui._breaker_controls(ui._get_state())


class TestPairButtons:
    """The Portfolio tab's per-pair Trade again / Sell / Stop trading
    (2026-11-09, the user's request)."""

    KEY = "AAPL:highlow"

    def _setup(self, monkeypatch, running=False):
        from datetime import datetime, timezone

        from agent_stonks import clock, ui
        from agent_stonks.apple_trader import APPLE_TRADER_KEY
        from agent_stonks.broker import Broker
        from agent_stonks.decisions import DecisionTracker

        class Fills(Broker):
            def get_current_price(self, symbol, key, secret, feed="iex"):
                return 100.0

            def submit_order(self, symbol, side, quantity, price):
                return {"status": "filled", "filled_qty": quantity, "filled_price": price}

        clock.set_simulated(datetime(2026, 7, 21, 14, 30, tzinfo=timezone.utc))
        state = AppState()
        state.set_symbols(["AAPL"])
        state.llm_personality = APPLE_TRADER_KEY
        state.apple_trader_levels = {
            "date": "2026-07-21", "ticker": "AAPL", "config": {"model_key": "highlow"},
            "memory": {"entry": None, "stand_down": None, "paused": None},
        }
        state.decision_tracker = DecisionTracker(starting_cash=10_000.0, broker=Fills())
        state.decision_tracker.record_trade("AAPL", "buy", 10, "test", "k", "s")
        state.agent_running = running
        monkeypatch.setattr(ui, "_get_state", lambda: state)
        # The holdings panel's fragment rerun, which AppTest cannot run: the
        # next `run()` draws what it would.
        self.reruns = []
        monkeypatch.setattr(ui.st, "rerun", lambda **kw: self.reruns.append(kw))
        return state

    def test_stop_then_trade_again(self, monkeypatch):
        from streamlit.testing.v1 import AppTest
        from agent_stonks import apple_trader as at, clock

        state = self._setup(monkeypatch)
        try:
            app = AppTest.from_function(_breaker_controls_app).run()
            assert not app.exception
            assert app.button(key=f"breaker_lift_{self.KEY}").disabled
            app.button(key=f"hand_stop_{self.KEY}").click().run()
            assert self.reruns == [{"scope": "fragment"}]
            assert at.stopped_by_hand(state, self.KEY) is not None
            app.run()
            assert app.button(key=f"hand_stop_{self.KEY}").disabled
            assert not app.button(key=f"breaker_lift_{self.KEY}").disabled
            assert any(
                "Stopped by hand — no new buys today; the 10 sh held keep their exits." in c.value
                for c in app.caption
            )
            app.button(key=f"breaker_lift_{self.KEY}").click().run()
            assert at.stopped_by_hand(state, self.KEY) is None
            app.run()
            assert app.button(key=f"breaker_lift_{self.KEY}").disabled
            assert state.breaker_lifts == {}
        finally:
            clock.clear()

    def test_sell_with_no_agent_running_sells_here(self, monkeypatch):
        from streamlit.testing.v1 import AppTest
        from agent_stonks import clock

        state = self._setup(monkeypatch)
        try:
            app = AppTest.from_function(_breaker_controls_app).run()
            app.button(key=f"hand_sell_{self.KEY}").click().run()
            assert not app.exception
            assert state.decision_tracker.position_for("AAPL") == 0
            assert app.toast[0].value == "Sold 10 AAPL @ $100.00."
            assert self.reruns == []
            app.run()
            assert app.button(key=f"hand_sell_{self.KEY}").disabled
        finally:
            clock.clear()

    def test_sell_with_the_agent_running_asks_its_trader(self, monkeypatch):
        from streamlit.testing.v1 import AppTest
        from agent_stonks import apple_trader as at, clock

        state = self._setup(monkeypatch, running=True)
        try:
            app = AppTest.from_function(_breaker_controls_app).run()
            app.button(key=f"hand_sell_{self.KEY}").click().run()
            assert not app.exception
            assert state.decision_tracker.position_for("AAPL") == 10
            assert at.hand_sell_asked(state, self.KEY) is not None
            app.run()
            assert app.button(key=f"hand_sell_{self.KEY}").disabled
            assert any("Selling its 10 sh at market, now." in c.value for c in app.caption)
        finally:
            clock.clear()


def test_hidden_live_charts_preserve_widget_and_background_work(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from agent_stonks import ui

    state = AppState()
    state.set_symbols(["AAPL"])
    calls = []
    monkeypatch.setattr(ui, "_get_state", lambda: state)
    for name in ("_page_watchdog", "_session_timer", "_resume_after_restart", "_retry_connection_wait",
                 "_sidebar_status", "_recovery_banner", "_agent_panel", "_execution_controls"):
        monkeypatch.setattr(ui, name, lambda *a, **kw: None)
    monkeypatch.setattr(ui.last_setup, "remember", lambda: None)
    monkeypatch.setattr(ui.last_setup, "restore", lambda: None)
    for name in ("_poll_hidden_walls", "_sample_hidden_portfolio", "_trade_sound_fragment",
                 "_chart_panel", "_price_ticker", "model_catalogue_panel"):
        monkeypatch.setattr(ui, name, lambda *a, name=name: calls.append(name))

    def controls():
        st.selectbox("Timeframe", ["1Min", "5Min"], key="live_timeframe")
        st.text_input("Choice", key="custom_setting")

    monkeypatch.setattr(ui, "_live_chart_controls", controls)
    app = AppTest.from_string("from agent_stonks.ui import build_ui\nbuild_ui()").run()
    assert not app.exception
    assert "_chart_panel" not in calls
    assert {"_poll_hidden_walls", "_sample_hidden_portfolio", "_trade_sound_fragment"} <= set(calls)
    app.session_state["dashboard_tab"] = "📡 Live"
    app.run()
    assert not app.exception and calls.count("_chart_panel") == 1
    # AppTest's simulated browser sends the first tab on each interaction.
    app.session_state["dashboard_tab"] = "📡 Live"
    app.text_input(key="custom_setting").input("saved").run()
    app.session_state["dashboard_tab"] = "📡 Live"
    app.selectbox(key="live_timeframe").select("5Min").run()
    calls.clear()
    app.session_state["dashboard_tab"] = "🧠 ML Models"
    app.run()
    assert not app.exception and "model_catalogue_panel" in calls
    assert "_chart_panel" not in calls and "_price_ticker" not in calls
    app.session_state["dashboard_tab"] = "📡 Live"
    app.run()
    assert not app.exception
    assert app.text_input(key="custom_setting").value == "saved"
    assert app.selectbox(key="live_timeframe").value == "5Min"
