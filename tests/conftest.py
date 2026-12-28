"""Suite-wide guards.

The important one: no test may reach a real Alpaca trading account.

That is not hypothetical. `simlab/runner.py` calls `load_dotenv()` at import
time, so the moment any test imports it the developer's real `.env` — live
market-data keys, and a paper trading key that Alpaca will happily authenticate
— is in `os.environ` for the rest of the session. Tests that read credentials
from the environment then quietly stop being hermetic: they pass or fail
depending on whose machine they run on, and they authenticate against a real
brokerage account to do it.

Stripping the variables for every test kills the whole class of problem at the
root. A test that wants credentials sets them itself with `monkeypatch.setenv`,
which makes the dependency visible in the test that has it, and keeps the value
fake.
"""
import pytest

# Every variable that could name a tradable Alpaca account, including the
# market-data pair, which `trading_mode` accepts as the paper fallback.
_ALPACA_ENV_VARS = (
    "ALPACA_API_KEY",
    "ALPACA_SECRET",
    "ALPACA_PAPER_API_KEY",
    "ALPACA_PAPER_SECRET",
    "ALPACA_LIVE_API_KEY",
    "ALPACA_LIVE_SECRET",
    "ALPACA_ENABLE_LIVE_TRADING",
)


@pytest.fixture(autouse=True)
def _no_real_alpaca_credentials(monkeypatch):
    """Remove every Alpaca credential from the environment for each test."""
    for var in _ALPACA_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


# Everything that says where an IBKR gateway is, or arms its live account.
_IBKR_ENV_VARS = (
    "IBKR_HOST",
    "IBKR_PAPER_PORT",
    "IBKR_LIVE_PORT",
    "IBKR_CLIENT_ID",
    "IBKR_PAPER_ACCOUNT",
    "IBKR_LIVE_ACCOUNT",
    "IBKR_ENABLE_LIVE_TRADING",
)


@pytest.fixture(autouse=True)
def _no_real_ibkr_gateway(monkeypatch):
    """No test may reach a real TWS / IB Gateway, which needs no credentials
    at all -- only one running on this machine. The real `ib_async.IB` is
    never made: a test that wants a gateway passes a fake `ib_factory`. Each
    test gets an empty client registry, adopts nothing left running by
    another, and has its clients closed afterwards."""
    from agent_stonks import ibkr_trading

    for var in _IBKR_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    def refuse():
        raise ibkr_trading.IbkrError("tests may not connect to a real TWS / IB Gateway")

    clients: dict = {}
    monkeypatch.setattr(ibkr_trading, "_default_ib_factory", refuse)
    monkeypatch.setattr(ibkr_trading, "_clients", clients)
    monkeypatch.setattr(ibkr_trading, "ADOPT_RUNNING", False)
    yield
    for client in list(clients.values()):
        client.close()


@pytest.fixture(autouse=True)
def _no_live_bar_tiers(monkeypatch):
    """Stub the network tiers `bar_history.fetch_live_bars` adds on top of the
    resolved feed -- the yfinance regular-session window and the young IEX
    window -- so a test that fakes `fetch_bars` does not also download real
    yfinance bars. Tests of those tiers patch them back in themselves."""
    from agent_stonks import bar_history

    monkeypatch.setattr(bar_history, "_yfinance_window", lambda *a, **k: [])
    monkeypatch.setattr(bar_history, "_fetch_recent_bars", lambda *a, **k: [])


@pytest.fixture(autouse=True)
def _session_files_in_tmp(monkeypatch, tmp_path):
    """Keep `session_store`'s day files out of the real data/sessions/, and
    start every test with no state owning a day and no run resumed."""
    from agent_stonks import cash_orders, session_store

    monkeypatch.setattr(cash_orders, "ORDER_DIR", tmp_path / "order_state")

    monkeypatch.setattr(session_store, "SESSION_DIR", tmp_path / "sessions")
    monkeypatch.setattr(session_store, "_owners", {})
    monkeypatch.setattr(session_store, "_resumed", set())


@pytest.fixture(autouse=True)
def _net_gamma_in_tmp(monkeypatch, tmp_path):
    """Keep the live chart's kept net gamma values out of the real
    data/net_gamma/, and start every test with none kept in memory."""
    from agent_stonks import gamma_history

    monkeypatch.setattr(gamma_history, "CACHE_DIR", tmp_path / "net_gamma")
    monkeypatch.setattr(gamma_history, "_kept", {})


@pytest.fixture(autouse=True)
def _days_off_hermetic(monkeypatch, tmp_path):
    """Keep the days-off check (`event_days`) off Yahoo's earnings dates and
    out of the real data/event_days/: no report on record, no briefing
    verdict kept. The calendar file is read as shipped. Tests of the check
    patch these back in themselves."""
    from agent_stonks import event_days

    monkeypatch.setattr(event_days, "fetch_earnings_stamps", lambda *a, **k: [])
    monkeypatch.setattr(event_days, "VERDICTS_DIR", tmp_path / "event_days" / "verdicts")


@pytest.fixture(autouse=True)
def _last_setup_in_tmp(monkeypatch, tmp_path):
    """Keep the dashboard's remembered setup out of the real
    data/last_setup.json."""
    from agent_stonks import last_setup

    monkeypatch.setattr(last_setup, "SETUP_PATH", tmp_path / "last_setup.json")


@pytest.fixture(autouse=True)
def _base_configs_in_tmp(monkeypatch, tmp_path):
    """Keep the pairs' base configurations (`base_configs`) out of the real
    data/apple_trader_base.json, so every test starts from the shipped
    defaults whatever ML Lab has set on this machine."""
    from agent_stonks import base_configs

    monkeypatch.setattr(base_configs, "BASE_PATH", tmp_path / "apple_trader_base.json")
    monkeypatch.setattr(base_configs, "_cache", None)


@pytest.fixture(autouse=True)
def _orchestra_defaults_in_tmp(monkeypatch, tmp_path):
    """Keep Orchestra's default pairs (`orchestra_defaults`) out of the real
    data/orchestra_pairs.json, so Orchestra opens on the tuned pairs whatever
    ML Lab has set on this machine."""
    from agent_stonks import orchestra_defaults

    monkeypatch.setattr(orchestra_defaults, "PAIRS_PATH", tmp_path / "orchestra_pairs.json")


@pytest.fixture(autouse=True)
def _tuning_jobs_in_tmp(monkeypatch, tmp_path):
    """Keep ML Lab's tuning jobs out of the real data/simlab/tuning/, so
    Orchestra's race order (`orchestra.tuning_profits`) is the order its pairs
    are given in, whatever ML Lab has tuned on this machine."""
    from agent_stonks import orchestra
    from ml_lab import tuning

    monkeypatch.setattr(tuning, "TUNING_DIR", tmp_path / "tuning")
    monkeypatch.setattr(orchestra, "_profits_cache", None)
    yield
    # Only a lab's page keeps parsed records (`build_ui` turns it on): a test
    # that drew it must not leave them kept for the next.
    tuning.keep_parsed_records(False)


@pytest.fixture(autouse=True)
def _no_tuning_job_described(monkeypatch):
    """No test may ask a language model to describe a tuning job: the Tuning
    tab does it by itself for a pair with several, and the developer's keys are
    in the environment once `simlab.runner` is imported. Tests of it patch the
    keys and `_ask` back in."""
    from ml_lab import job_descriptions

    def refuse(asked):
        raise AssertionError("a test asked a language model to describe a tuning job")

    monkeypatch.setattr(job_descriptions, "_keys", dict)
    monkeypatch.setattr(job_descriptions, "_ask", refuse)
    monkeypatch.setattr(job_descriptions, "_failed", {})


@pytest.fixture(autouse=True)
def _no_base_replays_started(monkeypatch):
    """No test may start Insights' replays (`base_replays`): the process is
    one of its own, on the real data/simlab/ whatever the test patched."""
    from ml_lab import base_replays

    def refuse():
        raise AssertionError("a test started the base configurations' replays")

    monkeypatch.setattr(base_replays, "_spawn", refuse)


@pytest.fixture(autouse=True)
def _notification_settings_in_tmp(monkeypatch, tmp_path):
    """Keep the email settings out of the real data/notifications.json, so no
    test that fills a trade can email whoever is set there."""
    from agent_stonks import email_stop, notifications

    monkeypatch.setattr(notifications, "SETTINGS_PATH", tmp_path / "notifications.json")
    # Nor the stops already obeyed: a test's must not hide a real one.
    monkeypatch.setattr(email_stop, "HANDLED_PATH", tmp_path / "email_stop.json")


@pytest.fixture(autouse=True)
def _session_start_by_hand(monkeypatch, tmp_path):
    """Keep the planned start (`session_start`) out of the real
    data/session_start.json, and start no thread for it: a test calls `_tick`
    itself. One that tests the thread patches `_launch` back in."""
    from agent_stonks import session_start

    monkeypatch.setattr(session_start, "PLAN_PATH", tmp_path / "session_start.json")
    monkeypatch.setattr(session_start, "_launch", lambda state: None)


@pytest.fixture(autouse=True)
def _no_real_connectivity_probe(monkeypatch):
    """The sidebar's connection probe opens TCP connections to Alpaca; no
    test may, and a probe failing in the background must not leave the next
    test "offline". Each test starts online, with a probe that says so; a
    test that wants an outage sets `connectivity._probe` or the status itself."""
    from agent_stonks import connectivity

    monkeypatch.setattr(connectivity, "_probe", lambda: (True, ""))
    connectivity._reset_for_tests(online=True)
    yield
    connectivity._reset_for_tests(online=True)
