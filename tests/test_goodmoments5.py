"""MU's barrier forecasts and the one-entry policy from FinNotebooks/GoodMoments5."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from agent_stonks import apple_models, model_catalogue, orchestra
from agent_stonks import apple_trader as at
from agent_stonks import goodmoments5_model as gm
from ml_lab import tuning
from tests.notebook_data import ROOT

PROJECT = ROOT / "GoodMoments5"
KEY = "goodmoments5"
DAY = pd.Timestamp("2026-12-14")


def test_registry_and_rules():
    assert KEY in apple_models.keys_for("MU")
    assert apple_models.get(KEY).tickers == ("MU",)
    assert apple_models.load(KEY, "AAPL") is None
    config = at.shipped_config("MU", KEY)
    assert isinstance(at.build_trader(config), at.GoodMoments5Trader)
    assert (config.gm5_enter, config.gm5_exit, config.gm5_take_k, config.gm5_stop_k) == (
        0.78, 0.74, 0.15, 0.225
    )
    assert at.config_signature(config) != at.config_signature(replace(config, gm5_exit=0.7))
    assert at.config_signature(config) == at.config_signature(replace(config, gm_enter=0.1))
    assert "MU:goodmoments5" in orchestra.all_pairs()
    assert set(tuning.axes_for(KEY, tuning.SWEEPABLE)) == {
        "position_pct", "gm5_enter", "gm5_exit", "gm5_stop_k", "gm5_take_k",
    }
    assert not set(tuning.default_axes(KEY)).intersection(tuning.axes_for("highlow", tuning.AXES))
    with pytest.raises(ValueError):
        replace(config, gm5_exit=config.gm5_enter)


def test_reject_missing_or_mismatched_pack(tmp_path, monkeypatch):
    path = tmp_path / "fit.json"
    monkeypatch.setenv("APPLE_GOODMOMENTS5_MODEL_MU", str(path))
    assert apple_models.load(KEY, "MU") is None
    assert str(path) in apple_models.unavailable_reason(KEY, "MU")
    path.write_text(json.dumps({"ticker": "AAPL"}))
    assert not model_catalogue.spec(KEY, "MU").available
    assert apple_models.load(KEY, "MU") is None


def test_minute_features_respect_gaps_and_an_early_close():
    """Clock windows expire even when a trading halt leaves no intervening rows."""
    day = pd.Timestamp("2026-11-27")
    ctx = gm.Session(day, 210, 10, np.full(210, 0.01))
    index = pd.date_range("2026-11-27 09:30", periods=210, freq="min", tz="America/New_York")
    bars = pd.DataFrame({"open": 100., "high": 104., "low": 99., "close": [103., 103., 103.]},
                        index=index[[0, 15, 209]])
    f = pd.DataFrame(gm._features(ctx, bars), columns=gm.FEATURES)
    assert f.minutes_left.tolist() == [209, 194, 0]
    assert f.rv_15.iloc[1] == pytest.approx(0.5 * np.log(0.002 / 0.012))
    assert f.rv_60.iloc[2] == pytest.approx(0.5 * np.log(0.005 / 0.015))
    assert f.usual_remaining.iloc[-1] == 0
    np.testing.assert_array_equal(gm._features(ctx, bars.iloc[:2]), f.iloc[:2].to_numpy())
    with pytest.raises(ValueError, match="timezone-aware"):
        gm._features(ctx, bars.tz_localize(None))
    with pytest.raises(ValueError, match="75 prior MU sessions, found 0"):
        gm.prepare(bars, day)


@pytest.mark.parity
@pytest.mark.skipif(not (PROJECT / "data/processed/predictions.parquet").exists(),
                    reason="optional FinNotebooks predictions")
def test_saved_fit_every_held_out_minute():
    pytest.importorskip("lightgbm")
    if not gm.model_path().is_file():
        pytest.skip("export the GoodMoments5 model first")
    bundle = apple_models.load(KEY, "MU")
    assert bundle and model_catalogue.spec(KEY, "MU").n_features == 12
    data = PROJECT / "data/processed"
    expected = pd.read_parquet(data / "predictions.parquet", columns=["probability", "barrier", "adr"])
    bars = pd.read_parquet(data / "bars.parquet", columns=gm.OHLC).loc["2026-01":]
    dates = bars.index.tz_localize(None).normalize()
    for day, group in expected.groupby(expected.index.tz_localize(None).normalize()):
        history = bars[(dates >= day - pd.Timedelta(days=gm.HISTORY_DAYS)) & (dates < day)]
        context = gm.prepare(history, day)
        actual = gm.forecast_from(bundle, context, bars.loc[group.index])
        assert actual.index.equals(group.index)
        for name in ("probability", "barrier", "adr"):
            np.testing.assert_allclose(actual[name], group[name], atol=1e-10, rtol=0, err_msg=str(day))
        assert actual.probability.iloc[-1] == 0
        prefix = bars.loc[group.index[:62]]
        assert gm.forecast_at(bundle, context, prefix) == pytest.approx(actual.iloc[61].to_dict())


@pytest.fixture
def paper_run():
    from agent_stonks import clock
    from agent_stonks.broker import Broker
    from agent_stonks.decisions import DecisionTracker
    from agent_stonks.state import AppState

    class Paper(Broker):
        price = 101.0

        def get_current_price(self, *args, **kwargs):
            return self.price

        def submit_order(self, symbol, side, quantity, price):
            return {"status": "filled", "filled_qty": quantity, "filled_price": price}

    cfg = at.AppleTraderConfig(ticker="MU", model_key=KEY, no_buy_spy_fall_k=0,
                               sell_on_spy_drop_k=0, no_buy_down_negative_gamma=False, skip_events=())
    agent = at.build_trader(cfg)
    state = AppState()
    state.set_symbols(["MU"])
    broker = Paper()
    ledger = DecisionTracker(starting_cash=100000, broker=broker)
    yield agent, state, ledger, broker
    clock.clear()


@pytest.mark.parity
@pytest.mark.skipif(not all((PROJECT / f).is_file() for f in (
    "data/processed/predictions.parquet", "reports/test_model.csv", "reports/simulation_model.csv",
)), reason="optional FinNotebooks trading reports")
def test_saved_policy_entry_and_exit_bars(paper_run, monkeypatch):
    """Isolate policy timing using the notebook's scores and reference entry fills."""
    from agent_stonks import clock
    from agent_stonks import rule_agent as ra

    agent, state, ledger, broker = paper_run
    agent.quiet_read = True
    reports = pd.concat([pd.read_csv(PROJECT / "reports" / f"{split}_model.csv", index_col="date")
                         for split in ("test", "simulation")])
    data = pd.read_parquet(PROJECT / "data/processed/predictions.parquet",
                           columns=[*gm.OHLC, "minute", "adr", "probability", "barrier"])
    data = data.rename(columns={"minute": "minutes_from_open"})
    minute = pd.Timedelta(minutes=1)
    monkeypatch.setattr(at.momentum_regime, "minute_frame", lambda sym: frame)
    monkeypatch.setattr(gm, "session_inputs", lambda *args: context)
    monkeypatch.setattr(gm, "forecast_at", lambda *args: forecast)
    for date, report in reports.iterrows():
        bars = data.loc[date]
        signals = np.flatnonzero(bars.probability >= agent.config.gm5_enter)
        if report.reason == "flat":
            assert not len(signals) or signals[0] + 2 >= len(bars) - 1
            continue
        context = gm.Session(pd.Timestamp(date), len(bars), bars.adr.iloc[0], np.ones(len(bars)))
        assert bars.index[signals[0]] == pd.Timestamp(report.signal)
        entry = None
        for i in range(signals[0], len(bars) - 1):
            frame = bars.iloc[:i + 1]
            stamp = bars.index[i]
            clock.set_simulated((stamp + minute).tz_convert("UTC").to_pydatetime())
            forecast = frame.iloc[-1][["adr", "probability", "barrier"]].to_dict()
            broker.price = float(bars.open.iloc[i + 1])
            outcome = agent.run_cycle({}, state, ledger)
            if outcome == ra.BOUGHT:
                entry = stamp + minute
                assert entry == pd.Timestamp(report.entry)
                assert agent.entry["take"] == pytest.approx(report.target)
                assert agent.entry["stop"] == pytest.approx(report.stop)
            if outcome == ra.SOLD:
                assert entry is not None
                reason = [e["exit"] for e in state.agent_log if "exit" in e][-1]
                assert {"take": "target", "stop": "stop", "signal": "signal"}[reason] == report.reason
                # Standing levels are detected on the bar itself. Score exits
                # are routed for the following open after the extra minute.
                assert (stamp + minute if reason == "signal" else stamp) == pd.Timestamp(report.exit)
                break
        else:
            pytest.fail(f"Missing completed trade on {date}")


@pytest.fixture
def run_bar(paper_run, monkeypatch):
    from agent_stonks import clock

    agent, state, ledger, _ = paper_run
    cfg = agent.config
    monkeypatch.setattr(gm, "session_inputs", lambda day, *a: gm.Session(day, 210, 10, np.ones(210)))
    start = pd.Timestamp("2026-11-27 09:30", tz="America/New_York")

    def step(minute, probability, low=100, high=101, restart=False):
        nonlocal agent
        if restart:
            agent = at.build_trader(cfg)
        stamp = start + pd.Timedelta(minutes=minute)
        clock.set_simulated((stamp + pd.Timedelta(minutes=1)).tz_convert("UTC").to_pydatetime())
        state.sym("MU").bars.append({"t": stamp.isoformat(), "o": 100, "c": 100,
                                      "l": low, "h": high, "v": 10})
        def forecast(*args):
            if probability is None:
                raise ValueError("No valid score")
            return {"probability": probability, "barrier": 101.5, "adr": 10}

        monkeypatch.setattr(gm, "forecast_at", forecast)
        return agent.run_cycle({}, state, ledger)

    step.state = state
    step.ledger = ledger
    return step


def test_one_entry_lag_fills_restart_and_stop_priority(run_bar):
    from agent_stonks import rule_agent as ra

    assert run_bar(0, 0.78) == ra.HOLD
    assert run_bar(1, 0.1, restart=True) == ra.BOUGHT
    memory = run_bar.state.apple_trader_levels["memory"]
    assert memory["entry"]["take"] == 102.5
    assert memory["entry"]["stop"] == 98.75
    assert run_bar(2, 0.8, low=98, high=103) == ra.SOLD
    assert [e["exit"] for e in run_bar.state.agent_log if "exit" in e] == ["stop"]
    assert run_bar(3, 0.95, restart=True) == ra.HOLD
    assert run_bar(4, 0.95) == ra.HOLD
    assert run_bar.ledger.position_for("MU") == 0


def test_delayed_score_exit_ignores_pre_fill_score(run_bar):
    from agent_stonks import rule_agent as ra

    assert run_bar(0, 0.9) == ra.HOLD
    assert run_bar(1, 0.3) == ra.BOUGHT
    assert run_bar(2, 0.74) == ra.HOLD
    assert run_bar(3, 0.85, restart=True) == ra.SOLD
    assert [e["exit"] for e in run_bar.state.agent_log if "exit" in e] == ["signal"]


def test_does_not_route_a_stale_signal_or_trade_a_non_minute_feed(run_bar):
    from agent_stonks import rule_agent as ra

    assert run_bar(0, 0.9) == ra.HOLD
    assert run_bar(2, 0.6) == ra.HOLD
    assert run_bar(3, 0.9) == ra.HOLD
    run_bar.state.timeframe = "5Min"
    assert run_bar(4, 0.9) == ra.HOLD
    assert run_bar.ledger.position_for("MU") == 0


def test_early_flatten(run_bar):
    from agent_stonks import rule_agent as ra

    assert run_bar(200, 0.85) == ra.HOLD
    assert run_bar(201, 0.85) == ra.BOUGHT
    assert run_bar(204, 0.85) == ra.SOLD


def test_score_failure_cannot_disable_a_stop(run_bar):
    from agent_stonks import rule_agent as ra

    assert run_bar(0, 0.9) == ra.HOLD
    assert run_bar(1, None) == ra.HOLD
    assert run_bar.ledger.position_for("MU") == 0
    assert run_bar(2, 0.9) == ra.HOLD
    assert run_bar(3, 0.8) == ra.BOUGHT
    assert run_bar(4, None, low=98) == ra.SOLD
    assert run_bar.ledger.position_for("MU") == 0


def test_drift_uses_only_strictly_later_highs(monkeypatch):
    from ml_lab import drift

    index = pd.date_range("2026-12-14 09:30", periods=390, freq="min", tz="America/New_York")
    bars = pd.DataFrame({"open": 100., "high": 100., "low": 99., "close": 100.,
                         "minutes_from_open": range(390)}, index=index)
    bars.iloc[1, 1] = 102
    # Only minute 0 can succeed. Minute 1 cannot count its own high.
    expected = np.zeros(390)
    expected[0] = 1
    fc = pd.DataFrame({"barrier": 101.5, "probability": expected}, index=index)
    monkeypatch.setattr(apple_models, "load", lambda *a: {"metadata": {"fit_through": "2025-06-30"}})
    monkeypatch.setattr(drift, "stored_minute_days", lambda *a: [DAY.date()])
    monkeypatch.setattr(drift, "_session_frame", lambda *a: bars)
    monkeypatch.setattr(gm, "session_inputs", lambda *a: gm.Session(DAY, 390, 10, np.ones(390)))
    monkeypatch.setattr(gm, "forecast_from", lambda *a: fc)
    result = drift.evaluate_goodmoments5("MU", "sip")
    assert result["rows"][0]["brier"] == 0
    assert result["rows"][0]["log_loss"] == pytest.approx(0)


def test_overlay_uses_closed_bars_and_one_signal(monkeypatch):
    from agent_stonks import clock
    from agent_stonks import model_overlays as overlays

    key = overlays.GOODMOMENTS5_SIGNAL_KEY
    assert overlays.for_models([KEY], "MU")["keys"] == [key]
    assert key not in overlays.keys_for("AAPL")
    index = pd.date_range("2026-12-14 09:30", periods=5, freq="min", tz="America/New_York")
    bars = [{"t": t.isoformat(), "o": 100., "h": 101., "l": 99., "c": 100.} for t in index]
    monkeypatch.setattr(clock, "now", lambda: index[-1])
    monkeypatch.setattr(apple_models, "load", lambda *a: {})
    monkeypatch.setattr(gm, "session_inputs", lambda *a: gm.Session(DAY, 390, 10, np.ones(390)))
    monkeypatch.setattr(gm, "forecast_from", lambda b, ctx, frame: pd.DataFrame(
        {"probability": [0.7, 0.8, 0.6, 0.9], "barrier": 101.5}, index=frame.index))
    result = overlays.compute([key], "MU", bars, trader_config=at.shipped_config("MU", KEY))
    assert not result["notes"]
    assert result["items"][0]["values"] == [70, 80, 60, 90]
    assert sum(item["kind"] == "event" for item in result["items"]) == 1
    result = overlays.compute([key], "MU", bars, timeframe="5Min")
    assert not result["items"] and "1Min" in result["notes"][0]


def _forms():
    import streamlit as st

    from agent_stonks import apple_trader_ui as ui

    copy = ui.FormCopy(prefix="g", unavailable_suffix="", instrument_help="", model_help="")
    if st.session_state["race"]:
        st.session_state["out"] = ui.orchestra_params(["MU"], copy)
    else:
        st.session_state["out"] = ui.params(["MU"], copy)


@pytest.mark.parametrize("race", [False, True])
def test_streamlit_policy_controls(monkeypatch, race):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(apple_models, "load", lambda *a: {})
    app = AppTest.from_function(_forms, default_timeout=30)
    app.session_state["race"] = race
    app.session_state["g_pairs"] = ["MU:goodmoments5"]
    app.session_state["g_ticker"] = "MU"
    app.session_state["g_model_MU"] = KEY
    app.run()
    assert not app.exception
    app.number_input(key="g_gm5_stop_k_goodmoments5_MU").set_value(0.25).run()
    assert not app.exception
    out = app.session_state["out"]
    config = out.racers[0] if race else out
    assert (config.model_key, config.gm5_stop_k, config.gm5_exit) == (KEY, 0.25, 0.74)
    app.number_input(key="g_gm5_enter_goodmoments5_MU").set_value(0.7).run()
    assert not app.exception
    out = app.session_state["out"]
    config = out.racers[0] if race else out
    assert config.gm5_exit < config.gm5_enter == 0.7
