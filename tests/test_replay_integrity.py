"""Regressions for session outcomes, replay isolation and atomic refresh."""
from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from agent_stonks import agent, apple_trader as at, historical, minute_tapes as tapes
from agent_stonks.state import AppState
from ml_lab import tuning
from simlab.patches import simulation_context

DAY = date(2026, 7, 21)


@pytest.mark.parametrize("trader_type, module", [
    (at.GoodMomentsTrader, at._goodmoments), (at.Next2hTrader, at._next2h),
])
def test_failed_planner_marks_day_even_after_log_translation(trader_type, module, monkeypatch):
    def fail(*args):
        raise ValueError("missing ADR")

    monkeypatch.setattr(module(), "is_half_day", lambda day: False)
    monkeypatch.setattr(module(), "session_adr", fail)
    state = AppState()
    trader = trader_type()
    assert not trader._plan_session({}, state, DAY)
    log = list(state.agent_log)
    assert log[-1]["reason"] == "missing ADR"
    assert log[-1]["model"] == trader.config.model_key
    log[-1]["text"] = "translated"
    result = SimpleNamespace(agent_log=log, equity=[], decisions=[], starting_cash=100,
                             final_value=100, error=None)
    assert tuning.score(result, [DAY])["no_forecast_days"] == [DAY.isoformat()]


@pytest.mark.parametrize("offset, expected", [(0, 2), (15, None), (None, None)])
def test_market_window_must_overlap(monkeypatch, offset, expected):
    def bars(start):
        return [{"t": tapes.bar_time(DAY, start + i).isoformat(), "c": 100 + i} for i in range(3)]

    spy = [] if offset is None else bars(offset)
    monkeypatch.setattr(historical, "fetch_intraday_volume_bars", lambda *args: spy)
    value = agent._market_window_return(bars(0))
    assert value == pytest.approx(expected) if expected else value is None


def test_replay_never_downloads_current_closes(monkeypatch):
    monkeypatch.setattr(historical, "fetch_close_series", lambda *args: pytest.fail("live read"))
    market = SimpleNamespace(series={}, completed_daily_bars=lambda *a: [])
    with simulation_context(market):
        assert historical.fetch_market_beta("TEST") is None


def test_replay_worker_reuses_only_unchanged_sessions(monkeypatch, tmp_path):
    from agent_stonks import market_fall, model_inputs, next2h_model

    monkeypatch.setattr(model_inputs, "DATA", tmp_path)
    monkeypatch.setattr(model_inputs, "_memo_versions", {})
    monkeypatch.setattr(tapes, "HISTORY_DIR", tmp_path)
    monkeypatch.setattr(market_fall, "_sessions", {})
    monkeypatch.setattr(next2h_model, "_forecast_memo", {})
    config = at.AppleTraderConfig(model_key="next2h", no_buy_spy_fall_k=1.0)
    model_inputs.prepare_replay(config)
    market_fall._sessions[DAY] = object()
    next2h_model._forecast_memo[DAY] = object()
    model_inputs.prepare_replay(config)
    assert DAY in market_fall._sessions and DAY in next2h_model._forecast_memo
    (tmp_path / "QQQ_sip.parquet").touch()
    model_inputs.prepare_replay(config)
    assert DAY in market_fall._sessions and not next2h_model._forecast_memo
    (tmp_path / "SPY_tape.json").write_text("{}")
    model_inputs.prepare_replay(config)
    assert not market_fall._sessions


def test_missing_regular_bars_are_distinct_from_a_valid_flat_day():
    from simlab.engine import SimulationEngine

    market = SimpleNamespace(step_times=lambda day: [], session_close=lambda day: tapes.bar_time(day, 390))
    state = AppState()
    config = SimpleNamespace(rule_config={"model_key": "highlow3"})
    engine = SimpleNamespace(cycles_run=0, market=market, app=state, config=config)
    SimulationEngine._run_rule_day(engine, DAY, None)
    assert state.agent_log[-1]["session_outcome"] == "missing_bars"
    flat = DAY + timedelta(days=1)
    result = SimpleNamespace(agent_log=list(state.agent_log), equity=[], decisions=[],
                             starting_cash=100, final_value=100, error=None)
    score = tuning.score(result, [DAY, flat])
    assert score["no_forecast_days"] == [DAY.isoformat()]
    assert score["sat_out_days"] == [] and score["days_traded"] == 0


def test_replay_history_version_ignores_future_and_detects_correction(tmp_path, monkeypatch):
    monkeypatch.setattr(tapes, "HISTORY_DIR", tmp_path)
    config = at.AppleTraderConfig(model_key="highlow3")
    def version():
        return tuning.replay_version(config, [DAY], "live")

    def publish(values):
        frame = pd.DataFrame({"close": values}, index=pd.DatetimeIndex([
            tapes.bar_time(DAY + timedelta(days=i), 0) for i in range(len(values))]))
        tapes._write_tapes("QQQ", {"from": DAY.isoformat(), "through": frame.index[-1].date().isoformat()},
                           {"iex": frame, "sip": frame})

    publish([100])
    old = version()
    publish([100, 110])
    assert version() == old
    publish([105, 110])
    assert version() != old


def test_failed_second_tape_write_keeps_both_old_feeds(tmp_path, monkeypatch):
    monkeypatch.setattr(tapes, "HISTORY_DIR", tmp_path)
    index = {"from": DAY.isoformat(), "through": DAY.isoformat()}
    frame = pd.DataFrame({"close": [100]}, index=pd.DatetimeIndex([tapes.bar_time(DAY, 0)]))
    tapes._write_tapes("TEST", index, dict.fromkeys(tapes.FEEDS, frame))
    write = pd.DataFrame.to_parquet
    def interrupted(self, path):
        if self.iloc[0, 0] == 102:
            raise OSError("full")
        write(self, path)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupted)
    with pytest.raises(OSError):
        tapes._write_tapes("TEST", index, {"sip": frame + 1, "iex": frame + 2})
    result = tapes.raw_history("TEST", DAY, DAY + timedelta(days=1))
    assert [result[f].iloc[0, 0] for f in tapes.FEEDS] == [100, 100]


def _write_premarket(root, start, offset):
    from agent_stonks import next2h_model as model

    model.CACHE_DIR = root
    frame = pd.DataFrame([[-1, 104., 99., 800]], columns=model.PM_COLS)
    model._fetch_premarket = lambda *args: (frame, frame)
    start.wait(timeout=30)
    model.premarket_bars("TEST", pd.Timestamp(DAY + timedelta(days=offset)), 0, "key", "secret", False)


def test_two_workers_merge_premarket_days(tmp_path, monkeypatch):
    import json
    import multiprocessing
    import sys
    from types import ModuleType

    # Streamlit AppTest leaves its generated page as __main__. A spawned
    # interpreter must import this worker, not rerun the last page without
    # the widget arguments injected by AppTest.
    monkeypatch.setitem(sys.modules, "__main__", ModuleType("__main__"))
    context = multiprocessing.get_context("spawn")
    ready = context.Barrier(2)
    workers = [context.Process(target=_write_premarket, args=(tmp_path, ready, i)) for i in range(2)]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=45)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
    payload = json.loads((tmp_path / "TEST_premarket.json").read_text())
    assert sorted(payload["days"]) == ["2026-07-21", "2026-07-22"]


def test_beta_adjustment_through_momentum_tool(monkeypatch):
    state = AppState()
    state.set_symbols(["AAPL"])
    symbol = state.sym("AAPL")
    bars = [{"t": tapes.bar_time(DAY, i).isoformat(), "c": 100+i, "v": 100,
             "o": 100+i, "h": 101+i, "l": 99+i} for i in range(6)]
    symbol.bars.extend(bars)
    monkeypatch.setattr(agent, "_fetch_prev_session_bars", lambda *a: None)
    monkeypatch.setattr(historical, "fetch_market_beta", lambda *a: {"beta": 1.5, "window_days": 90})
    monkeypatch.setattr(historical, "fetch_intraday_volume_bars", lambda *a: bars)
    neutral = agent._tool_analyze_intraday_momentum(symbol)["market_neutral_momentum"]
    assert neutral["market_return_pct"] == 5 and neutral["residual_pct"] == -2.5


def test_tape_cache_returns_independent_slices_across_dst(tmp_path, monkeypatch):
    monkeypatch.setattr(tapes, "HISTORY_DIR", tmp_path)
    days = [date(2026, 3, 6), date(2026, 3, 9)]
    index = pd.DatetimeIndex([tapes.bar_time(day, 0) for day in days])
    frame = pd.DataFrame({"close": [100, 110]}, index=index)
    tapes._write_tapes("TEST", {"from": "2026-03-06", "through": "2026-03-09"},
                       dict.fromkeys(tapes.FEEDS, frame))
    for day, expected in zip(days, [100, 110]):
        before = day + timedelta(days=1)
        read = tapes.raw_history("TEST", day, before)
        assert read["sip"].close.tolist() == [expected]
        read["sip"].iloc[0, 0] = 0
        assert tapes.raw_history("TEST", day, before)["sip"].close.tolist() == [expected]
