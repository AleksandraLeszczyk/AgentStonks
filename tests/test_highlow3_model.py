"""HighLow3's two saved regressions, their point-in-time inputs and the app wiring."""
import json
from datetime import date, timedelta
from tests.notebook_data import ROOT as NOTEBOOK_ROOT
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent_stonks import apple_models, apple_trader, minute_tapes, model_catalogue, model_overlays
from agent_stonks import highlow3_model as hl
from ml_lab import drift
from simlab.rule_agents import rule_agent

DAY = pd.Timestamp("2026-11-27")  # 13:00 close
TZ = "America/New_York"


def _pack():
    def head(side, name, intercept):
        columns = hl.COLUMNS[side]
        n = len(columns)
        return {"name": name, "columns": columns, "intercept": intercept,
                "coef": [0.] * n, "mean": [0.] * n, "scale": [1.] * n}

    return {
        "kind": "highlow3", "layout": 1, "ticker": "AAPL", "opening_minutes": 5,
        "high": head("high", "scaled_median", .5),
        "low": head("low", "autoregression", np.log1p(75.0)),
        "metadata": {
            "created": "2026-12-22", "data": {"fit_through": "2025-12-31", "sessions": 2261},
            "test_metrics": {"mae_usd_mean": 1.48},
        },
    }


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(hl.clock, "now", lambda: minute_tapes.bar_time(DAY.date(), 5))
    path = tmp_path / "test.json"
    path.write_text(json.dumps(_pack()))
    monkeypatch.setenv("APPLE_HIGHLOW3_MODEL_AAPL", str(path))
    found = apple_models.load("highlow3", "aapl")
    assert found is not None
    yield found
    hl.reset_bundle_cache()


def _bars(day=DAY, n=5):
    return pd.DataFrame(
        {"open": 100., "high": 100.1, "low": 99.9, "close": 100.},
        index=pd.date_range(f"{day.date()} 09:30", periods=n, freq="min", tz=TZ).tz_convert("UTC"),
    )


def _history():
    dates = minute_tapes.nyse_sessions(pd.date_range(DAY - pd.Timedelta(days=220), DAY))
    return pd.DataFrame(
        {"open": 101., "high": 102., "low": 98., "close": 100., "anchor": 100., "rv": 15.},
        index=dates[:-1],
    )


def test_registry_catalogue_drift_and_simlab_share_one_pack(bundle):
    assert "highlow3" in apple_models.keys_for_strategy("AAPL", apple_models.STRATEGY_DAYRANGE)
    assert apple_models.load("highlow3", "QQQ") is None
    assert "highlow3" not in apple_models.keys_for("GOOGL")
    assert apple_models.DEFAULT_MODEL == "highlow"
    assert bundle["reads_volume"] is False
    spec = model_catalogue.spec("highlow3", "AAPL")
    assert spec.available and spec.primary_path == hl.model_path() == Path(bundle["path"])
    assert apple_models.bundle_files("highlow3") == [spec.primary_path]
    assert spec.n_features == 15 and spec.metrics["mae_usd_mean"] == 1.48
    info = drift.highlow3_training("AAPL")
    assert info["cutoffs"][0].date == "2025-12-31"
    assert info["references"][0].value == 1.48
    agent = rule_agent(apple_trader.APPLE_TRADER_KEY)
    config = apple_trader.default_config("AAPL", "highlow3")
    assert agent.build(agent.from_record(agent.to_record(config))).bundle is bundle
    assert agent.signature(config).startswith("highlow3_AAPL(")


def test_missing_and_incompatible_packs_are_refused(tmp_path, monkeypatch):
    path = tmp_path / "missing.json"
    monkeypatch.delenv("APPLE_HIGHLOW3_MODEL_AAPL", raising=False)
    monkeypatch.setenv("APPLE_HIGHLOW3_MODEL", str(path))
    assert apple_models.load("highlow3") is None
    assert str(path) in apple_models.unavailable_reason("highlow3")
    assert not model_catalogue.spec("highlow3").available
    for changes in ({"ticker": "AMD"}, {"opening_minutes": 6}, {"high": {}},
                    {"metadata": {**_pack()["metadata"], "test_metrics": {"mae_usd_mean": "1.48"}}},
                    {"low": {**_pack()["low"], "scale": [0.] * 4}},
                    {"low": {**_pack()["low"], "columns": ["unknown"] * 4}}):
        path.write_text(json.dumps({**_pack(), **changes}))
        assert hl.read_pack(path) is None
        assert not model_catalogue.spec("highlow3").available


def test_inverse_transforms_and_half_day_time_scaling(bundle):
    a, q, past = _bars(), _bars(), _history()
    out = hl.forecast_from(bundle, past, a, DAY, past, q)
    expected = .5 * np.log(102 / 98) * np.sqrt(205 / 385)
    assert out["pred_high"] == pytest.approx(100 * np.exp(expected))
    assert out["pred_low"] == pytest.approx(100 * np.exp(-75 / 10000))
    assert out["adr14_abs"] == 4 and out["prev_avg"] == 100.5
    # A past 13:00 print is after hours and cannot enter the next day's lags.
    tape = _bars(n=211)
    tape.iloc[-1] = 999.
    assert hl.daily(tape).iloc[0]["high"] == 100.1


def test_high_and_low_include_opening_and_ignore_later_prices(bundle):
    a, q, past = _bars(n=6), _bars(n=6), _history()
    a.iloc[1, 1] = 104.
    a.iloc[2, 2] = 94.
    a.iloc[5] = q.iloc[5] = 999.
    past.loc[DAY] = 999.
    out = hl.forecast_from(bundle, past, a, DAY, past, q)
    assert out["pred_high"] == out["or_high"] == 104.
    assert out["pred_low"] == out["or_low"] == 94.
    assert out["prev_avg"] == 100.5
    assert out == hl.forecast_from(bundle, past.iloc[:-1], a.iloc[:5], DAY, past.iloc[:-1], q.iloc[:5])


@pytest.mark.parametrize("symbol", ["AAPL", "QQQ"])
def test_a_later_bar_cannot_replace_a_missing_opening_bar(bundle, symbol):
    a, q = _bars(), _bars()
    short = _bars(n=6).drop(_bars().index[2])
    with pytest.raises(ValueError, match=symbol):
        hl.forecast_from(bundle, _history(), short if symbol == "AAPL" else a, DAY,
                         _history(), short if symbol == "QQQ" else q)


def test_no_training_day_or_incomplete_lags(bundle):
    with pytest.raises(ValueError, match="training period"):
        hl.forecast_session(bundle, "AAPL", _bars(), bundle["through"])
    past = _history()
    with pytest.raises(ValueError, match="127"):
        hl.forecast_from(bundle, past.tail(126), _bars(), DAY, past, _bars())
    with pytest.raises(ValueError, match="QQQ"):
        hl.forecast_from(bundle, past, _bars(), DAY, past.iloc[:-1], _bars())


def test_a_partial_live_chart_bar_cannot_seed_the_forecast(bundle, monkeypatch):
    monkeypatch.setattr(hl.clock, "now", lambda: minute_tapes.bar_time(DAY.date(), 4))
    with pytest.raises(ValueError, match="09:35"):
        hl.forecast_session(bundle, "AAPL", _bars(), DAY)


def test_live_proxy_and_replay_use_only_the_opening_and_cache_per_feed(bundle, monkeypatch):
    days = _history().index
    past = pd.concat([_bars(d) for d in days])
    requests = []

    def history(symbol, first, before, key, secret):
        requests.append((symbol, before))
        return {"sip": pd.concat([past, _bars(n=6)]) if before > DAY.date() else past}

    monkeypatch.setattr(minute_tapes, "raw_history", history)
    monkeypatch.setattr(minute_tapes, "today_et", lambda: DAY.date())
    monkeypatch.setattr(minute_tapes, "market_window_feed", lambda *args: "iex")
    live = _bars()
    live.iloc[1, 1] = 101.
    monkeypatch.setattr(minute_tapes, "live_tapes", lambda *args: (None, live, True))
    bundle["high"]["coef"][hl.COLUMNS["high"].index("qqq_range")] = 0.01
    out = hl.forecast_session(bundle, "AAPL", _bars(), DAY)
    assert requests == [("AAPL", DAY.date()), ("QQQ", DAY.date())]
    assert hl.forecast_session(bundle, "AAPL", _bars(), DAY) == out and len(requests) == 2
    tomorrow = DAY.date() + timedelta(days=1)
    monkeypatch.setattr(minute_tapes, "today_et", lambda: tomorrow)
    monkeypatch.setattr(minute_tapes, "market_window_feed", lambda *args: "sip")
    replay = hl.forecast_session(bundle, "AAPL", _bars(), DAY)
    assert requests[-2:] == [("AAPL", DAY.date()), ("QQQ", tomorrow)]
    assert replay["pred_high"] < out["pred_high"]


def test_chart_and_trader_use_the_same_forecast(bundle, monkeypatch):
    key = model_overlays.HIGHLOW3_RANGE_KEY
    assert model_overlays.for_models(["highlow3"], "AAPL")["keys"] == [key]
    assert key not in model_overlays.keys_for("QQQ")
    bars = [{"t": ts.isoformat(), "o": 100., "h": 100.1, "l": 99.9, "c": 100.}
            for ts in _bars().index]
    past = _history()
    monkeypatch.setattr(hl, "_tapes", lambda *args: (None, _bars()))
    monkeypatch.setattr(hl, "daily", lambda *args: past)
    monkeypatch.setattr(minute_tapes, "today_et", lambda: date(2026, 12, 1))
    forecast, _ = apple_trader.session_forecast(bundle, "AAPL", _bars(), DAY)
    drawn = model_overlays.session_forecast("highlow3", "AAPL", bars, DAY)
    assert drawn["overlay"] == key
    assert drawn["forecast"] == forecast
    result = model_overlays.compute([key], "AAPL", bars, session_date=DAY)
    assert not result["notes"] and {item["key"] for item in result["items"]} == {key}


@pytest.mark.parity
def test_saved_fit_against_every_notebook_opening():
    """Offline parity when the sibling snapshot and its exported pack are installed."""
    project = NOTEBOOK_ROOT / "HighLow3"
    predictions = project / "reports" / "predictions.csv"
    if not predictions.is_file() or not hl.model_path().is_file():
        pytest.skip("HighLow3 snapshot or export not installed")
    bundle = hl.load_bundle()
    assert bundle is not None
    test = pd.read_csv(predictions, index_col="date", parse_dates=True)
    start = test.index[0] - pd.Timedelta(days=hl.HISTORY_DAYS)

    def load(symbol):
        frame = pd.read_parquet(project / "data" / f"{symbol}.parquet", columns=hl.OHLC).loc[start:]
        dates, minutes = frame.index.get_level_values(0), frame.index.get_level_values(1)
        frame.index = (dates + pd.to_timedelta(570 + minutes, unit="min")).tz_localize(TZ)
        return hl.daily(frame), frame.between_time("09:30", "09:34")

    past, a = load("aapl")
    qpast, q = load("qqq")
    assert len(test) == bundle["metadata"]["test_sessions"]
    for day, row in test.iterrows():
        # Leave the day's outcome and every later session in reach of the
        # scorer. They must not enter either forecast.
        history = past.loc[day - pd.Timedelta(days=hl.HISTORY_DAYS):]
        out = hl.forecast_from(bundle, history, a, day, qpast, q)
        assert out["pred_high"] == pytest.approx(row.pred_high, abs=1e-7), day
        assert out["pred_low"] == pytest.approx(row.pred_low, abs=1e-7), day


def test_install_and_replace_pack_without_restarting(tmp_path, monkeypatch):
    path = tmp_path / "replace.json"
    monkeypatch.setenv("APPLE_HIGHLOW3_MODEL_AAPL", str(path))
    assert hl.load_bundle() is None
    pack = _pack()
    path.write_text(json.dumps(pack))
    pinned = hl.load_bundle()
    assert pinned is not None
    old = hl.forecast_from(pinned, _history(), _bars(), DAY, _history(), _bars())
    pack["high"]["intercept"] = .9
    other = path.with_suffix(".new")
    other.write_text(json.dumps(pack))
    other.replace(path)
    new = hl.forecast_from(hl.load_bundle(), _history(), _bars(), DAY, _history(), _bars())
    assert new["pred_high"] > old["pred_high"]
    assert pinned["high"]["intercept"] == .5


def test_corrected_qqq_opening_changes_forecast_and_replay_eligibility(bundle, monkeypatch, tmp_path):
    from dataclasses import asdict
    from datetime import datetime, timezone
    from ml_lab import tuning

    monkeypatch.setattr(minute_tapes, "HISTORY_DIR", tmp_path)
    monkeypatch.setattr(minute_tapes, "today_et", lambda: DAY.date() + timedelta(days=1))
    past = pd.concat([_bars(d) for d in _history().index])
    index = {"from": (DAY.date() - timedelta(days=220)).isoformat(), "through": DAY.date().isoformat()}
    minute_tapes._write_tapes("AAPL", index, dict.fromkeys(minute_tapes.FEEDS, past))

    def publish(high):
        opening = _bars()
        opening.iloc[1, 1] = high
        frame = pd.concat([past, opening])
        minute_tapes._write_tapes("QQQ", index, dict.fromkeys(minute_tapes.FEEDS, frame))

    publish(100.1)
    bundle["high"]["coef"][hl.COLUMNS["high"].index("qqq_range")] = 0.01
    days = [DAY.date().isoformat()]
    config = apple_trader.default_config("AAPL", "highlow3")
    record = {"config_summary": {"rule_config": asdict(config), "days": days, "feed": "live",
                                 "replay_version": tuning.replay_version(config, days, "live")},
              "created_at": datetime.now(timezone.utc).isoformat()}
    original = hl.forecast_session(bundle, "AAPL", _bars(), DAY)
    assert not tuning.run_is_stale(record)
    publish(101.)
    assert tuning.run_is_stale(record)
    updated = hl.forecast_session(bundle, "AAPL", _bars(), DAY)
    assert updated["pred_high"] > original["pred_high"]
