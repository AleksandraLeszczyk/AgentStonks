"""PerfectPair's AMD-MU model in the app (agent_stonks/pear_model.py).

The first half reproduces the exporter's own numbers from the `check` block of
`Code/Models/pearpair_AMD_MU.json` -- the mirror contract, pinned to floating-
point precision, skipped only when the export is not on this machine. The
second pins the arithmetic on hand-made inputs, so it needs no file.
"""

import math

import numpy as np
import pandas as pd
import pytest

from agent_stonks import pear_model as pm


def exported():
    pack = pm.load()
    if pack is None:
        pytest.skip(f"no PerfectPair export at {pm.model_path()}")
    return pack


def _arr(values):
    return np.array([np.nan if v is None else v for v in values], float)


def _close(actual, expected, tol=1e-12):
    actual, expected = np.asarray(actual, float), _arr(expected)
    assert np.array_equal(np.isnan(actual), np.isnan(expected))
    ok = ~np.isnan(expected)
    np.testing.assert_allclose(actual[ok], expected[ok], rtol=0, atol=tol)


class TestAgainstTheExporter:
    def test_typical_moves_reproduce_exactly(self):
        pack = exported()
        check = pack["check"]
        spec = pack["scale"]
        for symbol in pack["pair"]:
            rets = [
                pm.interval_returns(_arr(s["close"]), _arr(s["volume"]))
                for s in check["inputs"][symbol]["history"]
            ]
            scale = pm.slot_scale(rets, spec["lookback_sessions"], spec["min_sessions"],
                                  spec["smooth_bars"])
            _close(scale, check["scale"][symbol])

    def test_interval_and_since_divergence_scores_reproduce_exactly(self):
        pack = exported()
        check = pack["check"]
        a, b = pack["pair"]
        today = {t: check["inputs"][t]["today"] for t in (a, b)}
        close = {t: _arr(today[t]["close"]) for t in (a, b)}
        ret = {t: pm.interval_returns(close[t], _arr(today[t]["volume"])) for t in (a, b)}
        scale = {t: _arr(check["scale"][t]) for t in (a, b)}
        scores = pm.interval_scores(ret[a], ret[b], scale[a], scale[b], pack["kappa"])
        _close(scores, check["score"])
        s = check["signal_interval"]
        window = [
            pm.window_score(close[a], close[b], scale[a], scale[b], s, j, pack["kappa"])
            for j in check["window"]["intervals"]
        ]
        _close(window, check["window"]["score"])

    def test_the_check_day_signal_and_exit_follow_the_rule(self):
        """The exported trade: C under the entry percentile at the signal
        interval, the laggard is the stock bought, and the window first reaches
        the median at the interval the trade sold after."""
        pack = exported()
        check = pack["check"]
        s = check["signal_interval"]
        rule = pack["rule"]
        assert check["score"][s] < pm.percentile(pack, rule["entry_pct"])
        side, gap = pm.laggard(pack, *_signal_units(pack, check, s))
        assert gap > 0
        assert pack["pair"][side] == check["trade"]["ticker"]
        normal = pm.percentile(pack, rule["exit_pct"])
        first = next(
            j for j, c in zip(check["window"]["intervals"], check["window"]["score"])
            if c is not None and c >= normal
        )
        minutes = pack["minutes"]
        assert check["trade"]["entry_minute"] == (s + 1) * minutes
        assert check["trade"]["exit_minute"] == (first + 1) * minutes


def _signal_units(pack, check, s):
    a, b = pack["pair"]
    units = []
    for t in (a, b):
        today = check["inputs"][t]["today"]
        ret = pm.interval_returns(_arr(today["close"]), _arr(today["volume"]))
        units.append(ret[s] / _arr(check["scale"][t])[s])
    return units


class TestArithmetic:
    def test_comovement_is_plus_one_together_minus_one_apart_and_damped_when_quiet(self):
        assert pm.comovement(3.0, 3.0) == pytest.approx(18 / 19)
        assert pm.comovement(3.0, -3.0) == pytest.approx(-18 / 19)
        assert pm.comovement(0.1, 0.1) == pytest.approx(0.02 / 1.02)
        assert pm.comovement(2.0, 0.0) == 0.0

    def test_interval_bars_fill_a_missing_minute_with_the_last_price(self):
        idx = pd.date_range("2026-01-05 09:30", periods=390, freq="1min", tz="America/New_York")
        close = 100 + np.arange(390) * 0.01
        frame = pd.DataFrame({"close": close, "volume": 10.0,
                              "minutes_from_open": np.arange(390, dtype=float)}, index=idx)
        # Minute 14 (the end of the first interval) did not trade.
        frame = frame.drop(idx[14])
        closes, volumes = pm.interval_bars(frame, 15, 390)
        assert len(closes) == 26
        assert closes[0] == pytest.approx(close[13])
        assert closes[1] == pytest.approx(close[29])
        assert volumes[0] == 140.0 and volumes[1] == 150.0

    def test_interval_returns_skip_the_first_interval_and_untraded_ones(self):
        ret = pm.interval_returns([100.0, 101.0, 101.0, 99.0], [5, 5, 0, 5])
        assert math.isnan(ret[0]) and math.isnan(ret[2])
        assert ret[1] == pytest.approx(math.log(1.01))
        assert ret[3] == pytest.approx(math.log(99 / 101))

    def test_slot_scale_needs_enough_sessions_and_smooths_over_neighbours(self):
        rets = [np.array([np.nan, 0.01, 0.02, 0.03])] * 4
        assert np.isnan(pm.slot_scale(rets, 20, 5, 3)).all()
        rets = [np.array([np.nan, 0.01, -0.02, 0.03])] * 6
        scale = pm.slot_scale(rets, 20, 5, 3)
        assert math.isnan(rets[0][0])
        # Slot 0 has no move of its own; it takes its neighbour's.
        assert scale[0] == pytest.approx(0.01)
        assert scale[1] == pytest.approx(0.015)
        assert scale[2] == pytest.approx(0.02)
        assert scale[3] == pytest.approx(0.025)

    def test_slot_scale_reads_only_the_last_lookback_sessions(self):
        rets = [np.array([np.nan, 1.0])] * 10 + [np.array([np.nan, 0.01])] * 20
        assert pm.slot_scale(rets, 20, 5, 1)[1] == pytest.approx(0.01)

    def test_window_score_heals_when_the_laggard_catches_up(self):
        scale = np.full(6, 0.001)
        a = np.array([100.0, 100.0, 100.2, 100.2, 100.2, 100.2])  # AMD up at s = 2
        b = np.array([50.0, 50.0, 49.9, 49.9, 50.1, 50.1])         # MU down, then back up
        apart = pm.window_score(a, b, scale, scale, 2, 3, 1.0)
        healed = pm.window_score(a, b, scale, scale, 2, 4, 1.0)
        assert apart < 0 < healed

    def test_window_score_is_nan_when_a_scale_is_unknown(self):
        scale = np.array([0.001, 0.001, np.nan, 0.001])
        close = np.array([1.0, 1.0, 1.01, 1.02])
        assert math.isnan(pm.window_score(close, close, scale, scale, 1, 3, 1.0))

    def test_the_laggard_is_the_stock_below_what_the_other_implies(self):
        pack = {"fit": {"beta_ab": 0.6, "beta_ba": 0.6}}
        assert pm.laggard(pack, -1.0, 1.0) == (0, pytest.approx(1.6))
        assert pm.laggard(pack, 1.0, -1.0) == (1, pytest.approx(1.6))

    def test_sessions_from_bars_drops_short_sessions(self):
        full = pd.date_range("2026-01-05 09:30", periods=390, freq="1min", tz="America/New_York")
        half = pd.date_range("2026-01-06 09:30", periods=210, freq="1min", tz="America/New_York")
        bars = [{"t": t.isoformat(), "o": 1, "h": 1, "l": 1, "c": 1.0, "v": 1} for t in full.append(half)]
        kept, short = pm.sessions_from_bars(bars, 15, 390, 250)
        assert list(kept) == ["2026-01-05"] and short == ["2026-01-06"]
        assert kept["2026-01-05"]["bars"] == 390 and len(kept["2026-01-05"]["close"]) == 26
