"""The Next2h mirror, per stock (AMD, MU, GOOG, AAPL): the packs, the forecast
arithmetic (LightGBM -- AAPL's on the whole pool, read through the features its trees
split on -- the NumPy walk of XGBoost's trees), the live seams -- and,
where the notebooks' data is on this machine, every mirrored feature and every
test forecast against what the notebooks' own package built.

The live path's claim is that a minute's features read SIP through 15 bars
back and IEX through the bar itself (the pre-market the same way), and nothing
else of the session; with the seam at 0 they are the notebook's own. The
synthetic tests pin the seams, the FOMC scaling, the pre-market volume and the
tree walk; the packs' check rows pin the forecasts to the notebooks'
predictions; the notebook-backed tests pin the features to their panels.
"""

import json
from tests.notebook_data import ROOT as NOTEBOOK_ROOT
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

M = pytest.importorskip("agent_stonks.next2h_model")
G = pytest.importorskip("agent_stonks.goodmoments_model")

GM_ROOT = NOTEBOOK_ROOT / "GoodMoments/data"
NEXT2H_ROOT = NOTEBOOK_ROOT / "Next2h/data"
TICKERS = ("AMD", "MU", "GOOG", "AAPL")
# Where each stock's notebook reads its inputs (`next2h.data._minutes_path`): its own
# GoodMoments folder (AAPL's the top level), the peer's minutes, and the market and sector ETFs'
# (MU's context folder holds QQQ for AMD and MU, INTC's GOOG's and AAPL's; AMD's holds SMH for
# AMD and GOOG, the top level's AAPL's).
NOTEBOOKS = {
    "AMD": {"gm": GM_ROOT / "AMD", "next2h": NEXT2H_ROOT, "peer": "MU",
            "peer_minutes": GM_ROOT / "MU" / "minutes.parquet",
            "context": {"QQQ": GM_ROOT / "MU" / "context" / "QQQ_minutes.parquet",
                        "SMH": GM_ROOT / "AMD" / "context" / "SMH_minutes.parquet"}},
    "MU": {"gm": GM_ROOT / "MU", "next2h": NEXT2H_ROOT / "MU", "peer": "LRCX",
           "peer_minutes": GM_ROOT / "MU" / "context" / "LRCX_minutes.parquet",
           "context": {"QQQ": GM_ROOT / "MU" / "context" / "QQQ_minutes.parquet",
                       "SMH": GM_ROOT / "MU" / "context" / "SMH_minutes.parquet"}},
    "GOOG": {"gm": GM_ROOT / "GOOG", "next2h": NEXT2H_ROOT / "GOOG", "peer": "GOOGL",
             "peer_minutes": GM_ROOT / "GOOG" / "context" / "GOOGL_minutes.parquet",
             "context": {"QQQ": GM_ROOT / "INTC" / "context" / "QQQ_minutes.parquet",
                         "SMH": GM_ROOT / "AMD" / "context" / "SMH_minutes.parquet"}},
    "AAPL": {"gm": GM_ROOT, "next2h": NEXT2H_ROOT / "AAPL", "peer": "GOOG",
             "peer_minutes": GM_ROOT / "GOOG" / "minutes.parquet",
             "context": {"QQQ": GM_ROOT / "INTC" / "context" / "QQQ_minutes.parquet",
                         "SMH": GM_ROOT / "context" / "SMH_minutes.parquet"}},
}


@pytest.fixture(scope="module")
def bundles():
    out = {}
    for ticker in TICKERS:
        found = M.load_bundle(ticker)
        if found is not None:
            out[ticker] = found
    return out


@pytest.fixture(params=TICKERS)
def bundle(request, bundles):
    if request.param not in bundles:
        pytest.skip(M.unavailable_reason(request.param))
    return bundles[request.param]


def _of(bundles, ticker):
    if ticker not in bundles:
        pytest.skip(M.unavailable_reason(ticker))
    return bundles[ticker]


# --- the packs -------------------------------------------------------------------


class TestPack:
    def test_the_check_rows_reproduce_the_notebooks_forecasts_exactly(self, bundle):
        """Every 9th test session at 13 minutes (AMD's and MU's 299 rows, GOOG's and AAPL's
        273), their float32 features as the panel stored them -- the ones the trees split on:
        both forecasts to the last bit."""
        rows = pd.DataFrame(bundle["check"]["rows"])
        assert len(rows) == 13 * -(-int(bundle["test"]["sessions"]) // 9)
        frame = rows.rename(columns={"close": "price"})
        fc = M.forecast_frame(bundle, frame)
        assert (fc["up"].to_numpy() == rows["pred_up"].to_numpy()).all()
        assert (fc["dn"].to_numpy() == rows["pred_dn"].to_numpy()).all()

    def test_the_rooms_and_prices_follow_from_the_forecasts(self, bundle):
        rows = pd.DataFrame(bundle["check"]["rows"]).rename(columns={"close": "price"})
        fc = M.forecast_frame(bundle, rows)
        adr32 = rows["adr"].astype("float32").to_numpy()
        assert (fc["U"].to_numpy() == fc["up"].to_numpy() * adr32).all()
        assert np.allclose(fc["pred_high"], rows["price"] * np.exp(fc["U"]))
        assert np.allclose(fc["pred_low"], rows["price"] * np.exp(-fc["D"]))
        assert (fc["pred_low"] < rows["price"]).all() and (fc["pred_high"] > rows["price"]).all()

    def test_the_fomc_rows_are_one_per_kept_fomc_session(self, bundle):
        assert bundle["fomc_rows"].shape == (len(bundle["fomc_days"]), M.SESSION_MINUTES)
        assert bundle["fomc_days"].is_monotonic_increasing

    def test_a_pack_reading_a_feature_not_mirrored_here_is_refused(self, bundle, tmp_path):
        raw = json.loads(Path(bundle["path"]).read_text())
        side = "high" if raw["high"]["features"] else "low"
        raw[side]["features"] = raw[side]["features"] + ["mystery"]
        bad = tmp_path / f"next2h_{bundle['ticker']}.json"
        bad.write_text(json.dumps(raw))
        assert M._build_bundle(bad) is None

    def test_a_pack_whose_splits_on_disagrees_with_its_trees_is_refused(self, bundle, tmp_path):
        raw = json.loads(Path(bundle["path"]).read_text())
        side = "high" if raw["high"]["features"] else "low"
        raw[side]["splits_on"] = raw[side]["features"][:1]
        bad = tmp_path / f"next2h_{bundle['ticker']}.json"
        bad.write_text(json.dumps(raw))
        assert M._build_bundle(bad) is None

    def test_a_pack_of_another_horizon_is_refused(self, bundle, tmp_path):
        raw = json.loads(Path(bundle["path"]).read_text())
        raw["horizon"] = 60
        bad = tmp_path / f"next2h_{bundle['ticker']}.json"
        bad.write_text(json.dumps(raw))
        assert M._build_bundle(bad) is None

    def test_amds_high_is_lightgbm_and_its_low_the_clock(self, bundles):
        b = _of(bundles, "AMD")
        assert b["high"]["library"] == "lgb" and b["low"]["library"] is None
        assert b["low"]["features"] == [] and b["low"]["booster"] is None
        assert set(b["high"]["features"]) <= set(M.FEATURE_COLS)
        assert b["reads_options"] and b["reads_analysts"] and b["reads_premarket"]
        assert b["option_keys"] == ("call_wall",)
        assert b["peer"] is None and b["context"] == () and not b["reads_pm_volume"]

    def test_mus_high_is_the_clock_and_its_low_xgboost(self, bundles):
        b = _of(bundles, "MU")
        assert b["high"]["library"] is None and b["high"]["features"] == []
        assert b["low"]["library"] == "xgb" and b["low"]["n_trees"] == 57
        assert len(b["low"]["xgb"]["trees"]) == 57
        assert b["peer"] == "LRCX" and b["context"] == ("SMH",)
        assert b["reads_pm_volume"] and b["reads_options"] and not b["reads_analysts"]
        assert b["option_keys"] == ()                       # the implied vol only: no wall
        assert b["min_prior"] == M.MOM_60D_SESSIONS

    def test_googs_high_is_the_clock_and_its_low_xgboost(self, bundles):
        b = _of(bundles, "GOOG")
        assert b["high"]["library"] is None and b["high"]["features"] == []
        assert b["low"]["library"] == "xgb" and b["low"]["n_trees"] == 110
        assert len(b["low"]["xgb"]["trees"]) == 110 and len(b["low"]["features"]) == 13
        # GOOGL's gap, not its correlation; the market and the sector
        assert b["peer"] == "GOOGL" and b["reads_peer_gap"] and not b["reads_peer_corr"]
        assert b["context"] == ("QQQ", "SMH")
        assert b["reads_pm_volume"] and b["reads_options"] and not b["reads_analysts"]
        assert b["option_keys"] == ()                       # gamma, the flip, the vol, put/call: no wall
        assert b["min_prior"] == M.MIN_PRIOR_SESSIONS
        assert b["fomc_through"] == pd.Timestamp("2026-09-25")   # GOOG's data end before AMD's

    def test_aapls_high_is_the_clock_and_its_low_lightgbm_on_the_whole_pool(self, bundles):
        b = _of(bundles, "AAPL")
        assert b["high"]["library"] is None and b["high"]["features"] == []
        low = b["low"]
        assert low["library"] == "lgb" and low["n_trees"] == 22 and len(low["features"]) == 87
        assert low["splits_on"] == ["adr_regime", "y_range", "y_rv", "rv_sess", "iv_adr", "rel_vol",
                                    "d_sma_c28", "mom_60d"]
        assert set(b["reads"]) == {"vol_clock", *low["splits_on"]}
        # none of GOOG's 13 features reaches a tree: no peer, no ETFs, no pre-market, no analysts
        assert b["peer"] is None and b["context"] == ()
        assert b["reads_options"] and b["option_keys"] == ()      # the implied vol only
        assert not (b["reads_analysts"] or b["reads_premarket"] or b["reads_pm_volume"])
        assert b["min_prior"] == M.MOM_60D_SESSIONS

    def test_a_whole_pool_side_ignores_what_its_trees_never_split_on(self, bundles):
        """The 79 features AAPL's low takes but never splits on are passed as missing: any value
        there gives the same forecast."""
        low = _of(bundles, "AAPL")["low"]
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(0, 1, (200, len(low["features"]))), columns=low["features"])
        X["vol_clock"] = 0.5
        X = X.astype("float32")
        full = low["booster"].predict(X[low["features"]], num_iteration=low["n_trees"])
        g = M.predict_side(low, X[["vol_clock", *low["splits_on"]]]) / (low["k"] * X["vol_clock"].to_numpy())
        assert np.allclose(g, np.clip(full, low["g_floor"], None), rtol=1e-12)

    def test_a_tree_splitting_on_a_feature_not_mirrored_here_is_refused(self, bundles, tmp_path):
        b = _of(bundles, "AAPL")
        raw = json.loads(Path(b["path"]).read_text())
        raw["low"]["features"] = [("mystery" if f == "iv_adr" else f) for f in raw["low"]["features"]]
        raw["low"]["splits_on"] = [("mystery" if f == "iv_adr" else f) for f in raw["low"]["splits_on"]]
        raw["low"]["booster"] = raw["low"]["booster"].replace(" iv_adr ", " mystery ")
        bad = tmp_path / "next2h_AAPL.json"
        bad.write_text(json.dumps(raw))
        assert M._build_bundle(bad) is None

    def test_amds_rule_is_notebook_5s(self, bundles):
        b = _of(bundles, "AMD")
        assert (b["rules"]["rr"], b["rules"]["kappa"], b["rules"]["lam"]) == (1.1, 0.75, 3.0)
        assert b["test"]["trades"] == 68 and len(b["check"]["trades"]) == 68

    def test_mus_rule_is_the_long_only_one_with_the_headline_beside_it(self, bundles):
        b = _of(bundles, "MU")
        rules = b["rules"]
        assert (rules["rr"], rules["kappa"], rules["lam"], rules["sides"]) == (0.933, 1.0, 3.0, "long only")
        assert rules["headline"]["sides"] == "both"
        assert b["test"]["trades"] == 420 and len(b["check"]["trades"]) == 420

    def test_googs_rule_is_the_long_only_one_declared_before_the_test(self, bundles):
        b = _of(bundles, "GOOG")
        rules = b["rules"]
        assert (rules["rr"], rules["kappa"], rules["lam"], rules["sides"]) == (1.037, 1.0, 3.0, "long only")
        assert rules["headline"]["sides"] == "both" and rules["cost_bps"] == 2.0
        assert b["test"]["trades"] == 318 and len(b["check"]["trades"]) == 318
        assert b["test"]["sessions"] == 184

    def test_aapls_rule_is_the_long_only_one_declared_before_the_test(self, bundles):
        """It never trades on the test: the refitted models' ratio tops out at 1.015. The pack
        carries a rule that does trade (the bottom of AMD's grid) for the trader's parity test."""
        b = _of(bundles, "AAPL")
        rules = b["rules"]
        assert (rules["rr"], rules["kappa"], rules["lam"], rules["sides"]) == (1.047, 1.0, 3.0, "long only")
        assert rules["headline"]["sides"] == "both" and rules["cost_bps"] == 1.0
        assert b["test"]["trades"] == 0 and b["check"]["trades"] == []
        assert b["test"]["sessions"] == 184
        parity = b["check"]["parity"]
        assert parity["rule"]["rr"] == 1.0 and len(parity["trades"]) == 776


# --- the arithmetic ---------------------------------------------------------------


def _tree(left, right, feat, cond, dleft):
    return {"left_children": left, "right_children": right, "split_indices": feat,
            "split_conditions": cond, "default_left": dleft}


class TestXgbWalk:
    """XGBoost's prediction rule, on a hand-made export."""

    MODEL = M._xgb_model({
        "base_score": 0.5,
        "feature_names": ["a", "b"],
        "trees": [
            # a < 0.25 -> 1.0, else 2.0; a missing a goes left
            _tree([1, -1, -1], [2, -1, -1], [0, 0, 0], [0.25, 1.0, 2.0], [1, 0, 0]),
            # b < 0.0 -> 0.1, else 0.2; a missing b goes right
            _tree([1, -1, -1], [2, -1, -1], [1, 0, 0], [0.0, 0.1, 0.2], [0, 0, 0]),
        ],
    })

    def test_below_the_split_goes_left_at_it_right(self):
        out = M.walk_xgb(self.MODEL, np.array([[0.2, -1.0], [0.25, 0.0], [0.3, 5.0]]))
        assert out.dtype == np.float32
        f = np.float32
        assert out.tolist() == [f(f(f(0.5) + f(1.0)) + f(0.1)), f(f(f(0.5) + f(2.0)) + f(0.2)),
                                f(f(f(0.5) + f(2.0)) + f(0.2))]

    def test_a_missing_value_takes_the_default_side(self):
        out = M.walk_xgb(self.MODEL, np.array([[np.nan, np.nan]]))
        f = np.float32
        assert out.tolist() == [f(f(f(0.5) + f(1.0)) + f(0.2))]

    def test_a_malformed_export_is_none(self):
        assert M._xgb_model({"trees": [{"left_children": [1]}]}) is None
        assert M._xgb_model({}) is None

    def test_the_forecast_floors_what_the_trees_add_in_float32(self):
        side = {"features": ["a", "b"], "k": 2.0, "g_floor": 1e-3, "library": "xgb",
                "xgb": {**self.MODEL, "base": np.float32(-10.0)}}
        X = pd.DataFrame({"vol_clock": [1.5], "a": [0.0], "b": [0.0]}).astype("float32")
        out = M.predict_side(side, X)
        assert out.dtype == np.float32 and out[0] == np.float32(2.0 * 1.5 * 1e-3)


class TestArithmetic:
    def test_the_forecast_floors_what_the_trees_add(self, bundles):
        """k × clock × clip(trees, 1e-3): a tree output under the floor gives the floor."""
        b = _of(bundles, "AMD")
        X = pd.DataFrame({c: [1.0] for c in M.FEATURE_COLS}).astype("float32")
        side = {**b["low"], "k": 2.0, "g_floor": 1e-3}
        assert M.predict_side(side, X)[0] == pytest.approx(2.0)

    def test_past_sum(self):
        cum = np.cumsum(np.arange(1.0, 7.0))           # 1..6
        assert M._past_sum(cum, 2).tolist() == [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]

    def test_no_fomc_scaling_with_fewer_than_three_sessions_behind(self):
        rows = np.full((2, M.SESSION_MINUTES), 2.0)
        assert M.fomc_ratio(rows) is None
        assert M.fomc_ratio(np.empty((0, M.SESSION_MINUTES))) is None

    def test_the_fomc_days_run_past_the_calendar(self):
        days = M.fomc_dates()
        assert pd.Timestamp("2024-01-31") in days
        assert pd.Timestamp("2026-09-16") in days          # the calendar's last
        assert pd.Timestamp("2026-10-28") in days and pd.Timestamp("2026-12-09") in days
        assert days.is_monotonic_increasing and days.is_unique

    def test_the_fomc_scaling_is_their_mean_clipped(self):
        rows = np.full((3, M.SESSION_MINUTES), 2.0)
        rows[:, 300] = 50.0                              # a burst, clipped at 10 after smoothing
        rows[:, 10] = np.nan                             # missing in all three: 1 after smoothing's own gap
        ratio = M.fomc_ratio(rows)
        assert ratio[100] == pytest.approx(2.0)
        assert ratio[300] == pytest.approx(10.0)
        assert np.isfinite(ratio).all()

    def test_the_daily_moves(self):
        days = pd.bdate_range("2026-01-01", periods=70)
        close = pd.Series(np.linspace(100.0, 169.0, 70), index=days)
        daily = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                              "volume": 1.0, "vwap": close, "rv": 0.01}, index=days)
        day = days[-1]
        row = M.daily_row(daily, day)
        adr = float(np.log(1.01 / 0.99))
        assert row["mom_1d"] == pytest.approx(np.log(close.iloc[-2] / close.iloc[-3]) / adr)
        assert row["mom_60d"] == pytest.approx(np.log(close.iloc[-2] / close.iloc[-62]) / (adr * np.sqrt(60)))

    def test_yesterdays_open(self):
        days = pd.bdate_range("2026-01-01", periods=30)
        opens = pd.Series(np.arange(30.0) + 100.0, index=days)
        daily = pd.DataFrame({"open": opens, "high": opens + 1, "low": opens - 1, "close": opens,
                              "volume": 1.0, "vwap": opens, "rv": 0.01}, index=days)
        assert M.daily_row(daily, days[-1])["y_open"] == opens.iloc[-2]

    def test_the_peer_gap_is_in_the_peers_own_adrs_off_its_last_close(self):
        days = pd.bdate_range("2026-01-01", periods=20)
        stock = pd.DataFrame({"close": 100.0}, index=days)
        close = pd.Series(np.linspace(50.0, 69.0, 20), index=days)
        peer = pd.DataFrame({"high": close * 1.02, "low": close * 0.98, "close": close}, index=days)
        row = M.peer_row(stock, peer.drop(days[-1]), days[-1])   # the day's own candle is not read
        assert row["y_close"] == close.iloc[-2]
        assert row["adr"] == pytest.approx(np.log(1.02 / 0.98))
        gap = M.peer_gap(np.array([close.iloc[-2] * 1.01] * 3), row)
        assert gap == pytest.approx(np.log(1.01) / np.log(1.02 / 0.98))
        # a session the peer missed is a missing candle: no ADR across it
        assert np.isnan(M.peer_row(stock, peer.drop(days[-5]), days[-1])["adr"])

    def test_the_gamma_flip_is_the_crossing_nearest_the_spot(self):
        grid = G.GEX_GRID
        gex = np.where(grid < -0.05, 1.0, np.where(grid < 0.02, -1.0, 1.0))
        # crossings just below -0.05 and 0.02: the one nearer 0 wins, halfway between its points
        i = int(np.searchsorted(grid, 0.02)) - 1
        want = 100.0 * np.exp((grid[i] + grid[i + 1]) / 2)
        assert M.gamma_flip({"spot": 100.0, "gex": gex.tolist()}) == pytest.approx(want)
        assert np.isnan(M.gamma_flip({"spot": 100.0, "gex": [1.0] * len(grid)}))

    def test_the_peer_correlation_reads_only_sessions_before_the_day(self):
        days = pd.bdate_range("2026-01-01", periods=30)
        rng = np.random.default_rng(0)
        close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 30))), index=days)
        stock = pd.DataFrame({"close": close})
        assert M.peer_corr(stock, stock, days[-1]) == pytest.approx(1.0)
        moved = stock.copy()
        moved.loc[days[-1], "close"] *= 1.5                # the day's own close is not read
        assert M.peer_corr(stock, moved, days[-1]) == pytest.approx(1.0)
        assert np.isnan(M.peer_corr(stock.iloc[:15], stock.iloc[:15], days[14]))

    def test_the_range_regime_yesterdays_range_and_the_28_session_close(self):
        days = pd.bdate_range("2026-01-01", periods=70)
        close = pd.Series(np.linspace(100.0, 169.0, 70), index=days)
        spread = pd.Series(np.where(np.arange(70) < 50, 0.01, 0.02), index=days)
        daily = pd.DataFrame({"open": close, "high": close * (1 + spread), "low": close * (1 - spread),
                              "close": close, "volume": 1.0, "vwap": close, "rv": 0.01}, index=days)
        day = days[-1]
        row = M.daily_row(daily, day)
        lr = np.log(daily["high"] / daily["low"])
        adr = lr.iloc[-15:-1].mean()
        assert row["adr_regime"] == pytest.approx(adr / lr.iloc[-61:-1].mean())
        assert row["y_range"] == pytest.approx(lr.iloc[-2] / adr)
        assert row["sma_c28"] == pytest.approx(close.iloc[-29:-1].mean())
        # 60 sessions before the day are needed for the regime
        assert np.isnan(M.daily_row(daily.iloc[-60:], day)["adr_regime"])


# --- the pre-market seams ------------------------------------------------------------


def _pm(bars, high, low, volume=None) -> pd.DataFrame:
    return pd.DataFrame({"bar": bars, "high": high, "low": low,
                         "volume": volume if volume is not None else [0.0] * len(bars)})


class TestPremarketSeam:
    def test_seam_zero_is_sips_whole_premarket(self):
        sip = _pm([-300, -100, -1], [10.0, 12.0, 11.0], [9.0, 8.0, 10.0])
        hi, lo = M.premarket_extremes(sip, None, seam=0)
        assert (hi == 12.0).all() and (lo == 8.0).all()

    def test_sip_15_bars_back_and_iex_after(self):
        """At bar t, SIP through bar t − 15 and IEX after it: at 09:30 (t = 0) SIP runs to 09:14,
        and IEX's 09:20 high counts; from 09:44 (t = 14) SIP covers the whole pre-market."""
        sip = _pm([-300, -10], [10.0, 15.0], [9.0, 9.5])
        iex = _pm([-300, -10], [10.0, 14.0], [9.0, 9.4])
        hi, lo = M.premarket_extremes(sip, iex, seam=15)
        assert hi[0] == 14.0 and lo[0] == 9.0           # SIP's 09:20 bar is not in yet: IEX's is
        assert hi[5] == 15.0                            # bar 5: SIP through bar −10
        assert hi[14] == 15.0 and hi[389] == 15.0

    def test_no_premarket_is_nan(self):
        hi, lo = M.premarket_extremes(_pm([], [], []), None, seam=15)
        assert np.isnan(hi).all() and np.isnan(lo).all()
        assert np.isnan(M.premarket_volume(_pm([], [], []), None, 30.0, seam=15)).all()

    def test_the_volume_is_sips_whole_at_seam_zero(self):
        sip = _pm([-300, -100, -1], [1.0] * 3, [1.0] * 3, [100.0, 200.0, 300.0])
        assert (M.premarket_volume(sip, None, float("nan"), seam=0) == 600.0).all()

    def test_the_volume_takes_iex_after_sip_times_the_ratio(self):
        sip = _pm([-300, -10], [1.0] * 2, [1.0] * 2, [1000.0, 500.0])
        iex = _pm([-300, -10, -5], [1.0] * 3, [1.0] * 3, [30.0, 20.0, 10.0])
        vol = M.premarket_volume(sip, iex, 25.0, seam=15)
        assert vol[0] == 1000.0 + (20.0 + 10.0) * 25.0  # SIP to 09:15, IEX's 09:20 and 09:25 scaled
        assert vol[5] == 1500.0 + 10.0 * 25.0           # SIP to 09:20
        assert vol[14] == 1500.0 and vol[389] == 1500.0

    def test_the_volume_norm(self):
        assert M.pm_volume_norm([float(v) for v in range(1, 31)]) == pytest.approx(np.mean(range(11, 31)))
        assert M.pm_volume_norm([1.0] * 9 + [np.nan] * 11) != M.pm_volume_norm([1.0] * 9 + [np.nan] * 11)
        assert M.pm_volume_norm([2.0] * 10 + [np.nan] * 10) == pytest.approx(2.0)


# --- against the notebooks ----------------------------------------------------------


def _have(ticker: str) -> bool:
    nb = NOTEBOOKS[ticker]
    paths = [nb["gm"] / "minutes.parquet", nb["next2h"] / "panel.parquet", nb["peer_minutes"],
             *nb["context"].values()]
    return all(p.exists() for p in paths)


@pytest.fixture(scope="module")
def notebooks():
    return {}


def _notebook(notebooks: dict, ticker: str) -> dict:
    if not _have(ticker):
        pytest.skip(f"needs FinNotebooks/GoodMoments' {ticker} data and Next2h's {ticker} panel")
    if ticker in notebooks:
        return notebooks[ticker]
    nb = NOTEBOOKS[ticker]
    minutes = pd.read_parquet(nb["gm"] / "minutes.parquet")
    raw = pd.concat([pd.read_parquet(p) for p in sorted((nb["gm"] / "raw").glob("*.parquet"))])
    mins = raw.index.hour * 60 + raw.index.minute
    pm = raw[(mins >= 240) & (mins < 570)]
    pm_days = pm.index.tz_localize(None).normalize()
    notebooks[ticker] = {
        "minutes": minutes,
        "report": pd.read_parquet(nb["gm"] / "sessions.parquet"),
        "positioning": pd.read_parquet(nb["gm"] / "options" / "positioning.parquet"),
        "events": G.analyst_events(pd.read_parquet(nb["gm"] / "analysts_raw.parquet"), ticker),
        "premarket": pm,
        "pm_days": pm_days,
        "pm_volume": pm["volume"].groupby(pm_days).sum(),
        "peer_minutes": pd.read_parquet(nb["peer_minutes"]),
        "peer_daily": G.daily_candles(pd.read_parquet(nb["peer_minutes"])),
        "context": {sym: pd.read_parquet(p) for sym, p in nb["context"].items()},
        "panel": pd.read_parquet(nb["next2h"] / "panel.parquet"),
        "pred_high": pd.read_parquet(nb["next2h"] / "pred_high.parquet"),
        "pred_low": pd.read_parquet(nb["next2h"] / "pred_low.parquet"),
        "daily": G.daily_candles(minutes),
    }
    return notebooks[ticker]


def _session(bundle, nb, ticker: str, day: pd.Timestamp) -> pd.DataFrame:
    """Every mirrored feature of one notebook session, on the notebook's own inputs (seam 0)."""
    drow = M.daily_row(nb["daily"], day)
    norms = M.minute_norms(nb["minutes"], nb["report"], day)
    ratio = (
        M.fomc_ratio(bundle["fomc_rows"][bundle["fomc_days"] < day])
        if day in set(bundle["fomc_days"]) else None
    )
    r = nb["positioning"].loc[day]
    position = {"spot": r["spot"], "call_wall": r["call_wall"], "iv_30d": r["iv_30d"],
                "pc_volume": r["pc_volume"], "gex": [r[f"gex_{k}"] for k in range(81)]}
    p = nb["premarket"][nb["pm_days"] == day]
    sip_pm = _pm((p.index.hour * 60 + p.index.minute - 570).to_numpy(), p["high"].to_numpy(),
                 p["low"].to_numpy(), p["volume"].to_numpy(float))
    prior = list(nb["daily"].index[nb["daily"].index < day][-M.NORM_SESSIONS:])
    pm_norm = M.pm_volume_norm([float(nb["pm_volume"].get(d, np.nan)) for d in prior])
    peer = NOTEBOOKS[ticker]["peer"]
    peer_stats = G.session_stats(G._tape_of(nb["peer_minutes"], day), None, float("nan"), 1.0, seam=0)
    extra = {
        "pm_vol_rel": M.premarket_volume(sip_pm, None, float("nan"), seam=0) / pm_norm,
        M.peer_col(peer): M.peer_corr(nb["daily"], nb["peer_daily"], day),
        M.peer_gap_col(peer): M.peer_gap(peer_stats["s_open"], M.peer_row(nb["daily"], nb["peer_daily"], day)),
    }
    for sym, ctx_minutes in nb["context"].items():
        ev = M.minute_norms(ctx_minutes, nb["report"], day)["ev"]
        stats = G.session_stats(G._tape_of(ctx_minutes, day), None, float("nan"), 1.0, seam=0)
        extra[f"{sym.lower()}_mom_today"] = M.context_mom_today(stats, ev)
    tape = G._tape_of(nb["minutes"], day)
    return M.session_features(tape, None, day, drow, norms, ratio, position, nb["events"],
                              M.premarket_extremes(sip_pm, None, seam=0), seam=0, extra=extra)


FEATURE_DAYS = {
    "AMD": ["2024-03-20",          # FOMC, early in the calendar
            "2025-01-29",          # FOMC, scaled
            "2026-03-18",          # FOMC on the test half
            "2026-07-06",          # the session after the 3 July half day
            "2026-10-16"],         # the last test session
    "MU": ["2024-06-12", "2025-04-07", "2025-12-01", "2026-03-18", "2026-07-06", "2026-10-16"],
    # GOOG's bars start on 2 January 2024: its first panel sessions lack the 60-session windows
    "GOOG": ["2024-03-01", "2024-03-20", "2025-01-29", "2025-12-01", "2026-03-18", "2026-07-06",
             "2026-09-25"],
    # AAPL's own bars start in June 2023; GOOG's (its peer) on 2 January 2024
    "AAPL": ["2024-03-01", "2024-03-20", "2025-01-29", "2025-12-01", "2026-01-07", "2026-03-18",
             "2026-07-06", "2026-09-25"],
}


@pytest.mark.parametrize("ticker, day", [(t, d) for t, days in FEATURE_DAYS.items() for d in days])
@pytest.mark.parity
def test_every_mirrored_feature_matches_the_notebooks_panel(bundles, notebooks, ticker, day):
    """Each panel holds every feature of the pool, so each stock checks all of them -- not only
    the ones its own models read."""
    bundle = _of(bundles, ticker)
    nb = _notebook(notebooks, ticker)
    day = pd.Timestamp(day)
    ref = nb["panel"][nb["panel"]["date"] == day].set_index("minute")
    if not len(ref):
        pytest.skip(f"{day.date()} is not in the panel (a half day)")
    cols = M.mirrored(NOTEBOOKS[ticker]["peer"])
    X = M.model_input(_session(bundle, nb, ticker, day), cols).loc[ref.index]
    for c in cols:
        a, b = X[c].to_numpy(), ref[c].to_numpy()
        assert ((a == b) | (np.isnan(a) & np.isnan(b))).all(), c


FORECAST_DAYS = {"AMD": ["2026-01-28", "2026-03-18", "2026-09-16"],
                 "MU": ["2026-01-02", "2026-03-18", "2026-09-16"],
                 "GOOG": ["2026-01-02", "2026-03-18", "2026-07-29", "2026-09-16", "2026-09-25"],
                 # 7 Jan and 30 Mar: high implied volatility, the headline's short days
                 "AAPL": ["2026-01-02", "2026-01-07", "2026-03-18", "2026-03-30", "2026-09-25"]}


@pytest.mark.parametrize("ticker", TICKERS)
@pytest.mark.parity
def test_the_gamma_flip_matches_the_notebooks_option_table(ticker):
    """The flip read off each night's gamma grid is the one GoodMoments' positioning stored."""
    path = NOTEBOOKS[ticker]["gm"] / "options" / "positioning.parquet"
    if not path.exists():
        pytest.skip(f"needs FinNotebooks/GoodMoments' {ticker} option table")
    pos = pd.read_parquet(path)
    gex = pos[[f"gex_{k}" for k in range(81)]].to_numpy()
    got = np.array([M.gamma_flip({"spot": s, "gex": g}) for s, g in zip(pos["spot"], gex)])
    want = pos["gamma_flip"].to_numpy()
    assert ((got == want) | (np.isnan(got) & np.isnan(want))).all()


@pytest.mark.parametrize("ticker, day", [(t, d) for t, days in FORECAST_DAYS.items() for d in days])
@pytest.mark.parity
def test_the_test_forecasts_match_the_notebooks(bundles, notebooks, ticker, day):
    bundle = _of(bundles, ticker)
    nb = _notebook(notebooks, ticker)
    day = pd.Timestamp(day)
    fc = M.forecast_frame(bundle, _session(bundle, nb, ticker, day).loc[M.FIRST_DECISION:M.LAST_DECISION])
    for name, src in (("up", nb["pred_high"]), ("dn", nb["pred_low"])):
        want = src[src["date"] == day].set_index("minute")
        assert len(want) == M.LAST_DECISION - M.FIRST_DECISION + 1
        assert (fc.loc[want.index, name].to_numpy() == want["pred"].to_numpy()).all(), name
