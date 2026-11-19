"""The jobs the page starts and does not wait for (agent_stonks.background)."""
import threading
import time

import numpy as np
import pandas as pd

from agent_stonks import historical, model_overlays as mo
from agent_stonks.background import BackgroundJobs
from agent_stonks.technical_analysis import indicators


def _finish(job, timeout=5.0):
    assert job.done.wait(timeout)
    return job


class TestBackgroundJobs:
    def test_the_answer_is_kept_on_the_job(self):
        jobs = BackgroundJobs("test")
        job = _finish(jobs.submit("k", 1, lambda: 42))
        assert job.result == 42 and job.error is None
        assert jobs.latest("k") is job
        assert jobs.seq() == job.seq == 1

    def test_asking_again_joins_the_job_under_way(self):
        jobs = BackgroundJobs("test")
        release = threading.Event()
        runs = []

        def work():
            runs.append(1)
            release.wait(5)

        first = jobs.submit("k", "same", work)
        assert jobs.submit("k", "same", work) is first
        release.set()
        _finish(first)
        assert runs == [1]

    def test_only_the_newest_request_waits_behind_a_running_job(self):
        jobs = BackgroundJobs("test")
        release = threading.Event()
        ran = []

        def work(name):
            def run():
                ran.append(name)
                release.wait(5)
                return name
            return run

        first = jobs.submit("k", "a", work("a"))
        while not ran:
            time.sleep(0.001)
        jobs.submit("k", "b", work("b"))
        newest = jobs.submit("k", "c", work("c"))
        release.set()
        _finish(first)
        assert _finish(newest).result == "c"
        assert ran == ["a", "c"]

    def test_a_failure_is_read_off_the_job_and_not_retried_at_once(self):
        jobs = BackgroundJobs("test")
        calls = []

        def fail():
            calls.append(1)
            raise RuntimeError("Yahoo said no")

        job = _finish(jobs.submit("k", 1, fail, retry_after=60.0))
        assert str(job.error) == "Yahoo said no"
        assert jobs.submit("k", 1, fail, retry_after=60.0) is job
        assert calls == [1]
        _finish(jobs.submit("k", 1, fail, retry_after=0.0))
        assert calls == [1, 1]

    def test_keys_run_side_by_side(self):
        jobs = BackgroundJobs("test")
        release = threading.Event()
        slow = jobs.submit("slow", 1, lambda: release.wait(5))
        _finish(jobs.submit("quick", 1, lambda: "done"))
        assert not slow.done.is_set()
        release.set()
        _finish(slow)


class TestPiecewiseRegimes:
    @staticmethod
    def _unmemoised(y, tol_pct=0.15):
        """The greedy merge every segmentation has to keep matching."""
        y = np.asarray(y, dtype=float)
        n = len(y)
        tol = tol_pct / 100.0 * (float(np.median(np.abs(y))) or 1.0)
        segs = [[i, min(i + 1, n - 1)] for i in range(0, n - 1, 2)]
        if segs[-1][1] < n - 1:
            segs[-1][1] = n - 1
        while len(segs) > 1:
            costs = [
                (indicators._segment_sse(y, segs[j][0], segs[j + 1][1])
                 / (segs[j + 1][1] - segs[j][0] + 1)) ** 0.5
                for j in range(len(segs) - 1)
            ]
            best = int(np.argmin(costs))
            if costs[best] > tol:
                break
            segs[best] = [segs[best][0], segs[best + 1][1]]
            del segs[best + 1]
        return [(a, b) for a, b in segs]

    def test_the_same_legs_as_fitting_every_pair_on_every_pass(self):
        rng = np.random.default_rng(7)
        for seed_size in (5, 40, 151, 300):
            closes = 100 + np.cumsum(rng.normal(0, 0.12, seed_size))
            regimes = indicators.piecewise_regimes(pd.Series(closes))
            assert [(r["start_index"], r["end_index"]) for r in regimes] == self._unmemoised(closes)

    def test_each_pair_is_fitted_once(self, monkeypatch):
        calls = []
        real = indicators._segment_sse
        monkeypatch.setattr(
            indicators, "_segment_sse", lambda y, a, b: calls.append((a, b)) or real(y, a, b)
        )
        closes = 100 + np.cumsum(np.random.default_rng(3).normal(0, 0.1, 420))
        indicators.piecewise_regimes(pd.Series(closes))
        assert len(calls) == len(set(calls))
        assert len(calls) < 1500  # Tens of thousands before.


class _SymState:
    symbol = "AAPL"
    app = None
    daily_bars = []
    model_overlay_cache = None


class TestLiveOverlaysSoon:
    BARS = [{"t": "2026-11-18T15:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}]
    KEYS = [mo.TRADER_LEVELS_KEY]

    def test_a_quick_answer_is_drawn_straight_away(self, monkeypatch):
        monkeypatch.setattr(mo, "compute", lambda *a, **k: {"items": ["new"], "notes": []})
        sym_state = _SymState()
        out = mo.live_overlays_soon(sym_state, self.BARS, self.KEYS, wait_sec=5)
        assert out["items"] == ["new"]
        assert out["version"] == mo.overlay_version(sym_state) == 1

    def test_a_slow_answer_leaves_the_last_one_on_screen_until_it_arrives(self, monkeypatch):
        release = threading.Event()

        def compute(*a, **k):
            release.wait(5)
            return {"items": ["new"], "notes": []}

        monkeypatch.setattr(mo, "compute", compute)
        sym_state = _SymState()
        sym_state.model_overlay_cache = {
            "key": "an older bar", "result": {"items": ["old"], "notes": []}, "version": 3,
        }
        sym_state.model_overlay_version = 3
        started = time.monotonic()
        out = mo.live_overlays_soon(sym_state, self.BARS, self.KEYS, wait_sec=0.01)
        assert time.monotonic() - started < 2
        assert out["items"] == ["old"] and out["version"] == 3
        release.set()
        deadline = time.monotonic() + 5
        while mo.overlay_version(sym_state) == 3:
            assert time.monotonic() < deadline
            time.sleep(0.005)
        out = mo.live_overlays_soon(sym_state, self.BARS, self.KEYS, wait_sec=0.01)
        assert out["items"] == ["new"] and out["version"] == 4

    def test_nothing_yet_says_so(self, monkeypatch):
        release = threading.Event()
        monkeypatch.setattr(mo, "compute", lambda *a, **k: release.wait(5) and {"items": [], "notes": []})
        out = mo.live_overlays_soon(_SymState(), self.BARS, self.KEYS, wait_sec=0.01)
        release.set()
        assert out["items"] == []
        assert out["notes"] == ["The model levels are still being worked out."]

    def test_a_failure_becomes_a_note(self, monkeypatch):
        def compute(*a, **k):
            raise RuntimeError("no bundle")

        monkeypatch.setattr(mo, "compute", compute)
        out = mo.live_overlays_soon(_SymState(), self.BARS, self.KEYS, wait_sec=5)
        assert out["items"] == []
        assert "no bundle" in out["notes"][0]


class TestMarketIndicatorsNowait:
    def test_none_first_then_the_series_and_one_fetch_at_a_time(self, monkeypatch):
        release = threading.Event()
        calls = []

        def fetch(days, ttl_sec):
            calls.append(days)
            release.wait(5)
            historical._market_cache.update(data={"spy": "series"}, ts=pd.Timestamp.now(tz="UTC").to_pydatetime())

        monkeypatch.setattr(historical, "_market_cache", {"data": None, "ts": None})
        monkeypatch.setattr(historical, "fetch_market_indicators", fetch)
        assert historical.market_indicators_nowait() is None
        assert historical.market_indicators_nowait() is None
        release.set()
        deadline = time.monotonic() + 5
        while historical.market_indicators_nowait() is None:
            assert time.monotonic() < deadline
            time.sleep(0.005)
        assert historical.market_indicators_nowait() == {"spy": "series"}
        assert calls == [365]
