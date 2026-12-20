"""The shared minute tapes (`agent_stonks.minute_tapes`): where today's two
fetches are cut -- SIP through bar t-15, IEX through t -- and how the SIP + IEX
history cache grows.

Every per-minute model (GoodMoments, GoodMoments3, HighLow Chain's window
models) and the SPY breaker read today's session through `live_tapes` and the
days before it through `raw_history`. Written for Fast&Furious (2026-10-13),
whose tests these were until that model was removed (2026-12-20).
"""

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from agent_stonks import minute_tapes as T

TZ = "America/New_York"


def _bars(day: str, minutes, price: float = 100.0) -> pd.DataFrame:
    """Regular-session minute bars of one day at the given minutes."""
    stamps = pd.DatetimeIndex(
        [pd.Timestamp(f"{day} 09:30", tz=TZ) + pd.Timedelta(minutes=int(m)) for m in minutes], name="ts"
    )
    n = len(stamps)
    close = price + np.arange(n) * 0.01
    return pd.DataFrame({
        "open": close, "high": close + 0.02, "low": close - 0.02, "close": close,
        "volume": np.full(n, 1000.0), "vwap": close,
    }, index=stamps)


def test_bars_frame_keeps_the_regular_session_only():
    rows = [
        {"t": "2026-09-15T13:29:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1, "vw": 1},
        {"t": "2026-09-15T13:30:00Z", "o": 2, "h": 2, "l": 2, "c": 2, "v": 2, "vw": 2},
        {"t": "2026-09-15T19:59:00Z", "o": 3, "h": 3, "l": 3, "c": 3, "v": 3, "vw": 3},
        {"t": "2026-09-15T20:00:00Z", "o": 4, "h": 4, "l": 4, "c": 4, "v": 4, "vw": 4},
    ]
    frame = T.bars_frame(rows)
    assert list(frame["close"]) == [2.0, 3.0]
    assert list(frame.columns) == T.BAR_COLUMNS


def test_nyse_sessions_leave_out_weekends_and_holidays():
    days = pd.DatetimeIndex(pd.to_datetime(["2026-09-04", "2026-09-05", "2026-09-07", "2026-09-08"]))
    # Saturday 5 September and Labor Day are not sessions.
    assert [str(d.date()) for d in T.nyse_sessions(days)] == ["2026-09-04", "2026-09-08"]


class TestLiveTapes:
    """Where today's two fetches are cut: SIP through bar t-15, IEX through t."""

    def _capture(self, monkeypatch, iex_last: int):
        asked = []

        def fake_fetch(symbol, start, end, key, secret, feed):
            asked.append((feed, start, end))
            return _bars("2026-10-13", range(iex_last + 1 if feed == "iex" else 0))

        monkeypatch.setattr(T, "_fetch", fake_fetch)
        return asked

    def test_sip_ends_fifteen_bars_back_and_iex_at_the_bar(self, monkeypatch):
        asked = self._capture(monkeypatch, iex_last=60)
        sip, iex, settled = T.live_tapes("AAPL", date(2026, 10, 13), 60, "k", "s")
        ends = {feed: end for feed, _, end in asked}
        assert ends["sip"].strftime("%H:%M") == "10:15"   # bar 45 = 60 - 15
        assert ends["iex"].strftime("%H:%M") == "10:30"   # bar 60
        assert settled

    def test_before_bar_15_there_is_no_sip_request(self, monkeypatch):
        asked = self._capture(monkeypatch, iex_last=10)
        T.live_tapes("AAPL", date(2026, 10, 13), 10, "k", "s")
        assert [feed for feed, _, _ in asked] == ["iex"]

    def test_a_late_iex_bar_is_asked_for_again_while_fresh(self, monkeypatch):
        asked = self._capture(monkeypatch, iex_last=59)  # bar 60 never arrives
        monkeypatch.setattr(T.time, "sleep", lambda s: None)
        now = datetime(2026, 10, 13, 14, 31, 5, tzinfo=timezone.utc)  # 10:31:05 ET

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return now if tz is None else now.astimezone(tz)

        monkeypatch.setattr(T, "datetime", Clock)
        _, _, settled = T.live_tapes("AAPL", date(2026, 10, 13), 60, "k", "s")
        assert not settled
        assert [feed for feed, _, _ in asked].count("iex") == T._LIVE_RETRIES + 1
        asked.clear()
        T.live_tapes("AAPL", date(2026, 10, 13), 60, "k", "s", retries=0)
        assert [feed for feed, _, _ in asked].count("iex") == 1

    def test_no_credentials_is_refused(self, monkeypatch):
        monkeypatch.delenv("ALPACA_API_KEY", raising=False)
        monkeypatch.delenv("ALPACA_SECRET", raising=False)
        with pytest.raises(ValueError, match="credentials"):
            T.live_tapes("AAPL", date(2026, 10, 13), 60)


class TestHistoryCache:
    """The minute history grows a day at a time and is never thrown away for a
    request that merely does not overlap it -- a replayed session asks for its
    history and then for itself, one day past it."""

    def _fake(self, monkeypatch, tmp_path, scale: "dict | None" = None):
        monkeypatch.setattr(T, "HISTORY_DIR", tmp_path)
        calls = []

        def fetch(symbol, first, before, key, secret):
            calls.append((first, before))
            days = pd.bdate_range(first, before - timedelta(days=1))
            parts = [_bars(str(d.date()), range(390), (scale or {}).get(str(d.date()), 100.0)) for d in days]
            sip = pd.concat(parts) if parts else T.empty_bars()
            return {"sip": sip, "iex": sip.copy()}

        monkeypatch.setattr(T, "_fetch_stretch", fetch)
        return calls

    def test_the_session_after_the_history_fetches_only_from_the_seam(self, monkeypatch, tmp_path):
        calls = self._fake(monkeypatch, tmp_path)
        T.raw_history("AAPL", date(2026, 3, 1), date(2026, 3, 20), "k", "s")
        T.raw_history("AAPL", date(2026, 3, 20), date(2026, 3, 21), "k", "s")
        # The last cached session (Thursday 19 March) is the seam.
        assert calls == [(date(2026, 3, 1), date(2026, 3, 20)), (date(2026, 3, 19), date(2026, 3, 21))]
        window = T.raw_history("AAPL", date(2026, 3, 2), date(2026, 3, 21), "k", "s")
        assert len(calls) == 2
        days = set(window["sip"].index.strftime("%Y-%m-%d"))
        assert {"2026-03-02", "2026-03-19", "2026-03-20"} <= days

    def test_a_request_past_a_gap_fetches_the_gap_too(self, monkeypatch, tmp_path):
        calls = self._fake(monkeypatch, tmp_path)
        T.raw_history("AAPL", date(2026, 3, 1), date(2026, 3, 10), "k", "s")
        T.raw_history("AAPL", date(2026, 4, 1), date(2026, 4, 2), "k", "s")
        window = T.raw_history("AAPL", date(2026, 3, 1), date(2026, 4, 2), "k", "s")
        assert len(calls) == 2
        assert "2026-03-20" in set(window["sip"].index.strftime("%Y-%m-%d"))

    def test_a_split_at_the_seam_rebuilds_from_the_request(self, monkeypatch, tmp_path):
        calls = self._fake(monkeypatch, tmp_path)
        T.raw_history("AAPL", date(2026, 3, 1), date(2026, 3, 10), "k", "s")

        # The tape is now split-adjusted: every earlier close has moved.
        def split(symbol, first, before, key, secret):
            calls.append((first, before))
            days = pd.bdate_range(first, before - timedelta(days=1))
            sip = pd.concat([_bars(str(d.date()), range(390), 50.0) for d in days])
            return {"sip": sip, "iex": sip.copy()}

        monkeypatch.setattr(T, "_fetch_stretch", split)
        window = T.raw_history("AAPL", date(2026, 3, 1), date(2026, 3, 13), "k", "s")
        assert calls[-1] == (date(2026, 3, 1), date(2026, 3, 13))
        assert window["sip"]["close"].iloc[0] == pytest.approx(50.0)

    def test_the_cache_is_the_shared_folder(self):
        assert T.HISTORY_DIR.name == "minute_tapes"
        assert T.HISTORY_DIR.parent.name == "data"
