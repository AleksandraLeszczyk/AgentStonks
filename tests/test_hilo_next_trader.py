"""Apple Trader on HiLo Next: HighLow's day-range rules, Next2h allowing the buys.

The model is two others (`apple_models.gate_of`): HighLow's 9:35 forecast sets
the levels, and a bar at the buy level is bought only while Next2h's forecast
room up over the next two hours is at least `next2h_rr` times its room down --
where HighLow's own runs read the momentum confirmation. These pin that one
exchange on scripted forecasts (`tests.test_apple_trader.Tape` for the levels,
`Rooms` for Next2h's): what it refuses and lets in, that no exit reads it, the
configuration it opens on, its signature, and its wiring in the forms, the
chart, Orchestra and ML Lab's tuning. The two forecasts themselves are pinned
by `tests/test_highlow_model.py` and `tests/test_next2h_model.py`.
"""

import math
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from agent_stonks import apple_models, apple_trader_ui, base_configs, model_catalogue
from agent_stonks import apple_trader as at
from agent_stonks import model_inputs, model_overlays as mo, orchestra
from agent_stonks.apple_trader import AppleTraderConfig, config_signature
from agent_stonks.decisions import DecisionTracker
from ml_lab import drift, tuning

from tests.test_apple_trader import BUY_LEVEL, SELL_LEVEL, FakeBroker, Tape, dayrange_config

# Re-export the fixtures under their pytest names for this module's tests.
from tests.test_apple_trader import market_open as market_open, state as state
from tests.test_base_configs import form as form

KEY = apple_models.HILO_NEXT_KEY
HIGHLOW = apple_models.HIGHLOW_KEY
NEXT2H = apple_models.NEXT2H_KEY
RR = 1.1
# HighLow's part names no model of its own, so `Tape`'s forecast answers it.
BUNDLE = {"opening_minutes": 5, NEXT2H: {"kind": "next2h", "path": "stub"}}
LAST = 269  # 13:59, Next2h's last decision


class Rooms:
    """Next2h as the trader reads it: the rooms scripted per bar -- `ratio`
    for every bar unless one is set (`at[minute]`: a ratio or an exception)."""

    def __init__(self, monkeypatch, ratio: float = 1.5):
        self.ratio, self.at, self.asked, self.warmed = ratio, {}, [], []

        def forecast_at(bundle, ticker, day, minute, key=None, secret=None):
            assert bundle is BUNDLE[NEXT2H]
            self.asked.append(minute)
            found = self.at.get(minute, self.ratio)
            if isinstance(found, Exception):
                raise found
            down, price = 0.01, 100.0
            up = down * found
            return {"minute": minute, "price": price, "U": up, "D": down, "ratio": found,
                    "pred_high": price * math.exp(up), "pred_low": price * math.exp(-down)}

        module = SimpleNamespace(
            forecast_at=forecast_at, FIRST_DECISION=4, LAST_DECISION=LAST,
            is_session=lambda day: True, is_half_day=lambda day: False,
            warm=lambda bundle, *a, **k: self.warmed.append(bundle),
        )
        monkeypatch.setattr(at, "_next2h", lambda: module)


def config(**kwargs) -> AppleTraderConfig:
    kwargs.setdefault("next2h_rr", RR)
    kwargs.setdefault("negative_momentum_bars", 0)      # the legacy take `dayrange_config` pins
    return replace(dayrange_config(), model_key=KEY, **kwargs)


def _setup(monkeypatch, ratio: float = 1.5, **kwargs):
    broker = FakeBroker(105.0)
    tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
    tape, rooms = Tape(monkeypatch, broker), Rooms(monkeypatch, ratio)
    return at.build_trader(config(**kwargs), BUNDLE), tracker, tape, rooms


def _buys(tracker) -> "list":
    return [d for d in tracker.snapshot()["decisions"] if d.action == "buy"]


def _texts(state, words: str) -> "list[str]":
    return [e["text"] for e in state.agent_log if words in e.get("text", "")]


class TestTheEntry:
    def test_enough_room_up_buys_at_the_level_and_says_so(self, monkeypatch, state, market_open):
        trader, tracker, tape, rooms = _setup(monkeypatch, ratio=1.5)
        tape.append(105.0)
        trader.run_cycle(BUNDLE, state, tracker)
        assert not _buys(tracker)                                   # above the level: HighLow's
        tape.append(BUY_LEVEL)
        assert trader.run_cycle(BUNDLE, state, tracker) == "bought"
        (buy,) = _buys(tracker)
        assert "1.50 × as much room up as down" in buy.reasoning
        assert "at or above the 1.1 × entry" in buy.reasoning
        assert "omentum" not in buy.reasoning

    def test_too_little_room_refuses_this_bar_only(self, monkeypatch, state, market_open):
        trader, tracker, tape, rooms = _setup(monkeypatch, ratio=1.05)
        tape.append(BUY_LEVEL)
        trader.run_cycle(BUNDLE, state, tracker)
        assert not _buys(tracker)
        (said,) = _texts(state, "Not buying yet")
        assert "1.05 × as much room up as down" in said and "under the 1.1 × entry" in said
        rooms.ratio = 1.1                                           # at the entry is enough
        tape.append(BUY_LEVEL)
        trader.run_cycle(BUNDLE, state, tracker)
        assert len(_buys(tracker)) == 1

    @pytest.mark.parametrize("found", [ValueError("no tape yet"), float("nan"), -2.0])
    def test_a_bar_it_cannot_read_is_not_bought(self, monkeypatch, state, market_open, found):
        trader, tracker, tape, rooms = _setup(monkeypatch)
        rooms.ratio = found
        tape.append(BUY_LEVEL)
        trader.run_cycle(BUNDLE, state, tracker)
        assert not _buys(tracker)

    def test_momentum_is_not_asked(self, monkeypatch, state, market_open):
        """The confirmation HighLow's own run refuses the bar on is not there,
        whatever period the configuration is handed."""
        trader, tracker, tape, rooms = _setup(monkeypatch, momentum_confirmation_bars=2)
        assert trader.config.momentum_confirmation_bars == 0
        for close in (108.0, 106.0, 104.0, BUY_LEVEL):              # falling into the level
            tape.append(close)
        trader.run_cycle(BUNDLE, state, tracker)
        assert len(_buys(tracker)) == 1

    def test_nothing_is_bought_after_its_last_forecast(self, monkeypatch, state, market_open):
        trader, tracker, tape, rooms = _setup(monkeypatch)
        for minute in (LAST + 1, LAST + 2):
            tape.append(BUY_LEVEL, offset=minute)
            trader.run_cycle(BUNDLE, state, tracker)
        assert not _buys(tracker) and not [m for m in rooms.asked if m > LAST]
        assert len(_texts(state, "no more buys today")) == 1        # once, not every bar
        trader, tracker, tape, rooms = _setup(monkeypatch)
        tape.append(BUY_LEVEL, offset=LAST)
        trader.run_cycle(BUNDLE, state, tracker)
        assert len(_buys(tracker)) == 1

    def test_buying_again_lower_needs_the_room_too(self, monkeypatch, state, market_open):
        trader, tracker, tape, rooms = _setup(
            monkeypatch, scale_in=True, position_pct=40.0, stop_gain_fraction=0.0,
        )
        tape.append(BUY_LEVEL)
        trader.run_cycle(BUNDLE, state, tracker)
        assert len(_buys(tracker)) == 1
        rooms.ratio = 0.9
        tape.append(96.0)
        trader.run_cycle(BUNDLE, state, tracker)
        assert len(_buys(tracker)) == 1
        rooms.ratio = 1.5
        tape.append(96.0)
        trader.run_cycle(BUNDLE, state, tracker)
        assert len(_buys(tracker)) == 2

    def test_a_falling_negative_gamma_day_still_refuses(self, monkeypatch, state, market_open):
        trader, tracker, tape, rooms = _setup(monkeypatch)
        monkeypatch.setattr(type(trader), "_refuse_on_market", lambda self, *a: True)
        tape.append(BUY_LEVEL)
        trader.run_cycle(BUNDLE, state, tracker)
        assert not _buys(tracker)


class TestTheExits:
    """HighLow's, and none of them reads Next2h: the room is all down from the
    bar after the buy on."""

    def _held(self, monkeypatch, state, **kwargs):
        trader, tracker, tape, rooms = _setup(monkeypatch, **kwargs)
        tape.append(BUY_LEVEL)
        trader.run_cycle(BUNDLE, state, tracker)
        assert len(_buys(tracker)) == 1
        rooms.ratio = 0.5
        return trader, tracker, tape

    def test_the_sell_level(self, monkeypatch, state, market_open):
        trader, tracker, tape = self._held(monkeypatch, state)
        tape.append(106.0)
        trader.run_cycle(BUNDLE, state, tracker)
        assert tracker.position_for("AAPL") > 0
        tape.append(SELL_LEVEL)                                     # rising: sold at once
        trader.run_cycle(BUNDLE, state, tracker)
        assert tracker.position_for("AAPL") == 0

    def test_the_stop(self, monkeypatch, state, market_open):
        trader, tracker, tape = self._held(monkeypatch, state)
        tape.append(98.0)
        trader.run_cycle(BUNDLE, state, tracker)
        assert tracker.position_for("AAPL") == 0

    def test_the_momentum_fade_is_off_and_the_zone_stays(self):
        shipped = AppleTraderConfig(model_key=KEY, take_trigger=at.TAKE_EITHER, zone_min_bars=6)
        assert not shipped.momentum_take_on and shipped.zone_take_on


class TestConfiguration:
    def test_a_pair_opens_on_highlows_rules_and_next2hs_entry(self):
        base_configs.set_base(asdict(replace(
            AppleTraderConfig(ticker="MU", model_key=HIGHLOW), buy_k=0.85, sell_k=0.15,
            stop_gain_fraction=0.7, momentum_confirmation_bars=7,
        )))
        base_configs.set_base(asdict(AppleTraderConfig(ticker="MU", model_key=NEXT2H, next2h_rr=0.95)))
        found = at.default_config("MU", KEY)
        assert found == replace(
            at.default_config("MU", HIGHLOW), model_key=KEY, momentum_confirmation_bars=0,
            next2h_rr=0.95,
        )
        assert (found.buy_k, found.sell_k, found.stop_gain_fraction) == (0.85, 0.15, 0.7)
        assert at.gate_entry_for("MU", KEY) == 0.95 and at.confirmation_for("MU", KEY) == 0

    def test_without_either_the_shipped_rules(self):
        for ticker, rr in (("AAPL", 1.047), ("AMD", 1.1), ("MU", 0.933)):
            found, highlow = at.default_config(ticker, KEY), at.default_config(ticker, HIGHLOW)
            assert found.next2h_rr == pytest.approx(rr)
            assert (found.buy_k, found.sell_k, found.stop_gain_fraction) == (
                highlow.buy_k, highlow.sell_k, highlow.stop_gain_fraction,
            )
            assert found.momentum_confirmation_bars == 0

    def test_its_own_configuration_wins(self):
        base_configs.set_base(asdict(AppleTraderConfig(ticker="MU", model_key=NEXT2H, next2h_rr=0.95)))
        base_configs.set_base(asdict(replace(
            AppleTraderConfig(ticker="MU", model_key=KEY), buy_k=0.5, next2h_rr=0.97,
        )))
        found = at.default_config("MU", KEY)
        assert (found.buy_k, found.next2h_rr) == (0.5, 0.97)

    def test_the_signature_has_the_entry_where_the_confirmation_was(self):
        signed = config_signature(config())
        assert signed.startswith("hilo_next_AAPL(") and ",rr=1.1" in signed
        assert "confirm=" not in signed
        assert signed != config_signature(config(next2h_rr=1.2))
        # Nobody else's moved.
        plain = dayrange_config(momentum_confirmation_bars=2, negative_momentum_bars=0)
        assert "rr=" not in config_signature(plain)
        assert config_signature(plain) == config_signature(replace(plain, next2h_rr=2.0))

    def test_the_settings_list_the_entry_not_the_confirmation(self):
        rows = {setting: value for _, setting, value in at.config_settings(config())}
        assert rows["Entry: Next2h's room up at least"] == "1.1 × the room down"
        assert "Momentum confirmation period" not in rows

    def test_the_legacy_fall_gate_is_refused(self):
        with pytest.raises(ValueError, match="Next2h"):
            config(max_fall_k=0.3)


class TestWiring:
    def test_it_is_offered_where_both_models_are(self):
        model = apple_models.get(KEY)
        assert model.label == "HiLo Next" and model.tickers == ("AAPL", "AMD", "MU")
        both = set(apple_models.get(HIGHLOW).tickers) & set(apple_models.get(NEXT2H).tickers)
        assert set(model.tickers) == both
        assert apple_models.strategy(KEY) == apple_models.STRATEGY_DAYRANGE
        assert (apple_models.gate_of(KEY), apple_models.rules_of(KEY, "MU")) == (NEXT2H, HIGHLOW)
        assert apple_models.levels_of(KEY) is None
        assert apple_models.gate_of(HIGHLOW) is None and apple_models.gate_of(None) is None
        assert type(at.build_trader(config())) is at.DayRangeTrader

    def test_its_bundle_is_highlows_with_next2hs_beside_it(self, monkeypatch):
        monkeypatch.setattr(apple_models, "_load_highlow", lambda t: {"kind": "highlow"})
        monkeypatch.setattr(apple_models, "_load_next2h", lambda t: {"kind": "next2h"})
        assert apple_models.load(KEY, "MU") == {"kind": "highlow", NEXT2H: {"kind": "next2h"}}
        for missing in ("_load_highlow", "_load_next2h"):
            with monkeypatch.context() as patch:
                patch.setattr(apple_models, missing, lambda t: None)
                assert apple_models.load(KEY, "MU") is None

    def test_both_models_files_count(self):
        names = [p.name for p in apple_models.bundle_files(KEY, "MU")]
        assert set(names) == {
            p.name for key in (HIGHLOW, NEXT2H) for p in apple_models.bundle_files(key, "MU")
        }
        files = set(model_inputs.history_files(KEY, "MU"))
        assert files == {
            f for key in (HIGHLOW, NEXT2H) for f in model_inputs.history_files(key, "MU")
        }
        assert len(drift.model_signature(KEY, "MU")) == len(names)

    def test_the_chart_draws_both_forecasts(self):
        assert mo.for_models([KEY], "MU")["keys"] == [mo.HIGHLOW_RANGE_KEY, mo.NEXT2H_RANGE_KEY]

    def test_each_models_card_names_it(self):
        assert any("HiLo Next" in c for c in model_catalogue.spec(HIGHLOW, "MU").consumers)
        assert any("HiLo Next" in c for c in model_catalogue.spec(NEXT2H, "MU").consumers)
        assert not any("HiLo Next" in c for c in model_catalogue.spec(HIGHLOW, "NVDA").consumers)

    def test_tuning_sweeps_the_entry_instead_of_the_confirmation(self):
        names = tuning.axes_for(KEY, ["buy_k", "momentum_confirmation_bars", "next2h_rr",
                                      "next2h_take_k", "gm_enter"])
        assert names == ["buy_k", "next2h_rr"] == list(tuning.default_axes(KEY))
        assert "next2h_rr" not in tuning.axes_for(HIGHLOW, ["next2h_rr", "buy_k"])
        assert tuning.axes_family(KEY) != tuning.axes_family(HIGHLOW)

    def test_the_caches_are_filled_ahead_live_only(self, monkeypatch, state, market_open):
        trader, tracker, tape, rooms = _setup(monkeypatch)
        monkeypatch.setattr(at.threading, "Thread", lambda target, **k: SimpleNamespace(start=target))
        state.bar_tape_override = "sip"                             # a replay
        trader._prewarm(BUNDLE, state)
        assert not rooms.warmed
        state.bar_tape_override = ""
        trader._prewarm(BUNDLE, state)
        trader._prewarm(BUNDLE, state)
        assert rooms.warmed == [BUNDLE[NEXT2H]]
        plain = at.DayRangeTrader(dayrange_config())
        plain._prewarm({"opening_minutes": 5}, state)
        assert len(rooms.warmed) == 1


class TestSwitchingModel:
    """The running agent picks a model change up off the form: the entry test
    comes with it, since the one it had means nothing under the other model."""

    def _switch(self, monkeypatch, state, start, to):
        broker = FakeBroker(105.0)
        tracker = DecisionTracker(starting_cash=10_000.0, broker=broker)
        tape, rooms = Tape(monkeypatch, broker), Rooms(monkeypatch)
        monkeypatch.setattr(apple_models, "load", lambda key, ticker: BUNDLE)
        trader = at.DayRangeTrader(start)
        tape.append(105.0)
        trader.run_cycle(BUNDLE, state, tracker)
        state.apple_trader_config = to
        tape.append(105.0)
        trader.run_cycle(BUNDLE, state, tracker)
        return trader

    def test_to_hilo_next_and_back(self, monkeypatch, state, market_open):
        highlow = dayrange_config(momentum_confirmation_bars=3, negative_momentum_bars=0)
        trader = self._switch(
            monkeypatch, state, highlow, config(next2h_rr=1.2),
        )
        assert (trader.config.model_key, trader.config.next2h_rr) == (KEY, 1.2)
        assert trader.config.momentum_confirmation_bars == 0 and trader.gate is not None
        assert _texts(state, "Buys now need Next2h's room up at least 1.2 × the room down")

        trader = self._switch(monkeypatch, state, config(), highlow)
        assert (trader.config.model_key, trader.config.momentum_confirmation_bars) == (HIGHLOW, 3)
        assert trader.gate is None
        assert _texts(state, "the momentum confirmation over 3 bars does")


class TestForm:
    def _pick(self, form):
        app = form()
        app.selectbox(key="t_model_AAPL").select(KEY).run()
        assert not app.exception, app.exception
        return app

    def test_next2hs_entry_is_where_the_confirmation_was(self, form):
        app = self._pick(form)
        assert not [n for n in app.number_input if n.label.startswith("Momentum confirmation")]
        box = app.number_input(key=f"t_next2h_rr_{KEY}_AAPL")
        assert box.label == "Next2h entry: room up at least (× the room down)"
        assert box.value == pytest.approx(1.047)
        box.set_value(1.01).run()
        out = app.session_state["out"]
        assert (out.model_key, out.next2h_rr, out.momentum_confirmation_bars) == (KEY, 1.01, 0)
        app.selectbox(key="t_model_AAPL").select(HIGHLOW).run()
        assert [n for n in app.number_input if n.label.startswith("Momentum confirmation")]
        assert not [n for n in app.number_input if n.label.startswith("Next2h entry")]

    def test_a_new_next2h_configuration_reseeds_the_entry_alone(self, form):
        buy = f"t_buy_k_{KEY}_AAPL"
        self._pick(form).number_input(key=buy)
        base_configs.set_base(asdict(AppleTraderConfig(ticker="AAPL", model_key=NEXT2H, next2h_rr=1.02)))
        suffix = base_configs.key_suffix(NEXT2H, "AAPL")
        assert suffix and apple_trader_ui.pair_suffix(KEY, "AAPL") == ""
        app = self._pick(form)
        assert app.number_input(key=f"t_next2h_rr_{KEY}_AAPL{suffix}").value == pytest.approx(1.02)
        app.number_input(key=buy)


def _orchestra_form() -> None:
    import streamlit as st

    from agent_stonks import apple_trader_ui

    copy = apple_trader_ui.FormCopy(
        prefix="o", unavailable_suffix="", instrument_help="", model_help=""
    )
    st.session_state["out"] = apple_trader_ui.orchestra_params(None, copy)


class TestOrchestra:
    PAIRS = [f"MU:{KEY}", "AAPL:highlow"]

    def test_the_entry_is_the_pairs_own(self):
        assert f"MU:{KEY}" in orchestra.all_pairs()
        assert orchestra.racer_label(f"MU:{KEY}") == "MU · HiLo Next"
        base = replace(AppleTraderConfig(), momentum_confirmation_bars=4)
        race = orchestra.build_orchestra_config(self.PAIRS, base, {self.PAIRS[0]: {"next2h_rr": 0.9}})
        racers = {r.ticker: r for r in race.racers}
        assert (racers["MU"].next2h_rr, racers["MU"].momentum_confirmation_bars) == (0.9, 0)
        assert racers["AAPL"].momentum_confirmation_bars == at.confirmation_for("AAPL", HIGHLOW)
        assert orchestra.build_orchestra_config(self.PAIRS, base).racers[0].next2h_rr == (
            pytest.approx(0.933)
        )

    def test_its_signature_and_terms_name_it_on_the_pair(self):
        race = orchestra.build_orchestra_config(
            self.PAIRS, AppleTraderConfig(), {self.PAIRS[0]: {"next2h_rr": 0.9}},
        )
        pairs, rules = orchestra.orchestra_signature(race).split("](")
        assert "/rr0.9" in pairs and pairs.count("/rr") == 1 and "rr=" not in rules
        assert "Next2h's room up at least 0.9 × the room down" in orchestra.racer_terms(race.racers[0])
        # A race without the model signs as it always has.
        plain = orchestra.build_orchestra_config(["AAPL:highlow"], AppleTraderConfig())
        assert "rr" not in orchestra.orchestra_signature(plain).replace("carry", "")

    def test_the_board_shows_the_ratio_beside_the_levels(self, monkeypatch):
        Rooms(monkeypatch)
        race = orchestra.build_orchestra_config(self.PAIRS, AppleTraderConfig())
        runner = orchestra.build_orchestra(race, {key: BUNDLE for key in self.PAIRS})
        trader = runner.by_key[self.PAIRS[0]].trader
        trader.gate, trader.gate_minute, trader.last_close = {"ratio": 0.91}, 100, 101.0
        trader.plan = {"buy_level": 100.0, "sell_level": 105.0, "level_unit": 2.0}
        rows = {row["ticker"]: row for row in runner.board()}
        assert (rows["MU"]["kind"], rows["MU"]["ratio"], rows["MU"]["rr"]) == ("levels", 0.91, 0.933)
        assert rows["MU"]["to_buy"] == pytest.approx(0.5)
        assert rows["AAPL"]["rr"] is None
        trader.gate, trader.gate_minute = None, LAST + 1
        assert runner.board()[0]["status"].startswith("no new entries after 13:59")

    @pytest.mark.parametrize("pairs, confirm", [(PAIRS, True), (PAIRS[:1], False)])
    def test_the_form_has_a_column_for_it(self, pairs, confirm):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_orchestra_form, default_timeout=30)
        app.session_state["o_pairs"] = list(pairs)
        app.run()
        assert not app.exception, app.exception
        assert app.number_input(key=f"o_next2h_rr_{KEY}_MU").value == pytest.approx(0.933)
        labels = [n.label for n in app.number_input]
        assert ("AAPL:highlow confirmation" in labels) == confirm
        assert f"MU:{KEY} confirmation" not in labels
        app.number_input(key=f"o_next2h_rr_{KEY}_MU").set_value(0.9).run()
        assert {r.ticker: r.next2h_rr for r in app.session_state["out"].racers}["MU"] == 0.9


class TestOverlay:
    @pytest.mark.parametrize("key, ticker, rr", [
        (KEY, "MU", 0.97), (NEXT2H, "MU", 0.97),
        (HIGHLOW, "MU", 0.933), (KEY, "AMD", 0.933),                # not this chart's entry
    ])
    def test_the_buy_marks_use_the_entry_the_run_is_judged_on(self, monkeypatch, key, ticker, rr):
        """HiLo Next's buys are judged on its own `next2h_rr`, so its chart
        marks them at that and not at Next2h's shipped rule."""
        monkeypatch.setattr(apple_models, "load", lambda *a: None)
        run = AppleTraderConfig(model_key=key, ticker=ticker, next2h_rr=0.97)
        found = mo._next2h_forecast("MU", None, None, None, config=run)
        assert found["rr"] == pytest.approx(rr)
