"""ML Lab's parameter tuning for Apple Trader (ml_lab/tuning.py).

Four parts. The grid and the pick are pure functions, pinned on hand-made
cells. Scoring is pinned on a hand-made replay result. One job runs end to end
on a synthetic store with the day-range forecast stubbed, in process. And the
two replay speed-ups the grid depends on -- the market's per-day index and the
replay-backed minute frame -- are pinned against the scans they replaced,
at every step of a stored session, because a faster replay that answered
differently would make every tuned number wrong.
"""
import json
import os
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from agent_stonks import momentum_regime, trading_costs
from agent_stonks.apple_trader import (
    APPLE_TRADER_KEY, DOWN_GAMMA_LABEL, SPY_FALL_LABEL, AppleTraderConfig, config_settings,
)
from agent_stonks.config import UNIT_ADR
from agent_stonks.market_hours import MARKET_TZ
from dataclasses import asdict, fields
from simlab import data as sim_data
from ml_lab import tuning as tu
from simlab.engine import SimulationConfig, SimulationEngine
from simlab.market import BAR_SEC, SimMarket
from simlab.patches import simulation_context

TUNE_DAY = date(2026, 6, 15)   # a Monday
TEST_DAY = date(2026, 6, 16)
TICKER = "AAPL"


# --- the grid ---------------------------------------------------------------


class TestGrid:
    def test_axis_values_are_clean_numbers(self):
        assert tu.axis_values("buy_k", 0.3, 0.9, 0.1) == [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def test_an_integer_parameter_stays_integer(self):
        assert tu.axis_values("flatten_before_close_min", 1, 7, 2) == [1, 3, 5, 7]

    @pytest.mark.parametrize("start,stop,step", [(0.3, 0.9, 0.0), (0.9, 0.3, 0.1), (0.0, 0.5, 0.1)])
    def test_an_impossible_axis_is_refused(self, start, stop, step):
        with pytest.raises(ValueError):
            tu.axis_values("buy_k", start, stop, step)  # buy_k's minimum is 0.05

    def test_the_grid_is_every_combination_row_by_row(self):
        axes = [{"name": "buy_k", "values": [0.5, 0.7]}, {"name": "sell_k", "values": [0.1, 0.2]}]
        assert tu.grid(axes) == [
            {"buy_k": 0.5, "sell_k": 0.1}, {"buy_k": 0.5, "sell_k": 0.2},
            {"buy_k": 0.7, "sell_k": 0.1}, {"buy_k": 0.7, "sell_k": 0.2},
        ]

    def test_every_tunable_is_a_config_field_with_a_legal_default_range(self):
        fields = set(asdict(AppleTraderConfig()))
        for tunable in tu.TUNABLES.values():
            assert tunable.name in fields
            assert tu.axis_values(tunable.name, *tunable.default_range)


def dataset(name: str = "d", day: date = TUNE_DAY, **overrides) -> dict:
    return {"name": name, "days": [str(day)], "feed": sim_data.DEFAULT_FEED,
            "symbols": [TICKER], **overrides}


def spec(**overrides):
    base = {
        "base": asdict(AppleTraderConfig(ticker=TICKER)),
        "axes": [{"name": "buy_k", "values": [0.5, 0.7]}],
        "datasets": [dataset("d", TUNE_DAY), dataset("e", TEST_DAY)],
        "starting_cash": 10_000.0,
    }
    return {**base, **overrides}


class TestBaseConfiguration:
    """A job's `base` is a stored record, so it decodes like one.

    A job saved before a field existed has to keep describing the run it
    actually tuned -- re-opening it must not re-sign or re-run it under
    whatever the default has since become.
    """

    def test_overrides_land_on_top_of_the_base(self):
        config = tu.make_config(spec()["base"], {"buy_k": 0.55})
        assert config.buy_k == 0.55 and config.ticker == TICKER

    def test_a_field_the_job_predates_decodes_to_what_it_meant_then(self):
        base = {k: v for k, v in spec()["base"].items() if k != "breach_update"}
        assert tu.make_config(base, {}).breach_update == "off"
        assert tu.make_config(spec()["base"], {}).breach_update == (
            AppleTraderConfig().breach_update
        )

    def test_a_field_of_a_removed_strategy_is_dropped_rather_than_raising(self):
        config = tu.make_config({**spec()["base"], "reversal_threshold": 0.3}, {})
        assert config.ticker == TICKER

    def test_an_impossible_cell_still_raises_for_the_caller_to_mark(self):
        with pytest.raises(ValueError):
            tu.make_config(spec()["base"], {"buy_k": 0.1, "sell_k": 0.5})


class TestSweepVocabulary:
    """What the Simulate tab's per-setup sweep is allowed to vary.

    Shared with the Tuning tab's numeric axes on purpose -- one table saying
    what a setting is and what it may be, rather than two that drift the first
    time a range is widened.
    """

    def test_every_sweepable_field_is_a_real_config_field(self):
        names = {f.name for f in fields(AppleTraderConfig)}
        assert set(tu.SWEEPABLE) <= names

    def test_every_sweepable_field_has_a_range_or_a_set_of_options(self):
        for name in tu.SWEEPABLE:
            assert name in tu.TUNABLES or name in tu.CHOICES

    def test_the_two_vocabularies_do_not_overlap(self):
        assert not set(tu.TUNABLES) & set(tu.CHOICES)

    def test_housekeeping_the_signature_ignores_is_not_offered(self):
        """Varying it would queue several runs that Results shows as one row."""
        assert "flatten_before_close_min" in tu.TUNABLES
        assert "flatten_before_close_min" not in tu.SWEEPABLE

    def test_a_choices_options_are_all_configurations_the_agent_accepts(self):
        for name, choice in tu.CHOICES.items():
            for option in choice.options:
                # The legacy zone trigger always carried its length.
                extra = {"zone_min_bars": 20} if name == "take_trigger" else {}
                # Only a model judged on Next2h's entry can skip its buy level.
                if name == "next2h_only":
                    extra = {"model_key": "hilo_next"}
                assert getattr(AppleTraderConfig(**{name: option}, **extra), name) == option

    def test_every_option_has_a_label(self):
        for choice in tu.CHOICES.values():
            assert all(choice.labels.get(o) for o in choice.options)

    def test_a_number_is_labelled_by_its_format_and_a_rule_by_its_name(self):
        assert tu.value_label("buy_k", 0.5) == "0.50"
        assert tu.value_label("breach_update", "off") == tu.CHOICES[
            "breach_update"
        ].labels["off"]

    def test_an_unknown_field_falls_back_to_its_name_and_value(self):
        assert tu.sweep_label("nonsense") == "nonsense"
        assert tu.value_label("nonsense", 3) == "3"

    def test_a_grid_axis_may_be_a_number_or_a_rule(self):
        """Both vocabularies, numbers first -- the order both forms list them in."""
        assert tu.AXES == tuple(tu.TUNABLES) + tuple(tu.CHOICES)
        assert "breach_update" in tu.AXES

    def test_an_axis_is_titled_without_its_unit_or_its_sentence(self):
        """What a heatmap axis and a job label carry, next to their own values."""
        assert tu.axis_title("buy_k") == "Buy distance"
        assert tu.axis_title("breach_update") == "Forecast breach"
        assert tu.axis_title("nonsense") == "nonsense"

    def test_a_rule_ticks_as_its_own_key(self):
        """`extreme`, not the sentence -- the axis title already says what it is,
        and this is what `config_signature` writes it as."""
        assert tu.axis_tick("breach_update", "extreme") == "extreme"
        assert tu.axis_tick("buy_k", 0.5) == "0.50"


class TestCellCount:
    """The size guard runs before the grid exists, so it cannot build one."""

    def test_it_is_the_product_of_the_axes(self):
        axes = [{"name": "buy_k", "values": [1, 2, 3]},
                {"name": "sell_k", "values": [1, 2]}]
        assert tu.cell_count(axes) == len(tu.grid(axes)) == 6

    def test_no_axes_is_the_one_base_configuration(self):
        assert tu.cell_count([]) == len(tu.grid([])) == 1

    def test_a_grid_far_too_large_to_build_is_still_counted(self):
        axes = [{"name": f"a{i}", "values": list(range(10))} for i in range(7)]
        assert tu.cell_count(axes) == 10_000_000


class TestExpand:
    """One setup crossed with its axes: what actually gets queued."""

    def base(self, **kwargs) -> AppleTraderConfig:
        kwargs.setdefault("ticker", TICKER)
        return AppleTraderConfig(**kwargs)

    def test_no_axes_is_the_base_configuration_alone(self):
        base = self.base()
        configs, refused = tu.expand(base, [])
        assert configs == [base] and refused == []

    def test_one_axis_is_one_configuration_per_value(self):
        configs, _ = tu.expand(
            self.base(), [{"name": "buy_k", "values": [0.5, 0.6, 0.7]}]
        )
        assert [c.buy_k for c in configs] == [0.5, 0.6, 0.7]

    def test_two_axes_are_their_product(self):
        configs, _ = tu.expand(self.base(), [
            {"name": "buy_k", "values": [0.5, 0.7]},
            {"name": "breach_update", "values": ["off", "extreme"]},
        ])
        assert len(configs) == 4
        assert {(c.buy_k, c.breach_update) for c in configs} == {
            (0.5, "off"), (0.5, "extreme"), (0.7, "off"), (0.7, "extreme"),
        }

    def test_a_numeric_and_a_rule_axis_mix(self):
        configs, _ = tu.expand(self.base(), [
            {"name": "stop_gain_fraction", "values": [0.0, 0.2]},
            {"name": "take_trigger", "values": ["momentum"]},
        ])
        assert all(c.take_trigger == "momentum" for c in configs)
        assert sorted(c.stop_gain_fraction for c in configs) == [0.0, 0.2]

    def test_everything_the_axes_do_not_name_comes_from_the_base(self):
        base = self.base(position_pct=40.0, min_win_k=0.15)
        configs, _ = tu.expand(base, [{"name": "buy_k", "values": [0.5, 0.6]}])
        assert all(c.position_pct == 40.0 and c.min_win_k == 0.15 for c in configs)

    def test_a_cell_that_is_not_a_strategy_is_refused_with_its_reason(self):
        """Not dropped: a grid quietly one row short is worse than one that
        explains itself."""
        configs, refused = tu.expand(
            self.base(sell_k=0.25), [{"name": "buy_k", "values": [0.1, 0.5]}]
        )
        assert [c.buy_k for c in configs] == [0.5]
        assert len(refused) == 1
        overrides, reason = refused[0]
        assert overrides == {"buy_k": 0.1} and "must sit above the buy level" in reason

    def test_the_sell_above_the_fill_from_0_sets_both_sells_side_by_side(self):
        """Its 0 is the sell under H; above it the sell under H is not read,
        so a buy distance at or under it is a cell like any other there."""
        configs, refused = tu.expand(self.base(sell_k=0.25), [
            {"name": "buy_k", "values": [0.1, 0.5]},
            {"name": "sell_gain_k", "values": [0.0, 0.4]},
        ])
        assert [(c.buy_k, c.sell_gain_k) for c in configs] == [
            (0.1, 0.4), (0.5, 0.0), (0.5, 0.4)
        ]
        assert [overrides for overrides, _ in refused] == [{"buy_k": 0.1, "sell_gain_k": 0.0}]
        assert ",sell=H-0.25R," in tu.config_signature(configs[1])
        assert ",sell=E+0.4R," in tu.config_signature(configs[2])

    def test_a_sell_under_h_swept_above_the_fill_is_queued_once(self):
        configs, _ = tu.expand(
            self.base(sell_gain_k=0.4), [{"name": "sell_k", "values": [0.1, 0.2, 0.3]}]
        )
        assert len(configs) == 1

    def test_cells_that_sign_the_same_are_queued_once(self):
        """`take_fraction` is not in the signature while the momentum take is
        off, so varying it there is one configuration however many values."""
        configs, refused = tu.expand(
            self.base(momentum_confirmation_bars=0),
            [{"name": "take_fraction", "values": [0.3, 0.6, 1.0]}],
        )
        assert len(configs) == 1 and refused == []

    def test_the_collapse_is_visible_against_the_grid(self):
        axes = [{"name": "take_fraction", "values": [0.3, 0.6, 1.0]}]
        configs, refused = tu.expand(self.base(momentum_confirmation_bars=0), axes)
        assert tu.cell_count(axes) - len(configs) - len(refused) == 2

    def test_the_order_is_the_grids(self):
        axes = [
            {"name": "buy_k", "values": [0.5, 0.7]},
            {"name": "stop_gain_fraction", "values": [0.0, 0.2]},
        ]
        configs, _ = tu.expand(self.base(), axes)
        assert [(c.buy_k, c.stop_gain_fraction) for c in configs] == [
            (0.5, 0.0), (0.5, 0.2), (0.7, 0.0), (0.7, 0.2)
        ]

    def test_every_configuration_is_one_the_engine_would_accept(self):
        configs, _ = tu.expand(self.base(), [
            {"name": "buy_k", "values": tu.axis_values("buy_k", 0.3, 0.9, 0.1)},
            {"name": "take_trigger", "values": list(tu.CHOICES["take_trigger"].options)},
        ])
        assert configs and all(isinstance(c, AppleTraderConfig) for c in configs)
        assert len({tu.config_signature(c) for c in configs}) == len(configs)


class TestValidation:
    def test_a_sound_spec_passes(self):
        assert tu.validate(spec()) is None

    def test_at_most_five_parameters(self):
        axes = [
            {"name": n, "values": [0.5]}
            for n in ("buy_k", "sell_k", "stop_gain_fraction", "take_fraction", "momentum_drop",
                      "max_fall_k")
        ]
        assert "one to 5" in tu.validate(spec(axes=axes))
        assert tu.validate(spec(axes=axes[:5])) is None

    def test_the_same_parameter_twice_is_refused(self):
        axes = [{"name": "buy_k", "values": [0.5]}, {"name": "buy_k", "values": [0.7]}]
        assert "twice" in tu.validate(spec(axes=axes))

    def test_a_dataset_without_the_instrument_is_refused(self):
        other = dataset("f", symbols=["GOOGL"])
        assert "does not carry AAPL" in tu.validate(spec(datasets=[dataset(), other]))

    def test_at_least_one_dataset(self):
        assert "at least one dataset" in tu.validate(spec(datasets=[]))

    def test_the_same_dataset_twice_is_refused(self):
        """Cells are kept by dataset name: twice would be one sweep summed twice."""
        assert "twice" in tu.validate(spec(datasets=[dataset(), dataset()]))

    def test_a_rule_is_a_parameter_a_job_may_tune(self):
        """The levels under each forecast policy, which is the comparison the
        policies have never had: neither shipped level was swept under them."""
        axes = [{"name": "buy_k", "values": [0.5, 0.7]},
                {"name": "breach_update", "values": ["off", "extreme", "brownian"]}]
        assert tu.validate(spec(axes=axes)) is None
        assert len(tu.grid(axes)) == 6

    def test_a_rule_axis_with_nothing_ticked_is_refused(self):
        axes = [{"name": "breach_update", "values": []}]
        assert "no values to try" in tu.validate(spec(axes=axes))

    def test_an_option_that_is_not_one_is_refused(self):
        """A stored job outlives its rules. An option this build no longer has
        would quietly replay as the config's default and be filed under the
        name of a policy it never ran."""
        axes = [{"name": "breach_update", "values": ["extreme", "telepathy"]}]
        assert "telepathy" in tu.validate(spec(axes=axes))

    def test_too_many_cells_is_refused(self):
        axes = [{"name": "buy_k", "values": list(range(40))},
                {"name": "sell_k", "values": list(range(51))}]
        assert "more than the 2000" in tu.validate(spec(axes=axes))
        axes[1]["values"] = list(range(50))
        assert tu.validate(spec(axes=axes)) is None

    def test_the_replay_count_is_the_grid_and_the_baseline_on_every_dataset(self):
        assert tu.total_replays(spec()) == (2 + 1) * 2
        assert tu.total_replays(spec(datasets=[dataset()])) == 2 + 1


# --- the pick ---------------------------------------------------------------

AXES = [{"name": "buy_k", "values": [0.3, 0.5, 0.7]},
        {"name": "sell_k", "values": [0.1, 0.2, 0.3]}]


def cells_from(profits, traded=None):
    """A 3x3 grid of scored cells from a row-major list of profits."""
    out = []
    for i, overrides in enumerate(tu.grid(AXES)):
        if profits[i] is None:
            out.append({"overrides": overrides, "invalid": "sell_k must sit above"})
            continue
        out.append({"overrides": overrides, "profit": profits[i], "days": 10,
                    "days_traded": 10 if traded is None else traded[i]})
    return out


class TestPick:
    # A lone spike at (0.3, 0.1) against a broad profitable region around (0.7, 0.2).
    PROFITS = [900, -400, -400,
               -300, 300, 350,
               250, 400, 300]

    def test_max_takes_the_highest_cell(self):
        best = tu.pick_best(cells_from(self.PROFITS), AXES, rule=tu.PICK_MAX)
        assert best["overrides"] == {"buy_k": 0.3, "sell_k": 0.1}
        assert best["pick_score"] == 900

    def test_plateau_takes_the_cell_with_the_best_neighbourhood(self):
        """Not the spike: the corner of the profitable region, whose neighbourhood
        -- itself and the three cells around it that the grid has -- averages
        best. An edge cell averages over fewer neighbours, as `sweep_levels.py`'s
        clipped window does."""
        best = tu.pick_best(cells_from(self.PROFITS), AXES, rule=tu.PICK_PLATEAU)
        assert best["overrides"] == {"buy_k": 0.7, "sell_k": 0.3}
        assert best["pick_score"] == pytest.approx((300 + 350 + 400 + 300) / 4)

    def test_a_cell_that_rarely_trades_is_not_eligible(self):
        traded = [1] + [10] * 8
        best = tu.pick_best(cells_from(self.PROFITS, traded), AXES, min_traded_share=0.5)
        assert best["overrides"] != {"buy_k": 0.3, "sell_k": 0.1}

    def test_invalid_cells_are_never_picked_nor_counted_as_neighbours(self):
        profits = list(self.PROFITS)
        profits[0] = None
        best = tu.pick_best(cells_from(profits), AXES, rule=tu.PICK_PLATEAU)
        assert best["overrides"] == {"buy_k": 0.7, "sell_k": 0.3}
        # (0.5, 0.2) now averages over its seven scored neighbours, not eight.
        middle = tu.pick_best(
            [c for c in cells_from(profits) if c["overrides"] == {"buy_k": 0.5, "sell_k": 0.2}]
            + cells_from(profits), AXES, rule=tu.PICK_PLATEAU,
        )
        assert middle["overrides"] == {"buy_k": 0.7, "sell_k": 0.3}
        spike = tu.pick_best(cells_from(profits), AXES, rule=tu.PICK_MAX)
        assert spike["overrides"] == {"buy_k": 0.7, "sell_k": 0.2}

    def test_sharpe_takes_the_steadiest_profit_not_the_biggest(self):
        axes = [{"name": "buy_k", "values": [0.3, 0.5]}]
        spiky = with_daily(scored({"buy_k": 0.3}, 400.0), 900.0, -400.0, -100.0)
        steady = with_daily(scored({"buy_k": 0.5}, 300.0), 100.0, 120.0, 80.0)
        assert tu.pick_best([spiky, steady], axes)["overrides"] == {"buy_k": 0.3}
        best = tu.pick_best([spiky, steady], axes, rule=tu.PICK_SHARPE)
        assert best["overrides"] == {"buy_k": 0.5}
        assert best["pick_score"] == pytest.approx(tu.sharpe(steady), abs=1e-4)

    def test_a_cell_without_a_sharpe_ratio_cannot_be_the_sharpe_pick(self):
        """Nothing to rank it by: one that never moved, or kept no sessions."""
        axes = [{"name": "buy_k", "values": [0.3, 0.5, 0.7]}]
        flat = with_daily(scored({"buy_k": 0.3}, 0.0), 0.0, 0.0, 0.0)
        unkept = scored({"buy_k": 0.5}, 900.0)
        losing = with_daily(scored({"buy_k": 0.7}, -30.0), -20.0, 0.0, -10.0)
        best = tu.pick_best([flat, unkept, losing], axes, rule=tu.PICK_SHARPE)
        assert best["overrides"] == {"buy_k": 0.7}
        assert tu.pick_best([flat, unkept], axes, rule=tu.PICK_SHARPE) is None

    def test_the_sharpe_pick_still_has_to_trade_on_enough_days(self):
        axes = [{"name": "buy_k", "values": [0.3, 0.5]}]
        rare = with_daily(scored({"buy_k": 0.3}, 50.0, traded=1), 50.0, 0.0, 0.0)
        often = with_daily(scored({"buy_k": 0.5}, 10.0, traded=3), 30.0, -40.0, 20.0)
        assert tu.pick_best([rare, often], axes, rule=tu.PICK_SHARPE)["overrides"] == {
            "buy_k": 0.3,
        }
        best = tu.pick_best([rare, often], axes, rule=tu.PICK_SHARPE, min_traded_share=0.5)
        assert best["overrides"] == {"buy_k": 0.5}

    def test_win_rate_takes_the_most_winning_round_trips_ties_to_the_bigger_profit(self):
        axes = [{"name": "buy_k", "values": [0.3, 0.5, 0.7, 0.9]}]
        cells = [
            {**scored({"buy_k": 0.3}, 900.0), "round_trips": 4, "wins": 2},
            {**scored({"buy_k": 0.5}, 40.0), "round_trips": 2, "wins": 2},
            {**scored({"buy_k": 0.7}, 60.0), "round_trips": 3, "wins": 3},
            scored({"buy_k": 0.9}, 990.0),  # no round trips counted
        ]
        best = tu.pick_best(cells, axes, rule=tu.PICK_WIN_RATE)
        assert best["overrides"] == {"buy_k": 0.7}
        assert best["pick_score"] == 100.0
        assert tu.pick_best(cells[3:], axes, rule=tu.PICK_WIN_RATE) is None

    def test_the_win_rate_best_still_has_to_trade_on_enough_days(self):
        axes = [{"name": "buy_k", "values": [0.3, 0.5]}]
        rare = {**scored({"buy_k": 0.3}, 50.0, traded=1), "round_trips": 1, "wins": 1}
        often = {**scored({"buy_k": 0.5}, 10.0, traded=4), "round_trips": 4, "wins": 3}
        assert tu.pick_best([rare, often], axes, rule=tu.PICK_WIN_RATE)["overrides"] == {
            "buy_k": 0.3,
        }
        best = tu.pick_best([rare, often], axes, rule=tu.PICK_WIN_RATE, min_traded_share=0.5)
        assert best["overrides"] == {"buy_k": 0.5}

    def test_nothing_scored_is_no_pick(self):
        assert tu.pick_best(cells_from([None] * 9), AXES) is None

    def test_ties_go_to_the_first_cell(self):
        best = tu.pick_best(cells_from([5] * 9), AXES)
        assert best["overrides"] == {"buy_k": 0.3, "sell_k": 0.1}

    def test_a_rule_axis_has_no_neighbours(self):
        """A plateau is robustness to a small change in the same setting, and
        there is no such thing as a small change of forecast policy. So the
        neighbourhood is read within each rule: here the middle of the run of
        profitable cells under `off`, not a cell smeared across two policies.
        """
        axes = [{"name": "breach_update", "values": ["off", "extreme"]},
                {"name": "buy_k", "values": [0.3, 0.5, 0.7]}]
        profits = {
            ("off", 0.3): 300, ("off", 0.5): 320, ("off", 0.7): 310,
            ("extreme", 0.3): 900, ("extreme", 0.5): -500, ("extreme", 0.7): -500,
        }
        cells = [
            {"overrides": o, "profit": profits[(o["breach_update"], o["buy_k"])],
             "days": 10, "days_traded": 10}
            for o in tu.grid(axes)
        ]
        best = tu.pick_best(cells, axes, rule=tu.PICK_PLATEAU)
        assert best["overrides"] == {"breach_update": "off", "buy_k": 0.7}
        # Its neighbourhood is the `off` row alone -- itself and 0.5. Were the
        # two policies adjacent, every `off` cell would be averaged against the
        # losses under `extreme` and the 900 spike would have carried the pick.
        assert best["pick_score"] == pytest.approx((320 + 310) / 2)

    def test_a_numeric_axis_still_averages_across_both(self):
        """The change is only about rules: a grid of two numbers is unmoved."""
        best = tu.pick_best(cells_from(self.PROFITS), AXES, rule=tu.PICK_PLATEAU)
        assert best["pick_score"] == pytest.approx((300 + 350 + 400 + 300) / 4)

    def test_overlapping_days_are_named(self):
        assert tu.overlapping_days(["2026-06-15", "2026-06-16"], ["2026-06-16"]) == ["2026-06-16"]


class TestChronological:
    """Datasets are shown oldest first, whatever order they were added in."""

    SPEC = {"datasets": [
        {"name": "late", "days": ["2026-09-22", "2026-09-21"]},
        {"name": "b_early", "days": ["2026-09-14", "2026-09-18"]},
        {"name": "a_early", "days": ["2026-09-14", "2026-09-18"]},
        {"name": "early_short", "days": ["2026-09-14", "2026-09-15"]},
    ]}

    def test_by_first_session_then_last_then_name(self):
        assert tu.dataset_names(self.SPEC, by_date=True) == [
            "early_short", "a_early", "b_early", "late",
        ]

    def test_the_record_keeps_the_order_they_were_added_in(self):
        assert tu.dataset_names(self.SPEC) == ["late", "b_early", "a_early", "early_short"]
        tu.chronological(self.SPEC["datasets"])
        assert self.SPEC["datasets"][0]["name"] == "late"


# --- the sum over datasets --------------------------------------------------


def scored(overrides, profit, *, days=5, traded=5, worst=-10.0, best=20.0, run_id=None):
    cell = {"overrides": overrides, "profit": profit, "return_pct": profit / 100.0,
            "trades": traded, "sells": traded, "days": days, "days_traded": traded,
            "days_up": 1 if profit > 0 else 0, "days_down": 0 if profit > 0 else 1,
            "worst_day": worst, "best_day": best, "daily": {}, "no_forecast_days": [],
            "error": None}
    if run_id:
        cell["run_id"] = run_id
    return cell


def job_record(datasets: "dict[str, list[dict]]", axes=None, **spec_overrides) -> dict:
    """A job record over `{dataset name: cells}`, as the store keeps one."""
    axes = axes or [{"name": "buy_k", "values": [0.3, 0.5]}]
    return {
        "job_id": "j", "status": tu.FINISHED,
        "spec": {**spec(axes=axes, datasets=[dataset(n) for n in datasets]), **spec_overrides},
        "cells": {n: list(cells) for n, cells in datasets.items()},
        "baseline": {n: scored({}, 1.0) for n in datasets},
        "best": None,
    }


class TestSum:
    """The heatmap a job is picked on: every dataset's grid, added cell by cell."""

    def test_profits_returns_and_counts_add_and_the_extremes_are_kept(self):
        total = tu.combine({"buy_k": 0.3}, [
            scored({"buy_k": 0.3}, 300.0, worst=-50.0, best=90.0, traded=4),
            scored({"buy_k": 0.3}, -100.0, worst=-80.0, best=40.0, traded=2, run_id="r"),
        ])
        assert total["profit"] == 200.0 and total["return_pct"] == pytest.approx(2.0)
        assert (total["days"], total["days_traded"], total["trades"]) == (10, 6, 6)
        assert (total["worst_day"], total["best_day"]) == (-80.0, 90.0)
        assert (total["datasets"], total["datasets_up"], total["reused"]) == (2, 1, 1)
        assert tu.is_scored(total)

    def test_round_trips_and_wins_add_into_one_win_rate(self):
        total = tu.combine({"buy_k": 0.3}, [
            {**scored({"buy_k": 0.3}, 300.0), "round_trips": 3, "wins": 2},
            {**scored({"buy_k": 0.3}, -100.0), "round_trips": 1, "wins": 0},
        ])
        assert (total["round_trips"], total["wins"]) == (4, 2)
        assert tu.win_rate(total) == 50.0

    def test_a_dataset_scored_before_round_trips_leaves_the_sum_without_a_rate(self):
        """Not a rate over the other datasets' trades only."""
        total = tu.combine({"buy_k": 0.3}, [
            {**scored({"buy_k": 0.3}, 300.0), "round_trips": 3, "wins": 2},
            scored({"buy_k": 0.3}, -100.0),
        ])
        assert total["round_trips"] is None and tu.win_rate(total) is None

    def test_a_dataset_not_yet_swept_leaves_a_hole(self):
        """A partial total would read as a bad cell rather than an unfinished one."""
        assert tu.combine({"buy_k": 0.3}, [scored({"buy_k": 0.3}, 300.0), None]) is None

    def test_a_refused_cell_is_refused_in_the_sum(self):
        total = tu.combine({"sell_k": 0.9}, [{"overrides": {"sell_k": 0.9}, "invalid": "no"}, None])
        assert total == {"overrides": {"sell_k": 0.9}, "invalid": "no"}

    def test_an_errored_replay_leaves_the_sum_unscored(self):
        broken = {**scored({"buy_k": 0.3}, 0.0), "error": "boom"}
        total = tu.combine({"buy_k": 0.3}, [scored({"buy_k": 0.3}, 300.0), broken])
        assert total["error"] == "boom" and not tu.is_scored(total)

    def test_the_pick_is_the_best_total_not_the_best_week(self):
        """0.3 wins the first week by a mile and loses the second; 0.5 is
        steady and wins the sum."""
        record = job_record({
            "w1": [scored({"buy_k": 0.3}, 900.0), scored({"buy_k": 0.5}, 400.0)],
            "w2": [scored({"buy_k": 0.3}, -700.0), scored({"buy_k": 0.5}, 350.0)],
        })
        tu.refresh_pick(record)
        assert record["best"]["overrides"] == {"buy_k": 0.5}
        assert record["best"]["profit"] == 750.0
        assert tu.pick_cell(record, "w2")["profit"] == 350.0
        assert tu.summed_baseline(record)["profit"] == 2.0

    def test_missing_replays_count_every_dataset(self):
        record = job_record({"w1": [scored({"buy_k": 0.3}, 1.0)], "w2": []})
        record["baseline"]["w2"] = None
        assert tu.missing_replays(record) == 1 + 3


def with_daily(cell: dict, *profits: float) -> dict:
    """`cell` with one session a profit, from the first of its week."""
    days = [(TUNE_DAY + timedelta(days=i)).isoformat() for i in range(len(profits))]
    return {**cell, "days": len(profits), "daily": dict(zip(days, profits))}


class TestHeadline:
    """The numbers in a job's name (2026-12-12): what the results under it
    open on, over every dataset swept so far."""

    def job(self) -> dict:
        """0.3 makes the most, all on one session; 0.5 is the steady one."""
        return job_record({
            "w1": [with_daily(scored({"buy_k": 0.3}, 900.0), 900.0, 0.0),
                   with_daily(scored({"buy_k": 0.5}, 210.0), 100.0, 110.0)],
        })

    def test_the_best_profit_and_the_best_sharpe_need_not_be_one(self):
        read = tu.headline(self.job())
        assert read["profit"]["overrides"] == {"buy_k": 0.3}
        assert tu.daily_profit(read["profit"]) == pytest.approx(450.0)
        assert read["sharpe"]["overrides"] == {"buy_k": 0.5}
        assert (read["swept"], read["combos"]) == (2, 2)

    def test_it_is_what_the_options_table_lists(self):
        """Its best rows (`bests`), on the job as it is read: some sessions sat
        out, the minimum share of days traded kept."""
        record = self.job()
        out = {TUNE_DAY.isoformat()}
        for days in (set(), out):
            found = tu.bests(tu.without_days(record, days))
            read = tu.headline(record, days)
            assert read["profit"] == found["profit"] and read["sharpe"] == found["sharpe"]
        # 0.3 made its money on the session left out.
        assert tu.headline(record, out)["profit"]["overrides"] == {"buy_k": 0.5}
        assert tu.daily_profit(tu.headline(record, out)["profit"]) == pytest.approx(55.0)
        rare = job_record(
            {"w1": [scored({"buy_k": 0.3}, 900.0, traded=1), scored({"buy_k": 0.5}, 100.0)]},
            min_traded_share=0.5,
        )
        assert tu.headline(rare)["profit"]["overrides"] == {"buy_k": 0.5}

    def test_a_dataset_added_moves_it_as_it_is_swept(self):
        record = self.job()
        record["spec"]["datasets"].append({**record["spec"]["datasets"][0], "name": "w2"})
        record["cells"]["w2"] = []
        assert tu.headline(record) == {"profit": None, "sharpe": None, "swept": 0, "combos": 2}
        # One combination in: the only one with a sum, so the best of one.
        record["cells"]["w2"] = [with_daily(scored({"buy_k": 0.5}, 10.0), 0.0, 10.0)]
        read = tu.headline(record)
        assert read["profit"]["overrides"] == {"buy_k": 0.5} and read["swept"] == 1
        assert tu.daily_profit(read["profit"]) == pytest.approx(55.0)
        record["cells"]["w2"].insert(
            0, with_daily(scored({"buy_k": 0.3}, -1000.0), -1000.0, 0.0)
        )
        read = tu.headline(record)
        assert read["profit"]["overrides"] == {"buy_k": 0.5} and read["swept"] == 2

    def test_holes_refusals_and_errors_are_not_a_best(self):
        broken = {**scored({"buy_k": 0.5}, 5000.0), "error": "boom"}
        read = tu.headline(job_record({"w1": [scored({"buy_k": 0.3}, -50.0), broken]}))
        assert tu.daily_profit(read["profit"]) == pytest.approx(-10.0)
        refused = {"overrides": {"buy_k": 0.3}, "invalid": "no"}
        read = tu.headline(job_record({"w1": [refused, broken]}))
        assert read["profit"] is None and read["sharpe"] is None


class TestSessionStats:
    """What a heatmap square shows: the profit a session and how much the
    sessions' profits spread."""

    def test_a_cells_spread_is_over_its_own_sessions(self):
        cell = with_daily(scored({"buy_k": 0.3}, 300.0), 100.0, -50.0, 250.0)
        assert tu.session_profits(cell) == [100.0, -50.0, 250.0]
        assert tu.session_std(cell) == pytest.approx(150.0)
        [stats] = tu.with_session_stats([cell])
        assert stats["per_session"] == pytest.approx(100.0)
        assert stats["session_std"] == pytest.approx(150.0)

    def test_the_sharpe_ratio_is_the_annualized_profit_over_its_spread(self):
        cell = with_daily(scored({"buy_k": 0.3}, 300.0), 100.0, -50.0, 250.0)
        assert tu.sharpe(cell) == pytest.approx(100.0 / 150.0 * 252 ** 0.5)
        assert tu.sharpe(with_daily(scored({}, 0.0), 0.0, 0.0)) is None  # never moved
        assert tu.sharpe(scored({}, 10.0)) is None  # kept no sessions
        assert tu.sharpe_ratio(None, 5.0) is None

    def test_no_spread_without_two_sessions_kept(self):
        assert tu.session_std(with_daily(scored({}, 10.0), 10.0)) is None
        assert tu.session_std(scored({}, 10.0)) is None  # kept no `daily`
        refused = {"overrides": {}, "invalid": "no"}
        assert tu.with_session_stats([refused]) == [refused]

    def test_a_sums_spread_is_over_every_datasets_sessions(self):
        total = tu.combine({"buy_k": 0.3}, [
            with_daily(scored({"buy_k": 0.3}, 100.0), 100.0, 0.0),
            with_daily(scored({"buy_k": 0.3}, -100.0), -40.0, -60.0),
        ])
        assert sorted(total["session_profits"]) == [-60.0, -40.0, 0.0, 100.0]
        assert tu.daily_profit(total) == pytest.approx(0.0)
        assert tu.session_std(total) == pytest.approx(
            (sum(x * x for x in (100.0, 0.0, -40.0, -60.0)) / 3) ** 0.5
        )

    def test_a_sum_with_a_dataset_that_kept_no_sessions_has_no_spread(self):
        total = tu.combine({"buy_k": 0.3}, [
            with_daily(scored({"buy_k": 0.3}, 100.0), 100.0, 0.0),
            scored({"buy_k": 0.3}, -100.0),
        ])
        assert total["session_profits"] is None and tu.session_std(total) is None

    def test_an_average_square_averages_the_spreads(self):
        cells = tu.with_session_stats([
            with_daily(scored({"buy_k": 0.3, "sell_k": 0.1, "take_fraction": take}, 0.0), *daily)
            for take, daily in ((0.5, (10.0, -10.0)), (0.75, (30.0, -30.0)), (1.0, (0.0, 0.0)))
        ])
        axes = [{"name": "buy_k", "values": [0.3]}, {"name": "sell_k", "values": [0.1]},
                AXES3[2]]
        [square] = tu.slice_cells(cells, axes, tu.SLICE_MEAN, "per_session")
        assert square["session_std"] == pytest.approx(
            (2 ** 0.5 * 10 + 2 ** 0.5 * 30 + 0) / 3, abs=0.005
        )
        assert square["per_session"] == 0.0 and square["profit"] == 0.0


# --- a third axis -----------------------------------------------------------


AXES3 = [{"name": "buy_k", "values": [0.3, 0.5]},
         {"name": "sell_k", "values": [0.1, 0.2]},
         {"name": "take_fraction", "values": [0.5, 0.75, 1.0]}]


def cells3(profits: dict) -> "list[dict]":
    """A 2x2x3 grid from {(buy, sell, take): profit}; None is a refused cell."""
    out = []
    for overrides in tu.grid(AXES3):
        profit = profits[tuple(overrides.values())]
        if profit is None:
            out.append({"overrides": overrides, "invalid": "refused"})
        else:
            out.append(scored(overrides, profit, traded=profit % 5))
    return out


class TestThirdAxis:
    """A three-axis grid drawn as a heatmap of its first two: one value of the
    third at a time, or the third collapsed to each square's best or average."""

    PROFITS = {
        (0.3, 0.1, 0.5): 100, (0.3, 0.1, 0.75): 400, (0.3, 0.1, 1.0): 100,
        (0.3, 0.2, 0.5): -60, (0.3, 0.2, 0.75): -30, (0.3, 0.2, 1.0): -90,
        (0.5, 0.1, 0.5): 50, (0.5, 0.1, 0.75): 50, (0.5, 0.1, 1.0): 20,
        (0.5, 0.2, 0.5): None, (0.5, 0.2, 0.75): 70, (0.5, 0.2, 1.0): 10,
    }

    def by_square(self, view, cells=None) -> dict:
        out = tu.slice_cells(cells or cells3(self.PROFITS), AXES3, view)
        return {(c["overrides"]["buy_k"], c["overrides"]["sell_k"]): c for c in out}

    def test_a_slice_is_the_grid_at_one_value_of_the_third(self):
        found = self.by_square(1)
        assert {k: c["profit"] for k, c in found.items()} == {
            (0.3, 0.1): 400, (0.3, 0.2): -30, (0.5, 0.1): 50, (0.5, 0.2): 70,
        }
        # Only the first two axes are left, so it draws as any two-axis grid.
        assert all(set(c["overrides"]) == {"buy_k", "sell_k"} for c in found.values())

    def test_a_refused_cell_stays_refused_on_its_slice(self):
        assert "invalid" in self.by_square(0)[(0.5, 0.2)]

    def test_best_takes_each_squares_best_value_and_names_it(self):
        found = self.by_square(tu.SLICE_PROFIT)
        assert {k: c["profit"] for k, c in found.items()} == {
            (0.3, 0.1): 400, (0.3, 0.2): -30, (0.5, 0.1): 50, (0.5, 0.2): 70,
        }
        assert found[(0.3, 0.1)]["best_of"] == {
            "values": {"take_fraction": 0.75}, "by": {"take_fraction": tu.SLICE_PROFIT},
            "count": 3,
        }
        # The winning cell as it is, not a re-scored one.
        assert found[(0.3, 0.1)]["days_traded"] == 400 % 5

    def test_best_ties_go_to_the_earlier_value(self):
        assert self.by_square(tu.SLICE_PROFIT)[(0.5, 0.1)]["best_of"]["values"] == {
            "take_fraction": 0.5,
        }

    def test_best_skips_a_refused_value(self):
        assert self.by_square(tu.SLICE_PROFIT)[(0.5, 0.2)]["best_of"]["count"] == 2

    def test_the_average_is_over_every_value_the_configuration_accepts(self):
        found = self.by_square(tu.SLICE_MEAN)
        assert found[(0.3, 0.1)]["profit"] == pytest.approx(200.0)
        assert found[(0.3, 0.1)]["return_pct"] == pytest.approx(2.0)
        assert found[(0.3, 0.1)]["mean_of"] == {
            "names": ["take_fraction"], "count": 3, "of": 3, "low": 100.0, "high": 400.0,
        }
        # The refused value is left out, not counted as zero.
        assert found[(0.5, 0.2)]["profit"] == pytest.approx(40.0)
        assert (found[(0.5, 0.2)]["mean_of"]["count"], found[(0.5, 0.2)]["mean_of"]["of"]) == (2, 3)
        assert all(tu.is_scored(c) for c in found.values())

    def test_a_square_collapses_only_once_every_value_is_in(self):
        """The best or the average of the values swept so far would read as a
        finished square."""
        cells = [c for c in cells3(self.PROFITS)
                 if c["overrides"] != {"buy_k": 0.3, "sell_k": 0.1, "take_fraction": 1.0}]
        for view in (tu.SLICE_PROFIT, tu.SLICE_MEAN):
            found = self.by_square(view, cells)
            assert (0.3, 0.1) not in found and len(found) == 3
        # A slice that does not need the missing cell is unaffected.
        assert (0.3, 0.1) in self.by_square(0, cells)

    def test_a_square_with_every_value_refused_is_refused(self):
        profits = {**self.PROFITS, (0.5, 0.2, 0.75): None, (0.5, 0.2, 1.0): None}
        for view in (tu.SLICE_PROFIT, tu.SLICE_MEAN):
            found = self.by_square(view, cells3(profits))
            assert found[(0.5, 0.2)] == {"overrides": {"buy_k": 0.5, "sell_k": 0.2},
                                         "invalid": "refused"}

    def test_an_errored_square_with_nothing_scored_is_errored(self):
        cells = cells3({**self.PROFITS, (0.5, 0.2, 0.75): None, (0.5, 0.2, 1.0): 0})
        for cell in cells:
            if cell["overrides"] == {"buy_k": 0.5, "sell_k": 0.2, "take_fraction": 1.0}:
                cell["error"] = "boom"
        found = self.by_square(tu.SLICE_MEAN, cells)
        assert found[(0.5, 0.2)]["error"] == "boom" and not tu.is_scored(found[(0.5, 0.2)])

    def test_a_grid_of_two_axes_is_returned_as_it_is(self):
        cells = cells_from(TestPick.PROFITS)
        assert tu.slice_cells(cells, AXES, tu.SLICE_PROFIT) == cells

    def test_the_sum_slices_like_any_grid(self):
        """Best profit on the sum is each square's best *total*, which need not
        be either dataset's own best."""
        w1 = cells3(self.PROFITS)
        w2 = [
            {**c, "profit": -c["profit"] + (500 if c["overrides"]["take_fraction"] == 1.0 else 0)}
            if tu.is_scored(c) else c
            for c in cells3(self.PROFITS)
        ]
        record = job_record({"w1": w1, "w2": w2}, axes=AXES3)
        found = {
            (c["overrides"]["buy_k"], c["overrides"]["sell_k"]): c
            for c in tu.slice_cells(tu.summed_cells(record), AXES3, tu.SLICE_PROFIT)
        }
        assert found[(0.3, 0.1)]["best_of"]["values"] == {"take_fraction": 1.0}
        assert found[(0.3, 0.1)]["profit"] == 500.0
        assert found[(0.3, 0.1)]["datasets"] == 2

    def test_the_pick_reads_a_plateau_along_all_three_axes(self):
        """On a 2x2 every square neighbours every other, so the plateau is
        decided along the third axis: take 0.5's neighbourhood (itself and
        0.75, the refused cell left out) averages best, and the first of its
        cells in grid order takes the tie -- not the 400 spike at 0.75."""
        best = tu.pick_best(cells3(self.PROFITS), AXES3, rule=tu.PICK_PLATEAU)
        assert best["overrides"] == {"buy_k": 0.3, "sell_k": 0.1, "take_fraction": 0.5}
        assert best["pick_score"] == pytest.approx((100 - 60 + 50 + 400 - 30 + 50 + 70) / 7)
        assert tu.pick_best(cells3(self.PROFITS), AXES3)["profit"] == 400


def rated(overrides: dict, *profits: float, wins: "int | None" = None, trips: int = 10) -> dict:
    """A cell with one session a profit and, unless `wins` is None, that many
    winning round trips of `trips`."""
    cell = with_daily(scored(overrides, sum(profits)), *profits)
    return cell if wins is None else {**cell, "round_trips": trips, "wins": wins}


class TestNamedBests:
    """Each square at its best Sharpe ratio, profit or win rate over the
    collapsed parameter (2026-12-12), one switch entry each."""

    AXES = [{"name": "buy_k", "values": [0.3]}, {"name": "sell_k", "values": [0.1]}, AXES3[2]]
    # Two takes by two stops in the one square.
    TWO_BY_TWO = [*AXES[:2], {"name": "take_fraction", "values": [0.5, 1.0]},
                  {"name": "stop_gain_fraction", "values": [0.0, 0.2]}]

    def at(self, take: float, stop: "float | None" = None) -> dict:
        found = {"buy_k": 0.3, "sell_k": 0.1, "take_fraction": take}
        return found if stop is None else {**found, "stop_gain_fraction": stop}

    def cells(self) -> "list[dict]":
        """The most profit at take 0.5, the steadiest at 0.75, the most
        winning round trips at 1.0."""
        return tu.with_session_stats([
            rated(self.at(0.5), 300.0, -100.0, wins=5),
            rated(self.at(0.75), 50.0, 40.0, wins=6),
            rated(self.at(1.0), 30.0, -10.0, wins=9),
        ])

    def square(self, view, cells=None, axes=None) -> dict:
        [cell] = tu.slice_cells(cells or self.cells(), axes or self.AXES, view, "per_session")
        return cell

    def test_each_best_is_the_cell_best_at_it_as_it_is(self):
        for view, take, total in ((tu.SLICE_PROFIT, 0.5, 200.0), (tu.SLICE_SHARPE, 0.75, 90.0),
                                  (tu.SLICE_WIN_RATE, 1.0, 20.0)):
            square = self.square(view)
            assert square["best_of"] == {
                "values": {"take_fraction": take}, "by": {"take_fraction": view}, "count": 3,
            }
            assert square["profit"] == total

    def test_a_square_of_the_whole_grids_best_is_at_that_bests_value(self):
        """The outlined best Sharpe ratio sits on its own square's number."""
        for view, rule in ((tu.SLICE_PROFIT, tu.PICK_MAX), (tu.SLICE_SHARPE, tu.PICK_SHARPE),
                           (tu.SLICE_WIN_RATE, tu.PICK_WIN_RATE)):
            best = tu.pick_best(self.cells(), self.AXES, rule=rule)
            assert self.square(view)["best_of"]["values"] == {
                "take_fraction": best["overrides"]["take_fraction"],
            }

    def test_a_win_rate_tie_goes_to_the_bigger_profit(self):
        cells = tu.with_session_stats([
            rated(self.at(0.5), 10.0, 5.0, wins=9), rated(self.at(0.75), 50.0, 40.0, wins=9),
            rated(self.at(1.0), 30.0, -10.0, wins=9),
        ])
        assert self.square(tu.SLICE_WIN_RATE, cells)["best_of"]["values"] == {
            "take_fraction": 0.75,
        }

    def test_a_value_without_the_number_loses_to_any_with_one(self):
        """Take 0.5 never traded: no Sharpe ratio, no win rate, and more
        profit than the two that lost."""
        cells = tu.with_session_stats([
            rated(self.at(0.5), 0.0, 0.0, wins=0, trips=0),
            rated(self.at(0.75), -50.0, 10.0, wins=2), rated(self.at(1.0), -90.0, 10.0, wins=1),
        ])
        for view in (tu.SLICE_SHARPE, tu.SLICE_WIN_RATE):
            assert self.square(view, cells)["best_of"]["values"] == {"take_fraction": 0.75}
        assert self.square(tu.SLICE_PROFIT, cells)["best_of"]["values"] == {"take_fraction": 0.5}

    def test_a_square_without_the_number_at_any_value_goes_by_profit_and_says_so(self):
        cells = tu.with_session_stats(
            [rated(self.at(take), 0.0, 0.0, wins=0, trips=0) for take in (0.5, 0.75, 1.0)]
        )
        for view in (tu.SLICE_SHARPE, tu.SLICE_WIN_RATE):
            assert self.square(view, cells)["best_of"]["by"] == {"take_fraction": tu.SLICE_PROFIT}

    def test_two_different_bests_are_settled_from_the_last(self):
        """Best Sharpe over the takes, best profit over the stops: the stop
        with the most profit at each take (0.0 at 0.5, 0.2 at 1.0), then the
        steadier of those two -- not the steadiest of the four, 0.5 at 0.2."""
        axes = self.TWO_BY_TWO
        cells = tu.with_session_stats([
            rated(self.at(0.5, 0.0), 300.0, -100.0), rated(self.at(0.5, 0.2), 50.0, 49.0),
            rated(self.at(1.0, 0.0), 10.0, -10.0), rated(self.at(1.0, 0.2), 60.0, 20.0),
        ])
        square = self.square([tu.SLICE_SHARPE, tu.SLICE_PROFIT], cells, axes)
        assert square["best_of"] == {
            "values": {"take_fraction": 1.0, "stop_gain_fraction": 0.2},
            "by": {"take_fraction": tu.SLICE_SHARPE, "stop_gain_fraction": tu.SLICE_PROFIT},
            "count": 4,
        }
        # On the same best, it is the best of all four.
        square = self.square([tu.SLICE_SHARPE, tu.SLICE_SHARPE], cells, axes)
        assert square["best_of"]["values"] == {"take_fraction": 0.5, "stop_gain_fraction": 0.2}

    def test_a_best_among_averages_goes_by_the_averages_own_number(self):
        axes = self.TWO_BY_TWO
        cells = tu.with_session_stats([
            # 2 of 2 and 1 of 8: 3 of 10 together, not the 56% their rates average.
            rated(self.at(0.5, 0.0), 300.0, -100.0, wins=2, trips=2),
            rated(self.at(0.5, 0.2), 300.0, -100.0, wins=1, trips=8),
            rated(self.at(1.0, 0.0), 30.0, 20.0, wins=4), rated(self.at(1.0, 0.2), 30.0, 20.0, wins=4),
        ])
        won = self.square([tu.SLICE_WIN_RATE, tu.SLICE_MEAN], cells, axes)
        assert won["best_of"]["values"] == {"take_fraction": 1.0}
        assert tu.win_rate(won) == 40.0
        steady = self.square([tu.SLICE_SHARPE, tu.SLICE_MEAN], cells, axes)
        assert steady["best_of"]["values"] == {"take_fraction": 1.0}
        most = self.square([tu.SLICE_PROFIT, tu.SLICE_MEAN], cells, axes)
        assert most["best_of"]["values"] == {"take_fraction": 0.5}

    def test_the_title_and_the_hover_name_the_best(self):
        from ml_lab import app as ml_app

        take = ml_app._tuning_param_label("take_fraction")
        for view, title, line in (
            (tu.SLICE_SHARPE, "best Sharpe", f"Best Sharpe at {take} 0.75 (of 3 values)"),
            (tu.SLICE_PROFIT, "best profit", f"Best profit at {take} 0.50 (of 3 values)"),
            (tu.SLICE_WIN_RATE, "best win rate", f"Best win rate (90%) at {take} 1.00 (of 3 values)"),
        ):
            fig = ml_app._tuning_view_heatmap(self.cells(), self.AXES, {}, "t", view)
            assert fig.layout.title.text == f"t · {take} at {title}"
            [heatmap] = [t for t in fig.data if t.type == "heatmap"]
            assert heatmap.customdata[0][0][2] == line

    def test_the_hover_names_two_different_bests_apart(self):
        from ml_lab import app as ml_app

        take, stop = map(ml_app._tuning_param_label, ("take_fraction", "stop_gain_fraction"))
        cell = {**self.cells()[0], "best_of": {
            "values": {"take_fraction": 1.0, "stop_gain_fraction": 0.2}, "count": 4,
            "by": {"take_fraction": tu.SLICE_SHARPE, "stop_gain_fraction": tu.SLICE_PROFIT},
        }}
        assert ml_app._tuning_hover_data(cell)[2] == (
            f"Best Sharpe at {take} 1.00 · best profit at {stop} 0.20 (of 4 combinations)"
        )


def _view_app(axes) -> None:
    import streamlit as st

    from ml_lab import app as ml_app

    st.session_state["view"] = ml_app._tuning_view_picker(
        axes, {}, key="v", current=st.session_state.get("current")
    )


class TestViewSwitch:
    """What the switch of a parameter past the second offers."""

    BESTS = ["Best Sharpe", "Best profit", "Best win rate"]

    def app(self, current: "dict | None"):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_view_app, args=(AXES3,), default_timeout=30)
        app.session_state["current"] = current
        app.run()
        assert not app.exception, app.exception
        return app

    def offered(self, app) -> "list[str]":
        [switch] = app.segmented_control
        return list(switch.options)

    def test_it_offers_the_values_the_bests_the_current_pick_and_the_average(self):
        app = self.app({"take_fraction": 0.75})
        ticks = [tu.axis_tick("take_fraction", v) for v in (0.5, 0.75, 1.0)]
        assert self.offered(app) == [*ticks, *self.BESTS, "Current pick", "Average"]

    def test_the_current_pick_is_the_current_configurations_value_and_follows_it(self):
        app = self.app({"take_fraction": 0.75})
        app.segmented_control[0].set_value("current").run()
        assert app.session_state["view"] == [1]
        app.session_state["current"] = {"take_fraction": 1.0}
        app.run()
        assert app.session_state["view"] == [2]

    def test_a_best_is_handed_on_as_it_is(self):
        app = self.app({"take_fraction": 0.75})
        app.segmented_control[0].set_value(tu.SLICE_SHARPE).run()
        assert app.session_state["view"] == [tu.SLICE_SHARPE]

    def test_a_value_that_was_not_swept_is_no_current_pick(self):
        for current in (None, {"take_fraction": 0.6}):
            assert self.offered(self.app(current))[3:] == [*self.BESTS, "Average"]

    def test_a_current_configuration_moving_off_the_axis_puts_the_switch_back(self):
        app = self.app({"take_fraction": 0.75})
        app.segmented_control[0].set_value("current").run()
        app.session_state["current"] = {"take_fraction": 0.6}
        app.run()
        assert not app.exception, app.exception
        assert app.session_state["view"] == [0] and app.segmented_control[0].value == 0


# --- a fourth axis ----------------------------------------------------------


AXES4 = [{"name": "buy_k", "values": [0.3, 0.5]},
         {"name": "sell_k", "values": [0.1]},
         {"name": "take_fraction", "values": [0.5, 1.0]},
         {"name": "stop_gain_fraction", "values": [0.0, 0.2]}]


def cells4(profits: dict) -> "list[dict]":
    """A 2x1x2x2 grid from {(buy, take, stop): profit}; None is a refused cell."""
    out = []
    for overrides in tu.grid(AXES4):
        o = overrides
        profit = profits[(o["buy_k"], o["take_fraction"], o["stop_gain_fraction"])]
        if profit is None:
            out.append({"overrides": overrides, "invalid": "refused"})
        else:
            out.append(scored(overrides, profit))
    return out


class TestFourthAxis:
    """A four-axis grid drawn as a heatmap of its first two, the third and the
    fourth each held at a value or collapsed the way a third is alone."""

    PROFITS = {
        # At buy 0.3, take 1.0 has the spike (300) but take 0.5 the better
        # average over the stops (80 vs 50).
        (0.3, 0.5, 0.0): 100, (0.3, 0.5, 0.2): 60,
        (0.3, 1.0, 0.0): 300, (0.3, 1.0, 0.2): -200,
        (0.5, 0.5, 0.0): 10, (0.5, 0.5, 0.2): None,
        (0.5, 1.0, 0.0): 30, (0.5, 1.0, 0.2): 20,
    }

    def by_buy(self, views, cells=None) -> dict:
        out = tu.slice_cells(cells or cells4(self.PROFITS), AXES4, views)
        assert all(set(c["overrides"]) == {"buy_k", "sell_k"} for c in out)
        return {c["overrides"]["buy_k"]: c for c in out}

    def test_a_view_per_axis_past_the_second(self):
        assert tu.slice_views(1, AXES3) == [1]
        assert tu.slice_views([0, tu.SLICE_PROFIT], AXES4) == [0, tu.SLICE_PROFIT]
        with pytest.raises(ValueError):
            tu.slice_views(1, AXES4)

    def test_both_held_is_the_grid_at_those_values(self):
        assert {b: c["profit"] for b, c in self.by_buy([1, 0]).items()} == {0.3: 300, 0.5: 30}
        assert "invalid" in self.by_buy([0, 1])[0.5]

    def test_both_best_is_the_best_of_every_combination(self):
        found = self.by_buy([tu.SLICE_PROFIT, tu.SLICE_PROFIT])
        assert found[0.3]["profit"] == 300
        assert found[0.3]["best_of"] == {
            "values": {"take_fraction": 1.0, "stop_gain_fraction": 0.0},
            "by": {"take_fraction": tu.SLICE_PROFIT, "stop_gain_fraction": tu.SLICE_PROFIT},
            "count": 4,
        }
        assert found[0.5]["best_of"]["count"] == 3  # the refused one left out

    def test_both_averaged_is_the_average_of_every_accepted_combination(self):
        found = self.by_buy([tu.SLICE_MEAN, tu.SLICE_MEAN])
        assert found[0.3]["profit"] == pytest.approx(65.0)
        assert found[0.5]["profit"] == pytest.approx(20.0)
        assert found[0.5]["mean_of"] == {
            "names": ["take_fraction", "stop_gain_fraction"], "count": 3, "of": 4,
            "low": 10.0, "high": 30.0,
        }

    def test_best_of_one_and_average_of_the_other_averages_first(self):
        """The take whose average over the stops is highest (0.5: 80) -- not
        the average of each stop's best take (300 and 60: 180), which is no
        one setting."""
        found = self.by_buy([tu.SLICE_PROFIT, tu.SLICE_MEAN])
        assert found[0.3]["profit"] == pytest.approx(80.0)
        assert found[0.3]["best_of"] == {
            "values": {"take_fraction": 0.5}, "by": {"take_fraction": tu.SLICE_PROFIT}, "count": 2,
        }
        assert found[0.3]["mean_of"]["names"] == ["stop_gain_fraction"]
        # The other way round: the stop whose average over the takes is highest.
        found = self.by_buy([tu.SLICE_MEAN, tu.SLICE_PROFIT])
        assert found[0.3]["profit"] == pytest.approx(200.0)
        assert found[0.3]["best_of"]["values"] == {"stop_gain_fraction": 0.0}
        # A refused part is left out of its own average only.
        assert found[0.5]["profit"] == pytest.approx(20.0)

    def test_one_held_and_one_collapsed(self):
        found = self.by_buy([0, tu.SLICE_PROFIT])
        assert found[0.3]["profit"] == 100
        assert found[0.3]["best_of"]["values"] == {"stop_gain_fraction": 0.0}
        assert self.by_buy([1, tu.SLICE_MEAN])[0.3]["profit"] == pytest.approx(50.0)

    def test_a_square_collapses_only_once_every_combination_it_needs_is_in(self):
        cells = [c for c in cells4(self.PROFITS)
                 if c["overrides"] != {"buy_k": 0.3, "sell_k": 0.1,
                                       "take_fraction": 1.0, "stop_gain_fraction": 0.2}]
        for views in ([tu.SLICE_PROFIT, tu.SLICE_PROFIT], [tu.SLICE_MEAN, tu.SLICE_PROFIT],
                      [1, tu.SLICE_MEAN]):
            assert set(self.by_buy(views, cells)) == {0.5}
        # Views that never need the missing cell are unaffected.
        assert set(self.by_buy([0, tu.SLICE_PROFIT], cells)) == {0.3, 0.5}

    def test_the_pick_reads_a_plateau_along_all_four_axes(self):
        """Every cell of a 2x1x2x2 neighbours every other, so every plateau is
        the average of all seven scored cells and the first in grid order wins."""
        best = tu.pick_best(cells4(self.PROFITS), AXES4, rule=tu.PICK_PLATEAU)
        assert best["overrides"] == {
            "buy_k": 0.3, "sell_k": 0.1, "take_fraction": 0.5, "stop_gain_fraction": 0.0,
        }
        assert best["pick_score"] == pytest.approx(320 / 7, abs=1e-4)
        assert tu.pick_best(cells4(self.PROFITS), AXES4)["profit"] == 300

    def test_a_click_names_the_held_values_and_the_ones_it_won_at(self):
        from ml_lab import app as ml_app

        def clicked(views) -> "dict | None":
            fig = ml_app._tuning_view_heatmap(
                cells4(self.PROFITS), AXES4, {}, "t", views, clickable=True
            )
            return clicked_configs(fig)[(tu.axis_tick("sell_k", 0.1), tu.axis_tick("buy_k", 0.3))]

        assert clicked([1, tu.SLICE_PROFIT]) == {
            "buy_k": 0.3, "sell_k": 0.1, "take_fraction": 1.0, "stop_gain_fraction": 0.0,
        }
        assert clicked([tu.SLICE_PROFIT, tu.SLICE_PROFIT]) == {
            "buy_k": 0.3, "sell_k": 0.1, "take_fraction": 1.0, "stop_gain_fraction": 0.0,
        }
        fig = ml_app._tuning_view_heatmap(
            cells4(self.PROFITS), AXES4, {}, "t", [tu.SLICE_PROFIT, tu.SLICE_MEAN], clickable=True
        )
        assert [t.type for t in fig.data] == ["heatmap"]

    def test_a_mark_is_outlined_on_every_view_and_names_a_value_it_is_not_on(self):
        """A best at another value of a held axis still gets its frame, at
        its place on the first two axes, its legend naming where it is."""
        from ml_lab import app as ml_app

        best = {"buy_k": 0.3, "sell_k": 0.1, "take_fraction": 1.0, "stop_gain_fraction": 0.2}
        take = ml_app._tuning_param_label("take_fraction")
        stop = ml_app._tuning_param_label("stop_gain_fraction")

        def outlined(views) -> "list[str]":
            fig = ml_app._tuning_view_heatmap(
                cells4(self.PROFITS), AXES4, {"Best Sharpe": best}, "t", views
            )
            frames = [
                s for s in fig.layout.shapes if s.line.color != ml_app._TUNING_FRAME_UNDERLAY
            ]
            assert [(s.x0 + s.x1) / 2 for s in frames] == [0]
            assert [round((s.y0 + s.y1) / 2, 6) for s in frames] == [0]
            return [t.name for t in fig.data if t.type == "scatter" and t.mode == "lines"]

        assert outlined([1, 1]) == outlined([1, tu.SLICE_MEAN]) == ["Best Sharpe"]
        assert outlined([tu.SLICE_PROFIT, tu.SLICE_MEAN]) == ["Best Sharpe"]
        assert outlined([1, 0]) == [f"Best Sharpe ({stop} 0.20)"]
        assert outlined([0, tu.SLICE_PROFIT]) == [f"Best Sharpe ({take} 1.00)"]
        assert outlined([0, 0]) == [f"Best Sharpe ({take} 1.00, {stop} 0.20)"]

    def test_the_hover_says_what_was_done_with_both(self):
        from ml_lab import app as ml_app

        fig = ml_app._tuning_view_heatmap(
            cells4(self.PROFITS), AXES4, {}, "t", [tu.SLICE_PROFIT, tu.SLICE_MEAN]
        )
        [heatmap] = [t for t in fig.data if t.type == "heatmap"]
        best_line, mean_line = heatmap.customdata[0][0][2].split("<br>")
        assert best_line.startswith("Best profit at ") and best_line.endswith("(of 2 values)")
        assert mean_line.startswith("Average of 2 ")
        assert heatmap.colorbar.title.text == "Average profit a session"
        assert fig.layout.title.text.count(" · ") == 2


# --- a fifth axis -----------------------------------------------------------


AXES5 = [{"name": "buy_k", "values": [0.3, 0.5]},
         {"name": "sell_k", "values": [0.1]},
         {"name": "take_fraction", "values": [0.5, 1.0]},
         {"name": "stop_gain_fraction", "values": [0.0, 0.2]},
         {"name": "max_fall_k", "values": [0.2, 0.4]}]


def cells5(profits: dict) -> "list[dict]":
    """A 2x1x2x2x2 grid from {(buy, take, stop, fall): profit}; None is a
    refused cell."""
    out = []
    for o in tu.grid(AXES5):
        profit = profits[(o["buy_k"], o["take_fraction"], o["stop_gain_fraction"],
                          o["max_fall_k"])]
        if profit is None:
            out.append({"overrides": o, "invalid": "refused"})
        else:
            out.append(scored(o, profit))
    return out


class TestFifthAxis:
    """A five-axis grid (2026-12-04) drawn as a heatmap of its first two, the
    third, fourth and fifth each held at a value or collapsed -- the
    averaged ones first, then the best among the averages."""

    PROFITS = {
        # At buy 0.3 the spike (400 at take 1.0, stop 0.0, fall 0.2) sits
        # next to the worst cell (-300 at fall 0.4), so averaging over the
        # fall moves the best off it.
        (0.3, 0.5, 0.0, 0.2): 100, (0.3, 0.5, 0.0, 0.4): 80,
        (0.3, 0.5, 0.2, 0.2): 60, (0.3, 0.5, 0.2, 0.4): 40,
        (0.3, 1.0, 0.0, 0.2): 400, (0.3, 1.0, 0.0, 0.4): -300,
        (0.3, 1.0, 0.2, 0.2): 10, (0.3, 1.0, 0.2, 0.4): 30,
        (0.5, 0.5, 0.0, 0.2): 10, (0.5, 0.5, 0.0, 0.4): None,
        (0.5, 0.5, 0.2, 0.2): 20, (0.5, 0.5, 0.2, 0.4): 30,
        (0.5, 1.0, 0.0, 0.2): 5, (0.5, 1.0, 0.0, 0.4): 15,
        (0.5, 1.0, 0.2, 0.2): 25, (0.5, 1.0, 0.2, 0.4): 35,
    }

    def by_buy(self, views, cells=None) -> dict:
        out = tu.slice_cells(cells or cells5(self.PROFITS), AXES5, views)
        assert all(set(c["overrides"]) == {"buy_k", "sell_k"} for c in out)
        return {c["overrides"]["buy_k"]: c for c in out}

    def test_a_five_axis_grid_is_a_sound_job(self):
        assert tu.validate(spec(axes=AXES5)) is None
        assert len(tu.grid(AXES5)) == 16

    def test_a_view_per_axis_past_the_second(self):
        views = [0, tu.SLICE_PROFIT, tu.SLICE_MEAN]
        assert tu.slice_views(views, AXES5) == views
        with pytest.raises(ValueError):
            tu.slice_views([0, tu.SLICE_PROFIT], AXES5)

    def test_all_held_is_the_grid_at_those_values(self):
        assert {b: c["profit"] for b, c in self.by_buy([0, 0, 0]).items()} == {0.3: 100, 0.5: 10}
        assert self.by_buy([1, 0, 1])[0.3]["profit"] == -300
        assert "invalid" in self.by_buy([0, 0, 1])[0.5]

    def test_all_best_is_the_best_of_every_combination(self):
        found = self.by_buy([tu.SLICE_PROFIT] * 3)
        assert found[0.3]["profit"] == 400
        assert found[0.3]["best_of"] == {
            "values": {"take_fraction": 1.0, "stop_gain_fraction": 0.0, "max_fall_k": 0.2},
            "by": dict.fromkeys(
                ("take_fraction", "stop_gain_fraction", "max_fall_k"), tu.SLICE_PROFIT
            ),
            "count": 8,
        }
        assert found[0.5]["profit"] == 35
        assert found[0.5]["best_of"]["count"] == 7  # the refused one left out

    def test_all_averaged_is_the_average_of_every_accepted_combination(self):
        found = self.by_buy([tu.SLICE_MEAN] * 3)
        assert found[0.3]["profit"] == pytest.approx(52.5)
        assert found[0.5]["profit"] == pytest.approx(20.0)
        assert found[0.5]["mean_of"] == {
            "names": ["take_fraction", "stop_gain_fraction", "max_fall_k"],
            "count": 7, "of": 8, "low": 5.0, "high": 35.0,
        }

    def test_two_best_and_one_averaged_averages_first(self):
        """The (take, stop) whose average over the falls is highest -- 0.5/0.0
        at 90 -- not the spike, whose average over the falls is 50."""
        found = self.by_buy([tu.SLICE_PROFIT, tu.SLICE_PROFIT, tu.SLICE_MEAN])
        assert found[0.3]["profit"] == pytest.approx(90.0)
        assert found[0.3]["best_of"] == {
            "values": {"take_fraction": 0.5, "stop_gain_fraction": 0.0},
            "by": {"take_fraction": tu.SLICE_PROFIT, "stop_gain_fraction": tu.SLICE_PROFIT},
            "count": 4,
        }
        assert found[0.3]["mean_of"]["names"] == ["max_fall_k"]
        # The averaged axis need not be the last one.
        found = self.by_buy([tu.SLICE_MEAN, tu.SLICE_PROFIT, tu.SLICE_PROFIT])
        assert found[0.3]["profit"] == pytest.approx(250.0)
        assert found[0.3]["best_of"]["values"] == {"stop_gain_fraction": 0.0, "max_fall_k": 0.2}
        assert found[0.3]["mean_of"]["names"] == ["take_fraction"]

    def test_one_best_and_two_averaged(self):
        found = self.by_buy([tu.SLICE_PROFIT, tu.SLICE_MEAN, tu.SLICE_MEAN])
        assert found[0.3]["profit"] == pytest.approx(70.0)
        assert found[0.3]["best_of"] == {
            "values": {"take_fraction": 0.5}, "by": {"take_fraction": tu.SLICE_PROFIT}, "count": 2,
        }
        assert found[0.3]["mean_of"]["names"] == ["stop_gain_fraction", "max_fall_k"]

    def test_one_held_one_best_one_averaged(self):
        found = self.by_buy([1, tu.SLICE_PROFIT, tu.SLICE_MEAN])
        assert found[0.3]["profit"] == pytest.approx(50.0)
        assert found[0.3]["best_of"]["values"] == {"stop_gain_fraction": 0.0}

    def test_a_square_collapses_only_once_every_combination_it_needs_is_in(self):
        missing = {"buy_k": 0.3, "sell_k": 0.1, "take_fraction": 1.0,
                   "stop_gain_fraction": 0.2, "max_fall_k": 0.4}
        cells = [c for c in cells5(self.PROFITS) if c["overrides"] != missing]
        for views in ([tu.SLICE_PROFIT] * 3, [tu.SLICE_MEAN] * 3,
                      [1, tu.SLICE_PROFIT, tu.SLICE_MEAN]):
            assert set(self.by_buy(views, cells)) == {0.5}
        # Views that never need the missing cell are unaffected.
        assert set(self.by_buy([0, tu.SLICE_PROFIT, tu.SLICE_MEAN], cells)) == {0.3, 0.5}

    def test_the_pick_reads_a_plateau_along_all_five_axes(self):
        """Every cell of a 2x1x2x2x2 grid neighbours every other, so every
        plateau is the average of all fifteen scored cells and the first in
        grid order wins."""
        cells = cells5(self.PROFITS)
        best = tu.pick_best(cells, AXES5, rule=tu.PICK_PLATEAU)
        assert best["overrides"] == {
            "buy_k": 0.3, "sell_k": 0.1, "take_fraction": 0.5,
            "stop_gain_fraction": 0.0, "max_fall_k": 0.2,
        }
        assert best["pick_score"] == pytest.approx(560 / 15, abs=1e-4)
        assert tu.pick_best(cells, AXES5)["profit"] == 400

    def test_a_click_names_the_held_values_and_the_ones_it_won_at(self):
        from ml_lab import app as ml_app

        fig = ml_app._tuning_view_heatmap(
            cells5(self.PROFITS), AXES5, {}, "t", [1, tu.SLICE_PROFIT, tu.SLICE_PROFIT],
            clickable=True,
        )
        assert clicked_configs(fig)[square(0.3, 0.1)] == {
            "buy_k": 0.3, "sell_k": 0.1, "take_fraction": 1.0,
            "stop_gain_fraction": 0.0, "max_fall_k": 0.2,
        }
        fig = ml_app._tuning_view_heatmap(
            cells5(self.PROFITS), AXES5, {}, "t", [1, tu.SLICE_PROFIT, tu.SLICE_MEAN],
            clickable=True,
        )
        assert [t.type for t in fig.data] == ["heatmap"]

    def test_a_mark_names_every_held_value_it_is_not_on(self):
        from ml_lab import app as ml_app

        best = {"buy_k": 0.3, "sell_k": 0.1, "take_fraction": 1.0,
                "stop_gain_fraction": 0.2, "max_fall_k": 0.4}
        name = lambda field: (  # noqa: E731
            f"{ml_app._tuning_param_label(field)} {tu.axis_tick(field, best[field])}"
        )
        fig = ml_app._tuning_view_heatmap(
            cells5(self.PROFITS), AXES5, {"Best Sharpe": best}, "t", [0, tu.SLICE_PROFIT, 0]
        )
        legend = [t.name for t in fig.data if t.type == "scatter" and t.mode == "lines"]
        assert legend == [f"Best Sharpe ({name('take_fraction')}, {name('max_fall_k')})"]

    def test_the_hover_and_title_say_what_was_done_with_each(self):
        from ml_lab import app as ml_app

        fig = ml_app._tuning_view_heatmap(
            cells5(self.PROFITS), AXES5, {}, "t", [tu.SLICE_PROFIT, tu.SLICE_PROFIT, tu.SLICE_MEAN]
        )
        [heatmap] = [t for t in fig.data if t.type == "heatmap"]
        best_line, mean_line = heatmap.customdata[0][0][2].split("<br>")
        assert best_line.startswith("Best profit at ") and best_line.endswith("(of 4 combinations)")
        assert mean_line.startswith("Average of 2 ")
        assert fig.layout.title.text.count(" · ") == 3


def _axes_app(axes) -> None:
    import streamlit as st

    from ml_lab import app as ml_app

    shown = ml_app._tuning_axes_picker(axes, key="tune_axes_j")
    view = ml_app._tuning_view_picker(shown, {}, key="tune_view_j")
    st.session_state["shown"] = [a["name"] for a in shown]
    st.session_state["view"] = view


class TestHeatmapAxes:
    """Any two of a grid's parameters as the heatmap's rows and columns
    (2026-12-04), the rest held or collapsed by their switches as before."""

    PROFITS = TestFifthAxis.PROFITS

    def names(self, axes) -> list:
        return [a["name"] for a in axes]

    def test_the_pair_goes_first_and_the_rest_keep_the_jobs_order(self):
        assert self.names(tu.heatmap_axes(AXES5, ["max_fall_k", "take_fraction"])) == [
            "max_fall_k", "take_fraction", "buy_k", "sell_k", "stop_gain_fraction",
        ]
        assert tu.heatmap_axes(AXES5, ["sell_k", "buy_k"])[:2] == [AXES5[1], AXES5[0]]

    def test_no_pair_or_one_that_is_not_two_of_the_grids_axes_keeps_the_jobs_order(self):
        for pair in (None, [], ["buy_k"], ["buy_k", "buy_k"], ["buy_k", "gone"],
                     ["buy_k", "sell_k", "take_fraction"]):
            assert tu.heatmap_axes(AXES5, pair) == AXES5

    def test_a_heatmap_over_two_later_axes_slices_the_first_two(self):
        """take x fall, with buy, sell and stop held at their first values:
        the four cells of buy 0.3, stop 0.0."""
        axes = tu.heatmap_axes(AXES5, ["take_fraction", "max_fall_k"])
        out = tu.slice_cells(cells5(self.PROFITS), axes, [0, 0, 0])
        assert {
            (c["overrides"]["take_fraction"], c["overrides"]["max_fall_k"]): c["profit"]
            for c in out
        } == {(0.5, 0.2): 100, (0.5, 0.4): 80, (1.0, 0.2): 400, (1.0, 0.4): -300}
        assert all(set(c["overrides"]) == {"take_fraction", "max_fall_k"} for c in out)
        # Buy distance collapsed instead: its best at each (take, fall).
        out = tu.slice_cells(cells5(self.PROFITS), axes, [tu.SLICE_PROFIT, 0, 0])
        at = {(c["overrides"]["take_fraction"], c["overrides"]["max_fall_k"]): c for c in out}
        assert at[(1.0, 0.4)]["profit"] == 15
        assert at[(1.0, 0.4)]["best_of"]["values"] == {"buy_k": 0.5}

    def test_the_drawn_heatmap_is_over_the_picked_pair_and_clicks_name_everything(self):
        from ml_lab import app as ml_app

        axes = tu.heatmap_axes(AXES5, ["max_fall_k", "take_fraction"])
        best = {"buy_k": 0.3, "sell_k": 0.1, "take_fraction": 1.0,
                "stop_gain_fraction": 0.0, "max_fall_k": 0.2}
        fig = ml_app._tuning_view_heatmap(
            cells5(self.PROFITS), axes, {"Best profit": best}, "t", [0, 0, 0], clickable=True,
        )
        assert fig.layout.yaxis.title.text == ml_app._tuning_param_label("max_fall_k")
        assert fig.layout.xaxis.title.text == ml_app._tuning_param_label("take_fraction")
        [heatmap] = [t for t in fig.data if t.type == "heatmap"]
        # Rows fall 0.2 / 0.4, columns take 0.5 / 1.0; coloured by profit a
        # session, over the five sessions `scored` gives a cell.
        assert [list(row) for row in heatmap.z] == [[20, 80], [16, -60]]
        clicks = clicked_configs(fig)
        tick = tu.axis_tick
        assert clicks[(tick("take_fraction", 1.0), tick("max_fall_k", 0.2))] == best
        # The best profit sits on this slice, so it is framed without a suffix.
        legend = [t.name for t in fig.data if t.type == "scatter" and t.mode == "lines"]
        assert legend == ["Best profit"]

    def test_the_switches_start_on_the_first_two_and_a_pick_moves_a_parameter_over(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_axes_app, args=(AXES5,), default_timeout=30)
        app.run()
        assert not app.exception, app.exception
        rows, cols, *further = app.segmented_control
        assert (rows.value, cols.value) == ("buy_k", "sell_k")
        assert app.session_state["shown"] == self.names(AXES5)
        assert len(further) == 3 and len(app.session_state["view"]) == 3

        rows.set_value("max_fall_k").run()
        assert not app.exception, app.exception
        assert app.session_state["shown"] == [
            "max_fall_k", "sell_k", "buy_k", "take_fraction", "stop_gain_fraction",
        ]
        rows, cols, *further = app.segmented_control
        assert (rows.value, cols.value) == ("max_fall_k", "sell_k")
        # A switch each for what left the heatmap -- buy distance now among them.
        assert [w.label for w in further] == [
            sim_app_label(n) for n in ("buy_k", "take_fraction", "stop_gain_fraction")
        ]

    def test_picking_the_other_sides_parameter_swaps_rows_and_columns(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_axes_app, args=(AXES5,), default_timeout=30)
        app.run()
        app.segmented_control[1].set_value("buy_k").run()
        assert not app.exception, app.exception
        assert app.session_state["shown"][:2] == ["sell_k", "buy_k"]
        rows, cols, *_ = app.segmented_control
        assert (rows.value, cols.value) == ("sell_k", "buy_k")

    def test_a_square_clicked_with_other_axes_first_reads_in_the_jobs_order(self, monkeypatch):
        from ml_lab import app as ml_app

        clicked = {"max_fall_k": 0.4, "take_fraction": 1.0, "buy_k": 0.3, "sell_k": 0.1,
                   "stop_gain_fraction": 0.0}
        monkeypatch.setattr(ml_app.st, "session_state", {"tune_chosen_j": clicked})
        record = {"job_id": "j", "spec": spec(axes=AXES5)}
        chosen = ml_app._tuning_chosen(record)
        assert chosen == clicked and list(chosen) == self.names(AXES5)

    def test_a_grid_of_two_has_no_switches(self):
        from streamlit.testing.v1 import AppTest

        def two() -> None:
            from ml_lab import app as ml_app

            ml_app._tuning_axes_picker(
                [{"name": "buy_k", "values": [0.3, 0.5]}, {"name": "sell_k", "values": [0.1]}],
                key="k",
            )

        app = AppTest.from_function(two, default_timeout=30)
        app.run()
        assert not app.exception and not app.segmented_control


def sim_app_label(name: str) -> str:
    from ml_lab import app as ml_app

    return ml_app._tuning_param_label(name)


# --- a square clicked on a heatmap ------------------------------------------


AXES2 = [{"name": "buy_k", "values": [0.3, 0.5]}, {"name": "sell_k", "values": [0.1, 0.2]}]


def square(buy: float, sell: float) -> tuple:
    """A heatmap square as its (column tick, row tick)."""
    return tu.axis_tick("sell_k", sell), tu.axis_tick("buy_k", buy)


def clicked_configs(fig) -> dict:
    """{square: the configuration a click on it names, or None}, read off the
    invisible markers a clickable heatmap carries."""
    [overlay] = [t for t in fig.data if t.type == "scatter" and t.showlegend is False]
    return {
        (x, y): json.loads(custom[3]) if len(custom) > 3 else None
        for x, y, custom in zip(overlay.x, overlay.y, overlay.customdata)
    }


class TestClickedSquare:
    """A square clicked on one of a job's heatmaps is shown in its results --
    the table, the session-by-session chart -- in place of the pick
    (ml_lab/app.py)."""

    def cells2(self) -> "list[dict]":
        """(0.3, 0.2) refused, (0.5, 0.2) not replayed yet."""
        return [
            scored({"buy_k": 0.3, "sell_k": 0.1}, 100.0),
            {"overrides": {"buy_k": 0.3, "sell_k": 0.2}, "invalid": "refused"},
            scored({"buy_k": 0.5, "sell_k": 0.1}, -40.0),
        ]

    def test_every_scored_square_names_its_configuration(self):
        from ml_lab import app as ml_app

        fig = ml_app._tuning_view_heatmap(self.cells2(), AXES2, {}, "t", None, clickable=True)
        assert clicked_configs(fig) == {
            square(0.3, 0.1): {"buy_k": 0.3, "sell_k": 0.1},
            square(0.3, 0.2): None,
            square(0.5, 0.1): {"buy_k": 0.5, "sell_k": 0.1},
            square(0.5, 0.2): None,
        }
        # The markers answer the hover too, nearest centre first, so the
        # heatmap's own hover is off.
        [heatmap] = [t for t in fig.data if t.type == "heatmap"]
        assert heatmap.hoverinfo == "skip" and fig.layout.hoverdistance == -1

    def test_a_heatmap_that_is_not_clickable_keeps_its_own_hover(self):
        from ml_lab import app as ml_app

        fig = ml_app._tuning_view_heatmap(self.cells2(), AXES2, {}, "t", None)
        assert [t.type for t in fig.data] == ["heatmap"]
        assert fig.data[0].hoverinfo is None

    def test_a_slice_names_its_value_of_the_third_and_best_the_value_it_won_at(self):
        from ml_lab import app as ml_app

        cells = cells3(TestThirdAxis.PROFITS)

        def clicked(view) -> "dict | None":
            fig = ml_app._tuning_view_heatmap(cells, AXES3, {}, "t", view, clickable=True)
            return clicked_configs(fig)[square(0.3, 0.1)]

        assert clicked(2) == {"buy_k": 0.3, "sell_k": 0.1, "take_fraction": 1.0}
        assert clicked(tu.SLICE_PROFIT) == {"buy_k": 0.3, "sell_k": 0.1, "take_fraction": 0.75}

    def test_an_average_square_is_several_configurations_so_names_none(self):
        from ml_lab import app as ml_app

        fig = ml_app._tuning_view_heatmap(
            cells3(TestThirdAxis.PROFITS), AXES3, {}, "t", tu.SLICE_MEAN, clickable=True
        )
        assert [t.type for t in fig.data] == ["heatmap"]

    def test_a_bar_of_a_one_axis_grid_names_its_configuration(self):
        from ml_lab import app as ml_app

        axes = [{"name": "buy_k", "values": [0.3, 0.5]}]
        cells = [scored({"buy_k": 0.3}, 100.0), {"overrides": {"buy_k": 0.5}, "invalid": "no"}]
        fig = ml_app._tuning_view_heatmap(cells, axes, {}, "t", None, clickable=True)
        [bar] = [t for t in fig.data if t.type == "bar"]
        assert json.loads(bar.customdata[0][3]) == {"buy_k": 0.3}
        assert len(bar.customdata[1]) == 3

    def test_a_click_is_kept_and_a_square_with_nothing_to_show_changes_nothing(
        self, monkeypatch
    ):
        from ml_lab import app as ml_app

        state: dict = {}
        monkeypatch.setattr(ml_app.st, "session_state", state)

        def click(*custom) -> None:
            state["chart"] = {"selection": {"points": [{"customdata": list(custom)}]}}
            ml_app._tuning_on_click("j", "chart")

        click("+1.00%", "5/5 days traded", "", json.dumps({"buy_k": 0.5}))
        assert state["tune_chosen_j"] == {"buy_k": 0.5}
        click("", "", "")  # a blank or refused square
        state["chart"] = {"selection": {"points": []}}  # a double-click
        ml_app._tuning_on_click("j", "chart")
        assert state["tune_chosen_j"] == {"buy_k": 0.5}

    def test_nothing_is_selected_for_the_user_and_one_off_the_grid_is_forgotten(
        self, monkeypatch
    ):
        """No pick stands in for a selection: the best square is selected only
        once clicked, like any other."""
        from ml_lab import app as ml_app

        record = job_record({
            "w1": [scored({"buy_k": 0.3}, 900.0), scored({"buy_k": 0.5}, 400.0)],
        })
        tu.refresh_pick(record)
        state: dict = {}
        monkeypatch.setattr(ml_app.st, "session_state", state)
        assert ml_app._tuning_chosen(record) is None
        state["tune_chosen_j"] = {"buy_k": 0.3}
        assert ml_app._tuning_chosen(record) == {"buy_k": 0.3}
        state["tune_chosen_j"] = {"buy_k": 0.9}
        assert ml_app._tuning_chosen(record) is None

    def test_a_row_clicked_in_the_options_table_is_selected(self, monkeypatch):
        from ml_lab import app as ml_app

        state: dict = {}
        monkeypatch.setattr(ml_app.st, "session_state", state)
        options = [{"buy_k": 0.3}, {"buy_k": 0.5}]
        state["table"] = {"selection": {"rows": [1]}}
        ml_app._tuning_on_option("j", "table", options)
        assert state["tune_chosen_j"] == {"buy_k": 0.5}
        state["table"] = {"selection": {"rows": []}}  # the row clicked off again
        ml_app._tuning_on_option("j", "table", options)
        assert state["tune_chosen_j"] == {"buy_k": 0.5}

    def test_the_options_and_the_sessions_show_the_clicked_square(self, monkeypatch):
        from ml_lab import app as ml_app

        def cell(buy: float, profit: float, day: str) -> dict:
            return {**scored({"buy_k": buy}, profit), "daily": {day: profit}}

        record = job_record({
            "w1": [cell(0.3, 900.0, "2026-06-15"), cell(0.5, 400.0, "2026-06-15")],
            "w2": [cell(0.3, -700.0, "2026-06-22"), cell(0.5, 350.0, "2026-06-22")],
        })
        tu.refresh_pick(record)
        chosen = {"buy_k": 0.3}
        assert tu.summed_cell(record, chosen)["profit"] == 200.0

        # A session's profit over all 10 sessions, then each dataset's 5.
        rows, configs = ml_app._tuning_option_rows(record)
        assert [r["option"] for r in rows] == ["Best profit"]
        assert configs == [{"buy_k": 0.5}]
        rows, configs = ml_app._tuning_option_rows(record, chosen)
        assert [r["option"] for r in rows] == ["Best profit", "Selected"]
        assert configs == [{"buy_k": 0.5}, chosen]
        selected = rows[1]
        assert (selected["profit"], selected["ds_0"], selected["ds_1"]) == (20.0, 180.0, -140.0)
        assert selected["return_pct"] == pytest.approx(0.2)
        assert selected["datasets_up"] == "1 of 2"

        monkeypatch.setattr(ml_app, "_tuning_session_bars", lambda sym, feed, days: {})
        fig = ml_app._tuning_daily_chart(record, chosen=chosen)
        assert {t.name: list(t.y) for t in fig.data if t.type == "bar"} == {
            "Selected on w1": [900.0], "Selected on w2": [-700.0],
        }
        assert fig.layout.title.text.startswith("Selected")
        assert not [t for t in ml_app._tuning_daily_chart(record).data if t.type == "bar"]


class TestHeatmapLabels:
    """A square is its profit a session, the sessions' std under it
    (ml_lab/app.py)."""

    def test_a_square_shows_its_profit_a_session_and_its_std(self):
        from ml_lab import app as ml_app

        cells = [
            with_daily(scored({"buy_k": 0.3, "sell_k": 0.1}, 300.0), 100.0, -50.0, 250.0),
            scored({"buy_k": 0.5, "sell_k": 0.1}, -40.0),  # kept no sessions
        ]
        fig = ml_app._tuning_view_heatmap(cells, AXES2, {}, "t", None)
        [heatmap] = [t for t in fig.data if t.type == "heatmap"]
        assert heatmap.z[0][0] == pytest.approx(100.0) and heatmap.z[1][0] == pytest.approx(-8.0)
        assert heatmap.text[0][0] == "+100<br>±150" and heatmap.text[1][0] == "-8"
        assert heatmap.customdata[0][0][0] == "+100 · std 150 · Sharpe +10.58"
        assert heatmap.customdata[0][0][1].startswith("Total +300 · return +3.00%")
        assert heatmap.colorbar.title.text == "Profit a session"

    def test_a_bar_carries_its_std_as_an_error_bar(self):
        from ml_lab import app as ml_app

        axes = [{"name": "buy_k", "values": [0.3, 0.5]}]
        cells = [with_daily(scored({"buy_k": 0.3}, 300.0), 100.0, -50.0, 250.0),
                 {"overrides": {"buy_k": 0.5}, "invalid": "no"}]
        fig = ml_app._tuning_view_heatmap(cells, axes, {}, "t", None)
        [bar] = [t for t in fig.data if t.type == "bar"]
        assert list(bar.y) == [pytest.approx(100.0), None]
        assert list(bar.error_y.array) == [pytest.approx(150.0), 0]

    def test_an_average_square_is_labelled_as_one(self):
        from ml_lab import app as ml_app

        fig = ml_app._tuning_view_heatmap(
            cells3(TestThirdAxis.PROFITS), AXES3, {}, "t", tu.SLICE_MEAN
        )
        [heatmap] = [t for t in fig.data if t.type == "heatmap"]
        assert heatmap.colorbar.title.text == "Average profit a session"
        # (0.3, 0.1): 100, 400 and 100 over 5 sessions each.
        assert heatmap.z[0][0] == pytest.approx(40.0)


class TestEveryCombination:
    """The table of every combination under a job's heatmaps (ml_lab/app.py)."""

    def test_combinations_are_listed_by_total_profit_whatever_the_jobs_rule(self):
        from ml_lab import app as ml_app

        cells = [
            scored({"buy_k": 0.3}, 900.0),
            with_daily(scored({"buy_k": 0.5}, 400.0), 900.0, -400.0, -100.0),
            with_daily(scored({"buy_k": 0.7}, 300.0), 100.0, 120.0, 80.0),
        ]
        axes = [{"name": "buy_k", "values": [0.3, 0.5, 0.7]}]
        buy = ml_app._tuning_param_label("buy_k")
        for rule in (tu.PICK_MAX, tu.PICK_SHARPE):
            rows = ml_app._tuning_cell_rows(job_record({"w1": cells}, axes=axes, rule=rule))
            assert [r[buy] for r in rows] == [0.3, 0.5, 0.7]


def _set_base_app(record: dict, chosen) -> None:
    from ml_lab import app as ml_app

    ml_app._render_tuning_set_base(record, chosen)


class TestSetBase:
    """"Set as current configuration" on a job's results: the selected
    configuration becomes its pair's default in both apps (`base_configs`)."""

    def record(self, status=tu.FINISHED) -> dict:
        record = job_record({"w1": [scored({"buy_k": 0.3}, 90.0), scored({"buy_k": 0.5}, 40.0)]})
        record["status"] = status
        return tu.refresh_pick(record)

    def app(self, record, chosen):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_set_base_app, args=(record, chosen), default_timeout=30)
        app.run()
        assert not app.exception, app.exception
        return app

    def test_the_selected_configuration_becomes_the_pairs_default(self):
        from agent_stonks import base_configs
        from agent_stonks.apple_trader import default_config

        record = self.record()
        app = self.app(record, chosen={"buy_k": 0.5})
        button = app.button(key="tune_set_base_j")
        assert button.label == "Set as current configuration" and button.disabled is False
        assert not [b for b in app.button if b.key == "tune_clear_base_j"]
        button.click().run()
        assert not app.exception
        expected = tu.make_config(record["spec"]["base"], {"buy_k": 0.5})
        assert default_config(TICKER, expected.model_key) == expected
        found = base_configs.entry(expected.model_key, TICKER)
        assert found["source"] == {
            "job_id": "j", "overrides": {"buy_k": 0.5}, "label": "selected", "left_out_days": [],
        }
        # Now it is current: nothing left to set, and the way back is offered.
        assert app.button(key="tune_set_base_j").disabled is True
        assert "current configuration" in app.caption[0].value
        app.button(key="tune_clear_base_j").click().run()
        assert base_configs.entry(expected.model_key, TICKER) is None

    def test_special_days_left_out_go_into_the_current_configuration(self):
        """The job as the special-days switches read it: its configuration
        sits the kind out, and the days it took out are named in the source."""
        from agent_stonks import base_configs

        record = self.record()
        record["spec"]["base"]["skip_events"] = []
        read = tu.without_days(record, {str(TUNE_DAY)}, ["cpi"])
        app = self.app(read, {"buy_k": 0.3})
        app.button(key="tune_set_base_j").click().run()
        assert not app.exception
        found = base_configs.entry(record["spec"]["base"]["model_key"], TICKER)
        assert found["config"]["skip_events"] == ["cpi"]
        assert found["source"]["left_out_days"] == [str(TUNE_DAY)]

    def test_a_running_job_cannot_set_a_configuration(self):
        app = self.app(self.record(status=tu.RUNNING), {"buy_k": 0.3})
        assert app.button(key="tune_set_base_j").disabled is True
        assert "still running" in app.caption[0].value


def _fill_form_app(job_spec: dict) -> None:
    import streamlit as st

    from ml_lab import app as ml_app

    st.button(
        "Fill new job form", key="fill",
        on_click=ml_app._tuning_fill_form, args=("j", "AAPL · HighLow job", job_spec),
    )
    ml_app._render_tuning_form()


class TestFillForm:
    """"Fill new job form" on a job's results: the New tuning job form opens
    on that job's configuration, swept ranges, datasets and run settings."""

    CONFIG = AppleTraderConfig(
        ticker=TICKER, model_key="highlow", buy_k=0.55, sell_k=0.25, position_pct=40.0,
        momentum_confirmation_bars=3,
    )

    @pytest.fixture
    def app(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        from agent_stonks import apple_models
        from ml_lab import app as ml_app

        # No bundle is loaded to draw a form, and no store is read.
        monkeypatch.setattr(apple_models, "load", lambda *a, **k: {"model": "stub"})
        stored = [
            SimpleNamespace(name=name, days=[str(day)], feed=sim_data.DEFAULT_FEED,
                            symbols=[TICKER], start=str(day), end=str(day))
            for name, day in (("w1", TUNE_DAY), ("w2", TEST_DAY))
        ]
        monkeypatch.setattr(ml_app.sim_data, "list_datasets", lambda: stored)
        monkeypatch.setattr(ml_app, "stored_runs", lambda: [])
        job_spec = {
            "base": rule_agent_record(self.CONFIG),
            "axes": [{"name": "buy_k", "values": [0.4, 0.5, 0.6]},
                     {"name": "breach_update", "values": ["off", "shift"]}],
            "datasets": [dataset("w1", TUNE_DAY), dataset("gone", TEST_DAY)],
            "starting_cash": 50_000.0, "min_traded_share": 0.2,
            "reuse_runs": False, "workers": 1,
        }
        app = AppTest.from_function(_fill_form_app, args=(job_spec,), default_timeout=30)
        app.run()
        assert not app.exception, app.exception
        return app

    def test_the_form_opens_on_the_jobs_settings(self, app):
        app.button(key="fill").click().run()
        assert not app.exception, app.exception
        assert app.selectbox(key="tune_from1_ticker").value == TICKER
        assert app.selectbox(key="tune_from1_model_AAPL").value == "highlow"
        assert app.number_input(key="tune_from1_buy_k_highlow_AAPL").value == pytest.approx(0.55)
        assert app.number_input(key="tune_from1_dayrange_size").value == pytest.approx(40.0)
        assert app.multiselect(key="tune_axes_dayrange_from1").value == ["buy_k", "breach_update"]
        assert [app.number_input(key=f"tune_buy_k_{box}_from1").value for box in (
            "from", "to", "step"
        )] == [pytest.approx(0.4), pytest.approx(0.6), pytest.approx(0.1)]
        assert app.multiselect(key="tune_breach_update_options_from1").value == ["off", "shift"]
        # The dataset no longer stored is named and left out.
        assert app.multiselect(key="tune_datasets_AAPL_from1").value == ["w1"]
        assert any("`gone`" in c.value for c in app.caption)
        # No minimum share of days traded on the form since 2026-11-14.
        assert not [w for w in app.slider if w.key.startswith("tune_min_traded")]
        assert app.number_input(key="tune_cash_from1").value == pytest.approx(50_000.0)
        assert app.checkbox(key="tune_reuse_runs_from1").value is False
        assert app.number_input(key="tune_workers_from1").value == 1
        assert app.button(key="tune_run").disabled is False

    def test_every_session_is_replayed(self, app, monkeypatch):
        """No days off on the form (since 2026-11-06): a job replays every
        session, even filled from one that sat some out, and its results
        leave special days out instead. The negative-gamma box stays."""
        specs = []
        monkeypatch.setattr(tu, "validate", lambda spec: specs.append(spec))
        app.button(key="fill").click().run()
        assert not app.exception, app.exception
        assert self.CONFIG.skip_events
        assert "Sit out these sessions" not in [m.label for m in app.multiselect]
        assert DOWN_GAMMA_LABEL in [c.label for c in app.checkbox]
        assert list(specs[-1]["base"]["skip_events"]) == []

    def test_a_second_fill_redraws_what_was_changed_since(self, app):
        app.button(key="fill").click().run()
        app.number_input(key="tune_from1_buy_k_highlow_AAPL").set_value(0.8).run()
        app.button(key="fill").click().run()
        assert not app.exception, app.exception
        assert app.number_input(key="tune_from2_buy_k_highlow_AAPL").value == pytest.approx(0.55)

    def test_the_way_back_opens_on_the_current_configuration(self, app):
        app.button(key="fill").click().run()
        app.button(key="tune_form_reset").click().run()
        assert not app.exception, app.exception
        assert app.selectbox(key="tune_from2_model_AAPL").value == AppleTraderConfig().model_key
        assert app.number_input(key="tune_cash_from2").value == pytest.approx(100_000.0)
        # The newest dataset, as a fresh form picks.
        assert app.multiselect(key="tune_datasets_AAPL_from2").value == ["w2"]
        assert not any("Filled from" in c.value for c in app.caption)


def rule_agent_record(config: AppleTraderConfig) -> dict:
    from simlab.rule_agents import rule_agent

    return rule_agent(APPLE_TRADER_KEY).to_record(config)


class TestFillRefusal:
    def test_a_job_on_a_retired_rule_cannot_fill_the_form(self):
        from ml_lab import app as ml_app

        record = rule_agent_record(AppleTraderConfig(ticker=TICKER, model_key="highlow"))
        assert ml_app._tuning_fill_refusal({"base": record}) is None
        assert "old records" in ml_app._tuning_fill_refusal(
            {"base": {**record, "take_min_gain_fraction": 0.2}}
        )

    def test_a_range_outside_the_boxes_is_kept_inside_them(self):
        from ml_lab import app as ml_app

        assert ml_app._tuning_filled_range("buy_k", [0.02, 0.5, 0.98]) == (
            0.05, 0.98, pytest.approx(0.48)
        )
        assert ml_app._tuning_filled_range("buy_k", [0.4]) == (0.4, 0.4, 0.1)
        assert ml_app._tuning_filled_range("buy_k", None) == (0.3, 0.9, 0.1)


def _config_compare_app(record: dict, chosen) -> None:
    from ml_lab import app as ml_app

    ml_app._render_tuning_config_compare(record, chosen)


class TestConfigCompare:
    """The configuration table on a job's results sets the selected one
    against the pair's current configuration -- what a new run starts from
    now."""

    def app(self, record, chosen):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(_config_compare_app, args=(record, chosen), default_timeout=30)
        app.run()
        assert not app.exception, app.exception
        return app

    @staticmethod
    def column(app, name: str) -> dict:
        frame = app.table[0].value
        return dict(zip(frame["Setting"], frame[name]))

    def test_the_shipped_defaults_when_nothing_is_set(self):
        from agent_stonks.apple_trader import default_config

        record = TestSetBase().record()
        app = self.app(record, chosen={"buy_k": 0.5})
        default = default_config(TICKER, record["spec"]["base"]["model_key"])
        # Folded away, like "New tuning job".
        assert [e.label for e in app.expander] == ["Configuration: current vs selected"]
        rows = tu.compare_settings(default, tu.make_config(record["spec"]["base"], {"buy_k": 0.5}))
        assert self.column(app, "Current") == {
            r["setting"]: r["base"] if r["base"] is not None else "—" for r in rows
        }
        assert "is the shipped defaults" in app.caption[0].value

    def test_a_configuration_set_since_is_what_it_is_set_against(self):
        from agent_stonks import base_configs

        record = TestSetBase().record()
        current = tu.make_config(record["spec"]["base"], {"buy_k": 0.5})
        base_configs.set_base(asdict(current), source={"job_id": "other"})
        app = self.app(record, chosen={"buy_k": 0.5})
        caption = app.caption[0].value
        assert "The selected one is the current configuration." in caption
        assert "from job `other`" in caption
        assert "base" not in caption.lower()
        assert self.column(app, "Current") == self.column(app, "Selected")


class TestHeatmapMarks:
    """What a job's heatmaps outline and its options table lists: the current
    configuration, the best total profit, Sharpe ratio and win rate, and the
    one selected (ml_lab/app.py)."""

    def record(self, **spec_overrides) -> dict:
        """Four combinations on two datasets, the job's configuration the
        shipped default, whose buy distance (`home`) wins every round trip: 0.3 makes
        the most, 0.5 the steadiest, 0.9 is none of those."""
        from agent_stonks.apple_trader import default_config

        base = asdict(default_config(TICKER))
        self.home = home = base["buy_k"]
        assert home not in (0.3, 0.5, 0.9)
        self.axes = [{"name": "buy_k", "values": [0.3, 0.5, home, 0.9]}]

        def cell(buy, profit, daily, trips, wins) -> dict:
            return {**with_daily(scored({"buy_k": buy}, profit), *daily),
                    "round_trips": trips, "wins": wins}

        record = job_record({
            "w1": [cell(0.3, 600.0, (900.0, -300.0), 4, 2),
                   cell(0.5, 200.0, (90.0, 110.0), 4, 3),
                   cell(home, 50.0, (10.0, 40.0), 2, 2),
                   cell(0.9, 100.0, (60.0, 40.0), 2, 1)],
            "w2": [cell(0.3, 300.0, (500.0, -200.0), 4, 2),
                   cell(0.5, 150.0, (70.0, 80.0), 4, 3),
                   cell(home, 30.0, (20.0, 10.0), 1, 1),
                   cell(0.9, 100.0, (30.0, 70.0), 2, 1)],
        }, axes=self.axes, **spec_overrides)
        record["spec"]["base"] = base
        return tu.refresh_pick(record)

    def test_the_bests_are_read_off_the_sum(self):
        found = tu.bests(self.record())
        assert {name: cell["overrides"]["buy_k"] for name, cell in found.items()} == {
            "profit": 0.3, "sharpe": 0.5, "win_rate": self.home,
        }
        assert found["profit"]["profit"] == 900.0

    def test_the_current_configuration_and_every_best_are_marked_and_no_pick(self):
        """Whatever rule the job was submitted with, nothing is labelled the
        pick: the bests are options side by side."""
        from ml_lab import app as ml_app

        record = self.record()
        expected = {
            "Current configuration": {"buy_k": self.home},
            "Best profit": {"buy_k": 0.3},
            "Best Sharpe": {"buy_k": 0.5},
            "Best win rate": {"buy_k": self.home},
        }
        assert ml_app._tuning_result_marks(record, None) == expected
        for rule in (tu.PICK_SHARPE, tu.PICK_PLATEAU):
            marks = ml_app._tuning_result_marks(self.record(rule=rule), {"buy_k": 0.9})
            assert marks == {**expected, "Selected": {"buy_k": 0.9}}

    def test_an_option_is_one_configuration_with_every_role_it_plays(self):
        from ml_lab import app as ml_app

        record = self.record()
        options = ml_app._tuning_options(record, {"buy_k": self.home})
        assert options == [
            (["Current configuration", "Best win rate", "Selected"], {"buy_k": self.home}),
            (["Best profit"], {"buy_k": 0.3}),
            (["Best Sharpe"], {"buy_k": 0.5}),
        ]
        rows, configs = ml_app._tuning_option_rows(record, {"buy_k": self.home})
        assert [r["option"] for r in rows] == [
            "Current configuration · Best win rate · Selected", "Best profit", "Best Sharpe",
        ]
        assert configs == [o for _, o in options]
        assert rows[0]["win_rate"] == 100.0 and rows[1]["profit"] == 900.0 / 4

    def test_the_current_configuration_follows_the_pair_across_the_grid(self):
        """Set from a square of the grid, the current configuration is
        outlined there. Changed in a setting the grid does not sweep it is
        still outlined at its values, starred; changed only in a field its
        model never reads, it is the square itself; with a value the grid does
        not have, it is nowhere."""
        from dataclasses import replace

        from agent_stonks import base_configs
        from ml_lab import app as ml_app

        record = self.record()
        spec = record["spec"]
        base_configs.set_base(asdict(tu.make_config(spec["base"], {"buy_k": 0.5})))
        assert ml_app._tuning_current_marks(spec, self.axes) == {
            "Current configuration": {"buy_k": 0.5},
        }
        moved = tu.make_config(spec["base"], {})
        base_configs.set_base(asdict(replace(moved, take_in_loss=not moved.take_in_loss)))
        assert ml_app._tuning_current_marks(spec, self.axes) == {
            "Current configuration*": {"buy_k": self.home},
        }
        place = ml_app._tuning_current_place(spec, self.axes)
        assert place["differ"] and "differs from this job in" in (
            ml_app._tuning_current_note(place)
        )
        assert moved.model_key == "highlow"  # GoodMoments settings mean nothing to it
        base_configs.set_base(asdict(replace(moved, gm_stop_raise=moved.gm_stop_raise + 0.05)))
        assert ml_app._tuning_current_marks(spec, self.axes) == {
            "Current configuration": {"buy_k": self.home},
        }
        base_configs.set_base(asdict(replace(moved, buy_k=0.4)))
        assert ml_app._tuning_current_marks(spec, self.axes) == {}
        assert "is not on this grid" in ml_app._tuning_current_note(
            ml_app._tuning_current_place(spec, self.axes)
        )

    def test_a_mark_frames_its_square_and_marks_sharing_one_nest_inward(self):
        from ml_lab import app as ml_app

        record = self.record()
        marks = ml_app._tuning_result_marks(record, {"buy_k": 0.5})
        axes = [*self.axes, {"name": "sell_k", "values": [0.3]}]
        on_2d = {label: {**o, "sell_k": 0.3} for label, o in marks.items()}
        cells = [
            {**cell, "overrides": {**cell["overrides"], "sell_k": 0.3}}
            for cell in tu.summed_cells(record)
        ]
        fig = ml_app._tuning_view_heatmap(cells, axes, on_2d, "t", None)
        legend = {
            t.name: (t.line.color, t.line.dash)
            for t in fig.data if t.type == "scatter" and t.mode == "lines"
        }
        assert list(legend) == [
            "Current configuration", "Best profit", "Best Sharpe", "Best win rate", "Selected",
        ]
        assert len(set(legend.values())) == len(legend)
        # Rows are buy 0.3, 0.5, home, 0.9 by index: home holds the current
        # settings and the best win rate, 0.5 the best Sharpe and the click.
        shapes = list(fig.layout.shapes)
        under, over = shapes[:len(shapes) // 2], shapes[len(shapes) // 2:]
        frames = [((s.y0 + s.y1) / 2, (s.y1 - s.y0) / 2, s.line.color) for s in over]
        assert [(round(y, 6), round(h, 2)) for y, h, _ in frames] == [
            (2, 0.47), (0, 0.47), (1, 0.47), (2, 0.34), (1, 0.34),
        ]
        assert [c for _, _, c in frames] == [c for c, _ in legend.values()]
        # Under every frame, first, a dark one a little wider: a pale frame
        # still shows on a pale square.
        assert {s.line.color for s in under} == {ml_app._TUNING_FRAME_UNDERLAY}
        assert [(s.x0, s.y0, s.x1, s.y1) for s in under] == [(s.x0, s.y0, s.x1, s.y1) for s in over]
        assert all(u.line.width > o.line.width for u, o in zip(under, over))


class TestPredictedRange:
    """The session-by-session chart boxes each session's predicted high and low
    behind its daily candle, from the model the shown configuration trades on."""

    def record(self):
        def cell(buy: float, profit: float, day: str) -> dict:
            return {**scored({"buy_k": buy}, profit), "daily": {day: profit}}

        record = job_record({
            "w1": [cell(0.3, 900.0, "2026-06-15"), cell(0.5, 400.0, "2026-06-15")],
            "w2": [cell(0.3, -700.0, "2026-06-22"), cell(0.5, 350.0, "2026-06-22")],
        })
        return tu.refresh_pick(record)

    def test_each_session_is_forecast_once_and_a_missing_one_is_a_note(self, monkeypatch):
        from ml_lab import app as ml_app

        asked = []

        def forecast(symbol, model_key, feed, day, signature):
            asked.append((symbol, model_key, day))
            if day == "2026-06-22":
                return {"high": None, "low": None, "made_at": None,
                        "problem": "no opening minutes", "overlay": "highlow_range"}
            return {"high": 210.0, "low": 200.0, "made_at": "09:34", "problem": "",
                    "overlay": "highlow_range"}

        monkeypatch.setattr(ml_app, "_tuning_forecast", forecast)
        monkeypatch.setattr(ml_app.sim_drift, "signature", lambda *a: ())
        record = self.record()
        record["spec"]["base"]["model_key"] = "highlow"
        found = ml_app._tuning_forecasts(record, {"buy_k": 0.3})
        assert sorted(asked) == [
            ("AAPL", "highlow", "2026-06-15"), ("AAPL", "highlow", "2026-06-22"),
        ]
        assert list(found["days"]) == ["2026-06-15"]
        assert found["overlay"] == "highlow_range"
        assert found["notes"] == [
            "No predicted range for 1 session(s) — 2026-06-22: no opening minutes"
        ]

    def test_the_box_runs_from_the_predicted_low_to_the_high(self, monkeypatch):
        from ml_lab import app as ml_app

        monkeypatch.setattr(
            ml_app, "_tuning_session_bars",
            lambda sym, feed, days: {d: {"o": 204.0, "h": 211.0, "l": 201.0, "c": 206.0}
                                     for d in days},
        )
        forecasts = {
            "days": {"2026-06-15": {"high": 210.0, "low": 200.0, "made_at": "09:34"}},
            "overlay": "highlow_range", "notes": [],
        }
        fig = ml_app._tuning_daily_chart(
            self.record(), chosen={"buy_k": 0.5}, forecasts=forecasts
        )
        [box] = [t for t in fig.data if t.name == "Predicted day range (HighLow)"]
        assert (list(box.x), list(box.base), list(box.y)) == (["2026-06-15"], [200.0], [10.0])
        assert box.yaxis == "y2"
        assert "actual 201.00 – 211.00" in box.customdata[0]
        # Under the candles, which are drawn over it.
        names = [t.name for t in fig.data]
        assert names.index(box.name) < names.index("AAPL daily")


class TestProfitSpread:
    """The histogram of the selected configuration's session profits, under
    its session-by-session chart (ml_lab/app.py)."""

    def record(self):
        def cell(buy: float, daily: dict, bought: set) -> dict:
            return {**scored({"buy_k": buy}, sum(daily.values()), days=len(daily)),
                    "daily": daily,
                    "day_counts": {d: {"buys": 1, "sells": 1, "round_trips": 1, "wins": 1}
                                   for d in bought}}

        return tu.refresh_pick(job_record({
            "w1": [cell(0.3, {"2026-06-15": 120.0, "2026-06-16": 0.0, "2026-06-17": -35.0},
                        {"2026-06-15", "2026-06-17"}),
                   cell(0.5, {"2026-06-15": 10.0}, {"2026-06-15"})],
            "w2": [cell(0.3, {"2026-06-22": 60.0, "2026-06-23": -0.0}, {"2026-06-22"}),
                   cell(0.5, {"2026-06-22": 5.0}, {"2026-06-22"})],
        }))

    def test_a_session_bought_on_is_read_off_its_fills_or_else_its_profit(self):
        cell = {**scored({}, 10.0), "daily": {"a": 0.0, "b": 10.0},
                "day_counts": {"a": {"buys": 1}, "b": {"buys": 1}}}
        assert tu.traded_sessions(cell) == {"a", "b"}  # bought and closed flat
        del cell["day_counts"]
        assert tu.traded_sessions(cell) == {"b"}
        assert tu.traded_sessions({"overrides": {}, "invalid": "no"}) == set()

    def test_every_session_of_every_dataset_is_binned_with_no_trades_apart(self):
        from ml_lab import app as ml_app

        fig = ml_app._tuning_profit_histogram(self.record(), {"buy_k": 0.3})
        bars = {t.name: t for t in fig.data if t.type == "bar"}
        assert set(bars) == {"Losing sessions", "Winning sessions", "No trade"}
        # $155 over 3 sessions bought on: $20 bins, $0 on an edge -- the loss
        # in the bin under it, the wins over it.
        assert list(bars["Losing sessions"].x) == [-30.0]
        assert list(bars["Winning sessions"].x) == [70.0, 130.0]
        assert list(bars["Winning sessions"].y) == [1, 1]
        assert bars["Winning sessions"].customdata[1][0] == "+$120 to +$140"
        assert (list(bars["No trade"].x), list(bars["No trade"].y)) == ([0.0], [2])
        assert {"2026-06-16", "2026-06-23"} <= set(
            bars["No trade"].customdata[0][0].split(", ")
        )
        # Mean and median over every session, the idle ones too.
        lines = {t.name.split()[0]: t.x[0] for t in fig.data if t.type == "scatter"}
        assert lines == {"Mean": pytest.approx(29.0), "Median": 0.0}

    def test_bin_widths_are_round_numbers(self):
        from ml_lab import app as ml_app

        assert ml_app._tuning_bin_width(155.0, 3) == 20.0     # 8 bins at least
        assert ml_app._tuning_bin_width(2000.0, 25) == 200.0  # 10 bins
        assert ml_app._tuning_bin_width(1000.0, 100) == 50.0  # 20 bins
        assert ml_app._tuning_bin_width(30.0, 9) == 5.0       # 3.75 is nearer 5 than 2.5
        assert ml_app._tuning_bin_width(0.0, 1) == 0.01

    def test_nothing_scored_draws_nothing(self):
        from ml_lab import app as ml_app

        assert ml_app._tuning_profit_histogram(self.record(), {"buy_k": 0.9}) is None


# --- scoring ----------------------------------------------------------------


def et(day: date, hhmm: str) -> str:
    hour, minute = map(int, hhmm.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=MARKET_TZ).isoformat()


class TestScore:
    def result(self):
        return SimpleNamespace(
            starting_cash=10_000.0,
            final_value=10_150.0,
            equity=[
                {"ts": et(TUNE_DAY, "09:31"), "value": 10_000.0},
                {"ts": et(TUNE_DAY, "15:59"), "value": 10_200.0},
                {"ts": et(TEST_DAY, "15:59"), "value": 10_150.0},
            ],
            decisions=[
                {"action": "buy", "status": "filled", "ts": et(TUNE_DAY, "10:00")},
                {"action": "sell", "status": "filled", "ts": et(TUNE_DAY, "11:00")},
                {"action": "buy", "status": "filled", "ts": et(TEST_DAY, "10:00")},
                {"action": "buy", "status": "rejected", "ts": et(TEST_DAY, "10:05")},
            ],
            agent_log=[
                {"type": "error", "ts": et(TEST_DAY, "09:35"),
                 "text": "Apple Trader cannot forecast today's AAPL range"},
            ],
            error=None,
        )

    def test_daily_profit_is_the_change_in_marked_equity(self):
        scored = tu.score(self.result(), [TUNE_DAY, TEST_DAY, date(2026, 6, 17)])
        assert scored["daily"] == {
            "2026-06-15": 200.0, "2026-06-16": -50.0, "2026-06-17": 0.0,
        }
        assert (scored["days_up"], scored["days_down"], scored["days"]) == (1, 1, 3)
        assert (scored["worst_day"], scored["best_day"]) == (-50.0, 200.0)

    def test_trades_count_filled_entries_and_the_days_they_were_on(self):
        scored = tu.score(self.result(), [TUNE_DAY, TEST_DAY])
        assert (scored["trades"], scored["sells"], scored["days_traded"]) == (2, 1, 2)

    def test_profit_return_and_unforecastable_days(self):
        scored = tu.score(self.result(), [TUNE_DAY, TEST_DAY])
        assert scored["profit"] == 150.0 and scored["return_pct"] == pytest.approx(1.5)
        assert scored["no_forecast_days"] == ["2026-06-16"]

    def test_a_session_sat_out_is_named_apart_from_one_not_forecast(self):
        result = self.result()
        result.agent_log.append({
            "type": "analysis", "ts": et(TUNE_DAY, "09:35"),
            "text": "Apple Trader sits out AAPL's session today — CPI release (...).",
        })
        scored = tu.score(result, [TUNE_DAY, TEST_DAY])
        assert scored["sat_out_days"] == ["2026-06-15"]
        assert scored["no_forecast_days"] == ["2026-06-16"]

    def test_fills_without_cash_or_position_leave_round_trips_uncounted(self):
        scored = tu.score(self.result(), [TUNE_DAY, TEST_DAY])
        assert scored["round_trips"] is None and tu.win_rate(scored) is None

    def test_each_days_fills_are_counted_on_their_day(self):
        result = self.result()
        cash = [9_000.0, 10_200.0, 1_000.0]
        position = [10, 0, 90]
        for decision, c, p in zip(result.decisions[:3], cash, position):
            decision.update(cash_after=c, position_after=p)
        scored = tu.score(result, [TUNE_DAY, TEST_DAY])
        assert scored["day_counts"] == {
            "2026-06-15": {"buys": 1, "sells": 1, "round_trips": 1, "wins": 1},
            "2026-06-16": {"buys": 1, "sells": 0, "round_trips": 0, "wins": 0},
        }

    def test_day_counts_have_no_round_trips_where_none_are_counted(self):
        scored = tu.score(self.result(), [TUNE_DAY, TEST_DAY])
        assert scored["day_counts"]["2026-06-15"] == {
            "buys": 1, "sells": 1, "round_trips": None, "wins": None,
        }


class TestSittingOut:
    """A job read as if its configurations had sat some sessions out
    (`exclude_days`, `without_days`): the special-days switches."""

    DAYS = ("2026-06-15", "2026-06-16", "2026-06-17")

    def cell(self, profits, counts=True, **fields):
        daily = dict(zip(self.DAYS, profits))
        cell = {
            **scored({"buy_k": 0.3}, sum(profits)),
            "return_pct": sum(profits) / 100.0, "days": 3,
            "days_traded": sum(1 for p in profits if p), "trades": 4, "sells": 3,
            "round_trips": 3, "wins": 2, "daily": daily,
            "days_up": sum(1 for p in profits if p > 0),
            "days_down": sum(1 for p in profits if p < 0),
            "worst_day": min(profits), "best_day": max(profits), **fields,
        }
        if counts:
            cell["day_counts"] = {
                "2026-06-15": {"buys": 2, "sells": 1, "round_trips": 1, "wins": 1},
                "2026-06-16": {"buys": 1, "sells": 1, "round_trips": 1, "wins": 0},
                "2026-06-17": {"buys": 1, "sells": 1, "round_trips": 1, "wins": 1},
            }
        return cell

    def test_a_day_left_out_makes_nothing_and_still_counts_as_a_session(self):
        out = tu.exclude_days(self.cell([300.0, -500.0, 100.0]), ["2026-06-16"], 10_000.0)
        assert out["profit"] == pytest.approx(400.0)
        assert out["return_pct"] == pytest.approx(-1.0 + 5.0)
        assert out["daily"] == {"2026-06-15": 300.0, "2026-06-16": 0.0, "2026-06-17": 100.0}
        assert out["days"] == 3 and tu.daily_profit(out) == pytest.approx(400.0 / 3)
        assert (out["days_up"], out["days_down"]) == (2, 0)
        assert (out["worst_day"], out["best_day"]) == (0.0, 300.0)
        assert out["excluded_days"] == ["2026-06-16"]

    def test_its_fills_come_out_of_the_counts(self):
        out = tu.exclude_days(self.cell([300.0, -500.0, 100.0]), ["2026-06-16"], 10_000.0)
        assert (out["days_traded"], out["trades"], out["sells"]) == (2, 3, 2)
        assert (out["round_trips"], out["wins"]) == (2, 2)
        assert "2026-06-16" not in out["day_counts"]

    def test_a_cell_without_day_counts_reads_days_traded_off_its_profits(self):
        """Its trades and round trips on that day are not known, so they are
        not guessed: the table leaves them blank."""
        cell = self.cell([300.0, -500.0, 100.0], counts=False)
        out = tu.exclude_days(cell, ["2026-06-16"], 10_000.0)
        assert out["days_traded"] == 2 and out["profit"] == pytest.approx(400.0)
        assert out["trades"] is None and out["round_trips"] is None and tu.win_rate(out) is None

    def test_a_day_not_traded_changes_nothing(self):
        cell = self.cell([300.0, 0.0, 100.0], counts=False)
        assert tu.exclude_days(cell, ["2026-06-16"], 10_000.0) is cell
        refused = {"overrides": {}, "invalid": "no"}
        assert tu.exclude_days(refused, ["2026-06-16"], 10_000.0) is refused

    def test_a_sum_with_unknown_trades_has_none(self):
        total = tu.combine({"buy_k": 0.3}, [
            {**scored({"buy_k": 0.3}, 10.0), "trades": None},
            scored({"buy_k": 0.3}, 20.0),
        ])
        assert total["trades"] is None and total["profit"] == pytest.approx(30.0)

    def test_the_job_is_reread_with_the_pick_and_the_days_off_rule(self):
        """The 0.3 cell made its money on the day left out, so the pick moves
        to 0.5; the base sits the kind out from then on, in the rule's order."""
        bumpy = {**self.cell([900.0, -100.0, 0.0]), "overrides": {"buy_k": 0.3}}
        steady = {**self.cell([200.0, 200.0, 100.0]), "overrides": {"buy_k": 0.5}}
        record = job_record({"w1": [bumpy, steady]}, starting_cash=10_000.0)
        record["spec"]["base"]["skip_events"] = ["geo"]
        record = tu.refresh_pick(record)
        assert record["best"]["overrides"] == {"buy_k": 0.3}
        read = tu.without_days(record, {"2026-06-15"}, ["cpi"])
        assert read["best"]["overrides"] == {"buy_k": 0.5}
        assert read["best"]["profit"] == pytest.approx(300.0)
        assert read["spec"]["base"]["skip_events"] == ["cpi", "geo"]
        assert read["excluded_days"] == ["2026-06-15"]
        # The stored record is left as it was.
        assert record["best"]["overrides"] == {"buy_k": 0.3}
        assert record["spec"]["base"]["skip_events"] == ["geo"]
        assert record["cells"]["w1"][0]["profit"] == pytest.approx(800.0)

    def test_nothing_left_out_is_the_job_itself(self):
        record = job_record({"w1": [scored({"buy_k": 0.3}, 1.0)]})
        assert tu.without_days(record, set(), []) is record

    def test_the_configuration_shown_sits_the_kind_out(self):
        record = job_record({"w1": [scored({"buy_k": 0.3}, 1.0)]}, starting_cash=10_000.0)
        record["spec"]["base"]["skip_events"] = []
        read = tu.without_days(record, {"2026-06-15"}, ["nfp", "earnings"])
        assert tu.make_config(read["spec"]["base"], {"buy_k": 0.3}).skip_events == (
            "earnings", "nfp",
        )


class TestDroppingDays:
    """The breach-day switches (2026-12-03) read a job over the sessions the
    tape did -- or did not -- trade outside the morning forecast. No
    configuration can sit out a day it learns the kind of at 10:15, so those
    sessions are not sat out but dropped: they leave the count as well
    (`exclude_days(..., drop=True)`, `without_days(..., drop=True)`)."""

    DAYS = TestSittingOut.DAYS
    cell = TestSittingOut.cell

    def test_a_dropped_day_leaves_the_count(self):
        out = tu.exclude_days(
            self.cell([300.0, -500.0, 100.0]), ["2026-06-16"], 10_000.0, drop=True,
        )
        assert out["profit"] == pytest.approx(400.0)
        assert out["daily"] == {"2026-06-15": 300.0, "2026-06-17": 100.0}
        assert out["days"] == 2 and tu.daily_profit(out) == pytest.approx(200.0)
        assert (out["worst_day"], out["best_day"]) == (100.0, 300.0)
        assert out["dropped_days"] == ["2026-06-16"] and "excluded_days" not in out
        assert (out["days_traded"], out["trades"]) == (2, 3)

    def test_a_day_that_did_not_trade_still_leaves_the_count(self):
        """Sat out it would change nothing; dropped it is one session fewer."""
        cell = self.cell([300.0, 0.0, 100.0], counts=False)
        out = tu.exclude_days(cell, ["2026-06-16"], 10_000.0, drop=True)
        assert out["days"] == 2 and out["profit"] == pytest.approx(400.0)
        assert out["days_traded"] == 2 and out["trades"] == cell["trades"]

    def test_a_day_the_cell_never_replayed_changes_nothing(self):
        cell = self.cell([300.0, -500.0, 100.0])
        assert tu.exclude_days(cell, ["2026-07-01"], 10_000.0, drop=True) is cell

    def test_the_job_is_reread_over_the_other_sessions_and_the_rule_is_left(self):
        bumpy = {**self.cell([900.0, -100.0, 0.0]), "overrides": {"buy_k": 0.3}}
        steady = {**self.cell([200.0, 200.0, 100.0]), "overrides": {"buy_k": 0.5}}
        record = job_record({"w1": [bumpy, steady]}, starting_cash=10_000.0)
        record["spec"]["base"]["skip_events"] = ["geo"]
        record = tu.refresh_pick(record)
        read = tu.without_days(record, {"2026-06-15"}, drop=True)
        assert read["best"]["overrides"] == {"buy_k": 0.5}
        assert read["dropped_days"] == ["2026-06-15"] and "excluded_days" not in read
        # Nothing for the days-off rule: the base trades as it did.
        assert read["spec"]["base"]["skip_events"] == ["geo"]
        assert record["cells"]["w1"][0]["days"] == 3

    def test_both_kinds_of_switch_read_together(self):
        """A special day sat out, then a breach day dropped from what is left."""
        steady = {**self.cell([200.0, 200.0, 100.0]), "overrides": {"buy_k": 0.5}}
        record = tu.refresh_pick(job_record({"w1": [steady]}, starting_cash=10_000.0))
        read = tu.without_days(record, {"2026-06-15"}, ["cpi"])
        read = tu.without_days(read, {"2026-06-17"}, drop=True)
        [cell] = read["cells"]["w1"]
        assert cell["daily"] == {"2026-06-15": 0.0, "2026-06-16": 200.0}
        assert cell["days"] == 2 and cell["profit"] == pytest.approx(200.0)
        assert read["excluded_days"] == ["2026-06-15"]
        assert read["dropped_days"] == ["2026-06-17"]


class TestTradingCost:
    """A job read with spread and slippage taken out of its stored replays
    (`with_cost`, `with_trading_cost`): the Tuning tab's setting (2026-12-29).
    A replay fills at a bar's close and pays only Alpaca's fees."""

    DAYS = TestSittingOut.DAYS
    cell = TestSittingOut.cell

    def costed(self, cell, bps=1.0, pct=95.0, cash=100_000.0):
        return tu.with_cost(cell, pct, cash, bps)

    def day(self, buys, trips, **fields):
        """A cell of one flat session with these fills."""
        return {
            **scored({"buy_k": 0.3}, 0.0, days=1, traded=1), "daily": {"2026-06-15": 0.0},
            "round_trips": trips, "wins": 0, "trades": buys,
            "day_counts": {"2026-06-15": {
                "buys": buys, "sells": trips, "round_trips": trips, "wins": 0}},
            **fields,
        }

    def test_a_round_trip_pays_both_sides_of_its_position(self):
        """95% of $100,000 bought and sold again at 1 bp: $9.50 twice."""
        assert self.costed(self.day(1, 1))["profit"] == pytest.approx(-19.0)
        assert self.costed(self.day(3, 3))["profit"] == pytest.approx(-57.0)
        assert self.costed(self.day(1, 1), bps=2.5)["profit"] == pytest.approx(-47.5)

    def test_a_second_buy_spends_only_the_cash_the_first_left(self):
        """Buying again lower takes the position size of what is left: 95% and
        then 95% of the other 5%, not two whole positions."""
        assert self.costed(self.day(2, 1))["profit"] == pytest.approx(-19.95)
        assert self.costed(self.day(2, 1), pct=50.0)["profit"] == pytest.approx(-15.0)

    def test_a_position_not_closed_that_day_still_pays(self):
        assert self.costed(self.day(1, 0))["profit"] == pytest.approx(-19.0)

    def test_each_session_pays_for_its_own_fills(self):
        """The second session is sized off what the first left in the account."""
        cell = self.cell([10_000.0, -500.0, 0.0], return_pct=9.5)
        cell["day_counts"].pop("2026-06-17")
        cell["day_counts"]["2026-06-15"]["buys"] = 1
        out = self.costed(cell)
        assert out["daily"] == pytest.approx(
            {"2026-06-15": 9_981.0, "2026-06-16": -520.9, "2026-06-17": 0.0})
        assert out["profit"] == pytest.approx(9_500.0 - 39.9)
        assert out["return_pct"] == pytest.approx(9.5 - 0.0399)
        assert (out["worst_day"], out["best_day"]) == (-520.9, 9_981.0)
        assert (out["trades"], out["round_trips"], out["wins"]) == (4, 3, 2)

    def test_a_session_it_turns_into_a_loss_is_counted_down(self):
        out = self.costed(self.cell([15.0, 300.0, 0.0]))
        assert (out["days_up"], out["days_down"]) == (1, 2)

    def test_a_cell_without_day_counts_shares_its_fills_over_the_days_it_traded(self):
        cell = self.cell([300.0, 0.0, 100.0], counts=False, trades=2, round_trips=2)
        out = self.costed(cell)
        assert out["daily"]["2026-06-15"] == pytest.approx(281.0)
        assert out["daily"]["2026-06-16"] == 0.0
        assert out["profit"] == pytest.approx(400.0 - 38.06, abs=0.01)

    def test_nothing_to_charge_is_the_cell_itself(self):
        cell = self.cell([300.0, -500.0, 100.0])
        assert self.costed(cell, bps=0.0) is cell
        idle = self.cell([0.0, 0.0, 0.0], counts=False, trades=0, round_trips=0)
        assert self.costed(idle) is idle
        refused = {"overrides": {}, "invalid": "no"}
        assert self.costed(refused) is refused and self.costed(None) is None

    def test_the_cell_itself_is_left_alone(self):
        cell = self.cell([300.0, -500.0, 100.0])
        before = json.dumps(cell)
        self.costed(cell)
        assert json.dumps(cell) == before

    def busy_and_calm(self) -> dict:
        """0.3 makes more over ten round trips, 0.5 a little less over one."""
        busy = {**self.day(10, 10), "profit": 1_000.0, "daily": {"2026-06-15": 1_000.0}}
        calm = {**self.day(1, 1), "profit": 900.0, "daily": {"2026-06-15": 900.0},
                "overrides": {"buy_k": 0.5}}
        record = job_record({"w1": [busy, calm]}, starting_cash=100_000.0)
        record["spec"]["base"]["position_pct"] = 95.0
        record["baseline"]["w1"] = self.day(1, 1)
        return tu.refresh_pick(record)

    def test_the_job_is_reread_with_the_pick(self):
        record = self.busy_and_calm()
        assert record["best"]["overrides"] == {"buy_k": 0.3}
        read = tu.with_trading_cost(record, 1.0)
        assert read["best"]["overrides"] == {"buy_k": 0.5}
        assert tu.summed_cell(read, {"buy_k": 0.3})["profit"] == pytest.approx(810.0)
        assert tu.summed_baseline(read)["profit"] == pytest.approx(-19.0)
        # The stored record, and what the configuration trades, are as they were.
        assert record["best"]["overrides"] == {"buy_k": 0.3}
        assert record["cells"]["w1"][0]["profit"] == 1_000.0
        assert read["spec"] == record["spec"]
        assert tu.with_trading_cost(record, 0.0) is record

    def test_a_swept_position_size_is_the_cells_own(self):
        cells = [{**self.day(1, 1), "overrides": {"position_pct": pct}} for pct in (50.0, 95.0)]
        record = job_record(
            {"w1": cells}, axes=[{"name": "position_pct", "values": [50.0, 95.0]}],
            starting_cash=100_000.0,
        )
        read = tu.with_trading_cost(record, 1.0)
        assert [c["profit"] for c in read["cells"]["w1"]] == pytest.approx([-10.0, -19.0])

    def test_a_session_sat_out_pays_nothing(self):
        record = job_record(
            {"w1": [self.cell([300.0, -500.0, 100.0])]}, starting_cash=100_000.0)
        record["spec"]["base"]["position_pct"] = 95.0
        read = tu.without_days(tu.with_trading_cost(record, 1.0), {"2026-06-16"})
        [cell] = read["cells"]["w1"]
        assert cell["daily"]["2026-06-16"] == 0.0
        assert cell["profit"] == pytest.approx(cell["daily"]["2026-06-15"] + cell["daily"]["2026-06-17"])

    def test_a_jobs_name_is_read_after_it(self):
        record = self.busy_and_calm()
        assert tu.headline(record)["profit"]["overrides"] == {"buy_k": 0.3}
        after = tu.headline(record, bps=1.0)
        assert after["profit"]["overrides"] == {"buy_k": 0.5}
        assert after["profit"]["profit"] == pytest.approx(881.0)
        assert tu.headline(record, {"2026-06-15"}, bps=1.0)["profit"]["profit"] == 0.0

    def test_a_jobs_name_reads_what_its_results_open_on(self):
        """The name is summed without building the views the results are read
        through, so it has to come to the same combinations and numbers."""
        cells = [
            {**self.cell([300.0, -500.0, 100.0 * i]), "overrides": {"buy_k": k}}
            for i, k in enumerate((0.3, 0.5))
        ]
        record = job_record({"w1": cells, "w2": cells}, starting_cash=100_000.0)
        for days in ((), {"2026-06-16"}):
            for bps in (0.0, 1.0):
                results = tu.without_days(tu.with_trading_cost(record, bps), days)
                name, shown = tu.headline(record, days, bps), tu.bests(results)
                assert (name["profit"], name["sharpe"]) == (shown["profit"], shown["sharpe"])


class TestBreachAxes:
    """The three breach settings of 2026-12-03 as tuning axes: how much of the
    Brownian reach an extension adds, whether it shrinks with the time left,
    and whether a buy level an update moved onto the price waits for a dip."""

    def test_the_reach_is_a_number_from_none_to_three_times(self):
        reach = tu.TUNABLES["breach_reach_k"]
        assert (reach.minimum, reach.maximum) == (0.0, 3.0)
        assert tu.axis_values("breach_reach_k", 0.25, 1.0, 0.25) == [0.25, 0.5, 0.75, 1.0]

    @pytest.mark.parametrize("name", ["breach_decay", "breach_rearm"])
    def test_a_switch_is_a_rule_axis_of_off_and_on(self, name):
        assert tu.CHOICES[name].options == (False, True)
        assert (tu.axis_tick(name, False), tu.axis_tick(name, True)) == ("off", "on")
        assert name in tu.SWEEPABLE and "breach_reach_k" in tu.SWEEPABLE

    @pytest.mark.parametrize("name", ["breach_decay", "breach_rearm"])
    def test_a_cell_gets_a_real_switch(self, name):
        base = {**spec()["base"], "breach_update": "brownian"}
        assert getattr(tu.make_config(base, {name: True}), name) is True
        assert getattr(tu.make_config(base, {name: False}), name) is False

    def test_a_grid_of_them_is_their_product(self):
        configs, refused = tu.expand(
            AppleTraderConfig(ticker=TICKER, breach_update="brownian"),
            [{"name": "breach_reach_k", "values": [0.5, 1.0]},
             {"name": "breach_decay", "values": [False, True]}],
        )
        assert not refused
        assert {(c.breach_reach_k, c.breach_decay) for c in configs} == {
            (0.5, False), (0.5, True), (1.0, False), (1.0, True),
        }
        from agent_stonks.apple_trader import config_signature

        assert len({config_signature(c) for c in configs}) == 4


class TestReplayInputs:
    def test_days_off_make_a_run_read_the_calendar_and_its_own_days_verdicts(self):
        from agent_stonks import event_days

        days = [str(TUNE_DAY), str(TEST_DAY)]
        with_days = tu._replay_inputs(AppleTraderConfig(ticker=TICKER), days, "yfinance")
        without = tu._replay_inputs(AppleTraderConfig(ticker=TICKER, skip_events=()), days, "yfinance")
        added = set(with_days) - set(without)
        assert event_days.CALENDAR_PATH in added
        assert {event_days.verdicts_path(TUNE_DAY), event_days.verdicts_path(TEST_DAY)} <= added
        # Only its own sessions': a verdict written this morning stales no old run.
        assert event_days.verdicts_path(date(2026, 10, 5)) not in added

    def test_the_gamma_rule_makes_a_run_read_its_days_kept_net_gamma(self):
        from agent_stonks import gamma_history

        days = [str(TUNE_DAY), str(TEST_DAY)]
        off = AppleTraderConfig(ticker=TICKER, skip_events=(), no_buy_down_negative_gamma=False)
        on = AppleTraderConfig(ticker=TICKER, skip_events=(), no_buy_down_negative_gamma=True)
        added = set(tu._replay_inputs(on, days, "yfinance")) - set(tu._replay_inputs(off, days, "yfinance"))
        assert added == {
            gamma_history.kept_path(TICKER, "1Min", str(TUNE_DAY)),
            gamma_history.kept_path(TICKER, "1Min", str(TEST_DAY)),
        }


class TestRoundTrips:
    """A round trip is flat to flat, fees included, however many fills it took."""

    @staticmethod
    def fill(action, cash_after, position_after):
        return {"action": action, "status": "filled",
                "cash_after": cash_after, "position_after": position_after}

    def test_a_laddered_entry_and_a_partial_take_are_one_round_trip(self):
        fills = [
            self.fill("buy", 5_000.0, 50),     # opens from 10,000
            self.fill("buy", 3_000.0, 70),     # a rung lower
            self.fill("sell", 6_100.0, 40),    # partial take
            self.fill("sell", 10_050.0, 0),    # flat: +50
        ]
        assert tu._round_trips(fills, 10_000.0) == (1, 1)

    def test_each_trip_is_measured_from_the_cash_it_opened_with(self):
        fills = [
            self.fill("buy", 5_000.0, 50),
            self.fill("sell", 9_900.0, 0),     # −100
            self.fill("buy", 4_900.0, 50),
            self.fill("sell", 9_920.0, 0),     # +20 on the 9,900 it opened with
            self.fill("buy", 4_920.0, 50),
            self.fill("sell", 9_919.0, 0),     # −1, fees ate it
        ]
        assert tu._round_trips(fills, 10_000.0) == (3, 1)

    def test_a_position_still_open_at_the_end_is_not_a_round_trip(self):
        fills = [
            self.fill("buy", 5_000.0, 50),
            self.fill("sell", 10_100.0, 0),
            self.fill("buy", 5_100.0, 50),
        ]
        assert tu._round_trips(fills, 10_000.0) == (1, 1)

    def test_no_round_trips_is_no_win_rate_not_zero(self):
        assert tu._round_trips([], 10_000.0) == (0, 0)
        assert tu.win_rate({"round_trips": 0, "wins": 0}) is None
        assert tu.win_rate({"round_trips": 3, "wins": 2}) == pytest.approx(66.7)


# --- the job store ----------------------------------------------------------


@pytest.fixture()
def tuning_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tu, "TUNING_DIR", tmp_path / "tuning")
    return tmp_path / "tuning"


class TestKeptRecords:
    """ML Lab's page keeps each parsed job, and what is worked out of it,
    until the job's file changes (`keep_parsed_records`); nothing else does."""

    @pytest.fixture(autouse=True)
    def kept(self, tuning_dir):
        tu.keep_parsed_records()
        yield
        tu.keep_parsed_records(False)

    def write(self, profit=900.0, job_id="j") -> dict:
        record = job_record({
            "w1": [scored({"buy_k": 0.3}, profit), scored({"buy_k": 0.5}, 400.0)],
        })
        record["job_id"] = job_id
        tu._write(tu.refresh_pick(record))
        return record

    def listed(self, job_id="j") -> dict:
        return next(j for j in tu.list_jobs() if j["job_id"] == job_id)

    def test_an_unchanged_file_is_parsed_once(self):
        self.write()
        assert self.listed() is self.listed()

    def test_a_written_file_is_read_again(self):
        self.write()
        first = self.listed()
        self.write(profit=-1234.5)
        again = self.listed()
        assert again is not first
        assert tu.summed_cells(again)[0]["profit"] == -1234.5

    def test_what_is_worked_out_goes_with_the_file(self):
        self.write()
        job = self.listed()
        summed, best = tu.summed_cells(job), tu.bests(job)
        assert tu.summed_cells(job) is summed and tu.bests(job) is best
        assert tu.headline(job) is tu.headline(job)
        self.write(profit=-1234.5)
        job = self.listed()
        assert tu.summed_cells(job) is not summed
        assert tu.headline(job)["profit"]["overrides"] == {"buy_k": 0.5}

    def test_a_headline_keeps_no_view(self):
        """Every job's name is drawn at once: the views kept are for the jobs
        being read, so a name's sessions left out must not take their place."""
        self.write()
        job = self.listed()
        day = TUNE_DAY.isoformat()
        first = tu.headline(job, {day})
        assert tu.headline(job, {day}) is first and not tu._views
        assert tu.headline(job) is not first  # other sessions, another reading

    def test_a_record_not_kept_is_worked_out_afresh(self):
        """`get_job` parses afresh for the write paths, and a derived job or a
        record built in memory has no file to version."""
        self.write()
        listed, fresh = self.listed(), tu.get_job("j")
        assert fresh is not listed and fresh == listed
        assert tu.summed_cells(fresh) is not tu.summed_cells(fresh)
        loose = job_record({"w1": [scored({"buy_k": 0.3}, 1.0)]})
        assert tu.summed_cells(loose) is not tu.summed_cells(loose)

    def test_a_memo_depending_on_another_file_is_redone_when_it_changes(self):
        self.write()
        job, made = self.listed(), []

        def work():
            made.append(1)
            return len(made)

        assert tu.kept_memo(job, "x", work, depends=1) == 1
        assert tu.kept_memo(job, "x", work, depends=1) == 1
        assert tu.kept_memo(job, "x", work, depends=2) == 2

    def test_a_view_without_days_is_kept_beside_its_record(self):
        self.write()
        job = self.listed()
        view = tu.without_days(job, {"2026-06-15"}, ["earnings"])
        assert tu.without_days(job, {"2026-06-15"}, ["earnings"]) is view
        assert "earnings" in view["spec"]["base"]["skip_events"]
        assert view["excluded_days"] == ["2026-06-15"]
        assert tu.summed_cells(view) is tu.summed_cells(view)
        # Its pick is read as it is built, as a fresh view's would be.
        assert view["best"] == tu.refresh_pick(dict(view))["best"]
        nested = tu.without_days(view, {"2026-06-16"}, drop=True)
        assert tu.without_days(view, {"2026-06-16"}, drop=True) is nested

        self.write(profit=-1234.5)
        job = self.listed()
        assert tu.without_days(job, {"2026-06-15"}, ["earnings"]) is not view
        # The old views went with the old record.
        assert tu.summed_cells(nested) is not tu.summed_cells(nested)

    def test_a_view_after_trading_costs_is_kept_beside_its_record(self):
        self.write()
        job = self.listed()
        view = tu.with_trading_cost(job, 1.0)
        assert tu.with_trading_cost(job, 1.0) is view
        assert tu.with_trading_cost(job, 2.0) is not view
        days_out = tu.without_days(view, {"2026-06-15"}, ["cpi"])
        assert tu.without_days(view, {"2026-06-15"}, ["cpi"]) is days_out
        kept = list(tu._views)
        named = tu.headline(job, bps=1.0)
        assert tu.headline(job, bps=1.0) is named and tu._views == kept
        assert tu.headline(job, bps=2.0) is not named

    def test_only_the_last_views_are_kept(self, monkeypatch):
        monkeypatch.setattr(tu, "_KEPT_VIEWS", 2)
        self.write()
        job = self.listed()
        views = [tu.without_days(job, {f"2026-06-1{i}"}, ["cpi"]) for i in range(3)]
        assert tu.without_days(job, {"2026-06-12"}, ["cpi"]) is views[2]
        assert tu.without_days(job, {"2026-06-10"}, ["cpi"]) is not views[0]

    def test_a_dead_worker_is_noticed_without_a_write(self, monkeypatch):
        record = self.write()
        record.update(status=tu.RUNNING, pid=os.getpid())
        tu._write(record)
        assert self.listed()["status"] == tu.RUNNING
        monkeypatch.setattr(tu, "_pid_alive", lambda pid: False)
        job = self.listed()
        assert job["status"] == tu.FAILED and "died" in job["error"]

    def test_a_deleted_job_is_forgotten(self):
        self.write()
        self.write(job_id="k")
        assert {j["job_id"] for j in tu.list_jobs()} == {"j", "k"}
        tu.delete_job("k")
        assert [j["job_id"] for j in tu.list_jobs()] == ["j"]
        assert [p.stem for p in tu._parsed] == ["j"]

    def test_workers_and_sweeps_parse_afresh(self):
        tu.keep_parsed_records(False)
        self.write()
        assert self.listed() is not self.listed()


class TestStore:
    def test_a_job_whose_worker_is_gone_is_failed_not_stuck(self, tuning_dir):
        record = tu.submit(spec(), launch=False)
        record["pid"] = 2 ** 22 + 12345  # no such process
        tu._write(record)
        [job] = tu.list_jobs()
        assert job["status"] == tu.FAILED and "died" in job["error"]

    def test_an_invalid_spec_is_never_stored(self, tuning_dir):
        with pytest.raises(ValueError):
            tu.submit(spec(axes=[]), launch=False)
        assert tu.list_jobs() == []

    def test_a_dataset_is_removed_with_its_cells_and_the_pick_re_read(self, tuning_dir):
        record = job_record({
            "w1": [scored({"buy_k": 0.3}, 900.0), scored({"buy_k": 0.5}, 400.0)],
            "w2": [scored({"buy_k": 0.3}, -700.0), scored({"buy_k": 0.5}, 350.0)],
        })
        tu._write(tu.refresh_pick(record))
        assert record["best"]["overrides"] == {"buy_k": 0.5}
        after = tu.remove_dataset("j", "w2")
        assert tu.dataset_names(after["spec"]) == ["w1"] and set(after["cells"]) == {"w1"}
        assert after["best"]["overrides"] == {"buy_k": 0.3}
        assert after["progress"] == {"done": 3, "total": 3, "reused": 0}
        assert tu.get_job("j")["best"]["overrides"] == {"buy_k": 0.3}

    def test_the_last_dataset_is_not_removed(self, tuning_dir):
        tu._write(job_record({"w1": [scored({"buy_k": 0.3}, 1.0)]}))
        with pytest.raises(ValueError, match="at least one dataset"):
            tu.remove_dataset("j", "w1")

    def test_a_running_job_is_not_changed(self, tuning_dir):
        record = job_record({"w1": [], "w2": []})
        record.update(status=tu.RUNNING, pid=os.getpid())
        tu._write(record)
        with pytest.raises(ValueError, match="still running"):
            tu.remove_dataset("j", "w2")
        with pytest.raises(ValueError, match="still running"):
            tu.add_dataset("j", dataset("w3"), runs=[], launch=False)

    def test_removing_what_a_stopped_job_never_finished_finishes_it(self, tuning_dir):
        record = job_record({
            "w1": [scored({"buy_k": 0.3}, 1.0), scored({"buy_k": 0.5}, 2.0)],
            "w2": [scored({"buy_k": 0.3}, 1.0)],
        })
        record.update(status=tu.FAILED, error=tu.STOPPED_ERROR)
        tu._write(record)
        after = tu.remove_dataset("j", "w2")
        assert after["status"] == tu.FINISHED and after["error"] is None

    def test_a_dataset_is_added_with_the_jobs_own_settings(self, tuning_dir):
        tu._write(tu.refresh_pick(job_record({
            "w1": [scored({"buy_k": 0.3}, 1.0), scored({"buy_k": 0.5}, 2.0)],
        })))
        record = tu.add_dataset("j", dataset("w2", TEST_DAY), runs=[], launch=False)
        assert tu.dataset_names(record["spec"]) == ["w1", "w2"]
        assert record["spec"]["axes"] == [{"name": "buy_k", "values": [0.3, 0.5]}]
        assert record["status"] == tu.RUNNING and record["best"] is None
        assert record["progress"] == {"done": 3, "total": 6, "reused": 0}
        assert tu.missing_replays(record) == 3
        with pytest.raises(ValueError, match="twice"):
            record.update(status=tu.FINISHED)
            tu._write(record)
            tu.add_dataset("j", dataset("w2", TEST_DAY), runs=[], launch=False)


class TestUpgrade:
    """Jobs stored with a tune and a test dataset read as a job over both."""

    def old_record(self, sweep_test_grid=True):
        tune = [scored({"buy_k": 0.3}, 900.0), scored({"buy_k": 0.5}, 400.0)]
        test = [scored({"buy_k": 0.3}, -700.0), scored({"buy_k": 0.5}, 350.0)]
        return {
            "job_id": "old", "status": tu.FINISHED, "pid": None, "error": None,
            "created_at": "2026-09-23T18:19:47+00:00", "finished_at": None,
            "spec": {
                **{k: v for k, v in spec(axes=[{"name": "buy_k", "values": [0.3, 0.5]}]).items()
                   if k != "datasets"},
                "tune_dataset": dataset("w1"), "test_dataset": dataset("w2", TEST_DAY),
                "sweep_test_grid": sweep_test_grid, "metric": "worst_day",
            },
            "progress": {"done": 6, "total": 6},
            "cells": {tu.TUNE: tune, tu.TEST: test if sweep_test_grid else []},
            "baseline": {tu.TUNE: scored({}, 1.0), tu.TEST: scored({}, 2.0)},
            "best": tune[0],
            "best_test": test[0],
        }

    def test_both_datasets_become_the_jobs_and_the_pick_is_read_off_the_sum(self, tuning_dir):
        tu._write(self.old_record())
        [job] = tu.list_jobs()
        assert tu.dataset_names(job["spec"]) == ["w1", "w2"]
        assert "tune_dataset" not in job["spec"] and "best_test" not in job
        assert len(job["cells"]["w2"]) == 2 and job["baseline"]["w2"]["profit"] == 2.0
        assert job["best"]["overrides"] == {"buy_k": 0.5}  # was 0.3, the tuning week's best
        assert job["progress"]["total"] == 6 and tu.missing_replays(job) == 0

    def test_an_unswept_test_grid_keeps_the_picks_replay_and_leaves_holes(self, tuning_dir):
        tu._write(self.old_record(sweep_test_grid=False))
        job = tu.get_job("old")
        assert [c["overrides"] for c in job["cells"]["w2"]] == [{"buy_k": 0.3}]
        assert tu.missing_replays(job) == 1
        # Only 0.3 is summed so far, so it is the pick until the rest is swept.
        assert job["best"]["overrides"] == {"buy_k": 0.3}

    def test_the_new_shape_is_left_alone(self):
        record = job_record({"w1": []})
        assert tu._upgrade(record) is record


# --- a whole job, end to end ------------------------------------------------

OPEN_UTC = {day: datetime(day.year, day.month, day.day, 13, 30, tzinfo=timezone.utc)
            for day in (TUNE_DAY, TEST_DAY)}
# 105.50 predicted high on a $4 ADR: buy_k 0.75 -> 102.50, sell_k 0.10 -> 105.10.
FORECAST = {"pred_high": 105.5, "pred_low": 99.0, "prev_avg": 102.0,
            "adr14_abs": 4.0, "or_high": 104.1, "or_low": 103.9}


def _bar(ts: datetime, close: float) -> dict:
    return {"t": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "o": close - 0.05,
            "h": close + 0.1, "l": close - 0.1, "c": close, "v": 1000.0}


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """Two sessions that dip to ~102.4 and recover to ~105.6, plus daily history."""
    monkeypatch.setattr(sim_data, "STORE_DIR", tmp_path / "store")
    monkeypatch.setattr(sim_data, "MANIFEST_PATH", tmp_path / "datasets.json")
    prices = (
        [104.0] * 5
        + [104.0 - 0.16 * (i + 1) for i in range(10)]
        + [102.4 + 0.20 * (i + 1) for i in range(16)]
        + [105.0] * 5
    )
    for day in (TUNE_DAY, TEST_DAY):
        bars = [_bar(OPEN_UTC[day] + timedelta(minutes=i), p) for i, p in enumerate(prices)]
        sim_data._write_gz(sim_data.bars_path(TICKER, day), bars)
    daily = [_bar(datetime(2026, 6, 15, tzinfo=timezone.utc) - timedelta(days=i), 99.0)
             for i in range(30, 0, -1)]
    sim_data._write_gz(sim_data.daily_path(TICKER), {
        "symbol": TICKER, "start": "2026-05-16", "end": "2026-06-16", "bars": daily,
    })
    return tmp_path


@pytest.fixture()
def stub_model(monkeypatch):
    highlow = pytest.importorskip("agent_stonks.highlow_model")
    bundle = {"kind": "highlow", "model": None, "metadata": {}, "daily_models": [],
              "opening_minutes": 5, "opening_feed": "sip", "lookback": 32,
              "trained_at": "2026-09-15"}
    monkeypatch.setattr(highlow, "load_bundle", lambda ticker=None: bundle)
    monkeypatch.setattr(highlow, "forecast_session", lambda *a, **k: dict(FORECAST))


class TestJob:
    def job_spec(self, **overrides):
        # The managed exit and the momentum confirmation off, so the grid is
        # about the two levels alone (the tape dives straight to the deeper
        # level), and the ADR unit because the tape below and the numbers
        # asserted on it are that arithmetic. No days off: TUNE_DAY is a
        # geopolitical-shock day in the calendar, which a default run sits out.
        base = AppleTraderConfig(ticker=TICKER, buy_k=0.75, sell_k=0.10,
                                 stop_gain_fraction=0.0, momentum_confirmation_bars=0,
                                 level_unit=UNIT_ADR, skip_events=())
        return spec(
            base=asdict(base),
            axes=[{"name": "buy_k", "values": [0.5, 0.75, 1.0]},
                  {"name": "sell_k", "values": [0.10, 0.60]}],
            workers=1,
            **overrides,
        )

    def test_sweeps_every_dataset_sums_and_picks(self, store, stub_model, tuning_dir):
        record = tu.submit(self.job_spec(), launch=False)
        done = tu.run_job(record["job_id"], progress=lambda m: None)

        assert done["status"] == tu.FINISHED
        assert done["progress"]["done"] == done["progress"]["total"] == (6 + 1) * 2
        cells = {tuple(c["overrides"].values()): c for c in done["cells"]["d"]}
        # A sell level at or below the buy level is a hole in the grid, not a replay.
        assert "invalid" in cells[(0.5, 0.60)]
        # A buy level the day never dips to never trades.
        assert cells[(1.0, 0.10)]["trades"] == 0 and cells[(1.0, 0.10)]["profit"] == 0.0
        # The deeper entry buys the same recovery lower, so it wins.
        assert cells[(0.75, 0.10)]["profit"] > cells[(0.5, 0.10)]["profit"] > 0
        assert len(done["cells"]["e"]) == 6
        assert all(tu.is_scored(done["baseline"][name]) for name in ("d", "e"))
        # The two sessions are the same tape, so the sum is each cell twice.
        best = done["best"]
        assert best["overrides"] == {"buy_k": 0.75, "sell_k": 0.10}
        assert best["profit"] == pytest.approx(2 * cells[(0.75, 0.10)]["profit"])
        assert best["datasets"] == best["datasets_up"] == 2

    def test_an_added_dataset_is_swept_alone(self, store, stub_model, tuning_dir):
        record = tu.submit(self.job_spec(datasets=[dataset("d")]), launch=False)
        first = tu.run_job(record["job_id"], progress=lambda m: None)
        swept_d = first["cells"]["d"]
        tu.add_dataset(record["job_id"], dataset("e", TEST_DAY), runs=[], launch=False)
        lines = []
        done = tu.run_job(record["job_id"], progress=lines.append)
        assert len(lines) == 6 + 1 + 1  # e's grid and baseline, then "finished"
        assert all(" e " in line for line in lines[:-1])
        assert done["cells"]["d"] == swept_d
        assert done["status"] == tu.FINISHED and tu.missing_replays(done) == 0
        assert done["progress"]["done"] == done["progress"]["total"] == 14
        assert done["best"]["datasets"] == 2

    def test_a_stopped_job_resumes_where_it_stopped(self, store, stub_model, tuning_dir):
        record = tu.submit(self.job_spec(), launch=False)
        done = tu.run_job(record["job_id"], progress=lambda m: None)
        dropped = done["cells"]["e"].pop()
        done.update(status=tu.FAILED, error=tu.STOPPED_ERROR)
        tu._write(done)
        tu.resume(record["job_id"], runs=[], launch=False)
        again = tu.run_job(record["job_id"], progress=lambda m: None)
        assert again["cells"]["e"][-1]["overrides"] == dropped["overrides"]
        assert again["status"] == tu.FINISHED and tu.missing_replays(again) == 0

    def test_journal_recovery_and_compaction(self, store, stub_model, tuning_dir, monkeypatch):
        monkeypatch.setattr(tu, "CHECKPOINT_CELLS", 3)
        spec = self.job_spec()
        job = tu.submit(spec, runs=[], launch=False)
        key = job["job_id"]

        def crash(message):
            if message.startswith("[5/"):
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            tu.run_job(key, progress=crash)
        tail = tu._journal(tu._path(key))
        lines = tail.read_bytes().splitlines(keepends=True)
        assert len(lines) == 2
        with tail.open("ab") as out:
            out.write(lines[0] + b'["partial')
        assert tu.get_job(key)["progress"]["done"] == 5
        assert tu.list_jobs()[0]["progress"]["done"] == 5
        done = tu.run_job(key, progress=lambda _: None)
        assert not tail.exists()
        assert done["progress"]["done"] == done["progress"]["total"]
        assert tu.missing_replays(done) == 0
        assert tu.get_job(key)["best"] == done["best"]
        assert all(done["baseline"].values())

    def test_a_cell_is_exactly_a_simulate_run(self, store, stub_model):
        """What the grid scores is what Simulate would have done with that config."""
        dataset = self.job_spec()["datasets"][0]
        base = self.job_spec()["base"]
        cell = tu.evaluate(dataset, base, {"buy_k": 0.75}, 10_000.0)

        config = AppleTraderConfig(**{**base, "buy_k": 0.75})
        market = SimMarket([TICKER], [TUNE_DAY], dataset["feed"])
        result = SimulationEngine(market, SimulationConfig(
            personality=APPLE_TRADER_KEY, provider="rules", model="x", api_key="",
            symbols=[TICKER], days=[TUNE_DAY], starting_cash=10_000.0,
            rule_config=asdict(config), feed=dataset["feed"],
        )).run()
        assert cell["profit"] == round(result.final_value - 10_000.0, 2)


# --- sweeping missing datasets over every job -------------------------------


def stored_job(job_id: str, names, ticker: str = TICKER, **fields) -> dict:
    """A finished job over `names`, every cell answered, written to the store."""
    record = job_record({n: [scored({"buy_k": 0.3}, 1.0), scored({"buy_k": 0.5}, 2.0)]
                         for n in names})
    record["spec"]["base"]["ticker"] = ticker
    record["spec"]["datasets"] = [dataset(n, symbols=[ticker]) for n in names]
    record.update(job_id=job_id, progress={"done": 3 * len(names), "total": 3 * len(names)},
                  **fields)
    tu._write(record)
    return record


def finish(record: dict) -> None:
    """A stand-in worker: answers every cell the record lacks at $1."""
    record = tu.get_job(record["job_id"])
    for name in tu.dataset_names(record["spec"]):
        have = tu._cells_by_key(record, name)
        record["cells"][name] += [scored(c, 1.0) for c in tu.grid(record["spec"]["axes"])
                                  if tu.overrides_key(c) not in have]
        record["baseline"][name] = record["baseline"].get(name) or scored({}, 1.0)
    record.update(status=tu.FINISHED)
    tu._write(record)


class TestNeighborhood:
    """The squares at and next to one combination, swept over a dataset the
    job then keeps beside its own (`partial_datasets`)."""

    AXES = [
        {"name": "buy_k", "values": [0.3, 0.4, 0.5, 0.6]},
        {"name": "sell_k", "values": [0.1, 0.15, 0.2]},
    ]

    @staticmethod
    def values(cells) -> list:
        return [tuple(c.values()) for c in cells]

    def stored(self, names=("w1",), axes=None, job_id: str = "a", **fields) -> dict:
        """A finished job whose cells made 100 × buy_k + sell_k on each of `names`."""
        axes = axes or self.AXES
        record = job_record(
            {n: [scored(o, self.made(o)) for o in tu.grid(axes)] for n in names}, axes=axes,
        )
        record["spec"]["datasets"] = [dataset(n) for n in names]
        total = tu.total_replays(record["spec"])
        record.update(job_id=job_id, progress={"done": total, "total": total}, **fields)
        tu._write(record)
        return record

    @staticmethod
    def made(overrides: dict) -> float:
        return round(100 * overrides["buy_k"] + overrides.get("sell_k", 0.0), 2)

    def run_stub(self, job_id: str = "a", monkeypatch=None) -> list:
        """The job's worker with a stand-in replay; what it replayed."""
        asked = []

        def evaluate(dataset, base, overrides, cash):
            assert "combos" not in dataset
            asked.append((dataset["name"], tuple(overrides.values())))
            return scored(overrides, self.made(overrides) if overrides else 1.0)

        monkeypatch.setattr(tu, "evaluate", evaluate)
        monkeypatch.setattr(sim_data, "repair_for_replay", lambda *a, **k: None)
        tu.run_job(job_id, progress=lambda m: None)
        return asked

    def test_it_is_one_step_either_way_on_every_axis_diagonals_included(self):
        job = spec(axes=self.AXES)
        assert self.values(tu.neighborhood(job, {"buy_k": 0.4, "sell_k": 0.15})) == [
            (b, s) for b in (0.3, 0.4, 0.5) for s in (0.1, 0.15, 0.2)
        ]
        # In a corner there is less of it, and off the grid none.
        assert self.values(tu.neighborhood(job, {"sell_k": 0.2, "buy_k": 0.6})) == [
            (0.5, 0.15), (0.5, 0.2), (0.6, 0.15), (0.6, 0.2),
        ]
        assert tu.neighborhood(job, {"buy_k": 0.45, "sell_k": 0.15}) == []

    def test_a_set_of_rules_has_no_next_one(self):
        rules = list(tu.CHOICES["breach_update"].options[:3])
        job = spec(axes=[self.AXES[0], {"name": "breach_update", "values": rules}])
        assert self.values(tu.neighborhood(job, {"buy_k": 0.3, "breach_update": rules[1]})) == [
            (0.3, rules[1]), (0.4, rules[1]),
        ]

    def test_a_merged_job_has_only_the_combinations_it_swept(self):
        low, high = ([{"name": "buy_k", "values": b}, {"name": "sell_k", "values": s}]
                     for b, s in (([0.3, 0.4], [0.1]), ([0.5, 0.6], [0.2])))
        axes = [{"name": "buy_k", "values": [0.3, 0.4, 0.5, 0.6]},
                {"name": "sell_k", "values": [0.1, 0.2]}]
        job = spec(axes=axes, grids=[low, high])
        assert self.values(tu.neighborhood(job, {"buy_k": 0.4, "sell_k": 0.1})) == [
            (0.3, 0.1), (0.4, 0.1), (0.5, 0.2),
        ]
        assert tu.neighborhood(job, {"buy_k": 0.4, "sell_k": 0.2}) == []

    def test_only_it_is_replayed_and_the_job_reads_as_it_did(self, tuning_dir, monkeypatch):
        self.stored()
        before = tu.summed_cells(tu.get_job("a"))
        around = {"buy_k": 0.6, "sell_k": 0.1}
        record = tu.add_neighborhood("a", [dataset("w2")], around, runs=[], launch=False)
        assert record["progress"] == {"done": 13, "total": 17, "reused": 0}
        assert tu.missing_replays(record) == 4
        # No baseline: nothing on screen reads one there.
        near = [(0.5, 0.1), (0.5, 0.15), (0.6, 0.1), (0.6, 0.15)]
        assert self.run_stub(monkeypatch=monkeypatch) == [("w2", cell) for cell in near]
        done = tu.get_job("a")
        assert done["status"] == tu.FINISHED and tu.missing_replays(done) == 0
        assert (done["progress"]["done"], done["progress"]["total"]) == (17, 17)
        assert tu.dataset_names(done["spec"]) == ["w1"]
        assert tu.summed_cells(done) == before and tu.headline(done)["swept"] == 12

    def test_counted_the_grid_is_cut_down_to_it(self, tuning_dir, monkeypatch):
        self.stored()
        tu.add_neighborhood("a", [dataset("w2")], {"buy_k": 0.6, "sell_k": 0.1}, runs=[], launch=False)
        self.run_stub(monkeypatch=monkeypatch)
        job = tu.get_job("a")
        assert tu.with_partial(job, []) is job and tu.with_partial(job, ["w9"]) is job
        read = tu.with_partial(job, ["w2"])
        assert read["spec"]["axes"] == [
            {"name": "buy_k", "values": [0.5, 0.6]}, {"name": "sell_k", "values": [0.1, 0.15]},
        ]
        assert tu.dataset_names(read["spec"]) == ["w1", "w2"] and "grids" not in read["spec"]
        assert {tuple(c["overrides"].values()): c["profit"] for c in tu.summed_cells(read)} == {
            (0.5, 0.1): 100.2, (0.5, 0.15): 100.3, (0.6, 0.1): 120.2, (0.6, 0.15): 120.3,
        }
        assert read["best"]["overrides"] == {"buy_k": 0.6, "sell_k": 0.15}
        assert tu.dataset_names(job["spec"]) == ["w1"]  # the stored job is as it was

    def test_two_weeks_around_different_configurations_share_what_both_swept(
        self, tuning_dir, monkeypatch
    ):
        self.stored()
        tu.add_neighborhood("a", [dataset("w2")], {"buy_k": 0.3, "sell_k": 0.1}, runs=[], launch=False)
        self.run_stub(monkeypatch=monkeypatch)
        tu.add_neighborhood("a", [dataset("w3")], {"buy_k": 0.5, "sell_k": 0.1}, runs=[], launch=False)
        self.run_stub(monkeypatch=monkeypatch)
        job = tu.get_job("a")
        read = tu.with_partial(job, ["w2", "w3"])
        assert self.values(tu.combos(read["spec"])) == [(0.4, 0.1), (0.4, 0.15)]
        # The current configuration moved on: the rest of the squares next to it.
        around = {"buy_k": 0.5, "sell_k": 0.1}
        assert [d["name"] for d in tu.missing_around(job, [dataset("w2"), dataset("w3")], around)] == ["w2"]
        tu.add_neighborhood("a", [dataset("w2")], around, runs=[], launch=False)
        assert self.run_stub(monkeypatch=monkeypatch) == [
            ("w2", (b, s)) for b in (0.5, 0.6) for s in (0.1, 0.15)
        ]
        # All four buy levels at two of three sell levels, still a whole grid.
        both = tu.with_partial(tu.get_job("a"), ["w2"])
        assert len(tu.combos(both["spec"])) == 8 and "grids" not in both["spec"]
        apart = tu.get_job("a")
        apart["spec"]["partial"][0]["combos"].pop()
        ragged = tu.with_partial(apart, ["w2"])
        assert len(tu.combos(ragged["spec"])) == 7 == len(tu.summed_cells(ragged))

    def test_the_whole_grid_later_replays_only_the_rest(self, tuning_dir, monkeypatch):
        job = self.stored()
        around = {"buy_k": 0.6, "sell_k": 0.1}
        assert tu.sweep_cost(job, [dataset("w2")], around=around)["replays"] == 4
        tu.add_neighborhood("a", [dataset("w2")], around, runs=[], launch=False)
        self.run_stub(monkeypatch=monkeypatch)
        job = tu.get_job("a")
        assert tu.missing_around(job, [dataset("w2")], around) == []
        assert [d["name"] for d in tu.missing_datasets(job, [dataset("w2")])] == ["w2"]
        assert tu.sweep_cost(job, [dataset("w2")])["replays"] == 9
        record = tu.add_datasets("a", [dataset("w2")], runs=[], launch=False)
        assert "partial" not in record["spec"] and tu.missing_replays(record) == 9
        asked = self.run_stub(monkeypatch=monkeypatch)
        assert len(asked) == 9 and ("w2", (0.6, 0.1)) not in asked
        assert len(tu.summed_cells(tu.get_job("a"))) == 12

    def test_a_stopped_one_is_offered_again_resumed_and_its_holes_counted_once(
        self, tuning_dir, monkeypatch
    ):
        self.stored()
        around = {"buy_k": 0.6, "sell_k": 0.1}
        record = tu.add_neighborhood("a", [dataset("w2")], around, runs=[], launch=False)
        record["cells"]["w2"] = [scored({"buy_k": 0.5, "sell_k": 0.1}, 50.1)]
        record.update(status=tu.FAILED)
        tu._write(record)
        assert tu.missing_around(record, [dataset("w2")], around)
        assert tu.sweep_cost(record, [dataset("w2")], around=around)["replays"] == 3
        assert tu.sweep_cost(record, [dataset("w2")])["replays"] == 12
        # Those of another dataset go with the restart too.
        assert tu.sweep_cost(record, [dataset("w3")], around=around)["replays"] == 7
        tu.resume("a", runs=[], launch=False)
        assert len(self.run_stub(monkeypatch=monkeypatch)) == 3

    def test_a_dataset_the_job_has_or_a_configuration_off_its_grid_is_refused(self, tuning_dir):
        self.stored()
        with pytest.raises(ValueError, match="twice"):
            tu.add_neighborhood("a", [dataset("w1")], {"buy_k": 0.3, "sell_k": 0.1}, launch=False)
        with pytest.raises(ValueError, match="not on the job's grid"):
            tu.add_neighborhood("a", [dataset("w2")], {"buy_k": 0.9, "sell_k": 0.1}, launch=False)
        assert tu.get_job("a")["status"] == tu.FINISHED

    def test_it_can_be_removed_from_a_job_of_one_dataset(self, tuning_dir, monkeypatch):
        self.stored()
        tu.add_neighborhood("a", [dataset("w2")], {"buy_k": 0.6, "sell_k": 0.1}, runs=[], launch=False)
        self.run_stub(monkeypatch=monkeypatch)
        record = tu.remove_dataset("a", "w2")
        assert "partial" not in record["spec"] and "w2" not in record["cells"]
        assert record["progress"] == {"done": 13, "total": 13, "reused": 0}
        with pytest.raises(ValueError, match="at least one"):
            tu.remove_dataset("a", "w1")

    def test_merged_jobs_keep_what_each_swept_in_part(self, tuning_dir, monkeypatch):
        first, second = (
            [{"name": "buy_k", "values": buys}, self.AXES[1]] for buys in ([0.3, 0.4], [0.5, 0.6])
        )
        for job_id, axes, around in (("a", first, 0.4), ("b", second, 0.5)):
            record = self.stored(axes=axes, job_id=job_id, created_at=f"2026-12-01T00:00:0{ord(job_id) - 97}")
            record["spec"]["partial"] = [
                {**dataset("w2"), "combos": [{"buy_k": around, "sell_k": 0.1}]}
            ]
            record["cells"]["w2"] = [scored({"buy_k": around, "sell_k": 0.1}, around)]
            tu._write(record)
        assert tu.merge_jobs() == [{"into": "a", "merged": ["b"]}]
        job = tu.get_job("a")
        [kept] = tu.partial_datasets(job["spec"])
        assert self.values(kept["combos"]) == [(0.4, 0.1), (0.5, 0.1)]
        assert [c["profit"] for c in job["cells"]["w2"]] == [0.4, 0.5]
        assert tu.missing_replays(job) == 0
        assert job["progress"]["done"] == job["progress"]["total"]

    def test_the_sweep_queue_runs_it(self, tuning_dir, monkeypatch):
        self.stored()
        around = {"buy_k": 0.6, "sell_k": 0.1}
        tu.start_sweep([{"job_id": "a", "datasets": [dataset("w2")], "around": around}], launch=False)
        assert tu.get_sweep()["items"][0]["around"] == around
        ran = []
        queue = tu.run_sweep(
            progress=lambda m: None, sleep=lambda s: None,
            run=lambda record: ran.extend(self.run_stub(monkeypatch=monkeypatch)),
        )
        assert len(ran) == 4 and queue["items"][0]["status"] == tu.FINISHED
        # Queued again it has nothing left to do.
        tu.start_sweep([{"job_id": "a", "datasets": [dataset("w2")], "around": around}], launch=False)
        queue = tu.run_sweep(progress=lambda m: None, run=lambda r: pytest.fail("ran"),
                             sleep=lambda s: None)
        assert queue["items"][0]["status"] == tu.SWEEP_SKIPPED


class TestSweep:
    """"Sweep missing datasets": every job takes the datasets it lacks, one job
    after another."""

    def test_each_job_is_planned_the_datasets_it_lacks_and_whose_ticker_they_carry(
        self, tuning_dir
    ):
        jobs = [
            stored_job("a", ["w1"]),
            stored_job("b", ["w1", "w2"]),
            stored_job("c", ["w1"], ticker="INTC"),
            {**stored_job("d", ["w1"]), "status": tu.DERIVED},
        ]
        offered = [dataset("w3", symbols=[TICKER]), dataset("w2", symbols=[TICKER, "INTC"])]
        plan = tu.sweep_plan(jobs, offered)
        assert [(i["job_id"], [d["name"] for d in i["datasets"]]) for i in plan] == [
            ("a", ["w2", "w3"]), ("b", ["w3"]), ("c", ["w2"]),
        ]

    def test_several_datasets_are_added_in_one_restart(self, tuning_dir):
        stored_job("a", ["w1"])
        record = tu.add_datasets("a", [dataset("w2"), dataset("w3")], runs=[], launch=False)
        assert tu.dataset_names(record["spec"]) == ["w1", "w2", "w3"]
        assert record["status"] == tu.RUNNING and tu.missing_replays(record) == 6

    def test_the_cost_is_the_added_grids_less_the_run_store_plus_a_stopped_jobs_holes(
        self, tuning_dir
    ):
        job = stored_job("a", ["w1"])
        added = [dataset("w2")]
        prior = {"w2": {tu.overrides_key({}): scored({}, 1.0)}}
        cost = tu.sweep_cost(job, added, prior)
        assert (cost["replays"], cost["reused"]) == (2, 1)
        assert cost["seconds"] == pytest.approx(tu.estimated_seconds(job["spec"], prior, added))
        job["cells"]["w1"].pop()
        assert tu.sweep_cost(job, added, prior)["replays"] == 3
        # A running job's worker fills its own holes before the sweep reaches it.
        assert tu.sweep_cost({**job, "status": tu.RUNNING}, added, prior)["replays"] == 2

    def test_the_jobs_run_one_after_another_and_each_gets_its_datasets(self, tuning_dir):
        stored_job("a", ["w1"])
        stored_job("b", ["w1"])
        tu.start_sweep(tu.sweep_plan(tu.list_jobs(), [dataset("w2")]), launch=False)
        order = []

        def run(record):
            # Nothing else is running when a job starts: the one before is done.
            assert [j["job_id"] for j in tu.list_jobs() if j["status"] == tu.RUNNING] == [
                record["job_id"]
            ]
            order.append(record["job_id"])
            finish(record)

        queue = tu.run_sweep(progress=lambda m: None, run=run, sleep=lambda s: None)
        assert sorted(order) == ["a", "b"]
        assert queue["status"] == tu.FINISHED
        assert [i["status"] for i in queue["items"]] == [tu.FINISHED, tu.FINISHED]
        for job_id in order:
            job = tu.get_job(job_id)
            assert tu.dataset_names(job["spec"]) == ["w1", "w2"]
            assert job["status"] == tu.FINISHED and tu.missing_replays(job) == 0
        assert tu.get_sweep()["status"] == tu.FINISHED

    def test_it_waits_while_another_job_runs(self, tuning_dir):
        stored_job("a", ["w1"])
        tu.start_sweep(tu.sweep_plan(tu.list_jobs(), [dataset("w2")]), launch=False)
        stored_job("busy", ["w2"], status=tu.RUNNING, pid=os.getpid())
        naps = []

        def sleep(seconds):
            naps.append(seconds)
            record = tu.get_job("busy")
            record.update(status=tu.FINISHED)
            tu._write(record)

        tu.run_sweep(progress=lambda m: None, run=finish, sleep=sleep)
        assert naps == [tu.SWEEP_POLL_SECONDS]
        assert tu.get_job("a")["status"] == tu.FINISHED

    def test_a_job_that_has_them_by_its_turn_or_is_gone_is_skipped(self, tuning_dir):
        stored_job("a", ["w1"])
        stored_job("b", ["w1"])
        stored_job("c", ["w1"])
        tu.start_sweep(tu.sweep_plan(tu.list_jobs(), [dataset("w2")]), launch=False)
        tu.add_dataset("b", dataset("w2"), runs=[], launch=False)
        finish(tu.get_job("b"))
        tu.delete_job("c")
        ran = []
        queue = tu.run_sweep(
            progress=lambda m: None, run=lambda r: (ran.append(r["job_id"]), finish(r)),
            sleep=lambda s: None,
        )
        items = {i["job_id"]: i for i in queue["items"]}
        assert ran == ["a"]
        assert items["b"]["status"] == tu.SWEEP_SKIPPED and "already" in items["b"]["detail"]
        assert items["c"]["status"] == tu.SWEEP_SKIPPED and "deleted" in items["c"]["detail"]
        assert tu.dataset_names(tu.get_job("b")["spec"]) == ["w1", "w2"]

    def test_a_job_that_does_not_finish_is_reported_and_the_sweep_moves_on(self, tuning_dir):
        stored_job("a", ["w1"])
        stored_job("b", ["w1"])
        tu.start_sweep(tu.sweep_plan(tu.list_jobs(), [dataset("w2")]), launch=False)

        def run(record):
            if record["job_id"] == tu.get_sweep()["items"][0]["job_id"]:
                tu.stop(record["job_id"])  # its Stop button, mid-sweep
            else:
                finish(record)

        queue = tu.run_sweep(progress=lambda m: None, run=run, sleep=lambda s: None)
        first, second = queue["items"]
        assert (first["status"], first["detail"]) == (tu.FAILED, tu.STOPPED_ERROR)
        assert second["status"] == tu.FINISHED and queue["status"] == tu.FINISHED

    def test_stopping_the_sweep_stops_its_job_and_leaves_the_rest_as_they_were(
        self, tuning_dir
    ):
        stored_job("a", ["w1"])
        stored_job("b", ["w1"])
        queue = tu.start_sweep(tu.sweep_plan(tu.list_jobs(), [dataset("w2")]), launch=False)
        now, later = (i["job_id"] for i in queue["items"])
        tu.add_dataset(now, dataset("w2"), runs=[], launch=False)
        queue["items"][0]["status"] = tu.RUNNING
        tu._write_sweep(queue)
        assert tu.sweep_current(tu.get_sweep()) == now

        stopped = tu.stop_sweep()
        assert (stopped["status"], stopped["error"]) == (tu.FAILED, tu.STOPPED_ERROR)
        assert [i["status"] for i in stopped["items"]] == [tu.FAILED, tu.SWEEP_WAITING]
        assert tu.get_job(now)["error"] == tu.STOPPED_ERROR
        assert tu.dataset_names(tu.get_job(later)["spec"]) == ["w1"]
        # Not running any more, so another sweep may start.
        assert not tu.sweep_active(tu.get_sweep())

    def test_a_sweep_stopped_while_its_job_ran_starts_nothing_more(self, tuning_dir):
        """What holds if the stop's kill missed the sweep process."""
        stored_job("a", ["w1"])
        stored_job("b", ["w1"])
        tu.start_sweep(tu.sweep_plan(tu.list_jobs(), [dataset("w2")]), launch=False)
        ran = []
        queue = tu.run_sweep(
            progress=lambda m: None, run=lambda r: (ran.append(r), tu.stop_sweep()),
            sleep=lambda s: None,
        )
        assert len(ran) == 1 and queue["error"] == tu.STOPPED_ERROR
        assert [i["status"] for i in tu.get_sweep()["items"]] == [tu.FAILED, tu.SWEEP_WAITING]

    def test_one_sweep_at_a_time_and_never_an_empty_one(self, tuning_dir):
        stored_job("a", ["w1"])
        plan = tu.sweep_plan(tu.list_jobs(), [dataset("w2")])
        with pytest.raises(ValueError, match="No job"):
            tu.start_sweep([], launch=False)
        queue = tu.start_sweep(plan, launch=False)
        queue["pid"] = os.getpid()
        tu._write_sweep(queue)
        with pytest.raises(ValueError, match="already running"):
            tu.start_sweep(plan, launch=False)
        assert tu.sweep_current(tu.get_sweep()) is None  # still waiting on its first

    def test_a_sweep_whose_process_is_gone_is_failed_not_stuck(self, tuning_dir):
        stored_job("a", ["w1"])
        queue = tu.start_sweep(tu.sweep_plan(tu.list_jobs(), [dataset("w2")]), launch=False)
        queue["pid"] = 2 ** 22 + 12345  # no such process
        tu._write_sweep(queue)
        assert tu.get_sweep()["status"] == tu.FAILED and "died" in tu.get_sweep()["error"]

    def test_the_sweep_process_runs_the_queue_and_a_crash_marks_it_failed(
        self, tuning_dir, monkeypatch
    ):
        stored_job("a", ["w1"])
        tu.start_sweep(tu.sweep_plan(tu.list_jobs(), [dataset("w2")]), launch=False)
        monkeypatch.setattr(tu, "_run_spawned", finish)
        tu.main(["ml_lab.tuning", "--sweep"])
        assert tu.get_sweep()["status"] == tu.FINISHED

        stored_job("b", ["w1"])
        tu.start_sweep(tu.sweep_plan([tu.get_job("b")], [dataset("w2")]), launch=False)

        def crash(record):
            raise RuntimeError("boom")

        monkeypatch.setattr(tu, "_run_spawned", crash)
        with pytest.raises(RuntimeError):
            tu.main(["ml_lab.tuning", "--sweep"])
        assert (tu.get_sweep()["status"], tu.get_sweep()["error"]) == (tu.FAILED, "boom")

    def test_the_queue_is_never_listed_as_a_job(self, tuning_dir):
        stored_job("a", ["w1"])
        tu.start_sweep(tu.sweep_plan(tu.list_jobs(), [dataset("w2")]), launch=False)
        assert [j["job_id"] for j in tu.list_jobs()] == ["a"]

    def test_a_real_sweep_replays_the_added_dataset(self, store, stub_model, tuning_dir):
        record = tu.submit(TestJob().job_spec(datasets=[dataset("d")]), launch=False)
        tu.run_job(record["job_id"], progress=lambda m: None)
        tu.start_sweep(tu.sweep_plan(tu.list_jobs(), [dataset("e", TEST_DAY)]), launch=False)
        tu.run_sweep(
            progress=lambda m: None,
            run=lambda r: tu.run_job(r["job_id"], progress=lambda m: None),
            sleep=lambda s: None,
        )
        done = tu.get_job(record["job_id"])
        assert done["status"] == tu.FINISHED and tu.missing_replays(done) == 0
        # The same tape on both days, so the new week's cells repeat the old ones.
        assert [c.get("profit") for c in done["cells"]["e"]] == [
            c.get("profit") for c in done["cells"]["d"]
        ]


# --- one grid asked for in several goes -------------------------------------


AXES_A = [{"name": "buy_k", "values": [0.3, 0.5]}, {"name": "sell_k", "values": [0.1, 0.2]}]
AXES_B = [{"name": "buy_k", "values": [0.5, 0.7]}, {"name": "sell_k", "values": [0.2, 0.3]}]
EARLIER, LATER = "2026-11-01T10:00:00+00:00", "2026-11-02T10:00:00+00:00"


def ranged_job(job_id: str, axes, names=("w1",), created=EARLIER, profit=1.0, **fields) -> dict:
    """A finished job over `axes`, every combination answered at `profit`,
    written to the store."""
    record = job_record({n: [scored(o, profit) for o in tu.grid(axes)] for n in names},
                        axes=axes)
    record.update(job_id=job_id, created_at=created, finished_at=created, **fields)
    record["progress"] = {"done": tu._answered(record), "total": tu.total_replays(record["spec"])}
    tu._write(record)
    return record


class TestMergedJobs:
    """Finished jobs of one configuration over other ranges of the same
    parameters are one job (`merge_jobs`)."""

    def test_its_combinations_are_each_grids_in_the_order_of_their_union(self):
        merged = {
            "axes": [{"name": "buy_k", "values": [0.3, 0.5, 0.7]},
                     {"name": "sell_k", "values": [0.1, 0.2, 0.3]}],
            "grids": [AXES_A, AXES_B],
        }
        assert tu.combos(merged) == [
            {"buy_k": 0.3, "sell_k": 0.1}, {"buy_k": 0.3, "sell_k": 0.2},
            {"buy_k": 0.5, "sell_k": 0.1}, {"buy_k": 0.5, "sell_k": 0.2},
            {"buy_k": 0.5, "sell_k": 0.3},
            {"buy_k": 0.7, "sell_k": 0.2}, {"buy_k": 0.7, "sell_k": 0.3},
        ]
        assert len(tu.grid_members(merged)) == 7
        assert tu.grid_members({"axes": AXES_A}) is None
        assert tu.combos({"axes": AXES_A}) == tu.grid(AXES_A)

    def test_a_job_over_other_ranges_is_merged_into_the_older(self, tuning_dir):
        ranged_job("a", AXES_A, profit=1.0)
        ranged_job("b", AXES_B, created=LATER, profit=2.0)
        assert tu.merge_jobs() == [{"into": "a", "merged": ["b"]}]
        [job] = tu.list_jobs()
        assert job["job_id"] == "a" and job["status"] == tu.FINISHED
        assert job["spec"]["axes"] == [{"name": "buy_k", "values": [0.3, 0.5, 0.7]},
                                       {"name": "sell_k", "values": [0.1, 0.2, 0.3]}]
        assert job["spec"]["grids"] == [AXES_A, AXES_B]
        # (0.5, 0.2) is on both: the older job's replay stays.
        assert {tuple(c["overrides"].values()): c["profit"] for c in job["cells"]["w1"]} == {
            (0.3, 0.1): 1.0, (0.3, 0.2): 1.0, (0.5, 0.1): 1.0, (0.5, 0.2): 1.0,
            (0.5, 0.3): 2.0, (0.7, 0.2): 2.0, (0.7, 0.3): 2.0,
        }
        # In grid order, and the corners nobody swept, (0.3, 0.3) and
        # (0.7, 0.1), are not missing: they are not combinations of the job.
        assert [c["overrides"] for c in job["cells"]["w1"]] == tu.combos(job["spec"])
        assert [c["overrides"] for c in tu.summed_cells(job)] == tu.combos(job["spec"])
        assert tu.missing_replays(job) == 0
        assert job["progress"] == {"done": 8, "total": 8, "reused": 0}
        assert job["best"]["overrides"] == {"buy_k": 0.5, "sell_k": 0.3}
        assert [m["job_id"] for m in job["merged"]] == ["b"]
        assert tu.merged_into("b") == "a" and tu.merged_into("a") is None
        # The newer job is kept as it was, out of the store's way.
        assert json.loads((tuning_dir / "merged" / "b.json").read_text())["spec"]["axes"] == AXES_B
        assert "Merged b into this job" in tu.log_path("a").read_text()
        assert tu.validate(job["spec"]) is None

    def test_axes_in_another_order_merge_in_the_older_jobs_order(self, tuning_dir):
        ranged_job("a", AXES_A)
        ranged_job("b", AXES_B[::-1], created=LATER)
        assert tu.merge_jobs() == [{"into": "a", "merged": ["b"]}]
        job = tu.get_job("a")
        assert [a["name"] for a in job["spec"]["axes"]] == ["buy_k", "sell_k"]
        assert job["spec"]["grids"] == [AXES_A, AXES_B]
        assert all(list(c["overrides"]) == ["buy_k", "sell_k"] for c in job["cells"]["w1"])

    @pytest.mark.parametrize("change", [
        lambda r: r["spec"]["base"].update(
            flatten_before_close_min=r["spec"]["base"]["flatten_before_close_min"] + 1),
        lambda r: r["spec"].update(starting_cash=20_000.0),
        lambda r: r["spec"].update(datasets=[dataset("w1", TEST_DAY)]),
        lambda r: r["spec"].update(datasets=[dataset("w2")], cells={"w2": r["cells"]["w1"]},
                                   baseline={"w2": r["baseline"]["w1"]}),
        lambda r: r["spec"].update(axes=[AXES_B[0], {"name": "stop_gain_fraction",
                                                      "values": [0.2, 0.3]}]),
        lambda r: r.update(status=tu.FAILED, error=tu.STOPPED_ERROR),
    ], ids=["setting", "cash", "sessions", "dataset", "parameters", "stopped"])
    def test_a_job_that_differs_in_anything_else_is_left_apart(self, tuning_dir, change):
        ranged_job("a", AXES_A)
        other = ranged_job("b", AXES_B, created=LATER)
        change(other)
        tu._write(other)
        assert tu.merge_jobs() == []
        assert sorted(j["job_id"] for j in tu.list_jobs()) == ["a", "b"]

    def test_the_same_ranges_again_stay_a_job_of_their_own(self, tuning_dir):
        # Run again after a change to the trader, say: nothing to merge, and
        # nothing of either may be lost to the other.
        ranged_job("a", AXES_A, profit=1.0)
        ranged_job("b", AXES_A, created=LATER, profit=2.0)
        ranged_job("c", AXES_B, created="2026-11-03T10:00:00+00:00")
        assert tu.merge_jobs() == [{"into": "a", "merged": ["c"]}]
        assert sorted(j["job_id"] for j in tu.list_jobs()) == ["a", "b"]
        assert all(c["profit"] == 2.0 for c in tu.get_job("b")["cells"]["w1"])
        assert tu.merge_jobs() == []

    def test_nothing_is_merged_while_a_job_runs_but_a_worker_merges_its_own(self, tuning_dir):
        ranged_job("a", AXES_A)
        ranged_job("b", AXES_B, created=LATER)
        ranged_job("busy", AXES_A, names=("w9",), status=tu.RUNNING, pid=os.getpid())
        assert tu.merge_jobs() == []
        assert tu.merge_jobs(job_id="busy") == []
        assert tu.merge_jobs(job_id="b") == [{"into": "a", "merged": ["b"]}]

    def test_nothing_is_merged_while_a_sweep_is_active(self, tuning_dir):
        ranged_job("a", AXES_A)
        ranged_job("b", AXES_B, created=LATER)
        queue = tu.start_sweep([{"job_id": "a", "datasets": [dataset("w2")]}], launch=False)
        queue["pid"] = os.getpid()
        tu._write_sweep(queue)
        assert tu.merge_jobs() == []

    def test_an_added_dataset_is_swept_over_the_ranges_only(self, tuning_dir):
        ranged_job("a", AXES_A)
        ranged_job("b", AXES_B, created=LATER)
        tu.merge_jobs()
        record = tu.add_datasets("a", [dataset("w2")], runs=[], launch=False)
        assert tu.missing_replays(record) == 7 + 1
        assert record["progress"]["total"] == 2 * (7 + 1)

    def test_each_merged_grid_is_held_to_the_size_limit_not_their_union(self):
        low = [{"name": "buy_k", "values": [i / 100 for i in range(1, 41)]},
               {"name": "sell_k", "values": [i / 100 for i in range(1, 51)]}]
        high = [{"name": "buy_k", "values": [i / 100 for i in range(41, 81)]},
                {"name": "sell_k", "values": [i / 100 for i in range(51, 101)]}]
        assert tu.cell_count(low) == tu.cell_count(high) == tu.MAX_CELLS
        union = [{"name": a["name"], "values": a["values"] + b["values"]}
                 for a, b in zip(low, high)]
        assert tu.validate(spec(axes=union, grids=[low, high])) is None
        assert "more than" in tu.validate(spec(axes=union))
        off = [low[0], {"name": "sell_k", "values": [1.5]}]
        assert "does not lie" in tu.validate(spec(axes=union, grids=[low, off]))

    def test_a_collapsed_square_is_over_its_own_combinations(self):
        stop = "stop_gain_fraction"
        job = {
            "axes": [{"name": "buy_k", "values": [0.3, 0.5]}, {"name": "sell_k", "values": [0.1]},
                     {"name": stop, "values": [0.5, 0.6, 0.7, 0.8]}],
            "grids": [
                [{"name": "buy_k", "values": [0.3]}, {"name": "sell_k", "values": [0.1]},
                 {"name": stop, "values": [0.5, 0.7]}],
                [{"name": "buy_k", "values": [0.5]}, {"name": "sell_k", "values": [0.1]},
                 {"name": stop, "values": [0.6, 0.8]}],
            ],
        }
        profit = {0.5: 10, 0.7: 30, 0.6: 50, 0.8: 20}
        cells = [scored(o, profit[o[stop]]) for o in tu.combos(job)]
        members = tu.grid_members(job)

        def by_buy(view, members=members):
            out = tu.slice_cells(cells, job["axes"], view, members=members)
            return {c["overrides"]["buy_k"]: c for c in out}

        best = by_buy(tu.SLICE_PROFIT)
        assert {k: c["profit"] for k, c in best.items()} == {0.3: 30, 0.5: 50}
        assert best[0.5]["best_of"] == {
            "values": {stop: 0.6}, "by": {stop: tu.SLICE_PROFIT}, "count": 2,
        }
        mean = by_buy(tu.SLICE_MEAN)
        assert {k: c["profit"] for k, c in mean.items()} == {0.3: 20.0, 0.5: 35.0}
        assert mean[0.3]["mean_of"]["of"] == 2
        # Held at a stop only one range swept, the other's square is blank.
        assert list(by_buy(0)) == [0.3]
        # Read as a whole product, every square waits for stops it never swept.
        assert by_buy(tu.SLICE_PROFIT, members=None) == {}

    def test_a_worker_merges_its_job_as_it_finishes(self, store, stub_model, tuning_dir):
        first = tu.submit(TestJob().job_spec(), launch=False)
        tu.run_job(first["job_id"], progress=lambda m: None)
        more = [{"name": "buy_k", "values": [1.0, 1.25]}, {"name": "sell_k", "values": [0.10, 0.60]}]
        second = tu.submit({**TestJob().job_spec(), "axes": more}, launch=False)
        kept = {tu.overrides_key(c["overrides"]): c for c in tu.get_job(first["job_id"])["cells"]["d"]}
        lines = []
        done = tu.run_job(second["job_id"], progress=lines.append)
        assert lines[-1] == f"Merged {second['job_id']} into {first['job_id']}."
        assert done["job_id"] == first["job_id"] and done["status"] == tu.FINISHED
        assert [j["job_id"] for j in tu.list_jobs()] == [first["job_id"]]
        assert done["spec"]["axes"][0]["values"] == [0.5, 0.75, 1.0, 1.25]
        assert len(tu.combos(done["spec"])) == 8 and tu.missing_replays(done) == 0
        for cell in done["cells"]["d"]:
            key = tu.overrides_key(cell["overrides"])
            if key in kept:
                assert cell == kept[key]

    def test_a_sweep_reports_a_job_merged_as_it_finished(self, tuning_dir):
        ranged_job("a", AXES_A, names=("w1", "w2"))
        ranged_job("b", AXES_B, created=LATER)
        tu.start_sweep(tu.sweep_plan(tu.list_jobs(), [dataset("w2")]), launch=False)

        def run(record):  # what the worker does: finish, then merge its job
            finish(record)
            tu.merge_jobs(job_id=record["job_id"])

        queue = tu.run_sweep(progress=lambda m: None, run=run, sleep=lambda s: None)
        [item] = queue["items"]
        assert (item["job_id"], item["status"], item["detail"]) == (
            "b", tu.FINISHED, "merged into a",
        )
        assert tu.dataset_names(tu.get_job("a")["spec"]) == ["w1", "w2"]

    def test_the_form_fills_a_merged_job_over_its_newest_ranges(self, tuning_dir):
        from ml_lab import app as ml_app

        ranged_job("a", AXES_A)
        ranged_job("b", AXES_B, created=LATER)
        tu.merge_jobs()
        filled = ml_app._tuning_fill_spec(tu.get_job("a")["spec"])
        assert filled["axes"] == AXES_B and "grids" not in filled
        assert ml_app._tuning_fill_spec(spec()) == spec()


def _sweep_app() -> None:
    from ml_lab import app as ml_app
    from ml_lab import tuning as tuning

    ml_app._render_tuning_sweep(tuning.list_jobs())


class TestSweepSection:
    @pytest.fixture
    def app(self, tuning_dir, monkeypatch):
        from streamlit.testing.v1 import AppTest

        from ml_lab import app as ml_app

        stored = [
            SimpleNamespace(name=name, days=[str(day)], feed=sim_data.DEFAULT_FEED,
                            symbols=[TICKER], start=str(day), end=str(day))
            for name, day in (
                ("w1", TUNE_DAY), ("w2", TEST_DAY), ("w3", TEST_DAY + timedelta(days=1)),
            )
        ]
        monkeypatch.setattr(ml_app.sim_data, "list_datasets", lambda: stored)
        monkeypatch.setattr(ml_app, "stored_runs", lambda: [])
        # On both jobs' grids: they replayed it on w1 and w3, nothing on w2.
        current = tu.make_config(spec()["base"], {"buy_k": 0.3})
        monkeypatch.setattr(ml_app, "default_config", lambda ticker, model: current)
        key = (current.model_key, TICKER)
        monkeypatch.setattr(ml_app.ml_summary, "stored_bases", lambda: {key: (current, "")})
        days = {d.name: d.days for d in stored}
        for job_id, names in (("a", ["w1"]), ("b", ["w1", "w3"])):
            record = stored_job(job_id, names)
            for held in record["spec"]["datasets"]:
                held["days"] = days[held["name"]]
                for cell in [*record["cells"][held["name"]], record["baseline"][held["name"]]]:
                    cell["daily"] = {day: 1.0 for day in held["days"]}
            tu._write(record)
        started = []
        monkeypatch.setattr(tu, "start_sweep", lambda plan, launch=True: started.append(plan))
        app = AppTest.from_function(_sweep_app, default_timeout=30)
        app.started = started
        app.run()
        assert not app.exception, app.exception
        return app

    @staticmethod
    def pick(app, scope: str):
        [dropdown] = app.selectbox
        assert dropdown.options == [
            "Current configuration", "Current configuration neighborhood", "Whole grid",
        ]
        dropdown.set_value(scope).run()
        assert not app.exception, app.exception

    @staticmethod
    def plan(app) -> list:
        app.button(key="tune_sweep_go").click().run()
        assert not app.exception, app.exception
        [plan] = app.started
        return [
            (i["job_id"], [d["name"] for d in i["datasets"]], i.get("around")) for i in plan
        ]

    def test_the_current_configuration_alone_is_one_replay_a_dataset(self, app):
        """What the dropdown opens on: no job is touched, though both lack w2."""
        [table] = app.dataframe
        assert list(table.value["Replays"]) == [1]
        assert "Sweep" not in table.value.columns  # nothing to tick
        assert app.button(key="tune_sweep_go").label == "Sweep 1 current configuration"
        assert self.plan(app) == [(None, ["w2"], None)]

    def test_its_neighborhood_adds_the_squares_next_to_it_on_each_job(self, app):
        self.pick(app, "around")
        app.multiselect[0].set_value(["w2"]).run()
        [table] = app.dataframe
        assert list(table.value["Replays"]) == [1, 2, 2]
        assert app.button(key="tune_sweep_go").label == (
            "Sweep 1 current configuration and 2 neighborhoods"
        )
        base, *jobs = self.plan(app)
        assert base == (None, ["w2"], None)
        assert sorted(jobs) == [(job_id, ["w2"], {"buy_k": 0.3}) for job_id in ("a", "b")]

    def test_a_job_without_it_on_its_grid_is_named_and_left_out(self, app, monkeypatch):
        from ml_lab import app as ml_app

        off = tu.make_config(spec()["base"], {"buy_k": 0.4})
        monkeypatch.setattr(ml_app, "default_config", lambda ticker, model: off)
        self.pick(app, "around")
        assert any(c.value.startswith("Left out") for c in app.caption)
        assert [job_id for job_id, _, _ in self.plan(app)] == [None]

    def test_the_newest_missing_dataset_is_offered_over_every_job_lacking_it(self, app):
        self.pick(app, "grid")
        [chosen] = app.multiselect
        # Newest first (by its last session, then name), the newest picked.
        assert chosen.value == ["w3"]
        assert [o.split(" · ")[0] for o in chosen.options] == ["w3", "w2"]
        app.button(key="tune_sweep_go").click().run()
        assert not app.exception, app.exception
        [plan] = app.started
        assert [(i["job_id"], [d["name"] for d in i["datasets"]]) for i in plan] == [
            ("a", ["w3"]),
        ]

    def test_both_datasets_go_to_the_jobs_that_lack_them(self, app):
        self.pick(app, "grid")
        app.multiselect[0].set_value(["w2", "w3"]).run()
        assert not app.exception, app.exception
        assert app.button(key="tune_sweep_go").label == "Sweep 2 jobs"
        app.button(key="tune_sweep_go").click().run()
        [plan] = app.started
        assert {i["job_id"]: [d["name"] for d in i["datasets"]] for i in plan} == {
            "a": ["w2", "w3"], "b": ["w2"],
        }


def _partial_app() -> None:
    import streamlit as st

    from ml_lab import app as ml_app
    from ml_lab import tuning

    read = ml_app._render_tuning_partial(tuning.get_job("a"))
    st.text(f"{len(tuning.summed_cells(read))} over {tuning.dataset_names(read['spec'])}")


def test_a_neighborhood_is_counted_on_the_results_only_once_switched_on(tuning_dir):
    from streamlit.testing.v1 import AppTest

    record = stored_job("a", ["w1"])
    app = AppTest.from_function(_partial_app, default_timeout=30).run()
    assert not app.exception and not app.get("button_group")
    record["spec"]["partial"] = [{**dataset("w2"), "combos": [{"buy_k": 0.5}]}]
    record["cells"]["w2"] = [scored({"buy_k": 0.5}, 3.0)]
    tu._write(record)
    app.run()
    assert not app.exception, app.exception
    assert app.text[0].value == "2 over ['w1']"
    [switch] = app.get("button_group")
    switch.set_value(["w2"]).run()
    assert not app.exception, app.exception
    assert app.text[0].value == "1 over ['w1', 'w2']"


# --- cells a stored run already answers -------------------------------------


def stored_run(
    config: AppleTraderConfig,
    days: "list[date]",
    *,
    feed: str = sim_data.DEFAULT_FEED,
    cash: float = 10_000.0,
    run_id: str = "20260616-120000-aaaaaa",
    rule_config: "dict | None" = None,
    created_at: "str | None" = None,
    **fields,
) -> dict:
    """A saved run record shaped exactly as `results.save_run` writes one:
    the engine's result spread over the top level, plus the run's identity.

    Stamped *now* unless told otherwise, so it is newer than every file a
    replay of it reads -- a run saved before one of those changed is stale and
    deliberately not reusable (`run_is_stale`).
    """
    profit_per_day = 100.0
    record = {
        "run_id": run_id,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "dataset": "d",
        "config_summary": {
            "personality": APPLE_TRADER_KEY,
            "provider": "rules",
            "model": "x",
            "symbols": [config.ticker],
            "days": [d.isoformat() for d in days],
            "feed": feed,
            "starting_cash": cash,
            "cycle_minutes": 5,
            "rule_based": True,
            "rule_config": asdict(config) if rule_config is None else rule_config,
            "replay_version": tu.replay_version(config, days, feed),
            "fees": trading_costs.fee_model_name(),
        },
        "decisions": [
            {"action": "buy", "status": "filled", "ts": et(day, "10:00")} for day in days
        ],
        "agent_log": [],
        "equity": [
            {"ts": et(day, "15:59"), "value": cash + profit_per_day * (i + 1)}
            for i, day in enumerate(days)
        ],
        "cycles_run": len(days),
        "final_value": cash + profit_per_day * len(days),
        "starting_cash": cash,
        "error": None,
        "interrupted": False,
        "summary": {},
        "judge": None,
    }
    record.update(fields)
    return record


class TestPriorRuns:
    """Which stored simulation runs may stand in for a cell of a grid.

    A cell *is* a Simulate run of that configuration -- same engine, same
    trader, same tape -- so a matching stored run answers it and replaying it
    would only produce the same number again. What has to match is every field
    of the decoded configuration plus the sessions, the tape and the starting
    cash; anything looser would put a different replay's number in the cell.
    """

    def job(self, **overrides):
        base = AppleTraderConfig(ticker=TICKER, buy_k=0.75, sell_k=0.10)
        return spec(**{
            "base": asdict(base),
            "axes": [{"name": "buy_k", "values": [0.5, 0.75]}],
            "datasets": [dataset("d")],
            **overrides,
        })

    def cell(self, job, overrides, runs):
        dataset = job["datasets"][0]
        return tu.prior_cell(tu.index_runs(runs), job, dataset, overrides)

    def config(self, job, **overrides):
        return tu.make_config(job["base"], overrides)

    def test_a_run_of_the_same_replay_answers_the_cell(self):
        job = self.job()
        run = stored_run(self.config(job, buy_k=0.5), [TUNE_DAY])
        cell = self.cell(job, {"buy_k": 0.5}, [run])
        assert cell["overrides"] == {"buy_k": 0.5}
        assert cell["run_id"] == run["run_id"] and cell["profit"] == 100.0

    def test_a_run_of_another_cell_does_not_answer_this_one(self):
        job = self.job()
        run = stored_run(self.config(job, buy_k=0.5), [TUNE_DAY])
        assert self.cell(job, {"buy_k": 0.75}, [run]) is None

    @pytest.mark.parametrize("field,value", [
        ("position_pct", 50.0), ("sell_k", 0.2), ("min_win_k", 0.3),
        # The signature leaves this one out (`SWEEPABLE` says why), so two runs
        # that differ in it share a Results row -- but they are not the same
        # replay, and a cell must not be answered by the other one.
        ("flatten_before_close_min", 9),
    ])
    def test_a_setting_the_grid_does_not_sweep_must_still_match(self, field, value):
        job = self.job()
        run = stored_run(self.config(job, buy_k=0.5, **{field: value}), [TUNE_DAY])
        assert self.cell(job, {"buy_k": 0.5}, [run]) is None

    @pytest.mark.parametrize("other", [
        {"days": [str(TEST_DAY)]},                    # other sessions
        {"days": [str(TUNE_DAY), str(TEST_DAY)]},     # more sessions
        {"feed": "iex"},                              # another tape
    ])
    def test_a_run_over_a_different_dataset_is_a_different_replay(self, other):
        job = self.job()
        config = self.config(job, buy_k=0.5)
        days = [date.fromisoformat(d) for d in other.get("days", [str(TUNE_DAY)])]
        run = stored_run(config, days, feed=other.get("feed", sim_data.DEFAULT_FEED))
        assert self.cell(job, {"buy_k": 0.5}, [run]) is None

    def test_a_run_on_other_starting_cash_is_a_different_replay(self):
        job = self.job()
        run = stored_run(self.config(job, buy_k=0.5), [TUNE_DAY], cash=50_000.0)
        assert self.cell(job, {"buy_k": 0.5}, [run]) is None

    def test_the_session_order_is_not_part_of_the_dataset(self):
        """The tape a replay reads, not the order a form happened to list it in."""
        job = self.job(datasets=[dataset("d", days=[str(TEST_DAY), str(TUNE_DAY)])])
        run = stored_run(self.config(job, buy_k=0.5), [TUNE_DAY, TEST_DAY])
        assert self.cell(job, {"buy_k": 0.5}, [run])["run_id"] == run["run_id"]

    def test_a_run_stored_before_a_field_existed_matches_what_it_meant_then(self):
        """A record without `breach_update` describes a run whose levels never
        moved intraday, so it answers the cell that has the update off -- and
        not the one at today's default, which is a different strategy."""
        job = self.job()
        run = stored_run(
            self.config(job, buy_k=0.5), [TUNE_DAY],
            rule_config={k: v for k, v in {**job["base"], "buy_k": 0.5}.items()
                         if k != "breach_update"},
        )
        switched_off = self.job(base={**job["base"], "buy_k": 0.5, "breach_update": "off"})
        assert self.cell(switched_off, {}, [run])["run_id"] == run["run_id"]
        assert AppleTraderConfig().breach_update != "off"  # today's default is not that
        assert self.cell(job, {"buy_k": 0.5}, [run]) is None

    @pytest.mark.parametrize("damage", [
        {"error": "no simulated tape price"},
        {"interrupted": True},
        {"cycles_run": 0},
    ])
    def test_a_run_that_did_not_finish_is_never_reused(self, damage):
        job = self.job()
        run = stored_run(self.config(job, buy_k=0.5), [TUNE_DAY], **damage)
        assert self.cell(job, {"buy_k": 0.5}, [run]) is None

    def test_an_llm_run_is_never_reused(self):
        job = self.job()
        run = stored_run(self.config(job, buy_k=0.5), [TUNE_DAY])
        run["config_summary"].update(rule_based=False, rule_config=None)
        assert self.cell(job, {"buy_k": 0.5}, [run]) is None

    def test_a_rule_set_this_build_cannot_decode_is_never_reused(self):
        """A record naming a removed model is refused rather than replayed on
        the model that is left, so it cannot answer a cell either."""
        job = self.job()
        config = self.config(job, buy_k=0.5)
        run = stored_run(
            config, [TUNE_DAY], rule_config={**asdict(config), "buy_k": 0.1, "sell_k": 0.5},
        )
        assert self.cell(job, {"buy_k": 0.5}, [run]) is None

    def test_the_newest_of_two_identical_replays_wins(self):
        job = self.job()
        config = self.config(job, buy_k=0.5)
        newer = stored_run(config, [TUNE_DAY], run_id="new")
        older = stored_run(config, [TUNE_DAY], run_id="old")
        assert self.cell(job, {"buy_k": 0.5}, [newer, older])["run_id"] == "new"

    def test_an_invalid_combination_is_a_hole_not_a_lookup(self):
        job = self.job(axes=[{"name": "sell_k", "values": [0.9]}])
        run = stored_run(self.config(job), [TUNE_DAY])
        assert self.cell(job, {"sell_k": 0.9}, [run]) is None

    def test_the_grid_and_the_baseline_are_both_looked_up(self):
        job = self.job()
        runs = [
            stored_run(self.config(job, buy_k=0.5), [TUNE_DAY], run_id="cell"),
            stored_run(self.config(job), [TUNE_DAY], run_id="base"),
        ]
        found = tu.prior_cells(job, runs)["d"]
        assert found[tu.overrides_key({"buy_k": 0.5})]["run_id"] == "cell"
        assert found[tu.overrides_key({})]["run_id"] == "base"
        # buy_k 0.75 is the base's own value, so the baseline run answers that
        # cell too -- same configuration, same sessions, same replay.
        assert found[tu.overrides_key({"buy_k": 0.75})]["run_id"] == "base"

    def test_every_dataset_is_looked_up_on_its_own_sessions(self):
        job = self.job(datasets=[dataset("d"), dataset("e", TEST_DAY)])
        runs = [
            stored_run(self.config(job, buy_k=0.5), [TEST_DAY], run_id="cell"),
            stored_run(self.config(job), [TEST_DAY], run_id="base"),
        ]
        found = tu.prior_cells(job, runs)
        assert found["d"] == {}
        assert found["e"][tu.overrides_key({"buy_k": 0.5})]["run_id"] == "cell"
        assert found["e"][tu.overrides_key({})]["run_id"] == "base"
        # Or only the dataset about to be added.
        assert set(tu.prior_cells(job, runs, [job["datasets"][1]])) == {"e"}

    def test_reuse_can_be_switched_off(self):
        job = self.job(reuse_runs=False)
        run = stored_run(self.config(job, buy_k=0.5), [TUNE_DAY])
        assert tu.prior_cells(job, [run]) == {"d": {}}

    def test_a_run_older_than_the_data_it_read_is_never_reused(self, store):
        """The `store` fixture writes this session's bars and daily history
        now, so a run stamped before them describes a replay off data that has
        since been rewritten -- a different forecast, different levels,
        different fills."""
        job = self.job()
        config = self.config(job, buy_k=0.5)
        fresh = stored_run(config, [TUNE_DAY])
        stale = stored_run(config, [TUNE_DAY], created_at="2026-06-01T12:00:00+00:00")
        assert tu.run_is_stale(stale) and not tu.run_is_stale(fresh)
        assert self.cell(job, {"buy_k": 0.5}, [stale]) is None
        assert self.cell(job, {"buy_k": 0.5}, [fresh])["run_id"] == fresh["run_id"]

    def test_a_legacy_run_without_input_versions_is_never_reused(self):
        job = self.job()
        run = stored_run(self.config(job, buy_k=0.5), [TUNE_DAY])
        del run["config_summary"]["replay_version"]
        assert tu.run_is_stale(run)
        assert self.cell(job, {"buy_k": 0.5}, [run]) is None

    def test_a_run_with_no_usable_timestamp_is_never_reused(self):
        job = self.job()
        run = stored_run(self.config(job, buy_k=0.5), [TUNE_DAY], created_at="whenever")
        assert self.cell(job, {"buy_k": 0.5}, [run]) is None

    def test_a_run_of_a_model_this_build_cannot_run_is_never_reused(self):
        """A record naming a removed model is refused rather than replayed on
        the model that is left, so it cannot answer a cell either."""
        job = self.job()
        config = self.config(job, buy_k=0.5)
        run = stored_run(
            config, [TUNE_DAY], rule_config={**asdict(config), "model_key": "persistence"},
        )
        assert tu.run_replay_key(run) is None

    def test_a_run_whose_fills_paid_other_fees_is_never_reused(self):
        """Runs stored before 2026-12-01 paid a flat $1.15 a fill and say
        nothing about fees; a replay now pays Alpaca's. Their profits are not
        the same quantity, so one cannot stand in for the other."""
        job = self.job()
        config = self.config(job, buy_k=0.5)
        current = stored_run(config, [TUNE_DAY])
        assert tu.run_replay_key(current) is not None
        before = stored_run(config, [TUNE_DAY])
        del before["config_summary"]["fees"]
        assert tu.run_replay_key(before) is None
        flat = stored_run(config, [TUNE_DAY])
        flat["config_summary"]["fees"] = "flat 1.15"
        assert tu.run_replay_key(flat) is None

    def test_runs_for_pair_is_one_symbol_and_one_saved_model(self):
        job = self.job()
        config = self.config(job)
        mine = stored_run(config, [TUNE_DAY], run_id="mine")
        other_symbol = stored_run(config, [TUNE_DAY], run_id="sym")
        other_symbol["config_summary"]["rule_config"]["ticker"] = "GOOGL"
        other_model = stored_run(config, [TUNE_DAY], run_id="mod")
        other_model["config_summary"]["rule_config"]["model_key"] = "something-else"
        llm = stored_run(config, [TUNE_DAY], run_id="llm")
        llm["config_summary"].update(rule_based=False)
        found = tu.runs_for_pair(
            [mine, other_symbol, other_model, llm], TICKER, config.model_key
        )
        assert [r["run_id"] for r in found] == ["mine"]


class TestDerivedGrids:
    """Tuning grids nobody submitted, read out of the run store.

    The mirror of `TestPriorRuns`: that asks which runs answer a grid somebody
    described, this asks which grids the runs describe by themselves -- runs
    agreeing on everything but one or two tunable fields, over the same
    sessions, tape and starting cash.
    """

    def base(self, **overrides) -> AppleTraderConfig:
        return AppleTraderConfig(**{
            "ticker": TICKER, "buy_k": 0.75, "sell_k": 0.10,
            # A legacy record's take, which still reads back as the grid it was.
            "momentum_drop": 1.0, "momentum_confirmation_bars": 0,
            **overrides,
        })

    def runs(self, configs, days=(TUNE_DAY,), **kwargs) -> "list[dict]":
        """Newest first, as `results.list_runs` hands them over."""
        return [
            stored_run(config, list(days), run_id=f"r{i}", **kwargs)
            for i, config in enumerate(configs)
        ]

    def test_runs_differing_in_one_field_are_a_one_axis_grid(self):
        runs = self.runs([self.base(buy_k=k) for k in (0.9, 0.8, 0.7)])
        [job] = tu.derived_jobs(runs)
        assert job["status"] == tu.DERIVED and tu.is_derived(job)
        assert job["spec"]["axes"] == [{"name": "buy_k", "values": [0.7, 0.8, 0.9]}]
        assert [c["overrides"]["buy_k"] for c in job["cells"]["d"]] == [0.7, 0.8, 0.9]
        assert all(c["run_id"] for c in job["cells"]["d"])

    def test_a_two_axis_grid_keeps_its_holes(self):
        """The point of the whole thing: the lattice is the product of the
        values seen, so a combination nobody ran is a blank square."""
        runs = self.runs([
            self.base(buy_k=b, sell_k=s)
            for b, s in ((0.7, 0.1), (0.7, 0.2), (0.9, 0.1))
        ])
        [job] = tu.derived_jobs(runs)
        assert [a["values"] for a in job["spec"]["axes"]] == [[0.7, 0.9], [0.1, 0.2]]
        assert len(job["cells"]["d"]) == 3
        assert len(tu.grid(job["spec"]["axes"])) == 4
        assert job["progress"] == {"done": 4, "total": 5, "reused": 4}

    def test_a_regular_sweep_with_a_step_missing_shows_the_hole(self):
        """Observed values alone can never leave a gap on one axis — every
        value is there because a run had it — so the swept step is inferred."""
        runs = self.runs([
            self.base(momentum_drop=m) for m in (0.0, 0.4, 0.8, 1.6, 2.0)
        ])
        [job] = tu.derived_jobs(runs)
        assert job["spec"]["axes"][0]["values"] == [0.0, 0.4, 0.8, 1.2, 1.6, 2.0]
        assert len(job["cells"]["d"]) == 5
        assert job["progress"] == {"done": 6, "total": 7, "reused": 6}

    def test_settings_that_are_not_a_sweep_are_left_alone(self):
        """Three values somebody tried are three settings, not a fine sweep
        riddled with holes."""
        runs = self.runs([self.base(buy_k=k) for k in (0.40, 0.45, 0.75)])
        [job] = tu.derived_jobs(runs)
        assert job["spec"]["axes"][0]["values"] == [0.40, 0.45, 0.75]

    def test_a_filled_value_is_carried_through_as_it_was_stored(self):
        """A cell is looked up by its overrides and 0.7 + 0.1 is not 0.8, so
        the inferred axis has to hand back the stored floats."""
        values = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        [job] = tu.derived_jobs(self.runs([self.base(buy_k=k) for k in values]))
        axis = job["spec"]["axes"][0]
        assert axis["values"] == values
        assert all(c["overrides"]["buy_k"] in axis["values"] for c in job["cells"]["d"])
        assert job["best"] is not None  # pick_best indexes the axis by value

    def test_an_integer_axis_stays_integer(self):
        runs = self.runs([
            self.base(flatten_before_close_min=m) for m in (2, 4, 8, 10)
        ])
        [job] = tu.derived_jobs(runs)
        assert job["spec"]["axes"][0]["values"] == [2, 4, 6, 8, 10]
        assert all(isinstance(v, int) for v in job["spec"]["axes"][0]["values"])

    def test_a_field_that_never_moved_is_not_an_axis(self):
        runs = self.runs([self.base(buy_k=k) for k in (0.7, 0.8, 0.9)])
        [job] = tu.derived_jobs(runs)
        assert [a["name"] for a in job["spec"]["axes"]] == ["buy_k"]

    def test_runs_over_different_sessions_are_different_grids(self):
        configs = [self.base(buy_k=k) for k in (0.7, 0.8, 0.9)]
        runs = self.runs(configs) + [
            stored_run(c, [TEST_DAY], run_id=f"t{i}") for i, c in enumerate(configs)
        ]
        jobs = tu.derived_jobs(runs)
        assert len(jobs) == 2
        assert {j["spec"]["datasets"][0]["days"][0] for j in jobs} == {
            str(TUNE_DAY), str(TEST_DAY)
        }

    def test_runs_at_different_starting_cash_are_different_grids(self):
        configs = [self.base(buy_k=k) for k in (0.7, 0.8, 0.9)]
        runs = self.runs(configs) + [
            stored_run(c, [TUNE_DAY], run_id=f"c{i}", cash=50_000.0)
            for i, c in enumerate(configs)
        ]
        assert len(tu.derived_jobs(runs)) == 2

    def test_a_setting_outside_the_axes_splits_the_grid(self):
        """Two momentum sweeps at two breach policies are two grids, not one
        surface with each cell run twice."""
        runs = self.runs([
            self.base(momentum_drop=m, breach_update=b)
            for b in ("off", "extreme") for m in (0.0, 1.0, 2.0)
        ])
        jobs = tu.derived_jobs(runs)
        assert len(jobs) == 2
        assert {j["spec"]["base"]["breach_update"] for j in jobs} == {"off", "extreme"}
        assert all([a["name"] for a in j["spec"]["axes"]] == ["momentum_drop"] for j in jobs)

    def test_a_grid_inside_a_denser_one_is_not_offered_as_well(self):
        """A full two-axis sweep would otherwise also appear as each of its
        rows and each of its columns."""
        runs = self.runs([
            self.base(buy_k=b, sell_k=s)
            for b in (0.7, 0.8, 0.9) for s in (0.1, 0.2, 0.3)
        ])
        [job] = tu.derived_jobs(runs)
        assert [a["name"] for a in job["spec"]["axes"]] == ["buy_k", "sell_k"]
        assert len(job["cells"]["d"]) == 9

    def test_too_few_runs_to_be_a_sweep(self):
        runs = self.runs([self.base(buy_k=k) for k in (0.7, 0.9)])
        assert tu.MIN_DERIVED_CELLS == 3 and tu.derived_jobs(runs) == []

    def test_runs_that_could_not_answer_a_cell_never_invent_a_grid(self):
        """Stale, unfinished and undecodable runs are refused as cells
        (`run_replay_key`), so they cannot make a grid either."""
        configs = [self.base(buy_k=k) for k in (0.7, 0.8, 0.9)]
        runs = self.runs(configs)
        runs[0]["created_at"] = "2026-06-01T12:00:00+00:00"  # older than its inputs
        runs[1]["interrupted"] = True
        assert tu.derived_jobs(runs) == []

    def test_the_newest_run_is_the_base_and_the_baseline(self):
        runs = self.runs([self.base(buy_k=k) for k in (0.9, 0.8, 0.7)])  # r0 is newest
        [job] = tu.derived_jobs(runs)
        assert job["spec"]["base"]["buy_k"] == 0.9
        assert job["baseline"]["d"]["run_id"] == "r0"
        # The baseline reads as a job's does -- the configuration with nothing
        # overridden -- whichever cell of the grid it happens to sit on.
        assert job["baseline"]["d"]["overrides"] == {}
        assert tu.dataset_names(job["spec"]) == ["d"] and set(job["cells"]) == {"d"}

    def test_the_best_cell_is_the_highest_profit(self):
        runs = self.runs([self.base(buy_k=k) for k in (0.7, 0.8, 0.9)])
        # `stored_run` pays 100 a session, so every cell ties; the pick then
        # goes to the first in grid order, as `pick_best` promises.
        [job] = tu.derived_jobs(runs)
        assert job["best"]["overrides"] == {"buy_k": 0.7}

    def test_an_id_survives_a_new_run_filling_a_hole(self):
        """The selection has to hold across a rerun, so the id is hashed from
        what defines the grid rather than from the runs in it."""
        configs = [self.base(buy_k=b, sell_k=s)
                   for b, s in ((0.7, 0.1), (0.7, 0.2), (0.9, 0.1))]
        [before] = tu.derived_jobs(self.runs(configs))
        filled = self.runs([*configs, self.base(buy_k=0.9, sell_k=0.2)])
        [after] = tu.derived_jobs(filled)
        assert before["job_id"] == after["job_id"]
        assert len(after["cells"]["d"]) == 4

    def test_the_grid_is_submittable_as_a_real_job(self, tuning_dir):
        """The one action a derived grid offers: it becomes a job that reuses
        every cell already on it and replays only the holes."""
        runs = self.runs([
            self.base(buy_k=b, sell_k=s)
            for b, s in ((0.7, 0.1), (0.7, 0.2), (0.9, 0.1))
        ])
        [job] = tu.derived_jobs(runs)
        assert tu.validate(job["spec"]) is None
        record = tu.submit(job["spec"], launch=False, runs=runs)
        assert record["progress"]["reused"] == 4  # 3 cells and the baseline
        assert record["progress"]["total"] == 5   # the 4-cell grid and the baseline


class TestSeededJob:
    """A job starts with what the run store already answers and replays the rest."""

    def job(self, **overrides):
        base = AppleTraderConfig(ticker=TICKER, buy_k=0.75, sell_k=0.10)
        return spec(**{
            "base": asdict(base),
            "axes": [{"name": "buy_k", "values": [0.5, 0.75]}],
            "datasets": [dataset("d")],
            **overrides,
        })

    def test_a_seeded_cell_is_stored_and_counted_as_done(self, tuning_dir):
        job = self.job()
        run = stored_run(tu.make_config(job["base"], {"buy_k": 0.5}), [TUNE_DAY])
        record = tu.submit(job, launch=False, runs=[run])
        [cell] = record["cells"]["d"]
        assert cell["overrides"] == {"buy_k": 0.5} and cell["run_id"] == run["run_id"]
        # The total is still the whole grid: the job ran it, it just did not
        # have to replay this one.
        assert record["progress"] == {"done": 1, "total": 3, "reused": 1}

    def test_the_worker_replays_only_the_holes(self, store, stub_model, tuning_dir):
        job = self.job()
        run = stored_run(tu.make_config(job["base"], {"buy_k": 0.5}), [TUNE_DAY])
        record = tu.submit(job, launch=False, runs=[run])
        done = tu.run_job(record["job_id"], progress=lambda m: None)

        assert done["status"] == tu.FINISHED
        assert done["progress"]["done"] == done["progress"]["total"] == 3
        by_cell = {tuple(c["overrides"].values()): c for c in done["cells"]["d"]}
        assert by_cell[(0.5,)]["run_id"] == run["run_id"]   # never replayed
        assert "run_id" not in by_cell[(0.75,)]             # swept here
        assert tu.reused_count(done) == 1

    def test_a_job_the_store_answers_entirely_replays_nothing(
        self, store, stub_model, tuning_dir
    ):
        job = self.job(datasets=[dataset("d"), dataset("e", TEST_DAY)])
        runs = [stored_run(tu.make_config(job["base"], o), days)
                for o in ({"buy_k": 0.5}, {"buy_k": 0.75}, {})
                for days in ([TUNE_DAY], [TEST_DAY])]
        record = tu.submit(job, launch=False, runs=runs)
        lines = []
        done = tu.run_job(record["job_id"], progress=lines.append)
        assert lines == [f"Tuning job {record['job_id']} finished."]
        assert done["progress"] == {"done": 6, "total": 6, "reused": 6}
        assert tu.reused_count(done) == 6
        assert done["best"]["reused"] == 2

    def test_an_added_dataset_is_seeded_from_the_store(self, tuning_dir):
        job = self.job()
        tu.submit(job, launch=False, runs=[])
        [record] = tu.list_jobs()
        record.update(status=tu.FINISHED)
        tu._write(record)
        run = stored_run(tu.make_config(job["base"], {"buy_k": 0.5}), [TEST_DAY])
        added = tu.add_dataset(record["job_id"], dataset("e", TEST_DAY), runs=[run], launch=False)
        assert [c["run_id"] for c in added["cells"]["e"]] == [run["run_id"]]
        assert added["progress"] == {"done": 1, "total": 6, "reused": 1}

    def test_nothing_stored_leaves_the_job_exactly_as_it_was(
        self, store, stub_model, tuning_dir
    ):
        record = tu.submit(self.job(), launch=False, runs=[])
        done = tu.run_job(record["job_id"], progress=lambda m: None)
        assert done["progress"] == {"done": 3, "total": 3, "reused": 0}
        assert tu.reused_count(done) == 0
        assert len(done["cells"]["d"]) == 2 and tu.is_scored(done["baseline"]["d"])

    def test_a_reused_cell_is_what_the_sweep_would_have_produced(
        self, store, stub_model, tuning_dir, monkeypatch, tmp_path
    ):
        """The claim the whole feature rests on: a stored run of a cell's
        configuration scores as that cell, down to the session."""
        from simlab import results as sim_results

        monkeypatch.setattr(sim_results, "RUNS_DIR", tmp_path / "runs")
        job = self.job()
        overrides = {"buy_k": 0.5}
        swept = tu.evaluate(job["datasets"][0], job["base"], overrides, job["starting_cash"])

        config = tu.make_config(job["base"], overrides)
        market = SimMarket([TICKER], [TUNE_DAY], job["datasets"][0]["feed"])
        result = SimulationEngine(market, SimulationConfig(
            personality=APPLE_TRADER_KEY, provider="rules", model="x", api_key="",
            symbols=[TICKER], days=[TUNE_DAY], starting_cash=job["starting_cash"],
            rule_config=asdict(config), feed=job["datasets"][0]["feed"],
        )).run()
        saved = sim_results.save_run(result, {}, dataset_name="d")

        reused = tu.prior_cell(
            tu.index_runs([saved]), job, job["datasets"][0], overrides
        )
        assert reused["run_id"] == saved["run_id"]
        for field in ("profit", "return_pct", "trades", "sells", "days_up", "worst_day",
                      "daily", "no_forecast_days"):
            assert reused[field] == swept[field], field


# --- the replay speed-ups ---------------------------------------------------


def naive_daily_bars_at(market, symbol, t):
    """`SimMarket.daily_bars_at` as it was before the per-day index."""
    today = t.astimezone(MARKET_TZ).date().isoformat()
    series = market.series[symbol]
    out = [b for b in series.daily_bars if str(b.get("t", ""))[:10] < today]
    todays = [b for b, ts in zip(series.minute_bars, series.minute_ts)
              if ts.astimezone(MARKET_TZ).date().isoformat() == today
              and ts + timedelta(seconds=BAR_SEC) <= t]
    if todays:
        out.append({"t": f"{today}T05:00:00Z", "o": float(todays[0]["o"]),
                    "h": max(float(b["h"]) for b in todays),
                    "l": min(float(b["l"]) for b in todays),
                    "c": float(todays[-1]["c"]),
                    "v": sum(float(b.get("v") or 0.0) for b in todays)})
    return out


def naive_day_volume(market, symbol, t):
    """`SimulationEngine._day_volume` as it was before the per-day index."""
    series = market.series[symbol]
    today = t.astimezone(MARKET_TZ).date()
    total = 0.0
    for bar, ts in zip(series.minute_bars, series.minute_ts):
        if ts + timedelta(seconds=BAR_SEC) > t:
            break
        if ts.astimezone(MARKET_TZ).date() == today:
            total += float(bar.get("v") or 0.0)
    return total


class TestReplaySpeedups:
    def market(self):
        return SimMarket([TICKER], [TUNE_DAY, TEST_DAY])

    def test_the_market_index_answers_exactly_as_the_scans_did(self, store):
        market = self.market()
        for day in (TUNE_DAY, TEST_DAY):
            steps = market.step_times(day)
            for t in [steps[0] - timedelta(minutes=1), *steps, steps[-1] + timedelta(hours=3)]:
                assert market.daily_bars_at(TICKER, t) == naive_daily_bars_at(market, TICKER, t)
                assert market.day_volume(TICKER, t) == naive_day_volume(market, TICKER, t)
                prior = [b for b in market.series[TICKER].daily_bars
                         if str(b["t"])[:10] < t.astimezone(MARKET_TZ).date().isoformat()]
                assert market.completed_daily_bars(TICKER, t) == prior
                assert market.prev_close(TICKER, t) == (float(prior[-1]["c"]) if prior else None)

    def test_the_market_hands_out_copies_of_its_cache(self, store):
        market = self.market()
        t = market.step_times(TEST_DAY)[3]
        market.completed_daily_bars(TICKER, t).append({"t": "junk"})
        assert market.completed_daily_bars(TICKER, t)[-1]["t"] != "junk"

    def test_the_replay_minute_frame_is_the_buffers_frame(self, store):
        """At every step the engine takes, row for row and column for column."""
        self._assert_fast_frame_is_the_buffers(self.market())

    def test_the_replay_minute_frame_is_the_buffers_frame_on_the_live_feed(self, store):
        """The same with the buffer re-tiered at every step -- SIP up to the
        settle cut, IEX after it -- and holes in both tapes."""
        for day in (TUNE_DAY, TEST_DAY):
            sip = sim_data._read_gz(sim_data.bars_path(TICKER, day))
            sim_data._write_gz(
                sim_data.bars_path(TICKER, day, "sip"), [b for i, b in enumerate(sip) if i != 25]
            )
            sim_data._write_gz(sim_data.bars_path(TICKER, day, "iex"), [
                dict(b, c=b["c"] + 0.01, v=40.0) for i, b in enumerate(sip) if i not in (3, 18)
            ])
        market = SimMarket([TICKER], [TUNE_DAY, TEST_DAY], sim_data.LIVE_FEED)
        assert market.series[TICKER].settle_after is not None
        self._assert_fast_frame_is_the_buffers(market)

    def _assert_fast_frame_is_the_buffers(self, market):
        original = momentum_regime.minute_frame
        engine = SimulationEngine(market, SimulationConfig(
            personality=APPLE_TRADER_KEY, provider="rules", model="x", api_key="",
            symbols=[TICKER], days=market.days,
        ))
        sym_state = engine.app.sym(TICKER)
        with simulation_context(market):
            assert momentum_regime.minute_frame is not original
            for day in market.days:
                for t in market.step_times(day):
                    engine._apply_step(t)
                    fast = momentum_regime.minute_frame(sym_state)
                    slow = original(sym_state)
                    if len(slow):
                        pd.testing.assert_frame_equal(fast, slow)
                    else:
                        assert len(fast) == 0
        assert momentum_regime.minute_frame is original


class TestCompareSettings:
    """The base and the shown configuration side by side, setting by setting."""

    def test_rows_line_up_and_only_the_changed_ones_are_marked(self):
        base = tu.make_config({"model_key": "highlow", "ticker": "AAPL"}, {})
        other = tu.make_config({"model_key": "highlow", "ticker": "AAPL"}, {"buy_k": 0.9})
        rows = tu.compare_settings(base, other)
        changed = [r["setting"] for r in rows if r["changed"]]
        assert "Buy distance" in changed and "Instrument" not in changed
        assert [r["setting"] for r in rows] == [n for _, n, _ in config_settings(base)]

    def test_a_setting_only_one_side_has_sits_in_its_place(self):
        record = {"model_key": "highlow", "ticker": "AAPL", "scale_in": True}
        base = tu.make_config(record, {"position_pct": 100.0})
        other = tu.make_config(record, {"position_pct": 50.0})
        rows = tu.compare_settings(base, other)
        names = [r["setting"] for r in rows]
        step = next(r for r in rows if r["setting"] == "Next buy")
        assert step["base"] is None and step["changed"]
        assert names.index("Next buy") == names.index("Buy again lower while cash allows") + 1
        assert names[-2:] == ["Sit out these sessions", DOWN_GAMMA_LABEL]
        assert names.index(SPY_FALL_LABEL) == names.index("Stand down after a trade under") + 1
