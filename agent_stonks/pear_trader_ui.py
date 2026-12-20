"""Pear Trader's form, shared by the live Agent tab and SimLab's Simulate tab.

The rule has three numbers worth a widget -- the entry and exit levels, both
percentiles of C over the model's fit period, and the time limit -- plus the
size and the closing flatten every rule agent has. The pair and the 15-minute
interval are the model's, not settings: the exported pack was fitted on AMD-MU
at 15 minutes only.
"""
from __future__ import annotations

import streamlit as st

from . import pear_model
from .agent_notes import agent_note
from .pear_trader import (
    DEFAULT_LAST_ENTRY_MINUTE,
    PearTraderConfig,
    config_error,
)


def params(prefix: str, seed: "PearTraderConfig | None" = None) -> "PearTraderConfig | None":
    """The rule's settings as one config, or None when the model is missing or
    the settings cannot run. `prefix` keys the widgets (the live form's is kept
    across restarts by `last_setup`); `seed` is the running agent's config, the
    numbers the widgets open on."""
    pack = pear_model.load()
    if pack is None:
        st.error(pear_model.unavailable_reason())
        return None
    start = seed or PearTraderConfig()
    have = pear_model.percentiles(pack)

    def level(pct: float, sign: str) -> str:
        return f"p{pct:g}  (C {sign} {pear_model.percentile(pack, pct):+.2f})"

    st.caption(
        f"{' and '.join(pack['pair'])}, read at every 15-minute close from 09:45; no buy "
        f"after 15:45. Model fitted {pack['fit']['from']} – {pack['fit']['through']}."
    )
    col_a, col_b = st.columns(2)
    entry_pct = col_a.selectbox(
        "Buy the laggard when C is under",
        have,
        index=have.index(float(start.entry_pct)) if float(start.entry_pct) in have else 0,
        format_func=lambda p: level(p, "<"),
        key=f"{prefix}entry_pct",
        help="The fit period's percentile of C, the 15-minute co-movement score, that counts as "
        "a divergence. The research picked p10 on validation.",
    )
    exit_pct = col_b.selectbox(
        "Sell once C since the divergence reaches",
        have,
        index=have.index(float(start.exit_pct)) if float(start.exit_pct) in have else 0,
        format_func=lambda p: level(p, "≥"),
        key=f"{prefix}exit_pct",
        help="C measured over everything since the divergence began, from the close before it "
        "to now: at or above this percentile the gap has healed. The research picked the median.",
    )
    hold = col_a.number_input(
        "Time limit (15-minute intervals)",
        min_value=1, max_value=26, value=int(start.hold_intervals), step=1,
        key=f"{prefix}hold_intervals",
        help="Sold this many intervals after the divergence if it has not healed. 12 = 3 hours, "
        "the research's pick.",
    )
    position_pct = col_b.number_input(
        "Position size (% of cash)",
        min_value=1.0, max_value=100.0, value=float(start.position_pct), step=5.0,
        key=f"{prefix}position_pct",
    )
    flatten = col_a.number_input(
        "Flatten before the close (min)",
        min_value=1, max_value=60, value=int(start.flatten_before_close_min), step=1,
        key=f"{prefix}flatten_before_close_min",
    )
    config = PearTraderConfig(
        pair=tuple(pack["pair"]),
        entry_pct=float(entry_pct),
        exit_pct=float(exit_pct),
        hold_intervals=int(hold),
        last_entry_minute=DEFAULT_LAST_ENTRY_MINUTE,
        position_pct=float(position_pct),
        flatten_before_close_min=int(flatten),
    )
    refusal = config_error(config, pack)
    if refusal is not None:
        st.error(f"Pear Trader cannot run on these settings: {refusal}.")
        return None
    tested = (
        float(entry_pct), float(exit_pct), int(hold)
    ) == (float(pack["rule"]["entry_pct"]), float(pack["rule"]["exit_pct"]), int(pack["rule"]["hold_intervals"]))
    test = (pack.get("results") or {}).get("test") or {}
    if tested and test.get("mean_bps") is not None:
        st.caption(
            f"The tested rule. {test['from'][:4]} test: {test['mean_bps']:+.1f} bps a trade over "
            f"{int(test['trades'])} trades after 1 bp a side, t = {test['t_stat']:.2f} — not "
            "distinguishable from luck yet."
        )
    elif not tested:
        st.caption(":material/warning: Not the tested rule (p10 / p50 / 12 intervals): these "
                   "settings have not been run on unseen data.")
    agent_note(
        "Pear Trader reads AMD and MU at every 15-minute close: each stock's move in its own "
        "typical-move units (its mean move in that slot over the previous 20 sessions, SIP), and "
        "their co-movement C = 2ab/(a²+b²+1). When C falls under the entry percentile the two "
        "moved apart far more than usual, and the stock lower than the other implies is bought. "
        "It is sold once C measured since the divergence began is back at the exit percentile — "
        "the gap has healed — or after the time limit, or at the closing flatten. One position "
        "at a time; no buy at the close that sold a healed position."
    )
    return config
