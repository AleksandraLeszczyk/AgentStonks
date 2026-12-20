"""What SimLab (`simlab.app`) and ML Lab (`ml_lab.app`) both draw.

- the **Datasets** tab: one store and one list of datasets (`simlab.data`), so a
  dataset downloaded in either app is there in the other on its next rerun;
- the Apple Trader form, one copy of its help text for SimLab's Simulate tab and
  ML Lab's Tuning tab;
- the tab bar's plumbing: only the open tab is drawn, its widgets put back;
- the stored runs, read once per version of the run store, and the chart style.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta, timezone

import plotly.graph_objects as go
import streamlit as st

from agent_stonks import apple_trader_ui, minute_momentum
from agent_stonks.agent_notes import agent_note
from agent_stonks.apple_trader import AppleTraderConfig
from agent_stonks.config import PALETTE

from . import data as sim_data
from . import results as sim_results



@st.cache_data(show_spinner=False)
def load_runs(signature: tuple) -> list[dict]:
    # `signature` is unused on purpose: it is the cache key, so the store is
    # re-read exactly when a run file is added, changed, or deleted. It must
    # not be underscore-prefixed -- Streamlit excludes those from the key.
    return sim_results.list_runs()


def stored_runs() -> list[dict]:
    """Stored run records, re-read only when the run store actually changes.
    Full records carry decisions and agent logs, so parsing every one of them
    on every rerun adds up."""
    return load_runs(sim_results.store_signature())


def chart_layout(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=40, r=20, t=30, b=30),
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["panel"],
        font=dict(color=PALETTE["text"]),
        xaxis=dict(gridcolor=PALETTE["grid"]),
        yaxis=dict(gridcolor=PALETTE["grid"]),
        showlegend=True,
    )
    return fig


# ---------------------------------------------------------------------------
# Tab — datasets
# ---------------------------------------------------------------------------

def _incomplete_note(item: "sim_data.IncompleteFile") -> str:
    """What happens next to a stored day that is short of its session."""
    if datetime.now(timezone.utc) < sim_data.session_final_at(item.day):
        return "re-downloaded once the session is over (16:30 ET)"
    if item.fixable:
        return "re-download pending (retried automatically)"
    return "no longer downloadable on this feed"


def _queue_add_symbols(name: str) -> None:
    """A row's "Add symbol" submit: hand the symbols to this run's download
    (above the list) and close the popover, which would otherwise sit open
    over the download's progress."""
    raw = st.session_state.get(f"add_sym_{name}", "")
    symbols = [s.strip().upper() for s in raw.split(",") if s.strip()]
    if symbols:
        st.session_state["ds_add_symbols"] = (name, symbols)
        st.session_state[f"add_sym_{name}"] = ""
        st.session_state[f"add_sym_pop_{name}"] = False


def render_datasets_tab() -> None:
    agent_note(
        "Datasets are named bundles of symbols + a date range + a **feed**. Minute bars "
        "(04:00–20:00 ET), daily history, news, and SPY/VIX context are stored locally, "
        "deduplicated per (feed, symbol, day) — overlapping datasets never re-download a day."
    )
    agent_note(
        ":material/info: **The feed is part of the data, not a download setting.** "
        "`live` (the default) replays what the live app sees: bars that ended 15 or more "
        "minutes ago are SIP (the consolidated tape), the newest 15 are IEX — one venue, "
        "roughly 4% of the volume, standing in for the live app's single-venue Finnhub "
        "candles, which cannot be downloaded after the fact. Its daily history is "
        "yfinance's, where the live models read theirs. `yfinance` and `sip` are the "
        "consolidated tape for every bar, `iex` the one venue for every bar; any agent "
        "whose rules are thresholds over the bars can trade a different day on each tape. "
        "The same day on two feeds is stored twice, on purpose."
    )
    st.warning(
        f":material/schedule: **yfinance reaches back {sim_data.YF_MINUTE_WINDOW_DAYS} days.** "
        "Yahoo serves 1-minute history for the last "
        f"{sim_data.YF_MINUTE_WINDOW_DAYS} days only, so a yfinance dataset cannot start "
        f"before **{date.today() - timedelta(days=sim_data.YF_MINUTE_WINDOW_DAYS)}** — "
        "earlier days download empty. Use `live` or `sip` (Alpaca) for an older window. "
        "yfinance bars also carry no per-bar VWAP."
    )
    # Not an st.form: a form sends nothing until it is submitted, so a half-
    # filled one would come back empty after a look at another tab (hidden
    # tabs are not drawn, `draw_tab`). Its keyed fields are kept instead, and
    # a rerun of this tab is cheap.
    with st.container(border=True):
        name = st.text_input(
            "Dataset name", placeholder="e.g. nvda-earnings-week", key="ds_form_name")
        symbols_raw = st.text_input(
            "Symbols (comma-separated)", placeholder="NVDA, AAPL", key="ds_form_symbols")
        col_start, col_end, col_feed = st.columns(3)
        start = col_start.date_input(
            "Start", value=date.today() - timedelta(days=7), key="ds_form_start")
        end = col_end.date_input(
            "End",
            value=sim_data.last_final_day(datetime.now(timezone.utc), sim_data.session_final_at),
            key="ds_form_end",
            help=(
                "Today can be included from 16:30 ET, once its regular session has settled. "
                "Its after-hours minutes (to 20:00 ET) are downloaded automatically after "
                "20:30 ET, which makes the runs that read the day stale once."
            ),
        )
        # Read from the environment only, never drawn: a password field still
        # sends its value to the browser.
        api_key = os.getenv("ALPACA_API_KEY", "")
        api_secret = os.getenv("ALPACA_SECRET", "")
        feed = col_feed.selectbox(
            "Feed",
            list(sim_data.FEEDS),
            key="ds_form_feed",
            help=(
                "Alpaca credentials come from `ALPACA_API_KEY` / `ALPACA_SECRET` in the "
                f"environment ({'set' if api_key and api_secret else '**not set**'}). They are "
                "required for the `live`, `iex` and `sip` feeds. On `yfinance` they are optional "
                "and fetch news only — without them the dataset has no news."
            ),
        )
        submitted = st.button(
            "Download dataset", icon=":material/download:", type="primary",
            key="ds_form_download",
        )

    if submitted:
        symbols = [s.strip().upper() for s in symbols_raw.split(",") if s.strip()]
        if not name.strip() or not symbols:
            st.error("A dataset needs a name and at least one symbol.")
        elif feed != "yfinance" and not (api_key and api_secret):
            st.error(
                f"Alpaca credentials are required for the `{feed}` feed. Set "
                "`ALPACA_API_KEY` and `ALPACA_SECRET` in `.env` and restart the app."
            )
        else:
            with st.status(f"Downloading '{name}'…", expanded=True) as status:
                try:
                    ds = sim_data.create_dataset(
                        name.strip(), symbols, start, end, api_key, api_secret, feed,
                        progress=st.write,
                    )
                    status.update(
                        label=f"Dataset '{ds.name}' ready — {len(ds.days)} trading day(s)",
                        state="complete",
                    )
                except Exception as exc:
                    status.update(label=f"Download failed: {exc}", state="error")

    # A row's "Add symbol" form, submitted on the run before: downloaded here,
    # where the form above shows its download, so the list below is current.
    adding = st.session_state.pop("ds_add_symbols", None)
    if adding:
        ds_name, new_symbols = adding
        with st.status(f"Adding {', '.join(new_symbols)} to '{ds_name}'…", expanded=True) as status:
            try:
                ds = sim_data.add_symbols(ds_name, new_symbols, api_key, api_secret, progress=st.write)
                status.update(
                    label=f"Dataset '{ds.name}' now carries {', '.join(ds.symbols)} — "
                    f"{len(ds.days)} trading day(s)",
                    state="complete",
                )
            except Exception as exc:
                status.update(label=f"Adding to '{ds_name}' failed: {exc}", state="error")

    datasets = sim_data.list_datasets()
    st.divider()
    if not datasets:
        st.info("No datasets yet.")
        return
    size_mb = sim_data.store_size_bytes() / 1e6
    st.markdown(f"##### Stored datasets — shared store {size_mb:.1f} MB")
    # What the automatic repair (`repair_incomplete_store`) could not fix yet:
    # a day still trading, or one Yahoo no longer serves. A day whose session
    # is whole is not one of them -- only its after-hours tape is to come.
    incomplete = [
        f for f in sim_data.incomplete_files() if f.kind == "bars" and not f.session_whole
    ]
    for ds in datasets:
        with st.container(border=True, horizontal=True, vertical_alignment="center"):
            st.markdown(
                f"**{ds.name}** — {', '.join(ds.symbols)} · {ds.start} → {ds.end} "
                f"· {len(ds.days)} trading day(s) · `{ds.feed}`"
            )
            with st.popover(
                "Add symbol", icon=":material/add:", key=f"add_sym_pop_{ds.name}",
                on_change="rerun",
            ):
                with st.form(f"add_sym_form_{ds.name}", border=False):
                    st.text_input(
                        "Symbols (comma-separated)", placeholder="MSFT, AMD",
                        key=f"add_sym_{ds.name}",
                    )
                    agent_note(
                        f"Downloaded over {ds.start} → {ds.end} on `{ds.feed}`, only what the "
                        "store is missing. The symbols already in the dataset are left alone."
                    )
                    st.form_submit_button(
                        "Download and add", icon=":material/download:", type="primary",
                        on_click=_queue_add_symbols, args=(ds.name,),
                    )
            if st.button("Delete", key=f"del_ds_{ds.name}", icon=":material/delete:"):
                sim_data.delete_dataset(ds.name)
                st.rerun()
        lo, hi = ds.date_range()
        reach = set(sim_data.weekdays(lo, hi)) | set(minute_momentum.prior_week_days(lo))
        partial = [
            f for f in incomplete
            if f.feed in sim_data.minute_tapes(ds.feed) and f.symbol in ds.symbols and f.day in reach
        ]
        if partial:
            groups: "dict[tuple[str, str], list[date]]" = {}
            for item in partial:
                groups.setdefault((item.symbol, _incomplete_note(item)), []).append(item.day)
            week_before = sum(1 for item in partial if item.day < lo)
            st.caption(
                f":material/warning: {len(partial)} stored day(s) are not whole"
                + (f" ({week_before} in the week before the first session, read only for "
                   "`abs_mean_minute_momentum`)" if week_before else "")
                + " — "
                + "; ".join(
                    f"{symbol} {days[0]}"
                    + (f" → {days[-1]} ({len(days)} days)" if len(days) > 1 else "")
                    + f": {note}"
                    for (symbol, note), days in groups.items()
                ),
                help="\n\n".join(f"{item.symbol} {item.day}: {item.reason}" for item in partial),
            )


# The labs' half of the Apple Trader form (see `agent_stonks.apple_trader_ui`).
# Its wording is about what is worth sweeping and how a setting lands in
# Results; the dashboard's is about the run that is about to start.
APPLE_TRADER_COPY = dict(
    unavailable_suffix="not in the datasets",
    instrument_help=(
        "The one symbol the run trades.\n\n"
        "- Only symbols a saved model covers are listed — the models are the strategy "
        "here, so the instrument and the model constrain each other.\n"
        "- The same rules over two symbols are two configurations in Results, never "
        "one averaged row."
    ),
    model_help=(
        "Which saved model the run trades on, and with it which rules. Only the "
        "models fitted on the instrument above are listed."
    ),
    sections={
        "dayrange": (
            "Two knobs, and they are the whole strategy.\n\n"
            "- At 9:35 the model forecasts where today's high **H** will land.\n"
            "- The buy rests `buy × unit` below it; the sell, first of the Exits, "
            "`sell × unit` below it or a distance above the fill.\n"
            "- Each distinct pair is its own configuration in Results — sweeping them is "
            "the intended use.\n"
            "- The defaults are each model and instrument's ML Lab Tuning pick: in sample, "
            "on a few weeks of days.\n\n"
            "No entry mode and no probability — neither means anything to a forecast of "
            "the day's range, and the signature leaves them out so a day-range result is "
            "never filed beside a momentum one."
        ),
        "dayrange_breach": (
            "What a session that trades outside the forecast does to it.\n\n"
            "- Each choice is its own configuration in Results.\n"
            "- Queue the same levels three times and let the datasets say whether either "
            "update is worth anything — neither has ever been swept."
        ),
        "dayrange_exits": (
            "Five exits. The first four are measured from the fill and switched off by a 0 "
            "in their first box.\n\n"
            "- **Stop loss** — a share of what the trade is playing for.\n"
            "- **Momentum fade** — a share of the position, after a wait.\n"
            "- **Sell at forming zone** — the same share after the same wait, on a stall "
            "zone; both takes on means whichever fires first.\n"
            "- **Time limit** — everything, on the first bar in profit once the position "
            "is that old.\n"
            "- **Rapid SPY drop** — everything, at market, on a fast SPY fall; then no "
            "buy for the rest of the session (its box).\n"
            "- Each switched-on knob is in the signature, so sweeping one queues its own "
            "configuration. With all off a run files beside the records made before the "
            "exit existed, which replay that way."
        ),
        "dayrange_skip": (
            "Sessions the replay does not trade: no forecast, no order. In the signature as "
            "`skip=...`; a record from before the rule replays with none.\n\n"
            "The box under them holds back buys within a session instead: while the day is "
            "down and net gamma is negative."
        ),
        "dayrange_breaker": (
            "When to stop for the day.\n\n"
            "- The weak-trade threshold is its own axis on ML Lab's Tuning tab, and worth one: it "
            "changes how many trades a session takes at all — the number most of the other "
            "knobs only nudge.\n"
            "- SPY's breaker ends the day's buying on a market fall, `breaker=spy<-3xusual`."
        ),
        "momentum": (
            "Fast&Furious's rules: a forecast of the next 30 minutes' momentum at every bar, "
            "bought when it is extreme.\n\n"
            "- **Entry threshold** — the quantile of |forecast| over the last 20 sessions "
            "it has to reach; **hold** — how long after the last buy signal; **stop** — in "
            "forecast 2-hour drops under the fill; **sell signal** — close a long on a "
            "forecast at or under minus the threshold.\n"
            "- In the signature as `q=0.95,stop=1.5dn,hold=30m,sellexit`; the day-range "
            "fields are not, since nothing reads them under this model.\n"
            "- The defaults are notebook 06's pick on 2025, long side only. Its long trades "
            "made +$116 on 2026 to 4 September and +$191 on the test month at $10,000 a "
            "trade — inside what luck alone makes, by the notebook's placebo."
        ),
        "probability": (
            "GoodMoments' rules: at every bar the chance of a +0.2 ADR rise before the close, "
            "against the same trees' chance on the clock and volatility alone — bought when "
            "the difference (the edge) is large enough.\n\n"
            "- **Entry** — the edge a buy needs; **take** / **stop** — in ADRs over and under "
            "the fill; **take follows intraday volatility** — the take from the take-profit at "
            "the session's most volatile minute down to a second number at its quietest, moved "
            "every bar (off in the notebook's pick); **momentum confirmation** — HighLow's "
            "behaviour table over N bars: no buy on negative momentum, a reached take held "
            "while momentum is positive (0 = off, the notebook's pick); **sell when the edge "
            "fades** — off in the notebook's pick; **circuit breaker** — each stop raises the "
            "entry for the rest of the session (not in the notebook).\n"
            "- In the signature as `enter=+0.02,exit=off,take=0.2A,stop=0.75A`, a take that "
            "follows volatility as `take=0.4..0.1A@vol`, the breaker as `raise=0.05/stop`, the "
            "confirmation as `confirm=3b`; a record from before the breaker replays without "
            "it; the "
            "day-range fields are not, since nothing reads them under this model.\n"
            "- The defaults are notebook 4's design 2, chosen on July–December 2025: +$496 on "
            "199 test sessions at $10,000 a trade, inside the placebo spread."
        ),
        "room": (
            "GoodMoments3's rules: at every bar from 09:34 to 13:59 a forecast of the next two "
            "hours' high and low — the room up and the room down — bought when there is enough "
            "more room up.\n\n"
            "- **Entry** — the room up at least this × the room down; **take** — this share of "
            "the room up over the decision bar's close; **stop** — this many rooms down under "
            "it; **out after** — minutes from the decision (the forecasts' own two hours).\n"
            "- In the signature as `rr=1.1,take=0.75U,stop=3D,hold=120m`; the day-range "
            "fields are not, since nothing reads them under this model.\n"
            "- The defaults are notebook 5's pick on July–December 2025, long only: +$1,049 on "
            "2026 to 16 October at $10,000 a trade (68 trades, Sharpe 1.52), beating 90% of "
            "placebos — suggestive, not conclusive."
        ),
        "probability_breaker": (
            "Each stop raises the edge a buy needs for the rest of the session, on top of "
            "the 15-minute pause. In the signature as `raise=0.05/stop` while it is on; a "
            "Tuning axis of its own.\n\n"
            "- SPY's breaker ends the day's buying on a market fall, `breaker=spy<-3xusual`."
        ),
        "gm_stop_raise": (
            "How much each stop raises the entry, for the rest of the session: the entry plus "
            "this × the day's stops. 0.05 by default, picked off the stored runs rather than "
            "swept — sweep it here. Unticked, a stop only pauses entries for 15 minutes."
        ),
        "hybrid_levels": (
            "The second vote: from 09:35 a GoodMoments buy also needs the bar to close at or "
            "under {model}'s buy level, this far under its predicted high, moved through a "
            "breach under the rule below. It only votes — every exit is GoodMoments'.\n\n"
            "- In the signature as `buy<=H-0.6R` (plus `breach=…`, `keep_width`) after "
            "GoodMoments' own tokens."
        ),
    },
    help={
        "hybrid_buy_k": (
            "{model}'s buy distance on {ticker}, **{buy_k}** unless the hybrid has a base of "
            "its own: a GoodMoments buy after 09:35 needs the close at or under it.\n\n"
            "- A grid axis on ML Lab's Tuning tab (`buy_k`), beside GoodMoments' entry."
        ),
        "model_highlow2_goodmoments": (
            "GoodMoments' rules, with HighLow2 voting on every buy after the opening window: "
            "09:30–09:34 the edge alone buys, from 09:35 the bar also has to close at or under "
            "HighLow2's buy level. Every exit is GoodMoments'.\n\n"
            "- Reads both models' inputs (see each one's note): GoodMoments' from Alpaca at "
            "every minute, HighLow2's at 09:35 from the IEX opening and pre-market.\n"
            "- With no base configuration of its own it starts from GoodMoments' pair (its "
            "base, if set) and HighLow2's buy distance."
        ),
        "model_highlow_goodmoments": (
            "HighLow2 + GoodMoments' design with HighLow voting: 09:30–09:34 the edge alone "
            "buys, from 09:35 the bar also has to close at or under HighLow's buy level. Every "
            "exit is GoodMoments'.\n\n"
            "- Reads both models' inputs (see each one's note): GoodMoments' from Alpaca at "
            "every minute, HighLow's at 09:35 from ~220 days of the ticker's SIP history (with "
            "SPY's, its peers' and the pre-market where its HighLow reads them; MU's opening from "
            "IEX), cached under `data/highlow/`, and the dataset's opening.\n"
            "- With no base configuration of its own it starts from GoodMoments' pair (its "
            "base, if set) and HighLow's buy distance, unit and breach rule."
        ),
        "model_fastfurious": (
            "Its own rules, not the day-range levels: a buy when the 30-minute momentum "
            "forecast is in the top 10% of the last 20 sessions', out 30 minutes after the "
            "last signal or at a stop sized by its 2-hour range forecast (and on a sell "
            "signal, if switched on).\n\n"
            "- Reads every input from Alpaca, whatever the dataset's tape: ~200 days of SIP "
            "and IEX minute bars before each replayed day and the day's own, cut at each "
            "minute to SIP 15 minutes back and IEX since (ALPACA_API_KEY / ALPACA_SECRET), "
            "cached under `data/fastfurious/`; the option tables are the shared ones "
            "(`data/option_positioning/`, the 21 nights before each day); Yahoo's analyst "
            "notes, filtered to those stamped before each minute. A cold first replay "
            "fetches for a few minutes.\n"
            "- AAPL runs the amended re-run (`fastfurious_AAPL_amended`, since 21 Oct 2026); "
            "a result stored before then was traded on the original recipe's forecasts.\n"
            "- The trades are the dataset's tape and fills, the forecast the model's own "
            "tape: on a yfinance dataset a stop is checked on yfinance's lows.\n"
            "- A stop does not end the session: the next buy waits until the forecast has "
            "left the buy zone, as in the notebook."
        ),
        "model_goodmoments": (
            "Its own rules, not the day-range levels: a buy when the model's probability of a "
            "+0.2 ADR rise before the close is at least 2 points over the time-and-volatility "
            "model's, a take at +0.2 ADR, a stop at −0.75 ADR, otherwise held to the close "
            "(AAPL's notebook pick; AMD's stop is 0.5, NVDA's rules enter at +0.10 with take "
            "and stop 0.2, MU's enter at +0.08, sell under −0.02, stop 0.3).\n\n"
            "- Reads every input from Alpaca, whatever the dataset's tape: ~130 days of SIP and "
            "IEX minute bars before each replayed day and the day's own, cut at each minute to "
            "SIP 15 minutes back and IEX since (ALPACA_API_KEY / ALPACA_SECRET), cached under "
            "`data/fastfurious/` (shared with Fast&Furious); last night's option table from "
            "the shared option cache, priced the notebook's way (`data/goodmoments/`); "
            "Yahoo's analyst price targets as stamped before each bar.\n"
            "- NVDA's also reads the same tapes of QQQ, SMH, AMD, AVGO, TSM and MU, SIP's trade "
            "counts (`data/goodmoments/trades/`) and the earnings dates SimLab keeps; MU's "
            "reads SMH's tapes.\n"
            "- The trades are the dataset's tape and fills, the forecast the model's own tape: "
            "on a yfinance dataset the take and the stop are checked on yfinance's bars.\n"
            "- A stop does not end the session: entries pause 15 minutes, as in the notebook."
        ),
        "model_goodmoments3": (
            "Its own rules, not the day-range levels: buy when the forecast room up over the "
            "next two hours is at least 1.1 × the room down, a take at 0.75 × the room up, a "
            "stop at 3 × the room down, otherwise out after the two hours (AMD's notebook 5 "
            "pick; MU's long-only rule is 0.933, 1 and 3).\n\n"
            "- Reads every input from Alpaca, whatever the dataset's tape: ~130 days of SIP and "
            "IEX minute bars before each replayed day and the day's own, cut at each minute to "
            "SIP 15 minutes back and IEX since, and the morning's pre-market the same way "
            "(`data/fastfurious/`, `data/goodmoments3/`); last night's option table from the "
            "shared option cache; for AMD Yahoo's analyst actions as stamped before each bar; "
            "for MU LRCX's history, SMH's tapes and the 20 pre-markets before the day.\n"
            "- The trades are the dataset's tape and fills, the forecast the model's own "
            "tape: on a yfinance dataset the take and the stop are checked on yfinance's bars.\n"
            "- Half days are not traded: the model was fitted on full sessions."
        ),
        "model_highlow": (
            "The day-range rules on HighLow's predicted high and range. The shipped "
            "distances are ML Lab Tuning picks, in sample, so sweep them again there once "
            "more weeks are stored.\n\n"
            "- Reads Alpaca SIP minute history *before* each replayed day (ALPACA_API_KEY "
            "/ ALPACA_SECRET), cached under `data/highlow/` — the first replay fetches it."
        ),
        "skip_events": (
            "What a replay can know of each, as of that morning:\n\n"
            "- **Day after earnings** — Yahoo's earnings dates, kept under "
            "`data/simlab/session_context/` like the Orchestra selection's.\n"
            "- **CPI**, **jobs report** — the calendar (`agent_stonks/calendars/shock_days.csv`).\n"
            "- **Market / geopolitical shock** — the calendar's hand-marked rows (to 25 Sep "
            "2026, only those known before the open), then the shock flags the live app's "
            "pre-market briefings recorded before 09:35. A day after the calendar that the "
            "live app never briefed counts as an ordinary day."
        ),
        "model_highlow2": (
            "The day-range rules on HighLow2's predicted high and range. AAPL's distances "
            "are a weak Tuning pick (2026-10-04); GOOG's were never swept, so sweep them on "
            "ML Lab's Tuning tab.\n\n"
            "- Reads every input from Alpaca, whatever the dataset's tape: SIP and IEX "
            "minute history before each replayed day, and that morning's IEX opening and "
            "pre-market (ALPACA_API_KEY / ALPACA_SECRET), cached under `data/highlow2/` — "
            "the first replay fetches it.\n"
            "- Fitted without shock days, so a replay through earnings scores a forecast "
            "of an ordinary day."
        ),
        "model_highlow_chain": (
            "The day-range rules on HighLow2's 9:35 forecast, made again every five minutes "
            "from 10:30 by HighLow_1h (the high and low to 13:30) and from 13:30 by HighLow_4h "
            "(to the close); the levels are rebuilt from each. Never tuned: it starts from the "
            "shared defaults, so sweep it on ML Lab's Tuning tab.\n\n"
            "- Reads every input from Alpaca, whatever the dataset's tape: HighLow2's history "
            "and morning (`data/highlow2/`), the SIP and IEX minute tape before and of each "
            "replayed day, cut at each decision as a basic plan would see it "
            "(`data/fastfurious/`), last night's option table (`data/option_positioning/`) and, "
            "on an FOMC day, every FOMC session since 2024 (`data/highlow_window/`) — "
            "ALPACA_API_KEY / ALPACA_SECRET; the first replay fetches what is missing.\n"
            "- No window forecasts on a 13:00 half day: HighLow2's stands all session."
        ),
        "model_medianmove": (
            "The day-range rules on no model: the 9:35 price plus the median move of the last "
            "60 sessions, in 14-day ranges — the baseline the HighLow notebooks trade their "
            "models against. Replay or tune it on the same days as a HighLow model to see "
            "what the model adds. Never tuned: it starts from the shared defaults.\n\n"
            "- Reads Alpaca SIP minute history *before* each replayed day (ALPACA_API_KEY / "
            "ALPACA_SECRET) from HighLow's cache under `data/highlow/`; today's price and "
            "opening range are the dataset's first five bars (on MU, that morning's IEX "
            "window, as HighLow reads it)."
        ),
        "buy_k": (
            "Starts at **{buy_k}** on {ticker}, for this model.\n\n"
            "- The pick of this model and instrument's ML Lab Tuning job: the best total "
            "profit of a buy × sell grid summed over two or three weeks of tape.\n"
            "- A pair never tuned (the intraday-volatility model) starts from notebook 05's "
            "per-ticker sweep instead.\n"
            "- In-sample, and swept under the exit rules of the day each job ran (2026-09-23 "
            "for the day-range forecast on AAPL and GOOGL, 2026-10-04 — with the stop — for "
            "the rest) — "
            "`config.APPLE_TRADER_TUNED_LEVELS` records each pick's weeks and caveats."
        ),
        "sell_k": (
            "Where the exit rests below the same predicted high.\n\n"
            "- **{sell_k}** on {ticker} for this model, from the same tuning job.\n"
            "- The smaller of the two numbers, since it is the higher price.\n"
            "- A day that never reaches it is held to the closing flatten."
        ),
        "sell_mode": (
            "Where the sell rests; the box beside it says how far.\n\n"
            "- **Below H** — `sell × unit` under the predicted high, in the buy's unit "
            "(`sell=H-0.15R`).\n"
            "- **Above the fill** — a fixed distance above the fill (the average cost "
            "after an add), in the predicted range (`sell=E+0.5R`) or in ADRs "
            "(`sell=E+0.5A`), whichever the buy is counted in.\n"
            "- The stop's share of the predicted gain becomes a share of this distance, "
            "in its unit.\n"
            "- Sweep it on ML Lab's Tuning tab as \"Sell above the fill\", in the unit picked "
            "here: its 0 is the sell under H, so one axis compares the two."
        ),
        "sell_gain_k": (
            "How far above the fill the sell rests, in the unit the list names.\n\n"
            "- Opens on **{sell_gain_k}**, the gap between {ticker}'s two levels: in "
            "the buy's unit, the same target for a fill at the buy level.\n"
            "- Under the predicted range, the unit at the first fill.\n"
            "- Drawn this far above the buy level before a fill."
        ),
        "level_unit": (
            "The yardstick `buy` and `sell` are counted in (a sell above the fill can "
            "name its own).\n\n"
            "- **ADR** — this symbol's trailing 14-day average daily range.\n"
            "- **Predicted range** — `predicted high − predicted low` from the forecast itself.\n"
            "- Sweep it as a pair with the two distances: a k is a different number of "
            "dollars under each, so stored pairs are not comparable across it.\n"
            "- In the signature either way (`A` or `R` on every k).\n"
            "- Everything read against `buy − sell` — the stop, the runner threshold, the "
            "circuit breaker — follows it.\n\n"
            "The shipped distances were swept in ADRs."
        ),
        "breach_update": (
            "Whether the predicted high is held all session or moved when the tape trades "
            "through it — both levels are rebuilt from it each time it moves.\n\n"
            "- **Hold the 9:35 forecast** — it stands all day. What the levels were swept "
            "under, and what every record from before this setting replays as.\n"
            "- **Move to the extreme so far** — the breached side moves to the session's "
            "own extreme and the other side follows by the same amount (never past what "
            "the session printed), so the range keeps its width. Expect more trading "
            "days than holding: the buy level chases the high up. Signs `breach=shift`; "
            "a record signed `breach=extreme` moved only the breached side and replays "
            "that.\n"
            "- **Brownian extension** — past the extreme by ADR × √(session left) ÷ 2. "
            "Wider than the extreme early in the day, converging on it by the close.\n"
            "- **Conditional Brownian extension** — the extreme so far on every breach, "
            "and the Brownian reach on top only once the breach has held: 2 bars in a "
            "row, each at least 0.05 ADR past the level it broke (both set below it). "
            "Signs `breach=conditional,held=0.05A/2b`.\n"
            "- **Hybrid Brownian extension** — the Brownian extension, but the whole range "
            "moves only as far as it still holds the session's high and low: past the "
            "extreme by the reach, capped at the unit's width less the session's range so "
            "far. Once the session spans the width it is the extreme so far. Signs "
            "`breach=hybrid`.\n\n"
            "Each extension can be scaled (`reach=`) and made to shrink with the time "
            "left (`decay`), both set below it.\n\n"
            "The moving policies keep the range at the unit's width — the 9:35 predicted "
            "range, or the ADR — and widen it only to hold what the session has printed "
            "(`keep_width` in the signature). A record without it replays as run: *shift* "
            "keeping the width it last had, *Brownian* moving the breached side only.\n\n"
            "In the signature unless held, so each queues as its own configuration — "
            "the only way to find out what it is worth, since the levels were swept with "
            "the forecast fixed.\n\n"
            "The default is the extreme so far, on every instrument — unless the pair's "
            "base configuration says otherwise."
        ),
        "breach_hold_bars": (
            "Under the conditional extension: how many bars in a row a breach has to "
            "keep trading past the level it broke before it is extended. The breaching "
            "bar counts. In the signature as the `/2b` of `held=`."
        ),
        "breach_hold_k": (
            "Under the conditional extension: how far past the broken level each of "
            "those bars has to trade, in ADRs. In the signature as the `0.05A` of "
            "`held=`. Not swept."
        ),
        "breach_reach_k": (
            "Under the extensions: the share of ADR × √(session left) ÷ 2 added past "
            "the extreme. 1 is the walk's expected further run (reached about a third of "
            "the time on stored SIP bars), 0 is the extreme so far. In the signature as "
            "`reach=0.5` unless 1; a tuning axis."
        ),
        "breach_decay": (
            "Under the extensions: whether an extended side comes in, bar by bar, to "
            "the session's extreme plus the reach left at that bar, instead of staying at "
            "the reach left at the breach. In only, never inside the extreme. In the "
            "signature as `decay`; a tuning axis."
        ),
        "breach_rearm": (
            "Whether a buy level a forecast update moved onto the price (the bar's low at "
            "or under the new level, above the old one) waits for a bar wholly above it "
            "before it buys. In the signature as `rearm`; a tuning axis."
        ),
        "contain_range": (
            "Whether the forecast is always widened to hold what the session has printed "
            "— the forecast's 9:35 clip, kept true all day.\n\n"
            "- In the signature as `contain` when on.\n"
            "- Pair it with the breach policy rather than sweeping it alone: with it on, "
            "*hold* moves a breached side to the extreme too, so it only differs from "
            "*move to the extreme* by that policy moving the other side with it."
        ),
        "breach_exit": (
            "Whether a bar through the predicted high closes an open position instead of "
            "moving the forecast.\n\n"
            "- In the signature as `breach_exit` when on.\n"
            "- Under *hold* and *move to the extreme* the sell level is reached on the same "
            "bar anyway, "
            "so this only changes *Brownian* ledgers — banking a settled bet versus riding "
            "on against a target that moved out of the bar's way."
        ),
        "stop_gain_fraction": (
            "Starts at **{stop_gain_fraction}**: the stop tuned with this model and "
            "instrument's levels, or the shared default for a pair never tuned. A share "
            "of the **predicted gain** "
            "(`buy − sell`, what a target exit pays), not a distance of its own.\n\n"
            "- 0.5 risks \\$0.50 for every \\$1.00 the trade plays for, on every "
            "instrument. In ADRs it would not travel: 0.20 ADR was a third of AAPL's "
            "target and a third of GOOGL's — different bets.\n"
            "- Swept against `buy − sell` it is a grid over reward and risk:reward, not "
            "over two distances that happen to interact.\n"
            "- Signs as `stop=E-0.5G`; a record from before carries `stop=E-0.2A` and "
            "replays in its own units.\n"
            "- 0 switches the stop off."
        ),
        "momentum_confirmation_bars": (
            "One look-back, in bars, over which both the buy and the sells read the "
            "momentum behaviour table.\n\n"
            "- **Momentum** — the average move per bar over the period, "
            "`(close − close N bars ago) / N`. **Change** — the average bar-to-bar "
            "change of the 1-bar momentum, `(m1 − m1 N bars ago) / N`.\n"
            "- Each is **neutral** while its size is under 0.1 × the ticker's mean "
            "absolute one-minute move over last week (`abs_mean_minute_momentum`), "
            "else positive or negative.\n"
            "- **Buy** at the buy level only on positive momentum, or neutral momentum "
            "whose change is not negative (flat, or about to rise).\n"
            "- **At or above the sell level**, sell unless momentum is still positive "
            "— then hold on while the price keeps rising. The breach exit likewise.\n"
            "- **Below the sell level**, in profit or at a loss (`+loss`; in profit "
            "only before 2026-10-06): sell the *Momentum fade: take* share while "
            "momentum is negative and its change neutral or negative (still dropping, "
            "or dropping faster).\n"
            "- Never gates the stop loss, the runner's breakeven or the closing "
            "flatten.\n"
            "- Until it can be read (the first N + 2 bars, or before last week's "
            "mean move is known) nothing is bought or sold at the levels.\n"
            "- Signs as `confirm=5b` with the take as `take=70%@conf`; a record from "
            "before it replays with it off, under the take it carries (`@neg15b/5b`, "
            "`@fade15b`, `@mom-1`) and any `nofall=` gate.\n"
            "- SimLab measures last week's mean move from the 5 stored sessions "
            "before each replayed day.\n"
            "- Sweepable; 0 switches it off, and with it the momentum fade exit — the "
            "forming-zone exit needs no momentum read and stays on."
        ),
        "zone_min_bars": (
            "The forming-zone exit: the last *length* bars all closed inside a band of "
            "*band* × the day's typical minute move wide (the week before's mean "
            "|1-minute move|), and the zone reached that length after the last buy. "
            "Sells the momentum fade's share, after its wait.\n\n"
            "- The same zone Results' **Stall-zone levels** pattern boxes grey; 20 is its "
            "default (about 4 zones a session on the stored days).\n"
            "- Beside the momentum fade it signs as `take=70%@conf|zone20b/3u`, alone as "
            "`take=70%@zone20b/3u` — whichever fires first sells.\n"
            "- **0** switches it off (the default), and signs as no zone at all. A record "
            "from 2026-10-19 to 10-26 that chose *Sell at forming zone* replays the zone "
            "in place of the momentum fade.\n"
            "- Sweepable from 0."
        ),
        "zone_width": (
            "The forming-zone exit's band, in typical minute moves. 3 is the chart's "
            "default. In the signature only while the zone is on; sweepable."
        ),
        "position_pct": (
            "The share of available cash each entry spends. In the signature as `size=`."
        ),
        "take_fraction": (
            "The share the momentum fade sells — and the forming-zone exit too.\n\n"
            "- The rest rides on as a runner, unless the sell level is under "
            "{hold_min_gain_k} × {unit} above the fill (`runner>=` in the signature, no "
            "longer on the form), when everything is sold.\n"
            "- **0** switches both takes off, and signs as no take.\n"
            "- Whole shares, rounded down, and at least one."
        ),
        "time_limit_minutes": (
            "Minutes after the first buy from which a position that has not reached the "
            "sell level (on GoodMoments, the take) is sold on the first bar that closes above "
            "the fill; under it the position is held for that bar, the stop or the flatten. "
            "An add does not restart the clock.\n\n"
            "- In the signature as `time=30m@profit`; a record from before it replays "
            "without one.\n"
            "- 0 switches it off."
        ),
        "no_buy_down_negative_gamma": (
            "No buy while the bar's close is under the session's open and net gamma at that "
            "close is negative too.\n\n"
            "- Net gamma is what the live app kept for that bar (`data/net_gamma/`, written "
            "while its net gamma panel was drawn or this rule traded live). There is no "
            "options-chain history to price a past day with, so a day it never kept — most "
            "of them — replays as if the rule were off.\n"
            "- In the signature as `nobuy=day<0&gamma<0`; a record from before it replays "
            "without it."
        ),
        "no_buy_spy_fall_k": (
            "Circuit breaker: no new buy for the rest of the session once SPY is down from its "
            "open by more than this many times its usual move for that minute — the median "
            "size of the move from the open over the 20 sessions before. Read at every bar "
            "from 09:35; a position held keeps its exits.\n\n"
            "- A replay reads SPY as the live app would have at that bar: SIP 15 minutes back, "
            "IEX up to the bar (Alpaca, cached under `data/fastfurious/`).\n"
            "- In the signature as `breaker=spy<-3xusual`; a record from before it replays "
            "without it. From 2026-11-18 to 12-03 it only refused buys bar by bar and signed "
            "`nobuy=spy<-3xusual`; no stored run used that.\n"
            "- Unticked, it is off."
        ),
        "sell_on_spy_drop_k": (
            "Exit: sells what is held at market once SPY falls more than this many times its "
            "usual 10-minute move within 10 minutes — the median size of the 10-minute change "
            "at that minute over the 20 sessions before — and stands the session down. Read "
            "at every bar from 09:35 while something is held; flat, it does nothing.\n\n"
            "- A replay reads SPY as the live app would have at that bar: SIP 15 minutes back, "
            "IEX up to the bar (Alpaca, cached under `data/fastfurious/`).\n"
            "- In the signature as `spydrop=10x/10m`; a record from before it replays "
            "without it.\n"
            "- Unticked, it is off."
        ),
        "take_after_minutes": (
            "The take fires only once this many minutes of bars have passed "
            "since the last buy; a buy lower down starts the wait again.\n\n"
            "- In the signature as `take=70%@conf>=15m` while the take is on; a record "
            "from before it replays at 0 (from the first bar).\n"
            "- A record from 2026-09-29 to 10-02 replays the gain gate it was run "
            "under instead, `>=0.2G`: no take until 0.2 of the predicted gain is banked.\n"
            "- 0 takes from the first bar after the buy."
        ),
        "scale_in": (
            "Adds to an open position on the way down while the cash left can pay for "
            "a share: each next buy rests *Next buy step* units lower than the last "
            "— placed only while it is above the stop, which sits under the last "
            "actual fill, and filled only under the last fill. Selling the whole "
            "position resets it to the buy distance.\n\n"
            "- Needs a position size under 100%.\n"
            "- In the signature as `adds=+0.1A` (the step) while it can change a "
            "trade; `adds=half` is the step of 0."
        ),
        "buy_step_k": (
            "How many units lower each buy moves the next one; the whole ladder goes "
            "back to the buy distance once the position is sold out.\n\n"
            "- **0** — half-way to the bottom of the range (reference − 1 unit), the "
            "rule every run before 2026-10-01 replays."
        ),
        "min_win_k": (
            "The session circuit breaker: after a trade closes for no more than this many "
            "× {unit} a share, the run buys nothing else that day.\n\n"
            "- {ticker} starts at **{min_win_k}** — per instrument, since it is only "
            "readable against that symbol's own `buy − sell`.\n"
            "- Judged over the whole position: a momentum take and its runner count as "
            "one trade.\n"
            "- At or over `buy − sell`, every completed trade stands the session down — a "
            "different experiment (one trade a day).\n"
            "- In the signature while it is on, and sweepable."
        ),
        "min_win_on": (
            "Unticked, the run is replayed with no circuit breaker: the levels re-arm after "
            "every trade, and only a stop stands the session down."
        ),
        "breaker_until_revised": (
            "Ticked, a circuit breaker (a weak trade, or on a record from 2026-10-22 to "
            "10-26 a take at or under the buy level) "
            "holds the entries only until the session trades through a predicted boundary "
            "and the forecast is revised, rather than for the rest of the day. In the "
            "signature as `until_revised` while a breaker is on; a record from before it "
            "replays with it off. Never the stop's stand-down."
        ),
    },
)


def render_apple_params(
    symbols: list[str], prefix: str, template: "AppleTraderConfig | None" = None,
    days_off: bool = True,
) -> AppleTraderConfig:
    """One Apple Trader setup: its instrument and rules.

    `symbols` is what the selected datasets carry, used only to mark the
    instruments that can actually be replayed -- the list itself comes from
    what the models were fitted on, since without a model this agent has no
    rules at all. Whether the datasets carry the chosen one is checked before
    anything is queued (see `simlab.app._rule_agents_missing_ticker`).

    The prefix is per setup, not per app: SimLab renders several of these on
    one page and their widgets must not collide. `template` is a configuration
    the form opens on in place of the pair's current one (`apple_trader_ui.params`).
    Without `days_off` the form has no days-off knob and sits no session out.
    """
    return apple_trader_ui.params(
        symbols,
        apple_trader_ui.FormCopy(prefix=prefix, days_off=days_off, **APPLE_TRADER_COPY),
        template=template,
    )

# How often the app re-downloads stored files that were fetched before their
# day was over and can now be had whole (`sim_data.repair_incomplete`). Once per
# process at start, then at most this often -- a day that finishes while the
# app is open is picked up on a later rerun (today's session after 16:30 ET,
# its after-hours tape after 20:30 ET).
_REPAIR_EVERY = timedelta(minutes=10)
_repair_lock = threading.Lock()
_last_repair: "dict[str, datetime]" = {}


def repair_incomplete_store() -> None:
    """Re-download what the store holds only part of, before anything reads it.

    A day fetched mid-session (2026-09-09 stopped at 10:29) used to stay that
    way: a replay ran out of tape before the flatten. The scan is a stat per
    file; downloads happen only when something is both incomplete and now
    whole at the source. Never lets a failure reach the page.
    """
    now = datetime.now(timezone.utc)
    if now - _last_repair.get("at", datetime.min.replace(tzinfo=timezone.utc)) < _REPAIR_EVERY:
        return
    if not _repair_lock.acquire(blocking=False):
        return  # another session's rerun is already at it
    try:
        _last_repair["at"] = now
        pending = [f for f in sim_data.incomplete_files() if f.fixable]
        if pending:
            with st.status(
                f"Re-downloading {len(pending)} stored file(s) fetched before their day was over…",
                expanded=False,
            ) as status:
                repaired = sim_data.repair_incomplete(progress=st.write)
                status.update(
                    label=f"Re-downloaded {len(repaired)} of {len(pending)} incomplete stored file(s)",
                    state="complete" if len(repaired) == len(pending) else "error",
                )
        sim_data.reconcile_dataset_days()
    except Exception as exc:  # the store repair must never take the app down
        st.warning(f"Checking the stored data for incomplete days failed: {exc}")
    finally:
        _repair_lock.release()


# --- Hidden tabs are not drawn ---------------------------------------------
# `st.tabs(on_change="rerun")` only says which tab is open: a `with tab:` body
# still runs on every rerun unless it is gated on `tab.open`, so ungated every
# click paid for every tab (ML Lab's Tuning and Insights each read the whole
# tuning store, seconds each). Gated, a hidden tab costs nothing -- but
# Streamlit drops the state of every widget a run does not draw, and a form,
# filter or picker would reopen at its default each time. So each tab's keyed
# widgets are remembered as they were when it was last on screen and written
# back before it draws again, which is what an always-drawn tab kept by
# itself. Only what was on screen is remembered: a widget the tab itself had
# stopped drawing (a choice inside it hid the widget, or its key carries a
# model or base digest that changed) is seeded afresh as before. An unkeyed
# widget cannot be put back (its id is made from its arguments): give it a key,
# or seed it from a plain session key as the Results and Tuning pickers do.
#
# Which keys a tab drew, and which can be written back, come from Streamlit's
# internals (1.59). If they move, nothing is remembered and a tab reopens
# fresh: never an error.

_TAB_KEEP_KEY = "_lab_tab_keep"     # {tab label: {widget key: value}}
_TAB_DRAWN_KEY = "_lab_tabs_drawn"  # tab labels drawn on this full run

# Widget values Session State takes back. Buttons, file and chat inputs refuse
# a write (trigger / upload / chat value types); a data_editor's edits and a
# chart or dataframe selection read as mappings and are refused too.
_KEPT_VALUE_TYPES = frozenset({
    "bool_value", "int_value", "double_value", "string_value",
    "string_array_value", "double_array_value", "int_array_value",
})


def _widget_keys_drawn() -> "frozenset | None":
    """The keys of the keyed widgets drawn so far this run, None if unknown."""
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import (
            get_script_run_ctx,
        )

        return frozenset(
            get_script_run_ctx(suppress_warning=True).shared.widget_user_keys_this_run.snapshot()
        )
    except Exception:
        return None


def _kept_values(keys) -> dict:
    """The values of `keys` (widgets drawn this run) that can be written back."""
    try:
        from streamlit.runtime.state.session_state_proxy import get_session_state

        state = get_session_state()._state
        mapper, metadata = state._key_id_mapper, state._new_widget_state.widget_metadata
    except Exception:
        return {}
    out = {}
    for key in keys:
        try:
            meta = metadata.get(mapper.get_id_from_key(key))
            value = st.session_state[key]
        except Exception:
            continue
        if meta is None or meta.value_type not in _KEPT_VALUE_TYPES:
            continue
        if isinstance(value, Mapping):
            continue
        out[key] = list(value) if isinstance(value, list) else value
    return out


def refresh_tab_keep() -> None:
    """Top of a full run: bring every remembered value up to date.

    A remembered key still in Session State holds its latest value, an edit
    made just before switching tabs included. One that is gone was dropped by
    Streamlit, because its tab was hidden on the last run -- what remembering
    is for -- or, if its tab was drawn, by the app itself (a reset): that one
    is forgotten, or the reset would be undone on the next switch.
    """
    drawn_last = set(st.session_state.get(_TAB_DRAWN_KEY) or ())
    st.session_state[_TAB_DRAWN_KEY] = []
    for label, values in (st.session_state.get(_TAB_KEEP_KEY) or {}).items():
        for key in list(values):
            if key in st.session_state:
                value = st.session_state[key]
                values[key] = list(value) if isinstance(value, list) else value
            elif label in drawn_last:
                del values[key]


def forget_kept(keys) -> None:
    """Pop `keys` from Session State and from every tab's remembered values:
    how code resets a widget that may sit on a hidden tab."""
    keys = set(keys)
    for key in keys:
        st.session_state.pop(key, None)
    for values in (st.session_state.get(_TAB_KEEP_KEY) or {}).values():
        for key in keys & set(values):
            del values[key]


def draw_tab(label: str, tab, render: Callable[[], None]) -> None:
    """Run `render` in `tab` only while the tab is open, its keyed widgets
    holding what they held when it was last on screen."""
    with tab:
        if tab.open is False:
            return
        st.session_state.setdefault(_TAB_DRAWN_KEY, []).append(label)
        keep = st.session_state.setdefault(_TAB_KEEP_KEY, {})
        restored = []
        for key, value in keep.get(label, {}).items():
            if key in st.session_state:
                continue  # set since (a jump from another tab): that wins
            try:
                st.session_state[key] = list(value) if isinstance(value, list) else value
                restored.append(key)
            except Exception:
                pass
        if restored:
            try:
                # Streamlit logs, once a process and with a stack trace, that a
                # widget with a default also got a Session State value: here
                # that is the point, not a mistake.
                from streamlit.elements.lib import policies

                policies._shown_default_value_warning = True
            except Exception:
                pass
        before = _widget_keys_drawn()
        try:
            render()
        except Exception:
            if not restored:
                raise
            # A value put back may no longer fit its widget (a slider whose
            # range moved since): reopen the tab fresh rather than fail.
            for key in restored:
                st.session_state.pop(key, None)
            keep.pop(label, None)
            st.rerun()
        except BaseException:
            # st.rerun / st.stop from the tab, or a click cut the run short:
            # add what was drawn so far, the rest is still in Session State.
            after = _widget_keys_drawn()
            if before is not None and after is not None:
                keep.setdefault(label, {}).update(_kept_values(after - before))
            raise
        after = _widget_keys_drawn()
        if before is None or after is None:
            keep.pop(label, None)  # what the tab drew is unknown: remember nothing
            return
        drawn = after - before
        keep[label] = _kept_values(drawn)
        for key in restored:
            if key not in drawn:  # no longer on the tab: as if never drawn
                st.session_state.pop(key, None)
