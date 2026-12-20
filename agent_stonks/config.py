from datetime import datetime, timezone

DATA_REST = "https://data.alpaca.markets"
BARS_STREAM_URL = "wss://stream.data.alpaca.markets/v2/{feed}"
NEWS_STREAM_URL = "wss://stream.data.alpaca.markets/v1beta1/news"

# Finnhub's real-time socket. It authenticates in the query string rather than
# with an auth frame, and for US equities it serves the trade tape only -- no
# bars and no book. Candles are aggregated from those trades locally
# (agent_stonks.finnhub_stream), which is why it can be the default source
# despite carrying less than Alpaca's stream does: what it *does* carry is the
# consolidated tape rather than one venue's, so the price and volume it prints
# are the market's rather than IEX's ~2% slice of it, and it keeps working
# outside the hours a free Alpaca key can stream.
FINNHUB_STREAM_URL = "wss://ws.finnhub.io?token={token}"

# Live bar/trade sources, best first. Alpaca stays available as the fallback
# choice because it is the only one of the two that also streams quotes, and
# because its bar volumes match the REST bars the buffer is seeded and
# backfilled with.
#
# The source and the Alpaca feed are offered as one choice, because they are
# one decision: "Alpaca" says nothing until the feed it streams is named, and
# Finnhub takes no feed at all -- it streams the consolidated trade tape. The
# two still travel separately through the app (the quote poll, the agents'
# fill-price lookups and the REST fallback all read the feed, whichever socket
# is running), so Finnhub is paired with IEX: the one Alpaca feed every plan
# serves.
LIVE_SOURCES: dict[str, tuple[str, str]] = {
    "finnhub": ("finnhub", "iex"),
    "alpaca:iex": ("alpaca", "iex"),
    "alpaca:sip": ("alpaca", "sip"),
}
LIVE_SOURCE_LABELS: dict[str, str] = {
    "finnhub": "Finnhub (trades \u2192 local candles)",
    "alpaca:iex": "Alpaca (iex)",
    "alpaca:sip": "Alpaca (sip)",
}
DEFAULT_LIVE_SOURCE = "finnhub"
DEFAULT_DATA_SOURCE = "finnhub"

# Where REST bars come from: the initial history load, the timeframe reload, the
# periodic backfill and the stream-down fallback poll all fill the same buffer
# the live socket is filling, so they share one setting (see
# agent_stonks.bar_history for the measurements behind it).
#
# IEX carries under 4% of consolidated volume -- 1.56M vs 41.6M shares over the
# same 390 AAPL minutes -- so pairing IEX history with a consolidated live stream
# puts a ~26x volume step in the middle of the series that every volume-derived
# read then sums across. "auto" therefore means the consolidated tape wherever
# one is reachable: Alpaca SIP if the key is subscribed, else yfinance (within
# 1.5% of SIP, free, but ~15 minutes delayed and only ~7 days of minute
# history), and IEX only when neither can answer.
HISTORY_FEEDS = ["auto", "sip", "yfinance", "iex"]
DEFAULT_HISTORY_FEED = "auto"

# Alpaca's free/basic plans grant SIP only outside a trailing 15-minute window:
# a request whose `end` reaches into it is refused with 403 "subscription does
# not permit querying recent SIP data", while the same request ending 16 minutes
# back returns the full consolidated tape. That is a real entitlement worth
# using -- the backfill repairs *holes*, and a hole 16 minutes old still needs
# filling -- so a key like that is served SIP with the window held back by this
# many minutes rather than being demoted to yfinance. The live socket owns the
# recent window either way.
SIP_DELAY_MIN = 16

# How often the Finnhub aggregator checks whether the bar it is filling has run
# past its bucket. A bar must close on the clock rather than on the next trade,
# or a symbol that stops printing freezes `previous_minute_close` -- the field
# every alert and rule trader reads -- for as long as the quiet lasts. Small
# enough that a closed minute is published within a couple of seconds of ending,
# which is well inside APPLE_TRADER_BAR_LAG_SEC.
FINNHUB_BAR_FLUSH_SEC = 2.0

# Alpaca's Trading API (orders, positions, account) -- a different host from the
# market-data API above, and a different key pair per venue. See
# agent_stonks.trading_rest.
TRADING_REST_PAPER = "https://paper-api.alpaca.markets"
TRADING_REST_LIVE = "https://api.alpaca.markets"

# Where a filled decision actually goes:
#   "local"         the in-memory ledger this app has always kept. Nothing
#                   leaves the process. Still the only mode SimLab can use.
#   "alpaca_paper"  real orders against Alpaca's paper account -- real routing,
#                   real fills, real rejections, fake money.
#   "alpaca_live"   real orders against the live account. Real money.
#   "ibkr_paper"    real orders against an Interactive Brokers paper account,
#                   through TWS or IB Gateway running beside the app.
#   "ibkr_live"     the same against a live IBKR account. Real money.
#
# The default is the paper account rather than the local ledger: the point of
# routing orders at all is to find out what the broker does with them -- partial
# fills, rejections, buying-power limits, queued-until-open -- and none of that
# shows up in a ledger that always says yes.
TRADING_MODES = ["local", "alpaca_paper", "alpaca_live", "ibkr_paper", "ibkr_live"]
DEFAULT_TRADING_MODE = "alpaca_paper"

# Live trading is off unless this environment variable is truthy. It is set
# outside the app, so nothing the agent does in-process -- and no timer that
# starts a run on its own -- can reach the live account on its own initiative.
# Picking "Alpaca LIVE" in the UI is then the deliberate act; the run is still
# announced in red for as long as it lasts.
LIVE_TRADING_ENV_FLAG = "ALPACA_ENABLE_LIVE_TRADING"
# IBKR's live account has a flag of its own: arming Alpaca live must not arm a
# second broker's real money as a side effect, and the other way round.
IBKR_LIVE_TRADING_ENV_FLAG = "IBKR_ENABLE_LIVE_TRADING"
# Which flag arms which live mode.
LIVE_TRADING_ENV_FLAGS: dict[str, str] = {
    "alpaca_live": LIVE_TRADING_ENV_FLAG,
    "ibkr_live": IBKR_LIVE_TRADING_ENV_FLAG,
}

# Interactive Brokers is reached through the TWS API: TWS or IB Gateway runs
# beside the app, logged in to one account, and the app connects to its socket
# (agent_stonks.ibkr_trading). Which account it is logged in to decides paper
# or live, not anything the app sends -- so the ports are only where to look,
# and the account id the gateway reports is what is checked (paper ids start
# with "D"). Without IBKR_PAPER_PORT / IBKR_LIVE_PORT the usual ports are
# tried in turn: IB Gateway's first, then TWS's.
IBKR_DEFAULT_HOST = "127.0.0.1"
IBKR_PAPER_PORTS: tuple[int, ...] = (4002, 7497)
IBKR_LIVE_PORTS: tuple[int, ...] = (4001, 7496)
# The API client id this app connects as. TWS refuses a second connection on
# an id already in use, so the next few are tried after it (a Streamlit reload
# can leave the old connection open in a running agent's broker).
IBKR_DEFAULT_CLIENT_ID = 101
IBKR_CLIENT_ID_TRIES = 4
# Per attempt: the socket, the API handshake, and the initial sync of
# positions, orders and account values.
IBKR_CONNECT_TIMEOUT_SEC = 8.0
# How long a request to the gateway (an account read, placing or cancelling an
# order) may take before it counts as failed. Waiting for a fill is
# ORDER_FILL_TIMEOUT_SEC on top.
IBKR_REQUEST_TIMEOUT_SEC = 10.0
# A fill's commission arrives in a report of its own, shortly after the fill.
# This is how long a filled order waits for them before it is reported anyway.
IBKR_COMMISSION_WAIT_SEC = 3.0
# TWS pushes account values (cash, buying power) at most every 3 minutes, so
# the cash it reports can predate this app's own last fill. Until the reported
# cash changes, that fill is applied to it here; after this long it is assumed
# to be in it whatever the cash did.
IBKR_PENDING_FILL_MAX_AGE_SEC = 240.0

# A market order is accepted immediately and fills asynchronously. The tracker
# waits this long for a terminal state before recording whatever filled so far;
# anything still working is left with the broker rather than cancelled, since
# cancelling a partially-filled order is a trading decision, not a timeout.
ORDER_FILL_TIMEOUT_SEC = 20.0
ORDER_POLL_SEC = 0.5

# How long a reading of the venue's own account value (Alpaca's `equity`) is
# reused before it is refreshed. Portfolio value is marked to market on every
# streamed trade -- thousands of times a session -- and the account endpoint is
# neither free nor unmetered, so one read is shared across a short window and
# refreshed on a background thread rather than in the stream's hot path.
VENUE_VALUE_REFRESH_SEC = 10.0

# Audible cue when an order fills (see agent_stonks.trade_sound). A raw Web
# Audio gain multiplier, not decibels: loud enough to hear from across a room,
# quiet enough not to startle on the twentieth fill of a session.
TRADE_SOUND_VOLUME = 0.22

# Full regular session is 390 one-minute bars; 420 keeps the 09:30 ET open in
# the buffer through the close (plus a little premarket) so session-anchored
# reads (opening range, VWAP) never silently lose their anchor mid-afternoon.
MAX_BARS = 420
POLL_SEC = 3
CHART_POLL_SEC = 30
# How often the Pre-Market tab re-reads the briefing the stream start kicked
# off. Briefing a basket is several seconds of LLM time per symbol and results
# land one symbol at a time, so this only has to be fast enough that a finished
# symbol appears promptly.
PREMARKET_POLL_SEC = 10
# How often the Candidates tab re-works Orchestra's provisional pick. Slower
# than the briefing poll: it reads daily bars, the open and the earnings calendar.
ORCHESTRA_CANDIDATES_POLL_SEC = 20

# REST-polling fallback for bars/trades and news, used only while the
# corresponding WebSocket stream is not connected (e.g. Alpaca's
# "connection limit exceeded" rejecting a second concurrent stream on the
# same API key/feed). REST calls aren't subject to that per-key streaming
# connection cap, so they keep working even while the socket is stuck.
FALLBACK_POLL_SEC = 15
NEWS_FALLBACK_POLL_SEC = 60

# Yahoo Finance news, polled alongside the Alpaca news stream whether or not
# that socket is up: Alpaca's news is Benzinga's wire only, Yahoo's carries
# Reuters, Barron's, WSJ, IBD and the rest. Yahoo has no news socket, so a poll
# is the only way in. Each poll asks for the newest YF_NEWS_COUNT articles.
YF_NEWS_POLL_SEC = 60
YF_NEWS_COUNT = 20
# A polled article only wakes the agent when it was published this recently.
# A poll can turn up an article that is new to the session but hours old (the
# first poll after a failed initial fetch returns two days of articles); those
# go into the list without waking anything.
NEWS_WAKE_MAX_AGE_MIN = 60

# Periodic REST backfill that repairs holes in the live bar series while the
# WebSocket IS connected: the stream never re-delivers bars that closed during
# a reconnect, and thin symbols get no bar at all for minutes without a trade
# on the subscribed feed.
BACKFILL_POLL_SEC = 60

# The age at which a bar counts as settled. Older bars come from the resolved
# history feed (SIP; yfinance stands in for regular-session minutes without it)
# and replace whatever the buffer held for them, streamed candles included.
# Younger bars, other than the minute in progress, are the live stream's, with
# Alpaca IEX filling any it missed as provisional: IEX carries ~3-4% of the
# consolidated volume, so they are replaced once they are old enough for a
# consolidated source to serve them. The minute in progress is never backfilled;
# the live socket owns it. See `bar_history.fetch_live_bars`.
SETTLED_BAR_AGE_MIN = 15
OPTIONS_POLL_SEC = 60
OPTIONS_WALL_HISTORY_MAXLEN = 200
TIMEFRAMES = ["1Min", "5Min", "15Min", "30Min", "1Hour", "1Day"]

# Average daily volume (`state.current_volume_ratio`): the mean of the last
# VOLUME_ADV_WINDOW completed daily volumes; with fewer than
# VOLUME_ADV_MIN_DAYS completed days (thin history / early session), it falls
# back to yesterday's single-day volume.
VOLUME_ADV_WINDOW = 20
VOLUME_ADV_MIN_DAYS = 5

# Quote reliability thresholds for get_quote. The IEX feed reports IEX's own
# top-of-book, not the consolidated NBBO: outside regular hours or when IEX's
# book is empty near the touch, the "latest quote" is a placeholder-wide
# two-sided quote (e.g. ±5% around the mid, 100x100) or an hours-old snapshot.
# Quotes wider than QUOTE_WIDE_SPREAD_PCT percent of the mid, or older than
# QUOTE_STALE_SEC, get a warning attached so the agent doesn't treat them as
# executable prices.
QUOTE_WIDE_SPREAD_PCT = 1.0
QUOTE_STALE_SEC = 120.0

# Trading agent. There is no cycle timer: the agent runs again only when
# something it left behind wakes it -- an alert condition, an armed tactic
# executing, fresh news, or the check-in time it chose itself
# (`wake_in_minutes` on submit_decision). AGENT_RETRY_SEC is the one wake the
# app schedules for it: after a cycle that ended without a decision (an LLM
# error, or turns spent without finalizing), so a failure cannot leave the
# agent asleep with nothing to wake it.
AGENT_RETRY_SEC = 300
AGENT_WAKE_MAX_MINUTES = 390
AGENT_LOG_POLL_SEC = 4
# The avatar card only changes when the Strategist switches strategy.
AGENT_IDENTITY_POLL_SEC = 15
AGENT_PERFORMANCE_POLL_SEC = 60
AGENT_EQUITY_HISTORY_MAXLEN = 5000
AGENT_MAX_TOOL_ITERS = 8
# Turns a trading cycle gets after its AGENT_MAX_TOOL_ITERS research turns,
# offering only the finalizing tools (set_tactics / submit_decision /
# stand_down). Without them a model that researches every ticker before
# deciding (gemini-3.8-flash on a 12-ticker basket) runs out of turns every
# cycle and is put to sleep with nothing armed. Three since 2026-10-10: a
# decision can now be handed back once more (a stand-aside with no evidence, a
# held position with no protective stop), and that retry needs a turn too.
AGENT_FINALIZE_ITERS = 3
# The fixed slice of the account a new LLM-agent trade may lose if its stop is
# hit, in percent of portfolio value. breakout_trade_geometry and
# vwap_reversion_geometry turn it into `suggested_quantity` (budget / risk per
# share, capped by what the cash can buy), so sizing is a number the tools
# hand over rather than one each model improvises.
AGENT_RISK_PER_TRADE_PCT = 1.0
PAPER_STARTING_CASH = 100_000.0

# Daily agent-accuracy scoring (see agent_stonks.scoring): a scoring session
# runs at most once per UTC day, and only after the day has accumulated at
# least this much total agent runtime -- short experiments alone never score.
SCORING_MIN_TOTAL_RUNTIME_SEC = 3600

# Strategist (see agent_stonks.strategist): before the bell there is no
# intraday regime to read, so it holds for the open, re-checking the clock every
# STRATEGIST_OPEN_POLL_SEC. A round whose tickers' briefing is still being
# written waits up to STRATEGIST_BRIEFING_WAIT_SEC for it (looking every
# STRATEGIST_BRIEFING_POLL_SEC), then assigns without it -- a briefing that
# never lands must not keep the whole basket out of the market.
STRATEGIST_OPEN_POLL_SEC = 30.0
STRATEGIST_BRIEFING_WAIT_SEC = 300.0
STRATEGIST_BRIEFING_POLL_SEC = 2.0

# Apple Trader: the rule-based (non-LLM) loop that trades its configured symbol
# off a saved model's forecast (see agent_stonks.apple_trader).
#
# MODEL names the model a new config runs on -- a key of
# agent_stonks.apple_models.MODELS. HighLow since 2026-10-25, when
# TimeToChange3's day-range model ("dayrange", the default until then) was
# removed at the user's request.
#
# The day-range rules (HighLow's and HighLow2's) hang off a forecast of where
# the whole session's high and low will land, made once at 9:35, and are
# TimeToChange3 notebook 05's: two resting levels a fixed number of level
# units below the predicted high H, with U the unit APPLE_TRADER_LEVEL_UNIT
# names -- the 14-day average daily range, or the forecast's own predicted
# range.
#
#     buy_level  = H - BUY_K  * U
#     sell_level = H - SELL_K * U
#
# The notebook specifies 0.75 and 0.10. That is what a (model, instrument) pair
# with no tuning pick below starts from, and what a SimLab record written
# without the two fields replays at.
APPLE_TRADER_MODEL = "highlow"
APPLE_TRADER_BUY_K = 0.75
APPLE_TRADER_SELL_K = 0.10
# The other sell level (2026-10-28, the user's request): this many level units
# above the price the position was actually bought at rather than SELL_K under
# H --
#
#     sell_level = fill + SELL_GAIN_K * U
#
# with U frozen at the first fill, like the stop. 0 is the sell under H, which
# is every pair's default and what every record made before it replays as.
APPLE_TRADER_SELL_GAIN_K = 0.0
# (buy_k, sell_k) per (model, instrument): the pick of ML Lab's Tuning tab, one
# job per pair, each a buy × sell grid (buy 0.45..0.95, sell 0.05..0.45, step
# 0.10) replayed through the real engine -- market fills, the managed exit --
# on three weeks of yfinance tape (tech_week_2026-09-07, -09-14, -09-19;
# 14 sessions) at $100,000 per week. The pick is the best total profit of the
# three weeks' heatmaps summed (highest cell, no minimum share of days traded):
#
#   model     ticker  buy   sell  total   return  weeks up  days traded  job
#   highlow   AAPL    0.75  0.35  +3775   +3.77%    3/3        12/14     20260923-191233-fd16ae  (replaced 2026-10-01, below)
#   highlow   INTC    0.85  0.35  +5971   +5.97%    3/3         7/14     20260923-191641-b7ded5
#
# How far to trust them. Every week is in sample -- the pick is read off the
# sum it is scored on -- and three weeks is 14 sessions. The grids were swept
# under the managed exit as it stood on 2026-09-23 (momentum confirmation off,
# the legacy fade / negative-momentum take on, no scale-in, no keep_width), not
# under today's defaults, so a replay with today's exit will not reproduce
# these totals. Every pick made most of its total in the first week
# (tech_week_2026-09-07). Both were replaced by the 2026-10-04 picks below.
# (TimeToChange3's three day-range pairs were tuned in the same run and went
# with that model.)
#
# HighLow MU and AAPL from jobs run 2026-09-30, installed 2026-10-01: the
# same grid widened to buy 0.35..0.95, highest summed cell, yfinance tape at
# $100,000 per week. MU on two weeks (2026-09-14 and -09-21; 10 sessions; its
# job also required trading on at least half the days), AAPL on the three tech
# weeks above:
#
#   model     ticker  buy   sell  total   return  weeks up  days traded  wins   job
#   highlow   MU      0.55  0.35  +5739   +5.74%    2/2        9/10      11/15  20260930-113034-ec08db
#   highlow   AAPL    0.75  0.05  +4939   +4.94%    3/3        9/14       8/9   20260930-184245-da9c77
#
# Their bases were the exit of 2026-09-30 (momentum confirmation, the minimum
# gain before a take, scale-in at half-way rungs, brownian with keep_width) with
# contain_range off, market entries and no buy_step_k -- again not the
# defaults of 2026-10-01. AAPL's base also had the stop at 1.0 of the predicted gain and a
# 4-bar momentum confirmation (the pick of its stop x confirmation job
# 20260930-171641-119bf9), where the defaults were then 0.5 and 5: replayed under
# those defaults the pick makes +1785 on the same weeks, the old 0.75/0.35
# +887. 0.75/0.05 beat 0.75/0.35 under every setup tried.
#
# MU's pick sits in a buy-0.55 row that is profitable at every sell distance
# (+3.2k..+5.7k). Every buy from 0.35 to 0.65 makes money and 0.75 and deeper
# do not. The untuned 0.75/0.10 made -2.
#
# Every pair below re-tuned 2026-10-04 (installed the same day, the user's
# request) with the stop as a third axis: buy 0.45..0.95 x sell 0.05..0.45 x
# stop 0.4/0.6/0.8/1.0 of the predicted gain (0.3/0.5/0.7/0.9 on INTC and NVDA
# HighLow), on two yfinance weeks (week_2026-09-14 and
# week_2026-09-27; 10 sessions) at $100,000 per week, highest summed cell (INTC
# HighLow's job also required trading on half the days). The stop is installed
# with the levels, per pair (APPLE_TRADER_TUNED_STOP below). "Base" is the
# pair's previous default (old levels, stop 0.5) on the same weeks. Every job
# but INTC HighLow's ran with a 3-bar momentum confirmation and contain_range
# off, which became the defaults the same day (the user's call), so "total" is
# what the shipped defaults replay to; "old rules" is pick / base under the
# defaults before that switch (5 bars, contain_range on). Three more pairs were
# tuned that day -- TimeToChange3 INTC, HighLow BE and AVGO -- and went with
# their models (2026-10-25):
#
#   model     ticker  buy   sell  stop  total   base    weeks up  traded  wins   old rules        job
#   highlow   AAPL    0.65  0.10  1.0   +2185   -56       2/2      8/10   9/9    +357 / -158     20261004-122522-bb7ab1
#   highlow2  AAPL    0.60  0.35  0.4    +814   +22       1/2      9/10   4/11   +863 / -589     20261004-123206-0d0ba0
#   highlow   MU      0.55  0.35  0.6   +6068  +5295      2/2      7/10   10/13  +4085 / +3201   20261004-123830-8cb4bd
#   highlow   INTC    0.70  0.05  0.7   +1440  -227       2/2      5/10   6/6    (= total, base) 20261004-162236-6d0e8e
#   highlow   NVDA    0.65  0.05  0.5   +2389  +183       2/2      9/10   8/9    +1223 / +324    20261004-182658-b47693
#
# INTC HighLow is the exception: its job ran under the old rules, so its row is
# those rules' numbers. Under the shipped 3 bars / contain_range off its pick
# makes +540 (week 09-14 -1710, 09-27 +2250) against -398 for its previous
# default -- still ahead, but re-run that job on the new base before trusting it.
# Ties along the stop axis go to the smaller stop (grid order): NVDA scores the
# same at 0.5, 0.7 and 0.9 -- the stop never fired between them. Weak pick:
# highlow2 AAPL lost money on the 09-27 week, and 4 of its 11 round trips won.
APPLE_TRADER_TUNED_LEVELS: "dict[tuple[str, str], tuple[float, float]]" = {
    ("highlow", "AAPL"): (0.65, 0.10),
    ("highlow", "INTC"): (0.70, 0.05),
    ("highlow", "MU"): (0.55, 0.35),
    ("highlow", "NVDA"): (0.65, 0.05),
    ("highlow2", "AAPL"): (0.60, 0.35),
}
# The stop (APPLE_TRADER_STOP_GAIN_FRACTION, a share of the predicted gain) per
# (model, instrument): the third axis of the 2026-10-04 jobs above, read off the
# same picked cell. A pair with no entry starts from the shared default.
APPLE_TRADER_TUNED_STOP: "dict[tuple[str, str], float]" = {
    ("highlow", "AAPL"): 1.0,
    ("highlow", "INTC"): 0.7,
    ("highlow", "MU"): 0.6,
    ("highlow", "NVDA"): 0.5,
    ("highlow2", "AAPL"): 0.4,
}
# The day-range managed exit, on top of the sell level and the closing flatten
# (`DayRangeTrader._exit`). Unlike the levels these were never swept: they are
# specified starting points, and none of them is in the notebook's numbers.
#   stop       sell everything once a bar's low is STOP_GAIN_FRACTION of the
#              predicted gain under the fill, and take no new entry for the
#              rest of the session
#   take       once the momentum over the last NEGATIVE_MOMENTUM_BARS bars
#              (close - close N bars earlier) has been negative for
#              NEGATIVE_FOR_BARS bars in a row while holding, with the position
#              in profit (or, since 2026-10-06, TAKE_IN_LOSS, at a loss too),
#              sell TAKE_FRACTION of it ...
#   runner     ... and keep the rest for the sell level only if that is still
#              HOLD_MIN_GAIN_K x ADR above the fill (otherwise sell it all);
#              a runner kept in profit is sold if the price comes back to the
#              fill, one kept at a loss is left to the stop
#
# The stop is written against the *predicted gain* rather than against the ADR:
# the trade is playing for the distance between the two levels, which is
# (buy_k - sell_k) level units -- both levels hang off the same reference and
# are counted in the same unit, so the gap between them does not move when the
# reference does -- and the only question a stop answers is how much of that to
# risk to make it. (Under APPLE_TRADER_LEVEL_UNIT = "pred_range" the *unit*
# itself can widen mid-session on a breach, which moves the gap; the stop is
# fixed in dollars at the fill either way.)
# 0.5 is one dollar risked for every two the target is worth. Written that way
# the number means the same thing on every instrument, which STOP_K x ADR did
# not: 0.20 ADR was a third of AAPL's 0.15-ADR target and a third of GOOGL's
# 0.60-ADR one is 0.20 too -- same number, wildly different bets.
#
# Read the two together before changing either. On the notebook-05 pairs it was
# written against (TimeToChange3's, since removed) 0.5 of the predicted gain was
# 0.075 ADR on AAPL, 0.30 on GOOGL and 0.225 on INTC, so this default was a much
# tighter stop on AAPL than the 0.20 ADR it replaced and a wider one on GOOGL.
# 0 switches the stop off, which is what every record written before the
# managed exit existed replays as.
# Since 2026-10-04 only the default of a pair with no tuned stop
# (APPLE_TRADER_TUNED_STOP): today HighLow on AMGN, TMO, AMD and MCD.
APPLE_TRADER_STOP_GAIN_FRACTION = 0.50
# The momentum take as it was 2026-09-23 to -24 (`DayRangeTrader._momentum_negative`),
# kept so the records made then replay; a new config uses the momentum
# confirmation below instead, and leaves this look-back at 0. Momentum is the
# N-bar price change, `close - close[N bars ago]` in dollars, and the take
# fires once that has sat under zero for NEGATIVE_FOR_BARS bars in a row since
# the entry.
# The streak is what keeps a single down bar in an up move from counting: 5 of
# 15 is a third of the look-back spent falling. Neither number was swept. 0
# bars switches the take off. Replaced (2026-09-23) the positive-to-balanced
# turn of the sigma score over `momentum_fade_bars`, which stored records still
# carry and replay (`simlab.rule_agents._APPLE_LEGACY`).
APPLE_TRADER_NEGATIVE_MOMENTUM_BARS = 15
APPLE_TRADER_NEGATIVE_FOR_BARS = 5
# The momentum confirmation (2026-09-24, `DayRangeTrader._momentum_read`): one
# look-back, in bars, for both sides. Momentum is the average per-bar move over
# it, `(close - close[N bars ago]) / N`, and its change the average bar-to-bar
# change of the 1-bar momentum, `(m1 - m1[N bars ago]) / N` -- so both are per
# bar, the same scale as `abs_mean_minute_momentum`, which sets the neutral band:
# a value is neutral while its size is under MOMENTUM_NEUTRAL_FRACTION of last
# week's mean absolute one-minute move. The user's behaviour table then decides:
# buy at the buy level only on positive momentum, or neutral with a change
# that is not negative; sell at the sell level unless momentum is positive; below it, take
# (in profit or, with APPLE_TRADER_TAKE_IN_LOSS, at a loss) on negative momentum
# whose change is neutral or negative.
# 0 switches it off, which is what every SimLab record written before it
# existed replays as (`simlab.rule_agents._APPLE_LEGACY`). 3 bars since
# 2026-10-04 (was 5; the user's call): the setting the day's tuning jobs ran
# under, so the tuned levels and stops (APPLE_TRADER_TUNED_LEVELS) are scored
# under the defaults they ship with. Not swept itself.
APPLE_TRADER_MOMENTUM_CONFIRMATION_BARS = 3
MOMENTUM_NEUTRAL_FRACTION = 0.10
APPLE_TRADER_TAKE_FRACTION = 0.70
# The momentum take waits for the trade to have had time first (2026-10-02, at
# the user's request, replacing the 2026-09-29 wait for 0.2 of the predicted gain
# to be banked, `take_min_gain_fraction`): it fires only once this many minutes
# have passed since the last fill. Before that a negative read is noise around
# the entry, and the stop is what covers the downside. 15 is the user's pick, not
# swept. 0 is the rule before it existed (the take from the first bar), which is
# what every SimLab record written before then replays as
# (`simlab.rule_agents._APPLE_LEGACY`).
APPLE_TRADER_TAKE_AFTER_MINUTES = 15
# The time limit (2026-11-02, the user's request): this many minutes after the
# first fill, a position the sell level (or GoodMoments' take) has not taken
# is sold on the first bar that closes above its fill -- at once if it already
# does. Under the fill it is held: the user's choice, "hold until in profit",
# over a time stop. 0 is off, the rule before it existed, which every SimLab
# record written before then replays as.
APPLE_TRADER_TIME_LIMIT_MINUTES = 0
# No buy on a falling, negative-gamma day (2026-11-05, the user's request):
# while the bar's close is under the session's open -- the quote's "Momentum
# (day)" card below zero -- and net dealer gamma at that close is negative too,
# where dealers sell into a fall rather than buy it. Both at once, the user's
# choice; a net gamma not known (no options chain yet live, a SimLab day the
# live app never kept one for) lets the buy through. On by default since
# 2026-12-07 (the user's request: "checked by default"); off, the rule before
# it existed, is what every SimLab record written before 2026-11-05 replays as
# (`simlab.rule_agents._APPLE_LEGACY`).
APPLE_TRADER_NO_BUY_DOWN_NEGATIVE_GAMMA = True
# The SPY circuit breaker: no new buys for the rest of the session once SPY is
# down from its open by more than this many times its usual move at that
# minute of the session (`market_fall`). Added 2026-11-18 as a per-bar "no buy
# while SPY is falling" rule (the user's request: the pre-market shock check
# cannot see a market that turns after the open), made a circuit breaker on
# 2026-12-03 (the user's request: stop trading once it happens). 0 is off, the
# rule before it existed, which every SimLab record written before 2026-11-18
# replays as (`simlab.rule_agents._APPLE_LEGACY`).
#
# Why 3 (measured 2026-12-03 on SPY SIP, 296 sessions 2025-09-30..2026-12-02,
# read from 09:35): it trips on ~24% of sessions, half of them by 10:00. From
# the trip to the close AAPL, AMD, NVDA and MU averaged -0.19, -0.11, -0.44 and
# -0.21% against +0.04, +0.07, -0.14 and +0.06% from the same minutes on every
# session -- the clearest gap of 2-6 (2.5 trips on a third of sessions with
# half the gap; 4 on ~14%, the gap about as wide on AAPL and NVDA, narrower on
# AMD and MU). Not swept on the traders' own replays.
APPLE_TRADER_NO_BUY_SPY_FALL_K = 3.0
# The rapid SPY drop exit (2026-12-03, the user's request: "In exits, add box
# to sell on rapid SPY drop down"): a held position is sold at market, and the
# session stands down, once SPY has fallen by more than this many times its
# usual 10-minute move (`market_fall.DROP_MINUTES`) over the last 10 minutes
# -- about 0.8% at 10:00, 0.5% at 13:00, 0.35% at 15:00. 0 is off, the rule
# before it existed, which every SimLab record replays as
# (`simlab.rule_agents._APPLE_LEGACY`). The circuit breaker above keeps a
# position held through a slow fall (the user's call, 2026-12-03); this sells
# it on a fast one.
#
# Why 10 over 10 minutes (measured 2026-12-03 on SIP, 296 sessions
# 2025-09-30..2026-12-02): a multiple of the median 10-minute move is
# fat-tailed -- 6 fires on 36% of sessions -- so it takes 10 to be rare: 8.8%
# of sessions, the first drop typically after 13:00. From it to the close
# AAPL, AMD, NVDA and MU did 0.26, 0.72, 0.63 and 0.93 points worse than from
# the same minutes on every session (0.11-0.32 worse over the next 30 min);
# 8 fires twice as often with about half that, 12 too rarely to read. Over 5
# minutes the gap was smaller at every multiple. Not swept on the traders'
# own replays.
APPLE_TRADER_SELL_ON_SPY_DROP_K = 10.0
# Whether the momentum take also fires on a position under its fill (2026-10-06,
# at the user's request: "remove only in profit -- it should trigger on momentum
# once the timer has passed"). Before then it banked gains only and left a
# losing position to the stop. A runner kept from a take at or under the fill
# (the user's choice: the same `take_fraction` split as in profit) has no
# breakeven -- it is already under the fill -- and rides on the stop, the sell
# level and the closing flatten. False is the rule before, which is what every
# SimLab record written until then replays as (`simlab.rule_agents._APPLE_LEGACY`).
# Not swept.
APPLE_TRADER_TAKE_IN_LOSS = True
# Whether a take that sells at or under the buy level ends the session's buying
# (2026-10-22, at the user's request: "if momentum take is below buy level, do
# not buy more"). Without it the buy level rests above the price the take just
# sold at, so the next bar the confirmation reads as a buy buys the same shares
# back -- AMD on 2026-10-22 took at $505.91 under a $507.35 buy level and bought
# the same 7 shares again four minutes later, at $505.12. The buy level it is measured
# against is the one a new entry would rest at (`buy_k`), not the next rung of a
# ladder. The stand-down is the circuit breaker's: the run goes on, a runner the
# take kept is still managed, nothing new is bought today. False is the rule
# before, which is what every SimLab record written until then replays as
# (`simlab.rule_agents._APPLE_LEGACY`). Not swept. Off since 2026-10-27 and no
# longer on the form (the user: "redundant - we have circuit breaker for this
# purpose"); a record made with it on still replays with it.
APPLE_TRADER_TAKE_UNDER_BUY_STANDS_DOWN = False
APPLE_TRADER_HOLD_MIN_GAIN_K = 0.30
# What fires that take short of the sell level (2026-10-19, at the user's
# request: "add alternative to sell at momentum fade -- sell at forming zone").
# "momentum" is the confirmation table's take row above; "zone" a stall zone
# forming under the position -- APPLE_TRADER_ZONE_MIN_BARS bars whose closes all
# sit inside a band APPLE_TRADER_ZONE_WIDTH x the ticker's typical minute move
# wide, the chart's grey "forming" box of the Stall-zone levels pattern
# (`candle_patterns.forming_zone`). Either way the take sells the same share,
# keeps the same runner and waits the same time. "momentum" is every record
# made before it (`simlab.rule_agents._APPLE_LEGACY`).
#
# "either" (2026-10-27, the user's: the form shows the two as separate exits)
# is both at once, whichever fires first: the momentum fade while the
# confirmation is on, the zone while `zone_min_bars` is above 0. It is what the
# form writes now; "momentum" and "zone" stay so the records made under them
# replay as run. Zone length 0 is the zone off, the new default -- "either"
# with it signs and trades exactly as "momentum".
TAKE_MOMENTUM = "momentum"
TAKE_ZONE = "zone"
TAKE_EITHER = "either"
TAKE_TRIGGERS = (TAKE_MOMENTUM, TAKE_ZONE, TAKE_EITHER)
TAKE_TRIGGER_LABELS = {
    TAKE_MOMENTUM: "Sell at momentum fade",
    TAKE_ZONE: "Sell at forming zone",
    TAKE_EITHER: "Sell at momentum fade or forming zone",
}
APPLE_TRADER_TAKE_TRIGGER = TAKE_EITHER
APPLE_TRADER_ZONE_MIN_BARS = 0
APPLE_TRADER_ZONE_WIDTH = 3.0
# What the agent does when the session trades through the forecast it was given
# at 9:35 -- the vocabulary lives here and the arithmetic in `day_range`
# (`updated_range`), so the form and the config dataclass can name a policy
# without importing the rules. Same reason `TRADING_MODES` is a list here.
#
#   "off"       the 9:35 forecast stands all session, whatever the tape prints
#   "shift"     a breach moves both sides: the breached one to the session's own
#               extreme, the other by the same amount, so the forecast keeps its
#               width and is re-centred on where the day has gone -- never so
#               far that it would exclude a price the session already printed
#   "extreme"   only the breached side moves to the extreme, the other stays.
#               The rule "Move to the extreme so far" meant until 2026-09-23;
#               kept so records made under it replay as run, not offered
#   "brownian"  a breached side moves to the extreme and then past it by what
#               a driftless walk with ADR-implied volatility is still expected
#               to add, ADR x sqrt(session left)/2; with APPLE_TRADER_KEEP_WIDTH
#               the other side follows at the unit's width, without it it stays
#   "conditional"  "shift" on every breach, and the Brownian extension on top
#               only once the breach has held: APPLE_TRADER_BREACH_HOLD_BARS
#               bars in a row, each trading at least APPLE_TRADER_BREACH_HOLD_K
#               ADRs past the level it broke. A breach the tape takes back
#               sooner leaves the range at the extreme (2026-10-26)
#   "hybrid"    "brownian", held to the session's own high and low: the whole
#               range moves towards the Brownian target only as far as it can
#               and still hold the day's other extreme, so the extension past
#               the extreme is at most the unit's width less the session's
#               range so far. Once the session is as wide as the unit there is
#               nothing left to extend by, and a breach moves to the extreme
#               so far, as under "shift" (2026-12-10)
#
# The forecast already refuses to sit under the opening window's high (each
# model clips its own at 9:35); the moving policies carry that same
# correction through the rest of the day, and `DayRangeTrader` rebuilds its two
# levels from the updated high each time it moves.
BREACH_OFF = "off"
BREACH_SHIFT = "shift"
BREACH_EXTREME = "extreme"
BREACH_BROWNIAN = "brownian"
BREACH_CONDITIONAL = "conditional"
BREACH_HYBRID = "hybrid"
# Every policy a config may carry -- including one a stored record carries
# that is no longer offered.
BREACH_POLICIES = (
    BREACH_OFF, BREACH_SHIFT, BREACH_EXTREME, BREACH_BROWNIAN, BREACH_CONDITIONAL,
    BREACH_HYBRID,
)
# What a form or a new sweep offers.
BREACH_OFFERED = (
    BREACH_OFF, BREACH_SHIFT, BREACH_BROWNIAN, BREACH_CONDITIONAL, BREACH_HYBRID,
)
# The policies a breach moves both sides under when APPLE_TRADER_KEEP_WIDTH is
# on -- the ones `apple_trader.breach_width` hands a width to. ("hybrid"
# moves both sides without it too, at the width the range has.)
BREACH_KEEPS_WIDTH = (BREACH_SHIFT, BREACH_BROWNIAN, BREACH_CONDITIONAL, BREACH_HYBRID)
# The policies that can carry a breached side past the extreme by a share of
# the Brownian reach -- the ones `breach_reach_k` and `breach_decay` mean
# anything under.
BREACH_EXTENDS = (BREACH_BROWNIAN, BREACH_CONDITIONAL, BREACH_HYBRID)
BREACH_LABELS = {
    BREACH_OFF: "Hold the 9:35 forecast",
    BREACH_SHIFT: "Move to the extreme so far",
    BREACH_EXTREME: "Move only the breached side to the extreme (earlier rule)",
    BREACH_BROWNIAN: "Brownian extension, volatility implied by ADR",
    BREACH_CONDITIONAL: "Conditional Brownian extension, if the breach holds",
    BREACH_HYBRID: "Hybrid Brownian extension, held to the day's high and low",
}
# The default moves to the extreme because that is the weaker claim: "the
# day's high is at least what has already traded" is arithmetic, not a
# forecast. Since 2026-09-23 it moves the other side with it ("shift"), at the
# user's request: a day that has broken out of its forecast has moved, not
# widened, so the range keeps its predicted width. Under the default
# "pred_range" unit that also keeps the unit fixed, and both levels translate
# by exactly the breach. No policy has been swept, and TimeToChange3's
# notebook levels (the defaults then) were -- under "off", with the forecast
# held fixed all day -- so they were picked against a rule this setting
# changes. A SimLab record written before the setting existed replays
# under "off" and one written under "extreme" replays that
# (`simlab.rule_agents._APPLE_LEGACY`), so no stored result moves.
#
# Since 2026-09-29 the default was "brownian", at the user's request: a breached
# side goes past the extreme by what the rest of the session is still expected
# to add, rather than stopping at it. Since 2026-10-26 it is "shift" again --
# move to the extreme so far, no further -- for every instrument, at the
# user's request. Records name their policy in full (`asdict`), so one made
# under either still replays as it was run.
APPLE_TRADER_BREACH_UPDATE = BREACH_SHIFT
# A policy per instrument, over APPLE_TRADER_BREACH_UPDATE. From 2026-10-25 to
# 10-26 the heavily traded names (AAPL, AMD, INTC, MU, NVDA) took the Brownian
# extension and AMGN and TMO "shift"; empty since every instrument takes the
# default. A pair's base configuration, once ML Lab has set one, carries its
# own and is read before this (`apple_trader.breach_for`).
APPLE_TRADER_BREACH_UPDATE_BY_TICKER: "dict[str, str]" = {}

# When "conditional" calls a breach serious enough for the Brownian extension
# (the user's rule, 2026-10-26): at least this many bars in a row, each trading
# at least this many ADRs (`adr14_abs`) past the predicted level the breach
# broke -- the high for a breach up, the low for one down. Until then, and for
# a breach the tape takes back sooner, the range only moves to the extreme so
# far, as under "shift". The level broken stays the yardstick while the breach
# lasts, however far the range moves: the breaching bar itself counts if it
# clears the margin, a bar outside by less sets the count back to nought, and
# a bar back inside the level ends the breach. In ADRs rather than the level
# unit because the extension itself is ADR-implied. Not swept.
APPLE_TRADER_BREACH_HOLD_BARS = 2
APPLE_TRADER_BREACH_HOLD_K = 0.05

# How much of the Brownian reach ADR x sqrt(session left)/2 the "brownian",
# "conditional" and "hybrid" extensions add past the extreme (2026-12-03, the user's
# request: "current brown movements are too strong"). 1 is the reach as
# derived -- the expected further run of a driftless walk -- and 0 is no
# extension at all, the extreme so far: "shift" under `keep_width`. Measured
# on SIP minute bars that day (399 breakouts, 9 tickers): the walk's *mean* is
# about right (the further run averaged 0.88 of it) but it is skewed, so a
# level at the whole reach is reached only a third of the time; 0.5 of it
# 60%, 0.75 of it 44%. A level the price has to reach to sell is a median
# question, not a mean one. 1 by default so no pair changes until a tuning
# job says so; a record from before it replays at 1 (`_APPLE_LEGACY`).
APPLE_TRADER_BREACH_REACH_K = 1.0
# Whether an extension shrinks as the session runs down (2026-12-03). Without
# it the reach is the one left at the minute of the breach and stays: a 10:00
# extension of half an ADR still stands at 15:00, when a walk is expected to
# add a third of that. With it, each bar an extended side is pulled in to the
# session's extreme plus the reach left at that bar -- inward only, never past
# the extreme, and the side that follows at the unit's width with it. Off by
# default and in every record from before it.
APPLE_TRADER_BREACH_DECAY = False
# Whether a buy level the range update moved onto the price must be re-armed
# before it buys (2026-12-03). An update moves both levels, so on the bar of a
# breach the buy level can land at or over where that bar traded -- above the
# breakout itself under a Brownian extension larger than buy_k x the unit, or
# back up over the price as a shrinking extension of the low pulls the range
# up -- and the same bar then "touches" it. (A low breach itself moves both
# levels down, never onto the price.) With
# this on, such a level buys only after a bar has traded wholly above it and
# the price has come back down to it: a dip, not a level that moved onto the
# price. Off by default and in every record from before it.
APPLE_TRADER_BREACH_REARM = False

# Whether the forecast is always widened to hold what the session has actually
# printed (`day_range.contain_session`). The 9:35 forecast is already
# clipped to contain the opening five minutes; this
# is that same rule applied for the rest of the day, so a predicted high the
# tape has traded through stops being the number the levels are measured from.
#
# It is arithmetic rather than a forecast -- it never leads the tape, it only
# declines to keep a number the tape has passed -- which is why it applies
# under every APPLE_TRADER_BREACH_UPDATE policy including "off".
#
# Consequence worth knowing before switching it on: "extreme" already satisfies
# this, so with it on "off" and "extreme" behave identically and the only
# policy that still differs is "brownian" (which leads the tape by
# `brownian_reach` on a breached side). The two remain separate settings
# because switching this off restores the distinction.
#
# A SimLab record written before this existed replays with it off
# (`simlab.rule_agents._APPLE_LEGACY`), so no stored result moves.
#
# Off by default since 2026-10-04 (the user's call), for the same reason as the
# 3-bar momentum confirmation: the day's tuning jobs ran with it off. Records
# name it in full (`asdict`), so one made with it on still replays with it on.
APPLE_TRADER_CONTAIN_RANGE = False

# Whether a breach under "shift" or "brownian" keeps the range at the level
# unit's width -- the 9:35 predicted range under "pred_range", the ADR under
# "adr" -- rather than whatever width it had come to. The breached side goes
# where the policy puts it (the extreme, or past it by the Brownian reach) and
# the other side follows at that width; the only thing allowed to make the
# range wider is a followed side that would exclude a price the session has
# already printed (`day_range.contain_session`). At the user's request,
# 2026-09-25: a moved forecast is the same day moved, not a wider day.
#
# Without it "shift" keeps the width the range had just before the breach
# (which containment may already have widened, and never narrows again) and
# "brownian" moves only the breached side, so every breach widens the range by
# the reach. Under "pred_range" that widening is also a wider unit, so the two
# levels drift apart through a breached day; with it they stay the gap they
# were written as.
#
# A SimLab record written before this existed replays with it off
# (`simlab.rule_agents._APPLE_LEGACY`), so no stored result moves.
APPLE_TRADER_KEEP_WIDTH = True

# Whether a bar that trades through the predicted high closes an open position
# (`apple_trader.DayRangeTrader._exit`).
#
# The levels are a bet that the day tops out near the predicted high, so a bar
# that trades through it has settled that bet -- in the position's favour, at a
# better price than the sell level was ever going to offer. Without this the
# breach instead *moves the forecast*, and under "brownian" the sell level is
# carried past the bar that breached: the position rides on against a target
# that stepped out of its way, with the profit it had already earned given back
# if the day turns. Under "off" and "extreme" the target is reached on the same
# bar anyway, so this only changes what "brownian" does -- but it is checked
# under every policy, because which one is running should not decide whether a
# resolved bet is banked.
#
# Measured against the predicted high *as it stood when the bar opened*, not
# after this bar's own update: a level that moves on the strength of the bar it
# is being tested against is lookahead, however the range policy is set.
#
# The sell level is checked first, so a breach that also reaches the target is
# logged as the target exit it is. 0/False switches this off, which is what
# every record written before it existed replays as.
APPLE_TRADER_BREACH_EXIT = True

# What one "k" is worth in dollars -- the yardstick `buy_k` and `sell_k` are
# counted in, and with them everything written against the gap between the two
# levels (`apple_trader.level_unit`).
#
#   "adr"         the trailing 14-day average daily range (`adr14_abs`): what
#                 this symbol's day has been worth lately, a fixed number for
#                 the session, computed off closed bars and no part of the
#                 model's output.
#   "pred_range"  `pred_high - pred_low` from the day-range forecast itself:
#                 what the model says *today* is worth.
#
# The second is the reason this setting exists. Under "adr" the levels hang off
# a predicted high but are spaced by a historical average, so a day the model
# calls unusually wide gets the same distances as a day it calls unusually
# narrow -- the forecast sets where the levels sit and has no say in how far
# apart they are. Under "pred_range" one forecast decides both.
#
# Two consequences worth having in mind before switching:
#
#   * The unit is no longer constant within a session. APPLE_TRADER_BREACH_UPDATE
#     ratchets `pred_high` up and `pred_low` down, so a breached day *widens*
#     the range and the two levels spread apart, where under "adr" a breach
#     shifts both by the same dollar and the gap never moves. A position's
#     target can therefore move away from its fill mid-session, which under
#     "adr" it cannot. The stop is still fixed at the fill (`_stop_price`).
#   * It needs a forecast with both sides. Nothing else here reads `pred_low`,
#     so a bundle predicting only the high would go unnoticed until now;
#     `apple_trader.level_unit` falls back to the ADR rather than to a zero
#     width, which would put both levels on the reference.
#
# A SimLab record written before this setting existed replays under "adr"
# (`simlab.rule_agents._APPLE_LEGACY`), so no stored result moves.
UNIT_ADR = "adr"
UNIT_PRED_RANGE = "pred_range"
LEVEL_UNITS = (UNIT_ADR, UNIT_PRED_RANGE)
LEVEL_UNIT_LABELS = {
    UNIT_ADR: "ADR (14-day average daily range)",
    UNIT_PRED_RANGE: "Predicted Range (predicted high − low)",
}
# Short tokens for the run signature and the log lines, where "0.4 x ADR" and
# "0.4 x the predicted range" are different strategies and must not read alike.
LEVEL_UNIT_TOKENS = {UNIT_ADR: "A", UNIT_PRED_RANGE: "R"}
LEVEL_UNIT_PHRASES = {
    UNIT_ADR: "ADR",
    UNIT_PRED_RANGE: "predicted range",
}
APPLE_TRADER_LEVEL_UNIT = UNIT_PRED_RANGE
# The session circuit breaker: once a trade has closed for no more than this
# many ADRs of profit per share, the agent buys nothing else that day
# (`apple_trader.DayRangeTrader._close_out`). The reasoning is that a round trip
# which barely paid is evidence the setup was not there today, and re-arming the
# same levels on the same tape is how one weak trade becomes five.
#
# Read it against the levels above before trusting the default. The most a
# target exit can net is (buy_k - sell_k) x ADR -- 0.15 on AAPL's notebook-05
# pair, 0.60 on GOOGL's, 0.45 on INTC's (TimeToChange3's, the defaults when
# this was written) -- so at 0.20 an AAPL run stands down after
# its first completed trade however well it went, while GOOGL and INTC stand
# down only on an exit worse than the target. That is a real strategy choice
# ("one trade a day unless it runs"), not a bug, and the form says so where the
# two settings disagree. 0 switches it off, which is what every record written
# before it existed replays as.
#
# AAPL was the instrument that disagreed, which is why it got 0.10 of its own
# first: at 0.20 its 0.15-ADR target exit could never clear the bar and every
# completed trade ended the session. 0.10 leaves a target exit (and anything
# better) alive and catches what the rule is for -- a breakeven runner, a
# flatten at the fill, a take that gave out early. Since 2026-09-23 (the user's
# call) 0.10 is every instrument's default; the per-symbol table below stays for
# the same reason the levels are per pair (APPLE_TRADER_TUNED_LEVELS):
# the number only means something against that symbol's own buy/sell
# distances. Counted in the level unit, like every k.
# With the tuned pairs of 2026-09-26 (APPLE_TRADER_TUNED_LEVELS) the target is
# 0.40 to 0.60 units on every model and instrument, so 0.10 stands a run down
# only on an exit well short of it. HighLow MU's pair of 2026-10-01 is
# narrower, 0.20. BE and AVGO had 0.01 of their own (pairs 0.10 and 0.05 apart,
# where 0.10 made it one trade a day) until their HighLow bundles were removed
# on 2026-10-25; no symbol has an entry today.
APPLE_TRADER_MIN_WIN_K = 0.10
APPLE_TRADER_MIN_WIN: "dict[str, float]" = {}
# What a circuit breaker -- a weak trade (MIN_WIN above) or a take at or under
# the buy level (TAKE_UNDER_BUY_STANDS_DOWN) -- holds the entries for. False:
# the rest of the session, the rule since each breaker existed. True (an option
# since 2026-10-25, the user's): only until the forecast is revised because the
# session traded through a predicted boundary (`DayRangeTrader._update_range`
# moved the predicted high or low), on the grounds that a revised forecast is a
# new claim about the day and its levels have not yet been tried. Under "Hold
# the 9:35 forecast" with containment off nothing revises it, so the pause is
# the rest of the day there too. A stop still stands the day down -- and stops
# the agent -- either way. Not swept.
APPLE_TRADER_BREAKER_UNTIL_REVISED = False
APPLE_TRADER_CYCLE_SEC = 60
APPLE_TRADER_POSITION_PCT = 95.0
# Whether a day-range position may be added to on the way down
# (`apple_trader.DayRangeTrader._add`). Only does anything under a position size
# below 100%, since that is what leaves cash for a second buy. After every fill
# the next buy rests APPLE_TRADER_BUY_STEP_K units further under the reference
# (below). The stop sits its usual distance under the last actual fill (since
# 2026-09-28; before that it sat under the next rung while an add was
# affordable), so an add is placed only while its rung is above that stop -- a
# bar that reaches a rung under the stop is stopped out first. At each pair's
# default stop (APPLE_TRADER_TUNED_STOP) and a fill at the buy level the first
# rung (0.1 units down) is above it on most model/ticker pairs, but not on
# HighLow2 AAPL (0.10, level with the rung) -- it never adds -- and a fill
# under the level leaves less
# room. An add also has to close under the last
# fill (since 2026-09-28), so a first buy made under the next rung is not
# added to at once at no better a price. Not swept.
# A SimLab record written before the setting existed replays with it off
# (`simlab.rule_agents._APPLE_LEGACY`), so no stored result moves.
APPLE_TRADER_SCALE_IN = True
# How much further under the reference each buy moves the next one, in level
# units (2026-10-01, the user's rule): after every fill the buy distance grows
# by this much -- 0.55, 0.65, 0.75... for AAPL's day-range pair -- and selling
# the whole position puts it back at the configured `buy_k`. A partial sell (a
# take that keeps a runner) leaves it where it is, and a runner is never added
# to anyway. Not capped at the bottom of the range; the stop under the last
# fill and the cash are what end the ladder. 0 is the rule before it: each add
# half-way between the last one and the bottom of the range (reference - 1
# unit: the predicted low under "pred_range", H - ADR under "adr"), 0.40, 0.70,
# 0.85, 0.925... for a 0.40 buy -- what every SimLab record made before it
# replays as (`simlab.rule_agents._APPLE_LEGACY`). Not swept.
APPLE_TRADER_BUY_STEP_K = 0.1
# The sessions Apple Trader sits out, on every model (`event_days`, since
# 2026-10-04 at the user's call): the first session after the symbol's
# earnings, BLS CPI and jobs-report days, and market or geopolitical shocks
# known before the open. HighLow2_5m was fitted without the day after
# earnings, jobs reports and geo shocks, and its notebook's trading week sits
# them out; CPI days and market shocks are the user's additions. Read from the
# calendar `agent_stonks/calendars/shock_days.csv` (the notebook's, plus BLS's
# later dates), Yahoo's earnings dates and, for shocks from here on, the
# pre-market briefing's flag. Not swept: nothing here says it helps the
# day-range rules, only that the forecast is not built for those days. Every
# SimLab record made before it replays with none (`_APPLE_LEGACY`).
APPLE_TRADER_SKIP_EVENTS = ("earnings", "cpi", "nfp", "market_shock", "geo")
# How many bars past the opening window a run waits for its symbol's pre-market
# briefing -- still being written when the stream started just before the open
# -- to say whether today is a shock. After that it forecasts on the calendar's
# word alone (and says so).
APPLE_TRADER_BRIEFING_WAIT_BARS = 10
# No buy into a sharp fall (`apple_trader.DayRangeTrader._falling`), as it was
# 2026-09-23 to -24 -- kept so the records made then replay. A new config
# leaves it at 0: the momentum confirmation above decides entries now. An entry,
# first buy or add alike, is refused while the price has dropped more than this
# many level units over the momentum look-back (APPLE_TRADER_NEGATIVE_MOMENTUM_BARS
# unless the run sets its own) -- the same `close - close[N bars ago]` the
# momentum take reads. The bar that reaches the buy level is usually a
# falling one, so this does not refuse dips; it refuses the steep part of one
# and lets the next bar buy once the fall eases, if the price is still there.
#
# 0.30 from the stored yfinance minutes (Aug-Sep 2026, ~30 sessions each): the
# 15-bar change is under -0.30 ADR on about 1% of minutes after 09:35 on AAPL,
# GOOGL and INTC alike (-0.24 at 2%, -0.16 at 5%) -- the same in ADRs on all
# three, which is why one default serves every instrument. About half the
# sessions touch it at least once, mostly in the first hour. Not swept. 0
# switches it off, which is what every SimLab record written before it existed
# replays as (`simlab.rule_agents._APPLE_LEGACY`), so no stored result moves.
#
# The default is 0.10 since 2026-09-23 (the user's call), a much stricter gate
# than the 0.30 measured above: in ADRs a 15-bar fall of 0.16 is already seen on
# 5% of minutes, so 0.10 refuses most buys made while the price is still
# sliding and waits for the fall to flatten out. Not swept either.
APPLE_TRADER_MAX_FALL_K = 0.10
# Fast&Furious (`apple_models.FASTFURIOUS_KEY`, `apple_trader.FastFuriousTrader`):
# a forecast of the next 30 minutes' average momentum at the close of every
# bar, and the rules the amended re-run picked for AAPL's model
# (`fastfurious_AAPL_amended`, since 2026-10-21; `experiments/selection/
# evaluate_amended.py`) -- the best Sharpe of daily P&L over April-December
# 2025 among the same 64 candidates with at least 50 trades:
#
#   * enter when the forecast is at or above the ENTRY_QUANTILE of |forecast|
#     over the previous 20 sessions' every minute (the threshold adapts to the
#     scale of the model's output);
#   * a stop STOP_K x the forecast 2-hour adverse excursion under the fill;
#   * out HOLD_MINUTES after the last signal (a fresh one restarts the clock),
#     at the close at the latest; long only, so a sell signal does not close
#     the long (EXIT_ON_SELL_SIGNAL off).
#
# Long only is this ledger's own side, so these are the notebook's trades
# exactly. $10,000 a trade, 1 bp a side:
#
#   window                 trades  win   net bps/trade  net P&L   beats placebos
#   Apr-Dec 2025 (chosen)    110   69%       13.0       +1,426        94.5%
#   2026 to 4 Sep            120   53%        2.8         +334        43.5%
#   8 Sep - 9 Oct             14   57%       19.5         +273        91.5%
#
# The notebook's verdict on the re-run: it "rescues nothing" -- the momentum
# IC fell to -0.002 on 2026 (the original recipe's held 0.030), the 2026 P&L
# beats fewer than half of the placebos, and holding AAPL through every session
# made more (+999 on 2026, +572 on the test month). 2026 and the test month had
# been seen before the re-run, so they are a second look, not a clean test.
#
# The original recipe's rules (`fastfurious_AAPL`, notebook 06, chosen on all
# of 2025, trading both sides -- a sell signal closed a long): q 0.95, stop
# 1.5, sell-signal exit on; long trades +2,092 / +116 / +191 on the same three
# windows (249 / 111 / 21 trades). Not tuned here.
#
# Which saved recipe a ticker runs when not the notebook's own
# `fastfurious_<TICKER>` (`fastfurious_model.BUNDLE_NAMES`; here so the model
# catalogue can name the file without importing LightGBM).
FASTFURIOUS_BUNDLE_NAMES = {"AAPL": "fastfurious_AAPL_amended.joblib"}
APPLE_TRADER_FF_ENTRY_QUANTILE = 0.90
APPLE_TRADER_FF_STOP_K = 2.0
APPLE_TRADER_FF_HOLD_MINUTES = 30
APPLE_TRADER_FF_EXIT_ON_SELL_SIGNAL = False
# GoodMoments (`apple_models.GOODMOMENTS_KEY`, `apple_trader.GoodMomentsTrader`):
# at the close of every bar, the model's probability that a later bar of the
# session trades 0.2 ADR above this close, beside the same trees' probability on
# the clock and today's volatility alone. Notebook 4's chosen system ("design
# 2") trades the difference, the *edge* -- picked on July-December 2025 as the
# best Sharpe of daily P&L among 160 candidates with at least 100 trades:
#
#   * enter at market when the edge is at least ENTER, up to the 15:30 bar
#     (LAST_ENTRY_MINUTE), never within COOLDOWN_BARS bars of a stop;
#   * a take-profit TAKE_K x ADR over the fill (the question's own +0.2 ADR)
#     and a stop STOP_K x ADR under it, from the fill on (a bar touching both
#     is a stop);
#   * no exit on the signal (EXIT None: an edge below it would sell);
#     otherwise held to the closing flatten.
#
# Notebook 4, $10,000 a trade, 1 bp a side:
#
#   window                        trades  win   net bps/trade  net P&L
#   Jul-Dec 2025 (chosen on)        189   71%        7.6        +1,443
#   1 Jan - 16 Oct 2026 (test)      349   68%        1.4          +496
#
# Its verdict: out of sample the timing beats two thirds of placebos and no
# more, and holding AAPL every session made almost four times as much. Its
# first design (a threshold on the probability itself) lost on the test. Not
# tuned on this app's tape.
APPLE_TRADER_GM_ENTER = 0.02
APPLE_TRADER_GM_EXIT = None
APPLE_TRADER_GM_TAKE_K = 0.2
# The take can follow the time of day's volatility (IntradayVolatility's fitted
# curve, `intraday_vol_model.volatility_scale`): GM_TAKE_K at the session's most
# volatile minute (the open), this at its quietest (15:05 on AAPL's curve), in
# proportion to the curve between, moved every bar. None keeps one take all
# day -- the notebook's rule, and every record's from before it existed.
APPLE_TRADER_GM_TAKE_MIN_K = None
APPLE_TRADER_GM_STOP_K = 0.75
# Where a ticker's notebook 4 picked another stop. AMD's grid (same 160
# candidates, same rule) chose enter +0.02, take 0.2 ADR, no signal exit and a
# 0.5 ADR stop -- on a validation half where only 11% of candidates made money
# (+$440, Sharpe 0.5). On the test: 270 trades, 63% winners, +5.0 bps a trade,
# +$1,342, beating 56% of placebos; holding AMD made +$6,465. Notebook 3 had
# found AMD's model adds next to nothing to time and volatility (AUC 0.712 vs
# 0.710), so the edge it trades carries no known information.
# NVDA's grid (2026-10-22) chose enter +0.10 (the top of the grid), take and
# stop both 0.2 ADR, no signal exit: +$1,513 on 164 validation trades, every
# placebo beaten; on the test 208 trades, a coin toss (94 takes at +52 bps, 93
# stops at -56), -$341, beating 82% of placebos only because they lost more.
# MU's second pass (2026-10-26, its own volatility clocks) chose enter +0.08,
# an exit once the edge is under -0.02, stop 0.3 ADR, take 0.2: +$1,409 on 147
# validation trades, only half the grid positive; on the test 202 trades,
# -$505, beating 28% of placebos -- the better forecast traded worse than the
# first pass's (+$1,874).
APPLE_TRADER_GM_STOP_K_BY_TICKER = {"AMD": 0.5, "NVDA": 0.2, "MU": 0.3}
# The rest of those picks where they are not AAPL's (`apple_trader.gm_rules_for`),
# what a new GoodMoments run on the symbol starts from; a pair's base
# configuration, when ML Lab set one, carries its own.
APPLE_TRADER_GM_RULES_BY_TICKER = {
    "NVDA": {"gm_enter": 0.10},
    "MU": {"gm_enter": 0.08, "gm_exit": -0.02},
}
# HighLow's momentum confirmation, on GoodMoments' rules: the look-back in bars
# of the same behaviour table (`apple_trader.MOMENTUM_TABLE`). A buy the edge
# calls for waits for the table's "buy"; a take that is reached is held while
# momentum stays positive and sold on the first bar it is not. 0 is the
# notebook's rule -- sell at the take, buy on the edge alone -- and every
# record's from before it existed.
APPLE_TRADER_GM_CONFIRM_BARS = 0
APPLE_TRADER_GM_LAST_ENTRY_MINUTE = 360
APPLE_TRADER_GM_COOLDOWN_BARS = 15
# GoodMoments' circuit breaker (2026-10-25, the user's call): every stop raises
# the edge an entry needs by this much for the rest of the session, on top of
# the 15-bar pause -- after n stops a buy needs GM_ENTER + n x this. A stop says
# today's reading of the edge was wrong at least once, so the next entry has to
# be a clearer one.
# 0.05 from the stored SimLab runs (AAPL, 2026-09-14 to 10-16, entry 0.05 and
# 0.08): all four stops came on entries within 0.002 of the threshold, and all
# seven re-entries after a stop had edges at least 0.099 over it and made money
# -- a raise under 0.10 would have changed none of them, so 0.05 refuses only
# signals as marginal as the ones that stopped out. Not swept. 0 switches it off, which is what every
# SimLab record made before it replays as (`simlab.rule_agents._APPLE_LEGACY`).
APPLE_TRADER_GM_STOP_RAISE = 0.05
# GoodMoments3 (`apple_models.GOODMOMENTS3_KEY`, `apple_trader.GoodMoments3Trader`,
# 2026-12-18): at the close of every bar from 09:34 to 13:59, AMD's highest high
# and lowest low over the next 120 minutes, two independent forecasts as room up
# U and room down D in log price. Notebook 5's rule, chosen on July-December 2025
# among 180 rule sets (all with a stop) by Sharpe averaged with its grid
# neighbours, at least 40 trades:
#
#   * buy when U >= RR x D (more room up than down), at the decision bar's
#     close -- long only: shorts lost in almost every rule set on validation;
#   * a take at close x exp(TAKE_K x U) and a stop at close x exp(-STOP_K x D),
#     from the decision bar's close (a bar touching both is a stop);
#   * otherwise out HOLD_MINUTES after the decision (the forecasts' horizon),
#     and decide again at the exit bar's close.
#
# Notebook 5, $10,000 a trade, 2 bps a side, conservative fills:
#
#   window                        trades  win   net bps/trade  net P&L  Sharpe
#   1 Jan - 16 Oct 2026 (test)       68   69%       +15.4      +1,049    1.52
#   same, no stop                    66   70%       +16.8      +1,108    1.62
#   hold AMD 09:35-16:00            199   49%       +10.9      +2,164    0.63
#
# Its verdict: the trades beat 90% of placebos that trade the same rules on
# another session's forecasts (p ~0.10) -- suggestive, not conclusive. Stops at
# 1.5-3x the forecast fall cost little against none; tight ones (<= 1x) cut it.
APPLE_TRADER_GM3_RR = 1.1
APPLE_TRADER_GM3_TAKE_K = 0.75
APPLE_TRADER_GM3_STOP_K = 3.0
APPLE_TRADER_GM3_HOLD_MINUTES = 120
# Where a stock's notebook gives other room rules than AMD's (`apple_trader.gm_rules_for`),
# what a new GoodMoments3 run on it starts from. MU (2026-12-18): MU notebook 5 picked rr 1.15
# with kappa 1 and a 1.5 stop on both sides -- 415 of its 429 test trades short, -$5,009 --
# which this long-only agent cannot run. Its long-only rule is the notebook's extra check, rr
# on MU's own ratio (U/D sits at 0.86-0.98: the high is the clock alone), chosen on validation
# AFTER the headline test result had been seen: 420 test trades, 61% winners, +2.1 bps a trade,
# +$884 at $10,000 a trade (Sharpe 0.31) against +$3,803 holding MU; beats 79% of placebos.
APPLE_TRADER_GM3_RULES_BY_TICKER = {
    "MU": {"gm3_rr": 0.933, "gm3_take_k": 1.0},
}
# Flatten this many minutes before the close: the day-range forecast is a
# statement about one session, and the momentum regime does not survive the
# overnight gap either.
APPLE_TRADER_FLATTEN_BEFORE_CLOSE_MIN = 5
# Seconds after a minute boundary to score, giving the stream time to deliver
# the bar that just closed.
APPLE_TRADER_BAR_LAG_SEC = 5.0

# Tactics executor: the stream nudges it on every tick, so this poll is only a
# fallback cadence covering the non-stream condition fields (vix, momentum) and
# REST-fallback sessions. The momentum window is the lookback (in minutes) for
# the `momentum_pct` tactic condition field.
TACTICS_POLL_SEC = 2.0
TACTICS_MOMENTUM_WINDOW_MIN = 10

# 13:20 UTC = 09:20 ET, just before market open (09:30 ET)
SESSION_START = datetime.now(tz=timezone.utc).replace(
    hour=13, minute=20, second=0, microsecond=0
)

PALETTE: dict[str, str] = {
    "bg": "#0f1117",
    "panel": "#1a1d27",
    "grid": "#2a2d3a",
    "up": "#26c6a2",
    "down": "#ef5350",
    "text": "#e0e0e0",
    "muted": "#888",
    "accent": "#60a5fa",
    "orange": "#fb923c",
}

# Dot / marker colors per LLM-estimated news impact label, shared by the
# News tab badges and the Live chart news markers.
NEWS_IMPACT_COLORS: dict[str, str] = {
    "positive": "#26c6a2",
    "negative": "#ef5350",
    "neutral":  "#888",
    "small":    "#fb923c",
    "unknown":  "#555",
}

# News dots on the Live chart sit above the high of the minute bar containing
# the article's timestamp, offset by this fraction of the session's price range
# so the spacing looks right at any price scale.
NEWS_MARKER_OFFSET_FRAC = 0.04

# The day boundary on a chart covering more than one session: a rule at 09:30
# and 16:00. Muted on purpose -- it is the frame the price is read inside, not
# a signal competing with the candles.
SESSION_MARKER_COLOR = "#5b6478"

# Model-prediction overlays on the price chart (see model_overlays.py). One
# color per overlay, so a level, its band and its label are recognisably the
# same prediction.
MODEL_OVERLAY_COLORS: dict[str, str] = {
    "profile_range": "#a78bfa",  # violet
    "profile_poc":   "#f472b6",  # pink -- one number inside the violet band
    # IntradayVolatility's time-of-day envelope.
    "intraday_range":    "#facc15",
    # HighLow's forecast of the day's high and low: a sibling of the cyan the
    # ML predicted profile curve is drawn in, bluer (TimeToChange3's range,
    # removed 2026-10-25, had the cyan itself).
    "highlow_range": "#60a5fa",
    # HighLow2's: the same family, a step further toward indigo.
    "highlow2_range": "#818cf8",
    # HighLow Chain's: the same family the other way, toward sky.
    "highlow_chain_range": "#38bdf8",
    # MedianMove's no-model range: teal, off the blue family, so a model's
    # band and the baseline it is measured against tell apart when both show.
    "medianmove_range": "#2dd4bf",
    # Apple Trader's two resting levels. Deliberately not a sibling of the cyan
    # above: these are an *agent's* orders, not a model's forecast, and reading
    # the chart means telling the two apart at a glance.
    "trader_levels": "#fb923c",  # orange
    # The same two levels for minutes no running agent rested them -- before
    # ▶ Start, or since ▶ Stop: what it would rest, grey so it does not read
    # as an order in the book.
    "trader_idle": "#9ca3af",
    # And the stop under that buy: red, because it is the one line on the chart
    # that marks a loss rather than an order meant to make money.
    "trader_stop": "#f87171",
    # Fast&Furious's 2-hour high/low band, its entry signals and its buy
    # threshold: green, away from every day-range blue -- a different question
    # (the next two hours from each minute's price, not the session's extremes).
    "fastfurious": "#4ade80",
    # Its momentum forecast line, drawn over the momentum panel's green and red
    # bars, so neither: yellow.
    "fastfurious_forecast": "#facc15",
    # GoodMoments' edge line, its entry threshold and its buy markers: lime,
    # away from the day-range blues, Fast&Furious's green and yellow and the
    # fuchsia of yesterday's profile lines.
    "goodmoments": "#bef264",
    # GoodMoments3's 2-hour high/low band and its buy markers: amber, away from
    # Fast&Furious's green band (the same question asked by another model) and
    # from the agent's orange orders.
    "goodmoments3": "#fbbf24",
}

# Alpha for the semi-transparent backgrounds overlays paint behind the candles.
# A predicted band covers most of the plot, so it has to read as a tint rather
# than a fill; a predicted window is narrow and can afford a little more.
MODEL_OVERLAY_BAND_ALPHA = 0.08
MODEL_OVERLAY_SPAN_ALPHA = 0.14

# Candle-pattern overlays (see candle_patterns.py). A fair value gap is tinted
# by its direction in the candles' own up/down colors; a gap price has since
# traded through is drawn fainter, ending at the bar that filled it.
CANDLE_PATTERN_COLORS: dict[str, str] = {
    "bullish": "#26c6a2",
    "bearish": "#ef5350",
}
CANDLE_PATTERN_OPEN_ALPHA = 0.22
CANDLE_PATTERN_FILLED_ALPHA = 0.08
# A volume-node stall's mark and node line: away from the gaps' green/red,
# so the two patterns read apart when both are on.
STALL_COLORS: dict[str, str] = {
    "resistance": "#ffa726",
    "support": "#4fc3f7",
}
# A stall zone's box and level line: the stall's colours for the role price
# left it in, grey while price is still inside it.
ZONE_COLORS: dict[str, str] = {**STALL_COLORS, "forming": "#bdbdbd"}
ZONE_BOX_ALPHA = 0.12

MA_COLORS: dict[int, str] = {
    5:  "#60a5fa",  # blue
    15: "#fb923c",  # orange
    60: "#a78bfa",  # violet
}

# The previous session's volume-profile levels on the live chart (POC and
# peaks, see prior_profile.py): fuchsia, which no other price-panel line uses.
PRIOR_PROFILE_COLOR = "#e879f9"

AVG_LINE_COLORS: dict[str, str] = {
    "7d":  "#34d399",  # green
    "28d": "#fbbf24",  # amber
    "1y":  "#f472b6",  # pink
}

FIB_LEVELS: list[tuple[float, str]] = [
    (0.0,   "0%"),
    (0.236, "23.6%"),
    (0.382, "38.2%"),
    (0.5,   "50%"),
    (0.618, "61.8%"),
    (0.786, "78.6%"),
    (1.0,   "100%"),
]
