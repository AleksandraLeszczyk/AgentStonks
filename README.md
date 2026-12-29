<img width="1396" height="729" alt="Screenshot 2026-09-30 at 10 48 45" src="https://github.com/user-attachments/assets/e09bac30-4167-43e3-a9f1-4b9b40964068" />


# AgentStonks

Real-time market data dashboard built with Streamlit and the Alpaca streaming API. Tracks a whole basket of US equities at once — live candlestick bars, trade volume profile, and news — plus historical context and an autonomous LLM paper-trading agent that trades the basket from a single shared cash balance.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

## Features

### Multi-symbol basket
Enter any number of tickers in the sidebar; every panel and the agent operate across the whole basket, each symbol tracked by its own `SymbolState` (bars, trades, news, position) sharing one `AppState` and one paper cash balance.

### 📡 Live tab
- **Live candlestick chart** — minute bars streamed via WebSocket, seeded with REST history on start. Two live sources, switchable in the sidebar's *Connection* expander: **Finnhub** (the default) streams the consolidated trade tape and the candles are aggregated from it locally, so the newest candle is the minute *in progress* rather than the last one to close; **Alpaca** streams ready-made bars off the chosen feed and is the only one of the two that also streams bid/ask. Whichever is running, Alpaca REST still seeds the history, backfills holes in the bar series, takes over whenever the socket is down, and — under Finnhub — polls the quotes that tape doesn't carry
- **Current price** — live last price with change vs previous close
- **Candle display options** — toggle open-close body, 20%–80% percentile body, and whiskers independently
- **VWAP** — display as dot markers or a continuous line
- **Volume profile** — rainbow-coded price distribution histogram showing trade density over the session
- **VWMA overlays** — volume-weighted moving averages at 5, 15, and 60 periods
- **Average lines** — 7-day, 28-day, and 1-year daily average price overlays
- **Fibonacci levels** — session high/low retracement levels
- **Price profile fit** — fit a Gaussian or Cauchy mixture model to the volume profile (1–5 components), with optional centers shown on the candle chart
- **ML predicted profile** — overlay of where today's volume is predicted to trade, from a LightGBM quantile-function (density/EMD) model trained on the LevelsML workflow at the 9:30 open; the mixture fit can target either the live volume or this predicted curve. Needs the optional `lightgbm` dependency and the trained pack at `../Models/open_profile_lgbm.json.gz` (retrain with `Models/train_open_profile.py`; override the location with `OPEN_PROFILE_MODEL`)
- **Model predictions on the chart** — a *Model Predictions* picker in Chart Settings draws what the trained models say about today, in the idiom each answer calls for. **Predicted day range** (HighLow, HighLow2 and HighLow3, each made once at 09:35) and **predicted price profile range** (the LevelsML density model's outer quantiles and point of control) are horizontal lines, drawn in the candle chart *and* across the volume profile beside it, with a semi-transparent band over the session they cover. **Predicted intraday range** draws a price envelope that changes with the time of day: IntradayVolatility's volatility curve (power-law decay from the open, flat midday, a short ramp into the close) around the open, widest at 09:30, scaled to that model's own daily-bar forecast of the day's range (which is weak out of sample). Export the model with `FinNotebooks/IntradayVolatility/scripts/export_app_model.py`, which writes `../Models/intravol_<TICKER>.json` (override with `INTRAVOL_MODEL_<TICKER>`). **Apple Trader buy/sell levels** is the one that is not a forecast: it draws where the configured agent would rest its two orders — buy and sell, each a distance in ADRs under the day-range reference — by walking the session through the trader's own code (`apple_trader.session_levels`), so a change to any setting that moves a level moves the picture too. Two flat lines when neither moves all session (which also puts them on the volume profile beside the candles), a band between them when an intraday update moves them. Live it reads the configuration in the sidebar; in SimLab's Results it reads the one the replayed run actually used, and falls back to the instrument's shipped settings when there is nothing to read. It is never auto-selected by a run's model, unlike the forecasts — an agent's orders are not a model's prediction. Each overlay is offered only for the symbols its model was fitted on, and a missing bundle or too little history is reported as a caption under the chart rather than a silently empty overlay
- **Multi-timeframe** — 1Min, 5Min, 15Min, 30Min, 1Hour, 1Day
- **IEX and SIP feeds** — switch between free (IEX) and paid (SIP) Alpaca data for the live socket and the bid/ask quote poll
- **Consolidated bar history** — historical bars have their own source setting, separate from the stream's feed, because **IEX carries under 4% of consolidated volume** (measured on AAPL: 1.56M vs 41.6M shares over the same 390 one-minute bars). Pairing IEX history with a consolidated live stream would put a ~26x volume step mid-series that relative volume, the volume profile and the models' volume features all sum straight across. `auto` therefore prefers Alpaca SIP — real-time on a paid plan, or held back 16 minutes on a free/basic plan, which refuses only the trailing 15 minutes; delayed SIP is still the right backfill source, since backfill repairs *holes* and the live stream owns the recent window. Failing that it uses yfinance (within 1.5% of SIP, per-minute correlation 0.96), and IEX only when neither can answer

<img width="964" height="395" alt="Screenshot 2026-09-30 at 11 14 48" src="https://github.com/user-attachments/assets/2e3b5f3e-c76f-44a5-9161-00cd4256ce95" />


### 📰 News tab
- Latest headlines from Alpaca news (falling back to WorldNews API), with orange vertical markers on the Live chart and impact scoring, filterable per symbol
- **Impact estimate** — by default a symbol with its own **news-impact model** (`Code/Models/newsimpact_trajectory_<TICKER>.joblib` + `.json`, from `FinNotebooks/NewsImpact`; AAPL today) is scored by it, and every other symbol by the LLM; the selector can switch every symbol to the LLM. The model reads the market-adjusted momentum over the 15 minutes *before* an intraday release (plus the news count and hour) and badges the momentum state it expects over the 15 minutes after — it does not read the article text, and releases outside regular hours or in the first 15 minutes stay unknown (the badge tooltip says why). It needs 40 earlier sessions of ticker and SPY minute bars from Alpaca SIP (the volatility profile averages 20 sessions of beta-adjusted returns, and each session's beta averages the 20 before it), fetched once a day in the background, and scores new articles as they arrive. Adding a ticker is dropping its two files in; `NEWS_IMPACT_MODEL_<TICKER>` relocates one

### 🌅 Pre-Market tab
- **Premarket briefing** — an LLM synthesis of recent news, historical price context, macro indicators, and fundamentals into a structured morning briefing (catalysts, technical levels, outlook) per symbol, generated only on request — the Pre-Market tab's ▶ Generate briefing (then ↻ Regenerate for a fresh read); ▶ Start does not write one. It is what the Strategist starts each assignment from, and every trading agent gets it as a prior

<img width="1005" height="698" alt="Screenshot 2026-09-30 at 11 05 51" src="https://github.com/user-attachments/assets/9f3b3f86-f70b-4835-99b8-bad9cd14e1ca" />

### 🎼 Candidates tab
- **Orchestra's candidates for today** — which of Orchestra's (ticker, model) pairs race today and why the rest sit out (bias, earnings, gap, first minutes, target as a share of the price). Provisional while Orchestra is the selected agent and it is not yet 09:34 ET, then the pick Orchestra made, kept for the rest of the day (see *Orchestra* under the Agent tab)

### 🔬 Technical Analysis tab
- Daily trend regime, intraday momentum, and broad-market risk environment (VIX level/trend/term structure, S&P 500 trend and drawdown), each summarized in plain language with a gauge chart, per symbol

### 🧱 Put/Call Walls tab
- Call Wall / Put Wall (open-interest-based resistance/support) and net dealer gamma regime, computed from a yfinance options chain on its own independent poll loop

### 🤖 Agent tab
- **LLM paper-trading agent** — runs when something it set up wakes it (an alert condition, an armed tactic executing, fresh news, or a check-in it chose with `wake_in_minutes`; there is no cycle timer), reads already-fetched data for every symbol in the basket (bars, quotes, volume stats, news, options walls, positions) via tool calls, and reasons about a trading regime and strategy, trading from one shared cash balance across the whole basket
- **Agent personalities** — Momentum, Breakout and VWAP Mean-Reversion, each with its own system prompt, decision playbook, and tool set (default: Momentum). One more stays wired but switched off, listed below:
  - *Momentum* — screens for gap + relative-volume + news catalyst, trades bull flags and VWAP reclaims
  - *Breakout* — waits for a volume-confirmed opening-range break, sizes via ATR-based `breakout_trade_geometry` targets requiring a minimum 2:1 reward/risk
  - *VWAP Mean-Reversion* — gates on an ADX-confirmed range (below 20), fades 2σ stretches from session VWAP back to the mean via `analyze_vwap_bands` + `vwap_reversion_geometry` (target VWAP, stop one σ beyond entry, minimum 1.5:1 reward/risk), preferring rejection candles at the bands; long-only, so it trims/exits into upside stretches rather than shorting
  - *Volume Signal Detective* — **currently disabled** (in `agent_prompts.DISABLED_PERSONALITIES`, so no picker offers it — app or SimLab — and the Strategist never activates it; prompt, tools and avatar stay wired for re-enabling). A structure-first session trader: spike-classified demand/supply lines from `analyze_volume_profile_2` are the primary read, cross-examined against session structure, participation, the approach into the level and the catalyst, with a 2:1 room-to-run gate before any size. `detect_regime_shift` is the counterweight — levels describe the past, and a level map alone keeps bidding demand into a tape that has already turned, so the trajectory read gates every plan the levels suggest. It stays wired rather than deleted because a personality key is also the identity of every run that used it: `data/simlab/experiments` holds finished Detective runs, and the label lookup falls back to the *default* for an unknown key, so deleting the entry would silently re-file those results under Momentum Trader
- **Strategist** (called Automatic until 2026-10-10; its stored key is still `automatic`) — a meta-agent that hands each ticker in the basket to the strategy above that fits it. It starts from the day's **pre-market briefing** (Pre-Market tab, written when asked for there; without one it works from the live tools alone): each ticker's catalyst, bias and confidence, shock-day flag and risks are its first guess at what kind of day that ticker is having, which it then tests against the live tools (daily trend, broad-market backdrop, intraday momentum, volume, VWAP/ADX range gate, opening range, order blocks, options walls, news) before calling `select_strategy` per ticker — where the two disagree, the live read wins. Before the bell it waits: the first assignments are made at the open, and a round whose briefing is still being written waits up to 5 minutes for it. The chosen strategy then trades normally. When it judges its edge has faded (e.g. a breakout agent in a dead range, a mean-reversion agent once a trend takes hold, a momentum agent after the move and volume dry up) it calls **`stand_down`** with reasoning instead of idling on an alert — waking the Strategist to re-assess those tickers and switch to a better-suited strategy. The Agent tab status line shows the currently active strategy and detected regime. (The Premarket Analyst, a one-shot agent that armed opening tactics before the bell, was removed on 2026-10-10: it duplicated the briefing's read and the Strategist's job.)
- **🍎 Apple Trader (rule-based, no LLM)** — the one personality with no model reasoning in the loop: once a minute it reads the minute bar that just closed and applies fixed rules built on a saved model, so the same tape always produces the same trades. Which model is a choice per run, and with it which rules: **HighLow** (the default), **HighLow2** and **HighLow3** forecast where the *whole session's* high and low will land, once, at **9:35**, from the history up to yesterday plus the first five 1-minute bars, and then ask the model nothing else all day — they drive the day-range rules below; **GoodMoments** forecasts at every bar and drives rules of its own (it buys when its edge — its probability of a +0.2 ADR rise before the close, less the clock-and-volatility model's — clears the entry, and sells at a take or a stop in ADRs; after a stop it pauses 15 minutes, and its **circuit breaker** raises the entry by 0.05 for every stop that session, `gm_stop_raise`, off with its box); **HighLow + GoodMoments** (AAPL and NVDA; removed from AMD and MU on 2026-12-25) is a hybrid: GoodMoments' rules, with HighLow's buy level as a second vote on every buy after 9:35; **HiLo Next** (AAPL, AMD and MU) is the other hybrid: HighLow's day-range rules, with **Next2h**'s entry in place of the momentum confirmation — a bar at the buy level is bought only while Next2h's forecast room up over the next two hours is at least `next2h_rr` × its room down, so nothing is bought after 13:59, its last forecast; its box *Buy on the Next2h entry alone* (`next2h_only`, off by default) skips the buy level, so it buys at market on any bar the entry passes on, but never at or above its sell level (Fast&Furious, a 30-minute momentum forecast with rules of its own, and the HighLow2 + GoodMoments hybrid were removed on 2026-12-20; the reports on everything removed are on SimLab's Custom analysis tab). Every model is **fitted per ticker** — HighLow on AAPL, INTC, MU, NVDA, AMGN, TMO and AMD (`Models/highlow15m_<TICKER>.joblib` plus its network checkpoints and metadata JSON; needs `torch`, `lightgbm`, `scikit-learn` and `joblib`; locations override with `APPLE_HIGHLOW_MODEL_<TICKER>`). TimeToChange3's day-range forecast, the model this agent was first written on, was removed on 2026-10-25, together with HighLow's BE, AVGO, QCOM, ORCL and META bundles; a stored SimLab run on one of them is refused rather than replayed on another model. Not selectable by the Strategist, which drives LLM prompts

  **GoodMoments5 (MU only)** is available in Apple Trader, Orchestra (`MU:goodmoments5`), SimLab and ML Lab. Choose **MU → GoodMoments5 model** on one-minute bars. After each completed minute, the model estimates the probability that a strictly later high reaches the close plus 0.15 ADR before the bell. ADR is the mean dollar range of the previous 14 regular sessions. The model uses only MU's clock and volatility, with 75 prior SIP sessions from `data/minute_tapes/` or Alpaca. The current session uses the selected tape, which can differ from the notebook's consolidated bars. The optional chart overlay shows probability and thresholds on the Momentum panel.

  The saved rule signals a single long per session at or above 78% and an exit at or below 74%. A signal from the 09:30 candle is known at 09:31 and can place an order at 09:32. The target is 0.15 ADR above the actual fill and the stop is 0.225 ADR below it. AgentStonks keeps its own sizing, risk controls, fees, market fills after completed bars and pre-close flatten, including on early closes. The notebook used standing protective orders and lost money in both held-out periods. Its results are not a forecast of trading returns.

  To install or refresh the MU export, run `../FinNotebooks/.venv/bin/python scripts/export_goodmoments5.py` from this directory using the trusted sibling GoodMoments5 project. The exporter checks the LightGBM trees against the saved probabilities before writing `../Models/goodmoments5_MU.json`. The app uses the JSON export and LightGBM for inference. Run `python -m pytest -q tests/test_goodmoments5.py -m parity` with the notebook data available to compare raw-bar forecasts and check the policy against the notebook's reference entry prices and exit bars.

  **HighLow3 (AAPL only)** uses the 09:34 close as its reference. At 09:35 ET it predicts the high with scaled median regression and the low with autoregressive ridge. Both estimates include the observed opening range. Apple Trader starts with the standard untuned distances of 0.75 and 0.10 below the predicted high, in units of the predicted range. The notebook's separate paper trading rule lost 9.71% after costs. Its performance does not describe Apple Trader's rules.

  Both AAPL and QQQ need all five 09:30–09:34 bars. Apple Trader supplies the AAPL opening from its own tape. QQQ comes from Alpaca automatically, using IEX until delayed SIP is available around 09:50 and SIP for past days. A later replay can therefore differ from the live forecast. Prior SIP sessions come from `data/minute_tapes/` (at least 127 for AAPL and five for QQQ). Alpaca credentials are needed to extend the cache. The December 22 fit accepts sessions after December 31, 2025 only.

  To export a new compatible fit, run `../FinNotebooks/.venv/bin/python scripts/export_highlow3.py` from this directory with the trusted HighLow3 project beside it in `../FinNotebooks/HighLow3`. The exporter checks both joblib files against the manifest and reproduces the held-out predictions before writing `../Models/highlow3_AAPL.json`. The app reads the JSON with NumPy and pandas.

  **Which instrument** is picked in the same panel, and the model constrains it: every rule here is a saved model's output, so the picker offers only the symbols the model was fitted on. A run trades that one symbol, which must be streamed. A missing model or dependency is reported instead of traded around.


  The rules are TimeToChange3 notebook 05's, with both levels adjustable. With **H** the predicted high and **A** the trailing 14-day average daily range in dollars, it **buys** when a bar's low reaches `H − buy × A` and **sells** when a bar's high reaches `H − sell × A`, re-arming as often as the day allows, with anything still open flattened before the close. The levels default per (model, instrument) pair to ML Lab's tuning picks (`config.APPLE_TRADER_TUNED_LEVELS`, or the pair's base configuration once one is set); the notebook itself specified 0.75/0.10, which an untuned pair falls back to. On top of that sits a **managed exit**, all of it measured from the fill and each part switchable off with 0: a **stop** that sells when a bar's low reaches `fill − stop × (buy − sell) × A` and ends new entries for the session — written as a share of the **predicted gain**, the gap between the two levels and the most a target exit can pay, so the default **0.5** risks $0.50 for every $1.00 the trade is playing for on every instrument. (In ADRs the same number would not travel: 0.20 ADR was a third of AAPL's 0.15-ADR target and a third of GOOGL's 0.60-ADR one at once. On TimeToChange3's notebook pairs it was written against, 0.5 of the gain came to 0.075 ADR on AAPL, 0.30 on GOOGL and 0.225 on INTC — a much tighter stop on AAPL than the 0.20 ADR it replaced, and a wider one on GOOGL. The form says what the fraction comes to for the pair currently set.) The two levels are both `reference − k × A` off the same number, so the gap between them never moves however the reference does — which is what lets a share of it be a fixed price once there is a fill. SimLab records written before this replay under the ADR distance they were run at and sign as `stop=E-0.2A` rather than being re-read into the new unit, which would be a different stop filed beside the original; a **momentum take** that, while the position is in profit short of the sell level, sells 70% once momentum is negative and not recovering (see the momentum confirmation below), and keeps the rest as a **runner** — but only when the sell level is still at least `hold × A` (0.30) above the fill, otherwise it sells everything; and a **breakeven** on that runner, sold if the price comes back to the fill. On top of that sits a **session circuit breaker**: once a trade has closed for no more than `min win × A` **per share** (0.10), the agent buys nothing else that day — a round trip that barely paid is evidence the setup was not there this session. It is judged over the whole position, so a momentum take and the runner it left count as one trade, and it catches what the stop does not: the trades that were not losses but were not worth the risk either, a runner sold back at the fill most of all. It has to be read against `buy − sell`, the most a target exit can net: at or above that, *every* completed trade stands the session down, which is a one-trade-a-day rule rather than a circuit breaker. So the threshold can be set per instrument (`config.APPLE_TRADER_MIN_WIN`; 0.10 on every one today), and the form warns if the two are ever set to disagree. An option under the breaker (*Only until the forecast is revised*, `breaker_until_revised`, off by default) makes it — and the stand-down after a take at or under the buy level — hold the entries only until the session trades through the predicted high or low and the forecast is revised, rather than for the rest of the day; a stop still ends the day either way. None of the exit or the breaker is in the notebook's numbers, and SimLab records from before them replay with them off. Both levels are also gated by a **momentum confirmation** over the last N bars (5): momentum is the average move per bar, `(close − close N bars ago) / N`, and its change the average bar-to-bar change of the 1-bar momentum, each *neutral* while under 0.1 × the ticker's mean absolute one-minute move over last week (measured once a day on ▶ Start; in SimLab from the stored week before each replayed day), else positive or negative. The buy level is bought only on positive momentum, or neutral momentum whose change is not negative (flat, or about to rise); the sell level is held while momentum is still positive and sold once it is not; short of it, in profit, negative momentum with a neutral or negative change takes the 70%. The stop, the breakeven and the flatten are never gated. Until momentum can be read — the first N + 2 bars, or before last week's mean move is known — nothing is bought or sold at the levels. It replaced the 15-bar negative-streak take and the no-buy-into-a-fall gate, which SimLab records from before replay as they were. It is a mean-reversion bet by construction: what the model forecasts well is the **width** of the day, not its direction, so the rule buys well below where the day is expected to top out and sells just under it, and on a day that never dips that far it does nothing.

  **Days off.** Some sessions are not traded at all — no forecast, no order: the first session after the symbol's earnings report, BLS **CPI** and **jobs-report** days, and **market** or **geopolitical shocks** known before the open. The forecasts are built for an ordinary day, and on these the news sets the range (HighLow2 was fitted with most of them left out). Every model sits them out by default, each switchable in the form's *Days off* (`skip_events`); the log says which day it is and why, the status line reads "sits today out", and the chart's buy/sell overlay draws nothing. The calendar is `agent_stonks/calendars/shock_days.csv` — HighLow2_5m's hand-curated one (only rows known before the open count) plus BLS's release dates to December 2026, which need extending as BLS publishes 2027's; earnings come from Yahoo's dates; and from here on a shock is flagged by the symbol's **pre-market briefing** (only when one was asked for in the Pre-Market tab; without it the calendar alone decides), whose verdict is kept per symbol and day under `data/event_days/` so a restart or a SimLab replay reads the same decision (a replay only those made before 09:35). A briefing still being written at 9:35 is waited for up to ten minutes. SimLab records from before the rule replay with no days off.

  **H is not quite fixed for the day.** The model runs once — its opening features are a fixed five-minute window, so it cannot be re-run — but a session that trades *through* the predicted high has already falsified it, and both levels hang off that number. What happens then is a setting with three choices. **Hold the 9:35 forecast** is the notebook's rule and what every stored record replays as. **Move to the extreme so far** replaces the breached side with the session's own high (or low) — the same claim the forecast's own 9:35 clip makes against the opening five minutes, carried through the day. **Brownian extension** goes past the extreme by `A × √(session left) ÷ 2`, the one-sided excursion a driftless walk whose volatility is implied by the ADR would still be expected to make (`E[range] = 2 × E[max]` over a session is what makes the constant a half): half an ADR with the whole day ahead, nothing at the bell. The default is per instrument: the Brownian extension on the heavily traded names (AAPL, AMD, INTC, MU, NVDA), the extreme so far on the thinner AMGN and TMO (`config.APPLE_TRADER_BREACH_UPDATE_BY_TICKER`), unless the pair's base configuration says otherwise. Only the breached side moves, only ever outward, and both levels are rebuilt from the new high the moment it moves — including for a position already open, whose target moves away from it. The choice is part of the Results signature unless it is off, so the three queue as three configurations; neither updating policy has been swept, and the buy/sell distances above were picked with the forecast held fixed all day.

  What the numbers are. On its 129-session test window HighLow misses each extreme by **$1.37** on AAPL (0.0050 in log units, 35% under TimeToChange3's 0.0077 on the same window) and $1.22 on INTC. Divided by a normal day's range that is **about 23% of one ADR** on AAPL, which is how the ML Models tab leads with it and the unit the levels are already written in; ML Lab's Drift tab takes the same ratio session by session, against each session's own ADR. That is a statement about the forecast, not about the trading rule: the default levels are tuning picks scored on the same few weeks they were picked on, with no costs — `config.APPLE_TRADER_TUNED_LEVELS` carries the table and how far each deserves trust.

  Two things the live path does differently from the notebook, both worth knowing before comparing results. The **fill**: the notebook rests limit orders and fills a touch *at* the level, while this ledger sends its buy only after the bar that touched it has closed. The buy is a limit order at the buy level (a paper/SimLab buy fills at the quote only if that is at or under the level; an Alpaca buy is a day limit order cancelled if unfilled after `ORDER_FILL_TIMEOUT_SEC`), so it never pays more than the level — but a bar that dipped and recovered buys nothing here, and the level stays armed for the next touch. Runs recorded before 2026-09-30 replay the old market order, which bought such a bar near its close, above the level. And the **minute tape's volume scale**: a SIP-opening bundle's opening-volume features (HighLow's `or_volume_rel` and `or_volume_z`) were fitted on consolidated volume, and Alpaca's IEX feed carries about 4% of it, which puts them outside anything the model saw in training. Live, the forecast no longer takes what it is given — the opening five minutes are sourced the way the bar history is, consolidated tape first (SIP, delayed SIP, yfinance) and **IEX only when none of them will serve the 09:30 window**, which in practice means only before ~09:50 on a free key. A consolidated tape is preferred even when the buffer already holds the right five minutes on the IEX scale. The caveat, when it appears, names the tape the forecast was actually built on rather than whichever Alpaca feed the sidebar is holding — so a Finnhub run (the default, consolidated) no longer carries an IEX warning it never earned. SimLab has no such fallback: a replay reads the tape its dataset was downloaded on, so download one on `yfinance` or `sip`, and the caveat now reports that feed instead of the live default.
- **🎼 Orchestra (rule-based, no LLM)** — Apple Trader's rules on several **(ticker, model) pairs** at once, from one cash balance: its own agent, with its own settings. AAPL on HighLow and AAPL on HighLow2 are two pairs, so a symbol with two models plays both. Every pair forecasts its own session at 9:35 and rests its own levels, under its own buy/sell distances and circuit breaker (a row each in the form, defaulting to the pairs ML Lab's tuning has picked levels for); everything else — size, ladder, momentum confirmation, breach rules, exits — is set once and shared. The first pair whose buy **fills** takes the position (a level touched, or a limit the price had already left, does not), and only it trades until that position is closed; a pair on the same symbol sees that symbol as flat meanwhile, so it never adopts a position that is not its own. Once the position is closed — at the target, by the take and its runner, or by the circuit breaker — the others may buy again; a breaker stand-down keeps only that pair out for the day. A stop-out stops the agent, as it does Apple Trader. Ties on one bar go to the pair listed first. Every pair's symbol must be streamed (the form offers to add the missing ones to the sidebar). The Portfolio tab shows a board of where each pair stands against its buy level, in its own level unit; log lines name the pair that wrote them; each symbol's chart draws the pair holding it, else the first pair on it; today's Orchestra (each pair's levels and memory, and who holds) is in the session file, so a restart follows the pair the ledger still holds. With one pair Orchestra is exactly an Apple Trader run, decision for decision. Not selectable by the Strategist

  **Picking the day's candidates at 09:34.** With the selection on (off by default since 2026-12-03), Orchestra first narrows its pairs once a session, at **09:34 ET** — four opening minutes in, one bar before the forecasts — and only the pairs it keeps race; the rest sit the day out and never forecast (`agent_stonks/candidates.py`). It reads what the morning knows: the pre-market briefing's bias and confidence, the earnings calendar, the previous close and the 14-session ADR, and the official open. A pair is left out for an earnings report between yesterday's close and today's, for a bearish briefing (with high confidence by default, or any), or for an open more than a set number of ADRs from the close (off by default); what is left is ranked by what a target exit pays as a share of the price — `(buy − sell)` ADRs over the price, the return on the cash when one pair holds it at a time — and the best *N* (3) race. A briefing not ready by 09:34 counts as none rather than as a reason to leave the pair out. The pick is logged, shown on the board ("sits out today — why") and saved with the session, so a restart the same day keeps it instead of picking again. The **Candidates tab** shows *Orchestra's candidates for today*: the pick as it would come out now while Orchestra is the selected agent (provisional until 09:34), then the one Orchestra made, with each pair's bias, earnings, gap, first minutes and target. Note what the ranking is: the target's share of the price moves little from day to day, so with today's tuned levels it keeps much the same pairs every morning, and the day-to-day choice comes from the three exclusions
- **🍐 Pear Trader (rule-based, no LLM)** — PerfectPair's **AMD–MU divergence** rule (`agent_stonks/pear_trader.py`, model `Code/Models/pearpair_AMD_MU.json` exported by `PerfectPair/scripts/export_app_model.py`). At every 15-minute close it scores how far the two stocks moved together, each 15-minute move in its own *typical-move* units (its mean |move| in that slot over the previous 20 sessions, SIP, smoothed over neighbouring slots): C = 2ab/(a²+b²+1). When C is under the fit period's 10th percentile it buys the **laggard** — the stock lower than the other implies through the fit's β (one position, 95% of cash, never short) — and sells it once C measured **since the divergence began** is back at the fit period's median (the *since-divergence* exit), after 12 intervals (3 h) without healing, or at the closing flatten. No buy after 15:45 and none at the close that healed the last one; half days are sat out. Fitted 2024–2025 (496 sessions); on 2026 it made 281 trades at +3.9 bps after 1 bp a side, t = 0.66 — a small edge, not a proven one. Both AMD and MU must be streamed (the form offers to add them); the typical moves come from Alpaca SIP minute history cached under `data/pear_trader/`. The form offers other percentiles and a different time limit, and says when the settings are no longer the tested rule. The Portfolio tab shows the last 15-minute reads; today's entry and reads are in the session file, so a restart continues the position. Not selectable by the Strategist
- **Tactics (standing conditional trade plans)** — instead of trading at the current price, the agent can arm one or more conditional actions via `set_tactics` (e.g. "buy 10 shares if last_price below X", "sell 20% of the position if last_price above Y and vix below Z"). A background executor evaluates armed tactics against every live tick and fires the first action whose conditions all hold, through the same decision-tracker path as a manual agent decision — then disarms the set and wakes the agent to reevaluate with the fill in hand. While a sell bracket is armed on an open long position (take-profit above, protective stop below the entry price), the executor also trails the stop up mechanically: when the price's high-water mark covers a fraction of the entry→target distance, the stop rises to cover the same fraction of its own distance to the target — the take-profit never moves, and the stop only ever ratchets up
- **Provider-agnostic** — works with Gemini, OpenAI, or Anthropic, via a unified chat-completions client
- **Smart wake-ups** — when it doesn't want to trade, the agent sets condition alerts on any continuously-updated value (price, bid/ask, spread, day high/low, volume, relative volume, short-window momentum, portfolio value) to wake early the moment one is crossed, and always wakes early on fresh news for any symbol in the basket regardless of any alerts set — there is no idle "do nothing" decision
- **Dynamic position management** — while holding a position the agent doesn't just sleep on a static stop/target bracket: it arms checkpoint alerts at intermediate favorable levels (e.g. +1R) and momentum-fade conditions, so it is woken mid-trade to ratchet the stop up (breakeven, then trailing under fresh structure) instead of letting a winner round-trip back to the original stop
- **Independent fill pricing** — decisions (buy/sell/alert) are handed to a separate decision tracker that fetches its own fill price, so the agent never picks the price its own trade is recorded at
- **Paper broker only** — no real orders are ever placed; each filled buy/sell costs a fixed simulated fee
- **HTML report export** — generates a self-contained HTML file with starting conditions, charts, and full decision/activity history
- **Daily accuracy scoring** — a per-session scorecard accumulates a deterministic grounding check (every number the model states in a decision must trace back to a number it was actually shown) plus tool errors and tactics-validation rejections; at most once per UTC day, and only once the day has accumulated an hour of agent runtime, these are aggregated into a scoring report and, when Langfuse is configured, registered there as a `daily-grounding` score; each finished session additionally registers a `session-profit-efficiency` score — the session's portfolio return divided by the maximum profit an oracle's best single round trip could have made on the session's symbols (buy the session minimum and sell the highest later price, or sell the session maximum having bought the lowest earlier price, whichever is larger)
- **Optional LLM observability** — when Langfuse credentials are set, each agent cycle is traced end-to-end (tool calls, token usage, latency) via `observability.py`; a no-op otherwise
- **Data-source logging** — every fetch (WebSocket stream, Alpaca REST, yfinance, WorldNews) logs which source served the data and which fallbacks were tried, de-duplicated so repeated identical outcomes don't flood the console

<img width="796" height="615" alt="Screenshot 2026-09-30 at 10 54 31" src="https://github.com/user-attachments/assets/f4cec5aa-53a9-4313-ac7d-7ded9d6c1467" />

### 💼 Portfolio tab
What the run started in the Agent tab is doing, on a tab of its own:
- **Equity curve & performance summary** — replays recorded decisions against streamed bars to reconstruct portfolio value over time
- **Cash, positions and decisions** — the ledger as it stands, with the **armed tactics** card (every standing conditional order, its reasoning and when it was armed) and, under Orchestra, the board of its pairs
- **Live agent log** — cycle starts, tool calls, analysis, decisions, news alerts, and errors, streamed as they happen

### 🎬 Dummy data — replay a past session

For demos: **Connection → Dummy data** plays a session that already happened through the main app as though it were live, one second per second.

- **▶ Start** (sidebar) downloads the day — the previous session by default — into SimLab's store, shows every tab as it stood at the start time (09:29 ET by default) and leaves the pre-market briefing to the Pre-Market tab's button, which loads the one written for that day before (`data/replay/briefings/`) or writes it as of 09:25 that morning.
- **▶ Start Agent** (Agent tab) sets the clock running and starts the agent, so the whole morning plays out as on a real day: the agent arms before the bell, the minute in progress forms on the chart, news arrives when it was published.
- The agent sees what a SimLab run of that day would show it: every live fetch an agent cycle makes is answered from the stored day, for the replay's threads only — a live session in another tab keeps the real clock and the real data.
- Orders only ever fill locally at the replayed price, whatever venue is picked; nothing of a replay is written to `data/sessions/`, the scoring journal or the days-off verdicts. No bid/ask or options chain is replayed. ⏹ Stop ends the replay; switching Dummy data off brings the live session back as it was.

### 🧪 SimLab — strategy testing suite (`sim_main.py`)
Tabs: **Agents, Insights, Custom analysis, Datasets, Simulate, Results**. Tuning the models and watching them for drift is [ML Lab](#-ml-lab--model-tuning-and-drift-ml_mainpy)'s, on the same datasets.

A separate app that replays the trading agents against **stored historical sessions** instead of the live tape — same prompts, same tools, same execution path (`run_agent_cycle`, `DecisionTracker`, `TacticsExecutor`), so a strategy tested here is exactly the strategy that trades live. Hours of "wait for the condition" collapse into minutes: between LLM cycles the engine fast-forwards bar by bar, firing armed tactics, condition alerts, and news wake-ups deterministically from the stored data.

- **Agents tab** — every personality with its avatar, an editable system prompt (saved overrides apply only to simulations; the live app keeps the built-in), and the agent's exact tool set, each tool runnable by hand against any stored moment (pick dataset + symbol + time, see the JSON the agent would see). Apple Trader has no prompt or tools to edit, so its card shows its rules plus the provenance and held-out metrics of the saved model behind them — one block per symbol the model was fitted on, since GOOGL's bundle is a different model from AAPL's rather than the same one on another tape.
- **Datasets tab** — the same tab as ML Lab's, over the same store: a dataset downloaded in either app is there in the other. Download named datasets (symbols + date range + **feed**): minute bars 04:00–20:00 ET, ~1.5y of daily history, per-day news, and SPY/VIX/VIX3M context, stored as gzip JSON under `data/simlab/store/` deduplicated per (feed, symbol, day) — overlapping datasets never re-download a day. **1-minute bars come from yfinance** (the default feed): consolidated-tape OHLCV across every venue, free, no Alpaca data subscription, and the same source the live volume tools read, so a simulated volume ratio is like-for-like with the live one. Two limits come with it — Yahoo serves 1-minute history for the **last 30 days only** (earlier days download empty), and it publishes no per-bar VWAP, so yfinance bars carry no `vw` and the VWAP note/line is absent on those runs; extended-hours minutes carry real prices but are reported at zero volume. Alpaca's `iex` and `sip` remain selectable — for a window older than 30 days, or to re-run a dataset already downloaded on them. The feed is part of the data, not a download setting: `iex` is one venue (~4% of consolidated volume on a large cap), so its bars carry different closes, far smaller volumes and occasionally an extra or missing minute, and any agent whose rules are thresholds over those bars can trade a different day on each tape. The same day on two feeds is stored twice, deliberately, and every run record states the tape it read
- **Simulate tab** — pick agent + dataset + day(s) + provider/model and run: a pinned simulated clock (`agent_stonks/clock.py`) drives real agent cycles at historical moments, `SimBroker` fills at the stored tape price, and live fetches are rerouted to the dataset (`simlab/patches.py`). Results: equity curve, per-symbol candlesticks with trade markers, the full decision ledger and agent log, an **oracle ceiling** (best single round trip available on the tape) with profit efficiency against it, and an **LLM judge** that grades every entry on the information available at entry time (outcome shown only to calibrate) plus an overall strategy-adherence review. Runs persist under `data/simlab/runs/`; with Langfuse configured, cycles are traced and run scores (`sim-return-pct`, `sim-profit-efficiency`, `sim-judge-overall`) are registered there
- **Insights tab** — the whole run store at a glance: three cards for the best (or, with the same control flipped, the **worst**) single runs under the filters, ranked on return or on profit efficiency with the other always shown beside it, over a breakdown table and bar charts by agent, ML model, instrument or dataset. The worst end is worth the same glance as the best — a configuration that loses reliably is as much a finding as one that wins, and it is the end nobody scrolls a table to find. Each card **opens its run in the Results tab**, clearing the filters there on the way so the run is actually reachable: Results keeps its own filter set, and a run Insights can see may be one Results has filtered out, whose picker would then quietly open a different run.

  Two consequences of making that possible, both worth knowing. The tab bar is a **stateful widget** now, which is what lets a card switch tabs at all — a plain `st.tabs` accepts the session-state write and the frontend ignores it. That in turn makes the tabs **lazy**: only the open tab's body runs, so opening SimLab no longer parses every stored run before drawing the first tab. And because a scheduler that only ticks while one tab is open is a queue that stalls the moment you go and read a result, the **experiment pipeline moved above the tab bar** — it is the app's queue, not the Simulate tab's, and experiments run whatever is on screen.

- **Apple Trader in SimLab** — the rule-based agent replays on the same engine, the same tape and the same ledger, but on its own day loop: it reads *every* closed bar of the session instead of sleeping on armed conditions, so there is nothing to fast-forward past. It needs no LLM, so it is queued once per dataset rather than once per LLM model, and its **rule set stands in for a model name** — moving either day-range level, what they are measured below, the intraday update, the circuit breaker, the size or the instrument is a new configuration to test, not a repeat of one already run. **It is never scored by the LLM judge**: the judge grades an agent's stated reasoning against the tape it cited, and this one states none of its own, so profit, profit efficiency and the oracle ceiling are its whole scorecard. It requires the symbol its configuration names in the dataset — checked before anything is queued, and part of the signature, so the same levels over AAPL and over GOOGL are two configurations to compare rather than one averaged row. It reads the dataset's stored **daily** history too (a 252-day window, well inside the 420 days a dataset stores), plus the simulated day's official opening print — the one field of that day's stored daily bar exposed during the run, since the 9:30 auction is fixed before the forecast is made

- **Continuous multi-day price charts** — a run covering several days spends two thirds of its time axis on nights and weekends, which a time axis draws as blank space. Those stretches are removed from the axis instead (computed from the bars themselves, so a weekend, a holiday or a half-day is just one longer gap and needs no special case; an intraday hole where nobody traded is left alone, since collapsing it would make the axis lie about how long a move took), and the day boundary they used to provide is put back as a rule at **09:30** and **16:00** ET, the open labelled with its date. Extended-hours bars then read as what they are: the stretch outside the rules. A session the bars never reach — a run that stopped in the pre-market — is given no opening bell it never saw
- **Model predictions over a replayed day** — the per-symbol chart in Results carries the same *Model predictions* picker as the live chart, and the same overlays, drawn over the tape that actually happened. Offered on **every** run, not only the ones a model drove: what a model would have said about a session is as worth seeing on an LLM agent's day as on Apple Trader's, and nothing here reads the run's own decisions. Each day is scored from the state of the world at its 09:31 — completed daily bars strictly before it, plus that day's stored opening print — so a replay shows the forecast that was makeable that morning rather than one built off the outcome. On a multi-day run each session's levels are drawn over that session only

- **Orchestra in SimLab** — replays as its own rule agent, one setup per Orchestra (no sweep). A dataset must carry every pair's symbol, its oracle ceiling is the best round trip on any of them, and Results files it under "several" instruments and under all the models its pairs ran on. Orchestra with one pair replays exactly as Apple Trader. Its **09:34 selection replays from the cached briefings** (`simlab/session_context.py`, the same cache ML Lab's session-by-session chart reads, written as of 09:25 each day): the setup picks which provider/model's briefings to read, says how many of the ones its datasets and days need are cached, and offers to brief the missing ones — an LLM call per symbol and day, made only on that click. A replay never writes a briefing, since an LLM's answer is not reproducible; a day without one is picked without its bias. Each symbol's earnings calendar is fetched once and kept beside them. The selection rules are part of the signature (`,select=3,earn,bear=high,brief=gemini/gemini-3.5-flash`); a record from before they existed raced every pair and replays so
- **Pear Trader in SimLab** — replays as its own rule agent with the live form's settings (no sweep); a dataset must carry AMD and MU. Its typical moves are read from Alpaca SIP history before each replayed day (the env's Alpaca keys), and Results files its runs under "several" instruments and the model *PerfectPair AMD–MU*.
- **Several setups of one rule agent per batch** — an LLM agent varies over models; a rule agent has no model, so its **setups** take that place. Add Apple Trader as many times as there are configurations to compare and each is queued against every selected dataset, so a threshold sweep, two instruments or one rule switched on and off is a single batch rather than several trips through the tab. Each setup is its own editor; the newest stays open and the rest collapse to their **signature**, which is the string Results groups runs by, so a glance answers whether they are really different configurations. Two setups that sign the same are queued **once** and the page says so — that signature is the run record's identity everywhere downstream, so running both would produce two runs shown as one row. Note that not every field is in it (the closing flatten is not), so setups can differ on screen and still be one configuration

- **Sweeping settings inside one Apple Trader setup** — a setup is one configuration until you tell it to vary something. **Vary these settings** takes any of the ten that matter — the two levels, what they hang off, the breach policy, the stop, the momentum take and its runner, the session circuit breaker, the size — and multiplies the setup out into one experiment per combination, each queued against every selected dataset and each its own row in Results. A **number** gets the same from/to/step ML Lab's Tuning tab uses, so a range means the same thing in both places; a **rule** gets a multiselect of its options, since "hold the forecast, move to the extreme, or extend it" is a set and not an interval. Each axis says how many values it came to and what the base setup holds, which is the one thing worth knowing while building a grid.

  Three things a grid does that a single setup cannot, all reported rather than absorbed. A cell can be **refused** — a buy distance under the sell distance is not a strategy, and the reason is printed rather than the row quietly vanishing. Cells can **collapse**: vary the take fraction with the momentum take switched off and the signature cannot tell them apart, so they are queued once and the page says how many merged. And a grid can be far bigger than anyone meant, so a setup is capped at **64 configurations** — over that it is queued as its base configuration alone until the grid is narrowed, because each one is a worker process, a run record and a Results row, not a cell in a heatmap. The count next to the Run button counts configurations, so the multiplication on screen is the number of experiments you are about to queue.

  This is ML Lab's Tuning grid without its pick: there the point is a heatmap over two numeric axes and one cell chosen on a tuning dataset and re-tested on another, here it is a handful of named configurations replayed side by side and compared in Results. Both describe a grid the same way and share one table of what may be varied, so a range that is legal in one is legal in the other. `flatten_before_close_min` is tunable and deliberately **not** sweepable here — Results identifies a configuration by its signature and the flatten is not in it, so varying it would queue several runs that show up as one row.

```bash
streamlit run sim_main.py
```

### 🧠 ML Lab — model tuning and drift (`ml_main.py`)
A separate app for the models the agents trade on: which settings each should run, what its current configuration has made lately, and whether it is still as accurate as when it was trained. Tabs: **Insights, Models, Tuning, Drift, Datasets**. It replays through SimLab's engine and shares SimLab's datasets, both kept under `data/simlab/`; both apps can be open at once. What it sets — a pair's current configuration, Orchestra's default pairs — is what the live app and SimLab then open on.

- **Insights tab** — the models in their *current configurations* ("Set as current configuration") side by side, session by session; Orchestra offers its buys in the same order. It reads only replays of exactly that configuration: a tuning job's, or ones made from the tab's **Replay** button (`ml_lab/base_replays.py`) where no job has one — after a rule is switched on in every configuration, say. The Tuning tab's **Sweep missing datasets** replays those configurations too: a job having a dataset does not mean its pair's current configuration was replayed on it. Until they are made the pair is left out of the numbers; another configuration's never stand in for it
- **Models tab** — every saved model with what it predicts, what it was fitted on and its held-out metrics: the same page as the live app's ML Models tab
- **Tuning tab** — a parameter grid for Apple Trader, after TimeToChange3 notebook 05's profit heatmap. Pick **one or two parameters** to sweep (the day-range buy/sell distances, the stop, the negative-momentum look-back and streak and the share it takes, the runner threshold, the session circuit breaker, the size or the flatten window) with a from/to/step each; everything else comes from a base configuration edited with the same form as SimLab's Simulate. Pick a **tuning dataset** and a **test dataset**: the grid is swept on the first, one cell is chosen there — the highest, or the middle of the best 3×3 plateau as `sweep_levels.py` chose the shipped levels, among cells that traded on enough of the days — and that pick is replayed on the second next to the untuned base configuration, with a verdict on whether its profit held up. Optionally the whole grid is swept on the test dataset too, which shows whether the profitable region itself moved. Every cell is a real replay through the same engine and trader as SimLab's Simulate — market fills, managed exit, flatten — so a cell's number is what that configuration would show in a Simulate run (lower than the notebook's limit-fill heatmap). Combinations the configuration refuses (a sell distance at or above the buy distance) are left as holes, datasets sharing sessions are flagged as not out of sample, and sessions the model could not forecast are named. A grid is rarely a blank sheet, so before anything is queued the form fills in every cell a **stored simulation run already answers** and leaves the rest transparent — an empty square means "not tried", never "tried and flat". A cell *is* a Simulate run of that configuration, so a stored run stands in for one when it matches the base in every setting the grid does not sweep, and shares the sessions, the tape and the starting cash; those cells are seeded into the job and the worker only replays the holes, with each cell's origin shown in the combinations table. A run is only reused while it is still *current*: modification times say whether anything it read — the dataset's bars and news, the symbol's daily history, the market indicators, the model bundle — has changed since it was saved, because the daily history is a rolling store shared by every dataset and refreshing it moves the day-range forecast, and so both levels and every fill. It cannot see a change in code, so reworking the trader's rules wants the affected runs deleted or **Reuse stored runs** switched off. A job runs in a detached worker (`python -m ml_lab.tuning <id>`) that fans the remaining cells out over a process pool; the tab shows its progress, can stop it (keeping the cells already swept), and stores results under `data/simlab/tuning/`.

<img width="632" height="444" alt="Screenshot 2026-09-30 at 11 10 22" src="https://github.com/user-attachments/assets/9dfe39b7-417e-4398-b4e0-37777cfd467e" />


  **Spread and slippage.** Replays fill at the bar's closing price and pay only Alpaca's fees (about 0.1 bp of what is traded). The **Spread and slippage (bp per side)** setting under *Tuning results* takes the rest out of the stored results: that many basis points of every buy and every sell, worked out from each session's buys, round trips and position size (within about 1% of what the replays traded, on the AAPL jobs it was checked on). Profits, returns, Sharpe ratios, heatmaps, best options and the jobs' names are all read after it, and nothing is replayed. The trades stay the same and win rates stay as replayed. It starts at 1 bp, an assumption rather than a measured spread; 0 shows the results as replayed, which is what Insights and SimLab show

  Each job in the picker is named by its instrument, its best profit a session and best Sharpe ratio, its model (in the colour Insights draws it in) and the parameters it sweeps. Where an instrument and model have **several jobs**, which mostly sweep the same parameters, the oldest is the *original job* and each other one is named instead by what it does differently from it — "Sells at forming zone", say. A language model writes that line from the settings that differ (`ml_lab/job_descriptions.py`), once per job, with the first of `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `GEMINI_API_KEY` that is set; without a key the job is named by the first setting that differs

  **Sweep missing datasets** brings a new week to everything at once, one job after another. Its **What to sweep** dropdown says how much of it: the *current configuration* of each pair (one replay a dataset, what Insights reads), the *current configuration neighborhood* (that and the combinations one step away on every tuned parameter, on each job whose grid has it), or the *whole grid* of every job. A job keeps a week swept only around the current configuration beside its own datasets, so its heatmap still reads whole; a switch on its results counts such a week, over the combinations swept on it alone. Sweeping the whole grid on it later replays only the rest

  The job picker also offers **grids nobody submitted**, assembled out of the run store alone: stored runs that agree on everything except one or two tunable fields, over the same sessions, tape and starting cash, are a tuning job that was run without ever being asked for — a Simulate sweep of the two levels, or an afternoon of setups queued to compare a stop. Every axis must take at least two values and a grid needs at least three runs; where the values sit on a regular step that step is the axis, so a sweep missing one reads as a hole rather than as a shorter sweep; and a grid whose runs all sit inside a denser one is dropped, so a full two-axis sweep is not also offered as each of its rows. These are **incomplete by construction** — no test dataset, the base marked on the grid is simply the most recent of the runs, the pick is the highest cell with no minimum share of days traded — and they say so. The one action they offer is to finish one: that submits a real job over the same grid, which reuses every cell already on screen and replays only the blanks. The rule replay was made several times faster to afford this — the market's daily-bar and day-volume reads bisect a per-day index instead of rescanning the tape every minute, and the rule agents' minute frame is sliced from one frame per replayed day — each pinned against the code it replaced

- **Drift tab** — how a saved model's accuracy has moved since it was trained. Pick a model (day-range forecast, intraday volatility, open price profile), a tape and an instrument, and every stored session is scored the way a live run would have seen it — daily bars strictly before the day, its opening print and minutes — against what the day then did: the day-range model by the error of its predicted high and low (and their bias), intraday volatility by the error of its log day-range forecast and how closely each session follows the time-of-day curve, the profile model by the earth mover's distance to the realised volume profile and the share of volume inside its predicted outer quantiles. The metric is plotted **by day or by week**, beside the model's own reported number where one exists (the held-out test MAE, the walk-forward EMD, a nominal band coverage), with each **training cutoff read from the model's saved metadata** drawn as a line and the stretch inside the training data shaded — the day-range model has two (daily models through the start of the minute data, the opening ridge through its held-out day), so its drift is read to the right of the second. Cards compare the mean inside the training data with the mean after the last cutoff. Scoring loads the model, so it runs on request and is cached until the store changes

<img width="1010" height="444" alt="Screenshot 2026-09-30 at 11 12 13" src="https://github.com/user-attachments/assets/3408ff69-0809-4e5f-9d66-e15047f4e9ad" />

- **Datasets tab** — the same tab as SimLab's, over the same store

```bash
streamlit run ml_main.py --server.port 8502
```

## Quickstart

```bash
cp .env.example .env        # fill in your Alpaca credentials (and FINNHUB_API_KEY for the default live source)
pip install -r requirements.txt
python run_app.py           # live dashboard, restarted automatically if it crashes or hangs
streamlit run sim_main.py   # SimLab strategy testing
streamlit run ml_main.py    # ML Lab model tuning and drift
```

Open http://localhost:8501. (`streamlit run main.py` still works; it just has nobody watching it.)

## Starting at the session's start

**⏰ Start at session start**, between ▶ Start and ⏹ Stop in the sidebar, starts the live stream **5 minutes before the next 09:30 ET open** (09:25 ET; weekends and NYSE holidays skipped), on the symbols and connection on screen when it is pressed. **▶ Start Agent** pressed while the stream is planned does not start anything there and then: the agent starts **2 minutes before the open** (09:28 ET), on the settings on screen when it was pressed. The sidebar shows both. A setup that cannot start is refused at the click.

- ⏹ Stop cancels both, ⏹ Stop Agent only the agent; so do *Sell everything and stop* and a stop email. ▶ Start starts the stream now instead, and an agent already planned keeps its time.
- It runs in the app (`agent_stonks/session_start.py`), not in the browser tab, which may be closed. **The computer has to be awake**: one that slept through 09:25 starts both when it wakes, unless the session has closed by then.
- A start that fails is tried again every 30 s until the close, and the agent waits for the stream.
- The plan is in `data/session_start.json`, without the API keys, so a restart of the app goes on with it once a tab is open — unless **Resume automatically after a restart** is unticked.

## Recovery from crashes and dropped connections

The live app used to need a manual restart after a "Connection error". Four layers now handle it without one:

- **A dropped connection.** A browser that loses the app for more than Streamlit's 2-minute grace (laptop sleep, a frozen background tab, a network change), or a page reload, comes back as a *new* session. That session now **takes over** the session that kept running without it — same stream, same agent, nothing restarted — instead of opening a stopped copy beside it while the old agent traded out of sight. A banner says so. A second tab opened beside a live one still gets a state of its own.
- **A crash or a hang.** `python run_app.py` (any `streamlit` option passes through, e.g. `--server.port 8533`; `python run_app.py sim_main.py` for SimLab, `ml_main.py` for ML Lab) runs the app under a supervisor. It restarts the app when the process exits, and when it stops answering `/_stcore/health` for six checks in a row (about 1½ minutes). Before killing a hung app it asks it for every thread's stack (SIGUSR1), so the log shows where it was stuck. Restarts back off from 2 s to 60 s and stop after 5 within 15 minutes, with a macOS notification. Everything the app prints is also written to `data/logs/main.log` (rotated at 10 MB, 5 kept).
- **What was running starts again.** While the live stream or the agent runs, today's `data/sessions/<date>.json` also records how they were started. After a restart, the open browser tab reconnects by itself, and the first session restores the day and **starts them again**: the stream on the same symbols and connection, and the agent on the same venue, continuing today's ledger. Apple Trader takes back its open position and stand-down. Anything stopped on purpose (⏹ Stop, ⏹ Stop Agent, a stop-out) stays stopped. If the stream can't start yet, it is retried every 30 s. Untick **Resume automatically after a restart** in the Agent tab to turn this off. Credentials come from the environment, since sidebar-typed keys are not kept.
- **A page that dies under a healthy server.** Streamlit's frontend can stop for good on its own — on 2026-10-02 with *"Failed to process a Websocket message. Error: Cached ForwardMsg MISS"* — while the server, the stream and the agent all run on unseen. Nothing reconnects it, and the supervisor can't see it, since the server is still answering. The cause of that one is gone: `.streamlit/config.toml` turns off Streamlit's message cache (`global.minCachedMessageSize`). The browser drops cached elements whenever any run finishes, so with a dozen auto-refreshing panels the server would sometimes point at one it had just dropped. For anything else that kills the page, the page now watches itself (`agent_stonks/page_watchdog.py`). It **reloads the tab** when Streamlit's connection badge has shown *Connecting*/*Error* for 20 s, or when no heartbeat has come for 90 s (5 min while a run is in progress, 3 min in a background tab). It does this only once `/_stcore/health` has answered for 10 s, since a server that is down is the supervisor's job. Reloads back off from 1 to 10 minutes and never give up. The reloaded page takes over the running session like any reconnect, and the banner and `data/logs/main.log` say why it reloaded.

Two smaller safety nets: the 5-minute reaper of abandoned sessions no longer stops the streams under an agent that is still trading (it used to leave a headless agent holding a position on a frozen tape, its stop unable to fire), and an error in one tab — a data source refusing a connection, say — is shown in that tab instead of ending the page there and leaving every tab after it, the Agent tab included, undrawn.

The supervisor only helps while the app is reachable from a browser tab: agents run inside a page's session, so a restart resumes them when the tab reconnects. Leave the tab open.

## Docker

```bash
docker build -t agent_stonks .
docker run -p 8501:8501 --env-file .env agentstonks
```

## Configuration

| Env var | Description |
|---|---|
| `ALPACA_API_KEY` | Alpaca API key ID |
| `ALPACA_SECRET` | Alpaca secret key |
| `ALPACA_PAPER_API_KEY` / `ALPACA_PAPER_SECRET` | (optional) Alpaca **paper** trading keys. Orders default to the paper account; if `ALPACA_API_KEY` is already a paper key these are unnecessary — paper falls back to it |
| `ALPACA_ENABLE_LIVE_TRADING` | Set truthy to make **live** trading selectable at all. Off by default, and set outside the app, so no run can arm itself |
| `ALPACA_LIVE_API_KEY` / `ALPACA_LIVE_SECRET` | (optional) Alpaca **live** trading keys — real money. Never inherited from the data or paper variables |
| `IBKR_HOST` | (optional) where TWS / IB Gateway runs for the **IBKR paper** / **IBKR LIVE** venues — defaults to `127.0.0.1`. Needs `ib_async` installed |
| `IBKR_PAPER_PORT` / `IBKR_LIVE_PORT` | (optional) the gateway's API port — default: IB Gateway's then TWS's (paper `4002`, `7497`; live `4001`, `7496`) |
| `IBKR_CLIENT_ID` | (optional) the API client id the app connects as — defaults to `101`; the next few are tried when it is in use |
| `IBKR_PAPER_ACCOUNT` / `IBKR_LIVE_ACCOUNT` | (optional) the account to trade, needed only when the login manages several |
| `IBKR_ENABLE_LIVE_TRADING` | Set truthy to make **IBKR live** trading selectable. Separate from Alpaca's flag: arming one broker's live account never arms the other's |
| `FINNHUB_API_KEY` | Finnhub API key — powers the default live data source (trades → locally built candles). Without it the app streams bars from Alpaca instead |
| `GEMINI_API_KEY` | (optional) Gemini key — for LLM news scoring and/or the trading agent |
| `OPENAI_API_KEY` | (optional) OpenAI key — for LLM news scoring and/or the trading agent |
| `ANTHROPIC_API_KEY` | (optional) Anthropic key — for LLM news scoring and/or the trading agent |
| `WORLD_NEWS_API_KEY` | (optional) WorldNews API key, used as a fallback news source |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | (optional) Langfuse keys — enables agent cycle tracing; no-op if unset |
| `LANGFUSE_HOST` | (optional) Langfuse host — Langfuse Cloud is used if unset |
| `SMTP_USER` / `SMTP_PASSWORD` | (optional) mail account the Notifications tab's emails are sent from — for Gmail, the address and an app password |
| `SMTP_HOST` / `SMTP_PORT` / `SMTP_FROM` | (optional) default to `smtp.gmail.com`, `587` (STARTTLS; `465` uses SSL) and `SMTP_USER` |
| `OPEN_PROFILE_MODEL` | (optional) path to the LevelsML density-model pack — defaults to `../Models/open_profile_lgbm.json.gz` |
| `APPLE_HIGHLOW_MODEL` | (optional) path to the **AAPL** HighLow bundle Apple Trader runs on by default — defaults to `../Models/highlow15m_AAPL.joblib`; the network checkpoints and the metadata JSON are read from beside it under the same stem. It names one file, so it stands in for AAPL's bundle only |
| `APPLE_HIGHLOW_MODEL_<TICKER>` | (optional) path to another ticker's HighLow bundle (e.g. `APPLE_HIGHLOW_MODEL_INTC`) — defaults to `../Models/highlow15m_<TICKER>.joblib`, one bundle per symbol the model was fitted on |
| `APPLE_GOODMOMENTS5_MODEL_MU` | Optional GoodMoments5 file path. Takes precedence over `APPLE_GOODMOMENTS5_MODEL` and `../Models/goodmoments5_MU.json`. |
| `APPLE_HIGHLOW3_MODEL_AAPL` | Optional HighLow3 pack path. Takes precedence over `APPLE_HIGHLOW3_MODEL` and the default `../Models/highlow3_AAPL.json`. |

Credentials can also be entered directly in the sidebar (Alpaca) or the Agent tab (LLM provider); env vars are used as fallback. At least one LLM provider key is required to use the Agent tab or LLM news impact scoring.

### Reading the Portfolio tab

On an Alpaca or IBKR account, the app refreshes equity, cash, positions and open P&L together. A negative cash balance appears as reported by the broker. The account read time shows when the app last received the figures. If a refresh fails, the tab marks the last successful reading as stale. The value chart uses account readings only.

**Pending orders** lists the selected account's open buys and sells, including orders entered outside the app. Each row shows the filled and remaining quantities, status, limit, cash reserved and broker identifiers. **Reserved for buys** uses the remaining quantity at each limit plus estimated fees. Pending sales release no cash.

**Available for new buys** is the app's cash-only budget at the time of the read. It uses the same calculation as order execution, including recent fills awaiting a balance update, spendable USD cash, fees and broker buying power. A new order must cover its own fees within that amount. A dash means a figure could not be verified. If an order's cost or final status is unknown, the tab explains why new buys are paused.

Alpaca provides account totals and individual positions separately. If prices move between those reads, the tab shows the difference. For IBKR, the table covers USD stocks while net liquidation covers the full account.

Closed P&L, fees and trade counts use fills recorded by the app. Orders can fill after the app stops waiting. If the app lacks a purchase cost for some shares sold, it leaves closed P&L and dependent totals blank.

### Cash-only buys on Alpaca and IBKR

Before each paper or live buy, the app reads the broker's cash, positions and working orders. It reserves the remaining quantity of each working buy at its limit, allows for fees and rounds the affordable quantity down to whole shares. Buying power can further reduce the order. A pending sale adds no cash. An open buy for the same ticker blocks another entry. Missing account data, an incomplete order list or a buy with no verifiable maximum cost blocks new buys.

Every buy uses a DAY limit at the strategy's limit or, if none was specified, the latest quote rounded down to a cent. A rising price can leave it unfilled. Alpaca paper reserves no fees. Alpaca live uses the configured CAT rate rounded up to cents. IBKR reserves the larger of $1 and $0.005 per share, plus $0.01 per share for other charges. This allowance is an estimate. The app cannot lock out activity in another trading platform between the account check and submission.

After `ORDER_FILL_TIMEOUT_SEC` the app asks the venue to cancel the unfilled quantity. If submission or cancellation is uncertain, the decision includes the original order reference. Before any further buy the app checks that reference. A missing response or an empty open-order list leaves buys blocked. A confirmed zero-fill cancellation allows a new attempt. After a late fill, the app blocks repeat buys of that ticker until it observes the position increase and return to its previous size or lower. Sells remain available.

Keep `data/order_state/` persistent and shared by all instances trading the account. It stores the order reference before submission and tracks fills while cash updates lag. If the broker can no longer return an order's final status, review the reference and fills with the broker before clearing any reservation. When upgrading a running agent, check its account and settings and use **Refresh Agent** to load the new order code.

### Trading at Interactive Brokers

The sidebar's **Order execution** offers **IBKR paper** and **IBKR LIVE** beside Alpaca's. Orders go through the TWS API, so TWS or IB Gateway has to be running on `IBKR_HOST`, logged in, with *Configure → API → Settings → Enable ActiveX and Socket Clients* on and *Read-Only API* off. There are no keys: whatever account the gateway is logged in to is the account traded. Market data still comes from Alpaca / Finnhub.

- **Paper or live is checked, not assumed.** ▶ Start connects, reads the account id the gateway reports, and refuses — falling back to local simulation, like every other misconfiguration — when it is not the kind picked: paper ids start with `D` (`DU…`), live ones do not. Live also needs `IBKR_ENABLE_LIVE_TRADING`.
- **Dollars.** The dashboard converts account totals using the account's own USD exchange rate. The buy budget also checks USD cash and settled cash when reported. A non-USD account needs a USD cash figure to buy US shares. Only US-dollar stock positions reach the ledger.
- **Cash between pushes.** TWS sends account values at most every three minutes, positions at once. The app's own fills (and their commissions) are applied to the reported cash until TWS's cash changes, so a buy is not sized on money the last buy spent.
- **Orders** are DAY orders for whole shares, tagged `agentstonks-…` in `orderRef`. Buys always have a limit. Sells may be market or limit orders. The app leaves working market sells with the broker and requests cancellation for orders held on validation warnings.
- **Commission.** IBKR's commission report for each fill is recorded as the fill's Fee. It is already out of the account's cash, so it is not charged again. The Portfolio tab's Trading costs still shows Alpaca's estimate, for comparison.
- **Connections.** The app reuses its trading connection across Streamlit reloads. A restored session can also read the portfolio over a separate read-only connection without starting the agent or recovering orders.

> **Note:** Free Alpaca accounts stream the IEX feed only, and only during US market hours (9:30–16:00 ET). They *do* get the consolidated SIP tape over REST outside a trailing 15-minute window, which is what the history/backfill source uses by default — IEX's ~4% share of consolidated volume makes it a poor match for a consolidated live stream.

## Project layout

```
agent_stonks/
  config.py     — constants, color palette, agent timing/cost settings
  state.py      — shared mutable AppState (per-symbol SymbolState: bars, trades, news, position;
                  agent log, WebSocket handles, shared paper cash balance)
  market_hours.py — US regular-session clock (09:30-16:00 ET, Mon-Fri), used to hold the
                  Strategist for the opening bell
  rest.py       — Alpaca market-data REST helpers (fetch_bars, fetch_trades, fetch_daily_bars, fetch_news)
  trading_rest.py — Alpaca *Trading* API (accounts, positions, orders) — a different host and a
                  different key pair per venue; the only module that can move money
  ibkr_trading.py — Interactive Brokers through the TWS API (ib_async): one connection per
                  gateway on its own event-loop thread, account values in USD, positions,
                  orders, and the cash reconciliation between TWS's 3-minute pushes
  trading_mode.py — picks the venue for a run (local / Alpaca paper / Alpaca live / IBKR paper /
                  IBKR live) and refuses toward simulation on every misconfiguration; each live
                  account needs its own env flag (ALPACA_ENABLE_LIVE_TRADING,
                  IBKR_ENABLE_LIVE_TRADING), set outside the app, and an IBKR login must be the
                  kind of account picked (paper ids start with D)
  broker.py     — the Broker abstraction: PaperBroker (invented fills), SimBroker (stored tape),
                  AlpacaBroker / IbkrBroker (real orders, real rejections, account is the source
                  of truth)
  stream.py     — Alpaca's WebSocket streaming threads (bars/trades/quotes, news), plus the REST
                  safety nets every source shares: the stream-down fallback poll, the periodic
                  bar backfill, and the quote poll the Finnhub source runs on
  finnhub_stream.py — the default live source: Finnhub's trade tape aggregated into candles locally
                  (CandleBuilder), with a timer that closes each bar on the clock rather than on
                  the next trade
  stream_common.py — what both live sources do once a tick lands: alert/tactics sweep, bar-close
                  publication, volume-alert latch, timestamp bucketing and bar de-duplication
  bar_history.py — the one place that decides where REST bars come from, shared by the initial
                  load, the timeframe reload, the backfill and the stream-down fallback poll so
                  one buffer never mixes feeds whose volumes differ by 26x; probes the key's SIP
                  tier (real-time / 15min-delayed / none) and degrades consolidated-first
  datalog.py    — de-duplicated console logging of which data source served each fetch
                  (WebSocket, Alpaca REST, yfinance, WorldNews) and which fallbacks were tried
  historical.py — yfinance-based historical prices, dividends, earnings dates, static analysis
  technical_analysis.py — trend/intraday/market-regime reads, volume & consolidation analysis,
                  opening-range breakout geometry, VWAP std-dev bands + ADX + reversion geometry,
                  put/call wall + gamma exposure analysis, daily order blocks (read by the
                  Strategist) and the fair-value-gap detector behind the chart's FVG overlay
  options.py    — yfinance options chain fetching (open interest, Black-Scholes gamma per strike)
  charts.py     — Plotly chart builders (candlestick + volume profile, gamma, analysis gauges,
                  performance), the model-overlay renderer, and the multi-day session
                  helpers (rangebreaks collapsing off-session time, 09:30/16:00 boundary rules)
  profile_model.py — ML predicted price profile: loads the LevelsML density-model pack
                  (../Models/open_profile_lgbm.json.gz), rebuilds its at-open features from
                  daily bars + the opening print, and turns predicted volume-quantiles into
                  a smooth density for the Live chart overlay / mixture fit
  news.py       — optional LLM pipeline for news impact scoring (Alpaca + WorldNews sources)
  premarket.py  — LLM synthesis of news/historical/macro/fundamental/alternative data into a
                  structured briefing per symbol, generated only on request (Pre-Market tab button)
                  and framed by the session phase it runs in (pre-open / intraday / post-close /
                  weekend). Finnhub's alt-data feeds enter as *structural* context with explicit
                  instructions not to treat a quarterly filing as an intraday catalyst
  llm.py        — unified chat-completions client over Gemini, OpenAI, and Anthropic
  observability.py — optional Langfuse tracing for the LLM pipeline (no-op if unconfigured)
  finnhub_rest.py — Finnhub's six alternative-data feeds (insider transactions & sentiment,
                  US federal contract awards, Senate lobbying, USPTO patents, H-1B visas),
                  fetched concurrently and summarised for the pre-market briefing; per-dataset
                  failures degrade rather than losing the rest
  trade_sound.py — optional audible cue on a fill: an inline Custom Component v2 that
                  synthesises a two-note chime with the Web Audio API (rising for a buy,
                  falling for a sell). No audio asset, no visible player. Off by default
  page_watchdog.py — the page's own watchdog: an invisible Custom Component v2 that reloads
                  the tab when Streamlit's frontend has died under a healthy server, and
                  reports why to the server log and the recovery banner
  decisions.py  — independent decision ledger; fetches its own fill price per trade. On a
                  simulated broker it owns the cash balance; on a real one the Alpaca account
                  does, and the ledger is written from an account read after each order
  tactics.py    — standing conditional trade plans (`set_tactics`) and the background
                  TacticsExecutor that arms/fires them against live ticks
  strategist.py — the Strategist: starts from the day's briefing, reads the broad market
                  once, then each ticker separately, and assigns EVERY ticker its own strategy
                  (one cycle per distinct strategy, run sequentially over a shared cash
                  balance). A stand-down re-assesses only that strategy's tickers
  agent_prompts.py — what each personality is told, plus the per-run addenda: multi-symbol,
                  tactics, market-closed, the EXECUTION VENUE (local / paper / live —
                  an agent that thinks its orders are inert reasons differently from one
                  spending real money), and the day's research briefing rendered as prose
  agent.py      — LLM trading agent loop (personalities, tool calls, reasoning, one decision
                  per cycle across the whole symbol basket); `stand_down` tool when run under
                  the Strategist
  momentum_regime.py — the intraday momentum score and Schmitt-trigger regime, plus the
                  live minute grid Apple Trader and the chart overlays read. Tape only, no model
  day_range.py  — the day-range rules' arithmetic that no one model owns: the opening
                  window, the session's date, the IEX volume caveat, and the intraday update
                  of a 9:35 forecast (`updated_range`): what a session that trades through it
                  replaces the breached side with
  goodmoments5_model.py — MU's per-minute probability of reaching +0.15 ADR by the close
  highlow3_model.py — AAPL's 09:35 forecast from the HighLow3 export, using AAPL and
                  QQQ minute bars and the scheduled session length
  intraday_vol_model.py — IntradayVolatility's export: the time-of-day volatility curve (power
                  decay + close ramp) and a daily-bar HAR forecast of the day's range, plus the
                  envelope between a day's high and low that follows that curve -- drawn whole
                  by the chart overlay, read one minute at a time by Apple Trader. JSON + numpy
  model_overlays.py — what the saved models predict, as drawing instructions: one catalogue of
                  chart overlays (the HighLow, HighLow2 and HighLow3 day ranges, predicted profile range,
                  intraday range, GoodMoments and GoodMoments5 signals, plus Apple Trader's
                  own buy/sell levels -- the one that draws an agent rather than a model), each
                  computed from bars the caller supplies, so the live chart
                  and SimLab's replay chart draw the same items. Four item kinds — a price
                  level, a moment, a stretch of time, a price range that changes with the time
                  of day — and `charts.add_model_overlays` is the only renderer
  apple_models.py — the registry of models Apple Trader can run on, so the loop, SimLab and the UI
                  ask for a model by name; each names the rule set it drives, which is the one
                  thing callers do branch on
  apple_trader.py — Apple Trader: rule-based (no LLM) loop on the day-range forecast. It rests
                  a buy and a sell at fixed distances below a reference (per-pair
                  defaults) -- the forecast high -- rebuilds both whenever the forecast moves,
                  and stands the session down after a stop or a trade that barely paid
  candidates.py — Orchestra's 09:34 candidate selection: the facts known at 09:34 per pair
                  (briefing, earnings, gap, ADR, target), the rules, and a pure
                  select_candidates a replay makes the same choice with
  orchestra.py  — Orchestra: Apple Trader's rules over several (ticker, model) pairs, one
                  DayRangeTrader per pair over one ledger; the first buy to fill holds until
                  its position is closed, then the others may buy again; each pair keeps
                  its own form, levels and memory (AppState.orchestra_*), and Orchestra
                  with one pair is an Apple Trader run
  pear_model.py — PerfectPair's AMD–MU pair model: the exported pack, the co-movement score
                  C and the since-divergence window score (mirrored to 1e-12 against the
                  exporter's check block), and SIP typical moves cached in data/pear_trader/
  pear_trader.py— Pear Trader: buys the laggard when AMD and MU diverge, sells when the
                  divergence has healed (PerfectPair's since-divergence exit), at the time
                  limit, or at the flatten; pear_trader_ui.py is its form
  scoring.py    — per-session grounding/accuracy scorecard and daily (UTC day, 1hr-runtime-gated)
                  aggregate scoring report
  performance.py— replays decisions against price bars to build the equity curve
  report.py     — self-contained HTML report of an agent run
  ui.py         — Streamlit layout (Agent / Live / News / Pre-Market / Technical Analysis /
                  Put-Call Walls / ML Models tabs), event callbacks
  session_start.py — ⏰ Start at session start: the stream 5 min before the next open, the
                  agent 2 min before it, on a thread that outlives the page
  clock.py      — swappable time source: wall clock live, pinned to the replayed
                  moment under SimLab, or bound to a replay's own threads (agent path
                  reads time through here)
  replay.py     — the sidebar's Dummy data: a stored session played back through the
                  live app at real speed (SimLab's store, market and patches, a
                  thread-scoped clock, a forming-candle feed, a local-only broker)
simlab/
  data.py       — dataset download + smart local store (minute bars from yfinance by
                  default, Alpaca iex/sip on request; gzip JSON, deduplicated per
                  feed-symbol-day so one tape never shadows another; manifest of
                  named datasets, each recording its tape)
  market.py     — time-windowed views over a stored dataset ("as of simulated t")
  engine.py     — simulation engine: real agent cycles at a pinned clock, SimBroker
                  fills from the tape, deterministic bar-by-bar fast-forward between
                  cycles (tactics / alerts / news wake-ups); a second day loop reads
                  every closed bar for the rule-based agents
  patches.py    — simulation context rerouting every live-fetch call site to the dataset
  judge.py      — LLM-as-judge: per-entry reasonableness + overall strategy adherence
                  (LLM agents only; the rule-based agents are scored on profit alone)
  results.py    — run records, oracle/profit scoring, persistence, Langfuse export
  prompts.py    — editable per-personality prompt overrides (simulation-only; a no-op
                  for agents that have no prompt)
  rule_agents.py— the rule-based (non-LLM) agents SimLab can replay, behind one interface:
                  label/ticker, config round trip, run signature, and a uniform run_cycle
  runner.py     — worker process for one queued experiment (replay, judge, persist)
  experiments.py— queued-experiment store and the process scheduler behind the pipeline
  shared_ui.py  — what SimLab and ML Lab both draw: the Datasets tab, the Apple Trader
                  form, the tab bar (only the open tab is drawn)
  analyses/     — one-off studies saved from replays, one builder module each
  app.py        — the SimLab Streamlit UI (agents / insights / custom analysis / datasets /
                  simulate / results)
ml_lab/
  tuning.py     — Apple Trader parameter tuning: a one- or two-parameter grid swept on a tuning
                  dataset, a pick (highest cell or best plateau) replayed on a test dataset
                  beside the base configuration; jobs run detached over a process pool, and
                  cells a stored simulation run already answers are reused rather than replayed;
                  also reads the store the other way round, offering the grids the runs
                  themselves describe as jobs nobody submitted
  job_descriptions.py — the line a tuning job is named by beside its pair's other jobs
  special_days.py — earnings, CPI, jobs-report and shock days among a job's sessions
  ml_summary.py — Insights: each pair's current configuration, session by session
  base_replays.py — the replays Insights reads where no tuning job has them
  drift.py      — model drift: each stored session scored point-in-time by a saved model
                  (day range, intraday volatility, open profile), grouped by day or week,
                  with training cutoffs and reference metrics read from the model's metadata
  app.py        — the ML Lab Streamlit UI (insights / models / tuning / drift / datasets)
main.py         — entry point (loads .env, launches Streamlit)
run_app.py      — supervisor: runs main.py, restarts it on a crash or a hang, logs to data/logs/
sim_main.py     — SimLab entry point (streamlit run sim_main.py)
ml_main.py      — ML Lab entry point (streamlit run ml_main.py)
tests/          — pytest suite, mirrors most modules 1:1
```

## Running tests

```bash
pip install pytest pytest-mock requests-mock ruff
pytest tests/ -v
```

### Local checks

With the project virtual environment active, run `./scripts/check.sh -q` for
Ruff and the full test suite. Ruff checks for unused imports and local variables,
redefinitions and undefined names. Use `-m "not parity and not archive"`
to omit notebook and historical checks during development. Set
`FINNOTEBOOKS_ROOT` to override the default sibling `../FinNotebooks` directory.
Missing notebook fixtures are reported as skips with `-rs`.

A running tuning job has a JSON checkpoint and a sibling JSONL journal of new
results. Keep both together when moving or recovering an unfinished job.
Completion folds the journal into the usual JSON file. Older simulation records
remain viewable. A fresh replay records its input version before automatic reuse.

### Orchestra ranking cache

The first lookup saves the ranking and compact job summaries in
`data/simlab/tuning/.cache/orchestra.json`. After a restart, unchanged inputs
reuse the saved ranking. Changing a job, its journal or a pair's base configuration
requires reading only the affected jobs. Calendar, earnings, briefing, daily bar
and base replay changes update the ranking using the summaries. The cache can
be deleted safely. The next cold lookup rebuilds it from the original records.
