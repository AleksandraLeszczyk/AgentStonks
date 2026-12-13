"""SimLab — the strategy testing / simulation suite for AgentStonks.

A separate app (``streamlit run sim_main.py``) that replays the trading agents
-- the LLM ones, Apple Trader and Orchestra -- against stored historical minute
bars instead of the live tape. Tuning the models behind them and watching those
for drift is ML Lab's (``ml_lab``), on the same datasets and engine:

- ``data``     — dataset download + smart local storage (bars, news, market)
- ``engine``   — the simulation loop: real agent cycles at a pinned clock,
                 deterministic bar-by-bar fast-forward between them
- ``patches``  — the simulation context that reroutes live-fetch call sites
- ``judge``    — LLM-as-judge scoring of entries and the whole run
- ``results``  — run records, profit/oracle scores, persistence, Langfuse
- ``prompts``  — editable per-personality prompt overrides
- ``analyses`` — one-off studies saved from replays
- ``app``      — the Streamlit UI
- ``shared_ui`` — what both apps draw: the Datasets tab, the Apple Trader form,
                 the tab bar's plumbing
"""
