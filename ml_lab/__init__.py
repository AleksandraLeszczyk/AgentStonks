"""ML Lab — tuning the trading models and watching them for drift.

A separate app (``streamlit run ml_main.py``) beside SimLab, which simulates
the agents. ML Lab replays through SimLab's engine on SimLab's datasets; the
store stays under ``data/simlab/`` and both apps read and write it.

- ``tuning``           — parameter grids for Apple Trader, replayed over datasets
- ``job_descriptions`` — the line a tuning job is named by beside its siblings
- ``special_days``     — earnings / CPI / NFP / shock days in a job's sessions
- ``ml_summary``       — Insights: each model's current configuration, session by session
- ``base_replays``     — the replays Insights reads where no tuning job has them
- ``drift``            — each model's accuracy on the sessions since it was trained
- ``app``              — the Streamlit UI
"""
