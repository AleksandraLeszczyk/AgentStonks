"""An input version travels with each Simulate run eligible for reuse."""
from datetime import date
import hashlib
from pathlib import Path

from agent_stonks import cache_files, minute_momentum, model_inputs


def replay_inputs(config, days, feed) -> "list[Path]":
    """Every file a replay of this configuration reads.

    A replay is a pure function of these: the dataset's minute bars and news
    for each session, the symbol's daily history, the market indicators, and
    the saved model's bundle with its sidecar checkpoints.

    The last three are the ones that move. The daily history and the
    indicators are a rolling store shared by every dataset, not part of the
    dataset, and refreshing them changes what the day-range model forecasts for
    sessions that were downloaded months ago -- which moves both levels, and so
    every fill.

    A run with days off (`skip_events`) also reads the days-off calendar, the
    symbol's kept earnings dates and the briefing verdicts of its own sessions
    (`event_days`): a row added to the calendar can take a session out of it.
    One with the negative-gamma rule (`no_buy_down_negative_gamma`) reads the
    net gamma the live app kept for each session (`gamma_history`).
    """
    from simlab import data as sim_data
    from simlab.session_context import EARNINGS_DIR
    from agent_stonks import apple_models, event_days, gamma_history

    symbol = config.ticker.upper()
    paths = [sim_data.market_path(), sim_data.stored_daily_path(symbol, feed)]
    for day in days or ():
        stamp = date.fromisoformat(str(day)[:10])
        paths.extend(sim_data.stored_bars_paths(symbol, stamp, feed))
        paths.append(sim_data.news_path(symbol, stamp))
        # The week before each session, which `abs_mean_minute_momentum` (and
        # so the momentum confirmation's neutral band) is measured from.
        for prior in minute_momentum.prior_week_days(stamp):
            paths.append(sim_data.stored_bars_path(symbol, prior, feed))
    # The saved model the run reads (all three of HighLow Chain's).
    paths.extend(apple_models.bundle_files(config.model_key, symbol))
    if config.skip_events:
        paths += [event_days.CALENDAR_PATH, EARNINGS_DIR / f"{symbol}.json"]
        paths += [event_days.verdicts_path(date.fromisoformat(str(d)[:10])) for d in days or ()]
    if config.no_buy_down_negative_gamma:
        paths += [gamma_history.kept_path(symbol, "1Min", str(d)[:10]) for d in days or ()]
    return paths


def replay_version(config, days, feed) -> str:
    files = tuple(cache_files.version(p) for p in replay_inputs(config, days, feed))
    histories = model_inputs.history_version(
        config.model_key, config.ticker, days,
        spy=bool(config.no_buy_spy_fall_k or config.sell_on_spy_drop_k),
    )
    return hashlib.sha256(repr((files, histories)).encode()).hexdigest()
