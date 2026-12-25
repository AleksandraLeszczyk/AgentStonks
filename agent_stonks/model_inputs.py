"""Versions of the external histories used outside the SimLab dataset."""
from datetime import date, timedelta
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from threading import Lock

from . import apple_models as models
from .cache_files import version

# Bump when trading rules or preprocessing change the meaning of a replay.
REPLAY_REVISION = 1
DATA = Path(__file__).resolve().parents[1] / "data"
_memo_lock = Lock()
_memo_versions = {}


def history_files(key: str, symbol: str) -> list[Path]:
    """Non-tape model inputs. Avoid importing learners to inspect their files."""
    paths = []
    if key in (models.HIGHLOW_KEY, models.HIGHLOW_GOODMOMENTS_KEY, models.MEDIANMOVE_KEY):
        paths.extend(sorted((DATA / "highlow").glob("*_sip_sessions.json")))
    if key in (models.HIGHLOW2_KEY, models.HIGHLOW_CHAIN_KEY):
        paths.append(DATA / "highlow2" / f"{symbol}_sessions.json")
    if key == models.HIGHLOW_CHAIN_KEY:
        paths.append(DATA / "highlow_window" / f"{symbol}_events.json")
    if key == models.NEXT2H_KEY:
        paths.extend(sorted((DATA / "next2h").glob(f"{symbol}_*.json")))
    if key in (models.GOODMOMENTS_KEY, models.HIGHLOW_GOODMOMENTS_KEY, models.NEXT2H_KEY):
        paths.extend(sorted((DATA / "goodmoments").rglob(f"{symbol}_*")))
    if key in (models.GOODMOMENTS_KEY, models.HIGHLOW_GOODMOMENTS_KEY, models.NEXT2H_KEY,
               models.HIGHLOW2_KEY, models.HIGHLOW_CHAIN_KEY):
        root = DATA / "option_positioning"
        paths.extend(sorted(root.glob(f"{symbol}_*.json")))
        paths.append(root / "irx.json")
        paths.extend(sorted(p for p in (root / "options" / symbol).rglob("*") if p.is_file()))
    return [p for p in paths if p.suffix not in (".lock", ".tmp")]


def prepare_replay(config) -> None:
    """Invalidate worker-local day caches once per input change, outside the minute loop.

    The durable replay signature uses dated data. Here a cheap file identity
    suffices, as a new day can at worst cause an extra in-memory cache miss.
    """
    from . import minute_tapes

    def refresh(key, paths, reset):
        stamp = tuple(map(version, paths))
        with _memo_lock:
            if _memo_versions.get(key) != stamp:
                reset()
                _memo_versions[key] = stamp

    root = minute_tapes.HISTORY_DIR
    if config.no_buy_spy_fall_k or config.sell_on_spy_drop_k:
        from . import market_fall

        refresh("SPY", [root / "SPY_tape.json", *sorted(root.glob("SPY_*.parquet"))],
                market_fall.clear_memos)

    key, symbol = config.model_key, config.ticker.upper()
    if key in (models.GOODMOMENTS_KEY, models.HIGHLOW_GOODMOMENTS_KEY):
        from .goodmoments_model import reset_caches
    elif key == models.NEXT2H_KEY:
        from .next2h_model import reset_caches
    elif key == models.HIGHLOW_CHAIN_KEY:
        from .highlow_window_model import reset_caches
    else:
        return
    paths = history_files(key, symbol)
    paths.extend(sorted(root.glob("*_tape.json")))
    paths.extend(sorted(root.glob("*.parquet")))
    refresh((key, symbol), paths, reset_caches)


def tape_version(key: str, symbol: str, days, *, spy: bool = False) -> tuple:
    """Fingerprint only dates the replay could see, including market proxies."""
    from . import minute_tapes as tapes

    dates = [date.fromisoformat(str(stamp)[:10]) for stamp in days or ()]
    if not dates:
        return ()
    first, last = min(dates), max(dates)
    end = last + timedelta(days=1)
    windows = []
    if key == models.GOODMOMENTS5_KEY:
        from .goodmoments5_model import HISTORY_DAYS

        windows.append((symbol, first - timedelta(days=HISTORY_DAYS), last, ("sip",)))
    elif key == models.HIGHLOW3_KEY:
        from .highlow3_model import HISTORY_DAYS

        windows.extend([(symbol, first - timedelta(days=HISTORY_DAYS), last, ("sip",)),
                        ("QQQ", first - timedelta(days=14), end, ("sip",))])
    elif key in (models.GOODMOMENTS_KEY, models.HIGHLOW_GOODMOMENTS_KEY,
                 models.NEXT2H_KEY, models.HIGHLOW_CHAIN_KEY):
        # Packs select their own context/peer ETFs. Include all stored peers
        # conservatively without deserializing a model during a store scan.
        symbols = {symbol, *(p.name.split("_")[0] for p in tapes.HISTORY_DIR.glob("*_tape.json"))}
        for peer in sorted(symbols):
            windows.append((peer, first - timedelta(days=130), end, tapes.FEEDS))
    if spy:
        from .market_fall import HISTORY_CALENDAR_DAYS

        windows.append(("SPY", first - timedelta(days=HISTORY_CALENDAR_DAYS), end, tapes.FEEDS))
    return tuple((s, tapes.history_version(s, a, b, feeds)) for s, a, b, feeds in windows)


@lru_cache(maxsize=512)
def _dated_version(stamp: tuple, through: str) -> tuple:
    """A later download may add sessions without changing older forecasts."""
    path = Path(stamp[0])
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return stamp
    if not isinstance(data, dict) or not any(k in data for k in ("sessions", "rows", "days", "closes")):
        return stamp
    for key in ("from", "through"):
        data.pop(key, None)
    for key in ("sessions", "rows", "days", "closes", "pm", "pml", "iexpm", "ah", "dropped"):
        values = data.get(key)
        if isinstance(values, dict):
            data[key] = {d: value for d, value in values.items() if d <= through}
        elif isinstance(values, list):
            data[key] = [d for d in values if str(d) <= through]
    return str(path), hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def history_version(key: str, symbol: str, days, *, spy=False) -> tuple:
    through = max((str(d)[:10] for d in days or ()), default="")
    versions = tuple(_dated_version(version(p), through) if p.suffix == ".json" else version(p)
                     for p in history_files(key, symbol))
    return REPLAY_REVISION, versions, tape_version(key, symbol, days, spy=spy)
