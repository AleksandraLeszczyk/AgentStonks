"""Where a saved model lives on disk, and how it is loaded once.

The model modules here wrap a bundle the FinNotebooks projects produce, and
each had grown its own identical copy of the same three concerns: resolve a
ticker to a path under two environment overrides, load it behind a lock, and
cache the result -- including the failure -- so a loop that asks every minute
does not repeatedly deserialize it. This is that code, once.

What is NOT here is what each bundle *is*. A `ModelStore` is handed a `build`
callable and never inspects what comes back, because the bundles differ in
every way that matters -- the day-range one, for instance, needs two `.pt`
checkpoints beside its joblib. Validation lives with the module that knows what a valid bundle looks
like -- returning None from `build` is how it refuses.

The two environment overrides
-----------------------------
`<ENV>_<TICKER>` relocates one ticker's file. The bare `<ENV>` names a single
file, so it can only mean the default ticker's: letting it answer for every
symbol would hand a GOOGL run the AAPL model without saying so. Every model
here is fitted per symbol and none of them claims to transfer, so that
distinction is load-bearing rather than pedantic.
"""
from __future__ import annotations

import os
import threading
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

from .cache_files import version
from .market_hours import MARKET_CLOSE, MARKET_OPEN

# The symbol every model here defaults to, and what a request arriving without
# one means. Mirrors `apple_models.DEFAULT_TICKER`, which is the app-facing
# authority; defined separately because `apple_models` imports the model
# modules and those import this one, so reading it from there would be a cycle.
DEFAULT_TICKER = "AAPL"

# Where the FinNotebooks projects write their bundles: a sibling of this repo,
# so a retrain lands where the app already looks without either side
# configuring the other.
MODEL_DIR = Path(__file__).resolve().parents[2] / "Models"

# The regular-session window the notebooks trained on, as `between_time`
# strings. Derived from the market clock rather than typed, but note the end:
# it is the last minute *bar*, 15:59, not the 16:00 bell. A bar is stamped with
# the minute it opened, so `between_time("09:30", "16:00")` would include a
# 16:00 bar that only exists on a feed that prints the closing auction -- and
# `mshift.data` / `momlib.data` both cut at 15:59, so a live frame built the
# other way would carry a bar no training frame ever had.
RTH_START = MARKET_OPEN.strftime("%H:%M")
RTH_END = (
    datetime.combine(date.min, MARKET_CLOSE) - timedelta(minutes=1)
).strftime("%H:%M")


class ModelStore:
    """One model family's files, resolved per ticker and loaded once per file version.

    `filename` is a template taking `{ticker}` (already upper-cased), e.g.
    ``"highlow15m_{ticker}.joblib"``. It deliberately mirrors
    the name the notebook saves under -- the two stores agreeing is what makes
    a retrain visible to the app with no further step.

    `names` maps a ticker to another file in the same folder, for a ticker
    whose app model is a variant the notebook saved under its own name beside
    the canonical one (which the notebook goes on reading as its baseline, so
    copying the variant over it is not an option).
    """

    def __init__(
        self,
        env_key: str,
        filename: str,
        build: "Callable[[Path], dict | None]",
        *,
        model_dir: "Path | None" = None,
        default_ticker: str = DEFAULT_TICKER,
        names: "dict[str, str] | None" = None,
    ) -> None:
        self.env_key = env_key
        self.filename = filename
        self.names = {k.upper(): v for k, v in (names or {}).items()}
        self.default_ticker = default_ticker
        self.model_dir = model_dir or MODEL_DIR
        self._build = build
        self._lock = threading.Lock()
        # Keyed by path rather than one slot, so a process that runs GOOGL
        # after AAPL does not evict and re-load a bundle each time it switches.
        # Failures cache under the same key, as None.
        self._cache: dict[Path, tuple[tuple, dict | None]] = {}

    @property
    def per_ticker(self) -> bool:
        """Whether this family has one file per symbol.

        Read off the filename template rather than configured separately, so
        the two cannot disagree. A single-file model (one fitted on pooled
        data, or on a feature every symbol shares) takes the bare env override
        only -- offering it a `<ENV>_<TICKER>` that silently does nothing would
        be worse than not offering one.
        """
        return "{ticker}" in self.filename

    def path(self, ticker: "str | None" = None) -> Path:
        """Where one ticker's file is expected to live (see module docstring)."""
        if not self.per_ticker:
            return Path(os.environ.get(self.env_key) or self.model_dir / self.filename)
        symbol = (ticker or self.default_ticker).upper()
        override = os.environ.get(f"{self.env_key}_{symbol}")
        if not override and symbol == self.default_ticker:
            override = os.environ.get(self.env_key)
        name = self.names.get(symbol) or self.filename.format(ticker=symbol)
        return Path(override or self.model_dir / name)

    def metadata_path(self, path: "Path | None" = None) -> Path:
        """The readable JSON sidecar the save step writes beside the model."""
        return Path(path or self.path()).with_suffix(".json")

    def sidecar_path(self, suffix: str, path: "Path | None" = None) -> Path:
        """A companion file sharing the model's stem, e.g. `_residuals.npz`."""
        base = Path(path or self.path())
        return base.with_name(f"{base.stem}{suffix}")

    def load(self, ticker: "str | None" = None) -> "dict | None":
        """New callers see replacements. Existing traders retain their bundle."""
        target = self.path(ticker)
        with self._lock:
            for _ in range(2):
                stamp = bundle_version(target)
                cached = self._cache.get(target)
                if cached and cached[0] == stamp:
                    return cached[1]
                bundle = self._build(target)
                if stamp != bundle_version(target):
                    continue  # A publisher was replacing the pack during load.
                if isinstance(bundle, dict) and "path" in bundle:
                    bundle["_version"] = stamp
                self._cache[target] = stamp, bundle
                return bundle
            return None

    def reset(self) -> None:
        """Forget every loaded bundle -- for tests that move the model path."""
        with self._lock:
            self._cache.clear()


def bundle_version(path: Path) -> tuple:
    """The pack and its companion files, including checkpoints."""
    return tuple(version(p) for p in sorted({path, *path.parent.glob(f"{path.stem}_*"),
                                             path.with_suffix(".json")}))
