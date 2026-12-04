"""Custom analyses: one-off studies kept as results to read back in SimLab.

A tuning job answers the question its grid asks. Some questions need more: a
grid compared against replays the job never made, or a look at how the trades
ended. Such a study is run once, by a builder kept beside this module (one
module per analysis, e.g. `zone_exit_mu`, run as `python -m
simlab.analyses.zone_exit_mu`), and saved here as a record of what it found.
The Custom analysis tab lists the records and draws the one clicked; it never
recomputes anything.

A record is `data/simlab/analyses/<id>.json`:

    {"id", "name", "created_at", "about", "summary", "blocks": [...]}

`summary` is a few lines of markdown; `blocks` are drawn under it in order:

    {"kind": "figure", "title", "caption", "figure": <plotly figure as JSON>}
    {"kind": "table", "title", "caption", "columns", "rows", "formats"}
    {"kind": "text", "title", "text"}

A table's `formats` maps a column to a `st.column_config.NumberColumn` format.
What a builder caches to rebuild without replaying again (the replays it made)
goes under `inputs/<id>/`, which the listing never reads.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .. import data as sim_data

ANALYSES_DIR = sim_data.SIMLAB_DIR / "analyses"

FIGURE = "figure"
TABLE = "table"
TEXT = "text"
KINDS = (FIGURE, TABLE, TEXT)

_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def figure_block(fig, title: str = "", caption: str = "") -> dict:
    """A plotly figure as a block: its JSON, which `go.Figure` reads back."""
    return {"kind": FIGURE, "title": title, "caption": caption,
            "figure": json.loads(fig.to_json())}


def _cell(value):
    """A table cell as JSON holds it: NaN and NaT read back as empty."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):  # numpy scalars
        return _cell(value.item())
    try:
        import pandas as pd

        if value is pd.NaT:
            return None
    except ImportError:  # pragma: no cover - pandas is a dependency
        pass
    return value


def table_block(
    frame, title: str = "", caption: str = "", formats: "dict[str, str] | None" = None
) -> dict:
    """A DataFrame as a block, without its index: name rows in a column."""
    unknown = set(formats or {}) - set(frame.columns)
    if unknown:
        raise ValueError(f"formats name columns the table does not have: {sorted(unknown)}")
    return {
        "kind": TABLE, "title": title, "caption": caption,
        "columns": [str(c) for c in frame.columns],
        "rows": [[_cell(v) for v in row] for row in frame.itertuples(index=False)],
        "formats": dict(formats or {}),
    }


def text_block(text: str, title: str = "") -> dict:
    return {"kind": TEXT, "title": title, "text": text}


def check(record: dict) -> None:
    """Refuse a record the tab could not draw, before it is written."""
    if not _ID.match(str(record.get("id", ""))):
        raise ValueError(
            f"an analysis id is lower-case words joined by hyphens, not {record.get('id')!r}"
        )
    if not str(record.get("name", "")).strip():
        raise ValueError("an analysis needs a name")
    for i, block in enumerate(record.get("blocks") or []):
        if block.get("kind") not in KINDS:
            raise ValueError(f"block {i} is a {block.get('kind')!r}, not one of {KINDS}")


def _path(analysis_id: str) -> Path:
    return ANALYSES_DIR / f"{analysis_id}.json"


def inputs_dir(analysis_id: str) -> Path:
    """Where an analysis's builder keeps what it needs to rebuild it."""
    return ANALYSES_DIR / "inputs" / analysis_id


def save(record: dict) -> Path:
    """Write `record`, replacing a saved analysis with the same id.

    `created_at` is when this version was built (stamped if missing); temp
    file + rename, so the tab never reads half a record.
    """
    check(record)
    record = {"created_at": datetime.now(timezone.utc).isoformat(), "about": "",
              "summary": "", "blocks": [], **record}
    ANALYSES_DIR.mkdir(parents=True, exist_ok=True)
    path = _path(record["id"])
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(record, indent=1, default=str))
    tmp.replace(path)
    return path


def get(analysis_id: str) -> "dict | None":
    """A saved analysis, or None if there is none (or it does not read)."""
    if not _ID.match(str(analysis_id)):
        return None
    try:
        record = json.loads(_path(analysis_id).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return record if isinstance(record, dict) and record.get("id") == analysis_id else None


def list_analyses() -> "list[dict]":
    """Every saved analysis as {id, name, about, created_at}, newest first.

    A file that does not read as an analysis is left out rather than taking
    the tab down.
    """
    if not ANALYSES_DIR.exists():
        return []
    out = []
    for path in ANALYSES_DIR.glob("*.json"):
        record = get(path.stem)
        if record is None:
            continue
        out.append({k: record.get(k, "") for k in ("id", "name", "about", "created_at")})
    return sorted(out, key=lambda r: (str(r["created_at"]), r["id"]), reverse=True)
