"""Names a stored record may still carry from before a rename, and what they are now.

GoodMoments3 became Next2h on 2026-12-21: the strategy key `goodmoments3` is `next2h`, its
fields `gm3_*` are `next2h_*`, its overlay `goodmoments3_range` is `next2h_range`. Every record
on disk was rewritten then (the files as they were are in
`data/simlab/archive/2026-12-21-before-next2h-rename/`). This is for a record written afterwards
by an app started before the rename -- the day file and the last setup, which it keeps saving
from what it holds in memory -- and read back by one started after it.
"""

from __future__ import annotations

# Old -> new, applied in this order to a record's text or a field's name.
RENAMED = (
    ("goodmoments3", "next2h"),
    ("GoodMoments3", "Next2h"),
    ("gm3_", "next2h_"),
)


def current_names(text: str) -> str:
    """`text` (a stored record, a field's name or a strategy key) with every
    old name replaced by its current one."""
    for old, new in RENAMED:
        text = text.replace(old, new)
    return text
