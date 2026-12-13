"""What sets a tuning job apart from the first one of its pair, in a few words.

A pair (an instrument and a model) is often tuned more than once over the same
parameters: what changes is a rule none of the jobs sweeps -- how a breach of
the forecast moves it, what sells early -- and a job named after its swept
parameters then reads exactly like the one before it. Where a pair has several
jobs, each is named instead by what it does differently from the pair's oldest
(the *original*): a short line a language model writes from the settings that
differ (`facts`), so it names the rule that matters and not six of them.

The line is written once, on a thread of its own, and kept beside the job
(`tuning.description_path`) under a digest of what it was written from: it is
written again only when that changes -- the original is deleted, say. Until it
is there, and with no provider's key set, the job is named by the first
settings that differ (`plain`).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time

from pydantic import BaseModel, Field

from agent_stonks.llm import DEFAULT_NEWS_MODELS, ENV_KEYS, parse_structured

from . import tuning

logger = logging.getLogger(__name__)

# The pair's oldest job, which the others are described against.
ORIGINAL = "Original job"
# Asked in this order, those with a key set: the next one when one fails.
PROVIDERS = ("anthropic", "openai", "gemini")
# A line longer than this is cut: it is one part of a job's name.
MAX_CHARS = 80
# How long a line that could not be written is left before it is asked again,
# so a page redrawn on every click does not ask on every click.
RETRY_SECONDS = 600.0

SYSTEM = """\
You name tuning jobs in a lab for rule-based intraday trading strategies. A \
tuning job replays one strategy over a grid of parameter values. Several jobs \
tune the same model on the same instrument, and a reader has to tell them apart \
in a list at a glance.

You are given what separates one job from the first job of its pair. Write a \
short line, 3 to 9 words and at most 60 characters, saying what this job's \
strategy does differently.

- Name the one difference that changes how the strategy trades the most: a \
different rule for selling, buying or moving the forecast range, or a rule whose \
parameters only this job tunes. Name a second one only if it matters as much \
and fits.
- Safety switches (circuit breakers, days off, a stand-down when SPY falls) are \
secondary: name one only when nothing else differs.
- Where the first job does nearly the same, name the part that differs, not \
the part they share.
- Keep the settings' own terms ("forming zone", "Brownian extension"), in the \
style of "Takes half the shares at a time" or "Sells everything at the bell".
- No numbers: the ones given are fixed elsewhere or only examples.
- Describe this job only. Leave out the instrument, the model, the word \
"original" and any comparison ("instead of", "unlike").
- Say nothing the settings do not say, and nothing about results.
- It must not read like a line already given to another job of the pair.
- Sentence case, no full stop, no quotes."""


class JobDescription(BaseModel):
    description: str = Field(description="The line: 3 to 9 words, at most 60 characters.")


# --- what differs --------------------------------------------------------------


def originals(jobs: "list[dict]") -> "dict[str, dict]":
    """{job_id: its pair's oldest job} for every job of a pair tuned more than
    once. Grids read off stored runs are nobody's job and are left out."""
    pairs: "dict[tuple, list[dict]]" = {}
    for job in jobs:
        if not tuning.is_derived(job):
            base = job["spec"]["base"]
            pairs.setdefault((base.get("ticker"), base.get("model_key")), []).append(job)
    found = {}
    for group in pairs.values():
        if len(group) > 1:
            oldest = min(group, key=_age)
            found.update({job["job_id"]: oldest for job in group})
    return found


def _age(job: dict) -> "tuple[str, str]":
    return job.get("created_at") or "", job["job_id"]


_NONE = "does not apply"


def _changed(left, right) -> "list[tuple[str, str, str]]":
    """(setting, original's value, this job's) of what two configurations
    differ by. A setting only one of them has says so."""
    return [
        (f"{row['section']}: {row['setting']}", row["base"] or _NONE, row["other"] or _NONE)
        for row in tuning.compare_settings(left, right) if row["changed"]
    ]


def facts(original: dict, job: dict) -> dict:
    """What separates `job` from `original`:

    * `settings`: (setting, original's, this job's) that no grid of the two
      moves -- a swept field's value in the base configuration says nothing
      about the job, so those are read at one value on both sides;
    * `tuned` / `untuned`: the parameters only this job, or only the original,
      sweeps;
    * `rules`: what those parameters set, in words, read at the middle of their
      range ("Zone length" alone does not say that a zone sells);
    * `ranges`: whether their grids differ at all.
    """
    specs = original["spec"], job["spec"]
    grids = [{a["name"]: a["values"] for a in spec["axes"]} for spec in specs]
    bases = [tuning.make_config(spec["base"], {}) for spec in specs]
    swept = set(grids[0]) | set(grids[1])
    level = {name: getattr(bases[0], name) for name in swept}

    def read(middle: bool):
        for spec, grid in zip(specs, grids):
            values = dict(level)
            if middle:
                for name in set(grid) - (set(grids[0]) & set(grids[1])):
                    values[name] = grid[name][len(grid[name]) // 2]
            yield tuning.make_config(spec["base"], values)

    try:
        settings = _changed(*read(middle=False))
    except (TypeError, ValueError):  # a mix of the two the rules refuse
        settings = _changed(*bases)
    try:
        rules = [row for row in _changed(*read(middle=True)) if row not in settings]
    except (TypeError, ValueError):
        rules = []
    cash = [float(spec["starting_cash"]) for spec in specs]
    if cash[0] != cash[1]:
        settings.append(("Starting cash", f"${cash[0]:,.0f}", f"${cash[1]:,.0f}"))
    return {
        "settings": settings,
        "tuned": [tuning.sweep_label(n) for n in grids[1] if n not in grids[0]],
        "untuned": [tuning.sweep_label(n) for n in grids[0] if n not in grids[1]],
        "rules": rules,
        "ranges": grids[0] != grids[1],
    }


def _differ(found: dict) -> bool:
    return bool(found["settings"] or found["tuned"] or found["untuned"])


def question(found: dict) -> str:
    """`facts` as the model reads them."""
    def rows(items) -> "list[str]":
        return [f"- {name}\n    first job: {was}\n    this job: {now}" for name, was, now in items]

    lines = ["Settings that differ between the pair's first job and this one:"]
    lines += rows(found["settings"]) or ["- none"]
    lines += ["", "Parameters only this job tunes: " + (", ".join(found["tuned"]) or "none")]
    lines += ["Parameters only the first job tunes: " + (", ".join(found["untuned"]) or "none")]
    if found["rules"]:
        lines += ["", "What those parameters set, read at the middle of their ranges "
                  "(the numbers are examples):"]
        lines += rows(found["rules"])
    return "\n".join(lines)


def plain(found: dict) -> str:
    """The differences without a language model: the first of them, by name."""
    if not _differ(found):
        return "Same settings, " + ("other ranges" if found["ranges"] else "run again")
    names = [f"tunes {label.split(' (')[0]}" for label in found["tuned"]]
    names += [name.split(": ", 1)[-1] for name, _was, _now in found["settings"]]
    names += [f"{label.split(' (')[0]} not tuned" for label in found["untuned"]]
    more = f" (+{len(names) - 1} more)" if len(names) > 1 else ""
    return _tidy(f"Differs in: {names[0]}", MAX_CHARS - len(more)) + more


def _tidy(text: str, limit: int = MAX_CHARS) -> str:
    text = " ".join(str(text).split()).strip("\"'“” ").rstrip(".")
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# --- what is kept ----------------------------------------------------------------


def _digest(asked: str) -> str:
    return hashlib.sha1(f"{SYSTEM}\n{asked}".encode()).hexdigest()[:12]


def _kept(job_id: str) -> dict:
    try:
        return json.loads(tuning.description_path(job_id).read_text())
    except (OSError, ValueError):
        return {}


def _job_facts(original: dict, job: dict) -> dict:
    # Worked out once per version of the two records, on the page
    # (`tuning.kept_memo`): the tab is drawn again on every click.
    return tuning.kept_memo(
        job, "description_facts", lambda: facts(original, job),
        depends=json.dumps([original["job_id"], original["spec"]], default=str),
    )


def descriptions(jobs: "list[dict]") -> "dict[str, str]":
    """{job_id: what to name it by} for every job of a pair tuned more than
    once; a job alone in its pair is not in it."""
    by_id = {job["job_id"]: job for job in jobs}
    named = {}
    for job_id, original in originals(jobs).items():
        if job_id == original["job_id"]:
            named[job_id] = ORIGINAL
            continue
        found, kept = _job_facts(original, by_id[job_id]), _kept(job_id)
        # A line from before its facts changed stands until it is written
        # again, unless it was written against another original.
        if _differ(found) and kept.get("text") and kept.get("original") == original["job_id"]:
            named[job_id] = kept["text"]
        else:
            named[job_id] = plain(found)
    return named


# --- writing them ----------------------------------------------------------------

_lock = threading.Lock()
_writer: "threading.Thread | None" = None
_failed: "dict[str, float]" = {}  # digest -> when it last could not be written


def _keys() -> "dict[str, str]":
    return {p: key for p in PROVIDERS if (key := os.environ.get(ENV_KEYS[p]))}


def _ask(asked: str) -> "tuple[str, str]":
    """(the line, the model that wrote it), from the first provider to answer."""
    problem = "no provider's key is set"
    for provider, key in _keys().items():
        model = DEFAULT_NEWS_MODELS[provider]
        try:
            answer = parse_structured(provider, key, model, SYSTEM, asked, JobDescription)
        except Exception as exc:  # noqa: BLE001 -- whatever it is, the next may answer
            problem = f"{provider}: {exc}"
            logger.warning("Describing a tuning job with %s failed: %s", provider, exc)
            continue
        if answer is not None and (text := _tidy(answer.description)):
            return text, f"{provider}/{model}"
        problem = f"{provider}: no answer"
    raise RuntimeError(problem)


def _missing(jobs: "list[dict]") -> "list[dict]":
    """The lines to write, each pair's in the order its jobs started."""
    by_id = {job["job_id"]: job for job in jobs}
    first = originals(jobs)
    todo = []
    for job_id, original in sorted(first.items(), key=lambda i: _age(by_id[i[0]])):
        if job_id == original["job_id"]:
            continue
        found = _job_facts(original, by_id[job_id])
        if not _differ(found):
            continue
        asked = question(found)
        digest = _digest(asked)
        if _kept(job_id).get("digest") == digest:
            continue
        if time.monotonic() - _failed.get(digest, float("-inf")) < RETRY_SECONDS:
            continue
        todo.append({
            "job_id": job_id, "original": original["job_id"], "asked": asked, "digest": digest,
            "siblings": [
                other for other, oldest in first.items()
                if oldest is original and other not in (job_id, original["job_id"])
            ],
        })
    return todo


def _write(todo: "list[dict]") -> None:
    for item in todo:
        # Read as each is asked, so one written a moment ago counts too.
        taken = [text for other in item["siblings"] if (text := _kept(other).get("text"))]
        asked = item["asked"] + (
            "\n\nLines already given to other jobs of the pair:\n"
            + "\n".join(f"- {text}" for text in taken) if taken else ""
        )
        try:
            text, model = _ask(asked)
            path = tuning.description_path(item["job_id"])
            path.parent.mkdir(parents=True, exist_ok=True)
            tuning._replace(path, {
                "job_id": item["job_id"], "original": item["original"],
                "digest": item["digest"], "text": text, "model": model,
                "written_at": tuning._now_iso(),
            })
        except Exception as exc:  # noqa: BLE001 -- the job keeps its plain name
            _failed[item["digest"]] = time.monotonic()
            logger.warning("Tuning job %s is not described: %s", item["job_id"], exc)


def writing() -> bool:
    return _writer is not None and _writer.is_alive()


def write_missing(jobs: "list[dict]") -> bool:
    """Start writing the lines that are missing, and say whether any are being
    written now -- then the caller draws the names again once `writing` is
    over. Never waits: the jobs read by their plain names until then."""
    global _writer
    with _lock:
        if writing():
            return True
        if not _keys() or not (todo := _missing(jobs)):
            return False
        _writer = threading.Thread(
            target=_write, args=(todo,), name="tuning-job-descriptions", daemon=True,
        )
        _writer.start()
        return True
