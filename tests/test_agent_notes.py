"""The explanations drawn for AI agents only (`agent_stonks.agent_notes`)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from agent_stonks import agent_notes

ROOT = Path(__file__).resolve().parent.parent


def _page():
    from agent_stonks.agent_notes import agent_note, agent_note_style

    agent_note_style()
    agent_note("How a **square** is read.")
    # The same words twice: SimLab's Agents tab says one thing under each bundle.
    agent_note("How a **square** is read.")


def test_a_note_stays_on_the_page_marked_for_the_style():
    app = AppTest.from_function(_page).run()
    assert not app.exception
    assert len(app.caption) == 2
    for caption in app.caption:
        assert caption.value.startswith("How a **square** is read.")
        assert f'class="{agent_notes._MARKER_CLASS}"' in caption.value


def test_the_style_gives_notes_and_only_notes_no_colour():
    selector, rule = agent_notes._STYLE.split("{", 1)
    assert all(f":has(.{agent_notes._MARKER_CLASS})" in part for part in selector.split(", "))
    assert "color: transparent !important" in rule


@pytest.mark.parametrize("app", ["agent_stonks/ui.py", "simlab/app.py", "ml_lab/app.py"])
def test_every_app_draws_the_style(app):
    source = (ROOT / app).read_text(encoding="utf-8")
    assert "agent_note_style()" in source.split("def build_ui()", 1)[1]
