"""Explanations written for AI agents, drawn in the background's colour.

The three apps explain themselves at length -- what a tab is for, how a number
is read, what a click does. An AI agent working on a page needs that text; to
the person trading from it, it is noise (the user's ask, 2026-12-14). So it is
still on the page, where an agent reading the page's text or its accessibility
tree finds it, and its colour is the background's, so nobody sees it.

`agent_note` draws such a text and `agent_note_style` the page's one style rule
for them; each app's `build_ui` calls it.

What goes in a note: text that explains the screen and reads the same whatever
is happening. What stays an `st.caption`: anything that says what is happening
now -- a status, a warning, a count, an error, what is selected, what a button
is about to do -- and a field's or a column's label. A caption that does both is
two calls, the fact first.
"""
from __future__ import annotations

import streamlit as st

_MARKER_CLASS = "agent-note"
# An empty element inside the caption, for the style to find it by. A keyed
# container would give it a class without HTML, but two notes of one text on a
# page would be two widgets of one key, which Streamlit refuses with an error.
_MARKER = f'<span class="{_MARKER_CLASS}"></span>'

# Transparent is the background's colour on every surface -- the page, the
# sidebar, an expander, light or dark -- where a fixed one would match only one
# of them. Everything inside is covered: `code` and links have colours of their
# own, and `code` a box behind it.
_NOTE = f'[data-testid="stCaptionContainer"]:has(.{_MARKER_CLASS})'
_STYLE = f"""<style>
{_NOTE}, {_NOTE} * {{
    color: transparent !important;
    background: transparent !important;
    border-color: transparent !important;
    text-decoration-color: transparent !important;
}}
</style>"""


def agent_note_style() -> None:
    """The rule that gives every note on the page the background's colour."""
    st.html(_STYLE)


def agent_note(text: str) -> None:
    """Draw `text`, Markdown as in `st.caption`, for AI agents only."""
    st.caption(text + _MARKER, unsafe_allow_html=True)
