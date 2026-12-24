"""Lazy tab bodies with keyed widget state shared by the three dashboards."""
from collections.abc import Callable, Mapping

import streamlit as st


# --- Hidden tabs are not drawn ---------------------------------------------
# `st.tabs(on_change="rerun")` only says which tab is open: a `with tab:` body
# still runs on every rerun unless it is gated on `tab.open`, so ungated every
# click paid for every tab (ML Lab's Tuning and Insights each read the whole
# tuning store, seconds each). Gated, a hidden tab costs nothing -- but
# Streamlit drops the state of every widget a run does not draw, and a form,
# filter or picker would reopen at its default each time. So each tab's keyed
# widgets are remembered as they were when it was last on screen and written
# back before it draws again, which is what an always-drawn tab kept by
# itself. Only what was on screen is remembered: a widget the tab itself had
# stopped drawing (a choice inside it hid the widget, or its key carries a
# model or base digest that changed) is seeded afresh as before. An unkeyed
# widget cannot be put back (its id is made from its arguments): give it a key,
# or seed it from a plain session key as the Results and Tuning pickers do.
#
# Which keys a tab drew, and which can be written back, come from Streamlit's
# internals (1.59). If they move, nothing is remembered and a tab reopens
# fresh: never an error.

_TAB_KEEP_KEY = "_lab_tab_keep"     # {tab label: {widget key: value}}
_TAB_DRAWN_KEY = "_lab_tabs_drawn"  # tab labels drawn on this full run

# Widget values Session State takes back. Buttons, file and chat inputs refuse
# a write (trigger / upload / chat value types); a data_editor's edits and a
# chart or dataframe selection read as mappings and are refused too.
_KEPT_VALUE_TYPES = frozenset({
    "bool_value", "int_value", "double_value", "string_value",
    "string_array_value", "double_array_value", "int_array_value",
})


def _widget_keys_drawn() -> "frozenset | None":
    """The keys of the keyed widgets drawn so far this run, None if unknown."""
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import (
            get_script_run_ctx,
        )

        return frozenset(
            get_script_run_ctx(suppress_warning=True).shared.widget_user_keys_this_run.snapshot()
        )
    except Exception:
        return None


def _kept_values(keys) -> dict:
    """The values of `keys` (widgets drawn this run) that can be written back."""
    try:
        from streamlit.runtime.state.session_state_proxy import get_session_state

        state = get_session_state()._state
        mapper, metadata = state._key_id_mapper, state._new_widget_state.widget_metadata
    except Exception:
        return {}
    out = {}
    for key in keys:
        try:
            meta = metadata.get(mapper.get_id_from_key(key))
            value = st.session_state[key]
        except Exception:
            continue
        if meta is None or meta.value_type not in _KEPT_VALUE_TYPES:
            continue
        if isinstance(value, Mapping):
            continue
        out[key] = list(value) if isinstance(value, list) else value
    return out


def refresh_tab_keep() -> None:
    """Top of a full run: bring every remembered value up to date.

    A remembered key still in Session State holds its latest value, an edit
    made just before switching tabs included. One that is gone was dropped by
    Streamlit, because its tab was hidden on the last run -- what remembering
    is for -- or, if its tab was drawn, by the app itself (a reset): that one
    is forgotten, or the reset would be undone on the next switch.
    """
    drawn_last = set(st.session_state.get(_TAB_DRAWN_KEY) or ())
    st.session_state[_TAB_DRAWN_KEY] = []
    for label, values in (st.session_state.get(_TAB_KEEP_KEY) or {}).items():
        for key in list(values):
            if key in st.session_state:
                value = st.session_state[key]
                values[key] = list(value) if isinstance(value, list) else value
            elif label in drawn_last:
                del values[key]


def forget_kept(keys) -> None:
    """Pop `keys` from Session State and from every tab's remembered values:
    how code resets a widget that may sit on a hidden tab."""
    keys = set(keys)
    for key in keys:
        st.session_state.pop(key, None)
    for values in (st.session_state.get(_TAB_KEEP_KEY) or {}).values():
        for key in keys & set(values):
            del values[key]


def draw_tab(label: str, tab, render: Callable[[], None]) -> None:
    """Run `render` in `tab` only while the tab is open, its keyed widgets
    holding what they held when it was last on screen."""
    with tab:
        if tab.open is False:
            return
        st.session_state.setdefault(_TAB_DRAWN_KEY, []).append(label)
        keep = st.session_state.setdefault(_TAB_KEEP_KEY, {})
        restored = []
        for key, value in keep.get(label, {}).items():
            if key in st.session_state:
                continue  # set since (a jump from another tab): that wins
            try:
                st.session_state[key] = list(value) if isinstance(value, list) else value
                restored.append(key)
            except Exception:
                pass
        if restored:
            try:
                # Streamlit logs, once a process and with a stack trace, that a
                # widget with a default also got a Session State value: here
                # that is the point, not a mistake.
                from streamlit.elements.lib import policies

                policies._shown_default_value_warning = True
            except Exception:
                pass
        before = _widget_keys_drawn()
        try:
            render()
        except Exception:
            if not restored:
                raise
            # A value put back may no longer fit its widget (a slider whose
            # range moved since): reopen the tab fresh rather than fail.
            for key in restored:
                st.session_state.pop(key, None)
            keep.pop(label, None)
            st.rerun()
        except BaseException:
            # st.rerun / st.stop from the tab, or a click cut the run short:
            # add what was drawn so far, the rest is still in Session State.
            after = _widget_keys_drawn()
            if before is not None and after is not None:
                keep.setdefault(label, {}).update(_kept_values(after - before))
            raise
        after = _widget_keys_drawn()
        if before is None or after is None:
            keep.pop(label, None)  # what the tab drew is unknown: remember nothing
            return
        drawn = after - before
        keep[label] = _kept_values(drawn)
        for key in restored:
            if key not in drawn:  # no longer on the tab: as if never drawn
                st.session_state.pop(key, None)
