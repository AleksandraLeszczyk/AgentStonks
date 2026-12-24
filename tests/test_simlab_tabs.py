"""SimLab and ML Lab draw only the open tab, and a tab's widgets reopen as they
were left.

`st.tabs(on_change="rerun")` runs every `with tab:` body unless it is gated on
`tab.open`, and once gated, Streamlit drops the state of the widgets a run does
not draw. `shared_ui.draw_tab` gates each tab and writes its keyed widgets back when it
reopens; these drive it through two small tabs in an AppTest.
"""

from __future__ import annotations


import pytest

from ml_lab import app as ml_app
from simlab import app as sim_app


def _two_tabs():
    import streamlit as st

    from simlab import shared_ui

    def tab_a():
        st.session_state["a_draws"] = st.session_state.get("a_draws", 0) + 1
        st.text_input("Name", key="a_name")
        st.number_input("Cash", value=1.0, key="a_cash")
        st.multiselect("Pick", ["p", "q", "r"], default=["p"], key="a_pick")
        if st.checkbox("Judge", key="a_judge"):
            st.selectbox("Provider", ["x", "y"], key="a_provider")
        st.slider("Width", 0.0, float(st.session_state.get("max_width", 5.0)), 1.0,
                  key="a_width")
        if st.button("Go", key="a_go"):
            st.session_state["went"] = st.session_state.get("went", 0) + 1
        st.button("Reset", key="a_reset",
                  on_click=lambda: st.session_state.pop("a_name", None))

    def tab_b():
        st.session_state["b_draws"] = st.session_state.get("b_draws", 0) + 1
        st.text_input("Other", key="b_other")
        st.button("Forget A's name", key="b_forget",
                  on_click=shared_ui.forget_kept, args=(["a_name"],))

    shared_ui.refresh_tab_keep()
    a, b = st.tabs(["A", "B"], key="tab", on_change="rerun")
    shared_ui.draw_tab("A", a, tab_a)
    shared_ui.draw_tab("B", b, tab_b)


def _run(app):
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def _switch(app, label):
    app.session_state["tab"] = label
    return _run(app)


@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest

    return _run(AppTest.from_function(_two_tabs, default_timeout=30))


def _a_values(app):
    return {
        "name": app.text_input(key="a_name").value,
        "cash": app.number_input(key="a_cash").value,
        "pick": app.multiselect(key="a_pick").value,
        "judge": app.checkbox(key="a_judge").value,
        "width": app.slider(key="a_width").value,
    }


class TestHiddenTabs:
    def test_only_the_open_tab_is_drawn(self, app):
        assert app.session_state["a_draws"] == 1
        assert "b_draws" not in app.session_state
        _switch(app, "B")
        assert app.session_state["a_draws"] == 1 and app.session_state["b_draws"] == 1

    @pytest.mark.parametrize("app_module, tabs", [
        (sim_app, sim_app.SIMLAB_TABS), (ml_app, ml_app.ML_LAB_TABS),
    ], ids=["simlab", "ml_lab"])
    def test_every_tab_is_drawn_through_the_gate(self, app_module, tabs, monkeypatch):
        from streamlit.testing.v1 import AppTest

        draws, ticks = [], []
        monkeypatch.setattr(app_module, "repair_incomplete_store", lambda: None)
        if app_module is sim_app:
            monkeypatch.setattr(sim_app, "_tick_pipeline", lambda: ticks.append(1))
        renderers = [name for name in vars(app_module)
                     if (name.startswith("render_") and name.endswith("_tab"))
                     or name == "model_catalogue_panel"]
        for name in renderers:
            monkeypatch.setattr(app_module, name, lambda name=name: draws.append(name))
        page = AppTest.from_string(f"from {app_module.__name__} import build_ui\nbuild_ui()")
        _run(page)
        for label in tabs[1:]:
            page.session_state[app_module.TAB_STATE_KEY] = label
            _run(page)
        assert len(draws) == len(tabs) == len(set(draws))
        assert len(ticks) == (len(tabs) if app_module is sim_app else 0)


class TestTheSplit:
    """Which tabs each app has, left to right (2026-12-13, the user's)."""

    @staticmethod
    def _names(tabs):
        return [label.split(": ", 1)[1] for label in tabs]

    def test_ml_lab_is_the_models(self):
        assert self._names(ml_app.ML_LAB_TABS) == [
            "Insights", "Models", "Tuning", "Drift", "Datasets"]

    def test_simlab_is_the_simulations(self):
        assert self._names(sim_app.SIMLAB_TABS) == [
            "Agents", "Insights", "Custom analysis", "Datasets", "Simulate", "Results"]

    def test_both_draw_one_datasets_tab(self):
        assert sim_app.render_datasets_tab is ml_app.render_datasets_tab
        assert sim_app.sim_data is ml_app.sim_data

    def test_simlab_still_simulates_apple_trader_and_orchestra(self):
        assert {"apple_trader", "orchestra"} <= set(sim_app._testable_agents())

class TestWidgetsReopenAsLeft:
    def test_values_come_back_after_a_switch(self, app):
        app.text_input(key="a_name").set_value("hello")
        app.number_input(key="a_cash").set_value(5.0)
        app.multiselect(key="a_pick").set_value(["q", "r"])
        app.checkbox(key="a_judge").check()
        app.slider(key="a_width").set_value(2.5)
        _run(app)
        app.selectbox(key="a_provider").set_value("y")
        _run(app)

        _switch(app, "B")
        assert "a_name" not in app.session_state  # Streamlit dropped it
        _switch(app, "A")

        assert _a_values(app) == {
            "name": "hello", "cash": 5.0, "pick": ["q", "r"], "judge": True, "width": 2.5,
        }
        assert app.selectbox(key="a_provider").value == "y"

    def test_an_edit_sent_with_the_switch_is_kept(self, app):
        app.text_input(key="a_name").set_value("typed last")
        _switch(app, "B")
        _switch(app, "A")
        assert app.text_input(key="a_name").value == "typed last"

    def test_each_tab_keeps_its_own(self, app):
        app.text_input(key="a_name").set_value("a")
        _switch(app, "B")
        app.text_input(key="b_other").set_value("b")
        _switch(app, "A")
        _switch(app, "B")
        assert app.text_input(key="b_other").value == "b"
        _switch(app, "A")
        assert app.text_input(key="a_name").value == "a"

    def test_a_widget_the_tab_had_hidden_opens_fresh(self, app):
        """Only what was on screen when the tab closed comes back: the provider
        was off screen, so it is seeded again, as it was before tabs were gated."""
        app.checkbox(key="a_judge").check()
        _run(app)
        app.selectbox(key="a_provider").set_value("y")
        _run(app)
        app.checkbox(key="a_judge").uncheck()
        _run(app)
        _switch(app, "B")
        _switch(app, "A")
        app.checkbox(key="a_judge").check()
        _run(app)
        assert app.selectbox(key="a_provider").value == "x"

    def test_a_button_is_not_pressed_again(self, app):
        app.button(key="a_go").click()
        _run(app)
        assert app.session_state["went"] == 1
        _switch(app, "B")
        _switch(app, "A")
        _run(app)
        assert app.session_state["went"] == 1


class TestResets:
    def test_a_reset_on_the_open_tab_is_not_undone(self, app):
        app.text_input(key="a_name").set_value("hello")
        _run(app)
        app.button(key="a_reset").click()
        _run(app)
        assert app.text_input(key="a_name").value == ""
        _switch(app, "B")
        _switch(app, "A")
        assert app.text_input(key="a_name").value == ""

    def test_forget_kept_reaches_a_hidden_tab(self, app):
        """What "Delete all runs" does to the Insights filters while Results is open."""
        app.text_input(key="a_name").set_value("hello")
        _switch(app, "B")
        app.button(key="b_forget").click()
        _run(app)
        _switch(app, "A")
        assert app.text_input(key="a_name").value == ""


class TestSafety:
    def test_a_value_that_no_longer_fits_reopens_the_tab_fresh(self, app):
        app.slider(key="a_width").set_value(4.5)
        app.text_input(key="a_name").set_value("kept until the slider failed")
        _switch(app, "B")
        app.session_state["max_width"] = 3.0  # the slider's range moved meanwhile
        _switch(app, "A")
        assert app.slider(key="a_width").value == 1.0
        assert app.text_input(key="a_name").value == ""

    def test_without_streamlits_internals_a_tab_just_opens_fresh(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        monkeypatch.setattr("agent_stonks.tab_state._widget_keys_drawn", lambda: None)
        app = _run(AppTest.from_function(_two_tabs, default_timeout=30))
        app.text_input(key="a_name").set_value("hello")
        _run(app)
        assert app.text_input(key="a_name").value == "hello"  # the open tab works
        _switch(app, "B")
        _switch(app, "A")
        assert app.text_input(key="a_name").value == ""

    def test_internals_lost_mid_session_leave_the_values_on_screen(self, app, monkeypatch):
        """A value put back is kept on screen even when what the tab drew can
        no longer be told; only the remembering stops."""
        app.text_input(key="a_name").set_value("hello")
        _switch(app, "B")
        monkeypatch.setattr("agent_stonks.tab_state._widget_keys_drawn", lambda: None)
        _switch(app, "A")
        assert app.text_input(key="a_name").value == "hello"
        _switch(app, "B")
        _switch(app, "A")
        assert app.text_input(key="a_name").value == ""

    def test_an_error_in_a_tab_is_still_shown(self):
        """The fresh-reopen retry is only for restored values: a tab's own
        error, with nothing put back, reaches the page as before."""
        from streamlit.testing.v1 import AppTest

        def broken():
            import streamlit as st

            from simlab import shared_ui

            def fail():
                raise ValueError("the tab's own bug")

            (only,) = st.tabs(["Only"], key="tab", on_change="rerun")
            shared_ui.draw_tab("Only", only, fail)

        app = AppTest.from_function(broken, default_timeout=30)
        app.run()
        assert "the tab's own bug" in app.exception[0].value


def _results_tab():
    import streamlit as st

    from simlab import app as sim_app
    from simlab import shared_ui

    shared_ui.refresh_tab_keep()
    results, other = st.tabs(["Results", "Other"], key="tab", on_change="rerun")
    shared_ui.draw_tab("Results", results, sim_app.render_results_tab)
    shared_ui.draw_tab("Other", other, lambda: st.write("other"))


class TestResultsPicker:
    """The run picker has no key, so it reopens through `last_run_id`."""

    @pytest.fixture(autouse=True)
    def runs(self, monkeypatch):
        records = [
            {"run_id": rid, "dataset": "ds1", "summary": {},
             "config_summary": {"provider": "openai", "model": "gpt-a",
                                "personality": "momentum", "symbols": ["AAPL"]}}
            for rid in ("r1", "r2", "r3")
        ]
        monkeypatch.setattr(sim_app, "stored_runs", lambda: records)
        monkeypatch.setattr(sim_app, "_render_run_filters", lambda runs, prefix: runs)
        monkeypatch.setattr(sim_app, "_render_run", lambda record: None)

    def test_the_chosen_run_is_open_again_after_a_switch(self):
        from streamlit.testing.v1 import AppTest

        app = _run(AppTest.from_function(_results_tab, default_timeout=30))
        assert app.selectbox[0].value == "r1"
        app.selectbox[0].set_value("r2")
        _run(app)
        _switch(app, "Other")
        _switch(app, "Results")
        assert app.selectbox[0].value == "r2"
        assert app.session_state["last_run_id"] == "r2"
