"""The sidebar's Sell everything and stop: drawn clickable whatever the page
knew when it drew the sidebar, and acting on whichever agent runs."""
import threading
import time

import pytest

from agent_stonks import agent, rule_agent, ui
from agent_stonks.agent import stop_agent
from agent_stonks.broker import Broker
from agent_stonks.decisions import DecisionTracker


class Quoted(Broker):
    """A simulated venue at a fixed price, without the network."""

    def get_current_price(self, symbol, key, secret, feed="iex") -> float:
        return 100.0

    def submit_order(self, symbol, side, quantity, price) -> dict:
        return {"status": "filled", "filled_qty": quantity, "filled_price": price}


@pytest.fixture
def shown(monkeypatch):
    said = {name: [] for name in ("info", "success", "warning", "error")}
    for name, texts in said.items():
        monkeypatch.setattr(ui.st, name, lambda text, *a, _t=texts, **k: _t.append(text))
    return said


@pytest.fixture
def state():
    app = ui.AppState()
    app.set_symbols(["AAPL", "MU"])
    yield app
    stop_agent(app)


def _buttons_app():
    from agent_stonks import ui

    ui._agent_buttons()


def test_drawn_clickable_before_any_ledger():
    """The sidebar is drawn before the Agent tab acts on ▶ Start Agent, and
    nothing redraws it after: drawn disabled for want of a ledger, it stayed
    grey all day after the day's first start (2026-12-03, Orchestra)."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_buttons_app).run()
    assert not at.exception
    assert at.button(key="agent_sell_all_stop").disabled is False


def test_with_no_ledger_it_says_why_nothing_was_sold(state, shown):
    ui._sell_everything(state)
    assert shown["info"] and "no ledger yet" in shown["info"][0]
    assert not shown["success"] and not shown["error"]


def _stand_in_loop(state, stop_event):
    """A loop's wind-down: a moment after it is asked to stop, like a cycle
    in flight, it clears the running flag."""
    stop_event.wait()
    time.sleep(0.1)
    state.agent_running = False


def _start_llm(monkeypatch, state, tracker):
    monkeypatch.setattr(
        agent, "_agent_loop", lambda state, tracker, *args: _stand_in_loop(state, args[-2])
    )
    agent.launch_agent(state, tracker, ["AAPL", "MU"], "k", personality="momentum")


def _start_rule_agent(key):
    def start(monkeypatch, state, tracker):
        rule_agent.launch(
            state, tracker, key, ["AAPL", "MU"],
            target=lambda state, stop_event: _stand_in_loop(state, stop_event),
            args=(state,), stop_agent=stop_agent,
        )
    return start


@pytest.mark.parametrize(
    "start",
    [_start_llm, _start_rule_agent("apple_trader"), _start_rule_agent("orchestra")],
    ids=["llm", "apple_trader", "orchestra"],
)
def test_stops_the_running_agent_and_sells_everything(monkeypatch, state, shown, start):
    tracker = DecisionTracker(starting_cash=10_000.0, broker=Quoted(), trade_cost=0.0)
    tracker.positions = {"AAPL": 5.0, "MU": 2.0}
    state.decision_tracker = tracker
    start(monkeypatch, state, tracker)
    stop_event = state.agent_stop_event
    loop = agent._loop_thread(stop_event)
    assert state.agent_running and loop is not None

    ui._sell_everything(state)

    assert stop_event.is_set() and not state.agent_running
    loop.join(2)
    assert not loop.is_alive()
    assert tracker.snapshot()["positions"] == {"AAPL": 0.0, "MU": 0.0}
    assert shown["success"] == [
        "Agent stopped and sold 5 AAPL @ $100.00, 2 MU @ $100.00."
    ]
    # No buy gets back in after the book was flattened.
    assert tracker.buys_halted
