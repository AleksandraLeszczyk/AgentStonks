"""Choosing where orders go, and refusing to route them anywhere by accident.

One function matters here: `resolve_broker` turns a requested trading mode into
an actual `Broker`, or refuses and says why. Everything else is the refusing.

The asymmetry is deliberate. Falling back from a real venue to the local ledger
is always safe -- the worst case is a simulated trade the user thought was real,
which is visible the moment they look at their Alpaca account. Falling the other
way is not recoverable: a live order cannot be un-sent. So every failure here
degrades toward simulation, and live trading is reachable only when
LIVE_TRADING_ENV_FLAG is set in the environment.

That gate lives outside the app on purpose. An agent loop that starts itself on
a timer must not be able to reach the live account just because the process is
running; arming it is a thing the user does to the environment, not something
any code path here can do for itself. Each broker's live account has a flag of
its own (LIVE_TRADING_ENV_FLAGS).

Interactive Brokers adds a check Alpaca does not need. An Alpaca key pair is
paper or live by the host it belongs to; a TWS / IB Gateway login is whatever
account it is logged in to, and the port the app connects to proves nothing.
So an IBKR venue is resolved only once the account id the gateway reports
agrees with the choice -- paper ids start with "D" -- and refused, toward
simulation, when it does not.
"""
from __future__ import annotations

import logging
import os

import requests

from . import connectivity, ibkr_trading
from .broker import AlpacaBroker, Broker, IbkrBroker, PaperBroker
from .config import (
    DEFAULT_TRADING_MODE,
    IBKR_DEFAULT_CLIENT_ID,
    IBKR_DEFAULT_HOST,
    IBKR_LIVE_PORTS,
    IBKR_PAPER_PORTS,
    LIVE_TRADING_ENV_FLAG,
    LIVE_TRADING_ENV_FLAGS,
    TRADING_MODES,
)
from .ibkr_trading import IbkrConnection, IbkrError, is_paper_account
from .trading_rest import TradingCredentials, TradingError, get_account

logger = logging.getLogger(__name__)

MODE_LABELS: dict[str, str] = {
    "local": "Local simulation (no orders sent)",
    "alpaca_paper": "Alpaca paper account (real orders, fake money)",
    "alpaca_live": "Alpaca LIVE account (real orders, real money)",
    "ibkr_paper": "IBKR paper account (real orders, fake money)",
    "ibkr_live": "IBKR LIVE account (real orders, real money)",
}

ALPACA_MODES: tuple[str, ...] = ("alpaca_paper", "alpaca_live")
IBKR_MODES: tuple[str, ...] = ("ibkr_paper", "ibkr_live")
# Real money. Each needs its own LIVE_TRADING_ENV_FLAGS flag.
LIVE_MODES: tuple[str, ...] = tuple(LIVE_TRADING_ENV_FLAGS)

# Env vars per venue. Paper and live are separate Alpaca accounts with separate
# key pairs.
ENV_KEYS: dict[str, tuple[str, str]] = {
    "alpaca_paper": ("ALPACA_PAPER_API_KEY", "ALPACA_PAPER_SECRET"),
    "alpaca_live": ("ALPACA_LIVE_API_KEY", "ALPACA_LIVE_SECRET"),
}

# Paper -- and ONLY paper -- may fall back to the market-data credentials. An
# Alpaca paper key is usually the same key people already have in
# ALPACA_API_KEY, and making them paste it a second time buys nothing: the worst
# case is a data-only or live key that the paper host rejects with a 401, which
# degrades to local simulation like any other misconfiguration.
#
# Live gets no such fallback, deliberately. If someone's ALPACA_API_KEY happened
# to be a live key, an inherited credential would mean the difference between
# simulated and real money came down to which variable was already set — and
# that is precisely the accident the two gates above exist to prevent. Live
# credentials must be named as live credentials.
PAPER_FALLBACK_ENV: tuple[str, str] = ("ALPACA_API_KEY", "ALPACA_SECRET")


def live_flag_for(mode: str) -> str:
    """The environment variable that arms `mode`'s live account."""
    return LIVE_TRADING_ENV_FLAGS.get(mode, LIVE_TRADING_ENV_FLAG)


def live_trading_enabled(mode: str = "alpaca_live") -> bool:
    """Whether the environment permits live trading on `mode`'s broker."""
    return os.getenv(live_flag_for(mode), "").strip().lower() in ("1", "true", "yes", "on")


def is_live_mode(mode: str) -> bool:
    return mode in LIVE_MODES


# --- Interactive Brokers ----------------------------------------------------------

# Where each IBKR venue's gateway is. Paper and live are separate logins (IB
# Gateway and TWS each listen on a paper and a live port), with separate
# account ids, so each has its own port and account variable; host and client
# id are shared.
IBKR_PORT_ENV: dict[str, str] = {"ibkr_paper": "IBKR_PAPER_PORT", "ibkr_live": "IBKR_LIVE_PORT"}
IBKR_ACCOUNT_ENV: dict[str, str] = {
    "ibkr_paper": "IBKR_PAPER_ACCOUNT", "ibkr_live": "IBKR_LIVE_ACCOUNT",
}
IBKR_HOST_ENV = "IBKR_HOST"
IBKR_CLIENT_ID_ENV = "IBKR_CLIENT_ID"


def ibkr_connection_for(mode: str) -> IbkrConnection:
    """Where `mode`'s gateway is, from the environment. Raises ValueError on a
    port or client id that is not a number."""
    live = mode == "ibkr_live"
    port_var = IBKR_PORT_ENV[mode]
    raw_port = os.getenv(port_var, "").strip()
    raw_id = os.getenv(IBKR_CLIENT_ID_ENV, "").strip()
    try:
        ports = (int(raw_port),) if raw_port else (IBKR_LIVE_PORTS if live else IBKR_PAPER_PORTS)
        client_id = int(raw_id) if raw_id else IBKR_DEFAULT_CLIENT_ID
    except ValueError:
        raise ValueError(
            f"{port_var}={raw_port!r} / {IBKR_CLIENT_ID_ENV}={raw_id!r} must be whole numbers"
        ) from None
    return IbkrConnection(
        host=os.getenv(IBKR_HOST_ENV, "").strip() or IBKR_DEFAULT_HOST,
        ports=ports,
        client_id=client_id,
        account=os.getenv(IBKR_ACCOUNT_ENV[mode], "").strip().upper(),
        live=live,
    )


def verify_ibkr_account(client) -> "tuple[bool, str]":
    """Can this IBKR account be read right now? Returns (ok, message)."""
    try:
        state = client.account_state()
    except IbkrError as exc:
        return False, str(exc)
    converted = (
        f" (converted from {state['currency']})"
        if state.get("currency") and state["currency"] != "USD" else ""
    )
    return True, (
        f"{client.conn.venue} account {state['account']} ready on "
        f"{client.conn.host}:{client.port} — cash ${state['cash']:,.2f}, net "
        f"liquidation ${state['equity']:,.2f}{converted}"
    )


def _sentence(text: str) -> str:
    text = str(text).strip()
    return text if text.endswith((".", "?", "!")) else text + "."


def _resolve_ibkr(mode: str) -> "tuple[Broker, str, str]":
    """An IBKR venue, once the gateway answers and is logged in to the kind of
    account picked. Every refusal falls back to local simulation."""
    label = MODE_LABELS[mode]
    try:
        conn = ibkr_connection_for(mode)
    except ValueError as exc:
        return PaperBroker(), "local", f"{label}: {_sentence(exc)} Falling back to local simulation."
    try:
        client = ibkr_trading.client_for(conn)
        client.connect()
    except IbkrError as exc:
        return PaperBroker(), "local", f"{_sentence(exc)} Falling back to local simulation."

    account = client.account
    where = f"{conn.host}:{client.port}"
    if is_paper_account(account) == conn.live:
        # Closed, so no connection to an account nobody chose stays open.
        ibkr_trading.release(client)
        if conn.live:
            reason = (
                f"IBKR LIVE refused: the gateway at {where} is logged in to {account}, "
                "a PAPER account. Pick IBKR paper for it, or point "
                f"{IBKR_PORT_ENV['ibkr_live']} at the live login."
            )
        else:
            reason = (
                f"IBKR paper refused: the gateway at {where} is logged in to {account}, "
                "a LIVE account — real money — and nothing was sent to it. Log it in "
                f"to your paper account, or arm ({live_flag_for('ibkr_live')}) and pick "
                "IBKR LIVE."
            )
        return PaperBroker(), "local", f"{reason} Falling back to local simulation."

    ok, message = verify_ibkr_account(client)
    if not ok:
        return PaperBroker(), "local", f"{_sentence(message)} Falling back to local simulation."
    if conn.live:
        logger.warning(
            "LIVE TRADING ARMED — orders will be sent to IBKR account %s", account
        )
    return IbkrBroker(client), mode, message


def credentials_for(mode: str) -> TradingCredentials:
    """Trading credentials for a venue, from its own environment variables.

    Paper falls back to the market-data pair when its own is unset; live never
    does. See PAPER_FALLBACK_ENV.
    """
    key_var, secret_var = ENV_KEYS.get(mode, ("", ""))
    key = os.getenv(key_var, "").strip()
    secret = os.getenv(secret_var, "").strip()
    if mode == "alpaca_paper" and not (key and secret):
        fallback_key, fallback_secret = PAPER_FALLBACK_ENV
        key = os.getenv(fallback_key, "").strip()
        secret = os.getenv(fallback_secret, "").strip()
    return TradingCredentials(key=key, secret=secret, live=(mode == "alpaca_live"))


class VenueUnreachable(Exception):
    """The venue could not be asked: no connection, a timeout, or Alpaca
    itself down or busy (5xx, 429). Not a refusal, so not a reason to fall
    back to local simulation -- that would open a simulated ledger in place of
    the real account's day over a dropped Wi-Fi. The caller waits for the
    connection instead (`ui._wait_for_connection`). 2026-12-15: this was a
    `requests.ConnectionError` escaping into the Agent tab."""


def _transient(status: "int | None") -> bool:
    return status is not None and (status >= 500 or status == 429)


def verify_account(creds: TradingCredentials) -> "tuple[bool, str]":
    """Can we actually trade this account right now? Returns (ok, message).

    Checked before any order rather than discovered on the first one: a blocked
    or restricted account rejects every order it is sent, and finding that out
    from a strategy's first entry is a worse way to learn it.

    Raises VenueUnreachable when the account could not be asked at all.
    """
    try:
        account = get_account(creds)
    except TradingError as exc:
        if _transient(getattr(exc, "status", None)):
            raise VenueUnreachable(str(exc)) from exc
        return False, str(exc)
    except (requests.ConnectionError, requests.Timeout) as exc:
        raise VenueUnreachable(
            f"{creds.venue} did not answer ({connectivity.describe(exc)})"
        ) from exc
    except requests.RequestException as exc:
        return False, f"{creds.venue} account check failed: {exc}"
    if account.get("trading_blocked") or account.get("account_blocked"):
        return False, f"{creds.venue} account is blocked from trading (status {account.get('status')})"
    cash = account.get("cash")
    equity = account.get("equity")
    return True, (
        f"{creds.venue} account ready — status {account.get('status')}, "
        f"cash ${float(cash or 0):,.2f}, equity ${float(equity or 0):,.2f}"
    )


def resolve_broker(mode: str) -> "tuple[Broker, str, str]":
    """Turn a requested mode into (broker, effective_mode, message).

    `effective_mode` is what the caller actually got, which is not always what
    it asked for: every refusal below returns the local simulation instead, so
    a misconfigured venue produces simulated trades and a clear message rather
    than an exception in the middle of a strategy's entry.

    An Alpaca account that cannot be reached is not a refusal: that raises
    VenueUnreachable, for the caller to wait on.
    """
    if mode not in TRADING_MODES:
        mode = DEFAULT_TRADING_MODE

    if mode == "local":
        return PaperBroker(), "local", "Local simulation — no orders leave this app."

    if is_live_mode(mode) and not live_trading_enabled(mode):
        return (
            PaperBroker(), "local",
            f"LIVE trading refused: {live_flag_for(mode)} is not set in the "
            "environment. Falling back to local simulation.",
        )

    if mode in IBKR_MODES:
        return _resolve_ibkr(mode)

    creds = credentials_for(mode)
    if not creds.configured:
        key_var, secret_var = ENV_KEYS[mode]
        extra = (
            f" (or {PAPER_FALLBACK_ENV[0]} / {PAPER_FALLBACK_ENV[1]}, if those are "
            "your paper keys)"
            if mode == "alpaca_paper"
            else ""
        )
        return (
            PaperBroker(), "local",
            f"{MODE_LABELS[mode]} needs {key_var} and {secret_var} in the "
            f"environment{extra}. Falling back to local simulation.",
        )

    ok, message = verify_account(creds)
    if not ok:
        return PaperBroker(), "local", f"{message} Falling back to local simulation."

    broker = AlpacaBroker(creds)
    if mode == "alpaca_live":
        logger.warning("LIVE TRADING ARMED — orders will be sent to the real account")
    return broker, mode, message
