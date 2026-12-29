"""Websocket connection to Kraken that reconnects by itself."""

import asyncio
import json
import logging
import random
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any

import websockets

from lob.config import Config
from lob.messages import ControlMessage, parse_message

log = logging.getLogger(__name__)

SILENCE_TIMEOUT_S = 30.0
SNAPSHOT_TIMEOUT_S = 30.0
HEALTHY_AFTER_S = 60.0
MAX_BACKOFF_S = 60.0
MIN_RESYNC_INTERVAL_S = 10.0


def backoff_delay(attempt: int) -> float:
    """Seconds to wait before reconnect number ``attempt`` (from 0).

    Doubles from 1 s up to 60 s. The random part keeps many clients from reconnecting in
    step after an outage.
    """
    longest = min(MAX_BACKOFF_S, 2.0 ** min(attempt, 10))
    return random.uniform(max(1.0, longest / 2), longest)


class _Reconnect(Exception):
    """The connection is open but no longer useful."""


class KrakenClient:
    """Yields every message as ``(recv_ts, raw_text)`` across reconnects.

    ``on_disconnect`` is called with a reason each time a connection is lost, before the
    next message is yielded.
    """

    def __init__(
        self,
        config: Config,
        on_disconnect: Callable[[str], None],
        connect: Callable[..., Any] = websockets.connect,
    ) -> None:
        self._config = config
        self._on_disconnect = on_disconnect
        self._connect = connect
        self._ws: Any = None
        self._snapshot_deadlines: dict[str, float] = {}
        self._last_resync: dict[str, float] = {}
        self._reconnect_reason: str | None = None

    async def messages(self) -> AsyncIterator[tuple[datetime, str]]:
        attempt = 0
        while True:
            connected_at = None
            try:
                # A short close timeout leaves time to save data after SIGTERM.
                async with self._connect(self._config.url, close_timeout=2) as ws:
                    connected_at = last_message = time.monotonic()
                    next_ping = connected_at + self._config.ping_interval_s
                    self._ws = ws
                    self._reconnect_reason = None
                    log.info("connected to %s", self._config.url)
                    await self._subscribe(self._config.symbols)

                    while True:
                        now = time.monotonic()
                        self._check_health(now, last_message)
                        if now >= next_ping:
                            await ws.send(json.dumps({"method": "ping"}))
                            next_ping = now + self._config.ping_interval_s
                        wake = min(
                            next_ping,
                            last_message + SILENCE_TIMEOUT_S,
                            *self._snapshot_deadlines.values(),
                        )
                        try:
                            async with asyncio.timeout(max(0.0, wake - now)):
                                raw = await ws.recv()
                        except TimeoutError:
                            continue
                        recv_ts = datetime.now(UTC)
                        last_message = time.monotonic()
                        text = raw.decode() if isinstance(raw, bytes) else raw
                        await self._track_subscriptions(text)
                        yield recv_ts, text
            except _Reconnect as exc:
                reason = str(exc)
            except (websockets.WebSocketException, OSError) as exc:
                reason = "disconnect"
                log.warning("connection lost: %r", exc)

            self._ws = None
            self._snapshot_deadlines.clear()
            self._on_disconnect(reason)
            if connected_at is not None and time.monotonic() - connected_at >= HEALTHY_AFTER_S:
                attempt = 0
            delay = backoff_delay(attempt)
            attempt += 1
            log.warning("reconnecting in %.1f s (%s)", delay, reason)
            await asyncio.sleep(delay)

    async def resubscribe(self, symbol: str) -> None:
        """Ask for a fresh snapshot of one symbol."""
        now = time.monotonic()
        previous = self._last_resync.get(symbol)
        self._last_resync[symbol] = now
        if previous is not None and now - previous < MIN_RESYNC_INTERVAL_S:
            # Resubscribing did not help. Reconnecting adds a growing delay, so a lasting
            # problem does not turn into a flood of requests.
            self._reconnect_reason = "repeated_mismatch"
            return
        params = {"channel": "book", "symbol": [symbol], "depth": self._config.depth}
        try:
            await self._ws.send(json.dumps({"method": "unsubscribe", "params": params}))
        except websockets.WebSocketException:
            self._reconnect_reason = "disconnect"
            return
        self._snapshot_deadlines[symbol] = now + SNAPSHOT_TIMEOUT_S

    def _check_health(self, now: float, last_message: float) -> None:
        if self._reconnect_reason is not None:
            raise _Reconnect(self._reconnect_reason)
        if now - last_message >= SILENCE_TIMEOUT_S:
            raise _Reconnect("silence")
        if any(now >= deadline for deadline in self._snapshot_deadlines.values()):
            raise _Reconnect("no_snapshot")

    async def _subscribe(self, symbols: tuple[str, ...]) -> None:
        params = {"channel": "book", "symbol": list(symbols), "depth": self._config.depth}
        await self._ws.send(json.dumps({"method": "subscribe", "params": params}))
        deadline = time.monotonic() + SNAPSHOT_TIMEOUT_S
        self._snapshot_deadlines.update(dict.fromkeys(symbols, deadline))

    async def _track_subscriptions(self, text: str) -> None:
        # Updates are nearly all of the traffic and never matter here.
        if '"method"' not in text and '"snapshot"' not in text:
            return
        try:
            parsed = parse_message(text)
        except ValueError:
            return  # the consumer reports it
        if not isinstance(parsed, ControlMessage):
            for msg in parsed:
                if msg.type == "snapshot":
                    self._snapshot_deadlines.pop(msg.symbol, None)
            return
        if parsed.kind in ("subscribe", "unsubscribe"):
            if not parsed.payload.get("success"):
                log.error("%s failed: %s", parsed.kind, parsed.payload.get("error"))
                raise _Reconnect(f"{parsed.kind}_failed")
            if parsed.kind == "unsubscribe":
                # Subscribing only after the acknowledgement keeps updates from the old
                # subscription from arriving after the new snapshot.
                await self._subscribe((parsed.payload["result"]["symbol"],))
