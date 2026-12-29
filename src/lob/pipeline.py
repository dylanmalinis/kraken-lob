"""Turns raw messages into verified table rows. Live data and recordings both go through here."""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

from lob.book import OrderBook
from lob.messages import BookMessage, ControlMessage, Level, parse_message
from lob.metrics import Metrics
from lob.writer import LEVELS, ParquetWriter

log = logging.getLogger(__name__)

# Kraken sends a heartbeat about once a second, so a longer silence means lost time, such
# as a sleeping computer.
MAX_SILENCE = timedelta(seconds=30)
_SECOND = timedelta(seconds=1)


@dataclass
class _SymbolState:
    depth: int
    book: OrderBook | None = None  # None while there is no valid book
    segment_id: str = ""
    next_second: datetime | None = None
    last_bbo: tuple[Level | None, Level | None] | None = None
    gap: tuple[datetime, str] | None = None
    reconnecting: bool = False


class Processor:
    """Keeps one verified book per symbol and writes its rows.

    A segment is an uninterrupted run of valid data. Its id is the symbol and the time it
    started, which stays unique across files and restarts and is the same every time a
    recording is converted.
    """

    def __init__(self, writer: ParquetWriter, metrics: Metrics, depth: int = 10) -> None:
        self._writer = writer
        self._metrics = metrics
        self._default_depth = depth
        self._states: dict[str, _SymbolState] = {}
        self._last_recv: datetime | None = None

    def handle(self, recv_ts: datetime, text: str) -> list[str]:
        """Process one raw message. Returns the symbols that need a fresh snapshot."""
        if self._last_recv is not None and recv_ts - self._last_recv > MAX_SILENCE:
            self._split_at_silence(recv_ts)
        # Rows are written before the new message is applied, so a row at time t never
        # contains anything received after t. A row for exactly recv_ts has to wait: it
        # should include this message.
        for symbol, state in self._states.items():
            self._write_seconds(symbol, state, before=recv_ts)
        self._last_recv = recv_ts

        invalid = []
        try:
            parsed = parse_message(text)
        except ValueError as exc:
            # The change it carried is lost, and it may not say for which symbol.
            log.error("unreadable message: %s", exc)
            for symbol, state in self._states.items():
                if state.book is not None:
                    self._invalidate(symbol, state, recv_ts, "malformed_message")
                    invalid.append(symbol)
        else:
            if isinstance(parsed, ControlMessage):
                self._read_depth(parsed)
            else:
                invalid = [msg.symbol for msg in parsed if not self._apply(msg, recv_ts)]
        self._writer.advance(recv_ts)
        return invalid

    def disconnected(self, reason: str) -> None:
        """End every segment at the last message received."""
        for symbol, state in self._states.items():
            state.reconnecting = True
            if state.book is not None:
                self._write_seconds(symbol, state, through=self._last_recv)
                self._invalidate(symbol, state, self._last_recv, reason)

    def close(self) -> None:
        """Write what is still pending. A gap that never ended gets no end time."""
        for symbol, state in self._states.items():
            if state.book is not None:
                self._write_seconds(symbol, state, through=self._last_recv)
            if state.gap is not None:
                self._write_gap(symbol, state, None)

    def _state(self, symbol: str) -> _SymbolState:
        return self._states.setdefault(symbol, _SymbolState(self._default_depth))

    def _read_depth(self, msg: ControlMessage) -> None:
        result = msg.payload.get("result")
        if msg.kind == "subscribe" and isinstance(result, dict) and "symbol" in result:
            state = self._state(result["symbol"])
            state.depth = result.get("depth", state.depth)

    def _apply(self, msg: BookMessage, recv_ts: datetime) -> bool:
        """Apply one book message. Returns ``False`` if the book is now known to be wrong."""
        state = self._state(msg.symbol)
        counts = self._metrics.symbols[msg.symbol]
        counts.messages += 1

        if msg.type == "snapshot":
            book = OrderBook(msg.symbol, state.depth)
            book.apply_snapshot(msg)
        elif state.book is None:
            counts.skipped += 1
            return True
        else:
            book = state.book
            book.apply_update(msg)

        if not book.verify(msg.checksum):
            counts.checksum_fail += 1
            log.warning("%s: checksum mismatch at %s", msg.symbol, recv_ts.isoformat())
            self._invalidate(msg.symbol, state, recv_ts, "checksum_mismatch")
            return False
        counts.checksum_pass += 1

        if msg.type == "snapshot":
            self._start_segment(msg.symbol, state, book, recv_ts)
            if state.reconnecting:
                counts.reconnects += 1
                state.reconnecting = False
        self._write_bbo(msg, state, recv_ts)
        return True

    def _start_segment(
        self, symbol: str, state: _SymbolState, book: OrderBook, start: datetime
    ) -> None:
        if state.gap is not None:
            self._write_gap(symbol, state, start)
        state.book = book
        state.segment_id = f"{symbol}-{start:%Y%m%dT%H%M%S.%fZ}"
        state.last_bbo = None
        first = start.replace(microsecond=0)
        if first < start:
            first += _SECOND
        # Never go back over seconds already written, even if the clock was set back.
        state.next_second = max(first, state.next_second or first)

    def _invalidate(self, symbol: str, state: _SymbolState, start: datetime, reason: str) -> None:
        state.book = None
        if state.gap is None:
            state.gap = (start, reason)
            self._metrics.symbols[symbol].gaps += 1
            log.warning("%s: gap from %s (%s)", symbol, start.isoformat(), reason)

    def _split_at_silence(self, recv_ts: datetime) -> None:
        # The connection survived, so the book is still right, but nothing is known about
        # the time in between.
        for symbol, state in self._states.items():
            if state.book is not None:
                book = state.book
                self._write_seconds(symbol, state, through=self._last_recv)
                self._invalidate(symbol, state, self._last_recv, "silence")
                self._start_segment(symbol, state, book, recv_ts)

    def _write_seconds(
        self,
        symbol: str,
        state: _SymbolState,
        *,
        before: datetime | None = None,
        through: datetime | None = None,
    ) -> None:
        if state.book is None:
            return
        while state.next_second < before if before else state.next_second <= through:
            bids, asks = state.book.top(LEVELS)
            ts = state.next_second
            row = (ts, symbol, state.segment_id, *_columns(bids), *_columns(asks))
            self._writer.write("book_1s", symbol, ts, row)
            state.next_second += _SECOND

    def _write_bbo(self, msg: BookMessage, state: _SymbolState, recv_ts: datetime) -> None:
        bbo = (state.book.best_bid, state.book.best_ask)
        if bbo == state.last_bbo:
            return
        state.last_bbo = bbo
        values = [
            value
            for level in bbo
            for value in ((float(level.price), float(level.qty)) if level else (None, None))
        ]
        row = (recv_ts, msg.timestamp, msg.symbol, state.segment_id, *values)
        self._writer.write("bbo", msg.symbol, recv_ts, row)

    def _write_gap(self, symbol: str, state: _SymbolState, end: datetime | None) -> None:
        start, reason = state.gap
        self._writer.write("gaps", symbol, start, (symbol, start, end, reason))
        state.gap = None


def _columns(levels: list[Level]) -> list[float | None]:
    """Prices best first, then quantities, padded with ``None`` for missing levels."""
    padding = [None] * (LEVELS - len(levels))
    prices = [float(level.price) for level in levels]
    quantities = [float(level.qty) for level in levels]
    return [*prices, *padding, *quantities, *padding]
