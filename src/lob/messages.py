"""Typed messages for Kraken's websocket v2 book channel, and their parser.

Numbers are parsed as ``Decimal`` to keep the exact digits Kraken sent, which the
checksum depends on.

>>> msgs = parse_message(
...     '{"channel":"book","type":"update","data":[{"symbol":"BTC/USD",'
...     '"bids":[],"asks":[{"price":45285.2,"qty":0.00100000}],'
...     '"checksum":123,"timestamp":"2023-10-06T17:35:55.440295Z"}]}'
... )
>>> str(msgs[0].asks[0].qty)
'0.00100000'
>>> parse_message('{"channel":"heartbeat"}').kind
'heartbeat'
"""

import json
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

_BOOK_TYPES = ("snapshot", "update")
_MAX_CHECKSUM = 2**32 - 1


@dataclass(frozen=True, slots=True)
class Level:
    """One price level: a price and the total quantity resting at it."""

    price: Decimal
    qty: Decimal


@dataclass(frozen=True, slots=True)
class BookMessage:
    """One book snapshot or update for one symbol.

    ``bids`` and ``asks`` are in the order Kraken sent them. In an update they
    hold only the levels that changed, and either can be empty. ``checksum`` is
    Kraken's CRC32 of the top 10 levels per side *after* this message is
    applied. ``timestamp`` is timezone-aware UTC, or ``None`` when the message
    has no timestamp (the sample in Kraken's checksum guide has none; live
    messages always do).
    """

    type: Literal["snapshot", "update"]
    symbol: str
    bids: tuple[Level, ...]
    asks: tuple[Level, ...]
    checksum: int
    timestamp: datetime | None


@dataclass(frozen=True, slots=True)
class ControlMessage:
    """Any message that is not book data.

    ``kind`` is the message's ``channel`` (``"heartbeat"``, ``"status"``) or,
    for replies to our requests, its ``method`` (``"subscribe"``, ``"pong"``).
    It is ``"unknown"`` when the message has neither. ``payload`` is the whole
    decoded message.
    """

    kind: str
    payload: dict[str, Any]


def parse_message(text: str) -> list[BookMessage] | ControlMessage:
    """Turn one raw websocket message into typed objects.

    Returns a list of :class:`BookMessage` (one per entry in ``data``) for
    book-channel messages, and a :class:`ControlMessage` for everything else.

    Raises ``ValueError`` if the text is not a JSON object, or if it is a book
    message with a missing or invalid field.
    """
    try:
        obj = json.loads(text, parse_float=Decimal)
    except json.JSONDecodeError as exc:
        raise ValueError(f"message is not valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"message must be a JSON object, got {type(obj).__name__}")

    if obj.get("channel") == "book":
        return _parse_book(obj)

    kind = obj.get("channel") or obj.get("method") or "unknown"
    return ControlMessage(kind=str(kind), payload=obj)


def _parse_book(obj: dict[str, Any]) -> list[BookMessage]:
    msg_type = obj.get("type")
    if msg_type not in _BOOK_TYPES:
        raise ValueError(f"book message has invalid type {msg_type!r}; expected {_BOOK_TYPES}")

    data = obj.get("data")
    if not isinstance(data, list) or not data:
        raise ValueError("book message 'data' must be a non-empty array")

    return [_parse_book_entry(msg_type, entry) for entry in data]


def _parse_book_entry(msg_type: str, entry: Any) -> BookMessage:
    if not isinstance(entry, dict):
        raise ValueError(f"book data entry must be an object, got {type(entry).__name__}")

    symbol = entry.get("symbol")
    if not isinstance(symbol, str) or not symbol:
        raise ValueError(f"book data entry has invalid symbol {symbol!r}")

    checksum = entry.get("checksum")
    if isinstance(checksum, bool) or not isinstance(checksum, int):
        raise ValueError(f"{symbol}: checksum must be an integer, got {checksum!r}")
    if not 0 <= checksum <= _MAX_CHECKSUM:
        raise ValueError(f"{symbol}: checksum {checksum} is outside the unsigned 32-bit range")

    return BookMessage(
        type=msg_type,  # type: ignore[arg-type]  # checked against _BOOK_TYPES by the caller
        symbol=symbol,
        bids=_parse_levels(entry, "bids", symbol),
        asks=_parse_levels(entry, "asks", symbol),
        checksum=checksum,
        timestamp=_parse_timestamp(entry.get("timestamp"), symbol),
    )


def _parse_levels(entry: dict[str, Any], side: str, symbol: str) -> tuple[Level, ...]:
    raw_levels = entry.get(side)
    if not isinstance(raw_levels, list):
        raise ValueError(f"{symbol}: '{side}' must be an array, got {raw_levels!r}")

    levels = []
    for raw in raw_levels:
        if not isinstance(raw, dict) or "price" not in raw or "qty" not in raw:
            raise ValueError(f"{symbol}: {side} level must have 'price' and 'qty', got {raw!r}")
        price = _to_decimal(raw["price"], f"{symbol} {side} price")
        qty = _to_decimal(raw["qty"], f"{symbol} {side} qty")
        if price <= 0:
            raise ValueError(f"{symbol}: {side} price must be positive, got {price}")
        if qty < 0:
            raise ValueError(f"{symbol}: {side} qty must not be negative, got {qty}")
        levels.append(Level(price=price, qty=qty))
    return tuple(levels)


def _to_decimal(value: Any, what: str) -> Decimal:
    """Convert a decoded JSON value to ``Decimal`` without losing its digits.

    The live feed sends JSON numbers, which ``parse_float=Decimal`` has already
    turned into ``Decimal``. Whole numbers arrive as ``int``. Kraken's checksum
    guide writes the values as strings, so those are accepted too.
    """
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, bool):
        raise ValueError(f"{what} must be a number, got {value!r}")
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, str):
        try:
            result = Decimal(value)
        except InvalidOperation:
            raise ValueError(f"{what} is not a number: {value!r}") from None
    else:
        raise ValueError(f"{what} must be a number, got {value!r}")

    if not result.is_finite():
        raise ValueError(f"{what} must be finite, got {value!r}")
    return result


def _parse_timestamp(value: Any, symbol: str) -> datetime | None:
    """Parse an RFC3339 timestamp such as ``2023-10-06T17:35:55.440295Z``."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{symbol}: timestamp must be a string, got {value!r}")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{symbol}: timestamp is not RFC3339: {value!r}") from None
    if parsed.tzinfo is None:
        raise ValueError(f"{symbol}: timestamp has no timezone: {value!r}")
    return parsed
