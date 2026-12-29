"""Replay a real recording through ``OrderBook`` and verify every checksum.

A second test corrupts one quantity to show that a mismatch is caught.
"""

import dataclasses
import gzip
import json
from pathlib import Path

import pytest

from lob.book import OrderBook
from lob.messages import BookMessage, ControlMessage, Level, parse_message

RECORDED_SESSION = Path(__file__).parent / "fixtures" / "recorded_session.jsonl.gz"
DEFAULT_DEPTH = 10

needs_recording = pytest.mark.skipif(
    not RECORDED_SESSION.exists(), reason="recorded session is not in the repository"
)


def load_session() -> tuple[int, list[BookMessage]]:
    """Read the recording. Returns ``(subscribed depth, book messages in order)``."""
    depth = DEFAULT_DEPTH
    messages: list[BookMessage] = []
    with gzip.open(RECORDED_SESSION, "rt", encoding="utf-8") as stream:
        for line in stream:
            parsed = parse_message(json.loads(line)["raw"])
            if isinstance(parsed, ControlMessage):
                if parsed.kind == "subscribe":
                    # The acknowledgement states the depth the recording used.
                    depth = parsed.payload.get("result", {}).get("depth", depth)
                continue
            messages.extend(parsed)
    return depth, messages


def replay(messages: list[BookMessage], depth: int) -> tuple[int, int]:
    """Run messages through one ``OrderBook`` per symbol.

    Returns ``(messages checked, checksum mismatches)``.
    """
    books: dict[str, OrderBook] = {}
    checked = 0
    mismatches = 0
    for msg in messages:
        if msg.type == "snapshot":
            book = books.setdefault(msg.symbol, OrderBook(msg.symbol, depth))
            book.apply_snapshot(msg)
        else:
            assert msg.symbol in books, f"update for {msg.symbol} arrived before its snapshot"
            book = books[msg.symbol]
            book.apply_update(msg)
        checked += 1
        if not book.verify(msg.checksum):
            mismatches += 1
    return checked, mismatches


def corrupt_one_qty(messages: list[BookMessage]) -> list[BookMessage]:
    """Copy the stream and add 1 to a single quantity in the first usable update.

    The last non-zero level on a side is chosen, so a later entry for the same
    price in the same message cannot overwrite the corruption.
    """
    corrupted = list(messages)
    for index, msg in enumerate(corrupted):
        if msg.type != "update":
            continue
        for side in ("bids", "asks"):
            levels: tuple[Level, ...] = getattr(msg, side)
            if not levels or levels[-1].qty == 0:
                continue
            bad = Level(levels[-1].price, levels[-1].qty + 1)
            corrupted[index] = dataclasses.replace(msg, **{side: (*levels[:-1], bad)})
            return corrupted
    raise AssertionError("recording has no update with a non-zero quantity to corrupt")


@needs_recording
@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_every_recorded_message_passes_verify():
    depth, messages = load_session()

    checked, mismatches = replay(messages, depth)

    print(f"\nreplayed {checked} book messages at depth {depth}: {mismatches} checksum mismatches")
    assert checked == len(messages) > 0
    assert mismatches == 0, f"{mismatches} of {checked} messages failed verify()"


@needs_recording
@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_one_corrupted_qty_is_detected():
    depth, messages = load_session()
    corrupted = corrupt_one_qty(messages)
    assert corrupted != messages

    checked, mismatches = replay(corrupted, depth)

    print(f"\nreplayed {checked} book messages with one corrupted qty: {mismatches} mismatches")
    assert mismatches >= 1
