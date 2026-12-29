"""Replay a real recording through ``OrderBook`` and verify every checksum.

A second test corrupts one quantity to show that a mismatch is caught. Both also run on
a generated session, because the recording is not in the repository.
"""

import dataclasses
import gzip
import json
import random
import zlib
from decimal import Decimal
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
def test_every_recorded_message_passes_verify():
    depth, messages = load_session()

    checked, mismatches = replay(messages, depth)

    print(f"\nreplayed {checked} book messages at depth {depth}: {mismatches} checksum mismatches")
    assert checked == len(messages) > 0
    assert mismatches == 0, f"{mismatches} of {checked} messages failed verify()"


@needs_recording
def test_one_corrupted_qty_is_detected():
    depth, messages = load_session()
    corrupted = corrupt_one_qty(messages)
    assert corrupted != messages

    checked, mismatches = replay(corrupted, depth)

    print(f"\nreplayed {checked} book messages with one corrupted qty: {mismatches} mismatches")
    assert mismatches >= 1


def independent_checksum(bids: dict[int, int], asks: dict[int, int]) -> int:
    """Kraken's checksum from integer ticks and lots, sharing no code with ``lob``.

    Prices have 1 decimal and quantities 8, so the integers already are the digits
    without the decimal point and leading zeros.
    """
    text = ""
    for price in sorted(asks)[:10]:
        text += f"{price}{asks[price]}"
    for price in sorted(bids, reverse=True)[:10]:
        text += f"{price}{bids[price]}"
    return zlib.crc32(text.encode("ascii"))


def synthetic_session(seed: int, updates: int) -> list[str]:
    """Raw messages from a simulated exchange that keeps a deeper book than it sends.

    Like Kraken, it does not announce levels that fall out of the top 10, and it sends
    a level again when it moves back in.
    """
    rng = random.Random(seed)
    bids = {450_000 - i: rng.randint(1, 10**9) for i in range(40)}
    asks = {450_001 + i: rng.randint(1, 10**9) for i in range(40)}

    def view(side: dict[int, int], is_bid: bool) -> dict[int, int]:
        return {price: side[price] for price in sorted(side, reverse=is_bid)[:10]}

    def render(changes: list[tuple[int, int]]) -> str:
        return ",".join(
            f'{{"price":{price // 10}.{price % 10},"qty":{qty // 10**8}.{qty % 10**8:08d}}}'
            for price, qty in changes
        )

    def message(kind: str, bid_changes: list, ask_changes: list) -> str:
        return (
            f'{{"channel":"book","type":"{kind}","data":[{{"symbol":"BTC/USD",'
            f'"bids":[{render(bid_changes)}],"asks":[{render(ask_changes)}],'
            f'"checksum":{independent_checksum(bids, asks)},'
            f'"timestamp":"2026-01-01T00:00:00.000000Z"}}]}}'
        )

    session = [message("snapshot", list(view(bids, True).items()), list(view(asks, False).items()))]
    for _ in range(updates):
        changes = {}
        for name, side, is_bid in (("bids", bids, True), ("asks", asks, False)):
            before = view(side, is_bid)
            for _ in range(rng.randint(0, 3)):
                best = max(bids) if is_bid else min(asks)
                step = rng.randint(-2, 12)
                price = best - step if is_bid else best + step
                crosses = price >= min(asks) if is_bid else price <= max(bids)
                if price in side and len(side) > 15 and rng.random() < 0.5:
                    del side[price]
                elif not crosses:
                    side[price] = rng.randint(1, 10**9)
            after = view(side, is_bid)
            changed = [(p, q) for p, q in after.items() if before.get(p) != q]
            # An earlier value for a price that changes again in the same message.
            repeated = [(p, q + 1) for p, q in changed if rng.random() < 0.1]
            removed = [(p, 0) for p in before if p not in side]
            changes[name] = repeated + removed + changed
        session.append(message("update", changes["bids"], changes["asks"]))
    return session


def test_every_synthetic_message_passes_verify():
    messages = [parse_message(text)[0] for text in synthetic_session(seed=7, updates=5000)]

    assert replay(messages, DEFAULT_DEPTH) == (5001, 0)


def test_one_corrupted_synthetic_qty_is_detected():
    messages = [parse_message(text)[0] for text in synthetic_session(seed=7, updates=200)]

    _, mismatches = replay(corrupt_one_qty(messages), DEFAULT_DEPTH)

    assert mismatches >= 1


def test_the_synthetic_session_needs_every_book_rule():
    messages = [parse_message(text)[0] for text in synthetic_session(seed=7, updates=5000)]

    # Without cutting back to depth, levels Kraken stopped reporting would resurface.
    assert replay(messages, depth=1000)[1] > 0
    assert any(level.qty == Decimal(0) for msg in messages for level in msg.bids)
    assert any(len({level.price for level in msg.bids}) < len(msg.bids) for msg in messages)
