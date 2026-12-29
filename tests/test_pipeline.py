"""Tests for ``lob.pipeline``: segments, gaps and rows without look-ahead."""

import random

import pytest
from fakes import HEARTBEAT, START, FakeBook, at

from lob.metrics import Metrics
from lob.pipeline import Processor

BTC, ETH = "BTC/USD", "ETH/USD"


class ListWriter:
    def __init__(self) -> None:
        self.rows: dict[str, list[tuple]] = {"bbo": [], "book_1s": [], "gaps": []}

    def write(self, table, symbol, ts, row):
        self.rows[table].append(row)

    def advance(self, now):
        pass


@pytest.fixture
def writer():
    return ListWriter()


@pytest.fixture
def metrics():
    return Metrics()


@pytest.fixture
def processor(writer, metrics):
    return Processor(writer, metrics)


def seconds(writer: ListWriter) -> list[tuple[float, float]]:
    """``(seconds after START, best bid)`` for every book_1s row."""
    return [((row[0] - START).total_seconds(), row[3]) for row in writer.rows["book_1s"]]


def test_book_1s_uses_messages_up_to_and_including_its_second(processor, writer):
    book = FakeBook()
    processor.handle(at(0.2), book.snapshot(bid="100.0"))
    processor.handle(at(1.5), book.update(bids=[("100.1", "1.0")]))
    processor.handle(at(2.0), book.update(bids=[("100.2", "1.0")]))
    processor.handle(at(3.7), book.update(bids=[("100.3", "1.0")]))
    processor.close()

    assert seconds(writer) == [(1, 100.0), (2, 100.2), (3, 100.2)]


def test_book_1s_never_looks_ahead_on_random_streams(processor, writer):
    rng = random.Random(3)
    book = FakeBook()
    now = 0.4
    processor.handle(at(now), book.snapshot())
    history = [(at(now), book.best_prices())]
    for _ in range(500):
        now += rng.choice([0, 0.1, 0.25, 0.5, 2.5])
        price = f"{rng.randint(900, 1009) / 10}"
        if rng.random() < 0.2:
            text = book.snapshot(bid=price)
        else:
            text = book.update(bids=[(price, f"{rng.randint(0, 2)}")])
        processor.handle(at(now), text)
        history.append((at(now), book.best_prices()))
    processor.close()

    rows = writer.rows["book_1s"]
    assert len(rows) > 100
    assert [row[0] for row in rows] == [at(1 + i) for i in range(len(rows))]
    for row in rows:
        bid, ask = [prices for recv_ts, prices in history if recv_ts <= row[0]][-1]
        assert row[3] == (None if bid is None else float(bid))
        assert row[23] == float(ask)


def test_heartbeats_keep_the_seconds_coming(processor, writer):
    processor.handle(at(0), FakeBook().snapshot())
    for second in range(1, 5):
        processor.handle(at(second + 0.5), HEARTBEAT)

    assert [ts for ts, _ in seconds(writer)] == [0, 1, 2, 3, 4]


def test_missing_levels_are_null(processor, writer):
    processor.handle(at(0), FakeBook().snapshot(bid="100.0", ask="101.0"))
    processor.close()

    row = writer.rows["book_1s"][0]
    assert len(row) == 43
    assert row[3:13] == (100.0, *[None] * 9)
    assert row[23:33] == (101.0, *[None] * 9)


def test_bbo_has_a_row_only_when_the_best_level_changes(processor, writer):
    book = FakeBook()
    processor.handle(at(0.1), book.snapshot())
    processor.handle(at(0.2), book.update(bids=[("99.0", "5.0")]))
    processor.handle(at(0.3), book.update(bids=[("100.0", "2.0")]))
    processor.handle(at(0.4), book.update(asks=[("100.5", "3.0")]))

    rows = writer.rows["bbo"]
    assert [row[0] for row in rows] == [at(0.1), at(0.3), at(0.4)]
    assert rows[-1][4:] == (100.0, 2.0, 100.5, 3.0)


def test_mismatch_opens_a_gap_until_the_next_snapshot(processor, writer, metrics):
    book = FakeBook()
    processor.handle(at(0.5), book.snapshot())

    assert processor.handle(at(2.5), book.update(bids=[("100.1", "1.0")], corrupt=True)) == [BTC]
    assert processor.handle(at(3.5), book.update(bids=[("100.2", "1.0")])) == []
    assert processor.handle(at(5.5), book.snapshot()) == []
    processor.handle(at(6.5), HEARTBEAT)

    assert [ts for ts, _ in seconds(writer)] == [1, 2, 6]
    assert writer.rows["gaps"] == [(BTC, at(2.5), at(5.5), "checksum_mismatch")]
    assert len({row[2] for row in writer.rows["book_1s"]}) == 2
    assert metrics.as_dict()[BTC] == {
        "messages": 4,
        "checksum_pass": 2,
        "checksum_fail": 1,
        "skipped": 1,
        "reconnects": 0,
        "gaps": 1,
    }


def test_mismatch_leaves_other_symbols_alone(processor, writer):
    btc, eth = FakeBook(BTC), FakeBook(ETH)
    processor.handle(at(0.1), btc.snapshot())
    processor.handle(at(0.2), eth.snapshot())

    processor.handle(at(0.3), btc.update(corrupt=True))
    processor.handle(at(1.5), HEARTBEAT)

    assert [row[1] for row in writer.rows["book_1s"]] == [ETH]


def test_a_snapshot_that_fails_its_checksum_is_not_used(processor, writer):
    broken = FakeBook().snapshot().replace('"100.0"', '"100.5"')

    assert processor.handle(at(0), broken) == [BTC]
    processor.handle(at(2), HEARTBEAT)

    assert writer.rows["book_1s"] == []


def test_disconnect_ends_the_segment_at_the_last_message(processor, writer, metrics):
    book = FakeBook()
    processor.handle(at(0.5), book.snapshot())
    processor.handle(at(2.5), HEARTBEAT)
    processor.disconnected("disconnect")
    processor.disconnected("disconnect")
    processor.handle(at(9.5), book.snapshot())
    processor.handle(at(10.5), HEARTBEAT)

    assert [ts for ts, _ in seconds(writer)] == [1, 2, 10]
    assert writer.rows["gaps"] == [(BTC, at(2.5), at(9.5), "disconnect")]
    assert metrics.symbols[BTC].reconnects == 1
    assert metrics.symbols[BTC].gaps == 1


def test_long_silence_splits_the_segment(processor, writer):
    book = FakeBook()
    processor.handle(at(0.5), book.snapshot())
    processor.handle(at(100.5), book.update(bids=[("100.1", "1.0")]))
    processor.handle(at(101.5), HEARTBEAT)

    assert seconds(writer) == [(101, 100.1)]
    assert writer.rows["gaps"] == [(BTC, at(0.5), at(100.5), "silence")]
    assert len({row[3] for row in writer.rows["bbo"]}) == 2


def test_unreadable_book_message_invalidates_every_book(processor):
    processor.handle(at(0.1), FakeBook(BTC).snapshot())
    processor.handle(at(0.2), FakeBook(ETH).snapshot())

    assert processor.handle(at(0.3), '{"channel":"book","type":"update"}') == [BTC, ETH]


def test_an_open_gap_has_no_end(processor, writer):
    processor.handle(at(0), FakeBook().snapshot())
    processor.disconnected("disconnect")
    processor.close()

    assert writer.rows["gaps"] == [(BTC, at(0), None, "disconnect")]


def test_clock_set_back_does_not_repeat_seconds(processor, writer):
    book = FakeBook()
    processor.handle(at(0), book.snapshot())
    processor.handle(at(3.5), HEARTBEAT)
    processor.handle(at(1.5), book.snapshot())
    processor.handle(at(5.5), HEARTBEAT)

    assert [ts for ts, _ in seconds(writer)] == [0, 1, 2, 3, 4, 5]


def test_segment_ids_are_unique_and_repeatable():
    def segment_ids() -> list[str]:
        writer = ListWriter()
        processor = Processor(writer, Metrics())
        for second in range(3):
            for symbol in (BTC, ETH):
                processor.handle(at(second), FakeBook(symbol).snapshot())
        return [row[3] for row in writer.rows["bbo"]]

    assert len(set(segment_ids())) == 6
    assert segment_ids() == segment_ids()
