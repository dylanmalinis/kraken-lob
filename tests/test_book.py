"""Tests for ``lob.book.OrderBook``, starting from Kraken's documented sample book."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from lob.book import OrderBook
from lob.messages import BookMessage, Level, parse_message

FIXTURES = Path(__file__).parent / "fixtures"
DOC_SNAPSHOT = json.loads((FIXTURES / "kraken_doc_snapshot.json").read_text())
DOC_MSG = parse_message(json.dumps(DOC_SNAPSHOT["message"]))[0]
EXPECTED = DOC_SNAPSHOT["expected_checksum"]
SYMBOL = "BTC/USD"

BEST_BID = "45283.5"
SECOND_BID = "45283.4"
WORST_BID = "45276.6"
BEST_ASK = "45285.2"
SECOND_ASK = "45286.4"
WORST_ASK = "45299.5"


def level(price: str, qty: str) -> Level:
    return Level(Decimal(price), Decimal(qty))


def update(bids: list[Level] | None = None, asks: list[Level] | None = None) -> BookMessage:
    return BookMessage(
        type="update",
        symbol=SYMBOL,
        bids=tuple(bids or ()),
        asks=tuple(asks or ()),
        checksum=0,
        timestamp=None,
    )


def doc_book(depth: int = 10) -> OrderBook:
    book = OrderBook(SYMBOL, depth)
    book.apply_snapshot(DOC_MSG)
    return book


def prices(levels: list[Level]) -> list[Decimal]:
    return [lvl.price for lvl in levels]


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_new_book_is_empty():
    book = OrderBook(SYMBOL, 10)

    assert book.top() == ([], [])
    assert book.best_bid is None
    assert book.best_ask is None


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_snapshot_then_top_is_best_first_on_both_sides():
    bids, asks = doc_book().top()

    assert bids == list(DOC_MSG.bids)
    assert asks == list(DOC_MSG.asks)
    assert prices(bids) == sorted(prices(bids), reverse=True)
    assert prices(asks) == sorted(prices(asks))


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_top_sorts_even_if_the_snapshot_is_not_sorted():
    # Do not rely on Kraken's order: the book itself must sort.
    scrambled = BookMessage(
        type="snapshot",
        symbol=SYMBOL,
        bids=tuple(reversed(DOC_MSG.bids)),
        asks=tuple(reversed(DOC_MSG.asks)),
        checksum=EXPECTED,
        timestamp=None,
    )
    book = OrderBook(SYMBOL, 10)
    book.apply_snapshot(scrambled)

    bids, asks = book.top()

    assert bids == list(DOC_MSG.bids)
    assert asks == list(DOC_MSG.asks)


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_top_n_returns_only_n_levels():
    bids, asks = doc_book().top(3)

    assert bids == list(DOC_MSG.bids[:3])
    assert asks == list(DOC_MSG.asks[:3])


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_best_bid_and_best_ask():
    book = doc_book()

    assert book.best_bid == level(BEST_BID, "0.10000000")
    assert book.best_ask == level(BEST_ASK, "0.00100000")


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_best_bid_is_below_best_ask_after_doc_snapshot():
    book = doc_book()

    assert book.best_bid.price < book.best_ask.price


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_a_second_snapshot_replaces_the_book():
    book = doc_book()
    small = BookMessage(
        type="snapshot",
        symbol=SYMBOL,
        bids=(level("100.0", "1.00000000"),),
        asks=(level("101.0", "2.00000000"),),
        checksum=0,
        timestamp=None,
    )

    book.apply_snapshot(small)

    assert book.top() == ([level("100.0", "1.00000000")], [level("101.0", "2.00000000")])


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_update_changes_qty_of_an_existing_level():
    book = doc_book()

    book.apply_update(update(bids=[level(BEST_BID, "0.50000000")]))

    bids, asks = book.top()
    assert bids[0] == level(BEST_BID, "0.50000000")
    assert str(bids[0].qty) == "0.50000000"  # exact digits kept for the checksum
    assert len(bids) == 10
    assert bids[1:] == list(DOC_MSG.bids[1:])
    assert asks == list(DOC_MSG.asks)


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_update_with_empty_sides_changes_nothing():
    book = doc_book()

    book.apply_update(update())

    assert book.top() == (list(DOC_MSG.bids), list(DOC_MSG.asks))


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
@pytest.mark.parametrize("zero", ["0", "0.00000000"])
def test_qty_zero_deletes_a_level(zero):
    book = doc_book()

    book.apply_update(update(bids=[level(BEST_BID, zero)], asks=[level(BEST_ASK, zero)]))

    bids, asks = book.top()
    assert len(bids) == 9
    assert len(asks) == 9
    assert Decimal(BEST_BID) not in prices(bids)
    assert Decimal(BEST_ASK) not in prices(asks)
    assert book.best_bid.price == Decimal(SECOND_BID)
    assert book.best_ask.price == Decimal(SECOND_ASK)


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_deleting_a_price_that_is_not_in_the_book_is_harmless():
    book = doc_book()

    book.apply_update(update(bids=[level("45000.0", "0.00000000")]))

    assert book.top() == (list(DOC_MSG.bids), list(DOC_MSG.asks))


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_new_better_bid_pushes_the_worst_bid_out():
    book = doc_book()

    book.apply_update(update(bids=[level("45284.0", "1.00000000")]))

    bids, _ = book.top()
    assert len(bids) == 10
    assert bids[0] == level("45284.0", "1.00000000")
    assert Decimal(WORST_BID) not in prices(bids)
    assert bids[1:] == list(DOC_MSG.bids[:9])


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_new_better_ask_pushes_the_worst_ask_out():
    book = doc_book()

    book.apply_update(update(asks=[level("45285.0", "1.00000000")]))

    _, asks = book.top()
    assert len(asks) == 10
    assert asks[0] == level("45285.0", "1.00000000")
    assert Decimal(WORST_ASK) not in prices(asks)
    assert asks[1:] == list(DOC_MSG.asks[:9])


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_truncation_removes_the_level_from_the_book_not_just_from_top():
    # After the worst bid is pushed out, deleting the new best bid must leave
    # 9 levels. If the pushed-out level were still stored, it would reappear.
    book = doc_book()
    book.apply_update(update(bids=[level("45284.0", "1.00000000")]))

    book.apply_update(update(bids=[level("45284.0", "0.00000000")]))

    bids, _ = book.top()
    assert len(bids) == 9
    assert Decimal(WORST_BID) not in prices(bids)


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_a_level_worse_than_the_whole_book_is_dropped():
    book = doc_book()

    book.apply_update(
        update(bids=[level("45000.0", "1.00000000")], asks=[level("46000.0", "1.00000000")])
    )

    assert book.top() == (list(DOC_MSG.bids), list(DOC_MSG.asks))


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_smaller_depth_keeps_only_the_best_levels_after_an_update():
    book = doc_book(depth=3)

    book.apply_update(update(bids=[level("45284.0", "1.00000000")]))

    bids, _ = book.top()
    assert prices(bids) == [Decimal("45284.0"), Decimal(BEST_BID), Decimal(SECOND_BID)]


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_same_level_twice_in_one_message_last_change_wins():
    book = doc_book()

    book.apply_update(update(bids=[level(BEST_BID, "1.00000000"), level(BEST_BID, "2.00000000")]))

    assert book.best_bid == level(BEST_BID, "2.00000000")
    assert len(book.top()[0]) == 10


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_same_level_set_then_deleted_in_one_message_is_gone():
    book = doc_book()

    book.apply_update(update(asks=[level(BEST_ASK, "5.00000000"), level(BEST_ASK, "0.00000000")]))

    assert book.best_ask.price == Decimal(SECOND_ASK)


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_same_level_deleted_then_set_in_one_message_is_present():
    book = doc_book()

    book.apply_update(update(asks=[level(BEST_ASK, "0.00000000"), level(BEST_ASK, "5.00000000")]))

    assert book.best_ask == level(BEST_ASK, "5.00000000")


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_verify_is_true_on_the_doc_snapshot():
    book = doc_book()

    assert book.checksum() == EXPECTED == 3310070434
    assert book.verify(EXPECTED) is True


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_verify_is_false_for_a_wrong_checksum():
    assert doc_book().verify(EXPECTED + 1) is False


@pytest.mark.xfail(strict=True, reason="OrderBook is not implemented yet")
def test_checksum_changes_after_an_update():
    book = doc_book()

    book.apply_update(update(bids=[level(BEST_BID, "0.50000000")]))

    assert book.verify(EXPECTED) is False
