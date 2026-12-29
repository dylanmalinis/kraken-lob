"""Random update sequences: ``OrderBook`` must agree with a deliberately naive book."""

from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from lob.book import OrderBook
from lob.messages import BookMessage, Level

SYMBOL = "BTC/USD"

# Few distinct prices, so sequences often change, delete and re-add the same level.
levels = st.lists(
    st.builds(
        Level,
        price=st.integers(1, 25).map(lambda n: Decimal(n) / 10),
        qty=st.integers(0, 3).map(lambda n: Decimal(n).scaleb(-8)),
    ),
    max_size=12,
).map(tuple)
sides = st.tuples(levels, levels)


class NaiveSide:
    """An unsorted list of levels, searched and sorted from scratch every time."""

    def __init__(self, best_is_highest: bool) -> None:
        self.best_is_highest = best_is_highest
        self.levels: list[Level] = []

    def apply(self, changes: tuple[Level, ...], depth: int) -> None:
        for change in changes:
            self.levels = [level for level in self.levels if level.price != change.price]
            if change.qty > 0:
                self.levels.append(change)
        self.levels.sort(key=lambda level: level.price, reverse=self.best_is_highest)
        self.levels = self.levels[:depth]


def message(kind: str, bids: tuple[Level, ...], asks: tuple[Level, ...]) -> BookMessage:
    return BookMessage(type=kind, symbol=SYMBOL, bids=bids, asks=asks, checksum=0, timestamp=None)


@given(snapshot=sides, updates=st.lists(sides, max_size=30), depth=st.integers(1, 10))
def test_book_matches_naive_reference(snapshot, updates, depth):
    book = OrderBook(SYMBOL, depth)
    naive_bids, naive_asks = NaiveSide(True), NaiveSide(False)

    for number, (bids, asks) in enumerate([snapshot, *updates]):
        if number == 0:
            book.apply_snapshot(message("snapshot", bids, asks))
        else:
            book.apply_update(message("update", bids, asks))
        naive_bids.apply(bids, depth)
        naive_asks.apply(asks, depth)

        assert book.top() == (naive_bids.levels, naive_asks.levels)
        assert book.best_bid == (naive_bids.levels[0] if naive_bids.levels else None)
        assert book.best_ask == (naive_asks.levels[0] if naive_asks.levels else None)
