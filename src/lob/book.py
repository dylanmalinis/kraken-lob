"""A local copy of one symbol's order book.

Within one message, levels apply in order and the last change to a price wins. A
quantity of 0 removes the price. Kraken sends no removals for levels that fall out
of range, so each side is truncated to the subscribed depth after every update.

``Decimal`` values are stored exactly as received, because the checksum depends on
their digits.
"""

from decimal import Decimal

from lob.checksum import compute_checksum
from lob.messages import BookMessage, Level


class OrderBook:
    """The order book for one symbol, kept to a fixed depth."""

    def __init__(self, symbol: str, depth: int) -> None:
        self.symbol = symbol
        self.depth = depth
        self._bids: dict[Decimal, Decimal] = {}
        self._asks: dict[Decimal, Decimal] = {}
        self._has_snapshot = False

    def apply_snapshot(self, msg: BookMessage) -> None:
        """Replace the whole book with the levels in a snapshot message."""
        self._check_symbol(msg)
        self._bids = {}
        self._asks = {}
        self._has_snapshot = True
        self._apply(msg)

    def apply_update(self, msg: BookMessage) -> None:
        """Apply the changes in an update message, then cut each side to ``depth``."""
        self._check_symbol(msg)
        if not self._has_snapshot:
            raise ValueError(f"{self.symbol}: update received before a snapshot")
        self._apply(msg)

    def top(self, n: int = 10) -> tuple[list[Level], list[Level]]:
        """Return ``(bids, asks)``, up to ``n`` levels each, best first."""
        bids = [Level(price, self._bids[price]) for price in sorted(self._bids, reverse=True)[:n]]
        asks = [Level(price, self._asks[price]) for price in sorted(self._asks)[:n]]
        return bids, asks

    @property
    def best_bid(self) -> Level | None:
        """The highest-priced bid, or ``None`` if there are no bids."""
        if not self._bids:
            return None
        price = max(self._bids)
        return Level(price, self._bids[price])

    @property
    def best_ask(self) -> Level | None:
        """The lowest-priced ask, or ``None`` if there are no asks."""
        if not self._asks:
            return None
        price = min(self._asks)
        return Level(price, self._asks[price])

    def checksum(self) -> int:
        return compute_checksum(*self.top())

    def verify(self, expected: int) -> bool:
        return self.checksum() == expected

    def _check_symbol(self, msg: BookMessage) -> None:
        if msg.symbol != self.symbol:
            raise ValueError(f"message for {msg.symbol} sent to the {self.symbol} book")

    def _apply(self, msg: BookMessage) -> None:
        _apply_levels(self._bids, msg.bids)
        _apply_levels(self._asks, msg.asks)
        for price in sorted(self._bids, reverse=True)[self.depth :]:
            del self._bids[price]
        for price in sorted(self._asks)[self.depth :]:
            del self._asks[price]


def _apply_levels(side: dict[Decimal, Decimal], levels: tuple[Level, ...]) -> None:
    for level in levels:
        # Decimal("1.0") and Decimal("1.00") are the same dict key, and assigning to an
        # existing key keeps the old digits. Removing it first stores the new ones.
        side.pop(level.price, None)
        if level.qty != 0:
            side[level.price] = level.qty
