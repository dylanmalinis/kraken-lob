"""A local copy of one symbol's order book.

Within one message, levels apply in order and the last change to a price wins. A
quantity of 0 removes the price. Kraken sends no removals for levels that fall out
of range, so each side is truncated to the subscribed depth after every update.

``Decimal`` values are stored exactly as received, because the checksum depends on
their digits.
"""

from lob.messages import BookMessage, Level


class OrderBook:
    """The order book for one symbol, kept to a fixed depth."""

    def __init__(self, symbol: str, depth: int) -> None:
        """Create an empty book for ``symbol`` that keeps ``depth`` levels per side."""
        raise NotImplementedError

    def apply_snapshot(self, msg: BookMessage) -> None:
        """Replace the whole book with the levels in a snapshot message.

        Anything held before is discarded.
        """
        raise NotImplementedError

    def apply_update(self, msg: BookMessage) -> None:
        """Apply the changes in an update message.

        Apply every level in order (last change to a price wins), delete levels
        whose ``qty`` is 0, then truncate each side to ``depth``.
        """
        raise NotImplementedError

    def top(self, n: int = 10) -> tuple[list[Level], list[Level]]:
        """Return ``(bids, asks)``, up to ``n`` levels each, best first.

        Bids are ordered from highest price to lowest, asks from lowest price
        to highest.
        """
        raise NotImplementedError

    @property
    def best_bid(self) -> Level | None:
        """The highest-priced bid, or ``None`` if there are no bids."""
        raise NotImplementedError

    @property
    def best_ask(self) -> Level | None:
        """The lowest-priced ask, or ``None`` if there are no asks."""
        raise NotImplementedError

    def checksum(self) -> int:
        """Kraken's CRC32 fingerprint of this book's top 10 levels per side."""
        raise NotImplementedError

    def verify(self, expected: int) -> bool:
        """Return ``True`` if this book's checksum equals ``expected``."""
        raise NotImplementedError
