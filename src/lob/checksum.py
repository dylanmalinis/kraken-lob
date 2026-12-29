"""Kraken's CRC32 book checksum.

Covers the top 10 asks (lowest price first), then the top 10 bids (highest price
first), whatever depth was subscribed. Digits must match what Kraken sent, trailing
zeros included, so values stay ``Decimal``.

Reference: https://docs.kraken.com/exchange/guides/websockets/book-checksum-v2.md
"""

import zlib
from collections.abc import Sequence
from decimal import Decimal

from lob.messages import Level

# Kraken always fingerprints the top 10 levels per side, whatever depth was subscribed.
CHECKSUM_LEVELS = 10


def format_decimal(d: Decimal) -> str:
    """Return the digits of ``d`` without the decimal point or leading zeros.

    >>> format_decimal(Decimal("45285.2"))
    '452852'
    >>> format_decimal(Decimal("0.00100000"))
    '100000'
    >>> format_decimal(Decimal("0.00000001"))
    '1'
    """
    plain = format(d, "f")  # str() would give "1E-8" for tiny values
    digits = plain.replace(".", "")
    return digits.lstrip("0")


def format_level(level: Level) -> str:
    """Write one price level as checksum text: formatted price, then formatted qty.

    >>> format_level(Level(Decimal("45285.2"), Decimal("0.00100000")))
    '452852100000'
    """
    return format_decimal(level.price) + format_decimal(level.qty)


def compute_checksum(bids: Sequence[Level], asks: Sequence[Level]) -> int:
    """Return Kraken's CRC32 checksum for the top of the book.

    Both sides must be best-first. Levels past the tenth are ignored.
    """
    asks_text = "".join(format_level(level) for level in asks[:CHECKSUM_LEVELS])
    bids_text = "".join(format_level(level) for level in bids[:CHECKSUM_LEVELS])
    # Kraken's order: asks, then bids.
    return zlib.crc32((asks_text + bids_text).encode())
