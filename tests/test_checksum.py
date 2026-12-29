"""Tests for ``lob.checksum``, including Kraken's documented example."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from lob.checksum import compute_checksum, format_decimal, format_level
from lob.messages import Level, parse_message

FIXTURES = Path(__file__).parent / "fixtures"
DOC_SNAPSHOT = json.loads((FIXTURES / "kraken_doc_snapshot.json").read_text())
DOC_MSG = parse_message(json.dumps(DOC_SNAPSHOT["message"]))[0]
EXPECTED = DOC_SNAPSHOT["expected_checksum"]

# The sample snapshot is already best-first on both sides.
DOC_BIDS = list(DOC_MSG.bids)
DOC_ASKS = list(DOC_MSG.asks)


def level(price: str, qty: str) -> Level:
    return Level(Decimal(price), Decimal(qty))


def test_doc_snapshot_gives_documented_checksum():
    assert EXPECTED == 3310070434
    assert compute_checksum(DOC_BIDS, DOC_ASKS) == 3310070434


def test_checksum_is_an_unsigned_32_bit_int():
    result = compute_checksum(DOC_BIDS, DOC_ASKS)

    assert type(result) is int
    assert 0 <= result < 2**32


def test_checksum_accepts_tuples():
    # BookMessage stores levels as tuples; any sequence must work.
    assert compute_checksum(DOC_MSG.bids, DOC_MSG.asks) == EXPECTED


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("45285.2", "452852"),
        ("0.00100000", "100000"),
        ("0.10000000", "10000000"),
        ("1.54582015", "154582015"),
        ("45281.0", "452810"),
        ("0.5666", "5666"),
        ("1814.50", "181450"),
        ("100", "100"),
    ],
)
def test_format_decimal(value, expected):
    assert format_decimal(Decimal(value)) == expected


def test_format_level_concatenates_price_then_qty():
    assert format_level(level("45285.2", "0.00100000")) == "452852100000"


def test_tiny_qty_has_no_scientific_notation():
    tiny = Decimal("0.00000001")
    assert "E" in str(tiny)  # the pitfall: str() gives "1E-8"

    assert format_decimal(tiny) == "1"
    formatted = format_level(Level(Decimal("45285.2"), tiny))
    assert formatted == "4528521"
    assert "E" not in formatted.upper()


def test_only_the_top_ten_levels_are_used():
    extra_bids = [level("45270.0", "1.00000000"), level("45269.9", "2.00000000")]
    extra_asks = [level("45300.0", "1.00000000"), level("45300.1", "2.00000000")]

    result = compute_checksum(DOC_BIDS + extra_bids, DOC_ASKS + extra_asks)

    assert result == EXPECTED


def test_fewer_than_ten_levels_is_allowed():
    # A thin book can hold fewer than 10 levels.
    result = compute_checksum(DOC_BIDS[:3], DOC_ASKS[:3])

    assert result != EXPECTED
    assert result == compute_checksum(DOC_BIDS[:3], DOC_ASKS[:3])


def test_swapping_bids_and_asks_changes_the_result():
    assert compute_checksum(DOC_ASKS, DOC_BIDS) != compute_checksum(DOC_BIDS, DOC_ASKS)


def test_level_order_within_a_side_matters():
    # compute_checksum trusts the caller's order; it must not sort for them.
    reordered = [DOC_BIDS[1], DOC_BIDS[0], *DOC_BIDS[2:]]

    assert compute_checksum(reordered, DOC_ASKS) != EXPECTED


def test_changing_one_qty_changes_the_result():
    changed = [level("45283.5", "0.10000001"), *DOC_BIDS[1:]]

    assert compute_checksum(changed, DOC_ASKS) != EXPECTED
