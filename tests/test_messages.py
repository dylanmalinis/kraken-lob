"""Tests for ``lob.messages``: book messages, control messages and malformed input."""

import dataclasses
import gzip
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from lob.checksum import format_level
from lob.messages import BookMessage, ControlMessage, Level, parse_message

FIXTURES = Path(__file__).parent / "fixtures"
DOC_SNAPSHOT = json.loads((FIXTURES / "kraken_doc_snapshot.json").read_text())
DOC_SNAPSHOT_TEXT = json.dumps(DOC_SNAPSHOT["message"])
RECORDED_SESSION = FIXTURES / "recorded_session.jsonl.gz"

# Live messages use JSON numbers. Hand-written to control the trailing zeros.
LIVE_SNAPSHOT_TEXT = (
    '{"channel":"book","type":"snapshot","data":[{"symbol":"ETH/USD",'
    '"bids":[{"price":1814.50,"qty":1.00000000},{"price":1814.48,"qty":2.75560345}],'
    '"asks":[{"price":1814.75,"qty":0.00000001},{"price":1814.80,"qty":7.71785212}],'
    '"checksum":2439117997,"timestamp":"2023-10-06T17:35:55.440295Z"}]}'
)


def book_text(entry_overrides: dict | None = None, **message_overrides) -> str:
    """Build a valid update message, then override fields to break it.

    A value of ``...`` (Ellipsis) removes the field instead of setting it.
    """
    entry = {
        "symbol": "BTC/USD",
        "bids": [],
        "asks": [{"price": "45285.2", "qty": "0.00100000"}],
        "checksum": 123,
        "timestamp": "2023-10-06T17:35:55.440295Z",
    }
    message = {"channel": "book", "type": "update", "data": [entry]}
    for target, overrides in ((entry, entry_overrides or {}), (message, message_overrides)):
        for key, value in overrides.items():
            if value is ...:
                del target[key]
            else:
                target[key] = value
    return json.dumps(message)


def test_doc_snapshot_has_correct_types():
    parsed = parse_message(DOC_SNAPSHOT_TEXT)

    assert isinstance(parsed, list)
    assert len(parsed) == 1
    msg = parsed[0]
    assert isinstance(msg, BookMessage)
    assert msg.type == "snapshot"
    assert msg.symbol == "BTC/USD"
    assert isinstance(msg.bids, tuple)
    assert isinstance(msg.asks, tuple)
    assert len(msg.bids) == 10
    assert len(msg.asks) == 10
    assert msg.checksum == DOC_SNAPSHOT["expected_checksum"] == 3310070434
    assert type(msg.checksum) is int


def test_doc_snapshot_values_are_decimal():
    msg = parse_message(DOC_SNAPSHOT_TEXT)[0]

    for level in (*msg.bids, *msg.asks):
        assert isinstance(level, Level)
        assert type(level.price) is Decimal
        assert type(level.qty) is Decimal
    assert msg.bids[0] == Level(Decimal("45283.5"), Decimal("0.10000000"))
    assert msg.asks[0] == Level(Decimal("45285.2"), Decimal("0.00100000"))


def test_doc_snapshot_keeps_trailing_zeros():
    msg = parse_message(DOC_SNAPSHOT_TEXT)[0]

    assert str(msg.asks[0].qty) == "0.00100000"
    assert str(msg.bids[0].qty) == "0.10000000"
    assert str(msg.bids[3].price) == "45281.0"


def test_doc_snapshot_keeps_kraken_order():
    msg = parse_message(DOC_SNAPSHOT_TEXT)[0]

    assert [str(level.price) for level in msg.bids[:3]] == ["45283.5", "45283.4", "45282.1"]
    assert [str(level.price) for level in msg.asks[:3]] == ["45285.2", "45286.4", "45286.6"]


def test_doc_snapshot_has_no_timestamp():
    # The sample in Kraken's checksum guide has no timestamp field.
    assert parse_message(DOC_SNAPSHOT_TEXT)[0].timestamp is None


def test_json_numbers_keep_their_exact_text():
    msg = parse_message(LIVE_SNAPSHOT_TEXT)[0]

    assert type(msg.bids[0].price) is Decimal
    assert str(msg.bids[0].price) == "1814.50"
    assert str(msg.bids[0].qty) == "1.00000000"
    assert format(msg.asks[0].qty, "f") == "0.00000001"


def test_timestamp_is_parsed_as_utc():
    msg = parse_message(LIVE_SNAPSHOT_TEXT)[0]

    assert msg.timestamp == datetime(2023, 10, 6, 17, 35, 55, 440295, tzinfo=UTC)
    assert msg.timestamp.utcoffset().total_seconds() == 0


def test_update_with_empty_bids():
    text = (
        '{"channel":"book","type":"update","data":[{"symbol":"MATIC/USD","bids":[],'
        '"asks":[{"price":0.5668,"qty":1098.3947558}],'
        '"checksum":2114181697,"timestamp":"2023-10-06T17:35:55.440295Z"}]}'
    )

    msg = parse_message(text)[0]

    assert msg.type == "update"
    assert msg.symbol == "MATIC/USD"
    assert msg.bids == ()
    assert msg.asks == (Level(Decimal("0.5668"), Decimal("1098.3947558")),)
    assert msg.checksum == 2114181697


def test_update_with_both_sides_empty():
    msg = parse_message(book_text({"asks": []}))[0]

    assert msg.bids == ()
    assert msg.asks == ()


@pytest.mark.parametrize("raw_qty", ["0", "0.00000000"])
def test_zero_qty_is_parsed_as_zero(raw_qty):
    text = (
        '{"channel":"book","type":"update","data":[{"symbol":"BTC/USD",'
        f'"bids":[{{"price":45283.5,"qty":{raw_qty}}}],"asks":[],'
        '"checksum":1,"timestamp":"2023-10-06T17:35:55.440295Z"}]}'
    )

    level = parse_message(text)[0].bids[0]

    assert type(level.qty) is Decimal
    assert level.qty == 0


def test_whole_numbers_become_decimal():
    text = (
        '{"channel":"book","type":"update","data":[{"symbol":"BTC/USD",'
        '"bids":[{"price":45000,"qty":2}],"asks":[],"checksum":1}]}'
    )

    level = parse_message(text)[0].bids[0]

    assert type(level.price) is Decimal
    assert type(level.qty) is Decimal
    assert format_level(Level(level.price, Decimal(0))) == "45000"
    assert format_level(level) == "450002"


def test_one_message_can_carry_several_books():
    entry = json.loads(book_text())["data"][0]
    other = {**entry, "symbol": "ETH/USD", "checksum": 456}
    text = json.dumps({"channel": "book", "type": "update", "data": [entry, other]})

    parsed = parse_message(text)

    assert [msg.symbol for msg in parsed] == ["BTC/USD", "ETH/USD"]
    assert [msg.checksum for msg in parsed] == [123, 456]


def test_messages_are_immutable():
    msg = parse_message(DOC_SNAPSHOT_TEXT)[0]

    with pytest.raises(dataclasses.FrozenInstanceError):
        msg.checksum = 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        msg.bids[0].qty = Decimal("1")


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ('{"channel":"heartbeat"}', "heartbeat"),
        (
            '{"channel":"status","type":"update","data":[{"version":"2.0.10",'
            '"system":"online","api_version":"v2","connection_id":4218234935985188435}]}',
            "status",
        ),
        (
            '{"method":"subscribe","result":{"channel":"book","depth":10,"snapshot":true,'
            '"symbol":"BTC/USD"},"success":true,"time_in":"2023-10-06T17:35:55.219022Z",'
            '"time_out":"2023-10-06T17:35:55.219067Z"}',
            "subscribe",
        ),
        (
            '{"method":"pong","req_id":101,"time_in":"2023-09-24T14:10:23.799685Z",'
            '"time_out":"2023-09-24T14:10:23.799703Z"}',
            "pong",
        ),
        (
            '{"error":"Currency pair not supported XYZ/USD","method":"subscribe",'
            '"success":false,"time_in":"2023-10-06T17:35:55.219022Z",'
            '"time_out":"2023-10-06T17:35:55.219067Z"}',
            "subscribe",
        ),
        ('{"something":"new"}', "unknown"),
    ],
    ids=["heartbeat", "status", "subscribe-ack", "pong", "subscribe-error", "unknown"],
)
def test_non_book_messages_are_control_messages(text, kind):
    parsed = parse_message(text)

    assert isinstance(parsed, ControlMessage)
    assert parsed.kind == kind
    assert parsed.payload == json.loads(text, parse_float=Decimal)


def test_subscribe_ack_payload_is_reachable():
    text = (
        '{"method":"subscribe","result":{"channel":"book","depth":10,"snapshot":true,'
        '"symbol":"ETH/USD"},"success":true}'
    )

    ack = parse_message(text)

    assert ack.payload["success"] is True
    assert ack.payload["result"]["symbol"] == "ETH/USD"
    assert ack.payload["result"]["depth"] == 10


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        '{"channel":"book"',
        "[1, 2, 3]",
        '"heartbeat"',
        "null",
    ],
    ids=["empty", "not-json", "truncated", "array", "string", "null"],
)
def test_text_that_is_not_a_json_object_raises(text):
    with pytest.raises(ValueError):
        parse_message(text)


@pytest.mark.parametrize(
    "text",
    [
        book_text(type="delta"),
        book_text(type=...),
        book_text(data=...),
        book_text(data={}),
        book_text(data=[]),
        book_text(data=["oops"]),
        book_text({"symbol": ...}),
        book_text({"symbol": 5}),
        book_text({"checksum": ...}),
        book_text({"checksum": "3310070434"}),
        book_text({"checksum": True}),
        book_text({"checksum": -1}),
        book_text({"checksum": 2**32}),
        book_text({"bids": ...}),
        book_text({"asks": None}),
        book_text({"asks": {"price": "1", "qty": "1"}}),
        book_text({"asks": [["45285.2", "0.001"]]}),
        book_text({"asks": [{"price": "45285.2"}]}),
        book_text({"asks": [{"qty": "0.001"}]}),
        book_text({"asks": [{"price": "abc", "qty": "0.001"}]}),
        book_text({"asks": [{"price": True, "qty": "0.001"}]}),
        book_text({"asks": [{"price": None, "qty": "0.001"}]}),
        book_text({"asks": [{"price": "0", "qty": "0.001"}]}),
        book_text({"asks": [{"price": "-1.5", "qty": "0.001"}]}),
        book_text({"asks": [{"price": "45285.2", "qty": "-0.001"}]}),
        book_text({"asks": [{"price": "45285.2", "qty": "NaN"}]}),
        book_text({"asks": [{"price": "Infinity", "qty": "0.001"}]}),
        '{"channel":"book","type":"update","data":[{"symbol":"BTC/USD","bids":[],'
        '"asks":[{"price":45285.2,"qty":NaN}],"checksum":1}]}',
        book_text({"timestamp": "yesterday"}),
        book_text({"timestamp": 1696613755}),
        book_text({"timestamp": "2023-10-06T17:35:55.440295"}),
    ],
    ids=[
        "unknown-type",
        "missing-type",
        "missing-data",
        "data-not-array",
        "data-empty",
        "data-entry-not-object",
        "missing-symbol",
        "symbol-not-string",
        "missing-checksum",
        "checksum-string",
        "checksum-bool",
        "checksum-negative",
        "checksum-too-large",
        "missing-bids",
        "asks-null",
        "asks-not-array",
        "level-not-object",
        "level-missing-qty",
        "level-missing-price",
        "price-not-a-number",
        "price-bool",
        "price-null",
        "price-zero",
        "price-negative",
        "qty-negative",
        "qty-nan-string",
        "price-infinity",
        "qty-nan-literal",
        "timestamp-garbage",
        "timestamp-not-string",
        "timestamp-without-timezone",
    ],
)
def test_malformed_book_message_raises(text):
    with pytest.raises(ValueError):
        parse_message(text)


def test_error_message_names_the_problem():
    with pytest.raises(ValueError, match="checksum"):
        parse_message(book_text({"checksum": "3310070434"}))
    with pytest.raises(ValueError, match="BTC/USD.*asks.*price"):
        parse_message(book_text({"asks": [{"price": "abc", "qty": "0.001"}]}))


@pytest.mark.skipif(
    not RECORDED_SESSION.exists(), reason="recorded session is not in the repository"
)
def test_every_line_of_the_recorded_session_parses():
    lines = 0
    book_messages = 0
    control_kinds: set[str] = set()
    first_type_per_symbol: dict[str, str] = {}

    with gzip.open(RECORDED_SESSION, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            assert set(record) == {"recv_ts", "raw"}
            parsed = parse_message(record["raw"])
            lines += 1

            if isinstance(parsed, ControlMessage):
                control_kinds.add(parsed.kind)
                continue
            for msg in parsed:
                book_messages += 1
                first_type_per_symbol.setdefault(msg.symbol, msg.type)
                assert msg.timestamp is not None
                assert msg.timestamp.tzinfo is not None

    print(f"\nparsed {lines} lines: {book_messages} book messages, control kinds {control_kinds}")
    assert lines > 0
    assert book_messages > 0
    assert first_type_per_symbol == {"BTC/USD": "snapshot", "ETH/USD": "snapshot"}
    assert "subscribe" in control_kinds
    assert "unknown" not in control_kinds
