"""Tests for ``lob.client`` and live collection, against a fake Kraken."""

import asyncio
import contextlib
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from fakes import HEARTBEAT, FakeKraken
from websockets.exceptions import ConnectionClosedError

from lob import client as client_module
from lob.cli import collect
from lob.client import KrakenClient, backoff_delay
from lob.config import Config

BTC, ETH = "BTC/USD", "ETH/USD"
LOST = ConnectionClosedError(None, None)


def make_config(ping_interval_s: float = 30) -> Config:
    return Config(
        url="wss://fake",
        symbols=(BTC, ETH),
        depth=10,
        output_dir=Path("unused"),
        rotate_minutes=60,
        ping_interval_s=ping_interval_s,
    )


@pytest.fixture
def attempts(monkeypatch) -> list[int]:
    """Removes the waiting between connections and records the attempt numbers."""
    seen: list[int] = []

    def no_delay(attempt: int) -> float:
        seen.append(attempt)
        return 0.0

    monkeypatch.setattr(client_module, "backoff_delay", no_delay)
    return seen


async def run_client(kraken: FakeKraken, until, ping_interval_s: float = 30) -> list[str]:
    """Read messages until ``until()`` is true. Returns the disconnect reasons."""
    reasons: list[str] = []
    client = KrakenClient(make_config(ping_interval_s), reasons.append, kraken.connect)
    async with asyncio.timeout(5), contextlib.aclosing(client.messages()) as messages:
        async for _ in messages:
            if until():
                return reasons
    raise AssertionError("the client stopped by itself")


def read(root: Path, table: str, symbol: str) -> list[dict]:
    paths = sorted((root / table / symbol.replace("/", "-")).rglob("*.parquet"))
    return [row for path in paths for row in pq.ParquetFile(path).read().to_pylist()]


def test_backoff_grows_from_1_to_60_seconds():
    for attempt, longest in enumerate([1, 2, 4, 8, 16, 32, 60, 60]):
        delays = [backoff_delay(attempt) for _ in range(200)]
        assert max(1, longest / 2) <= min(delays) <= max(delays) <= longest
    assert backoff_delay(100_000) <= 60
    assert len({backoff_delay(5) for _ in range(10)}) > 1


async def test_reconnects_and_subscribes_again(attempts):
    kraken = FakeKraken([[LOST], [OSError("network down")]])

    reasons = await run_client(kraken, lambda: len(kraken.sockets) == 3)

    assert reasons == ["disconnect", "disconnect"]
    assert attempts == [0, 1]
    assert [kraken.methods(n) for n in range(3)] == [["subscribe"]] * 3


async def test_backoff_starts_over_after_a_healthy_connection(attempts, monkeypatch):
    monkeypatch.setattr(client_module, "HEALTHY_AFTER_S", 0.0)
    kraken = FakeKraken([[LOST], [LOST], [LOST]])

    await run_client(kraken, lambda: len(kraken.sockets) == 4)

    assert attempts == [0, 0, 0]


async def test_a_connection_that_cannot_be_opened_is_retried(attempts):
    kraken = FakeKraken()
    failures = iter([OSError("refused"), TimeoutError()])

    def connect(url, **options):
        if (failure := next(failures, None)) is not None:
            raise failure
        return kraken.connect(url)

    client = KrakenClient(make_config(), lambda reason: None, connect)
    async with asyncio.timeout(5), contextlib.aclosing(client.messages()) as messages:
        await anext(messages)

    assert attempts == [0, 1]


async def test_silence_causes_a_reconnect(attempts, monkeypatch):
    monkeypatch.setattr(client_module, "SILENCE_TIMEOUT_S", 0.05)
    kraken = FakeKraken()

    reasons = await run_client(kraken, lambda: len(kraken.sockets) == 2)

    assert reasons == ["silence"]


async def test_missing_snapshot_causes_a_reconnect(attempts, monkeypatch):
    monkeypatch.setattr(client_module, "SNAPSHOT_TIMEOUT_S", 0.05)
    kraken = FakeKraken()
    answer = kraken.answer

    async def only_heartbeats(socket, request):
        if len(kraken.sockets) > 1:
            await answer(socket, request)
        else:
            socket.push(HEARTBEAT)

    kraken.answer = only_heartbeats

    reasons = await run_client(kraken, lambda: len(kraken.sockets) == 2)

    assert reasons == ["no_snapshot"]


async def test_refused_subscription_backs_off(attempts):
    kraken = FakeKraken(refuse="subscribe")
    reasons: list[str] = []
    client = KrakenClient(make_config(), reasons.append, kraken.connect)

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05), contextlib.aclosing(client.messages()) as messages:
            async for _ in messages:
                pass

    assert set(reasons) == {"subscribe_failed"}
    assert attempts[:3] == [0, 1, 2]


async def test_pings_on_the_configured_interval():
    kraken = FakeKraken()

    await run_client(kraken, lambda: kraken.methods().count("ping") == 3, ping_interval_s=0.01)

    assert kraken.methods()[0] == "subscribe"


async def test_mismatch_gives_a_gap_a_resubscribe_and_a_new_segment(tmp_path):
    kraken = FakeKraken(
        [
            [
                lambda books: books[BTC].update(bids=[("100.1", "1.0")]),
                lambda books: books[BTC].update(bids=[("100.2", "1.0")], corrupt=True),
                lambda books: books[ETH].update(bids=[("100.3", "1.0")]),
            ]
        ]
    )

    metrics = await collect(make_config(), tmp_path, seconds=0.3, connect=kraken.connect)

    assert len(kraken.sockets) == 1
    assert kraken.methods() == ["subscribe", "unsubscribe", "subscribe"]
    assert [r["params"]["symbol"] for r in kraken.sockets[0].sent] == [[BTC, ETH], [BTC], [BTC]]

    [gap] = read(tmp_path, "gaps", BTC)
    assert gap["reason"] == "checksum_mismatch"
    assert gap["start_ts"] < gap["end_ts"]
    segments = [row["segment_id"] for row in read(tmp_path, "bbo", BTC)]
    assert len(segments) == 3
    assert segments[0] == segments[1] != segments[2]
    assert len({row["segment_id"] for row in read(tmp_path, "bbo", ETH)}) == 1

    counts = metrics.as_dict()
    assert counts[BTC]["checksum_fail"] == counts[BTC]["gaps"] == 1
    assert counts[ETH]["checksum_fail"] == counts[ETH]["gaps"] == 0


async def test_disconnect_gives_a_gap_and_a_new_segment(tmp_path, attempts):
    kraken = FakeKraken([[LOST]])

    metrics = await collect(make_config(), tmp_path, seconds=0.3, connect=kraken.connect)

    for symbol in (BTC, ETH):
        assert [gap["reason"] for gap in read(tmp_path, "gaps", symbol)] == ["disconnect"]
        assert len({row["segment_id"] for row in read(tmp_path, "bbo", symbol)}) == 2
        assert metrics.symbols[symbol].reconnects == 1


async def test_a_mismatch_that_keeps_coming_back_leads_to_a_reconnect(tmp_path, attempts):
    def corrupt(books):
        return books[BTC].update(bids=[("100.2", "1.0")], corrupt=True)

    kraken = FakeKraken([[corrupt]])
    answer = kraken.answer

    async def corrupt_again(socket, request):
        await answer(socket, request)
        if len(kraken.sockets) == 1 and len(socket.sent) == 3:
            socket.push(corrupt(kraken.books))

    kraken.answer = corrupt_again
    await collect(make_config(), tmp_path, seconds=0.3, connect=kraken.connect)

    assert len(kraken.sockets) == 2
    assert kraken.methods(0) == ["subscribe", "unsubscribe", "subscribe"]


async def test_cancelling_saves_what_was_received(tmp_path):
    kraken = FakeKraken()
    task = asyncio.create_task(collect(make_config(), tmp_path, connect=kraken.connect))
    await asyncio.sleep(0.1)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(read(tmp_path, "bbo", BTC)) == 1
    assert len(list((tmp_path / "metrics").glob("*.json"))) == 1
