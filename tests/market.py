"""Generated markets in the collector's file format, for tests of features and models."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from lob.writer import LEVELS, ParquetWriter

SYMBOL = "BTC/USD"
T0 = 1_800_000_000


def moment(t: float) -> datetime:
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=round(t * 1e6))


class MarketFiles:
    """Writes ``book_1s`` and ``bbo`` rows given as plain numbers."""

    def __init__(self, root: Path, symbol: str = SYMBOL) -> None:
        self.symbol = symbol
        self._writer = ParquetWriter(root, symbol.replace("/", "-"), 60)

    def second(self, t, segment, bid, bid_qty, ask, ask_qty, deeper_bid=1.0, deeper_ask=1.0):
        steps = range(LEVELS)
        row = (
            moment(t),
            self.symbol,
            segment,
            *(bid - 0.1 * i for i in steps),
            *(bid_qty if i == 0 else deeper_bid for i in steps),
            *(ask + 0.1 * i for i in steps),
            *(ask_qty if i == 0 else deeper_ask for i in steps),
        )
        self._writer.write("book_1s", self.symbol, row[0], tuple(map(_plain, row)))

    def change(self, t, segment, bid, bid_qty, ask, ask_qty):
        now = moment(t)
        row = (now, now, self.symbol, segment, bid, bid_qty, ask, ask_qty)
        self._writer.write("bbo", self.symbol, now, tuple(map(_plain, row)))

    def close(self) -> None:
        self._writer.close()


def _plain(value):
    return float(value) if isinstance(value, np.floating) else value


def write_market(
    root: Path,
    seconds: int,
    seed: int = 0,
    signal: float = 0.0,
    start: int = T0,
    price: int = 10_000,
    segment: str = "a",
    symbol: str = SYMBOL,
    rewrite_after: int | None = None,
) -> None:
    """A random walk whose next moves follow the imbalance when ``signal`` is above 0.

    With ``rewrite_after``, everything later than that second is different data.
    """
    rng = np.random.default_rng(seed)
    pressure = np.zeros(seconds)
    for i in range(1, seconds):
        pressure[i] = 0.9 * pressure[i - 1] + rng.normal(0, 0.45)
    moves = np.rint(signal * np.roll(pressure, 1) + rng.normal(0, 1, seconds)).astype(int)
    moves[0] = 0
    imbalance = np.tanh(pressure)
    noise = rng.uniform(0.5, 1.5, (4, seconds))
    if rewrite_after is not None:
        later = np.arange(start, start + seconds) > rewrite_after
        other = np.random.default_rng(seed + 1000)
        moves[later] = other.integers(-50, 50, later.sum())
        imbalance[later] = other.uniform(-0.9, 0.9, later.sum())
        noise[:, later] = other.uniform(5, 50, (4, later.sum()))

    bids = (price + np.cumsum(moves)) / 10
    files = MarketFiles(root, symbol)
    for i in range(seconds):
        t, bid, ask = start + i, bids[i], bids[i] + 0.1
        bid_qty, ask_qty = 1.01 + imbalance[i], 1.01 - imbalance[i]
        # Received just after the previous second, and just before this one.
        files.change(t - 0.999999, segment, bid, noise[0, i], ask, noise[1, i])
        files.change(t, segment, bid, bid_qty, ask, ask_qty)
        files.second(t, segment, bid, bid_qty, ask, ask_qty, noise[2, i], noise[3, i])
    files.close()
