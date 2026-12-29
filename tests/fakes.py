"""Fake Kraken messages and a fake websocket server, so tests never use the network."""

import asyncio
import contextlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from lob.book import OrderBook
from lob.messages import parse_message

START = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
HEARTBEAT = '{"channel":"heartbeat"}'


def at(seconds: float) -> datetime:
    return START + timedelta(seconds=seconds)


class FakeBook:
    """Writes the messages Kraken would send for one symbol, with correct checksums."""

    def __init__(self, symbol: str = "BTC/USD") -> None:
        self.symbol = symbol
        self._book = OrderBook(symbol, 10)

    def snapshot(self, bid: str = "100.0", ask: str = "101.0") -> str:
        self._book = OrderBook(self.symbol, 10)
        return self._message("snapshot", [(bid, "1.00000000")], [(ask, "1.00000000")])

    def update(self, bids=(), asks=(), corrupt: bool = False) -> str:
        return self._message("update", bids, asks, corrupt)

    def _message(self, kind: str, bids, asks, corrupt: bool = False) -> str:
        entry = {
            "symbol": self.symbol,
            "bids": [{"price": price, "qty": qty} for price, qty in bids],
            "asks": [{"price": price, "qty": qty} for price, qty in asks],
            "checksum": 0,
            "timestamp": "2026-01-01T12:00:00.000000Z",
        }
        message = {"channel": "book", "type": kind, "data": [entry]}
        parsed = parse_message(json.dumps(message))[0]
        if kind == "snapshot":
            self._book.apply_snapshot(parsed)
        else:
            self._book.apply_update(parsed)
        entry["checksum"] = self._book.checksum() ^ corrupt
        return json.dumps(message)

    def best_prices(self) -> tuple[Decimal | None, Decimal | None]:
        bid, ask = self._book.best_bid, self._book.best_ask
        return bid and bid.price, ask and ask.price


class FakeSocket:
    def __init__(self) -> None:
        self.sent: list[dict] = []
        self._incoming: asyncio.Queue = asyncio.Queue()

    def push(self, *items: str | Exception) -> None:
        for item in items:
            self._incoming.put_nowait(item)

    async def recv(self) -> str:
        item = await self._incoming.get()
        if isinstance(item, Exception):
            raise item
        return item


class FakeKraken:
    """Answers requests like Kraken does.

    ``scripts[n]`` is what connection ``n`` sends after its first snapshots. ``refuse``
    names a request method that always fails.
    """

    def __init__(self, scripts=(), refuse: str | None = None) -> None:
        self.scripts = list(scripts)
        self.refuse = refuse
        self.sockets: list[FakeSocket] = []
        self.books: dict[str, FakeBook] = {}

    @contextlib.asynccontextmanager
    async def connect(self, url: str, **options):
        socket = FakeSocket()
        socket.send = lambda text: self.answer(socket, json.loads(text))
        self.sockets.append(socket)
        yield socket

    def methods(self, connection: int = 0) -> list[str]:
        return [request["method"] for request in self.sockets[connection].sent]

    async def answer(self, socket: FakeSocket, request: dict) -> None:
        first = not socket.sent
        socket.sent.append(request)
        method = request["method"]
        if method == "ping":
            socket.push('{"method":"pong"}')
            return
        for symbol in request["params"]["symbol"]:
            ok = method != self.refuse
            result = {"channel": "book", "depth": 10, "symbol": symbol}
            socket.push(json.dumps({"method": method, "success": ok, "result": result}))
            if method == "subscribe" and ok:
                socket.push(self.books.setdefault(symbol, FakeBook(symbol)).snapshot())
        if first and self.scripts:
            script = self.scripts.pop(0)
            socket.push(*(item(self.books) if callable(item) else item for item in script))
