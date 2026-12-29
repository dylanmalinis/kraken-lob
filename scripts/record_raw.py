"""Record raw Kraken order-book messages to a gzip JSONL file.

Every message is saved exactly as received, one per line, so tests can replay it::

    {"recv_ts": "<UTC ISO-8601 receive time>", "raw": "<original message text>"}

Does not reconnect: a dropped connection ends the recording with exit status 1.

Usage::

    uv run python scripts/record_raw.py --minutes 1 --out data/smoke.jsonl.gz
"""

import argparse
import asyncio
import gzip
import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import websockets

WS_URL = "wss://ws.kraken.com/v2"
VALID_DEPTHS = (10, 25, 100, 500, 1000)
PING_INTERVAL_S = 30.0
REPORT_INTERVAL_S = 30.0


@dataclass
class Stats:
    """Running totals, kept outside the coroutine so Ctrl-C can still report them."""

    messages: int = 0


async def record(symbols: list[str], depth: int, minutes: float, out: Path, stats: Stats) -> None:
    """Subscribe to the book channel and write every received message to ``out``."""
    subscribe = {
        "method": "subscribe",
        "params": {"channel": "book", "symbol": symbols, "depth": depth},
    }
    out.parent.mkdir(parents=True, exist_ok=True)

    start = time.monotonic()
    deadline = start + minutes * 60
    next_ping = start + PING_INTERVAL_S
    next_report = start + REPORT_INTERVAL_S

    # The gzip file is the outer context so it is closed (and flushed) last,
    # whether the loop ends on time, on Ctrl-C, or on a dropped connection.
    with gzip.open(out, "wt", encoding="utf-8") as sink:
        async with websockets.connect(WS_URL) as ws:
            await ws.send(json.dumps(subscribe))
            while True:
                now = time.monotonic()
                if now >= deadline:
                    break
                if now >= next_ping:
                    await ws.send(json.dumps({"method": "ping"}))
                    next_ping = now + PING_INTERVAL_S
                if now >= next_report:
                    print(f"[{now - start:6.0f}s] {stats.messages} messages", flush=True)
                    next_report = now + REPORT_INTERVAL_S

                wait = min(deadline, next_ping, next_report) - now
                try:
                    async with asyncio.timeout(max(wait, 0.0)):
                        raw = await ws.recv()
                except TimeoutError:
                    continue

                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                recv_ts = datetime.now(UTC).isoformat(timespec="microseconds")
                sink.write(json.dumps({"recv_ts": recv_ts, "raw": raw}) + "\n")
                stats.messages += 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["BTC/USD", "ETH/USD"],
        help="trading pairs to record (default: BTC/USD ETH/USD)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        choices=VALID_DEPTHS,
        default=10,
        help="price levels per side (default: 10)",
    )
    parser.add_argument(
        "--minutes",
        type=float,
        default=1.0,
        help="how long to record; fractions are allowed (default: 1)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output path, e.g. data/smoke.jsonl.gz",
    )
    args = parser.parse_args(argv)
    if args.minutes <= 0:
        parser.error("--minutes must be greater than 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stats = Stats()
    exit_code = 0
    print(
        f"Recording {', '.join(args.symbols)} at depth {args.depth} "
        f"for {args.minutes:g} min into {args.out}",
        flush=True,
    )
    try:
        asyncio.run(record(args.symbols, args.depth, args.minutes, args.out, stats))
    except KeyboardInterrupt:
        print("Interrupted; file closed.")
    except (websockets.WebSocketException, OSError) as exc:
        print(f"Connection problem, stopping early: {exc!r}", file=sys.stderr)
        exit_code = 1

    size = args.out.stat().st_size if args.out.exists() else 0
    print(f"Done: {stats.messages} messages, {size / 1_000_000:.2f} MB in {args.out}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
