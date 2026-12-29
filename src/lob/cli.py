"""The ``lob`` command: collect live data, convert recordings, and run the experiment."""

import argparse
import asyncio
import contextlib
import logging
import signal
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import websockets

from lob.client import KrakenClient
from lob.config import Config, load_config
from lob.convert import convert
from lob.metrics import Metrics
from lob.pipeline import Processor
from lob.writer import ParquetWriter

log = logging.getLogger(__name__)

SUMMARY_INTERVAL_S = 60.0


async def collect(
    config: Config,
    out: Path,
    seconds: float | None = None,
    connect: Callable[..., Any] = websockets.connect,
) -> Metrics:
    """Collect until cancelled, or for ``seconds``. Everything received is saved either way."""
    run_id = f"live-{datetime.now(UTC):%Y%m%dT%H%M%S%f}"
    metrics = Metrics()
    metrics_path = out / "metrics" / f"{run_id}.json"
    writer = ParquetWriter(out, run_id, config.rotate_minutes)
    processor = Processor(writer, metrics, config.depth)
    client = KrakenClient(config, processor.disconnected, connect)

    next_summary = time.monotonic() + SUMMARY_INTERVAL_S
    try:
        with contextlib.suppress(TimeoutError):
            async with (
                asyncio.timeout(seconds),
                contextlib.aclosing(client.messages()) as messages,
            ):
                async for recv_ts, text in messages:
                    for symbol in processor.handle(recv_ts, text):
                        await client.resubscribe(symbol)
                    if time.monotonic() >= next_summary:
                        log.info(metrics.summary())
                        metrics.save(metrics_path)
                        next_summary += SUMMARY_INTERVAL_S
    finally:
        processor.close()
        writer.close()
        metrics.save(metrics_path)
        log.info("saved to %s: %s", out, metrics.summary())
    return metrics


async def _collect_until_signal(config: Config, out: Path, seconds: float | None) -> None:
    task = asyncio.create_task(collect(config, out, seconds))
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, task.cancel)
    with contextlib.suppress(asyncio.CancelledError):
        await task


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="lob", description="Kraken order book data.")
    commands = parser.add_subparsers(dest="command", required=True)

    live = commands.add_parser("collect", help="collect live data until stopped")
    live.add_argument("--config", type=Path, required=True)
    live.add_argument("--out", type=Path, help="replaces output_dir from the config")
    live.add_argument("--minutes", type=float, help="stop after this long")

    recorded = commands.add_parser("convert", help="convert recordings to Parquet")
    recorded.add_argument("paths", type=Path, nargs="+", help="recordings, or folders of them")
    recorded.add_argument("--out", type=Path, required=True)
    recorded.add_argument("--force", action="store_true", help="also convert unchanged files")

    research = commands.add_parser("experiment", help="evaluate the models on stored data")
    research.add_argument("--data", type=Path, required=True, help="folder of Parquet tables")
    research.add_argument("--out", type=Path, required=True, help="folder for the results")
    research.add_argument(
        "--block-minutes", type=int, default=60, help="length of a test block (default: 60)"
    )
    research.add_argument(
        "--final", action="store_true", help="use the final holdout; every use is logged"
    )
    research.add_argument(
        "--skip-network", action="store_true", help="run only the quick baseline models"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "collect":
            config = load_config(args.config)
            seconds = args.minutes * 60 if args.minutes else None
            asyncio.run(_collect_until_signal(config, args.out or config.output_dir, seconds))
        elif args.command == "convert":
            convert(args.paths, args.out, force=args.force)
        else:
            # Imported here because the collector's image does not have these libraries.
            from lob.experiment import run

            run(args.data, args.out, args.block_minutes * 60, args.final, not args.skip_network)
    except (ValueError, FileNotFoundError) as exc:
        print(f"lob: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
