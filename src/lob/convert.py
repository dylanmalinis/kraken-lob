"""Converts recordings made by ``scripts/record_raw.py`` into the collector's tables."""

import gzip
import json
import logging
import zlib
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from lob.metrics import Metrics
from lob.pipeline import Processor
from lob.writer import ParquetWriter

log = logging.getLogger(__name__)

SUFFIX = ".jsonl.gz"


def read_recording(path: Path) -> Iterator[tuple[datetime, str]]:
    """Yield ``(recv_ts, raw_text)`` up to the end of the file or its first damaged line.

    A file that is still being written, or was cut off by a crash, has no proper end.
    """
    count = 0
    try:
        with gzip.open(path, "rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    raise EOFError("last line is incomplete")
                record = json.loads(line)
                item = datetime.fromisoformat(record["recv_ts"]), record["raw"]
                yield item
                count += 1
    except (EOFError, OSError, zlib.error, ValueError, KeyError, TypeError) as exc:
        log.warning("%s: stopped after %d messages: %s", path, count, exc)


def find_recordings(paths: list[Path]) -> list[Path]:
    """List the recordings in files and folders, in the order they were recorded."""
    files = {
        file.resolve(): file
        for path in paths
        for file in (sorted(path.rglob("*" + SUFFIX)) if path.is_dir() else [path])
    }
    started = []
    for file in files.values():
        if not file.is_file():
            raise FileNotFoundError(f"no such recording: {file}")
        first = next(read_recording(file), None)
        if first is None:
            log.warning("%s: no readable messages, skipped", file)
        else:
            started.append((first[0], file))
    started.sort()

    names = [_run_id(file) for _, file in started]
    if repeated := {name for name in names if names.count(name) > 1}:
        # Output files are named after the recording, so these would replace each other.
        raise ValueError(f"recordings share a name: {', '.join(sorted(repeated))}")
    return [file for _, file in started]


def convert(paths: list[Path], out: Path, rotate_minutes: int = 60) -> dict[str, Metrics]:
    """Convert recordings and return the counters of each, by name.

    Converting a recording again replaces its earlier output.
    """
    results = {}
    for file in find_recordings(paths):
        name = _run_id(file)
        metrics = Metrics()
        writer = ParquetWriter(out, name, rotate_minutes)
        processor = Processor(writer, metrics)
        for recv_ts, text in read_recording(file):
            processor.handle(recv_ts, text)
        processor.close()
        writer.close()
        metrics.save(out / "metrics" / f"{name}.json")
        log.info("%s: %s", file, metrics.summary())
        results[name] = metrics
    return results


def _run_id(file: Path) -> str:
    return file.name.removesuffix(SUFFIX)
