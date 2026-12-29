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


class UnfinishedRecording(Exception):
    """The file is still being written, was cut off by a crash, or is damaged."""


def _read(path: Path) -> Iterator[tuple[datetime, str]]:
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
        raise UnfinishedRecording(f"{path}: stopped after {count} messages: {exc}") from exc


def read_recording(path: Path) -> Iterator[tuple[datetime, str]]:
    """Yield ``(recv_ts, raw_text)`` as far as the file can be read."""
    try:
        yield from _read(path)
    except UnfinishedRecording as exc:
        log.warning("%s", exc)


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


def convert(
    paths: list[Path], out: Path, rotate_minutes: int = 60, force: bool = False
) -> dict[str, Metrics]:
    """Convert recordings and return the counters of each one converted, by name.

    Recordings that were read to their end before and have not changed are skipped, unless
    ``force`` is set. Converting a recording again replaces its earlier output.
    """
    recordings = find_recordings(paths)
    if not recordings:
        raise ValueError("no recordings found")

    results = {}
    for file in recordings:
        name = _run_id(file)
        state_path = out / "metrics" / f"{name}.source"
        # Taken before reading, so a file that grows meanwhile counts as changed next time.
        stat = file.stat()
        state = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if not force and _load_state(state_path) == state:
            log.info("%s: unchanged, skipped", file)
            continue
        state_path.unlink(missing_ok=True)

        metrics = Metrics()
        writer = ParquetWriter(out, name, rotate_minutes)
        processor = Processor(writer, metrics)
        finished = True
        try:
            for recv_ts, text in _read(file):
                processor.handle(recv_ts, text)
        except UnfinishedRecording as exc:
            log.warning("%s", exc)
            finished = False
        processor.close()
        writer.close()
        metrics.save(out / "metrics" / f"{name}.json")
        if finished:
            state_path.write_text(json.dumps(state))
        log.info("%s: %s", file, metrics.summary())
        results[name] = metrics
    return results


def _load_state(path: Path) -> dict[str, int] | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _run_id(file: Path) -> str:
    return file.name.removesuffix(SUFFIX)
