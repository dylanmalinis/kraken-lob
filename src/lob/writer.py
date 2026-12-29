"""Parquet output, split by table, symbol, UTC date and time window.

Files are laid out as ``<root>/<table>/<SYMBOL>/date=<YYYY-MM-DD>/<window>-<run>.parquet``.
"""

import os
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

LEVELS = 10

_TIME = pa.timestamp("us", tz="UTC")

SCHEMAS = {
    "bbo": pa.schema(
        [
            ("recv_ts", _TIME),
            ("exchange_ts", _TIME),
            ("symbol", pa.string()),
            ("segment_id", pa.string()),
            ("bid_px", pa.float64()),
            ("bid_qty", pa.float64()),
            ("ask_px", pa.float64()),
            ("ask_qty", pa.float64()),
        ]
    ),
    "book_1s": pa.schema(
        [("ts", _TIME), ("symbol", pa.string()), ("segment_id", pa.string())]
        + [
            (f"{column}_{level}", pa.float64())
            for column in ("bid_px", "bid_qty", "ask_px", "ask_qty")
            for level in range(LEVELS)
        ]
    ),
    "gaps": pa.schema(
        [
            ("symbol", pa.string()),
            ("start_ts", _TIME),
            ("end_ts", _TIME),
            ("reason", pa.string()),
        ]
    ),
}

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class ParquetWriter:
    """Buffers rows and writes one file per table, symbol and window.

    ``run_id`` is part of every file name. Repeating a run with the same id and input
    replaces its files instead of adding rows.
    """

    def __init__(self, root: Path, run_id: str, rotate_minutes: int) -> None:
        self.root = root
        self.run_id = run_id
        self._window = timedelta(minutes=rotate_minutes)
        self._buffers: dict[tuple[str, str, str, datetime], list[tuple]] = defaultdict(list)
        self._names_used: Counter[Path] = Counter()

    def write(self, table: str, symbol: str, ts: datetime, row: tuple[Any, ...]) -> None:
        """Add one row, in schema column order. ``ts`` decides its date and window."""
        window = _EPOCH + (ts - _EPOCH) // self._window * self._window
        self._buffers[table, symbol, f"{ts:%Y-%m-%d}", window].append(row)

    def advance(self, now: datetime) -> None:
        """Write out every window that ended at or before ``now``."""
        for key in [key for key in self._buffers if key[3] + self._window <= now]:
            self._flush(key)

    def close(self) -> None:
        for key in list(self._buffers):
            self._flush(key)

    def _flush(self, key: tuple[str, str, str, datetime]) -> None:
        table, symbol, date, window = key
        folder = self.root / table / symbol.replace("/", "-") / f"date={date}"
        folder.mkdir(parents=True, exist_ok=True)

        path = folder / f"{window:%H%M%S}-{self.run_id}.parquet"
        # A row can arrive for a window that is already on disk, for example a gap that
        # started an hour ago. It goes into a second file.
        self._names_used[path] += 1
        if self._names_used[path] > 1:
            path = path.with_stem(f"{path.stem}-part{self._names_used[path]}")

        schema = SCHEMAS[table]
        columns = zip(*self._buffers[key], strict=True)
        arrays = [
            pa.array(values, type=field.type) for values, field in zip(columns, schema, strict=True)
        ]
        # The final name only ever refers to a complete file.
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(pa.Table.from_arrays(arrays, schema=schema), tmp, compression="zstd")
        os.replace(tmp, path)
        del self._buffers[key]
