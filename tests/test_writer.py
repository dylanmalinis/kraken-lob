"""Tests for ``lob.writer``: exact round trips, rotation and crash safety."""

from pathlib import Path

import pyarrow.parquet as pq
import pytest
from fakes import at

from lob.writer import SCHEMAS, ParquetWriter

BTC = "BTC/USD"


def bbo(seconds: float, bid: float = 1.5) -> tuple:
    return (at(seconds), None, BTC, "s1", bid, 0.00000001, None, 3.0)


def files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def test_round_trip(tmp_path):
    rows = {
        "bbo": [bbo(0.123456), bbo(1, bid=1814.5)],
        "book_1s": [(at(1), BTC, "s1", *(float(n) for n in range(40)))],
        "gaps": [(BTC, at(0), None, "disconnect")],
    }
    writer = ParquetWriter(tmp_path, "run", 60)
    for table, table_rows in rows.items():
        for row in table_rows:
            writer.write(table, BTC, at(0), row)
    writer.close()

    for table, table_rows in rows.items():
        path = tmp_path / table / "BTC-USD/date=2026-01-01/120000-run.parquet"
        stored = pq.ParquetFile(path).read()
        assert stored.schema.equals(SCHEMAS[table])
        assert [tuple(row.values()) for row in stored.to_pylist()] == table_rows


def test_rotation_starts_a_new_file_and_date(tmp_path):
    writer = ParquetWriter(tmp_path, "run", 60)
    for hour in (0, 1, 12):
        writer.write("bbo", BTC, at(hour * 3600), bbo(hour * 3600))
    writer.advance(at(3599))
    assert files(tmp_path) == []

    writer.advance(at(3600))
    assert files(tmp_path) == ["bbo/BTC-USD/date=2026-01-01/120000-run.parquet"]

    writer.close()
    assert files(tmp_path) == [
        "bbo/BTC-USD/date=2026-01-01/120000-run.parquet",
        "bbo/BTC-USD/date=2026-01-01/130000-run.parquet",
        "bbo/BTC-USD/date=2026-01-02/000000-run.parquet",
    ]


def test_a_late_row_does_not_replace_a_finished_file(tmp_path):
    writer = ParquetWriter(tmp_path, "run", 60)
    for _ in range(2):
        writer.write("bbo", BTC, at(0), bbo(0))
        writer.advance(at(3600))

    folder = "bbo/BTC-USD/date=2026-01-01"
    assert files(tmp_path) == [
        f"{folder}/120000-run-part2.parquet",
        f"{folder}/120000-run.parquet",
    ]


def test_a_crash_while_writing_leaves_no_parquet_file(tmp_path, monkeypatch):
    def crash(table, path, **options):
        Path(path).write_bytes(b"PAR1 incomplete")
        raise OSError("disk full")

    monkeypatch.setattr(pq, "write_table", crash)
    writer = ParquetWriter(tmp_path, "run", 60)
    writer.write("bbo", BTC, at(0), bbo(0))

    with pytest.raises(OSError, match="disk full"):
        writer.close()

    assert list(tmp_path.rglob("*.parquet")) == []
