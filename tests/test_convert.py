"""Tests for ``lob convert``, the config file and the data quality report."""

import gzip
import json
import runpy
from pathlib import Path

import duckdb
import pytest
from fakes import FakeBook, at

from lob.cli import main
from lob.config import load_config
from lob.convert import convert, find_recordings, read_recording

ROOT = Path(__file__).parent.parent
BTC = "BTC/USD"
report = runpy.run_path(str(ROOT / "scripts/data_quality_report.py"))["report"]


def write_recording(path: Path, start: float = 0, updates: int = 2000) -> Path:
    book = FakeBook()
    lines = [(at(start), book.snapshot(bid="90.0"))]
    for number in range(updates):
        change = [(f"{90 + number % 100 / 10}", f"{number % 7}.00000000")]
        lines.append((at(start + (number + 1) / 10), book.update(bids=change)))
    with gzip.open(path, "wt") as stream:
        for recv_ts, raw in lines:
            stream.write(json.dumps({"recv_ts": recv_ts.isoformat(), "raw": raw}) + "\n")
    return path


def cut_in_half(path: Path) -> None:
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


def contents(root: Path) -> dict[str, list[tuple]]:
    result = {}
    for table in ("bbo", "book_1s", "gaps"):
        if files := [str(path) for path in (root / table).rglob("*.parquet")]:
            query = "SELECT * FROM read_parquet(?) ORDER BY ALL"
            result[table] = duckdb.execute(query, [files]).fetchall()
    return result


def test_converting_twice_gives_the_same_rows(tmp_path):
    recording = write_recording(tmp_path / "a.jsonl.gz")

    convert([recording], tmp_path / "out")
    first = contents(tmp_path / "out")
    convert([recording], tmp_path / "out")

    assert len(first["book_1s"]) == 201
    assert len(first["bbo"]) > 100
    assert contents(tmp_path / "out") == first


def test_unfinished_file_keeps_its_readable_part(tmp_path, caplog):
    recording = write_recording(tmp_path / "a.jsonl.gz")
    complete = list(read_recording(recording))
    cut_in_half(recording)

    kept = list(read_recording(recording))
    metrics = convert([recording], tmp_path / "out")["a"]

    assert 0 < len(kept) < len(complete)
    assert kept == complete[: len(kept)]
    assert metrics.symbols[BTC].checksum_pass == len(kept)
    assert "stopped after" in caplog.text


def test_converting_a_file_that_has_grown_replaces_the_partial_result(tmp_path):
    recording = write_recording(tmp_path / "a.jsonl.gz")
    convert([recording], tmp_path / "expected")
    complete = recording.read_bytes()
    cut_in_half(recording)
    convert([recording], tmp_path / "out")
    recording.write_bytes(complete)

    convert([recording], tmp_path / "out")

    assert contents(tmp_path / "out") == contents(tmp_path / "expected")


def test_unchanged_recordings_are_skipped(tmp_path):
    done = write_recording(tmp_path / "a.jsonl.gz", updates=50)
    unfinished = write_recording(tmp_path / "b.jsonl.gz", start=1000)
    complete = unfinished.read_bytes()
    cut_in_half(unfinished)
    out = tmp_path / "out"

    assert list(convert([tmp_path], out)) == ["a", "b"]
    assert list(convert([tmp_path], out)) == ["b"]
    unfinished.write_bytes(complete)
    assert list(convert([tmp_path], out)) == ["b"]
    assert list(convert([tmp_path], out)) == []
    assert list(convert([tmp_path], out, force=True)) == ["a", "b"]

    write_recording(done, updates=60)
    assert convert([tmp_path], out)["a"].symbols[BTC].messages == 61
    assert main(["convert", str(tmp_path), "--out", str(out)]) == 0


def test_a_damaged_line_stops_the_file_without_an_error(tmp_path):
    recording = tmp_path / "a.jsonl.gz"
    good = json.dumps({"recv_ts": at(0).isoformat(), "raw": "{}"})
    with gzip.open(recording, "wt") as stream:
        stream.write(f"{good}\nnot json\n{good}\n")

    assert len(list(read_recording(recording))) == 1


def test_files_are_processed_in_time_order_with_their_own_segments(tmp_path):
    late = write_recording(tmp_path / "a.jsonl.gz", start=1000)
    early = write_recording(tmp_path / "b.jsonl.gz", start=0)
    (tmp_path / "c.jsonl.gz").write_bytes(b"")

    assert find_recordings([tmp_path]) == [early, late]
    assert find_recordings([tmp_path, late]) == [early, late]
    convert([tmp_path], tmp_path / "out")

    segments = {row[2] for row in contents(tmp_path / "out")["book_1s"]}
    assert len(segments) == 2


def test_recordings_with_the_same_name_are_refused(tmp_path):
    for folder in ("x", "y"):
        (tmp_path / folder).mkdir()
        write_recording(tmp_path / folder / "a.jsonl.gz", updates=1)

    with pytest.raises(ValueError, match="share a name: a"):
        convert([tmp_path], tmp_path / "out")


def test_report_on_clean_and_overlapping_data(tmp_path, capsys):
    convert([write_recording(tmp_path / "a.jsonl.gz")], tmp_path / "out")
    assert report(tmp_path / "out") == []
    printed = capsys.readouterr().out
    assert "2001 of 2001 (100.0000%)" in printed
    assert "2026-01-01 12:00:00 to 2026-01-01 12:03:20 UTC" in printed

    convert([write_recording(tmp_path / "b.jsonl.gz")], tmp_path / "out")
    assert report(tmp_path / "out") == ["BTC-USD: 201 seconds recorded more than once"]
    assert report(tmp_path / "empty") == [f"no data in {tmp_path / 'empty'}"]


def test_the_repository_config_is_valid():
    config = load_config(ROOT / "config/collector.yaml")

    assert config.symbols == ("BTC/USD", "ETH/USD")
    assert config.depth == 10


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("depth: 10", "depth: 11", "depth must be one of"),
        ("depth: 10", "", "missing settings: depth"),
        ("depth: 10", "depth: 10\nspeed: 3", "unknown settings: speed"),
        ("rotate_minutes: 60", "rotate_minutes: 0", "rotate_minutes must be a positive"),
        ("ping_interval_s: 30", "ping_interval_s: often", "ping_interval_s must be a positive"),
    ],
)
def test_bad_config_is_explained(tmp_path, capsys, old, new, problem):
    path = tmp_path / "config.yaml"
    path.write_text((ROOT / "config/collector.yaml").read_text().replace(old, new))

    assert main(["collect", "--config", str(path)]) == 1
    assert problem in capsys.readouterr().err


def test_convert_without_input_fails(tmp_path, capsys):
    assert main(["convert", str(tmp_path), "--out", str(tmp_path / "out")]) == 1
    assert main(["convert", str(tmp_path / "x.jsonl.gz"), "--out", str(tmp_path / "out")]) == 1
    assert "no such recording" in capsys.readouterr().err
