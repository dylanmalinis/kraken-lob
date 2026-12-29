"""Summarize collected Parquet data and point out problems.

Usage::

    uv run python scripts/data_quality_report.py data/parquet
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import duckdb

TABLES = ("bbo", "book_1s", "gaps")


def report(root: Path) -> list[str]:
    """Print the report for one output folder. Returns the problems found."""
    folders = sorted({path.name for table in TABLES for path in (root / table).glob("*")})
    totals: dict[str, Counter] = {}
    for path in (root / "metrics").glob("*.json"):
        for symbol, counts in json.loads(path.read_text()).items():
            totals.setdefault(symbol, Counter()).update(counts)

    duckdb.execute("SET TimeZone = 'UTC'")
    problems = [] if folders else [f"no data in {root}"]
    for folder in folders:
        problems += _report_symbol(root, folder, totals.get(folder.replace("-", "/"), Counter()))
    return problems


def _report_symbol(root: Path, folder: str, totals: Counter) -> list[str]:
    files = {table: list((root / table / folder).rglob("*.parquet")) for table in TABLES}

    def query(table: str, columns: str) -> tuple:
        if not files[table]:
            return (0,) * 10
        source = [str(path) for path in files[table]]
        return duckdb.execute(f"SELECT {columns} FROM read_parquet(?)", [source]).fetchone()

    bbo_rows, bbo_crossed = query("bbo", "count(*), count(*) FILTER (bid_px >= ask_px)")[:2]
    seconds, distinct, segments, book_crossed, first, last = query(
        "book_1s",
        "count(*), count(DISTINCT ts), count(DISTINCT segment_id), "
        "count(*) FILTER (bid_px_0 >= ask_px_0), "
        "strftime(min(ts), '%Y-%m-%d %H:%M:%S'), strftime(max(ts), '%Y-%m-%d %H:%M:%S')",
    )[:6]
    gaps, gap_seconds = query(
        "gaps", "count(*), coalesce(sum(epoch(end_ts) - epoch(start_ts)), 0)"
    )[:2]

    checked = totals["checksum_pass"] + totals["checksum_fail"]
    share = f"{totals['checksum_pass'] / checked:.4%}" if checked else "n/a"
    size = sum(path.stat().st_size for paths in files.values() for path in paths)

    print(f"{folder}")
    print(f"  time range        {first} to {last} UTC")
    # One row per valid second, so counting distinct seconds leaves out all missing time.
    print(f"  hours covered     {distinct / 3600:.3f} in {segments} segments")
    print(f"  rows              bbo {bbo_rows}, book_1s {seconds}, gaps {gaps}")
    print(f"  gap time          {gap_seconds:.1f} s")
    print(f"  messages          {totals['messages']} ({totals['skipped']} without a valid book)")
    print(f"  checksum passed   {totals['checksum_pass']} of {checked} ({share})")
    print(f"  reconnects        {totals['reconnects']}")
    print(f"  crossed books     {bbo_crossed + book_crossed}")
    print(f"  disk size         {size / 1e6:.2f} MB")

    problems = []
    if totals["checksum_fail"]:
        problems.append(f"{folder}: {totals['checksum_fail']} checksum failures")
    if bbo_crossed + book_crossed:
        problems.append(f"{folder}: {bbo_crossed + book_crossed} rows with a crossed book")
    if seconds > distinct:
        problems.append(f"{folder}: {seconds - distinct} seconds recorded more than once")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="output folder of lob collect or lob convert")
    problems = report(parser.parse_args(argv).root)
    for problem in problems:
        print(f"PROBLEM: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
