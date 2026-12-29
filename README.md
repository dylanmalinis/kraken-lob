# kraken-lob

Records Kraken's public level-2 order book for BTC/USD and ETH/USD over websocket v2. Messages
are parsed without losing precision, applied to a local copy of the book, checked against Kraken's
CRC32 checksum, and stored as Parquet.

The goal is to test whether the recent shape of the book says anything about the next price move.
Every claim has to be measured, with splits that respect time, a test for data leakage, and
trading costs. "The edge vanished after fees" is an acceptable result.

## How it works

Kraken sends one full snapshot of the book, then only changes. Each message carries a checksum of
the top 10 levels, which shows whether the local copy still matches.

- An update lists only the price levels that changed. A level with quantity 0 is removed. After
  every update the book is cut back to the subscribed depth, because Kraken does not send removals
  for levels that fall out of range.
- The checksum is a CRC32 over the top 10 asks (lowest price first) followed by the top 10 bids
  (highest price first), with decimal points and leading zeros removed.
- Prices and quantities are parsed as `Decimal`, never `float`, so the exact digits Kraken sent
  (trailing zeros included) are available for the checksum.

Live data and recordings go through the same code:

```text
live websocket ──┐
                 ├─> parse -> order book -> verify -> Parquet
raw .jsonl.gz ───┘
```

If a checksum does not match, or the connection drops, the book is discarded until Kraken sends a
new snapshot. The time in between is recorded as a gap.

Protocol details are in [`docs/kraken-protocol.md`](docs/kraken-protocol.md).

## Status

The collector works: it reconnects by itself, recovers from checksum mismatches and stores verified
data. There are no modelling results yet.

Checksums verified on BTC/USD and ETH/USD at depth 10:

| Data | Book messages | Mismatches |
|---|---|---|
| 10-minute recording, 2026-11-16, replayed | 141,220 | 0 |
| 10-minute live run, 2026-12-29 | 69,236 | 0 |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the dependencies.

```bash
uv sync

# Collect live data until Ctrl-C (settings in config/collector.yaml)
uv run lob collect --config config/collector.yaml

# Check what was collected
uv run python scripts/data_quality_report.py data/live
```

With Docker, `docker compose up --build -d` runs the collector and keeps its data in a volume.

You can also record the raw messages and convert them later. Converting a recording again replaces
its earlier output, and an unfinished file is converted as far as it can be read.

```bash
uv run python scripts/record_raw.py --minutes 60 --out data/raw/session.jsonl.gz
uv run lob convert data/raw --out data/parquet
```

Collect and convert into different folders. If both cover the same time, the rows would be counted
twice; the data quality report points this out.

## Data

Files are stored as `<table>/<symbol>/date=<UTC date>/<window>-<run>.parquet`.

| Table | One row per | Columns |
|---|---|---|
| `bbo` | Change in the best bid or ask | `recv_ts, exchange_ts, symbol, segment_id, bid_px, bid_qty, ask_px, ask_qty` |
| `book_1s` | Second | `ts, symbol, segment_id`, then `bid_px_0..9, bid_qty_0..9, ask_px_0..9, ask_qty_0..9` |
| `gaps` | Period without valid data | `symbol, start_ts, end_ts, reason` |

- A `book_1s` row at time `t` uses only messages received at or before `t`.
- `segment_id` names one uninterrupted run of valid data. Anything computed over time, such as a
  price change, must stay within one segment.
- `gaps` covers interruptions while the collector runs. Time when it was not running shows up as a
  change of segment.
- DuckDB adds a `date` column when it reads these files, taken from the folder name.
- `metrics/<run>.json` holds the message, checksum, reconnect and gap counts of each run.

## Testing

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

| File | What it shows |
|---|---|
| `tests/test_messages.py` | Messages parse with their exact digits, and malformed book messages are rejected |
| `tests/test_checksum.py` | The checksum matches Kraken's documented example |
| `tests/test_book.py` | Each rule for maintaining the book holds |
| `tests/test_book_property.py` | The book agrees with a deliberately simple reference on random updates |
| `tests/test_replay.py` | Every message of a real recording and of a generated session passes its checksum, and one corrupted quantity is detected |
| `tests/test_pipeline.py` | Rows never look ahead, and segments and gaps start and end where they should |
| `tests/test_writer.py` | Files read back exactly, rotate on time, and are never left half-written |
| `tests/test_client.py` | The client reconnects, backs off, and recovers from mismatches, using a fake server |
| `tests/test_convert.py` | Conversion is repeatable and copes with damaged files |

Three tests need a local recording, which is not in the repository. They are skipped without it. To
make your own:

```bash
uv run python scripts/record_raw.py --minutes 10 --out tests/fixtures/recorded_session.jsonl.gz
```

## Roadmap

- Microstructure features in DuckDB
- Logistic regression and LightGBM baselines with walk-forward splits and a leakage test
- A small PyTorch model, compared against the baselines
- Backtest with Kraken fees, and a dashboard

## Limitations

- `scripts/record_raw.py` does not reconnect. A dropped connection ends the recording.
- A recording has no way to ask for a new snapshot, so a checksum mismatch in one makes the rest of
  that symbol's data unusable until the next snapshot in the file.
- Rows are held in memory until their file is complete. A power cut or forced kill loses up to
  `rotate_minutes` of data. Ctrl-C and SIGTERM lose nothing.
- The Docker setup has not been tested yet.

## License

[MIT](LICENSE)
