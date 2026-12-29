# kraken-lob

Records Kraken's public level-2 order book for BTC/USD and ETH/USD over websocket v2. Messages
are parsed without losing precision, and Kraken's CRC32 checksum is implemented to verify a
locally maintained book.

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

Example:

```python
from lob.messages import ControlMessage, parse_message

parsed = parse_message(raw_text)  # list[BookMessage] or a ControlMessage
if not isinstance(parsed, ControlMessage):
    for msg in parsed:
        print(msg.type, msg.symbol, msg.bids, msg.asks, msg.checksum)
```

Protocol details are in [`docs/kraken-protocol.md`](docs/kraken-protocol.md).

## Status

| Component | State |
|---|---|
| Message parser (`src/lob/messages.py`) | Working |
| Checksum (`src/lob/checksum.py`) | Working, matches Kraken's documented example |
| Raw recorder (`scripts/record_raw.py`) | Working |
| Order book (`src/lob/book.py`) | In progress: interface and tests only |

There are no results yet.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the dependencies.

```bash
uv sync

# Record one minute of live data into data/ (gitignored)
uv run python scripts/record_raw.py --minutes 1 --out data/smoke.jsonl.gz

uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Recorder options: `--symbols BTC/USD ETH/USD`, `--depth 10`, `--minutes 1`, `--out PATH`. Each
output line is `{"recv_ts": "<UTC time received>", "raw": "<original message>"}`.

## Testing

| File | What it checks |
|---|---|
| `tests/test_messages.py` | Book and control messages parse correctly, exact digits are kept, malformed book messages are rejected |
| `tests/test_checksum.py` | The checksum matches Kraken's documented example, plus tiny quantities, extra levels and side order |
| `tests/test_book.py` | Ordering, changed and removed levels, truncation to depth, repeated changes in one message |
| `tests/test_replay.py` | Every message in a real recording passes its checksum, and one corrupted quantity is detected |

The order book tests are strict expected failures until `book.py` is implemented.

The replay tests and one parser test need a local recording, which is not in the repository. They
are skipped without it. To make your own:

```bash
uv run python scripts/record_raw.py --minutes 10 --out tests/fixtures/recorded_session.jsonl.gz
```

## Roadmap

- Order book with checksum verification on replayed data
- Reconnecting client, Parquet storage, collector metrics, Docker
- Microstructure features in DuckDB
- Logistic regression and LightGBM baselines with walk-forward splits and a leakage test
- A small PyTorch model, compared against the baselines
- Backtest with Kraken fees, and a dashboard

## Limitations

The recorder does not reconnect. A dropped connection ends the recording.

## License

[MIT](LICENSE)
