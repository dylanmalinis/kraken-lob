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
data. The experiment pipeline works too, but there are no modelling results yet: that takes more
recorded data.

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

You can also record the raw messages and convert them later. Recordings that were converted before
and have not changed are skipped, unless `--force` is given. An unfinished file is converted as far
as it can be read, and again next time.

```bash
uv run python scripts/record_raw.py --minutes 60 --out data/raw/session.jsonl.gz
uv run lob convert data/raw --out data/parquet
```

Collect and convert into different folders. If both cover the same time, the rows would be counted
twice; the data quality report points this out.

Then evaluate the models:

```bash
uv run lob experiment --data data/parquet --out results/first
```

This writes `summary.md`, `metrics.json`, plots and every prediction at the main horizon. With little
data, use shorter test blocks, for example `--block-minutes 10`. `--skip-network` runs only the quick
baseline models.

Trade on the saved predictions:

```bash
uv run lob backtest --predictions results/first --data data/parquet --out results/first/backtest
```

This writes `backtest.md`, `backtest.json`, a plot and every trade. For a run without `--final`, it
never reads a price from the holdout.


## Method

The question: does the state of the book at second `t` say anything about the mid price `k` seconds
later?

**Features** use only data received up to `t`, from the same uninterrupted segment: spread,
microprice, depth imbalance, order-flow imbalance
([Cont, Kukanov and Stoikov](https://arxiv.org/abs/1011.6402)), past returns, volatility and quote
activity. The longest window is 60 seconds, and rows without a full window are left out.

**Labels** are down, flat or up. Flat means a move no larger than a threshold, which is the lower
third of absolute moves in the training data. The main horizon is 10 seconds, fixed before any model
was trained. 5, 30 and 60 seconds are secondary.

**Splits** follow time and are never shuffled. Models train on everything before a test block, except
rows whose label ends less than 60 seconds before it. The last 20% of the time range is held out.
Only `--final` evaluates it, and only once.

**Baselines** are three simple rules (class frequencies, imbalance sign, momentum), logistic regression
and LightGBM. Their settings are fixed, with no parameter search.

**The network** is a one-layer GRU with 4,227 parameters. Instead of the features it sees the last 60
seconds of the book, second by second, in 9 channels. It predicts exactly the same rows as the
baselines, at the main horizon only. Training stops early based on the last 15% of the training
period, never on the test block. The network does not learn from that part or from the two minutes
before it, so it has about 15% less training data than the baselines. The probabilities of three seeds
are averaged.

The main comparison, fixed in advance, is the network against LightGBM in macro F1 at 10 seconds.
Both are scored on the same resampled blocks.

**Scores** are macro F1, accuracy, log loss and Matthews correlation. Labels of neighbouring rows
overlap, so the 95% intervals resample blocks of 10 minutes instead of single rows.

**The backtest** turns predictions into trades. Its rules were fixed before the holdout was used:

| Rule | Value |
|---|---|
| Signal | Up: buy. Down: sell short. Flat: nothing |
| Timing | Enter 1 second after the signal, exit 10 seconds later |
| Positions | At most one per symbol |
| Size | $1,000, as a market order that walks the 10 recorded levels |
| Fees | 0, 10 and 80 bps per side. 80 bps is Kraken Pro's entry-level taker fee on 2026-12-29 |

A trade that can't be closed on time because the book is too thin is closed as soon as possible. It is
never left out, since nobody could have known. Results are averages per trade, with block bootstrap
intervals, and the fee at which the strategy would break even. The main result is the network's net
profit per trade at 80 bps. A second rule trades only when the expected move is larger than the spread
and both fees.

**The holdout is used once.** `--final` refuses to run unless there are at least 5 days of data, enough
labelled blocks in the holdout, committed code, the network, and no earlier finished run. Each start
and finish is logged in `results/final_runs.log`. `--check-final` runs the same checks without showing
any result. `--repeat-final "reason"` allows another run and logs why.

**Leakage tests** run on generated data:

- Changing everything after `t` leaves all features up to `t` identical.
- No feature or label crosses from one segment into the next.
- Every training label ends before the test block starts.
- Models find a real signal, and lose it when the training labels are shuffled.
- The network's windows end at their own row, and never cross segments or reach the holdout.
- Adding the answer as a feature gives a near-perfect score, so a leak would be noticed.
- Later data does not change whether or in which direction the backtest trades.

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
| `tests/test_convert.py` | Conversion is repeatable, skips unchanged files and copes with damaged ones |
| `tests/test_features.py` | Features and labels match examples worked out by hand |
| `tests/test_leakage.py` | Nothing from the future reaches a feature, a training row or a score |
| `tests/test_network.py` | The network gets the right windows, learns a real signal, and is repeatable |
| `tests/test_experiment.py` | Scores, intervals and splits are right, the experiment is repeatable, and the holdout can't be used twice by accident |
| `tests/test_backtest.py` | Trades match examples worked out by hand, and no rule uses the future |

Three tests need a local recording, which is not in the repository. They are skipped without it. To
make your own:

```bash
uv run python scripts/record_raw.py --minutes 10 --out tests/fixtures/recorded_session.jsonl.gz
```

## Roadmap

- Results for all models and the backtest on several days of data
- Dashboard

## Limitations

- `scripts/record_raw.py` does not reconnect. A dropped connection ends the recording.
- A recording has no way to ask for a new snapshot, so a checksum mismatch in one makes the rest of
  that symbol's data unusable until the next snapshot in the file.
- Rows are held in memory until their file is complete. A power cut or forced kill loses up to
  `rotate_minutes` of data. Ctrl-C and SIGTERM lose nothing.
- Shorting on Kraken needs margin. Its extra fees are not included, so results for short trades are too
  good.
- The backtest assumes that its orders don't move the market and arrive after exactly one second.
- The last 10 seconds of every segment have no label, so they have no prediction and no trade.
- The Docker setup has not been tested yet.
- PyTorch runs in separate processes, because on a Mac it can crash or hang next to LightGBM and
  scikit-learn. A script that calls `lob.experiment` should import those two inside a function.

## License

[MIT](LICENSE)
