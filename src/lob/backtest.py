"""What trading on the predictions would have earned, second by second, after costs.

Every rule here was fixed before the holdout was used. Orders are market orders that walk
the recorded levels, one second after the signal.
"""

import json
import logging
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lob import repo
from lob.bootstrap import BOOTSTRAP_BLOCK_S, BOOTSTRAP_ROUNDS, block_draws, interval
from lob.features import load_book
from lob.labels import DOWN, MAIN_HORIZON, UP
from lob.plots import AQUA, AXIS, BLUE, GRID, INK, MUTED, ORANGE, style
from lob.writer import LEVELS

log = logging.getLogger(__name__)

ORDER_DOLLARS = 1000.0
DELAY_S = 1
HOLDING_S = MAIN_HORIZON
FEES_BPS = (0, 10, 80)
# Kraken Pro's entry-level taker fee on 2026-12-29.
MAIN_FEE_BPS = 80
MAIN_MODEL = "GRU"
MIN_BOOTSTRAP_BLOCKS = 20

CLASS_RULE = "predicted class"
MOVE_RULE = "expected move"
SKIPPED = ("no next second", "next second in another segment", "too thin")


@dataclass(frozen=True)
class Book:
    """One symbol's ``book_1s`` rows in time order. Missing levels are NaN."""

    t: np.ndarray
    segment: np.ndarray
    mid: np.ndarray
    bid_px: np.ndarray
    bid_qty: np.ndarray
    ask_px: np.ndarray
    ask_qty: np.ndarray

    def find(self, t: np.ndarray) -> np.ndarray:
        """Positions of the seconds ``t``, or -1 where a second is missing."""
        position = np.minimum(np.searchsorted(self.t, t), len(self.t) - 1)
        return np.where(self.t[position] == t, position, -1)

    def before(self, end: int) -> "Book":
        keep = self.t < end
        return Book(*(getattr(self, field.name)[keep] for field in fields(self)))

    def spread_bps(self, position: np.ndarray) -> np.ndarray:
        spread = self.ask_px[position, 0] - self.bid_px[position, 0]
        return spread / self.mid[position] * 1e4


@dataclass(frozen=True)
class Trade:
    signal_t: int
    entry_t: int
    exit_t: int
    direction: int
    quantity: float
    entry_value: float
    exit_value: float
    mid_change: float  # of the mid price, from entry to exit
    late_exit: bool

    @property
    def before_fees(self) -> float:
        return self.direction * (self.exit_value - self.entry_value)

    @property
    def mid_to_mid(self) -> float:
        return self.direction * self.quantity * self.mid_change

    def net(self, fee_bps: float) -> float:
        return self.before_fees - fee_bps / 1e4 * (self.entry_value + self.exit_value)


def quantity_for(prices: Iterable[float], quantities: Iterable[float], dollars: float):
    """How much ``dollars`` buys or sells down the levels, or ``None`` if they run out."""
    total = 0.0
    for price, quantity in zip(prices, quantities, strict=True):
        value = price * quantity
        if value >= dollars:
            return total + dollars / price
        if not value > 0:  # a missing level
            break
        dollars -= value
        total += quantity
    return None


def value_of(prices: Iterable[float], quantities: Iterable[float], wanted: float):
    """The dollars for trading ``wanted`` down the levels, or ``None`` if they run out."""
    total = 0.0
    for price, quantity in zip(prices, quantities, strict=True):
        if quantity >= wanted:
            return total + wanted * price
        if not quantity > 0:
            break
        wanted -= quantity
        total += quantity * price
    return None


def simulate(book: Book, t: np.ndarray, directions: np.ndarray) -> tuple[list[Trade], Counter]:
    """Trade one symbol. ``directions`` is 1 to buy, -1 to sell short and 0 for nothing.

    Also counts the signals that led to no trade or to one without a known end.
    """
    # The last position of the segment that each row belongs to.
    changes = np.flatnonzero(book.segment[1:] != book.segment[:-1])
    ends = np.append(changes, len(book.t) - 1)
    segment_end = ends[np.searchsorted(ends, np.arange(len(book.t)))]

    signals = np.flatnonzero(directions)
    signal_at = book.find(t[signals])
    entry_at = book.find(t[signals] + DELAY_S)
    trades: list[Trade] = []
    counts: Counter = Counter()
    free_from = 0
    for signal, here, entry in zip(signals, signal_at, entry_at, strict=True):
        signal_t, direction = int(t[signal]), int(directions[signal])
        entry_t = signal_t + DELAY_S
        if entry_t < free_from:
            continue
        if entry < 0:
            counts["no next second"] += 1
            continue
        if book.segment[entry] != book.segment[here]:
            counts["next second in another segment"] += 1
            continue
        buy, sell = (book.ask_px, book.ask_qty), (book.bid_px, book.bid_qty)
        (entry_px, entry_qty), (exit_px, exit_qty) = (buy, sell) if direction > 0 else (sell, buy)
        quantity = quantity_for(entry_px[entry].tolist(), entry_qty[entry].tolist(), ORDER_DOLLARS)
        if quantity is None:
            counts["too thin"] += 1
            continue

        # Nobody could know at entry that the exit would be hard, so a trade that can't be
        # closed on time is closed later, never left out.
        last = segment_end[entry]
        exit_at = int(np.searchsorted(book.t, entry_t + HOLDING_S))
        exit_value = None
        while exit_at <= last:
            exit_value = value_of(exit_px[exit_at].tolist(), exit_qty[exit_at].tolist(), quantity)
            if exit_value is not None:
                break
            exit_at += 1
        if exit_value is None:
            counts["unfinished"] += 1
            free_from = int(book.t[last])
            continue

        exit_t = int(book.t[exit_at])
        free_from = exit_t
        trades.append(
            Trade(
                signal_t,
                entry_t,
                exit_t,
                direction,
                quantity,
                ORDER_DOLLARS,
                exit_value,
                float(book.mid[exit_at] - book.mid[entry]),
                exit_t > entry_t + HOLDING_S,
            )
        )
    return trades, counts


def class_directions(predicted: np.ndarray) -> np.ndarray:
    return (predicted == UP).astype(int) - (predicted == DOWN).astype(int)


def expected_move_directions(
    p_up: np.ndarray,
    p_down: np.ndarray,
    mean_move_bps: np.ndarray,
    spread_bps: np.ndarray,
    fee_bps: float,
) -> np.ndarray:
    """Trade only if the expected move is larger than the spread and both fees."""
    expected = (p_up - p_down) * mean_move_bps
    worth_it = np.abs(expected) > 2 * fee_bps + spread_bps
    return np.where(worth_it, np.sign(expected), 0).astype(int)


def summarize(
    trades: list[Trade], counts: Counter, hours: float, fees: Iterable[float]
) -> dict[str, Any]:
    """Averages per trade in basis points of the order size, with block bootstrap intervals."""
    longs = sum(trade.direction > 0 for trade in trades)
    result: dict[str, Any] = {
        "trades": len(trades),
        "long": longs,
        "short": len(trades) - longs,
        "trades_per_hour": len(trades) / hours,
        "skipped_entries": {reason: counts[reason] for reason in SKIPPED},
        "late_exits": sum(trade.late_exit for trade in trades),
        "unfinished": counts["unfinished"],
    }
    t = np.array([trade.signal_t for trade in trades], dtype=np.int64)
    result["bootstrap_blocks"] = len(np.unique(t // BOOTSTRAP_BLOCK_S))
    turnover = sum(trade.entry_value + trade.exit_value for trade in trades)
    before = np.array([trade.before_fees for trade in trades])
    result["break_even_fee_bps"] = float(before.sum() / turnover * 1e4) if trades else None
    result["mid_to_mid"] = _average(t, np.array([trade.mid_to_mid for trade in trades]))
    result["after_spread"] = _average(t, before)
    result["net"] = {}
    for fee in fees:
        net = np.array([trade.net(fee) for trade in trades])
        share = float(np.mean(net > 0)) if trades else None
        result["net"][fee] = _average(t, net) | {"profitable_share": share}
    return result


def _average(t: np.ndarray, dollars: np.ndarray) -> dict[str, Any]:
    if not len(t):
        return {"bps": None, "interval": None}
    bps = dollars / ORDER_DOLLARS * 1e4
    block, draws = block_draws(t)
    samples = (draws @ np.bincount(block, bps)) / (draws @ np.bincount(block))
    # One block always gives the same value, which is not an interval.
    return {"bps": float(bps.mean()), "interval": interval(samples) if block.max() else None}


def load_books(data: Path) -> dict[str, Book]:
    with duckdb.connect() as con:
        load_book(con, data)
        rows = con.execute("SELECT * FROM book ORDER BY symbol, t").fetchnumpy()

    def side(column: str, own: np.ndarray) -> np.ndarray:
        levels = [np.ma.asarray(rows[f"{column}_{i}"], dtype=float)[own] for i in range(LEVELS)]
        return np.column_stack([np.ma.filled(level, np.nan) for level in levels])

    symbols = np.asarray(rows["symbol"], dtype=str)
    books = {}
    for symbol in np.unique(symbols):
        own = symbols == symbol
        books[str(symbol)] = Book(
            np.asarray(rows["t"], dtype=np.int64)[own],
            np.unique(np.asarray(rows["segment_id"], dtype=str)[own], return_inverse=True)[1],
            np.ma.filled(np.ma.asarray(rows["mid"], dtype=float)[own], np.nan),
            *(side(column, own) for column in ("bid_px", "bid_qty", "ask_px", "ask_qty")),
        )
    return books


def check_match(symbol: str, book: Book, t: np.ndarray, forward_return: np.ndarray) -> None:
    """Raise ``ValueError`` if the predictions were not made from this book."""
    now, later = book.find(t), book.find(t + MAIN_HORIZON)
    if missing := np.count_nonzero((now < 0) | (later < 0)):
        raise ValueError(f"{symbol}: the book has no data for {missing} of {len(t)} predictions")
    returns = book.mid[later] / book.mid[now] - 1
    if wrong := np.count_nonzero(~(np.abs(returns - forward_return) < 1e-12)):
        raise ValueError(
            f"{symbol}: {wrong} of {len(t)} predictions belong to a different book: "
            "their returns do not match"
        )


def run(predictions: Path, data: Path, out: Path) -> dict[str, Any]:
    """Backtest every model of an experiment and write the results to ``out``."""
    experiment = json.loads((predictions / "metrics.json").read_text())
    table = pq.read_table(predictions / "predictions.parquet")
    if "mean_move_bps" not in table.column_names:
        raise ValueError(f"{predictions} is from an older version; run the experiment again")
    columns = {name: table[name].to_numpy(zero_copy_only=False) for name in table.column_names}
    books = load_books(data)

    results: dict[str, Any] = {}
    saved: list[dict[str, Any]] = []
    for symbol in dict.fromkeys(columns["symbol"]):
        if symbol not in books:
            raise ValueError(f"there is no book for {symbol} in {data}")
        book = books[symbol]
        if not experiment["final"]:
            # The exit comes after the label, so the last trades could reach into the holdout.
            holdout = datetime.fromisoformat(experiment["time_range"]["holdout_start"])
            book = book.before(int(holdout.replace(tzinfo=UTC).timestamp()))
        results[symbol] = {}
        for model in dict.fromkeys(columns["model"]):
            own = np.flatnonzero((columns["symbol"] == symbol) & (columns["model"] == model))
            own = own[np.argsort(columns["t"][own], kind="stable")]
            rows = {name: values[own] for name, values in columns.items()}
            t = rows["t"]
            check_match(symbol, book, t, rows["forward_return"])
            hours = len(t) / 3600
            log.info("%s: %s", symbol, model)

            trades, counts = simulate(book, t, class_directions(rows["predicted"]))
            result = {CLASS_RULE: summarize(trades, counts, hours, FEES_BPS)}
            saved += _records(trades, symbol, model, CLASS_RULE, None)
            if np.isfinite(rows["p_up"].astype(float)).all():
                result[MOVE_RULE] = {}
                for fee in FEES_BPS:
                    directions = expected_move_directions(
                        rows["p_up"],
                        rows["p_down"],
                        rows["mean_move_bps"],
                        book.spread_bps(book.find(t)),
                        fee,
                    )
                    trades, counts = simulate(book, t, directions)
                    result[MOVE_RULE][fee] = summarize(trades, counts, hours, [fee])
                    saved += _records(trades, symbol, model, MOVE_RULE, fee)
            results[symbol][model] = result

    report = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": repo.git_state(),
        "predictions": {
            "path": str(predictions),
            "git": experiment["git"],
            "time_range": experiment["time_range"],
        },
        "data": str(data),
        "final": experiment["final"],
        "rules": {
            "order_dollars": ORDER_DOLLARS,
            "delay_s": DELAY_S,
            "holding_s": HOLDING_S,
            "positions_per_symbol": 1,
            "book_levels": LEVELS,
            "fees_bps_per_side": FEES_BPS,
            "main_fee_bps": MAIN_FEE_BPS,
            "main_model": MAIN_MODEL,
            "bootstrap_block_s": BOOTSTRAP_BLOCK_S,
            "bootstrap_rounds": BOOTSTRAP_ROUNDS,
        },
        "results": results,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "backtest.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "backtest.md").write_text(_summary(report))
    pq.write_table(pa.Table.from_pylist(saved, _TRADES), out / "trades.parquet", compression="zstd")
    _plot(results, out / "backtest.png")
    log.info("results in %s", out)
    return report


_TRADES = pa.schema(
    [
        ("symbol", pa.string()),
        ("model", pa.string()),
        ("rule", pa.string()),
        ("rule_fee_bps", pa.float64()),
        ("signal_t", pa.int64()),
        ("entry_t", pa.int64()),
        ("exit_t", pa.int64()),
        ("direction", pa.int8()),
        ("quantity", pa.float64()),
        ("entry_value", pa.float64()),
        ("exit_value", pa.float64()),
        ("mid_to_mid", pa.float64()),
        ("before_fees", pa.float64()),
        ("late_exit", pa.bool_()),
    ]
)


def _records(
    trades: list[Trade], symbol: str, model: str, rule: str, fee: float | None
) -> list[dict[str, Any]]:
    labels = {"symbol": symbol, "model": model, "rule": rule, "rule_fee_bps": fee}
    return [
        labels | {name: getattr(trade, name) for name in _TRADES.names if name not in labels}
        for trade in trades
    ]


def _bps(average: dict[str, Any], with_interval: bool = True) -> str:
    if average["bps"] is None:
        return ""
    text = f"{average['bps']:+.2f}"
    if with_interval and average["interval"]:
        text += f" ({average['interval'][0]:+.2f} to {average['interval'][1]:+.2f})"
    return text


def _summary(report: dict[str, Any]) -> str:
    results, rules = report["results"], report["rules"]
    times = report["predictions"]["time_range"]
    if report["final"]:
        source = f"**final holdout**, {times['holdout_start']} to {times['end']} UTC"
    else:
        source = f"development data, {times['start']} to {times['holdout_start']} UTC. "
        source += "The holdout is not included"
    lines = [
        "# Backtest summary",
        "",
        f"- Data: {source}",
        f"- Orders of ${rules['order_dollars']:,.0f}, entered {rules['delay_s']} s after the "
        f"signal and held for {rules['holding_s']} s",
        "- All profits are averages per trade in basis points (bps), with 95% block bootstrap "
        "intervals",
    ]
    main = {s: r[MAIN_MODEL][CLASS_RULE] for s, r in results.items() if MAIN_MODEL in r}
    every = [model[CLASS_RULE] for by_model in results.values() for model in by_model.values()]
    fewest = min(result["bootstrap_blocks"] for result in every)
    if fewest < MIN_BOOTSTRAP_BLOCKS:
        lines += [
            "",
            f"**Too little data to judge anything.** Some intervals rest on only {fewest} blocks "
            "of 10 minutes, so this run only shows that the backtest works.",
        ]
    lines += ["", f"## Main result: {MAIN_MODEL}, {MAIN_FEE_BPS} bps per side", ""]
    if main:
        lines += [
            "| Symbol | Trades | Net per trade | Break-even fee per side |",
            "|---|---|---|---|",
        ]
        for symbol, result in main.items():
            fee = result["break_even_fee_bps"]
            net = _bps(result["net"][MAIN_FEE_BPS])
            lines.append(
                f"| {symbol} | {result['trades']} | {net} | "
                f"{'' if fee is None else f'{fee:+.2f} bps'} |"
            )
    else:
        lines.append(f"The experiment was run without the {MAIN_MODEL}.")

    lines += [
        "",
        "## All models, trading on the predicted class",
        "",
        "Without a fee, the net profit is the one after spread and depth.",
        "",
        "| Symbol | Model | Trades (long, short) | Per hour | Mid to mid | After spread and depth "
        "| Net at 10 bps | Net at 80 bps | Break-even fee |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for symbol, by_model in results.items():
        for model, both in by_model.items():
            result = both[CLASS_RULE]
            fee = result["break_even_fee_bps"]
            cells = [
                symbol,
                model,
                f"{result['trades']} ({result['long']}, {result['short']})",
                f"{result['trades_per_hour']:.0f}",
                _bps(result["mid_to_mid"]),
                _bps(result["after_spread"]),
                _bps(result["net"][10]),
                _bps(result["net"][80]),
                "" if fee is None else f"{fee:+.2f}",
            ]
            lines.append(f"| {' | '.join(cells)} |")

    lines += [
        "",
        "| Symbol | Model | Profitable at 0 bps | At 10 bps | At 80 bps "
        "| Skipped entries | Late exits | Unfinished |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for symbol, by_model in results.items():
        for model, both in by_model.items():
            result = both[CLASS_RULE]
            shares = [result["net"][fee]["profitable_share"] for fee in FEES_BPS]
            cells = [
                symbol,
                model,
                *("" if share is None else f"{share:.1%}" for share in shares),
                str(sum(result["skipped_entries"].values())),
                str(result["late_exits"]),
                str(result["unfinished"]),
            ]
            lines.append(f"| {' | '.join(cells)} |")

    lines += [
        "",
        "## Secondary rule: trade only when the expected move exceeds the costs",
        "",
        "| Symbol | Model | Fee per side | Trades | Mid to mid | After spread and depth "
        "| Net at this fee | Profitable |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for symbol, by_model in results.items():
        for model, both in by_model.items():
            for fee, result in both.get(MOVE_RULE, {}).items():
                net = result["net"][fee]
                share = net["profitable_share"]
                cells = [
                    symbol,
                    model,
                    f"{fee} bps",
                    str(result["trades"]),
                    _bps(result["mid_to_mid"]),
                    _bps(result["after_spread"]),
                    _bps(net),
                    "" if share is None else f"{share:.1%}",
                ]
                lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def _plot(results: dict[str, Any], path: Path) -> None:
    height = 0.45 * max(len(by_model) for by_model in results.values()) + 0.8
    fig, axes = plt.subplots(
        len(results), 2, figsize=(11, height * len(results) + 0.8), squeeze=False,
        sharey="row", layout="constrained",
    )  # fmt: skip
    for (left, right), (symbol, by_model) in zip(axes, results.items(), strict=True):
        shown = {m: r[CLASS_RULE] for m, r in by_model.items() if r[CLASS_RULE]["trades"]}
        places = np.arange(len(shown))
        mid = [r["mid_to_mid"]["bps"] for r in shown.values()]
        spread = [r["after_spread"]["bps"] for r in shown.values()]
        net = [r["net"][MAIN_FEE_BPS]["bps"] for r in shown.values()]
        left.hlines(places, spread, mid, color=AXIS, linewidth=2, zorder=1)
        left.scatter(mid, places, s=64, color=BLUE, edgecolor="white", label="mid to mid")
        left.scatter(
            spread, places, s=64, color=ORANGE, edgecolor="white", label="after spread and depth"
        )
        left.axvline(0, color=MUTED, linewidth=1, zorder=0)
        left.grid(axis="x", color=GRID, linewidth=0.8)
        left.set_axisbelow(True)
        left.set_yticks(places, list(shown))
        left.invert_yaxis()
        left.set_title(f"{symbol}, before fees", loc="left", color=INK, fontsize=11)
        bars = right.barh(places, net, height=0.5, color=AQUA)
        right.bar_label(bars, [f"{v:.1f}" for v in net], padding=4, color=INK, fontsize=9)
        right.axvline(0, color=MUTED, linewidth=1)
        right.margins(x=0.15)
        title = f"{symbol}, after {MAIN_FEE_BPS} bps per side"
        right.set_title(title, loc="left", color=INK, fontsize=11)
        for ax in (left, right):
            style(ax)
    axes[-1][0].set_xlabel("bps per trade", color=MUTED, fontsize=9)
    axes[-1][1].set_xlabel("bps per trade (different scale)", color=MUTED, fontsize=9)
    fig.suptitle("Average profit per trade", color=INK, fontsize=12)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)
