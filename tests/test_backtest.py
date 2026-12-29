"""The backtest against trades worked out by hand, and its rules on generated markets."""

import json
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq
import pytest
from market import T0, write_market

from lob import evaluate
from lob.backtest import (
    CLASS_RULE,
    FEES_BPS,
    MOVE_RULE,
    Book,
    class_directions,
    expected_move_directions,
    quantity_for,
    simulate,
    summarize,
    value_of,
)
from lob.cli import main
from lob.labels import DOWN, FLAT, UP

DEEP = 1e6


class Market:
    """A book that is quiet, deep and one dollar wide until a test changes it."""

    def __init__(self, seconds: int, price: float = 100.0) -> None:
        steps = np.arange(10)
        self.t = np.arange(seconds)
        self.segment = np.zeros(seconds, dtype=int)
        self.bid_px = np.tile(price - steps, (seconds, 1)).astype(float)
        self.ask_px = np.tile(price + 1 + steps, (seconds, 1)).astype(float)
        self.bid_qty = np.full((seconds, 10), DEEP)
        self.ask_qty = np.full((seconds, 10), DEEP)

    def set(self, second: int, side: str, levels: list[tuple[float, float]]) -> None:
        """Replace one side of one second. All other levels are missing."""
        prices, quantities = getattr(self, f"{side}_px"), getattr(self, f"{side}_qty")
        prices[second], quantities[second] = np.nan, np.nan
        for i, (price, quantity) in enumerate(levels):
            prices[second, i], quantities[second, i] = price, quantity

    def move(self, seconds, amount) -> None:
        self.bid_px[seconds] += amount
        self.ask_px[seconds] += amount

    def book(self) -> Book:
        mid = (self.bid_px[:, 0] + self.ask_px[:, 0]) / 2
        sides = (self.bid_px, self.bid_qty, self.ask_px, self.ask_qty)
        return Book(self.t, self.segment, mid, *(side.copy() for side in sides))

    def trade(self, signals: dict[int, int]):
        directions = np.array([signals.get(second, 0) for second in self.t])
        return simulate(self.book(), self.t, directions)


def random_market(seconds: int, seed: int = 0) -> tuple[Market, np.ndarray]:
    rng = np.random.default_rng(seed)
    market = Market(seconds, price=1000.0)
    market.move(slice(None), np.cumsum(rng.integers(-2, 3, seconds))[:, None])
    return market, rng.integers(-1, 2, seconds)


@pytest.mark.parametrize(
    ("direction", "entry", "exit_", "quantity", "exit_value", "net_80"),
    [
        (1, [(100, 4), (101, 10)], [(102, 3), (101, 10)], 9.940594, 1007.00, -90.56),
        (-1, [(100, 4), (99, 10)], [(98, 3), (99, 20)], 10.060606, 993.00, -89.44),
    ],
    ids=["long", "short"],
)
def test_worked_examples(direction, entry, exit_, quantity, exit_value, net_80):
    market = Market(20)
    entry_side, exit_side = ("ask", "bid") if direction > 0 else ("bid", "ask")
    market.set(1, entry_side, entry)
    market.set(11, exit_side, exit_)

    [trade], _ = market.trade({0: direction})

    assert (trade.signal_t, trade.entry_t, trade.exit_t) == (0, 1, 11)
    assert trade.quantity == pytest.approx(quantity, abs=1e-6)
    assert trade.exit_value == pytest.approx(exit_value)
    assert trade.net(0) * 10 == trade.before_fees * 10 == pytest.approx(70.0)
    assert trade.net(80) * 10 == pytest.approx(net_80, abs=1e-9)


def test_a_large_order_pays_the_average_over_its_levels():
    quantity = quantity_for([100, 101, 500], [4, 10, 10], 1000)

    assert quantity == pytest.approx(4 + 600 / 101)
    assert 1000 / quantity == pytest.approx((4 * 100 + 600 / 101 * 101) / (4 + 600 / 101))
    assert value_of([100, 101, 500], [4, 10, 10], 5) == 501
    assert quantity_for([100, 101], [4, 5], 1000) is None
    assert quantity_for([100, np.nan], [4, np.nan], 1000) is None
    assert value_of([100, np.nan], [4, np.nan], 5) is None


def test_only_the_entry_and_exit_seconds_matter():
    market = Market(20)
    [expected], _ = market.trade({0: 1})

    market.move(slice(2, 11), 50)
    market.move(0, -7)
    [between], _ = market.trade({0: 1})
    market.move(1, 5)
    [at_entry], _ = market.trade({0: 1})

    assert between == expected
    assert at_entry.quantity < expected.quantity


def test_later_data_does_not_change_earlier_decisions():
    market, directions = random_market(400)
    changed, other_directions = random_market(400, seed=1)
    for cut in (50, 137, 138, 300):
        for name in ("bid_px", "ask_px"):
            getattr(changed, name)[: cut + 1] = getattr(market, name)[: cut + 1]
        mixed = np.where(market.t <= cut, directions, other_directions)

        trades, _ = simulate(market.book(), market.t, directions)
        after_change, _ = simulate(changed.book(), market.t, mixed)

        def opened(result, until=cut):
            return [(x.signal_t, x.direction) for x in result if x.signal_t <= until]

        assert opened(trades) == opened(after_change) != []
        chances = np.random.default_rng(2).random((2, 400))
        inputs = chances[0], chances[1], np.full(400, 200.0)
        ours, theirs = (
            expected_move_directions(*inputs, m.book().spread_bps(m.t), 10)
            for m in (market, changed)
        )
        np.testing.assert_array_equal(ours[: cut + 1], theirs[: cut + 1])


def test_positions_never_overlap_but_may_touch():
    trades, _ = Market(100).trade(dict.fromkeys(range(100), 1))

    assert [trade.signal_t for trade in trades] == list(range(0, 81, 10))
    assert [trade.entry_t for trade in trades[1:]] == [trade.exit_t for trade in trades[:-1]]


def test_a_thin_entry_is_skipped_and_the_next_signal_is_used():
    market = Market(40)
    market.set(1, "ask", [(101, 2)])

    [trade], counts = market.trade({0: 1, 1: 1})

    assert trade.signal_t == 1
    assert counts == {"too thin": 1}


def test_a_thin_exit_is_late_and_never_left_out():
    market = Market(40)
    for second in (11, 12):
        market.set(second, "bid", [(100, 2)])
    market.move(13, -20)

    [first, second], counts = market.trade({0: 1, 11: 1, 12: 1})

    assert (first.exit_t, first.late_exit) == (13, True)
    assert first.before_fees < -150
    assert first.mid_to_mid == pytest.approx(first.quantity * -20)
    assert (second.signal_t, second.late_exit) == (12, False)
    assert not counts


def test_an_unknown_exit_is_unfinished_and_blocks_until_the_segment_ends():
    market = Market(60)
    market.segment[30:] = 1
    for second in range(15, 30):
        market.set(second, "bid", [(100, 2)])

    trades, counts = market.trade({5: 1, 12: -1, 20: -1, 35: 1})

    assert [trade.signal_t for trade in trades] == [35]
    assert counts == {"unfinished": 1}


def test_no_trade_crosses_two_segments():
    market, directions = random_market(600)
    market.segment = np.arange(600) // 37

    trades, counts = simulate(market.book(), market.t, directions)

    assert len(trades) > 20
    for trade in trades:
        seconds = [trade.signal_t, trade.entry_t, trade.exit_t]
        assert len(set(market.segment[seconds])) == 1
    assert counts["unfinished"] > 0
    assert market.trade({36: 1}) == ([], {"next second in another segment": 1})


def test_a_missing_next_second_is_counted():
    market = Market(40)
    keep = market.t != 1
    book = Book(*(values[keep] for values in vars(market.book()).values()))

    trades, counts = simulate(book, np.array([0, 5]), np.array([1, 1]))

    assert [trade.signal_t for trade in trades] == [5]
    assert counts == {"no next second": 1}


def test_a_perfect_forecast_earns_and_a_quiet_market_costs_the_spread():
    market, _ = random_market(2000)
    mid = market.book().mid
    future = np.zeros(2000, dtype=int)
    change = mid[11:] - mid[1:-10]
    future[: len(change)] = np.sign(change) * (np.abs(change) > 1)

    trades, _ = simulate(market.book(), market.t, future)
    quiet, _ = Market(200).trade(dict.fromkeys(range(200), -1))

    assert len(trades) > 50
    assert all(trade.before_fees > 0 for trade in trades)
    assert all(trade.mid_to_mid == 0 for trade in quiet)
    # Sold at 100 and bought back at 101.
    assert [trade.before_fees for trade in quiet] == pytest.approx([-10] * len(quiet))


def test_fees_and_the_break_even_fee():
    market, directions = random_market(3000)
    trades, counts = simulate(market.book(), market.t, directions)

    result = summarize(trades, counts, hours=0.5, fees=FEES_BPS)
    fee = result["break_even_fee_bps"]

    for trade in trades:
        paid = trade.before_fees - trade.net(80)
        assert paid == pytest.approx(0.008 * (trade.entry_value + trade.exit_value))
    assert sum(trade.net(fee) for trade in trades) == pytest.approx(0, abs=1e-6)
    assert result["net"][0]["bps"] == result["after_spread"]["bps"]
    assert result["trades_per_hour"] == len(trades) / 0.5
    assert result["long"] + result["short"] == result["trades"] == len(trades)
    average = np.mean([trade.net(80) for trade in trades]) / 1000 * 1e4
    low, high = result["net"][80]["interval"]
    assert result["net"][80]["bps"] == pytest.approx(average)
    assert low < average < high


def test_no_trades_leave_the_averages_empty():
    result = summarize([], simulate(Market(5).book(), np.arange(5), np.zeros(5))[1], 1, [80])

    assert result["trades"] == 0
    assert result["break_even_fee_bps"] is result["net"][80]["bps"] is None
    assert result["net"][80]["profitable_share"] is None


def test_directions():
    assert class_directions(np.array([DOWN, FLAT, UP])).tolist() == [-1, 0, 1]
    # Expected moves of 5, -5, 3 and 0 bps, with a spread of 1 bps.
    inputs = np.array([0.6, 0.1, 0.4, 0.3]), np.array([0.1, 0.6, 0.1, 0.3])
    inputs += np.full(4, 10.0), np.ones(4)
    assert expected_move_directions(*inputs, fee_bps=0).tolist() == [1, -1, 1, 0]
    assert expected_move_directions(*inputs, fee_bps=1.5).tolist() == [1, -1, 0, 0]
    assert expected_move_directions(*inputs, fee_bps=2).tolist() == [0, 0, 0, 0]
    assert expected_move_directions(*inputs, fee_bps=80).tolist() == [0, 0, 0, 0]


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    """Results of the quick models on a generated market."""
    root = tmp_path_factory.mktemp("experiment")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(evaluate, "BOOTSTRAP_ROUNDS", 50)
        write_market(root / "data", 2400, signal=1.0)
        command = ["experiment", "--data", str(root / "data"), "--out", str(root / "results")]
        assert main([*command, "--block-minutes", "5", "--skip-network"]) == 0
    return root


def test_the_command_writes_its_results(experiment, tmp_path):
    out = tmp_path / "backtest"
    command = ["backtest", "--predictions", str(experiment / "results")]

    assert main([*command, "--data", str(experiment / "data"), "--out", str(out)]) == 0

    report = json.loads((out / "backtest.json").read_text())
    assert report["final"] is False
    assert report["rules"]["fees_bps_per_side"] == [0, 10, 80]
    models = report["results"]["BTC/USD"]
    assert len(models) == 5
    assert {name for name, both in models.items() if MOVE_RULE in both} == {
        "class frequencies",
        "logistic regression",
        "LightGBM",
    }
    trades = pq.read_table(out / "trades.parquet").to_pylist()
    rows = [t for t in trades if (t["model"], t["rule"]) == ("LightGBM", CLASS_RULE)]
    result = models["LightGBM"][CLASS_RULE]
    assert len(rows) == result["trades"] > 50
    average = np.mean([row["before_fees"] for row in rows]) * 10
    assert average == pytest.approx(result["after_spread"]["bps"])
    summary = (out / "backtest.md").read_text()
    assert "The holdout is not included" in summary
    assert "Too little data to judge anything" in summary
    assert (out / "backtest.png").read_bytes().startswith(b"\x89PNG")


def test_a_development_backtest_never_reads_the_holdout(experiment, tmp_path):
    results = json.loads((experiment / "results/metrics.json").read_text())["results"]
    holdout = results["BTC/USD"]["10"]["blocks"][-1]["test_end"]
    write_market(tmp_path / "data", 2400, signal=1.0, rewrite_after=holdout - 1)

    reports = []
    for name, data in (("a", experiment / "data"), ("b", tmp_path / "data")):
        command = ["backtest", "--predictions", str(experiment / "results")]
        assert main([*command, "--data", str(data), "--out", str(tmp_path / name)]) == 0
        reports.append(json.loads((tmp_path / name / "backtest.json").read_text())["results"])
        trades = pq.read_table(tmp_path / name / "trades.parquet")
        assert max(trades["exit_t"].to_pylist()) < holdout

    assert reports[0] == reports[1]


def test_an_outage_before_the_holdout_does_not_break_the_backtest(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "BOOTSTRAP_ROUNDS", 50)
    data, results = tmp_path / "data", tmp_path / "results"
    holdout = T0 + 2060
    last_block = holdout - 300
    # 65 of 300 seconds are too few to test the last block, but they hold the exits of the
    # block before it.
    write_market(data, last_block + 65 - T0, signal=1.0)
    write_market(data / "later", 500, seed=1, segment="b", start=holdout)
    for table in ("book_1s", "bbo"):
        (data / "later" / table).rename(data / table / "later")

    command = ["experiment", "--data", str(data), "--out", str(results), "--skip-network"]
    assert main([*command, "--block-minutes", "5"]) == 0
    blocks = json.loads((results / "metrics.json").read_text())["results"]["BTC/USD"]["10"]
    assert blocks["blocks"][-1]["test_end"] == last_block

    command = ["backtest", "--predictions", str(results), "--data", str(data)]
    assert main([*command, "--out", str(tmp_path / "backtest")]) == 0

    exits = pq.read_table(tmp_path / "backtest/trades.parquet")["exit_t"].to_pylist()
    assert last_block <= max(exits) < holdout


def test_the_training_move_size_is_saved_per_block(experiment):
    report = json.loads((experiment / "results/metrics.json").read_text())
    saved = pq.read_table(experiment / "results/predictions.parquet").to_pylist()

    by_block = {row["test_block"]: row["mean_move_bps"] for row in saved}
    blocks = report["results"]["BTC/USD"]["10"]["blocks"]
    assert by_block == {block["test_start"]: block["mean_move_bps"] for block in blocks}
    assert len(set(by_block.values())) == len(blocks)


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"start": T0 + 600}, "the book has no data for"),
        ({"seed": 5}, "belong to a different book"),
    ],
)
def test_predictions_from_another_book_are_refused(experiment, tmp_path, capsys, changes, problem):
    write_market(tmp_path / "data", 2400, signal=1.0, **changes)
    command = ["backtest", "--predictions", str(experiment / "results")]

    assert main([*command, "--data", str(tmp_path / "data"), "--out", str(tmp_path / "x")]) == 1

    assert problem in capsys.readouterr().err
    assert not (tmp_path / "x").exists()


def test_the_backtest_does_not_load_the_model_libraries():
    code = "import sys, lob.backtest; print({'sklearn', 'lightgbm', 'torch'} & sys.modules.keys())"

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert done.stdout.strip() == "set()"
