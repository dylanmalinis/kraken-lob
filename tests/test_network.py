"""The network: its input, its validation split, and what it can and cannot learn."""

import dataclasses
import json
import math

import duckdb
import numpy as np
import pyarrow.parquet as pq
import pytest
from market import T0, MarketFiles, write_market

from lob import evaluate, gru
from lob.baselines import MODELS, class_frequencies
from lob.cli import main
from lob.evaluate import Dataset, Split, scores
from lob.experiment import load
from lob.features import build_features, load_book
from lob.gru import Network, validation_split
from lob.labels import HORIZONS, MAIN_HORIZON
from lob.sequences import CHANNELS, WINDOW, align, build_steps, windows

BTC = "BTC/USD"
COLUMN = {name: number for number, name in enumerate(CHANNELS)}


@pytest.fixture(scope="module")
def signal_market(tmp_path_factory) -> Dataset:
    root = tmp_path_factory.mktemp("market")
    write_market(root, 7200, signal=1.0)
    return load(root)[BTC]


def all_windows(data: Dataset) -> np.ndarray:
    return windows(data.steps.values, data.steps.last)


def test_channels(tmp_path):
    files = MarketFiles(tmp_path)
    for second in range(64):
        files.second(T0 + second, "a", 100.0, 1.0, 101.0, 1.0)
    files.second(T0 + 64, "a", 101.0, 3.0, 102.0, 1.0, deeper_bid=2.0, deeper_ask=1.0)
    files.change(T0 - 0.5, "a", 100.0, 2.0, 101.0, 3.0)
    files.change(T0 + 63.2, "a", 100.0, 5.0, 101.0, 3.0)  # +3
    files.change(T0 + 64, "a", 101.0, 3.0, 102.0, 1.0)  # better bid +3, ask of 3 is gone +3
    files.close()

    with duckdb.connect() as con:
        load_book(con, tmp_path)
        build_features(con, tmp_path)
        build_steps(con)
        columns = ", ".join(CHANNELS)
        rows = con.execute(f"SELECT {columns} FROM steps ORDER BY t").fetchall()
    first, quiet, last = (dict(zip(CHANNELS, rows[i], strict=True)) for i in (0, 63, 64))

    assert len(rows) == 65
    assert first["return_1"] is None
    assert quiet["return_1"] == quiet["flow"] == quiet["activity"] == quiet["imbalance_10"] == 0
    assert last["return_1"] == pytest.approx((101.5 / 100.5 - 1) * 1e4)
    assert last["spread_bps"] == pytest.approx(1 / 101.5 * 1e4)
    assert last["microprice_bps"] == pytest.approx(0.25 / 101.5 * 1e4)
    assert last["imbalance_1"] == pytest.approx(2 / 4)
    assert last["imbalance_5"] == pytest.approx((11 - 5) / (11 + 5))
    assert last["imbalance_10"] == pytest.approx((21 - 10) / (21 + 10))
    assert last["log_depth"] == pytest.approx(math.log(31))
    # 3 + 6, divided by the mean of 3 and 1 at this second.
    assert last["flow"] == pytest.approx(9 / 2)
    assert last["activity"] == pytest.approx(math.log(1 + 2))


def test_a_window_holds_the_last_60_seconds_oldest_first(signal_market):
    steps = signal_market.steps
    seconds = windows(steps.t[:, None], steps.last)

    assert all_windows(signal_market).shape == (len(signal_market.t), WINDOW, len(CHANNELS))
    for row in (0, 1, 500, len(signal_market.t) - 1):
        t = signal_market.t[row]
        assert seconds[row, :, 0].tolist() == list(range(t - 59, t + 1))
        # The return channel, added up, is the 30 s return that the features have.
        recent = all_windows(signal_market)[row, -30:, COLUMN["return_1"]] / 1e4
        assert (np.prod(1 + recent) - 1) * 1e4 == pytest.approx(signal_market.x[row, 13], abs=1e-2)


def test_selected_rows_keep_their_windows_and_nothing_later(signal_market):
    keep = (signal_market.t >= T0 + 1000) & (signal_market.t < T0 + 1100)

    rows = signal_market.rows(keep)

    np.testing.assert_array_equal(windows(rows.steps, rows.last), all_windows(signal_market)[keep])
    assert len(rows.steps) == 59 + 100


@pytest.mark.parametrize("cut", [T0 + 60, T0 + 150, T0 + 298])
def test_changing_the_future_leaves_earlier_windows_identical(tmp_path, cut):
    write_market(tmp_path / "original", 300)
    write_market(tmp_path / "changed", 300, rewrite_after=cut)
    original = load(tmp_path / "original")[BTC]
    changed = load(tmp_path / "changed")[BTC]

    until = original.t <= cut
    a, b = all_windows(original), all_windows(changed)
    np.testing.assert_array_equal(a[until], b[until])
    assert not np.array_equal(a[~until], b[~until])


def test_no_window_crosses_two_segments(tmp_path):
    first, second, both = (tmp_path / name for name in ("first", "second", "both"))
    later = {"seed": 1, "segment": "b", "start": T0 + 200, "price": 20_000}
    write_market(first, 200)
    write_market(second, 200, **later)
    write_market(both, 200)
    write_market(both / "extra", 200, **later)
    for table in ("book_1s", "bbo"):
        (both / "extra" / table).rename(both / table / "extra")

    alone = np.concatenate([all_windows(load(root)[BTC]) for root in (first, second)])

    np.testing.assert_array_equal(all_windows(load(both)[BTC]), alone)


def test_incomplete_windows_are_refused():
    t = np.arange(200)
    segments = np.where(t < 100, "a", "b")
    values = np.ones((200, 2))

    assert align(np.array([59, 99, 159]), t, segments, values).last.tolist() == [59, 99, 159]
    for row in (58, 100, 158, 200):
        with pytest.raises(ValueError, match="60 complete seconds"):
            align(np.array([row]), t, segments, values)
    with pytest.raises(ValueError, match="60 complete seconds"):
        align(np.array([98]), np.delete(t, 70), np.delete(segments, 70), values[1:])
    values[70, 1] = np.nan
    with pytest.raises(ValueError, match="60 complete seconds"):
        align(np.array([99]), t, segments, values)


def test_nothing_from_the_holdout_is_left(signal_market):
    end = T0 + 5000

    before = signal_market.before(end)

    assert before.steps.t.max() == before.t.max() == end - 1
    assert len(before.steps.values) == len(before.steps.t)
    np.testing.assert_array_equal(
        all_windows(before), all_windows(signal_market)[signal_market.t < end]
    )


def test_fitting_labels_end_before_the_first_validation_window():
    t = np.arange(T0, T0 + 10_000)

    fitting, validation = validation_split(t)

    assert len(validation) == 1500
    assert t[validation[-1]] == t[-1]
    first_input = t[validation[0]] - WINDOW
    assert t[fitting[-1]] + max(HORIZONS) == first_input - 1


def test_too_little_data_for_validation_is_explained():
    with pytest.raises(ValueError, match="too little training data for the network"):
        validation_split(np.arange(600))


def test_training_refuses_to_share_a_process_with_other_openmp_users():
    with pytest.raises(RuntimeError, match="lightgbm, sklearn is loaded in the training process"):
        gru._train()


def test_the_network_learns_a_signal_but_not_a_shuffled_one_and_shows_a_leak(signal_market):
    steps = signal_market.steps
    answer = np.zeros((len(steps.t), 1), dtype=np.float32)
    answer[steps.last, 0] = np.nan_to_num(signal_market.forward[MAIN_HORIZON]) * 1e4
    leaking = dataclasses.replace(
        signal_market,
        steps=dataclasses.replace(steps, values=np.hstack([steps.values, answer])),
    )
    split = Split(T0 + 5000, T0 + 7200)

    with Network(seeds=[0]) as network:

        def with_shuffle(seed):
            return lambda train, y, test: network(
                train, np.random.default_rng(seed).permutation(y), test
            )

        # What a network makes of noise can line up with the signal by chance, for better or
        # worse, so a single shuffle says little.
        shuffles = {f"shuffle {seed}": with_shuffle(seed) for seed in range(12)}
        models = {"floor": class_frequencies, "honest": network, **shuffles}
        [block] = evaluate.evaluate(signal_market, [split], MAIN_HORIZON, models)
        [leaked] = evaluate.evaluate(leaking, [split], MAIN_HORIZON, {"leak": network})

    f1 = {name: scores(block.y, p)["macro_f1"] for name, p in block.predictions.items()}
    leak = scores(leaked.y, leaked.predictions["leak"])["macro_f1"]
    assert f1["honest"] > f1["floor"] + 0.1
    assert np.mean([f1[name] for name in shuffles]) < f1["floor"] + 0.05
    assert leak > 0.8
    assert leak > f1["honest"] + 0.2
    assert network.fits[0][0]["parameters"] == 4227


def test_the_same_seed_gives_identical_probabilities(signal_market):
    train = signal_market.rows(signal_market.t < T0 + 2000)
    test = signal_market.rows(signal_market.t >= T0 + 6900)
    y = np.arange(len(train.t)) % 3

    runs = []
    for _ in range(2):
        with Network(seeds=[0, 1], max_epochs=2) as network:
            _, mean = network(train, y, test)
        runs.append(network.seed_probabilities[0])

    np.testing.assert_array_equal(runs[0], runs[1])
    assert not np.array_equal(runs[0][0], runs[0][1])
    np.testing.assert_allclose(mean, (runs[0][0] + runs[0][1]) / 2)


def test_experiment_with_and_without_the_network(tmp_path, monkeypatch):
    monkeypatch.setitem(gru.SETTINGS, "max_epochs", 1)
    monkeypatch.setattr(evaluate, "BOOTSTRAP_ROUNDS", 50)
    data = tmp_path / "data"
    write_market(data, 3600, signal=1.0)
    command = ["experiment", "--data", str(data), "--block-minutes", "10", "--out"]

    assert main([*command, str(tmp_path / "with")]) == 0
    assert main([*command, str(tmp_path / "without"), "--skip-network"]) == 0

    full, quick = (
        json.loads((tmp_path / name / "metrics.json").read_text()) for name in ("with", "without")
    )
    for horizon in map(str, HORIZONS):
        ours, theirs = (report["results"][BTC][horizon]["models"] for report in (full, quick))
        assert set(ours) - set(theirs) == ({"GRU"} if horizon == "10" else set())
        assert {name: ours[name] for name in MODELS} == theirs
    result = full["results"][BTC]["10"]
    assert [(pair["first"], pair["second"]) for pair in result["comparisons"]] == [
        ("GRU", "LightGBM"),
        ("GRU", "logistic regression"),
        ("LightGBM", "logistic regression"),
    ]
    assert len(quick["results"][BTC]["10"]["comparisons"]) == 1
    assert set(result["network_macro_f1_by_seed"]) == {"0", "1", "2"}
    assert full["network"]["parameters"] == 4227
    assert np.shape(full["network"]["fits"][BTC]) == (3, 3)
    assert quick["network"] is None
    assert "GRU − LightGBM (**main**)" in (tmp_path / "with/summary.md").read_text()

    saved = pq.read_table(tmp_path / "with/predictions.parquet").to_pylist()
    rows = {name: [] for name in [*MODELS, "GRU"]}
    for row in saved:
        rows[row["model"]].append((row["symbol"], row["t"], row["test_block"], row["class"]))
        if row["model"] in ("GRU", "LightGBM"):
            chances = [row["p_down"], row["p_flat"], row["p_up"]]
            assert sum(chances) == pytest.approx(1)
            assert row["predicted"] == int(np.argmax(chances))
    assert len({block for _, _, block, _ in rows["GRU"]}) == 3
    assert all(own == rows["GRU"] for own in rows.values())
