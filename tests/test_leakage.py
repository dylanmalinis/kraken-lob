"""Checks that nothing from the future reaches a feature, a training row or a score."""

import dataclasses

import numpy as np
import pytest
from market import T0, write_market

from lob.baselines import MODELS, SIMPLE_MODELS, class_frequencies, lightgbm, logistic_regression
from lob.evaluate import (
    EMBARGO_S,
    Dataset,
    Split,
    evaluate,
    holdout_start,
    summarize,
    walk_forward_splits,
)
from lob.experiment import load
from lob.labels import HORIZONS, MAIN_HORIZON

BTC = "BTC/USD"
LEARNED = {"logistic regression": logistic_regression, "LightGBM": lightgbm}


@pytest.fixture(scope="module")
def signal_market(tmp_path_factory) -> Dataset:
    """Two hours in which the imbalance really does predict the next moves."""
    root = tmp_path_factory.mktemp("market")
    write_market(root, 7200, signal=1.0)
    return load(root)[BTC]


def macro_f1(data: Dataset, models) -> dict[str, float]:
    splits = walk_forward_splits([data], int(data.t[0]), int(data.t[-1]) + 1, 1500)
    results = evaluate(data, splits, MAIN_HORIZON, {"floor": class_frequencies, **models})
    summary = summarize(results, ["floor"])
    return {name: model["macro_f1"] for name, model in summary["models"].items()}


@pytest.mark.parametrize("cut", [T0 + 60, T0 + 150, T0 + 151, T0 + 298])
def test_changing_the_future_leaves_earlier_features_identical(tmp_path, cut):
    write_market(tmp_path / "original", 300)
    write_market(tmp_path / "changed", 300, rewrite_after=cut)
    original = load(tmp_path / "original")[BTC]
    changed = load(tmp_path / "changed")[BTC]

    until = original.t <= cut
    assert until.sum() == cut - T0 - 59
    np.testing.assert_array_equal(original.x[until], changed.x[until])
    assert not np.array_equal(original.x[~until], changed.x[~until])
    for k in HORIZONS:
        known = original.t + k <= cut
        np.testing.assert_array_equal(original.forward[k][known], changed.forward[k][known])


def test_nothing_crosses_from_one_segment_into_the_next(tmp_path):
    # The second segment starts one second after the first ends, at twice the price.
    first, second, both = (tmp_path / name for name in ("first", "second", "both"))
    later = {"seed": 1, "segment": "b", "start": T0 + 200, "price": 20_000}
    write_market(first, 200)
    write_market(second, 200, **later)
    write_market(both, 200)
    write_market(both / "extra", 200, **later)
    for table in ("book_1s", "bbo"):
        (both / "extra" / table).rename(both / table / "extra")

    alone = [load(first)[BTC], load(second)[BTC]]
    joined = load(both)[BTC]

    np.testing.assert_array_equal(joined.t, np.concatenate([part.t for part in alone]))
    np.testing.assert_array_equal(joined.x, np.concatenate([part.x for part in alone]))
    for k in HORIZONS:
        expected = np.concatenate([part.forward[k] for part in alone])
        np.testing.assert_array_equal(joined.forward[k], expected)
        assert np.isnan(joined.forward[k][joined.t == T0 + 200 - k]).all()


@pytest.mark.parametrize("block_s", [300, 900, 3600])
def test_training_labels_end_before_the_test_block(block_s):
    t = np.arange(T0, T0 + 6 * 3600)
    data = Dataset(t, np.zeros((len(t), 1)), {k: np.zeros(len(t)) for k in HORIZONS})
    splits = walk_forward_splits([data], T0, T0 + len(t), block_s)

    assert len(splits) >= 3
    assert splits[-1].test_end == T0 + len(t)
    for split in splits:
        for k in HORIZONS:
            train, test = t[split.train_rows(data, k)], t[split.test_rows(data, k)]
            assert train.max() + k + EMBARGO_S == split.test_start - 1
            assert test.min() == split.test_start
            assert test.max() == split.test_end - 1


def test_the_holdout_cannot_reach_the_other_rows():
    t = np.arange(T0, T0 + 1000)
    data = Dataset(t, np.zeros((1000, 1)), {k: np.zeros(1000) for k in HORIZONS})
    start = holdout_start(T0, T0 + 1000)
    assert start == T0 + 800

    before = data.before(start)

    assert before.t.max() == start - 1
    for k in HORIZONS:
        labelled = before.t[np.isfinite(before.forward[k])]
        assert labelled.max() + k == start - 1


def test_models_find_a_real_signal_but_not_a_shuffled_one(signal_market):
    def with_shuffled_labels(model):
        def predict(train, y_train, test):
            return model(train, np.random.default_rng(1).permutation(y_train), test)

        return predict

    shuffled = {f"{name} shuffled": with_shuffled_labels(m) for name, m in LEARNED.items()}
    f1 = macro_f1(signal_market, {**LEARNED, **shuffled})

    for name in LEARNED:
        assert f1[name] > f1["floor"] + 0.1
        assert f1[f"{name} shuffled"] < f1["floor"] + 0.05


def test_a_planted_leak_is_obvious(signal_market):
    label = np.nan_to_num(signal_market.forward[MAIN_HORIZON])
    leaking = dataclasses.replace(signal_market, x=np.column_stack([signal_market.x, label]))

    honest, leaked = macro_f1(signal_market, LEARNED), macro_f1(leaking, LEARNED)

    assert honest["LightGBM"] < 0.8
    assert leaked["LightGBM"] > 0.95
    assert leaked["logistic regression"] > honest["logistic regression"] + 0.1


def test_thresholds_and_models_see_training_rows_only(signal_market):
    split = Split(T0 + 4000, T0 + 5000)
    changed = dataclasses.replace(
        signal_market,
        forward={k: np.where(signal_market.t >= split.test_start, 1.0, v)
                 for k, v in signal_market.forward.items()},
    )  # fmt: skip

    [a] = evaluate(signal_market, [split], MAIN_HORIZON, MODELS)
    [b] = evaluate(changed, [split], MAIN_HORIZON, MODELS)

    assert a.threshold == b.threshold
    assert a.mean_move == b.mean_move > 0
    keep = np.isin(b.t, a.t)
    for name in MODELS:
        if name not in SIMPLE_MODELS:
            np.testing.assert_array_equal(a.predictions[name][0], b.predictions[name][0][keep])
