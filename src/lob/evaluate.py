"""Walk-forward evaluation: train on the past, test on the block that follows."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, matthews_corrcoef

from lob.baselines import SEED, Model, Prediction
from lob.labels import CLASSES, classify, flat_threshold
from lob.sequences import WINDOW, Rows, Steps

HOLDOUT_SHARE = 0.2
MIN_TEST_BLOCKS = 3
# Blocks with less data than this, for example because the computer slept, are not tested.
MIN_BLOCK_COVERAGE = 0.25
EMBARGO_S = 60
BOOTSTRAP_BLOCK_S = 600
BOOTSTRAP_ROUNDS = 2000


@dataclass(frozen=True)
class Dataset:
    """One symbol's rows in time order. ``forward[k]`` is NaN where there is no label."""

    t: np.ndarray
    x: np.ndarray
    forward: Mapping[int, np.ndarray]
    steps: Steps | None = None  # only the network needs them

    def before(self, end: int) -> "Dataset":
        """The rows and labels that use nothing from ``end`` or later."""
        keep = self.t < end
        t = self.t[keep]
        forward = {
            k: np.where(t + k < end, values[keep], np.nan) for k, values in self.forward.items()
        }
        steps = self.steps
        if steps is not None:
            known = steps.t < end
            steps = Steps(steps.t[known], steps.values[known], steps.last[keep])
        return Dataset(t, self.x[keep], forward, steps)

    def rows(self, keep: np.ndarray) -> Rows:
        """The selected rows, with no seconds outside their windows' time range."""
        if self.steps is None:
            nothing = np.empty((0, 0), dtype=np.float32)
            return Rows(self.t[keep], self.x[keep], nothing, np.empty(0, dtype=np.int64))
        last = self.steps.last[keep]
        first = last[0] - (WINDOW - 1)
        return Rows(
            self.t[keep], self.x[keep], self.steps.values[first : last[-1] + 1], last - first
        )


@dataclass(frozen=True)
class Split:
    test_start: int
    test_end: int

    def train_rows(self, data: Dataset, horizon: int) -> np.ndarray:
        """Rows whose label is known at least ``EMBARGO_S`` before the test block starts.

        Features look back up to a minute, so without the extra time the first test rows
        would share most of their input with the last training rows.
        """
        known = data.t + horizon + EMBARGO_S < self.test_start
        return known & np.isfinite(data.forward[horizon])

    def test_rows(self, data: Dataset, horizon: int) -> np.ndarray:
        inside = (data.t >= self.test_start) & (data.t < self.test_end)
        return inside & np.isfinite(data.forward[horizon])


@dataclass(frozen=True)
class BlockResult:
    split: Split
    training_rows: int
    threshold: float
    t: np.ndarray
    y: np.ndarray
    returns: np.ndarray
    predictions: dict[str, Prediction]


def holdout_start(start: int, end: int) -> int:
    return start + int((end - start) * (1 - HOLDOUT_SHARE))


def walk_forward_splits(
    datasets: Collection[Dataset], start: int, end: int, block_s: int
) -> list[Split]:
    """Consecutive test blocks that finish at ``end``, after at least one training block."""
    splits = []
    for number in range((end - start) // block_s - 1, 0, -1):
        split = Split(end - number * block_s, end - (number - 1) * block_s)
        rows = min(
            np.count_nonzero((data.t >= split.test_start) & (data.t < split.test_end))
            for data in datasets
        )
        if rows >= MIN_BLOCK_COVERAGE * block_s:
            splits.append(split)
    if len(splits) < MIN_TEST_BLOCKS:
        needed = (MIN_TEST_BLOCKS + 1) * block_s / (1 - HOLDOUT_SHARE) / 3600
        have = (end - start) / (1 - HOLDOUT_SHARE) / 3600
        raise ValueError(
            f"not enough data for {MIN_TEST_BLOCKS} test blocks of {block_s / 60:g} minutes: "
            f"that takes at least {needed:.2f} hours without long gaps, and there are "
            f"{have:.2f} (about {max(needed - have, 0):.2f} more)"
        )
    return splits


def evaluate(
    data: Dataset, splits: list[Split], horizon: int, models: Mapping[str, Model]
) -> list[BlockResult]:
    """Fit every model on each split's past and predict its test block."""
    results = []
    for split in splits:
        train = split.train_rows(data, horizon)
        test = split.test_rows(data, horizon)
        returns = data.forward[horizon]
        if len(np.unique(np.sign(returns[train]))) < 2 or not test.any():
            raise ValueError(f"too few usable rows around test block {split.test_start}")
        threshold = flat_threshold(returns[train])
        y_train = classify(returns[train], threshold)
        predictions = {
            name: model(data.rows(train), y_train, data.rows(test))
            for name, model in models.items()
        }
        y_test = classify(returns[test], threshold)
        results.append(
            BlockResult(
                split,
                int(train.sum()),
                threshold,
                data.t[test],
                y_test,
                returns[test],
                predictions,
            )
        )
    return results


def scores(y: np.ndarray, prediction: Prediction) -> dict[str, float | None]:
    classes, probabilities = prediction
    return {
        "macro_f1": float(f1_score(y, classes, labels=CLASSES, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, classes)),
        "log_loss": None
        if probabilities is None
        else float(log_loss(y, probabilities, labels=CLASSES)),
        "mcc": float(matthews_corrcoef(y, classes)),
    }


def summarize(results: list[BlockResult], simple: Collection[str]) -> dict[str, Any]:
    """Scores per block, their mean, and pooled macro F1 with bootstrap intervals."""
    t = np.concatenate([result.t for result in results])
    y = np.concatenate([result.y for result in results])
    names = list(results[0].predictions)
    classes = {
        name: np.concatenate([result.predictions[name][0] for result in results]) for name in names
    }
    pooled = {name: scores(y, (classes[name], None))["macro_f1"] for name in names}
    best_simple = max(simple, key=pooled.__getitem__)
    samples = bootstrap_macro_f1(t, y, classes)

    models = {}
    for name in names:
        blocks = [scores(result.y, result.predictions[name]) for result in results]
        models[name] = {
            "macro_f1": pooled[name],
            "macro_f1_interval": _interval(samples[name]),
            "gain_over_best_simple": pooled[name] - pooled[best_simple],
            "gain_interval": _interval(samples[name] - samples[best_simple]),
            "mean_over_blocks": {
                metric: None
                if blocks[0][metric] is None
                else float(np.mean([block[metric] for block in blocks]))
                for metric in blocks[0]
            },
            "blocks": blocks,
        }
    return {
        "best_simple": best_simple,
        "bootstrap_blocks": len(np.unique(t // BOOTSTRAP_BLOCK_S)),
        "test_rows": len(y),
        "test_class_shares": (np.bincount(y, minlength=len(CLASSES)) / len(y)).tolist(),
        "blocks": [
            {
                "test_start": result.split.test_start,
                "test_end": result.split.test_end,
                "training_rows": result.training_rows,
                "test_rows": len(result.y),
                "threshold_bps": result.threshold * 1e4,
            }
            for result in results
        ],
        "models": models,
    }


def bootstrap_macro_f1(
    t: np.ndarray, y: np.ndarray, classes: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Macro F1 on resampled 10-minute blocks, with the same blocks for every model.

    Neighbouring rows have overlapping labels, so resampling single rows would make the
    intervals far too narrow.
    """
    block, draws = _bootstrap_draws(t)
    count = draws.shape[1]

    size = len(CLASSES)
    samples = {}
    for name, predicted in classes.items():
        confusion = np.zeros((count, size, size))
        np.add.at(confusion, (block, y, predicted), 1)
        samples[name] = _macro_f1(np.tensordot(draws, confusion, axes=1))
    return samples


def _bootstrap_draws(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each row's block, and how often each block is drawn in each round."""
    _, block = np.unique(t // BOOTSTRAP_BLOCK_S, return_inverse=True)
    count = block.max() + 1
    rng = np.random.default_rng(SEED)
    return block, rng.multinomial(count, np.full(count, 1 / count), size=BOOTSTRAP_ROUNDS)


def compare(results: list[BlockResult], first: str, second: str) -> dict[str, Any]:
    """Pooled macro F1 and log loss of ``first`` minus ``second``, with intervals.

    Both models are scored on the same resampled blocks.
    """
    t = np.concatenate([result.t for result in results])
    y = np.concatenate([result.y for result in results])
    classes, losses = {}, {}
    for name in (first, second):
        predictions = [result.predictions[name] for result in results]
        classes[name] = np.concatenate([predicted for predicted, _ in predictions])
        probabilities = np.concatenate([p for _, p in predictions])
        losses[name] = row_log_loss(y, probabilities)

    samples = bootstrap_macro_f1(t, y, classes)
    f1 = {name: scores(y, (classes[name], None))["macro_f1"] for name in classes}
    extra_loss = losses[first] - losses[second]
    block, draws = _bootstrap_draws(t)
    loss_samples = (draws @ np.bincount(block, extra_loss)) / (draws @ np.bincount(block))
    return {
        "first": first,
        "second": second,
        "macro_f1": f1[first] - f1[second],
        "macro_f1_interval": _interval(samples[first] - samples[second]),
        "log_loss": float(extra_loss.mean()),
        "log_loss_interval": _interval(loss_samples),
    }


def row_log_loss(y: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    # A zero probability would cost infinitely much, so scikit-learn limits it like this too.
    chosen = probabilities[np.arange(len(y)), y] / probabilities.sum(axis=1)
    return -np.log(np.maximum(chosen, np.finfo(float).eps))


def _macro_f1(confusion: np.ndarray) -> np.ndarray:
    correct = np.diagonal(confusion, axis1=-2, axis2=-1)
    total = confusion.sum(axis=-1) + confusion.sum(axis=-2)
    return np.divide(2 * correct, total, out=np.zeros_like(correct), where=total > 0).mean(axis=-1)


def _interval(samples: np.ndarray) -> list[float]:
    return [float(value) for value in np.quantile(samples, [0.025, 0.975])]
