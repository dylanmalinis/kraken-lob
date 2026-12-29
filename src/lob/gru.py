"""Runs the network of ``lob.network`` in separate processes, one per seed."""

import logging
import multiprocessing
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Self

import numpy as np

from lob.sequences import Rows

log = logging.getLogger(__name__)

SEEDS = (0, 1, 2)
SETTINGS = {
    "hidden": 32,
    "clip": 5.0,
    "learning_rate": 0.001,
    "weight_decay": 0.01,
    "max_gradient_norm": 1.0,
    "batch_size": 512,
    "rows_per_epoch": 100_000,
    "max_epochs": 30,
    "patience": 5,
}
VALIDATION_SHARE = 0.15
# The longest label (60 s) and the longest look-back (60 s).
VALIDATION_GAP_S = 120
MIN_ROWS = 100


def validation_split(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the fitting rows and of the validation rows, which are the latest ones."""
    end = int(t.max()) + 1
    start = end - int((end - int(t.min())) * VALIDATION_SHARE)
    fitting = np.flatnonzero(t + VALIDATION_GAP_S < start)
    validation = np.flatnonzero(t >= start)
    if min(len(fitting), len(validation)) < MIN_ROWS:
        raise ValueError(
            f"too little training data for the network: {len(fitting)} rows to fit and "
            f"{len(validation)} to validate, and it needs {MIN_ROWS} of each"
        )
    return fitting, validation


class Network:
    """The network as a model for ``lob.evaluate``. Use it in a ``with`` statement.

    Its probabilities are the average over all seeds. ``fits`` and ``seed_probabilities``
    keep the details of every call, in order.
    """

    def __init__(self, seeds: Sequence[int] = SEEDS, **changes: Any) -> None:
        self.seeds = tuple(seeds)
        self.settings = SETTINGS | changes
        self.fits: list[list[dict[str, Any]]] = []
        self.seed_probabilities: list[np.ndarray] = []

    def __enter__(self) -> Self:
        context = multiprocessing.get_context("spawn")
        self._pool = ProcessPoolExecutor(len(self.seeds), mp_context=context)
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._pool.shutdown(cancel_futures=True)

    def __call__(self, train: Rows, y: np.ndarray, test: Rows) -> tuple[np.ndarray, np.ndarray]:
        fitting, validation = validation_split(train.t)
        labels = y.astype(np.int64)
        futures = [
            self._pool.submit(_train, train, labels, fitting, validation, test, s, self.settings)
            for s in self.seeds
        ]
        results = [future.result() for future in futures]
        for _, facts in results:
            log.info(
                "network: test block %d, seed %d, best epoch %d of %d, "
                "validation loss %.4f, %.1f s",
                test.t[0],
                *(facts[key] for key in ("seed", "best_epoch", "epochs")),
                *(facts[key] for key in ("validation_loss", "seconds")),
            )
        self.fits.append([facts for _, facts in results])
        self.seed_probabilities.append(np.stack([probabilities for probabilities, _ in results]))
        mean = self.seed_probabilities[-1].mean(axis=0)
        return mean.argmax(axis=1), mean


def _train(*args: Any) -> tuple[np.ndarray, dict[str, Any]]:
    # A new process imports the main script again, so a script that imports these at the top
    # would bring them back in.
    if clash := {"sklearn", "lightgbm"} & sys.modules.keys():
        raise RuntimeError(
            f"{', '.join(sorted(clash))} is loaded in the training process; import it inside "
            "a function or under `if __name__ == '__main__'` in the main script"
        )
    from lob.network import fit_predict

    return fit_predict(*args)
