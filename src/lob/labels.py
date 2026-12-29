"""Forward returns, and their classes: down, flat and up."""

import duckdb
import numpy as np

HORIZONS = (5, 10, 30, 60)
# Chosen before any model was trained. The others are secondary results.
MAIN_HORIZON = 10

DOWN, FLAT, UP = 0, 1, 2
CLASSES = (DOWN, FLAT, UP)


def build_labels(con: duckdb.DuckDBPyConnection) -> None:
    """Create ``labels`` from ``book``: the return over the next ``k`` seconds.

    It is null when second ``t + k`` is not in the same segment.
    """
    returns = ", ".join(
        "first_value(mid) OVER (PARTITION BY symbol, segment_id ORDER BY t "
        f"RANGE BETWEEN {k} FOLLOWING AND {k} FOLLOWING) / mid - 1 AS forward_{k}"
        for k in HORIZONS
    )
    con.execute(f"CREATE TABLE labels AS SELECT symbol, segment_id, t, {returns} FROM book")


def flat_threshold(training_returns: np.ndarray) -> float:
    """The largest move that still counts as flat: a third of training moves are smaller."""
    return float(np.quantile(np.abs(training_returns), 1 / 3))


def classify(returns: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(returns > threshold, UP, np.where(returns < -threshold, DOWN, FLAT))
