"""The last 60 seconds of the book as a sequence, for the network.

The window of row ``t`` holds seconds ``t - 59`` to ``t``. Its oldest input is the mid at
``t - 60``, which is the same history that ``features`` requires.
"""

from dataclasses import dataclass

import duckdb
import numpy as np

from lob.features import BOOK_STATE, mid_return

WINDOW = 60
OFFSETS = np.arange(1 - WINDOW, 1)

CHANNELS = ("return_1", *BOOK_STATE, "flow", "activity")


@dataclass(frozen=True)
class Rows:
    """Input of a model. The window of row ``i`` ends at ``steps[last[i]]``."""

    t: np.ndarray
    x: np.ndarray
    steps: np.ndarray
    last: np.ndarray


@dataclass(frozen=True)
class Steps:
    """One symbol's seconds in time order, and where the window of each row ends."""

    t: np.ndarray
    values: np.ndarray
    last: np.ndarray


def build_steps(con: duckdb.DuckDBPyConnection) -> None:
    """Create ``steps`` from ``book`` and ``flow``, one row per second."""
    state = ", ".join(f"{expression} AS {name}" for name, expression in BOOK_STATE.items())
    # Order flow is divided by the depth at the same second. The 60 s average used by the
    # features would reach back almost 120 s from the end of a window, past the embargo.
    con.execute(
        f"""
        CREATE TABLE steps AS
        SELECT
            symbol,
            segment_id,
            t,
            {mid_return(1)} AS return_1,
            {state},
            coalesce(imbalance, 0) / ((bid_qty_0 + ask_qty_0) / 2) AS flow,
            ln(1 + coalesce(changes, 0)) AS activity
        FROM book LEFT JOIN flow USING (symbol, segment_id, t)
        """
    )


def align(row_t: np.ndarray, step_t: np.ndarray, segments: np.ndarray, values: np.ndarray) -> Steps:
    """Find the window of every row. Raises ``ValueError`` if one is not complete."""
    last = np.searchsorted(step_t, row_t)
    first = last - (WINDOW - 1)
    missing = np.isnan(values).any(axis=1)
    missing_before = np.concatenate([[0], np.cumsum(missing)])
    if (
        (first < 0).any()
        or (last >= len(step_t)).any()
        or (step_t[last] != row_t).any()
        or (step_t[first] != row_t - (WINDOW - 1)).any()
        or (segments[first] != segments[last]).any()
        or (missing_before[last + 1] != missing_before[first]).any()
    ):
        raise ValueError(f"some rows do not have {WINDOW} complete seconds behind them")
    return Steps(step_t, values.astype(np.float32), last)


def windows(steps: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Gather windows as ``rows x 60 x channels``, oldest second first."""
    return steps[last[:, None] + OFFSETS]
