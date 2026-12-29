"""Features of the book at each second, using only data received up to that second.

All windows stay inside one segment. Rows whose longest window would reach back before the
start of their segment are left out.
"""

from pathlib import Path

import duckdb

RETURN_WINDOWS = (1, 5, 10, 30)
OFI_WINDOWS = (1, 5, 10, 30)
LONGEST_WINDOW = 60

FEATURES = (
    "spread_bps",
    "microprice_bps",
    "imbalance_1",
    "imbalance_5",
    "imbalance_10",
    "log_depth",
    *(f"ofi_{w}" for w in OFI_WINDOWS),
    *(f"return_{w}" for w in RETURN_WINDOWS),
    "volatility_60",
    "bbo_changes_10",
)


def _total(column: str, levels: int) -> str:
    return "(" + " + ".join(f"coalesce({column}_{i}, 0)" for i in range(levels)) + ")"


def _imbalance(levels: int) -> str:
    bid, ask = _total("bid_qty", levels), _total("ask_qty", levels)
    return f"({bid} - {ask}) / nullif({bid} + {ask}, 0)"


def _last(seconds: int) -> str:
    """A window over the rows in ``(t - seconds, t]``."""
    return (
        "(PARTITION BY symbol, segment_id ORDER BY t "
        f"RANGE BETWEEN {seconds - 1} PRECEDING AND CURRENT ROW)"
    )


def _ago(seconds: int) -> str:
    """The mid exactly ``seconds`` before ``t``, or null."""
    return (
        "first_value(mid) OVER (PARTITION BY symbol, segment_id ORDER BY t "
        f"RANGE BETWEEN {seconds} PRECEDING AND {seconds} PRECEDING)"
    )


def mid_return(seconds: int) -> str:
    """The mid return over the last ``seconds``, in basis points."""
    return f"(mid / {_ago(seconds)} - 1) * 1e4"


# What the book looks like at one second, without any history.
BOOK_STATE = {
    "spread_bps": "(ask_px_0 - bid_px_0) / mid * 1e4",
    "microprice_bps": (
        "((bid_px_0 * ask_qty_0 + ask_px_0 * bid_qty_0) / (bid_qty_0 + ask_qty_0) - mid) "
        "/ mid * 1e4"
    ),
    "imbalance_1": _imbalance(1),
    "imbalance_5": _imbalance(5),
    "imbalance_10": _imbalance(10),
    "log_depth": f"ln({_total('bid_qty', 10)} + {_total('ask_qty', 10)})",
}


def load_book(con: duckdb.DuckDBPyConnection, data: Path) -> None:
    """Create ``book``: the ``book_1s`` rows, with whole seconds since 1970 as ``t``."""
    files = [str(path) for path in sorted((data / "book_1s").rglob("*.parquet"))]
    if not files:
        raise ValueError(f"no book_1s data in {data}")
    con.execute(
        """
        CREATE TABLE book AS
        SELECT *, epoch_us(ts) // 1000000 AS t, (bid_px_0 + ask_px_0) / 2 AS mid
        FROM read_parquet(?)
        """,
        [files],
    )
    rows, seconds = con.execute("SELECT count(*), count(DISTINCT (symbol, t)) FROM book").fetchone()
    if rows != seconds:
        raise ValueError(f"{data}: {rows - seconds} seconds are recorded more than once")


def build_features(con: duckdb.DuckDBPyConnection, data: Path) -> None:
    """Create ``features`` from ``book`` and the ``bbo`` files."""
    files = [str(path) for path in sorted((data / "bbo").rglob("*.parquet"))]
    if not files:
        raise ValueError(f"no bbo data in {data}")

    # Order-flow imbalance of Cont, Kukanov and Stoikov (arXiv:1011.6402). Comparisons with
    # a missing previous row are null, so the first row of a segment adds nothing.
    # A change received during (t - 1, t] belongs to second t.
    con.execute(
        """
        CREATE TABLE flow AS
        WITH changes AS (
            SELECT
                symbol,
                segment_id,
                (epoch_us(recv_ts) + 999999) // 1000000 AS t,
                lag(recv_ts) OVER w IS NOT NULL AS is_change,
                CASE WHEN bid_px >= lag(bid_px) OVER w THEN bid_qty ELSE 0 END
                - CASE WHEN bid_px <= lag(bid_px) OVER w THEN lag(bid_qty) OVER w ELSE 0 END
                - CASE WHEN ask_px <= lag(ask_px) OVER w THEN ask_qty ELSE 0 END
                + CASE WHEN ask_px >= lag(ask_px) OVER w THEN lag(ask_qty) OVER w ELSE 0 END
                AS imbalance
            FROM read_parquet(?, file_row_number = true)
            WINDOW w AS (PARTITION BY symbol, segment_id ORDER BY recv_ts, file_row_number)
        )
        SELECT symbol, segment_id, t, sum(imbalance) AS imbalance,
               count(*) FILTER (is_change) AS changes
        FROM changes GROUP BY ALL
        """,
        [files],
    )

    ofi = ",\n".join(
        f"sum(coalesce(imbalance, 0)) OVER {_last(w)} / average_depth AS ofi_{w}"
        for w in OFI_WINDOWS
    )
    returns = ",\n".join(f"{mid_return(w)} AS return_{w}" for w in RETURN_WINDOWS)
    state = ",\n".join(f"{expression} AS {name}" for name, expression in BOOK_STATE.items())
    con.execute(
        f"""
        CREATE TABLE features AS
        WITH steps AS (
            SELECT
                *,
                ln(mid / {_ago(1)}) AS step,
                avg((bid_qty_0 + ask_qty_0) / 2) OVER {_last(LONGEST_WINDOW)} AS average_depth,
                count(*) OVER {_last(LONGEST_WINDOW + 1)} AS history
            FROM book
        ),
        complete AS (
            SELECT
                symbol,
                segment_id,
                t,
                history,
                {state},
                {ofi},
                {returns},
                sqrt(sum(step * step) OVER {_last(LONGEST_WINDOW)}) * 1e4 AS volatility_60,
                sum(coalesce(changes, 0)) OVER {_last(10)} AS bbo_changes_10
            FROM steps LEFT JOIN flow USING (symbol, segment_id, t)
        )
        SELECT symbol, segment_id, t, {", ".join(FEATURES)}
        FROM complete
        WHERE history = {LONGEST_WINDOW + 1}
          AND {" AND ".join(f"{name} IS NOT NULL" for name in FEATURES)}
        """
    )
