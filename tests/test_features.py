"""Features and labels against small examples worked out by hand."""

import math

import duckdb
import numpy as np
import pytest
from market import T0, MarketFiles, write_market

from lob.experiment import load
from lob.features import build_features, load_book
from lob.labels import DOWN, FLAT, UP, build_labels, classify, flat_threshold


def tables(root) -> tuple[dict[int, dict], dict[int, dict]]:
    """Features and labels by second after ``T0``."""
    with duckdb.connect() as con:
        load_book(con, root)
        build_features(con, root)
        build_labels(con)
        result = []
        for name in ("features", "labels"):
            cursor = con.execute(f"SELECT * FROM {name}")
            columns = [column[0] for column in cursor.description]
            rows = [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
            result.append({row["t"] - T0: row for row in rows})
        return tuple(result)


def quiet_book(files: MarketFiles, seconds, bid=100.0, ask=101.0) -> None:
    for second in seconds:
        files.second(T0 + second, "a", bid, 1.0, ask, 1.0)


def test_order_flow_imbalance(tmp_path):
    files = MarketFiles(tmp_path)
    quiet_book(files, range(71))
    files.change(T0 - 0.5, "a", 100.0, 2.0, 101.0, 3.0)  # first row: adds nothing
    files.change(T0 + 64.2, "a", 100.0, 5.0, 101.0, 3.0)  # bid grows by 3: +3
    files.change(T0 + 64.6, "a", 100.1, 4.0, 101.0, 1.0)  # better bid of 4, ask loses 2: +6
    files.change(T0 + 65, "a", 100.1, 4.0, 100.9, 2.0)  # better ask of 2: -2
    files.change(T0 + 65.000001, "a", 100.0, 7.0, 100.9, 2.0)  # bid of 4 disappears: -4
    files.close()

    features, _ = tables(tmp_path)

    # Every book_1s row has 1.0 on both sides, so the average depth is 1.
    assert [features[s]["ofi_1"] for s in (64, 65, 66, 67)] == [0, 7, -4, 0]
    assert [features[s]["ofi_5"] for s in (65, 66, 69, 70)] == [7, 3, 3, -4]
    assert features[70]["ofi_30"] == 3
    assert [features[s]["bbo_changes_10"] for s in (64, 65, 66, 70)] == [0, 3, 4, 4]


def test_price_and_depth_features(tmp_path):
    files = MarketFiles(tmp_path)
    quiet_book(files, range(65))
    files.second(T0 + 65, "a", 100.0, 3.0, 101.0, 1.0, deeper_bid=2.0, deeper_ask=1.0)
    files.change(T0, "a", 100.0, 1.0, 101.0, 1.0)
    files.change(T0 + 64.5, "a", 100.0, 3.0, 101.0, 1.0)
    files.close()

    row = tables(tmp_path)[0][65]

    assert row["spread_bps"] == pytest.approx(1 / 100.5 * 1e4)
    # (100 * 1 + 101 * 3) / 4 = 100.75, which is 0.25 above the mid of 100.5.
    assert row["microprice_bps"] == pytest.approx(0.25 / 100.5 * 1e4)
    assert row["imbalance_1"] == pytest.approx((3 - 1) / (3 + 1))
    assert row["imbalance_5"] == pytest.approx((11 - 5) / (11 + 5))
    assert row["imbalance_10"] == pytest.approx((21 - 10) / (21 + 10))
    assert row["log_depth"] == pytest.approx(math.log(31))
    # The bid grew by 2. Average depth: 59 seconds of 1 and one of 2.
    assert row["ofi_1"] == pytest.approx(2 / (61 / 60))


def test_returns_and_volatility(tmp_path):
    files = MarketFiles(tmp_path)
    quiet_book(files, range(63))
    quiet_book(files, range(63, 80), bid=101.0, ask=102.0)
    files.change(T0, "a", 100.0, 1.0, 101.0, 1.0)
    files.close()

    features, labels = tables(tmp_path)

    jump = (101.5 / 100.5 - 1) * 1e4
    assert features[63]["return_1"] == pytest.approx(jump)
    assert features[64]["return_1"] == 0
    assert features[67]["return_5"] == pytest.approx(jump)
    assert features[68]["return_5"] == 0
    assert features[62]["volatility_60"] == 0
    assert features[70]["volatility_60"] == pytest.approx(math.log(101.5 / 100.5) * 1e4)
    assert labels[57]["forward_5"] == 0
    assert labels[58]["forward_5"] == pytest.approx(101.5 / 100.5 - 1)
    assert labels[74]["forward_5"] == 0
    assert labels[75]["forward_5"] is None


def test_rows_without_a_full_history_are_left_out(tmp_path):
    files = MarketFiles(tmp_path)
    quiet_book(files, range(70))
    files.change(T0 - 0.5, "a", 100.0, 1.0, 101.0, 1.0)
    files.close()

    assert sorted(tables(tmp_path)[0]) == list(range(60, 70))


def test_classes():
    returns = np.array([-3.0, -1.0, 0.0, 1.0, 2.0, -2.0])

    assert flat_threshold(np.array([1.0, -2.0, 3.0, -4.0])) == pytest.approx(2.0)
    assert classify(returns, 1.0).tolist() == [DOWN, FLAT, FLAT, FLAT, UP, DOWN]


def test_seconds_recorded_twice_are_refused(tmp_path):
    write_market(tmp_path / "x", 100, segment="a")
    write_market(tmp_path / "x/copy", 100, segment="b")
    (tmp_path / "x/copy/book_1s").rename(tmp_path / "x/book_1s/copy")

    with pytest.raises(ValueError, match="100 seconds are recorded more than once"):
        load(tmp_path / "x")
