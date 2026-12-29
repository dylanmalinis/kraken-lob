"""Scores, intervals, splits and the complete experiment command."""

import json
from pathlib import Path

import numpy as np
import pytest
from market import T0, write_market
from sklearn.metrics import f1_score, log_loss

from lob import evaluate, experiment, gru, repo
from lob.baselines import class_frequencies, sign_rule
from lob.cli import main
from lob.evaluate import (
    BlockResult,
    Dataset,
    Split,
    bootstrap_macro_f1,
    compare,
    row_log_loss,
    scores,
    walk_forward_splits,
)
from lob.features import FEATURES
from lob.labels import CLASSES, DOWN, FLAT, UP
from lob.sequences import Rows


def rows(t: np.ndarray) -> Dataset:
    return Dataset(t, np.zeros((len(t), 1)), {})


def inputs(x: np.ndarray) -> Rows:
    t = np.arange(len(x))
    return Rows(t, x, np.empty((0, 0)), t)


def test_bootstrap_agrees_with_scikit_learn():
    rng = np.random.default_rng(0)
    t = np.arange(6000)
    y = rng.integers(0, 3, 6000)
    guess = np.where(rng.random(6000) < 0.5, y, rng.integers(0, 3, 6000))
    expected = f1_score(y, guess, labels=CLASSES, average="macro")

    samples = bootstrap_macro_f1(t, y, {"a": guess, "b": guess})

    assert samples["a"].mean() == pytest.approx(expected, abs=0.005)
    np.testing.assert_array_equal(samples["a"], samples["b"])
    assert bootstrap_macro_f1(t[:600], y[:600], {"a": guess[:600]})["a"] == pytest.approx(
        f1_score(y[:600], guess[:600], labels=CLASSES, average="macro")
    )


def test_intervals_are_wider_when_errors_come_in_clusters():
    t = np.arange(12_000)
    y = np.tile(CLASSES, 4000)
    wrong = (y + 1) % 3
    spread = np.where(np.random.default_rng(0).random(len(t)) < 0.5, y, wrong)
    clustered = np.where((t // 600) % 2 == 0, y, wrong)

    samples = bootstrap_macro_f1(t, y, {"spread": spread, "clustered": clustered})

    assert samples["clustered"].std() > 5 * samples["spread"].std()


def test_comparison_of_two_models():
    rng = np.random.default_rng(0)
    t, y = np.arange(12_000), rng.integers(0, 3, 12_000)
    good = rng.dirichlet([1, 1, 1], len(t)) + 0.5 * np.eye(3)[y]
    good /= good.sum(axis=1, keepdims=True)
    bad = rng.dirichlet([1, 1, 1], len(t))
    predictions = {"good": (good.argmax(axis=1), good), "bad": (bad.argmax(axis=1), bad)}
    results = [BlockResult(Split(0, 12_000), 1, 0.0, 0.0, t, y, np.zeros(len(t)), predictions)]

    result = compare(results, "good", "bad")
    same = compare(results, "good", "good")

    assert row_log_loss(y, good).mean() == pytest.approx(log_loss(y, good))
    assert result["log_loss"] == pytest.approx(log_loss(y, good) - log_loss(y, bad))
    assert result["log_loss_interval"][0] < result["log_loss"] < result["log_loss_interval"][1] < 0
    assert 0 < result["macro_f1_interval"][0] < result["macro_f1"] < result["macro_f1_interval"][1]
    assert same["macro_f1_interval"] == same["log_loss_interval"] == [0, 0]


def test_scores_without_probabilities_have_no_log_loss():
    y = np.array([DOWN, FLAT, UP])

    assert scores(y, (y, None)) == {"macro_f1": 1, "accuracy": 1, "log_loss": None, "mcc": 1}
    assert scores(y, (y, np.full((3, 3), 1 / 3)))["log_loss"] == pytest.approx(np.log(3))


def test_sign_rule_takes_its_cutoff_from_training():
    column = FEATURES.index("imbalance_1")
    x_train, x_test = np.zeros((4, len(FEATURES))), np.zeros((5, len(FEATURES)))
    x_train[:, column] = [-0.1, 0.2, -0.8, 0.9]
    x_test[:, column] = [-1, -0.3, 0, 0.3, 1]
    y_train = np.array([FLAT, FLAT, DOWN, UP])

    guesses, probabilities = sign_rule("imbalance_1")(inputs(x_train), y_train, inputs(x_test))

    assert guesses.tolist() == [DOWN, FLAT, FLAT, FLAT, UP]
    assert probabilities is None


def test_floor_guesses_with_training_frequencies():
    guesses, probabilities = class_frequencies(
        inputs(np.zeros((4, 1))), np.array([DOWN, UP, UP, UP]), inputs(np.zeros((10_000, 1)))
    )

    assert np.mean(guesses == UP) == pytest.approx(0.75, abs=0.02)
    assert probabilities[0].tolist() == [0.25, 0, 0.75]


def test_too_little_data_says_how_much_is_missing():
    t = np.arange(T0, T0 + 3 * 3600)

    with pytest.raises(ValueError, match=r"at least 5.00 hours .* there are 3.75 \(about 1.25"):
        walk_forward_splits([rows(t)], T0, T0 + len(t), 3600)


def test_blocks_with_long_gaps_are_not_tested():
    t = np.arange(T0, T0 + 6 * 3600)
    asleep = (t >= T0 + 3 * 3600) & (t < T0 + 4 * 3600 - 600)

    splits = walk_forward_splits([rows(t), rows(t[~asleep])], T0, T0 + len(t), 3600)

    assert [(split.test_start - T0) // 3600 for split in splits] == [1, 2, 4, 5]


@pytest.fixture(scope="module")
def market(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    for seed, symbol in enumerate(["BTC/USD", "ETH/USD"]):
        write_market(root, 2400, seed=seed, signal=1.0, symbol=symbol)
    return root


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(evaluate, "BOOTSTRAP_ROUNDS", 50)


def test_experiment_writes_its_results(market, quick, tmp_path):
    out = tmp_path / "results/test"
    command = ["experiment", "--data", str(market), "--out", str(out), "--block-minutes", "5"]
    command.append("--skip-network")

    assert main(command) == 0

    report = json.loads((out / "metrics.json").read_text())
    assert set(report["results"]) == {"BTC/USD", "ETH/USD"}
    assert set(report["results"]["BTC/USD"]) == {"5", "10", "30", "60"}
    assert report["settings"]["main_horizon_s"] == 10
    assert report["rows_used"]["BTC/USD"] == int(2340 * 0.8)
    last = report["results"]["BTC/USD"]["10"]["blocks"][-1]
    assert last["test_end"] == T0 + 60 + int(2340 * 0.8)
    summary = (out / "summary.md").read_text()
    assert "Too little data to judge any model" in summary
    assert "not used" in summary
    for name in ("class_balance.png", "returns.png"):
        assert (out / name).read_bytes().startswith(b"\x89PNG")

    assert main([*command[:4], str(tmp_path / "results/again"), *command[5:]]) == 0
    again = json.loads((tmp_path / "results/again/metrics.json").read_text())
    assert again["results"] == report["results"]


CLEAN = {"commit": "abc", "uncommitted_changes": False}


@pytest.fixture
def final_log(monkeypatch, quick, tmp_path):
    """Everything is ready for a final run, with limits that fit the generated data."""
    monkeypatch.setattr(experiment, "MIN_FINAL_DAYS", 0)
    monkeypatch.setattr(experiment, "MIN_FINAL_BLOCKS", 1)
    monkeypatch.setattr(repo, "FINAL_LOG", tmp_path / "repo/final_runs.log")
    monkeypatch.setattr(repo, "git_state", lambda: CLEAN)
    monkeypatch.setitem(gru.SETTINGS, "max_epochs", 1)
    return tmp_path / "repo/final_runs.log"


def events(final_log) -> list[str]:
    return [json.loads(line)["event"] for line in final_log.read_text().splitlines()]


def test_a_finished_final_run_can_only_be_repeated_with_a_reason(
    market, final_log, tmp_path, capsys
):
    command = ["experiment", "--data", str(market), "--final", "--out"]

    assert main([*command, str(tmp_path / "a")]) == 0
    blocks = json.loads((tmp_path / "a/metrics.json").read_text())["results"]["BTC/USD"]["10"]
    assert [block["test_start"] for block in blocks["blocks"]] == [T0 + 60 + int(2340 * 0.8)]
    assert "**used in this run**" in (tmp_path / "a/summary.md").read_text()
    assert events(final_log) == ["started", "finished"]

    assert main([*command, str(tmp_path / "elsewhere/b")]) == 1
    assert "the holdout was already used" in capsys.readouterr().err
    assert events(final_log) == ["started", "finished"]
    assert not (tmp_path / "elsewhere").exists()

    assert main([*command, str(tmp_path / "c"), "--repeat-final", "a bug in x"]) == 0
    last = json.loads(final_log.read_text().splitlines()[-1])
    assert events(final_log) == ["started", "finished"] * 2
    assert last["repeat_reason"] == "a bug in x"
    assert last["git"] == CLEAN


def test_a_crashed_final_run_can_be_repeated(market, final_log, tmp_path, monkeypatch):
    command = ["experiment", "--data", str(market), "--final", "--out", str(tmp_path / "a")]

    with monkeypatch.context() as patch:

        def crash(*args):
            raise RuntimeError("out of memory")

        patch.setattr(evaluate, "evaluate", crash)
        with pytest.raises(RuntimeError):
            main(command)
    assert events(final_log) == ["started"]
    assert not (tmp_path / "a").exists()

    assert main(command) == 0
    assert events(final_log) == ["started", "started", "finished"]


@pytest.mark.parametrize(
    ("module", "name", "value", "problem"),
    [
        (experiment, "MIN_FINAL_DAYS", 5, "the data covers 0.03 days, and 5 are needed"),
        (experiment, "MIN_FINAL_BLOCKS", 100, "blocks of 10 minutes for ETH/USD, and 100"),
        (repo, "git_state", lambda: None, "no git commit"),
        (repo, "git_state", lambda: CLEAN | {"uncommitted_changes": True}, "uncommitted changes"),
        (None, None, None, "--skip-network"),
    ],
    ids=["days", "coverage", "no-git", "uncommitted", "skip-network"],
)
def test_each_check_blocks_a_final_run(
    market, final_log, tmp_path, monkeypatch, capsys, module, name, value, problem
):
    command = ["experiment", "--data", str(market), "--out", str(tmp_path / "a")]
    if module is None:
        command.append("--skip-network")
    else:
        monkeypatch.setattr(module, name, value)

    # The reason allows a second use. It must not switch off any other check.
    for extra in (["--final"], ["--final", "--repeat-final", "because"]):
        assert main([*command, *extra]) == 1
        assert problem in capsys.readouterr().err
    assert main([*command, "--check-final"]) == 1
    assert problem in capsys.readouterr().out
    assert not final_log.exists()
    assert not (tmp_path / "a").exists()


def test_the_real_limits_and_log():
    assert (experiment.MIN_FINAL_DAYS, experiment.MIN_FINAL_BLOCKS) == (5, 100)
    assert repo.FINAL_LOG == Path(__file__).resolve().parents[1] / "results/final_runs.log"


def test_check_final_shows_no_result_and_logs_nothing(
    market, final_log, tmp_path, monkeypatch, capsys
):
    def forbidden(*args):
        raise AssertionError("a model was evaluated")

    monkeypatch.setattr(evaluate, "evaluate", forbidden)
    command = ["experiment", "--data", str(market), "--out", str(tmp_path / "a"), "--check-final"]

    assert main(command) == 0

    assert capsys.readouterr().out.splitlines() == [
        "data      2027-01-15 08:01:00 to 2027-01-15 08:40:00 UTC (0.03 days)",
        "holdout   from 2027-01-15 08:32:12 UTC",
        "BTC/USD   2340 rows, 468 in the holdout, 1 blocks of 10 minutes",
        "ETH/USD   2340 rows, 468 in the holdout, 1 blocks of 10 minutes",
        "ready for --final",
    ]
    assert not final_log.exists()
    assert not (tmp_path / "a").exists()


@pytest.mark.parametrize(
    "extra",
    [["--repeat-final", "x"], ["--final", "--repeat-final", " "], ["--final", "--check-final"]],
)
def test_contradictory_options_are_refused(extra):
    with pytest.raises(SystemExit):
        main(["experiment", "--data", "x", "--out", "y", *extra])


def test_an_unreadable_log_blocks_a_final_run(market, final_log, tmp_path, capsys):
    final_log.parent.mkdir()
    final_log.write_text("not json\n")

    command = ["experiment", "--data", str(market), "--final", "--out", str(tmp_path / "a")]

    assert main(command) == 1
    assert "can't be read" in capsys.readouterr().err


def test_experiment_explains_missing_data(tmp_path, capsys, market):
    out = str(tmp_path / "out")

    assert main(["experiment", "--data", str(tmp_path), "--out", out]) == 1
    assert "no book_1s data" in capsys.readouterr().err
    assert main(["experiment", "--data", str(market), "--out", out]) == 1
    assert "not enough data for 3 test blocks of 60 minutes" in capsys.readouterr().err
