"""One complete run: features, labels, models, scores, plots and a summary."""

import json
import logging
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lob import baselines, evaluate, gru, labels, repo
from lob.evaluate import BlockResult, Dataset, Split
from lob.features import FEATURES, build_features, load_book
from lob.plots import BLUE, GRAY, INK, RED, style
from lob.repo import utc
from lob.sequences import CHANNELS, WINDOW, align, build_steps

log = logging.getLogger(__name__)

# Below this, intervals say little and results only show that the code runs.
MIN_BOOTSTRAP_BLOCKS = 20
SUSPICIOUS_MACRO_F1 = 0.55

# With less than this, the only look at the holdout would be wasted.
MIN_FINAL_DAYS = 5
MIN_FINAL_BLOCKS = 100

NETWORK = "GRU"
# The first pair is the main comparison, fixed before the network was trained.
COMPARISONS = (
    (NETWORK, "LightGBM"),
    (NETWORK, "logistic regression"),
    ("LightGBM", "logistic regression"),
)


def load(data: Path) -> dict[str, Dataset]:
    """Build features and labels for every symbol."""
    # One thread adds floating-point numbers in a fixed order, so reruns match exactly.
    with duckdb.connect(config={"threads": 1}) as con:
        load_book(con, data)
        build_features(con, data)
        labels.build_labels(con)
        rows = con.execute(
            "SELECT * FROM features JOIN labels USING (symbol, segment_id, t) ORDER BY symbol, t"
        ).fetchnumpy()
        build_steps(con)
        steps = con.execute("SELECT * FROM steps ORDER BY symbol, t").fetchnumpy()

    if not len(rows["t"]):
        raise ValueError("no uninterrupted stretch of data is longer than a minute")
    x = np.column_stack([np.asarray(rows[name], dtype=float) for name in FEATURES])
    forward = {
        k: np.ma.filled(np.ma.asarray(rows[f"forward_{k}"], dtype=float), np.nan)
        for k in labels.HORIZONS
    }
    channels = np.column_stack(
        [np.ma.filled(np.ma.asarray(steps[name], dtype=float), np.nan) for name in CHANNELS]
    )
    symbols = np.asarray(rows["symbol"], dtype=str)
    step_symbols = np.asarray(steps["symbol"], dtype=str)
    datasets = {}
    for symbol in np.unique(symbols):
        own = symbols == symbol
        own_steps = step_symbols == symbol
        t = np.asarray(rows["t"][own], dtype=np.int64)
        datasets[str(symbol)] = Dataset(
            t,
            x[own],
            {k: values[own] for k, values in forward.items()},
            align(
                t,
                np.asarray(steps["t"][own_steps], dtype=np.int64),
                np.asarray(steps["segment_id"][own_steps], dtype=str),
                channels[own_steps],
            ),
        )
    return datasets


def _time_range(datasets: dict[str, Dataset]) -> tuple[int, int, int]:
    """First second, end, and start of the holdout."""
    start = min(int(d.t[0]) for d in datasets.values())
    end = max(int(d.t[-1]) for d in datasets.values()) + 1
    return start, end, evaluate.holdout_start(start, end)


def _holdout_blocks(data: Dataset, holdout: int) -> int:
    """10-minute blocks of the holdout with at least one labelled row."""
    labelled = np.isfinite(data.forward[labels.MAIN_HORIZON]) & (data.t >= holdout)
    return len(np.unique(data.t[labelled] // evaluate.BOOTSTRAP_BLOCK_S))


def _final_problems(
    datasets: dict[str, Dataset],
    git: dict[str, Any] | None,
    use_network: bool,
    repeat_reason: str | None,
) -> list[str]:
    """Everything that speaks against opening the holdout now."""
    start, end, holdout = _time_range(datasets)
    problems = []
    if (days := (end - start) / 86400) < MIN_FINAL_DAYS:
        problems.append(f"the data covers {days:.2f} days, and {MIN_FINAL_DAYS} are needed")
    for symbol, data in datasets.items():
        if (blocks := _holdout_blocks(data, holdout)) < MIN_FINAL_BLOCKS:
            problems.append(
                f"the holdout has {blocks} blocks of 10 minutes for {symbol}, "
                f"and {MIN_FINAL_BLOCKS} are needed"
            )
    if git is None:
        problems.append("there is no git commit to refer to")
    elif git["uncommitted_changes"]:
        problems.append("there are uncommitted changes")
    if not use_network:
        problems.append("--skip-network leaves out the network")
    if repeat_reason is None and repo.finished_final_runs():
        problems.append("the holdout was already used (see --repeat-final)")
    return problems


def check_final(data: Path, use_network: bool = True, repeat_reason: str | None = None) -> bool:
    """Say whether ``--final`` would run, without showing any label, return or score."""
    datasets = load(data)
    start, end, holdout = _time_range(datasets)
    print(f"data      {utc(start)} to {utc(end)} UTC ({(end - start) / 86400:.2f} days)")
    print(f"holdout   from {utc(holdout)} UTC")
    for symbol, own in datasets.items():
        rows = np.count_nonzero(own.t >= holdout)
        blocks = _holdout_blocks(own, holdout)
        print(f"{symbol}   {len(own.t)} rows, {rows} in the holdout, {blocks} blocks of 10 minutes")
    problems = _final_problems(datasets, repo.git_state(), use_network, repeat_reason)
    for problem in problems:
        print(f"PROBLEM: {problem}")
    print("not ready for --final" if problems else "ready for --final")
    return not problems


def run(
    data: Path,
    out: Path,
    block_s: int,
    final: bool = False,
    use_network: bool = True,
    repeat_reason: str | None = None,
) -> dict[str, Any]:
    """Evaluate all models and write the results to ``out``.

    The last part of the data is left alone unless ``final`` is set. That is refused if the
    data is too short, the code is not committed, or the holdout was used before.
    """
    git = repo.git_state()
    datasets = load(data)
    start, end, holdout = _time_range(datasets)
    final_run = {
        "run": datetime.now(UTC).isoformat(),
        "data": str(data),
        "out": str(out),
        "holdout": [utc(holdout), utc(end)],
        "git": git,
        "repeat_reason": repeat_reason,
    }
    if final:
        if problems := _final_problems(datasets, git, use_network, repeat_reason):
            raise ValueError("--final refused: " + "; ".join(problems))
        # Written before evaluating, so a look at the holdout can't go unrecorded.
        repo.log_final_run("started", **final_run)
        splits = [Split(holdout, end)]
    else:
        datasets = {symbol: d.before(holdout) for symbol, d in datasets.items()}
        splits = evaluate.walk_forward_splits(datasets.values(), start, holdout, block_s)

    results: dict[str, dict[int, Any]] = {}
    main_blocks: dict[str, list[BlockResult]] = {}
    fits: dict[str, Any] = {}
    for symbol, dataset in datasets.items():
        results[symbol] = {}
        for horizon in labels.HORIZONS:
            log.info("%s: %d s ahead, %d test blocks", symbol, horizon, len(splits))
            is_main = horizon == labels.MAIN_HORIZON
            with gru.Network() if is_main and use_network else nullcontext() as network:
                models = baselines.MODELS | ({NETWORK: network} if network else {})
                blocks = evaluate.evaluate(dataset, splits, horizon, models)
            result = evaluate.summarize(blocks, baselines.SIMPLE_MODELS)
            if is_main:
                main_blocks[symbol] = blocks
                result["comparisons"] = [
                    evaluate.compare(blocks, first, second)
                    for first, second in COMPARISONS
                    if first in models
                ]
            if network:
                result["network_macro_f1_by_seed"] = _scores_by_seed(blocks, network)
                fits[symbol] = network.fits
            results[symbol][horizon] = result

    if final:
        # Written before any result, so whoever has seen a score can't run this again as if
        # it had crashed.
        repo.log_final_run("finished", **final_run)

    report = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git,
        "data": str(data),
        "final": final,
        "time_range": {"start": utc(start), "end": utc(end), "holdout_start": utc(holdout)},
        "hours": (end - start) / 3600,
        "rows_used": {symbol: len(d.t) for symbol, d in datasets.items()},
        "settings": {
            "features": FEATURES,
            "horizons_s": labels.HORIZONS,
            "main_horizon_s": labels.MAIN_HORIZON,
            "block_s": block_s,
            "holdout_share": evaluate.HOLDOUT_SHARE,
            "embargo_s": evaluate.EMBARGO_S,
            "min_block_coverage": evaluate.MIN_BLOCK_COVERAGE,
            "bootstrap_block_s": evaluate.BOOTSTRAP_BLOCK_S,
            "bootstrap_rounds": evaluate.BOOTSTRAP_ROUNDS,
            "seed": baselines.SEED,
            "logistic_regression": baselines.LOGISTIC_SETTINGS,
            "lightgbm": baselines.LIGHTGBM_SETTINGS,
            "network": _network_settings() if use_network else None,
        },
        "network": _network_facts(fits) if use_network else None,
        "results": results,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "summary.md").write_text(_summary(report))
    _save_predictions(main_blocks, out / "predictions.parquet")
    _plot_class_balance(results, out / "class_balance.png")
    _plot_returns(datasets, out / "returns.png")
    log.info("results in %s", out)
    return report


def _scores_by_seed(blocks: list[BlockResult], network: gru.Network) -> dict[int, float]:
    y = np.concatenate([block.y for block in blocks])
    guesses = np.concatenate([p.argmax(axis=2) for p in network.seed_probabilities], axis=1)
    return {
        seed: evaluate.scores(y, (own, None))["macro_f1"]
        for seed, own in zip(network.seeds, guesses, strict=True)
    }


def _network_settings() -> dict[str, Any]:
    return {
        "channels": CHANNELS,
        "window_s": WINDOW,
        "seeds": gru.SEEDS,
        "validation_share": gru.VALIDATION_SHARE,
        "validation_gap_s": gru.VALIDATION_GAP_S,
        **gru.SETTINGS,
    }


def _network_facts(fits: dict[str, list[list[dict[str, Any]]]]) -> dict[str, Any]:
    every = [fit for by_split in fits.values() for by_seed in by_split for fit in by_seed]
    return {
        "torch": every[0]["torch"],
        "parameters": every[0]["parameters"],
        # Seeds train at the same time, so the run takes less time than this.
        "training_seconds": round(sum(fit["seconds"] for fit in every), 1),
        "fits": fits,
    }


def _save_predictions(results: dict[str, list[BlockResult]], path: Path) -> None:
    """Every prediction at the main horizon. Rules without probabilities get nulls."""
    tables = []
    for symbol, blocks in results.items():
        for block in blocks:
            for model, (predicted, probabilities) in block.predictions.items():
                size = len(block.t)
                columns = (
                    [pa.nulls(size, pa.float64())] * len(labels.CLASSES)
                    if probabilities is None
                    else [pa.array(column) for column in probabilities.astype(float).T]
                )
                tables.append(
                    pa.table(
                        {
                            "symbol": [symbol] * size,
                            "model": [model] * size,
                            "t": block.t,
                            "test_block": [block.split.test_start] * size,
                            "class": block.y.astype(np.int8),
                            "predicted": predicted.astype(np.int8),
                            "p_down": columns[labels.DOWN],
                            "p_flat": columns[labels.FLAT],
                            "p_up": columns[labels.UP],
                            "forward_return": block.returns,
                            "mean_move_bps": [block.mean_move * 1e4] * size,
                        }
                    )
                )
    pq.write_table(pa.concat_tables(tables), path, compression="zstd")


def _number(value: float | None) -> str:
    return "" if value is None else f"{value:.3f}"


def _range(interval: list[float]) -> str:
    return f"{interval[0]:.3f} to {interval[1]:.3f}"


def _summary(report: dict[str, Any]) -> str:
    times = report["time_range"]
    results = report["results"]
    lines = [
        "# Experiment summary",
        "",
        f"- Data: {times['start']} to {times['end']} UTC ({report['hours']:.2f} hours)",
        f"- Test blocks: {report['settings']['block_s'] / 60:g} minutes",
        f"- Holdout from {times['holdout_start']}: "
        + ("**used in this run**" if report["final"] else "not used"),
    ]
    fewest = min(r["bootstrap_blocks"] for by_k in results.values() for r in by_k.values())
    if fewest < MIN_BOOTSTRAP_BLOCKS:
        lines += [
            "",
            f"**Too little data to judge any model.** The intervals rest on as few as {fewest} "
            "blocks of 10 minutes, so this run only shows that the pipeline works.",
        ]
    lines += [
        "",
        "Macro F1 is computed over all test rows together, with a 95% block bootstrap interval. "
        "Gain is the difference from the best simple rule. Accuracy, log loss and Matthews "
        "correlation (MCC) are means over test blocks.",
    ]

    main = report["settings"]["main_horizon_s"]
    for horizon in sorted(report["settings"]["horizons_s"], key=lambda k: (k != main, k)):
        lines += [
            "",
            f"## {horizon} s ahead ({'main' if horizon == main else 'secondary'})",
            "",
            "| Symbol | Model | Macro F1 | 95% interval | Gain | Gain interval "
            "| Block mean F1 | Accuracy | Log loss | MCC |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for symbol, by_horizon in results.items():
            result = by_horizon[horizon]
            for name, model in result["models"].items():
                mean = model["mean_over_blocks"]
                is_best = name == result["best_simple"]
                cells = [
                    symbol,
                    name + (" (best simple)" if is_best else ""),
                    _number(model["macro_f1"]),
                    _range(model["macro_f1_interval"]),
                    "" if is_best else f"{model['gain_over_best_simple']:+.3f}",
                    "" if is_best else _range(model["gain_interval"]),
                    *(_number(mean[key]) for key in ("macro_f1", "accuracy", "log_loss", "mcc")),
                ]
                lines.append(f"| {' | '.join(cells)} |")

        if horizon == main:
            lines += _comparison_lines(results, horizon)

    suspicious = [
        f"{symbol}, {horizon} s, {name}: {model['macro_f1']:.3f}"
        for symbol, by_horizon in results.items()
        for horizon, result in by_horizon.items()
        for name, model in result["models"].items()
        if model["macro_f1"] > SUSPICIOUS_MACRO_F1
    ]
    if suspicious:
        lines += ["", "## Check for leakage", "", "Unusually high scores:", ""]
        lines += [f"- {item}" for item in suspicious]
    return "\n".join(lines) + "\n"


def _comparison_lines(results: dict[str, dict[int, Any]], horizon: int) -> list[str]:
    lines = [
        "",
        "### Differences between models",
        "",
        "Over all test rows together. Positive macro F1 and **negative** log loss favour the "
        "first model.",
        "",
        "| Symbol | Difference | Macro F1 | 95% interval | Log loss | 95% interval |",
        "|---|---|---|---|---|---|",
    ]
    for symbol, by_horizon in results.items():
        for pair in by_horizon[horizon]["comparisons"]:
            is_main = (pair["first"], pair["second"]) == COMPARISONS[0]
            cells = [
                symbol,
                f"{pair['first']} − {pair['second']}" + (" (**main**)" if is_main else ""),
                f"{pair['macro_f1']:+.3f}",
                _range(pair["macro_f1_interval"]),
                f"{pair['log_loss']:+.3f}",
                _range(pair["log_loss_interval"]),
            ]
            lines.append(f"| {' | '.join(cells)} |")
    seeds = {s: r[horizon].get("network_macro_f1_by_seed") for s, r in results.items()}
    if all(seeds.values()):
        lines += ["", f"Macro F1 of each {NETWORK} seed, which the intervals do not cover:", ""]
        lines += [
            f"- {symbol}: " + ", ".join(f"seed {seed}: {f1:.3f}" for seed, f1 in own.items())
            for symbol, own in seeds.items()
        ]
    return lines


def _plot_class_balance(results: dict[str, dict[int, Any]], path: Path) -> None:
    fig, axes = plt.subplots(
        1, len(results), figsize=(5 * len(results), 3), squeeze=False, layout="constrained"
    )
    for ax, (symbol, by_horizon) in zip(axes[0], results.items(), strict=True):
        names = [f"{k} s" for k in by_horizon]
        left = np.zeros(len(names))
        shares = np.array([r["test_class_shares"] for r in by_horizon.values()])
        styles = (("down", RED, "white"), ("flat", GRAY, INK), ("up", BLUE, "white"))
        for column, (label, color, ink) in enumerate(styles):
            bars = ax.barh(
                names, shares[:, column], left=left, height=0.55, color=color,
                edgecolor="white", linewidth=2, label=label,
            )  # fmt: skip
            texts = [f"{share:.0%}" if share >= 0.08 else "" for share in shares[:, column]]
            ax.bar_label(bars, texts, label_type="center", color=ink, fontsize=9)
            left += shares[:, column]
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.set_title(symbol, loc="left", color=INK, fontsize=11)
        style(ax)
        ax.spines["bottom"].set_visible(False)
    fig.suptitle("Share of each class in the test blocks, by horizon", color=INK, fontsize=12)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_returns(datasets: dict[str, Dataset], path: Path) -> None:
    horizons = labels.HORIZONS
    fig, axes = plt.subplots(
        len(datasets), len(horizons), figsize=(3 * len(horizons), 2.6 * len(datasets)),
        squeeze=False, layout="constrained",
    )  # fmt: skip
    for row, (symbol, data) in zip(axes, datasets.items(), strict=True):
        bps = {k: data.forward[k][np.isfinite(data.forward[k])] * 1e4 for k in horizons}
        # One scale per symbol, so the horizons can be compared.
        limit = max(np.quantile(np.abs(bps[horizons[-1]]), 0.99), 0.1)
        for ax, k in zip(row, horizons, strict=True):
            bins = np.linspace(-limit, limit, 42)
            weights = np.full(len(bps[k]), 1 / len(bps[k]))
            ax.hist(bps[k], bins=bins, weights=weights, color=BLUE, edgecolor="white", lw=0.5)
            ax.set_title(f"{symbol}, {k} s", loc="left", color=INK, fontsize=10)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            ax.locator_params(axis="y", nbins=4)
            style(ax)
    fig.suptitle(
        "Forward returns in basis points, share of rows (extreme moves not shown)",
        color=INK,
        fontsize=12,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)
