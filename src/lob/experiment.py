"""One complete run: features, labels, models, scores, plots and a summary."""

import json
import logging
import subprocess
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lob import baselines, evaluate, gru, labels
from lob.evaluate import BlockResult, Dataset, Split
from lob.features import FEATURES, build_features, load_book
from lob.sequences import CHANNELS, WINDOW, align, build_steps

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger(__name__)

# Below this, intervals say little and results only show that the code runs.
MIN_BOOTSTRAP_BLOCKS = 20
SUSPICIOUS_MACRO_F1 = 0.55

NETWORK = "GRU"
# The first pair is the main comparison, fixed before the network was trained.
COMPARISONS = (
    (NETWORK, "LightGBM"),
    (NETWORK, "logistic regression"),
    ("LightGBM", "logistic regression"),
)

_RED, _GRAY, _BLUE = "#ec4647", "#d9d9d9", "#257de0"
_INK, _MUTED, _AXIS = "#191919", "#666666", "#c2c2c2"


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


def run(
    data: Path, out: Path, block_s: int, final: bool = False, use_network: bool = True
) -> dict[str, Any]:
    """Evaluate all models and write the results to ``out``.

    The last part of the data is left alone unless ``final`` is set.
    """
    datasets = load(data)
    start = min(int(d.t[0]) for d in datasets.values())
    end = max(int(d.t[-1]) for d in datasets.values()) + 1
    holdout = evaluate.holdout_start(start, end)
    if final:
        # Written before evaluating, so a look at the holdout can't go unrecorded.
        _log_final_use(out.parent / "final_runs.log", data, holdout, end)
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

    report = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": _git_state(),
        "data": str(data),
        "final": final,
        "time_range": {"start": _utc(start), "end": _utc(end), "holdout_start": _utc(holdout)},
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
                        }
                    )
                )
    pq.write_table(pa.concat_tables(tables), path, compression="zstd")


def _log_final_use(path: Path, data: Path, start: int, end: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now(UTC).isoformat(timespec='seconds')} data={data} "
    line += f"holdout={_utc(start)}..{_utc(end)} git={_git_state()}\n"
    with path.open("a") as stream:
        stream.write(line)


def _git_state() -> dict[str, Any] | None:
    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
        return done.stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        return {"commit": commit, "uncommitted_changes": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return None


def _utc(t: int) -> str:
    return f"{datetime.fromtimestamp(t, UTC):%Y-%m-%d %H:%M:%S}"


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


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(_AXIS)
    ax.tick_params(colors=_MUTED, length=0, labelsize=9)


def _plot_class_balance(results: dict[str, dict[int, Any]], path: Path) -> None:
    fig, axes = plt.subplots(
        1, len(results), figsize=(5 * len(results), 3), squeeze=False, layout="constrained"
    )
    for ax, (symbol, by_horizon) in zip(axes[0], results.items(), strict=True):
        names = [f"{k} s" for k in by_horizon]
        left = np.zeros(len(names))
        shares = np.array([r["test_class_shares"] for r in by_horizon.values()])
        styles = (("down", _RED, "white"), ("flat", _GRAY, _INK), ("up", _BLUE, "white"))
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
        ax.set_title(symbol, loc="left", color=_INK, fontsize=11)
        _style(ax)
        ax.spines["bottom"].set_visible(False)
    fig.suptitle("Share of each class in the test blocks, by horizon", color=_INK, fontsize=12)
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
            ax.hist(bps[k], bins=bins, weights=weights, color=_BLUE, edgecolor="white", lw=0.5)
            ax.set_title(f"{symbol}, {k} s", loc="left", color=_INK, fontsize=10)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            ax.locator_params(axis="y", nbins=4)
            _style(ax)
    fig.suptitle(
        "Forward returns in basis points, share of rows (extreme moves not shown)",
        color=_INK,
        fontsize=12,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)
