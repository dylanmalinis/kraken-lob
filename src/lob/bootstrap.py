"""Resampling of 10-minute blocks, because neighbouring seconds are not independent."""

import numpy as np

BOOTSTRAP_BLOCK_S = 600
BOOTSTRAP_ROUNDS = 2000
SEED = 0


def block_draws(t: np.ndarray, rounds: int = BOOTSTRAP_ROUNDS) -> tuple[np.ndarray, np.ndarray]:
    """Each row's block, and how often each block is drawn in each round."""
    _, block = np.unique(t // BOOTSTRAP_BLOCK_S, return_inverse=True)
    count = block.max() + 1
    rng = np.random.default_rng(SEED)
    return block, rng.multinomial(count, np.full(count, 1 / count), size=rounds)


def interval(samples: np.ndarray) -> list[float]:
    """The middle 95%."""
    return [float(value) for value in np.quantile(samples, [0.025, 0.975])]
