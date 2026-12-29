"""A small recurrent network over the last 60 seconds of the book.

Import this only in a process without LightGBM and scikit-learn: on a Mac each brings its
own OpenMP library, and together they crash or hang. ``lob.gru`` takes care of that.
"""

import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy

from lob.labels import CLASSES
from lob.sequences import Rows, windows


class GruClassifier(nn.Module):
    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        self.gru = nn.GRU(channels, hidden, batch_first=True)
        self.head = nn.Linear(hidden, len(CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.gru(x)[0][:, -1])


def fit_predict(
    train: Rows,
    y: np.ndarray,
    fitting: np.ndarray,
    validation: np.ndarray,
    test: Rows,
    seed: int,
    settings: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train one network. Returns test probabilities and facts about the training."""
    started = time.monotonic()
    # More threads are not faster at this size.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    known = train.steps[train.last[fitting]]
    mean, std = known.mean(axis=0, dtype=np.float64), known.std(axis=0, dtype=np.float64)
    std[std == 0] = 1

    def scale(steps: np.ndarray) -> np.ndarray:
        scaled = (steps - mean) / std
        return np.clip(scaled, -settings["clip"], settings["clip"]).astype(np.float32)

    train_steps, test_steps = scale(train.steps), scale(test.steps)
    batch_size = settings["batch_size"]
    model = GruClassifier(train.steps.shape[1], settings["hidden"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )

    def logits(steps: np.ndarray, last: np.ndarray) -> torch.Tensor:
        model.eval()
        with torch.no_grad():
            parts = [
                model(torch.from_numpy(windows(steps, last[i : i + batch_size])))
                for i in range(0, len(last), batch_size)
            ]
        return torch.cat(parts)

    best_loss, best_epoch, best_weights = float("inf"), 0, None
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        count = min(len(fitting), settings["rows_per_epoch"])
        order = rng.permutation(fitting)[:count]
        for i in range(0, count, batch_size):
            batch = order[i : i + batch_size]
            x = torch.from_numpy(windows(train_steps, train.last[batch]))
            loss = cross_entropy(model(x), torch.from_numpy(y[batch]))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["max_gradient_norm"])
            optimizer.step()

        validation_logits = logits(train_steps, train.last[validation])
        validation_loss = cross_entropy(validation_logits, torch.from_numpy(y[validation])).item()
        if not np.isfinite(validation_loss):
            raise RuntimeError(f"training failed in epoch {epoch}: loss is {validation_loss}")
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_weights = {name: value.clone() for name, value in model.state_dict().items()}
        elif epoch - best_epoch >= settings["patience"]:
            break

    model.load_state_dict(best_weights)
    probabilities = torch.softmax(logits(test_steps, test.last).double(), dim=1).numpy()
    facts = {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs": epoch,
        "validation_loss": best_loss,
        "seconds": round(time.monotonic() - started, 1),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "torch": torch.__version__,
    }
    return probabilities, facts
