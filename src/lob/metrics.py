"""Exact per-symbol counters, saved as one JSON file per run."""

import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class SymbolMetrics:
    """``messages == checksum_pass + checksum_fail + skipped``.

    Skipped messages arrived while there was no valid book to check them against.
    """

    messages: int = 0
    checksum_pass: int = 0
    checksum_fail: int = 0
    skipped: int = 0
    reconnects: int = 0
    gaps: int = 0


class Metrics:
    def __init__(self) -> None:
        self.symbols: dict[str, SymbolMetrics] = defaultdict(SymbolMetrics)

    def as_dict(self) -> dict[str, dict[str, int]]:
        return {symbol: asdict(counts) for symbol, counts in sorted(self.symbols.items())}

    def summary(self) -> str:
        return "; ".join(
            f"{symbol}: " + ", ".join(f"{name}={value}" for name, value in counts.items())
            for symbol, counts in self.as_dict().items()
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.as_dict(), indent=2) + "\n")
        os.replace(tmp, path)
