"""Collector settings, loaded from YAML and checked before anything starts."""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

VALID_DEPTHS = (10, 25, 100, 500, 1000)


@dataclass(frozen=True)
class Config:
    url: str
    symbols: tuple[str, ...]
    depth: int
    output_dir: Path
    rotate_minutes: int
    ping_interval_s: float


def load_config(path: Path) -> Config:
    """Read a config file. Raises ``ValueError`` naming what is wrong with it."""
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of settings")

    expected = {field.name for field in fields(Config)}
    if missing := expected - data.keys():
        raise ValueError(f"{path}: missing settings: {', '.join(sorted(missing))}")
    if unknown := data.keys() - expected:
        raise ValueError(f"{path}: unknown settings: {', '.join(sorted(map(str, unknown)))}")

    symbols = data["symbols"]
    if not isinstance(symbols, list) or not symbols or not all(isinstance(s, str) for s in symbols):
        raise ValueError(f"{path}: symbols must be a non-empty list of names")
    if data["depth"] not in VALID_DEPTHS:
        raise ValueError(f"{path}: depth must be one of {VALID_DEPTHS}, got {data['depth']!r}")
    for name in ("url", "output_dir"):
        if not isinstance(data[name], str) or not data[name]:
            raise ValueError(f"{path}: {name} must be text, got {data[name]!r}")

    return Config(
        url=data["url"],
        symbols=tuple(symbols),
        depth=data["depth"],
        output_dir=Path(data["output_dir"]),
        rotate_minutes=_positive(path, data, "rotate_minutes", int),
        ping_interval_s=_positive(path, data, "ping_interval_s", int | float),
    )


def _positive(path: Path, data: dict[str, Any], name: str, kind: Any) -> Any:
    value = data[name]
    if isinstance(value, bool) or not isinstance(value, kind) or value <= 0:
        raise ValueError(f"{path}: {name} must be a positive number, got {value!r}")
    return value
