"""What this repository knows about itself: its commit, and past uses of the holdout."""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
# One log per repository, so choosing another output folder can't hide an earlier use.
FINAL_LOG = ROOT / "results" / "final_runs.log"


def git_state() -> dict[str, Any] | None:
    """The commit and whether there are uncommitted changes, or ``None`` without git."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        return {"commit": commit, "uncommitted_changes": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return None


def finished_final_runs() -> list[dict[str, Any]]:
    if not FINAL_LOG.exists():
        return []
    try:
        entries = [json.loads(line) for line in FINAL_LOG.read_text().splitlines()]
        return [entry for entry in entries if entry["event"] == "finished"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"{FINAL_LOG} can't be read: {exc!r}") from exc


def log_final_run(event: str, **details: Any) -> None:
    FINAL_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {"event": event, "at": datetime.now(UTC).isoformat(timespec="seconds"), **details}
    with FINAL_LOG.open("a") as stream:
        stream.write(json.dumps(entry) + "\n")


def utc(t: int) -> str:
    return f"{datetime.fromtimestamp(t, UTC):%Y-%m-%d %H:%M:%S}"
