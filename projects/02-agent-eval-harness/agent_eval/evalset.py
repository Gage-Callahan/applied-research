"""The frozen evaluation set, and the check that it is still frozen."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
TASKS = PROJECT / "data" / "tasks.jsonl"


class EvalSetChanged(RuntimeError):
    """The task file is not the one results are published against."""


def digest(path: Path = TASKS) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path: Path = TASKS) -> str:
    """Return the file's SHA-256, or raise if it differs from the committed one."""
    expected = path.with_name(path.name + ".sha256").read_text().split()[0]
    actual = digest(path)
    if actual != expected:
        raise EvalSetChanged(f"{path.name} is {actual}, expected {expected}")
    return actual


def load_tasks(path: Path = TASKS, split: str | None = None) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines if line.strip()]
    if split and split != "all":
        items = [i for i in items if i.get("split") == split]
    if not items:
        raise ValueError(f"no items in {path}" + (f" for split={split}" if split else ""))
    return items


def assert_splits_disjoint(items: list[dict]) -> None:
    """Fail loudly if an item id appears in more than one split.

    This is the contamination check. It is cheap, and a harness without one is asserting
    cleanliness rather than testing for it.
    """
    seen: dict[str, str] = {}
    for item in items:
        prior = seen.get(item["id"])
        if prior is not None and prior != item["split"]:
            raise ValueError(
                f"item {item['id']} appears in both '{prior}' and '{item['split']}' — "
                "the held-out set is contaminated"
            )
        seen[item["id"]] = item["split"]
