"""SQLite record of every run and every call.

Scores are not stored as the source of truth. The raw output is, so a scoring fix can be
applied to old runs without paying for the calls again.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .providers import Completion, Provider

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    started_at      TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('running', 'complete', 'aborted')),
    model           TEXT NOT NULL,
    provider        TEXT NOT NULL,
    settings        TEXT NOT NULL,
    split           TEXT NOT NULL,
    n_items         INTEGER NOT NULL,
    eval_set_sha256 TEXT NOT NULL,
    prompt_sha256   TEXT NOT NULL,
    usd_per_mtok_in REAL NOT NULL,
    usd_per_mtok_out REAL NOT NULL,
    price_source    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS calls (
    run_id            TEXT NOT NULL REFERENCES runs(run_id),
    item_id           TEXT NOT NULL,
    model_version     TEXT,
    prompt_tokens     INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd          REAL NOT NULL,
    latency_ms        REAL NOT NULL,
    request_ms        REAL,
    retries           INTEGER NOT NULL,
    stop_reason       TEXT,
    refused           INTEGER NOT NULL,
    truncated         INTEGER NOT NULL,
    error             TEXT,
    request_id        TEXT,
    output            TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id)
);
"""


class Store:
    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def start_run(
        self, provider: Provider, *, split: str, n_items: int, eval_set: str, prompt: str
    ) -> str:
        run_id = uuid.uuid4().hex[:12]
        price = provider.pricing
        with self.db:
            self.db.execute(
                "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id, datetime.now(UTC).isoformat(timespec="seconds"), "running",
                    provider.name, type(provider).__name__,
                    json.dumps(provider.settings(), sort_keys=True), split, n_items, eval_set,
                    prompt, price.input_per_mtok, price.output_per_mtok, price.source,
                ),
            )
        return run_id

    def add_call(self, run_id: str, item_id: str, c: Completion, cost: float) -> None:
        """Written as each call returns, so a crash loses at most one paid call."""
        with self.db:
            self.db.execute(
                "INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id, item_id, c.model_version, c.prompt_tokens, c.completion_tokens,
                    cost, c.latency_ms, c.request_ms, c.retries, c.stop_reason, int(c.refused),
                    int(c.truncated), c.error, c.request_id, c.text,
                ),
            )

    def finish_run(self, run_id: str, status: str) -> None:
        with self.db:
            self.db.execute("UPDATE runs SET status = ? WHERE run_id = ?", (status, run_id))

    def run(self, run_id: str) -> dict[str, Any]:
        row = self.db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return dict(row)

    def calls(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM calls WHERE run_id = ? ORDER BY item_id", (run_id,))
        return [dict(r) for r in rows]

    def latest_complete(self, split: str) -> list[str]:
        """The most recent complete run of each model on a split, oldest model first."""
        rows = self.db.execute(
            "SELECT run_id, model, MAX(rowid) FROM runs WHERE status = 'complete' AND split = ? "
            "GROUP BY model ORDER BY MAX(rowid)",
            (split,),
        )
        return [r["run_id"] for r in rows]

    def close(self) -> None:
        self.db.close()
