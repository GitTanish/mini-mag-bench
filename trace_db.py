from dataclasses import dataclass, field
import json
import sqlite3
from pathlib import Path


@dataclass
class MemoryNode:
    """Atomic memory unit; source_turn_ids links back to raw LoCoMo dia_ids."""
    node_id: str
    content: str
    timestamp: str
    source_turn_ids: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)


class TraceDB:
    """Persists every query's raw prompt, retrieved lineage, tokens, and score."""

    def __init__(self, db_path: Path):
        self.conn = sqlite3.connect(db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                system_name TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                qa_index INTEGER NOT NULL,
                category TEXT NOT NULL,
                question TEXT NOT NULL,
                gold_answer TEXT NOT NULL,
                gold_evidence_json TEXT NOT NULL,
                retrieved_turn_ids_json TEXT NOT NULL,
                context_text TEXT NOT NULL,
                context_tokens INTEGER NOT NULL,
                prediction TEXT NOT NULL,
                is_correct INTEGER NOT NULL,
                latency_ms REAL NOT NULL
            );
            """
        )
        self.conn.commit()

    def log(self, row: dict) -> None:
        self.conn.execute(
            """
            INSERT INTO traces (
                run_id, system_name, sample_id, qa_index, category,
                question, gold_answer, gold_evidence_json, retrieved_turn_ids_json,
                context_text, context_tokens, prediction, is_correct, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["run_id"],
                row["system_name"],
                row["sample_id"],
                row["qa_index"],
                row["category"],
                row["question"],
                row["gold_answer"],
                json.dumps(row["gold_evidence"]),
                json.dumps(row["retrieved_turn_ids"]),
                row["context_text"],
                row["context_tokens"],
                row["prediction"],
                int(row["is_correct"]),
                row["latency_ms"],
            ),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
