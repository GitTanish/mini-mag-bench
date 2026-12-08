"""Analysis of evaluation traces.

- Recall@K for each system and LoCoMo category.
- 3-bucket error attribution: retrieval miss, reasoning error, answer error.
- McNemar test for paired significance between systems.
- Charts exported as PNG into outputs/.
"""

import argparse
from pathlib import Path

from config import RECALL_K
from trace_db import TraceDB

# Error buckets used by the attribution step.
RETRIEVAL_MISS = "retrieval_miss"
REASONING_ERROR = "reasoning_error"
ANSWER_ERROR = "answer_error"


def recall_at_k(rows: list[dict], k: int) -> float:
    """Fraction of queries where a gold node appears in the top-k retrieved."""
    if not rows:
        return 0.0
    hits = sum(
        1
        for row in rows
        if set(json_node_ids(row["retrieved"])) & set(json_node_ids(row["gold_nodes"]))[:k]
    )
    return hits / len(rows)


def json_node_ids(raw: str) -> list[str]:
    import json

    return [n["id"] if isinstance(n, dict) else str(n) for n in json.loads(raw)]


def attribute_errors(rows: list[dict]) -> dict[str, int]:
    """Split incorrect answers into retrieval / reasoning / answer errors."""
    # TODO: classify using gold-node presence plus a judge verdict.
    return {RETRIEVAL_MISS: 0, REASONING_ERROR: 0, ANSWER_ERROR: 0}


def mcnemar(a: list[bool], b: list[bool]) -> float:
    """Paired McNemar test; returns the p-value."""
    from scipy.stats import binomtest

    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    if n01 + n10 == 0:
        return 1.0
    return binomtest(n01, n01 + n10, 0.5).pvalue


def make_charts(tables: dict, out_dir: str | Path) -> None:
    """Write recall and error-attribution charts to out_dir as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # TODO: plot tables and savefig into out_dir.
    _ = (plt, tables)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-db", default="outputs/traces.sqlite3")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    db = TraceDB(args.trace_db)
    try:
        rows = [dict(r) for r in db._conn.execute("SELECT * FROM traces")]
    finally:
        db.close()

    tables: dict = {}
    for k in RECALL_K:
        tables[f"recall@{k}"] = recall_at_k(rows, k)
    make_charts(tables, args.out_dir)
    print(tables)


if __name__ == "__main__":
    main()
