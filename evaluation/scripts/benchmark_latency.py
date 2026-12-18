#!/usr/bin/env python3
"""Time two passes through the real /query handler. Requires an indexed database
and makes billable provider calls. Run with python evaluation/scripts/benchmark_latency.py.
"""

import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.api.routes import query_rag  # noqa: E402
from app.schemas.query import QueryRequest  # noqa: E402

TEST_QUERIES = [
    "What is embodied AI?",
    "How do tactile sensors improve robot dexterity?",
    "What are the implications of embodied AI for manufacturing?",
    "How does deep learning contribute to robot path planning?",
    "What do the papers say about human-robot collaboration?",
]


def run_full_pipeline(query: str) -> dict:
    request = QueryRequest(question=query)
    start = perf_counter()
    result = query_rag(request)
    return {
        "query": query,
        "total_ms": (perf_counter() - start) * 1000,
        "verdict": result.verification.verdict,
        "answered": bool(result.references),
    }


def run_pass(queries: list[str]) -> dict:
    rows = [run_full_pipeline(query) for query in queries]
    return {
        "results": rows,
        "answered": sum(row["answered"] for row in rows),
        "median_ms": statistics.median(row["total_ms"] for row in rows),
    }


def main():
    print("Running the query handler twice per question. Provider charges may apply.")
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "scope": "In-process query handler including refusals, excluding HTTP transport.",
        "embedding_model": os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        "llm_model": os.getenv("LLM_MODEL", "gpt-4.1-mini"),
        "retrieval_min_score": float(os.getenv("RETRIEVAL_MIN_SCORE", "0.5")),
    }
    for name in ("first_pass", "repeat_pass"):
        run = run_pass(TEST_QUERIES)
        report[name] = run
        print(
            f"{name}: median {run['median_ms']:.0f} ms, {run['answered']}/{len(TEST_QUERIES)} answered"
        )
    print(
        "Both passes query PostgreSQL. Repeated prompts may reuse embeddings. "
        "Timing alone cannot identify cache hits or establish a speedup."
    )

    output_dir = ROOT / "evaluation" / "results" / "benchmarks"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = output_dir / f"handler_latency_{stamp}.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
