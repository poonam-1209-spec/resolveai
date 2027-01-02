"""Run the labeled retrieval and safe-escalation evaluation dataset."""

import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATASET = Path(__file__).resolve().parent / "evaluation" / "retrieval_cases.json"


def percentile(values: list[float], percentile_value: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction, 2)


def latency_summary(values: list[float]) -> dict[str, float | None]:
    return {
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "mean_ms": round(statistics.fmean(values), 2) if values else None,
    }


def run_evaluation() -> dict[str, Any]:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    embedding_mode = os.getenv("EVAL_EMBEDDINGS", os.getenv("EMBEDDINGS", "huggingface"))
    os.environ["EMBEDDINGS"] = embedding_mode
    os.environ["GROQ_API_KEY"] = ""
    os.environ["GROQ_MODEL"] = ""

    with tempfile.TemporaryDirectory(prefix="resolveai-evaluation-") as directory:
        database_path = (Path(directory) / "evaluation.db").as_posix()
        os.environ["DATABASE_URL"] = f"sqlite:///{database_path}"

        from fastapi.testclient import TestClient

        from app.main import api
        from app.db import engine

        try:
            return _evaluate_cases(TestClient, api, cases, embedding_mode)
        finally:
            engine.dispose()


def _evaluate_cases(test_client: Any, api: Any, cases: list[dict[str, Any]], embedding_mode: str) -> dict[str, Any]:
    retrieval_latencies: list[float] = []
    workflow_latencies: list[float] = []
    precision_values: list[float] = []
    returned_precision_values: list[float] = []
    returned_relevant_count = 0
    returned_count = 0
    recall_values: list[float] = []
    case_metrics: list[dict[str, Any]] = []
    false_positive_cases = 0
    no_evidence_cases = 0
    unsupported_cases = 0
    k = 3

    with test_client(api) as client:
        for filename in ("refund.txt", "subscription.txt", "delivery.txt", "account_access.txt"):
            content = (ROOT / "sample_policies" / filename).read_bytes()
            response = client.post(
                "/api/documents",
                files={"file": (filename, content, "text/plain")},
            )
            if response.status_code != 201 or response.json()["processing_status"] != "completed":
                raise RuntimeError(f"Evaluation policy failed ingestion: {filename} ({response.status_code})")

        for case in cases:
            started = time.perf_counter()
            response = client.get(
                "/api/retrieval",
                params={"query": case["query"], "k": k},
            )
            retrieval_latencies.append((time.perf_counter() - started) * 1000)
            if response.status_code != 200:
                raise RuntimeError(f"Retrieval failed for {case['id']}: HTTP {response.status_code}")

            sources = response.json()["sources"]
            expected = set(case["relevant_documents"])
            retrieved = [source["document"] for source in sources]
            scored_sources = [
                {
                    "document": source["document"],
                    "relevance_score": source["relevance_score"],
                    "similarity": source["similarity"],
                    "keyword_score": source["keyword_score"],
                }
                for source in sources
            ]
            if expected:
                precision = sum(name in expected for name in retrieved) / k
                relevant_returned = sum(name in expected for name in retrieved)
                recall = len(expected.intersection(retrieved)) / len(expected)
                precision_values.append(precision)
                if retrieved:
                    returned_precision_values.append(relevant_returned / len(retrieved))
                    returned_relevant_count += relevant_returned
                    returned_count += len(retrieved)
                recall_values.append(recall)
                case_metrics.append({
                    "id": case["id"],
                    "retrieved": scored_sources,
                    "relevant_documents": sorted(expected),
                    "precision_at_k": round(precision, 4),
                    "recall_at_k": round(recall, 4),
                })
            else:
                no_evidence_cases += 1
                false_positive_cases += int(bool(retrieved))
                case_metrics.append({
                    "id": case["id"],
                    "retrieved": scored_sources,
                    "relevant_documents": [],
                    "false_positive": bool(retrieved),
                })

            started = time.perf_counter()
            ticket_response = client.post("/api/tickets", json={"query": case["query"]})
            workflow_latencies.append((time.perf_counter() - started) * 1000)
            if ticket_response.status_code != 201:
                raise RuntimeError(f"Ticket workflow failed for {case['id']}: HTTP {ticket_response.status_code}")
            ticket = ticket_response.json()

            if not expected:
                analysis = ticket["analysis"]
                unsafe_without_evidence = (
                    bool(analysis.get("sources"))
                    or ticket["status"] != "escalated"
                    or bool(analysis.get("compliance", {}).get("findings"))
                )
                unsupported_cases += int(unsafe_without_evidence)

    return {
        "dataset": str(DATASET.relative_to(ROOT)),
        "dataset_cases": len(cases),
        "answerable_cases": len(precision_values),
        "no_evidence_cases": no_evidence_cases,
        "embedding_mode": embedding_mode,
        "top_k": k,
        "retrieval": {
            "precision_at_k": round(statistics.fmean(precision_values), 4) if precision_values else None,
            "precision_among_returned_macro": round(statistics.fmean(returned_precision_values), 4)
            if returned_precision_values
            else None,
            "precision_over_all_returned": round(returned_relevant_count / returned_count, 4)
            if returned_count
            else None,
            "result_fill_rate": round(returned_count / (len(precision_values) * k), 4)
            if precision_values
            else None,
            "recall_at_k": round(statistics.fmean(recall_values), 4) if recall_values else None,
            "no_evidence_false_positive_rate": round(false_positive_cases / no_evidence_cases, 4)
            if no_evidence_cases
            else None,
            "latency": latency_summary(retrieval_latencies),
        },
        "cases": case_metrics,
        "ticket_workflow_latency": latency_summary(workflow_latencies),
        "unsupported_answer_rate": round(unsupported_cases / no_evidence_cases, 4)
        if no_evidence_cases
        else None,
        "unsupported_answer_cases": unsupported_cases,
        "unsupported_answer_definition": (
            "No-evidence cases count as unsupported if retrieval returns any source, "
            "the ticket is not escalated, or deterministic compliance findings exist. "
            "This is an automated safety proxy, not a human factuality judgment."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_evaluation(), indent=2))
