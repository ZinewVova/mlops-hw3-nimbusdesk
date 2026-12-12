"""Measure exact pgvector retrieval for public, source-labeled dev steps."""
import json
from datetime import datetime, timezone
from pathlib import Path

from app.provider import ModelAPI
from app.search import semantic_sources

DATA = Path(__file__).resolve().parents[1] / "data"


def read_jsonl(name):
    return [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]


def main():
    provider = ModelAPI.from_env("EMBED")
    if provider is None:
        raise SystemExit("Configure the embeddings model before running this evaluation")
    documents = {
        row["document_id"]: row
        for row in read_jsonl("knowledge.jsonl")
        if row["status"] == "current"
    }
    probes = []
    skipped = []
    for case in read_jsonl("cases_dev.jsonl"):
        for step_number, step in enumerate(case["steps"], start=1):
            labels = step.get("expected_sources", [])
            if not labels:
                continue
            public = [doc for doc in labels if documents[doc]["scope"] == "public"]
            restricted = [doc for doc in labels if documents[doc]["scope"] != "public"]
            step_id = {"case": case["case_id"], "step": step_number}
            if restricted:
                skipped.append({**step_id, "restricted_labels_not_evaluated": restricted})
            if public:
                probes.append({
                    **step_id,
                    "question": step["text"],
                    "embedding_input": provider.search_text(step["text"]),
                    "expected_preview_sources": public,
                    "public_only_step": not restricted,
                })

    usage = {}
    vectors = provider.embed([probe["embedding_input"] for probe in probes], usage=usage)
    for probe, vector in zip(probes, vectors, strict=True):
        rows = semantic_sources(vector, provider.index_id)
        if not rows:
            raise SystemExit("Public semantic index is empty. Run make seed-api first.")
        probe["results"] = [
            {"id": row["document_id"], "version": row["version"], "score": row["score"]}
            for row in rows
        ]
        result_ids = [row["id"] for row in probe["results"]]
        probe["matched_sources"] = [
            doc for doc in probe["expected_preview_sources"]
            if any(row["id"] == doc and row["version"] == documents[doc]["version"]
                   for row in probe["results"])
        ]
        probe["hit_at_5"] = bool(probe["matched_sources"])
        probe["first_expected_rank"] = min(
            (result_ids.index(doc) + 1 for doc in probe["matched_sources"]), default=None
        )
        probe["invalid_public_results"] = [
            row for row in probe["results"]
            if row["id"] not in documents
            or documents[row["id"]]["scope"] != "public"
            or documents[row["id"]]["version"] != row["version"]
        ]

    public_only = [probe for probe in probes if probe["public_only_step"]]
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split": "dev",
        "search": "public-only exact cosine, last user message",
        "embedding_model": provider.model,
        "embedding_dimensions": len(vectors[0]),
        "embedding_usage": usage,
        "public_only_hit_at_5": {
            "hits": sum(probe["hit_at_5"] for probe in public_only),
            "steps": len(public_only),
        },
        "invalid_public_results": sum(len(probe["invalid_public_results"]) for probe in probes),
        "restricted_labels_not_evaluated": skipped,
        "probes": probes,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
