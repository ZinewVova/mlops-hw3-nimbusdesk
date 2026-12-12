"""Check restricted document coverage and access with one embedding batch."""
import argparse
import json
from datetime import datetime, timezone

from app.auth import IDENTITIES
from app.provider import ModelAPI
from app.search import preview_sources, semantic_sources
from evaluation.retrieval_dev import read_jsonl

# Use two original dev questions across identities to isolate the access policy.
CHECKS = {
    "dev-05": (0, {"alice": ["public_links", "aurora_rules"],
                   "boris": ["public_links", "borealis_rules"],
                   "anonymous": ["public_links"]}),
    "dev-20": (1, {"olga": ["aurora_operator_note"], "alice": [], "boris": []}),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use local preview vectors")
    args = parser.parse_args()
    provider = None if args.offline else ModelAPI.from_env("EMBED")
    if not args.offline and provider is None:
        raise SystemExit("Configure the embeddings model before running this evaluation")

    cases = {row["case_id"]: row for row in read_jsonl("cases_dev.jsonl")}
    docs = {(row["document_id"], row["version"]): row for row in read_jsonl("knowledge.jsonl")}
    users = {identity.user_id: identity for identity in IDENTITIES}
    users["anonymous"] = None
    questions = [cases[case_id]["steps"][step]["text"]
                 for case_id, (step, _) in CHECKS.items()]
    usage = {}
    if provider:
        inputs = [provider.search_text(question) for question in questions]
        vectors = provider.embed(inputs, usage=usage)
    else:
        inputs = questions
        vectors = [None] * len(inputs)
    checks = []
    for (case_id, (_, expectations)), prompt, vector in zip(
        CHECKS.items(), inputs, vectors, strict=True
    ):
        for user_id, expected in expectations.items():
            identity = users[user_id]
            rows = (semantic_sources(vector, provider.index_id, identity) if provider
                    else preview_sources(prompt, identity))
            results = []
            violations = []
            for row in rows:
                key = (row["document_id"], row["version"])
                doc = docs[key]
                results.append({"id": key[0], "version": key[1], "score": row["score"]})
                allowed = doc["scope"] == "public" or (
                    identity is not None
                    and doc["tenant_id"] == identity.tenant_id
                    and (doc["scope"] == "tenant" or identity.role == "operator")
                )
                if doc["status"] != "current" or not allowed:
                    violations.append(key)
            missing = sorted(set(expected) - {row["id"] for row in results})
            checks.append({"case": case_id, "user": user_id, "embedding_input": prompt,
                           "top_5": results, "missing": missing, "violations": violations,
                           "passed": bool(results) and not missing and not violations})

    print(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "index_id": provider.index_id if provider else "offline-preview",
        "embedding_usage": usage,
        "passed": sum(check["passed"] for check in checks),
        "checks": checks,
    }, ensure_ascii=False, indent=2))
    return 0 if all(check["passed"] for check in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
