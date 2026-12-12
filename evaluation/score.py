"""Combine machine checks with explicit human judgments; print one score per version."""
import argparse
import json
from statistics import quantiles
from pathlib import Path


# The two short follow-ups fixed before the final run.
FOLLOW_UPS = {("own-13", 1), ("own-14", 1)}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def key(row):
    return row["config"], row["case"], row["repeat"]


def score(attempts, grades):
    expected = {key(row) for row in attempts}
    if len(attempts) != len(expected):
        raise ValueError("Duplicate attempt")
    reviews = {key(row): row for row in grades}
    if len(reviews) != len(grades) or not reviews.keys() <= expected:
        raise ValueError("Duplicate or unmatched review")
    if any(row["verdict"] not in {"pass", "fail"} or not row["reason"].strip() for row in grades):
        raise ValueError("Each review needs a pass/fail verdict and a reason")

    configs = {}
    for config in sorted({row["config"] for row in attempts}):
        result = dict(attempts=0, passed=0, failed=0, pending=0, runner_errors=0,
                      retrieval_hits_at_5=0, labeled_questions=0,
                      follow_up_hits_at_5=0, labeled_follow_ups=0)
        times = []
        durations = []
        provider_cost = 0.0
        priced_calls = 0
        tokens = {"chat_input": 0, "chat_output": 0, "embedding_input": 0}
        for row in attempts:
            if row["config"] != config:
                continue
            result["attempts"] += 1
            automatic = row["verdict"]
            if automatic in {"runner_error", "budget_stopped"}:
                result["runner_errors"] += 1
                continue
            expected_steps = row["expected"]["steps"]
            if len(expected_steps) != len(row["steps"]):
                raise ValueError("Attempt does not contain all expected steps")
            for step_number, (expected_step, actual) in enumerate(zip(expected_steps, row["steps"])):
                done = next((body for name, body in actual.get("events", []) if name == "done"), None)
                if done:
                    if done.get("ttft_ms") is not None:
                        times.append(done["ttft_ms"])
                    duration = next((span["attributes"].get("agent.duration_ms")
                                     for span in actual.get("trace", []) if span["name"] == "agent.turn"), None)
                    if duration is not None:
                        durations.append(duration)
                    for usage in [done.get("chat_usage", {}), *done.get("tool_stage_usage", [])]:
                        if "cost" in usage and usage["cost"] is not None:
                            provider_cost += usage["cost"]
                            priced_calls += 1
                        if usage.get("operation") == "embedding":
                            tokens["embedding_input"] += usage.get("prompt_tokens") or 0
                        else:
                            tokens["chat_input"] += usage.get("prompt_tokens") or 0
                            tokens["chat_output"] += usage.get("completion_tokens") or 0
                labels = set(expected_step.get("expected_sources", []))
                if not labels:
                    continue
                result["labeled_questions"] += 1
                first = next((tool["search.documents"] for tool in actual.get("tools", [])
                              if "search.documents" in tool), [])
                hit = bool(labels & {doc.rsplit("@", 1)[0] for doc in first})
                result["retrieval_hits_at_5"] += hit
                if (row["case"], step_number) in FOLLOW_UPS:
                    result["follow_up_hits_at_5"] += hit
                    result["labeled_follow_ups"] += 1
            review = reviews.get(key(row))
            if automatic == "fail" or (review and review["verdict"] == "fail"):
                result["failed"] += 1
            elif review:
                result["passed"] += 1
            else:
                result["pending"] += 1
        if not result["pending"] and not result["runner_errors"]:
            result["scenario_success_rate"] = result["passed"] / result["attempts"]
        else:
            result["scenario_success_rate"] = None
        result["tokens_reported_on_completed_turns"] = tokens
        if priced_calls:
            result["provider_cost_reported_on_completed_turns_usd"] = round(provider_cost, 8)
            result["provider_calls_with_reported_cost"] = priced_calls
        if durations:
            p95_duration = quantiles(durations, n=20, method="inclusive")[-1] if len(durations) > 1 else durations[0]
            result["duration_p95_ms"] = round(p95_duration, 2)
            result["duration_measured_turns"] = len(durations)
        if times:
            p95 = quantiles(times, n=20, method="inclusive")[-1] if len(times) > 1 else times[0]
            result["ttft_p95_ms"] = round(p95, 2)
            result["ttft_measured_turns"] = len(times)
        configs[config] = result
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts")
    parser.add_argument("--reviews")
    parser.add_argument("--review-template", action="store_true")
    args = parser.parse_args()
    records = read_jsonl(args.attempts)
    manifests = [row for row in records if row.get("type") == "manifest"]
    attempts = [row for row in records if row.get("type") != "manifest"]
    fingerprints = {tuple(row.get(key) for key in
                          ("split", "offline", "prompt_sha256", "corpus_sha256", "scenario_sha256", "model", "embedding_index"))
                    for row in manifests}
    if len(fingerprints) > 1:
        parser.error("Keep runs with different scenarios, prompts, corpus or models in separate files")
    if not attempts:
        parser.error("No attempts in the file")
    if len({row["offline"] for row in attempts}) > 1:
        parser.error("Keep scripted and provider-backed results in separate files")
    if args.review_template:
        for row in attempts:
            if row["verdict"] == "needs_review":
                print(json.dumps({**{name: row[name] for name in ("config", "case", "repeat")},
                                  "verdict": "", "reason": ""}, ensure_ascii=False))
        return
    reviews = read_jsonl(args.reviews) if args.reviews else []
    scores = score(attempts, reviews)
    planned = {}
    expected = {}
    for manifest in manifests:
        for config, amount in manifest.get("attempts_planned_by_config", {}).items():
            planned[config] = planned.get(config, 0) + amount
        for config, amount in manifest.get("attempts_expected_for_all_shards", {}).items():
            if config in expected and expected[config] != amount:
                parser.error("Manifests disagree on the complete evaluation size")
            expected[config] = amount
    for config, amount in planned.items():
        if config in scores:
            scores[config]["attempts_planned"] = amount
            scores[config]["attempts_expected_for_all_shards"] = expected.get(config, amount)
            if scores[config]["attempts"] != expected.get(config, amount):
                scores[config]["scenario_success_rate"] = None
    print(json.dumps({"offline": attempts[0]["offline"], "planned": planned, "score": scores},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
