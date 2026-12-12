"""Compare full turn duration for matching steps in two live configurations."""

import argparse
import json
from statistics import median, quantiles

from evaluation.score import read_jsonl

CONFIGS = ("baseline", "candidate")
P95_RATIO_LIMIT = 1.20


def p95(values):
    return quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1 else values[0]


def turn_result(step):
    events = dict(step.get("events", []))
    error = events.get("error", {})
    if step.get("request", {}).get("status") != "completed" or "done" not in events:
        return {"error": error.get("code") or step.get("blocked") or "message_not_completed",
                "provider_status": error.get("provider_status"), "http_status": step.get("http_status")}
    span = next((span for span in step.get("trace", []) if span["name"] == "agent.turn"), None)
    duration = (span or {}).get("attributes", {}).get("agent.duration_ms")
    if duration is None or duration <= 0:
        return {"error": "missing_duration"}
    return {"duration_ms": duration, "trace_id": events["start"]["trace_id"],
            "chat_calls": events["done"].get("chat_attempts")}


def compare(records):
    manifests = [row for row in records if row.get("type") == "manifest"]
    if len(manifests) != 1 or manifests[0].get("offline"):
        raise ValueError("Provide one live comparison run")
    manifest = manifests[0]
    planned = manifest["attempts_planned_by_config"]
    if set(planned) != set(CONFIGS) or planned["baseline"] != planned["candidate"]:
        raise ValueError("The run must schedule equal numbers of baseline and candidate attempts")

    attempts = {}
    for row in records:
        if row is manifest:
            continue
        key = row["case"], row["repeat"], row["config"]
        if key in attempts:
            raise ValueError(f"Duplicate attempt: {key}")
        attempts[key] = row

    cases = manifest["selected_cases"]
    repeats, remainder = divmod(planned["baseline"], len(cases))
    if remainder or not repeats:
        raise ValueError("The run must schedule the same number of repeats for every case")
    pairs = []
    incomplete_attempts = []
    for case in cases:
        for repeat in range(1, repeats + 1):
            scenarios = [attempts.get((case, repeat, config), {}) for config in CONFIGS]
            if any(not row or row["verdict"] in {"runner_error", "budget_stopped"} for row in scenarios):
                incomplete_attempts.append({"case": case, "repeat": repeat,
                                            **{config: row.get("verdict") or "missing"
                                               for config, row in zip(CONFIGS, scenarios)}})
                continue
            baseline, candidate = scenarios
            if baseline["expected"] != candidate["expected"]:
                raise ValueError(f"Different scenario definitions: {case} repeat {repeat}")
            expected = baseline["expected"]["steps"]
            if any(len(row["steps"]) != len(expected) for row in scenarios):
                raise ValueError(f"Missing steps: {case} repeat {repeat}")
            for index, step in enumerate(expected):
                if step["operation"] == "message":
                    pairs.append({"case": case, "repeat": repeat, "step": index + 1,
                                  **{config: turn_result(row["steps"][index])
                                     for config, row in zip(CONFIGS, scenarios)}})
    matched = [row for row in pairs if all("duration_ms" in row[config] for config in CONFIGS)]
    stats = {}
    for config in CONFIGS:
        values = [row[config]["duration_ms"] for row in matched]
        errors = [row[config]["error"] for row in pairs if "error" in row[config]]
        stats[config] = {"p50_ms": median(values) if values else None,
                         "p95_ms": p95(values) if values else None,
                         "terminal_errors": sum(error != "missing_duration" for error in errors),
                         "missing_durations": errors.count("missing_duration")}
    ratio = stats["candidate"]["p95_ms"] / stats["baseline"]["p95_ms"] if matched else None
    leave_one_out = []
    for case in cases:
        kept = [row for row in matched if row["case"] != case]
        if kept and len(kept) != len(matched):
            leave_one_out.append(p95([row["candidate"]["duration_ms"] for row in kept]) /
                                 p95([row["baseline"]["duration_ms"] for row in kept]))
    return {"matched_turns": len(matched), "message_positions": len(pairs),
            "incomplete_scenario_pairs": incomplete_attempts, "latency": stats,
            "candidate_to_baseline_p95_ratio": ratio, "p95_ratio_limit": P95_RATIO_LIMIT,
            "ratio_range_leaving_out_one_scenario": [min(leave_one_out), max(leave_one_out)] if leave_one_out else None,
            "final_spending_reservation_usd": records[-1].get("running_cost_reservation_usd"),
            "turn_pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts")
    args = parser.parse_args()
    print(json.dumps(compare(read_jsonl(args.attempts)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
