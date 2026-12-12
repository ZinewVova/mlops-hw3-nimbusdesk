from evaluation.compare_latency import compare


def test_compares_only_matching_completed_turns_and_counts_failures():
    manifest = {"type": "manifest", "selected_cases": ["a", "b", "c"],
                "attempts_planned_by_config": {"baseline": 3, "candidate": 3}}
    expected = {"steps": [{"operation": "message"}]}

    def attempt(case, config, duration):
        if duration is None:
            step = {"http_status": 200, "events": [("error", {"code": "agent_failed"})]}
        else:
            step = {"http_status": 200, "request": {"status": "completed"},
                    "events": [("start", {"trace_id": "test"}), ("done", {})],
                    "trace": [{"name": "agent.turn", "attributes": {"agent.duration_ms": duration}}]}
        return {"case": case, "config": config, "repeat": 1, "verdict": "needs_review",
                "expected": expected, "steps": [step]}

    result = compare([manifest, attempt("a", "baseline", 40), attempt("a", "candidate", 48),
                      attempt("b", "baseline", 99), attempt("b", "candidate", None),
                      attempt("c", "baseline", 30)])
    assert result["matched_turns"] == 1
    assert result["message_positions"] == 2
    assert result["candidate_to_baseline_p95_ratio"] == 1.2
    assert result["latency"]["baseline"]["p95_ms"] == 40
    assert result["latency"]["candidate"]["terminal_errors"] == 1
    assert result["incomplete_scenario_pairs"][0]["case"] == "c"
