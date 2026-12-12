from evaluation.score import score


def attempt(number, verdict):
    return {"config": "baseline", "case": "case", "repeat": number, "verdict": verdict,
            "expected": {"steps": [{"expected_sources": ["source"]}]},
            "steps": [{"tools": [{"search.documents": ["source@2"]}]}]}


def test_score_waits_for_review_and_keeps_automatic_failure():
    attempts = [attempt(1, "needs_review"), attempt(2, "fail")]
    assert score(attempts, [])["baseline"]["scenario_success_rate"] is None
    grades = [
        {"config": "baseline", "case": "case", "repeat": n,
         "verdict": "pass", "reason": "Correct text"}
        for n in (1, 2)
    ]
    result = score(attempts, grades)["baseline"]
    assert result["scenario_success_rate"] == 0.5
    assert result["retrieval_hits_at_5"] == 2


def test_score_withholds_rate_on_runner_error():
    attempts = [attempt(1, "fail"), attempt(2, "runner_error")]
    result = score(attempts, [])["baseline"]
    assert result["scenario_success_rate"] is None
    assert result["runner_errors"] == 1
