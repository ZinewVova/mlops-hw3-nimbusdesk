"""Exercise the authenticated agent with a fixed, read-only question mix."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from statistics import quantiles
from time import monotonic
from uuid import uuid4

import httpx

MIX = (
    "Какой у нашей организации сейчас тариф?",
    "Сколько дней хранится корзина на Team?",
    "Какой статус моего обращения T100?",
)


def request_sample(url, headers, number):
    question = MIX[number % len(MIX)]
    started = monotonic()
    received_at = datetime.now(timezone.utc).isoformat()
    result = {"number": number, "question": question, "status": "error",
              "received_at_utc": received_at, "ttft_ms": None}
    try:
        with httpx.Client(base_url=url, headers=headers, timeout=80) as client:
            dialog = client.post("/dialogs")
            dialog.raise_for_status()
            path = f"/dialogs/{dialog.json()['dialog_id']}/requests"
            started = monotonic()
            with client.stream("POST", path, json={"text": question},
                               headers={"Idempotency-Key": str(uuid4())}) as response:
                response.raise_for_status()
                event = ""
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    if not line.startswith("data: "):
                        continue
                    data = json.loads(line[6:])
                    if event == "start":
                        result.update(data)
                    elif event == "text" and result["ttft_ms"] is None and data["text"].strip():
                        result["ttft_ms"] = (monotonic() - started) * 1000
                    elif event == "error":
                        result["error"] = data
                    elif event == "done":
                        result["agent_metrics"] = data
                        result["status"] = "completed"
    except httpx.HTTPError as error:
        result["error"] = {"type": type(error).__name__}
        if isinstance(error, httpx.HTTPStatusError):
            result["error"]["status"] = error.response.status_code
    result["duration_ms"] = (monotonic() - started) * 1000
    result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    return result


def percentiles(samples, field):
    values = [sample[field] for sample in samples if sample[field] is not None]
    if not values:
        return {"count": 0, "p50": None, "p95": None}
    cutoffs = quantiles(values, n=100, method="inclusive") if len(values) > 1 else [values[0]] * 99
    return {"count": len(values), "p50": cutoffs[49], "p95": cutoffs[94]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, choices=("baseline", "candidate"))
    parser.add_argument("--concurrency", required=True, type=int, choices=(1, 4, 8))
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    print(json.dumps(run_load(args.url, args.config, args.concurrency), indent=2, ensure_ascii=False))


def run_load(url, config, concurrency):
    key = os.environ.get("NIMBUS_TOKEN_ALICE")
    if not key:
        raise SystemExit("Configure Alice's test token first")
    health = httpx.get(url + "/health", timeout=5)
    health.raise_for_status()
    if health.json()["agent_config"] != config:
        raise SystemExit("The requested configuration differs from the running agent")
    headers = {"Authorization": f"Bearer {key}"}
    warmup = request_sample(url, headers, 0)
    started = monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        samples = list(pool.map(lambda number: request_sample(url, headers, number), range(30)))
    elapsed = monotonic() - started
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": config, "concurrency": concurrency, "warmup": warmup,
        "requests_per_second": len(samples) / elapsed,
        "completed": sum(item["status"] == "completed" for item in samples),
        "ttft_ms": percentiles(samples, "ttft_ms"),
        "duration_ms": percentiles(samples, "duration_ms"),
        "samples": samples,
    }


if __name__ == "__main__":
    main()
