"""Compare the last message and a model rewrite on public follow-up questions."""
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from app.agent import SearchInput, TOOL_SCHEMAS
from app.provider import ModelAPI
from app.search import semantic_sources

CASES = Path(__file__).with_name("cases_rewrite_dev.jsonl")


def main():
    chat, embed = ModelAPI.from_env("CHAT"), ModelAPI.from_env("EMBED")
    if chat is None or embed is None:
        raise SystemExit("Chat and embedding models must be configured")
    chat = replace(chat, max_tokens=min(chat.max_tokens, 150))
    searches = [schema for schema in TOOL_SCHEMAS if schema["function"]["name"] == "search_knowledge"]
    probes = []
    for line in CASES.read_text().splitlines():
        case = json.loads(line)
        first, followup = case["steps"]
        messages = [
            {"role": "system", "content": "Подготовь поиск в документации. Вызови search_knowledge "
             "с одним самостоятельным поисковым вопросом, сохрани релевантный контекст и единицы."},
            {"role": "user", "content": first["text"]},
            {"role": "assistant", "content": "; ".join(first["required_facts"])},
            {"role": "user", "content": followup["text"]},
        ]
        usage = {}
        choice = chat.choose_tools(messages, searches, usage=usage)
        calls = choice.get("tool_calls") or []
        inputs = {"baseline": followup["text"]}
        if len(calls) == 1 and calls[0]["function"]["name"] == "search_knowledge":
            inputs["candidate"] = SearchInput.model_validate_json(calls[0]["function"]["arguments"]).query
        probes.append({
            "case": case["case_id"], "messages": messages[1:],
            "expected": followup["expected_sources"], "inputs": inputs, "rewrite_usage": usage,
            "results": {},
        })

    queries = [(probe, mode, embed.search_text(query))
               for probe in probes for mode, query in probe["inputs"].items()]
    usage = {}
    vectors = embed.embed([text for _, _, text in queries], usage=usage)
    for (probe, mode, _), vector in zip(queries, vectors, strict=True):
        rows = semantic_sources(vector, embed.index_id)
        ranked = [{"id": row["document_id"], "version": row["version"], "score": row["score"]}
                  for row in rows]
        rank = next((i for i, row in enumerate(ranked, start=1)
                     if row["id"] in probe["expected"]), None)
        probe["results"][mode] = {"top_5": ranked, "first_expected_rank": rank}

    labeled = [probe for probe in probes if probe["expected"]]
    metrics = {}
    for mode in ("baseline", "candidate"):
        ranks = [probe["results"].get(mode, {}).get("first_expected_rank") for probe in labeled]
        metrics[mode] = {
            "steps": len(ranks), "hit_at_1": sum(rank == 1 for rank in ranks),
            "hit_at_5": sum(rank is not None for rank in ranks),
            "mrr_at_5": sum(1 / rank for rank in ranks if rank is not None) / len(ranks),
        }
    print(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": "public retrieval with scripted history; development calibration",
        "chat_model": chat.model, "index_id": embed.index_id,
        "embedding_usage": usage, "metrics": metrics, "probes": probes,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
