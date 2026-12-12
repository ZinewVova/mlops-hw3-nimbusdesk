"""Verify native provider tool calls using only two synthetic account lookups."""
import json
from datetime import datetime, timezone
from time import monotonic

from app.agent import TOOL_SCHEMAS
from app.auth import IDENTITIES
from app.domain_client import DomainClient
from app.provider import ModelAPI
from domain.contracts import Input


def check(chat, identity, expected):
    messages = [
        {"role": "system", "content": "Проверь текущий тариф через get_account. Ответь кратко."},
        {"role": "user", "content": "Какой тариф у нашей организации сейчас?"},
    ]
    tools = [schema for schema in TOOL_SCHEMAS if schema["function"]["name"] == "get_account"]
    started = monotonic()
    planning_usage = {}
    choice = chat.choose_tools(messages, tools, usage=planning_usage)
    calls = choice.get("tool_calls") or []
    result = {"user": identity.user_id, "planning_usage": planning_usage,
              "expected_plan": expected, "passed": False}
    if len(calls) != 1 or calls[0]["function"]["name"] != "get_account":
        result["error"] = "Model did not request exactly one get_account call"
        return result
    call = calls[0]
    Input.model_validate_json(call["function"]["arguments"])
    account = DomainClient(identity).account()
    messages.extend([
        choice,
        {"role": "tool", "tool_call_id": call["id"],
         "content": json.dumps({"plan": account.plan}, ensure_ascii=False)},
    ])
    usage = {}
    first_text_ms = None
    parts = []
    for part in chat.stream_answer(messages, usage=usage):
        if first_text_ms is None and part.strip():
            first_text_ms = (monotonic() - started) * 1000
        parts.append(part)
    answer = "".join(parts)
    result.update(usage=usage, answer=answer, plan_returned_by_api=account.plan,
                  first_text_ms=first_text_ms, duration_ms=(monotonic() - started) * 1000,
                  passed=account.plan == expected and expected.casefold() in answer.casefold())
    return result


def main():
    chat = ModelAPI.from_env("CHAT")
    if not chat:
        raise SystemExit("Configure the BotHub chat model before running this smoke check")
    users = {identity.user_id: identity for identity in IDENTITIES}
    results = [check(chat, users[user], plan) for user, plan in
               (("alice", "Team"), ("boris", "Business"))]
    print(json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                      "model": chat.model, "results": results}, ensure_ascii=False, indent=2))
    return 0 if all(result["passed"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
