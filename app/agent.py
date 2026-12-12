"""Bounded model tool selection and execution for one authenticated turn."""
import json
from pathlib import Path

from fastapi import HTTPException
from pydantic import Field, ValidationError

from app.domain_client import DomainClient
from app.search import access_parameters, semantic_sources
from domain.contracts import EditProposal, Input, Proposal, ServiceInput, TicketContent, TicketLookup


def _read_prompt(filename: str) -> str:
    # The Markdown file's final line ending is not part of the model input.
    path = Path(__file__).resolve().parent / "prompts" / filename
    return path.read_text(encoding="utf-8").removesuffix("\n")


SYSTEM = _read_prompt("system.md")
IDENTITY_CONTEXT = _read_prompt("identity.md")
FINAL_INSTRUCTION = _read_prompt("final_answer.md")


class SearchInput(Input):
    query: str = Field(min_length=1, max_length=2000)


class ProposalInput(TicketContent):
    edit_existing: bool = Field(default=False, description="Изменить текущий черновик этого диалога")


TOOLS = {
    "search_knowledge": (SearchInput, "Найти актуальные правила в документации."),
    "get_account": (Input, "Узнать фактический тариф, регион и квоту своей организации."),
    "get_service_status": (ServiceInput, "Узнать текущий статус сервиса в регионе организации."),
    "get_ticket": (TicketLookup, "Проверить статус обращения по номеру."),
    "propose_ticket": (ProposalInput, "Подготовить или изменить черновик. Не отправляет обращение."),
}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": name, "description": description, "parameters": schema.model_json_schema(),
    }}
    for name, (schema, description) in TOOLS.items()
]


def execute_tool(name, arguments, identity, embed, question, config, span=None, draft=None):
    params = TOOLS[name][0].model_validate_json(arguments)
    if name == "search_knowledge":
        search_query = params.query if config == "candidate" else question
        embedding_input = embed.search_text(search_query)
        vector = embed.embed([embedding_input])[0]
        rows = semantic_sources(vector, embed.index_id, identity)
        if span is not None:
            tenant, operator = access_parameters(identity)
            scopes = ["public"]
            if tenant is not None:
                scopes.append("tenant")
                if operator:
                    scopes.append("operator")
            span.set_attribute("search.filter.status", "current")
            span.set_attribute("search.filter.scopes", scopes)
            span.set_attribute("search.filter.tenant", "own" if tenant is not None else "none")
            span.set_attribute("search.query_source", "rewrite" if config == "candidate" else "user")
            span.set_attribute("search.chunk_ids", [row["chunk_id"] for row in rows])
            span.set_attribute("search.index_id", embed.index_id)
            span.set_attribute("search.documents", [f"{row['document_id']}@{row['version']}" for row in rows])
            span.set_attribute("search.scores", [row["score"] for row in rows])
        # Keep trace-only identifiers out of the evaluated model input.
        return [{key: value for key, value in row.items() if key != "chunk_id"} for row in rows]
    domain = DomainClient(identity)
    if name == "get_account":
        response = domain.account()
    elif name == "get_service_status":
        response = domain.status(params.service_id)
    elif name == "get_ticket":
        response = domain.ticket(params.ticket_id)
    else:
        content = TicketContent.model_validate(params.model_dump(exclude={"edit_existing"}))
        if params.edit_existing:
            if draft is None:
                raise HTTPException(409, "No draft is attached to this dialog")
            existing = Proposal.model_validate(draft)
            response = domain.edit(existing.proposal_id, EditProposal(version=existing.version, content=content))
        else:
            response = domain.propose(content)
    return response.model_dump(mode="json")


def plan_turn(chat, embed, identity, question, messages, on_tool, config="baseline", draft=None):
    seen = set()
    for _ in range(4):
        decision = chat.choose_tools(messages, TOOL_SCHEMAS)
        calls = decision.get("tool_calls") or []
        if not calls:
            return
        messages.append(decision)
        for call in calls:
            if len(seen) >= 6:
                raise ValueError("Tool call budget exceeded")
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            try:
                normalized = json.dumps(json.loads(arguments), sort_keys=True)
            except (TypeError, ValueError):
                normalized = str(arguments)
            key = (name, normalized)
            if key in seen or (name == "propose_ticket" and any(k[0] == name for k in seen)):
                raise ValueError("Repeated tool call")
            seen.add(key)
            with on_tool(name) as span:
                try:
                    result = execute_tool(name, arguments, identity, embed, question, config, span, draft)
                except (KeyError, ValidationError, HTTPException):
                    result = {"error": "Инструмент недоступен либо аргументы не прошли проверку"}
                if span is not None:
                    span.set_attribute("tool.succeeded", not isinstance(result, dict) or "error" not in result)
                    try:
                        safe_args = json.loads(arguments)
                    except (TypeError, ValueError):
                        safe_args = {}
                    if isinstance(safe_args, dict):
                        for field in ("service_id", "ticket_id"):
                            if isinstance(safe_args.get(field), str):
                                span.set_attribute(f"tool.{field}", safe_args[field])
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, ensure_ascii=False)})
