import argparse
import json
import os
from uuid import UUID, uuid4

import httpx


def main():
    parser = argparse.ArgumentParser(description="Посмотреть источник в документации NimbusDesk")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--url", default="http://localhost:8010")
    parser.add_argument("--api", action="store_true", help="Вызвать внешние модели")
    parser.add_argument("--agent", action="store_true", help="Запустить агента с инструментами")
    parser.add_argument("--dialog", type=UUID, help="Продолжить сохранённый диалог")
    parser.add_argument("--new-dialog", action="store_true", help="Создать диалог")
    parser.add_argument("--request-key", help="Ключ повтора для сообщения в диалоге")
    parser.add_argument("--confirm", nargs=2, metavar=("PROPOSAL_ID", "VERSION"))
    args = parser.parse_args()
    endpoint = "/agent" if args.agent else "/api-demo" if args.api else "/preview"
    token = os.getenv("NIMBUS_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    if args.confirm:
        proposal_id, version = args.confirm
        response = httpx.post(
            f"{args.url}/proposals/{UUID(proposal_id)}/confirm", headers=headers,
            json={"version": int(version)},
        )
        response.raise_for_status()
        print(json.dumps(response.json(), ensure_ascii=False))
        return
    if args.new_dialog:
        response = httpx.post(args.url + "/dialogs", headers=headers)
        response.raise_for_status()
        print(json.dumps(response.json(), ensure_ascii=False))
        return
    if args.dialog:
        endpoint = f"/dialogs/{args.dialog}/requests"
        headers["Idempotency-Key"] = args.request_key or str(uuid4())
    if not args.question:
        parser.error("question is required unless confirming a proposal")

    timeout = httpx.Timeout(10.0, read=float(os.getenv("AGENT_TIMEOUT_SECONDS", "60")) + 15.0)
    with httpx.stream(
        "POST", args.url + endpoint, json={"text": args.question}, headers=headers,
        timeout=timeout,
    ) as response:
        response.raise_for_status()
        if response.headers.get("content-type", "").startswith("application/json"):
            print(response.read().decode())
            return
        name = ""
        for line in response.iter_lines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                payload = json.loads(line[6:])
                if name == "start":
                    print(f"Трасса: {payload['trace_id']}", flush=True)
                    if payload.get("request_id"):
                        print(f"Запрос: {payload['request_id']}", flush=True)
                elif name == "source":
                    print(f"Источник: {payload['id']} v{payload['version']}", flush=True)
                elif name == "proposal":
                    print("Черновик:", json.dumps(payload, ensure_ascii=False), flush=True)
                elif name == "text":
                    print(payload["text"], end="", flush=True)
                elif name == "error":
                    raise SystemExit(payload["message"])
                elif name == "done":
                    print()
                    if payload:
                        print("Токены:", json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
