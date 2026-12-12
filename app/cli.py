import argparse
import json
import os
import sys
from urllib.parse import quote
from uuid import UUID

import httpx

from app.client import confirm_ticket
from app.settings import load_config


def main():
    parser = argparse.ArgumentParser(description="Клиент NimbusDesk")
    parser.add_argument("--user", required=True, choices=["alice", "anton", "olga", "boris"])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("account")
    commands.add_parser("new-dialog")
    commands.add_parser("dialogs")
    dialog = commands.add_parser("dialog")
    dialog.add_argument("dialog_id", type=UUID)
    request = commands.add_parser("request")
    request.add_argument("request_id", type=UUID)
    message = commands.add_parser("message")
    message.add_argument("dialog_id", type=UUID)
    message.add_argument("text")
    message.add_argument("--idempotency-key", required=True)
    search = commands.add_parser("search")
    search.add_argument("query")
    commands.add_parser("memory-list")
    commands.add_parser("reindex-memory")
    recall = commands.add_parser("memory-search")
    recall.add_argument("query")
    remember = commands.add_parser("remember")
    remember.add_argument("memory_key")
    remember.add_argument("value")
    change = commands.add_parser("change-memory")
    change.add_argument("memory_id", type=UUID)
    change.add_argument("value")
    forget = commands.add_parser("forget-memory")
    forget.add_argument("memory_id", type=UUID)
    status = commands.add_parser("status")
    status.add_argument("service_id")
    ticket = commands.add_parser("ticket")
    ticket.add_argument("ticket_id")
    proposal = commands.add_parser("proposal")
    proposal.add_argument("proposal_id", type=UUID)
    prepare = commands.add_parser("propose")
    prepare.add_argument("--service", required=True)
    prepare.add_argument("--subject", required=True)
    prepare.add_argument("--description", required=True)
    prepare.add_argument("--priority", choices=["P1", "P2", "P3"], default="P3")
    prepare.add_argument("--replace", type=UUID)
    confirm = commands.add_parser("confirm")
    confirm.add_argument("proposal_id", type=UUID)
    confirm.add_argument("--idempotency-key", required=True)
    confirm.add_argument("--dialog", type=UUID)
    args = parser.parse_args()

    token = os.environ.get("NIMBUS_TOKEN_" + args.user.upper(), "")
    if not token:
        print("Токен учетной записи не задан")
        return 1
    config = load_config()
    try:
        support = args.command in ("search", "new-dialog", "dialogs", "dialog", "request", "message",
                                   "memory-list", "memory-search", "remember", "change-memory", "forget-memory", "reindex-memory")
        support = support or (args.command == "confirm" and args.dialog is not None)
        base_url = "http://localhost:8000" if support else os.environ.get("NIMBUS_URL", "http://nimbus:8000")
        with httpx.Client(
            base_url=base_url,
            headers={"Authorization": "Bearer " + token},
            timeout=config["tool_timeout_seconds"],
        ) as client:
            if args.command == "message" or (args.command == "confirm" and args.dialog is not None):
                if args.command == "message":
                    path = "/dialogs/" + str(args.dialog_id) + "/messages"
                    body = {"text": args.text}
                else:
                    path = "/dialogs/" + str(args.dialog) + "/confirmations"
                    body = {"proposal_id": str(args.proposal_id)}
                with client.stream("POST", path, json=body, headers={"Idempotency-Key": args.idempotency_key},
                                   timeout=config["agent_timeout_seconds"] + 20) as stream:
                    if not stream.is_success:
                        stream.read()
                        print(json.dumps(stream.json(), ensure_ascii=False))
                        return 1
                    print("Запрос " + stream.headers.get("X-Request-Id", ""), file=sys.stderr, flush=True)
                    event = None
                    for line in stream.iter_lines():
                        if line.startswith("event:"):
                            event = line[6:].strip()
                        elif line.startswith("data:"):
                            data = json.loads(line[5:])
                            if event == "delta":
                                print(data["text"], end="", flush=True)
                            elif event == "error":
                                print("\nОшибка: " + str(data.get("error")), file=sys.stderr)
                                return 1
                            elif event == "done":
                                print(flush=True)
                                return 0
                    print("\nПоток не завершен", file=sys.stderr)
                    return 1
            if args.command == "memory-list":
                response = client.get("/memory")
            elif args.command == "memory-search":
                response = client.post("/memory/search", json={"query": args.query}, timeout=30)
            elif args.command == "remember":
                response = client.post("/memory", json={"memory_key": args.memory_key, "value": args.value}, timeout=60)
            elif args.command == "change-memory":
                response = client.put("/memory/" + str(args.memory_id), json={"value": args.value}, timeout=60)
            elif args.command == "forget-memory":
                response = client.delete("/memory/" + str(args.memory_id), timeout=30)
            elif args.command == "reindex-memory":
                response = client.post("/memory/reindex", json={}, timeout=120)
            elif args.command == "new-dialog":
                response = client.post("/dialogs", json={})
            elif args.command == "dialogs":
                response = client.get("/dialogs")
            elif args.command == "dialog":
                response = client.get("/dialogs/" + str(args.dialog_id))
            elif args.command == "request":
                response = client.get("/requests/" + str(args.request_id))
            elif args.command == "search":
                response = client.post("/knowledge/search", json={"query": args.query}, timeout=30)
            elif args.command == "account":
                response = client.get("/account")
            elif args.command == "status":
                response = client.get("/services/" + quote(args.service_id, safe="") + "/status")
            elif args.command == "ticket":
                response = client.get("/tickets/" + quote(args.ticket_id, safe=""))
            elif args.command == "proposal":
                response = client.get("/proposals/" + str(args.proposal_id))
            elif args.command == "propose":
                draft = {
                    "service_id": args.service,
                    "subject": args.subject,
                    "description": args.description,
                    "priority": args.priority,
                }
                if args.replace is not None:
                    draft["replaces_proposal_id"] = str(args.replace)
                response = client.post("/proposals", json=draft)
            else:
                response = confirm_ticket(client, args.proposal_id, args.idempotency_key)
        print(json.dumps(response.json(), ensure_ascii=False, indent=2))
        return 0 if response.is_success else 1
    except (httpx.RequestError, ValueError) as error:
        print("Ошибка запроса: " + type(error).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())
