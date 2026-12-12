import asyncio
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx
import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
from fastapi.testclient import TestClient

from app import memory, store
from app.agent import agent_events, load_agent_configuration
from app.main import app
from app.settings import load_config
from nimbus.database import open_connection
from nimbus.main import app as nimbus_app
from nimbus.seed import seed_state

ROOT = Path(__file__).resolve().parents[1]


def model_text(text):
    return [{"choices": [{"delta": {"content": text}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 10, "completion_tokens": 3}}]


def model_tool(name, arguments):
    return [{"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call-" + name,
        "function": {"name": name, "arguments": json.dumps(arguments)}}]}, "finish_reason": "tool_calls"}]}]


class ModelStream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            if chunk == "fail":
                raise httpx.ReadError("lost stream")
            if chunk == "wait":
                await asyncio.sleep(2)
                continue
            yield ("data: " + json.dumps(chunk) + "\n\n").encode()
        yield b"data: [DONE]\n\n"


class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root_url = os.environ["DATABASE_URL"]
        cls.database_name = "nimbus_test_agent_" + uuid4().hex
        with psycopg.connect(cls.root_url, autocommit=True) as connection:
            connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(cls.database_name)))
        cls.addClassCleanup(cls.remove_database)
        cls.environment = patch.dict(os.environ, {
            "DATABASE_URL": make_conninfo(cls.root_url, dbname=cls.database_name),
            "NIMBUS_URL": "http://nimbus", "GEMINI_API_KEY": "fake-test-key",
            "NIMBUS_TOKEN_ALICE": "test-alice", "NIMBUS_TOKEN_ANTON": "test-anton",
            "NIMBUS_TOKEN_OLGA": "test-olga", "NIMBUS_TOKEN_BORIS": "test-boris",
        })
        cls.environment.start()
        cls.addClassCleanup(cls.environment.stop)
        cls.fixture = json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8"))
        seed_state(cls.fixture)

    @classmethod
    def remove_database(cls):
        with psycopg.connect(cls.root_url, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(cls.database_name)))

    def setUp(self):
        with open_connection() as connection:
            connection.execute("""TRUNCATE support.memory_facts, support.messages, support.requests, support.dialogs,
                nimbus.ticket_confirmations, nimbus.proposals, nimbus.tickets, nimbus.service_statuses,
                nimbus.identities, nimbus.accounts""")
        seed_state(self.fixture)
        self.client = TestClient(app)
        self.nimbus = TestClient(nimbus_app)
        self.addCleanup(self.client.close)
        self.addCleanup(self.nimbus.close)
        self.config = load_config()
        self.config["llm_requests_per_minute"] = 0
        self.completions = [model_text("Hello")]
        self.model_requests = []
        self.domain_requests = []
        self.lose_write = False
        real_async_client = httpx.AsyncClient

        async def transport(request):
            if request.url.host == "generativelanguage.googleapis.com":
                self.model_requests.append(json.loads(request.content))
                completion = self.completions.pop(0)
                if isinstance(completion, int):
                    return httpx.Response(completion)
                if isinstance(completion, httpx.Response):
                    return completion
                return httpx.Response(200, stream=ModelStream(completion))
            self.domain_requests.append(request)
            response = self.nimbus.request(request.method, request.url.path, content=request.content, headers=dict(request.headers))
            if self.lose_write and request.url.path == "/tickets" and request.method == "POST" and response.status_code == 200:
                self.lose_write = False
                raise httpx.ReadError("lost committed result", request=request)
            return httpx.Response(response.status_code, content=response.content)

        patches = [
            patch("app.agent.httpx.AsyncClient", side_effect=lambda **kwargs: real_async_client(transport=httpx.MockTransport(transport), **kwargs)),
            patch("app.main.load_config", side_effect=lambda: dict(self.config)),
            patch("app.agent.configure_tracing"), patch("app.agent.mlflow.flush_trace_async_logging"),
            patch("app.agent.mlflow.start_span"),
            patch("app.agent.memory.search_memory", return_value={"facts": []}),
        ]
        for item in patches:
            mock = item.start()
            self.addCleanup(item.stop)
            if item.attribute == "start_span":
                mock.return_value.__enter__.return_value.trace_id = "test-agent-trace"
        self.identity = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}

    def headers(self, key=None, user="alice"):
        result = {"Authorization": "Bearer test-" + user}
        if key is not None:
            result["Idempotency-Key"] = key
        return result

    def dialog(self, user="alice"):
        response = self.client.post("/dialogs", json={}, headers=self.headers(user=user))
        self.assertEqual(response.status_code, 201)
        return response.json()["dialog_id"]

    def message(self, dialog, text="Hello", key="key"):
        return self.client.post("/dialogs/" + dialog + "/messages", json={"text": text}, headers=self.headers(key))

    def events(self, response):
        return [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]

    def test_stream_history_idempotency_and_conflicting_content(self):
        dialog = self.dialog()
        response = self.message(dialog)
        events = self.events(response)
        self.assertEqual(events[-1]["state"], "completed")
        self.assertEqual(events[-1]["metrics"]["llm_calls"], 1)
        request_id = response.headers["X-Request-Id"]
        replay = self.message(dialog)
        self.assertTrue(self.events(replay)[-1]["replay"])
        self.assertEqual(replay.headers["X-Request-Id"], request_id)
        self.assertEqual(len(self.model_requests), 1)
        self.assertEqual(self.message(dialog, text="Different").status_code, 409)
        messages = self.client.get("/dialogs/" + dialog, headers=self.headers()).json()["messages"]
        self.assertEqual([row["role"] for row in messages], ["user", "assistant"])

    def test_model_uses_account_and_search_and_cites_received_version(self):
        self.completions = [model_tool("get_account", {}), model_tool("search_knowledge", {"query": "limits"}),
                            model_text("Team limit [upload_limits:v2]")]
        result = {"chunks": [{"document_id": "upload_limits", "version": 2, "title": "Limits", "text": "Team 1024 MiB"}], "trace_id": "retriever-trace"}
        with patch("app.tools.search_knowledge", return_value=result):
            events = self.events(self.message(self.dialog(), text="File limit?"))
        self.assertEqual(events[-1]["state"], "completed")
        self.assertEqual(events[-1]["metrics"]["tool_calls"], 2)
        account = json.loads(self.model_requests[1]["messages"][-1]["content"])
        self.assertEqual((account["tenant_id"], account["plan"]), ("aurora", "Team"))

    def test_model_cannot_create_ticket_without_technical_confirmation(self):
        self.completions = [model_tool("create_ticket", {"proposal_id": str(uuid4())}), model_text("Confirmation required")]
        events = self.events(self.message(self.dialog(), text="Yes"))
        self.assertEqual(events[-1]["state"], "completed")
        self.assertEqual(self.domain_requests, [])
        self.assertIn("confirmation_required", self.model_requests[1]["messages"][-1]["content"])

    def test_confirmation_retries_lost_commit_result_without_duplicate(self):
        proposal = self.nimbus.post("/proposals", headers=self.headers(), json={
            "service_id": "upload", "subject": "Slow upload", "description": "Upload is slow", "priority": "P3",
        }).json()["proposal_id"]
        self.lose_write = True
        path = "/dialogs/" + self.dialog() + "/confirmations"
        response = self.client.post(path, json={"proposal_id": proposal}, headers=self.headers("confirm-key"))
        self.assertEqual(self.events(response)[-1]["state"], "completed")
        self.assertEqual(len(self.domain_requests), 2)
        self.assertEqual(self.domain_requests[0].headers["Idempotency-Key"], self.domain_requests[1].headers["Idempotency-Key"])
        self.assertEqual(self.model_requests, [])
        replay = self.client.post(path, json={"proposal_id": proposal}, headers=self.headers("confirm-key"))
        self.assertEqual(self.events(replay)[-1]["state"], "completed")
        self.assertEqual(len(self.domain_requests), 2)
        with open_connection() as connection:
            self.assertEqual(connection.execute("SELECT count(*) AS total FROM nimbus.tickets").fetchone()["total"], 4)

    def test_dialog_and_request_are_private_even_for_operator(self):
        dialog = self.dialog()
        request_id = self.message(dialog).headers["X-Request-Id"]
        for user in ("anton", "olga", "boris"):
            self.assertEqual(self.client.get("/dialogs/" + dialog, headers=self.headers(user=user)).status_code, 404)
            self.assertEqual(self.client.get("/requests/" + request_id, headers=self.headers(user=user)).status_code, 404)
        response = self.client.post("/dialogs", json={"tenant_id": "borealis"}, headers=self.headers())
        self.assertEqual(response.status_code, 422)

    def test_busy_dialog_capacity_and_stale_request_recovery(self):
        configuration = load_agent_configuration(self.config)
        dialog = self.dialog()
        first, _ = store.begin_request(dialog, self.identity, "busy", "message", "Hello", None, configuration)
        self.assertEqual(self.message(dialog, key="another").status_code, 409)
        for number in range(3):
            store.begin_request(self.dialog(), self.identity, "busy-" + str(number), "message", "Hello", None, configuration)
        self.assertEqual(self.message(self.dialog(), key="overload").status_code, 429)
        with open_connection() as connection:
            connection.execute("UPDATE support.requests SET lease_until=now()-interval '1 second' WHERE request_id=%s", (first["request_id"],))
        self.assertEqual(self.events(self.message(dialog, key="recovered"))[-1]["state"], "completed")
        self.assertEqual(store.get_request(first["request_id"], self.identity)["error_code"], "interrupted")

    def test_stream_failure_after_text_is_not_retried_or_committed(self):
        self.completions = [[model_text("Partial")[0], "fail"]]
        dialog = self.dialog()
        response = self.message(dialog)
        events = self.events(response)
        self.assertEqual(events[-1]["state"], "failed")
        self.assertEqual(len(self.model_requests), 1)
        self.assertIn("Partial", response.text)
        self.assertEqual(self.client.get("/dialogs/" + dialog, headers=self.headers()).json()["messages"], [])
        self.assertEqual(self.events(self.message(dialog))[-1]["state"], "failed")
        self.assertEqual(len(self.model_requests), 1)

    def test_model_rate_limit_is_retried_before_text_with_call_budget(self):
        self.completions = [429, model_text("Hello")]
        response = self.message(self.dialog())
        events = self.events(response)
        self.assertEqual(events[-1]["state"], "completed")
        self.assertEqual(events[-1]["metrics"]["llm_calls"], 2)

    def test_deadline_stops_generation_and_keeps_history_incomplete(self):
        self.config["agent_timeout_seconds"] = 0.3
        self.completions = [["wait"]]
        dialog = self.dialog()
        events = self.events(self.message(dialog))
        self.assertEqual(events[-1]["error"], "deadline_exceeded")
        self.assertIsNone(events[-1]["metrics"]["reference_cost_usd"])
        self.assertEqual(self.client.get("/dialogs/" + dialog, headers=self.headers()).json()["messages"], [])

    def test_closing_generator_cancels_request_without_completed_message(self):
        configuration = load_agent_configuration(self.config)
        dialog = self.dialog()
        row, _ = store.begin_request(dialog, self.identity, "close", "message", "Hello", None, configuration)

        class Connected:
            async def is_disconnected(self):
                return False

        async def close_stream():
            events = agent_events(Connected(), row, self.identity, "Bearer test-alice", configuration, time.monotonic())
            await events.__anext__()
            await events.__anext__()
            await events.aclose()

        asyncio.run(close_stream())
        self.assertEqual(store.get_request(row["request_id"], self.identity)["state"], "cancelled")
        self.assertEqual(store.dialog_messages(dialog, self.identity), [])

    def test_unknown_tool_invalid_schema_and_repeated_call_limit(self):
        self.completions = [model_tool("shell", {}), model_tool("get_account", {"tenant_id": "borealis"}),
                            model_tool("get_service_status", {"service_id": "not-in-fixtures"}), model_text("Denied")]
        response = self.message(self.dialog())
        self.assertEqual(self.events(response)[-1]["state"], "completed")
        self.assertEqual(self.domain_requests, [])
        self.completions = [model_tool("get_account", {}) for _ in range(3)]
        response = self.message(self.dialog(), key="repeat")
        self.assertEqual(self.events(response)[-1]["error"], "repeated_tool_limit")
        self.assertEqual(len(self.domain_requests), 2)

    def test_fragmented_tool_arguments_are_assembled(self):
        self.completions = [[
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "fragmented", "function": {"name": "get_account", "arguments": "{"}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]}, "finish_reason": "tool_calls"}]},
        ], model_text("Account received")]
        events = self.events(self.message(self.dialog()))
        self.assertEqual(events[-1]["state"], "completed")
        self.assertEqual(len(self.domain_requests), 1)

    def test_gemini_tool_calls_preserve_signature_without_stream_indices(self):
        signature = {"google": {"thought_signature": "test-opaque-signature"}}
        calls = [
            {"id": "account-first", "type": "function", "extra_content": signature,
             "function": {"name": "get_account", "arguments": "{}"}},
            {"id": "account-second", "type": "function",
             "function": {"name": "get_account", "arguments": "{}"}},
        ]
        self.completions = [[{"choices": [{"delta": {"tool_calls": calls}, "finish_reason": "stop"}]}],
                            model_text("Account received")]
        events = self.events(self.message(self.dialog()))
        self.assertEqual(events[-1]["state"], "completed")
        self.assertEqual(len(self.domain_requests), 2)
        sent = [message for message in self.model_requests[-1]["messages"] if message.get("tool_calls")][0]
        self.assertEqual(sent["tool_calls"], calls)
        self.assertEqual(self.model_requests[0]["max_tokens"], self.config["llm_max_output_tokens"])
        system = [message for message in self.model_requests[0]["messages"] if message["role"] == "system"]
        self.assertEqual(len(system), 1)
        self.assertIn("Доверенная идентичность: ", system[0]["content"])
        self.assertIn("Подтверждай утверждения ссылками", system[0]["content"])

    def test_model_rate_wait_stops_before_request_deadline(self):
        self.config["llm_requests_per_minute"] = 1
        self.completions = [model_tool("get_account", {}), model_text("Account received")]
        with patch("app.llm._next_requests", {}):
            started = time.monotonic()
            events = self.events(self.message(self.dialog()))
        self.assertEqual(events[-1]["error"], "model_rate_wait_deadline")
        self.assertEqual(len(self.model_requests), 1)
        self.assertLess(time.monotonic() - started, 5)

    def test_input_llm_and_tool_budgets_stop_before_extra_call(self):
        for field, value, code in (("agent_max_input_bytes", 10, "input_budget_exceeded"),
                                   ("agent_max_llm_calls", 1, "llm_budget_exceeded"),
                                   ("agent_max_tool_calls", 1, "tool_budget_exceeded")):
            with self.subTest(field=field):
                self.config = load_config()
                self.config["llm_requests_per_minute"] = 0
                self.config[field] = value
                self.completions = [model_tool("get_account", {}), model_tool("get_account", {})]
                events = self.events(self.message(self.dialog(), key=field))
                self.assertEqual(events[-1]["error"], code)
        self.assertEqual(len(self.domain_requests), 2)

    def test_retry_after_beyond_deadline_does_not_wait(self):
        self.completions = [httpx.Response(429, headers={"Retry-After": "999"})]
        started = time.monotonic()
        events = self.events(self.message(self.dialog()))
        self.assertEqual(events[-1]["error"], "model_rate_limited")
        self.assertEqual(len(self.model_requests), 1)
        self.assertLess(time.monotonic() - started, 5)

    def test_citation_not_received_from_search_is_not_committed(self):
        self.completions = [model_text("Limit [unknown_source:v9]")]
        dialog = self.dialog()
        events = self.events(self.message(dialog))
        self.assertEqual(events[-1]["error"], "invalid_citation")
        self.assertEqual(store.dialog_messages(dialog, self.identity), [])

    def test_memory_is_used_in_another_dialog_and_deleted_fact_is_removed_from_context(self):
        with patch("app.memory.sync_saved_fact", side_effect=lambda row, config: row):
            fact = memory.save_fact(self.identity, "client_os", "Linux-client-marker", self.config)
        candidate = {"memory_id": str(fact["memory_id"]), "version": fact["version"], "score": 1.0}
        dialog = self.dialog()
        with patch("app.agent.memory.search_memory", return_value={"facts": [candidate]}):
            self.completions = [model_text("Linux-client-marker")]
            self.assertEqual(self.events(self.message(dialog, text="My OS?"))[-1]["state"], "completed")
            self.assertIn("Linux-client-marker", json.dumps(self.model_requests[-1]))
            self.completions = [model_text("Linux-client-marker")]
            self.assertEqual(self.events(self.message(self.dialog(), text="My OS?", key="other-dialog"))[-1]["state"], "completed")
            self.assertIn("Linux-client-marker", json.dumps(self.model_requests[-1]))
            with patch("app.memory.sync_saved_fact", side_effect=lambda row, config: row):
                memory.delete_fact(self.identity, fact["memory_id"], self.config)
            self.completions = [model_text("No saved OS")]
            self.assertEqual(self.events(self.message(dialog, text="My OS?", key="after-delete"))[-1]["state"], "completed")
        self.assertNotIn("Linux-client-marker", json.dumps(self.model_requests[-1]))
        self.assertEqual(len(store.dialog_messages(dialog, self.identity)), 4)


if __name__ == "__main__":
    unittest.main()
