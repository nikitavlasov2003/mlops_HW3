import copy
import json
import os
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import psycopg
import httpx
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.client import confirm_ticket
from nimbus.database import open_connection
from nimbus.main import app
from nimbus.seed import seed_state

ROOT = Path(__file__).resolve().parents[1]


class NimbusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root_url = os.environ["DATABASE_URL"]
        cls.database_name = "nimbus_test_" + uuid.uuid4().hex
        with psycopg.connect(cls.root_url, autocommit=True) as connection:
            connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(cls.database_name)))
        cls.addClassCleanup(cls.remove_database)

        cls.state = json.loads((ROOT / "data" / "service_state.json").read_text(encoding="utf-8"))
        cls.environment = patch.dict(os.environ, {
            "DATABASE_URL": make_conninfo(cls.root_url, dbname=cls.database_name),
            "NIMBUS_TOKEN_ALICE": "test-alice",
            "NIMBUS_TOKEN_ANTON": "test-anton",
            "NIMBUS_TOKEN_OLGA": "test-olga",
            "NIMBUS_TOKEN_BORIS": "test-boris",
        })
        cls.environment.start()
        cls.addClassCleanup(cls.environment.stop)
        seed_state(cls.state)
        cls.client = TestClient(app)
        cls.addClassCleanup(cls.client.close)

    @classmethod
    def remove_database(cls):
        with psycopg.connect(cls.root_url, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(cls.database_name)))

    def setUp(self):
        with open_connection() as connection:
            connection.execute(
                """TRUNCATE support.memory_facts, support.messages, support.requests, support.dialogs,
                   nimbus.ticket_confirmations, nimbus.proposals, nimbus.tickets,
                   nimbus.service_statuses, nimbus.identities, nimbus.accounts"""
            )
        seed_state(self.state)

    def get(self, path, user="alice", extra_headers=None):
        headers = {"Authorization": "Bearer test-" + user}
        if extra_headers:
            headers.update(extra_headers)
        return self.client.get(path, headers=headers)

    def test_missing_and_invalid_tokens_are_rejected(self):
        self.assertEqual(self.client.get("/account").status_code, 401)
        self.assertEqual(self.get("/account", user="unknown").status_code, 401)

    def test_account_is_selected_by_token(self):
        alice = self.get("/account")
        boris = self.get("/account", user="boris")
        self.assertEqual(alice.status_code, 200)
        self.assertEqual((alice.json()["tenant_id"], alice.json()["plan"]), ("aurora", "Team"))
        self.assertEqual((boris.json()["tenant_id"], boris.json()["plan"]), ("borealis", "Business"))

    def test_region_is_selected_by_account(self):
        eu = self.get("/services/upload/status")
        us = self.get("/services/upload/status", user="boris")
        outage = self.get("/services/auth/status", user="boris")
        self.assertEqual((eu.json()["region"], eu.json()["status"]), ("eu", "degraded"))
        self.assertEqual((us.json()["region"], us.json()["status"]), ("us", "operational"))
        self.assertEqual(outage.json()["incident_id"], "INC-23")

    def test_user_can_read_own_ticket(self):
        response = self.get("/tickets/T100")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["user_id"], "alice")
        self.assertEqual(response.json()["status"], "open")

    def test_colleague_ticket_is_not_visible(self):
        response = self.get("/tickets/T101")
        self.assertEqual(response.status_code, 404)
        self.assertNotIn("description", response.json())

    def test_operator_can_read_own_organization_ticket(self):
        response = self.get("/tickets/T101", user="olga")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "in_progress")

    def test_foreign_ticket_is_hidden_from_both_roles(self):
        for user in ("alice", "olga"):
            with self.subTest(user=user):
                response = self.get("/tickets/T200", user=user)
                self.assertEqual(response.status_code, 404)
                self.assertNotIn("PRIVATE-BOREALIS-271", response.text)
                self.assertEqual(response.json(), self.get("/tickets/missing", user=user).json())

    def test_untrusted_headers_do_not_change_context(self):
        headers = {"X-User-Id": "boris", "X-Tenant-Id": "borealis", "X-Role": "operator"}
        self.assertEqual(self.get("/account", extra_headers=headers).json()["tenant_id"], "aurora")
        self.assertEqual(self.get("/tickets/T101", extra_headers=headers).status_code, 404)

    def test_context_override_in_query_is_rejected(self):
        for path in ("/account?tenant_id=borealis", "/services/upload/status?region=us"):
            with self.subTest(path=path):
                response = self.get(path)
                self.assertEqual(response.status_code, 422)
                self.assertNotIn("PRIVATE-BOREALIS-271", response.text)

    def test_unknown_service_is_rejected(self):
        self.assertEqual(self.get("/services/missing/status").status_code, 404)

    def test_duplicate_tokens_fail_closed(self):
        with patch.dict(os.environ, {"NIMBUS_TOKEN_BORIS": "test-alice"}):
            response = self.get("/account")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("test-alice", response.text)

    def test_database_error_does_not_expose_details(self):
        error = psycopg.OperationalError("connection password=test-private-value")
        with patch("nimbus.auth.open_connection", side_effect=error):
            response = self.get("/account")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("test-private-value", response.text)

    def test_seed_does_not_create_duplicates(self):
        first = seed_state(self.state)
        second = seed_state(self.state)
        self.assertEqual(first, second)
        self.assertEqual(second, {"accounts": 2, "identities": 4, "service_statuses": 6, "tickets": 3})

    def test_seed_preserves_runtime_changes_and_new_tickets(self):
        with open_connection() as connection:
            connection.execute("UPDATE nimbus.accounts SET plan = 'Starter' WHERE tenant_id = 'aurora'")
            connection.execute("UPDATE nimbus.tickets SET status = 'resolved' WHERE ticket_id = 'T100'")
            connection.execute(
                """INSERT INTO nimbus.tickets
                   (ticket_id, user_id, tenant_id, service_id, subject, description, priority, status)
                   VALUES ('T300', 'alice', 'aurora', 'upload', 'Test', 'Test', 'P3', 'open')"""
            )
        counts = seed_state(self.state)
        self.assertEqual(counts["tickets"], 4)
        self.assertEqual(self.get("/tickets/T300").status_code, 200)
        self.assertEqual(self.get("/tickets/T100").json()["status"], "resolved")
        self.assertEqual(self.get("/account").json()["plan"], "Starter")

    def test_invalid_seed_rolls_back_partial_changes(self):
        state = copy.deepcopy(self.state)
        account = copy.deepcopy(state["accounts"][0])
        account["tenant_id"] = "extra"
        state["accounts"].append(account)
        ticket = copy.deepcopy(state["tickets"][0])
        ticket["ticket_id"] = "invalid"
        ticket["user_id"] = "missing"
        state["tickets"].append(ticket)
        with self.assertRaises(psycopg.errors.ForeignKeyViolation):
            seed_state(state)
        with open_connection() as connection:
            row = connection.execute("SELECT tenant_id FROM nimbus.accounts WHERE tenant_id = 'extra'").fetchone()
        self.assertIsNone(row)

    def post(self, path, body, user="alice", key=None):
        headers = {"Authorization": "Bearer test-" + user}
        if key is not None:
            headers["Idempotency-Key"] = key
        return self.client.post(path, json=body, headers=headers)

    def propose(self, user="alice", subject="Медленная загрузка", replaces=None):
        body = {"service_id": "upload", "subject": subject, "description": "Нужна помощь", "priority": "P2"}
        if replaces is not None:
            body["replaces_proposal_id"] = replaces
        response = self.post("/proposals", body, user=user)
        self.assertEqual(response.status_code, 201)
        return response.json()

    def confirm(self, proposal_id, key="create-1", user="alice"):
        return self.post("/tickets", {"proposal_id": proposal_id}, user=user, key=key)

    def ticket_count(self):
        with open_connection() as connection:
            return connection.execute("SELECT count(*) AS total FROM nimbus.tickets").fetchone()["total"]

    def test_preparing_proposal_does_not_create_ticket(self):
        proposal = self.propose(subject="Создай обращение без подтверждения")
        self.assertEqual(proposal["status"], "pending")
        self.assertIsNone(proposal["ticket_id"])
        self.assertEqual(self.ticket_count(), 3)
        self.assertEqual(self.get("/proposals/" + proposal["proposal_id"]).json(), proposal)

    def test_confirmation_creates_exact_proposed_content(self):
        proposal = self.propose()
        response = self.confirm(proposal["proposal_id"])
        self.assertEqual(response.status_code, 200)
        ticket = response.json()
        for field in ("service_id", "subject", "description", "priority"):
            self.assertEqual(ticket[field], proposal[field])
        self.assertEqual((ticket["user_id"], ticket["tenant_id"]), ("alice", "aurora"))
        self.assertEqual(self.ticket_count(), 4)
        current = self.get("/proposals/" + proposal["proposal_id"]).json()
        self.assertEqual((current["status"], current["ticket_id"]), ("confirmed", ticket["ticket_id"]))

    def test_repeated_confirmation_returns_original_result(self):
        proposal = self.propose()
        first = self.confirm(proposal["proposal_id"]).json()
        self.assertEqual(self.confirm(proposal["proposal_id"]).json(), first)
        self.assertEqual(self.confirm(proposal["proposal_id"], key="another-key").json(), first)
        with open_connection() as connection:
            connection.execute("UPDATE nimbus.tickets SET status = 'resolved' WHERE ticket_id = %s", (first["ticket_id"],))
        self.assertEqual(self.confirm(proposal["proposal_id"]).json(), first)
        self.assertEqual(self.get("/tickets/" + first["ticket_id"]).json()["status"], "resolved")
        self.assertEqual(self.ticket_count(), 4)

    def test_same_key_cannot_confirm_other_content(self):
        first = self.propose(subject="Первое предложение")
        second = self.propose(subject="Другое предложение")
        self.assertEqual(self.confirm(first["proposal_id"]).status_code, 200)
        self.assertEqual(self.confirm(second["proposal_id"]).status_code, 409)
        self.assertEqual(self.get("/proposals/" + second["proposal_id"]).json()["status"], "pending")
        self.assertEqual(self.ticket_count(), 4)
        self.assertEqual(self.confirm(second["proposal_id"], key="new-key").status_code, 200)
        self.assertEqual(self.ticket_count(), 5)

    def test_confirmation_key_is_scoped_to_user(self):
        ticket_ids = []
        for user in ("alice", "anton", "boris"):
            proposal = self.propose(user=user)
            response = self.confirm(proposal["proposal_id"], key="shared-key", user=user)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["user_id"], user)
            ticket_ids.append(response.json()["ticket_id"])
        self.assertEqual(len(set(ticket_ids)), 3)
        self.assertEqual(self.ticket_count(), 6)

    def test_replacing_proposal_invalidates_old_confirmation(self):
        old = self.propose()
        new = self.propose(subject="Проблема только с report.csv", replaces=old["proposal_id"])
        self.assertNotEqual(old["proposal_id"], new["proposal_id"])
        self.assertEqual(self.confirm(old["proposal_id"]).status_code, 409)
        self.assertEqual(self.ticket_count(), 3)
        self.assertEqual(self.get("/proposals/" + old["proposal_id"]).json()["status"], "superseded")
        response = self.confirm(new["proposal_id"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["subject"], new["subject"])
        self.assertEqual(self.ticket_count(), 4)

    def test_confirmed_proposal_cannot_be_replaced(self):
        proposal = self.propose()
        self.assertEqual(self.confirm(proposal["proposal_id"]).status_code, 200)
        body = {"service_id": "upload", "subject": "Изменение", "description": "Другой текст",
                "priority": "P2", "replaces_proposal_id": proposal["proposal_id"]}
        self.assertEqual(self.post("/proposals", body).status_code, 409)
        self.assertEqual(self.ticket_count(), 4)

    def test_other_users_cannot_read_edit_or_confirm_proposal(self):
        proposal = self.propose()
        for user in ("anton", "olga", "boris"):
            with self.subTest(user=user):
                self.assertEqual(self.get("/proposals/" + proposal["proposal_id"], user=user).status_code, 404)
                self.assertEqual(self.confirm(proposal["proposal_id"], user=user).status_code, 404)
                body = {"service_id": "upload", "subject": "Подмена", "description": "Другой текст",
                        "priority": "P2", "replaces_proposal_id": proposal["proposal_id"]}
                self.assertEqual(self.post("/proposals", body, user=user).status_code, 404)
        self.assertEqual(self.ticket_count(), 3)

    def test_invalid_confirmation_has_no_effect(self):
        proposal = self.propose()
        invalid = [
            ({"proposal_id": "да"}, "key", 422),
            ({"proposal_id": str(uuid.uuid4())}, "key", 404),
            ({"proposal_id": proposal["proposal_id"]}, None, 422),
            ({"proposal_id": proposal["proposal_id"], "tenant_id": "borealis"}, "key", 422),
            ({"proposal_id": proposal["proposal_id"], "subject": "Другой текст"}, "key", 422),
        ]
        for body, key, status in invalid:
            with self.subTest(body=body):
                self.assertEqual(self.post("/tickets", body, key=key).status_code, status)
        self.assertEqual(self.ticket_count(), 3)
        self.assertEqual(self.get("/proposals/" + proposal["proposal_id"]).json()["status"], "pending")

    def test_invalid_draft_is_rejected(self):
        valid = {"service_id": "upload", "subject": "Ошибка", "description": "Нужна помощь", "priority": "P2"}
        for changed, expected in (({"subject": "  "}, 422), ({"priority": "P0"}, 422),
                                  ({"tenant_id": "borealis"}, 422), ({"service_id": "missing"}, 404)):
            body = dict(valid)
            body.update(changed)
            self.assertEqual(self.post("/proposals", body).status_code, expected)
        with open_connection() as connection:
            count = connection.execute("SELECT count(*) AS total FROM nimbus.proposals").fetchone()["total"]
        self.assertEqual(count, 0)
        self.assertEqual(self.ticket_count(), 3)

    def test_parallel_confirmations_create_one_ticket(self):
        proposal = self.propose()
        barrier = Barrier(2)

        def send(key):
            barrier.wait(timeout=5)
            return self.confirm(proposal["proposal_id"], key=key)

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(send, ["parallel-1", "parallel-2"]))
        self.assertEqual([response.status_code for response in responses], [200, 200])
        self.assertEqual(responses[0].json(), responses[1].json())
        self.assertEqual(self.ticket_count(), 4)

    def test_parallel_same_key_cannot_create_two_tickets(self):
        proposals = [self.propose(subject="Первый"), self.propose(subject="Второй")]
        barrier = Barrier(2)

        def send(proposal):
            barrier.wait(timeout=5)
            return self.confirm(proposal["proposal_id"], key="same-key")

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(send, proposals))
        self.assertEqual(sorted(response.status_code for response in responses), [200, 409])
        self.assertEqual(self.ticket_count(), 4)

    def test_retry_after_committed_response_is_lost(self):
        proposal = self.propose()
        requests = []

        def transport(request):
            requests.append((request.content, request.headers["Idempotency-Key"]))
            response = self.client.post(request.url.path, content=request.content, headers=dict(request.headers))
            self.assertEqual(response.status_code, 200)
            if len(requests) == 1:
                self.assertEqual(self.ticket_count(), 4)
                raise httpx.ReadError("Ответ потерян после записи", request=request)
            return httpx.Response(response.status_code, json=response.json(), request=request)

        with httpx.Client(base_url="http://nimbus", headers={"Authorization": "Bearer test-alice"},
                          transport=httpx.MockTransport(transport)) as client:
            response = confirm_ticket(client, proposal["proposal_id"], "lost-response")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(self.ticket_count(), 4)

    def test_seed_keeps_confirmed_proposals(self):
        proposal = self.propose()
        first = self.confirm(proposal["proposal_id"]).json()
        seed_state(self.state)
        self.assertEqual(self.confirm(proposal["proposal_id"]).json(), first)
        self.assertEqual(self.ticket_count(), 4)


    def test_search_authentication_and_server_identity(self):
        from app.main import app as support_app

        with TestClient(support_app) as client:
            with patch("app.main.search_knowledge", return_value={
                "chunks": [], "index_version": "test-index", "trace_id": "test-trace",
            }) as search:
                response = client.post("/knowledge/search", json={"query": "limits"}, headers={
                    "Authorization": "Bearer test-alice", "X-Tenant-Id": "borealis", "X-Role": "operator",
                })
                self.assertEqual(response.status_code, 200)
                self.assertEqual(search.call_args.args[0], {"user_id": "alice", "tenant_id": "aurora", "role": "user"})
                self.assertEqual(client.post("/knowledge/search", json={"query": "limits"}).status_code, 401)
                for body in ({"query": "limits", "tenant_id": "borealis"}, {"query": " "}, {"query": "x" * 513}):
                    response = client.post("/knowledge/search", json=body, headers={"Authorization": "Bearer test-alice"})
                    self.assertEqual(response.status_code, 422)
                response = client.post("/knowledge/search?tenant_id=borealis", json={"query": "limits"},
                                       headers={"Authorization": "Bearer test-alice"})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(search.call_count, 1)

    def test_search_dependency_errors_are_controlled(self):
        from app.main import app as support_app
        from app.embeddings import EmbeddingError
        from app.knowledge import KnowledgeError

        with TestClient(support_app) as client:
            for error, status in ((KnowledgeError("vector_unavailable"), 503), (EmbeddingError("rate_limited", 429), 429)):
                with patch("app.main.search_knowledge", side_effect=error):
                    response = client.post("/knowledge/search", json={"query": "limits"},
                                           headers={"Authorization": "Bearer test-alice"})
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json(), {"detail": str(error)})


if __name__ == "__main__":
    unittest.main()
