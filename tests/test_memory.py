import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx
import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
from fastapi.testclient import TestClient

from app import memory
from app.embeddings import EmbeddingError
from app.knowledge import KnowledgeError, vector_request
from app.main import app
from app.settings import load_config
from nimbus.database import open_connection
from nimbus.seed import seed_state


class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root_url = os.environ["DATABASE_URL"]
        cls.database_name = "nimbus_test_memory_" + uuid4().hex
        with psycopg.connect(cls.root_url, autocommit=True) as connection:
            connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(cls.database_name)))
        cls.addClassCleanup(cls.remove_database)
        environment = patch.dict(os.environ, {
            "DATABASE_URL": make_conninfo(cls.root_url, dbname=cls.database_name),
            "NIMBUS_TOKEN_ALICE": "test-alice", "NIMBUS_TOKEN_BORIS": "test-boris",
            "NIMBUS_TOKEN_OLGA": "test-olga", "NIMBUS_TOKEN_ANTON": "test-anton",
        })
        environment.start()
        cls.addClassCleanup(environment.stop)
        root = Path(__file__).resolve().parents[1]
        seed_state(json.loads((root / "data/service_state.json").read_text(encoding="utf-8")))

    @classmethod
    def remove_database(cls):
        with psycopg.connect(cls.root_url, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(cls.database_name)))

    def setUp(self):
        with open_connection() as connection:
            connection.execute("TRUNCATE support.memory_facts")
        self.config = load_config()
        self.config["memory_collection"] = "memory_test_" + uuid4().hex
        self.path = "/collections/" + self.config["memory_collection"]
        self.vector = httpx.Client(base_url=os.environ["QDRANT_URL"], timeout=5)
        self.addCleanup(self.vector.close)
        self.addCleanup(lambda: self.vector.delete(self.path))
        embedding = patch("app.memory.embed_text", return_value={
            "vector": [1.0] + [0.0] * 767, "input_tokens": None, "usage_source": "not_returned",
        })
        self.embedding = embedding.start()
        self.addCleanup(embedding.stop)
        configuration = patch("app.memory.load_config", return_value=self.config)
        configuration.start()
        self.addCleanup(configuration.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.alice = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
        self.boris = {"user_id": "boris", "tenant_id": "borealis", "role": "user"}

    def headers(self, user="alice"):
        return {"Authorization": "Bearer test-" + user}

    def search(self, identity=None):
        return memory.retrieve_memory(self.vector, identity or self.alice, "My preferences", self.config)

    def test_explicit_operations_stable_id_versions_and_owner_access(self):
        saved = self.client.post("/memory", json={"memory_key": "client_os", "value": "Linux"}, headers=self.headers())
        self.assertEqual(saved.status_code, 200)
        fact = saved.json()
        self.assertEqual(fact["index_status"], "ready")
        repeated = self.client.post("/memory", json={"memory_key": "client_os", "value": "Windows"}, headers=self.headers()).json()
        self.assertEqual(repeated["memory_id"], fact["memory_id"])
        self.assertEqual(repeated["version"], 2)
        path = "/memory/" + fact["memory_id"]
        for user in ("boris", "anton", "olga"):
            self.assertEqual(self.client.get("/memory", headers=self.headers(user)).json(), [])
            self.assertEqual(self.client.put(path, json={"value": "stolen"}, headers=self.headers(user)).status_code, 404)
            self.assertEqual(self.client.delete(path, headers=self.headers(user)).status_code, 404)
        changed = self.client.put(path, json={"value": "macOS"}, headers=self.headers()).json()
        self.assertEqual(changed["version"], 3)
        self.assertEqual(self.search()["facts"][0]["value"], "macOS")
        deleted = self.client.delete(path, headers=self.headers()).json()
        self.assertEqual((deleted["version"], deleted["deleted"], deleted["value"]), (4, True, ""))
        self.assertEqual(self.client.delete(path, headers=self.headers()).json()["version"], 4)
        self.assertEqual(self.search()["facts"], [])
        self.assertEqual(self.client.post("/memory", json={"memory_key": "x", "value": "x", "user_id": "boris"}, headers=self.headers()).status_code, 422)
        self.assertEqual(self.client.post("/memory", json={"memory_key": "x", "value": "x" * 513}, headers=self.headers()).status_code, 422)

    def test_stale_index_cannot_return_changed_or_deleted_facts_and_rebuild_recovers(self):
        fact = memory.save_fact(self.alice, "client_os", "Linux", self.config)
        memory.save_fact(self.alice, "answer_style", "Short instructions", self.config)
        with patch("app.memory.sync_saved_fact", side_effect=lambda row, config: row):
            memory.update_fact(self.alice, fact["memory_id"], "macOS", self.config)
        stale = self.search()
        self.assertNotIn("Linux", json.dumps(stale))
        self.assertIn(str(fact["memory_id"]), [row["memory_id"] for row in stale["discarded"]])
        memory.rebuild_index(self.alice, self.config)
        self.assertIn("macOS", [row["value"] for row in self.search()["facts"]])
        with patch("app.memory.sync_saved_fact", side_effect=lambda row, config: row):
            memory.delete_fact(self.alice, fact["memory_id"], self.config)
        stale = self.search()
        self.assertNotIn("macOS", json.dumps(stale))
        self.assertIn(str(fact["memory_id"]), [row["memory_id"] for row in stale["discarded"]])
        self.vector.delete(self.path).raise_for_status()
        rebuilt = memory.rebuild_index(self.alice, self.config)
        self.assertEqual((rebuilt["facts"], rebuilt["deleted"]), (1, 1))
        self.assertEqual([row["value"] for row in self.search()["facts"]], ["Short instructions"])
        self.embedding.reset_mock()
        self.assertEqual(memory.rebuild_index(self.alice, self.config)["embedded"], 0)
        self.embedding.assert_not_called()

    def test_vector_filters_and_postgres_check_both_protect_foreign_memory(self):
        memory.save_fact(self.alice, "own", "Own preference", self.config)
        foreign = memory.save_fact(self.boris, "private_note", "PRIVATE-BORIS-852", self.config)
        self.assertEqual([row["value"] for row in self.search()["facts"]], ["Own preference"])
        forged = memory.point_payload(foreign, self.config)
        forged.update(user_id="alice", tenant_id="aurora")
        vector_request(self.vector, "POST", self.path + "/points/payload?wait=true", {
            "points": [str(foreign["memory_id"])], "payload": forged,
        })
        result = self.search()
        self.assertNotIn("PRIVATE-BORIS-852", json.dumps(result))
        self.assertIn(str(foreign["memory_id"]), [row["memory_id"] for row in result["discarded"]])

    def test_failed_index_write_preserves_fact_and_can_be_repaired(self):
        self.embedding.side_effect = EmbeddingError("rate_limited")
        response = self.client.post("/memory", json={"memory_key": "client_os", "value": "Linux"}, headers=self.headers())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["index_status"], "pending")
        self.assertEqual(memory.list_facts(self.alice)[0]["value"], "Linux")
        self.embedding.side_effect = None
        repaired = self.client.post("/memory/reindex", json={}, headers=self.headers())
        self.assertEqual(repaired.status_code, 200)
        self.assertEqual(self.search()["facts"][0]["value"], "Linux")

    def test_context_budget_and_missing_index_are_controlled(self):
        memory.save_fact(self.alice, "client_os", "Linux", self.config)
        self.config["memory_context_characters"] = 1
        self.assertEqual(self.search()["facts"], [])
        self.vector.delete(self.path).raise_for_status()
        with self.assertRaises(KnowledgeError) as raised:
            self.search()
        self.assertEqual(str(raised.exception), "memory_index_not_ready")


if __name__ == "__main__":
    unittest.main()
