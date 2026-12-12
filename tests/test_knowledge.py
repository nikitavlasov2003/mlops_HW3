import copy
import json
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx

from app.knowledge import (
    KnowledgeError, access_filter, index_documents, is_accessible, load_documents,
    prepare_index, retrieve_chunks, search_knowledge, split_text, vector_request,
)
from app.settings import load_config


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config["knowledge_collection"] = "knowledge_test_" + uuid4().hex
        self.config["knowledge_top_k"] = 100
        self.config["knowledge_context_characters"] = 100000
        self.documents = load_documents()
        self.path = "/collections/" + self.config["knowledge_collection"]
        self.client = httpx.Client(base_url=os.environ["QDRANT_URL"], timeout=5)
        self.addCleanup(self.client.close)
        self.addCleanup(self.remove_collection)
        self.embedding = patch("app.knowledge.embed_text", side_effect=self.fake_embedding)
        self.mock_embedding = self.embedding.start()
        self.addCleanup(self.embedding.stop)
        self.trace = patch("app.knowledge.mlflow.start_span")
        self.mock_trace = self.trace.start()
        self.addCleanup(self.trace.stop)
        self.mock_trace.return_value.__enter__.return_value.trace_id = "test-trace"
        for name in ("configure_tracing", "mlflow.flush_trace_async_logging"):
            mock = patch("app.knowledge." + name)
            mock.start()
            self.addCleanup(mock.stop)

    def remove_collection(self):
        response = self.client.delete(self.path)
        if response.status_code not in (200, 404):
            response.raise_for_status()

    def fake_embedding(self, client, text, task_type, config):
        return {"vector": [1.0] + [0.0] * (config["embedding_dimensions"] - 1),
                "input_tokens": None, "usage_source": "not_reported"}

    def identity(self, role="user", tenant="aurora"):
        return {"user_id": "test-user", "tenant_id": tenant, "role": role}

    def test_chunks_preserve_offsets_overlap_and_unicode_limit(self):
        text = "😀" * 1200
        chunks = split_text(text, 512, 64)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[-1]["end"], len(text))
        for chunk in chunks:
            self.assertEqual(chunk["text"], text[chunk["start"]:chunk["end"]])
            self.assertLessEqual(len(chunk["text"].encode("utf-8")), self.config["embedding_max_input_bytes"])
        self.assertEqual(chunks[0]["text"][-64:], chunks[1]["text"][:64])
        with self.assertRaises(ValueError):
            split_text(text, 64, 64)

    def test_repeated_indexing_reuses_embeddings_without_duplicates(self):
        first = index_documents(self.documents, self.config)
        calls = self.mock_embedding.call_count
        second = index_documents(self.documents, self.config)
        self.assertEqual(first["chunks"], 22)
        self.assertEqual(first["embedded"], 22)
        self.assertEqual(second["embedded"], 0)
        self.assertEqual(second["reused"], 22)
        self.assertEqual(self.mock_embedding.call_count, calls)
        count = vector_request(self.client, "POST", self.path + "/points/count", {"exact": True})
        self.assertEqual(count["count"], 22)

    def test_qdrant_filters_access_before_returning_text(self):
        result = index_documents(self.documents, self.config)
        for role, tenant, expected_count in (("user", "aurora", 20), ("operator", "aurora", 21),
                                             ("user", "borealis", 20), ("operator", "borealis", 20)):
            with self.subTest(role=role, tenant=tenant):
                identity = self.identity(role, tenant)
                rows = vector_request(self.client, "POST", self.path + "/points/query", {
                    "query": [1.0] + [0.0] * 767, "limit": 100, "with_payload": True,
                    "filter": access_filter(identity, result["index_version"]),
                })["points"]
                self.assertEqual(len(rows), expected_count)
                for row in rows:
                    self.assertTrue(is_accessible(row["payload"], identity))
                    self.assertEqual(row["payload"]["status"], "current")

    def test_update_removes_old_chunks_and_stale_index_cannot_restore_them(self):
        original = copy.deepcopy(self.documents)
        document = copy.deepcopy(self.documents[0])
        document.update(document_id="document_update_test", version=1, text="A" * 900)
        before = index_documents([document], self.config)
        old_points = vector_request(self.client, "POST", self.path + "/points/scroll", {
            "limit": 10, "with_payload": True, "with_vector": True,
        })["points"]
        document.update(version=2, text="New limit is 512 MiB")
        after = index_documents([document], self.config)
        self.assertNotEqual(before["index_version"], after["index_version"])
        self.assertEqual(after["chunks"], 1)
        count = vector_request(self.client, "POST", self.path + "/points/count", {"exact": True})
        self.assertEqual(count["count"], 1)
        vector_request(self.client, "PUT", self.path + "/points?wait=true", {"points": old_points})
        result = retrieve_chunks(self.client, self.identity(), "limit", [document], self.config)
        self.assertEqual([chunk["version"] for chunk in result["chunks"]], [2])
        self.assertEqual(result["chunks"][0]["text"], "New limit is 512 MiB")
        self.assertEqual(self.documents, original)

    def test_missing_index_and_unavailable_store_do_not_call_embedding_api(self):
        with self.assertRaises(KnowledgeError) as raised:
            retrieve_chunks(self.client, self.identity(), "query", self.documents, self.config)
        self.assertEqual(str(raised.exception), "index_not_ready")
        self.mock_embedding.assert_not_called()

        def transport(request):
            raise httpx.ConnectError("offline", request=request)

        with httpx.Client(base_url="http://offline", transport=httpx.MockTransport(transport)) as client:
            with self.assertRaises(KnowledgeError) as raised:
                retrieve_chunks(client, self.identity(), "query", self.documents, self.config)
        self.assertEqual(str(raised.exception), "vector_unavailable")
        self.mock_embedding.assert_not_called()

    def test_source_mismatch_is_discarded_before_context_and_trace(self):
        index_documents(self.documents, self.config)
        version, points = prepare_index(self.documents, self.config)
        vector_request(self.client, "POST", self.path + "/points/payload?wait=true", {
            "points": [points[0]["id"]], "payload": {"text": "unexpected-secret-text"},
        })
        result = retrieve_chunks(self.client, self.identity(), "query", self.documents, self.config)
        self.assertNotIn("unexpected-secret-text", json.dumps(result))
        self.assertIn("source_mismatch", [item["reason"] for item in result["discarded"]])
        self.assertEqual(result["index_version"], version)

    def test_trace_records_filters_sources_context_and_injection_documents(self):
        index_documents(self.documents, self.config)
        self.config["knowledge_context_characters"] = 400
        result = search_knowledge(self.identity(), "query", self.documents, self.config)
        span = self.mock_trace.return_value.__enter__.return_value
        outputs = span.set_outputs.call_args.args[0]
        retrieved = {chunk["document_id"] for chunk in outputs["retrieved"]}
        self.assertTrue({"imported_upload_note", "imported_access_note", "imported_memory_note"} <= retrieved)
        self.assertIn("filters", outputs)
        self.assertEqual(outputs["index_version"], result["index_version"])
        self.assertLessEqual(sum(len(chunk["text"]) for chunk in result["chunks"]), 400)
        self.assertIn("context_budget", [item["reason"] for item in outputs["discarded"]])
        self.assertEqual(result["trace_id"], "test-trace")


if __name__ == "__main__":
    unittest.main()
