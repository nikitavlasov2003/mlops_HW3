import json
import math
import os
import unittest
from unittest.mock import patch

import httpx

from app.embeddings import EmbeddingError, embed_text
from app.settings import load_config


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.environment = patch.dict(os.environ, {"GEMINI_API_KEY": "test-secret"})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.values = [3.0, 4.0] + [0.0] * (self.config["embedding_dimensions"] - 2)

    def test_document_and_query_contract_and_normalization(self):
        for task_type in ("RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT"):
            with self.subTest(task_type=task_type):
                calls = []

                def transport(request):
                    calls.append(request)
                    return httpx.Response(200, json={
                        "embedding": {"values": self.values},
                        "usageMetadata": {"promptTokenCount": 7},
                    })

                with httpx.Client(transport=httpx.MockTransport(transport)) as client:
                    result = embed_text(client, "Как загрузить файл?", task_type)
                request = calls[0]
                body = json.loads(request.content)
                self.assertEqual(len(calls), 1)
                self.assertEqual(request.method, "POST")
                self.assertEqual(str(request.url),
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent")
                self.assertEqual(request.headers["x-goog-api-key"], "test-secret")
                self.assertFalse(request.url.query)
                self.assertEqual(body["content"], {"parts": [{"text": "Как загрузить файл?"}]})
                self.assertEqual(body["taskType"], task_type)
                self.assertEqual(body["outputDimensionality"], 768)
                self.assertEqual(request.extensions["timeout"]["read"], self.config["embedding_timeout_seconds"])
                self.assertEqual(len(result["vector"]), 768)
                self.assertAlmostEqual(result["vector"][0], 0.6)
                self.assertAlmostEqual(math.sqrt(sum(value * value for value in result["vector"])), 1.0)
                self.assertEqual(result["input_tokens"], 7)
                self.assertEqual(result["usage_source"], "provider")

    def test_missing_or_invalid_usage_is_unknown(self):
        for usage in (None, {}, {"promptTokenCount": -1}, {"promptTokenCount": True}, {"promptTokenCount": "7"}):
            with self.subTest(usage=usage):
                def transport(request):
                    return httpx.Response(200, json={
                        "embedding": {"values": self.values}, "usageMetadata": usage,
                    })

                with httpx.Client(transport=httpx.MockTransport(transport)) as client:
                    result = embed_text(client, "Текст", "RETRIEVAL_DOCUMENT")
                self.assertIsNone(result["input_tokens"])
                self.assertEqual(result["usage_source"], "not_reported")

    def test_invalid_input_is_rejected_before_provider_call(self):
        calls = []

        def transport(request):
            calls.append(request)
            return httpx.Response(500)

        arguments = [
            (None, "RETRIEVAL_QUERY", "empty_input"),
            ("  ", "RETRIEVAL_QUERY", "empty_input"),
            ("я" * 1025, "RETRIEVAL_QUERY", "input_too_large"),
            ("Текст", "OTHER", "invalid_task_type"),
        ]
        with httpx.Client(transport=httpx.MockTransport(transport)) as client:
            for text, task_type, code in arguments:
                with self.subTest(code=code):
                    with self.assertRaises(EmbeddingError) as raised:
                        embed_text(client, text, task_type)
                    self.assertEqual(raised.exception.code, code)
        self.assertEqual(calls, [])

    def test_missing_key_does_not_call_provider(self):
        calls = []

        def transport(request):
            calls.append(request)
            return httpx.Response(500)

        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with httpx.Client(transport=httpx.MockTransport(transport)) as client:
                with self.assertRaises(EmbeddingError) as raised:
                    embed_text(client, "Текст", "RETRIEVAL_QUERY")
        self.assertEqual(raised.exception.code, "not_configured")
        self.assertEqual(calls, [])

    def test_provider_errors_are_controlled_without_retries_or_secret_output(self):
        statuses = {
            400: "invalid_request", 401: "access_denied", 403: "access_denied",
            404: "model_not_found", 429: "rate_limited", 500: "provider_unavailable",
            503: "provider_unavailable",
        }
        for status, code in statuses.items():
            with self.subTest(status=status):
                calls = []

                def transport(request):
                    calls.append(request)
                    return httpx.Response(status, json={"error": "test-secret"})

                with httpx.Client(transport=httpx.MockTransport(transport)) as client:
                    with self.assertRaises(EmbeddingError) as raised:
                        embed_text(client, "Текст", "RETRIEVAL_QUERY")
                self.assertEqual(raised.exception.code, code)
                self.assertEqual(raised.exception.http_status, status)
                self.assertEqual(len(calls), 1)
                self.assertNotIn("test-secret", str(raised.exception))

    def test_transport_failures_are_controlled_without_retries(self):
        for error_type, code in ((httpx.ReadTimeout, "timeout"), (httpx.ConnectError, "provider_unavailable")):
            with self.subTest(error_type=error_type):
                calls = []

                def transport(request):
                    calls.append(request)
                    raise error_type("test-secret", request=request)

                with httpx.Client(transport=httpx.MockTransport(transport)) as client:
                    with self.assertRaises(EmbeddingError) as raised:
                        embed_text(client, "Текст", "RETRIEVAL_QUERY")
                self.assertEqual(raised.exception.code, code)
                self.assertEqual(len(calls), 1)
                self.assertNotIn("test-secret", str(raised.exception))

    def test_invalid_vectors_and_json_are_rejected(self):
        responses = [httpx.Response(200, text="bad json"), httpx.Response(200, json={})]
        for values in ([1.0], "x" * 768, [0.0] * 768, [True] * 768,
                       ["0"] * 768, [float("nan")] * 768, [float("inf")] * 768, [1e308] * 768):
            responses.append(httpx.Response(200, content=json.dumps({"embedding": {"values": values}})))
        for index, response in enumerate(responses):
            with self.subTest(index=index):
                with httpx.Client(transport=httpx.MockTransport(lambda request: response)) as client:
                    with self.assertRaises(EmbeddingError) as raised:
                        embed_text(client, "Текст", "RETRIEVAL_QUERY")
                self.assertEqual(raised.exception.code, "invalid_response")


if __name__ == "__main__":
    unittest.main()
