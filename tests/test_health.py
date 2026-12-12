import json
import os
import unittest
from unittest.mock import patch

import httpx

from app.health import check_embeddings, check_http, check_llm
from app.main import health
from app.settings import load_config


class HealthTests(unittest.TestCase):
    def test_dependency_timeout_is_controlled(self):
        with patch("app.health.httpx.get", side_effect=httpx.ConnectTimeout("timeout")):
            result = check_http("http://qdrant:6333/readyz", 1)
        self.assertEqual(result, {"status": "unavailable"})

    def test_dependency_server_error_is_reported(self):
        with patch("app.health.httpx.get", return_value=httpx.Response(503)):
            result = check_http("http://mlflow:5000/health", 1)
        self.assertEqual(result, {"status": "unavailable", "http_status": 503})

    def test_missing_key_does_not_call_provider(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with patch("app.health.httpx.get") as request:
                result = check_llm({"model": "gemini-3.5-flash-lite"})
        request.assert_not_called()
        self.assertEqual(result["status"], "not_configured")

    def test_invalid_key_is_not_exposed(self):
        config = {"model": "gemini-3.5-flash-lite", "health_timeout_seconds": 1}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-secret"}):
            with patch("app.health.httpx.get", return_value=httpx.Response(401)):
                result = check_llm(config)
        self.assertEqual(result["status"], "authentication_error")
        self.assertNotIn("test-secret", str(result))
        self.assertFalse(result["generation_checked"])

    def test_unavailable_dependency_makes_endpoint_unhealthy(self):
        with patch("app.health.check_database", return_value={"status": "unavailable"}):
            with patch("app.health.check_http", return_value={"status": "ok"}):
                with patch.dict(os.environ, {
                    "QDRANT_URL": "http://qdrant:6333",
                    "NIMBUS_URL": "http://nimbus:8000",
                    "MLFLOW_TRACKING_URI": "http://mlflow:5000",
                    "GEMINI_API_KEY": "",
                }):
                    response = health()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(json.loads(response.body)["dependencies"]["postgres"]["status"], "unavailable")

    def test_missing_embedding_key_does_not_call_provider(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with patch("app.health.httpx.get") as request:
                result = check_embeddings(load_config())
        request.assert_not_called()
        self.assertEqual(result["status"], "not_configured")

    def test_embedding_metadata_uses_header_and_does_not_compute_vectors(self):
        response = httpx.Response(200, json={"supportedGenerationMethods": ["embedContent"]})
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-secret"}):
            with patch("app.health.httpx.get", return_value=response) as request:
                result = check_embeddings(load_config())
        request.assert_called_once()
        self.assertEqual(request.call_args.args[0],
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001")
        self.assertEqual(request.call_args.kwargs["headers"], {"x-goog-api-key": "test-secret"})
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["embedding_checked"])
        self.assertNotIn("test-secret", str(result))

    def test_embedding_access_error_does_not_expose_provider_body(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-secret"}):
            with patch("app.health.httpx.get", return_value=httpx.Response(403, text="test-secret")):
                result = check_embeddings(load_config())
        self.assertEqual(result["status"], "authentication_error")
        self.assertNotIn("test-secret", str(result))

    def test_invalid_embedding_metadata_is_controlled(self):
        responses = [
            (httpx.Response(200, text="bad json"), "invalid_response"),
            (httpx.Response(200, json=[]), "invalid_response"),
            (httpx.Response(200, json={"supportedGenerationMethods": ["generateContent"]}), "embedding_not_supported"),
        ]
        for response, status in responses:
            with self.subTest(status=status):
                with patch.dict(os.environ, {"GEMINI_API_KEY": "test-secret"}):
                    with patch("app.health.httpx.get", return_value=response):
                        result = check_embeddings(load_config())
                self.assertEqual(result["status"], status)

    def test_periodic_health_does_not_call_external_providers(self):
        with patch.dict(os.environ, {
            "QDRANT_URL": "http://qdrant:6333", "NIMBUS_URL": "http://nimbus:8000",
            "MLFLOW_TRACKING_URI": "http://mlflow:5000",
        }):
            with patch("app.health.check_database", return_value={"status": "ok"}):
                with patch("app.health.check_http", return_value={"status": "ok"}):
                    with patch("app.health.check_llm") as llm:
                        with patch("app.health.check_embeddings") as embeddings:
                            response = health()
        llm.assert_not_called()
        embeddings.assert_not_called()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.loads(response.body)["embeddings"]["status"], "not_checked")


if __name__ == "__main__":
    unittest.main()
