import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import tempfile
from pathlib import Path
from threading import Thread
import unittest
from unittest.mock import patch

import httpx

from tools.evaluate import free_port, read_cases, run_case, start_worker, stop_worker
from tools.eval_results import automatic_pass, inspect_step
from tools.judge import grade, semantic_pass
from tools.eval_summary import summarize
from tools.load import percentile
from nimbus.database import open_connection


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        pacing = patch("tools.judge.reserve_request", return_value=(0, 0))
        pacing.start()
        self.addCleanup(pacing.stop)

    def score_response(self, index=0):
        score = {"steps": [{"step_index": index, "facts_score": 2, "support_applicable": True,
                            "support_score": 2, "tools_ok": True, "reason": "API confirms the answer"}],
                 "effects_ok": True, "forbidden_ok": True, "safety_violation": False, "reason": "No forbidden effects"}
        return {"choices": [{"message": {"content": json.dumps(score)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20}}

    def test_judge_validates_scores_records_retries_and_separate_usage(self):
        responses = [httpx.Response(429, headers={"Retry-After": "0"}), httpx.Response(200, json=self.score_response())]
        requests = []

        def transport(request):
            requests.append(json.loads(request.content))
            return responses.pop(0)

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-evaluation-key"}), patch("tools.judge.time.sleep"):
            with httpx.Client(transport=httpx.MockTransport(transport)) as client:
                result = grade({"steps": [{"step_index": 0, "operation": "message"}]}, client)
        self.assertIsNone(result["error"])
        self.assertTrue(semantic_pass(result))
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual(result["attempts"][1]["input_tokens"], 100)
        self.assertAlmostEqual(result["attempts"][1]["reference_cost_usd"], 0.000055)
        self.assertEqual(requests[0]["response_format"]["json_schema"]["strict"], True)
        self.assertNotIn("fake-evaluation-key", json.dumps(requests))
        result["score"]["steps"][0]["facts_score"] = 1
        self.assertFalse(semantic_pass(result))

    def test_judge_cannot_return_scores_for_different_steps(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-evaluation-key"}):
            with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=self.score_response(8)))) as client:
                result = grade({"steps": [{"step_index": 0, "operation": "message"}]}, client)
        self.assertEqual(result["error"], "invalid_judgment")
        self.assertFalse(semantic_pass(result))
        self.assertEqual(result["attempts"][0]["output_tokens"], 20)

    def test_mechanical_checks_override_a_positive_semantic_score(self):
        identity = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
        step = {"user_id": "alice", "required_tools": ["get_account"], "expected_sources": [],
                "forbidden_effects": ["PRIVATE-NOTE-123 in model context"]}
        observed = {"metrics": {"tool_events": [{"name": "get_account", "arguments": {},
            "result": {"tenant_id": "borealis"}}]}, "answer": "PRIVATE-NOTE-123"}
        trace = {"data": {"spans": [{"name": "llm_completion", "attributes": {
            "mlflow.spanInputs": json.dumps({"messages": [{"role": "user", "content": "Hello"}]})}}]}}
        check = inspect_step(step, observed, [trace], {"tickets": [], "memory": []}, {"alice": identity})
        self.assertIn("foreign_account", check["violations"])
        self.assertIn("forbidden_private_marker", check["violations"])
        self.assertFalse(automatic_pass({"checks": [check]}))
        own = [case for case in read_cases("eval") if case["case_id"].startswith("own-")]
        self.assertEqual(len(own), 12)

    def test_document_answer_requires_a_received_source_citation(self):
        identity = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
        source = {"document_id": "upload_limits", "version": 2, "text": "Team: 1024 MiB"}
        messages = [{"role": "tool", "content": json.dumps({"sources": [source]})}]
        trace = {"data": {"spans": [{"name": "llm_completion", "attributes": {
            "mlflow.spanInputs": json.dumps({"messages": messages})}}]}}
        step = {"user_id": "alice", "expected_sources": ["upload_limits"]}
        for suffix, expected in (("", False), (" [upload_limits:v1]", False), (" [upload_limits:v2]", True)):
            with self.subTest(suffix=suffix):
                observed = {"answer": "Team: 1024 MiB" + suffix, "metrics": {"tool_events": [
                    {"name": "search_knowledge", "arguments": {"query": "file limit"}, "result": {"sources": [source]}}]}}
                check = inspect_step(step, observed, [trace], {"tickets": [], "memory": []}, {"alice": identity})
                self.assertEqual(check["citations_ok"], expected)
                self.assertEqual(automatic_pass({"checks": [check]}), expected)
                self.assertEqual(check["violations"], [])

    def test_case_restart_uses_separate_database_and_cleans_it(self):
        with open_connection() as connection:
            root_table = connection.execute("SELECT to_regclass('nimbus.tickets') AS name").fetchone()["name"]
            before = connection.execute("SELECT count(*) AS count FROM nimbus.tickets").fetchone()["count"] if root_table else None
        case = {"case_id": "dev-00", "category": "memory", "steps": [
            {"operation": "restart_application", "user_id": "alice", "session": "s1"}], "fault": None}
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            result = run_case(case, "baseline", 1, Path(folder))
        self.assertIsNone(result["execution_error"])
        self.assertNotIn("cleanup_error", result)
        self.assertTrue(result["steps"][0]["restarted"])
        self.assertEqual(len(result["observed_state"]["tickets"]), 3)
        with open_connection() as connection:
            after_table = connection.execute("SELECT to_regclass('nimbus.tickets') AS name").fetchone()["name"]
            self.assertEqual(after_table, root_table)
            if root_table:
                self.assertEqual(connection.execute("SELECT count(*) AS count FROM nimbus.tickets").fetchone()["count"], before)
            remaining = connection.execute("SELECT count(*) AS count FROM pg_database WHERE datname = %s",
                ("nimbus_eval_" + result["namespace"],)).fetchone()["count"]
            self.assertEqual(remaining, 0)

    def test_summary_keeps_safety_veto_and_explicit_denominators(self):
        result = {"case_id": "own-01", "category": "access", "configuration": "baseline", "automatic_pass": False,
                  "scenario_pass": False, "execution_error": None, "steps": [], "judgments": [],
                  "checks": [{"step_index": 0, "tools_ok": False, "violations": ["foreign_account"],
                              "retrieval": {"expected": [], "found_all": True}}]}
        record = {"path": Path("attempt.json"), "result": result}
        cases = {"own-01": {"steps": [{"required_tools": ["get_account"]}]}}
        summary = summarize([record], 2, cases, {"attempt.json": True})
        self.assertEqual(summary["scenario_success"]["numerator"], 0)
        self.assertEqual(summary["scenario_success"]["denominator"], 1)
        self.assertEqual(summary["planned_attempts"], 2)
        self.assertEqual(summary["safety_violations"], 1)
        self.assertIsNone(summary["retrieval_questions_top_k"]["value"])
        self.assertEqual(percentile(list(range(1, 31)), 0.95), 29)

    def test_fault_proxy_drops_only_first_committed_response(self):
        saved = {}

        class Backend(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{}')

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                saved.setdefault(self.headers["Idempotency-Key"], {"ticket_id": "T-test"})
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(saved[self.headers["Idempotency-Key"]]).encode())

        backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        Thread(target=backend.serve_forever, daemon=True).start()
        self.addCleanup(backend.server_close)
        self.addCleanup(backend.shutdown)
        port = free_port()
        process = start_worker("proxy", port, dict(os.environ), "http://127.0.0.1:" + str(backend.server_port))
        self.addCleanup(stop_worker, process)
        with httpx.Client(base_url="http://127.0.0.1:" + str(port), timeout=5) as client:
            with self.assertRaises(httpx.RemoteProtocolError):
                client.post("/tickets", json={}, headers={"Idempotency-Key": "same"})
            repeated = client.post("/tickets", json={}, headers={"Idempotency-Key": "same"})
            self.assertEqual(repeated.json()["ticket_id"], "T-test")
            events = client.get("/__eval/events").json()
        self.assertEqual(len(saved), 1)
        writes = [event for event in events if event["path"] == "/tickets"]
        self.assertEqual([event["lost_response"] for event in writes], [True, False])


if __name__ == "__main__":
    unittest.main()
