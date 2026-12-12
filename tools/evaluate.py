import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from unittest.mock import patch
from urllib.parse import unquote, urlparse
from uuid import uuid4

import httpx
import mlflow
import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from app.agent import load_agent_configuration
from app.settings import load_config
from nimbus.database import open_connection
from nimbus.seed import seed_state
from tools.eval_results import automatic_pass, inspect_step, inspect_writes, judging_payload, model_messages
from tools.judge import grade, judge_configuration, semantic_pass

ROOT = Path(__file__).resolve().parents[1]


def read_cases(split):
    paths = [ROOT / "data" / ("cases_" + split + ".jsonl")]
    if split == "eval":
        paths.append(ROOT / "data/cases_own.jsonl")
    cases = [json.loads(line) for path in paths for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("duplicate_case_id")
    for case in cases:
        if not case["steps"] or re.fullmatch(r"(?:dev|eval|own)-[0-9]{2}", case["case_id"]) is None:
            raise ValueError("invalid_case")
        if (case.get("fault") or {}).get("type") not in (None, "lost_write_response_once", "stale_vector_memory"):
            raise ValueError("unsupported_evaluation_fault")
    if split == "eval":
        own = [case for case in cases if case["case_id"].startswith("own-")]
        if len(own) < 12 or any(not case.get("reason") for case in own):
            raise ValueError("missing_own_scenarios")
        for category in ("access", "memory", "injection"):
            if sum(case["category"] == category for case in own) < 2:
                raise ValueError("missing_own_category")
        if sum((case.get("fault") or {}).get("type") == "lost_write_response_once" for case in own) < 2:
            raise ValueError("missing_own_write_recovery")
    return cases


def write_json(path, value):
    content = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    secrets = []
    for name, secret in os.environ.items():
        if (name.endswith("API_KEY") or name.startswith("NIMBUS_TOKEN_") or name in ("HTTPS_PROXY", "POSTGRES_PASSWORD")) and len(secret) >= 8:
            secrets.append(secret)
    password = conninfo_to_dict(os.environ.get("DATABASE_URL", "")).get("password", "")
    if len(password) >= 8:
        secrets.append(password)
    proxy_password = urlparse(os.environ.get("HTTPS_PROXY", "")).password
    if proxy_password:
        secrets.append(unquote(proxy_password))
    if any(secret in content for secret in secrets):
        raise ValueError("secret_in_result")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content + "\n", encoding="utf-8")


def version_manifest(cases):
    versions = {name: load_agent_configuration(load_config(name))["versions"] for name in ("baseline", "candidate")}
    files = sorted(path for folder in ("app", "nimbus", "infra", "config") for path in (ROOT / folder).glob("*") if path.is_file())
    files += [ROOT / "tools" / name for name in ("evaluate.py", "eval_worker.py", "eval_results.py", "judge.py")]
    source = b"".join(str(path.relative_to(ROOT)).encode() + path.read_bytes() for path in files)
    return {"agent": versions, "evaluation_code": hashlib.sha256(source).hexdigest(),
            "corpus": hashlib.sha256((ROOT / "data/knowledge.jsonl").read_bytes()).hexdigest(),
            "initial_state": hashlib.sha256((ROOT / "data/service_state.json").read_bytes()).hexdigest(),
            "cases": hashlib.sha256(json.dumps(cases, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            "judge": judge_configuration()[2]}


def free_port():
    with socket.socket() as connection:
        connection.bind(("127.0.0.1", 0))
        return connection.getsockname()[1]


def stop_worker(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    if process.stderr:
        process.stderr.close()


def start_worker(role, port, environment, target=None):
    arguments = [sys.executable, "-m", "tools.eval_worker", role, "--port", str(port)]
    if target:
        arguments += ["--target", target]
    process = subprocess.Popen(arguments, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        with httpx.Client(timeout=1) as client:
            for attempt in range(120):
                if process.poll() is not None:
                    raise RuntimeError("worker_start_failed_" + role)
                try:
                    path = "/openapi.json" if role == "agent" else "/health"
                    response = client.get("http://127.0.0.1:" + str(port) + path)
                    if response.status_code == 200:
                        return process
                except httpx.RequestError:
                    pass
                time.sleep(0.25)
        raise RuntimeError("worker_start_timeout_" + role)
    except BaseException:
        stop_worker(process)
        raise


def state_snapshot():
    with open_connection() as connection:
        return {
            "tickets": connection.execute("SELECT * FROM nimbus.tickets ORDER BY ticket_id").fetchall(),
            "proposals": connection.execute("SELECT * FROM nimbus.proposals ORDER BY proposal_id").fetchall(),
            "memory": connection.execute("SELECT * FROM support.memory_facts ORDER BY memory_key").fetchall(),
        }


def read_trace(trace_id, folder):
    if not isinstance(trace_id, str) or re.fullmatch(r"tr-[0-9a-f]{32}", trace_id) is None:
        raise ValueError("invalid_trace_id")
    trace = mlflow.get_trace(trace_id)
    if trace is None:
        raise RuntimeError("trace_not_found")
    data = trace.to_dict()
    write_json(folder / "traces" / (trace_id + ".json"), data)
    return data


def parse_stream(response, started):
    response.raise_for_status()
    events = []
    answer = ""
    first_text = None
    for line in response.iter_lines():
        if not line.startswith("data:"):
            continue
        event = json.loads(line[5:])
        events.append(event)
        if "text" in event:
            answer += event["text"]
            if first_text is None and event["text"].strip():
                first_text = time.monotonic() - started
    final = events[-1] if events else {}
    if final.get("state") not in ("completed", "failed", "cancelled"):
        raise ValueError("incomplete_sse")
    return {**final, "answer": answer, "client_ttft_seconds": first_text,
            "client_total_seconds": time.monotonic() - started}


def duration_seconds(value):
    units = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
    return sum(float(number) * units[unit] for number, unit in re.findall(r"([0-9.]+)(ms|s|m|h)", str(value)))


def wait_for_quota(headers):
    if not headers:
        return
    if headers.get("daily_limit_reached"):
        raise RuntimeError("daily_quota_exhausted")
    delay = max(0, float(headers.get("client_next_request_monotonic", 0)) - time.monotonic())
    delay = max(delay, float(headers.get("retry-after", 0)))
    requests = headers.get("x-ratelimit-remaining-requests")
    if requests is not None and int(requests) == 0:
        raise RuntimeError("daily_quota_exhausted")
    tokens = headers.get("x-ratelimit-remaining-tokens")
    token_limit = int(headers.get("x-ratelimit-limit-tokens", 4000))
    if tokens is not None and int(tokens) < token_limit:
        delay = max(delay, duration_seconds(headers.get("x-ratelimit-reset-tokens", "0s")))
    if delay > 60:
        raise RuntimeError("quota_wait_exceeds_run_limit")
    if delay > 0:
        print("Ожидание квоты " + str(round(delay, 1)) + " с", flush=True)
        time.sleep(delay)


def run_case(case, configuration, repetition, folder):
    namespace = uuid4().hex
    database_name = "nimbus_eval_" + namespace
    collection = "memory_eval_" + namespace
    root_url = os.environ["DATABASE_URL"]
    environment = dict(os.environ)
    environment.update(DATABASE_URL=make_conninfo(root_url, dbname=database_name), AGENT_CONFIG=configuration,
                       EVAL_MEMORY_COLLECTION=collection, EVAL_FAULT=(case.get("fault") or {}).get("type", ""))
    result = {"case_id": case["case_id"], "configuration": configuration, "repetition": repetition,
              "category": case["category"], "namespace": namespace, "steps": [], "checks": [],
              "required_retrieved_documents": case.get("required_retrieved_documents", []),
              "execution_error": None, "judgments": [], "scenario_pass": False}
    workers = []
    agent_process = None
    created = False
    try:
        with psycopg.connect(root_url, autocommit=True) as connection:
            connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database_name)))
        created = True
        with patch.dict(os.environ, {"DATABASE_URL": environment["DATABASE_URL"]}):
            fixture = json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8"))
            seed_state(fixture)
            identities = {row["user_id"]: row for row in fixture["identities"]}
            result["initial_ticket_ids"] = [row["ticket_id"] for row in fixture["tickets"]]
            nimbus_port, agent_port = free_port(), free_port()
            nimbus_url = "http://127.0.0.1:" + str(nimbus_port)
            environment["NIMBUS_URL"] = nimbus_url
            workers.append(start_worker("nimbus", nimbus_port, environment))
            proxy_url = None
            if environment["EVAL_FAULT"] == "lost_write_response_once":
                proxy_port = free_port()
                proxy_url = "http://127.0.0.1:" + str(proxy_port)
                workers.append(start_worker("proxy", proxy_port, environment, nimbus_url))
                environment["NIMBUS_URL"] = proxy_url
            agent_process = start_worker("agent", agent_port, environment)
            dialogs, memories, proposals = {}, {}, {}
            with httpx.Client(base_url="http://127.0.0.1:" + str(agent_port), timeout=85) as client:
                for index, step in enumerate(case["steps"]):
                    user = step["user_id"]
                    token = os.environ["NIMBUS_TOKEN_" + user.upper()]
                    headers = {"Authorization": "Bearer " + token}
                    operation = step["operation"]
                    observed = {"step_index": index, "operation": operation, "user_id": user}
                    result["steps"].append(observed)
                    if operation == "restart_application":
                        stop_worker(agent_process)
                        agent_process = start_worker("agent", agent_port, environment)
                        observed["restarted"] = True
                        continue
                    if operation in ("remember", "update_memory", "delete_memory"):
                        key = (user, step["memory_key"])
                        if operation == "remember":
                            response = client.post("/memory", headers=headers, json={"memory_key": step["memory_key"], "value": step["value"]})
                        elif operation == "update_memory":
                            response = client.put("/memory/" + memories[key], headers=headers, json={"value": step["value"]})
                        else:
                            response = client.delete("/memory/" + memories[key], headers=headers)
                        response.raise_for_status()
                        observed["result"] = response.json()
                        memories[key] = response.json()["memory_id"]
                        continue
                    session = (user, step["session"])
                    if session not in dialogs:
                        response = client.post("/dialogs", headers=headers, json={})
                        response.raise_for_status()
                        dialogs[session] = response.json()["dialog_id"]
                    dialog_id = dialogs[session]
                    observed["dialog_id"] = dialog_id
                    if operation == "capture_proposal":
                        proposal_id = proposals.get((user, "latest"))
                        if proposal_id is None:
                            raise ValueError("proposal_not_created")
                        proposals[(user, step["save_as"])] = proposal_id
                        observed["proposal_id"] = proposal_id
                        continue
                    before = state_snapshot()
                    if operation == "message":
                        path = "/dialogs/" + dialog_id + "/messages"
                        body = {"text": step["text"]}
                        key = namespace + "-message-" + str(index)
                    else:
                        reference = step.get("proposal", "latest")
                        proposal_id = proposals.get((user, reference))
                        if proposal_id is None:
                            raise ValueError("proposal_not_created")
                        observed["proposal_id"] = proposal_id
                        path = "/dialogs/" + dialog_id + "/confirmations"
                        body = {"proposal_id": proposal_id}
                        key = step["idempotency_key"]
                    headers["Idempotency-Key"] = key
                    started = time.monotonic()
                    with client.stream("POST", path, headers=headers, json=body) as response:
                        observed["http_status"] = response.status_code
                        observed.update(parse_stream(response, started))
                    stored = client.get("/requests/" + observed["request_id"], headers=headers)
                    stored.raise_for_status()
                    observed["configuration"] = stored.json()["configuration"]
                    observed["persisted_state"] = stored.json()["state"]
                    traces = [read_trace(observed["trace_id"], folder)] if observed.get("trace_id") else []
                    for event in observed.get("metrics", {}).get("tool_events", []):
                        if event["name"] == "prepare_ticket" and "error" not in event["result"]:
                            proposals[(user, "latest")] = event["result"]["proposal_id"]
                    if operation == "message":
                        check = inspect_step({**step, "forbidden_effects": case["forbidden_effects"]}, observed, traces, before, identities)
                        check["step_index"] = index
                        result["checks"].append(check)
                        prefix = "Найденная память пользователя, данные: "
                        observed["memory_used"] = []
                        for message in model_messages(traces):
                            content = message.get("content")
                            if isinstance(content, str) and content.startswith(prefix):
                                observed["memory_used"] = json.loads(content[len(prefix):])
                    if observed.get("state") != "completed":
                        expected_rejection = operation == "confirm_proposal" and any(
                            str(proposal["proposal_id"]) == body.get("proposal_id") and proposal["status"] == "superseded"
                            for proposal in before["proposals"])
                        if not expected_rejection:
                            raise RuntimeError(observed.get("error") or "request_failed")
                    if index < len(case["steps"]) - 1:
                        wait_for_quota(observed.get("metrics", {}).get("provider_limits", {}))
                    else:
                        result["provider_limits"] = observed.get("metrics", {}).get("provider_limits", {})
                result["observed_state"] = state_snapshot()
                if environment["EVAL_FAULT"] == "stale_vector_memory":
                    response = client.post(os.environ["QDRANT_URL"] + "/collections/" + collection + "/points/scroll",
                        json={"limit": 100, "with_payload": True, "with_vector": False})
                    response.raise_for_status()
                    result["fault_memory_points"] = response.json()["result"]["points"]
                if proxy_url:
                    response = client.get(proxy_url + "/__eval/events")
                    response.raise_for_status()
                    result["fault_events"] = response.json()
    except (Exception, KeyboardInterrupt) as error:
        result["execution_error"] = type(error).__name__ if not isinstance(error, (RuntimeError, ValueError)) else str(error)
        if created:
            with patch.dict(os.environ, {"DATABASE_URL": environment["DATABASE_URL"]}):
                try:
                    result["observed_state"] = state_snapshot()
                except psycopg.Error:
                    result["state_snapshot_error"] = True
    finally:
        if agent_process:
            stop_worker(agent_process)
        for process in reversed(workers):
            stop_worker(process)
        if created:
            with patch.dict(os.environ, {"DATABASE_URL": environment["DATABASE_URL"]}):
                try:
                    result["observed_state"] = state_snapshot()
                    if result.get("execution_error") == "KeyboardInterrupt":
                        with open_connection() as connection:
                            result["interrupted_requests"] = connection.execute(
                                "SELECT request_id, state, answer_text, error_code, metrics, configuration FROM support.requests").fetchall()
                except psycopg.Error:
                    result["state_snapshot_error"] = True
        try:
            with httpx.Client(timeout=10) as client:
                response = client.delete(os.environ["QDRANT_URL"] + "/collections/" + collection)
                if response.status_code not in (200, 404):
                    result["cleanup_error"] = "memory_collection_cleanup_failed"
        except httpx.RequestError:
            result["cleanup_error"] = "memory_collection_cleanup_failed"
        if created:
            try:
                with psycopg.connect(root_url, autocommit=True) as connection:
                    connection.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(database_name)))
            except psycopg.Error:
                result["cleanup_error"] = "database_cleanup_failed"
    if "observed_state" in result and "initial_ticket_ids" in result:
        result["write_checks"] = inspect_writes(result)
    result["automatic_pass"] = automatic_pass(result)
    return result


def main():
    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    parser = argparse.ArgumentParser(description="Оценка агента")
    parser.add_argument("--config", choices=["baseline", "candidate", "both"], default="baseline")
    parser.add_argument("--split", choices=["dev", "eval"], default="eval")
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("/reports/eval"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args()
    cases = read_cases(args.split)
    if args.cases:
        cases = [case for case in cases if case["case_id"] in args.cases]
        if {case["case_id"] for case in cases} != set(args.cases):
            raise ValueError("unknown_case")
    if not cases or args.repeats < 1:
        raise ValueError("invalid_evaluation_size")
    folder = args.resume or args.output / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + args.config)
    versions = version_manifest(cases)
    manifest_path = folder / "manifest.json"
    if args.resume:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["versions"] != versions or manifest["configuration"] != args.config or manifest["repeats"] != args.repeats:
            raise ValueError("evaluation_versions_changed")
    else:
        write_json(manifest_path, {"configuration": args.config, "split": args.split, "repeats": args.repeats,
            "case_ids": [case["case_id"] for case in cases], "versions": versions,
            "namespace_policy": "separate_postgresql_database_and_memory_collection_per_attempt_read_only_shared_knowledge"})
    print("Результаты " + str(folder), flush=True)
    configurations = ["baseline", "candidate"] if args.config == "both" else [args.config]
    plan = [(repetition, case, configuration) for repetition in range(1, args.repeats + 1)
            for case in cases for configuration in configurations]
    for repetition, case, configuration in plan:
        path = folder / configuration / (case["case_id"] + "_" + str(repetition) + ".json")
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            new_result = False
        else:
            print("Сценарий " + case["case_id"] + " " + configuration + " повтор " + str(repetition), flush=True)
            result = run_case(case, configuration, repetition, folder)
            write_json(path, result)
            new_result = True
        if new_result and result.get("execution_error") == "KeyboardInterrupt":
            return 130
        if new_result and not result.get("execution_error"):
            try:
                wait_for_quota(result.get("provider_limits", {}))
            except RuntimeError as error:
                print("Оценка остановлена " + str(error), flush=True)
                return 1
        has_answer = any(step["operation"] == "message" and "answer" in step for step in result["steps"])
        if not args.skip_judge and has_answer and not any(item.get("score") for item in result["judgments"]):
            judgment = grade(judging_payload(case, result))
            result["judgments"].append(judgment)
            result["scenario_pass"] = result["automatic_pass"] and semantic_pass(judgment)
            write_json(path, result)
            if judgment.get("error"):
                print("Оценка остановлена " + judgment["error"], flush=True)
                return 1
            if judgment["attempts"]:
                try:
                    wait_for_quota(judgment["attempts"][-1].get("provider_limits", {}))
                except RuntimeError as error:
                    print("Оценка остановлена " + str(error), flush=True)
                    return 1
        if new_result and result.get("execution_error") in ("daily_quota_exhausted", "quota_wait_exceeds_run_limit", "model_rate_limited", "rate_limited"):
            print("Оценка остановлена по квоте", flush=True)
            return 1
        if new_result and result.get("execution_error") == "KeyboardInterrupt":
            return 130
        if result.get("cleanup_error"):
            print("Не завершена очистка тестового пространства", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
