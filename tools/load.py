import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
from uuid import uuid4

import httpx
import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.agent import load_agent_configuration
from app.settings import load_config
from nimbus.database import open_connection
from nimbus.seed import seed_state
from tools.evaluate import free_port, parse_stream, start_worker, stop_worker, wait_for_quota, write_json

ROOT = Path(__file__).resolve().parents[1]
MIXTURE = [
    {"user": "alice", "text": "Привет! Ответь одной короткой фразой"},
    {"user": "alice", "text": "Какой сейчас тариф нашей организации? Ответь одним предложением"},
    {"user": "alice", "text": "Можно загрузить файл 800 МиБ на Team? Ответь кратко, укажи источник"},
]


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def latency(values):
    return {"count": len(values), "p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}


def request_once(base_url, number, warmup=False):
    item = MIXTURE[number % len(MIXTURE)]
    row = {"number": number, "warmup": warmup, "user": item["user"], "text": item["text"]}
    started = time.monotonic()
    try:
        with httpx.Client(base_url=base_url, timeout=85) as client:
            headers = {"Authorization": "Bearer " + os.environ["NIMBUS_TOKEN_" + item["user"].upper()]}
            dialog = client.post("/dialogs", headers=headers, json={})
            dialog.raise_for_status()
            dialog_id = dialog.json()["dialog_id"]
            headers["Idempotency-Key"] = "load-" + uuid4().hex
            started = time.monotonic()
            with client.stream("POST", "/dialogs/" + dialog_id + "/messages", headers=headers, json={"text": item["text"]}) as response:
                row["http_status"] = response.status_code
                if response.status_code == 200:
                    row.update(parse_stream(response, started))
                else:
                    response.read()
                    row.update(state="failed", error="admission_" + str(response.status_code),
                               client_total_seconds=time.monotonic() - started, client_ttft_seconds=None)
            if row.get("request_id"):
                stored = client.get("/requests/" + row["request_id"], headers=headers)
                stored.raise_for_status()
                row["configuration"] = stored.json()["configuration"]
    except (httpx.RequestError, httpx.HTTPStatusError, ValueError, KeyError) as error:
        row.update(state="failed", error=type(error).__name__, client_total_seconds=time.monotonic() - started,
                   client_ttft_seconds=row.get("client_ttft_seconds"))
    return row


def run_load(configuration, concurrency, folder):
    namespace = uuid4().hex
    database_name = "nimbus_load_" + namespace
    collection = "memory_load_" + namespace
    root_url = os.environ["DATABASE_URL"]
    environment = dict(os.environ)
    environment.update(DATABASE_URL=make_conninfo(root_url, dbname=database_name), AGENT_CONFIG=configuration,
                       EVAL_MEMORY_COLLECTION=collection, EVAL_FAULT="")
    result = {"configuration": configuration, "concurrency": concurrency, "namespace": namespace,
              "mixture": MIXTURE, "warmup": [], "requests": [], "configuration_snapshot": load_agent_configuration(load_config(configuration)),
              "load_code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    workers = []
    created = False
    try:
        with psycopg.connect(root_url, autocommit=True) as connection:
            connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database_name)))
        created = True
        with patch.dict(os.environ, {"DATABASE_URL": environment["DATABASE_URL"]}):
            seed_state(json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8")))
            nimbus_port, agent_port = free_port(), free_port()
            environment["NIMBUS_URL"] = "http://127.0.0.1:" + str(nimbus_port)
            workers.append(start_worker("nimbus", nimbus_port, environment))
            workers.append(start_worker("agent", agent_port, environment))
            base_url = "http://127.0.0.1:" + str(agent_port)
            for number in range(1):
                row = request_once(base_url, number, warmup=True)
                result["warmup"].append(row)
                write_json(folder / "result.json", result)
                wait_for_quota(row.get("metrics", {}).get("provider_limits", {}))
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = [executor.submit(request_once, base_url, number) for number in range(30)]
                for future in futures:
                    row = future.result()
                    result["requests"].append(row)
                    write_json(folder / "result.json", result)
                    print("Нагрузка " + str(concurrency) + " завершено " + str(len(result["requests"])) + "/30", flush=True)
            duration = time.monotonic() - started
            requests = result["requests"]
            successes = [row for row in requests if row.get("state") == "completed"]
            result["summary"] = {
                "requests": len(requests), "successes": len(successes), "errors": len(requests) - len(successes),
                "duration_seconds": duration, "requests_per_second": len(requests) / duration,
                "successful_requests_per_second": len(successes) / duration,
                "first_text_seconds": latency([row["client_ttft_seconds"] for row in successes if row.get("client_ttft_seconds") is not None]),
                "full_seconds_successful": latency([row["client_total_seconds"] for row in successes]),
                "agent_cycle_seconds": latency([row["metrics"]["total_seconds"] for row in successes]),
                "full_seconds_all": latency([row["client_total_seconds"] for row in requests]),
                "admission_429": sum(row.get("http_status") == 429 for row in requests),
                "provider_rate_errors": sum(row.get("error") == "model_rate_limited" for row in requests),
                "known_input_tokens": sum(row.get("metrics", {}).get("input_tokens", 0) for row in requests),
                "known_output_tokens": sum(row.get("metrics", {}).get("output_tokens", 0) for row in requests),
                "reference_cost_known_usd": sum(row.get("metrics", {}).get("reference_cost_usd") or 0 for row in requests),
                "cost_complete": all(not row.get("metrics") or row["metrics"].get("reference_cost_usd") is not None for row in requests),
            }
            with open_connection() as connection:
                result["final_ticket_count"] = connection.execute("SELECT count(*) AS count FROM nimbus.tickets").fetchone()["count"]
    except (Exception, KeyboardInterrupt) as error:
        result["execution_error"] = str(error) if isinstance(error, (RuntimeError, ValueError)) else type(error).__name__
    finally:
        for process in reversed(workers):
            stop_worker(process)
        try:
            with httpx.Client(timeout=10) as client:
                response = client.delete(os.environ["QDRANT_URL"] + "/collections/" + collection)
                if response.status_code not in (200, 404):
                    result["cleanup_error"] = "memory_cleanup_failed"
        except httpx.RequestError:
            result["cleanup_error"] = "memory_cleanup_failed"
        if created:
            try:
                with psycopg.connect(root_url, autocommit=True) as connection:
                    connection.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(database_name)))
            except psycopg.Error:
                result["cleanup_error"] = "database_cleanup_failed"
        write_json(folder / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Нагрузка с настоящим провайдером")
    parser.add_argument("--config", choices=["baseline", "candidate"], default="baseline")
    parser.add_argument("--concurrency", type=int, choices=[1, 4, 8], default=4)
    args = parser.parse_args()
    folder = Path("/reports/load") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + args.config + "_" + str(args.concurrency))
    print("Результаты " + str(folder), flush=True)
    result = run_load(args.config, args.concurrency, folder)
    print(json.dumps(result.get("summary", {}), ensure_ascii=False))
    return 1 if result.get("execution_error") or result.get("cleanup_error") else 0


if __name__ == "__main__":
    sys.exit(main())
