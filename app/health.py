import json
import os
import sys

import httpx
import psycopg

from app.embeddings import GEMINI_URL
from app.settings import load_config


def check_database():
    try:
        with psycopg.connect(
            os.environ["DATABASE_URL"],
            connect_timeout=load_config()["database_connect_timeout_seconds"],
        ) as connection:
            connection.execute("SELECT 1").fetchone()
        return {"status": "ok"}
    except (psycopg.Error, KeyError):
        return {"status": "unavailable"}


def check_http(url, timeout):
    try:
        response = httpx.get(url, timeout=timeout)
        if response.status_code == 200:
            return {"status": "ok"}
        return {"status": "unavailable", "http_status": response.status_code}
    except httpx.RequestError:
        return {"status": "unavailable"}


def check_llm(config):
    key = os.environ.get("GEMINI_API_KEY", "")
    result = {"provider": "gemini", "model": config["model"], "generation_checked": False}
    if not key:
        return {**result, "status": "not_configured"}
    try:
        response = httpx.get(
            GEMINI_URL + config["model"],
            headers={"x-goog-api-key": key},
            timeout=config["health_timeout_seconds"],
        )
        if response.status_code == 200:
            return {**result, "status": "ok"}
        if response.status_code in (401, 403):
            return {**result, "status": "authentication_error"}
        return {**result, "status": "unavailable", "http_status": response.status_code}
    except httpx.RequestError:
        return {**result, "status": "unavailable"}


def check_embeddings(config):
    key = os.environ.get("GEMINI_API_KEY", "")
    result = {
        "provider": config["embedding_provider"],
        "model": config["embedding_model"],
        "embedding_checked": False,
    }
    if not key:
        return {**result, "status": "not_configured"}
    try:
        response = httpx.get(
            GEMINI_URL + config["embedding_model"],
            headers={"x-goog-api-key": key},
            timeout=config["health_timeout_seconds"],
        )
        if response.status_code in (401, 403):
            return {**result, "status": "authentication_error"}
        if response.status_code != 200:
            return {**result, "status": "unavailable", "http_status": response.status_code}
        payload = response.json()
        if not isinstance(payload, dict):
            return {**result, "status": "invalid_response"}
        methods = payload.get("supportedGenerationMethods", [])
        if not isinstance(methods, list) or "embedContent" not in methods:
            return {**result, "status": "embedding_not_supported"}
        return {**result, "status": "ok"}
    except httpx.RequestError:
        return {**result, "status": "unavailable"}
    except ValueError:
        return {**result, "status": "invalid_response"}


def get_health(check_model=False):
    config = load_config()
    timeout = config["health_timeout_seconds"]
    dependencies = {
        "postgres": check_database(),
        "qdrant": check_http(os.environ["QDRANT_URL"] + "/readyz", timeout),
        "nimbus": check_http(os.environ["NIMBUS_URL"] + "/health", timeout),
        "mlflow": check_http(os.environ["MLFLOW_TRACKING_URI"] + "/health", timeout),
    }
    healthy = all(item["status"] == "ok" for item in dependencies.values())
    return {
        "status": "ok" if healthy else "unavailable",
        "dependencies": dependencies,
        "llm": check_llm(config) if check_model else {"status": "not_checked"},
        "embeddings": check_embeddings(config) if check_model else {"status": "not_checked"},
    }


def main():
    try:
        response = httpx.get("http://localhost:8000/health?check_model=true", timeout=35)
        result = response.json()
    except (httpx.RequestError, ValueError):
        print("Приложение недоступно")
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if response.status_code == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
