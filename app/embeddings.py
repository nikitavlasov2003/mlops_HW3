import json
import math
import os
import sys

import httpx

from app.settings import load_config

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/"


class EmbeddingError(Exception):
    def __init__(self, code, http_status=None):
        super().__init__(code)
        self.code = code
        self.http_status = http_status


def embed_text(client, text, task_type, config=None):
    if config is None:
        config = load_config()
    if task_type not in ("RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT"):
        raise EmbeddingError("invalid_task_type")
    if not isinstance(text, str) or not text.strip():
        raise EmbeddingError("empty_input")
    input_bytes = len(text.encode("utf-8"))
    if input_bytes > config["embedding_max_input_bytes"]:
        raise EmbeddingError("input_too_large")
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise EmbeddingError("not_configured")

    try:
        response = client.post(
            GEMINI_URL + config["embedding_model"] + ":embedContent",
            headers={"x-goog-api-key": key},
            json={
                "model": "models/" + config["embedding_model"],
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
                "outputDimensionality": config["embedding_dimensions"],
            },
            timeout=config["embedding_timeout_seconds"],
        )
    except httpx.TimeoutException:
        raise EmbeddingError("timeout") from None
    except httpx.RequestError:
        raise EmbeddingError("provider_unavailable") from None

    if response.status_code != 200:
        code = "provider_error"
        if response.status_code in (401, 403):
            code = "access_denied"
        elif response.status_code == 400:
            code = "invalid_request"
        elif response.status_code == 404:
            code = "model_not_found"
        elif response.status_code == 429:
            code = "rate_limited"
        elif response.status_code >= 500:
            code = "provider_unavailable"
        raise EmbeddingError(code, response.status_code)

    try:
        payload = response.json()
        values = payload["embedding"]["values"]
        if not isinstance(values, list) or len(values) != config["embedding_dimensions"]:
            raise ValueError()
        vector = []
        squared_length = 0.0
        for value in values:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError()
            vector.append(float(value))
            squared_length += value * value
        length = math.sqrt(squared_length)
        if length == 0 or not math.isfinite(length):
            raise ValueError()
    except (ValueError, KeyError, TypeError, OverflowError):
        raise EmbeddingError("invalid_response") from None

    normalized_vector = []
    for value in vector:
        normalized_vector.append(value / length)

    usage = payload.get("usageMetadata", {})
    input_tokens = usage.get("promptTokenCount") if isinstance(usage, dict) else None
    if type(input_tokens) is not int or input_tokens < 0:
        input_tokens = None
    return {
        "vector": normalized_vector,
        "model": config["embedding_model"],
        "dimensions": len(normalized_vector),
        "input_bytes": input_bytes,
        "input_tokens": input_tokens,
        "usage_source": "provider" if input_tokens is not None else "not_reported",
    }


def main():
    try:
        with httpx.Client() as client:
            result = embed_text(client, "Как загрузить файл в NimbusDesk?", "RETRIEVAL_QUERY")
    except EmbeddingError as error:
        print(json.dumps({"status": "error", "error": error.code, "http_status": error.http_status}))
        return 1
    vector = result.pop("vector")
    result["status"] = "ok"
    result["vector_norm"] = math.sqrt(sum(value * value for value in vector))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
