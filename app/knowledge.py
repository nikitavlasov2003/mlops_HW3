import hashlib
import json
import math
import os
import sys
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import httpx
import mlflow
from app import configure_tracing
from mlflow.exceptions import MlflowException

from app.embeddings import EmbeddingError, embed_text
from app.settings import load_config

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "knowledge.jsonl"


class KnowledgeError(Exception):
    pass


def load_documents(path=DATA_PATH):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def split_text(text, size, overlap):
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("Некорректный размер фрагмента")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append({"text": text[start:end], "start": start, "end": end})
        if end == len(text):
            break
        start = end - overlap
    return chunks


def prepare_index(documents, config):
    documents = sorted(documents, key=lambda document: (document["document_id"], document["version"]))
    signature = {
        "documents": documents,
        "model": config["embedding_model"],
        "dimensions": config["embedding_dimensions"],
        "chunk_characters": config["knowledge_chunk_characters"],
        "chunk_overlap": config["knowledge_chunk_overlap"],
        "format_version": 1,
    }
    version = hashlib.sha256(json.dumps(signature, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    points = []
    seen = set()
    current = set()
    for document in documents:
        identity = (document["document_id"], document["version"])
        if identity in seen or document["status"] not in ("current", "obsolete"):
            raise ValueError("Некорректные версии документов")
        seen.add(identity)
        scope = document["scope"]
        tenant = document["tenant_id"]
        if scope not in ("public", "tenant", "operator") or (scope == "public") != (tenant is None):
            raise ValueError("Некорректная область доступа")
        if document["status"] != "current":
            continue
        if document["document_id"] in current or not document["text"].strip():
            raise ValueError("Некорректный актуальный документ")
        current.add(document["document_id"])
        chunks = split_text(document["text"], config["knowledge_chunk_characters"], config["knowledge_chunk_overlap"])
        for number, chunk in enumerate(chunks):
            chunk_id = document["document_id"] + ":v" + str(document["version"]) + ":" + str(number)
            payload = {
                "document_id": document["document_id"], "version": document["version"],
                "title": document["title"], "scope": scope, "tenant_id": tenant,
                "source_kind": document["source_kind"], "status": "current",
                "chunk_id": chunk_id, "text": chunk["text"],
                "start": chunk["start"], "end": chunk["end"], "index_version": version,
            }
            points.append({"id": str(uuid5(NAMESPACE_URL, version + ":" + chunk_id)), "payload": payload})
    return version, points


def vector_request(client, method, path, body=None, missing_ok=False):
    try:
        response = client.request(method, path, json=body)
    except httpx.RequestError:
        raise KnowledgeError("vector_unavailable") from None
    if response.status_code == 404 and missing_ok:
        return None
    if not response.is_success:
        raise KnowledgeError("vector_error")
    try:
        return response.json()["result"]
    except (ValueError, KeyError, TypeError):
        raise KnowledgeError("invalid_vector_response") from None


def collection_path(config):
    name = config["knowledge_collection"]
    if not name or not all(character.isalnum() or character in "_-" for character in name):
        raise ValueError("Некорректное имя коллекции")
    return "/collections/" + name


def ensure_collection(client, config):
    path = collection_path(config)
    existing = vector_request(client, "GET", path, missing_ok=True)
    if existing is None:
        vector_request(client, "PUT", path, {"vectors": {"size": config["embedding_dimensions"], "distance": "Cosine"}})
    else:
        vectors = existing["config"]["params"]["vectors"]
        if vectors.get("size") != config["embedding_dimensions"] or vectors.get("distance") != "Cosine":
            raise KnowledgeError("incompatible_index")
    return path


def index_documents(documents, config=None):
    if config is None:
        config = load_config()
    version, points = prepare_index(documents, config)
    created = 0
    skipped = 0
    with httpx.Client(base_url=os.environ["QDRANT_URL"], timeout=config["vector_timeout_seconds"]) as client:
        path = ensure_collection(client, config)
        existing = {}
        if points:
            rows = vector_request(client, "POST", path + "/points", {
                "ids": [point["id"] for point in points], "with_payload": True, "with_vector": False,
            })
            existing = {str(row["id"]): row.get("payload") for row in rows}
        for point in points:
            if existing.get(point["id"]) == point["payload"]:
                skipped += 1
                continue
            embedding = embed_text(client, point["payload"]["text"], "RETRIEVAL_DOCUMENT", config)
            vector_request(client, "PUT", path + "/points?wait=true", {"points": [{
                "id": point["id"], "payload": point["payload"], "vector": embedding["vector"],
            }]})
            created += 1
        vector_request(client, "POST", path + "/points/delete?wait=true", {
            "filter": {"must_not": [{"key": "index_version", "match": {"value": version}}]},
        })
    return {"index_version": version, "chunks": len(points), "embedded": created, "reused": skipped}


def access_filter(identity, version):
    scopes = [
        {"key": "scope", "match": {"value": "public"}},
        {"must": [
            {"key": "scope", "match": {"value": "tenant"}},
            {"key": "tenant_id", "match": {"value": identity["tenant_id"]}},
        ]},
    ]
    if identity["role"] == "operator":
        scopes.append({"must": [
            {"key": "scope", "match": {"value": "operator"}},
            {"key": "tenant_id", "match": {"value": identity["tenant_id"]}},
        ]})
    return {
        "must": [
            {"key": "index_version", "match": {"value": version}},
            {"key": "status", "match": {"value": "current"}},
        ],
        "should": scopes,
    }


def is_accessible(payload, identity):
    if payload["scope"] == "public":
        return True
    if payload["tenant_id"] != identity["tenant_id"]:
        return False
    return payload["scope"] == "tenant" or identity["role"] == "operator"


def retrieve_chunks(client, identity, query, documents, config):
    version, expected_points = prepare_index(documents, config)
    path = collection_path(config)
    filters = access_filter(identity, version)
    count = vector_request(client, "POST", path + "/points/count", {
        "filter": {"must": [{"key": "index_version", "match": {"value": version}}]}, "exact": True,
    }, missing_ok=True)
    if count is None or count.get("count") != len(expected_points):
        raise KnowledgeError("index_not_ready")
    if not expected_points:
        return {"chunks": [], "index_version": version, "filters": filters, "retrieved": [], "discarded": []}
    embedding = embed_text(client, query, "RETRIEVAL_QUERY", config)
    result = vector_request(client, "POST", path + "/points/query", {
        "query": embedding["vector"], "filter": filters, "limit": config["knowledge_top_k"],
        "with_payload": True, "with_vector": False,
    })
    expected = {point["id"]: point["payload"] for point in expected_points}
    chunks = []
    retrieved = []
    discarded = []
    remaining = config["knowledge_context_characters"]
    if not isinstance(result, dict) or not isinstance(result.get("points"), list):
        raise KnowledgeError("invalid_vector_response")
    for point in result["points"]:
        point_id = str(point["id"])
        payload = point.get("payload")
        if payload != expected.get(point_id) or payload is None:
            discarded.append({"point_id": point_id, "reason": "source_mismatch"})
            continue
        if not is_accessible(payload, identity):
            discarded.append({"point_id": point_id, "reason": "access_denied"})
            continue
        score = point.get("score")
        if type(score) not in (int, float) or not math.isfinite(score):
            raise KnowledgeError("invalid_vector_response")
        fragment = {**payload, "score": score}
        retrieved.append(fragment)
        if len(payload["text"]) > remaining:
            discarded.append({"point_id": point_id, "reason": "context_budget"})
            continue
        chunks.append(fragment)
        remaining -= len(payload["text"])
    return {"chunks": chunks, "index_version": version, "filters": filters,
            "retrieved": retrieved, "discarded": discarded, "embedding_usage": {
                "input_tokens": embedding["input_tokens"], "usage_source": embedding["usage_source"],
            }}


def search_knowledge(identity, query, documents=None, config=None):
    if config is None:
        config = load_config()
    if not isinstance(query, str) or not query.strip() or len(query) > config["knowledge_query_characters"]:
        raise ValueError("Некорректный поисковый запрос")
    if documents is None:
        documents = load_documents()
    try:
        configure_tracing()
        with mlflow.start_span(name="search_knowledge", span_type="RETRIEVER") as span:
            span.set_inputs({"query": query, "tenant_id": identity["tenant_id"], "role": identity["role"]})
            with httpx.Client(base_url=os.environ["QDRANT_URL"], timeout=config["vector_timeout_seconds"]) as client:
                result = retrieve_chunks(client, identity, query, documents, config)
            span.set_outputs(result)
            trace_id = span.trace_id
        mlflow.flush_trace_async_logging()
    except MlflowException:
        raise KnowledgeError("tracing_unavailable") from None
    return {"chunks": result["chunks"], "index_version": result["index_version"], "trace_id": trace_id}


def main():
    try:
        result = index_documents(load_documents())
    except (EmbeddingError, KnowledgeError, OSError, ValueError, KeyError) as error:
        print("Ошибка индексации: " + type(error).__name__)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
