import hashlib
import json
import math
import os
from uuid import UUID, uuid4

import httpx
import mlflow
from app import configure_tracing
from mlflow.exceptions import MlflowException

from app.embeddings import EmbeddingError, embed_text
from app.knowledge import KnowledgeError, collection_path, ensure_collection, vector_request
from app.settings import load_config
from app.store import RequestError
from nimbus.database import open_connection


def memory_config(config):
    return {**config, "knowledge_collection": config["memory_collection"]}


def index_version(config):
    settings = {"model": config["embedding_model"], "dimensions": config["embedding_dimensions"], "format": 1}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def point_payload(fact, config):
    return {"memory_id": str(fact["memory_id"]), "user_id": fact["user_id"],
            "tenant_id": fact["tenant_id"], "version": fact["version"], "index_version": index_version(config)}


def list_facts(identity, include_deleted=False):
    with open_connection() as connection:
        rows = connection.execute(
            """SELECT * FROM support.memory_facts WHERE user_id=%s AND tenant_id=%s
               AND (NOT deleted OR %s) ORDER BY memory_key""",
            (identity["user_id"], identity["tenant_id"], include_deleted),
        ).fetchall()
    return rows


def get_fact(identity, memory_id, include_deleted=False):
    with open_connection() as connection:
        row = connection.execute(
            """SELECT * FROM support.memory_facts WHERE memory_id=%s AND user_id=%s AND tenant_id=%s
               AND (NOT deleted OR %s)""",
            (memory_id, identity["user_id"], identity["tenant_id"], include_deleted),
        ).fetchone()
    return row


def sync_fact(client, fact, config):
    path = ensure_collection(client, memory_config(config))
    point_id = str(fact["memory_id"])
    if fact["deleted"]:
        vector_request(client, "POST", path + "/points/delete?wait=true", {"points": [point_id]})
        return False
    payload = point_payload(fact, config)
    existing = vector_request(client, "POST", path + "/points", {
        "ids": [point_id], "with_payload": True, "with_vector": False,
    })
    if existing and existing[0].get("payload") == payload:
        return False
    embedding = embed_text(client, fact["value"], "RETRIEVAL_DOCUMENT", config)
    vector_request(client, "PUT", path + "/points?wait=true", {"points": [{
        "id": point_id, "payload": payload, "vector": embedding["vector"],
    }]})
    return True


def sync_saved_fact(fact, config):
    try:
        with httpx.Client(base_url=os.environ["QDRANT_URL"], timeout=config["vector_timeout_seconds"]) as client:
            sync_fact(client, fact, config)
        return {**fact, "index_status": "ready"}
    except (KnowledgeError, EmbeddingError) as error:
        code = error.code if isinstance(error, EmbeddingError) else str(error)
        return {**fact, "index_status": "pending", "index_error": code}


def save_fact(identity, memory_key, value, config=None):
    if config is None:
        config = load_config()
    with open_connection() as connection:
        row = connection.execute(
            """INSERT INTO support.memory_facts (memory_id, user_id, tenant_id, memory_key, value)
               VALUES (%s,%s,%s,%s,%s)
               ON CONFLICT (user_id, tenant_id, memory_key) DO UPDATE
               SET value=EXCLUDED.value, version=memory_facts.version+1, deleted=false,
                   updated_at=clock_timestamp() RETURNING *""",
            (uuid4(), identity["user_id"], identity["tenant_id"], memory_key, value),
        ).fetchone()
    return sync_saved_fact(row, config)


def update_fact(identity, memory_id, value, config=None):
    if config is None:
        config = load_config()
    with open_connection() as connection:
        row = connection.execute(
            """UPDATE support.memory_facts SET value=%s, version=version+1, updated_at=clock_timestamp()
               WHERE memory_id=%s AND user_id=%s AND tenant_id=%s AND NOT deleted RETURNING *""",
            (value, memory_id, identity["user_id"], identity["tenant_id"]),
        ).fetchone()
    if row is None:
        raise RequestError("memory_not_found", 404)
    return sync_saved_fact(row, config)


def delete_fact(identity, memory_id, config=None):
    if config is None:
        config = load_config()
    with open_connection() as connection:
        row = connection.execute(
            """UPDATE support.memory_facts SET value='', version=version+CASE WHEN deleted THEN 0 ELSE 1 END,
                   deleted=true, updated_at=clock_timestamp()
               WHERE memory_id=%s AND user_id=%s AND tenant_id=%s RETURNING *""",
            (memory_id, identity["user_id"], identity["tenant_id"]),
        ).fetchone()
    if row is None:
        raise RequestError("memory_not_found", 404)
    return sync_saved_fact(row, config)


def rebuild_index(identity, config=None):
    if config is None:
        config = load_config()
    facts = list_facts(identity, include_deleted=True)
    embedded = 0
    with httpx.Client(base_url=os.environ["QDRANT_URL"], timeout=config["vector_timeout_seconds"]) as client:
        ensure_collection(client, memory_config(config))
        for fact in facts:
            embedded += int(sync_fact(client, fact, config))
    return {"facts": sum(not fact["deleted"] for fact in facts), "embedded": embedded,
            "deleted": sum(fact["deleted"] for fact in facts), "index_version": index_version(config)}


def current_memories(identity, candidates, config):
    facts = []
    discarded = []
    remaining = config["memory_context_characters"]
    for candidate in candidates:
        fact = get_fact(identity, candidate["memory_id"])
        if fact is None or fact["version"] != candidate["version"]:
            discarded.append({"memory_id": candidate["memory_id"], "reason": "not_current_or_not_owned"})
            continue
        size = len(fact["memory_key"]) + len(fact["value"])
        if size > remaining:
            discarded.append({"memory_id": candidate["memory_id"], "reason": "context_budget"})
            continue
        facts.append({"memory_id": str(fact["memory_id"]), "memory_key": fact["memory_key"],
                      "value": fact["value"], "version": fact["version"], "score": candidate["score"]})
        remaining -= size
    return {"facts": facts, "discarded": discarded}


def retrieve_memory(client, identity, query, config):
    filters = {"must": [
        {"key": "user_id", "match": {"value": identity["user_id"]}},
        {"key": "tenant_id", "match": {"value": identity["tenant_id"]}},
        {"key": "index_version", "match": {"value": index_version(config)}},
    ]}
    if not list_facts(identity):
        return {"facts": [], "discarded": [], "filters": filters}
    path = collection_path(memory_config(config))
    if vector_request(client, "GET", path, missing_ok=True) is None:
        raise KnowledgeError("memory_index_not_ready")
    embedding = embed_text(client, query, "RETRIEVAL_QUERY", config)
    result = vector_request(client, "POST", path + "/points/query", {
        "query": embedding["vector"], "filter": filters, "limit": config["memory_top_k"],
        "with_payload": True, "with_vector": False,
    })
    if not isinstance(result, dict) or not isinstance(result.get("points"), list):
        raise KnowledgeError("invalid_vector_response")
    candidates = []
    for point in result["points"]:
        payload = point.get("payload") or {}
        score = point.get("score")
        try:
            memory_id = str(UUID(str(point["id"])))
        except (ValueError, KeyError, TypeError):
            continue
        if (payload.get("memory_id") != memory_id or payload.get("user_id") != identity["user_id"]
                or payload.get("tenant_id") != identity["tenant_id"]
                or payload.get("index_version") != index_version(config)):
            continue
        if type(score) not in (int, float) or not math.isfinite(score):
            raise KnowledgeError("invalid_vector_response")
        candidates.append({"memory_id": memory_id, "version": payload.get("version"), "score": score})
    current = current_memories(identity, candidates, config)
    return {**current, "filters": filters, "embedding_usage": {
        "input_tokens": embedding["input_tokens"], "usage_source": embedding["usage_source"],
    }}


def search_memory(identity, query, config=None):
    if config is None:
        config = load_config()
    try:
        configure_tracing()
        with mlflow.start_span(name="search_memory", span_type="RETRIEVER") as span:
            span.set_inputs({"query": query, "user_id": identity["user_id"], "tenant_id": identity["tenant_id"],
                             "index_version": index_version(config)})
            with httpx.Client(base_url=os.environ["QDRANT_URL"], timeout=config["vector_timeout_seconds"]) as client:
                result = retrieve_memory(client, identity, query, config)
            span.set_outputs(result)
            trace_id = span.trace_id
        mlflow.flush_trace_async_logging()
    except MlflowException:
        raise KnowledgeError("tracing_unavailable") from None
    return {**result, "trace_id": trace_id}
