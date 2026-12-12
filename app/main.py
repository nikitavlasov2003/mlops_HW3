import psycopg
import time
from uuid import UUID
from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.embeddings import EmbeddingError
from app.health import get_health
from app.knowledge import KnowledgeError, search_knowledge
from app.settings import load_config
from app.agent import agent_events, load_agent_configuration, replay_events
from app import memory, store
from nimbus.models import ConfirmationRequest
from nimbus.auth import get_identity

app = FastAPI(title="NimbusDesk Support")


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=load_config()["knowledge_query_characters"])


class KnowledgeSource(BaseModel):
    document_id: str
    version: int
    chunk_id: str
    title: str
    text: str
    score: float


class SearchResponse(BaseModel):
    chunks: list[KnowledgeSource]
    index_version: str
    trace_id: str


class DialogRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=load_config()["agent_message_characters"])


class MemoryValue(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    value: str = Field(min_length=1, max_length=load_config()["memory_fact_characters"])


class MemoryRequest(MemoryValue):
    memory_key: str = Field(min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9_-]+$")


@app.exception_handler(store.RequestError)
async def request_error(request, error):
    return JSONResponse({"detail": str(error)}, status_code=error.status)


@app.exception_handler(KnowledgeError)
async def knowledge_error(request, error):
    return JSONResponse({"detail": str(error)}, status_code=503)


@app.exception_handler(EmbeddingError)
async def embedding_error(request, error):
    status = 429 if error.code == "rate_limited" else 503
    return JSONResponse({"detail": error.code}, status_code=status)


@app.exception_handler(psycopg.Error)
async def database_error(request, error):
    return JSONResponse({"detail": "Хранилище недоступно"}, status_code=503)


@app.get("/health")
def health(check_model: bool = False):
    result = get_health(check_model=check_model)
    status_code = 200 if result["status"] == "ok" else 503
    return JSONResponse(result, status_code=status_code)


@app.post("/knowledge/search", response_model=SearchResponse)
def knowledge_search(body: SearchRequest, identity=Depends(get_identity)):
    return search_knowledge(identity, body.query)


@app.post("/dialogs", status_code=201)
def create_dialog(body: DialogRequest, identity=Depends(get_identity)):
    return store.create_dialog(identity)


@app.get("/memory")
def list_memory(identity=Depends(get_identity)):
    return memory.list_facts(identity)


@app.post("/memory")
def remember(body: MemoryRequest, identity=Depends(get_identity)):
    return memory.save_fact(identity, body.memory_key, body.value)


@app.post("/memory/search")
def recall(body: SearchRequest, identity=Depends(get_identity)):
    return memory.search_memory(identity, body.query)


@app.post("/memory/reindex")
def reindex_memory(body: DialogRequest, identity=Depends(get_identity)):
    return memory.rebuild_index(identity)


@app.put("/memory/{memory_id}")
def change_memory(memory_id: UUID, body: MemoryValue, identity=Depends(get_identity)):
    return memory.update_fact(identity, memory_id, body.value)


@app.delete("/memory/{memory_id}")
def forget_memory(memory_id: UUID, identity=Depends(get_identity)):
    return memory.delete_fact(identity, memory_id)


@app.get("/dialogs")
def list_dialogs(identity=Depends(get_identity)):
    return store.list_dialogs(identity)


@app.get("/dialogs/{dialog_id}")
def read_dialog(dialog_id: UUID, identity=Depends(get_identity)):
    return {"dialog_id": dialog_id, "messages": store.dialog_messages(dialog_id, identity)}


@app.get("/requests/{request_id}")
def read_request(request_id: UUID, identity=Depends(get_identity)):
    return store.get_request(request_id, identity)


def start_stream(request, dialog_id, identity, key, kind, text, proposal_id=None):
    started = time.monotonic()
    configuration = load_agent_configuration(load_config())
    row, replay = store.begin_request(dialog_id, identity, key, kind, text, proposal_id, configuration)
    if replay:
        events = replay_events(row)
    else:
        events = agent_events(request, row, identity, request.headers["authorization"], configuration, started)
    return StreamingResponse(events, media_type="text/event-stream", headers={
        "Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-Id": str(row["request_id"]),
    })


@app.post("/dialogs/{dialog_id}/messages")
def message(request: Request, dialog_id: UUID, body: MessageRequest,
            idempotency_key: str = Header(min_length=1, max_length=128), identity=Depends(get_identity)):
    return start_stream(request, dialog_id, identity, idempotency_key, "message", body.text)


@app.post("/dialogs/{dialog_id}/confirmations")
def confirmation(request: Request, dialog_id: UUID, body: ConfirmationRequest,
                 idempotency_key: str = Header(min_length=1, max_length=128), identity=Depends(get_identity)):
    text = "Подтверждение предложения " + str(body.proposal_id)
    return start_stream(request, dialog_id, identity, idempotency_key, "confirm", text, body.proposal_id)
