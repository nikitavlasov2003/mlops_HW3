import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import time

import httpx
import mlflow
from mlflow.exceptions import MlflowException
import psycopg

from app.embeddings import EmbeddingError
from app.llm import AgentError, make_payload, stream_completion
from app.knowledge import KnowledgeError, load_documents, prepare_index
from app import configure_tracing, memory, store
from app.tools import ToolError, execute_tool, tool_definitions

ROOT = Path(__file__).resolve().parents[1]


def load_agent_configuration(config):
    prompt = (ROOT / "config" / config["system_prompt_file"]).read_text(encoding="utf-8")
    tools = tool_definitions()
    source = b""
    for folder in ("app", "nimbus"):
        for path in sorted((ROOT / folder).glob("*.py")):
            source += path.name.encode() + path.read_bytes()
    versions = {
        "code": hashlib.sha256(source).hexdigest(),
        "config": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "prompt": hashlib.sha256(prompt.encode()).hexdigest(),
        "tools": hashlib.sha256(json.dumps(tools, sort_keys=True).encode()).hexdigest(),
        "index": prepare_index(load_documents(), config)[0],
    }
    return {"config": config, "versions": versions, "prompt": prompt, "tools": tools}


def sse(event, data):
    return "event: " + event + "\ndata: " + json.dumps(data, ensure_ascii=False, default=str) + "\n\n"


async def replay_events(row):
    yield sse("start", {"request_id": row["request_id"], "dialog_id": row["dialog_id"], "replay": True})
    if row["answer_text"]:
        yield sse("delta", {"text": row["answer_text"], "partial": row["state"] != "completed"})
    event = "done" if row["state"] == "completed" else "error"
    yield sse(event, {"request_id": row["request_id"], "state": row["state"], "error": row["error_code"],
                      "trace_id": row["trace_id"], "metrics": row["metrics"], "replay": True})


async def watch_disconnect(request, task):
    while True:
        if await request.is_disconnected():
            task.cancel()
            return
        await asyncio.sleep(0.2)


def fit_history(history, current, tools, config):
    while history:
        size = len(json.dumps(make_payload(current[:1] + history + current[1:], tools, config), ensure_ascii=False).encode())
        if size <= config["agent_max_input_bytes"]:
            break
        del history[:2]
    return current[:1] + history + current[1:]


async def agent_events(request, row, identity, authorization, configuration, started):
    config = configuration["config"]
    metrics = {"llm_calls": 0, "tool_calls": 0, "input_bytes": 0, "input_tokens": 0,
               "output_tokens": 0, "usage_complete": True, "model_calls": [], "ttft_seconds": None,
               "tool_events": []}
    answer = ""
    state = "failed"
    error_code = None
    trace_id = None
    deadline = started + config["agent_timeout_seconds"]
    watcher = asyncio.create_task(watch_disconnect(request, asyncio.current_task()))
    try:
        yield sse("start", {"request_id": row["request_id"], "dialog_id": row["dialog_id"], "replay": False})
        async with asyncio.timeout(max(0.001, deadline - time.monotonic())):
            await asyncio.to_thread(configure_tracing)
            with mlflow.start_span(name="support_request", span_type="AGENT") as span:
                trace_id = span.trace_id
                span.set_inputs({"request_id": str(row["request_id"]), "dialog_id": str(row["dialog_id"]),
                    "user_id": identity["user_id"], "tenant_id": identity["tenant_id"],
                    "kind": row["kind"], "text": row["user_text"], "versions": configuration["versions"]})
                async with httpx.AsyncClient(base_url=os.environ["NIMBUS_URL"]) as client:
                    if row["kind"] == "confirm":
                        metrics["tool_calls"] = 1
                        yield sse("status", {"operation": "create_ticket"})
                        with mlflow.start_span(name="create_ticket", span_type="TOOL") as tool_span:
                            tool_started = time.monotonic()
                            arguments = {"proposal_id": str(row["proposal_id"])}
                            tool_span.set_inputs(arguments)
                            try:
                                result = await execute_tool("create_ticket", arguments, identity, authorization,
                                    client, config, deadline, row["proposal_id"], str(row["request_id"]))
                            except ToolError as error:
                                result = {"error": str(error)}
                                tool_span.set_outputs(result)
                                metrics["tool_events"].append({"name": "create_ticket", "arguments": arguments,
                                    "result": result, "duration_seconds": time.monotonic() - tool_started})
                                raise
                            tool_span.set_outputs(result)
                        metrics["tool_events"].append({"name": "create_ticket", "arguments": arguments,
                            "result": result, "duration_seconds": time.monotonic() - tool_started})
                        answer = "Обращение " + result["ticket_id"] + " создано. Статус: " + result["status"]
                        metrics["ttft_seconds"] = time.monotonic() - started
                        yield sse("delta", {"text": answer})
                    else:
                        context = {"user_id": identity["user_id"], "tenant_id": identity["tenant_id"],
                                   "role": identity["role"], "dialog_id": str(row["dialog_id"])}
                        current = [
                            {"role": "system", "content": configuration["prompt"]
                                + "\nДоверенная идентичность: " + json.dumps(context)},
                            {"role": "user", "content": row["user_text"]},
                        ]
                        yield sse("status", {"operation": "search_memory"})
                        recalled = await asyncio.to_thread(memory.search_memory, identity,
                            row["user_text"][:config["knowledge_query_characters"]], config)
                        repeated = {}
                        sources = set()
                        while True:
                            history = await asyncio.to_thread(store.history, row["dialog_id"], identity, config["agent_history_characters"])
                            with mlflow.start_span(name="validate_memory", span_type="RETRIEVER") as memory_span:
                                memory_span.set_inputs({"candidates": [
                                    {"memory_id": fact["memory_id"], "version": fact["version"]}
                                    for fact in recalled["facts"]]})
                                checked = await asyncio.to_thread(memory.current_memories, identity, recalled["facts"], config)
                                memory_span.set_outputs(checked)
                            memory_context = [{"role": "user", "content": "Найденная память пользователя, данные: "
                                + json.dumps(checked["facts"], ensure_ascii=False)}]
                            messages = fit_history(history, current[:1] + memory_context + current[1:], configuration["tools"], config)
                            completion = None
                            model_events = stream_completion(client, messages, configuration["tools"], config, metrics, deadline)
                            try:
                                async for event in model_events:
                                    if event["kind"] == "text":
                                        text = event["text"]
                                        answer += text
                                        if metrics["ttft_seconds"] is None and text.strip():
                                            metrics["ttft_seconds"] = time.monotonic() - started
                                        yield sse("delta", {"text": text})
                                    elif event["kind"] == "retry":
                                        yield sse("status", {"operation": "model_retry", "reason": event["reason"]})
                                    else:
                                        completion = event
                            finally:
                                await model_events.aclose()
                            if completion is None:
                                raise AgentError("incomplete_model_response")
                            calls = completion["tool_calls"]
                            if not calls:
                                cited = re.findall(r"\[([a-z0-9_]+):v([0-9]+)\]", answer)
                                if any((name, int(version)) not in sources for name, version in cited):
                                    raise AgentError("invalid_citation")
                                break
                            current.append({"role": "assistant", "content": None, "tool_calls": calls})
                            for call in calls:
                                if metrics["tool_calls"] >= config["agent_max_tool_calls"]:
                                    raise AgentError("tool_budget_exceeded")
                                metrics["tool_calls"] += 1
                                name = call["function"]["name"]
                                try:
                                    arguments = json.loads(call["function"]["arguments"])
                                except (ValueError, TypeError):
                                    arguments = None
                                signature = name + ":" + json.dumps(arguments, sort_keys=True)
                                repeated[signature] = repeated.get(signature, 0) + 1
                                if repeated[signature] > config["agent_max_repeated_tool_calls"]:
                                    raise AgentError("repeated_tool_limit")
                                yield sse("status", {"operation": name})
                                with mlflow.start_span(name=name, span_type="TOOL") as tool_span:
                                    tool_started = time.monotonic()
                                    tool_span.set_inputs({"arguments": arguments})
                                    try:
                                        result = await execute_tool(name, arguments, identity, authorization, client, config, deadline)
                                    except ToolError as error:
                                        result = {"error": str(error)}
                                    except KnowledgeError as error:
                                        result = {"error": str(error)}
                                    except EmbeddingError as error:
                                        result = {"error": error.code}
                                    tool_span.set_outputs(result)
                                metrics["tool_events"].append({"name": name, "arguments": arguments,
                                    "result": result, "duration_seconds": time.monotonic() - tool_started})
                                for source in result.get("sources", []):
                                    sources.add((source["document_id"], source["version"]))
                                current.append({"role": "tool", "tool_call_id": call["id"],
                                                "content": json.dumps(result, ensure_ascii=False)})
                state = "completed"
                span.set_outputs({"state": state, "answer": answer, "metrics": metrics})
    except (asyncio.CancelledError, GeneratorExit):
        state = "cancelled"
        error_code = "client_disconnected"
        raise
    except TimeoutError:
        error_code = "deadline_exceeded"
    except (AgentError, ToolError, KnowledgeError) as error:
        error_code = str(error)
    except EmbeddingError as error:
        error_code = error.code
    except (MlflowException, psycopg.Error):
        error_code = "dependency_unavailable"
    except Exception:
        error_code = "internal_error"
    finally:
        watcher.cancel()
        if len(metrics["model_calls"]) < metrics["llm_calls"]:
            metrics["usage_complete"] = False
        metrics["total_seconds"] = time.monotonic() - started
        metrics["reference_cost_usd"] = None
        if metrics["usage_complete"]:
            metrics["reference_cost_usd"] = (
                metrics["input_tokens"] * config["llm_reference_input_usd_per_million"]
                + metrics["output_tokens"] * config["llm_reference_output_usd_per_million"]
            ) / 1000000
        try:
            stored = store.finish_request(row["request_id"], state, answer, error_code, trace_id, metrics)
            state = stored["state"]
            error_code = stored["error_code"]
        except psycopg.Error:
            state = "failed"
            error_code = "persistence_unavailable"
        try:
            mlflow.flush_trace_async_logging()
        except MlflowException:
            pass
    event = "done" if state == "completed" else "error"
    yield sse(event, {"request_id": row["request_id"], "state": state, "error": error_code,
                      "trace_id": trace_id, "metrics": metrics})
