import asyncio
import json
import math
import os
from threading import Lock
import time

import httpx
import mlflow

COMPLETIONS_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
_rate_lock = Lock()
_next_requests = {}


class AgentError(Exception):
    pass


def reserve_request(model, requests_per_minute, deadline):
    if not requests_per_minute:
        return 0, 0
    with _rate_lock:
        now = time.monotonic()
        requested_at = max(now, _next_requests.get(model, 0))
        if requested_at >= deadline:
            raise AgentError("model_rate_wait_deadline")
        next_request = requested_at + 60 / requests_per_minute
        _next_requests[model] = next_request
    return requested_at - now, next_request


def rate_limit_info(response):
    names = ("retry-after", "x-ratelimit-limit-tokens", "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens",
             "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens")
    limits = {name: response.headers[name] for name in names if name in response.headers}
    if response.status_code == 429:
        try:
            details = response.json().get("error", {}).get("details", [])
            for detail in details:
                if detail.get("@type", "").endswith("RetryInfo"):
                    limits["retry-after"] = str(float(detail["retryDelay"].rstrip("s")))
                for violation in detail.get("violations", []):
                    if "perday" in violation.get("quotaId", "").lower():
                        limits["daily_limit_reached"] = True
        except (httpx.ResponseNotRead, ValueError, KeyError, TypeError, AttributeError):
            pass
    return limits


def make_payload(messages, tools, config):
    return {
        "model": config["model"], "messages": messages, "tools": tools,
        "tool_choice": "auto",
        "temperature": config["llm_temperature"],
        "reasoning_effort": config["llm_reasoning_effort"],
        "max_tokens": config["llm_max_output_tokens"],
        "stream": True, "stream_options": {"include_usage": True},
    }


async def stream_completion(client, messages, tools, config, metrics, deadline):
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise AgentError("model_not_configured")
    payload = make_payload(messages, tools, config)
    size = len(json.dumps(payload, ensure_ascii=False).encode())
    if size > config["agent_max_input_bytes"]:
        raise AgentError("input_budget_exceeded")
    for attempt in range(config["llm_attempts"]):
        if metrics["llm_calls"] >= config["agent_max_llm_calls"]:
            raise AgentError("llm_budget_exceeded")
        delay, next_request = reserve_request(config["model"], config.get("llm_requests_per_minute", 0), deadline)
        waiting_started = time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        metrics["provider_wait_seconds"] = metrics.get("provider_wait_seconds", 0) + time.monotonic() - waiting_started
        metrics["llm_calls"] += 1
        metrics["input_bytes"] += size
        started = time.monotonic()
        sent_text = False
        calls = {}
        text = ""
        finish_reason = None
        usage = None
        first_fragment = None
        retry_delay = config["retry_delay_seconds"]
        retryable = False
        provider_error = None
        with mlflow.start_span(name="llm_completion", span_type="LLM") as span:
            span.set_inputs(payload)
            try:
                async with client.stream(
                    "POST", COMPLETIONS_URL, json=payload,
                    headers={"Authorization": "Bearer " + key},
                    timeout=min(config["llm_timeout_seconds"], max(0.01, deadline - time.monotonic())),
                ) as response:
                    metrics["provider_limits"] = rate_limit_info(response)
                    metrics["provider_limits"]["client_next_request_monotonic"] = next_request
                    if response.status_code != 200:
                        await response.aread()
                        metrics["provider_limits"].update(rate_limit_info(response))
                        try:
                            error = response.json().get("error", {})
                            provider_error = {"http_status": response.status_code, "code": error.get("code"),
                                "type": error.get("type"), "status": error.get("status"),
                                "message": str(error.get("message", "")).replace(key, "[redacted]")[:500]}
                        except (ValueError, TypeError, AttributeError):
                            provider_error = {"http_status": response.status_code}
                        if response.status_code in (429, 500, 502, 503, 504):
                            retryable = True
                            try:
                                delay = float(metrics["provider_limits"].get("retry-after", retry_delay))
                                if math.isfinite(delay):
                                    retry_delay = max(retry_delay, delay)
                            except ValueError:
                                pass
                            code = "model_rate_limited" if response.status_code == 429 else "model_unavailable"
                            if metrics["provider_limits"].get("daily_limit_reached"):
                                retryable = False
                        else:
                            code = "model_request_rejected"
                        raise AgentError(code)
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            usage = chunk.get("usage") or usage
                            choices = chunk.get("choices", [])
                            if not choices:
                                continue
                            choice = choices[0]
                            delta = choice.get("delta", {})
                            if first_fragment is None and any(delta.get(name) for name in ("content", "reasoning", "tool_calls")):
                                first_fragment = time.monotonic() - started
                            content = delta.get("content") or ""
                            tool_parts = delta.get("tool_calls") or []
                            if content:
                                if calls:
                                    raise AgentError("mixed_model_response")
                                sent_text = True
                                text += content
                                yield {"kind": "text", "text": content}
                            for part in tool_parts:
                                if sent_text:
                                    raise AgentError("mixed_model_response")
                                index = part.get("index")
                                if index is None:
                                    for old_index, old_call in calls.items():
                                        if part.get("id") and old_call["id"] == part["id"]:
                                            index = old_index
                                            break
                                    if index is None:
                                        index = len(calls)
                                if index not in calls:
                                    if len(calls) >= config["agent_max_tool_calls"]:
                                        raise AgentError("tool_budget_exceeded")
                                    calls[index] = {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                                call = calls[index]
                                if part.get("id"):
                                    call["id"] = part["id"]
                                if part.get("extra_content"):
                                    call["extra_content"] = part["extra_content"]
                                function = part.get("function") or {}
                                call["function"]["name"] += function.get("name") or ""
                                call["function"]["arguments"] += function.get("arguments") or ""
                                if len(call["function"]["arguments"].encode()) > config["agent_max_input_bytes"]:
                                    raise AgentError("tool_arguments_too_large")
                            if choice.get("finish_reason"):
                                finish_reason = choice["finish_reason"]
                        except (ValueError, KeyError, TypeError, AttributeError):
                            raise AgentError("invalid_model_response") from None
                if finish_reason not in ("stop", "tool_calls"):
                    raise AgentError("output_limit" if finish_reason == "length" else "incomplete_model_response")
                tool_calls = [calls[index] for index in sorted(calls)]
                if tool_calls and any(not call["id"] or not call["function"]["name"] for call in tool_calls):
                    raise AgentError("invalid_model_response")
                if not tool_calls and not text.strip():
                    raise AgentError("empty_model_response")
                span.set_outputs({"text": text, "tool_calls": tool_calls, "usage": usage})
                metrics["model_calls"].append({"first_fragment_seconds": first_fragment,
                    "duration_seconds": time.monotonic() - started, "usage": usage, "finish_reason": finish_reason,
                    "input_bytes": size, "attempt": attempt + 1})
                if usage is None:
                    metrics["usage_complete"] = False
                else:
                    metrics["input_tokens"] += usage.get("prompt_tokens", 0)
                    metrics["output_tokens"] += usage.get("completion_tokens", 0)
                yield {"kind": "complete", "tool_calls": tool_calls, "text": text}
                return
            except httpx.RequestError:
                retryable = True
                code = "model_transport_error"
            except AgentError as error:
                code = str(error)
            failed = {"error": code, "partial_text": text, "duration_seconds": time.monotonic() - started,
                      "first_fragment_seconds": first_fragment, "usage": usage, "provider_error": provider_error,
                      "input_bytes": size, "attempt": attempt + 1}
            span.set_outputs(failed)
            metrics["model_calls"].append(failed)
            if usage is not None:
                metrics["input_tokens"] += usage.get("prompt_tokens", 0)
                metrics["output_tokens"] += usage.get("completion_tokens", 0)
        metrics["usage_complete"] = False
        if sent_text or not retryable or attempt == config["llm_attempts"] - 1 or retry_delay >= deadline - time.monotonic():
            raise AgentError(code)
        yield {"kind": "retry", "reason": code}
        await asyncio.sleep(retry_delay)
