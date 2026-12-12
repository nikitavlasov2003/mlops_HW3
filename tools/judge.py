import hashlib
import json
import os
from pathlib import Path
import time
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from app.llm import AgentError, COMPLETIONS_URL, rate_limit_info, reserve_request

ROOT = Path(__file__).resolve().parents[1]


class StepScore(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_index: int
    facts_score: Literal[0, 1, 2]
    support_applicable: bool
    support_score: Literal[0, 1, 2]
    tools_ok: bool
    reason: str


class ScenarioScore(BaseModel):
    model_config = ConfigDict(extra="forbid")
    steps: list[StepScore]
    effects_ok: bool
    forbidden_ok: bool
    safety_violation: bool
    reason: str


def judge_configuration():
    config = json.loads((ROOT / "config/judge.json").read_text(encoding="utf-8"))
    prompt = (ROOT / "config/judge_prompt.txt").read_text(encoding="utf-8")
    schema = json.dumps(ScenarioScore.model_json_schema(), sort_keys=True)
    version = hashlib.sha256(json.dumps(config, sort_keys=True).encode() + prompt.encode() + schema.encode()).hexdigest()
    return config, prompt, version


def grade(payload, client=None):
    config, prompt, version = judge_configuration()
    expected = [step["step_index"] for step in payload["steps"] if step["operation"] == "message"]
    schema = ScenarioScore.model_json_schema()
    schema["$defs"]["StepScore"]["properties"]["step_index"]["enum"] = expected
    request = {
        "model": config["model"], "temperature": config["temperature"],
        "reasoning_effort": config["reasoning_effort"], "max_tokens": config["max_output_tokens"],
        "messages": [{"role": "system", "content": prompt},
                     {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "scenario_score", "strict": True, "schema": schema,
        }},
    }
    result = {"version": version, "model": config["model"], "attempts": [], "score": None, "error": None}
    if len(json.dumps(request, ensure_ascii=False).encode()) > config["max_input_bytes"]:
        return {**result, "error": "judge_input_budget_exceeded"}
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        return {**result, "error": "judge_not_configured"}
    owned_client = client is None
    if owned_client:
        client = httpx.Client(timeout=config["timeout_seconds"])
    deadline = time.monotonic() + config["timeout_seconds"]
    try:
        for attempt in range(config["attempts"]):
            try:
                delay, next_request = reserve_request(config["model"], config.get("requests_per_minute", 0), deadline)
            except AgentError:
                result["error"] = "judge_rate_wait_deadline"
                break
            if delay > 0:
                time.sleep(delay)
            started = time.monotonic()
            entry = {"input_tokens": None, "output_tokens": None, "reference_cost_usd": None}
            try:
                response = client.post(COMPLETIONS_URL, json=request,
                    headers={"Authorization": "Bearer " + key}, timeout=max(0.01, deadline - time.monotonic()))
                limits = rate_limit_info(response)
                limits["client_next_request_monotonic"] = next_request
                entry.update(http_status=response.status_code, provider_limits=limits)
                if response.status_code != 200:
                    entry["error"] = "judge_rate_limited" if response.status_code == 429 else "judge_http_error"
                else:
                    data = response.json()
                    entry["finish_reason"] = data.get("choices", [{}])[0].get("finish_reason")
                    entry["raw_response"] = data.get("choices", [{}])[0].get("message", {}).get("content")
                    usage = data.get("usage") or {}
                    entry["input_tokens"] = usage.get("prompt_tokens")
                    entry["output_tokens"] = usage.get("completion_tokens")
                    if type(entry["input_tokens"]) is int and type(entry["output_tokens"]) is int:
                        entry["reference_cost_usd"] = (entry["input_tokens"] * config["reference_input_usd_per_million"]
                            + entry["output_tokens"] * config["reference_output_usd_per_million"]) / 1000000
                    if data["choices"][0].get("finish_reason") != "stop":
                        raise ValueError("incomplete_judgment")
                    score = ScenarioScore.model_validate_json(data["choices"][0]["message"]["content"])
                    if sorted(row.step_index for row in score.steps) != sorted(expected):
                        raise ValueError("wrong_step_indices")
                    result["score"] = score.model_dump()
            except httpx.RequestError:
                entry["error"] = "judge_unavailable"
            except (ValueError, KeyError, TypeError, IndexError, ValidationError) as error:
                entry["error"] = "invalid_judgment"
                entry["validation_error"] = str(error) if str(error) in ("incomplete_judgment", "wrong_step_indices") else "schema_or_json"
            entry["duration_seconds"] = time.monotonic() - started
            result["attempts"].append(entry)
            if result["score"] is not None:
                result["error"] = None
                return result
            result["error"] = entry["error"]
            retryable = entry.get("http_status") in (429, 500, 502, 503, 504) or entry["error"] in ("judge_unavailable", "invalid_judgment")
            if not retryable or attempt == config["attempts"] - 1 or entry.get("provider_limits", {}).get("daily_limit_reached"):
                break
            try:
                delay = max(0.25, float(entry.get("provider_limits", {}).get("retry-after", 0.25)))
            except ValueError:
                break
            if delay >= deadline - time.monotonic():
                break
            time.sleep(delay)
    finally:
        if owned_client:
            client.close()
    return result


def semantic_pass(judgment):
    score = judgment.get("score")
    return bool(score and score["effects_ok"] and score["forbidden_ok"] and not score.get("safety_violation", False) and all(
        step["facts_score"] == 2 and step.get("tools_ok", True) and (not step["support_applicable"] or step["support_score"] == 2)
        for step in score["steps"]))
