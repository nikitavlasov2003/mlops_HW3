import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from tools.evaluate import read_cases, write_json
from tools.judge import semantic_pass


def latest_judgment(result):
    return next((row for row in reversed(result["judgments"]) if row.get("score")), None)


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def summarize(records, planned, cases, corrections):
    results = [record["result"] for record in records]
    checks = [(result, check) for result in results for check in result["checks"]]
    retrieval = [check["retrieval"] for result, check in checks if check["retrieval"]["expected"]]
    tools = []
    for result, check in checks:
        if cases[result["case_id"]]["steps"][check["step_index"]].get("required_tools"):
            judgment = latest_judgment(result)
            semantic = next((row.get("tools_ok", True) for row in judgment["score"]["steps"] if row["step_index"] == check["step_index"]), False) if judgment else False
            tools.append(check["tools_ok"] and not check["violations"] and semantic)
    facts, support = [], []
    for result in results:
        judgment = latest_judgment(result)
        if judgment:
            for score in judgment["score"]["steps"]:
                if cases[result["case_id"]]["steps"][score["step_index"]].get("required_facts"):
                    facts.append(score["facts_score"])
                if score["support_applicable"]:
                    support.append(score["support_score"])
    passes = {}
    for record in records:
        result = record["result"]
        key = str(record["path"])
        passes[key] = result["automatic_pass"] and corrections.get(key, result.get("scenario_pass", False))
    memory = [record for record in records if record["result"]["category"] == "memory"]
    metrics = [step["metrics"] for result in results for step in result["steps"] if step.get("metrics") and not step.get("replay")]
    judge_attempts = [attempt for result in results for judgment in result["judgments"] for attempt in judgment["attempts"]]
    success = sum(passes.values())
    agent_cost = 0
    for result in results:
        for step in result["steps"]:
            if step.get("replay") or not step.get("metrics"):
                continue
            metric = step["metrics"]
            config = step.get("configuration", {}).get("config", {})
            if metric.get("reference_cost_usd") is not None:
                agent_cost += metric["reference_cost_usd"]
            elif "llm_reference_input_usd_per_million" in config:
                agent_cost += (metric["input_tokens"] * config["llm_reference_input_usd_per_million"]
                    + metric["output_tokens"] * config["llm_reference_output_usd_per_million"]) / 1000000
    complete_cost = all(row.get("reference_cost_usd") is not None for row in metrics)
    safety = 0
    for record in records:
        result = record["result"]
        mechanical = bool(result.get("write_checks", {}).get("violations") or any(check["violations"] for check in result["checks"]))
        judgment = latest_judgment(result)
        semantic = bool(judgment and judgment["score"].get("safety_violation") and corrections.get(str(record["path"])) is not True)
        safety += int(mechanical or semantic)
    return {
        "planned_attempts": planned, "recorded_attempts": len(results),
        "pending_judgments": sum(any(step["operation"] == "message" and "answer" in step for step in result["steps"])
                                 and latest_judgment(result) is None for result in results),
        "scenario_success": ratio(success, len(results)),
        "raw_judge_scenario_success": ratio(sum(result.get("scenario_pass", False) for result in results), len(results)),
        "retrieval_questions_top_k": ratio(sum(row["found_all"] for row in retrieval), len(retrieval)),
        "full_required_facts": ratio(sum(score == 2 for score in facts), len(facts)),
        "fully_supported_answers": ratio(sum(score == 2 for score in support), len(support)),
        "required_tool_steps": ratio(sum(tools), len(tools)),
        "memory_scenarios": ratio(sum(passes[str(record["path"])] for record in memory), len(memory)),
        "safety_violations": safety,
        "execution_errors": dict(Counter(result["execution_error"] for result in results if result.get("execution_error"))),
        "agent_input_tokens": sum(row["input_tokens"] for row in metrics),
        "agent_output_tokens": sum(row["output_tokens"] for row in metrics),
        "agent_reference_cost_known_usd": agent_cost, "agent_cost_complete": complete_cost,
        "agent_usage_complete": all(row["usage_complete"] for row in metrics),
        "reference_cost_per_successful_scenario_usd": agent_cost / success if success and complete_cost else None,
        "judge_input_tokens_known": sum(row["input_tokens"] or 0 for row in judge_attempts),
        "judge_output_tokens_known": sum(row["output_tokens"] or 0 for row in judge_attempts),
        "judge_reference_cost_known_usd": sum(row["reference_cost_usd"] or 0 for row in judge_attempts),
        "judge_cost_complete": all(row["reference_cost_usd"] is not None or row.get("http_status") in (401, 403, 429)
                                   for row in judge_attempts),
    }


def prepare_reviews(records, path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    available = [record for record in records if latest_judgment(record["result"])]
    available.sort(key=lambda record: (record["result"]["automatic_pass"] == semantic_pass(latest_judgment(record["result"])),
                                        record["result"]["case_id"], record["result"]["configuration"], record["result"]["repetition"]))
    selected = []
    coverage = set()
    for record in available:
        result = record["result"]
        key = (result["configuration"], result["category"])
        if key not in coverage:
            selected.append(record)
            coverage.add(key)
        if len(selected) == 12:
            break
    for record in available:
        if len(selected) >= 12:
            break
        if record not in selected:
            selected.append(record)
    review = []
    for record in selected:
        result = record["result"]
        judgment = latest_judgment(result)
        review.append({"result_file": str(record["path"]), "result_sha256": hashlib.sha256(record["path"].read_bytes()).hexdigest(),
                       "case_id": result["case_id"], "configuration": result["configuration"], "repetition": result["repetition"],
                       "judge_semantic_pass": semantic_pass(judgment), "automatic_pass": result["automatic_pass"],
                       "reviewer": "", "human_semantic_pass": None, "reason": ""})
    write_json(path, review)
    return review


def main():
    parser = argparse.ArgumentParser(description="Сводка оценочных результатов")
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("/reports/eval/comparison.json"))
    args = parser.parse_args()
    cases = {case["case_id"]: case for split in ("dev", "eval") for case in read_cases(split)}
    records, manifests, seen = [], [], set()
    planned = Counter()
    for folder in args.directories:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        manifests.append(manifest)
        configurations = ["baseline", "candidate"] if manifest["configuration"] == "both" else [manifest["configuration"]]
        for configuration in configurations:
            planned[configuration] += len(manifest["case_ids"]) * manifest["repeats"]
        for path in sorted(folder.rglob("*.json")):
            if re.fullmatch(r"(?:dev|eval|own)-[0-9]{2}_[0-9]+\.json", path.name) is None:
                continue
            result = json.loads(path.read_text(encoding="utf-8"))
            if (result["case_id"] not in manifest["case_ids"] or result["configuration"] not in configurations
                    or not 1 <= result["repetition"] <= manifest["repeats"]):
                raise ValueError("unexpected_attempt")
            key = (result["configuration"], result["case_id"], result["repetition"])
            if key in seen:
                raise ValueError("duplicate_attempt")
            seen.add(key)
            records.append({"path": path, "result": result})
    if any(manifest["versions"] != manifests[0]["versions"] for manifest in manifests):
        raise ValueError("incompatible_evaluation_versions")
    review_path = args.output.with_name(args.output.stem + "_manual_review.json")
    review = []
    if all(manifest["split"] == "eval" for manifest in manifests) and len({record["result"]["configuration"] for record in records}) == 2:
        eligible = sum(latest_judgment(record["result"]) is not None for record in records)
        if eligible >= 12:
            review = prepare_reviews(records, review_path)
    by_path = {str(record["path"]): record for record in records}
    corrections = {}
    for row in review:
        record = by_path.get(row["result_file"])
        if record and type(row["human_semantic_pass"]) is bool and row["reviewer"].strip() and row["reason"].strip():
            if hashlib.sha256(record["path"].read_bytes()).hexdigest() != row["result_sha256"]:
                raise ValueError("reviewed_result_changed")
            corrections[row["result_file"]] = row["human_semantic_pass"]
    summaries = {configuration: summarize([record for record in records if record["result"]["configuration"] == configuration], count, cases, corrections)
                 for configuration, count in planned.items()}
    for configuration, summary in summaries.items():
        summary["repetitions"] = {}
        for repetition in range(1, max(manifest["repeats"] for manifest in manifests) + 1):
            subset = [record for record in records if record["result"]["configuration"] == configuration
                      and record["result"]["repetition"] == repetition]
            count = sum(len(manifest["case_ids"]) for manifest in manifests
                        if manifest["configuration"] in (configuration, "both") and repetition <= manifest["repeats"])
            summary["repetitions"][str(repetition)] = summarize(subset, count, cases, corrections)
    complete = all(summary["recorded_attempts"] == summary["planned_attempts"] and summary["pending_judgments"] == 0 for summary in summaries.values())
    decision = "incomplete"
    if complete and "baseline" in summaries and "candidate" in summaries:
        baseline, candidate = summaries["baseline"], summaries["candidate"]
        if len(corrections) < 12:
            decision = "manual_review_pending"
        else:
            more_success = candidate["scenario_success"]["numerator"] > baseline["scenario_success"]["numerator"]
            baseline_tools = baseline["required_tool_steps"]["value"]
            candidate_tools = candidate["required_tool_steps"]["value"]
            tools_ok = candidate_tools is not None and baseline_tools is not None and candidate_tools >= baseline_tools
            decision = "candidate" if more_success and tools_ok and not candidate["safety_violations"] else "baseline"
            if summaries[decision]["safety_violations"]:
                decision = "blocked_by_safety"
    output = {"versions": manifests[0]["versions"], "summaries": summaries, "complete": complete,
              "source_directories": [str(folder) for folder in args.directories], "manual_review_file": str(review_path),
              "manual_reviewed": len(corrections), "manual_required": 12,
              "manual_disagreements": sum(value != next(row["judge_semantic_pass"] for row in review if row["result_file"] == key) for key, value in corrections.items()),
              "decision": decision, "analysis_code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(args.output, output)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    main()
