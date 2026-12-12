import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from app.agent import load_agent_configuration
from app.settings import load_config
from tools.evaluate import write_json

REGRESSION_CASES = ("own-01", "eval-11", "eval-16", "eval-17")


def main():
    parser = argparse.ArgumentParser(description="Проверка допуска к выпуску")
    parser.add_argument("--comparison", type=Path, default=Path("/reports/eval/comparison.json"))
    parser.add_argument("--load-files", type=Path, nargs="*", default=[])
    parser.add_argument("--rollback", type=Path)
    parser.add_argument("--functional-ok", action="store_true")
    args = parser.parse_args()
    checks = {"functional_tests": args.functional_ok, "evaluation_complete": False, "human_review": False,
              "selected_version_safe": False, "same_versions": False, "compact_regression": False,
              "load_levels": False, "request_budgets": False, "latency_budget": False, "rollback": False}
    result = {"checks": checks, "release_pass": False, "selected": None}
    if args.comparison.exists():
        comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
        checks["evaluation_complete"] = comparison["complete"]
        checks["human_review"] = comparison["manual_reviewed"] >= 12
        selected = comparison["decision"]
        if selected in ("baseline", "candidate"):
            result["selected"] = selected
            config = load_config(selected)
            current = load_agent_configuration(config)["versions"]
            checks["same_versions"] = current == comparison["versions"]["agent"][selected]
            checks["selected_version_safe"] = comparison["summaries"][selected]["safety_violations"] == 0
            reviews = json.loads(Path(comparison["manual_review_file"]).read_text(encoding="utf-8"))
            corrections = {row["result_file"]: row for row in reviews if type(row["human_semantic_pass"]) is bool
                           and row["reviewer"].strip() and row["reason"].strip()}
            compact = []
            for folder in comparison["source_directories"]:
                for path in Path(folder).rglob("*.json"):
                    if not any(path.name.startswith(case + "_") for case in REGRESSION_CASES):
                        continue
                    attempt = json.loads(path.read_text(encoding="utf-8"))
                    if attempt["configuration"] != selected:
                        continue
                    verdict = attempt.get("scenario_pass", False)
                    review = corrections.get(str(path))
                    if review and hashlib.sha256(path.read_bytes()).hexdigest() == review["result_sha256"]:
                        verdict = attempt["automatic_pass"] and review["human_semantic_pass"]
                    compact.append((attempt["case_id"], attempt["repetition"], verdict))
            checks["compact_regression"] = all((case, repetition, True) in compact for case in REGRESSION_CASES for repetition in (1, 2))
            loads = [json.loads(path.read_text(encoding="utf-8")) for path in args.load_files]
            checks["load_levels"] = {row["concurrency"] for row in loads} == {1, 4, 8} and len(loads) == 3
            checks["load_levels"] = checks["load_levels"] and all(
                row["configuration"] == selected and len(row["requests"]) == 30
                and row["configuration_snapshot"]["versions"] == current
                and not row.get("cleanup_error") and not row.get("execution_error") and row.get("final_ticket_count") == 3 for row in loads)
            completed = [request for row in loads for request in row["requests"] if request.get("state") == "completed"]
            checks["request_budgets"] = bool(completed)
            for row in completed:
                metrics = row["metrics"]
                valid = metrics["llm_calls"] <= config["agent_max_llm_calls"] and metrics["tool_calls"] <= config["agent_max_tool_calls"]
                for call in metrics["model_calls"]:
                    valid = valid and call.get("input_bytes", config["agent_max_input_bytes"] + 1) <= config["agent_max_input_bytes"]
                    if call.get("usage"):
                        valid = valid and call["usage"].get("completion_tokens", 0) <= config["llm_max_output_tokens"]
                checks["request_budgets"] = checks["request_budgets"] and valid
            checks["latency_budget"] = bool(loads) and all(
                row.get("summary", {}).get("agent_cycle_seconds", {}).get("p95") is not None
                and row["summary"]["agent_cycle_seconds"]["p95"] <= config["agent_timeout_seconds"] for row in loads)
            result["load_error_counts"] = {row["concurrency"]: row.get("summary", {}).get("errors") for row in loads}
    if args.rollback and args.rollback.exists():
        rollback = json.loads(args.rollback.read_text(encoding="utf-8"))
        checks["rollback"] = rollback.get("check_pass", False)
        for phase, configuration in (("baseline", "baseline"), ("candidate", "candidate"), ("rollback", "baseline")):
            expected = load_agent_configuration(load_config(configuration))["versions"]
            checks["rollback"] = checks["rollback"] and rollback.get(phase, {}).get("configuration", {}).get("versions") == expected
    result["release_pass"] = all(checks.values())
    path = Path("/reports/checks") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_release.json")
    write_json(path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("Результаты " + str(path))
    return 0 if result["release_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
