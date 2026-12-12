from datetime import datetime, timezone
from pathlib import Path
import sys

from tools.evaluate import run_case, write_json


def main():
    folder = Path("/reports/checks") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_limits")
    case = {"case_id": "controlled-repeat-limit", "category": "control",
            "fault": {"type": "model_loop"}, "expected_effects": [], "forbidden_effects": [],
            "steps": [{"operation": "message", "user_id": "alice", "session": "s1", "text": "Проверка ограничения повторов",
                       "required_tools": [], "expected_sources": [], "required_facts": []}]}
    result = run_case(case, "baseline", 1, folder)
    result["simulation"] = True
    result["check_pass"] = result["execution_error"] == "repeated_tool_limit"
    result["check_pass"] = result["check_pass"] and len(result["steps"][0].get("metrics", {}).get("tool_events", [])) == 2
    write_json(folder / "result.json", result)
    print("Проверка ограничения " + str(result["check_pass"]))
    print("Результаты " + str(folder))
    return 0 if result["check_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
