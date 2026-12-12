import json
import os
from pathlib import Path


def load_config(name=None):
    if name is None:
        name = os.environ.get("AGENT_CONFIG", "baseline")
    if name not in ("baseline", "candidate"):
        raise ValueError("Неизвестная конфигурация")
    path = Path(__file__).resolve().parents[1] / "config" / (name + ".json")
    return json.loads(path.read_text(encoding="utf-8"))
