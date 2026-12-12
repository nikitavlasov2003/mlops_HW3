import argparse
import secrets
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ["docker", "compose", "--project-name", "nimbus-support"]


def run(arguments):
    return subprocess.run(arguments, cwd=ROOT, check=False).returncode


def create_environment():
    path = ROOT / ".env"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    existing_names = {line.split("=", 1)[0].strip() for line in lines if "=" in line}
    changed = False
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, value = line.split("=", 1)
        if name in existing_names:
            continue
        if name == "POSTGRES_PASSWORD" or name.startswith("NIMBUS_TOKEN_"):
            value = secrets.token_urlsafe(24)
        lines.append(name + "=" + value)
        changed = True
    if changed:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("Обновлены локальные настройки", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Управление окружением NimbusDesk")
    parser.add_argument("command", choices=["up", "health", "seed", "test", "eval", "load", "release-check", "down", "clean"])
    parser.add_argument("--config", choices=["baseline", "candidate", "both"], default="baseline")
    args, extra = parser.parse_known_args()
    if args.command == "load" and args.config == "both":
        parser.error("Для нагрузки нужна одна выбранная конфигурация")
    if extra and args.command not in ("eval", "load", "release-check"):
        parser.error("Неизвестные параметры")
    if args.command in ("up", "test", "release-check"):
        create_environment()
    if args.command == "up":
        return run(COMPOSE + ["up", "--build", "--detach", "--wait", "--wait-timeout", "300"])
    if args.command == "health":
        return run(COMPOSE + ["exec", "-T", "app", "python", "-m", "app.health"])
    if args.command == "seed":
        result = run(COMPOSE + ["exec", "-T", "nimbus", "python", "-m", "nimbus.seed"])
        if result != 0:
            return result
        return run(COMPOSE + ["exec", "-T", "app", "python", "-m", "app.knowledge"])
    if args.command == "test":
        result = run(COMPOSE + ["run", "--build", "--rm", "--no-deps", "app", "python", "tools/validate_data.py"])
        if result != 0:
            return result
        result = run(COMPOSE + ["up", "--detach", "--wait", "--wait-timeout", "120", "postgres", "qdrant"])
        if result != 0:
            return result
        return run(COMPOSE + ["run", "--rm", "--no-deps", "app", "python", "-m", "unittest", "discover", "-s", "tests", "-v"])
    if args.command in ("eval", "load"):
        result = run(COMPOSE + ["up", "--detach", "--wait", "--wait-timeout", "120", "postgres", "qdrant", "mlflow"])
        if result != 0:
            return result
        module = "tools.evaluate"
        if args.command == "load":
            module = "tools.load"
        return run(COMPOSE + ["run", "--build", "--rm", "--no-deps", "--volume", str(ROOT / "reports") + ":/reports",
                   "app", "python", "-m", module, "--config", args.config] + extra)
    if args.command == "release-check":
        result = run([sys.executable, str(ROOT / "tools/manage.py"), "test"])
        if result != 0:
            return result
        return run(COMPOSE + ["run", "--rm", "--no-deps", "--volume", str(ROOT / "reports") + ":/reports",
                   "app", "python", "-m", "tools.release_check", "--functional-ok"] + extra)
    if args.command == "down":
        return run(COMPOSE + ["down"])
    return run(COMPOSE + ["down", "--volumes"])


if __name__ == "__main__":
    sys.exit(main())
