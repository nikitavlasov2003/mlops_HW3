import json
import sys
from pathlib import Path

import psycopg

from nimbus.database import open_connection

ROOT = Path(__file__).resolve().parents[1]


def seed_state(state):
    with open_connection() as connection:
        connection.execute((ROOT / "infra" / "nimbus.sql").read_text(encoding="utf-8"))
        connection.execute((ROOT / "infra" / "support.sql").read_text(encoding="utf-8"))
        for account in state["accounts"]:
            connection.execute(
                """INSERT INTO nimbus.accounts
                   (tenant_id, name, plan, region, storage_used_gib, storage_limit_gib)
                   VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                (account["tenant_id"], account["name"], account["plan"], account["region"],
                 account["storage_used_gib"], account["storage_limit_gib"]),
            )
        for identity in state["identities"]:
            connection.execute(
                """INSERT INTO nimbus.identities (user_id, tenant_id, role)
                   VALUES (%s, %s, %s) ON CONFLICT DO NOTHING""",
                (identity["user_id"], identity["tenant_id"], identity["role"]),
            )
        for status in state["service_statuses"]:
            connection.execute(
                """INSERT INTO nimbus.service_statuses (service_id, region, status, incident_id, description)
                   VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                (status["service_id"], status["region"], status["status"],
                 status["incident_id"], status["description"]),
            )
        for ticket in state["tickets"]:
            connection.execute(
                """INSERT INTO nimbus.tickets
                   (ticket_id, user_id, tenant_id, service_id, subject, description, priority, status)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                (ticket["ticket_id"], ticket["user_id"], ticket["tenant_id"], ticket["service_id"],
                 ticket["subject"], ticket["description"], ticket["priority"], ticket["status"]),
            )
        counts = {}
        for table in ("accounts", "identities", "service_statuses", "tickets"):
            row = connection.execute("SELECT count(*) AS total FROM nimbus." + table).fetchone()
            counts[table] = row["total"]
    return counts


def main():
    try:
        state = json.loads((ROOT / "data" / "service_state.json").read_text(encoding="utf-8"))
        counts = seed_state(state)
    except (psycopg.Error, OSError, ValueError, KeyError) as error:
        print("Ошибка загрузки: " + type(error).__name__)
        return 1
    print(json.dumps(counts, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
