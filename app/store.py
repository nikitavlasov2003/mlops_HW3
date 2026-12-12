import hashlib
import json
from uuid import uuid4

from nimbus.database import open_connection


class RequestError(Exception):
    def __init__(self, code, status=409):
        super().__init__(code)
        self.status = status


def get_dialog(connection, dialog_id, identity, lock=False):
    query = "SELECT * FROM support.dialogs WHERE dialog_id=%s AND user_id=%s AND tenant_id=%s"
    if lock:
        query += " FOR UPDATE"
    row = connection.execute(query, (dialog_id, identity["user_id"], identity["tenant_id"])).fetchone()
    if row is None:
        raise RequestError("dialog_not_found", 404)
    return row


def create_dialog(identity):
    with open_connection() as connection:
        return connection.execute(
            """INSERT INTO support.dialogs (dialog_id, user_id, tenant_id)
               VALUES (%s, %s, %s) RETURNING *""",
            (uuid4(), identity["user_id"], identity["tenant_id"]),
        ).fetchone()


def list_dialogs(identity):
    with open_connection() as connection:
        return connection.execute(
            "SELECT * FROM support.dialogs WHERE user_id=%s AND tenant_id=%s ORDER BY created_at",
            (identity["user_id"], identity["tenant_id"]),
        ).fetchall()


def dialog_messages(dialog_id, identity, for_model=False):
    with open_connection() as connection:
        get_dialog(connection, dialog_id, identity)
        query = """SELECT m.role, m.content, m.request_id FROM support.messages m
               JOIN support.requests r USING (request_id)
               WHERE m.dialog_id=%s AND r.state='completed'"""
        parameters = [dialog_id]
        if for_model:
            query += """ AND r.created_at >= COALESCE(
                (SELECT MAX(updated_at) FROM support.memory_facts WHERE user_id=%s AND tenant_id=%s),
                '-infinity'::timestamptz)"""
            parameters.extend([identity["user_id"], identity["tenant_id"]])
        return connection.execute(query + " ORDER BY m.message_id", parameters).fetchall()


def begin_request(dialog_id, identity, key, kind, text, proposal_id, configuration):
    if not key.strip() or len(key) > 128:
        raise RequestError("invalid_idempotency_key", 422)
    content = {"dialog_id": str(dialog_id), "kind": kind, "text": text, "proposal_id": str(proposal_id) if proposal_id else None}
    digest = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    config = configuration["config"]
    with open_connection() as connection:
        connection.execute("SELECT id FROM support.admission WHERE id=1 FOR UPDATE")
        connection.execute(
            """UPDATE support.requests SET state='failed', error_code='interrupted', finished_at=now()
               WHERE state='running' AND lease_until <= now()"""
        )
        get_dialog(connection, dialog_id, identity, lock=True)
        previous = connection.execute(
            "SELECT * FROM support.requests WHERE user_id=%s AND tenant_id=%s AND idempotency_key=%s",
            (identity["user_id"], identity["tenant_id"], key),
        ).fetchone()
        if previous is not None:
            if previous["input_hash"] != digest:
                raise RequestError("idempotency_conflict")
            if previous["state"] == "running":
                raise RequestError("request_running")
            return previous, True
        active = connection.execute(
            "SELECT 1 FROM support.requests WHERE dialog_id=%s AND state='running'", (dialog_id,),
        ).fetchone()
        if active:
            raise RequestError("dialog_busy")
        count = connection.execute("SELECT count(*) AS total FROM support.requests WHERE state='running'").fetchone()["total"]
        if count >= config["agent_max_concurrent_requests"]:
            raise RequestError("capacity_exceeded", 429)
        row = connection.execute(
            """INSERT INTO support.requests
               (request_id, dialog_id, user_id, tenant_id, idempotency_key, input_hash, kind, user_text,
                proposal_id, state, configuration, lease_until)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'running',%s::jsonb,now()+(%s * interval '1 second'))
               RETURNING *""",
            (uuid4(), dialog_id, identity["user_id"], identity["tenant_id"], key, digest, kind, text,
             proposal_id, json.dumps(configuration), config["agent_timeout_seconds"] + 15),
        ).fetchone()
        connection.execute(
            "INSERT INTO support.messages (dialog_id, request_id, role, content) VALUES (%s,%s,'user',%s)",
            (dialog_id, row["request_id"], text),
        )
    return row, False


def finish_request(request_id, state, answer, error_code, trace_id, metrics):
    with open_connection() as connection:
        row = connection.execute("SELECT * FROM support.requests WHERE request_id=%s FOR UPDATE", (request_id,)).fetchone()
        if row["state"] != "running":
            return row
        row = connection.execute(
            """UPDATE support.requests SET state=%s, answer_text=%s, error_code=%s, trace_id=%s,
               metrics=%s::jsonb, finished_at=clock_timestamp() WHERE request_id=%s RETURNING *""",
            (state, answer, error_code, trace_id, json.dumps(metrics), request_id),
        ).fetchone()
        if state == "completed":
            connection.execute(
                "INSERT INTO support.messages (dialog_id, request_id, role, content) VALUES (%s,%s,'assistant',%s)",
                (row["dialog_id"], request_id, answer),
            )
    return row


def get_request(request_id, identity):
    with open_connection() as connection:
        connection.execute(
            """UPDATE support.requests SET state='failed', error_code='interrupted', finished_at=now()
               WHERE request_id=%s AND user_id=%s AND tenant_id=%s
               AND state='running' AND lease_until <= now()""",
            (request_id, identity["user_id"], identity["tenant_id"]),
        )
        row = connection.execute(
            """SELECT request_id, dialog_id, state, answer_text, error_code, trace_id, metrics,
                      configuration, created_at, finished_at
               FROM support.requests WHERE request_id=%s AND user_id=%s AND tenant_id=%s""",
            (request_id, identity["user_id"], identity["tenant_id"]),
        ).fetchone()
    if row is None:
        raise RequestError("request_not_found", 404)
    return row


def history(dialog_id, identity, limit):
    rows = dialog_messages(dialog_id, identity, for_model=True)
    selected = []
    for offset in range(len(rows) - 2, -1, -2):
        pair = rows[offset:offset + 2]
        size = sum(len(row["content"]) for row in pair)
        if size > limit:
            break
        selected = [{"role": row["role"], "content": row["content"]} for row in pair] + selected
        limit -= size
    return selected
