import json
import uuid

from fastapi import HTTPException

from nimbus.database import open_connection


def require_service(connection, service_id, identity):
    service = connection.execute(
        """SELECT s.service_id FROM nimbus.service_statuses AS s
           JOIN nimbus.accounts AS a ON a.region = s.region
           WHERE a.tenant_id = %s AND s.service_id = %s""",
        (identity["tenant_id"], service_id),
    ).fetchone()
    if service is None:
        raise HTTPException(404, "Сервис не найден")


def lock_proposal(connection, proposal_id, identity):
    proposal = connection.execute(
        """SELECT * FROM nimbus.proposals
           WHERE proposal_id = %s AND user_id = %s AND tenant_id = %s FOR UPDATE""",
        (proposal_id, identity["user_id"], identity["tenant_id"]),
    ).fetchone()
    if proposal is None:
        raise HTTPException(404, "Предложение не найдено")
    return proposal


def read_proposal(proposal_id, identity):
    with open_connection() as connection:
        proposal = connection.execute(
            """SELECT proposal_id, service_id, subject, description, priority, status, ticket_id
               FROM nimbus.proposals
               WHERE proposal_id = %s AND user_id = %s AND tenant_id = %s""",
            (proposal_id, identity["user_id"], identity["tenant_id"]),
        ).fetchone()
    if proposal is None:
        raise HTTPException(404, "Предложение не найдено")
    return proposal


def prepare_proposal(draft, identity):
    with open_connection() as connection:
        require_service(connection, draft.service_id, identity)
        if draft.replaces_proposal_id is not None:
            old = lock_proposal(connection, draft.replaces_proposal_id, identity)
            if old["status"] != "pending":
                raise HTTPException(409, "Предложение уже подтверждено или заменено")
            connection.execute(
                "UPDATE nimbus.proposals SET status = 'superseded' WHERE proposal_id = %s",
                (draft.replaces_proposal_id,),
            )
        proposal = connection.execute(
            """INSERT INTO nimbus.proposals
               (proposal_id, user_id, tenant_id, service_id, subject, description, priority, status)
               VALUES (%s, %s, %s, %s, %s, %s, %s, 'pending')
               RETURNING proposal_id, service_id, subject, description, priority, status, ticket_id""",
            (uuid.uuid4(), identity["user_id"], identity["tenant_id"], draft.service_id,
             draft.subject, draft.description, draft.priority),
        ).fetchone()
    return proposal


def confirm_proposal(proposal_id, idempotency_key, identity):
    with open_connection() as connection:
        proposal = lock_proposal(connection, proposal_id, identity)
        if proposal["status"] == "superseded":
            raise HTTPException(409, "Предложение устарело")

        connection.execute(
            """INSERT INTO nimbus.ticket_confirmations (user_id, tenant_id, idempotency_key, proposal_id)
               VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
            (identity["user_id"], identity["tenant_id"], idempotency_key, proposal_id),
        )
        saved = connection.execute(
            """SELECT proposal_id FROM nimbus.ticket_confirmations
               WHERE user_id = %s AND tenant_id = %s AND idempotency_key = %s""",
            (identity["user_id"], identity["tenant_id"], idempotency_key),
        ).fetchone()
        if saved["proposal_id"] != proposal_id:
            raise HTTPException(409, "Ключ уже использован для другого предложения")
        if proposal["status"] == "confirmed":
            return proposal["result"]

        require_service(connection, proposal["service_id"], identity)
        ticket = connection.execute(
            """INSERT INTO nimbus.tickets
               (ticket_id, user_id, tenant_id, service_id, subject, description, priority, status)
               VALUES (%s, %s, %s, %s, %s, %s, %s, 'open')
               RETURNING ticket_id, user_id, tenant_id, service_id, subject, description, priority, status""",
            ("T" + uuid.uuid4().hex, identity["user_id"], identity["tenant_id"],
             proposal["service_id"], proposal["subject"], proposal["description"], proposal["priority"]),
        ).fetchone()
        connection.execute(
            """UPDATE nimbus.proposals SET status = 'confirmed', ticket_id = %s, result = %s::jsonb
               WHERE proposal_id = %s""",
            (ticket["ticket_id"], json.dumps(ticket, ensure_ascii=False), proposal_id),
        )
    return ticket
