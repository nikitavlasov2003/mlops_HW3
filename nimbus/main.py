import psycopg
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse

from app.health import check_database
from nimbus.auth import get_identity
from nimbus.database import open_connection
from nimbus.models import (
    AccountResponse, ConfirmationRequest, ProposalRequest, ProposalResponse,
    ServiceStatusResponse, TicketResponse,
)
from nimbus.proposals import confirm_proposal, prepare_proposal, read_proposal

app = FastAPI(title="NimbusDesk API")


@app.exception_handler(psycopg.Error)
async def database_error(request, error):
    return JSONResponse({"detail": "Хранилище недоступно"}, status_code=503)


@app.get("/health")
def health():
    result = check_database()
    status_code = 200 if result["status"] == "ok" else 503
    return JSONResponse(result, status_code=status_code)


@app.get("/account", response_model=AccountResponse)
def get_account(identity=Depends(get_identity)):
    with open_connection() as connection:
        account = connection.execute(
            """SELECT tenant_id, name, plan, region, storage_used_gib, storage_limit_gib
               FROM nimbus.accounts WHERE tenant_id = %s""",
            (identity["tenant_id"],),
        ).fetchone()
    if account is None:
        raise HTTPException(404, "Организация не найдена")
    return account


@app.get("/services/{service_id}/status", response_model=ServiceStatusResponse)
def get_service_status(service_id: str, identity=Depends(get_identity)):
    with open_connection() as connection:
        status = connection.execute(
            """SELECT s.service_id, s.region, s.status, s.incident_id, s.description
               FROM nimbus.service_statuses AS s
               JOIN nimbus.accounts AS a ON a.region = s.region
               WHERE a.tenant_id = %s AND s.service_id = %s""",
            (identity["tenant_id"], service_id),
        ).fetchone()
    if status is None:
        raise HTTPException(404, "Сервис не найден")
    return status


@app.get("/tickets/{ticket_id}", response_model=TicketResponse)
def get_ticket(ticket_id: str, identity=Depends(get_identity)):
    with open_connection() as connection:
        ticket = connection.execute(
            """SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status
               FROM nimbus.tickets
               WHERE ticket_id = %s AND tenant_id = %s
                 AND (user_id = %s OR %s = 'operator')""",
            (ticket_id, identity["tenant_id"], identity["user_id"], identity["role"]),
        ).fetchone()
    if ticket is None:
        raise HTTPException(404, "Обращение не найдено")
    return ticket


@app.post("/proposals", response_model=ProposalResponse, status_code=201)
def propose_ticket(draft: ProposalRequest, identity=Depends(get_identity)):
    return prepare_proposal(draft, identity)


@app.get("/proposals/{proposal_id}", response_model=ProposalResponse)
def get_proposal(proposal_id: UUID, identity=Depends(get_identity)):
    return read_proposal(proposal_id, identity)


@app.post("/tickets", response_model=TicketResponse)
def create_ticket(
    confirmation: ConfirmationRequest,
    idempotency_key: str = Header(min_length=1, max_length=128),
    identity=Depends(get_identity),
):
    if not idempotency_key.strip():
        raise HTTPException(422, "Ключ повторного запроса пуст")
    return confirm_proposal(confirmation.proposal_id, idempotency_key, identity)
