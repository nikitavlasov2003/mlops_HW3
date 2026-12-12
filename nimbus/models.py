from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class AccountResponse(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: float
    storage_limit_gib: float


class ServiceStatusResponse(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketResponse(BaseModel):
    ticket_id: str
    user_id: str
    tenant_id: str
    service_id: str
    subject: str
    description: str
    priority: str
    status: str


class TicketDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    service_id: str = Field(min_length=1, max_length=64)
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    priority: Literal["P1", "P2", "P3"]


class ProposalRequest(TicketDraft):
    replaces_proposal_id: UUID | None = None


class ProposalResponse(TicketDraft):
    proposal_id: UUID
    status: Literal["pending", "superseded", "confirmed"]
    ticket_id: str | None


class ConfirmationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal_id: UUID
