"""Request and response schemas shared by the app and the domain API."""
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

ServiceID = Literal["upload", "auth", "search"]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ServiceInput(Input):
    service_id: ServiceID


class TicketLookup(Input):
    ticket_id: str = Field(min_length=1, max_length=80)


class TicketContent(ServiceInput):
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)


class ConfirmProposal(Input):
    version: int = Field(ge=1)


class EditProposal(ConfirmProposal):
    content: TicketContent


class Account(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class ServiceStatus(ServiceInput):
    region: str
    status: str
    incident_id: str | None
    description: str


class Ticket(TicketContent):
    ticket_id: str
    tenant_id: str
    user_id: str
    status: str
    priority: str


class Proposal(BaseModel):
    proposal_id: UUID
    version: int
    content: TicketContent
