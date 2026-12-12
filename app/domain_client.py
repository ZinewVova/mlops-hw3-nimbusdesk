"""Fixed-route, authenticated client for the separate NimbusDesk service."""
import os
from uuid import UUID

import httpx
from fastapi import HTTPException

from app.auth import Identity
from domain.contracts import Account, ConfirmProposal, EditProposal, Proposal, ServiceStatus, Ticket, TicketContent


class DomainClient:
    def __init__(self, identity: Identity):
        self.identity = identity

    def request(self, method, path, response_type, body=None):
        token = os.environ.get(f"NIMBUS_TOKEN_{self.identity.user_id.upper()}")
        if not token:
            raise HTTPException(503, "Domain credentials unavailable")
        try:
            response = httpx.request(
                method, os.environ["DOMAIN_URL"] + path,
                headers={"Authorization": f"Bearer {token}"}, json=body, timeout=5,
            )
        except httpx.RequestError as error:
            raise HTTPException(502, "NimbusDesk service unavailable") from error
        if response.status_code in {404, 409, 422}:
            raise HTTPException(response.status_code, "NimbusDesk rejected the operation")
        if not response.is_success:
            raise HTTPException(502, "NimbusDesk service unavailable")
        return response_type.model_validate(response.json())

    def account(self):
        return self.request("GET", "/account", Account)

    def status(self, service_id):
        return self.request("GET", f"/status/{service_id}", ServiceStatus)

    def ticket(self, ticket_id):
        # Only this compact ID alphabet can be inserted into the fixed route.
        if not ticket_id.isascii() or not ticket_id.replace("-", "").isalnum():
            raise HTTPException(422, "Invalid ticket ID")
        return self.request("GET", f"/tickets/{ticket_id}", Ticket)

    def propose(self, content: TicketContent):
        return self.request("POST", "/proposals", Proposal, content.model_dump())

    def edit(self, proposal_id: UUID, change: EditProposal):
        return self.request("PUT", f"/proposals/{proposal_id}", Proposal, change.model_dump())

    def confirm(self, proposal_id: UUID, approval: ConfirmProposal):
        return self.request("POST", f"/proposals/{proposal_id}/confirm", Ticket, approval.model_dump())
