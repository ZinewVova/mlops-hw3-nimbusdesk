from uuid import UUID, uuid4

import psycopg
from fastapi import Depends, FastAPI, HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.auth import Identity, require_identity
from domain.contracts import (
    Account, ConfirmProposal, EditProposal, Proposal, ServiceID, ServiceStatus, Ticket, TicketContent,
)

api = FastAPI(title="NimbusDesk domain service")


def record(conn, kind, key):
    row = conn.execute(
        "SELECT payload FROM domain.records WHERE kind = %s AND record_key = %s", (kind, key)
    ).fetchone()
    if row is None:
        raise HTTPException(404, "Record not found")
    return row["payload"]


@api.get("/health")
def health():
    with psycopg.connect() as conn:
        count = conn.execute("SELECT count(*) FROM domain.records").fetchone()[0]
    return {"status": "ok", "records": count}


@api.get("/account", response_model=Account)
def account(identity: Identity = Depends(require_identity)):
    with psycopg.connect(row_factory=dict_row) as conn:
        return record(conn, "accounts", identity.tenant_id)


@api.get("/status/{service_id}", response_model=ServiceStatus)
def service_status(service_id: ServiceID, identity: Identity = Depends(require_identity)):
    with psycopg.connect(row_factory=dict_row) as conn:
        region = record(conn, "accounts", identity.tenant_id)["region"]
        return record(conn, "service_statuses", f"{service_id}:{region}")


@api.get("/tickets/{ticket_id}", response_model=Ticket)
def get_ticket(ticket_id: str, identity: Identity = Depends(require_identity)):
    with psycopg.connect(row_factory=dict_row) as conn:
        ticket = record(conn, "tickets", ticket_id)
    if ticket["tenant_id"] != identity.tenant_id or (
        ticket["user_id"] != identity.user_id and identity.role != "operator"
    ):
        raise HTTPException(404, "Record not found")
    return ticket


@api.post("/proposals", response_model=Proposal, status_code=201)
def propose(content: TicketContent, identity: Identity = Depends(require_identity)):
    proposal_id = uuid4()
    with psycopg.connect(row_factory=dict_row) as conn:
        return conn.execute(
            """
            INSERT INTO domain.ticket_proposals (proposal_id, tenant_id, user_id, content)
            VALUES (%s, %s, %s, %s)
            RETURNING proposal_id, version, content
            """,
            (proposal_id, identity.tenant_id, identity.user_id, Jsonb(content.model_dump())),
        ).fetchone()


def lock_proposal(conn, proposal_id, identity, version):
    row = conn.execute(
        """
        SELECT * FROM domain.ticket_proposals
        WHERE proposal_id = %s AND tenant_id = %s AND user_id = %s
        FOR UPDATE
        """,
        (proposal_id, identity.tenant_id, identity.user_id),
    ).fetchone()
    if row is None:
        raise HTTPException(404, "Proposal not found")
    if row["version"] != version:
        raise HTTPException(409, "Proposal version has changed")
    return row


@api.put("/proposals/{proposal_id}", response_model=Proposal)
def edit(proposal_id: UUID, change: EditProposal, identity: Identity = Depends(require_identity)):
    with psycopg.connect(row_factory=dict_row) as conn:
        current = lock_proposal(conn, proposal_id, identity, change.version)
        if current["ticket_id"]:
            raise HTTPException(409, "Proposal already confirmed")
        return conn.execute(
            """
            UPDATE domain.ticket_proposals SET version = version + 1, content = %s
            WHERE proposal_id = %s
            RETURNING proposal_id, version, content
            """,
            (Jsonb(change.content.model_dump()), proposal_id),
        ).fetchone()


@api.post("/proposals/{proposal_id}/confirm", response_model=Ticket)
def confirm(proposal_id: UUID, approval: ConfirmProposal, identity: Identity = Depends(require_identity)):
    with psycopg.connect(row_factory=dict_row) as conn:
        proposal = lock_proposal(conn, proposal_id, identity, approval.version)
        if proposal["ticket_id"]:
            return record(conn, "tickets", proposal["ticket_id"])

        ticket = {
            **proposal["content"],
            "ticket_id": f"T-{proposal_id.hex}",
            "user_id": identity.user_id,
            "tenant_id": identity.tenant_id,
            "priority": "P3",
            "status": "open",
        }
        conn.execute("INSERT INTO domain.records VALUES ('tickets', %s, %s)",
                     (ticket["ticket_id"], Jsonb(ticket)))
        conn.execute("UPDATE domain.ticket_proposals SET ticket_id = %s WHERE proposal_id = %s",
                     (ticket["ticket_id"], proposal_id))
    return ticket
