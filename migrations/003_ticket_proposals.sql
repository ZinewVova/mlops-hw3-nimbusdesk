CREATE TABLE domain.ticket_proposals (
    proposal_id uuid PRIMARY KEY,
    tenant_id text NOT NULL,
    user_id text NOT NULL,
    version integer NOT NULL DEFAULT 1,
    content jsonb NOT NULL,
    ticket_id text UNIQUE
);

GRANT SELECT, INSERT, UPDATE ON domain.ticket_proposals TO nimbus_domain;
GRANT INSERT ON domain.records TO nimbus_domain;
