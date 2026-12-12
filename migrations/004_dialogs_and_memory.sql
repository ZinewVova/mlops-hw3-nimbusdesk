CREATE TABLE agent.dialogs (
    dialog_id uuid PRIMARY KEY,
    tenant_id text NOT NULL,
    user_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE agent.requests (
    request_id uuid PRIMARY KEY,
    dialog_id uuid NOT NULL REFERENCES agent.dialogs,
    idempotency_key text NOT NULL,
    question text NOT NULL,
    config text NOT NULL,
    status text NOT NULL CHECK (status IN ('running', 'completed', 'failed', 'cancelled')),
    answer text,
    created_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    UNIQUE (dialog_id, idempotency_key)
);
CREATE UNIQUE INDEX one_running_request_per_dialog
    ON agent.requests (dialog_id) WHERE status = 'running';

CREATE TABLE agent.memory (
    memory_id uuid PRIMARY KEY,
    tenant_id text NOT NULL,
    user_id text NOT NULL,
    version integer NOT NULL DEFAULT 1,
    fact text,
    index_id text,
    embedding vector,
    deleted boolean NOT NULL DEFAULT false,
    CHECK ((deleted AND fact IS NULL AND index_id IS NULL AND embedding IS NULL)
        OR (NOT deleted AND fact IS NOT NULL AND index_id IS NOT NULL AND embedding IS NOT NULL))
);

GRANT SELECT, INSERT ON agent.dialogs TO nimbus_app;
GRANT SELECT, INSERT, UPDATE ON agent.requests, agent.memory TO nimbus_app;
GRANT UPDATE (dialog_id) ON agent.dialogs TO nimbus_app;
