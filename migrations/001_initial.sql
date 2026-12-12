CREATE EXTENSION vector;
CREATE SCHEMA agent;
CREATE SCHEMA domain;

-- Current fixture documents fit in a single chunk.
CREATE TABLE agent.chunks (
    document_id text NOT NULL,
    version integer NOT NULL,
    chunk_id integer NOT NULL,
    title text NOT NULL,
    body text NOT NULL,
    scope text NOT NULL,
    tenant_id text,
    status text NOT NULL,
    embedding vector(512) NOT NULL,
    PRIMARY KEY (document_id, version, chunk_id)
);
CREATE TABLE domain.records (
    kind text NOT NULL,
    record_key text NOT NULL,
    payload jsonb NOT NULL,
    PRIMARY KEY (kind, record_key)
);
GRANT USAGE ON SCHEMA agent TO nimbus_app;
GRANT SELECT ON agent.chunks TO nimbus_app;
GRANT USAGE ON SCHEMA domain TO nimbus_domain;
GRANT SELECT ON domain.records TO nimbus_domain;
