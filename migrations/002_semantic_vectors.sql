CREATE TABLE agent.semantic_vectors (
    index_id text NOT NULL,
    document_id text NOT NULL,
    version integer NOT NULL,
    chunk_id integer NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (index_id, document_id, version, chunk_id),
    FOREIGN KEY (document_id, version, chunk_id)
        REFERENCES agent.chunks (document_id, version, chunk_id) ON DELETE CASCADE
);
GRANT SELECT, INSERT ON agent.semantic_vectors TO nimbus_app;
