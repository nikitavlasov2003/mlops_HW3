CREATE SCHEMA IF NOT EXISTS support;

CREATE TABLE IF NOT EXISTS support.memory_facts (
    memory_id uuid PRIMARY KEY,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    memory_key text NOT NULL,
    value text NOT NULL,
    version integer NOT NULL DEFAULT 1 CHECK (version > 0),
    deleted boolean NOT NULL DEFAULT false,
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (user_id, tenant_id, memory_key),
    FOREIGN KEY (user_id, tenant_id) REFERENCES nimbus.identities (user_id, tenant_id)
);

CREATE TABLE IF NOT EXISTS support.admission (
    id integer PRIMARY KEY CHECK (id = 1)
);
INSERT INTO support.admission (id) VALUES (1) ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS support.dialogs (
    dialog_id uuid PRIMARY KEY,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (dialog_id, user_id, tenant_id),
    FOREIGN KEY (user_id, tenant_id) REFERENCES nimbus.identities (user_id, tenant_id)
);

CREATE TABLE IF NOT EXISTS support.requests (
    request_id uuid PRIMARY KEY,
    dialog_id uuid NOT NULL,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    idempotency_key text NOT NULL,
    input_hash text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('message', 'confirm')),
    user_text text NOT NULL,
    proposal_id uuid,
    state text NOT NULL CHECK (state IN ('running', 'completed', 'failed', 'cancelled')),
    answer_text text NOT NULL DEFAULT '',
    error_code text,
    configuration jsonb NOT NULL,
    trace_id text,
    metrics jsonb NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    lease_until timestamptz NOT NULL,
    UNIQUE (user_id, tenant_id, idempotency_key),
    FOREIGN KEY (dialog_id, user_id, tenant_id)
        REFERENCES support.dialogs (dialog_id, user_id, tenant_id)
);

CREATE INDEX IF NOT EXISTS support_requests_dialog ON support.requests (dialog_id, created_at);

CREATE TABLE IF NOT EXISTS support.messages (
    message_id bigserial PRIMARY KEY,
    dialog_id uuid NOT NULL REFERENCES support.dialogs (dialog_id),
    request_id uuid NOT NULL REFERENCES support.requests (request_id),
    role text NOT NULL CHECK (role IN ('user', 'assistant')),
    content text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (request_id, role)
);
