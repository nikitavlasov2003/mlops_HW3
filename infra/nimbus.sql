CREATE SCHEMA IF NOT EXISTS nimbus;

CREATE TABLE IF NOT EXISTS nimbus.accounts (
    tenant_id text PRIMARY KEY,
    name text NOT NULL,
    plan text NOT NULL,
    region text NOT NULL,
    storage_used_gib double precision NOT NULL CHECK (storage_used_gib >= 0),
    storage_limit_gib double precision NOT NULL CHECK (storage_limit_gib >= 0)
);

CREATE TABLE IF NOT EXISTS nimbus.identities (
    user_id text PRIMARY KEY,
    tenant_id text NOT NULL REFERENCES nimbus.accounts (tenant_id),
    role text NOT NULL CHECK (role IN ('user', 'operator')),
    UNIQUE (user_id, tenant_id)
);

CREATE TABLE IF NOT EXISTS nimbus.service_statuses (
    service_id text NOT NULL,
    region text NOT NULL,
    status text NOT NULL CHECK (status IN ('operational', 'degraded', 'outage')),
    incident_id text,
    description text NOT NULL,
    PRIMARY KEY (service_id, region)
);

CREATE TABLE IF NOT EXISTS nimbus.tickets (
    ticket_id text PRIMARY KEY,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    service_id text NOT NULL,
    subject text NOT NULL,
    description text NOT NULL,
    priority text NOT NULL CHECK (priority IN ('P1', 'P2', 'P3')),
    status text NOT NULL,
    FOREIGN KEY (user_id, tenant_id) REFERENCES nimbus.identities (user_id, tenant_id)
);

CREATE TABLE IF NOT EXISTS nimbus.proposals (
    proposal_id uuid PRIMARY KEY,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    service_id text NOT NULL,
    subject text NOT NULL,
    description text NOT NULL,
    priority text NOT NULL CHECK (priority IN ('P1', 'P2', 'P3')),
    status text NOT NULL CHECK (status IN ('pending', 'superseded', 'confirmed')),
    ticket_id text UNIQUE REFERENCES nimbus.tickets (ticket_id),
    result jsonb,
    UNIQUE (proposal_id, user_id, tenant_id),
    FOREIGN KEY (user_id, tenant_id) REFERENCES nimbus.identities (user_id, tenant_id),
    CHECK (
        (status = 'confirmed' AND ticket_id IS NOT NULL AND result IS NOT NULL)
        OR (status IN ('pending', 'superseded') AND ticket_id IS NULL AND result IS NULL)
    )
);

CREATE TABLE IF NOT EXISTS nimbus.ticket_confirmations (
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    idempotency_key text NOT NULL,
    proposal_id uuid NOT NULL,
    PRIMARY KEY (user_id, tenant_id, idempotency_key),
    FOREIGN KEY (proposal_id, user_id, tenant_id)
        REFERENCES nimbus.proposals (proposal_id, user_id, tenant_id)
);
