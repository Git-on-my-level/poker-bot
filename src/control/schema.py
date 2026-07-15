"""SQLite DDL for the Oracle control-plane event ledger.

All tables use ROWID-free, STRICT typing, and foreign-key enforcement.
The schema version is pinned and checked on open.
"""
from __future__ import annotations

SCHEMA_VERSION = 3

DDL = f"""
-- Control-plane schema v{SCHEMA_VERSION}

CREATE TABLE IF NOT EXISTS control_events (
    run_id      TEXT NOT NULL,
    sequence    INTEGER NOT NULL,
    event_type  TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (run_id, sequence)
) STRICT;

CREATE TABLE IF NOT EXISTS lifecycle_state (
    run_id          TEXT NOT NULL PRIMARY KEY,
    state           TEXT NOT NULL,
    state_version   INTEGER NOT NULL DEFAULT 0,
    updated_at      TEXT NOT NULL,
    last_action_ack_time TEXT,
    FOREIGN KEY (run_id) REFERENCES hash_chain(run_id)
) STRICT;

CREATE TABLE IF NOT EXISTS release_manifest (
    release_id      TEXT NOT NULL PRIMARY KEY,
    manifest_json   TEXT NOT NULL,
    recorded_at     TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS admission_leases (
    lease_id        TEXT NOT NULL PRIMARY KEY,
    run_id          TEXT NOT NULL,
    release_id      TEXT NOT NULL,
    competition_id  TEXT NOT NULL,
    state           TEXT NOT NULL DEFAULT 'issued',
    expires_at      TEXT NOT NULL,
    consumed_at     TEXT,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES hash_chain(run_id),
    FOREIGN KEY (release_id) REFERENCES release_manifest(release_id)
) STRICT;

CREATE TABLE IF NOT EXISTS recovery_approvals (
    approval_id     TEXT NOT NULL PRIMARY KEY,
    run_id          TEXT NOT NULL,
    release_id      TEXT NOT NULL,
    human_a TEXT NOT NULL,
    human_b TEXT NOT NULL,
    state           TEXT NOT NULL DEFAULT 'issued',
    expires_at      TEXT NOT NULL,
    consumed_at     TEXT,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES hash_chain(run_id),
    FOREIGN KEY (release_id) REFERENCES release_manifest(release_id)
) STRICT;

CREATE TABLE IF NOT EXISTS action_intents (
    intent_id       TEXT NOT NULL PRIMARY KEY,
    run_id          TEXT NOT NULL,
    stream_id       TEXT NOT NULL,
    sequence        INTEGER NOT NULL,
    table_id        TEXT NOT NULL,
    hand_id         TEXT NOT NULL,
    action          TEXT NOT NULL,
    amount          INTEGER,
    risk_approved   INTEGER NOT NULL DEFAULT 0,
    intent_status   TEXT NOT NULL DEFAULT 'prepared',
    submitted       INTEGER NOT NULL DEFAULT 0,
    submission_result_json TEXT,
    created_at      TEXT NOT NULL,
    reconciled      INTEGER NOT NULL DEFAULT 0,
    reconciled_at   TEXT,
    reconciled_result TEXT,
    UNIQUE (stream_id, sequence),
    FOREIGN KEY (run_id) REFERENCES hash_chain(run_id)
) STRICT;

CREATE TABLE IF NOT EXISTS hash_chain (
    run_id          TEXT NOT NULL PRIMARY KEY,
    last_hash       TEXT NOT NULL,
    updated_at      TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS schema_version (
    version         INTEGER NOT NULL PRIMARY KEY,
    applied_at      TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS gateway_leases (
    idempotency_key TEXT NOT NULL PRIMARY KEY,
    lease_id        TEXT NOT NULL,
    run_id          TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES hash_chain(run_id)
) STRICT;

CREATE TABLE IF NOT EXISTS gateway_ambiguous_keys (
    idempotency_key  TEXT NOT NULL PRIMARY KEY,
    run_id           TEXT NOT NULL,
    error            TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    reconciled       INTEGER NOT NULL DEFAULT 0,
    reconciled_at    TEXT,
    reconciled_result TEXT,
    FOREIGN KEY (run_id) REFERENCES hash_chain(run_id)
) STRICT;
"""

PRAGMAS = [
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=FULL",
    "PRAGMA foreign_keys=ON",
]

SCHEMA_VERSION_DDL = f"""
INSERT OR IGNORE INTO schema_version (version, applied_at)
VALUES ({SCHEMA_VERSION}, datetime('now'));
"""

MIGRATION_DDL = """
ALTER TABLE action_intents ADD COLUMN intent_status TEXT NOT NULL DEFAULT 'prepared';
"""

