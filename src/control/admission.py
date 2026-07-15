"""Admission leases.

A `JoinSubmitted` requires `AVAILABLE` + a fresh one-use lease.
`SuspendAdmissions` revokes unused leases transactionally.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from .ledger import Ledger
from .models import AdmissionLease


def generate_lease_id() -> str:
    return f"lease-{uuid.uuid4().hex[:16]}"


class AdmissionManager:
    def __init__(self, ledger: Ledger):
        self._ledger = ledger

    def issue_lease(
        self, run_id: str, release_id: str, competition_id: str, ttl_minutes: int = 5
    ) -> AdmissionLease:
        lease_id = generate_lease_id()
        now = datetime.now(timezone.utc)
        expires_at = (now + timedelta(minutes=ttl_minutes)).isoformat()

        self._ledger.ensure_release_registered(release_id)
        self._ledger.ensure_run_initialized(run_id)

        self._ledger._conn.execute(
            """INSERT INTO admission_leases (lease_id, run_id, release_id, competition_id, state, expires_at, created_at)
               VALUES (?, ?, ?, ?, 'issued', ?, ?)""",
            (lease_id, run_id, release_id, competition_id, expires_at, now.isoformat()),
        )

        return AdmissionLease(
            lease_id=lease_id,
            run_id=run_id,
            release_id=release_id,
            competition_id=competition_id,
            state="issued",
            expires_at=expires_at,
            consumed_at=None,
            created_at=now.isoformat(),
        )

    def consume_lease(self, lease_id: str) -> AdmissionLease:
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        cur = self._ledger._conn.execute(
            "UPDATE admission_leases SET state = 'consumed', consumed_at = ? "
            "WHERE lease_id = ? AND state = 'issued' "
            "AND datetime(expires_at) > datetime(?)",
            (now_iso, lease_id, now_iso),
        )
        if cur.rowcount != 1:
            row = self._ledger._conn.execute(
                "SELECT state, expires_at, consumed_at FROM admission_leases WHERE lease_id = ?",
                (lease_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"lease not found: {lease_id}")
            if row["consumed_at"] is not None:
                raise ValueError(f"lease already consumed: {lease_id}")
            if row["state"] != "issued":
                raise ValueError(f"lease not in issuable state: {row['state']}")
            try:
                expires_dt = datetime.fromisoformat(row["expires_at"])
            except ValueError:
                expires_dt = datetime.fromisoformat(row["expires_at"].replace("Z", "+00:00"))
            if now > expires_dt:
                raise ValueError(f"lease expired: {lease_id}")
            raise ValueError(f"lease consume failed: {lease_id}")

        updated = self._ledger._conn.execute(
            "SELECT * FROM admission_leases WHERE lease_id = ?", (lease_id,)
        ).fetchone()
        return AdmissionLease(
            lease_id=updated["lease_id"],
            run_id=updated["run_id"],
            release_id=updated["release_id"],
            competition_id=updated["competition_id"],
            state=updated["state"],
            expires_at=updated["expires_at"],
            consumed_at=updated["consumed_at"],
            created_at=updated["created_at"],
        )

    def revoke_unused_leases(self, run_id: str) -> int:
        now = datetime.now(timezone.utc).isoformat()
        cur = self._ledger._conn.execute(
            "UPDATE admission_leases SET state = 'revoked', consumed_at = ? "
            "WHERE run_id = ? AND state = 'issued'",
            (now, run_id),
        )
        return cur.rowcount

    def active_leases(self, run_id: str) -> list[AdmissionLease]:
        now = datetime.now(timezone.utc).isoformat()
        rows = self._ledger._conn.execute(
            "SELECT * FROM admission_leases WHERE run_id = ? AND state = 'issued' "
            "AND datetime(expires_at) > datetime(?)",
            (run_id, now),
        ).fetchall()
        return [
            AdmissionLease(
                lease_id=r["lease_id"],
                run_id=r["run_id"],
                release_id=r["release_id"],
                competition_id=r["competition_id"],
                state=r["state"],
                expires_at=r["expires_at"],
                consumed_at=r["consumed_at"],
                created_at=r["created_at"],
            )
            for r in rows
        ]
