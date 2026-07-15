"""Recovery approvals.

Two-human, release-specific, expiring, one-use. Each approval is consumed
exactly once.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from .ledger import Ledger
from .models import RecoveryApproval


def generate_approval_id() -> str:
    return f"recov-{uuid.uuid4().hex[:12]}"


class RecoveryManager:
    def __init__(self, ledger: Ledger):
        self._ledger = ledger

    def issue_approval(
        self,
        run_id: str,
        release_id: str,
        human_a: str,
        human_b: str,
        ttl_hours: int = 1,
    ) -> RecoveryApproval:
        if human_a == human_b:
            raise ValueError("recovery requires two distinct humans")

        approval_id = generate_approval_id()
        now = datetime.now(timezone.utc)
        expires_at = (now + timedelta(hours=ttl_hours)).isoformat()

        self._ledger.ensure_release_registered(release_id)
        self._ledger.ensure_run_initialized(run_id)

        self._ledger._conn.execute(
            """INSERT INTO recovery_approvals (approval_id, run_id, release_id, human_a, human_b, state, expires_at, created_at)
               VALUES (?, ?, ?, ?, ?, 'issued', ?, ?)""",
            (approval_id, run_id, release_id, human_a, human_b, expires_at, now.isoformat()),
        )

        return RecoveryApproval(
            approval_id=approval_id,
            run_id=run_id,
            release_id=release_id,
            human_a=human_a,
            human_b=human_b,
            state="issued",
            expires_at=expires_at,
            consumed_at=None,
            created_at=now.isoformat(),
        )

    def consume_approval(self, approval_id: str) -> RecoveryApproval:
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        cur = self._ledger._conn.execute(
            "UPDATE recovery_approvals SET state = 'consumed', consumed_at = ? "
            "WHERE approval_id = ? AND state = 'issued' "
            "AND datetime(expires_at) > datetime(?)",
            (now_iso, approval_id, now_iso),
        )
        if cur.rowcount != 1:
            row = self._ledger._conn.execute(
                "SELECT state, expires_at, consumed_at FROM recovery_approvals "
                "WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"approval not found: {approval_id}")
            if row["consumed_at"] is not None:
                raise ValueError(f"approval already consumed: {approval_id}")
            if row["state"] != "issued":
                raise ValueError(f"approval not issuable: {row['state']}")
            try:
                expires_dt = datetime.fromisoformat(row["expires_at"])
            except ValueError:
                expires_dt = datetime.fromisoformat(row["expires_at"].replace("Z", "+00:00"))
            if now > expires_dt:
                raise ValueError(f"approval expired: {approval_id}")
            raise ValueError(f"approval consume failed: {approval_id}")

        updated = self._ledger._conn.execute(
            "SELECT * FROM recovery_approvals WHERE approval_id = ?", (approval_id,)
        ).fetchone()
        return RecoveryApproval(
            approval_id=updated["approval_id"],
            run_id=updated["run_id"],
            release_id=updated["release_id"],
            human_a=updated["human_a"],
            human_b=updated["human_b"],
            state=updated["state"],
            expires_at=updated["expires_at"],
            consumed_at=updated["consumed_at"],
            created_at=updated["created_at"],
        )

    def active_approvals(self, run_id: str) -> list[RecoveryApproval]:
        now = datetime.now(timezone.utc).isoformat()
        rows = self._ledger._conn.execute(
            "SELECT * FROM recovery_approvals WHERE run_id = ? AND state = 'issued' "
            "AND datetime(expires_at) > datetime(?)",
            (run_id, now),
        ).fetchall()
        return [
            RecoveryApproval(
                approval_id=r["approval_id"],
                run_id=r["run_id"],
                release_id=r["release_id"],
                human_a=r["human_a"],
                human_b=r["human_b"],
                state=r["state"],
                expires_at=r["expires_at"],
                consumed_at=r["consumed_at"],
                created_at=r["created_at"],
            )
            for r in rows
        ]
