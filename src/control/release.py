"""Immutable release manifest — pins exactly one verified release.

A participation (run) pins one release. Any hash mismatch is a structural
health failure that suspends admission.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import ReleaseManifest


class ReleaseManifestBuilder:
    """Compute hashes from the working tree and produce a signed manifest."""

    @staticmethod
    def sha256_hex(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def hash_file(path: Path) -> str:
        return ReleaseManifestBuilder.sha256_hex(path.read_bytes())

    @classmethod
    def build(
        cls,
        release_id: str,
        git_sha: str,
        build_attestation: str,
        arena_adapter_path: Path,
        strategy_paths: list[Path],
        rescue_path: Path,
        risk_path: Path,
        model_paths: list[Path],
        tournament_cert_report_path: Path,
    ) -> ReleaseManifest:
        now = datetime.now(timezone.utc).isoformat()

        arena_adapter_hash = cls.hash_file(arena_adapter_path)

        strategy_concat = b"".join(p.read_bytes() for p in sorted(strategy_paths))
        strategy_hash = cls.sha256_hex(strategy_concat)

        rescue_hash = cls.hash_file(rescue_path)
        risk_hash = cls.hash_file(risk_path)

        model_concat = b"".join(p.read_bytes() for p in sorted(model_paths))
        model_hash = cls.sha256_hex(model_concat)

        tournament_cert_report_hash = cls.hash_file(tournament_cert_report_path)

        # Build a composite integrity hash of all code
        composite = b"|".join(
            [
                arena_adapter_hash.encode(),
                strategy_hash.encode(),
                rescue_hash.encode(),
                risk_hash.encode(),
                model_hash.encode(),
                tournament_cert_report_hash.encode(),
                build_attestation.encode(),
                git_sha.encode(),
            ]
        )
        package_digest = cls.sha256_hex(composite)

        from .schema import SCHEMA_VERSION

        return ReleaseManifest(
            release_id=release_id,
            package_digest=package_digest,
            git_sha=git_sha,
            build_attestation=build_attestation,
            arena_adapter_hash=arena_adapter_hash,
            strategy_hash=strategy_hash,
            rescue_hash=rescue_hash,
            risk_hash=risk_hash,
            model_hash=model_hash,
            schema_version=SCHEMA_VERSION,
            tournament_cert_report_hash=tournament_cert_report_hash,
            recorded_at=now,
        )


class ReleaseVerifier:
    """Verify a release manifest against current artifacts."""

    def __init__(self, release: ReleaseManifest):
        self._release = release

    def verify(self, manifest_json: dict[str, Any]) -> list[str]:
        violations: list[str] = []
        release = self._release
        for field in [
            "package_digest", "git_sha", "build_attestation",
            "arena_adapter_hash", "strategy_hash", "rescue_hash", "risk_hash",
            "model_hash", "schema_version", "tournament_cert_report_hash",
        ]:
            expected = getattr(release, field)
            actual = manifest_json.get(field)
            if str(expected) != str(actual):
                violations.append(
                    f"release.{field} mismatch: expected {expected}, got {actual}"
                )
        return violations

    @property
    def release(self) -> ReleaseManifest:
        return self._release
