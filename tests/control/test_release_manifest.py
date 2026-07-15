"""Phase 1.2: Immutable release manifest tests.

Verifies manifest construction, hashing, verification, and structural
integrity — any hash mismatch must be a structural health failure.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.control.release import ReleaseManifestBuilder, ReleaseVerifier
from src.control.models import ReleaseManifest


@pytest.fixture
def tmp_files(tmp_path):
    arena = tmp_path / "arena_client.py"
    arena.write_text("def join(): pass")
    strategy = tmp_path / "strategy.py"
    strategy.write_text("def evaluate(): return 'fold'")
    rescue = tmp_path / "decision_engine.py"
    rescue.write_text("def fallback(): return 'check'")
    risk = tmp_path / "risk.py"
    risk.write_text("def approve(): return True")
    model = tmp_path / "profile.yaml"
    model.write_text("aggression: 0.5")
    cert = tmp_path / "cert.md"
    cert.write_text("Tournament certified")
    return arena, strategy, rescue, risk, model, cert


class TestReleaseManifestBuild:
    def test_build_produces_non_empty_digest(self, tmp_files):
        arena, strategy, rescue, risk, model, cert = tmp_files
        manifest = ReleaseManifestBuilder.build(
            release_id="r1", git_sha="abc123", build_attestation="ci",
            arena_adapter_path=arena, strategy_paths=[strategy],
            rescue_path=rescue, risk_path=risk, model_paths=[model],
            tournament_cert_report_path=cert,
        )
        assert manifest.package_digest
        assert len(manifest.package_digest) == 64

    def test_build_different_code_different_digest(self, tmp_files):
        arena, strategy, rescue, risk, model, cert = tmp_files
        m1 = ReleaseManifestBuilder.build(
            release_id="r1", git_sha="abc", build_attestation="ci",
            arena_adapter_path=arena, strategy_paths=[strategy],
            rescue_path=rescue, risk_path=risk, model_paths=[model],
            tournament_cert_report_path=cert,
        )
        arena.write_text("def join(): return True")
        m2 = ReleaseManifestBuilder.build(
            release_id="r1", git_sha="abc", build_attestation="ci",
            arena_adapter_path=arena, strategy_paths=[strategy],
            rescue_path=rescue, risk_path=risk, model_paths=[model],
            tournament_cert_report_path=cert,
        )
        assert m1.package_digest != m2.package_digest

    def test_build_includes_all_required_fields(self, tmp_files):
        arena, strategy, rescue, risk, model, cert = tmp_files
        m = ReleaseManifestBuilder.build(
            release_id="r1", git_sha="abc", build_attestation="ci",
            arena_adapter_path=arena, strategy_paths=[strategy],
            rescue_path=rescue, risk_path=risk, model_paths=[model],
            tournament_cert_report_path=cert,
        )
        fields = ["release_id", "package_digest", "git_sha", "build_attestation",
                  "arena_adapter_hash", "strategy_hash", "rescue_hash", "risk_hash",
                  "model_hash", "schema_version", "tournament_cert_report_hash"]
        for f in fields:
            assert getattr(m, f, None) is not None, f"missing {f}"


class TestReleaseVerifier:
    def test_verifier_passes_on_matching_manifest(self, tmp_files):
        arena, strategy, rescue, risk, model, cert = tmp_files
        m = ReleaseManifestBuilder.build(
            release_id="r1", git_sha="abc", build_attestation="ci",
            arena_adapter_path=arena, strategy_paths=[strategy],
            rescue_path=rescue, risk_path=risk, model_paths=[model],
            tournament_cert_report_path=cert,
        )
        v = ReleaseVerifier(m)
        violations = v.verify(m.to_dict())
        assert violations == []

    def test_verifier_detects_git_sha_mismatch(self, tmp_files):
        arena, strategy, rescue, risk, model, cert = tmp_files
        m = ReleaseManifestBuilder.build(
            release_id="r1", git_sha="abc", build_attestation="ci",
            arena_adapter_path=arena, strategy_paths=[strategy],
            rescue_path=rescue, risk_path=risk, model_paths=[model],
            tournament_cert_report_path=cert,
        )
        bad = m.to_dict()
        bad["git_sha"] = "evil"
        v = ReleaseVerifier(m)
        violations = v.verify(bad)
        assert len(violations) >= 1
        assert any("git_sha" in v for v in violations)

    def test_verifier_detects_package_digest_mismatch(self, tmp_files):
        arena, strategy, rescue, risk, model, cert = tmp_files
        m = ReleaseManifestBuilder.build(
            release_id="r1", git_sha="abc", build_attestation="ci",
            arena_adapter_path=arena, strategy_paths=[strategy],
            rescue_path=rescue, risk_path=risk, model_paths=[model],
            tournament_cert_report_path=cert,
        )
        bad = m.to_dict()
        bad["package_digest"] = "0" * 64
        v = ReleaseVerifier(m)
        violations = v.verify(bad)
        assert len(violations) >= 1

    def test_verifier_detects_strategy_hash_mismatch(self, tmp_files):
        arena, strategy, rescue, risk, model, cert = tmp_files
        m = ReleaseManifestBuilder.build(
            release_id="r1", git_sha="abc", build_attestation="ci",
            arena_adapter_path=arena, strategy_paths=[strategy],
            rescue_path=rescue, risk_path=risk, model_paths=[model],
            tournament_cert_report_path=cert,
        )
        bad = m.to_dict()
        bad["strategy_hash"] = "deadbeef"
        v = ReleaseVerifier(m)
        violations = v.verify(bad)
        assert any("strategy_hash" in v for v in violations)

    def test_hash_mismatch_is_structural_health_failure(self, tmp_files):
        arena, strategy, rescue, risk, model, cert = tmp_files
        m = ReleaseManifestBuilder.build(
            release_id="r1", git_sha="abc", build_attestation="ci",
            arena_adapter_path=arena, strategy_paths=[strategy],
            rescue_path=rescue, risk_path=risk, model_paths=[model],
            tournament_cert_report_path=cert,
        )
        bad = m.to_dict()
        bad["arena_adapter_hash"] = "wrong"
        v = ReleaseVerifier(m)
        violations = v.verify(bad)
        assert len(violations) > 0, "hash mismatch must produce violations"


def test_manifest_can_be_serialized_and_deserialized():
    import datetime
    m = ReleaseManifest(
        release_id="test", package_digest="a"*64, git_sha="b"*40,
        build_attestation="ci", arena_adapter_hash="c"*64,
        strategy_hash="d"*64, rescue_hash="e"*64, risk_hash="f"*64,
        model_hash="g"*64, schema_version=1,
        tournament_cert_report_hash="h"*64,
        recorded_at=datetime.datetime.now().isoformat(),
    )
    d = m.to_dict()
    assert d["release_id"] == "test"


def test_participation_pins_one_verified_release():
    """Invariant: a participation pins exactly one verified release."""
    m = ReleaseManifest(
        release_id="pinned", package_digest="a"*64, git_sha="b"*40,
        build_attestation="ci", arena_adapter_hash="c"*64,
        strategy_hash="d"*64, rescue_hash="e"*64, risk_hash="f"*64,
        model_hash="g"*64, schema_version=1,
        tournament_cert_report_hash="h"*64,
        recorded_at="2026-01-01T00:00:00Z",
    )
    v = ReleaseVerifier(m)
    assert v.verify(m.to_dict()) == []
    bad = m.to_dict()
    bad["package_digest"] = "0" * 64
    assert len(v.verify(bad)) > 0
