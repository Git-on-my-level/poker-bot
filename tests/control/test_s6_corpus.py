"""Phase 0.2: Content-addressed S6 replay corpus tests.

Verifies manifest integrity, evidence fields, checkpoints, and corpus reproducibility.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "s6"
MANIFEST_PATH = FIXTURES_DIR / "manifest.json"
DECISIONS_PATH = FIXTURES_DIR / "local_decisions.jsonl"
TABLES_PATH = FIXTURES_DIR / "recent_tables.csv"


def _load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text())


def _load_decisions() -> list[dict]:
    return [json.loads(line) for line in DECISIONS_PATH.read_text().strip().splitlines() if line]


class TestS6CorpusManifest:
    def test_manifest_exists_and_is_valid_json(self):
        assert MANIFEST_PATH.exists(), "manifest.json missing"
        m = _load_manifest()
        assert isinstance(m, dict)

    def test_manifest_has_required_fields(self):
        m = _load_manifest()
        for field in ["corpus_version", "competition_id", "checkpoints", "files", "minimum_evidence_fields"]:
            assert field in m, f"manifest missing {field}"

    def test_manifest_competition_id_is_tournament_s6(self):
        m = _load_manifest()
        assert m["competition_id"] == "cmrcbvhfm02g26d18t989n9f4"

    def test_manifest_checkpoints_have_peak_1246(self):
        m = _load_manifest()
        assert m["checkpoints"]["peak_chips"] == 1246

    def test_manifest_checkpoints_have_peak_at_derived_index(self):
        m = _load_manifest()
        peak_idx = m["checkpoints"]["peak_at_decision_index_1"]
        assert peak_idx is not None
        assert peak_idx > 0
        decisions = _load_decisions()
        peak_decision = decisions[peak_idx - 1]
        assert peak_decision["my_stack"] == 1246

    def test_manifest_checkpoints_have_suspension_threshold(self):
        m = _load_manifest()
        thresh = m["checkpoints"].get("suspension_drawdown_threshold_623_first_decision_index_1")
        assert thresh is not None
        assert thresh > 0

    def test_manifest_checkpoints_have_first_suspension_table_history_stack(self):
        m = _load_manifest()
        stack = m["checkpoints"].get("first_suspension_table_history_stack")
        assert stack is not None
        assert stack > 0

    def test_manifest_checkpoints_have_last_local_decision_stack(self):
        m = _load_manifest()
        stack = m["checkpoints"]["last_local_decision_stack"]
        assert stack == 402

    def test_manifest_checkpoints_have_final_table_history_trough(self):
        m = _load_manifest()
        trough = m["checkpoints"]["final_table_history_trough_stack"]
        assert trough == 2

    def test_manifest_checkpoints_have_complete_flag(self):
        m = _load_manifest()
        assert m["checkpoints"]["complete"] is True

    def test_manifest_checkpoints_have_telemetry_gap(self):
        m = _load_manifest()
        assert m["checkpoints"]["telemetry_gap_after_last_decision"] is True

    def test_manifest_file_hashes_match_actual_files(self):
        m = _load_manifest()
        for fname, meta in m["files"].items():
            path = FIXTURES_DIR / fname
            assert path.exists(), f"corpus file {fname} missing"
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            assert actual == meta["sha256"], f"hash mismatch for {fname}"


class TestS6CorpusDecisions:
    def test_decisions_file_exists(self):
        assert DECISIONS_PATH.exists(), "local_decisions.jsonl missing"

    def test_decisions_have_minimum_evidence_fields(self):
        m = _load_manifest()
        decisions = _load_decisions()
        assert len(decisions) > 0
        required = m["minimum_evidence_fields"]
        for i, d in enumerate(decisions):
            for field in required:
                assert field in d, f"decision {i} missing {field}"

    def test_decisions_have_complete_chronology(self):
        decisions = _load_decisions()
        timestamps = [d["timestamp"] for d in decisions]
        assert timestamps == sorted(timestamps), "decisions not in chronological order"

    def test_decisions_are_all_tournament_s6(self):
        decisions = _load_decisions()
        for d in decisions:
            assert d["competition_id"] == "cmrcbvhfm02g26d18t989n9f4"

    def test_decisions_final_count_matches_manifest(self):
        m = _load_manifest()
        decisions = _load_decisions()
        assert len(decisions) == m["checkpoints"]["final_decision_count"]

    def test_peak_decision_exists(self):
        m = _load_manifest()
        decisions = _load_decisions()
        peak_idx = m["checkpoints"]["peak_at_decision_index_1"]
        assert peak_idx is not None
        peak_decision = decisions[peak_idx - 1]
        assert peak_decision["my_stack"] == 1246

    def test_no_credentials_in_fixtures(self):
        decisions_text = DECISIONS_PATH.read_text()
        assert "apiKey" not in decisions_text
        assert "api-key" not in decisions_text.lower()
        manifest_text = MANIFEST_PATH.read_text()
        assert "apiKey" not in manifest_text


class TestS6CorpusTables:
    def test_recent_tables_exists(self):
        assert TABLES_PATH.exists(), "recent_tables.csv missing"

    def test_recent_tables_has_expected_columns(self):
        import csv
        with open(TABLES_PATH, newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
        for col in ["tableNumber", "tableId", "startedAt", "endedAt", "stackChips"]:
            assert col in header, f"recent_tables.csv missing column {col}"

    def test_recent_tables_is_non_empty(self):
        import csv
        with open(TABLES_PATH, newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) > 0
