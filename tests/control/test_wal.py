"""Phase 2.2: Local fsynced WAL and reconciliation queue tests."""
from __future__ import annotations

from src.control.wal import IntentWAL


class TestIntentWAL:
    def test_write_and_read_intent(self, tmp_path):
        wal = IntentWAL(tmp_path / "intents.wal")
        wal.write_intent({"sequence": 1, "action": "fold", "table_id": "t1"})
        intents = wal.read_all_intents()
        assert len(intents) == 1
        assert intents[0]["action"] == "fold"

    def test_multiple_intents_preserved_in_order(self, tmp_path):
        wal = IntentWAL(tmp_path / "intents.wal")
        wal.write_intent({"sequence": 1, "action": "fold"})
        wal.write_intent({"sequence": 2, "action": "raise"})
        wal.write_intent({"sequence": 3, "action": "call"})
        intents = wal.read_all_intents()
        assert [i["sequence"] for i in intents] == [1, 2, 3]

    def test_reconcile_returns_unledgered_intents(self, tmp_path):
        wal = IntentWAL(tmp_path / "intents.wal")
        wal.write_intent({"sequence": 1, "action": "fold"})
        wal.write_intent({"sequence": 2, "action": "raise"})
        unreconciled = wal.reconcile({1})
        assert len(unreconciled) == 1
        assert unreconciled[0]["sequence"] == 2

    def test_reconcile_returns_nothing_when_all_in_ledger(self, tmp_path):
        wal = IntentWAL(tmp_path / "intents.wal")
        wal.write_intent({"sequence": 1, "action": "fold"})
        assert wal.reconcile({1}) == []

    def test_empty_wal_is_healthy(self, tmp_path):
        wal = IntentWAL(tmp_path / "intents.wal")
        assert wal.is_healthy()

    def test_wal_with_content_is_healthy(self, tmp_path):
        wal = IntentWAL(tmp_path / "intents.wal")
        wal.write_intent({"sequence": 1})
        assert wal.is_healthy()

    def test_unwritable_path_is_unhealthy(self, tmp_path):
        import stat
        bad_dir = tmp_path / "nope"
        bad_dir.mkdir()
        bad_dir.chmod(0o444)
        wal = IntentWAL(bad_dir / "intents.wal")
        assert not wal.is_healthy()
        bad_dir.chmod(0o755)

    def test_empty_wal_reads_as_empty_list(self, tmp_path):
        wal = IntentWAL(tmp_path / "intents.wal")
        assert wal.read_all_intents() == []

    def test_persistence_across_reopen(self, tmp_path):
        path = tmp_path / "intents.wal"
        IntentWAL(path).write_intent({"sequence": 1, "action": "fold"})
        reopened = IntentWAL(path)
        assert len(reopened.read_all_intents()) == 1
