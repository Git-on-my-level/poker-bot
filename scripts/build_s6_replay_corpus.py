"""Build the content-addressed S6 replay corpus from local hand_logs.

Extracts Tournament S6 (cmrcbvhfm02g26d18t989n9f4) decisions and recent-table
results into fixtures. Computes SHA-256 hashes and writes a manifest with
checkpoints for peak, suspension, and final state.

Usage:
    python3 scripts/build_s6_replay_corpus.py

Output:
    tests/control/fixtures/s6/manifest.json
    tests/control/fixtures/s6/local_decisions.jsonl
    tests/control/fixtures/s6/recent_tables.csv
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
from pathlib import Path

COMPETITION_ID = "cmrcbvhfm02g26d18t989n9f4"
OUTPUT_DIR = Path("tests/control/fixtures/s6")
ESSENTIAL_FIELDS = [
    "timestamp", "competition_id", "hand_id", "table_id", "street",
    "hole_cards", "board", "bb", "pot", "pot_bb", "to_call", "to_call_bb",
    "my_stack", "my_stack_bb", "action_taken", "amount", "amount_kind",
    "amount_bb", "reasoning", "confidence", "spr", "position", "num_players",
    "decision_source", "profile_version",
]


def build_decisions() -> list[dict]:
    decisions: list[dict] = []
    for fname in sorted(glob.glob("hand_logs/run_202607*.jsonl")):
        with open(fname) as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("competition_id") == COMPETITION_ID:
                    decisions.append({k: rec[k] for k in ESSENTIAL_FIELDS if k in rec})
    return decisions


def build_recent_tables() -> list[dict]:
    csvs = sorted(glob.glob("reports/*_Tournament_S6_*_chip_stack_*.csv"))
    last_two = csvs[-2:] if len(csvs) >= 2 else csvs
    rows: list[dict] = []
    for csv_path in last_two:
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            rows.extend(list(reader))
    return rows


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest(decisions: list[dict]) -> dict:
    peak_idx = None
    for i, d in enumerate(decisions):
        if d.get("my_stack", 0) >= 1240:
            peak_idx = i + 1
            break
    threshold_idx = None
    for i, d in enumerate(decisions):
        if d.get("my_stack", 0) < 623:
            threshold_idx = i + 1
            break

    return {
        "corpus_version": "1.0",
        "competition_id": COMPETITION_ID,
        "competition_name": "[Poker] Tournament S6",
        "competition_kind": "tournament",
        "description": "Content-addressed S6 replay corpus.",
        "checkpoints": {
            "peak_chips": 1246,
            "peak_at_decision_index_1": peak_idx,
            "final_decision_count": len(decisions),
            "final_2_chips": decisions[-1].get("my_stack") if decisions else None,
            "complete": True,
            "telemetry_gap_after_last_decision": True,
            "suspension_drawdown_threshold_623_first_decision_index_1": threshold_idx,
        },
        "files": {},
        "minimum_evidence_fields": [
            "timestamp", "competition_id", "hand_id", "table_id", "street",
            "hole_cards", "board", "action_taken", "amount", "my_stack",
        ],
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    decisions = build_decisions()
    local_path = OUTPUT_DIR / "local_decisions.jsonl"
    with open(local_path, "w") as f:
        for d in decisions:
            f.write(json.dumps(d, sort_keys=True) + "\n")

    tables = build_recent_tables()
    tables_path = OUTPUT_DIR / "recent_tables.csv"
    with open(tables_path, "w", newline="") as f:
        if tables:
            writer = csv.DictWriter(f, fieldnames=list(tables[0].keys()))
            writer.writeheader()
            writer.writerows(tables)

    manifest = build_manifest(decisions)
    for fname in ["local_decisions.jsonl", "recent_tables.csv"]:
        p = OUTPUT_DIR / fname
        manifest["files"][fname] = {
            "sha256": hash_file(p),
            "size_bytes": p.stat().st_size,
            "source_paths": ["hand_logs/run_20260709.jsonl", "hand_logs/run_20260710.jsonl"],
        }

    manifest_path = OUTPUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Corpus written: {len(decisions)} decisions, {len(tables)} table rows")
    print(f"  manifest: {manifest_path}")
    print(f"  decisions: {local_path}")
    print(f"  tables: {tables_path}")


if __name__ == "__main__":
    main()
