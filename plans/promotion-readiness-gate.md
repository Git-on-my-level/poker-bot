# Promotion-Readiness Gate (Slice 5)

## Purpose
Deterministic shadow→enforce promotion gate. Scans `data/safety_guard/` structured evidence for the active Playground run and reports GO only if every condition is met. Runs as CI gate; does not enable enforce mode, alter admission, restart S7, or mutate live data.

## Non-negotiable gates
1. **Min clean shadow samples**: ≥ configurable threshold (default 100) accepted real shadow actions.
2. **Zero shadow rejections**: no shadow-mode rejections in real evidence.
3. **No missing context/bounds**: every parsed real shadow evidence file has all required fields non-empty.
4. **No persistence failures**: zero evidence files fail to parse (corrupted/malformed).
5. **Canonical safety gate**: `scripts/run_decision_safety_gate.py` passes.

## Test artifact exclusion
- Table IDs starting with `t_` are deterministically excluded (`t_test_1`, `t_fixture_*`, `t1`, etc.).
- Empty table IDs are treated as artifacts.
- Enforce-mode evidence is excluded from shadow counts (tracked separately).

## Report structure
`PromotionReport` dataclass with:
- `go`, `reason`, `checks` (per-gate detail)
- Counts: `shadow_accepted`, `shadow_rejected`, `parse_failures`, `missing_context_files`, `test_artifact_files`
- Active run detection: `active_competition_id`, `active_table_id`
- Canonical gate: `canonical_gate_passed`, `canonical_gate_exit_code`
- Integrity: `content_sha256`

## Files
- `src/safety_harness/promotion_gate.py` — read-only scanner module
- `scripts/run_promotion_gate.py` — CI entry point (`--json`, `--evidence-dir`, `--min-samples`)
- `tests/test_safety_harness/test_promotion_gate.py` — TDD tests

## Usage
```
python3 scripts/run_promotion_gate.py                        # human-readable
python3 scripts/run_promotion_gate.py --json                 # JSON to stdout
python3 scripts/run_promotion_gate.py --min-samples 50       # custom threshold
python3 scripts/run_promotion_gate.py --evidence-dir /tmp    # custom dir
```
Exit code: 0 if GO, 1 if NO_GO.
