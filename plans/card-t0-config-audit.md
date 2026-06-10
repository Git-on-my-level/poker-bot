# Card T0: Config/Code Audit, Linter & Dead Code Scanner

**Priority:** 🔴🔴 MUST RUN FIRST (blocks T1-T4)
**Effort:** Medium-Large (~3-4 hours)
**Deliverables:** Audit report + **permanent linter tool** + cleaned codebase
**Files:** ALL src/*.py + ALL .yaml configs + NEW `tools/config_linter.py`

---

## Architecture Decision: Hybrid YAML + Typed Bridge + Linter

### Why Not Pure Python Config?

Moving all config to `.py` dataclasses sounds appealing (type checking! IDE autocomplete!), but it has a critical flaw for our use case:

| | Pure Python Config | **Hybrid (Chosen)** |
|---|---|---|
| Human editable? | ❌ Must know Python syntax | ✅ Clean YAML |
| Optimizer can tune? | ❌ Must edit .py files | ✅ Edits YAML directly |
| self_improve can patch? | ❌ Risky to self-modify .py | ✅ Safe YAML edits |
| Type safety? | ✅ Full | ✅ Via dataclass loading |
| Dead field detection? | ✅ Compiler/IDE | ✅ Our linter (below) |
| Deploy-time validation? | Import-time errors | ✅ Linter in deploy.sh |

**Verdict:** Keep YAML as the source of truth for humans and automated tuners. Add a **typed Python bridge** (dataclasses that load from YAML) plus a **static linter** that validates both sides match.

### What We're Building

```
┌─────────────────────────────────────────────────┐
│                  workflow                         │
│                                                     │
│  strategy_profile_pvp_v4.yaml                     │
│         │                                          │
│         ▼  (human / optimizer edits here)          │
│  ┌──────────────────┐                              │
│  │  Config Linter   │  ← NEW: static analysis tool │
│  │  (AST-based)     │     runs in ~2 seconds       │
│  └────────┬─────────┘                              │
│           │                                         │
│           ▼  exits non-zero if problems found      │
│  ┌──────────────────┐                              │
│  │  deploy.sh       │  ← hooks linter before every │
│  │  (gate)          │     deploy; blocks if dirty  │
│  └────────┬─────────┘                              │
│           │                                         │
│           ▼  (only passes if clean)                 │
│  Bot starts with validated config                  │
└─────────────────────────────────────────────────────┘
```

---

## Part A: The Linter (`tools/config_linter.py`)

A single Python script (~300-400 lines) using **AST analysis** (no imports of bot code needed). Runs standalone in ~2 seconds.

### Checks It Performs

#### A1. Dead YAML Fields (YAML → Code)
```
For every scalar key in every .yaml file:
    1. Resolve full key path (e.g., "jam_fold.jam_threshold_spr2")
    2. Search all .py files for string matches of:
       - The exact key name in a config.get() / .get() call
       - The key name as an attribute access after config/profile loading
       - The key name in a from_profile() or similar loader
    3. If ZERO matches found → FLAG as DEAD YAML KEY
```

**Example catch (already known):**
```yaml
# strategy_profile_pvp_v4.yaml
jam_fold:
  jam_threshold_spr2: 0.50    # 🗑️ DEAD — nothing reads this
  jam_threshold_spr3: 0.35    # 🗑️ DEAD — nothing reads this
```

#### A2. Orphaned Code Reads (Code → YAML)
```
For every config.get("key") / profile["section"]["key"] in .py files:
    1. Resolve what key path is being read
    2. Check if any .yaml file contains that key path
    3. If NOT found → FLAG as ORPHANED READ (hardcoded default only)
```
This finds tunable parameters that someone forgot to expose to YAML.

#### A3. Value Divergence
```
Where a key exists in BOTH YAML and code default:
    1. Compare values (with type awareness: float vs int vs bool vs list)
    2. If different → FLAG as DIVERGED
    3. Note which one wins at runtime (YAML override? Code default?)
```

#### A4. Dead Logic / Dead Code (NEW — user request)
```
Using AST analysis on all src/*.py files:

1. UNUSED FUNCTIONS:
   - Find all 'def func_name(...)' definitions
   - Search for callsites: 'func_name(' in any .py file
   - Exclude: test files, __main__ blocks, dunder methods that are called via dispatch
   - If zero external callsites → FLAG as DEAD FUNCTION

2. UNUSED IMPORTS:
   - Find all 'import X' and 'from X import Y' statements
   - Search file body for usage of X/Y after the import line
   - If never referenced → FLAG as UNUSED IMPORT

3. UNREACHABLE CODE:
   - Find 'return', 'raise', 'break', 'continue' statements
   - Check if there are non-comment lines AFTER them at same indent level
   - Flag blocks of 3+ unreachable lines

4. DEAD VARIABLES (assigned but never read):
   - Track variable assignments within each function
   - Flag variables that are assigned but never read or returned
   - (Exclude _-prefixed variables and loop variables)

5. EMPTY EXCEPTION HANDLERS:
   - Find 'except ...:' blocks with only 'pass' or empty body
   - These swallow errors silently — flag for review

6. COMMENTED-OUT CODE BLOCKS (>5 lines):
   - Find consecutive commented-out lines
   - Flag for cleanup decision
```

#### A5. Schema Validation (Bonus)
```
For known config sections, validate:
    - Numeric ranges (e.g., threshold must be 0.0-1.0)
    - Required keys present
    - List lengths match expectations
    - No typos in section names
```

### Output Format

```
$ python3 tools/config_linter.py

═══ CONFIG LINTER v1.0 ═══
Scanning: 8 YAML files, 14 Python files, 470 functions

✅ PASSED: 0 errors, 5 warnings

─── Warnings ───────────────────────────────────────

🗑️  DEAD YAML KEYS (3):
   strategy_profile_pvp_v4.yaml:15  jam_fold.jam_threshold_spr2 = 0.50
     → No code reads this key. Real threshold: JamFoldConfig.jam_threshold_default=0.60
   strategy_profile_pvp_v4.yaml:16  jam_fold.jam_threshold_spr3 = 0.35
     → No code reads this key.
   strategy_profile_pvp_v4.yaml:89  postflop.obsolete_flag = true
     → No code reads this key.

🔌 ORPHANED CODE READS (2):
   src/jam_fold.py:45  JamFoldConfig.jam_threshold_default = 0.60
     → No YAML key maps to this. Hardcoded only.
   src/postflop.py:212  MYSTERY_PARAM = 42
     → No YAML key maps to this.

⚠️  VALUE DIVERGENCES (1):
   jam_fold.jam_spr_threshold: YAML=3.5, Code default=3.0
     → Code default wins (from_profile() doesn't read this key)

💀 DEAD FUNCTIONS (4):
   src/postflop.py:450  def _legacy_sizing_v1(...)
     → Zero callsites. Looks like pre-V16 leftover.
   src/decision_engine.py:800  def _debug_dump_state(...)
     → Only called in commented-out code.

📦 UNUSED IMPORTS (2):
   src/postflop.py:5  import json
     → Never referenced in file body.
   src/hand_eval.py:3  import collections
     → Never referenced in file body.

🚫 UNREACHABLE CODE (1):
   src/main.py:250  5 lines after return statement (L255-259)

🤫 SILENT EXCEPTION HANDLERS (3):
   src/decision_engine.py:672  except Exception: pass
   src/postflop.py:1450  except: pass
   src/jam_fold.py:310  except ValueError: pass

📝 COMMENTED-OUT CODE (2):
   src/decision_engine.py:750-765  (16 lines)
   src/postflop.py:1900-1920  (21 lines)

─── Summary ───────────────────────────────────────
Dead YAML: 3  |  Orphaned reads: 2  |  Divergences: 1
Dead funcs: 4  |  Unused imports: 2  |  Unreachable: 1
Silent except: 3  |  Commented blocks: 2

Exit code: 1 (warnings found. Use --strict for errors.)
```

### CLI Interface

```bash
# Basic run (warnings = exit 0, errors = exit 1)
python3 tools/config_linter.py

# Strict mode (any finding = exit 1, good for CI)
python3 tools/config_linter.py --strict

# Check only specific category
python3 tools/config_linter.py.py --check dead-yaml,dead-functions

# JSON output for programmatic consumption
python3 tools/config_linter.py --json > lint-report.json

# Auto-fix safe items (remove dead YAML keys, unused imports)
python3 tools/config_linter.py --fix  # interactive confirmation

# Generate CONFIG_MAP.md
python3 tools/config_linter.py --gen-config-map
```

---

## Part B: CONFIG_MAP.md Generator

Part of the linter (`--gen-config-map` flag). Generates a living document:

```markdown
# Poker Bot Configuration Map
> Auto-generated by tools/config_linter.py. Do not edit manually.

## Jam Fold Section (`jam_fold`)

| Parameter | Type | YAML Key | Code Location | Default | Range | Used By |
|-----------|------|----------|---------------|---------|-------|---------|
| spr_threshold | float | jam_fold.spr_threshold | jam_fold.py:41 | 3.0 | 1.0-10.0 | is_jam_fold_zone() |
| spr_ultra_low | float | jam_fold.spr_ultra_low | jam_fold.py:42 | 2.0 | 1.0-5.0 | compute_jam_threshold() |
| jam_threshold_default | float | *(missing from YAML)* | jam_fold.py:45 | 0.60 | 0.0-1.0 | compute_jam_threshold() |
| ...

## Postflop Section (`postflop`)
...
```

This becomes the single source of truth. Any future developer (or future self_improve/optimizer) can look here to find WHERE a parameter lives and WHAT it does.

---

## Part C: Deploy.sh Integration

Add to deploy.sh as a **pre-flight gate**:

```bash
# In deploy.sh, right before git commit + launch:
echo "=== Running config linter ==="
python3 tools/config_linter.py --strict
LINTER_EXIT=$?
if [ $LINTER_EXIT -ne 0 ]; then
    echo "⚠️  Linter found issues. Deploy anyway? (y/N)"
    read -r CONFIRM
    if [ "$CONFIRM" != "y" ]; then
        echo "Deploy aborted. Fix issues or use --no-lint."
        exit 1
    fi
fi
```

Also add a cron job or git hook option:
```bash
# Optional: pre-commit hook
# .git/hooks/pre-commit → runs linter, blocks commit if --strict fails
```

---

## Part D: The One-Time Audit (T0 Proper)

Run the linter for the first time → get full report → fix everything → re-run → confirm clean.

### Execution Plan

1. **Write linter** (~300-400 lines Python, AST-based)
2. **Run linter** → capture full report
3. **Fix round 1:** Remove dead YAML keys (comment out first, delete in follow-up)
4. **Fix round 2:** Add missing YAML keys for orphaned reads (where appropriate)
5. **Fix round 3:** Resolve value divergences (decide correct value, document)
6. **Fix round 4:** Remove/comment dead functions
7. **Fix round 5:** Remove unused imports
8. **Fix round 6:** Review silent exception handlers (add logging or re-raise)
9. **Fix round 7:** Clean up commented-out code blocks
10. **Re-run linter** → confirm zero findings
11. **Generate CONFIG_MAP.md**
12. **Git commit:** "T0: config audit, linter, dead code cleanup"
13. **Verify bot still runs** (deploy.sh with new code)

---

## Acceptance Criteria

- [ ] **`tools/config_linter.py` exists and runs in <5 seconds**
- [ ] **Detects all 3 known dead YAML keys** (jam_threshold_spr2, spr3, any others)
- [ ] **Detects orphaned code reads** (JamFoldConfig fields with no YAML mapping)
- [ ] **Finds dead functions** (zero-callsite functions excluding tests/dunders)
- [ ] **Finds unused imports** per file
- [ ] **Finds unreachable code blocks**
- [ ] **Finds silent exception handlers**
- [ ] **`--json` output works** for programmatic use
- [ ] **`--gen-config-map` produces valid CONFIG_MAP.md**
- [ ] **`--fix` safely removes dead YAML keys** (with backup)
- [ ] **deploy.sh calls linter** before every deploy
- [ ] **Post-cleanup: linter runs clean** (zero warnings in strict mode)
- [ ] **Bot still runs successfully** after all cleanup
- [ ] **CONFIG_MAP.md generated** and accurate

---

## Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| False positive: flags a used key as dead | Medium | Could break working code | Linter uses **comment-out not delete** for auto-fix. Manual review required before deletion |
| AST analysis misses dynamic config access (e.g., `config.get(variable_name)`) | Low | False "clean" report | Note limitation in docs. Dynamic accesses rare in this codebase. |
| Linter itself has bugs | Medium | Blocks deploys falsely | `--no-lint` flag in deploy.sh as emergency bypass. Linter warnings don't error by default (only --strict). |
| Cleanup breaks bot | Low | Money-loss | Run bot 50+ hands between each fix round. Git revert always available. |
| CONFIG_MAP goes stale over time | High | Future confusion | Integrate `--gen-config-map` into deploy.sh so it regenerates every deploy |

---

## Estimated Size

| Component | Lines | Time |
|---|---|---|
| Linter core (AST parser) | ~200 lines | 1 hr |
| Check implementations (A1-A6) | ~150 lines | 45 min |
| CLI / output formatting | ~50 lines | 15 min |
| CONFIG_MAP generator | ~40 lines | 15 min |
| Fix/interactive mode | ~30 lines | 15 min |
| **Total linter** | **~470 lines** | **~2.5 hrs** |
| Running audit + fixes | N/A | ~1-1.5 hrs |
| **Total T0** | | **~4 hours** |

Can be parallelized: one subagent writes linter, another starts manual audit of known-dead keys. But linter should be written first since it accelerates everything else.

---

## Dependency Graph (Updated)

```
T0 (Audit + Linter + Cleanup) ──┐
  ├─ Part A: Write linter        │
  ├─ Part B: Run initial audit   │
  ├─ Part C: Fix all findings    │
  ├─ Part D: Generate CONFIG_MAP │
  └─ Part E: Wire into deploy.sh │
                                 ├──→ T5: Integration Test
T1 (SPR Jam Thresholds) ─────────┤
T2 (Position Sizing) ────────────┤
T3 (Opponent Scaling) ───────────┤   (all blocked until T0 clean)
T4 (Polarized Sizing) ───────────┘
```

---

## Why This Is Worth 4 Hours

Without this tool, **every future change carries invisible risk**:
- Optimizer changes a YAML key → nothing happens (dead key) → bot behavior unchanged, we THINK we tuned it
- Developer adds a new parameter to code → forgets to add to YAML → hardcoded forever
- Function gets orphaned during refactor → dead code confuses future readers
- Silent except handler swallows a real bug → hours of debugging

**The linter pays for itself on the first deploy it blocks.** After that, it's free insurance.
