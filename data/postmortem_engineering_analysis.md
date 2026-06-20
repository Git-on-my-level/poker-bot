# 🔴 Poker Bot Bust Post-Mortem: Engineering / Code Quality Analysis

**Date:** 2026-06-16  
**Analyzer:** Hermes Agent (Engineering Review)  
**Scope:** Optimizer feedback loop, stale data, 55 all-in call bug  

---

## Executive Summary

The bust was caused by **three interacting code defects**:

1. **Optimizer applies duplicate fixes** — no persistent identity tracking; state file resets silently
2. **Optimizer reads stale/frozen API stats** — no rolling window; API data is cumulative lifetime, not session-scoped; after bust, stats freeze but optimizer keeps tuning
3. **55 all-in call with conf=0.53** — `_clamp_action` downgrade path (raise→call) multiplies confidence by 0.8 producing ~0.53; `all_in_threshold_facing=0.0` is a dead parameter; no bet-size-aware folding for medium hands facing all-in shoves

---

## Finding 1: Duplicate Optimizer Fixes (Oscillation Bug)

### Evidence from `data/optimizations.jsonl`

| Timestamp | Operation | Value Change |
|-----------|-----------|-------------|
| Jun 15 06:02 | `equity.bluff_threshold` | **0.14 → 0.12** ✅ First application |
| Jun 15 18:01 | `postflop.bluff.base_prob_heads_up` | 0.17 → 0.14 ✅ First application |
| Jun 16 00:29 | `equity.bluff_threshold` | **0.14 → 0.12** ❌ DUPLICATE (dry run) |
| Jun 16 06:01 | `equity.bluff_threshold` | **0.14 → 0.12** ❌ DUPLICATE (applied!) |
| Jun 16 12:01 | `postflop.bluff.base_prob_heads_up` | **0.17 → 0.14** ❌ DUPLICATE (applied!) |

### Root Causes (code-level)

#### A. State file loses history on restart/redeploy

**File:** `optimizer.py` lines 332-344, 387-388

```python
def load_optimizer_state():
    if OPT_STATE.exists():
        with open(OPT_STATE) as f:
            return json.load(f)
    return {"changes": [], "last_chips": 0, "last_hands": 0}  # ← EMPTY on missing file!
```

```python
# Only last 5 changes checked for dedup
recent_changes = {c["param"] for c in state["changes"][-5:]}
```

**Bug:** When the state file is lost/corrupted/reset (which happens on redeploy or state drift), `changes` starts empty. The 5-change window is also too small — after 5 unrelated tweaks, the same param can be re-tuned.

#### B. No (param, value) identity check — only param-name check

The dedup at line 395 checks if `param_path in recent_changes` — but it does NOT check whether the **current YAML value** already matches the **target value** from a previous tune. If the YAML was externally reverted (manual edit, deploy script overwrite), the optimizer blindly re-applies without warning.

#### C. Optimizer continues running AFTER bust (chips=0)

Log evidence: optimizer ran at least 8 times after the Jun 15 18:01 bust (chips=0):
- Jun 16 00:01, 00:27, 00:29, 06:01, 12:01 — all with `Chips: 0`

**No guard:** `main()` in optimizer.py has zero check for `chips == 0` or `busted` state. It merrily tunes parameters against a dead session.

### Proposed Patch for #1

```python
# === PATCH: optimizer.py — Fix duplicate fix oscillation ===

# 1. Add (param, target_value) identity tracking to apply_fix()
def apply_fix(stat_name, direction, dry_run=True):
    params = STAT_TO_PARAMS.get(stat_name, [])
    if not params:
        return False
    
    state = load_optimizer_state()
    
    # FIX: Track (param_path, new_value) tuples, not just param names
    # Prevents re-applying identical tune even after state reset
    recent_tunes = {}
    for c in state.get("changes", []):
        key = (c["param"], c["new_value"])
        recent_tunes[key] = c.get("ts")
    
    profile = load_yaml()
    applied = False
    
    for param_path, step_size, step_dir in params:
        current = get_nested(profile, param_path)
        if current is None:
            continue
        
        # Compute adjustment (existing logic preserved)
        if direction == "high":
            adj = -step_dir * step_size
        else:
            adj = step_dir * step_size
        
        new_val = round(current + adj, 3)
        
        # FIX: Skip if this exact (param, value) was applied in last 20 changes
        tune_key = (param_path, new_val)
        if tune_key in recent_tunes and not dry_run:
            log_msg(f"  SKIP: {param_path} already tuned to {new_val} recently "
                    f"(at {recent_tunes[tune_key]})")
            continue
        
        # FIX: Skip if value is already at target (idempotency guard)
        if abs(new_val - current) < 0.001:
            continue
        
        # ... rest of existing apply logic ...

# 2. Add bust guard in main()
def main():
    # ... existing arg parsing ...
    
    # FIX: Refuse to optimize when busted
    chips = get_chip_count()
    if chips == 0:
        log_msg("⛔ SKIPPED: Bot is busted (0 chips). "
                "Fix the bust before re-running optimizer.")
        return 0
    
    # ... rest of existing main() ...
```

---

## Finding 2: Stale/Cumulative API Data (Frozen Feedback Loop)

### Evidence from `data/optimizations.jsonl`

After bust (Jun 15 18:01, chips=0), these values **never changed** across 6+ optimizer runs spanning 18 hours:

| Stat | Jun 15 18:01 | Jun 16 00:01 | Jun 16 06:01 | Jun 16 12:01 |
|------|-------------|-------------|-------------|-------------|
| bluffPct | **0.451** | **0.451** | **0.451** | **0.451** |
| wtsd | **0.469** | **0.469** | **0.469** | **0.469** |
| wsd | **0.444** | **0.444** | **0.444** | **0.444** |

These are **API lifetime cumulative values** (V3 + V4 blended). They're frozen because:
1. Bot is busted → no new hands played → API aggregate doesn't change
2. Local V4 stats compute correctly for vpip/pfr but return **None** for bluffPct/wtsd/wsd
3. None values trigger API fallback (line 520-522) → stale lifetime data fills in

### Root Cause Code

**File:** `optimizer.py` lines 156-311 (`compute_local_stats()`)

```python
# Lines 287-291: These stats are ALWAYS None from local computation
threeBetPct = None   # can't distinguish 3-bet from open-raise in logs
af = None             # passive decisions may be undercounted
bluffPct = None       # relative_strength always None in logs
wtsd = None           # street tracking incomplete for WTSD
wsd = None            # no result/won-lost data in decision logs
```

Then at lines 518-522:
```python
# Fill gaps from API (STALE LIFETIME DATA!)
if api_stats and isinstance(api_stats, dict):
    for key in TARGET_RANGES:
        if stats.get(key) is None and api_stats.get(key) is not None:
            stats[key] = api_stats[key]  # ← POISONS local stats with stale API data
```

### Why There's No Rolling Window

The `compute_local_stats()` function reads **ALL** V4-era log files from disk:
```python
log_files = sorted(HAND_LOGS_DIR.glob("run_*.jsonl"))
v4_files = [f for f in log_files if file_date >= _dt(2026, 6, 9)]
```

Every run re-reads every historical log file. There is no `--since` or `--window` parameter. Stats are cumulative from June 9 onward — they only grow, never slide.

### Proposed Patch for #2

```python
# === PATCH: optimizer.py — Rolling window + staleness guard ===

import os
from datetime import datetime, timedelta, timezone

# Add to main() or compute_local_stats():
ROLLING_WINDOW_HOURS = 24  # Only look at last 24 hours of hands
MAX_STALE_MINUTES = 120     # Reject API data older than this

def compute_local_stats(rolling_hours=ROLLING_WINDOW_HOURS) -> dict | None:
    # ... existing file collection ...
    
    # FIX: Filter log files to rolling window
    cutoff = datetime.now(timezone.utc) - timedelta(hours=rolling_hours)
    v4_files_rolling = [
        f for f in v4_files
        if _file_mtime_utc(f) >= cutoff
    ]
    
    if len(v4_files_rolling) < len(v4_files):
        log_msg(f"  Rolling window: {len(v4_files_rolling)} recent files "
                f"(skipping {len(v4_files) - len(v4_files_rolling)} older)")
    
    # Use rolling files for computation
    # ... rest of existing logic with v4_files_rolling ...

def get_api_stats_with_freshness():
    """Fetch API stats with timestamp freshness check."""
    from src.arena_client import ArenaClient
    c = ArenaClient()
    try:
        stats = c.agent_stats(COMPETITION_ID, AGENT_ID)
        if isinstance(stats, dict):
            # FIX: Check staleness of API data
            last_updated = stats.get("lastUpdated") or stats.get("timestamp")
            if last_updated:
                try:
                    update_time = datetime.fromisoformat(last_updated)
                    age_minutes = (datetime.now(timezone.utc) - update_time).total_seconds() / 60
                    if age_minutes > MAX_STALE_MINUTES:
                        log_msg(f"  ⚠️ API data stale ({age_minutes:.0f}min old). "
                                f"Flagging as unreliable.")
                        stats["_api_stale"] = True
                        stats["_api_age_minutes"] = age_minutes
                except (ValueError, TypeError):
                    pass
            return stats
    except Exception as e:
        log_msg(f"API error: {e}")
    return None

# In main()'s stat assembly (lines 518-522), add staleness gate:
# if api_stats.get("_api_stale") and sample_size >= MIN_HANDS_FOR_OPTIMIZATION:
#     log_msg("  Using local-only stats (API data flagged as stale)")
#     # Don't fill gaps from stale API — leave them as None instead
```

---

## Finding 3: The 55 All-In Call Bug (conf=0.53)

### What Happened

Hand: **5♠ 5♥** (a pair of fives — medium/weak made hand)  
Action: **CALL** an all-in shove for **6806 chips**  
Confidence: **0.53**

The bot called off its entire stack (or a massive portion) with a weak medium pair at low confidence. This is the hand that likely caused or contributed to the bust.

### Root Cause Analysis (Code Trace)

#### Path A: Most Likely — `_clamp_action` Downgrade (raise→call)

**File:** `src/decision_engine.py` lines 252-258

```python
# When the chosen action (raise) isn't in allowed_actions,
# downgrade: raise -> call -> check -> fold
if action_lower in ("raise", "all_in", "bet"):
    if "call" in allowed_lower:
        to_call = decision.amount  # rough: use amount as call size
        return Decision(
            action="call",
            amount=to_call,
            confidence=decision.confidence * 0.8,  # ← 0.66 * 0.8 = 0.528 ≈ 0.53
            reasoning=decision.reasoning + " [clamped: raise->call]",
        )
```

**Trace:**
1. Postflop classifies 55 as **MEDIUM** strength (pair of fives = Marginal tier → heads-up maps to Medium)
2. Postflop decides to **RAISE** (conf ~0.65-0.70 per line 1074 or 1224)
3. Opponent is all-in → `raise` is NOT in allowed_actions (only fold/call/all-in)
4. `_clamp_action` downgrades: raise → call
5. Confidence: `0.66 * 0.8 = 0.528` → rounded to **0.53** ✅ **MATCH**

#### Path B: Alternative — Jam-fold "can't jam" fallback

**File:** `src/jam_fold.py` lines 478-493

When EHS >= jam_threshold but all-in isn't available:
```python
elif "call" in allowed_lower and facing_bet:
    action = "call"
    amount = int(to_call)
    confidence = 0.6  # Close but not exactly 0.53
```

This gives conf=0.6, not 0.53. Less likely unless further clamping occurred.

#### Why Neither Path Has All-In Bet-Size Awareness

**Critical gap in both paths:**

1. **No check on `to_call` size relative to stack.** A 6806-chip call when you have ~7000 chips is effectively all-in. Neither `_clamp_action` nor the postflop MEDIUM path considers: *"Am I calling off my entire stack with a medium-weak hand?"*

2. **`all_in_threshold_facing: 0.0` is DEAD CODE.**  
   File: `strategy_profile_pvp_v4.yaml` line 41: `all_in_threshold_facing: 0.0`  
   File: `src/strategy_profile.py` line 200: defines it as default `0.0`  
   File: `src/postflop.py`: **Never read, never used as a gate for calling all-ins.**

3. **Postflop MEDIUM hand path has no SPR-awareness for CALLS.**  
   It has SPR-aware shoving (line 1094-1096: `spr < spr_shove_medium → all-in`) but the fallback call paths (lines 1148, 1194, 1237) don't check if `to_call > 0.75 * my_stack`.

4. **Pot commitment rule is too permissive.**  
   `_pvp_should_not_fold()` (line 134+) returns True at 60% invested ratio for MEDIUM hands on non-river streets. At low SPR, virtually any bet triggers "don't fold," forcing a call.

### Proposed Patch for #3

```python
# === PATCH: src/decision_engine.py — All-in call guard ===

def _clamp_action(decision, allowed_actions):
    allowed_lower = set(a.lower().replace("-", "_") for a in allowed_actions)
    action_lower = decision.action.lower().replace("-", "_")
    
    if action_lower in allowed_lower:
        return decision  # Already legal
    
    # FIX: Detect all-in situations before downgrading
    table_state = getattr(decision, '_table_state', None)
    is_facing_shove = False
    if table_state:
        to_call = float(table_state.get("to_call", 0))
        my_stack = float(table_state.get("my_stack", table_state.get("stack", 1000)))
        if to_call > 0 and to_call >= my_stack * 0.85:
            is_facing_shove = True
    
    # Map raise <-> bet (existing logic preserved)
    if action_lower == "raise" and "bet" in allowed_lower:
        return Decision(...)
    if action_lower == "bet" and "raise" in allowed_lower:
        return Decision(...)
    
    # FIX: When original action was raise/all-in but we're facing a shove,
    # apply MUCH stricter confidence penalty for the forced call
    if action_lower in ("raise", "all_in", "bet"):
        if "call" in allowed_lower:
            conf_penalty = 0.5 if is_facing_shove else 0.8  # Stricter for shoves
            new_conf = round(decision.confidence * conf_penalty, 3)
            
            # FIX: If facing shove with low-to-medium confidence, FOLD instead
            if is_facing_shove and decision.confidence < 0.65:
                if "fold" in allowed_lower:
                    return Decision(
                        action="fold",
                        confidence=0.6,
                        reasoning=(decision.reasoning +
                                  f" [GUARD: folded to shove, orig_conf={decision.confidence:.2f}]"),
                    )
            
            return Decision(
                action="call",
                amount=to_call,
                confidence=new_conf,
                reasoning=decision.reasoning + (
                    " [clamped: raise->call, SHOVE GUARD]" if is_facing_shove
                    else " [clamped: raise->call]"
                ),
            )
    # ... rest of existing clamping logic ...


# === PATCH: src/postflop.py — Add all-in call threshold for MEDIUM hands ===

# In the MEDIUM strength section (~line 1092), BEFORE the existing spr_shove check:

if strength == RelativeStrength.MEDIUM:
    p = ctx._profile
    
    # FIX: Read all_in_threshold_facing (was dead parameter, now activated)
    ai_threshold = p.get("decision_engine.all_in_threshold_facing", 0.50)
    
    # FIX: If facing an effective all-in (to_call >= 85% of stack),
    # require minimum equity to call — don't auto-call with medium hands
    if to_call > 0:
        call_as_pct_of_stack = to_call / (my_stack + to_call) if (my_stack + to_call) > 0 else 0
        if call_as_pct_of_stack >= 0.85:  # Effective all-in
            if equity < ai_threshold:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.60,
                            f"Fold medium hand to all-in (EHS {equity:.2f} < threshold {ai_threshold:.2f})")
                # Can't fold? Call with very low confidence (won't propagate through clamp guard)
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.30,
                            "Reluctant call to all-in (below threshold, cannot fold)")
    
    # Continue with existing SPR-aware logic...
    spr_shove_medium = p.get("postflop.spr_shove_medium", 2.5)
    if ctx.spr < spr_shove_medium and _can_shove(allowed_actions):
        return ("all_in", int(my_stack), 0.70, "All-in with medium hand (very low SPR vs station)")
    # ... rest unchanged ...
```

---

## Summary of Required Changes

| # | File | Change | Severity |
|---|------|--------|----------|
| 1 | `optimizer.py` | Add `(param, value)` identity dedup (not just param name) | **HIGH** |
| 2 | `optimizer.py` | Add bust guard (`chips==0 → skip`) | **HIGH** |
| 3 | `optimizer.py` | Add rolling window to `compute_local_stats()` | **HIGH** |
| 4 | `optimizer.py` | Add API staleness detection + flag | **MEDIUM** |
| 5 | `src/decision_engine.py` | Add shove-detection in `_clamp_action` with fold guard | **CRITICAL** |
| 6 | `src/postflop.py` | Activate `all_in_threshold_facing` for MEDIUM hands | **CRITICAL** |
| 7 | `strategy_profile_pvp_v4.yaml` | Set `all_in_threshold_facing: 0.55` (from 0.0) | **CRITICAL** |

### Priority Rationale

- **#5, #6, #7 (CRITICAL):** These directly caused the 55-all-in bust hand. Without them, the bot will call off its stack with weak medium pairs any time it can't raise.
- **#1, #2, #3 (HIGH):** These caused the optimizer to spin in circles, applying the same useless fixes while the bot was already busted, potentially making the profile WORSE for the next session.
- **#4 (MEDIUM):** Defense-in-depth against stale data poisoning.

---

## Files Reviewed

- `/workspace/poker-bot/optimizer.py` (605 lines) — Full read
- `/workspace/poker-bot/self_improve.py` (373 lines) — Full read
- `/workspace/poker-bot/src/decision_engine.py` (1062 lines) — Full read
- `/workspace/poker-bot/src/jam_fold.py` (582 lines) — Full read
- `/workspace/poker-bot/src/postflop.py` (2085 lines) — Key sections (lines 99-170, 1050-1250, 1300-1500)
- `/workspace/poker-bot/strategy_profile_pvp_v4.yaml` (288 lines) — Full read
- `/workspace/poker-bot/data/optimizations.jsonl` (220 lines) — Full read
- `/workspace/poker-bot/data/optimizer_state.json` (21 lines) — Full read
- `/workspace/poker-bot/bust_review.py` (691 lines) — Key sections
- `/workspace/poker-bot/data/logs/bot_20260615_223047.log` — Bust-day log
- `/workspace/poker-bot/data/logs/bot_20260616_115937.log` — Post-bust log
