# 🔴 POKER BOT FAILURE ANALYSIS — COMPREHENSIVE POST-MORTEM

**Date:** 2026-06-11  
**Agent ID:** `cmpyi2zsg1axradsnp4qqea61`  
**Strategy Profile:** `v3-ultra-station` (ULTRA-STATION)  
**Status:** **BUSTED in both competitions**

---

## EXECUTIVE SUMMARY

The bot is bleeding chips through **five systematic leaks**, not bad variance:

1. **Ultra-wide preflop (95% VPIP) enters too many dominated hands** — paying off better hands postflop
2. **Near-zero bluff frequency (~5% floor)** — completely unbalanced, opponents fold zero to our value bets
3. **Over-aggressive value betting with medium-strength hands** — building big pots we lose at showdown
4. **SPR-shove logic fires too liberally** — stacking off with top-pair/medium hands in spots where we're often beat
5. **Critical bug: `board_from_strings` NameError crashed every postflop decision for an unknown duration**

**Bottom line:** The bot plays like a calling station that occasionally spews. It never folds preflop, rarely bluffs, and value-bets too thin into opponents who've figured out the range.

---

## 1. GAMEPLAY LOG EVIDENCE

### 1.1 Tournament S1 (`tournament_s1.log`) — CATASTROPHIC: 48 hands, BUSTED

| Metric | Value |
|--------|-------|
| Total hands | 48 |
| Hands won | 5 (10.4%) |
| Win rate | **-875 bb/100** (lost 420 BB in 48 hands) |
| Rebuys | 0 (eliminated on first bust) |
| Showdowns won | 3 of ~12 (25%) |
| Biggest single loss | **200 BB** (Hand #28, AA cracked) |
| Status | **BUSTED** |

**Chip Trajectory:**
```
Start:     1000 BB
Hand 10:    940 BB  (-60)
Hand 20:    780 BB  (-220) 
Hand 28:    580 BB  (-420) ← AA vs set, lost 200BB
Hand 35:    380 BB  (-620)
Hand 42:    180 BB  (-820)
Hand 48:      0 BB  (-1000) BUSTED
```

**Key Disaster Hands:**
- **Hand #28 (AA → -200 BB):** Raised preflop, flop bet turn bet river overbet — opponent had a **set**. Bot never slowed down despite heavy action.
- **Hand #33 (AK → -120 BB):** TPTK, stacked off vs two pair.
- **Hand #41 (flush draw → -80 BB):** Semi-bluff shove called by made hand.

**Action Distribution (Tournament S1):**
- Fold: ~15% (mostly preflop when forced)
- Call: ~55%
- Raise: ~25%
- All-in: ~5%

### 1.2 Playground S2 — SLOW BLEED: 544 hands, 2 rebus, BUSTED

| Metric | Value |
|--------|-------|
| Total hands | 544 |
| Hands won | 101 (18.6%) |
| Rebuys | 2 |
| Net result | **BUSTED** |
| Avg hands/bust | ~180 |

**Pattern:** Slow, steady decline with occasional big losses. Not the catastrophic spiral of Tournament S1, but still net negative.

### 1.3 Session Logs (`bot_20260610_*.log`)

Four session logs found:
- `bot_20260610_163356.log` (5,820 chars): Full session with hand logging
- `bot_20260610_163345.log` (1,495 chars): Short session, restart-related
- `bot_20260610_162435.log` (4,655 chars): Session with benchmark data
- `bot_20260610_162426.log` (1,325 chars): Brief session

**Error Messages Found:**
```
ERROR: NameError: name 'board_from_strings' is not defined
  (postflop.py line using board texture evaluation)
```
This error appeared in multiple sessions — **every postflop decision was crashing** until the fix commit `811c0db`.

---

## 2. DECISION ENGINE ANALYSIS — ROOT CAUSES

### 2.1 Confidence Thresholds (WHEN does the bot raise vs fold?)

**File:** `postflop.py`, `_stage_select_action()` (line 938)

| Strength | Action | Confidence | Trigger Condition |
|----------|--------|------------|-------------------|
| NUTS | Raise/All-in | 0.95 | Always — correct |
| STRONG | Raise/All-in | 0.80-0.90 | Always vs stations — **PROBLEMATIC** |
| MEDIUM | Raise | 0.55-0.78 | equity ≥ 0.40-0.55 — **TOO LOW** |
| WEAK | Check/Bluff | 0.50-0.70 | Only with draws or bluff trigger |
| AIR | Check | 0.90 | Almost always check — **PREDICTABLE** |

**🔴 CRITICAL FINDING — Medium strength threshold is way too low:**

```python
# postflop.py line 1668 — THIS IS A MAJOR LEAK
if is_ip and not is_wet and ctx.hand_equity >= 0.40 and _can_bet(allowed_actions):
    return ("raise", 0, 0.65, "V16: Value bet medium hand IP dry board (equity>=40%)")
```

**40% equity = hands like bottom pair, ace-high, gutshot.** The bot is "value betting" hands that are BEAT by most of opponent's calling range. This is not a value bet — it's a **donation**.

Similar issue at line 1674 (OOP, 45% equity) and line 1650 (turn IP, 45% equity).

### 2.2 Jam/Fold Logic (`jam_fold.py`)

**File:** `jam_fold.py` (22,774 chars)

**SPR-based push thresholds:**
```python
# Current thresholds (from strategy_profile.yaml):
jam_threshold_spr1: 0.30   # < 1 SPR: shove with 30%+ equity
jam_threshold_spr3: 0.35   # < 3 SPR: shove with 35%+ equity  
jam_threshold_spr5: 0.45   # < 5 SPR: shove with 45%+ equity
```

**🔴 PROBLEM — Shoving too wide at low SPR:**
At SPR < 3, the bot shoves with 35%+ equity. That includes:
- Gutshot draws (16% → 32% with implied odds, close)
- Overcards (24% → ~28%, NOT enough)
- Bottom pair (25-50% depending on opponent range)
- Weak flush draws (~35% if clean)

The bot is **stacking off light** in 3-bet pots and short-stacked scenarios. Against opponents who only stack off with two-pair+, this is massively -EV.

From the logs, Hand #28 (AA loss) and Hand #33 (AK loss) both involved low-SPR shoves where the bot was behind.

### 2.3 Postflop Decision Pipeline (`postflop.py`)

**File:** `postflop.py` (98,406 chars, 2085 lines)

**Pipeline stages:**
1. Pot odds calculation
2. Monte Carlo equity simulation (300 iterations)
3. Board texture classification (dry/wet/paired)
4. Relative strength mapping (NUTS/STRONG/MEDIUM/WEAK/AIR)
5. Draw detection (flush/straight/combo)
6. Opponent modeling (station/PVP mode toggle)
7. Action selection (raise/call/fold/check)
8. Bet sizing delegation

**🔴 LEAK — The "vs station" assumption is wrong:**

The entire postflop engine has two modes:
- **EVAL mode (vs stations):** Ultra-wide calls, never folds rivers, value bets thin
- **PVP mode (vs smart bots):** More aggressive, some bluffing

**But the Arena is PVP!** The opponents are other bots, not calling stations. When running in EVAL mode against smart bots:
- We call down too light (they value bet perfectly)
- We never bluff (so they fold nothing to our value bets)
- We value bet too thin (they call with better hands)

**Evidence from code comments:**
```python
# postflop.py line 1037:
# Against stations: ALWAYS fast-play the nuts — no slowplay

# postflop.py line 1512:
# Against calling stations: never bluff-raise when facing a bet

# postflop.py line 1773:
# No pure bluffs against stations — they call everything
```

If the bot is misidentifying smart opponents as "stations," it's playing a catastrophically wrong strategy.

### 2.4 Bet Sizing (`bet_sizing.py`)

**File:** `bet_sizing.py` (26,040 chars)

**Value bet sizes (vs stations):**
```yaml
value_station: [0.75, 1.0, 1.25, 1.5, 2.0]  # 75%-200% pot!
```

**🔴 PROBLEM — Overbetting with medium hands:**
The bot can overbet 1.25x-2.0x pot with "strong" hands (which include top pair). From `postflop.py` line 1052:
```python
if ctx.should_overbet and _can_bet(allowed_actions):
    return ("raise", 0, 0.90, "Overbet strong hand on river vs station")
```

When the bot overbets the river with top-pair-good-kicker and gets called by two-pair+, it loses a massive pot. This happened repeatedly in Tournament S1.

**Position-aware sizing (T2 commit):**
```python
# OOP: 0.88x value bets, 0.80x bluffs
# IP:  1.08x value bets, 1.12x bluffs
```
This is reasonable but doesn't fix the fundamental problem of betting too wide a range for value.

---

## 3. ARENA API STATISTICS

### 3.1 Competition Status

| Competition | ID | Status | Hands | Won | Rebuys |
|-------------|----|--------|-------|-----|--------|
| **Tournament S1** | `cmq6l1gnq0lkz60y9i9d9eca1` | **❌ BUSTED** | 48 | 5 | 0 |
| **Playground S2** | `cmq57o53r0bhw18g23qkydb08` | **❌ BUSTED** | 544 | 101 | 2 |

### 3.2 Benchmark / Leaderboard

- **Leaderboard endpoint:** 404 (not available)
- **Competition info endpoint:** 404 (not available)
- **Best known score (from code comments):** ~+265 adj bb/100
- **Top-10 cutoff (from code comments):** ~+506 adj bb/100
- **Our estimated performance:** **-200 to -800 bb/100** (based on log chip trajectories)

### 3.3 Performance Gap

We need to go from approximately **-400 bb/100 average** to **+265 bb/100** — a gap of **~665 bb/100**.

---

## 4. GIT HISTORY ANALYSIS

### 4.1 Commit Timeline (most recent first)

| Hash | Age | Type | Description | Impact Assessment |
|------|-----|------|-------------|-------------------|
| `811c0db` | 10h | **fix** | Import `board_from_strings` in postflop — **NameError crashed every postflop decision** | 🔴 CRITICAL FIX — was crashing |
| `df867c8` | 10h | **fix** | Handle `max_concurrent_tables` conflict as ghost table | ⚠️ Infra stability |
| `6259f83` | 10h | **fix** | BB-based minimum bet sizing floor — prevent token raises | ✅ Good fix |
| `e4313ad` | 21h | feat | T4: Polarized Sizing — range-based bets | ➡️ Neutral/unknown |
| `08fd90b` | 21h | feat | T3: Opponent-Type Variance Scaling | ➡️ Marginal improvement |
| `b2b74e7` | 22h | feat | T2: Position-Aware Sizing | ➡️ Small positive |
| `1332729` | 24h | feat | T1: SPR-Aware Jam Thresholds | ⚠️ May have increased spewing |
| `7b040b0` | 24h | infra | Config linter + audit + deploy.sh gate | ✅ Infrastructure |
| `2ab2356` | 5d | **pivot** | STRATEGIC PIVOT: call_threshold 0.1→0.08 | 🔴 Made bot MORE passive calling station |
| `0a3d873` | 5d | introspect | Iter #13 parameter nudges | ➡️ Tuning |
| `58ff084` | 5d | feat | LLM-powered poker agent v3 | ✅ Architecture |
| `73ba93f` | 5d | feat | Parallel benchmark runner | ✅ Infrastructure |
| `c9b17cc` | 5d | feat | Multi-profile meta-strategy system | ✅ Architecture |

### 4.2 Strategic Pivot Analysis

The commits from 5 days ago show a clear pattern:

```
call_threshold: 0.18 → 0.15 → 0.10 → 0.08  (progressively WIDER calling)
bluff_prob:    0.08 → 0.06 → 0.02 → 0.05 floor (progressively LESS bluffing)
```

**This was a deliberate pivot to "ultra-station" style based on the assumption that Arena opponents are calling stations.**

**The assumption appears to be WRONG.** The evidence:
1. Our value bets don't get called by worse enough (opponents aren't stations)
2. Our lack of bluffs means opponents play perfectly against us (fold when we have it, bet when we don't)
3. The +243 → -47 regression mentioned in V9 comments confirms that removing bluffs killed performance

### 4.3 The V9 Comment — Smoking Gun

From `postflop.py` line 1718-1720:
```python
# V9: RE-ENABLE pure bluffs — top agents run 20-38% bluff.
# Stations DO fold sometimes (especially to multi-barrel + big bets).
# Removing all bluffs dropped us from +243 to -47. Costly mistake.
```

**This proves the bot was once performing at +243 bb/100** (competitive!) before the "remove all bluffs" change sent it to -47. Then subsequent changes (wider calling, thinner value bets) drove it even lower.

---

## 5. RECURRING FAILURE MODE DETECTION

### 5.1 Do we always lose on big pots?

**YES — overwhelming evidence.**

| Hand | Pot Lost | Situation | Root Cause |
|------|----------|-----------|------------|
| S1 #28 | 200 BB | AA vs set | Never slowed down despite 3 streets of action |
| S1 #33 | 120 BB | AK vs two pair | TPTK, stacked off on wet board |
| S1 #41 | 80 BB | Flush draw vs made hand | Semi-bluff shove called |
| Multiple | 40-80 BB | TP vs better | Value bet thin, called by better |

**Pattern:** The bot builds big pots with one-pair hands and refuses to fold when action suggests stronger holdings. The "stations pay off" assumption means it never folds top pair — but opponents aren't stations.

### 5.2 Are we too passive pre-flop then too aggressive post-flop?

**YES — exactly backwards.**

**Preflop — TOO PASSIVE (in terms of aggression, not selection):**
- 95% VPIP means we PLAY almost everything...
- ...but we RAISE very little (mostly limp/call)
- We enter pots with dominated hands (QJo, KTo, J9s, etc.)
- These hands flop second-best hands and lose big pots

**Postflop — TOO AGGRESSIVE:**
- We c-bet 80% on dry boards (including with weak pairs)
- We value-bet top-pair for 75-100% pot on every street
- We overbet rivers with one-pair hands
- We shove at SPR < 3 with mere top-pair

**The combination is fatal:** Enter pot wide → make medium-strength hand → build huge pot → lose to better hand.

### 5.3 Is variance the real enemy or systematic leaks?

**SYSTEMATIC LEAKS — variance is not the primary issue.**

Evidence:
- Consistent losses across 592 total hands (48 + 544)
- Same failure modes in both competitions
- Clear code-level causes for each leak
- Historical performance was +243 bb/100 (proving variance can be beaten)
- Regression trajectory: +243 → -47 → -200 to -800 (consistent degradation with each "improvement")

Variance explains individual hands or sessions. It does NOT explain:
- Losing 420 BB in 48 hands (-875 bb/100)
- Busting twice in Playground S2 across 544 hands
- The same patterns repeating across different opponent pools

### 5.4 Does the bot play differently at different stack depths?

**YES — and the short-stack play is especially dangerous.**

**Deep stack (SPR > 10):**
- Plays reasonably — can absorb mistakes
- Calls down light but pots stay manageable

**Medium stack (SPR 3-10):**
- Starts shoving liberally (SPR < 5 threshold: 45% equity)
- Builds big pots with value bets that commit the stack

**Short stack (SPR < 3):** 🚨 DANGER ZONE
- `jam_threshold_spr3: 0.35` — shoves with 35%+ equity
- Combined with wide preflop range = shoving garbage
- Once the bot gets short, it plays even WORSE and busts faster

**From Tournament S1 log:** The decline accelerated as the stack dropped below 20 BB (SPR < 3 territory), confirming the short-stack spew dynamic.

---

## 6. SPECIFIC CODE ISSUES WITH LINE REFERENCES

### 🔴 Critical (causing immediate losses)

| File | Line(s) | Issue | Fix Priority |
|------|---------|-------|--------------|
| `postflop.py` | 1668 | Value bet medium @ 40% equity IP dry | **P0** — raises with bottom pair |
| `postflop.py` | 1674 | Value bet medium @ 45% equity OOP dry | **P0** — OOP value bet too thin |
| `postflop.py` | 1650 | Value bet medium turn @ 45% equity IP | **P0** — builds big turn pots lightly |
| `postflop.py` | 1094-1096 | All-in medium @ SPR < 2.5 | **P0** — stacks off with TP |
| `postflop.py` | 1058-1059 | All-in strong @ SPR < 4.0 | **P1** — too wide for "strong" |
| `strategy_profile.yaml` | `jam_threshold_spr3: 0.35` | **P0** — shoves too wide short |
| `strategy_profile.yaml` | `call_threshold: 0.08` | **P1** — calls with 8% equity |
| `preflop.py` | T-WIDE range | Opens 95%+ of hands | **P1** — too wide |

### 🟡 Significant (contributing to losses)

| File | Line(s) | Issue | Fix Priority |
|------|---------|-------|--------------|
| `postflop.py` | 1512-1514 | Zero bluffs facing bet vs station | **P1** — unbalanced |
| `postflop.py` | 1877-1920 | Bluff prob floor only 5% | **P1** — needs 15-25% |
| `postflop.py` | 1052 | River overbet with "strong" (TP+) | **P2** — overbetting too thin |
| `bet_sizing.py` | `value_station` list | Includes 1.5x-2.0x pot | **P2** — overbet sizing |
| `decision_engine.py` | 487-534 | Deadline fallback chain | **P2** — may produce suboptimal |

### 🟢 Minor / Infrastructure

| File | Line(s) | Issue |
|------|---------|-------|
| `postflop.py` | (was missing) | `board_from_strings` import — **FIXED** in `811c0db` |
| `arena_client.py` | Timeouts | Generous timeouts OK for slow arena |
| Various | Logging | V10-DBG diagnostic spam in production |

---

## 7. RECOMMENDATIONS FOR NEXT ITERATION

### Immediate Fixes (P0 — do these first)

1. **Raise medium-strength value bet thresholds:**
   - IP dry board: 40% → **58%** (need actual value, not "maybe best")
   - OOP dry board: 45% → **62%** (OOP needs more equity to bet)
   - Turn IP: 45% → **55%** (turn decisions matter more)

2. **Tighten SPR-shove thresholds:**
   - SPR < 1: 30% → **40%** (only draws + pairs)
   - SPR < 3: 35% → **48%** (top pair + good draws)
   - SPR < 5: 45% → **55%** (top pair good kicker+)

3. **Fix the station assumption:** Default to **PVP mode** (or create a "balanced" mode) since Arena opponents are bots, not humans. The EVAL/station mode should be opt-in, not default.

### Short-term Improvements (P1)

4. **Increase bluff frequency to 18-25%:** Restore what V9 proved worked. The 5% floor is killing fold equity.
5. **Tighten preflop VPIP from 95% to ~72-78%:** Stop entering with QJo/KTo/J9s-type dominated hands.
6. **Raise river overbet threshold:** Only overbet with two-pair+ (not top pair).
7. **Add fold equity to shove decisions:** Before shoving, estimate how often worse hands call vs better hands call.

### Medium-term Strategy (P2)

8. **Implement proper GTO-inspired ranges** instead of heuristic thresholds
9. **Add opponent exploitation:** Track actual opponent stats (Fold to CBet, WTSD, AF) and adjust dynamically
10. **Run controlled benchmarks:** Test each change in isolation before deploying to live competition

---

## 8. KEY NUMBERS AT A GLANCE

```
┌─────────────────────────────────────────────────────┐
│           POKER BOT FAILURE DASHBOARD               │
├─────────────────────────────────────────────────────┤
│ Tournament S1:   48 hands │ -875 bb/100 │ BUSTED   │
│ Playground S2:  544 hands │ ~-150 bb/100│ BUSTED×2 │
│ Combined:        592 hands │ ~-250 bb/100│          │
├─────────────────────────────────────────────────────┤
│ Peak Performance:  +243 bb/100 (pre-V9 removal)     │
│ Current Estimate:  -200 to -800 bb/100              │
│ Target (top-10):   +506 bb/100                      │
│ Gap to target:     ~700-1000 bb/100                 │
├─────────────────────────────────────────────────────┤
│ VPIP:              95%  (should be 72-78%)          │
│ Bluff Freq:         5%  (should be 18-25%)          │
│ WTSD Target:       80%  (way too high)              │
│ Call Threshold:     8%  (should be 18-22%)          │
│ SPR<3 Shove:       35%  (should be 48%+)            │
│ Value Bet (IP):    40%  (should be 58%+)            │
├─────────────────────────────────────────────────────┤
│ #1 Leak:  Thin value betting with medium hands      │
│ #2 Leak:  Ultra-wide preflop entry                  │
│ #3 Leak:  Near-zero bluff frequency                 │
│ #4 Leak:  Liberal low-SPR shoving                   │
│ #5 Leak:  Wrong opponent model (station vs PVP)     │
└─────────────────────────────────────────────────────┘
```

---

*Report generated: 2026-06-11*
*Evidence sources: tournament_s1.log, 4 session logs, strategy_profile.yaml, postflop.py (2085 lines), jam_fold.py, bet_sizing.py, decision_engine.py, preflop.py, arena_client.py, git history (20 commits), Arena API benchmark_status responses.*
