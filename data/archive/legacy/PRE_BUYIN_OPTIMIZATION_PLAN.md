# Pre-BuyIn Optimization Plan for Playground S1 PVP

## Current State Assessment

### Actual PVP Performance (from hand_logs/run_20260606.jsonl)
- **48 decisions across 13 tables**
- **Starting stack: 1,075 → Final: 779** (net -296 chips, -27.5%)
- **Biggest bleed: Table #lrvh54vg (-146 chips in 6 decisions)**
- **Second worst: Table #hxmnps1y (-86 chips in 5 decisions)**

### Action Distribution (PROBLEMATIC)
```
Preflop:  6 raise / 11 call   ← Too many calls, not enough raises
Postflop: 5 raise / 5 call / 14 check / 7 fold  ← Too passive, folding too much
Overall:  11 raise / 16 call / 14 check / 7 fold
```

### Hole Cards We Called With (GARBAGE — should FOLD)
| Hand | Pot | To Call | Problem |
|------|-----|---------|---------|
| 4♦7♦ | 3 | 2 | Offsuit gapper, no potential |
| 7♣6♠ | 14 | 11 | Suited gapper, bad odds |
| 5♠3♣ | 3 | 2 | Garbage offsuit (TWICE!) |
| K♥6♣ | 7 | 2 | Dominated kicker, weak |
| 2♠T♠ | 3 | 2 | Weak suited, no connectivity |
| 9♣J♦ | 9 | 6 | Mediocre, not worth call |

### Folds by Street (TOO LATE — we already invested)
- Turn folds: 5 (invested flop, then gave up)
- River folds: 2 (made it to showdown lane, then folded)

### Profile Already Applied (1st self-improvement cycle)
- VPIP targets: 0.30/0.22/0.22 (tight)
- Raise thresholds lowered: 0.55/0.62
- Bluff probs reduced: 0.12/0.04
- Call threshold raised: 0.29

### BUT: Cumulative stats still show VPIP 92% because:
1. Old loose profile hands are averaged in (25 total hands sample)
2. New profile values may not be taking effect properly
3. Some hole cards above were played AFTER the profile swap

---

## Optimization Plan (4 Phases)

### Phase 1: Fix Preflop Discipline (HIGHEST IMPACT)
**Problem:** Still calling with 40%+ of hands despite "tight" targets.

**Root cause hypothesis:** The `vpip_target` values control opening ranges, but 
the `call_threshold_facing` (0.44) and decision engine logic may still be too 
loose when facing raises. Also, the heuristic engine's hand strength evaluation 
may override profile settings for certain hand types.

**Actions:**
1. [ ] Audit `decision_engine.py` `decide()` method — find where preflop call vs fold is decided
2. [ ] Lower `call_threshold_facing` from 0.44 → 0.32 (tighter facing a raise)
3. [ ] Add explicit **fold list** for preflop: offsuit gappers below QTo, weak suited below T9s
4. [ ] Verify `open_suited_connectors_ip: false` is actually being used
5. [ ] Check if `raise_threshold_no_bet: 0.55` is high enough to open-raise more hands instead of limping/calling

### Phase 2: Fix Postflop Aggression (SECONDARY IMPACT)
**Problem:** 14 checks vs 5 raises postflop. Not extracting value, not protecting hands.

**Actions:**
1. [ ] Raise cbet_freq dry boards from 0.65 → 0.75 (we should be betting dry flops aggressively)
2. [ ] Lower `semibluff_threshold_no_bet` from 0.48 → 0.38 (semi-bluff more often with draws)
3. [ ] Increase `value_strong_flop` from 0.58 → 0.70 (value bet top pair+ more aggressively)
4. [ ] Reduce turn/river check frequency by raising `turn.value_base` from 0.48 → 0.58
5. [ ] Add **donk-bet logic** — when checked to us in position, don't always check back

### Phase 3: Fix Showdown/Fold Discipline (CHIP PRESERVATION)
**Problem:** 5 turn folds + 2 river folds after investing. Burning chips then quitting.

**Actions:**
1. [ ] Implement **pot commitment** rule: if invested >60% of pot, never fold without extreme evidence
2. [ ] Lower `showdown_value_min_ehs` from 0.41 → 0.35 (show down more often at showdown)
3. [ ] Add **fold equity threshold**: don't fold if our hand has >30% equity vs opponent range
4. [ ] Track **burned chips per fold** metric — how much did we invest before folding?

### Phase 4: Local Validation Before Going Live
**Problem:** All previous changes were untested before deployment. Need validation pipeline.

**Actions:**
1. [ ] Run leak_detector against extracted PVP hands (need to format correctly)
2. [ ] Use meta_coach.analyze_and_evolve() with our actual PVP stats as input
3. [ ] Create a **hand replay simulator** that replays our 48 decisions with new profile values and compares outcomes
4. [ ] Set up **A/B test**: run old vs new profile on same hands, compare expected value
5. [ ] Only deploy after passing: VPIP < 45%, AF > 1.0, expected chip gain > 0

---

## Priority Order (Do These First)

### 🔴 IMMEDIATE (before any more play)
1. **Fix preflop fold discipline** — stop calling with 4d7d, 5s3c, 7c6s type hands
2. **Audit decision_engine.py** — understand WHY these calls are happening despite tight profile
3. **Run meta_coach evolution cycle** using real PVP stats as benchmark input

### 🟡 HIGH (within next improvement cycle)
4. **Increase postflop aggression** — more bets, fewer checks
5. **Implement pot commitment** — stop folding after heavy investment
6. **Validate changes locally** — replay test before deploying

### 🟢 MEDIUM (ongoing)
7. **Opponent modeling** — detect opponent types and adjust exploits dynamically
8. **Table selection** — prefer tables with weaker opponents (stations/fish)
9. **Multi-table optimization** — spread risk across multiple tables

---

## Success Metrics (Must Hit Before Buy-In)

| Metric | Current | Target | Why |
|--------|---------|--------|-----|
| VPIP | 92% | **< 35%** | Stop bleeding preflop |
| AF | 0.70 | **> 1.2** | Be the aggressor, not caller |
| WTSD | 29% | **35-45%** | Show down more, fold less |
| Bluff % | 67% | **< 25%** | Selective bluffs only |
| Preflop raise % | 35% (6/17) | **> 55%** | Open raise or fold, rarely call |
| Chips/hand trend | -7.3/hand | **> 0** | Positive expected value |

---

## Risk Mitigation

1. **Backup current profile** before every change (already implemented in self-improver)
2. **Hard bounds** on all parameters (already implemented: min/max clamping)
3. **Gradual changes** — max 20% adjustment per cycle (implemented)
4. **Rollback capability** — restore from backup in one command
5. **Monitor first 50 hands** of new profile before declaring success
