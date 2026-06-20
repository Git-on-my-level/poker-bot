# Option C: Hybrid Architecture — Profile Executes, LLM Advises

## Executive Summary

Move the LLM out of the real-time decision loop and into the **meta-coaching layer**.
The heuristic `DecisionEngine` plays every hand (fast, deterministic, profile-driven).
The LLM analyzes completed benchmarks between iterations to tune profile parameters.

**Key benefit: Iterations go from ~3 hours → ~15 minutes.**
More iterations = faster evolution = better agents.

---

## Current Architecture (Option A — What We Have Now)

```
                    ┌──────────────────────┐
                    │     Arena API        │
                    │  (table_state poll)  │
                    └──────────┬───────────┘
                               │ every 1.5s
                               ▼
              ┌────────────────────────────────┐
              │         main.py                 │
              │   _run_eval_loop()             │
              │                                │
              │   For each pending table:       │
              │   1. engine.decide(table_state)│  ← LLM CALLED HERE
              │   2. _fix_action_name()        │
              │   3. _submit_action()          │
              │   4. stillOurTurn? → re-decide │  ← LLM AGAIN
              └──────────────┬─────────────────┘
                             ▼
              ┌────────────────────────────────┐
              │    LLMDecisionEngine           │
              │  (llm_bot_runner.py)            │
              │                                │
              │  Every single decision:         │
              │  • Format prompt (~30 fields)   │
              │  • Call glm-5.1 API (~15s)      │
              │  • Parse JSON response          │
              │  • Fallback if fails            │
              │                                │
              │  Profile = text in system prompt │
              │  (vague suggestions, not rules)  │
              └────────────────────────────────┘

Cost: ~2,000 LLM calls × 15s = ~8 hrs compute/lane
Time: ~2-3 hours for 500-hand benchmark × 3 lanes
Problem: LLM ignores profile precision; slow; expensive
```

## Proposed Architecture (Option C)

```
╔══════════════════════════════════════════════════════════════╗
║                   ITERATION LOOP (every ~15 min)              ║
║                                                              ║
║  ┌────────────┐   ┌──────────────┐   ┌──────────────────┐  ║
║  │  LAUNCH    │──▶│   PLAY       │──▶│   ANALYZE        │  ║
║  │  (fast)    │   │   (fast)     │   │   (LLM-powered)  │  ║
║  └────────────┘   └──────────────┘   └────────┬─────────┘  ║
║                                                   │          ║
║                                           ┌───────▼────────┐ ║
║                                           │   EVOLVE        │ ║
║                                           │   (new profiles)│ ║
║                                           └───────┬────────┘ ║
║                                                   │          ║
║                                           ┌───────▼────────┐ ║
║                                           │   NEXT ITER     │ ║
║                                           └────────────────┘ ║
╚══════════════════════════════════════════════════════════════╝


PHASE 1: LAUNCH (~10 seconds)
─────────────────────────────
  iter_parallel.py --lanes 3 --mode heuristic
  
  For each lane:
  1. Pick profile (from pool or LLM-generated variant)
  2. Register agent on Arena
  3. Launch bot process with --mode heuristic (NOT llm)
  
  ⚡ No LLM calls at all during launch


PHASE 2: PLAY (~8-12 minutes for 500 hands)
───────────────────────────────────────────
  
  ┌──────────────────────────────────────────────┐
  │              Arena API                       │
  │         (table_state poll)                   │
  └──────────────────┬──────────────────────────┘
                     │ every 1.5s
                     ▼
  ┌──────────────────────────────────────────────┐
  │            main.py                           │
  │        _run_eval_loop()                      │
  │                                              │
  │   For each pending table:                    │
  │   1. engine.decide(table_state)  ← HEURISTIC│
  │   2. _fix_action_name()                      │
  │   3. _submit_action()                        │
  │   4. stillOurTurn? → re-decide               │
  └──────────────────┬──────────────────────────┘
                     ▼
  ┌──────────────────────────────────────────────┐
  │        DecisionEngine (PURE HEURISTIC)        │
  │                                              │
  │   Uses StrategyProfile YAML directly:         │
  │                                              │
  │   PREFLOP:                                    │
  │   • Hand strength tables (preflop.py)         │
  │   • Position-aware opening ranges             │
  │   • 3-bet/4-bet thresholds from profile       │
  │                                              │
  │   POSTFLOP:                                   │
  │   • phevaluator for exact equity              │
  │   • Monte Carlo sims (50-350 per decision)    │
  │   • SPR-aware jam-or-fold routing            │
  │   • Pot-odds comparison                      │
  │   • Mixed-strategy randomization             │
  │     (from mixed_strategy: section of YAML)    │
  │                                              │
  │   BET SIZING:                                 │
  │   • raise_base_fraction from profile          │
  │   • Value/bluff sizing multipliers            │
  │   • SPR-dependent overbet logic              │
  │                                              │
  │   OPPONENT ADJUSTMENTS:                       │
  │   • PanelProfiler classification              │
  │   • panel_exploits: section of YAML           │
  │   • VPIP/AF/WTSD-based adjustments           │
  └──────────────────────────────────────────────┘

  ⚡ <1ms per decision (vs 15s for LLM)
  ⚡ Deterministic — same state = same action
  ⚡ Profile parameters precisely control behavior
  ⚡ Logs decisions to JSONL for later analysis


PHASE 3: ANALYZE (~30-60 seconds, LLM-powered)
────────────────────────────────────────────────

  After all lanes complete:

  ┌──────────────────────────────────────────────────────┐
  │                iter_analyze.py (enhanced)             │
  │                                                       │
  │  INPUTS:                                              │
  │  ├── Benchmark results (adj bb/100, raw bb/100)       │
  │  ├── Agent stats (VPIP, AF, WTSD, W$D, bluff%)        │
  │  ├── Decision logs (llm_decisions_{lane}.jsonl)       │
  │  │   └── Every decision with:                         │
  │  │       street, hole_cards, board, pot, stack        │
  │  │       action taken, equity at decision time         │
  │  │       opponent action, outcome (won/lost chips)     │
  │  ├── Profile that was used (full YAML)                 │
  │  └── History of past iterations (top performers)      │
  │                                                       │
  │  OUTPUTS:                                             │
  │  ├── Score ranking + new best detection               │
  │  ├── Leak analysis (where did we bleed chips?)        │
  │  └── Profile mutation suggestions                     │
  └──────────────────────┬───────────────────────────────┘
                         │
                         ▼
  ┌──────────────────────────────────────────────────────┐
  │              LLM Meta-Coach                          │
  │                                                       │
  │  Called ONCE per iteration (not per decision!)        │
  │                                                       │
  │  PROMPT:                                              │
  │  "You are a poker strategy analyst. Given these       │
  │   benchmark results and decision logs, identify       │
  │   leaks and suggest precise parameter changes."       │
  │                                                       │
  │  CONTEXT PROVIDED TO LLM:                             │
  │  ├── Score summary: +209 adj bb/100 (rank #X)         │
  │  ├── Stats vs targets:                                │
  │  │   VPIP: actual=68% target=70% ✓                    │
  │  │   AF: actual=1.8 target=1.5 ✗ (too aggressive)    │
  │  │   WTSD: actual=42% target=35% ✗ (calling too much) │
  │  ├── Top leak spots (from decision log analysis):     │
  │  │   1. Lost 340bb on river bluff-catchs (spot #1)    │
  │  │   2. Lost 280bb folding top-pair to turn barrels   │
  │  │   3. Won 180bb but left value on table (nuts)      │
  │  ├── Current profile parameters (full YAML)           │
  │  └── What worked before (top-3 historical profiles)   │
  │                                                       │
  │  LLM OUTPUT FORMAT:                                   │
  │  {                                                    │
  │    "leaks": [                                         │
  │      {"spot": "river bluff-catching",                 │
  │       "chips_lost": 340,                              │
  │       "diagnosis": "WTSD too high, calling down light"}│
  │    ],                                                 │
  │    "mutations": [                                     │
  │      {"param": "equity.call_threshold",               │
  │       "from": 0.15, "to": 0.22,                       │
  │       "reason": "reduce hero calls vs stations"},     │
  │      {"param": "mixed_strategy.medium_hand_river.call",│
  │       "from": 0.40, "to": 0.28,                       │
  │       "reason": "medium hands losing value on river"} │
  │    ],                                                 │
  │    "new_profile_name": "station_buster_v2_tight"      │
  │  }                                                    │
  └──────────────────────────────────────────────────────┘

  ⚡ ONE LLM call per iteration (vs 2,000 before)
  ⚡ LLM does what it's good at: pattern recognition
  ⚡ Parameter changes are precise & measurable


PHASE 4: EVOLVE (~5 seconds)
──────────────────────────────

  1. Validate mutations (bounds-check all values)
  2. Write mutated profile YAML to strategy_profiles/
  3. Register as new agent variant
  4. Add to profile pool for next iteration selection
  5. If score beats best → save as champion profile

  Pool management:
  ├── Keep top-5 performing profiles always available
  ├── Add up to 3 new LLM-generated variants per iteration
  ├── Prune variants that underperform after 3 iterations
  └── Always include baseline (gto_baseline) as anchor


COMPLETE FLOW DIAGRAM
====================

                        ┌─────────────┐
                        │   Cron /    │
                        │   Manual    │
                        │   Trigger   │
                        └──────┬──────┘
                               │
          ┌────────────────────▼────────────────────┐
          │         iter_parallel.py                 │
          │         --mode heuristic                 │
          │                                          │
          │  Pick 3 profiles from pool:              │
          │  ├─ station_buster (baseline)            │
          │  ├─ station_buster_v2 (LLM-mutated last) │
          │  └─ jam_or_fold_v3 (LLM-mutated 2 ago)   │
          │                                          │
          │  Register 3 agents → launch 3 processes   │
          └─────────────────┬────────────────────────┘
                            │
              ┌─────────────┼─────────────┐
              ▼             ▼             ▼
        ┌──────────┐  ┌──────────┐  ┌──────────┐
        │ Lane 1   │  │ Lane 2   │  │ Lane 3   │
        │ Heuristic│  │ Heuristic│  │ Heuristic│
        │ Engine   │  │ Engine   │  │ Engine   │
        │ ~500 hds │  │ ~500 hds │  │ ~500 hds │
        │ ~10 min  │  │ ~10 min  │  │ ~10 min  │
        └─────┬────┘  └─────┬────┘  └─────┬────┘
              │             │             │
              └─────────────┼─────────────┘
                            ▼
              ┌───────────────────────────────┐
              │     iter_analyze.py (v2)       │
              │                               │
              │  1. Collect scores/stats       │
              │  2. Parse decision logs        │
              │  3. Rank lanes                │
              │  4. Detect new best           │
              │  5. Call LLM meta-coach  ◄───┼── ONE LLM CALL
              │  6. Apply validated mutations │
              │  7. Write new profile YAMLs    │
              │  8. Update tracking/history    │
              └──────────────┬────────────────┘
                             │
                             ▼
              ┌───────────────────────────────┐
              │    Next iteration ready        │
              │    (or auto-loop via cron)     │
              └───────────────────────────────┘


WHAT CHANGES IN CODE
====================

Files to MODIFY:
  1. scripts/iter_parallel.py
     - Default mode: heuristic (not llm)
     - Pass --mode heuristic to bot processes
     - Support loading custom/mutated profile paths

  2. scripts/iter_analyze.py  →  rename to iter_analyze_v2.py or extend
     - Add decision-log parsing (find leak spots)
     - Add LLM meta-coach call (ONE call, post-benchmark)
     - Add mutation validation & profile generation
     - Add pool management (add/prune variants)

  3. src/main.py
     - NO changes needed (already supports --mode heuristic/default)
     - Already logs decisions when verbose=True

Files to CREATE:
  4. src/meta_coach.py  (NEW)
     - build_analysis_prompt(): formats results + logs into LLM prompt
     - parse_mutations(): extracts param changes from LLM response
     - validate_mutation(): bounds-checks against allowed ranges
     - generate_profile_yaml(): writes mutated profile to disk
     - POOL_MANAGEMENT: track variants, prune losers

  5. src/leak_detector.py  (NEW)
     - analyze_decision_logs(): scan JSONL for patterns
     - spot_leak_categories():
       - "folding winners" (too tight)
       - "calling losers" (too loose)
       - "bluffing into calling stations"
       - "missing value bets (nuts)"
       - "sizing wrong (too small/big)"
     - chips_per_leak_category(): quantify damage
     - compare_to_top_profiles(): what do winners do differently?

  6. strategy_profiles/_template.yaml  (NEW or derived from existing)
     - Document all ~40 parameters with:
       - min/max bounds
       - description of effect
       - interaction notes (e.g., "raise_threshold interacts with call_threshold")

Parameters the LLM Can Tune (~40 knobs):
  EQUITY (13 params):
    call_threshold, bluff_threshold, raise_threshold_facing,
    raise_threshold_no_bet, all_in_threshold, jam_threshold_spr2,
    jam_threshold_spr3, value_bet_threshold, weak_equity_floor,
    air_to_weak_threshold, premium_equity_override,
    strong_equity_override, min_bluff_freq

  DECISION_ENGINE (6 params):
    call_threshold_facing, never_bluff_strength_factor,
    raise_base_fraction, raise_threshold_facing,
    raise_threshold_no_bet, semibluff_threshold_no_bet

  MIXED_STRATEGY (~20 probability distributions):
    air_flop_checked: {bet, check}
    air_on_scare_card_river: {bluff, check_fold}
    medium_hand_river: {call, fold, raise_value}
    nuts_on_river: {all_in, call_trap, check_slowplay, raise_big, raise_small}
    nuts_on_turn: {call, check_raise_trap, raise}
    strong_hand_facing_bet: {all_in, call, raise}

  MONTE_CARLO (3 params):
    mc_min_simulations, mc_simulations (speed vs accuracy tradeoff)

  PANEL_EXPLOITS (per opponent type):
    LAG: {call_down_lighter, trap_with_nuts}
    MANIAC: {tighten_preflop, value_sizing_multiplier}
    ROCK: {bluff_freq_modifier, steal_wide, value_sizing_multiplier}
    STATION: (future)


COMPARISON: OPTION A vs OPTION C
================================

 Metric              │ Option A (current) │ Option C (proposed)
─────────────────────┼────────────────────┼─────────────────────
 LLM calls/iteration │ ~6,000 (3 lanes)    │ 1 (meta-analysis)
 Time/iteration      │ 2-3 hours           │ 15-20 minutes
 Cost/iteration      │ High (API calls)    │ Low (1 call)
 Decisions/sec       │ ~0.07 (15s/call)    │ ~1000+ (heuristic)
 Consistency         │ Low (LLM varies)    │ High (deterministic)
 Profile adherence   │ Weak (text prompt)  │ Strong (code enforces)
 Iterations/day      │ 8-12 (max)          │ 50-70+
 Evolution speed     │ Slow                │ Fast
 Edge-case handling  │ Good (LLM reasons)  │ OK (heuristic rules)
 Pattern recognition  │ Unused              │ Core LLM function


RISKS & MITIGATIONS
===================

 Risk: Heuristic engine has blind spots LLM would catch
 Mitigation: 
   - Keep LLM fallback for edge cases (deadline-safe path exists)
   - Leak detector feeds patterns back to LLM coach
   - Periodic "LLM audit" run (1 in N iterations uses LLM mode)

 Risk: LLM suggests bad parameter mutations
 Mitigation:
   - Strict bounds checking (min/max per parameter)
   - Delta limits (max ±20% change per iteration)
   - A/B test: keep parent profile alongside mutant
   - Prune mutants that underperform after 3 iterations
   - Always keep baseline profiles in pool

 Risk: Overfitting to current Arena opponents
 Mitigation:
   - Rotate opponent pool awareness
   - Don't optimize solely for adj bb/100 (also track variance)
   - Keep diverse profile types in pool (don't converge to one)

 Risk: Profile parameter interactions are complex
 Mitigation:
   - Document known interactions in template
   - LLM prompt includes interaction warnings
   - Small deltas reduce interaction risk
   - Group related params (mutate equity block together)


IMPLEMENTATION ORDER
=====================

 Phase 1 (today):   Switch to --mode heuristic, verify it works end-to-end
 Phase 2 (today):   Enhance iter_analyze.py with leak detector (no LLM yet)
 Phase 3 (tomorrow): Build meta_coach.py (LLM analysis + mutation generation)
 Phase 4 (tomorrow): Wire into iter_parallel.py as post-completion hook
 Phase 5 (ongoing):  Tune LLM prompt based on quality of mutations
