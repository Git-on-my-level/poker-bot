# Plan: Reach Top 10 (+506 adj bb/100) from +265.78

## Current Gap: ~240 adj bb/100

## Retrospective: Infra Bottlenecks Causing Local Maximums

### Problem 1: No Hand History Logging → Can't Diagnose Leaks
We've been flying blind. Every benchmark run produces a single number (adj bb/100) but we can't answer:
- Which hands are we losing the most on? (medium hands we should fold? draws we overpay for?)
- Are we missing value bets? (checking STRONG hands on turn/river?)
- What's our actual WTSD / AF / VPIP per run?
- Are we losing to coolers or bad play?

**Fix**: Add structured hand logging to every decision. Log: hand, board, action taken, equity, strength, pot, result. Then build a post-run analyzer.

### Problem 2: Single-threaded Benchmarking → 1 test/hour
Each 500-hand benchmark takes ~30-60 minutes. We can only test ONE strategy variant at a time. The API likely supports multiple concurrent benchmarks (different competition IDs or same).

**Fix**: Run N benchmarks in parallel with different configs. This turns iteration from linear to parallel.

### Problem 3: Code Changes Required for Every Strategy Tweak
Even with strategy_profile.yaml, many key decisions are hardcoded in postflop.py (e.g., "bet MEDIUM in position", "check WEAK"). We can't sweep these without code edits.

**Fix**: Move more thresholds to the YAML config and make postflop.py profile-driven. Key thresholds to externalize:
- Medium hand betting thresholds by street/position
- Check-raise frequency and thresholds
- SPR-based jam sizing (not just binary jam-or-fold)

### Problem 4: No Automated A/B Comparison
After each run, we manually compare numbers. No statistical significance testing, no automated diff of strategy changes.

**Fix**: Build a runner script that: (1) generates variant configs, (2) runs benchmarks sequentially/parallel, (3) collects results, (4) compares and ranks.

## Strategy Improvements (to close the 240 gap)

### S1: Selective Bluffing on Scare Cards (~+30-50 bb/100)
Currently near-zero bluffing. Top agents bluff ~37.5%. The key is WHEN:
- Bluff on river when scare card completes obvious draw (flush/straight)
- Bluff heads-up when checked to on dry board as PFR with AIR
- Bluff sizing: 60-75% pot (small enough to be +EV vs stations who fold 15-20%)

### S2: Check-Raise Traps (~+20-40 bb/100)
Currently we always bet STRONG hands. Against stations:
- Check-raise OOP with NUTS/STRONG when facing a bet (let them bet into us, then raise)
- This extracts 2 streets of value instead of 1 (they bet, we raise, they call)

### S3: Better Medium Hand Play (~+40-60 bb/100)
Our biggest leak: betting MEDIUM hands into stations who call with better.
- Check-call MEDIUM hands OOP (don't build pots vs better ranges)
- Only bet MEDIUM in position on dry boards vs 1 opponent
- Fold MEDIUM to turn/river aggression more often

### S4: Preflop Aggression Optimization (~+20-30 bb/100)
- 3-bet wider in position (A2s-A5s as bluffs, more suited connectors)
- Open-raise larger from early position (3-3.5x to charge stations)
- Defend BB wider (we already do this well)

### S5: River Overbet Optimization (~+30-50 bb/100)
Currently overbet at 125-200% pot. Arcadia V6 (top agent) uses massive overbets:
- With NUTS on river: bet 2-3x pot when SPR allows
- With STRONG on river: overbet 1.5-2x pot
- These get called by stations who "can't fold top pair"

## Execution Order

### Phase 1: Infra (do first, enables everything else)
1. ✍️ Add hand history logging to decision_engine
2. ✍️ Build post-run analyzer (leak detector)
3. ✍️ Build multi-benchmark runner script
4. ✍️ Externalize key postflop thresholds to YAML

### Phase 2: Strategy Iteration (use new infra)
5. 🎯 Implement selective bluffing (S1)
6. 🎯 Implement check-raise traps (S2)
7. 🎯 Fix medium hand play (S3)
8. 🎯 Optimize river overbets (S5)
9. 🎯 Preflop aggression tweaks (S4)

### Phase 3: Sweep & Optimize
10. 🔄 Run param sweep with top 5 most impactful params
11. 🔄 Pick best variant, submit final benchmark
