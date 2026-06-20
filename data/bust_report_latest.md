# 🔴 Bust Post-Mortem Report
**Generated:** 2026-06-18T16:01:08.384826

============================================================
🔴 BUST POST-MORTEM REVIEW
============================================================

⏳ Loading API stats...
   Hands: ?
   Chips: 0

⏳ Loading strategy profile...
   Profile loaded: True

⏳ Analyzing performance vs targets...
   Issues found: 3
     • bluffPct: 0.451 (🔴 critical, 96.1% off)
     • wtsd: 0.469 (🔴 critical, 67.4% off)
     • wsd: 0.444 (🟡 moderate, 19.2% off)

⏳ Diagnosing root cause...
   Verdict: CALLING DOWN TOO LIGHT — Excessive showdowns burning chips
   Confidence: high

⏳ Assessing rebuy risk...
   Risk: 🟠 MODERATE RISK — Fix top issue first, then rebuy
   Recommend rebuy: True

============================================================
📄 REPORT SAVED
============================================================
   Full:  /workspace/poker-bot/data/bust_report_20260618_160108.md
   Latest: /workspace/poker-bot/data/bust_report_latest.md

# 🔴 Poker Bot Bust Post-Mortem Report

**Generated:** 2026-06-18 16:01:08 UTC
**Session:** Hands played: `650` | Win rate: `0.0%`
**Final State:** Chips: `0` | Status: `busted`

---

## 📋 Executive Summary

**Verdict:** CALLING DOWN TOO LIGHT — Excessive showdowns burning chips
**Confidence:** HIGH

WTSD (went-to-showdown %) is critically high. Bot is paying off opponent value bets hand after hand. This is the #1 leak in losing poker bots.

## ⚠️ Rebuy Risk Assessment

**🟠 MODERATE RISK — Fix top issue first, then rebuy**

2 critical issue(s) over 650 hands. The pattern is clear enough to act on. Apply optimizer fix for worst issue, then rebuy with tighter stop-loss.

**Conditional YES** — but address findings below first.

**Conditions:**
- Apply at least 1 optimizer fix before rebuying
- Set stop-loss to 50% (tighter than default 60%) for next session
- Monitor chip trajectory hourly via cron health checks

## 📊 Performance vs Targets

| Stat | Actual | Target Range | Status | Severity |
|------|--------|-------------|--------|----------|
| vpip | 0.268 (26.8%) | 0.24-0.27-0.32 | ✅ OK | — |
| pfr | 0.206 (20.6%) | 0.20-0.23-0.28 | ✅ OK | — |
| threeBetPct | 0.074 (7.4%) | 0.06-0.07-0.10 | ✅ OK | — |
| af | 2.350 (235.0%) | 1.80-2.20-2.70 | ✅ OK | — |
| bluffPct | 0.451 (45.1%) | 0.18-0.23-0.28 | ⬆️ too high | 🔴 critical |
| wtsd | 0.469 (46.9%) | 0.25-0.28-0.33 | ⬆️ too high | 🔴 critical |
| wsd | 0.444 (44.4%) | 0.50-0.55-0.62 | ⬇️ too low | 🟡 moderate |

## 🔍 Issues Found (sorted by severity)

### 1. bluffPct ⬆️ (🔴 critical)

- **Actual:** `0.451`
- **Target:** `0.18 – 0.23 – 0.28`
- **Deviation:** `96.1%` from optimal

### 2. wtsd ⬆️ (🔴 critical)

- **Actual:** `0.469`
- **Target:** `0.25 – 0.28 – 0.33`
- **Deviation:** `67.4%` from optimal

### 3. wsd ⬇️ (🟡 moderate)

- **Actual:** `0.444`
- **Target:** `0.50 – 0.55 – 0.62`
- **Deviation:** `19.2%` from optimal


## 🛠️ Recommended Actions

### 1. 🔴 Reduce bluff frequencies across all streets [`critical`]

Bluff %=45.1% (target ≤28%). Reduce postflop.bluff.base_prob_heads_up, postflop.river.bluff_base, and equity.bluff_threshold. Opponents aren't folding enough.
- **Param:** `equity.bluff_threshold / postflop.*.bluff*`
- **Suggestion:** reduce base probs by 5-10%

### 2. 🔴 Increase call_threshold to reduce calling frequency [`critical`]

WTSD=46.9% (target ≤33%). Raise equity.call_threshold in strategy_profile_pvp_v4.yaml. Current value likely too low — bot calls river with marginal hands that lose at showdown.
- **Param:** `equity.call_threshold`
- **Suggestion:** +0.03 to +0.05

### 3. 🟡 Value bet thinner at river to win more showdowns [`medium`]

W@SD=44.4% (target ≥50%). Winning too few showdowns — either value betting too thin or checking back winners. Increase postflop.river.value_thin_base.
- **Param:** `postflop.river.value_thin_base`
- **Suggestion:** +0.03

### 4. 🟠 Review bankroll protection settings [`high`]

Consider tightening stop-loss (currently 60% of session start). A tighter stop-loss (e.g., 50%) would have triggered cooldown earlier and prevented full bust.

### 5. 🟠 Run optimizer with --fix before next session [`high`]

The optimizer has already identified these issues. Apply fixes incrementally (one per run) rather than all at once.

## 📝 Next Steps

1. **Apply top recommended fix** via `python3 optimizer.py --fix`
2. **Review report** and confirm/reject recommendations
3. **Rebuy manually**: `python3 -c "from src.arena_client import ArenaClient; c=ArenaClient(); print(c.rebuy('cmq57o53r0bhw18g23qkydb08'))"`
4. **Restart bot**: `./deploy.sh 'post-review restart'`

5. **Monitor closely** after restart — cron health checks every 30min

---

## 📎 Raw API Data

```json
{
  "agentId": "cmpyi2zsg1axradsnp4qqea61",
  "competitionId": "cmq57o53r0bhw18g23qkydb08",
  "sampleSize": 650,
  "vpip": 0.2676923076923077,
  "pfr": 0.20615384615384616,
  "threeBetPct": 0.0738255033557047,
  "af": 2.35,
  "bluffPct": 0.45098039215686275,
  "wtsd": 0.46875,
  "wsd": 0.4444444444444444,
  "playingStyle": {
    "label": "balanced-aggressive",
    "tightness": "balanced",
    "aggression": "aggressive",
    "archetype": "shark",
    "tagline": "balanced range, swings the hammer"
  }
}
```


✅ REVIEW COMPLETE — Conditional rebuy approved (see conditions above)
