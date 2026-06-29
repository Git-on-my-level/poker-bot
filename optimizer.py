#!/usr/bin/env python3
"""
optimizer.py — Continuous poker strategy optimizer.

Reads live performance stats from the Arena API, compares against target
ranges, and makes INCREMENTAL adjustments to the strategy profile YAML.

Design principles:
  - One parameter per run (controlled experiment)
  - Small step sizes (±0.02 to ±0.05) — never jump
  - Tracks history so it can revert bad changes
  - Only runs when sample size is sufficient (N hands)
  - Conservative: would rather under-adjust than over-adjust

Usage:
  python3 optimizer.py              # Dry run: diagnose only
  python3 optimizer.py --fix        # Apply fixes
  python3 optimizer.py --reset      # Revert last change if chips declined

Output: data/optimizations.jsonl (audit trail of all changes)
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from scripts.risk_trend_metrics import detect_stack_trend

# ── Paths ──
BOT_DIR = Path(__file__).resolve().parent
PROFILE_PATH = BOT_DIR / "strategy_profile_pvp_v4.yaml"
OPT_LOG = BOT_DIR / "data" / "optimizations.jsonl"
OPT_STATE = BOT_DIR / "data" / "optimizer_state.json"
TRACKING_PATH = BOT_DIR / "data" / "game_tracking.jsonl"

COMPETITION_ID = "cmqf827h30u7dfca3x2aqvzjv"
AGENT_ID = "cmpyi2zsg1axradsnp4qqea61"

# ── Target stat ranges for a winning 6-max bot ──
# These are based on GTO solver outputs and high-stakes online player databases.
# Format: (min, optimal, max) — we aim for optimal but accept min-max as OK.
TARGET_RANGES = {
    "vpip":        (0.24, 0.27, 0.32),    # Voluntarily put $ in pot
    "pfr":         (0.20, 0.23, 0.28),    # Pre-flop raise %
    "threeBetPct": (0.055, 0.075, 0.10),  # 3-bet frequency
    "af":          (1.8, 2.2, 2.7),       # Aggression factor
    "bluffPct":    (0.18, 0.23, 0.28),    # % of hands that end in bluff
    "wtsd":        (0.25, 0.28, 0.33),    # Went to showdown %
    "wsd":         (0.50, 0.55, 0.62),    # Won $ at showdown
}

# ── Minimum sample size before trusting stats ──
# V6 FIX (Jun 17): Raised from 80 → 200 after fixing local bluffPct computation.
# With ~15-25 aggressive actions per N hands, 80 hands gave ±9% SE on bluffPct
# which caused oscillation (low→raise→high→cut→repeat). 200 hands reduces this.
MIN_HANDS_FOR_OPTIMIZATION = 200

# ── V6 FIX (Jun 17): Param floors — prevent optimizer from cutting params below
# working levels. Without this, the optimizer drove bluff params to absolute minimums
# fighting an API bluffPct that doesn't respond to our changes.
# Format: {yaml_path: absolute_minimum_value}
PARAM_FLOORS = {
    "equity.bluff_threshold":                    0.08,   # need SOME threshold
    "postflop.bluff.base_prob_heads_up":          0.06,   # 5% code floor in postflop.py, but 6% for YAML
    "postflop.bluff.base_prob_multiway":          0.03,
    "postflop.river.bluff_base":                  0.05,   # river bluffs still needed sometimes
    "postflop.flop.bluff":                        0.06,
    "postflop.turn.bluff":                        0.10,   # turn semibluffs are +EV
    "decision_engine.bluff_boost_max_strength":    0.30,   # don't kill boost entirely
    "postflop.bluff.river_boost":                 0.8,    # keep some river mult
    "equity.call_threshold":                      0.45,   # don't call with garbage

    # ── V20 FREEZE NOTE (Jun 21): Bluff base params are FROZEN via FROZEN_PARAMS
    # set below until the V20 code fix has been benchmarked in live play.
    # Root cause: these params ONLY affect the checked-to branch in postflop.py.
    # 7 consecutive bumps over 4 days moved realized bluffPct from 0.030 → 0.030.
    # The actual lever is code (V20), not YAML config. Unfreeze after 500+ hands
    # of live V20 data show the new bluffPct baseline.
    "equity.call_threshold_facing":               0.55,   # vs bets, need real hand
    "postflop.committed_ratio":                   0.40,   # death-spiral guard
    "postflop.postflop_committed_ratio":          0.40,
}

# V20 FREEZE: All 5 bluff base params — YAML tuning cannot fix bluffPct.
# The issue is structural (code path missing in _action_facing_bet), not config.
FROZEN_PARAMS = {
    "postflop.bluff.base_prob_heads_up",
    "postflop.bluff.river_boost",
    "postflop.bluff.wet_modifier",
    "postflop.flop.bluff",
    "postflop.turn.bluff",
}

# ── V25: Risk-bounded bluff policy controller ─────────────────────────────
# Bluffing is not safely optimizable via global scalar probabilities. The
# historical failure mode was uncontrolled aggression/stack risk; the current
# failure mode is deadlock because the old global bluff params are correctly
# frozen. These defaults tune *opportunity gates* instead: small, auditable
# frequencies for narrowly guarded bluff spots.
DEFAULT_BLUFF_POLICY = {
    "enabled": True,
    "targets": {
        "total_bluff_pct": [0.10, 0.16, 0.22],
        "safe_semibluff_pct": [0.06, 0.10, 0.14],
        "pure_bluff_pct": [0.01, 0.03, 0.05],
    },
    "risk_caps": {
        "max_stack_at_risk_per_bluff": 0.25,
        "max_total_stack_at_risk_per_100_hands": 0.35,
        "no_bluff_if_stack_multiple_ge": 6.0,
        "no_bluff_if_facing_bet_frac_gt": 0.60,
        "no_bluff_if_spr_lt": 3.0,
        "no_river_pure_bluff": True,
    },
    "opportunity_gates": {
        "weak_draw_facing_bet_freq": 0.10,
        "weak_blocker_flop_freq": 0.05,
        "air_draw_facing_bet_freq": 0.04,
    },
}

BLUFF_POLICY_LEVERS = [
    # First lever is intentionally the safest: semi-bluff draws facing small bets.
    ("optimizer.bluff_policy.opportunity_gates.weak_draw_facing_bet_freq", 0.01, +1),
    ("optimizer.bluff_policy.opportunity_gates.weak_blocker_flop_freq", 0.01, +1),
    ("optimizer.bluff_policy.opportunity_gates.air_draw_facing_bet_freq", 0.005, +1),
]

# ── Mapping: which stat → which YAML params to tune ──
# Each entry: (yaml_path, step_size, direction)
# direction: +1 means increase param to fix stat, -1 means decrease
STAT_TO_PARAMS = {
    "wtsd": [   # Too high → tighten calling (INCREASE thresholds = fold more)
        ("equity.call_threshold",           0.03, -1),   # higher threshold → less calling → lower WTSD
        ("equity.call_threshold_facing",     0.03, -1),
        ("postflop.river.showdown_value_min_ehs", 0.04, -1),  # higher min equity → fewer SDs
        ("decision_engine.call_threshold_facing", 0.02, -1),
        # V5: also tune commitment ratios (lower = less death-spiral calling)
        ("postflop.committed_ratio",        0.05, -1),   # lower → feel committed later
        ("postflop.postflop_committed_ratio", 0.05, -1),
    ],
    "bluffPct": [
        # V7 FIX (Jun 18): Removed dead param equity.bluff_threshold —
        # it's defined in YAML but NEVER consumed by any decision code.
        # The actual bluff frequency is controlled by base_prob_heads_up
        # (postflop.py L972: random.random() < bluff_base_prob).
        # step_dir=+1: higher param = more bluffs.
        # direction="low" → adj=+step → INCREASE param → more bluffs ✅
        # direction="high" → adj=-step → DECREASE param → fewer bluffs ✅
        ("postflop.bluff.base_prob_heads_up", 0.02, +1),
        ("postflop.bluff.river_boost",       0.10, +1),
        ("postflop.bluff.wet_modifier",      0.05, +1),
        ("postflop.flop.bluff",              0.03, +1),
        ("postflop.turn.bluff",              0.03, +1),
    ],
    "wsd": [   # Too low → value bet thinner OR check back marginal hands
        ("postflop.river.value_thin_base",  0.03, +1),  # thin more to win more at SD
        ("equity.value_bet_threshold",      0.02, -1),   # value bet stronger hands
    ],
    "threeBetPct": [  # Too low → 3-bet more
        ("preflop.threebet_freq_target",    0.005, +1),  # hint to engine
    ],
    "vpip": [  # Too high → tighten preflop
        ("vpip_target",                     0.02, +1),   # lower target VPIP
        ("preflop.vpip_target_tag",         0.02, +1),
        ("preflop.vpip_target_station",     0.02, +1),
    ],
    # V5 NEW: opponent exploit params (critical vs stations)
    "_station_exploit": [  # Internal: tune station exploit settings
        ("panel_exploits.STATION.jam_width_modifier",   0.15, -1),  # narrow jam range
        ("panel_exploits.STATION.bluff_freq_modifier",   0.05, -1),  # less bluffing
        ("panel_exploits.STATION.river_overbet_freq",    0.05, -1),  # fewer overbets
        ("opponent_type_modifiers.CALLING_STATION.bluff", 0.02, -1),  # bigger penalty
    ],
    "pfr": [   # Too low → raise more often
        ("decision_engine.raise_threshold_no_bet", 0.02, +1),
        ("decision_engine.raise_threshold_facing", 0.02, +1),
    ],
}


def log_msg(msg: str):
    ts = datetime.now(timezone.utc).isoformat()
    line = f"{ts} {msg}"
    print(line, flush=True)
    with open(OPT_LOG, "a") as f:
        f.write(line + "\n")


def load_yaml():
    """Load strategy profile YAML."""
    import yaml
    with open(PROFILE_PATH) as f:
        return yaml.safe_load(f)


def save_yaml(profile):
    """Save strategy profile YAML."""
    import yaml
    with open(PROFILE_PATH, "w") as f:
        yaml.dump(profile, f, default_flow_style=False, sort_keys=False)


def get_nested(obj, path: str):
    """Get nested dict value by dot-path like 'equity.call_threshold'."""
    keys = path.split(".")
    cur = obj
    for k in keys:
        if isinstance(cur, dict):
            cur = cur.get(k)
        else:
            return None
    return cur


def set_nested(obj, path: str, value):
    """Set nested dict value by dot-path."""
    keys = path.split(".")
    cur = obj
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def ensure_bluff_policy(profile: dict) -> dict:
    """Ensure optimizer.bluff_policy exists with conservative V25 defaults."""
    policy = get_nested(profile, "optimizer.bluff_policy")
    if not isinstance(policy, dict):
        set_nested(profile, "optimizer.bluff_policy", json.loads(json.dumps(DEFAULT_BLUFF_POLICY)))
        created = get_nested(profile, "optimizer.bluff_policy")
        return created if isinstance(created, dict) else {}

    def _merge_defaults(cur: dict, defaults: dict):
        for key, value in defaults.items():
            if isinstance(value, dict):
                cur.setdefault(key, {})
                if isinstance(cur[key], dict):
                    _merge_defaults(cur[key], value)
                else:
                    cur[key] = json.loads(json.dumps(value))
            else:
                cur.setdefault(key, value)

    _merge_defaults(policy, DEFAULT_BLUFF_POLICY)
    return policy


def _recent_chip_drawdown_blocks_bluff_increase(state: dict, chips_now: float) -> bool:
    """Block bluff increases during recent material drawdown."""
    last_chips = state.get("last_chips", 0) or 0
    if last_chips <= 0 or chips_now <= 0:
        return False
    return chips_now < last_chips * 0.95


def recent_chip_trend_block_reason(state: dict, chips_now: float, *, min_samples: int = 5) -> str | None:
    """Block optimizer changes when recent chip trend is materially negative."""
    samples = list(state.get("chip_history") or [])
    if not samples and TRACKING_PATH.exists():
        try:
            with TRACKING_PATH.open() as f:
                for line in f:
                    row = json.loads(line)
                    chips = row.get("totalChips") or row.get("leaderboard_score")
                    if chips is not None:
                        samples.append({"table": len(samples), "stack": chips, "ts": row.get("ts")})
        except Exception:
            samples = []
    if chips_now > 0:
        samples.append({"table": len(samples), "stack": chips_now})
    report = detect_stack_trend(samples[-25:], min_samples=min_samples, max_pct_drop=0.08, max_peak_to_end_drop=0.15)
    if report.materially_negative:
        return (
            f"recent chip trend materially negative: {report.start:.0f}→{report.end:.0f}, "
            f"peak={report.peak:.0f}, drop={report.pct_drop:.1%}, peak_to_end={report.peak_to_end_drop:.1%}"
        )
    return None


def record_chip_history(state: dict, chips_now: float, max_samples: int = 25) -> None:
    if chips_now <= 0:
        return
    history = state.setdefault("chip_history", [])
    history.append({"ts": datetime.now(timezone.utc).isoformat(), "stack": chips_now, "table": len(history)})
    state["chip_history"] = history[-max_samples:]


def _bluff_policy_risk_block_reason(direction: str, stats: dict | None, state: dict, chips_now: float) -> str | None:
    """Return reason to refuse a bluff-policy tune, or None when allowed."""
    if direction != "low":
        return None
    if stats:
        wtsd = stats.get("wtsd")
        if isinstance(wtsd, (int, float)) and wtsd > TARGET_RANGES["wtsd"][2]:
            return f"WTSD {wtsd:.3f} is high; fix call-down leak before adding bluffs"
        wsd = stats.get("wsd")
        if isinstance(wsd, (int, float)) and wsd < 0.25:
            return f"WSD {wsd:.3f} is critically low; refuse extra bluff risk"
        max_risk = stats.get("maxStackRiskedByBluffPct")
        if isinstance(max_risk, (int, float)) and max_risk > DEFAULT_BLUFF_POLICY["risk_caps"]["max_stack_at_risk_per_bluff"]:
            return f"max bluff stack risk {max_risk:.3f} exceeds cap"
        total_risk = stats.get("stackRiskedByBluffsPct")
        if isinstance(total_risk, (int, float)):
            sample_size = stats.get("_sample_size") or 0
            normalized_total_risk = (total_risk / sample_size * 100.0) if sample_size > 0 else total_risk
            if normalized_total_risk > DEFAULT_BLUFF_POLICY["risk_caps"]["max_total_stack_at_risk_per_100_hands"]:
                return f"aggregate bluff stack risk {normalized_total_risk:.3f}/100h exceeds cap"
    if _recent_chip_drawdown_blocks_bluff_increase(state, chips_now):
        return f"recent chip drawdown {state.get('last_chips')}→{chips_now}; refuse extra bluff risk"
    return None


def get_api_stats():
    """Fetch current agent stats from Arena API.

    WARNING: Returns LIFETIME stats (V3 + V4 blended). Use compute_local_stats()
    for V4-only numbers. API stats are only used as fallback when local sample
    is too small.
    
    V5 FIX: Now includes staleness metadata (_api_stale, _api_age_minutes)
    so callers can reject frozen post-bust data.
    """
    from src.arena_client import ArenaClient
    c = ArenaClient()
    try:
        result = c.agent_stats(COMPETITION_ID, AGENT_ID)
        if isinstance(result, dict) and result.get("vpip") is not None:
            # V5 FIX: Detect stale data — after bust, API stats freeze
            last_updated = (result.get("lastUpdated") 
                          or result.get("timestamp")
                          or result.get("computedAt"))
            if last_updated:
                try:
                    from datetime import datetime as _dt, timezone as _tz
                    update_time = _dt.fromisoformat(
                        last_updated.replace("Z", "+00:00"))
                    age_min = ((_dt.now(_tz.utc) - update_time)
                              .total_seconds() / 60.0)
                    result["_api_age_minutes"] = round(age_min, 1)
                    result["_api_stale"] = age_min > 120  # 2h = stale
                    if result["_api_stale"]:
                        log_msg(f"  ⚠️ API data is {age_min:.0f}min old "
                                f"(may be frozen post-bust)")
                except (ValueError, TypeError, ImportError):
                    pass
            return result
        return result
    except Exception as e:
        log_msg(f"API error fetching stats: {e}")
        return None


# ── V4 epoch: when V4 profile was deployed (June 9, 2026) ──
V4_EPOCH = "2026-06-09T00:00:00+00:00"
HAND_LOGS_DIR = BOT_DIR / "hand_logs"


def compute_local_stats() -> dict | None:
    """Compute play-style stats from LOCAL V4 hand logs only.

    Reads hand_logs/run_YYYYMMDD.jsonl for files dated >= V4_EPOCH and
    computes vpip, pfr, threeBetPct, af, bluffPct, wtsd, wsd from actual
    decision data.  This avoids contamination from pre-V4 (V3-era) hands
    that the API's lifetime aggregate includes.

    Returns dict of stat names → float values, or None if no data / errors.
    Sample size is unique hand roots (not decisions), extracted from hand_id
    format: ``{root}_{street}_{random}``.
    """
    import glob as _glob
    import re as _re

    if not HAND_LOGS_DIR.exists():
        log_msg("  No hand_logs/ directory — cannot compute local stats")
        return None

    # Collect V4-era log files
    log_files = sorted(HAND_LOGS_DIR.glob("run_*.jsonl"))
    v4_files = []
    for lf in log_files:
        m = _re.match(r"run_(\d{8})\.jsonl$", lf.name)
        if not m:
            continue
        try:
            from datetime import datetime as _dt
            file_date = _dt.strptime(m.group(1), "%Y%m%d")
            if file_date >= _dt(2026, 6, 9):
                v4_files.append(lf)
        except (ValueError, ImportError):
            continue

    if not v4_files:
        log_msg("  No V4-era hand log files found")
        return None

    # ── Extract hand root from hand_id ──
    # Format: "{root}_{street}_{random}" e.g. "cmqeg6wl_preflop_39edaecb"
    _hid_pat = _re.compile(r"^(.+?)_(?:preflop|flop|turn|river)_.+$")

    def _hand_root(hid: str) -> str | None:
        m = _hid_pat.match(hid)
        return m.group(1) if m else None

    # ── Accumulate per-hand and per-decision counters ──
    preflop_actions: dict[str, str] = {}   # hand_root → first preflop action
    preflop_raises: set = set()            # hand roots where first action was raise/bet/all-in
    streets_per_hand: dict[str, set] = {}  # hand_root → {streets seen}
    last_river_action: dict[str, str] = {} # hand_root → action taken on river
    aggressive_count = 0     # bet + raise + all-in
    passive_count = 0        # call + check
    bluff_aggressive = 0     # aggressive actions with low confidence (bluff proxy)
    safe_semibluff_aggressive = 0
    pure_bluff_aggressive = 0
    thin_value_aggressive = 0
    total_stack_risked_by_bluffs = 0.0
    max_stack_risked_by_bluff = 0.0
    total_aggressive = 0      # total aggressive actions (for bluff% denom)
    total_decisions = 0
    total_preflop_decisions = 0  # for 3-bet denominator

    for vf in v4_files:
        try:
            with open(vf) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue

                    total_decisions += 1
                    hid = d.get("hand_id", "")
                    street = d.get("street", "")
                    action = d.get("action_taken", "")
                    conf = d.get("confidence", 1.0)
                    n_players = d.get("num_players", 0)

                    root = _hand_root(hid)
                    if not root:
                        continue

                    # Track streets per hand (for WTSD)
                    streets_per_hand.setdefault(root, set()).add(street)

                    # Track last river action (for WTSD computation)
                    if street == "river":
                        last_river_action[root] = action

                    # Preflop: first action per hand determines VPIP/PFR
                    if street == "preflop" and root not in preflop_actions:
                        preflop_actions[root] = action
                        total_preflop_decisions += 1
                        if action in ("raise", "bet", "all-in"):
                            preflop_raises.add(root)

                    # Aggression counting (all streets)
                    if action in ("bet", "raise", "all-in"):
                        aggressive_count += 1
                        total_aggressive += 1
                        # Bluff detection (V7 FIX Jun 18): THREE signals, not just conf.
                        # V9 raised bluff confidence 0.30→0.70 to clear suppression
                        # thresholds, which broke the old conf<0.50 detector.
                        # Now detect bluffs via:
                        #   1) confidence < 0.50 (value bets with low confidence)
                        #   2) reasoning contains "bluff" or "bluff_triggered"
                        #      (the engine's own bluff label)
                        #   3) is_bluff flag == True (when populated)
                        is_bluff_action = False
                        reason_text = d.get("reasoning", "") or ""
                        reason_lower = reason_text.lower()
                        if conf < 0.50:
                            is_bluff_action = True
                        if not is_bluff_action and "bluff" in reason_lower:
                            is_bluff_action = True
                        if not is_bluff_action:
                            if d.get("is_bluff") is True:
                                is_bluff_action = True
                        if is_bluff_action:
                            bluff_aggressive += 1
                            # V25 bucket split: the optimizer must tune safe
                            # bluff opportunities, not global bluff scalars.
                            if "pure" in reason_lower or " air" in f" {reason_lower}":
                                pure_bluff_aggressive += 1
                            elif any(token in reason_lower for token in ("semi", "draw", "weak", "blocker", "v20")):
                                safe_semibluff_aggressive += 1

                            stack = d.get("my_stack") or d.get("stack") or 0
                            risk = d.get("to_call") or d.get("amount") or d.get("bet_amount") or 0
                            if isinstance(stack, (int, float)) and isinstance(risk, (int, float)) and stack > 0 and risk > 0:
                                risk_frac = min(1.0, float(risk) / float(stack))
                                total_stack_risked_by_bluffs += risk_frac
                                max_stack_risked_by_bluff = max(max_stack_risked_by_bluff, risk_frac)
                        elif street in ("flop", "turn", "river") and conf < 0.75:
                            thin_value_aggressive += 1
                    elif action in ("call", "check"):
                        passive_count += 1
        except OSError:
            continue

    n_hands = len(preflop_actions)
    if n_hands == 0:
        log_msg(f"  No complete hands in {len(v4_files)} V4 log files")
        return None

    # ── Compute stats ──
    # RELIABLE from hand logs (accurate per-hand grouping):
    #   VPIP, PFR — these depend only on preflop actions per unique hand
    #   bluffPct  — computed from confidence < 0.5 on aggressive actions,
    #               matches decision_engine's is_bluff definition exactly
    #
    # UNRELIABLE from hand logs (missing data in log format):
    #   threeBetPct — can't distinguish open-raise from 3-bet without prior action context
    #   AF           — hand logs may miss some passive decisions (auto-checks)
    #   WTSD         — may undercount if street transitions are missed
    #   WSD          — no result/won-lost data in decision logs at all
    #
    # V6 FIX (Jun 17): bluffPct is now computed locally instead of relying on
    # API. The API's bluffPct metric uses an unknown server-side definition
    # (appears to be non-showdown-win ratio ≈ 5/7) that does NOT respond to
    # our bluff parameter changes. This caused the optimizer to cut bluff params
    # into the floor for weeks with zero effect on the reported number.
    # Local computation uses confidence < 0.5 on bet/raise/all-in, which is
    # identical to decision_engine._build_sized_decision()'s is_bluff flag.

    # VPIP: % of hands where we didn't fold preflop
    vol_hands = sum(1 for a in preflop_actions.values() if a != "fold")
    vpip = vol_hands / n_hands if n_hands > 0 else 0

    # PFR: % of hands where first preflop action was aggressive
    pfr = len(preflop_raises) / n_hands if n_hands > 0 else 0

    # BluffPct: % of aggressive actions where confidence < 0.5 (matches is_bluff)
    # This is NOW reliable — no longer falls back to API
    if total_aggressive > 0:
        bluffPct = round(bluff_aggressive / total_aggressive, 4)
    else:
        bluffPct = 0.0

    # V6 FIX (Jun 17): WTSD computed locally — API metric is a ghost
    # (local ~28% vs API 43.3%, gap >50%).
    # Definition: % of hands that saw the flop AND reached showdown.
    # This matches the standard poker tracker WTSD definition (HM/PT4).
    # Showdown = saw river street + last river action was not 'fold'.
    # Denominator = voluntary hands (didn't fold preflop) = VPIP hands.
    showdown_hands = 0
    for root, streets in streets_per_hand.items():
        if "river" in streets and last_river_action.get(root, "fold") != "fold":
            showdown_hands += 1
    if vol_hands > 0:
        wtsd = round(showdown_hands / vol_hands, 4)
    else:
        wtsd = 0.0

    # These still fall back to API (unreliable from local logs)
    threeBetPct = None   # can't distinguish 3-bet from open-raise in logs
    af = None             # passive decisions may be undercounted
    wsd = None            # no result/won-lost data in decision logs

    stats = {
        "vpip": round(vpip, 4) if vpip is not None else None,
        "pfr": round(pfr, 4) if pfr is not None else None,
        "threeBetPct": threeBetPct,
        "af": af,
        "bluffPct": bluffPct,
        "safeSemiBluffRaisePct": round(safe_semibluff_aggressive / total_aggressive, 4) if total_aggressive > 0 else 0.0,
        "pureBluffRaisePct": round(pure_bluff_aggressive / total_aggressive, 4) if total_aggressive > 0 else 0.0,
        "thinValueAggressionPct": round(thin_value_aggressive / total_aggressive, 4) if total_aggressive > 0 else 0.0,
        "stackRiskedByBluffsPct": round(total_stack_risked_by_bluffs, 4),
        "maxStackRiskedByBluffPct": round(max_stack_risked_by_bluff, 4),
        "wtsd": wtsd,
        "wsd": wsd,
        "_sample_source": "local_v4",
        "_sample_size": n_hands,
        "_total_decisions": total_decisions,
        "_log_files": len(v4_files),
    }

    log_msg(
        f"Local V4 stats: {n_hands} hands, {total_decisions} decisions "
        f"across {len(v4_files)} log files"
    )
    return stats


def _re_match(pattern: str, string: str):
    """Minimal re.match wrapper (avoids top-level import)."""
    import re
    return re.match(pattern, string)


def get_chip_count():
    """Get current chip count from API."""
    from src.arena_client import ArenaClient
    c = ArenaClient()
    try:
        r = c.benchmark_status(COMPETITION_ID)
        p = r.get("participant", {})
        return p.get("totalChips", 0)
    except Exception:
        return 0


def load_optimizer_state():
    """Load previous optimizer state (for revert logic)."""
    if OPT_STATE.exists():
        with open(OPT_STATE) as f:
            return json.load(f)
    return {"changes": [], "last_chips": 0, "last_hands": 0}


def save_optimizer_state(state):
    """Persist optimizer state."""
    OPT_STATE.parent.mkdir(exist_ok=True)
    with open(OPT_STATE, "w") as f:
        json.dump(state, f, indent=2)


def diagnose(stats: dict) -> list:
    """
    Compare actual stats against targets.
    
    Returns list of (stat_name, actual, target_range, severity, direction)
    where severity = how far off we are (0-1+), direction = 'high' or 'low'
    """
    issues = []
    for stat_name, (lo, opt, hi) in TARGET_RANGES.items():
        actual = stats.get(stat_name)
        if actual is None:
            continue
        
        if actual < lo:
            # Below range — need to increase
            dist = (opt - actual) / opt if opt > 0 else 1.0
            issues.append((stat_name, actual, (lo, opt, hi), dist, "low"))
        elif actual > hi:
            # Above range — need to decrease
            dist = (actual - hi) / hi if hi > 0 else 1.0
            issues.append((stat_name, actual, (lo, opt, hi), dist, "high"))
        # else: in range, no issue
    
    # Sort by severity descending (worst first)
    issues.sort(key=lambda x: x[3], reverse=True)
    return issues


def apply_bluff_policy_fix(direction: str, dry_run: bool = True, stats: dict | None = None) -> bool:
    """Tune risk-bounded bluff opportunity gates instead of frozen globals."""
    profile = load_yaml()
    policy = ensure_bluff_policy(profile)
    if policy.get("enabled", True) is False:
        log_msg("  BLUFF_POLICY_BLOCK: optimizer.bluff_policy.enabled=false")
        return False

    state = load_optimizer_state()
    chips_now = get_chip_count()
    block_reason = _bluff_policy_risk_block_reason(direction, stats, state, chips_now)
    if block_reason:
        log_msg(f"  BLUFF_POLICY_BLOCK: {block_reason}")
        return False

    for param_path, step_size, step_dir in BLUFF_POLICY_LEVERS:
        current = get_nested(profile, param_path)
        if current is None:
            continue

        if direction == "high":
            adj = -step_dir * step_size
        else:
            adj = step_dir * step_size
        new_val = round(current + adj, 3)
        new_val = max(0.0, min(0.25, new_val))
        if abs(new_val - current) < 0.001:
            continue

        recent_tunes = {
            (c.get("param"), c.get("new_value")): c.get("ts", "")
            for c in state.get("changes", [])
        }
        tune_key = (param_path, new_val)
        if tune_key in recent_tunes and not dry_run:
            log_msg(f"  SKIP: {param_path} already tuned to {new_val} recently (at {recent_tunes[tune_key]})")
            continue

        if not dry_run:
            set_nested(profile, param_path, new_val)
            save_yaml(profile)
            state["changes"].append({
                "ts": datetime.now(timezone.utc).isoformat(),
                "param": param_path,
                "old_value": current,
                "new_value": new_val,
                "stat_fixed": "bluffPct",
                "chips_at_change": chips_now,
                "policy": "risk_bounded_bluff_policy_v25",
                "expected_direction": direction,
            })
            state["changes"] = state["changes"][-20:]
            state["last_chips"] = chips_now
            save_optimizer_state(state)

        log_msg(
            f"  TUNED: {param_path}: {current} → {new_val} (Δ={adj:+.3f}) "
            f"[risk-bounded bluff policy; old global bluff params remain frozen]"
        )
        return True

    log_msg("  BLUFF_POLICY_BLOCK: no available opportunity gate to tune")
    return False


def apply_fix(stat_name: str, direction: str, dry_run: bool = True, stats: dict | None = None) -> bool:
    """
    Apply ONE incremental fix for the given out-of-range stat.
    
    Picks the first tunable param that hasn't been changed recently
    to the SAME target value, applies a small step, and logs it.
    
    V5 FIX: Now tracks (param, new_value) tuples to prevent duplicate
    fixes after state file reset or rotation. Also checks idempotency
    (skip if YAML value already matches intended target).
    """
    state = load_optimizer_state()
    chips_now = get_chip_count()
    block_reason = recent_chip_trend_block_reason(state, chips_now)
    if block_reason:
        log_msg(f"  OPTIMIZER_BLOCK: {block_reason}; no profile changes while bankroll is sliding")
        return False

    if stat_name == "bluffPct":
        return apply_bluff_policy_fix(direction, dry_run=dry_run, stats=stats)

    params = STAT_TO_PARAMS.get(stat_name, [])
    if not params:
        log_msg(f"  No tunable params for {stat_name}")
        return False
    
    # V5 FIX: Track (param_path, new_value) identity, not just param names.
    # This prevents re-applying identical tune operations after state reset.
    recent_tunes = {}
    for c in state.get("changes", []):
        key = (c["param"], c["new_value"])
        recent_tunes[key] = c.get("ts", "")
    
    # V8 FIX (Jun 20): recent_params set removed — was only used by the
    # legacy name-only dedup that caused the 5-lever deadlock. The V5
    # (param, value) identity dict above is the sole dedup mechanism now.
    
    profile = load_yaml()
    applied = False
    
    for param_path, step_size, step_dir in params:
        # V20 FREEZE: Skip frozen params (bluff base params — code fix needed, not YAML)
        if param_path in FROZEN_PARAMS:
            log_msg(f"  ❄️ FROZEN: {param_path} — V20 code fix pending, YAML tuning is no-op")
            continue

        current = get_nested(profile, param_path)
        if current is None:
            continue

        # V6 FIX (Jun 17): Removed duplicate adj computation that existed here.
        # Single computation below with floor enforcement.

        # Idempotency guard — skip if already at target value (checked after compute)
        # Note: moved after floor-aware computation to catch floor-clamped no-ops

        if direction == "high":
            adj = -step_dir * step_size
        else:  # "low"
            adj = step_dir * step_size
        
        new_val = round(current + adj, 3)

        # Bounds checking
        # V6 FIX: Enforce param floors — don't cut below working minimums
        floor = PARAM_FLOORS.get(param_path, 0.01)
        if new_val < floor:
            log_msg(f"  FLOOR: {param_path} would hit {new_val}, "
                    f"clamped to floor={floor}")
            new_val = floor
        elif new_val > 3.0:
            new_val = 3.0
        
        if abs(new_val - current) < 0.001:
            continue

        # V5 FIX: Skip if this exact (param, value) tune was recently applied
        tune_key = (param_path, new_val)
        if tune_key in recent_tunes and not dry_run:
            log_msg(f"  SKIP: {param_path} already tuned to {new_val} "
                    f"recently (at {recent_tunes[tune_key]})")
            continue

        # V8 FIX (Jun 20): Removed legacy param-name-only dedup that caused
        # deadlock when all levers for a stat (e.g. 5 bluffPct params) were
        # in the last-5-changes window. The V5 (param, value) identity check
        # above is strictly better — it allows stepping to NEW values while
        # preventing exact repeats.

        old_val = current
        if not dry_run:
            set_nested(profile, param_path, new_val)
            save_yaml(profile)
            
            # Record change for revert tracking
            state["changes"].append({
                "ts": datetime.now(timezone.utc).isoformat(),
                "param": param_path,
                "old_value": old_val,
                "new_value": new_val,
                "stat_fixed": stat_name,
                "chips_at_change": get_chip_count(),
            })
            # Keep last 20 changes
            state["changes"] = state["changes"][-20:]
            save_optimizer_state(state)
        
        log_msg(f"  TUNED: {param_path}: {old_val} → {new_val} (Δ={adj:+.3f}) "
                f"[to fix {stat_name}={direction}]")
        applied = True
        break  # Only ONE param per run
    
    return applied


def check_revert_needed():
    """
    Check if the last optimization made things worse.
    If chip count dropped significantly since last change, revert it.
    """
    state = load_optimizer_state()
    if not state.get("changes"):
        return False, None
    
    last_change = state["changes"][-1]
    chips_now = get_chip_count()
    chips_then = last_change.get("chips_at_change", chips_now)
    hands_delta = 0  # TODO: track hands between changes
    
    # Revert if we lost >30% of chips since last change AND played >20 hands
    if chips_then > 0 and chips_now < chips_then * 0.70:
        log_msg(f"  ⚠️ REVERT: Chips dropped {chips_then}→{chips_now} since last tune")
        
        profile = load_yaml()
        param = last_change["param"]
        old_val = last_change["old_value"]
        set_nested(profile, param, old_val)
        save_yaml(profile)
        
        log_msg(f"  REVERTED: {param}: {last_change['new_value']} → {old_val}")
        
        # Remove reverted change from history
        state["changes"].pop()
        save_optimizer_state(state)
        return True, last_change
    
    return False, None


def main():
    parser = argparse.ArgumentParser(description="Poker strategy optimizer")
    parser.add_argument("--fix", action="store_true",
                        help="Apply fixes (default: dry-run)")
    parser.add_argument("--reset", action="store_true",
                        help="Revert last change if chips declined")
    parser.add_argument("--threshold", type=float, default=0.15,
                        help="Severity threshold for fixing (default: 0.15)")
    args = parser.parse_args()

    OPT_LOG.parent.mkdir(exist_ok=True)
    log_msg("=" * 60)
    log_msg("OPTIMIZER CHECK")
    log_msg("=" * 60)

    # Step 1: Fetch stats — LOCAL V4 first, API as fallback
    local_stats = compute_local_stats()
    api_stats = get_api_stats()

    # Determine which stats source to use
    if local_stats and local_stats.get("_sample_size", 0) >= MIN_HANDS_FOR_OPTIMIZATION:
        # Primary: local V4-only stats
        stats = dict(local_stats)
        sample_source = "local_v4"
        sample_size = local_stats["_sample_size"]

        # Fill in any gaps from API (e.g., wsd if local returned None)
        # V5 FIX: Don't fill from stale/frozen post-bust API data
        api_is_stale = api_stats and isinstance(api_stats, dict) and api_stats.get("_api_stale", False)
        if api_stats and isinstance(api_stats, dict):
            for key in TARGET_RANGES:
                if stats.get(key) is None and api_stats.get(key) is not None:
                    if api_is_stale:
                        log_msg(f"  ⚠️ Leaving {key}=N/A (API data is stale, "
                                f"{api_stats.get('_api_age_minutes', '?')}min old)")
                    else:
                        stats[key] = api_stats[key]
                        log_msg(f"  Using API fallback for {key} (not available locally)")
    elif api_stats:
        # Fallback: API lifetime stats (may include V3 contamination)
        stats = {k: v for k, v in api_stats.items() if k in TARGET_RANGES}
        sample_source = "api_lifetime"
        sample_size = stats.get("sampleSize", 0)
        log_msg("⚠️ Using API lifetime stats (V3+V4 blended) — local sample too small")
    else:
        log_msg("❌ No stats available from any source — aborting")
        return 1

    chips = get_chip_count()
    state = load_optimizer_state()
    record_chip_history(state, chips)
    save_optimizer_state(state)

    # V5 FIX: Bust guard — refuse to optimize when bot is busted.
    # After bust, API stats freeze at lifetime cumulative values, causing
    # the optimizer to apply identical fixes repeatedly against dead data.
    if chips == 0:
        log_msg("⛔ SKIPPED: Bot is busted (0 chips). "
                "Optimizer cannot improve a dead session. Fix the bust "
                "(run bust_review.py) before re-running optimizer.")
        return 0

    log_msg(f"Data source: {sample_source} | Sample: {sample_size} hands | Chips: {chips}")

    if sample_size < MIN_HANDS_FOR_OPTIMIZATION:
        log_msg(f"⏸️ Sample too small (<{MIN_HANDS_FOR_OPTIMIZATION}) — skipping")
        log_msg(f"Need ~{MIN_HANDS_FOR_OPTIMIZATION} hands for reliable stats")
        return 0

    # Step 2: Show current stats vs targets
    log_msg("")
    log_msg("Current stats vs targets:")
    for stat_name, (lo, opt, hi) in TARGET_RANGES.items():
        actual = stats.get(stat_name)
        if actual is None:
            log_msg(f"  ❓ {stat_name:>12s}: N/A (no data)")
            continue
        in_range = lo <= actual <= hi if isinstance(actual, (int, float)) else False
        marker = "✅" if in_range else "⚠️"
        dist_from_opt = abs(actual - opt) / opt if isinstance(actual, (int, float)) and opt > 0 else 0
        src_tag = f" [{sample_source}]" if sample_source == "api_lifetime" else ""
        log_msg(f"  {marker} {stat_name:>12s}: {actual:.3f}  (target {lo:.2f}-{opt:.2f}-{hi:.2f}, Δ={dist_from_opt:+.1%}){src_tag}")

    # Step 3: Check revert first
    if args.reset:
        reverted, change = check_revert_needed()
        if reverted:
            log_msg("✅ Reverted — will re-evaluate next run")
            return 2
        else:
            log_msg("No revert needed (chips stable or improving)")

    # Step 4: Diagnose issues
    issues = diagnose(stats)
    
    log_msg("")
    if not issues:
        log_msg("✅ All stats within target ranges — NO CHANGES NEEDED")
        return 0

    log_msg(f"Issues found ({len(issues)}):")
    for item in issues:
        stat_name, actual, tgt_range, sev, direction = item
        lo, opt, hi = tgt_range
        log_msg(f"  ⚠️ {stat_name}: {actual:.3f} (should be {'<='+str(hi) if direction=='high' else '>='+str(lo)}, severity={sev:.2f})")

    # Step 5: Fix the worst issue (only ONE per run)
    worst_stat, worst_actual, worst_range, worst_sev, worst_dir = issues[0]
    
    if worst_sev < args.threshold:
        log_msg(f"Worst issue severity ({worst_sev:.2f}) below threshold ({args.threshold}) — skipping")
        return 0

    log_msg("")
    log_msg(f"Fixing worst issue: {worst_stat} (severity={worst_sev:.2f})")

    if args.fix:
        applied = apply_fix(worst_stat, worst_dir, dry_run=False, stats=stats)
        if applied:
            log_msg("✅ OPTIMIZATION APPLIED — will verify next run")
            return 2
        else:
            log_msg("❌ No applicable fix found")
            return 1
    else:
        applied = apply_fix(worst_stat, worst_dir, dry_run=True, stats=stats)
        if applied:
            log_msg("[DRY RUN] Would apply above change")
        return 0


if __name__ == "__main__":
    sys.exit(main())
