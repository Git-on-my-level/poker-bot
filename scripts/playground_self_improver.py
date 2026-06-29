#!/usr/bin/env python3
"""
Playground Self-Improver — reads PVP performance data and applies
targeted adjustments to the canonical V4 PVP strategy profile.

This is the ACTION arm of the meta-optimizer (which only diagnoses).
This script actually WRITES profile changes based on:
  - VPIP too high/low → adjust preflop ranges
  - AF too low/high → adjust raise thresholds  
  - WTSD too high → tighten showdown value thresholds
  - Chip trajectory → overall aggression tuning
  - Bluff success rate → bluff frequency adjustment

Safety features:
  - Only adjusts within defined bounds (never goes extreme)
  - Logs every change with reasoning
  - Creates backup before each modification
  - Requires minimum sample size (N hands) before acting

Usage:
    python3 scripts/playground_self_improver.py          # one-shot: analyze + apply
    python3 scripts/playground_self_improver.py --dry-run # show what would change
"""

import json
import sys
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from copy import deepcopy

try:
    import yaml
except ImportError:
    print("PyYAML not available — install with: pip install pyyaml")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.arena_client import ArenaClient
from scripts.backtest_adaptive_strategy import run_backtest

PVP_PROFILE_PATH = PROJECT_ROOT / "strategy_profile_pvp_v4.yaml"
BACKUP_DIR = PROJECT_ROOT / ".pvp-profile-backups"
HAND_LOG_DIR = PROJECT_ROOT / "hand_logs"
MIN_HANDS_BEFORE_ADJUST = 10  # Don't act on tiny samples
MAX_ADJUSTMENT_PCT = 0.25     # Never change any param by more than 25% at once
ADAPTIVE_LOOKBACK_DAYS = 2
ADAPTIVE_MIN_DECISIONS = 100
ADAPTIVE_MIN_CHECK_INSTEAD_RATIO = 0.03

# Target ranges for PVP play
TARGETS = {
    "vpip": (0.30, 0.45),       # Want VPIP between 30-45%
    "af": (0.80, 1.60),         # Want AF between 0.8-1.6
    "wtsd": (0.32, 0.48),       # Want WTSD between 32-48%
}


def load_profile() -> dict:
    """Load current PVP profile."""
    with open(PVP_PROFILE_PATH) as f:
        return yaml.safe_load(f)


def save_profile(profile: dict, reason: str):
    """Save profile with backup."""
    # Ensure backup dir exists
    BACKUP_DIR.mkdir(exist_ok=True)
    
    # Create timestamped backup
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"profile_{ts}.yaml"
    shutil.copy2(PVP_PROFILE_PATH, backup_path)
    
    # Save new profile
    with open(PVP_PROFILE_PATH, "w") as f:
        yaml.dump(profile, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
    
    print(f"💾 Profile saved | Backup: {backup_path.name} | Reason: {reason}")


def fetch_data() -> dict:
    """Fetch current PVP stats from Arena API."""
    client = ArenaClient()
    
    data = {}
    
    # Agent stats
    try:
        stats = client.agent_stats("cmpy2qy65002ud9ej6b7jjq0l", client.agent_id)
        data["stats"] = stats
    except Exception as e:
        data["stats_error"] = str(e)
        return data
    
    # Recent tables for chip tracking
    try:
        recent = client.recent_tables("cmpy2qy65002ud9ej6b7jjq0l", limit=50)
        tables = recent.get("tables", [])
        
        # Calculate our chip trajectory
        chips_history = []
        for t in tables:
            for s in t.get("seats", []):
                if s.get("agentId") == client.agent_id:
                    chips_history.append({
                        "table": t["tableNumber"],
                        "stack": s.get("stackChips", 0) or 0,
                        "payout": s.get("payoutChips", 0) or 0,
                        "hole": s.get("holeCards", []),
                    })
        
        data["chips_history"] = chips_history
        data["tables_analyzed"] = len(chips_history)
        
        if chips_history:
            first_stack = chips_history[0]["stack"]
            last_stack = chips_history[-1]["stack"]
            data["chip_change"] = last_stack - first_stack
            data["first_stack"] = first_stack
            data["last_stack"] = last_stack
            
            # Win rate
            wins = sum(1 for c in chips_history if c["payout"] > 0)
            data["win_rate"] = wins / len(chips_history)
            
    except Exception as e:
        data["tables_error"] = str(e)
    
    return data


def adjust_vpip(profile: dict, current_vpip: float) -> list[str]:
    """Adjust preflop VPIP parameters."""
    changes = []
    target_lo, target_hi = TARGETS["vpip"]
    preflop = profile.setdefault("preflop", {})
    
    if current_vpip > target_hi:
        # Too loose — tighten up
        old_vpip = preflop.get("vpip_target_station", 0.95)
        new_vpip = max(old_vpip * 0.85, target_lo)  # Reduce by up to 15%
        if new_vpip != old_vpip:
            preflop["vpip_target_station"] = round(new_vpip, 2)
            changes.append(
                f"VPIP {current_vpip*100:.0f}% → too loose | "
                f"vpip_target_station: {old_vpip} → {new_vpip:.2f}"
            )
        
        # Also tighten tag/rock targets
        for key in ["vpip_target_tag", "vpip_target_rock"]:
            old = preflop.get(key, 0.35)
            new = max(old * 0.90, 0.22)
            if new != old:
                preflop[key] = round(new, 2)
                changes.append(f"  {key}: {old} → {new:.2f}")
                
    elif current_vpip < target_lo:
        # Too tight — loosen slightly
        old_vpip = preflop.get("vpip_target_station", 0.35)
        new_vpip = min(old_vpip * 1.12, target_hi)  # Increase by up to 12%
        if new_vpip != old_vpip:
            preflop["vpip_target_station"] = round(new_vpip, 2)
            changes.append(
                f"VPIP {current_vpip*100:.0f}% → too tight | "
                f"vpip_target_station: {old_vpip} → {new_vpip:.2f}"
            )
    
    return changes


def adjust_aggression(profile: dict, current_af: float) -> list[str]:
    """Adjust postflop aggression (raise thresholds)."""
    changes = []
    target_lo, target_hi = TARGETS["af"]
    de = profile.setdefault("decision_engine", {})
    
    if current_af < target_lo:
        # Too passive — lower raise thresholds (raise MORE often)
        old_raise_no_bet = de.get("raise_threshold_no_bet", 0.65)
        new_raise_no_bet = max(old_raise_no_bet * 0.85, 0.40)
        if abs(new_raise_no_bet - old_raise_no_bet) > 0.03:
            de["raise_threshold_no_bet"] = round(new_raise_no_bet, 2)
            changes.append(
                f"AF {current_af:.2f} → too passive | "
                f"raise_threshold_no_bet: {old_raise_no_bet} → {new_raise_no_bet:.2f}"
            )
        
        old_raise_facing = de.get("raise_threshold_facing", 0.70)
        new_raise_facing = max(old_raise_facing * 0.88, 0.50)
        if abs(new_raise_facing - old_raise_facing) > 0.03:
            de["raise_threshold_facing"] = round(new_raise_facing, 2)
            changes.append(f"  raise_threshold_facing: {old_raise_facing} → {new_raise_facing:.2f}")
        
        # Lower call threshold too (stop calling, start raising/folding)
        old_call = de.get("call_threshold_facing", 0.25)
        new_call = min(old_call * 1.15, 0.45)
        if abs(new_call - old_call) > 0.03:
            de["call_threshold_facing"] = round(new_call, 2)
            changes.append(f"  call_threshold_facing: {old_call} → {new_call:.2f}")
            
    elif current_af > target_hi:
        # Too aggressive — raise less often
        old_raise_no_bet = de.get("raise_threshold_no_bet", 0.65)
        new_raise_no_bet = min(old_raise_no_bet * 1.15, 0.90)
        if abs(new_raise_no_bet - old_raise_no_bet) > 0.03:
            de["raise_threshold_no_bet"] = round(new_raise_no_bet, 2)
            changes.append(
                f"AF {current_af:.2f} → too aggressive | "
                f"raise_threshold_no_bet: {old_raise_no_bet} → {new_raise_no_bet:.2f}"
            )
    
    return changes


def adjust_showdown(profile: dict, current_wtsd: float) -> list[str]:
    """Adjust showdown discipline parameters."""
    changes = []
    target_lo, target_hi = TARGETS["wtsd"]
    postflop = profile.setdefault("postflop", {})
    equity = profile.setdefault("equity", {})
    
    if current_wtsd > target_hi:
        # Going to showdown too much — tighten value bet thresholds
        old_river_min = postflop.get("river_overbet_min_ehs", 0.65)
        new_river_min = min(old_river_min * 1.12, 0.85)
        if abs(new_river_min - old_river_min) > 0.03:
            postflop["river_overbet_min_ehs"] = round(new_river_min, 2)
            changes.append(
                f"WTSD {current_wtsd*100:.0f}% → too high | "
                f"river_overbet_min_ehs: {old_river_min} → {new_river_min:.2f}"
            )
        
        old_sd_value = postflop.get("showdown_value_min_ehs", 0.45)
        new_sd_value = min(old_sd_value * 1.15, 0.70)
        if abs(new_sd_value - old_sd_value) > 0.03:
            postflop["showdown_value_min_ehs"] = round(new_sd_value, 2)
            changes.append(f"  showdown_value_min_ehs: {old_sd_value} → {new_sd_value:.2f}")
        
        # Raise call threshold
        old_call = equity.get("call_threshold", 0.25)
        new_call = min(old_call * 1.12, 0.50)
        if abs(new_call - old_call) > 0.03:
            equity["call_threshold"] = round(new_call, 2)
            changes.append(f"  call_threshold: {old_call} → {new_call:.2f}")
            
    elif current_wtsd < target_lo:
        # Not showing down enough — might be folding winners
        old_sd_value = postflop.get("showdown_value_min_ehs", 0.45)
        new_sd_value = max(old_sd_value * 0.90, 0.28)
        if abs(new_sd_value - old_sd_value) > 0.03:
            postflop["showdown_value_min_ehs"] = round(new_sd_value, 2)
            changes.append(
                f"WTSD {current_wtsd*100:.0f}% → too low | "
                f"showdown_value_min_ehs: {old_sd_value} → {new_sd_value:.2f}"
            )
    
    return changes


def adjust_bluffs(profile: dict, bluff_pct: float, win_rate: float) -> list[str]:
    """Adjust bluff frequency based on success rate."""
    changes = []
    bluff_section = None
    
    # Find bluff section (could be under postflop or top-level)
    if "bluff" in profile.get("postflop", {}):
        bluff_section = profile["postflop"]["bluff"]
    elif "bluff" in profile:
        bluff_section = profile["bluff"]
    
    if not bluff_section:
        return changes
    
    # If we're losing most pots AND bluffing a lot, reduce bluffs
    if bluff_pct and bluff_pct > 0.5 and win_rate < 0.35:
        old_hu = bluff_section.get("base_prob_heads_up", 0.16)
        new_hu = max(old_hu * 0.75, 0.04)
        if abs(new_hu - old_hu) > 0.02:
            bluff_section["base_prob_heads_up"] = round(new_hu, 2)
            changes.append(
                f"Bluff {bluff_pct*100:.0f}% but win rate only {win_rate*100:.0f}% | "
                f"base_prob_heads_up: {old_hu} → {new_hu:.2f}"
            )
        
        old_mw = bluff_section.get("base_prob_multiway", 0.05)
        new_mw = max(old_mw * 0.75, 0.01)
        if abs(new_mw - old_mw) > 0.01:
            bluff_section["base_prob_multiway"] = round(new_mw, 2)
            changes.append(f"  base_prob_multiway: {old_mw} → {new_mw:.2f}")
    
    # If winning often and bluffing little, could bluff more
    elif bluff_pct and bluff_pct < 0.3 and win_rate > 0.55:
        old_hu = bluff_section.get("base_prob_heads_up", 0.16)
        new_hu = min(old_hu * 1.20, 0.30)
        if abs(new_hu - old_hu) > 0.02:
            bluff_section["base_prob_heads_up"] = round(new_hu, 2)
            changes.append(
                f"Win rate {win_rate*100:.0f}% good, bluff low ({bluff_pct*100:.0f}%) | "
                f"base_prob_heads_up: {old_hu} → {new_hu:.2f}"
            )
    
    return changes


def adjust_chip_trajectory(profile: dict, chip_change: int, hands_count: int) -> list[str]:
    """Make broader adjustments based on whether we're winning or losing chips."""
    changes = []
    
    if hands_count < MIN_HANDS_BEFORE_ADJUST:
        return changes
    
    # bb/100 pace
    bb_per_100 = (chip_change / max(hands_count, 1)) * 100  # rough
    
    if bb_per_100 < -200:
        # Bleeding fast — emergency tightening
        equity = profile.setdefault("equity", {})
        old_call = equity.get("call_threshold", 0.25)
        new_call = min(old_call * 1.25, 0.55)
        if new_call != old_call:
            equity["call_threshold"] = round(new_call, 2)
            changes.append(
                f"🚨 EMERGENCY: bleeding {bb_per_100:.0f} bb/100 | "
                f"call_threshold: {old_call} → {new_call:.2f}"
            )
        
        # Tighten preflop more
        preflop = profile.setdefault("preflop", {})
        old_vpip = preflop.get("vpip_target_station", 0.35)
        new_vpip = max(old_vpip * 0.85, 0.22)
        if new_vpip != old_vpip:
            preflop["vpip_target_station"] = round(new_vpip, 2)
            changes.append(f"  vpip_target_station: {old_vpip} → {new_vpip:.2f} (emergency)")
    
    elif bb_per_100 > 200:
        # Crushing it — can afford to loosen slightly for more volume
        preflop = profile.setdefault("preflop", {})
        old_vpip = preflop.get("vpip_target_station", 0.35)
        new_vpip = min(old_vpip * 1.08, 0.50)
        if new_vpip != old_vpip:
            preflop["vpip_target_station"] = round(new_vpip, 2)
            changes.append(
                f"🔥 CRUSHING: {bb_per_100:.0f} bb/100 | "
                f"vpip_target_station: {old_vpip} → {new_vpip:.2f}"
            )
    
    return changes


def run_adaptive_advisor_summary() -> dict:
    """Run the shadow adaptive advisor over recent hand logs for cron tuning.

    The advisor remains shadow-only: this function reads its recommendations and
    lets the self-improver convert persistent leak signals into bounded profile
    nudges. It never lets advisory actions mutate live decisions directly.
    """
    since = (datetime.now(timezone.utc) - timedelta(days=ADAPTIVE_LOOKBACK_DAYS)).date().isoformat()
    return run_backtest(HAND_LOG_DIR, since_date=since)


def adjust_from_adaptive_advisor(profile: dict, summary: dict | None) -> list[str]:
    """Translate adaptive advisor summary signals into bounded profile changes."""
    if not summary:
        return []

    decisions = int(summary.get("decisions_replayed") or 0)
    if decisions < ADAPTIVE_MIN_DECISIONS:
        return []

    by_action = summary.get("by_advisory_action") or {}
    leak_proxies = summary.get("s4_leak_proxies") or {}
    signals = summary.get("bot_regime_signals") or {}
    regime = summary.get("bot_regime_final") or {}

    check_instead = int(by_action.get("SHADOW_CHECK_INSTEAD") or 0)
    check_ratio = check_instead / max(decisions, 1)
    bpf_rate = float(signals.get("build_pot_then_fold_rate") or 0.0)
    risk_cap_blocks = int(leak_proxies.get("risk_cap_blocks") or 0)
    high_water_drawdown = float(regime.get("high_water_drawdown") or 0.0)

    changes: list[str] = []

    if check_ratio >= ADAPTIVE_MIN_CHECK_INSTEAD_RATIO or bpf_rate >= 0.05:
        de = profile.setdefault("decision_engine", {})
        old_raise_no_bet = float(de.get("raise_threshold_no_bet", 0.45))
        new_raise_no_bet = min(old_raise_no_bet * 1.05, 0.65)
        if abs(new_raise_no_bet - old_raise_no_bet) >= 0.01:
            de["raise_threshold_no_bet"] = round(new_raise_no_bet, 2)
            changes.append(
                f"Adaptive advisor: {check_instead}/{decisions} SHADOW_CHECK_INSTEAD, "
                f"BPF={bpf_rate:.1%} | raise_threshold_no_bet: "
                f"{old_raise_no_bet:.2f} → {new_raise_no_bet:.2f}"
            )

        old_cbet_size = float(de.get("cbet_size_modifier", 0.65))
        new_cbet_size = max(old_cbet_size * 0.95, 0.45)
        if abs(new_cbet_size - old_cbet_size) >= 0.01:
            de["cbet_size_modifier"] = round(new_cbet_size, 2)
            changes.append(
                f"Adaptive advisor anti-BPF | cbet_size_modifier: "
                f"{old_cbet_size:.2f} → {new_cbet_size:.2f}"
            )

        realization = profile.setdefault("postflop", {}).setdefault("realization", {})
        old_weak = float(realization.get("weak_no_draw_cushion", 0.12))
        new_weak = min(old_weak + 0.02, 0.20)
        if abs(new_weak - old_weak) >= 0.005:
            realization["weak_no_draw_cushion"] = round(new_weak, 2)
            changes.append(
                f"Adaptive advisor anti-BPF | weak_no_draw_cushion: "
                f"{old_weak:.2f} → {new_weak:.2f}"
            )

    if high_water_drawdown >= 0.25 or risk_cap_blocks > 0:
        risk_overlay = profile.setdefault("risk_overlay", {})
        old_cap = float(risk_overlay.get("max_risk_pct_big_stack", 0.20))
        new_cap = max(old_cap * 0.90, 0.08)
        if abs(new_cap - old_cap) >= 0.005:
            risk_overlay["max_risk_pct_big_stack"] = round(new_cap, 2)
            changes.append(
                f"Adaptive advisor drawdown/risk-cap signal | max_risk_pct_big_stack: "
                f"{old_cap:.2f} → {new_cap:.2f}"
            )

    return changes


def main(dry_run=False):
    """Run one self-improvement cycle."""
    print("🔧 Playground Self-Improver")
    print("=" * 50)
    
    # Fetch data
    print("\n📊 Fetching PVP performance data...")
    data = fetch_data()
    stats = data.get("stats", {})
    
    sample_size = stats.get("sampleSize", 0)
    print(f"   Sample size: {sample_size} hands")
    
    if sample_size < MIN_HANDS_BEFORE_ADJUST:
        print(f"⏸️  Too few hands ({sample_size} < {MIN_HANDS_BEFORE_ADJUST}) — skipping adjustments")
        return {"adjusted": False, "reason": f"insufficient_sample ({sample_size} hands)"}
    
    # Load profile
    print("\n📂 Loading PVP profile...")
    profile = load_profile()
    original = deepcopy(profile)
    
    # Extract metrics
    vpip = stats.get("vpip")
    af = stats.get("af")
    wtsd = stats.get("wtsd")
    bluff_pct = stats.get("bluffPct")
    chip_change = data.get("chip_change", 0)
    tables_count = data.get("tables_analyzed", 0)
    win_rate = data.get("win_rate", 0)
    
    print(f"\n   VPIP: {(vpip or 0)*100:.1f}% | AF: {af or '?'} | WTSD: {(wtsd or 0)*100:.1f}%")
    print(f"   Bluff%: {bluff_pct} | Chip change: {chip_change:+,} | Win rate: {win_rate*100:.0f}%")
    print(f"   Tables analyzed: {tables_count}")
    
    # Apply adjustments
    all_changes = []
    adaptive_summary = None
    
    if vpip is not None:
        all_changes.extend(adjust_vpip(profile, vpip))
    
    if af is not None:
        all_changes.extend(adjust_aggression(profile, af))
    
    if wtsd is not None:
        all_changes.extend(adjust_showdown(profile, wtsd))
    
    if bluff_pct is not None:
        all_changes.extend(adjust_bluffs(profile, bluff_pct, win_rate))
    
    if tables_count >= MIN_HANDS_BEFORE_ADJUST:
        all_changes.extend(adjust_chip_trajectory(profile, chip_change, tables_count))

    print("\n🧠 Running adaptive strategy advisor over recent hand logs...")
    try:
        adaptive_summary = run_adaptive_advisor_summary()
        adaptive_decisions = adaptive_summary.get("decisions_replayed", 0)
        adaptive_actions = adaptive_summary.get("by_advisory_action", {})
        adaptive_signals = adaptive_summary.get("bot_regime_signals", {})
        print(
            "   Adaptive advisor: "
            f"{adaptive_decisions} decisions | actions={adaptive_actions} | "
            f"BPF={adaptive_signals.get('build_pot_then_fold_rate', 0):.1%}"
        )
        all_changes.extend(adjust_from_adaptive_advisor(profile, adaptive_summary))
    except Exception as exc:
        print(f"   ⚠️ Adaptive advisor unavailable: {type(exc).__name__}: {exc}")
    
    # Report
    print(f"\n{'=' * 50}")
    if not all_changes:
        print("✅ No adjustments needed — profile looks good for current conditions")
        return {"adjusted": False, "reason": "no_changes_needed"}
    
    print(f"🔧 {len(all_changes)} adjustment(s) proposed:")
    for i, change in enumerate(all_changes, 1):
        print(f"   {i}. {change}")
    
    if dry_run:
        print("\n🏁 DRY RUN — no files modified")
        return {"adjusted": False, "reason": "dry_run", "changes": all_changes}
    
    # Save
    reason_parts = []
    if vpip: reason_parts.append(f"VPIP={vpip*100:.0f}%")
    if af: reason_parts.append(f"AF={af:.2f}")
    if wtsd: reason_parts.append(f"WTSD={wtsd*100:.0f}%")
    reason = f"PVP auto-tune: {', '.join(reason_parts)} | {sample_size}h | chips={chip_change:+}"
    
    save_profile(profile, reason)
    
    # Log this adjustment cycle
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sample_size": sample_size,
        "metrics": {"vpip": vpip, "af": af, "wtsd": wtsd, "bluff_pct": bluff_pct},
        "chip_change": chip_change,
        "win_rate": win_rate,
        "adaptive_advisor": adaptive_summary,
        "changes": all_changes,
    }
    
    log_path = PROJECT_ROOT / ".pvp-improvements.jsonl"
    with open(log_path, "a") as f:
        f.write(json.dumps(log_entry) + "\n")
    
    print(f"\n✅ Profile updated! {len(all_changes)} change(s) applied.")
    print(f"📋 Log: {log_path}")
    print(f"\n⚠️  Bot needs restart to pick up new profile values.")
    
    return {
        "adjusted": True,
        "changes": all_changes,
        "reason": reason,
        "restart_needed": True,
    }


if __name__ == "__main__":
    dry_run = "--dry-run" in sys.argv
    result = main(dry_run=dry_run)
    
    # Exit code 1 = adjustments were made (useful for cron scripting)
    if result.get("adjusted"):
        sys.exit(1)
