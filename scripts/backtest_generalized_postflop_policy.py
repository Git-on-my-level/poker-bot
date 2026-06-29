#!/usr/bin/env python3
"""Backtest generalized postflop policy variants against local hand logs.

This is an action/risk-exposure replay, not a full counterfactual poker simulator:
we replay logged decision states through decide_postflop under several policy
thresholds and compare action distribution plus observed risk exposure that would
shift from aggressive/calling actions into check/fold.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.postflop import decide_postflop  # noqa: E402
from src.strategy_profile import StrategyProfile  # noqa: E402
from scripts.risk_trend_metrics import (  # noqa: E402
    big_loss_small_win_metric,
    medium_pot_bet_fold_bleed_metric,
    stack_deltas,
)


def load_production_profile(profile_path: str) -> StrategyProfile:
    """Load the production profile for replay, failing loud if it is not PVP.

    The backtest's production_profile variant is only useful as a control when it
    mirrors the live PVP config.  StrategyProfile intentionally falls back to
    built-in defaults for generic callers, but that fallback would make this
    replay misleading: defaults are v1/non-PVP, so the PVP branches being tested
    would be disabled.  Treat missing/non-PVP profiles as backtest setup errors.
    """
    path = Path(profile_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Production profile not found: {path}. "
            "Refusing to backtest against StrategyProfile defaults."
        )
    profile = StrategyProfile.load(path=str(path))
    version = str(getattr(profile, "version", "") or "").lower()
    pvp_mode = bool(getattr(profile, "pvp_mode", False) or profile.get("pvp_mode", False))
    if not pvp_mode and "pvp" not in version:
        raise ValueError(
            f"Profile {path} is not a PVP profile (version={getattr(profile, 'version', None)!r}, "
            f"pvp_mode={profile.get('pvp_mode', None)!r}). Refusing misleading replay."
        )
    required_paths = [
        "postflop.realization.air_no_draw_flop_cushion",
        "postflop.realization.weak_no_draw_cushion",
        "postflop.thin_value.disable_weak_on_paired_river",
    ]
    missing = [key for key in required_paths if profile.get(key, None) is None]
    if missing:
        raise ValueError(f"Profile {path} missing generalized policy config paths: {missing}")
    return profile


@dataclass(frozen=True)
class Variant:
    name: str
    air_cushion: Optional[float] = None
    weak_cushion: Optional[float] = None
    paired_river_weak_thin_value: Optional[bool] = None


VARIANTS = [
    # Exact production profile control. If this diverges from generalized_default
    # unexpectedly, profile defaults or replay wiring are suspect.
    Variant("production_profile"),
    Variant("no_realization_cushion", 0.00, 0.00, False),
    Variant("generalized_default", 0.08, 0.12, False),
    Variant("tighter_realization", 0.10, 0.15, False),
    Variant("allow_paired_weak_thin_value", 0.08, 0.12, True),
]


class ProfileVariant:
    def __init__(self, base: Any, variant: Variant):
        self._base = base
        self._variant = variant
        self.version = getattr(base, "version", "pvp-generalized-backtest")
        self.pvp_mode = getattr(base, "pvp_mode", True)

    def get(self, path: str, default=None):
        if path == "postflop.realization.air_no_draw_flop_cushion" and self._variant.air_cushion is not None:
            return self._variant.air_cushion
        if path == "postflop.realization.weak_no_draw_cushion" and self._variant.weak_cushion is not None:
            return self._variant.weak_cushion
        if path == "postflop.realization.multiway_weak_extra_cushion" and self._variant.weak_cushion is not None:
            return 0.0
        if path == "postflop.thin_value.disable_weak_on_paired_river" and self._variant.paired_river_weak_thin_value is not None:
            return not self._variant.paired_river_weak_thin_value
        if hasattr(self._base, "get"):
            return self._base.get(path, default)
        return default

    def __getattr__(self, name: str):
        return getattr(self._base, name)


def load_rows(log_dir: Path, max_files: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    files = sorted(log_dir.glob("run_*.jsonl"), reverse=True)[:max_files]
    for path in files:
        with path.open() as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("street") in {"flop", "turn", "river"} and len(row.get("hole_cards") or []) == 2 and len(row.get("board") or []) >= 3:
                    row.setdefault("_source", f"{path.name}:{line_no}")
                    row.setdefault("_source_file", path.name)
                    rows.append(row)
    return rows


def normalized_action(action: Any) -> str:
    return str(action or "unknown").lower().replace("-", "_")


def _row_yyyymmdd(row: Dict[str, Any]) -> str:
    ts = str(row.get("timestamp") or row.get("ts") or row.get("created_at") or "")
    digits = "".join(ch for ch in ts[:10] if ch.isdigit())
    if len(digits) >= 8:
        return digits[:8]
    source_file = str(row.get("_source_file") or "")
    if source_file.startswith("run_"):
        return "".join(ch for ch in source_file[4:12] if ch.isdigit())
    return ""


def filter_rows_since(rows: Iterable[Dict[str, Any]], since_yyyymmdd: str | None) -> List[Dict[str, Any]]:
    if not since_yyyymmdd:
        return list(rows)
    cutoff = "".join(ch for ch in str(since_yyyymmdd) if ch.isdigit())[:8]
    if len(cutoff) != 8:
        raise ValueError("--risk-metrics-since must be YYYYMMDD or YYYY-MM-DD")
    return [row for row in rows if _row_yyyymmdd(row) >= cutoff]


def derived_allowed_actions(row: Dict[str, Any]) -> List[str]:
    logged = row.get("allowed_actions")
    if isinstance(logged, list) and logged:
        return [normalized_action(a) for a in logged]
    if float(row.get("to_call") or 0) > 0:
        return ["fold", "call", "raise", "all_in"]
    return ["check", "bet", "raise", "all_in"]


def table_state(row: Dict[str, Any], allowed_mode: str = "permissive") -> Dict[str, Any]:
    to_call = float(row.get("to_call") or 0)
    stack = float(row.get("my_stack") or 1000)
    if allowed_mode == "derived":
        allowed_actions = derived_allowed_actions(row)
    else:
        allowed_actions = ["fold", "check", "call", "raise", "bet", "all_in"]
    return {
        "hole_cards": row.get("hole_cards") or [],
        "board": row.get("board") or [],
        "pot": float(row.get("pot") or 0),
        "current_bet": to_call,
        "to_call": to_call,
        "my_stack": stack,
        "position": row.get("position") or "MP",
        "num_players": int(row.get("num_players") or 2),
        "street": row.get("street") or "flop",
        "allowed_actions": allowed_actions,
        # Prefer explicit log field when available. Older logs omit it, so the
        # string fallback is labelled by the report as replay uncertainty.
        "is_preflop_raiser": bool(row.get("is_preflop_raiser")) if "is_preflop_raiser" in row else ("open" in str(row.get("reasoning") or "").lower() or "pfr" in str(row.get("reasoning") or "").lower()),
        "bb": 10,
        "min_raise": max(20, int(to_call * 2) if to_call else 20),
        "max_raise": int(stack),
        "opponents_aggressive": to_call > 0,
    }


def risk_exposure(row: Dict[str, Any]) -> float:
    action = normalized_action(row.get("action_taken"))
    if action == "call":
        return float(row.get("to_call") or row.get("amount") or 0)
    if action in {"raise", "bet", "all_in"}:
        return float(row.get("amount") or 0)
    return 0.0


def is_passive(action: str) -> bool:
    return normalized_action(action) in {"fold", "check"}


def action_overlap(a: Dict[str, int], b: Dict[str, int]) -> float:
    keys = set(a) | set(b)
    total = sum(max(a.get(k, 0), b.get(k, 0)) for k in keys)
    if total <= 0:
        return 1.0
    return sum(min(a.get(k, 0), b.get(k, 0)) for k in keys) / total


def run_variant(rows: Iterable[Dict[str, Any]], profile: Any, allowed_mode: str) -> Dict[str, Any]:
    actions = Counter()
    flips = []
    errors = []
    protected_exposure = 0.0
    reopened_risk = 0.0
    concept_hits = Counter()
    illegal_observed = 0
    explicit_pfr_rows = 0
    for idx, row in enumerate(rows):
        old = normalized_action(row.get("action_taken"))
        if "is_preflop_raiser" in row:
            explicit_pfr_rows += 1
        if old not in derived_allowed_actions(row):
            illegal_observed += 1
        random.seed(1000 + idx)
        try:
            d = decide_postflop(table_state(row, allowed_mode=allowed_mode), deadline_ms=5000, profile=profile)
            new = normalized_action(d.action)
            reason = str(getattr(d, "reasoning", "") or "")
        except Exception as e:  # keep backtest running; report errors
            new = "ERROR"
            reason = repr(e)[:120]
            errors.append({"idx": idx, "table_id": row.get("table_id"), "err": reason})
        actions[new] += 1
        if "realization cushion" in reason:
            concept_hits["realization_cushion"] += 1
        if "showdown value" in reason.lower():
            concept_hits["showdown_value"] += 1
        if is_passive(new) and not is_passive(old):
            protected_exposure += risk_exposure(row)
        if not is_passive(new) and is_passive(old):
            reopened_risk += max(float(row.get("to_call") or 0), float(row.get("amount") or 0))
        if new != old:
            flips.append({
                "street": row.get("street"),
                "old": old,
                "new": new,
                "risk": risk_exposure(row),
                "cards": " ".join(row.get("hole_cards") or []),
                "board": " ".join(row.get("board") or []),
                "rel": row.get("relative_strength"),
                "eq": row.get("hand_equity"),
                "reason_old": str(row.get("reasoning") or "")[:100],
                "reason_new": reason[:140],
                "table_id": row.get("table_id"),
            })
    return {
        "actions": dict(actions),
        "flips": flips,
        "errors": errors,
        "protected_exposure": protected_exposure,
        "reopened_risk": reopened_risk,
        "concept_hits": dict(concept_hits),
        "illegal_observed_action_count": illegal_observed,
        "explicit_is_preflop_raiser_rows": explicit_pfr_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand-log-dir", default=str(ROOT / "hand_logs"))
    ap.add_argument("--max-files", type=int, default=3)
    ap.add_argument("--profile", default=str(ROOT / "strategy_profile_pvp_v4.yaml"))
    ap.add_argument("--outdir", default=str(ROOT / "reports"))
    ap.add_argument("--allowed-mode", choices=["permissive", "derived", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0, help="optional max postflop rows to replay for fast smoke/backtests")
    ap.add_argument("--risk-metrics-since", default="", help="gate observed risk metrics only on rows dated YYYYMMDD/YYYY-MM-DD or later; replay still uses selected rows")
    ap.add_argument("--fail-on-risk-metrics", action="store_true", help="exit non-zero if observed replay logs show win-small/lose-big or medium-pot bet-fold bleed")
    args = ap.parse_args()

    rows = load_rows(Path(args.hand_log_dir), args.max_files)
    if args.limit and args.limit > 0:
        # load_rows reads newest log files first; keep the newest rows for bounded
        # go-live gates rather than accidentally sampling stale historical tails.
        rows = rows[:args.limit]
    base = load_production_profile(args.profile)
    risk_rows = filter_rows_since(rows, args.risk_metrics_since or None)
    observed_actions = Counter(normalized_action(r.get("action_taken")) for r in rows)
    risk_metrics = {
        "scope": {
            "since": args.risk_metrics_since or None,
            "rows": len(risk_rows),
            "note": "Risk metrics are observed-action log metrics; replay rows may be broader than risk scope.",
        },
        "big_loss_small_win": big_loss_small_win_metric(stack_deltas(risk_rows)).to_dict(),
        "medium_pot_bet_fold_bleed": medium_pot_bet_fold_bleed_metric(risk_rows).to_dict(),
    }
    modes = ["permissive", "derived"] if args.allowed_mode == "both" else [args.allowed_mode]
    results = {}
    for mode in modes:
        results[mode] = {}
        for variant in VARIANTS:
            results[mode][variant.name] = run_variant(rows, ProfileVariant(base, variant), allowed_mode=mode)

    sanity = {}
    for mode, mode_results in results.items():
        prod = mode_results.get("production_profile", {}).get("actions", {})
        default = mode_results.get("generalized_default", {}).get("actions", {})
        sanity[mode] = {
            "production_vs_generalized_default_action_overlap": action_overlap(prod, default),
            "production_vs_observed_action_overlap": action_overlap(prod, dict(observed_actions)),
            "note": "Observed overlap is diagnostic only; replay is not a full counterfactual simulator.",
        }

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = outdir / f"generalized_postflop_policy_{ts}.json"
    md_path = outdir / f"generalized_postflop_policy_{ts}.md"

    payload = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "rows": len(rows),
        "observed_actions": dict(observed_actions),
        "allowed_modes": modes,
        "sanity": sanity,
        "risk_metrics": risk_metrics,
        "variants": results,
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str))

    lines = [
        "# Generalized Postflop Policy Backtest",
        "",
        f"Generated: {payload['generated']}",
        f"Postflop rows replayed: {len(rows)}",
        "",
        "> Action/risk-exposure replay only; not a counterfactual poker simulator.",
        "",
        "## Sanity checks",
        "",
        "| Allowed mode | Production vs generalized overlap | Production vs observed overlap |",
        "|---|---:|---:|",
    ]
    for mode, s in sanity.items():
        lines.append(f"| {mode} | {s['production_vs_generalized_default_action_overlap']:.3f} | {s['production_vs_observed_action_overlap']:.3f} |")
    lines += [
        "",
        "## Observed risk metrics",
        "",
        f"- Scope: `{risk_metrics['scope']}`",
        f"- Big-loss/small-win ratio: `{risk_metrics['big_loss_small_win']}`",
        f"- Medium-pot bet-fold bleed: `{risk_metrics['medium_pot_bet_fold_bleed']}`",
        "",
        "### Medium-pot bet-fold bleed examples",
        "",
    ]
    for ex in risk_metrics["medium_pot_bet_fold_bleed"].get("examples", [])[:12]:
        lines.append(
            f"- {ex.get('first_source') or '?'} → {ex.get('fold_source') or '?'} "
            f"exposure={ex.get('exposure')} {ex.get('put_street')} {ex.get('hole_cards')} "
            f"on {ex.get('board')}: {ex.get('put_action')} {ex.get('put_amount')} "
            f"rel={ex.get('put_relative_strength')} eq={ex.get('put_equity')} → fold "
            f"rel={ex.get('fold_relative_strength')} eq={ex.get('fold_equity')}"
        )
    if not risk_metrics["medium_pot_bet_fold_bleed"].get("examples"):
        lines.append("- None in risk scope.")
    lines += [
        "",
        "## Variant results", "", "| Mode | Variant | Actions | Flips | Protected exposure | Reopened risk | Concept hits | Illegal observed | Errors |", "|---|---|---|---:|---:|---:|---|---:|---:|"
    ]
    for mode, mode_results in results.items():
        for name, res in mode_results.items():
            lines.append(
                f"| {mode} | {name} | `{res['actions']}` | {len(res['flips'])} | "
                f"{res['protected_exposure']:.0f} | {res['reopened_risk']:.0f} | "
                f"`{res['concept_hits']}` | {res['illegal_observed_action_count']} | {len(res['errors'])} |"
            )
    lines += ["", "## Sample flips vs observed live action", ""]
    for mode, mode_results in results.items():
        for name, res in mode_results.items():
            lines.append(f"### {mode} / {name}")
            for f in res["flips"][:12]:
                lines.append(
                    f"- {f['street']} {f['cards']} on {f['board']}: {f['old']} → {f['new']} "
                    f"risk={f['risk']:.0f} rel={f['rel']} eq={f['eq']} reason={f['reason_new']}"
                )
            if not res["flips"]:
                lines.append("- No action flips vs observed logs.")
            lines.append("")
    md_path.write_text("\n".join(lines))
    print(json.dumps({
        "rows": len(rows),
        "json": str(json_path),
        "md": str(md_path),
        "sanity": sanity,
        "risk_metrics": risk_metrics,
        "variants": {
            mode: {
                k: {
                    "flips": len(v["flips"]),
                    "protected_exposure": v["protected_exposure"],
                    "reopened_risk": v["reopened_risk"],
                    "illegal_observed": v["illegal_observed_action_count"],
                    "errors": len(v["errors"]),
                }
                for k, v in mode_results.items()
            }
            for mode, mode_results in results.items()
        },
    }, indent=2))
    if args.fail_on_risk_metrics and (
        risk_metrics["big_loss_small_win"].get("failed")
        or risk_metrics["medium_pot_bet_fold_bleed"].get("failed")
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
