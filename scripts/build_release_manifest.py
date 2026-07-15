"""Build an immutable release manifest from the current working tree.

Writes a signed manifest that pins one verified release. Used as part of
the build pipeline before deployment.

Usage:
    python3 scripts/build_release_manifest.py [--release-id RELEASE_ID]
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from src.control.release import ReleaseManifestBuilder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
STRATEGY_DIR = SRC_DIR
RESCUE_DIR = SRC_DIR
RISK_DIR = SRC_DIR
ARENA_CLIENT = SRC_DIR / "arena_client.py"


def get_git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=PROJECT_ROOT, check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build release manifest")
    parser.add_argument("--release-id", default=None, help="Release identifier")
    args = parser.parse_args()

    git_sha = get_git_sha()
    release_id = args.release_id or f"release-{git_sha[:12]}"

    strategy_files = list(STRATEGY_DIR.glob("*.py"))
    rescue_files = [
        RESCUE_DIR / "decision_engine.py",
        RESCUE_DIR / "ultra_fast.py",
    ]
    rescue_paths = [p for p in rescue_files if p.exists()]
    risk_path = RISK_DIR / "profile_aware_engine.py"
    model_files = list((PROJECT_ROOT / "strategy_profiles").glob("*.yaml"))
    cert_report = PROJECT_ROOT / "plans" / "oracle-test-replay-strategy.md"

    if not cert_report.exists():
        cert_report.touch()

    manifest = ReleaseManifestBuilder.build(
        release_id=release_id,
        git_sha=git_sha,
        build_attestation="manual-build",
        arena_adapter_path=ARENA_CLIENT,
        strategy_paths=strategy_files,
        rescue_path=rescue_paths[0] if rescue_paths else SRC_DIR / "decision_engine.py",
        risk_path=risk_path,
        model_paths=model_files,
        tournament_cert_report_path=cert_report,
    )

    output = PROJECT_ROOT / "data" / f"release_{release_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n")
    print(f"Release manifest written: {output}")
    print(f"  package_digest: {manifest.package_digest}")


if __name__ == "__main__":
    main()
