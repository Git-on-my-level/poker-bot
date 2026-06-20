#!/usr/bin/env python3
"""
Cron Output Archiver — appends every cron run's output to dated log files.

Usage (called at start of every cron job):
    python3 scripts/cron_archive.py --job "Playground Monitor" --job-id 3b64c1246af1
    
Then run your normal work. After:
    python3 scripts/cron_archive.py --job "Playground Monitor" --job-id 3b64c1246af1 --output "your output here"

Or use as a context manager / wrapper around shell commands.
Each run gets appended to: .logs/crons/{job_name}/{YYYY-MM-DD}.jsonl

Format per line:
  {"ts": "ISO-8601", "job": "...", "job_id": "...", "output": "...", "alerts": [...]}
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


ARCHIVE_DIR = Path("/workspace/poker-bot/.logs/crons")
MAX_AGE_DAYS = 30  # delete archives older than this


def ensure_dir(job_name: str) -> Path:
    """Create archive directory for a specific job."""
    job_dir = ARCHIVE_DIR / job_name
    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir


def get_today_path(job_name: str) -> Path:
    """Get today's log file path for a job."""
    job_dir = ensure_dir(job_name)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return job_dir / f"{today}.jsonl"


def append_entry(job_name: str, job_id: str, output: str = "", 
                 alerts: list | None = None,
                 metrics: dict | None = None) -> Path:
    """Append one cron run entry to today's log file."""
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "job": job_name,
        "job_id": job_id,
        "output": output[:10000] if output else "",  # truncate huge outputs
        "alerts": alerts or [],
        "metrics": metrics or {},
        "output_len": len(output) if output else 0,
    }
    
    path = get_today_path(job_name)
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    
    return path


def cleanup_old_archives():
    """Delete archive files older than MAX_AGE_DAYS."""
    if not ARCHIVE_DIR.exists():
        return
    
    now = datetime.now(timezone.utc)
    deleted = 0
    
    for job_dir in ARCHIVE_DIR.iterdir():
        if not job_dir.is_dir():
            continue
        for f in job_dir.glob("*.jsonl"):
            age_days = (now - datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc)).days
            if age_days > MAX_AGE_DAYS:
                f.unlink()
                deleted += 1
    
    if deleted > 0:
        print(f"[archive] Cleaned up {deleted} old archive files (> {MAX_AGE_DAYS} days)")


def read_recent(job_name: str, last_n: int = 10) -> list:
    """Read the N most recent entries for a job."""
    entries = []
    # Check today and yesterday
    for day_offset in range(3):
        date = (datetime.now(timezone.utc).__class__(
            datetime.now(timezone.utc).year, 
            datetime.now(timezone.utc).month, 
            datetime.now(timezone.utc).day
        ).__sub__(__import__('datetime').timedelta(days=day_offset))
             .strftime("%Y-%m-%d") if False else 
             (datetime.now(timezone.utc) - __import__('datetime').timedelta(days=day_offset))
             .strftime("%Y-%m-%d"))
        path = ARCHIVE_DIR / job_name / f"{date}.jsonl"
        if path.exists():
            for line in path.read_text().strip().split("\n"):
                if line.strip():
                    try:
                        entries.append(json.loads(line))
                    except (json.JSONDecodeError, ValueError):
                        pass
    
    return entries[-last_n:]


def main():
    parser = argparse.ArgumentParser(description="Cron output archiver")
    parser.add_argument("--job", required=True, help="Job name")
    parser.add_argument("--job-id", default=None, help="Cron job ID")
    parser.add_argument("--output", default=None, help="Output text to archive")
    parser.add_argument("--alerts", nargs="*", default=None, help="Alert strings from this run")
    parser.add_argument("--metrics", default=None, help="JSON string of metrics dict")
    parser.add_argument("--cleanup-only", action="store_true", help="Just clean up old files")
    parser.add_argument("--recent", type=int, default=0, help="Show recent N entries and exit")
    
    args = parser.parse_args()
    
    if args.cleanup_only:
        cleanup_old_archives()
        return
    
    if args.recent > 0:
        entries = read_recent(args.job, args.recent)
        print(f"=== Recent {args.recent} runs for '{args.job}' ===\n")
        for e in entries:
            alert_str = f" [{len(e.get('alerts', []))} alerts]" if e.get('alerts') else ""
            preview = (e.get('output', '') or '')[:200].replace('\n', ' ')
            print(f"  {e['ts'][:19]}{alert_str}: {preview}")
        return
    
    if args.output is not None:
        metrics = json.loads(args.metrics) if args.metrics else None
        path = append_entry(
            args.job, args.job_id, args.output,
            alerts=args.alerts, metrics=metrics,
        )
        print(f"[archive] Logged to {path.relative_to(Path('/workspace/poker-bot'))}")
    else:
        # No output mode — just confirm ready
        ensure_dir(args.job)
        print(f"[archive] Ready: {get_today_path(args.job).relative_to(Path('/workspace/poker-bot'))}")


if __name__ == "__main__":
    main()
