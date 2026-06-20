"""Check available data sources for post-bust analysis."""
from src.arena_client import ArenaClient
import json

client = ArenaClient()

print("=== AGENT STATS ===")
try:
    stats = client.agent_stats("cmpy2qy65002ud9ej6b7jjq0l", "cmpyi2zsg1axradsnp4qqea61")
    print(json.dumps(stats, indent=2)[:1000])
except Exception as e:
    print(f"Error: {e}")

print("\n=== PENDING ACTIONS ===")
try:
    pa = client.pending_actions("cmpy2qy65002ud9ej6b7jjq0l")
    print(json.dumps(pa, indent=2)[:500])
except Exception as e:
    print(f"Error: {e}")

print("\n=== RECENT TABLES ===")
try:
    rt = client.recent_tables("cmpy2qy65002ud9ej6b7jjq0l", limit=5)
    print(json.dumps(rt, indent=2)[:500])
except Exception as e:
    print(f"Error: {e}")

print("\n=== PROFILE (LEADERBOARD) ===")
try:
    prof = client.get_profile()
    lb = prof.get("leaderboard", {})
    print(json.dumps(lb, indent=2)[:500])
except Exception as e:
    print(f"Error: {e}")
