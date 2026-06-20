#!/usr/bin/env python3
"""Auto-start the poker bot when the API server recovers."""
import requests, sys

try:
    resp = requests.get("https://arena.dev.fun/api/arena/competition/list-active", timeout=10)
    if resp.status_code == 200:
        print("API is up! Starting bot...")
        sys.exit(0)
    else:
        print(f"API returned {resp.status_code}, still down")
        sys.exit(1)
except Exception as e:
    print(f"API unreachable: {e}")
    sys.exit(1)
