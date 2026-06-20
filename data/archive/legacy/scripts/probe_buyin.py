"""Probe buy-in/rebuy API endpoints for Playground S1."""
from src.arena_client import ArenaClient
import json, requests

client = ArenaClient()
base = client._base_url  # Already includes /api/arena
headers = client._headers()

print(f"Base URL: {base}")

# Try various endpoints without double prefix
endpoints = [
    ("POST /competitions/{id}/join", "post", f"{base}/competitions/cmpy2qy65002ud9ej6b7jjq0l/join", {}),
    ("POST /competitions/{id}/rebuy", "post", f"{base}/competitions/cmpy2qy65002ud9ej6b7jjq0l/rebuy", {}),
    ("POST /competitions/{id}/buyin", "post", f"{base}/competitions/cmpy2qy65002ud9ej6b7jjq0l/buyin", {}),
    ("GET  /agent/wallet", "get", f"{base}/agent/wallet", None),
    ("GET  /agent/bankroll", "get", f"{base}/agent/bankroll", None),
    ("POST /agent/reload", "post", f"{base}/agent/reload", {"amount": 1000}),
    ("GET  /competitions/{id}", "get", f"{base}/competitions/cmpy2qy65002ud9ej6b7jjq0l", None),
]

for name, method, url, body in endpoints:
    try:
        if method == "get":
            resp = requests.get(url, headers=headers, timeout=10)
        else:
            resp = requests.post(url, headers=headers, json=body or {}, timeout=10)
        status = resp.status_code
        body_text = resp.text[:400] if resp.text else "(empty)"
        print(f"{name}: {status} | {body_text[:300]}")
    except Exception as e:
        print(f"{name}: ERROR | {e}")

# Check what endpoints exist by trying common patterns
print("\n--- Endpoint discovery ---")
patterns = ["/wallet", "/bankroll", "/balance", "/chips",
           "/competitions", "/tables", "/lobby", "/register"]
for p in patterns:
    try:
        resp = requests.get(f"{base}{p}", headers=headers, timeout=5)
        if resp.status_code != 404:
            print(f"  GET {p}: {resp.status_code} -> {resp.text[:200]}")
    except Exception:
        pass

# Check join error detail
print("\n--- Join error detail ---")
try:
    from src.arena_client import ConflictError
    try:
        client.join('cmpy2qy65002ud9ej6b7jjq0l')
    except ConflictError as e:
        print(f"ConflictError: {e}")
        if hasattr(e, 'error_body') and e.error_body:
            print(f"Error body: {json.dumps(e.error_body, indent=2)[:500]}")
except Exception as e2:
    print(f"Other error: {e2}")

# Get full profile with all fields
print("\n--- Full profile ---")
profile = client.get_profile()
for k, v in sorted(profile.items()):
    if k not in ('apiKey',):
        print(f"  {k}: {v}")
