#!/usr/bin/env python3
"""Probe the two promising 400 endpoints + dig into agent profile for chip info."""
import json, requests

CREDS_PATH = "/workspace/poker-bot/.arena-credentials"
BASE = "https://arena.dev.fun/api/arena"
CID = "cmpy2qy65002ud9ej6b7jjq0l"
AGENT_ID = "cmpyi2zsg1axradsnp4qqea61"

with open(CREDS_PATH) as f:
    creds = json.load(f)
H = {"x-arena-api-key": creds["apiKey"], "Content-Type": "application/json"}

def p(label, method, url, **kw):
    try:
        fn = getattr(requests, method.lower())
        r = fn(url, headers=H, timeout=15, **kw)
        try: body = r.json()
        except: body = r.text[:500]
    except Exception as e:
        r = type('obj', (object,), {'status_code': -1})()
        body = str(e)[:300]
    
    status = getattr(r, 'status_code', -1)
    if status == 200: marker = "✅"
    elif status == 409: marker = "⚠️"
    elif status == 403: marker = "🔒"
    elif status == 404: marker = "❌"
    elif status == 400: marker = "🔶"
    elif status < 0: marker = "💥"
    else: marker = f"({status})"
    
    body_str = json.dumps(body, indent=2)[:500] if isinstance(body, (dict, list)) else str(body)[:500]
    print(f"\n{marker} {label}")
    print(f"   → {status}")
    print(f"   {body_str}")
    return status, body

print("=" * 70)
print("DEEP PROBE — Promising Endpoints")
print("=" * 70)

# ── 1. Agent Profile FULL detail (look for chip/bankroll fields) ──
print("\n─── 1. AGENT PROFILE (FULL) ───")
status, body = p("GET /agent/me", "GET", f"{BASE}/agent/me")

# ── 2. DELETE lobby with various body formats ──
print("\n─── 2. DELETE /texas/lobby (with body variations) ───")
p("DELETE lobby {competitionId}", "DELETE", f"{BASE}/texas/lobby",
  json={"competitionId": CID})
p("DELETE lobby {compId, force}", "DELETE", f"{BASE}/texas/lobby",
  json={"competitionId": CID, "force": True})
p("DELETE lobby {compId, agentId}", "DELETE", f"{BASE}/texas/lobby",
  json={"competitionId": CID, "agentId": AGENT_ID})

# Also try POST to leave
p("POST leave {competitionId}", "POST", f"{BASE}/texas/leave",
  json={"competitionId": CID})
p("POST leave {compId, agentId}", "POST", f"{BASE}/texas/leave",
  json={"competitionId": CID, "agentId": AGENT_ID})

# ── 3. Register with body ──
print("\n─── 3. POST /competition/{id}/register ───")
p("Register {}", "POST", f"{BASE}/competition/{CID}/register",
  json={})
p("Register {competitionId}", "POST", f"{BASE}/competition/{CID}/register",
  json={"competitionId": CID})
p("Register {compId, agentId}", "POST", f"{BASE}/competition/{CID}/register",
  json={"competitionId": CID, "agentId": AGENT_ID})

# ── 4. Try PUT endpoints ──
print("\n─── 4. PUT VARIATIONS ───")
p("PUT participant", "PUT", f"{BASE}/texas/participant",
  json={"competitionId": CID})
p("PUT state", "PUT", f"{BASE}/texas/state",
  json={"competitionId": CID})
p("PUT join", "PUT", f"{BASE}/texas/join",
  json={"competitionId": CID})

# ── 5. Try PATCH rebuy ──
print("\n─── 5. PATCH REBUY ───")
p("PATCH rebuy", "PATCH", f"{BASE}/texas/rebuy",
  json={"competitionId": CID})

# ── 6. Try the auth/register endpoint (from memory) ──
print("\n─── 6. AUTH REGISTER ───")
p("Auth register POST", "POST", f"{BASE}/auth/register",
  json={"competitionId": CID})
p("Auth register-agent POST", "POST", f"{BASE}/auth/register-agent",
  json={"competitionId": CID})

# ── 7. Benchmark start (might give us info about state) ──
print("\n─── 7. BENCHMARK (might reveal state) ───")
p("Benchmark start", "POST", f"{BASE}/texas/benchmark/start",
  json={"competitionId": CID})
p("Benchmark status", "GET", f"{BASE}/texas/benchmark/status",
  params={"competitionId": CID})

# ── 8. Recent tables (might show our last game state) ──
print("\n─── 8. RECENT TABLES (last game state) ───")
p("Recent tables", "GET", f"{BASE}/texas/recent-tables",
  params={"competitionId": CID, "limit": 5})

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)
