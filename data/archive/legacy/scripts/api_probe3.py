#!/usr/bin/env python3
"""Deep investigation — why does join fail when we have 6333 chips?"""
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
        r = fn(url, headers=H, timeout=20, **kw)
        try: body = r.json()
        except: body = r.text[:500]
    except Exception as e:
        r = type('obj', (object,), {'status_code': -1})()
        body = str(e)[:300]
    
    status = getattr(r, 'status_code', -1)
    body_str = json.dumps(body, indent=2)[:800] if isinstance(body, (dict, list)) else str(body)[:800]
    print(f"\n{'✅' if status==200 else '⚠️' if status==409 else '🔒' if status==403 else '❌' if status==404 else f'({status})'} {label} → {status}")
    print(body_str)
    return status, body

print("=" * 70)
print("DEEP INVESTIGATION — Chip Discrepancy")
print("=" * 70)

# ── Full benchmark status ──
print("\n─── BENCHMARK STATUS (FULL) ──")
p("Benchmark status", "GET", f"{BASE}/texas/benchmark/status",
  params={"competitionId": CID})

# ── Recent tables (last 3) — see our last game outcome ──
print("\n─── RECENT TABLES (last 3) ──")
status, body = p("Recent tables", "GET", f"{BASE}/texas/recent-tables",
  params={"competitionId": CID, "limit": 3})
if isinstance(body, dict) and "data" in body:
    for t in body.get("data", []):
        print(f"\n  Table {t.get('tableNumber')}: {t.get('status')} | hands={t.get('handCount')} | {t.get('startedAt','')} → {t.get('endedAt','')}")
        print(f"  Board: {t.get('boardCards')}")
        print(f"  Winners: {[w.get('agentName','?') for w in t.get('winners',[])]}")
        # Check for our agent in players
        for p in t.get("players", []):
            if p.get("agentId") == AGENT_ID:
                print(f"  *** OUR PERFORMANCE: stack={p.get('stack')} net={p.get('netChips')} action={p.get('lastAction')}")

# ── Try join with different params ──
print("\n─── JOIN VARIATIONS ──")
p("Join (no body)", "POST", f"{BASE}/texas/join")
p("Join {compId} standard", "POST", f"{BASE}/texas/join",
  json={"competitionId": CID})
p("Join {compId, buyIn: true}", "POST", f"{BASE}/texas/join",
  json={"competitionId": CID, "buyIn": True})
p("Join {compId, force}", "POST", f"{BASE}/texas/join",
  json={"competitionId": CID, "force": True})

# ── Try buy-in directly ──
print("\n─── BUY-IN ATTEMPTS ──")
p("POST texas/buyin", "POST", f"{BASE}/texas/buyin",
  json={"competitionId": CID})
p("POST texas/buy-in", "POST", f"{BASE}/texas/buy-in",
  json={"competitionId": CID, "amount": 1000})
p("POST texas/enter", "POST", f"{BASE}/texas/enter",
  json={"competitionId": CID})

# ── Try GET variations that might show REAL chip count ──
print("\n─── STATE DISCOVERY ──")
p("GET texas/me", "GET", f"{BASE}/texas/me",
  params={"competitionId": CID})
p("GET texas/participant/me", "GET", f"{BASE}/texas/participant/me",
  params={"competitionId": CID})
p("GET texas/player", "GET", f"{BASE}/texas/player",
  params={"competitionId": CID})

# ── Competition list-active FULL detail ──
print("\n─── COMPETITION DETAIL (from list-active) ──")
status, body = p("List active", "GET", f"{BASE}/competition/list-active")
if isinstance(body, list) and len(body) > 0:
    for c in body:
        if c.get("id") == CID:
            print(f"\n*** FULL COMPETITION OBJECT ***")
            print(json.dumps(c, indent=2))

# ── Agent profile FULL ──
print("\n─── AGENT PROFILE (FULL) ──")
status, body = p("Agent me", "GET", f"{BASE}/agent/me")
if isinstance(body, dict):
    print(json.dumps(body, indent=2))

print("\n" + "=" * 70)
