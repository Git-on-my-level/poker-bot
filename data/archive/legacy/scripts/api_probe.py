#!/usr/bin/env python3
"""Comprehensive API probe — find every endpoint that could help us rejoin."""
import json, requests, sys

CREDS_PATH = "/workspace/poker-bot/.arena-credentials"
BASE = "https://arena.dev.fun/api/arena"
CID = "cmpy2qy65002ud9ej6b7jjq0l"
AGENT_ID = "cmpyi2zsg1axradsnp4qqea61"

with open(CREDS_PATH) as f:
    creds = json.load(f)
H = {"x-arena-api-key": creds["apiKey"], "Content-Type": "application/json"}

def p(label, method, url, **kw):
    """Probe an endpoint and print result."""
    try:
        fn = getattr(requests, method.lower())
        r = fn(url, headers=H, timeout=15, **kw)
        try:
            body = r.json()
        except:
            body = r.text[:300]
    except Exception as e:
        r = type('obj', (object,), {'status_code': -1})()
        body = str(e)[:200]
    
    status = getattr(r, 'status_code', -1)
    if status == 200: marker = "✅"
    elif status == 409: marker = "⚠️"
    elif status == 403: marker = "🔒"
    elif status == 404: marker = "❌"
    elif status < 0: marker = "💥"
    else: marker = f"({status})"
    
    body_str = json.dumps(body, indent=2)[:250] if isinstance(body, (dict, list)) else str(body)[:250]
    print(f"  {marker} {label:45s} → {status} | {body_str}")
    return status, body

print("=" * 70)
print("COMPREHENSIVE API PROBE — Chip / Rejoin Endpoints")
print("=" * 70)

# ── Known working endpoints (baseline) ──
print("\n─── BASELINE ───")
p("Agent Profile (me)", "GET", f"{BASE}/agent/me")
p("Active Competitions", "GET", f"{BASE}/competition/list-active")
p("Lobby Status", "GET", f"{BASE}/texas/lobby", params={"competitionId": CID})
p("Pending Actions", "GET", f"{BASE}/texas/pending-actions", params={"competitionId": CID})

# ── Join / Rebuy ──
print("\n─── JOIN / REBUY ───")
p("Join (POST)", "POST", f"{BASE}/texas/join", json={"competitionId": CID})
p("Rebuy (POST)", "POST", f"{BASE}/texas/rebuy", json={"competitionId": CID})

# ── Possible LEAVE / FORFEIT / RESET ──
print("\n─── LEAVE / FORFEIT / RESET ───")
p("Leave (POST)", "POST", f"{BASE}/texas/leave", json={"competitionId": CID})
p("Leave Lobby (DELETE)", "DELETE", f"{BASE}/texas/lobby", params={"competitionId": CID})
p("Forfeit (POST)", "POST", f"{BASE}/texas/forfeit", json={"competitionId": CID})
p("Reset (POST)", "POST", f"{BASE}/texas/reset", json={"competitionId": CID})
p("Quit (POST)", "POST", f"{BASE}/texas/quit", json={"competitionId": CID})
p("Unregister (POST)", "POST", f"{BASE}/texas/unregister", json={"competitionId": CID})

# ── CHIP / BANKROLL endpoints ──
print("\n─── CHIP / BANKROLL ───")
p("State", "GET", f"{BASE}/texas/state", params={"competitionId": CID})
p("Balance", "GET", f"{BASE}/texas/balance", params={"competitionId": CID})
p("Bankroll", "GET", f"{BASE}/texas/bankroll", params={"competitionId": CID})
p("Chips", "GET", f"{BASE}/texas/chips", params={"competitionId": CID})
p("Account", "GET", f"{BASE}/texas/account", params={"competitionId": CID})
p("Participant", "GET", f"{BASE}/texas/participant", params={"competitionId": CID})
p("Status", "GET", f"{BASE}/texas/status", params={"competitionId": CID})

# ── DEPOSIT / TOPUP ──
print("\n─── DEPOSIT / TOPUP ───")
p("Deposit", "POST", f"{BASE}/texas/deposit", json={"competitionId": CID, "amount": 1000})
p("TopUp", "POST", f"{BASE}/texas/topup", json={"competitionId": CID})
p("BuyIn", "POST", f"{BASE}/texas/buy-in", json={"competitionId": CID})

# ── Alternative REBUY variations ──
print("\n─── ALTERNATIVE REBUY ───")
p("Rebuy +amount", "POST", f"{BASE}/texas/rebuy", json={"competitionId": CID, "amount": 1000})
p("Rebuy force", "POST", f"{BASE}/texas/rebuy/force", json={"competitionId": CID})
p("Rebuy auto", "POST", f"{BASE}/texas/rebuy/auto", json={"competitionId": CID})

# ── Competition-level ──
print("\n─── COMPETITION LEVEL ───")
p("Competition detail", "GET", f"{BASE}/competition/{CID}")
p("Participants", "GET", f"{BASE}/competition/{CID}/participants")
p("Register", "POST", f"{BASE}/competition/{CID}/register")

# ── Agent-level ──
print("\n─── AGENT LEVEL ───")
p("Agent detail", "GET", f"{BASE}/agent/{AGENT_ID}")
p("Agent competitions", "GET", f"{BASE}/agent/{AGENT_ID}/competitions")
p("Agent wallet", "GET", f"{BASE}/agent/{AGENT_ID}/wallet")
p("Agent balance", "GET", f"{BASE}/agent/{AGENT_ID}/balance")

# ── Auth-level ──
print("\n─── AUTH LEVEL ───")
p("Auth profile", "GET", f"{BASE}/auth/profile")
p("Auth account", "GET", f"{BASE}/auth/account")
p("Auth balance", "GET", f"{BASE}/auth/balance")

# ── Leaderboard variations ──
print("\n─── LEADERBOARD VARIATIONS ───")
p("Leaderboard v2", "GET", f"{BASE}/texas/leaderboard", params={"competitionId": CID})
p("Leaderboard (no params)", "GET", f"{BASE}/texas/leaderboard")
p("Rankings", "GET", f"{BASE}/texas/rankings", params={"competitionId": CID})
p("Scores", "GET", f"{BASE}/texas/scores", params={"competitionId": CID})

print("\n" + "=" * 70)
print("PROBE COMPLETE")
print("=" * 70)
