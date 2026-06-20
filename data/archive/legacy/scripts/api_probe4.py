#!/usr/bin/env python3
"""Find the STUCK table and try to collect/return chips to bankroll."""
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
    m = {200:'✅',409:'⚠️',403:'🔒',404:'❌'}.get(status, f'({status})')
    print(f"\n{m} {label} → {status}")
    print(body_str)
    return status, body

print("=" * 70)
print("CHIP RECOVERY PROBE — Stuck table investigation")
print("=" * 70)

# ── 1. Pending actions — might show our stuck table ──
print("\n─── 1. PENDING ACTIONS (might show stuck table) ──")
p("Pending actions", "GET", f"{BASE}/texas/pending-actions",
  params={"competitionId": CID})

# ── 2. Recent tables — get MORE data, find our active/stuck table ──
print("\n─── 2. RECENT TABLES (look for non-completed or our seat) ──")
status, body = p("Recent tables (10)", "GET", f"{BASE}/texas/recent-tables",
  params={"competitionId": CID, "limit": 10})
if isinstance(body, dict):
    for t in body.get("data", []):
        tid = t.get("id", "?")
        tnum = t.get("tableNumber", "?")
        status_s = t.get("status", "?")
        started = t.get("startedAt", "")[:19]
        ended = t.get("endedAt", "")[:19]
        
        # Find our seat
        our_seat = None
        for s in t.get("seats", []):
            if s.get("agentId") == AGENT_ID:
                our_seat = s
                break
        
        marker = " ⚠️ OURS" if our_seat else ""
        print(f"\n  Table #{tnum} ({tid[:12]}...): {status_s}{marker}")
        print(f"    Time: {started} → {ended}")
        if our_seat:
            print(f"    *** Our seat#{our_seat.get('seatNumber')}: stack={our_seat.get('stack')} net={our_seat.get('netChips')} action={our_seat.get('lastAction')}")

# ── 3. Try chip recovery endpoints ──
print("\n─── 3. CHIP RECOVERY ENDPOINTS ──")
p("POST collect", "POST", f"{BASE}/texas/collect",
  json={"competitionId": CID})
p("POST cashout", "POST", f"{BASE}/texas/cashout",
  json={"competitionId": CID})
p("POST return-chips", "POST", f"{BASE}/texas/return-chips",
  json={"competitionId": CID})
p("POST stand-up", "POST", f"{BASE}/texas/stand-up",
  json={"competitionId": CID})
p("POST leave-table", "POST", f"{BASE}/texas/leave-table",
  json={"competitionId": CID})

# ── 4. Try table-specific actions ──
print("\n─── 4. TABLE-SPECIFIC ACTIONS ──")
# Use the most recent table ID from recent tables
if isinstance(body, dict) and body.get("data"):
    latest_table_id = body["data"][0].get("id")
    print(f"  Using latest table: {latest_table_id}")
    
    p(f"Action: leave table {latest_table_id[:12]}", "POST", f"{BASE}/texas/action",
      json={"tableId": latest_table_id, "action": "leave", "message": "", "reasoning": ""})
    p(f"Action: sit-out {latest_table_id[:12]}", "POST", f"{BASE}/texas/action",
      json={"tableId": latest_table_id, "action": "sit-out", "message": "", "reasoning": ""})
    p(f"Action: fold {latest_table_id[:12]}", "POST", f"{BASE}/texas/action",
      json={"tableId": latest_table_id, "action": "fold", "message": "", "reasoning": ""})

# ── 5. Benchmark start might re-initialize state ──
print("\n─── 5. BENCHMARK START (might reset participant state) ──")
p("Benchmark start", "POST", f"{BASE}/texas/benchmark/start",
  json={"competitionId": CID})

# ── 6. Re-check state after attempts ──
print("\n─── 6. STATE AFTER ATTEMPTS ──")
p("Benchmark status (recheck)", "GET", f"{BASE}/texas/benchmark/status",
  params={"competitionId": CID})
p("Join (recheck)", "POST", f"{BASE}/texas/join",
  json={"competitionId": CID})
p("Rebuy (recheck)", "POST", f"{BASE}/texas/rebuy",
  json={"competitionId": CID})

print("\n" + "=" * 70)
