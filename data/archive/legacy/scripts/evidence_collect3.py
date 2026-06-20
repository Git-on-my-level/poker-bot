#!/usr/bin/env python3
"""Evidence round 3: deep dive on recent-tables + wait-and-see + edge cases"""
import json, time, sys
sys.path.insert(0, "/workspace/poker-bot")
from src.arena_client import ArenaClient

c = ArenaClient(credentials_path="/workspace/poker-bot/.arena-credentials")
CID = "cmpy2qy65002ud9ej6b7jjq0l"
BASE = c._base_url
HEADERS = {"x-arena-api-key": json.load(open("/workspace/poker-bot/.arena-credentials"))["apiKey"]}

def status():
    s = c.benchmark_status(CID)
    p = s.get("participant", {})
    return {"bankroll": p.get("bankrollChips", 0), "table": p.get("tableChips", 0), "total": p.get("totalChips", 0)}

def log(label, st):
    print(f"{label}: bankroll={st['bankroll']} table={st['table']} total={st['total']}")
    return st

st0 = status()
log("BASELINE (round 3)", st0)

# === DEEP DIVE: recent-tables full data ===
print("\n=== RECENT TABLES (full dump of last 3 tables) ===")
try:
    r = c._session.get(f"{BASE}/texas/recent-tables", params={"competitionId": CID, "limit": 3}, headers=HEADERS, timeout=15)
    data = r.json()
    print(f"Total tables: {data.get('total')}")
    for t in data.get("data", []):
        print(f"\n--- Table #{t.get('tableNumber')} ({t.get('id')[:16]}...) ---")
        print(f"  Status: {t.get('status')}")
        print(f"  Started: {t.get('startedAt')}")
        print(f"  Ended:   {t.get('endedAt')}")
        # Print ALL keys/values for chip-related stuff
        for k, v in t.items():
            kl = k.lower()
            if any(w in kl for w in ['chip', 'bank', 'pot', 'winn', 'payout', 'balance', 'amount']):
                print(f"  {k}: {v}")
        # Also print seats if available
        seats = t.get("seats", [])
        if seats:
            print(f"  Seats ({len(seats)}):")
            for seat in seats:
                aid = seat.get("agentId", "?")[:12]
                sn = seat.get("seatNumber")
                sc = seat.get("stackChips")
                pc = seat.get("payoutChips")
                st = seat.get("status")
                print(f"    Seat{sn} agent={aid} stack={sc} payout={pc} status={st}")
except Exception as e:
    print(f"Error: {e}")

log("After recent-tables inspect", status())

# === TEST: Can we access a specific table directly? ===
print("\n=== TEST: Access specific completed table ===")
try:
    r = c._session.get(f"{BASE}/texas/recent-tables", params={"competitionId": CID, "limit": 1}, headers=HEADERS, timeout=15)
    tables = r.json().get("data", [])
    if tables:
        tid = tables[0]["id"]
        print(f"Latest table ID: {tid}")
        # Try various endpoints for specific table
        for ep_suffix in ["", "/details", "/result", "/settle", "/collect"]:
            try:
                tr = c._session.get(f"{BASE}/texas/table/{tid}{ep_suffix}", headers=HEADERS, timeout=10)
                print(f"  GET /texas/table/{tid}{ep_suffix}: {tr.status_code} -> {tr.text[:150]}")
            except Exception as e2:
                print(f"  GET /texas/table/{tid}{ep_suffix}: Error: {str(e2)[:100]}")
except Exception as e:
    print(f"Error: {e}")

log("After table access attempts", status())

# === TEST: Wait-and-see — is there a delayed server-side flush? ===
print("\n=== TEST: Wait 60s polling every 5s to see if server auto-flushes ===")
flushed = False
for i in range(12):  # 12 * 5s = 60s
    time.sleep(5)
    st = status()
    if i % 2 == 0:  # log every 10s
        log(f"  t+{(i+1)*5}s", st)
    if st["bankroll"] > 0:
        flushed = True
        print(f"  *** AUTO-FLUSH at t+{(i+1)*5}s! ***")
        break

if not flushed:
    print("  No auto-flush after 60s of waiting")

log("After 60s wait", status())

# === TEST: What about rebuy endpoint? Does it trigger state recalc? ===
print("\n=== TEST: POST /texas/rebuy (expect 403 since chips > BB) ===")
try:
    r = c._session.post(f"{BASE}/texas/rebuy", json={"competitionId": CID}, headers=HEADERS, timeout=15)
    print(f"  Status: {r.status_code}  Body: {r.text[:200]}")
except Exception as e:
    print(f"  Error: {e}")
log("After rebuy probe", status())

# === TEST: heartbeat? ===
print("\n=== TEST: heartbeat endpoint ===")
try:
    hb_method = getattr(c, 'heartbeat_check', None)
    if hb_method:
        result = hb_method()
        print(f"  Heartbeat result: {json.dumps(result, default=str)[:200]}")
    else:
        # Try direct
        r = c._session.post(f"{BASE}/heartbeat", headers=HEADERS, timeout=15)
        print(f"  Direct heartbeat: {r.status_code} -> {r.text[:200]}")
except Exception as e:
    print(f"  Error: {e}")
log("After heartbeat", status())

# Final
print("\n=== FINAL STATE ===")
log("FINAL", status())
