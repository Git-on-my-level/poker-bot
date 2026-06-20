#!/usr/bin/env python3
"""Evidence gathering round 2: more endpoints + aggressive approaches"""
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
log("BASELINE (round 2)", st0)

# === TEST 5: GET /texas/lobby WITH AUTH ===
print("\n--- TEST 5: GET /texas/lobby (auth) ---")
try:
    r = c._session.get(f"{BASE}/texas/lobby", params={"competitionId": CID}, headers=HEADERS, timeout=15)
    print(f"  Status: {r.status_code}  Body: {r.text[:400]}")
except Exception as e:
    print(f"  Error: {e}")
log("After lobby GET", status())

# === TEST 6: DELETE /texas/lobby ===
print("\n--- TEST 6: DELETE /texas/lobby ---")
try:
    r = c._session.delete(f"{BASE}/texas/lobby", params={"competitionId": CID}, headers=HEADERS, timeout=15)
    print(f"  Status: {r.status_code}  Body: {r.text[:400]}")
except Exception as e:
    print(f"  Error: {e}")
log("After lobby DELETE", status())

# === TEST 7: POST /texas/join (even though it'll 409) ===
print("\n--- TEST 7: POST /texas/join (expect 409) ---")
try:
    r = c.join(CID)
    # join() raises on non-200, catch it
    print(f"  Got response (or exception)")
except Exception as e:
    print(f"  Result: {type(e).__name__}: {str(e)[:200]}")
log("After join attempt", status())

# === TEST 8: recent_tables ===
print("\n--- TEST 8: GET /texas/recent-tables or similar ---")
for ep in ["recent-tables", "recent_tables", "tables/history", "tables/recent"]:
    try:
        r = c._session.get(f"{BASE}/texas/{ep}", params={"competitionId": CID}, headers=HEADERS, timeout=10)
        print(f"  /texas/{ep}: {r.status_code} -> {r.text[:150]}")
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list):
                print(f"    ({len(data)} tables)")
            elif isinstance(data, dict):
                tables = data.get("tables", [])
                if tables:
                    t = tables[0]
                    print(f"    Latest table: id={t.get('tableId','?')} status={t.get('status','?')}")
                    # Check for chip info in table
                    if "bankrollChips" in t or "tableChips" in t:
                        print(f"    table.bankroll={t.get('bankrollChips')} table.tableChips={t.get('tableChips')}")
    except Exception as e:
        print(f"  /texas/{ep}: Error: {str(e)[:100]}")

log("After recent_tables probes", status())

# === TEST 9: pending_actions (what bot normally polls) — rapid fire ===
print("\n--- TEST 9: Rapid pending_actions polling (15x, 1s apart) ---")
flushed = False
for i in range(15):
    try:
        r = c.pending_actions(CID)
    except:
        pass
    if i % 5 == 4:  # check every 5
        st = status()
        log(f"  pending poll {i+1}/15", st)
        if st["bankroll"] > 0:
            flushed = True
            print(f"  *** FLUSH DETECTED! ***")
            break
    time.sleep(1)

if not flushed:
    log("After pending_actions burst", status())

# === TEST 10: Mix of join + status + pending (simulating bot behavior) ===
print("\n--- TEST 10: Simulate full bot cycle (join→status→pending x5) ---")
for cycle in range(3):
    print(f"  Cycle {cycle+1}/3:")
    try:
        c.join(CID)
    except:
        pass
    time.sleep(0.5)
    status()  # trigger benchmark
    time.sleep(0.5)
    for _ in range(5):
        try:
            c.pending_actions(CID)
        except:
            pass
        time.sleep(0.5)
    st = status()
    log(f"  After cycle {cycle+1}", st)
    if st["bankroll"] > 0:
        print(f"  *** FLUSH DETECTED! ***")
        break

# Final
print("\n=== FINAL STATE ===")
log("FINAL", status())
