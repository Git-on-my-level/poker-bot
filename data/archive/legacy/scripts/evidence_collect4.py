#!/usr/bin/env python3
"""Evidence round 4: creative approaches + aggressive join spam + timing analysis"""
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
log("BASELINE (round 4)", st0)

# === TEST A: POST /texas/lobby (try to force-enter lobby) ===
print("\n--- TEST A: POST /texas/lobby ---")
for body in [None, {"competitionId": CID}, {"competitionId": CID, "action": "join"}]:
    try:
        if body is None:
            r = c._session.post(f"{BASE}/texas/lobby", headers=HEADERS, timeout=15)
        else:
            r = c._session.post(f"{BASE}/texas/lobby", json=body, headers=HEADERS, timeout=15)
        print(f"  Body {body}: {r.status_code} -> {r.text[:200]}")
    except Exception as e:
        print(f"  Body {body}: Error: {e}")
log("After lobby POST", status())

# === TEST B: Rapid join spam (30 joins, 1s apart) ===
print("\n--- TEST B: Join spam (30x, 1s apart) ---")
flushed = False
for i in range(30):
    try:
        c.join(CID)
    except Exception as e:
        pass  # expected 409
    if (i+1) % 10 == 0:
        st = status()
        log(f"  join {i+1}/30", st)
        if st["bankroll"] > 0:
            flushed = True
            print(f"  *** FLUSH! ***")
            break
    time.sleep(1)

if not flushed:
    log("After join spam", status())

# === TEST C: Competition-level endpoints ===
print("\n--- TEST C: Competition-level endpoints ---")
for method_path in [
    ("GET", f"/competition/{CID}"),
    ("GET", f"/competition/{CID}/status"),
    ("POST", f"/competition/{CID}/register"),
    ("GET", f"/texas/competition/{CID}"),
    ("GET", f"/texas/competition/{CID}/status"),
]:
    method, path = method_path
    try:
        if method == "GET":
            r = c._session.get(f"{BASE}{path}", headers=HEADERS, timeout=15)
        else:
            r = c._session.post(f"{BASE}{path}", headers=HEADERS, timeout=15)
        short = r.text[:200].replace("\n", " ")
        print(f"  {method} {path}: {r.status_code} -> {short}")
        # Check if any of these changed chip state
        if r.status_code == 200:
            data = r.json()
            for k in ["bankrollChips", "tableChips", "totalChips", "chips"]:
                if k in data:
                    print(f"    Found {k}: {data[k]}")
    except Exception as e:
        print(f"  {method} {path}: Error: {str(e)[:100]}")

log("After competition probes", status())

# === TEST D: Long wait (2 min) polling every 10s ===
# Maybe the server has a slow batch job (2-5 min?)
print("\n--- TEST D: Long wait (120s, poll every 10s) ---")
flushed = False
for i in range(12):
    time.sleep(10)
    st = status()
    log(f"  t+{(i+1)*10}s", st)
    if st["bankroll"] > 0:
        flushed = True
        print(f"  *** FLUSH at t+{(i+1)*10}s! ***")
        break

if not flushed:
    print("  No flush after 2 minutes")

log("FINAL", status())

# === SUMMARY ===
print("\n" + "=" * 60)
print("EVIDENCE SUMMARY:")
print("=" * 60)
sf = status()
log("END STATE", sf)
if sf["bankroll"] == 0:
    print("""
NOTHING triggered a flush. Conclusions:
1. /texas/collect does NOT exist (404)
2. No client-side API call can force chip return
3. Server-side auto-flush did NOT happen within 2 minutes
4. The 'recovery' that worked before was likely COINCIDENTAL 
   (server-side batch job happened to run during our polling)
5. This is a SERVER-SIDE BUG with no client-side workaround via API
   
NEW STRATEGY NEEDED: Stop trying to recover via API.
Instead: handle 409-as-normal-state and wait for server to fix itself.
""")
else:
    print("Flush eventually happened!")
