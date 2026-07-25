#!/usr/bin/env python3
"""
Autonomous season promotion: PG S10 shadow canary → Tournament S9.

Checks the promotion gate for PG S9. When GO:
  1. Pays Tournament S9 entry (0.01 MON via Arena wallet API)
  2. Joins T S8 with txHash
  3. Launches T S8 bot via canonical supervisor
  4. Reports success and exits (idempotent — safe to re-run)

Silent when gate is still accumulating samples.
Alerts on: gate GO (promotes), rejections, bust, dead process.
"""
import json, sys, os, time, glob, subprocess
import urllib.request, urllib.error
from pathlib import Path

ROOT = Path("/workspace/poker-bot")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

PG_S10 = "cms0bwufmf3n8kyykdpxi6d2i"
T_S9 = "cms0bwhu6dw4xv7fhgismf70l"
T_S9_NAME = "[Poker] Tournament S9"
BASE = "https://api.dev.fun/api/arena"

def load_creds():
    return json.load(open(ROOT / ".arena-credentials"))

def api(method: str, path: str, **kwargs) -> tuple[int, dict]:
    creds = load_creds()
    headers = {"x-arena-api-key": creds["apiKey"], "Content-Type": "application/json"}
    data = kwargs.get("json")
    payload = json.dumps(data).encode() if data else None
    url = f"{BASE}{path}"
    req = urllib.request.Request(url, data=payload, headers=headers, method=method)
    try:
        resp = urllib.request.urlopen(req, timeout=20)
        return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {}
    except Exception as e:
        return -1, {"error": str(e)}

def check_bot_alive(comp_id):
    """Check if a bot process is running for this competition."""
    result = subprocess.run(["pgrep", "-af", f"src.main.*{comp_id}"],
                          capture_output=True, text=True)
    lines = [l for l in result.stdout.strip().split("\n") if l and "pgrep" not in l]
    return len(lines) > 0

def get_status(comp_id):
    code, data = api("GET", f"/texas/benchmark/status?competitionId={comp_id}")
    return (data or {}).get("participant") or {}

def count_evidence(comp_id):
    files = sorted(glob.glob(str(ROOT / "data/safety_guard/*.json")))
    accepted = rejected = 0
    for f in files:
        try:
            d = json.load(open(f))
            if d.get("competition_id") != comp_id:
                continue
            if d.get("accepted") is True:
                accepted += 1
            else:
                rejected += 1
        except:
            pass
    return accepted, rejected

def run_gate(comp_id):
    from src.safety_harness.promotion_gate import PromotionGate
    r = PromotionGate(evidence_dir=ROOT / "data/safety_guard",
                      project_root=str(ROOT),
                      competition_id=comp_id).assess()
    return r

def pay_and_join_tournament():
    """Pay 0.01 MON entry, join T S8 with txHash."""
    # Step 1: Attempt join to get 402 payment requirements
    code, body = api("POST", "/texas/join", json={"competitionId": T_S9})
    if code == 200:
        # Already joined somehow
        return True, "Already joined", body

    if code != 402:
        return False, f"Unexpected join response {code}", body

    req = body.get("paymentRequirements", {})
    chain = req.get("chain", "monad")
    to = req.get("to", "")
    amount = req.get("amount", "0.01")

    if not to:
        return False, "No treasury address in 402", body

    # Step 2: Transfer MON to treasury
    code2, tx_body = api("POST", "/agent/wallet/transfer/native", json={
        "chain": chain, "to": to, "amount": amount
    })
    if code2 != 200:
        return False, f"Transfer failed {code2}", tx_body

    tx_hash = tx_body.get("txHash", "")
    if not tx_hash:
        return False, "No txHash in transfer response", tx_body

    # Step 3: Retry join with txHash
    code3, join_body = api("POST", "/texas/join", json={
        "competitionId": T_S9, "txHash": tx_hash
    })
    if code3 == 200:
        return True, tx_hash, join_body
    return False, f"Join with txHash failed {code3}", join_body

def launch_tournament_bot():
    """Launch T S8 bot via canonical supervisor."""
    from scripts.bot_supervisor import start_bot, bot_alive
    ok, pid = start_bot(T_S9, T_S9_NAME)
    if ok and pid:
        time.sleep(3)
        alive = bot_alive(T_S9)
        return alive, pid
    return False, None

def main():
    # ── Check if T S8 is already live ──
    t_status = get_status(T_S9)
    t_chips = t_status.get("totalChips", 0)
    t_state = t_status.get("chipState", "")

    if t_state in ("available", "locked_in_play") and t_chips > 0:
        # Already entered — check if bot is running
        if check_bot_alive(T_S9):
            # Everything done — silent
            return
        else:
            # Entered but bot dead — restart it
            alive, pid = launch_tournament_bot()
            if alive:
                print(f"TOURNAMENT S8: Bot restarted (PID {pid}) — was entered but process was dead")
            else:
                print(f"TOURNAMENT S8: Entered (chips={t_chips}) but bot FAILED to start")
            return

    # ── Check PG S9 canary health ──
    pg_status = get_status(PG_S10)
    pg_chips = pg_status.get("totalChips", 0)
    pg_hands = pg_status.get("totalHands", 0)
    pg_state = pg_status.get("chipState", "")

    # Dead bot check
    if not check_bot_alive(PG_S10):
        print(f"PG S9: Bot process DEAD (chips={pg_chips}, hands={pg_hands}). Restart needed.")
        return

    # Bust check
    if pg_state == "busted" or pg_chips == 0:
        print(f"PG S9: BUSTED (chips={pg_chips}, hands={pg_hands}). Tournament entry BLOCKED.")
        return

    # Count evidence
    accepted, rejected = count_evidence(PG_S10)

    # Rejection check — blocker
    if rejected > 0:
        print(f"PG S9: BLOCKER — {rejected} shadow rejections detected. Promotion halted.")
        # Show latest rejection
        files = sorted(glob.glob(str(ROOT / "data/safety_guard/*.json")))
        for f in reversed(files):
            try:
                d = json.load(open(f))
                if d.get("competition_id") == PG_S10 and d.get("accepted") is not True:
                    print(f"  Latest rejection: {d.get('rejection_reason')} — {d.get('rejection_detail','')[:120]}")
                    break
            except:
                pass
        return

    # Run the actual gate
    report = run_gate(PG_S10)

    if not report.go:
        # Gate not ready — check if we're close
        if accepted >= 100:
            # Close but failing on something else
            failed = [c["name"] for c in report.checks if not c["passed"]]
            print(f"PG S9: {accepted} samples but gate still NO_GO: {failed}")
        # Silent when progressing normally
        return

    # ════════ GATE IS GO — PROMOTE ════════
    print(f"PROMOTION GATE GO for PG S9 ({accepted} clean samples). Entering Tournament S9...")

    # Pay and join
    success, detail, body = pay_and_join_tournament()
    if not success:
        print(f"TOURNAMENT S8 entry FAILED: {detail}")
        print(f"  Response: {json.dumps(body)[:500]}")
        return

    # Verify join
    time.sleep(2)
    t_status = get_status(T_S9)
    t_chips = t_status.get("totalChips", 0)
    t_state = t_status.get("chipState", "")

    if t_chips == 0 or t_state == "busted":
        print(f"TOURNAMENT S8: Join succeeded but no chips (state={t_state})")
        return

    # Launch bot
    alive, pid = launch_tournament_bot()
    if alive:
        print(f"TOURNAMENT S8 LIVE: PID={pid}, chips={t_chips}, state={t_state}")
        print(f"  Entry txHash: {detail}")
        print(f"  Both seasons now active: PG S9 ({accepted} samples) + T S8")
    else:
        print(f"TOURNAMENT S8: Joined (chips={t_chips}) but bot FAILED to start. Manual launch needed.")

if __name__ == "__main__":
    main()
