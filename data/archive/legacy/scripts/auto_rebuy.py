#!/usr/bin/env python3
"""
Auto-rebuy watchdog for Scaling Forever.
Polls chip count; when totalChips drops below bigBlindChips, fires POST /texas/rebuy ONCE then exits.
"""
import json, time, sys, os, requests

CREDS_PATH = os.path.join(os.path.dirname(__file__), '..', '.arena-credentials')
STATE_PATH = os.path.join(os.path.dirname(__file__), '..', '.arena-poker-state-playground-pvp')
COMPETITION_ID = 'cmpy2qy65002ud9ej6b7jjq0l'
BASE_URL = 'https://arena.dev.fun/api/arena'
POLL_INTERVAL = 30  # seconds between checks

def main():
    with open(CREDS_PATH) as f:
        creds = json.load(f)
    headers = {'x-arena-api-key': creds['apiKey'], 'Content-Type': 'application/json'}
    
    print(f"[auto-rebuy] Watchdog started — polling every {POLL_INTERVAL}s")
    print(f"[auto-rebuy] Agent: {creds.get('agentId', '?')}")
    print(f"[auto-rebuy] Competition: {COMPETITION_ID}")
    print(f"[auto-rebuy] Will fire ONE rebuy when chips < bigBlindChips, then exit.")
    sys.stdout.flush()
    
    while True:
        try:
            r = requests.post(BASE_URL + '/texas/join', headers=headers,
                            json={'competitionId': COMPETITION_ID}, timeout=20)
            data = r.json()
            
            if r.status_code == 200 and 'participant' in data:
                p = data['participant']
                chips = p.get('totalChips', 0)
                bankroll = p.get('bankrollChips', 0)
                hands = p.get('totalHands', 0)
                rebuys = p.get('rebuyCount', 0)
                
                print(f"[auto-rebuy] chips={chips} bankroll={bankroll} hands={hands} rebuys_used={rebuys} | kind={data.get('kind')}")
                sys.stdout.flush()
                
                # Try rebuy — server will allow only when chips < bigBlindChips
                if chips > 0 and chips <= 10:  # heuristic: BB is typically 5-10 chips
                    print(f"[auto-rebuy] ⚡ Chips low ({chips}) — attempting rebuy...")
                    sys.stdout.flush()
                    rr = requests.post(BASE_URL + '/texas/rebuy', headers=headers,
                                      json={'competitionId': COMPETITION_ID}, timeout=20)
                    print(f"[auto-rebuy] Rebuy response: {rr.status_code} {rr.text[:300]}")
                    sys.stdout.flush()
                    
                    if rr.status_code == 200:
                        print(f"[auto-rebuy] ✅ REBUY SUCCESSFUL! Exiting watchdog (one-time).")
                        # Touch a sentinel file so we know we already used our one-time rebuy
                        with open(os.path.join(os.path.dirname(__file__), '..', '.rebuy_sentinel'), 'w') as f:
                            f.write(json.dumps({'ts': time.time(), 'status': 'success'}))
                        return 0
                    elif rr.status_code == 403:
                        print(f"[auto-rebuy] Rebuy not yet allowed (403), will retry...")
                    else:
                        print(f"[auto-rebuy] Unexpected response {rr.status_code}, will retry...")
                        
            elif r.status_code == 409 or (r.status_code == 200 and data.get('kind') == 'seated'):
                # Already seated / playing — check less aggressively when in a hand
                print(f"[auto-rebuy] Bot is seated/playing (status {r.status_code}, kind={data.get('kind')}) — chips OK")
                sys.stdout.flush()
            else:
                print(f"[auto-rebuy] Join response: {r.status_code} {str(data)[:200]}")
                sys.stdout.flush()
                
        except Exception as e:
            print(f"[auto-rebuy] Error: {e}")
            sys.stdout.flush()
        
        time.sleep(POLL_INTERVAL)

if __name__ == '__main__':
    sys.exit(main() or 0)
