#!/usr/bin/env python3
"""Persistent rebuy hammer — fires every 2s until success or killed."""
import json, sys, time, os, requests, signal

CREDS = os.path.join(os.path.dirname(__file__), '..', '.arena-credentials')
CID = 'cmpy2qy65002ud9ej6b7jjq0l'
BASE = 'https://arena.dev.fun/api/arena'
LOG = os.path.join(os.path.dirname(__file__), '..', '.logs', 'rebuy_hammer.log')

def log(msg):
    ts = time.strftime('%H:%M:%S')
    line = f'[{ts}] {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')

def main():
    with open(CREDS) as f:
        creds = json.load(f)
    headers = {'x-arena-api-key': creds['apiKey'], 'Content-Type': 'application/json'}
    
    log('🔨 REBUY HAMMER STARTED — firing every 2s until success')
    log(f'   Agent: {creds.get("id", "?")}')
    
    attempt = 0
    while True:
        attempt += 1
        try:
            r = requests.post(BASE + '/texas/rebuy', headers=headers,
                            json={'competitionId': CID}, timeout=20)
            if r.status_code == 200:
                log(f'✅✅✅ REBUY SUCCESS on attempt #{attempt}! ✅✅✅')
                log(f'   Response: {r.text}')
                # Verify
                r2 = requests.post(BASE + '/texas/join', headers=headers,
                                 json={'competitionId': CID}, timeout=20)
                log(f'   Join after: {r2.status_code} {r2.text}')
                # Touch sentinel
                with open(os.path.join(os.path.dirname(__file__), '..', '.rebuy_success'), 'w') as f:
                    json.dump({'ts': time.time(), 'attempt': attempt, 'response': r.json()}, f)
                return 0
            elif attempt % 15 == 1:  # Log every ~30s
                log(f'#{attempt}: {r.status_code} {r.text[:120]}')
        except requests.exceptions.ReadTimeout:
            if attempt % 15 == 1:
                log(f'#{attempt}: timeout (API slow)')
        except Exception as e:
            if attempt % 15 == 1:
                log(f'#{attempt}: {type(e).__name__}: {e}')
        time.sleep(2)

if __name__ == '__main__':
    sys.exit(main() or 0)
