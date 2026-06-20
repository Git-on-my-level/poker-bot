import json, subprocess

for i in ['.1', '.2']:
    creds_file = f'.arena-credentials{i}'
    try:
        creds = json.load(open(creds_file))
        r = subprocess.run(['curl', '-s', '-H', f'x-arena-api-key: {creds["apiKey"]}', 
            f'https://arena.dev.fun/api/arena/texas/benchmark/status?competitionId=seed_poker_eval_s1&agentId={creds["agentId"]}'],
            capture_output=True, text=True, timeout=10)
        d = json.loads(r.stdout)
        m = d.get('match', {})
        status = m.get("status")
        phase = m.get("phase")
        hands = m.get("completedHands")
        target = m.get("targetHands")
        started = m.get("startedAt")
        err = m.get("error")
        print(f"creds{i}: status={status}, phase={phase}, hands={hands}/{target}, error={err}")
    except Exception as e:
        print(f"creds{i}: Error - {e}")
