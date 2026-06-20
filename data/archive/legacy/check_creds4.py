#!/usr/bin/env python3
import json, subprocess
creds = json.load(open('.arena-credentials.4'))
r = subprocess.run(['curl', '-s', '-H', 'x-arena-api-key: ' + creds['apiKey'], 
    'https://arena.dev.fun/api/arena/texas/benchmark/status?competitionId=seed_poker_eval_s1&agentId=' + creds['agentId']],
    capture_output=True, text=True)
d = json.loads(r.stdout)
m = d.get('match', {})
print(json.dumps(m, indent=2))
