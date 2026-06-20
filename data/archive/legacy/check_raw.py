import json, subprocess

# Check raw responses for the running lanes
for i in ['.1', '.2']:
    label = f'creds{i}'
    creds_file = f'.arena-credentials{i}'
    try:
        creds = json.load(open(creds_file))
        r = subprocess.run(['curl', '-s', '-H', f'x-arena-api-key: {creds["apiKey"]}', 
            f'https://arena.dev.fun/api/arena/texas/benchmark/status?competitionId=seed_poker_eval_s1&agentId={creds["agentId"]}'],
            capture_output=True, text=True, timeout=10)
        print(f'=== {label} RAW ===')
        print(r.stdout[:1000])
        print()
    except Exception as e:
        print(f'{label}: Error - {e}')
