import json, subprocess, time

for i in ['', '.0', '.1', '.2', '.3', '.4', '.5']:
    label = 'base' if i == '' else f'creds{i}'
    creds_file = f'/workspace/poker-bot/.arena-credentials{i}'
    try:
        with open(creds_file) as f:
            creds = json.load(f)
        r = subprocess.run(
            ['curl', '-s', '-H', f'x-arena-api-key: {creds["apiKey"]}',
             f'https://arena.dev.fun/api/arena/texas/benchmark/status'
             f'?competitionId=seed_poker_eval_s1&agentId={creds["agentId"]}'],
            capture_output=True, text=True, timeout=10)
        d = json.loads(r.stdout)
        m = d.get('match')
        if m is None:
            print(f'{label}: FREE (no active match)')
            continue
        phase = m.get('phase', '?')
        status = m.get('status', '?')
        hands = m.get('completedHands', 0)
        score = m.get('adjustedBbPer100')
        started_ms = m.get('startedAt', 0)
        if started_ms:
            elapsed_min = (time.time() * 1000 - started_ms) / 60000
        else:
            elapsed_min = 0
        score_str = f'{score:.1f}' if score is not None else 'N/A (queued)'
        print(f'{label}: {status} | {phase} | {hands}/500 | {score_str} bb/100 | {elapsed_min:.0f}min')
    except FileNotFoundError:
        print(f'{label}: MISSING CREDENTIALS FILE')
    except Exception as e:
        print(f'{label}: ERROR - {e}')
