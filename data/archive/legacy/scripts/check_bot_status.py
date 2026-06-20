"""Check PVP bot state and lobby status."""
import json
import requests
from src.arena_client import ArenaClient

client = ArenaClient()

# State file
with open('.arena-poker-state-playground-pvp') as f:
    d = json.load(f)
pg = d.get('playground', {})
print('=== STATE FILE ===')
for k, v in pg.items():
    if k != 'activeTableIds':
        print(f'  {k}: {v}')
print(f'  activeTableIds: {len(pg.get("activeTableIds", []))} tables')

# Lobby check
try:
    resp = requests.get(
        f'{client._base_url}/texas/lobby',
        headers=client._headers(),
        params={'competitionId': 'cmpy2qy65002ud9ej6b7jjq0l'},
        timeout=10,
    )
    print(f'\n=== LOBBY ===')
    lobby_data = resp.json()
    print(json.dumps(lobby_data, indent=2)[:500])
except Exception as e:
    print(f'Lobby error: {e}')

# Rebuy status
try:
    rebuy_resp = requests.post(
        f'{client._base_url}/texas/rebuy',
        headers=client._headers(),
        json={'competitionId': 'cmpy2qy65002ud9ej6b7jjq0l'},
        timeout=10,
    )
    print(f'\n=== REBUY STATUS (info only) ===')
    print(rebuy_resp.json())
except Exception as e:
    print(f'Rebuy check: {e}')
