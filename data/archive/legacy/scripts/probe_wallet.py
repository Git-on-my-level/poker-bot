"""Probe wallet and list all ArenaClient methods."""
from src.arena_client import ArenaClient
import json, requests, inspect

client = ArenaClient()
base = client._base_url
headers = client._headers()

# Wallet with chain param
for chain in ["eth", "sol", "base", "polygon", "mon"]:
    try:
        resp = requests.get(f"{base}/agent/wallet?chain={chain}", headers=headers, timeout=10)
        print(f"Wallet ({chain}): {resp.status_code} | {resp.text[:300]}")
    except Exception as e:
        print(f"Wallet ({chain}): ERROR | {e}")

# List all ArenaClient methods
print("\n--- All ArenaClient methods ---")
methods = [m for m in dir(client) if not m.startswith('_')]
for m in methods:
    obj = getattr(client, m)
    if callable(obj):
        try:
            sig = inspect.signature(obj)
            print(f"  {m}{sig}")
        except (ValueError, TypeError):
            print(f"  {m}(?)")
    else:
        print(f"  {m} (property)")
