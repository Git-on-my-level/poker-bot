"""Inspect join() method and ConflictError for buy-in details."""
from src.arena_client import ArenaClient
import inspect

client = ArenaClient()

# Read full join() method source
join_source = inspect.getsource(client.join)
print("=== JOIN() METHOD ===")
print(join_source[:3000])

# Find ConflictError
import src.arena_client as ac
for name, obj in inspect.getmembers(ac):
    if name == 'ConflictError':
        print("\n=== CONFLICT ERROR ===")
        print(inspect.getsource(obj))
        break

# Check if there are any other methods related to chips/buyin/rebuy
print("\n=== ALL PUBLIC METHODS ===")
for name in dir(client):
    if not name.startswith('_'):
        obj = getattr(client, name)
        if callable(obj):
            try:
                sig = inspect.signature(obj)
                print(f"  {name}{sig}")
            except:
                print(f"  {name}(?)")
