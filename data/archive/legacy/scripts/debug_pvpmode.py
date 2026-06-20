"""Debug PVP mode detection."""
from src.preflop import _is_pvp_mode
from src.strategy_profile import StrategyProfile

profile = StrategyProfile("strategy_profile_pvp.yaml")

print("With profile._data (dict):")
result1 = _is_pvp_mode(profile._data)
print(f"  _is_pvp_mode = {result1}")

print("\nWith profile (object):")
result2 = _is_pvp_mode(profile)
print(f"  _is_pvp_mode = {result2}")

print("\nDirect inspection:")
data = profile._data
print(f'  type(data) = {type(data)}')
print(f'  data["version"] = {data.get("version", "NO KEY")}')
print(f'  "pvp" in version? = {"pvp" in data.get("version", "").lower()}')

# Check the actual _is_pvp_mode implementation
import inspect
src = inspect.getsource(_is_pvp_mode)
print(f"\n_is_pvp_mode source:\n{src}")
