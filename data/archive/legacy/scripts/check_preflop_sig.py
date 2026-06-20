"""Check preflop decide function signature."""
import inspect
from src.preflop import decide

sig = inspect.signature(decide)
print('preflop.decide signature:')
print(sig)
print()
print('Parameters:')
for name, param in sig.parameters.items():
    anno = param.annotation
    if anno == inspect.Parameter.empty:
        anno_str = "?"
    else:
        anno_str = str(anno).replace("typing.", "").replace("src.preflop.", "")
    default = param.default
    if default == inspect.Parameter.empty:
        def_str = "(required)"
    else:
        def_str = f"= {default}"
    print(f"  {name}: {anno_str} {def_str}")
