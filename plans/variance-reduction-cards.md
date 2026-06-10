# Variance Reduction — Kanban Cards (Draft v1)

> **Context:** Poker bot running V4 disciplined profile. Current stack: ~4,200 chips.
> Peak was 3,890 on V3 then busted to 0. V4 recovered to 4,227 (+380% from 880 restart).
> Main variance source: low-SPR jam-or-fold with marginal equity (52% threshold),
> uniform bet sizing regardless of position/opponent, and no opponent-type variance scaling.
>
> **Goal:** Reduce stack-destroying variance while remaining unexploitable.
> NOT "play tighter" — play smarter.

---

## Card T1: SPR-Aware Jam Thresholds

**Priority:** 🔴 Critical (single biggest blowup risk)
**Effort:** Small (~3 lines in `jam_fold.py` + config)
**Files:** `src/jam_fold.py`, `strategy_profile_pvp_v4.yaml`

### Problem
Current jam thresholds allow shoving entire stack at 52% equity when SPR<2:
```yaml
jam_threshold_spr2: 0.52   # coinflip for whole stack
jam_threshold_spr3: 0.40   # worse than coinflip
all_in_threshold: 0.80     # 1 in 5 loss rate
```
Evidence from logs: bot shoved 2,495 chips (~60% of stack) and 831 chips as all-in.
These are binary outcomes — win big or lose massive. Over many sessions this averages out,
but a single loss can bust the bankroll.

### Proposed Change
Make thresholds SPR-aware with tighter requirements at lower SPR:

| SPR Range | Current Threshold | Proposed | Rationale |
|-----------|------------------|----------|-----------|
| < 1.0 (ultra-low) | 0.52 | **0.65** | Need clear favorite before committing |
| 1.0 – 2.0 | 0.52 | **0.58** | Still need solid edge |
| 2.0 – 3.0 | 0.40 | **0.50** | At least coinflip+ |
| > 3.0 | N/A (normal postflop) | unchanged | No change |

### Implementation
1. In `src/jam_fold.py`, modify `compute_jam_threshold()` to use tiered thresholds
2. Add new config fields: `jam_threshold_spr_ultra`, `jam_threshold_low`, `jam_threshold_mid`
3. Update `JamFoldConfig.from_profile()` to read new fields with fallbacks
4. Update `strategy_profile_pvp_v4.yaml` with new values

### Acceptance Criteria
- [ ] Jam-or-fold only fires above new thresholds per SPR tier
- [ ] All existing tests pass
- [ ] Log output shows which threshold was used (for debugging)
- [ ] Backward compatible — old config without new fields uses defaults

### Risks
- **Too tight**: Folding profitable jam spots, leaking EV over thousands of hands
- **Too loose**: Doesn't solve the variance problem
- **Sweet spot**: thresholds that eliminate -EV jams while keeping +EV ones

---

## Card T2: Position-Aware Sizing Modifier

**Priority:** 🟡 High (reduces OOP variance significantly)
**Effort:** Medium (~20 lines in `decision_engine.py`)
**Files:** `src/decision_engine.py`, `src/postflop.py`, `strategy_profile_pvp_v4.yaml`

### Problem
Bot currently bets the same sizing whether in-position (IP) or out-of-position (OOP):
```yaml
value_standard: [0.53, 0.73, 0.92]  # same IP and OOP
```
OOP is where most money is lost — bloated pots you can't control, tough river decisions.
GTO fundamentals say: smaller pots OOP, bigger pots IP.

### Proposed Change
Add a `position_sizing_modifier` that scales bet sizes based on position:

```yaml
position_sizing:
  oop_value_multiplier: 0.70    # value bets are 30% smaller OOP
  oop_bluff_multiplier: 0.60    # bluffs are 40% smaller OOP (less to lose)
  ip_value_multiplier: 1.05     # slightly larger IP (have position)
  ip_bluff_multiplier: 1.00     # normal bluff size IP
  oop_one_pair_action: "check_call"  # default for one-pair hands OOP
```

Effect on actual sizes (using current value_standard [0.53, 0.73, 0.92]):
- IP value bet: 0.56 → 0.77 → 0.97 pot (slightly bigger, have position)
- OOP value bet: 0.37 → 0.51 → 0.64 pot (much smaller, avoid tough spots)

### Implementation
1. Detect position from `table_state` (button/CO = IP, blinds/UTG/MP = OOP)
2. In `_decide_postflop()`, apply multiplier to decision amount BEFORE returning
3. For one-pair hands OOP: override action to check/call instead of bet/raise
4. Add config section to YAML profile
5. Pass position info through to postflop module

### Acceptance Criteria
- [ ] Bets are visibly smaller when OOP vs IP in logs
- [ ] One-pair hands OOP default to check/call (not bet/raise)
- [ ] Multi-way pots get even more conservative OOP treatment
- [ ] No performance regression in chip count over 100+ hands

### Risks
- **Predictable**: If opponents detect we always bet small OOP, they can exploit
- **Mitigation**: Keep some polarized large bets OOP (nuts only), keep small bets balanced (thin value OR block-bet)

---

## Card T3: Opponent-Type Variance Scaling

**Priority:** 🟡 High (we already have infrastructure!)
**Effort:** Medium (~15 lines wiring, mostly config)
**Files:** `src/decision_engine.py`, `src/jam_fold.py`, `strategy_profile_pvp_v4.yaml`

### Problem
We already have `panel_exploits` with 6 opponent types (STATION, LAG, ROCK, TAG, MANIAC, default).
We already detect opponent type and apply exploit adjustments.
BUT: we don't use opponent type for **variance management**.

Currently: same aggression level vs everyone.
Should be: minimum variance vs stations (they pay off anyway), accepted variance vs rocks (need to steal).

### Proposed Change
Add `variance_scaling` per opponent type:

```yaml
opponent_variance_scaling:
  STATION:
    jam_threshold_modifier: +0.10      # need 10% MORE equity to shove
    bluff_freq_modifier: 0.3           # bluff 70% less
    value_sizing_modifier: 0.85        # thinner value (they call anyway)
    max_stack_risk_per_hand: 0.25      # never risk >25% of stack vs station
    description: "Steady accumulation, zero drama"
  
  ROCK:
    jam_threshold_modifier: +0.05      # slightly tighter (rocks fold to jams)
    bluff_freq_modifier: 2.5           # bluff way more (they over-fold)
    value_sizing_modifier: 0.65        # small value bets, let them hero-call wrong
    max_stack_risk_per_hand: 0.35      # accept more variance (they fold too much)
    description: "Print from their folds"
  
  LAG:
    jam_threshold_modifier: +0.08      # tighter (LAGs have range advantage)
    bluff_freq_modifier: 0.6           # less bluffing (they don't fold)
    value_sizing_modifier: 1.10        # bigger value (trap them)
    trap_with_nuts: true               # slowplay monsters
    max_stack_risk_per_hand: 0.25      # low variance
    description: "Let them hang themselves"
  
  MANIAC:
    jam_threshold_modifier: 0.00       # call their shoves wider
    bluff_freq_modifier: 0.2           # never bluff (they don't fold)
    value_sizing_modifier: 1.50        # MASSIVE value bets
    trap_with_nuts: true               # always trap
    max_stack_risk_per_hand: 0.30      # medium variance
    description: "Value bet them to death"
  
  TAG:
    jam_threshold_modifier: +0.03      # standard
    bluff_freq_modifier: 1.0           # standard
    value_sizing_modifier: 0.90        # slightly thin
    max_stack_risk_per_hand: 0.35      # normal
    description: "Standard game, slight adjustments"
  
  UNKNOWN/default:
    jam_threshold_modifier: +0.05      # slightly conservative by default
    bluff_freq_modifier: 0.8           # slightly less bluffing
    value_sizing_modifier: 1.00        # standard
    max_stack_risk_per_hand: 0.30      # moderate cap
    description: "Wait for reads, play solid"
```

### Implementation
1. Add `variance_scaling` dict to each entry in `panel_exploits` config
2. In `_decide_jam_fold()`: read opponent type → apply `jam_threshold_modifier`
3. In `_decide_postflop()`: read opponent type → apply `bluff_freq_modifier` and `value_sizing_modifier`
4. Add `max_stack_risk_per_hand` check: if proposed bet > X% of stack, scale down
5. Wire into existing `exploit_table` lookup (already works!)

### Acceptance Criteria
- [ ] Vs STATION: noticeably fewer bluffs, smaller value bets in logs
- [ ] Vs ROCK: more bluffs, more steals preflop in logs
- [ ] Vs UNKNOWN: plays conservatively until reads develop
- [ ] `max_stack_risk_per_hand` cap fires in logs (visible evidence it's working)

### Risks
- **Misclassification**: If we tag a LAG as STATION, we play too passive
- **Mitigation**: Require 10+ hands before trusting classification (already implemented!)
- **Over-correction**: Too passive vs everyone = leaving money on table
- **Mitigation**: Keep baseline aggression, only MODULATE per opponent type

---

## Card T4: Polarized Two-Size Sizing System

**Priority:** 🟢 Medium (makes us harder to exploit)
**Effort:** Larger (~30 lines in postflop module)
**Files:** `src/postflop.py`, `strategy_profile_pvp_v4.yaml`

### Problem
Current system uses continuous bet sizing (0.16 to 1.28x pot depending on strength).
This leaks hand strength information to observant opponents:
- Small bet = weak hand
- Medium bet = medium hand
- Large bet = strong hand

Opponents who track our patterns can exploit this predictability.

### Proposed Change
Replace continuous sizing with **polarized two-size system**:

```yaml
polarized_sizing:
  enabled: true
  
  # Size A: "I have something" (value + some bluffs)
  size_a_fraction: 0.70            # ~70% pot
  size_a_min_equity: 0.48          # used for top pair +
  size_a_bluff_freq: 0.20          # 20% of size-a bets are bluffs
  
  # Size B: "I'm not folding" (nuts + polarized bluffs)
  size_b_fraction: 1.00            # full pot
  size_b_min_equity: 0.72          # used for two pair+
  size_b_bluff_freq: 0.33          # 33% of size-b bets are bluffs (balanced!)
  
  # Thin value / probe (third option for specific spots)
  size_c_fraction: 0.25            # ~25% pot
  size_c_use_when: ["river", "OOP", "multiway"]  # blocking/thin value
  size_c_min_equity: 0.42          # used for weak showdown value
  
  # When to use which size
  selection_logic:
    wet_board_nuts: "size_b"        # push hard on wet boards with nuts
    dry_board_medium: "size_a"      # standard value on dry boards
    river_thin_value: "size_c"      # small river bets for thin value
    oop_medium: "size_c"            # small bets OOP with medium hands
    ip_strong: "size_b"             # big bets IP with strong hands
    multiway_strong: "size_b"       # big bets multiway for protection
```

### How It Works (Example Hand)
- We have **top pair good kicker** on a dry flop, IP:
  - Old system: bet 0.53-0.64 pot (reveals "medium strength")
  - New system: **Size A (0.70 pot)** — could be top pair OR a semi-bluff draw
- We have **a set** on any flop:
  - Old system: bet 0.74-0.92 pot
  - New system: **Size B (1.0 pot)** — could be set OR a polarized bluff
- We have **third pair** on the river, OOP:
  - Old system: check (no betting option for this strength)
  - New system: **Size C (0.25 pot)** — thin value / block-bet, hard to read

### Implementation
1. Add `PolarizedSizing` class in `postflop.py` or separate module
2. Map hand strength + board texture + position → size choice
3. Replace continuous sizing calls with polarized selection
4. Keep bluff freq balanced within each size (key to unexploitability!)
5. Add config to YAML profile

### Acceptance Criteria
- [ ] Only 2-3 distinct bet sizes appear in logs (not continuous spectrum)
- [ ] Each size contains both value AND bluffs (balanced)
- [ ] River thin-value bets appear (new behavior from size C)
- [ ] No chip regression over 100+ hands

### Risks
- **Imbalance**: If size-A has 80% value / 20% bluff but opponents figure out,
  they can fold to size-A profitably. Must maintain balance!
- **Lost granularity**: Can't make a "medium-big" bet between 0.7 and 1.0 pot
- **Mitigation**: Size C fills the gap for in-between situations
- **Complexity**: More logic = more bugs
- **Mitigation**: Start simple, add board texture rules incrementally

---

## Dependency Graph

```
T1 (SPR Jam Thresholds) ──┐
                          ├──→ T5: Integration & Testing
T2 (Position Sizing)   ──┤
                          │
T3 (Opponent Scaling)  ──┤       (create after T1-T4 reviewed)
                          │
T4 (Polarized Sizing)  ──┘
```

T1-T4 are independent and can be done in parallel.
T5 (integration) depends on all four completing.

## Success Metrics

| Metric | Before | Target | Measurement |
|--------|--------|--------|-------------|
| Max single-hand risk (% of stack) | 60%+ | <35% | Log analysis |
| All-in frequency (per 100 hands) | ~2-3 | <1 | Log analysis |
| OOP avg bet size (pot fraction) | ~0.65 | <0.45 | Log analysis |
| Bet size entropy (distinct sizes) | High (continuous) | Low (2-3 sizes) | Log analysis |
| Chip variance (std dev over 100 hands) | High | -30% | Uptime tracker |
| Win rate (bb/100) | TBD | Maintain or improve | API stats |
